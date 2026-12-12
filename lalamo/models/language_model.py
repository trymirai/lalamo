import math
from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from einops import rearrange
from jax import Array
from jaxtyping import Bool, Float, Int, Key
from tokenizers import Tokenizer

from lalamo.initializer import Initializer
from lalamo.model import Model, ModelConfig
from lalamo.models.chat_codec import AssistantMessage, ChatCodec, ChatCodecConfig, Message, ReasoningEffort
from lalamo.module import LogicalAxis
from lalamo.modules import (
    Decoder,
    DecoderConfig,
    DecoderForwardPassConfig,
    ForwardPassMode,
    Keychain,
    KeychainBroadcastMode,
    RoutingIntervention,
    with_routing_intervention,
)
from lalamo.modules.token_mixer import State
from lalamo.modules.utils import call_vmapped
from lalamo.modules.vision import VisionConfig, VisionEncoder
from lalamo.sampling import SamplingPolicy

__all__ = [
    "GenerationConfig",
    "GenerationResults",
    "LanguageModel",
    "LanguageModelConfig",
]


_COMPILED_PROMPT_LENGTHS = tuple(256 * 2**i for i in range(12))


class PrefillResults(NamedTuple):
    last_token_logits: Float[Array, "batch vocabulary"]
    last_token_indices: Int[Array, " batch"]
    state: State


class Chunk(eqx.Module):
    tokens: Int[Array, "num_chunks batch chunk_size"]
    indices: Int[Array, "num_chunks batch chunk_size"]
    sequence_ends: Int[Array, "num_chunks batch"]
    is_last_token_inside: Bool[Array, "num_chunks batch"]


class DecodingState(NamedTuple):
    last_token_logits: Float[Array, "batch vocabulary"]
    last_token_indices: Int[Array, " batch"]
    state: State
    stop_flags: Bool[Array, " batch"]
    sampling_policy: SamplingPolicy


class GenerationStepResults(NamedTuple):
    token_ids: Int[Array, " batch"]
    top_k_token_ids: Int[Array, " batch k"] | None
    top_k_token_logits: Float[Array, " batch k"] | None


class GenerationResults(NamedTuple):
    token_ids: Int[Array, "batch response_tokens"]
    top_k_token_ids: Int[Array, "batch response_tokens k"] | None
    top_k_token_logits: Float[Array, "batch response_tokens k"] | None


@dataclass(frozen=True)
class GenerationConfig:
    stop_token_ids: tuple[int, ...] = ()
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    banned_tokens: tuple[int, ...] | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    suffix_repetition_length: int | None = None

    def trim_stop_tokens(self, token_ids: list[int]) -> list[int]:
        response_length = next(
            (index for index, token_id in enumerate(token_ids) if token_id in self.stop_token_ids),
            len(token_ids),
        )
        return token_ids[:response_length]

    def override_with(self, other: Self) -> Self:
        default_config = GenerationConfig()
        merged_fields = {"stop_token_ids", "banned_tokens"}
        overrides = {}
        for config_field in fields(GenerationConfig):
            field_name = config_field.name
            ours = getattr(self, field_name)
            theirs = getattr(other, field_name)
            default = getattr(default_config, field_name)

            if theirs == default:
                continue
            if field_name in merged_fields and ours != default:
                overrides[field_name] = tuple(sorted({*ours, *theirs}))
            else:
                overrides[field_name] = theirs

        return replace(self, **overrides)

    def default_policy(self) -> SamplingPolicy:
        return SamplingPolicy.init(
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            min_p=self.min_p,
            banned_tokens=self.banned_tokens,
            repetition_penalty=self.repetition_penalty,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            suffix_repetition_length=self.suffix_repetition_length,
        )


@dataclass(frozen=True)
class LanguageModelConfig(ModelConfig[ChatCodecConfig]):
    decoder_config: DecoderConfig
    generation_config: GenerationConfig
    vision_config: VisionConfig | None = None

    def init(self, tokenizer: Tokenizer, initializer: Initializer) -> "LanguageModel":
        decoder = self.decoder_config.init(initializer)
        token_codec = self.token_codec_config.init(tokenizer)
        vision_encoder = None
        if self.vision_config is not None:
            vision_encoder = self.vision_config.encoder_config.init(initializer)
        return LanguageModel(
            config=self,
            sharding_config=initializer.sharding_config,
            token_codec=token_codec,
            decoder=decoder,
            vision_encoder=vision_encoder,
        )


class LanguageModel(Model[LanguageModelConfig, ChatCodec]):
    decoder: Decoder
    vision_encoder: VisionEncoder | None = None

    def with_routing_intervention(self, intervention: RoutingIntervention | None) -> Self:
        """The model with every mixture-of-experts layer routing under `intervention` (None removes it)."""
        return with_routing_intervention(self, intervention)

    @eqx.filter_jit
    def _make_attention_chunks(
        self,
        token_ids: Int[Array, "batch tokens"],
        lengths_without_padding: Int[Array, " batch"] | None,
        chunk_size: int,
    ) -> Chunk:
        batch_size, sequence_length = token_ids.shape
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        if lengths_without_padding is None:
            lengths_without_padding = jax.device_put(
                jnp.full((batch_size,), sequence_length, dtype=jnp.int32),
                self.sharding_config.make_sharding((batch_axis,)),
            )

        chunk_size = min(chunk_size, sequence_length)
        num_chunks = (sequence_length + chunk_size - 1) // chunk_size
        padded_length = num_chunks * chunk_size
        chunk_token_sharding = self.sharding_config.make_sharding((None, batch_axis, None))
        chunk_vector_sharding = self.sharding_config.make_sharding((None, batch_axis))

        tokens = rearrange(
            jnp.pad(token_ids, ((0, 0), (0, padded_length - sequence_length))),
            "batch (num_chunks chunk_size) -> num_chunks batch chunk_size",
            chunk_size=chunk_size,
        )
        tokens = jax.device_put(tokens, chunk_token_sharding)
        indices = rearrange(
            jnp.broadcast_to(jnp.arange(padded_length, dtype=jnp.int32), (batch_size, padded_length)),
            "batch (num_chunks chunk_size) -> num_chunks batch chunk_size",
            chunk_size=chunk_size,
        )
        indices = jax.device_put(indices, chunk_token_sharding)
        chunk_starts = jnp.arange(num_chunks, dtype=jnp.int32) * chunk_size
        sequence_ends = jnp.clip(lengths_without_padding[None, :] - chunk_starts[:, None], 0, chunk_size)
        sequence_ends = jax.device_put(sequence_ends, chunk_vector_sharding)
        last_token_idx = lengths_without_padding - 1
        is_last_token_inside = (last_token_idx[None, :] >= chunk_starts[:, None]) & (
            last_token_idx[None, :] < chunk_starts[:, None] + chunk_size
        )
        is_last_token_inside = jax.device_put(is_last_token_inside, chunk_vector_sharding)

        return Chunk(
            tokens=tokens,
            indices=indices,
            sequence_ends=sequence_ends,
            is_last_token_inside=is_last_token_inside,
        )

    @eqx.filter_jit
    def prefill_tokens(
        self,
        token_ids: Int[Array, "batch tokens"],
        state_capacity: int,
        lengths_without_padding: Int[Array, " batch"] | None = None,
        forward_pass_config: DecoderForwardPassConfig | None = None,
        chunk_size: int = 512,
        initial_state: State | None = None,
        prefix_lengths: Int[Array, " batch"] | None = None,
        *,
        keychain: Keychain,
    ) -> PrefillResults:
        """Prefills `token_ids`; with `initial_state`, they continue each row's `prefix_lengths` cached tokens."""
        batch_size, sequence_length = token_ids.shape
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        batch_vector_sharding = self.sharding_config.make_sharding((batch_axis,))
        if lengths_without_padding is None:
            lengths_without_padding = jax.device_put(
                jnp.full((batch_size,), sequence_length, dtype=jnp.int32),
                batch_vector_sharding,
            )
        if forward_pass_config is None:
            forward_pass_config = DecoderForwardPassConfig.for_inference()

        chunks = self._make_attention_chunks(token_ids, lengths_without_padding, chunk_size)
        last_token_indices = lengths_without_padding - 1
        if prefix_lengths is not None:
            chunks = eqx.tree_at(lambda chunk: chunk.indices, chunks, chunks.indices + prefix_lengths[None, :, None])
            last_token_indices = last_token_indices + prefix_lengths
        num_chunks, _, chunk_size = chunks.tokens.shape
        state_dtype = forward_pass_config.embedding_forward_pass_config.activation_dtype
        state = initial_state
        if state is None:
            state = self.decoder.init_static_state(
                batch_size,
                max(state_capacity, num_chunks * chunk_size),
                state_dtype,
            )
        logits_like = jax.device_put(
            jnp.zeros((batch_size, self.decoder.vocab_size), dtype=jnp.float32),
            self.sharding_config.make_sharding((batch_axis, None)),
        )
        logits_sharding = self.sharding_config.make_sharding((batch_axis, None))
        chunk_keychains = jax.tree.map(lambda *nodes: jnp.stack(nodes), *keychain.split(num_chunks))

        def apply_chunk(
            state_and_logits: tuple[State, Float[Array, "batch vocabulary"]],
            chunk_inputs: tuple[Chunk, Keychain],
        ) -> tuple[tuple[State, Float[Array, "batch vocabulary"]], None]:
            current_state, previous_logits = state_and_logits
            chunk, current_chunk_keychain = chunk_inputs
            decoder_result = self.decoder(
                token_ids=chunk.tokens,
                token_positions=chunk.indices,
                state=current_state,
                return_updated_state=True,
                lengths_without_padding=chunk.sequence_ends,
                forward_pass_config=forward_pass_config,
                return_suffix_tokens=1,
                keychain=current_chunk_keychain,
            )
            assert decoder_result.updated_state is not None

            chunk_logits = jax.device_put(decoder_result.logits[:, 0, :], logits_sharding)
            return (
                decoder_result.updated_state,
                jnp.where(chunk.is_last_token_inside[:, None], chunk_logits, previous_logits),
            ), None

        (state, last_token_logits), _ = jax.lax.scan(
            apply_chunk,
            (state, logits_like),
            (chunks, chunk_keychains),
        )

        return PrefillResults(
            last_token_logits=last_token_logits,
            last_token_indices=jnp.maximum(last_token_indices, 0),
            state=state,
        )

    @eqx.filter_jit
    def generate_tokens(
        self,
        prompt_token_ids: Int[Array, "batch prompt_tokens"],
        generation_config: GenerationConfig | None = None,
        prompt_lengths_without_padding: Int[Array, " batch"] | None = None,
        max_output_length: int = 8192,
        num_top_logits_to_return: int | None = None,
        prefill_forward_pass_config: DecoderForwardPassConfig | None = None,
        decode_forward_pass_config: DecoderForwardPassConfig | None = None,
        *,
        keychain: Keychain,
    ) -> GenerationResults:
        if max_output_length < 1:
            raise ValueError("max_output_length must be at least 1.")
        if prefill_forward_pass_config is None:
            prefill_forward_pass_config = DecoderForwardPassConfig.for_inference()
        if decode_forward_pass_config is None:
            decode_forward_pass_config = DecoderForwardPassConfig.for_inference(ForwardPassMode.SINGLE_TOKEN)

        batch_size, prompt_length = prompt_token_ids.shape
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        generation_config = self.config.generation_config.override_with(generation_config or GenerationConfig())
        if prompt_lengths_without_padding is None:
            prompt_lengths_without_padding = jax.device_put(
                jnp.full((batch_size,), prompt_length, dtype=jnp.int32),
                self.sharding_config.make_sharding((batch_axis,)),
            )

        prefill_keychain, sampling_keychain, decoding_keychain = keychain.split(3)
        initial_state = self.start_decoding(
            prompt_token_ids,
            prompt_lengths_without_padding,
            prompt_length + max_output_length + 1,
            generation_config,
            prefill_forward_pass_config,
            keychain=prefill_keychain,
        )
        sampling_keys = sampling_keychain.rolling_broadcast(
            (max_output_length, batch_size),
            mode=KeychainBroadcastMode.PREFIX,
        ).vmapped_keys
        sampling_keys = jax.device_put(
            sampling_keys,
            self.sharding_config.make_sharding((None, batch_axis)),
        )
        decoding_keys = decoding_keychain.rolling_broadcast(
            (max_output_length, *decoding_keychain.vmapped_keys.shape),
            mode=KeychainBroadcastMode.PREFIX,
        ).vmapped_keys
        _, generated = self.decode_tokens(
            initial_state,
            sampling_keys,
            decoding_keys,
            generation_config.stop_token_ids,
            decode_forward_pass_config,
            num_top_logits_to_return,
            keychain=decoding_keychain,
        )

        token_ids = rearrange(generated.token_ids, "step batch -> batch step")
        if num_top_logits_to_return is None:
            top_k_token_ids = None
            top_k_token_logits = None
        else:
            top_k_token_ids = rearrange(generated.top_k_token_ids, "step batch k -> batch step k")
            top_k_token_logits = rearrange(generated.top_k_token_logits, "step batch k -> batch step k")

        return GenerationResults(
            token_ids=token_ids,
            top_k_token_ids=top_k_token_ids,
            top_k_token_logits=top_k_token_logits,
        )

    def start_decoding(
        self,
        prompt_token_ids: Int[Array, "batch prompt_tokens"],
        prompt_lengths_without_padding: Int[Array, " batch"],
        state_capacity: int,
        generation_config: GenerationConfig,
        prefill_forward_pass_config: DecoderForwardPassConfig,
        *,
        keychain: Keychain,
    ) -> DecodingState:
        batch_size, _ = prompt_token_ids.shape
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        sampling_policy = generation_config.default_policy()
        use_count_penalties = sampling_policy.has_count_penalties
        sampling_policy = sampling_policy.broadcast(batch_size)

        def shard_sampling_leaf(leaf: object) -> object:
            if not isinstance(leaf, jax.Array):
                return leaf
            if leaf.ndim > 0 and leaf.shape[0] == batch_size:
                sharding_axes = (batch_axis, *((None,) * (leaf.ndim - 1)))
            else:
                sharding_axes = (None,) * leaf.ndim
            leaf_sharding = self.sharding_config.make_sharding(sharding_axes)
            return jax.device_put(leaf, leaf_sharding)

        sampling_policy = jax.tree.map(shard_sampling_leaf, sampling_policy)
        if use_count_penalties:
            sampling_policy = call_vmapped(
                lambda policy, prompt_token_ids, prompt_length: policy.with_prompt_token_counts(
                    prompt_token_ids,
                    prompt_length,
                    self.decoder.vocab_size,
                ),
                sampling_policy,
                prompt_token_ids,
                prompt_lengths_without_padding,
            )
        prefill_results = self.prefill_tokens(
            prompt_token_ids,
            state_capacity,
            prompt_lengths_without_padding,
            prefill_forward_pass_config,
            keychain=keychain,
        )
        return DecodingState(
            last_token_logits=prefill_results.last_token_logits,
            last_token_indices=prefill_results.last_token_indices,
            state=prefill_results.state,
            stop_flags=jax.device_put(
                jnp.zeros(batch_size, dtype=jnp.bool_),
                self.sharding_config.make_sharding((batch_axis,)),
            ),
            sampling_policy=sampling_policy,
        )

    @eqx.filter_jit
    def decode_tokens(
        self,
        decoding_state: DecodingState,
        sampling_keys: Key[Array, "steps batch"],
        decoding_keys: Key[Array, "steps ..."],
        stop_token_ids: tuple[int, ...],
        decode_forward_pass_config: DecoderForwardPassConfig,
        num_top_logits_to_return: int | None = None,
        *,
        keychain: Keychain,
    ) -> tuple[DecodingState, GenerationStepResults]:
        stop_token_id_array = jax.device_put(
            jnp.asarray(stop_token_ids, dtype=jnp.int32),
            self.sharding_config.make_sharding((None,)),
        )
        stopped_token_ids = jnp.zeros_like(decoding_state.last_token_indices)

        def sample_token(
            logits: Float[Array, " vocabulary"],
            sample_key: Key[Array, ""],
        ) -> Int[Array, ""]:
            return jax.random.categorical(sample_key, logits)

        def loop_iteration(
            state: DecodingState,
            step_keys: tuple[Key[Array, " batch"], Key[Array, "..."]],
        ) -> tuple[DecodingState, GenerationStepResults]:
            sampling_keys, decoding_key = step_keys
            processed_logits = call_vmapped(
                lambda policy, logits: policy.process_logits(logits),
                state.sampling_policy,
                state.last_token_logits.astype(jnp.float32),
            )
            next_token_ids = call_vmapped(sample_token, processed_logits, sampling_keys)
            next_token_ids = jnp.where(state.stop_flags, stopped_token_ids, next_token_ids)
            next_sampling_policy = call_vmapped(
                lambda policy, token_id, should_count: policy.with_next_token_count(token_id, should_count),
                state.sampling_policy,
                next_token_ids,
                jnp.logical_not(state.stop_flags),
            )

            if num_top_logits_to_return is None:
                top_k_token_ids = None
                top_k_token_logits = None
            else:
                top_k_token_logits, top_k_token_ids = jax.lax.top_k(processed_logits, num_top_logits_to_return)

            next_token_indices = state.last_token_indices + 1
            next_stop_flags = state.stop_flags | jnp.any(
                next_token_ids[:, None] == stop_token_id_array[None, :],
                axis=-1,
            )
            decoder_result = self.decoder(
                token_ids=next_token_ids[:, None],
                token_positions=next_token_indices[:, None],
                state=state.state,
                return_updated_state=True,
                forward_pass_config=decode_forward_pass_config,
                keychain=Keychain(
                    vmapped_keys=decoding_key,
                    batch_key=keychain.batch_key,
                    sharding_config=keychain.sharding_config,
                ),
            )
            assert decoder_result.updated_state is not None

            return (
                DecodingState(
                    last_token_logits=decoder_result.logits[:, 0, :].astype(jnp.float32),
                    last_token_indices=next_token_indices,
                    state=decoder_result.updated_state,
                    stop_flags=next_stop_flags,
                    sampling_policy=next_sampling_policy,
                ),
                GenerationStepResults(
                    token_ids=next_token_ids,
                    top_k_token_ids=top_k_token_ids,
                    top_k_token_logits=top_k_token_logits,
                ),
            )

        return jax.lax.scan(loop_iteration, decoding_state, (sampling_keys, decoding_keys))

    def reply(
        self,
        messages: Iterable[Message],
        generation_config: GenerationConfig | None = None,
        max_output_length: int = 8192,
        prefill_forward_pass_config: DecoderForwardPassConfig | None = None,
        decode_forward_pass_config: DecoderForwardPassConfig | None = None,
        *,
        reasoning_effort: ReasoningEffort | None = None,
        keychain: Keychain,
    ) -> AssistantMessage:
        generation_config = self.config.generation_config.override_with(generation_config or GenerationConfig())
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        prompt = self.token_codec.render_request(messages, reasoning_effort=reasoning_effort)
        token_ids = jax.device_put(
            jnp.asarray(
                self.token_codec.encode_text(prompt),
                dtype=jnp.int32,
            )[None, :],
            self.sharding_config.make_sharding((batch_axis, None)),
        )
        response_ids = self.generate_tokens(
            token_ids,
            generation_config=generation_config,
            max_output_length=max_output_length,
            prefill_forward_pass_config=prefill_forward_pass_config,
            decode_forward_pass_config=decode_forward_pass_config,
            keychain=keychain,
        ).token_ids[0]
        return self.token_codec.parse_response(
            self.token_codec.decode_tokens(generation_config.trim_stop_tokens(response_ids.tolist())), prompt=prompt
        )

    def stream_tokens(
        self,
        prompt_token_ids: Int[Array, " prompt_tokens"],
        generation_config: GenerationConfig | None = None,
        max_output_length: int = 8192,
        prefill_forward_pass_config: DecoderForwardPassConfig | None = None,
        decode_forward_pass_config: DecoderForwardPassConfig | None = None,
        *,
        tokens_per_dispatch: int = 16,
        keychain: Keychain,
    ) -> Iterable[Int[Array, ""]]:
        if max_output_length < 1:
            raise ValueError("max_output_length must be at least 1.")
        if tokens_per_dispatch < 1:
            raise ValueError("tokens_per_dispatch must be at least 1.")
        if prefill_forward_pass_config is None:
            prefill_forward_pass_config = DecoderForwardPassConfig.for_inference()
        if decode_forward_pass_config is None:
            decode_forward_pass_config = DecoderForwardPassConfig.for_inference(ForwardPassMode.SINGLE_TOKEN)

        generation_config = self.config.generation_config.override_with(generation_config or GenerationConfig())

        (input_length,) = prompt_token_ids.shape
        padded_input_length = next(
            (length for length in _COMPILED_PROMPT_LENGTHS if length >= input_length),
            None,
        )
        if padded_input_length is None:
            raise ValueError(f"Input sequence length {input_length} exceeds largest compiled prompt bucket.")

        padded_token_ids = jnp.zeros((padded_input_length,), dtype=prompt_token_ids.dtype)
        padded_token_ids = padded_token_ids.at[:input_length].set(prompt_token_ids)
        batch_axis = self.sharding_config.resolve_axis(LogicalAxis.BATCH)
        batched_token_ids = jax.device_put(
            padded_token_ids[None, :],
            self.sharding_config.make_sharding((batch_axis, None)),
        )
        length_without_padding = jax.device_put(
            jnp.asarray([input_length], dtype=jnp.int32),
            self.sharding_config.make_sharding((batch_axis,)),
        )

        num_decoding_steps = math.ceil(max_output_length / tokens_per_dispatch) * tokens_per_dispatch
        prefill_keychain, sampling_keychain, decoding_keychain = keychain.split(3)
        decoding_state = self.start_decoding(
            batched_token_ids,
            length_without_padding,
            padded_input_length + num_decoding_steps + 1,
            generation_config,
            prefill_forward_pass_config,
            keychain=prefill_keychain,
        )
        sampling_keys = jax.device_put(
            sampling_keychain.rolling_broadcast(
                (num_decoding_steps, 1),
                mode=KeychainBroadcastMode.PREFIX,
            ).vmapped_keys,
            self.sharding_config.make_sharding((None, batch_axis)),
        )
        decoding_keys = decoding_keychain.rolling_broadcast(
            (num_decoding_steps, *decoding_keychain.vmapped_keys.shape),
            mode=KeychainBroadcastMode.PREFIX,
        ).vmapped_keys
        for chunk_start in range(0, max_output_length, tokens_per_dispatch):
            chunk = slice(chunk_start, chunk_start + tokens_per_dispatch)
            decoding_state, generated = self.decode_tokens(
                decoding_state,
                sampling_keys[chunk],
                decoding_keys[chunk],
                generation_config.stop_token_ids,
                decode_forward_pass_config,
                keychain=decoding_keychain,
            )
            for token_id in generated.token_ids[: max_output_length - chunk_start, 0]:
                yield token_id
                if int(token_id.item()) in generation_config.stop_token_ids:
                    return

    def stream_text(
        self,
        prompt: str,
        generation_config: GenerationConfig | None = None,
        max_output_length: int = 8192,
        prefill_forward_pass_config: DecoderForwardPassConfig | None = None,
        decode_forward_pass_config: DecoderForwardPassConfig | None = None,
        *,
        keychain: Keychain,
    ) -> Iterable[str]:
        generation_config = self.config.generation_config.override_with(generation_config or GenerationConfig())
        token_ids = jnp.asarray(self.token_codec.encode_text(prompt), dtype=jnp.int32)
        response_token_ids: list[int] = []
        current_text = ""
        emitted_length = 0
        for token_id in self.stream_tokens(
            token_ids,
            generation_config=generation_config,
            max_output_length=max_output_length,
            prefill_forward_pass_config=prefill_forward_pass_config,
            decode_forward_pass_config=decode_forward_pass_config,
            keychain=keychain,
        ):
            token = int(token_id.item())
            if token in generation_config.stop_token_ids:
                break
            response_token_ids.append(token)
            current_text = self.token_codec.decode_tokens(response_token_ids)
            if current_text.endswith("\ufffd"):
                continue
            yield current_text[emitted_length:]
            emitted_length = len(current_text)
        if emitted_length < len(current_text):
            yield current_text[emitted_length:]
