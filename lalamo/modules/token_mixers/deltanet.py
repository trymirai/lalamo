from dataclasses import dataclass, field

import einops
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, Int

from lalamo.initializer import Initializer
from lalamo.kernels.deltanet import deltanet_recurrent_scan
from lalamo.kernels.mosaic import supports_mosaic_gpu
from lalamo.module import Keychain
from lalamo.modules.activations import Activation, SiLU
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.rope import PositionalEmbeddings
from lalamo.modules.token_mixer import (
    MixerForwardPassConfig,
    PositionalEmbeddingSelector,
    TokenMixerBase,
    TokenMixerConfig,
    TokenMixerResult,
)
from lalamo.modules.token_mixers.convolutions import ConvPrecision
from lalamo.modules.utils import call_vmapped, call_vmapped_twice

from .chunked_delta import chunk_delta_forward
from .convolutions import SeparableCausalConv, SeparableCausalConvConfig
from .ssm_state import SSMStateLayer

__all__ = [
    "DeltaNet",
    "DeltaNetConfig",
]


@dataclass(frozen=True)
class DeltaNetConfig(TokenMixerConfig):
    in_proj_config: LinearConfig
    conv_config: SeparableCausalConvConfig
    out_proj_config: LinearConfig
    norm_config: NormalizationConfig

    num_heads: int
    num_groups: int
    head_dim: int
    value_head_dim: int
    kernel_size: int
    output_gate: Activation = field(default_factory=SiLU)
    updates_per_token: int = 1
    gate_before_per_head_norm: bool = False

    def __post_init__(self) -> None:
        if self.updates_per_token < 1:
            raise ValueError(f"DeltaNet requires at least one update per token, got {self.updates_per_token}.")

    def init(
        self,
        initializer: Initializer,
        model_dim: int,
    ) -> "DeltaNet":
        key_dim = self.num_groups * self.head_dim
        value_dim = self.num_heads * self.value_head_dim
        qkv_dims = (key_dim, key_dim * self.updates_per_token, value_dim * self.updates_per_token)
        in_proj = self.in_proj_config.init(
            initializer,
            input_dim=model_dim,
            output_dims=(*qkv_dims, value_dim, self.num_heads * self.updates_per_token, self.num_heads),
            has_biases=False,
        )
        conv = self.conv_config.init(initializer, sum(qkv_dims), self.kernel_size)
        out_proj = self.out_proj_config.init(
            initializer,
            input_dim=value_dim,
            output_dims=(model_dim,),
            has_biases=False,
        )
        if self.gate_before_per_head_norm:
            norm = self.norm_config.init_mixture(initializer, self.num_heads, self.value_head_dim)
        else:
            norm = self.norm_config.init(initializer, self.value_head_dim)
        dt_bias = initializer.zeros((self.num_heads,), dtype=jnp.float32)
        a_log = initializer.zeros((self.num_heads,), dtype=jnp.float32)
        return DeltaNet(
            config=self,
            sharding_config=initializer.sharding_config,
            in_proj=in_proj,
            conv=conv,
            out_proj=out_proj,
            norm=norm,
            dt_bias=dt_bias,
            a_log=a_log,
        )


class DeltaNet(TokenMixerBase[DeltaNetConfig, SSMStateLayer, Float[Array, "suffix_tokens channels"]]):
    in_proj: Linear
    conv: SeparableCausalConv
    out_proj: Linear
    norm: Normalization
    dt_bias: Float[Array, " heads"]
    a_log: Float[Array, " heads"]

    @property
    def model_dim(self) -> int:
        return self.in_proj.input_dim

    @property
    def positional_embedding_selector(self) -> PositionalEmbeddingSelector:
        return PositionalEmbeddingSelector.NONE

    @property
    def num_heads(self) -> int:
        return self.config.num_heads

    @property
    def num_groups(self) -> int:
        return self.config.num_groups

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def value_head_dim(self) -> int:
        return self.config.value_head_dim

    @property
    def conv_dim(self) -> int:
        return self.conv.input_dim

    def _chunked_scan(
        self,
        queries: Float[Array, "tokens heads key_channels"],
        keys: Float[Array, "tokens heads key_channels"],
        values: Float[Array, "tokens heads value_channels"],
        decay_factor: Float[Array, "tokens heads"],
        beta: Float[Array, "tokens heads"],
        initial_state: Float[Array, "heads value_channels key_channels"],
        num_steps: Int[Array, ""] | int,
        forward_pass_config: MixerForwardPassConfig,
    ) -> tuple[
        Float[Array, "tokens heads value_channels"],
        Float[Array, "heads value_channels key_channels"],
    ]:
        chunk_size = forward_pass_config.ssm_chunk_size
        min_tail_size_to_chunk = forward_pass_config.ssm_min_tail_size_to_chunk
        num_tokens, _, _ = queries.shape
        num_steps_arr = jnp.asarray(num_steps, dtype=jnp.int32)
        state_dtype = initial_state.dtype

        remainder = num_tokens % chunk_size
        has_short_tail = 0 < remainder < min_tail_size_to_chunk
        num_chunked_tokens = num_tokens - remainder if has_short_tail else num_tokens

        # Short Mosaic scans keep the state in registers and avoid the chunked triangular solves.
        if min_tail_size_to_chunk > 0 and num_tokens <= 512 and supports_mosaic_gpu(self.sharding_config.mesh, 9):
            num_chunked_tokens = 0

        tail_queries = queries[num_chunked_tokens:]
        tail_keys = keys[num_chunked_tokens:]
        tail_values = values[num_chunked_tokens:]
        tail_decay = decay_factor[num_chunked_tokens:]
        tail_beta = beta[num_chunked_tokens:]
        if num_chunked_tokens == 0:
            return deltanet_recurrent_scan(
                tail_queries,
                tail_keys,
                tail_values,
                tail_decay,
                tail_beta,
                initial_state,
                num_steps_arr,
            )

        if has_short_tail:
            queries = queries[:num_chunked_tokens]
            keys = keys[:num_chunked_tokens]
            values = values[:num_chunked_tokens]
            decay_factor = decay_factor[:num_chunked_tokens]
            beta = beta[:num_chunked_tokens]

        pad_len = (chunk_size - num_chunked_tokens % chunk_size) % chunk_size if num_chunked_tokens > 0 else 0
        if pad_len > 0:
            queries = jnp.pad(queries, ((0, pad_len), (0, 0), (0, 0)))
            keys = jnp.pad(keys, ((0, pad_len), (0, 0), (0, 0)))
            values = jnp.pad(values, ((0, pad_len), (0, 0), (0, 0)))
            decay_factor = jnp.pad(decay_factor, ((0, pad_len), (0, 0)))
            beta = jnp.pad(beta, ((0, pad_len), (0, 0)))

        padded_len, _, _ = queries.shape
        valid_mask = (jnp.arange(padded_len) < num_steps_arr).astype(state_dtype)
        keys = keys * valid_mask[:, None, None]
        values = values * valid_mask[:, None, None]
        beta = beta * valid_mask[:, None]
        decay_factor = decay_factor * valid_mask[:, None]

        num_chunks = padded_len // chunk_size
        queries_c = queries.reshape(num_chunks, chunk_size, self.num_heads, self.head_dim)
        keys_c = keys.reshape(num_chunks, chunk_size, self.num_heads, self.head_dim)
        values_c = values.reshape(num_chunks, chunk_size, self.num_heads, self.value_head_dim)
        decay_c = decay_factor.reshape(num_chunks, chunk_size, self.num_heads)
        beta_c = beta.reshape(num_chunks, chunk_size, self.num_heads)

        chunk_results = chunk_delta_forward(
            queries=queries_c,
            keys=keys_c,
            values=values_c,
            decay_factor=decay_c,
            beta=beta_c,
        )

        def _inter_chunk_step(
            actual_state: Float[Array, "heads value_channels key_channels"],
            chunk_data: tuple[
                Float[Array, "heads value_channels key_channels"],
                Float[Array, "heads key_channels key_channels"],
            ],
        ) -> tuple[
            Float[Array, "heads value_channels key_channels"],
            Float[Array, "heads value_channels key_channels"],
        ]:
            local_end, prop_matrix = chunk_data
            next_state = local_end + einops.einsum(
                actual_state,
                prop_matrix,
                "heads value_channels key_channels_in,"
                " heads key_channels_in key_channels_out"
                " -> heads value_channels key_channels_out",
            )
            return next_state, actual_state

        final_state, chunk_initials = jax.lax.scan(
            _inter_chunk_step,
            initial_state,
            (chunk_results.end_state, chunk_results.end_prop),
        )

        corrections = einops.einsum(
            chunk_initials,
            chunk_results.correction_vecs,
            "chunk heads value_channels key_channels,"
            " chunk time heads key_channels"
            " -> chunk time heads value_channels",
        )
        outputs = chunk_results.chunk_outputs + corrections
        outputs = outputs.reshape(padded_len, self.num_heads, self.value_head_dim)[:num_chunked_tokens]

        if has_short_tail:
            tail_num_steps = jnp.clip(num_steps_arr - num_chunked_tokens, 0, remainder)
            tail_outputs, final_state = deltanet_recurrent_scan(
                tail_queries,
                tail_keys,
                tail_values,
                tail_decay,
                tail_beta,
                final_state,
                tail_num_steps,
            )
            outputs = jnp.concatenate([outputs, tail_outputs], axis=0)

        return outputs, final_state

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, "suffix_tokens channels"],
        positional_embeddings: PositionalEmbeddings | None,
        state: SSMStateLayer | None = None,
        return_updated_state: bool = False,
        length_without_padding: Int[Array, ""] | int | None = None,
        forward_pass_config: MixerForwardPassConfig = MixerForwardPassConfig(),
        attention_parent_indices: Int[Array, " suffix_tokens"] | None = None,
        reuse_cache: bool = False,
        *,
        keychain: Keychain,
    ) -> TokenMixerResult[SSMStateLayer]:
        if positional_embeddings is not None:
            raise ValueError("Positional embeddings are not supported for DeltaNet.")
        if attention_parent_indices is not None:
            raise ValueError("Attention parent indices are not supported for DeltaNet.")
        if reuse_cache:
            raise ValueError("KV cache sharing is not supported for DeltaNet.")

        in_keychain, out_keychain = keychain.split()
        num_tokens, *_ = inputs.shape
        projections = call_vmapped(
            self.in_proj,
            inputs,
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=in_keychain,
        )
        proj_query, proj_key, proj_value, gate, beta_logits, decay_input = projections
        assert proj_query.shape[0] == num_tokens

        mixed_qkv = jnp.concatenate([proj_query, proj_key, proj_value], axis=-1)
        beta = jax.nn.sigmoid(beta_logits.astype(jnp.float32))

        if state is None:
            state = self.init_static_state(num_tokens, inputs.dtype)
        conv_output, updated_conv_state = self.conv(
            mixed_qkv,
            length_without_padding,
            state.conv_state,
            return_updated_state,
            precision=ConvPrecision.MATCH_WEIGHTS,
        )
        conv_output = jax.nn.silu(conv_output).astype(mixed_qkv.dtype)
        assert conv_output.shape[0] == num_tokens
        decay_input = decay_input.astype(jnp.float32)

        updates = self.config.updates_per_token
        query, key, value = jnp.split(conv_output, Linear.get_split_points(self.in_proj.output_dims[:3]), axis=-1)

        query = query.reshape(num_tokens, self.config.num_groups, self.config.head_dim).astype(jnp.float32)
        layout = "tokens (heads updates channels) -> (tokens updates) heads channels"
        key = einops.rearrange(key, layout, heads=self.num_groups, updates=updates).astype(jnp.float32)
        value = einops.rearrange(value, layout, heads=self.num_heads, updates=updates).astype(jnp.float32)
        beta = einops.rearrange(beta, "tokens (heads updates) -> (tokens updates) heads", updates=updates)

        # since we work with exponentials, we (possibly?) uplift dtype to make sure numbers are nice
        decay_factor = -jnp.exp(self.a_log.astype(jnp.float32)) * jax.nn.softplus(
            decay_input + self.dt_bias.astype(jnp.float32),
        )

        repeat_factor = self.config.num_heads // self.config.num_groups
        if repeat_factor > 1:
            query = jnp.repeat(query, repeat_factor, axis=1)
            key = jnp.repeat(key, repeat_factor, axis=1)

        eps = jnp.array(1e-6, dtype=query.dtype)
        scale = jnp.array(self.config.head_dim**-0.5, dtype=query.dtype)
        query = query * jax.lax.rsqrt((query * query).sum(axis=-1, keepdims=True) + eps)
        key = key * jax.lax.rsqrt((key * key).sum(axis=-1, keepdims=True) + eps)
        query = query * scale
        if updates > 1:
            # The state decays once, before the first update, and is read once, after the last.
            query = jnp.zeros_like(key).at[updates - 1 :: updates].set(query)
            decay_factor = jnp.zeros_like(beta).at[::updates].set(decay_factor)

        if length_without_padding is None:
            length_without_padding = num_tokens

        length_without_padding = jnp.asarray(length_without_padding, dtype=jnp.int32)
        length_without_padding = jnp.clip(length_without_padding, 0, num_tokens)

        # Reduced precision can round the fp32 state even for fully masked chunks.
        with jax.default_matmul_precision("highest"):
            core_attn_out, final_state = self._chunked_scan(
                query,
                key,
                value,
                decay_factor,
                beta,
                state.ssm_state,
                length_without_padding * updates,
                forward_pass_config,
            )
        core_attn_out = core_attn_out[updates - 1 :: updates]
        gate = self.config.output_gate(gate.astype(jnp.float32)).reshape(core_attn_out.shape)
        if self.config.gate_before_per_head_norm:
            core_attn_out = call_vmapped_twice(
                Normalization.__call__, self.norm, core_attn_out * gate, in_axes=((None, 0), (0, 0))
            ).astype(mixed_qkv.dtype)
        else:
            normed = call_vmapped_twice(self.norm, core_attn_out.astype(mixed_qkv.dtype))
            core_attn_out = normed * gate.astype(normed.dtype)
        core_attn_out = core_attn_out.reshape(num_tokens, -1)

        (outputs,) = call_vmapped(
            self.out_proj,
            core_attn_out,
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=out_keychain,
        )

        if return_updated_state:
            assert updated_conv_state is not None
            updated_state = SSMStateLayer(updated_conv_state, final_state)
        else:
            updated_state = None

        return TokenMixerResult(outputs.astype(inputs.dtype), updated_state)

    def init_static_state(self, capacity: int, dtype: DTypeLike) -> SSMStateLayer:  # noqa: ARG002
        state = SSMStateLayer.init(
            self.config.kernel_size,
            self.conv_dim,
            (self.config.num_heads, self.config.value_head_dim, self.config.head_dim),
        )
        return jax.tree.map(
            lambda array: jax.device_put(array, self.sharding_config.make_sharding((None,) * array.ndim)),
            state,
        )
