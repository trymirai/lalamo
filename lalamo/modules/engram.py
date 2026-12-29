import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array, DTypeLike, Float, Int, UInt32

from lalamo.exportable import Exportable, ExportResults
from lalamo.initializer import Initializer
from lalamo.module import Keychain, LogicalAxis, field
from lalamo.weight_matrix import EmbeddingMatrix

from .hyper_connection import HyperConnectionConfig
from .linear import Linear, LinearConfig
from .ngram_injection import ngram_bucket_ids, ngram_table_for_export
from .normalization import Normalization, NormalizationConfig
from .residual import ResidualConfig, normalize_streams
from .stream_ops import StreamOpBase, StreamOpConfig, StreamOpContext
from .token_mixer import StateLayerBase
from .utils import call_vmapped_twice, gather_suffix_tokens

__all__ = ["Engram", "EngramConfig", "EngramState"]


class EngramState(StateLayerBase):
    token_history: Int[Array, "*batch context_tokens"]


@dataclass(frozen=True)
class EngramConfig(StreamOpConfig):
    token_vocab_size: int
    pad_token_id: int
    ngram_size: int
    heads_per_ngram: int
    head_vocab_sizes: tuple[int, ...]
    head_dim: int
    linear_config: LinearConfig
    norm_config: NormalizationConfig

    def __post_init__(self) -> None:
        if not 0 <= self.pad_token_id < self.token_vocab_size:
            raise ValueError(f"pad_token_id {self.pad_token_id} is outside the vocabulary.")
        if self.ngram_size < 2 or len(self.head_vocab_sizes) != (self.ngram_size - 1) * self.heads_per_ngram:
            raise ValueError("Expected one vocabulary size per head for each n-gram order starting at 2.")
        if min(self.head_vocab_sizes) < 2 or sum(self.head_vocab_sizes) >= 2**31:
            raise ValueError("N-gram vocabularies need at least two rows each and must fit int32 indices.")

    @property
    def is_token_local(self) -> bool:
        return False

    @property
    def is_stateful(self) -> bool:
        return True

    def init(self, initializer: Initializer, residual_config: ResidualConfig, model_dim: int) -> "Engram":
        if not isinstance(residual_config, HyperConnectionConfig):
            raise TypeError("Engram requires hyper-connections.")
        streams = residual_config.stream_count
        heads = len(self.head_vocab_sizes)
        return Engram(
            config=self,
            sharding_config=initializer.sharding_config,
            token_map=initializer.zeros((self.token_vocab_size,), dtype=jnp.uint32),
            multipliers=initializer.zeros((self.ngram_size, 2), dtype=jnp.uint32),
            ngram_embedding=initializer.embedding_matrix(sum(self.head_vocab_sizes), self.head_dim),
            lookup_norm=self.norm_config.init_mixture(initializer, heads, self.head_dim),
            key_value_projection=self.linear_config.init(
                initializer, heads * self.head_dim, (streams * model_dim, model_dim), has_biases=True
            ),
            key_norm=self.norm_config.init_mixture(initializer, streams, model_dim),
            query_norm=self.norm_config.init_mixture(initializer, streams, model_dim),
            value_norm=self.norm_config.init(initializer, model_dim),
            stream_scales=initializer.zeros((streams, model_dim)),
        )


class Engram(StreamOpBase[EngramConfig, Float[Array, "batch tokens streams channels"], EngramState]):
    token_map: UInt32[Array, " vocab"] = field(trainable=False)
    # One 64-bit factor per position in the n-gram, as low and high 32-bit limbs.
    multipliers: UInt32[Array, "ngram_size 2"] = field(trainable=False)
    ngram_embedding: EmbeddingMatrix
    lookup_norm: Normalization
    key_value_projection: Linear
    key_norm: Normalization
    query_norm: Normalization
    value_norm: Normalization
    stream_scales: Float[Array, "streams channels"]

    def export(self) -> ExportResults:
        return Exportable.export(replace(self, ngram_embedding=ngram_table_for_export(self.ngram_embedding)))

    def init_static_state(self, capacity: int, dtype: DTypeLike) -> EngramState:  # noqa: ARG002
        return EngramState(jnp.full((self.config.ngram_size - 1,), self.config.pad_token_id, dtype=jnp.int32))

    def __call__(
        self,
        stream: Float[Array, "batch tokens streams channels"],
        context: StreamOpContext,
        state: EngramState | None,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "batch tokens streams channels"], EngramState]:
        if context.token_ids is None:
            raise ValueError("Engram requires token_ids.")
        batch, tokens, streams, channels = stream.shape
        history_size = self.config.ngram_size - 1
        if state is None:
            state = EngramState(jnp.full((batch, history_size), self.config.pad_token_id, dtype=jnp.int32))
        history = jnp.concatenate([state.token_history, context.token_ids], axis=1)
        lengths = context.lengths_without_padding
        if lengths is not None:
            lengths = lengths + history_size
        updated = gather_suffix_tokens(history, lengths, history_size, self.sharding_config)
        hash_ids = self.token_map[history]
        products = []
        for shift, (low, high) in enumerate(self.multipliers):
            ids = hash_ids[:, history_size - shift : history_size - shift + tokens]
            products.append(jnp.stack([ids * low, jax.lax.mulhi(ids, low) + ids * high], axis=-1))
        indices = ngram_bucket_ids(products, 32, self.config.head_vocab_sizes, self.config.heads_per_ngram)
        embedding_key, projection_key = keychain.split()
        rows = self.ngram_embedding.lookup_embedding(indices, dtype=stream.dtype, keychain=embedding_key)
        embeddings = rearrange(
            normalize_streams(self.lookup_norm, rows), "batch tokens heads width -> batch tokens (heads width)"
        )
        keys, values = call_vmapped_twice(
            self.key_value_projection,
            embeddings,
            keychain=projection_key,
            added_sharding_axes=(self.sharding_config.resolve_axis(LogicalAxis.BATCH), None),
        )
        keys = rearrange(keys, "batch tokens (streams channels) -> batch tokens streams channels", streams=streams)
        keys = normalize_streams(self.key_norm, keys)
        queries = normalize_streams(self.query_norm, stream)
        dot = jnp.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(channels)
        gates = jax.nn.sigmoid(jnp.sign(dot) * jnp.sqrt(jnp.maximum(jnp.abs(dot), 1e-6)))
        signal = call_vmapped_twice(self.value_norm, values.astype(jnp.float32))
        update = (gates.astype(jnp.float32) + self.stream_scales.astype(jnp.float32)) * signal[:, :, None]
        live = context.token_ids != self.config.pad_token_id
        return stream + jnp.where(live[..., None, None], update, 0).astype(stream.dtype), EngramState(updated)
