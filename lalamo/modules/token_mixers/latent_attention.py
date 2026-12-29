from dataclasses import dataclass

from einops import rearrange, repeat
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.utils import call_vmapped
from lalamo.weight_matrix import MatmulConfig

__all__ = ["LatentAttentionProjection", "LatentAttentionProjectionConfig", "rotary_first"]


def split_rotary_pairs(channels: Float[Array, "*dims channels"]) -> Float[Array, "*dims channels"]:
    return rearrange(channels, "... (pairs components) -> ... (components pairs)", components=2)


def rotary_first(heads: Float[Array, "*dims channels"], rope_dim: int) -> Float[Array, "*dims channels"]:
    plain, rotary = jnp.split(heads, [heads.shape[-1] - rope_dim], axis=-1)
    return jnp.concatenate([split_rotary_pairs(rotary), plain], axis=-1)


@dataclass(frozen=True)
class LatentAttentionProjectionConfig(LalamoConfig):
    query_rank: int
    key_value_rank: int
    rope_dim: int
    norm_config: NormalizationConfig
    linear_config: LinearConfig

    def init(
        self, initializer: Initializer, num_heads: int, head_dim: int, indexer_query_dim: int
    ) -> "LatentAttentionProjection":
        query_dims = (num_heads * head_dim,)
        if indexer_query_dim:
            query_dims = (*query_dims, indexer_query_dim)
        key_value_dim = num_heads * (2 * head_dim - self.rope_dim)
        return LatentAttentionProjection(
            config=self,
            sharding_config=initializer.sharding_config,
            query_norm=self.norm_config.init(initializer, self.query_rank),
            key_value_norm=self.norm_config.init(initializer, self.key_value_rank),
            query_projection=self.linear_config.init(initializer, self.query_rank, query_dims, has_biases=False),
            key_value_projection=self.linear_config.init(
                initializer, self.key_value_rank, (key_value_dim,), has_biases=False
            ),
        )


class LatentAttentionProjection(LalamoModule[LatentAttentionProjectionConfig]):
    query_norm: Normalization
    key_value_norm: Normalization
    query_projection: Linear
    key_value_projection: Linear

    def __call__(
        self,
        projections: tuple[Float[Array, "tokens _"], ...],
        num_heads: int,
        forward_pass_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "tokens _"], ...]:
        query_latent, key_value_latent, rotary_keys, *indexer_keys = projections
        query_keychain, key_value_keychain = keychain.split()
        queries, *indexer_queries = call_vmapped(
            self.query_projection,
            call_vmapped(self.query_norm, query_latent),
            forward_pass_config=forward_pass_config,
            keychain=query_keychain,
        )
        queries = rearrange(queries, "tokens (heads head_channels) -> tokens heads head_channels", heads=num_heads)
        queries = rotary_first(queries, self.config.rope_dim)
        (keys_values,) = call_vmapped(
            self.key_value_projection,
            call_vmapped(self.key_value_norm, key_value_latent),
            forward_pass_config=forward_pass_config,
            keychain=key_value_keychain,
        )
        keys_values = rearrange(keys_values, "tokens (heads channels) -> tokens heads channels", heads=num_heads)
        *_, head_dim = queries.shape
        keys, values = jnp.split(keys_values, [head_dim - self.config.rope_dim], axis=-1)
        shared_keys = repeat(
            split_rotary_pairs(rotary_keys), "tokens channels -> tokens heads channels", heads=num_heads
        )
        projected = (
            rearrange(queries, "tokens heads head_channels -> tokens (heads head_channels)"),
            rearrange(
                jnp.concatenate([shared_keys, keys], axis=-1),
                "tokens heads head_channels -> tokens (heads head_channels)",
            ),
            rearrange(values, "tokens heads head_channels -> tokens (heads head_channels)"),
        )
        if indexer_keys:
            projected = (*projected, jnp.concatenate([*indexer_queries, *indexer_keys], axis=-1))
        return projected
