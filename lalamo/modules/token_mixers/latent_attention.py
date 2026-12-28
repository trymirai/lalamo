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


def rotary_first(heads: Float[Array, "*dims channels"], rope_dim: int) -> Float[Array, "*dims channels"]:
    plain, rotary = jnp.split(heads, [heads.shape[-1] - rope_dim], axis=-1)
    split_half = rearrange(rotary, "... (pairs components) -> ... (components pairs)", components=2)
    return jnp.concatenate([split_half, plain], axis=-1)


@dataclass(frozen=True)
class LatentAttentionProjectionConfig(LalamoConfig):
    query_rank: int
    key_value_rank: int
    rope_dim: int
    norm_config: NormalizationConfig

    def init(
        self, initializer: Initializer, linear: LinearConfig, heads: int, head_dim: int
    ) -> "LatentAttentionProjection":
        return LatentAttentionProjection(
            config=self,
            sharding_config=initializer.sharding_config,
            query_norm=self.norm_config.init(initializer, self.query_rank),
            key_value_norm=self.norm_config.init(initializer, self.key_value_rank),
            query=linear.init(initializer, self.query_rank, (heads * head_dim,), has_biases=False),
            key_value=linear.init(
                initializer, self.key_value_rank, (heads * (2 * head_dim - self.rope_dim),), has_biases=False
            ),
        )


class LatentAttentionProjection(LalamoModule[LatentAttentionProjectionConfig]):
    query_norm: Normalization
    key_value_norm: Normalization
    query: Linear
    key_value: Linear

    def __call__(
        self,
        projections: tuple[Float[Array, "tokens _"], ...],
        num_heads: int,
        head_dim: int,
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "tokens _"], ...]:
        query, key_value, rotary_key, *gate = projections
        query_keychain, key_value_keychain = keychain.split()
        query_latent = call_vmapped(self.query_norm, query)
        (queries,) = call_vmapped(self.query, query_latent, forward_pass_config=matmul_config, keychain=query_keychain)
        queries = rearrange(queries, "tokens (heads head_channels) -> tokens heads head_channels", heads=num_heads)
        queries = rotary_first(queries, self.config.rope_dim)
        (expanded,) = call_vmapped(
            self.key_value,
            call_vmapped(self.key_value_norm, key_value),
            forward_pass_config=matmul_config,
            keychain=key_value_keychain,
        )
        expanded = rearrange(expanded, "tokens (heads channels) -> tokens heads channels", heads=num_heads)
        keys, values = jnp.split(expanded, [head_dim - self.config.rope_dim], axis=-1)
        shared = repeat(rotary_key, "tokens rotary -> tokens heads rotary", heads=num_heads)
        keys = rotary_first(jnp.concatenate([keys, shared], axis=-1), self.config.rope_dim)
        return (
            rearrange(queries, "tokens heads head_channels -> tokens (heads head_channels)"),
            rearrange(keys, "tokens heads head_channels -> tokens (heads head_channels)"),
            rearrange(values, "tokens heads head_channels -> tokens (heads head_channels)"),
            query_latent,
            *gate,
        )
