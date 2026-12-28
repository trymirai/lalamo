import equinox as eqx
from einops import rearrange, repeat
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.module import Keychain
from lalamo.modules.linear import Linear
from lalamo.modules.normalization import Normalization
from lalamo.modules.utils import call_vmapped
from lalamo.weight_matrix import MatmulConfig

__all__ = ["LatentAttentionProjection", "rotary_first"]


def rotary_first(heads: Float[Array, "*dims channels"], rope_dim: int) -> Float[Array, "*dims channels"]:
    plain, rotary = jnp.split(heads, [heads.shape[-1] - rope_dim], axis=-1)
    split_half = rearrange(rotary, "... (pairs components) -> ... (components pairs)", components=2)
    return jnp.concatenate([split_half, plain], axis=-1)


class LatentAttentionProjection(eqx.Module):
    query_norm: Normalization
    key_value_norm: Normalization
    query: Linear
    key_value: Linear

    def __call__(
        self,
        projections: tuple[Float[Array, "tokens _"], ...],
        num_heads: int,
        matmul_config: MatmulConfig,
        *,
        keychain: Keychain,
    ) -> tuple[Float[Array, "tokens _"], ...]:
        query, key_value, rotary_key, *indexer = projections
        _, rope_dim = rotary_key.shape
        query_keychain, key_value_keychain = keychain.split()
        query_latent = call_vmapped(self.query_norm, query)
        (queries,) = call_vmapped(self.query, query_latent, forward_pass_config=matmul_config, keychain=query_keychain)
        queries = rearrange(queries, "tokens (heads head_channels) -> tokens heads head_channels", heads=num_heads)
        queries = rotary_first(queries, rope_dim)
        (expanded,) = call_vmapped(
            self.key_value,
            call_vmapped(self.key_value_norm, key_value),
            forward_pass_config=matmul_config,
            keychain=key_value_keychain,
        )
        expanded = rearrange(expanded, "tokens (heads channels) -> tokens heads channels", heads=num_heads)
        keys, values = jnp.split(expanded, [queries.shape[-1] - rope_dim], axis=-1)
        shared = repeat(rotary_key, "tokens rotary -> tokens heads rotary", heads=num_heads)
        keys = rotary_first(jnp.concatenate([keys, shared], axis=-1), rope_dim)
        return (
            rearrange(queries, "tokens heads head_channels -> tokens (heads head_channels)"),
            rearrange(keys, "tokens heads head_channels -> tokens (heads head_channels)"),
            rearrange(values, "tokens heads head_channels -> tokens (heads head_channels)"),
            *(jnp.concatenate([query_latent, projection], axis=-1) for projection in indexer),
        )
