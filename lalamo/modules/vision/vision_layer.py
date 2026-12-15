from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import equinox as eqx
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.exportable import Exportable
from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.mlp import UngatedMLP, UngatedMLPConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.rope import PositionalEmbeddings
from lalamo.modules.token_mixer import MixerForwardPassConfig
from lalamo.modules.token_mixers.attention import Attention, AttentionConfig
from lalamo.modules.utils import call_vmapped

from .image_grid import ImageGrid

__all__ = [
    "VisionLayer",
    "VisionLayerActivationTrace",
    "VisionLayerConfig",
    "VisionLayerResult",
]


class VisionLayerActivationTrace(Exportable, eqx.Module):
    inputs: Float[Array, "tokens channels"]
    pre_attention_norm: Float[Array, "tokens channels"]
    attention: Float[Array, "tokens channels"]
    mlp_inputs: Float[Array, "tokens channels"]
    pre_mlp_norm: Float[Array, "tokens channels"]
    mlp: Float[Array, "tokens channels"]


class VisionLayerResult(Exportable, eqx.Module):
    outputs: Float[Array, "tokens channels"]
    activation_trace: VisionLayerActivationTrace | None


@dataclass(frozen=True)
class VisionLayerConfig(LalamoConfig):
    """Pre-norm transformer block: ``x + attn(norm(x))``, then ``x + mlp(norm(x))``."""

    pre_attention_norm_config: NormalizationConfig
    attention_config: AttentionConfig
    pre_mlp_norm_config: NormalizationConfig
    mlp_config: UngatedMLPConfig
    has_layer_scale: bool

    def __post_init__(self) -> None:
        config = self.attention_config
        if (
            config.is_causal
            or config.num_groups != config.num_heads
            or config.has_gate
            or config.has_sinks
            or config.normalize_values
            or config.is_kv_sharing
            or any(
                value is not None
                for value in (
                    config.query_norm_config,
                    config.key_norm_config,
                    config.scale,
                    config.sliding_window_size,
                    config.logit_soft_cap,
                )
            )
        ):
            raise ValueError("Vision requires plain bidirectional multi-head attention.")

    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int) -> "VisionLayer":
        attention_scale = mlp_scale = None
        if self.has_layer_scale:
            attention_scale = initializer.ones((model_dim,))
            mlp_scale = initializer.ones((model_dim,))
        return VisionLayer(
            attention_scale=attention_scale,
            mlp_scale=mlp_scale,
            config=self,
            sharding_config=initializer.sharding_config,
            pre_attention_norm=self.pre_attention_norm_config.init(initializer, model_dim),
            attention=self.attention_config.init(initializer, model_dim),
            pre_mlp_norm=self.pre_mlp_norm_config.init(initializer, model_dim),
            mlp=self.mlp_config.init(initializer, model_dim, hidden_dim, model_dim),
        )


class VisionLayer(LalamoModule[VisionLayerConfig]):
    pre_attention_norm: Normalization
    attention: Attention
    pre_mlp_norm: Normalization
    mlp: UngatedMLP
    attention_scale: Float[Array, " channels"] | None
    mlp_scale: Float[Array, " channels"] | None

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, "tokens channels"],
        positional_embeddings: PositionalEmbeddings,
        grids: Sequence[ImageGrid],
        forward_pass_config: MixerForwardPassConfig,
        *,
        has_class_token: bool = False,
        return_activation_trace: bool = False,
        keychain: Keychain,
    ) -> VisionLayerResult:
        attention_keychain, mlp_keychain = keychain.split()

        pre_attention_norm = call_vmapped(self.pre_attention_norm, inputs)
        frame_bounds = tuple(
            accumulate(
                (grid.patches_per_frame + int(has_class_token) for grid in grids for _ in range(grid.num_frames)),
                initial=0,
            ),
        )
        attention = jnp.concatenate(
            [
                self.attention(
                    pre_attention_norm[start:end],
                    PositionalEmbeddings(
                        cosines=positional_embeddings.cosines[start:end],
                        sines=positional_embeddings.sines[start:end],
                        interleaved=positional_embeddings.interleaved,
                    ),
                    forward_pass_config=forward_pass_config,
                    keychain=frame_keychain,
                ).outputs
                for (start, end), frame_keychain in zip(
                    pairwise(frame_bounds),
                    attention_keychain.split(len(frame_bounds) - 1),
                    strict=True,
                )
            ],
            axis=0,
        )
        if self.attention_scale is not None:
            attention = attention * self.attention_scale
        mlp_inputs = inputs + attention

        pre_mlp_norm = call_vmapped(self.pre_mlp_norm, mlp_inputs)
        mlp = call_vmapped(
            self.mlp,
            pre_mlp_norm,
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=mlp_keychain,
        )
        if self.mlp_scale is not None:
            mlp = mlp * self.mlp_scale
        outputs = mlp_inputs + mlp

        if return_activation_trace:
            activation_trace = VisionLayerActivationTrace(
                inputs=inputs,
                pre_attention_norm=pre_attention_norm,
                attention=attention,
                mlp_inputs=mlp_inputs,
                pre_mlp_norm=pre_mlp_norm,
                mlp=mlp,
            )
        else:
            activation_trace = None
        return VisionLayerResult(outputs=outputs, activation_trace=activation_trace)
