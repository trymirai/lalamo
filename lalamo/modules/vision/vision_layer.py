from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Self

import equinox as eqx
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.exportable import Exportable
from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.activations import GELU
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import UngatedMLP, UngatedMLPConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig, UpcastMode
from lalamo.modules.rope import PositionalEmbeddings
from lalamo.modules.token_mixer import MixerForwardPassConfig
from lalamo.modules.token_mixers.attention import Attention, AttentionConfig
from lalamo.modules.utils import call_vmapped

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

    @classmethod
    def vit(cls, *, num_heads: int, head_dim: int, epsilon: float, activation: GELU) -> Self:
        # torch.nn.LayerNorm: mean-centred, learned scale and bias, computed in float32.
        norm = NormalizationConfig(
            epsilon=epsilon,
            scale_offset=None,
            upcast_mode=UpcastMode.FULL_LAYER,
            subtract_mean=True,
            has_biases=True,
        )
        linear = LinearConfig()
        attention = AttentionConfig(
            qkvg_projection_config=linear,
            out_projection_config=linear,
            query_norm_config=None,
            key_norm_config=None,
            num_heads=num_heads,
            num_groups=num_heads,
            head_dim=head_dim,
            is_causal=False,
            scale=None,
            sliding_window_size=None,
            logit_soft_cap=None,
            has_sinks=False,
            has_qkvg_biases=True,
            has_out_biases=True,
        )
        mlp = UngatedMLPConfig(
            linear_config=linear,
            activation=activation,
            has_up_biases=True,
            has_down_biases=True,
        )
        return cls(
            pre_attention_norm_config=norm,
            attention_config=attention,
            pre_mlp_norm_config=norm,
            mlp_config=mlp,
        )

    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int) -> "VisionLayer":
        return VisionLayer(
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

    @eqx.filter_jit
    def __call__(
        self,
        inputs: Float[Array, "tokens channels"],
        positional_embeddings: PositionalEmbeddings,
        frame_bounds: Sequence[int],
        forward_pass_config: MixerForwardPassConfig,
        *,
        return_activation_trace: bool = False,
        keychain: Keychain,
    ) -> VisionLayerResult:
        attention_keychain, mlp_keychain = keychain.split()

        pre_attention_norm = call_vmapped(self.pre_attention_norm, inputs)
        attention = jnp.concatenate(
            [
                self.attention(
                    pre_attention_norm[start:end],
                    PositionalEmbeddings(
                        cosines=positional_embeddings.cosines[start:end],
                        sines=positional_embeddings.sines[start:end],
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
        mlp_inputs = inputs + attention

        pre_mlp_norm = call_vmapped(self.pre_mlp_norm, mlp_inputs)
        mlp = call_vmapped(
            self.mlp,
            pre_mlp_norm,
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=mlp_keychain,
        )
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
