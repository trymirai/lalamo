from dataclasses import dataclass
from typing import Literal

from lalamo.modules.activations import GELU
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import UngatedMLPConfig
from lalamo.modules.vision import (
    ImageCheckerboardBackgroundConfig,
    ImagePreprocessingConfig,
    ImageResizePaddingConfig,
    InterpolatedPositionEmbeddingConfig,
    RgbColor,
    VisionConfig,
    VisionEncoderConfig,
    VisionLayerConfig,
    VisionRoPEConfig,
)

__all__ = ["HFInkling2VisionConfig"]


@dataclass(frozen=True)
class HFInkling2VisionConfig:
    model_type: Literal["inkling2_vision"]
    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int
    native_patch_size: int
    adapter_merge_size: int
    posemb_grid_size: int
    projection_hidden_dim: int
    projector_bias: Literal[False]
    text_hidden_size: int
    mlp_ratio: float
    layer_norm_eps: float

    def to_vision_config(self) -> VisionConfig:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        if self.projection_hidden_dim != self.hidden_size * self.adapter_merge_size**2:
            raise ValueError("Inkling requires a projector with the merged patch width.")
        head_dim = self.hidden_size // self.num_attention_heads
        gelu = GELU(approximate=False)
        layer = VisionLayerConfig.vit(
            head_dim=head_dim,
            num_heads=self.num_attention_heads,
            epsilon=self.layer_norm_eps,
            activation=gelu,
        )
        return VisionConfig(
            preprocessing_config=ImagePreprocessingConfig(
                image_size_config=ImageResizePaddingConfig(padding_value=-1.0),
                alpha_background_config=ImageCheckerboardBackgroundConfig(
                    cell_size=8,
                    light=RgbColor(red=204, green=204, blue=204),
                    dark=RgbColor(red=153, green=153, blue=153),
                ),
                image_mean=(0.5,) * 3,
                image_std=(0.5,) * 3,
            ),
            encoder_config=VisionEncoderConfig(
                patch_embedding_config=LinearConfig(),
                has_patch_embedding_biases=False,
                has_class_token=True,
                pre_encoder_norm_config=layer.pre_attention_norm_config,
                position_embedding_config=InterpolatedPositionEmbeddingConfig(
                    num_positions=self.posemb_grid_size**2,
                    align_corners=False,
                ),
                rope_config=VisionRoPEConfig(base=10_000.0, head_dim=head_dim, position_offset=1),
                layer_configs=(layer,) * self.num_hidden_layers,
                merger_norm_config=None,
                merger_mlp_config=UngatedMLPConfig(
                    linear_config=LinearConfig(),
                    activation=gelu,
                    has_up_biases=False,
                    has_down_biases=False,
                ),
                in_channels=3,
                # The checkpoint declares temporal_patch_size=2, but its image projection consumes one RGB frame.
                temporal_patch_size=1,
                patch_size=self.native_patch_size,
                spatial_merge_size=self.adapter_merge_size,
                model_dim=self.hidden_size,
                hidden_dim=int(self.hidden_size * self.mlp_ratio),
                output_dim=self.text_hidden_size,
            ),
        )
