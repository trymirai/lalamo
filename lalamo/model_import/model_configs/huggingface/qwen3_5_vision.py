import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Self

import cattrs

from lalamo.modules.activations import GELU
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import UngatedMLPConfig
from lalamo.modules.vision import (
    ImagePreprocessingConfig,
    ImageResizeConfig,
    ImageSolidBackgroundConfig,
    InterpolatedPositionEmbeddingConfig,
    RgbColor,
    VisionEncoderConfig,
    VisionLayerConfig,
    VisionRoPEConfig,
)

__all__ = ["HFQwen35ImageProcessorConfig", "HFQwen35VisionConfig"]


@dataclass(frozen=True)
class HFQwen35VisionConfig:
    """The ``vision_config`` block of a Qwen3.5 ``config.json``."""

    model_type: Literal["qwen3_5", "qwen3_5_moe", "qwen4_exp_vision", "qwen4_moe_vision"]
    depth: int
    hidden_size: int
    hidden_act: Literal["gelu_pytorch_tanh"]
    intermediate_size: int
    in_channels: Literal[3]
    num_heads: int
    num_position_embeddings: int
    out_hidden_size: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    deepstack_visual_indexes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # Qwen3-VL feeds intermediate ViT layers into the decoder ("deepstack"); Qwen3.5 has it switched off.
        if self.deepstack_visual_indexes:
            raise ValueError("Deepstack visual features are not supported.")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads.")

    def to_vision_encoder_config(self) -> VisionEncoderConfig:
        head_dim = self.hidden_size // self.num_heads
        linear_config = LinearConfig()
        layer_config = VisionLayerConfig.vit(
            head_dim=head_dim,
            num_heads=self.num_heads,
            epsilon=1e-6,
            activation=GELU(approximate=True),
        )
        return VisionEncoderConfig(
            patch_embedding_config=linear_config,
            has_patch_embedding_biases=True,
            has_class_token=False,
            pre_encoder_norm_config=None,
            position_embedding_config=InterpolatedPositionEmbeddingConfig(
                num_positions=self.num_position_embeddings,
                align_corners=True,
            ),
            rope_config=VisionRoPEConfig(base=10_000.0, head_dim=head_dim, position_offset=0),
            layer_configs=(layer_config,) * self.depth,
            merger_norm_config=layer_config.pre_attention_norm_config,
            # Unlike the blocks, the merger uses the exact (erf) GELU: torch.nn.GELU().
            merger_mlp_config=UngatedMLPConfig(
                linear_config=linear_config,
                activation=GELU(approximate=False),
                has_up_biases=True,
                has_down_biases=True,
            ),
            in_channels=self.in_channels,
            temporal_patch_size=self.temporal_patch_size,
            patch_size=self.patch_size,
            spatial_merge_size=self.spatial_merge_size,
            model_dim=self.hidden_size,
            hidden_dim=self.intermediate_size,
            output_dim=self.out_hidden_size,
        )


@dataclass(frozen=True)
class HFImageSizeLimits:
    shortest_edge: int
    longest_edge: int


@dataclass(frozen=True)
class HFQwen35ImageProcessorConfig:
    """``preprocessor_config.json``. Despite their names, the ``size`` keys are HF's min and max pixel counts."""

    _converter: ClassVar[cattrs.Converter] = cattrs.Converter()

    size: HFImageSizeLimits
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @classmethod
    def from_json(cls, json_path: Path | str) -> Self:
        with Path(json_path).open() as config_file:
            return cls._converter.structure(json.load(config_file), cls)

    def to_image_preprocessing_config(self, encoder_config: VisionEncoderConfig) -> ImagePreprocessingConfig:
        if (self.patch_size, self.temporal_patch_size, self.merge_size) != (
            encoder_config.patch_size,
            encoder_config.temporal_patch_size,
            encoder_config.spatial_merge_size,
        ):
            raise ValueError("Preprocessor and vision tower disagree on patch dimensions.")
        return ImagePreprocessingConfig(
            image_size_config=ImageResizeConfig(min_pixels=self.size.shortest_edge, max_pixels=self.size.longest_edge),
            alpha_background_config=ImageSolidBackgroundConfig(color=RgbColor(red=255, green=255, blue=255)),
            image_mean=self.image_mean,
            image_std=self.image_std,
        )
