import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from lalamo.model_import.loaders.vision import load_muse_glimmer_vision_encoder
from lalamo.model_import.origins import FileSpec, Origin
from lalamo.modules import AdditiveResidualConfig, SublayerConfig
from lalamo.modules.activations import GELU, SiLU
from lalamo.modules.decoder import DecoderConfig
from lalamo.modules.embedding import UntiedEmbeddingConfig
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import DenseMLPConfig, UngatedMLPConfig
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.rope import UnscaledRoPEConfig
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.transformer import TransformerConfig
from lalamo.modules.transformer_layer import TransformerLayerConfig
from lalamo.modules.vision import (
    ImagePreprocessingConfig,
    ImageResizeToTokenBudgetConfig,
    ImageSolidBackgroundConfig,
    InterpolatedPositionEmbeddingConfig,
    PositionEmbeddingGridOrder,
    PositionEmbeddingPadding,
    RgbColor,
    VisionConfig,
    VisionEncoderConfig,
    VisionLayerConfig,
    VisionProjectionConfig,
    VisionRoPEConfig,
    VisionWindowConfig,
)

from .common import HuggingFaceLMConfig, QuantizationConfigType

__all__ = ["HFMuseGlimmer15Config", "HFMuseGlimmerConfig"]


@dataclass(frozen=True)
class MuseGlimmerRopeParameters:
    rope_theta: float
    rope_type: Literal["default"]


@dataclass(frozen=True)
class HFMuseGlimmerVisionConfig:
    hidden_act: Literal["gelu"]
    hidden_size: int
    intermediate_size: int
    layer_norm_eps: float
    layer_types: list[Literal["window_attention", "full_attention"]]
    max_position_embeddings: int
    merge_size: int
    model_type: Literal["muse_glimmer_vision"]
    num_attention_heads: int
    num_hidden_layers: int
    patch_size: int
    patch_temporal: int
    pos_emb_height: int
    pos_emb_width: int
    rope_parameters: MuseGlimmerRopeParameters


@dataclass(frozen=True)
class HFMuseGlimmerTextConfig:
    attention_bias: bool
    attention_dropout: float
    bos_token_id: int
    eos_token_id: int
    final_logit_softcapping: float | None
    head_dim: int
    hidden_activation: Literal["silu"]
    hidden_size: int
    initializer_range: float
    intermediate_size: int
    layer_rope_theta: list[float]
    layer_types: list[Literal["sliding_attention", "full_attention"]]
    max_position_embeddings: int
    model_type: Literal["muse_glimmer_text"]
    num_attention_heads: int
    num_hidden_layers: int
    num_key_value_heads: int
    output_multiplier: float
    pad_token_id: int | None
    post_norm_eps: float
    qk_scale_factor: float
    rms_norm_eps: float
    rope_parameters: MuseGlimmerRopeParameters
    sliding_window: int
    tie_word_embeddings: bool
    use_cache: bool
    vocab_size: int

    quantization: QuantizationConfigType = None
    quantization_config: QuantizationConfigType = None

    def to_decoder_config(
        self,
        metadata_dict: Mapping[str, str],  # noqa: ARG002
    ) -> DecoderConfig:
        embedding_config = UntiedEmbeddingConfig(
            input_scale=None,
            logit_soft_cap=self.final_logit_softcapping,
            logit_scale=self.output_multiplier,
        )
        # Muse Glimmer applies a weightless RMS norm on top of the embeddings.
        embedding_norm_config = NormalizationConfig(
            epsilon=self.rms_norm_eps,
            scale_offset=None,
            upcast_mode=UpcastMode.ONLY_NORMALIZATION,
            subtract_mean=False,
            has_scale=False,
        )

        pre_norm_config = NormalizationConfig(
            epsilon=self.rms_norm_eps,
            scale_offset=1.0,
            upcast_mode=UpcastMode.FULL_LAYER,
            subtract_mean=False,
        )
        post_norm_config = NormalizationConfig(
            epsilon=self.post_norm_eps,
            scale_offset=1.0,
            upcast_mode=UpcastMode.FULL_LAYER,
            subtract_mean=False,
        )
        output_norm_config = NormalizationConfig(
            epsilon=self.rms_norm_eps,
            scale_offset=None,
            upcast_mode=UpcastMode.FULL_LAYER,
            subtract_mean=False,
        )
        # The query/key norm is weightless.
        qk_norm_config = NormalizationConfig(
            epsilon=self.rms_norm_eps,
            scale_offset=None,
            upcast_mode=UpcastMode.ONLY_NORMALIZATION,
            subtract_mean=False,
            has_scale=False,
        )

        rope_config = UnscaledRoPEConfig(
            base=self.rope_parameters.rope_theta,
            max_sequence_length=self.max_position_embeddings,
            head_dim=self.head_dim,
        )

        linear_config = LinearConfig()
        mlp_config = DenseMLPConfig(
            linear_config=linear_config,
            activation=SiLU(),
            has_up_biases=False,
            has_down_biases=False,
            up_clipping=None,
            gate_clipping=None,
        )

        attention_scale = self.qk_scale_factor * self.head_dim**-0.5

        layer_configs = []
        for layer_idx, layer_type in enumerate(self.layer_types):
            is_sliding = layer_type == "sliding_attention"
            # Full-attention layers are NoPE (`layer_rope_theta == 0`); sliding layers use RoPE.
            if is_sliding:
                assert self.layer_rope_theta[layer_idx] == self.rope_parameters.rope_theta
                layer_rope_config: UnscaledRoPEConfig | None = rope_config
                sliding_window_size: int | None = self.sliding_window
            else:
                assert self.layer_rope_theta[layer_idx] == 0
                layer_rope_config = None
                sliding_window_size = None

            attention_config = AttentionConfig(
                qkvg_projection_config=linear_config,
                out_projection_config=linear_config,
                query_norm_config=qk_norm_config,
                key_norm_config=qk_norm_config,
                logit_soft_cap=None,
                has_sinks=False,
                has_qkvg_biases=self.attention_bias,
                has_out_biases=self.attention_bias,
                num_heads=self.num_attention_heads,
                num_groups=self.num_key_value_heads,
                head_dim=self.head_dim,
                is_causal=True,
                scale=attention_scale,
                sliding_window_size=sliding_window_size,
                has_gate=True,
            )
            transformer_layer_config = TransformerLayerConfig(
                mixer=SublayerConfig.sandwich_norm(pre_norm_config, attention_config, post_norm_config),
                mlp=SublayerConfig.sandwich_norm(pre_norm_config, mlp_config, post_norm_config),
                rope_config=layer_rope_config,
            )
            layer_configs.append(transformer_layer_config)

        transformer_config = TransformerConfig(
            residual_config=AdditiveResidualConfig(),
            layer_configs=tuple(layer_configs),
            output_norm_config=output_norm_config,
            model_dim=self.hidden_size,
            hidden_dim=self.intermediate_size,
        )

        return DecoderConfig(
            embedding_config=embedding_config,
            transformer_config=transformer_config,
            vocab_size=self.vocab_size,
            embedding_norm_config=embedding_norm_config,
        )


@dataclass(frozen=True)
class HFMuseGlimmerConfig(HuggingFaceLMConfig):
    architectures: list[Literal["MuseGlimmerForConditionalGeneration"]]
    dtype: Literal["bfloat16", "float16", "float32"]
    image_token_id: int
    model_type: Literal["muse_glimmer"]
    out_hidden_size: int
    projector_hidden_act: Literal["gelu"]
    projector_hidden_size: int
    text_config: HFMuseGlimmerTextConfig
    transformers_version: str
    video_token_id: int
    vision_config: HFMuseGlimmerVisionConfig

    quantization: QuantizationConfigType = None
    quantization_config: QuantizationConfigType = None

    @property
    def eos_token_ids(self) -> list[int]:
        return [self.text_config.eos_token_id]

    def to_decoder_config(
        self,
        metadata_dict: Mapping[str, str],
    ) -> DecoderConfig:
        return self.text_config.to_decoder_config(metadata_dict=metadata_dict)


@dataclass(frozen=True)
class HFMuseGlimmer15VisionConfig(HFMuseGlimmerVisionConfig):
    use_ij_pos_encoding: Literal[True]


@dataclass(frozen=True)
class HFMuseGlimmerImageProcessorConfig:
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    max_image_tokens: int
    resample: Literal[1]


@dataclass(frozen=True)
class HFMuseGlimmer15Config(HFMuseGlimmerConfig):
    vision_config: HFMuseGlimmer15VisionConfig
    _load_vision_encoder = staticmethod(load_muse_glimmer_vision_encoder)

    def to_vision_config(self, origin: Origin) -> VisionConfig:
        vision = self.vision_config
        if vision.pos_emb_width != vision.pos_emb_height:
            raise ValueError("Glimmer requires a square position embedding table.")
        if self.out_hidden_size != vision.hidden_size * vision.merge_size**2:
            raise ValueError("Glimmer adapter input width must match the merged patches.")
        if len(vision.layer_types) != vision.num_hidden_layers:
            raise ValueError("Glimmer vision layer count does not match layer_types.")

        with origin.resolve_file(FileSpec("processor_config.json")).open() as file:
            processor = self._converter.structure(
                json.load(file)["image_processor"], HFMuseGlimmerImageProcessorConfig
            )
        activation = GELU(approximate=False)
        head_dim = vision.hidden_size // vision.num_attention_heads
        layer = VisionLayerConfig.vit(
            head_dim=head_dim,
            num_heads=vision.num_attention_heads,
            epsilon=vision.layer_norm_eps,
            activation=activation,
        )
        return VisionConfig(
            preprocessing_config=ImagePreprocessingConfig(
                image_size_config=ImageResizeToTokenBudgetConfig(max_tokens=processor.max_image_tokens),
                alpha_background_config=ImageSolidBackgroundConfig(RgbColor(red=255, green=255, blue=255)),
                image_mean=processor.image_mean,
                image_std=processor.image_std,
            ),
            encoder_config=VisionEncoderConfig(
                patch_embedding_config=LinearConfig(),
                has_patch_embedding_biases=False,
                has_class_token=False,
                pre_encoder_norm_config=layer.pre_attention_norm_config,
                position_embedding_config=InterpolatedPositionEmbeddingConfig(
                    num_positions=vision.pos_emb_height**2,
                    align_corners=False,
                    padding=PositionEmbeddingPadding.ZEROS,
                    grid_order=PositionEmbeddingGridOrder.WIDTH_HEIGHT,
                ),
                rope_config=VisionRoPEConfig(
                    base=vision.rope_parameters.rope_theta, head_dim=head_dim, position_offset=1
                ),
                layer_configs=(layer,) * vision.num_hidden_layers,
                merger_norm_config=layer.pre_attention_norm_config,
                merger_mlp_config=UngatedMLPConfig(
                    linear_config=LinearConfig(),
                    activation=activation,
                    has_up_biases=False,
                    has_down_biases=False,
                ),
                in_channels=3,
                temporal_patch_size=vision.patch_temporal,
                patch_size=vision.patch_size,
                spatial_merge_size=vision.merge_size,
                model_dim=vision.hidden_size,
                hidden_dim=vision.intermediate_size,
                output_dim=self.text_config.hidden_size,
                projection_config=VisionProjectionConfig(
                    input_dim=self.projector_hidden_size,
                    normalization_config=NormalizationConfig(
                        epsilon=self.text_config.rms_norm_eps,
                        scale_offset=None,
                        upcast_mode=UpcastMode.FULL_LAYER,
                        subtract_mean=False,
                        has_scale=False,
                    ),
                ),
                window_config=VisionWindowConfig(
                    size_in_patches=vision.pos_emb_height,
                    layer_indices=tuple(i for i, kind in enumerate(vision.layer_types) if kind == "window_attention"),
                ),
            ),
        )
