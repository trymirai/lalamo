import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

import equinox as eqx
from jaxtyping import Array

from lalamo.model import Model
from lalamo.model_import.loaders.nemo_chonk import load_nemo_chonk_decoder
from lalamo.models import LanguageModel
from lalamo.modules.activations import SquaredReLU
from lalamo.modules.decoder import DecoderConfig
from lalamo.modules.embedding import UntiedEmbeddingConfig
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import (
    DenseMLPConfig,
    LatentProjectionConfig,
    MixtureOfExpertsConfig,
    RoutingBias,
    SigmoidRouting,
)
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.residual import WideResidualConfig
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.token_mixers.convolutions import SeparableCausalConvConfig
from lalamo.modules.token_mixers.deltanet import DeltaNetConfig
from lalamo.modules.token_mixers.sparse_attention import (
    SparseAttentionConfig,
    WeightedSparseAttentionIndexerConfig,
)
from lalamo.modules.transformer import TransformerConfig
from lalamo.modules.transformer_layer import PreMixerMLPConfig, SublayerConfig, TransformerLayerConfig
from lalamo.weight_matrix import CompressionImplementation

from .foreign_config import ForeignLMConfig

__all__ = ["NemoChonkConfig"]


BLOCK_PATTERN = r"([M*])([E-]?)"


@dataclass(frozen=True)
class DecayConfig:
    activation: Literal["softplus"]
    lower_bound: None


@dataclass(frozen=True)
class GatedDeltaProductConfig:
    n_qk_heads: int
    n_v_heads: int
    qk_head_dim: int
    v_head_dim: int
    conv_kernel_size: int
    output_gate: Literal["mamba2"]
    decay: DecayConfig
    num_householder: int


@dataclass(frozen=True)
class IndexerConfig:
    topk: int
    n_heads: int
    head_dim: int
    rope_head_dim: Literal[0]
    match_nope: Literal[True]
    ssmax_scaling: Literal[False]
    norm_eps: float


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int
    num_experts_per_tok: int
    num_expert_groups: Literal[1]
    num_expert_groups_per_tok: Literal[1]
    routed_scale: float
    expert_hidden_dim: int
    num_shared_experts: Literal[1]
    expert_latent_dim: int
    expert_latent_rms_norm: Literal[True]
    shortcut_moe_pos1: Literal[True]
    experts_fake_quant: Literal["mxfp4"]
    renorm_strategy: Literal["NORMALIZED_SIGMOID"]
    use_load_balancing_bias: Literal[True]
    router_bias_space: Literal["score"]


@dataclass(frozen=True)
class RetentionConfig:
    max_forget: float


@dataclass(frozen=True)
class ResidualStreamsConfig:
    num_residuals: int
    wide_embedding: Literal[False]
    retention: RetentionConfig


@dataclass(frozen=True)
class ResidualConfig:
    residual_discount: None
    wide_residual: ResidualStreamsConfig


@dataclass(frozen=True)
class ConversionConfig:
    PackMxfp4RoutedExperts: Literal[True]


@dataclass(frozen=True)
class NemoChonkConfig(ForeignLMConfig):
    dim: int
    n_layers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    tied_embeddings: Literal[False]
    nope: Literal["nope"]
    dsa: IndexerConfig
    moe: MoEConfig
    hybrid_layer_pattern: str
    layer_naming_convention: Literal["megatron"]
    ffn_type: Literal["squared_relu"]
    squared_relu_tanh_clamp_scale: float
    unemb_logits_in_fp32: Literal[True]
    gdp: GatedDeltaProductConfig
    residual: ResidualConfig
    converted: ConversionConfig

    def __post_init__(self) -> None:
        if self.n_layers != len(self.hybrid_layer_pattern):
            raise ValueError(f"Expected {self.n_layers} layers, got pattern {self.hybrid_layer_pattern}.")
        if re.fullmatch(f"(?:{BLOCK_PATTERN})+", self.hybrid_layer_pattern) is None:
            raise ValueError(f"Unsupported layer pattern {self.hybrid_layer_pattern}.")

    @property
    def eos_token_ids(self) -> list[int]:
        return [2]

    @property
    def block_indices(self) -> tuple[tuple[int, int], ...]:
        # A dense MLP has a checkpoint index of its own, routed experts share the index of their mixer.
        return tuple(
            (block.start(), block.start(2) if block[2] == "-" else block.start())
            for block in re.finditer(BLOCK_PATTERN, self.hybrid_layer_pattern)
        )

    def to_decoder_config(self, metadata_dict: Mapping[str, str]) -> DecoderConfig:  # noqa: ARG002
        linear = LinearConfig()
        norm = NormalizationConfig(
            epsilon=self.norm_eps,
            scale_offset=None,
            upcast_mode=UpcastMode.FULL_LAYER,
            subtract_mean=False,
        )
        delta = DeltaNetConfig(
            in_proj_config=linear,
            conv_config=SeparableCausalConvConfig(has_biases=False),
            out_proj_config=linear,
            norm_config=norm,
            num_heads=self.gdp.n_v_heads,
            num_groups=self.gdp.n_qk_heads,
            head_dim=self.gdp.qk_head_dim,
            value_head_dim=self.gdp.v_head_dim,
            kernel_size=self.gdp.conv_kernel_size,
            updates_per_token=self.gdp.num_householder,
            gate_before_per_head_norm=True,
        )
        indexer_norm = replace(norm, epsilon=self.dsa.norm_eps, subtract_mean=True, has_biases=True)
        sparse = SparseAttentionConfig(
            attention_config=AttentionConfig(
                qkvg_projection_config=linear,
                out_projection_config=linear,
                query_norm_config=None,
                key_norm_config=None,
                num_heads=self.n_heads,
                num_groups=self.n_kv_heads,
                head_dim=self.head_dim,
                is_causal=True,
                scale=self.head_dim**-0.5,
                sliding_window_size=None,
                logit_soft_cap=None,
                has_sinks=False,
                has_qkvg_biases=False,
                has_out_biases=False,
            ),
            indexer_config=WeightedSparseAttentionIndexerConfig(
                query_norm_config=indexer_norm,
                key_norm_config=indexer_norm,
                num_heads=self.dsa.n_heads,
                head_dim=self.dsa.head_dim,
                compression_ratio=1,
                token_budget=self.dsa.topk,
                linear_config=linear,
            ),
        )
        dense = DenseMLPConfig(
            linear_config=linear,
            activation=SquaredReLU(),
            has_up_biases=False,
            has_down_biases=False,
            gate_clipping=None,
            up_clipping=None,
            up_soft_cap=self.squared_relu_tanh_clamp_scale,
            has_gate=False,
        )
        moe = MixtureOfExpertsConfig(
            expert_config=dense,
            router_config=linear,
            routing_function=SigmoidRouting(bias_mode=RoutingBias.GATING, weight_scale=self.moe.routed_scale),
            num_routed_experts=self.moe.num_experts,
            num_active_routed_experts=self.moe.num_experts_per_tok,
            router_has_biases=False,
            num_shared_experts=0,
            expert_hidden_dim=self.moe.expert_hidden_dim,
            latent_projection_config=LatentProjectionConfig(
                latent_dim=self.moe.expert_latent_dim,
                linear_config=linear,
                norm_config=norm,
            ),
        )
        mixers = {"M": delta, "*": sparse}
        layers = []
        for mixer_kind, mlp_kind in re.findall(BLOCK_PATTERN, self.hybrid_layer_pattern):
            has_experts = mlp_kind == "E"
            layers.append(
                TransformerLayerConfig(
                    mixer=SublayerConfig.pre_norm(norm, mixers[mixer_kind]),
                    mlp=SublayerConfig.pre_norm(norm, dense) if mlp_kind else None,
                    hidden_dim=self.moe.expert_hidden_dim if has_experts else None,
                    pre_mixer_mlp_config=PreMixerMLPConfig(norm, moe) if has_experts else None,
                )
            )
        wide = self.residual.wide_residual
        return DecoderConfig(
            embedding_config=UntiedEmbeddingConfig(input_scale=None, logit_soft_cap=None),
            transformer_config=TransformerConfig(
                residual_config=WideResidualConfig(
                    stream_count=wide.num_residuals, max_forget=wide.retention.max_forget
                ),
                layer_configs=tuple(layers),
                output_norm_config=norm,
                model_dim=self.dim,
                hidden_dim=self.hidden_dim,
            ),
            vocab_size=self.vocab_size,
        )

    def _load_weights(
        self,
        model: Model,
        weights_dict: Mapping[str, Array],
        *,
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,  # noqa: ARG002
    ) -> Model:
        assert isinstance(model, LanguageModel)
        decoder = load_nemo_chonk_decoder(model.decoder, weights_dict, self.block_indices)
        return eqx.tree_at(lambda m: m.decoder, model, decoder)
