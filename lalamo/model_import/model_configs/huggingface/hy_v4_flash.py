from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain
from typing import Literal

import equinox as eqx
import numpy as np
from jaxtyping import Array

from lalamo.model import Model
from lalamo.model_import.loaders.hy_v4_flash import load_hy_v4_flash_decoder
from lalamo.models import LanguageModel
from lalamo.modules.activations import SiLU
from lalamo.modules.decoder import DecoderConfig
from lalamo.modules.embedding import UntiedEmbeddingConfig
from lalamo.modules.engram import EngramConfig
from lalamo.modules.hyper_connection import HyperConnectionConfig
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import (
    DenseMLPConfig,
    LatentProjectionConfig,
    MixtureOfExpertsConfig,
    RoutingBias,
    SigmoidRouting,
)
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.rope import UnscaledRoPEConfig
from lalamo.modules.token_mixer import TokenMixerConfig
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.token_mixers.latent_attention import LatentAttentionProjectionConfig
from lalamo.modules.token_mixers.sparse_attention import (
    GatedPoolingConfig,
    SparseAttentionConfig,
    SparseAttentionIndexerConfig,
)
from lalamo.modules.transformer import TransformerConfig
from lalamo.modules.transformer_layer import SublayerConfig, TransformerLayerConfig
from lalamo.weight_matrix import CompressionImplementation

from .common import HuggingFaceLMConfig

__all__ = ["HFHyV4FlashConfig", "HFHyV4FlashTextConfig"]


@dataclass(frozen=True)
class HyRopeParameters:
    rope_type: Literal["default"]
    rope_theta: float


@dataclass(frozen=True)
class HFHyV4FlashTextConfig:
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    eos_token_id: int
    tie_word_embeddings: Literal[False]
    rms_norm_eps: float
    sandwich_norm: Literal[True]
    enable_ihc: Literal[True]
    hc_mult: int
    hc_eps: float
    hc_magnitude: float

    layer_types: tuple[Literal["deepseek_sparse_attention", "sliding_attention"], ...]
    num_attention_heads: int
    swa_num_attention_heads: int
    sliding_window: int
    max_position_embeddings: int
    rope_parameters: dict[str, HyRopeParameters]
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    swa_qk_nope_head_dim: int
    swa_qk_rope_head_dim: int
    swa_v_head_dim: int
    attention_bias: Literal[False]
    use_mla: Literal[True]
    gated_mla: Literal[True]
    gating_type: Literal["elementwise"]
    gate_lora_op: Literal["none"]
    gate_groups: Literal[1]
    o_lora_op: Literal["none"]
    o_groups: Literal[1]
    learnable_sink: Literal[True]
    qk_norm: Literal[True]
    full_nope: Literal[False]
    dsa_skip_attn_post_norm: Literal[False]

    use_compressed_indexer: Literal[True]
    compressed_indexer_key_pooling: Literal["gated"]
    compressed_indexer_skip_fine_select: Literal[True]
    compressed_indexer_reuse_fine_indexer: Literal[False]
    compressed_indexer_num_attention_heads: int
    compressed_indexer_head_dim: int
    compressed_indexer_compress_ratio: int
    compressed_indexer_group_topk: int
    indexer_types: tuple[Literal["full"], ...]

    mlp_layer_types: tuple[Literal["dense", "sparse"], ...]
    hidden_act: Literal["silu"]
    intermediate_size: int
    moe_intermediate_size: int
    routed_expert_hidden_size: int
    n_routed_experts: int
    n_shared_experts: Literal[1]
    num_experts_per_tok: int
    routed_scaling_factor: float
    swiglu_limit: float
    moe_router_enable_expert_bias: Literal[True]
    moe_router_use_sigmoid: Literal[True]
    norm_topk_prob: Literal[True]
    n_group: Literal[1]
    topk_group: Literal[1]

    engram_layer_ids: tuple[int, ...]
    engram_layer_head_vocab_sizes: dict[int, tuple[tuple[int, ...], ...]]
    engram_max_ngram_size: int
    engram_n_embed_per_ngram: int
    engram_n_head_per_ngram: int
    engram_pad_id: int
    engram_seed: int
    engram_fp8_embedding: Literal[False]
    engram_isolate_fffd_namespace: Literal[False]

    def __post_init__(self) -> None:
        schedules = (self.layer_types, self.mlp_layer_types, self.indexer_types)
        if any(len(schedule) != self.num_hidden_layers for schedule in schedules):
            raise ValueError(f"Expected {self.num_hidden_layers} entries in every layer schedule.")
        head_dims = (self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim)
        if head_dims != (self.swa_qk_nope_head_dim, self.swa_qk_rope_head_dim, self.swa_v_head_dim):
            raise ValueError("Sliding and global attention must have the same head dimensions.")
        if self.v_head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError("Values must have the same head dimension as queries and keys.")
        if self.compressed_indexer_head_dim < self.qk_rope_head_dim:
            raise ValueError("Indexer heads must fit the rotary channels.")
        if set(self.engram_layer_ids) != self.engram_layer_head_vocab_sizes.keys():
            raise ValueError("Expected n-gram vocabulary sizes for exactly the Engram layers.")
        if not all(1 <= layer_id <= self.num_hidden_layers for layer_id in self.engram_layer_ids):
            raise ValueError(f"Engram layers {self.engram_layer_ids} are outside the model.")
        if self.engram_n_head_per_ngram < 1 or self.engram_n_embed_per_ngram % self.engram_n_head_per_ngram != 0:
            raise ValueError("The n-gram embedding must split evenly into heads.")
        for orders in self.engram_layer_head_vocab_sizes.values():
            if any(len(sizes) != self.engram_n_head_per_ngram for sizes in orders):
                raise ValueError(f"Expected {self.engram_n_head_per_ngram} heads for every n-gram order.")

    def to_decoder_config(self) -> DecoderConfig:
        linear = LinearConfig()
        norm = NormalizationConfig(
            epsilon=self.rms_norm_eps, scale_offset=None, upcast_mode=UpcastMode.FULL_LAYER, subtract_mean=False
        )
        dense = DenseMLPConfig(
            linear_config=linear,
            activation=SiLU(),
            has_up_biases=False,
            has_down_biases=False,
            gate_clipping=None,
            up_clipping=None,
        )
        moe = MixtureOfExpertsConfig(
            expert_config=replace(
                dense, gate_clipping=(None, self.swiglu_limit), up_clipping=(-self.swiglu_limit, self.swiglu_limit)
            ),
            shared_expert_config=dense,
            router_config=linear,
            routing_function=SigmoidRouting(bias_mode=RoutingBias.GATING, weight_scale=self.routed_scaling_factor),
            num_routed_experts=self.n_routed_experts,
            num_active_routed_experts=self.num_experts_per_tok,
            router_has_biases=False,
            num_shared_experts=self.n_shared_experts,
            expert_hidden_dim=self.moe_intermediate_size,
            latent_projection_config=LatentProjectionConfig(
                latent_dim=self.routed_expert_hidden_size, linear_config=linear, norm_config=None
            ),
        )
        indexer = SparseAttentionIndexerConfig(
            query_norm_config=None,
            key_norm_config=norm,
            num_heads=self.compressed_indexer_num_attention_heads,
            head_dim=self.compressed_indexer_head_dim,
            compression_ratio=self.compressed_indexer_compress_ratio,
            token_budget=self.compressed_indexer_group_topk * self.compressed_indexer_compress_ratio,
            has_head_weights=True,
            gated_pooling_config=GatedPoolingConfig(norm_config=norm, linear_config=linear),
            keeps_current_block=True,
        )

        def layer_config(index: int) -> TransformerLayerConfig:
            layer_type = self.layer_types[index]
            is_sliding = layer_type == "sliding_attention"
            heads = self.swa_num_attention_heads if is_sliding else self.num_attention_heads
            attention = AttentionConfig(
                qkvg_projection_config=linear,
                out_projection_config=linear,
                query_norm_config=None,
                key_norm_config=None,
                num_heads=heads,
                num_groups=heads,
                head_dim=self.v_head_dim,
                is_causal=True,
                scale=self.v_head_dim**-0.5,
                sliding_window_size=self.sliding_window if is_sliding else None,
                logit_soft_cap=None,
                has_sinks=self.learnable_sink,
                has_qkvg_biases=self.attention_bias,
                has_out_biases=self.attention_bias,
                has_gate=self.gated_mla,
                latent_projection_config=LatentAttentionProjectionConfig(
                    query_rank=self.q_lora_rank,
                    key_value_rank=self.kv_lora_rank,
                    rope_dim=self.qk_rope_head_dim,
                    norm_config=norm,
                    linear_config=linear,
                ),
            )
            mixer: TokenMixerConfig = attention
            if not is_sliding:
                mixer = SparseAttentionConfig(attention_config=attention, indexer_config=indexer)

            layer_id = index + 1
            prologue = ()
            if layer_id in self.engram_layer_ids:
                orders = self.engram_layer_head_vocab_sizes[layer_id]
                prologue = (
                    EngramConfig(
                        token_vocab_size=self.vocab_size,
                        pad_token_id=self.engram_pad_id,
                        ngram_size=self.engram_max_ngram_size,
                        heads_per_ngram=self.engram_n_head_per_ngram,
                        head_vocab_sizes=tuple(chain.from_iterable(orders)),
                        head_dim=self.engram_n_embed_per_ngram // self.engram_n_head_per_ngram,
                        linear_config=linear,
                        norm_config=replace(norm, epsilon=float(np.finfo(np.float32).eps)),
                    ),
                )
            return TransformerLayerConfig(
                prologue_configs=prologue,
                mixer=SublayerConfig.sandwich_norm(norm, mixer, norm),
                mlp=SublayerConfig.sandwich_norm(norm, dense if self.mlp_layer_types[index] == "dense" else moe, norm),
                rope_config=UnscaledRoPEConfig(
                    base=self.rope_parameters[layer_type].rope_theta,
                    max_sequence_length=self.max_position_embeddings,
                    head_dim=self.qk_rope_head_dim,
                ),
            )

        return DecoderConfig(
            embedding_config=UntiedEmbeddingConfig(input_scale=None, logit_soft_cap=None),
            transformer_config=TransformerConfig(
                residual_config=HyperConnectionConfig(
                    stream_count=self.hc_mult,
                    norm_epsilon=self.rms_norm_eps,
                    gate_epsilon=self.hc_eps,
                    write_scale=self.hc_magnitude,
                ),
                layer_configs=tuple(layer_config(index) for index in range(self.num_hidden_layers)),
                output_norm_config=norm,
                model_dim=self.hidden_size,
                hidden_dim=self.intermediate_size,
            ),
            vocab_size=self.vocab_size,
        )


@dataclass(frozen=True)
class HFHyV4FlashConfig(HuggingFaceLMConfig):
    model_type: Literal["hy_v4_flash"]
    text_config: HFHyV4FlashTextConfig

    @property
    def eos_token_ids(self) -> list[int]:
        return [self.text_config.eos_token_id]

    def to_decoder_config(self, metadata_dict: Mapping[str, str]) -> DecoderConfig:  # noqa: ARG002
        return self.text_config.to_decoder_config()

    def _load_weights(
        self,
        model: Model,
        weights_dict: Mapping[str, Array],
        *,
        implementation: CompressionImplementation = CompressionImplementation.INFERENCE,
    ) -> Model:
        assert isinstance(model, LanguageModel)
        decoder = load_hy_v4_flash_decoder(
            model.decoder, weights_dict, self.text_config.engram_seed, implementation=implementation
        )
        return eqx.tree_at(lambda m: m.decoder, model, decoder)
