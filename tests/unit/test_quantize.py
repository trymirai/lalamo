from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from lalamo.commands import QuantizationFormat, quantize
from lalamo.compressed import HybridMatrix, IntMatrix
from lalamo.compressed.incoherence import HadamardSpec, IncoherenceProcessingMode
from lalamo.initializer import RandomInitializer
from lalamo.model import BaseModel
from lalamo.models import GenerationConfig, LanguageModel, LanguageModelConfig
from lalamo.models.chat_codec import ChatCodecConfig
from lalamo.modules.activations import SiLU
from lalamo.modules.embedding import UntiedEmbedding, UntiedEmbeddingConfig
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import DenseMLPConfig, MixtureOfExpertsConfig, SoftmaxRouting
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.speculators.candidate_selector import CandidateSelector, CandidateSelectorConfig
from lalamo.modules.speculators.confidence_head import ConfidenceHeadConfig
from lalamo.modules.speculators.dflash import DFlashDraftConfig, DFlashSpeculator, DFlashSpeculatorConfig
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.transformer_layer import TransformerLayerConfig
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.surgery import select_nodes_of_type
from lalamo.weight_matrix import FullPrecisionMatrix, WeightMatrix
from tests.helpers import build_tiny_attention_decoder_config

MODEL_DIM = 64
VOCAB_SIZE = 32
GROUP_SIZE = 32


def _initializer() -> RandomInitializer:
    return RandomInitializer(jnp.bfloat16, ShardingConfig.replicated(), key=jax.random.key(0))


def _attention_layer_config() -> TransformerLayerConfig:
    decoder_config = build_tiny_attention_decoder_config((None,))
    (layer_config,) = decoder_config.transformer_config.layer_configs
    assert isinstance(layer_config.mixer.body_config, AttentionConfig)
    assert layer_config.rope_config is not None
    return replace(
        layer_config,
        mixer=replace(layer_config.mixer, body_config=replace(layer_config.mixer.body_config, head_dim=32)),
        rope_config=replace(layer_config.rope_config, head_dim=32),
    )


def _mixture_language_model() -> LanguageModel:
    decoder_config = build_tiny_attention_decoder_config((None,))
    layer_config = _attention_layer_config()
    mlp_config = MixtureOfExpertsConfig(
        expert_config=DenseMLPConfig(
            linear_config=LinearConfig(),
            activation=SiLU(),
            has_up_biases=False,
            has_down_biases=False,
            gate_clipping=None,
            up_clipping=None,
        ),
        router_config=LinearConfig(),
        routing_function=SoftmaxRouting(),
        num_routed_experts=2,
        num_active_routed_experts=1,
        router_has_biases=False,
        num_shared_experts=1,
        expert_hidden_dim=MODEL_DIM,
        gate_config=LinearConfig(),
    )
    config = LanguageModelConfig(
        token_codec_config=ChatCodecConfig("", None, "system", "user", "assistant", None, None),
        decoder_config=replace(
            decoder_config,
            embedding_config=UntiedEmbeddingConfig(input_scale=None, logit_soft_cap=None),
            transformer_config=replace(
                decoder_config.transformer_config,
                layer_configs=(replace(layer_config, mlp=replace(layer_config.mlp, body_config=mlp_config)),),
                model_dim=MODEL_DIM,
                hidden_dim=MODEL_DIM,
            ),
            vocab_size=VOCAB_SIZE,
        ),
        generation_config=GenerationConfig(),
    )
    return config.init(Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), _initializer())


def _speculator() -> DFlashSpeculator:
    layer_config = _attention_layer_config()
    assert layer_config.rope_config is not None
    norm_config = NormalizationConfig(
        epsilon=1e-5,
        scale_offset=None,
        upcast_mode=UpcastMode.ONLY_NORMALIZATION,
        subtract_mean=False,
    )
    config = DFlashSpeculatorConfig(
        draft_config=DFlashDraftConfig(
            model_dim=MODEL_DIM,
            hidden_dim=MODEL_DIM,
            block_size=4,
            mask_token_id=0,
            target_layer_ids=(0,),
            num_target_layers=1,
            vocab_size=VOCAB_SIZE,
            context_projection_config=LinearConfig(),
            context_norm_config=norm_config,
            rope_config=layer_config.rope_config,
            layer_configs=(replace(layer_config, rope_config=None),),
            output_norm_config=norm_config,
        ),
        adapter_config=CandidateSelectorConfig(
            model_dim=MODEL_DIM,
            vocab_size=VOCAB_SIZE,
            rank=32,
            candidate_pool_size=4,
            projection_config=LinearConfig(),
        ),
        confidence_head_config=ConfidenceHeadConfig(
            model_dim=4,
            pool_hidden_dim=2,
            edge_hidden_dim=8,
            logit_cap=50.0,
            max_depth=3,
            norm_config=replace(norm_config, upcast_mode=UpcastMode.FULL_LAYER, subtract_mean=True, has_biases=True),
            tree_attention_config=None,
        ),
    )
    return config.init(_initializer())


def _matrices(model: BaseModel) -> dict[str, WeightMatrix]:
    return {"".join(path): matrix for path, matrix in select_nodes_of_type(WeightMatrix, model)}


@pytest.mark.parametrize("make_model", [_mixture_language_model, _speculator])
@pytest.mark.parametrize(
    ("quantization_format", "max_error"),
    [
        (QuantizationFormat.INT4, 0.15),
        (QuantizationFormat.INT8, 0.01),
    ],
)
def test_quantize(
    tmp_path: Path,
    make_model: Callable[[], LanguageModel | DFlashSpeculator],
    quantization_format: QuantizationFormat,
    max_error: float,
) -> None:
    sharding_config = ShardingConfig.replicated()
    with jax.set_mesh(sharding_config.mesh):
        model = make_model()
        model.save(tmp_path / "source")
        quantize(tmp_path / "source", tmp_path / "quantized", quantization_format, group_size=GROUP_SIZE)
        quantized = _matrices(type(model).load(tmp_path / "quantized", sharding_config))

        originals = _matrices(model)
        assert quantized.keys() == originals.keys()
        for name, original in originals.items():
            matrix = quantized[name]
            if any(part in name for part in (".router.", ".gate.", ".confidence_head.")):
                assert eqx.tree_equal(matrix, original), name
                continue
            assert isinstance(matrix, HybridMatrix), name
            weights = original.decompress().astype(jnp.float32)
            error = matrix.decompress().astype(jnp.float32) - weights
            assert jnp.linalg.norm(error) < max_error * jnp.linalg.norm(weights), name


def test_quantize_keeps_requested_parts(tmp_path: Path) -> None:
    sharding_config = ShardingConfig.replicated()
    with jax.set_mesh(sharding_config.mesh):
        _speculator().save(tmp_path / "source")

    def run(output_name: str, part: str) -> None:
        quantize(
            tmp_path / "source",
            tmp_path / output_name,
            QuantizationFormat.INT4,
            group_size=GROUP_SIZE,
            full_precision_parts=frozenset((part,)),
        )

    run("quantized", "adapter")
    with jax.set_mesh(sharding_config.mesh):
        speculator = DFlashSpeculator.load(tmp_path / "quantized", sharding_config)
    assert isinstance(speculator.adapter, CandidateSelector)
    assert isinstance(speculator.adapter.hidden_projection.weights, FullPrecisionMatrix)
    assert isinstance(speculator.draft_model.context_projection.weights, HybridMatrix)

    with pytest.raises(ValueError, match="no parts named vision"):
        run("unknown", "vision")


def test_quantize_rejects_quantized_models(tmp_path: Path) -> None:
    with jax.set_mesh(ShardingConfig.replicated().mesh):
        _speculator().save(tmp_path / "source")
    quantize(tmp_path / "source", tmp_path / "quantized", QuantizationFormat.INT4, group_size=GROUP_SIZE)
    with pytest.raises(TypeError, match="already quantized"):
        quantize(tmp_path / "quantized", tmp_path / "twice", QuantizationFormat.INT8, group_size=GROUP_SIZE)


@pytest.mark.parametrize("hadamard_block_size", [None, 64])
def test_quantize_configures_hadamard(tmp_path: Path, hadamard_block_size: Literal[64] | None) -> None:
    sharding_config = ShardingConfig.replicated()
    with jax.set_mesh(sharding_config.mesh):
        _mixture_language_model().save(tmp_path / "source")
    quantize(
        tmp_path / "source",
        tmp_path / "quantized",
        QuantizationFormat.INT8,
        group_size=GROUP_SIZE,
        hadamard_block_size=hadamard_block_size,
    )
    with jax.set_mesh(sharding_config.mesh):
        model = LanguageModel.load(tmp_path / "quantized", sharding_config)
    embedding = model.decoder.embedding
    assert isinstance(embedding, UntiedEmbedding)
    for matrix, processing_mode in (
        (embedding.input_embedding, IncoherenceProcessingMode.OUTPUT),
        (embedding.output_embedding, IncoherenceProcessingMode.INPUT),
    ):
        if hadamard_block_size is None:
            assert isinstance(matrix, IntMatrix)
        else:
            assert isinstance(matrix, HybridMatrix)
            assert matrix.spec.incoherence_spec == HadamardSpec(hadamard_block_size, processing_mode)
