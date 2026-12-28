from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from lalamo.modules.decoder import Decoder
from lalamo.modules.embedding import UntiedEmbedding
from lalamo.modules.engram import Engram
from lalamo.modules.hyper_connection import HyperConnection, HyperHead, StreamGates
from lalamo.modules.mlp import MixtureOfExperts
from lalamo.modules.token_mixers.attention import Attention
from lalamo.modules.token_mixers.sparse_attention import GatedIndexer, SparseAttention
from lalamo.modules.transformer_layer import TransformerLayer
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.surgery import load_as_at
from lalamo.weight_matrix import CompressionImplementation

from .huggingface import (
    load_input_embedding_matrix,
    load_linear,
    load_mlp,
    load_optional_rmsnorm,
    load_rmsnorm,
    load_untied_embedding,
)

__all__ = ["load_hy_v4_flash_decoder"]


def load_stream_gates(gates: StreamGates, weights: Mapping[str, Array], prefix: ParameterPath) -> StreamGates:
    return load_as_at(
        lambda m: (m.weights, m.scales, m.biases),
        gates,
        (weights[f"{prefix}_fn"], weights[f"{prefix}_scale"], weights[f"{prefix}_base"]),
    )


def load_engram(
    module: Engram,
    weights: Mapping[str, Array],
    path: ParameterPath,
    layer_id: int,
    seed: int,
    *,
    implementation: CompressionImplementation,
) -> Engram:
    config = module.config
    token_map = np.asarray(weights[path / "lookup_table"])
    if token_map.ndim != 1 or not config.pad_token_id < token_map.size <= config.token_vocab_size:
        raise ValueError(f"Invalid Engram lookup table size at {path}.")
    if token_map.dtype not in (np.int32, np.int64) or token_map.min() < 0 or token_map.max() > np.iinfo(np.int32).max:
        raise ValueError(f"Invalid Engram token ids at {path}.")
    vocab_size = int(token_map.max()) + 1
    token_map = np.pad(
        token_map, (0, config.token_vocab_size - token_map.size), constant_values=token_map[config.pad_token_id]
    )
    bound = np.iinfo(np.int64).max // vocab_size // 2
    rng = np.random.default_rng(seed + 10007 * layer_id)
    multipliers = rng.integers(0, bound, size=config.ngram_size) * 2 + 1
    # Store each token's 64-bit products as two 32-bit limbs so hashing works with JAX x64 disabled.
    products = token_map[:, None] * multipliers
    product_limbs = np.stack([products, products >> 32], axis=-1).astype(np.uint32)
    stream_count, _ = module.stream_scales.shape

    def scales(name: str, count: int) -> Array:
        return jnp.stack([weights[path / name / i / "weight"] for i in range(count)])

    return load_as_at(
        lambda m: (
            m.products,
            m.ngram_embedding,
            m.lookup_norm.scales,
            m.key_value_projection,
            m.key_norm.scales,
            m.query_norm.scales,
            m.value_norm.scales,
            m.stream_scales,
        ),
        module,
        (
            jnp.asarray(product_limbs),
            load_input_embedding_matrix(
                module.ngram_embedding, weights, path / "multi_head_embedding.embedding", implementation=implementation
            ),
            scales("lookup_per_head_norms", len(config.head_vocab_sizes)),
            load_linear(
                module.key_value_projection,
                weights,
                path,
                [*(f"key_projs.{i}" for i in range(stream_count)), "value_proj"],
                implementation=implementation,
            ),
            scales("norm_key", stream_count),
            scales("norm_query", stream_count),
            weights[path / "unified_pre_gamma"],
            jnp.stack([weights[path / "unified_per_hc_scales" / i] for i in range(stream_count)]),
        ),
    )


def load_latent_attention(
    module: Attention, weights: Mapping[str, Array], path: ParameterPath, *, implementation: CompressionImplementation
) -> Attention:
    latent = module.latent_projection
    assert latent is not None
    linear = partial(load_linear, implementation=implementation)
    return load_as_at(
        lambda m: (m.qkvg_projection, m.latent_projection, m.sinks, m.out_projection),
        module,
        (
            linear(module.qkvg_projection, weights, path, ["q_a_proj", "kv_a_proj_with_mqa", "linear_gate"]),
            replace(
                latent,
                query_norm=load_rmsnorm(latent.query_norm, weights, path / "q_a_layernorm"),
                key_value_norm=load_rmsnorm(latent.key_value_norm, weights, path / "kv_a_layernorm"),
                query=linear(latent.query, weights, path / "q_b_proj"),
                key_value=linear(latent.key_value, weights, path / "kv_b_proj"),
            ),
            weights[path / "learnable_sink_param"],
            linear(module.out_projection, weights, path / "o_proj"),
        ),
    )


def load_hy_layer(
    layer: TransformerLayer,
    weights: Mapping[str, Array],
    index: int,
    engram_seed: int,
    *,
    implementation: CompressionImplementation,
) -> TransformerLayer:
    path = ParameterPath("model.layers") / index
    attention_path = path / "self_attn"
    mlp_path = path / "mlp"
    mixer = layer.mixer.body
    if isinstance(mixer, SparseAttention):
        indexer = mixer.indexer
        assert isinstance(indexer, GatedIndexer)
        indexer_path = attention_path / "compressed_indexer"
        linear = partial(load_linear, implementation=implementation)
        attention = load_as_at(
            lambda m: (m.attention, m.indexer),
            mixer,
            (
                load_latent_attention(mixer.attention, weights, attention_path, implementation=implementation),
                replace(
                    indexer,
                    query=linear(indexer.query, weights, indexer_path / "query_projection"),
                    token_key_and_weight=linear(
                        indexer.token_key_and_weight,
                        weights,
                        indexer_path,
                        ["token_key_projection", "head_weight_projection"],
                    ),
                    token_key_norm=load_rmsnorm(indexer.token_key_norm, weights, indexer_path / "token_key_norm"),
                    value_gate=linear(
                        indexer.value_gate, weights, indexer_path, ["key_value_projection", "key_gate_projection"]
                    ),
                    position_bias=weights[indexer_path / "intra_group_ape"],
                    key_norm=load_rmsnorm(indexer.key_norm, weights, indexer_path / "key_norm"),
                ),
            ),
        )
    else:
        assert isinstance(mixer, Attention)
        attention = load_latent_attention(mixer, weights, attention_path, implementation=implementation)

    mlp_layer = layer.required_mlp
    mlp = load_mlp(
        mlp_layer.body, weights, mlp_path, "up_proj", "gate_proj", "down_proj", implementation=implementation
    )
    post_norm = "combine_output_norm" if isinstance(mlp, MixtureOfExperts) else "post_fc2_norm"
    prologue = layer.prologue
    if prologue:
        (engram,) = prologue
        assert isinstance(engram, Engram)
        prologue = (
            load_engram(engram, weights, path / "engram_layer", index + 1, engram_seed, implementation=implementation),
        )
    mixer_connection = layer.mixer.connection
    mlp_connection = mlp_layer.connection
    assert isinstance(mixer_connection, HyperConnection) and isinstance(mlp_connection, HyperConnection)
    mixer_layer = replace(
        layer.mixer,
        connection=replace(
            mixer_connection,
            gates=load_stream_gates(mixer_connection.gates, weights, path / "hc_attn_layer.hc_pre.hc"),
        ),
        pre_norm=load_optional_rmsnorm(layer.mixer.pre_norm, weights, path / "input_layernorm"),
        body=attention,
        post_norm=load_optional_rmsnorm(layer.mixer.post_norm, weights, attention_path / "post_proj_norm"),
    )
    mlp_layer = replace(
        mlp_layer,
        connection=replace(
            mlp_connection, gates=load_stream_gates(mlp_connection.gates, weights, path / "hc_mlp_layer.hc_pre.hc")
        ),
        pre_norm=load_optional_rmsnorm(mlp_layer.pre_norm, weights, path / "post_attention_layernorm"),
        body=mlp,
        post_norm=load_optional_rmsnorm(mlp_layer.post_norm, weights, mlp_path / post_norm),
    )
    return load_as_at(lambda m: (m.prologue, m.mixer, m.required_mlp), layer, (prologue, mixer_layer, mlp_layer))


def load_hy_v4_flash_decoder(
    decoder: Decoder,
    weights: Mapping[str, Array],
    engram_seed: int,
    *,
    implementation: CompressionImplementation = CompressionImplementation.INFERENCE,
) -> Decoder:
    head = decoder.transformer.residual_head
    norm = decoder.transformer.output_norm
    assert isinstance(head, HyperHead) and isinstance(decoder.embedding, UntiedEmbedding) and norm is not None
    return load_as_at(
        lambda m: (m.embedding, m.transformer.layers, m.transformer.residual_head, m.transformer.output_norm),
        decoder,
        (
            load_untied_embedding(
                decoder.embedding,
                weights,
                ParameterPath("model.embed_tokens"),
                ParameterPath("lm_head"),
                implementation=implementation,
            ),
            tuple(
                load_hy_layer(layer, weights, index, engram_seed, implementation=implementation)
                for index, layer in enumerate(decoder.transformer.layers)
            ),
            replace(head, gates=load_stream_gates(head.gates, weights, ParameterPath("model.hc_head.hc_head"))),
            load_rmsnorm(norm, weights, ParameterPath("model.norm")),
        ),
    )
