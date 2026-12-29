from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from lalamo.module import LalamoModule
from lalamo.modules.decoder import Decoder
from lalamo.modules.embedding import UntiedEmbedding
from lalamo.modules.engram import Engram
from lalamo.modules.hyper_connection import HyperConnection, HyperHead, StreamGates
from lalamo.modules.mlp import MixtureOfExperts
from lalamo.modules.token_mixers.attention import Attention
from lalamo.modules.token_mixers.latent_attention import rotary_first
from lalamo.modules.token_mixers.sparse_attention import SparseAttention
from lalamo.modules.transformer_layer import Sublayer, TransformerLayer
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.surgery import load_as, load_as_at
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

    return replace(
        module,
        products=jnp.asarray(product_limbs),
        ngram_embedding=load_input_embedding_matrix(
            module.ngram_embedding, weights, path / "multi_head_embedding.embedding", implementation=implementation
        ),
        lookup_norm=replace(module.lookup_norm, scales=scales("lookup_per_head_norms", len(config.head_vocab_sizes))),
        key_value_projection=load_linear(
            module.key_value_projection,
            weights,
            path,
            [*(f"key_projs.{i}" for i in range(stream_count)), "value_proj"],
            implementation=implementation,
        ),
        key_norm=replace(module.key_norm, scales=scales("norm_key", stream_count)),
        query_norm=replace(module.query_norm, scales=scales("norm_query", stream_count)),
        value_norm=replace(module.value_norm, scales=weights[path / "unified_pre_gamma"]),
        stream_scales=jnp.stack([weights[path / "unified_per_hc_scales" / i] for i in range(stream_count)]),
    )


def load_hy_attention(
    mixer: Attention | SparseAttention,
    weights: Mapping[str, Array],
    path: ParameterPath,
    *,
    implementation: CompressionImplementation,
) -> Attention | SparseAttention:
    attention = mixer.attention if isinstance(mixer, SparseAttention) else mixer
    latent = attention.latent_projection
    assert latent is not None
    linear = partial(load_linear, implementation=implementation)
    indexer_keys = indexer_queries = ()
    if isinstance(mixer, SparseAttention):
        indexer_keys = ("compressed_indexer.token_key_projection", "compressed_indexer.head_weight_projection")
        indexer_queries = ("compressed_indexer.query_projection",)
    attention = replace(
        attention,
        qkvg_projection=linear(
            attention.qkvg_projection,
            weights,
            path,
            ["q_a_proj", "kv_a_proj_with_mqa", *indexer_keys, "linear_gate"],
        ),
        latent_projection=replace(
            latent,
            query_norm=load_rmsnorm(latent.query_norm, weights, path / "q_a_layernorm"),
            key_value_norm=load_rmsnorm(latent.key_value_norm, weights, path / "kv_a_layernorm"),
            query_projection=linear(latent.query_projection, weights, path, ["q_b_proj", *indexer_queries]),
            key_value_projection=linear(latent.key_value_projection, weights, path / "kv_b_proj"),
        ),
        sinks=weights[path / "learnable_sink_param"],
        out_projection=linear(attention.out_projection, weights, path / "o_proj"),
    )
    if isinstance(mixer, Attention):
        return attention

    indexer = mixer.indexer
    pooling = indexer.gated_pooling
    assert pooling is not None
    indexer_path = path / "compressed_indexer"
    return replace(
        mixer,
        attention=attention,
        indexer=replace(
            indexer,
            key_norm=replace(
                indexer.key_norm,
                scales=rotary_first(weights[indexer_path / "key_norm.weight"], latent.config.rope_dim),
            ),
            gated_pooling=replace(
                pooling,
                norm=load_rmsnorm(pooling.norm, weights, indexer_path / "token_key_norm"),
                value_gate_projection=linear(
                    pooling.value_gate_projection,
                    weights,
                    indexer_path,
                    ["key_value_projection", "key_gate_projection"],
                ),
                position_bias=weights[indexer_path / "intra_group_ape"],
            ),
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

    def load_sublayer(sublayer: Sublayer, body: LalamoModule, name: str, pre_norm: str, post_norm: str) -> Sublayer:
        connection = sublayer.connection
        assert isinstance(connection, HyperConnection)
        gates = load_stream_gates(connection.gates, weights, path / f"hc_{name}_layer.hc_pre.hc")
        return replace(
            sublayer,
            connection=replace(connection, gates=gates),
            pre_norm=load_optional_rmsnorm(sublayer.pre_norm, weights, path / pre_norm),
            body=body,
            post_norm=load_optional_rmsnorm(sublayer.post_norm, weights, path / post_norm),
        )

    prologue = layer.prologue
    if prologue:
        (engram,) = prologue
        assert isinstance(engram, Engram)
        prologue = (
            load_engram(engram, weights, path / "engram_layer", index + 1, engram_seed, implementation=implementation),
        )
    mixer = layer.mixer.body
    assert isinstance(mixer, Attention | SparseAttention)
    attention = load_hy_attention(mixer, weights, path / "self_attn", implementation=implementation)
    mlp_layer = layer.mlp
    assert mlp_layer is not None
    mlp = load_mlp(
        mlp_layer.body, weights, path / "mlp", "up_proj", "gate_proj", "down_proj", implementation=implementation
    )
    post_norm = "mlp.combine_output_norm" if isinstance(mlp, MixtureOfExperts) else "mlp.post_fc2_norm"
    return load_as_at(
        lambda m: (m.prologue, m.mixer, m.mlp),
        layer,
        (
            prologue,
            load_sublayer(layer.mixer, attention, "attn", "input_layernorm", "self_attn.post_proj_norm"),
            load_sublayer(mlp_layer, mlp, "mlp", "post_attention_layernorm", post_norm),
        ),
    )


def load_hy_v4_flash_decoder(
    decoder: Decoder,
    weights: Mapping[str, Array],
    engram_seed: int,
    *,
    implementation: CompressionImplementation = CompressionImplementation.INFERENCE,
) -> Decoder:
    transformer = decoder.transformer
    head = transformer.residual_head
    assert isinstance(head, HyperHead) and isinstance(decoder.embedding, UntiedEmbedding)
    embedding = load_untied_embedding(
        decoder.embedding,
        weights,
        ParameterPath("model.embed_tokens"),
        ParameterPath("lm_head"),
        implementation=implementation,
    )
    gates = load_stream_gates(head.gates, weights, ParameterPath("model.hc_head.hc_head"))
    layers = tuple(
        load_hy_layer(layer, weights, index, engram_seed, implementation=implementation)
        for index, layer in enumerate(transformer.layers)
    )
    return replace(
        decoder,
        embedding=load_as(decoder.embedding, embedding),
        transformer=replace(
            transformer,
            layers=layers,
            residual_head=replace(head, gates=gates),
            output_norm=load_optional_rmsnorm(transformer.output_norm, weights, ParameterPath("model.norm")),
        ),
    )
