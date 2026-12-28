from collections.abc import Mapping
from dataclasses import replace
from typing import Literal

import jax.numpy as jnp
from jaxtyping import Array

from lalamo.module import LalamoModule
from lalamo.modules.decoder import Decoder
from lalamo.modules.embedding import UntiedEmbedding
from lalamo.modules.linear import Linear
from lalamo.modules.mlp import DenseMLP, MixtureOfExperts
from lalamo.modules.residual import WideResidualConnection, WideResidualHead
from lalamo.modules.token_mixers.deltanet import DeltaNet
from lalamo.modules.token_mixers.sparse_attention import SparseAttention, WeightedSparseAttentionIndexer
from lalamo.modules.transformer_layer import Sublayer, TransformerLayer
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.surgery import load_as_at

from .common import load_linear_matrix
from .huggingface import load_linear, load_rmsnorm, load_untied_embedding
from .utils import decode_mxfp4

__all__ = ["load_nemo_chonk_decoder"]


def load_nemo_chonk_delta_net(module: DeltaNet, weights_dict: Mapping[str, Array], path: ParameterPath) -> DeltaNet:
    assert module.norm.scales is not None
    return load_as_at(
        lambda m: (m.in_proj, m.conv.weights, m.dt_bias, m.a_log, m.norm.scales, m.out_proj),
        module,
        (
            load_linear(module.in_proj, weights_dict, path, ["wq", "wk", "wv", "wo_gate", "w_beta", "w_decay"]),
            jnp.concatenate([weights_dict[path / f"{name}_conv1d.weight"] for name in "qkv"]),
            weights_dict[path / "decay.dt_bias"],
            weights_dict[path / "decay.A_log"],
            weights_dict[path / "o_norm.weight"].reshape(module.norm.scales.shape),
            load_linear(module.out_proj, weights_dict, path / "wo"),
        ),
    )


def load_nemo_chonk_indexer(
    module: WeightedSparseAttentionIndexer, weights_dict: Mapping[str, Array], path: ParameterPath
) -> WeightedSparseAttentionIndexer:
    return load_as_at(
        lambda m: (
            m.query_norm.scales,
            m.query_norm.biases,
            m.query_projection,
            m.key_projection,
            m.key_norm.scales,
            m.key_norm.biases,
        ),
        module,
        (
            weights_dict[path / "q_input_norm.weight"],
            weights_dict[path / "q_input_norm.bias"],
            load_linear(module.query_projection, weights_dict, path / "wq_b"),
            load_linear(module.key_projection, weights_dict, path, ["wk", "weights_proj"]),
            weights_dict[path / "k_norm.weight"],
            weights_dict[path / "k_norm.bias"],
        ),
    )


def load_nemo_chonk_attention(
    module: SparseAttention, weights_dict: Mapping[str, Array], path: ParameterPath
) -> SparseAttention:
    assert isinstance(module.indexer, WeightedSparseAttentionIndexer)
    return load_as_at(
        lambda m: (m.attention.qkvg_projection, m.attention.out_projection, m.indexer),
        module,
        (
            load_linear(module.attention.qkvg_projection, weights_dict, path, ["wq", "wk", "wv"]),
            load_linear(module.attention.out_projection, weights_dict, path / "wo"),
            load_nemo_chonk_indexer(module.indexer, weights_dict, path / "indexer"),
        ),
    )


def load_nemo_chonk_moe(
    module: MixtureOfExperts, weights_dict: Mapping[str, Array], path: ParameterPath
) -> MixtureOfExperts:
    latent = module.latent_projection
    assert latent is not None

    def load_experts(projection: Linear, name: str) -> Linear:
        def unpack(expert: int) -> Array:
            prefix = path / "experts" / expert / name
            scales = weights_dict[prefix / "weight_scale"].view(jnp.uint8)
            blocks = weights_dict[prefix / "weight"].reshape(*scales.shape, -1)
            return decode_mxfp4(blocks, scales, dtype=jnp.bfloat16, flatten=True)

        return load_linear_matrix(projection, jnp.stack([unpack(i) for i in range(module.config.num_routed_experts)]))

    return load_as_at(
        lambda m: (
            m.router,
            m.expert_bias,
            m.latent_projection,
            m.routed_experts.up_projection,
            m.routed_experts.down_projection,
        ),
        module,
        (
            load_linear(module.router, weights_dict, path / "gate"),
            weights_dict[path / "router_biases"],
            replace(
                latent,
                down_projection=load_linear(latent.down_projection, weights_dict, path / "routed_expert_down_proj"),
                norm=load_rmsnorm(latent.norm, weights_dict, path / "routed_expert_norm"),
                up_projection=load_linear(latent.up_projection, weights_dict, path / "routed_expert_up_proj"),
            ),
            load_experts(module.routed_experts.up_projection, "w1"),
            load_experts(module.routed_experts.down_projection, "w2"),
        ),
    )


def load_wide_residual_head(
    head: WideResidualHead, weights_dict: Mapping[str, Array], path: ParameterPath
) -> WideResidualHead:
    return load_as_at(lambda h: (h.read_logits,), head, (weights_dict[path / "read_logit"],))


def load_wide_residual_connection(
    connection: WideResidualConnection, weights_dict: Mapping[str, Array], path: ParameterPath
) -> WideResidualConnection:
    return load_as_at(
        lambda c: (c.reader, c.write_logits, c.retention_logits),
        connection,
        (
            load_wide_residual_head(connection.reader, weights_dict, path / "reader"),
            weights_dict[path / "writer.write_logit"],
            weights_dict[path / "writer.discount.retention_logit"],
        ),
    )


def load_nemo_chonk_mlp(module: DenseMLP, weights_dict: Mapping[str, Array], path: ParameterPath) -> DenseMLP:
    return replace(
        module,
        up_projection=load_linear(module.up_projection, weights_dict, path / "w1"),
        down_projection=load_linear(module.down_projection, weights_dict, path / "w2"),
    )


def load_nemo_chonk_sublayer(
    sublayer: Sublayer,
    body: LalamoModule,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
    name: Literal["attention", "ffn"],
) -> Sublayer:
    connection = sublayer.connection
    assert isinstance(connection, WideResidualConnection) and sublayer.pre_norm is not None
    return load_as_at(
        lambda m: (m.pre_norm, m.connection, m.body),
        sublayer,
        (
            load_rmsnorm(sublayer.pre_norm, weights_dict, path / f"{name}_norm"),
            load_wide_residual_connection(connection, weights_dict, path / f"{name}_connection"),
            body,
        ),
    )


def load_nemo_chonk_layer(
    layer: TransformerLayer, weights_dict: Mapping[str, Array], mixer_path: ParameterPath, mlp_path: ParameterPath
) -> TransformerLayer:
    match layer.mixer.body:
        case DeltaNet() as delta_net:
            mixer_body = load_nemo_chonk_delta_net(delta_net, weights_dict, mixer_path / "attention")
        case SparseAttention() as attention:
            mixer_body = load_nemo_chonk_attention(attention, weights_dict, mixer_path / "attention")
        case _:
            raise TypeError(f"Unexpected mixer {type(layer.mixer.body).__name__}.")
    mixer = load_nemo_chonk_sublayer(layer.mixer, mixer_body, weights_dict, mixer_path, "attention")
    if layer.mlp is None:
        return replace(layer, mixer=mixer)

    assert isinstance(layer.mlp.body, DenseMLP)
    pre_mixer_mlp = layer.pre_mixer_mlp
    if pre_mixer_mlp is None:
        mlp_body = load_nemo_chonk_mlp(layer.mlp.body, weights_dict, mlp_path / "ffn.ffn")
    else:
        assert isinstance(pre_mixer_mlp.residual_head, WideResidualHead)
        assert isinstance(pre_mixer_mlp.body, MixtureOfExperts)
        mlp_body = load_nemo_chonk_mlp(layer.mlp.body, weights_dict, mlp_path / "shared_experts")
        pre_mixer_mlp = replace(
            pre_mixer_mlp,
            residual_head=load_wide_residual_head(
                pre_mixer_mlp.residual_head, weights_dict, mlp_path / "shortcut_moe_reader"
            ),
            norm=load_rmsnorm(pre_mixer_mlp.norm, weights_dict, mlp_path / "shortcut_moe_pre_norm"),
            body=load_nemo_chonk_moe(pre_mixer_mlp.body, weights_dict, mlp_path),
        )
    mlp = load_nemo_chonk_sublayer(layer.mlp, mlp_body, weights_dict, mlp_path, "ffn")
    return replace(layer, mixer=mixer, mlp=mlp, pre_mixer_mlp=pre_mixer_mlp)


def load_nemo_chonk_decoder(
    decoder: Decoder, weights_dict: Mapping[str, Array], block_indices: tuple[tuple[int, int], ...]
) -> Decoder:
    transformer = decoder.transformer
    assert isinstance(decoder.embedding, UntiedEmbedding)
    assert isinstance(transformer.residual_head, WideResidualHead)
    assert transformer.output_norm is not None
    layers_path = ParameterPath("layers")
    return load_as_at(
        lambda m: (m.embedding, m.transformer.layers, m.transformer.residual_head, m.transformer.output_norm),
        decoder,
        (
            load_untied_embedding(
                decoder.embedding, weights_dict, ParameterPath("tok_embeddings"), ParameterPath("output")
            ),
            tuple(
                load_nemo_chonk_layer(layer, weights_dict, layers_path / mixer_index, layers_path / mlp_index)
                for layer, (mixer_index, mlp_index) in zip(transformer.layers, block_indices, strict=True)
            ),
            load_wide_residual_head(transformer.residual_head, weights_dict, ParameterPath("wide_residual_readout")),
            load_rmsnorm(transformer.output_norm, weights_dict, ParameterPath("norm")),
        ),
    )
