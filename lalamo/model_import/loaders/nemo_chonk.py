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
from lalamo.modules.residual import ResidualHeadBase, WideResidualConnection, WideResidualHead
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
    conv_weights = jnp.concatenate([weights_dict[path / f"{name}_conv1d.weight"] for name in "qkv"])
    scales = weights_dict[path / "o_norm.weight"].reshape(module.num_heads, module.value_head_dim)
    return replace(
        module,
        in_proj=load_linear(module.in_proj, weights_dict, path, ["wq", "wk", "wv", "wo_gate", "w_beta", "w_decay"]),
        conv=replace(module.conv, weights=conv_weights),
        dt_bias=weights_dict[path / "decay.dt_bias"],
        a_log=weights_dict[path / "decay.A_log"],
        norm=replace(module.norm, scales=scales),
        out_proj=load_linear(module.out_proj, weights_dict, path / "wo"),
    )


def load_nemo_chonk_attention(
    module: SparseAttention, weights_dict: Mapping[str, Array], path: ParameterPath
) -> SparseAttention:
    attention, indexer = module.attention, module.indexer
    assert isinstance(indexer, WeightedSparseAttentionIndexer)
    indexer_path = path / "indexer"
    return replace(
        module,
        attention=replace(
            attention,
            qkvg_projection=load_linear(
                attention.qkvg_projection,
                weights_dict,
                path,
                ["wq", "wk", "wv", "indexer.wk", "indexer.weights_proj"],
            ),
            out_projection=load_linear(attention.out_projection, weights_dict, path / "wo"),
        ),
        indexer=replace(
            indexer,
            query_norm=replace(
                indexer.query_norm,
                scales=weights_dict[indexer_path / "q_input_norm.weight"],
                biases=weights_dict[indexer_path / "q_input_norm.bias"],
            ),
            query_projection=load_linear(indexer.query_projection, weights_dict, indexer_path / "wq_b"),
            key_norm=replace(
                indexer.key_norm,
                scales=weights_dict[indexer_path / "k_norm.weight"],
                biases=weights_dict[indexer_path / "k_norm.bias"],
            ),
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

    experts = module.routed_experts
    return replace(
        module,
        router=load_linear(module.router, weights_dict, path / "gate"),
        expert_bias=weights_dict[path / "router_biases"],
        latent_projection=replace(
            latent,
            down_projection=load_linear(latent.down_projection, weights_dict, path / "routed_expert_down_proj"),
            norm=load_rmsnorm(latent.norm, weights_dict, path / "routed_expert_norm"),
            up_projection=load_linear(latent.up_projection, weights_dict, path / "routed_expert_up_proj"),
        ),
        routed_experts=replace(
            experts,
            up_projection=load_experts(experts.up_projection, "w1"),
            down_projection=load_experts(experts.down_projection, "w2"),
        ),
    )


def load_wide_residual_head(
    head: ResidualHeadBase, weights_dict: Mapping[str, Array], path: ParameterPath
) -> WideResidualHead:
    assert isinstance(head, WideResidualHead)
    return replace(head, read_logits=weights_dict[path / "read_logit"])


def load_nemo_chonk_sublayer(
    sublayer: Sublayer,
    body: LalamoModule,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
    name: Literal["attention", "ffn"],
) -> Sublayer:
    connection = sublayer.connection
    assert isinstance(connection, WideResidualConnection) and sublayer.pre_norm is not None
    connection_path = path / f"{name}_connection"
    return replace(
        sublayer,
        pre_norm=load_rmsnorm(sublayer.pre_norm, weights_dict, path / f"{name}_norm"),
        connection=replace(
            connection,
            reader=load_wide_residual_head(connection.reader, weights_dict, connection_path / "reader"),
            write_logits=weights_dict[connection_path / "writer.write_logit"],
            retention_logits=weights_dict[connection_path / "writer.discount.retention_logit"],
        ),
        body=body,
    )


def load_nemo_chonk_layer(layer: TransformerLayer, weights_dict: Mapping[str, Array], index: int) -> TransformerLayer:
    mixer_path = ParameterPath("layers") / index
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

    dense = layer.mlp.body
    assert isinstance(dense, DenseMLP)
    pre_mixer_mlp = layer.pre_mixer_mlp
    if pre_mixer_mlp is None:
        mlp_path = ParameterPath("layers") / (index + 1)
        dense_path = mlp_path / "ffn.ffn"
    else:
        mlp_path = mixer_path
        dense_path = mlp_path / "shared_experts"
        assert isinstance(pre_mixer_mlp.body, MixtureOfExperts)
        pre_mixer_mlp = replace(
            pre_mixer_mlp,
            residual_head=load_wide_residual_head(
                pre_mixer_mlp.residual_head, weights_dict, mlp_path / "shortcut_moe_reader"
            ),
            norm=load_rmsnorm(pre_mixer_mlp.norm, weights_dict, mlp_path / "shortcut_moe_pre_norm"),
            body=load_nemo_chonk_moe(pre_mixer_mlp.body, weights_dict, mlp_path),
        )
    mlp_body = replace(
        dense,
        up_projection=load_linear(dense.up_projection, weights_dict, dense_path / "w1"),
        down_projection=load_linear(dense.down_projection, weights_dict, dense_path / "w2"),
    )
    mlp = load_nemo_chonk_sublayer(layer.mlp, mlp_body, weights_dict, mlp_path, "ffn")
    return replace(layer, mixer=mixer, mlp=mlp, pre_mixer_mlp=pre_mixer_mlp)


def load_nemo_chonk_decoder(decoder: Decoder, weights_dict: Mapping[str, Array]) -> Decoder:
    transformer = decoder.transformer
    assert isinstance(decoder.embedding, UntiedEmbedding)
    assert transformer.output_norm is not None
    layers = []
    index = 0
    for layer in transformer.layers:
        # Both MLP kinds count towards the next index, but routed experts share their mixer's prefix.
        layers.append(load_nemo_chonk_layer(layer, weights_dict, index))
        index += 1 if layer.mlp is None else 2
    return load_as_at(
        lambda m: (m.embedding, m.transformer.layers, m.transformer.residual_head, m.transformer.output_norm),
        decoder,
        (
            load_untied_embedding(
                decoder.embedding, weights_dict, ParameterPath("tok_embeddings"), ParameterPath("output")
            ),
            tuple(layers),
            load_wide_residual_head(transformer.residual_head, weights_dict, ParameterPath("wide_residual_readout")),
            load_rmsnorm(transformer.output_norm, weights_dict, ParameterPath("norm")),
        ),
    )
