from collections.abc import Mapping

import jax.numpy as jnp
from einops import rearrange
from jaxtyping import Array

from lalamo.modules.linear import Linear
from lalamo.modules.mlp import UngatedMLP
from lalamo.modules.normalization import Normalization
from lalamo.modules.vision import VisionEncoder, VisionLayer
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.surgery import load_as_at
from lalamo.weight_matrix import ShapeDtypeMatrix

from .huggingface import load_linear

__all__ = ["load_inkling_vision_encoder", "load_qwen3_5_vision_encoder"]


def _load_layer_norm(module: Normalization, weights_dict: Mapping[str, Array], path: ParameterPath) -> Normalization:
    return load_as_at(
        lambda m: (m.scales, m.biases),
        module,
        (weights_dict[path / "weight"], weights_dict[path / "bias"]),
    )


def _load_mlp(
    module: UngatedMLP,
    weights_dict: Mapping[str, Array],
    up: ParameterPath,
    down: ParameterPath,
) -> UngatedMLP:
    up_projection = load_linear(module.up_projection, weights_dict, up)
    down_projection = load_linear(module.down_projection, weights_dict, down)
    return load_as_at(lambda m: (m.up_projection, m.down_projection), module, (up_projection, down_projection))


def _load_layer(
    module: VisionLayer,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> VisionLayer:
    return load_as_at(
        lambda m: (
            m.pre_attention_norm,
            m.attention.qkvg_projection,
            m.attention.out_projection,
            m.pre_mlp_norm,
            m.mlp,
        ),
        module,
        (
            _load_layer_norm(module.pre_attention_norm, weights_dict, path / "norm1"),
            # HF's fused qkv rows already match our [q heads, k heads, v heads] split.
            load_linear(module.attention.qkvg_projection, weights_dict, path / "attn.qkv"),
            load_linear(module.attention.out_projection, weights_dict, path / "attn.proj"),
            _load_layer_norm(module.pre_mlp_norm, weights_dict, path / "norm2"),
            _load_mlp(module.mlp, weights_dict, path / "mlp.linear_fc1", path / "mlp.linear_fc2"),
        ),
    )


def _load_patch_embedding(
    module: Linear,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> Linear:
    # MLX stores Conv3d kernels as (out, t, h, w, c); patches use HF's (c, t, h, w) order.
    weights = weights_dict[path / "weight"]
    if path.startswith("vision_tower."):
        weights = rearrange(weights, "out t h w c -> out c t h w")
    flattened_weights: dict[str, Array] = {
        path / "weight": rearrange(weights, "out c t h w -> out (c t h w)"),
        path / "bias": weights_dict[path / "bias"],
    }
    return load_linear(module, flattened_weights, path)


def load_qwen3_5_vision_encoder(
    module: VisionEncoder,
    weights_dict: Mapping[str, Array],
) -> VisionEncoder:
    if module.merger_norm is None:
        raise ValueError("Qwen vision requires merger normalization.")
    path = ParameterPath("model.visual")
    if "vision_tower.patch_embed.proj.weight" in weights_dict:
        path = ParameterPath("vision_tower")
    return load_as_at(
        lambda m: (m.patch_embedding, m.position_embedding.table, m.layers, m.merger_norm, m.merger_mlp),
        module,
        (
            _load_patch_embedding(module.patch_embedding, weights_dict, path / "patch_embed.proj"),
            weights_dict[path / "pos_embed.weight"],
            tuple(
                _load_layer(layer, weights_dict, path / "blocks" / index) for index, layer in enumerate(module.layers)
            ),
            _load_layer_norm(module.merger_norm, weights_dict, path / "merger.norm"),
            _load_mlp(module.merger_mlp, weights_dict, path / "merger.linear_fc1", path / "merger.linear_fc2"),
        ),
    )


def load_inkling_vision_encoder(module: VisionEncoder, weights: Mapping[str, Array]) -> VisionEncoder:
    if module.pre_encoder_norm is None or module.class_embedding is None:
        raise ValueError("Inkling requires a class token and pre-encoder normalization.")
    # HF stores adjacent channel pairs, width first. Lalamo rotates split halves, height first.
    visual = ParameterPath("model.visual")
    backbone = visual / "backbone"
    dim = module.config.model_dim
    head_dim = module.config.rope_config.head_dim
    indices = jnp.arange(dim).reshape(-1, 2, head_dim // 4, 2)
    rows = rearrange(indices[:, ::-1], "head coord freq pair -> (head pair coord freq)")

    def load_scaled(linear: Linear, path: ParameterPath, scale: Array) -> Linear:
        # Fold LayerScale in float32. A weak template preserves the checkpoint weight dtype.
        weight = weights[path / "weight"]
        gamma = scale.astype(jnp.float32)
        scaled = weight.astype(jnp.float32) * gamma[:, None]
        if isinstance(linear.weights, ShapeDtypeMatrix) and linear.weights.dummy_weights.weak_type:
            scaled = scaled.astype(weight.dtype)
        bias = weights[path / "bias"].astype(jnp.float32) * gamma
        return load_linear(linear, {path / "weight": scaled, path / "bias": bias}, path)

    def load_layer(index: int, layer: VisionLayer) -> VisionLayer:
        path = backbone / "layers" / index
        attention = path / "self_attn"
        qkv: dict[str, Array] = {
            attention / field: jnp.concatenate(
                (
                    weights[attention / "q_proj" / field][rows],
                    weights[attention / "k_proj" / field][rows],
                    weights[attention / "v_proj" / field],
                )
            )
            for field in ("weight", "bias")
        }
        return load_as_at(
            lambda m: (
                m.pre_attention_norm,
                m.attention.qkvg_projection,
                m.attention.out_projection,
                m.pre_mlp_norm,
                m.mlp.up_projection,
                m.mlp.down_projection,
            ),
            layer,
            (
                _load_layer_norm(layer.pre_attention_norm, weights, path / "ln_1"),
                load_linear(layer.attention.qkvg_projection, qkv, attention),
                load_scaled(layer.attention.out_projection, attention / "out_proj", weights[path / "ls_1.gamma"]),
                _load_layer_norm(layer.pre_mlp_norm, weights, path / "ln_2"),
                load_linear(layer.mlp.up_projection, weights, path / "mlp.c_fc"),
                load_scaled(layer.mlp.down_projection, path / "mlp.c_proj", weights[path / "ls_2.gamma"]),
            ),
        )

    cls = weights[backbone / "embeddings.class_embedding"]
    cls_position = weights[backbone / "embeddings.cls_position_embedding"]
    class_embedding = cls.astype(jnp.float32) + cls_position.astype(jnp.float32)
    if module.class_embedding.weak_type:
        class_embedding = class_embedding.astype(cls.dtype)
    patch = backbone / "embeddings.patch_embedding"
    patch_weights = rearrange(weights[patch / "weight"], "out (pixel c) -> out (c pixel)", c=module.config.in_channels)
    return load_as_at(
        lambda m: (
            m.patch_embedding,
            m.position_embedding.table,
            m.class_embedding,
            m.pre_encoder_norm,
            m.layers,
            m.merger_mlp,
        ),
        module,
        (
            load_linear(module.patch_embedding, {patch / "weight": patch_weights}, patch),
            weights[backbone / "embeddings.position_embedding"],
            class_embedding,
            _load_layer_norm(module.pre_encoder_norm, weights, backbone / "ln_pre"),
            tuple(load_layer(index, layer) for index, layer in enumerate(module.layers)),
            _load_mlp(module.merger_mlp, weights, visual / "proj_in", visual / "proj_out"),
        ),
    )
