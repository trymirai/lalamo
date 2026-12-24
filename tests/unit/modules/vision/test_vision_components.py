"""Each vision building block against its HuggingFace counterpart, with shared random weights."""

import numpy as np
import pytest
import torch
from jaxtyping import Array
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionPatchEmbedder

from lalamo.modules.token_mixer import AttentionImplementation, MixerForwardPassConfig
from lalamo.modules.vision import (
    ImageGrid,
    InterpolatedPositionEmbedding,
    InterpolatedPositionEmbeddingConfig,
    PositionEmbeddingGridOrder,
    PositionEmbeddingPadding,
    VisionRoPEConfig,
)
from tests.common import assert_close, tolerance

from .common import (
    GRID_CASES,
    hf_block,
    hf_cu_seqlens,
    hf_grid_thw,
    hf_position_embeddings,
    hf_rotary_embeddings,
    keychain,
    lalamo_encoder,
    random_patches,
    sharding_config,
    tiny_hf_vision_model,
    to_jax,
    to_torch,
)

GRID_PARAMS = [pytest.param(grids, id=name) for name, grids in GRID_CASES.items()]


def _assert_matches(result: Array, reference: torch.Tensor, name: str) -> None:
    with tolerance(atol=1e-4, rtol=1e-4):
        assert_close(result=result, reference=to_jax(reference), operation_name=name)


def _hidden_states(grids: tuple[ImageGrid, ...]) -> Array:
    """Realistic layer inputs: patch embeddings plus position embeddings, as the encoder computes them."""
    result = lalamo_encoder()(random_patches(grids), grids, return_activation_trace=True, keychain=keychain())
    assert result.activation_trace is not None
    first_layer, *_ = result.activation_trace.layer_results
    assert first_layer.activation_trace is not None
    return first_layer.activation_trace.inputs


@pytest.mark.parametrize("has_class_token", [False, True])
def test_rope_offset_applies_only_to_patches(*, has_class_token: bool) -> None:
    rope = VisionRoPEConfig(base=10_000.0, head_dim=4, position_offset=2)
    embeddings = rope.compute_positional_embeddings((ImageGrid(1, 1, 1),), 1, has_class_token=has_class_token)
    np.testing.assert_allclose(embeddings.cosines[-1], np.cos(2.0))
    if has_class_token:
        np.testing.assert_array_equal(embeddings.cosines[0], 1.0)


@pytest.mark.parametrize("grids", GRID_PARAMS)
def test_rope(grids: tuple[ImageGrid, ...]) -> None:
    encoder = lalamo_encoder()
    embeddings = encoder.config.rope_config.compute_positional_embeddings(grids, encoder.config.spatial_merge_size)
    reference_cosines, reference_sines = hf_rotary_embeddings(tiny_hf_vision_model(), grids)
    _assert_matches(embeddings.cosines, reference_cosines, "RoPE cosines")
    _assert_matches(embeddings.sines, reference_sines, "RoPE sines")


@pytest.mark.parametrize("grids", GRID_PARAMS)
def test_position_embedding(grids: tuple[ImageGrid, ...]) -> None:
    encoder = lalamo_encoder()
    result = encoder.position_embedding(grids, encoder.config.spatial_merge_size)
    reference = hf_position_embeddings(tiny_hf_vision_model(), grids)
    _assert_matches(result, reference, "Position embedding")


@pytest.mark.parametrize("grids", GRID_PARAMS)
def test_muse_glimmer_position_embedding(grids: tuple[ImageGrid, ...]) -> None:
    config = MuseGlimmerVisionConfig(pos_emb_height=8, pos_emb_width=8, hidden_size=16, patch_size=2)
    torch.manual_seed(0)
    embedder = MuseGlimmerVisionPatchEmbedder(config).eval()
    position_embedding = InterpolatedPositionEmbedding(
        config=InterpolatedPositionEmbeddingConfig(
            num_positions=64,
            align_corners=False,
            padding=PositionEmbeddingPadding.ZEROS,
            grid_order=PositionEmbeddingGridOrder.WIDTH_HEIGHT,
        ),
        sharding_config=sharding_config(),
        table=to_jax(embedder.position_embedding_table.weight),
    )
    # Zero pixels leave only the position embeddings, since the patch projection has no biases.
    num_patches = sum(grid.num_patches for grid in grids)
    reference = embedder(torch.zeros(num_patches, embedder.patch_embedding.in_features), hf_grid_thw(grids))

    # Glimmer keeps patches in raster order until its final merge, while lalamo orders them by merge block.
    frames = [grid for grid in grids for _ in range(grid.num_frames)]
    offsets = np.cumsum([0, *(grid.patches_per_frame for grid in frames)])[:-1]
    coordinates = [grid.patch_coordinates(config.merge_size) for grid in frames]
    raster_indices = np.concatenate(
        [
            offset + rows * grid.width_in_patches + cols
            for offset, grid, (rows, cols) in zip(offsets, frames, coordinates, strict=True)
        ],
    )
    result = position_embedding(grids, config.merge_size)
    _assert_matches(result, reference[torch.from_numpy(raster_indices)], "Muse Glimmer position embedding")


@pytest.mark.parametrize("grids", GRID_PARAMS)
def test_layer(grids: tuple[ImageGrid, ...]) -> None:
    encoder = lalamo_encoder()
    hidden_states = _hidden_states(grids)
    embeddings = encoder.config.rope_config.compute_positional_embeddings(grids, encoder.config.spatial_merge_size)
    result = encoder.layers[1](
        hidden_states,
        embeddings,
        tuple(hf_cu_seqlens(grids).tolist()),
        MixerForwardPassConfig(attention_implementation=AttentionImplementation.XLA),
        keychain=keychain(),
    )
    reference = hf_block(1)(
        to_torch(hidden_states),
        cu_seqlens=hf_cu_seqlens(grids),
        position_embeddings=hf_rotary_embeddings(tiny_hf_vision_model(), grids),
    )
    _assert_matches(result.outputs, reference, "Layer")
