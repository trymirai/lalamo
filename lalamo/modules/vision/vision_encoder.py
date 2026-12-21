from dataclasses import dataclass, replace
from itertools import accumulate

import equinox as eqx
import jax
import numpy as np
from einops import rearrange
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.exportable import Exportable
from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.mlp import UngatedMLP, UngatedMLPConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.rope import PositionalEmbeddings
from lalamo.modules.token_mixer import AttentionImplementation, MixerForwardPassConfig
from lalamo.modules.utils import call_vmapped
from lalamo.utils.sharding import ShardingConfig
from lalamo.weight_matrix import MatmulConfig

from .image_grid import ImageGrid
from .position_embedding import InterpolatedPositionEmbedding, InterpolatedPositionEmbeddingConfig
from .vision_layer import VisionLayer, VisionLayerConfig, VisionLayerResult
from .vision_rope import VisionRoPEConfig

__all__ = [
    "VisionEncoder",
    "VisionEncoderActivationTrace",
    "VisionEncoderConfig",
    "VisionEncoderResult",
    "VisionProjectionConfig",
    "VisionWindowConfig",
]


class VisionEncoderActivationTrace(Exportable, eqx.Module):
    patch_embeddings: Float[Array, "patches channels"]
    position_embeddings: Float[Array, "patches channels"]
    positional_embeddings: PositionalEmbeddings
    layer_results: tuple[VisionLayerResult, ...]


class VisionEncoderResult(Exportable, eqx.Module):
    outputs: Float[Array, "merged_tokens out_channels"]
    activation_trace: VisionEncoderActivationTrace | None


@dataclass(frozen=True)
class VisionProjectionConfig(LalamoConfig):
    input_dim: int
    normalization_config: NormalizationConfig

    def init(self, initializer: Initializer, output_dim: int) -> "VisionProjection":
        return VisionProjection(
            linear=LinearConfig().init(initializer, self.input_dim, (output_dim,), has_biases=False),
            normalization=self.normalization_config.init(initializer, output_dim),
        )


class VisionProjection(eqx.Module):
    linear: Linear
    normalization: Normalization

    def __call__(
        self, inputs: Float[Array, " channels"], *, forward_pass_config: MatmulConfig, keychain: Keychain
    ) -> Float[Array, " out_channels"]:
        (outputs,) = self.linear(inputs, forward_pass_config=forward_pass_config, keychain=keychain)
        return self.normalization(outputs)


@dataclass(frozen=True)
class VisionWindowConfig(LalamoConfig):
    size_in_patches: int
    layer_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.size_in_patches <= 0:
            raise ValueError("Attention window size must be positive.")

    def partition(self, grids: tuple[ImageGrid, ...], merge_size: int) -> tuple[np.ndarray, tuple[int, ...]]:
        indices, sizes = [], []
        offset = 0
        for grid in grids:
            rows, columns = grid.patch_coordinates(merge_size) // self.size_in_patches
            windows = rows * (columns.max() + 1) + columns
            order = np.argsort(windows, kind="stable")
            lengths = np.unique(windows, return_counts=True)[1].tolist()
            for _ in range(grid.num_frames):
                indices.append(order + offset)
                sizes.extend(lengths)
                offset += grid.patches_per_frame
        return np.concatenate(indices), tuple(accumulate(sizes, initial=0))


@dataclass(frozen=True)
class VisionEncoderConfig(LalamoConfig):
    """Patch embedding, ViT blocks with 2D RoPE, and a patch merger producing output embeddings."""

    patch_embedding_config: LinearConfig
    has_patch_embedding_biases: bool
    has_class_token: bool
    pre_encoder_norm_config: NormalizationConfig | None
    position_embedding_config: InterpolatedPositionEmbeddingConfig
    rope_config: VisionRoPEConfig
    layer_configs: tuple[VisionLayerConfig, ...]
    merger_norm_config: NormalizationConfig | None
    merger_mlp_config: UngatedMLPConfig
    in_channels: int
    temporal_patch_size: int
    patch_size: int
    spatial_merge_size: int
    model_dim: int
    hidden_dim: int
    output_dim: int
    window_config: VisionWindowConfig | None = None
    projection_config: VisionProjectionConfig | None = None

    def __post_init__(self) -> None:
        if self.window_config is not None:
            if self.has_class_token:
                raise ValueError("Window attention does not support class tokens.")
            if any(i not in range(len(self.layer_configs)) for i in self.window_config.layer_indices):
                raise ValueError("Window attention layer index out of range.")
        mismatched_layers = [
            index
            for index, layer_config in enumerate(self.layer_configs)
            if layer_config.attention_config.head_dim != self.rope_config.head_dim
        ]
        if mismatched_layers:
            raise ValueError(f"Attention head_dim differs from RoPE head_dim in layers {mismatched_layers}.")

    def init(self, initializer: Initializer) -> "VisionEncoder":
        initializer = replace(initializer, sharding_config=ShardingConfig(mesh=initializer.sharding_config.mesh))
        merged_dim = self.model_dim * self.spatial_merge_size**2
        pre_encoder_norm = merger_norm = None
        if self.pre_encoder_norm_config is not None:
            pre_encoder_norm = self.pre_encoder_norm_config.init(initializer, self.model_dim)
        if self.merger_norm_config is not None:
            merger_norm = self.merger_norm_config.init(initializer, self.model_dim)
        class_embedding = None
        if self.has_class_token:
            class_embedding = initializer.zeros((self.model_dim,))
        projection = None
        merger_hidden_dim = merged_dim
        merger_output_dim = self.output_dim
        if self.projection_config is not None:
            projection = self.projection_config.init(initializer, self.output_dim)
            merger_hidden_dim = merger_output_dim = self.projection_config.input_dim
        return VisionEncoder(
            class_embedding=class_embedding,
            pre_encoder_norm=pre_encoder_norm,
            config=self,
            sharding_config=initializer.sharding_config,
            patch_embedding=self.patch_embedding_config.init(
                initializer,
                self.in_channels * self.temporal_patch_size * self.patch_size**2,
                (self.model_dim,),
                has_biases=self.has_patch_embedding_biases,
            ),
            position_embedding=self.position_embedding_config.init(initializer, self.model_dim),
            layers=tuple(
                layer_config.init(initializer, self.model_dim, self.hidden_dim) for layer_config in self.layer_configs
            ),
            merger_norm=merger_norm,
            merger_mlp=self.merger_mlp_config.init(initializer, merged_dim, merger_hidden_dim, merger_output_dim),
            projection=projection,
        )


class VisionEncoder(LalamoModule[VisionEncoderConfig]):
    patch_embedding: Linear
    position_embedding: InterpolatedPositionEmbedding
    layers: tuple[VisionLayer, ...]
    class_embedding: Float[Array, " channels"] | None
    pre_encoder_norm: Normalization | None
    merger_norm: Normalization | None
    merger_mlp: UngatedMLP
    projection: VisionProjection | None

    @eqx.filter_jit
    def __call__(
        self,
        patches: Float[Array, "patches patch_channels"],
        grids: tuple[ImageGrid, ...],
        forward_pass_config: MixerForwardPassConfig = MixerForwardPassConfig(
            attention_implementation=AttentionImplementation.XLA,
        ),
        *,
        return_activation_trace: bool = False,
        keychain: Keychain,
    ) -> VisionEncoderResult:
        """Encode the patches of several images, packed back to back; ``grids`` gives each image's size."""
        if self.class_embedding is not None and any(grid.num_frames > 1 for grid in grids):
            raise ValueError("Vision encoders with class tokens do not support multi-frame grids.")
        num_patches, _ = patches.shape
        assert num_patches == sum(grid.num_patches for grid in grids)

        merge_size = self.config.spatial_merge_size
        embedding_keychain, merger_keychain, *layer_keychains = keychain.split(len(self.layers) + 2)

        # Pixels arrive as float32; HF casts them to the projection's weight dtype first.
        (patch_embeddings,) = call_vmapped(
            self.patch_embedding,
            patches.astype(self.patch_embedding.weights.dtype),
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=embedding_keychain,
        )
        position_embeddings = self.position_embedding(grids, merge_size).astype(patch_embeddings.dtype)
        positional_embeddings = self.config.rope_config.compute_positional_embeddings(
            grids,
            merge_size,
            has_class_token=self.class_embedding is not None,
        ).astype(forward_pass_config.rope_dtype)

        hidden_states = patch_embeddings + position_embeddings
        frame_sizes = [grid.patches_per_frame for grid in grids for _ in range(grid.num_frames)]
        patch_indices = None
        if self.class_embedding is not None:
            patch_indices = np.arange(num_patches) + np.repeat(np.arange(1, len(frame_sizes) + 1), frame_sizes)
            frame_sizes = [size + 1 for size in frame_sizes]
            sequence = jnp.broadcast_to(
                self.class_embedding.astype(hidden_states.dtype), (sum(frame_sizes), self.config.model_dim)
            )
            hidden_states = sequence.at[patch_indices].set(hidden_states)
        frame_bounds = tuple(accumulate(frame_sizes, initial=0))
        if self.pre_encoder_norm is not None:
            hidden_states = call_vmapped(self.pre_encoder_norm, hidden_states)

        # Windows only permute patches within a frame, so full attention can use the same order.
        windows = self.config.window_config
        layer_embeddings = positional_embeddings
        bounds = [frame_bounds] * len(self.layers)
        if windows is not None:
            order, window_bounds = windows.partition(grids, merge_size)
            hidden_states = hidden_states[order]
            layer_embeddings = jax.tree.map(lambda value: value[order], positional_embeddings)
            patch_indices = np.argsort(order)
            for index in windows.layer_indices:
                bounds[index] = window_bounds
        layer_results = []
        for layer, layer_keychain, layer_bounds in zip(self.layers, layer_keychains, bounds, strict=True):
            layer_result = layer(
                hidden_states,
                layer_embeddings,
                layer_bounds,
                forward_pass_config,
                return_activation_trace=return_activation_trace,
                keychain=layer_keychain,
            )
            hidden_states = layer_result.outputs
            if return_activation_trace:
                layer_results.append(layer_result)

        if patch_indices is not None:
            hidden_states = hidden_states[patch_indices]
        if self.merger_norm is not None:
            hidden_states = call_vmapped(self.merger_norm, hidden_states)
        projection_keychain = merger_keychain
        if self.projection is not None:
            merger_keychain, projection_keychain = merger_keychain.split()
        # Patches from each merge block are contiguous in the preprocessor's output.
        merged = rearrange(
            hidden_states,
            "(merged_tokens block) channels -> merged_tokens (block channels)",
            block=merge_size**2,
        )
        outputs = call_vmapped(
            self.merger_mlp,
            merged,
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=merger_keychain,
        )
        if self.projection is not None:
            outputs = call_vmapped(
                self.projection,
                self.merger_mlp.config.activation(outputs),
                forward_pass_config=forward_pass_config.matmul_config,
                keychain=projection_keychain,
            )

        if return_activation_trace:
            if windows is not None:
                layer_results = jax.tree.map(lambda value: value[patch_indices], layer_results)
            activation_trace = VisionEncoderActivationTrace(
                patch_embeddings=patch_embeddings,
                position_embeddings=position_embeddings,
                positional_embeddings=positional_embeddings,
                layer_results=tuple(layer_results),
            )
        else:
            activation_trace = None
        return VisionEncoderResult(outputs=outputs, activation_trace=activation_trace)
