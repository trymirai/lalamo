from dataclasses import dataclass, replace

import equinox as eqx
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

from .image_grid import ImageGrid
from .position_embedding import InterpolatedPositionEmbedding, InterpolatedPositionEmbeddingConfig
from .vision_layer import VisionLayer, VisionLayerConfig, VisionLayerResult
from .vision_rope import VisionRoPEConfig

__all__ = [
    "VisionEncoder",
    "VisionEncoderActivationTrace",
    "VisionEncoderConfig",
    "VisionEncoderResult",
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
    merger_hidden_dim: int
    merger_mlp_config: UngatedMLPConfig
    in_channels: int
    temporal_patch_size: int
    patch_size: int
    spatial_merge_size: int
    model_dim: int
    hidden_dim: int
    output_dim: int

    def __post_init__(self) -> None:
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
        class_embedding = class_position_embedding = None
        if self.has_class_token:
            class_embedding = initializer.zeros((self.model_dim,))
            class_position_embedding = initializer.zeros((self.model_dim,))
        return VisionEncoder(
            class_embedding=class_embedding,
            class_position_embedding=class_position_embedding,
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
            merger_mlp=self.merger_mlp_config.init(initializer, merged_dim, self.merger_hidden_dim, self.output_dim),
        )


class VisionEncoder(LalamoModule[VisionEncoderConfig]):
    patch_embedding: Linear
    position_embedding: InterpolatedPositionEmbedding
    layers: tuple[VisionLayer, ...]
    class_embedding: Float[Array, " channels"] | None
    class_position_embedding: Float[Array, " channels"] | None
    pre_encoder_norm: Normalization | None
    merger_norm: Normalization | None
    merger_mlp: UngatedMLP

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
            grids, merge_size, has_class_token=self.config.has_class_token
        ).astype(
            forward_pass_config.rope_dtype,
        )

        hidden_states = patch_embeddings + position_embeddings
        patch_indices = None
        if self.config.has_class_token:
            assert self.class_embedding is not None and self.class_position_embedding is not None
            frame_sizes = [grid.patches_per_frame for grid in grids for _ in range(grid.num_frames)]
            patch_indices = np.arange(num_patches) + np.repeat(np.arange(1, len(frame_sizes) + 1), frame_sizes)
            cls = (self.class_embedding + self.class_position_embedding).astype(hidden_states.dtype)
            sequence = jnp.broadcast_to(cls, (num_patches + len(frame_sizes), self.config.model_dim))
            hidden_states = sequence.at[patch_indices].set(hidden_states)
        if self.pre_encoder_norm is not None:
            hidden_states = call_vmapped(self.pre_encoder_norm, hidden_states)

        layer_results = []
        for layer, layer_keychain in zip(self.layers, layer_keychains, strict=True):
            layer_result = layer(
                hidden_states,
                positional_embeddings,
                grids,
                forward_pass_config,
                has_class_token=self.config.has_class_token,
                return_activation_trace=return_activation_trace,
                keychain=layer_keychain,
            )
            hidden_states = layer_result.outputs
            layer_results.append(layer_result)

        if patch_indices is not None:
            hidden_states = hidden_states[patch_indices]
        if self.merger_norm is not None:
            hidden_states = call_vmapped(self.merger_norm, hidden_states)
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

        if return_activation_trace:
            activation_trace = VisionEncoderActivationTrace(
                patch_embeddings=patch_embeddings,
                position_embeddings=position_embeddings,
                positional_embeddings=positional_embeddings,
                layer_results=tuple(layer_results),
            )
        else:
            activation_trace = None
        return VisionEncoderResult(outputs=outputs, activation_trace=activation_trace)
