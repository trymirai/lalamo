from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from jax import numpy as jnp

from lalamo.module import LalamoConfig
from lalamo.modules.rope import PositionalEmbeddings
from lalamo.utils.registry_abc import RegistryABC

from .image_grid import ImageGrid

__all__ = ["AxisOrder", "VisionRoPEConfig"]


class AxisOrder(Enum):
    HEIGHT_WIDTH = "HeightWidth"
    WIDTH_HEIGHT = "WidthHeight"


@dataclass(frozen=True)
class VisionRoPEConfig(LalamoConfig, RegistryABC):
    base: float
    head_dim: int
    axis_order: AxisOrder
    interleaved: bool
    position_offset: int

    def __post_init__(self) -> None:
        # Two axes, each made of (cos, sin) pairs.
        if self.head_dim % 4:
            raise ValueError(f"Vision RoPE head_dim must be divisible by 4, got {self.head_dim}.")

    def compute_positional_embeddings(
        self,
        grids: Sequence[ImageGrid],
        spatial_merge_size: int,
        *,
        has_class_token: bool = False,
    ) -> PositionalEmbeddings:
        # Frames of a clip share the spatial layout, so their coordinates simply repeat.
        coordinates = []
        for grid in grids:
            patches = grid.patch_coordinates(spatial_merge_size) + self.position_offset
            if has_class_token:
                patches = np.pad(patches, ((0, 0), (1, 0)))
            coordinates.append(np.tile(patches, (1, grid.num_frames)))
        first, second = np.concatenate(coordinates, axis=1)
        if self.axis_order is AxisOrder.WIDTH_HEIGHT:
            first, second = second, first

        axis_dim = self.head_dim // 2
        # Keep the frequencies in float32, matching HF's inv_freq buffer.
        inverse_frequencies = 1.0 / (self.base ** (jnp.arange(0, axis_dim, 2, dtype=jnp.float32) / axis_dim))
        frequencies = jnp.concatenate(
            [
                jnp.outer(jnp.asarray(first, dtype=jnp.float32), inverse_frequencies),
                jnp.outer(jnp.asarray(second, dtype=jnp.float32), inverse_frequencies),
            ],
            axis=-1,
        )
        if self.interleaved:
            angles = jnp.repeat(frequencies, 2, axis=-1)
        else:
            angles = jnp.concatenate([frequencies, frequencies], axis=-1)
        return PositionalEmbeddings(cosines=jnp.cos(angles), sines=jnp.sin(angles), interleaved=self.interleaved)
