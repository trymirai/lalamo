from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image

from lalamo.module import LalamoConfig
from lalamo.utils.registry_abc import RegistryABC

__all__ = ["ImageAlphaBackgroundConfig", "ImageCheckerboardBackgroundConfig", "ImageSolidBackgroundConfig"]


@dataclass(frozen=True)
class ImageAlphaBackgroundConfig(LalamoConfig, RegistryABC):
    @abstractmethod
    def background(self, size: tuple[int, int]) -> Image.Image: ...


@dataclass(frozen=True)
class ImageSolidBackgroundConfig(ImageAlphaBackgroundConfig):
    color: tuple[int, int, int]

    def background(self, size: tuple[int, int]) -> Image.Image:
        return Image.new("RGBA", size, (*self.color, 255))


@dataclass(frozen=True)
class ImageCheckerboardBackgroundConfig(ImageAlphaBackgroundConfig):
    cell_size: int
    light_value: int
    dark_value: int

    def __post_init__(self) -> None:
        if self.cell_size <= 0:
            raise ValueError("Checkerboard cell_size must be positive.")

    def background(self, size: tuple[int, int]) -> Image.Image:
        width, height = size
        rows = np.arange(height)[:, None] // self.cell_size
        columns = np.arange(width)[None, :] // self.cell_size
        values = np.where((rows + columns) % 2 == 0, self.light_value, self.dark_value)
        return Image.fromarray(values.astype(np.uint8)).convert("RGBA")
