from abc import abstractmethod
from dataclasses import astuple, dataclass

import numpy as np
from PIL import Image

from lalamo.module import LalamoConfig
from lalamo.utils.registry_abc import RegistryABC

__all__ = [
    "ImageAlphaBackgroundConfig",
    "ImageCheckerboardBackgroundConfig",
    "ImageSolidBackgroundConfig",
    "RgbColor",
]


@dataclass(frozen=True)
class RgbColor(LalamoConfig):
    red: int
    green: int
    blue: int


@dataclass(frozen=True)
class ImageAlphaBackgroundConfig(LalamoConfig, RegistryABC):
    @abstractmethod
    def background(self, size: tuple[int, int]) -> Image.Image: ...


@dataclass(frozen=True)
class ImageSolidBackgroundConfig(ImageAlphaBackgroundConfig):
    color: RgbColor

    def background(self, size: tuple[int, int]) -> Image.Image:
        return Image.new("RGBA", size, (*astuple(self.color), 255))


@dataclass(frozen=True)
class ImageCheckerboardBackgroundConfig(ImageAlphaBackgroundConfig):
    cell_size: int
    light: RgbColor
    dark: RgbColor

    def __post_init__(self) -> None:
        if self.cell_size <= 0:
            raise ValueError("Checkerboard cell_size must be positive.")

    def background(self, size: tuple[int, int]) -> Image.Image:
        width, height = size
        rows = np.arange(height)[:, None] // self.cell_size
        columns = np.arange(width)[None, :] // self.cell_size
        is_light = (rows + columns) % 2 == 0
        pixels = np.where(is_light[..., None], astuple(self.light), astuple(self.dark))
        return Image.fromarray(pixels.astype(np.uint8)).convert("RGBA")
