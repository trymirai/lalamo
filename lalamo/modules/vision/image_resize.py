import math
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float
from PIL import Image

from lalamo.module import LalamoConfig
from lalamo.utils.registry_abc import RegistryABC

__all__ = ["ImageResizeConfig", "ImageResizePaddingConfig", "ImageSizeConfig"]


@dataclass(frozen=True)
class ImageSizeConfig(LalamoConfig, RegistryABC):
    @abstractmethod
    def prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]: ...


@dataclass(frozen=True)
class ImageResizeConfig(ImageSizeConfig):
    min_pixels: int
    max_pixels: int

    def prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]:
        width, height = image.size
        if max(height, width) / min(height, width) > 200:
            raise ValueError(f"Aspect ratio of a {height}x{width} image exceeds 200.")
        target_height = round(height / factor) * factor
        target_width = round(width / factor) * factor
        if target_height * target_width > self.max_pixels:
            shrink = math.sqrt(height * width / self.max_pixels)
            target_height = max(factor, math.floor(height / shrink / factor) * factor)
            target_width = max(factor, math.floor(width / shrink / factor) * factor)
        elif target_height * target_width < self.min_pixels:
            grow = math.sqrt(self.min_pixels / (height * width))
            target_height = math.ceil(height * grow / factor) * factor
            target_width = math.ceil(width * grow / factor) * factor
        resized = image.resize((target_width, target_height), resample=Image.Resampling.BICUBIC)
        return np.asarray(resized, dtype=np.float64)


@dataclass(frozen=True)
class ImageResizePaddingConfig(ImageSizeConfig):
    padding_value: float

    def prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]:
        width, height = image.size
        return np.pad(
            np.asarray(image, dtype=np.float32),
            ((0, -height % factor), (0, -width % factor), (0, 0)),
            constant_values=self.padding_value,
        )
