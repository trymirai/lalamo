import math
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float
from PIL import Image

from lalamo.module import LalamoConfig
from lalamo.utils.registry_abc import RegistryABC

__all__ = ["ImageResizeConfig", "ImageResizePaddingConfig", "ImageResizeToTokenBudgetConfig", "ImageSizeConfig"]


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


@dataclass(frozen=True)
class ImageResizeToTokenBudgetConfig(ImageSizeConfig):
    max_tokens: int

    def prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]:
        width, height = image.size
        rows, columns = height / factor, width / factor
        if rows * columns > self.max_tokens:
            scale = math.sqrt(self.max_tokens / (rows * columns))
            rows, columns = rows * scale, columns * scale
        candidates = {
            (h, w)
            for h in (math.floor(rows), math.ceil(rows))
            for w in (math.floor(columns), math.ceil(columns))
            if h >= 1 and w >= 1 and h * w <= self.max_tokens
        }
        if not candidates:
            candidates = {(max(1, round(rows)), max(1, round(columns)))}
        target_rows, target_columns = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
        resized = image.resize((target_columns * factor, target_rows * factor), resample=Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.float64)
