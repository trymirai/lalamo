import math
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from einops import repeat
from jaxtyping import Float
from PIL import Image

from lalamo.module import LalamoConfig
from lalamo.utils.registry_abc import RegistryABC

from .image_grid import ImageGrid
from .vision_encoder import VisionEncoderConfig

__all__ = [
    "ImagePreprocessingConfig",
    "InklingImagePreprocessingConfig",
    "PreprocessedImages",
    "QwenImagePreprocessingConfig",
]


class PreprocessedImages(NamedTuple):
    patches: Float[np.ndarray, "patches patch_channels"]
    grids: tuple[ImageGrid, ...]


@dataclass(frozen=True)
class ImagePreprocessingConfig(LalamoConfig, RegistryABC):
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @abstractmethod
    def _prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]: ...

    def preprocess(self, images: Sequence[Image.Image], encoder_config: VisionEncoderConfig) -> PreprocessedImages:
        if not images:
            raise ValueError("Expected at least one image.")
        merge_size = encoder_config.spatial_merge_size
        patch = encoder_config.patch_size
        factor = patch * merge_size
        mean = np.asarray(self.image_mean, dtype=np.float32)
        std = np.asarray(self.image_std, dtype=np.float32)
        patches, grids = [], []
        for image in images:
            pixels = self._prepare(image, factor)
            target_height, target_width, _ = pixels.shape
            normalized = ((pixels * (1 / 255)).astype(np.float32) - mean) / std
            flattened = repeat(
                normalized,
                "(bh mh ph) (bw mw pw) c -> (bh bw mh mw) (c t ph pw)",
                t=encoder_config.temporal_patch_size,
                mh=merge_size,
                mw=merge_size,
                ph=patch,
                pw=patch,
            )
            patches.append(flattened)
            grids.append(ImageGrid(1, target_height // patch, target_width // patch))
        return PreprocessedImages(np.concatenate(patches), tuple(grids))


@dataclass(frozen=True)
class QwenImagePreprocessingConfig(ImagePreprocessingConfig):
    min_pixels: int
    max_pixels: int

    def _prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]:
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
        if "A" in image.getbands() or image.info.get("transparency") is not None:
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image.convert("RGBA"))
        resized = image.convert("RGB").resize((target_width, target_height), resample=Image.Resampling.BICUBIC)
        # HF rescales in float64 before normalizing in float32.
        return np.asarray(resized, dtype=np.float64)


@dataclass(frozen=True)
class InklingImagePreprocessingConfig(ImagePreprocessingConfig):
    def _prepare(self, image: Image.Image, factor: int) -> Float[np.ndarray, "height width channels"]:
        width, height = image.size
        if image.mode in ("P", "PA", "LA", "La", "RGBA", "RGBa") or "transparency" in image.info:
            # Inkling composites transparency onto an 8-pixel checkerboard before padding.
            cells = np.arange(height)[:, None] // 8 + np.arange(width)[None, :] // 8
            background = Image.fromarray(np.where(cells % 2, 153, 204).astype(np.uint8))
            image = Image.alpha_composite(background.convert("RGBA"), image.convert("RGBA"))
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        return np.pad(pixels, ((0, -height % factor), (0, -width % factor), (0, 0)), constant_values=-1)
