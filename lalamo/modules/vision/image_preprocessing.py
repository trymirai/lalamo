from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from einops import repeat
from jaxtyping import Float
from PIL import Image

from lalamo.module import LalamoConfig

from .image_background import ImageAlphaBackgroundConfig
from .image_grid import ImageGrid
from .image_resize import ImageSizeConfig
from .vision_encoder import VisionEncoderConfig

__all__ = ["ImagePreprocessingConfig", "PreprocessedImages"]


class PreprocessedImages(NamedTuple):
    patches: Float[np.ndarray, "patches patch_channels"]
    grids: tuple[ImageGrid, ...]


@dataclass(frozen=True)
class ImagePreprocessingConfig(LalamoConfig):
    image_size_config: ImageSizeConfig
    alpha_background_config: ImageAlphaBackgroundConfig
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    def preprocess(self, images: Sequence[Image.Image], encoder_config: VisionEncoderConfig) -> PreprocessedImages:
        if not images:
            raise ValueError("Expected at least one image.")
        merge_size = encoder_config.spatial_merge_size
        factor = encoder_config.patch_size * merge_size
        mean = np.asarray(self.image_mean, dtype=np.float32)
        std = np.asarray(self.image_std, dtype=np.float32)
        patches, grids = [], []
        for image in images:
            if "A" in image.getbands() or image.info.get("transparency") is not None:
                background = self.alpha_background_config.background(image.size)
                rgb_image = Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
            else:
                rgb_image = image.convert("RGB")
            pixels = self.image_size_config.prepare(rgb_image, factor)
            target_height, target_width, _ = pixels.shape
            normalized = ((pixels * (1 / 255)).astype(np.float32) - mean) / std
            patch = encoder_config.patch_size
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
            grids.append(
                ImageGrid(1, target_height // encoder_config.patch_size, target_width // encoder_config.patch_size),
            )
        return PreprocessedImages(np.concatenate(patches), tuple(grids))
