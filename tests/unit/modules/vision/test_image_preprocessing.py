from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

from lalamo.modules.vision import (
    ImageCheckerboardBackgroundConfig,
    ImageGrid,
    ImagePreprocessingConfig,
    ImageResizeConfig,
    ImageResizePaddingConfig,
    ImageSolidBackgroundConfig,
    RgbColor,
)

from .common import TINY_ENCODER_CONFIG

ENCODER_CONFIG = replace(
    TINY_ENCODER_CONFIG,
    patch_size=16,
)
SIZE = ImageResizeConfig(min_pixels=65_536, max_pixels=1_048_576)
CONFIG = ImagePreprocessingConfig(
    image_size_config=SIZE,
    alpha_background_config=ImageSolidBackgroundConfig(color=RgbColor(red=255, green=255, blue=255)),
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
)


def _hf_processor() -> Qwen2VLImageProcessorPil:
    return Qwen2VLImageProcessorPil(
        size={"shortest_edge": SIZE.min_pixels, "longest_edge": SIZE.max_pixels},
        patch_size=ENCODER_CONFIG.patch_size,
        temporal_patch_size=ENCODER_CONFIG.temporal_patch_size,
        merge_size=ENCODER_CONFIG.spatial_merge_size,
        image_mean=list(CONFIG.image_mean),
        image_std=list(CONFIG.image_std),
    )


def _random_image(width: int, height: int, mode: str, seed: int) -> Image.Image:
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, channels), dtype=np.uint8)
    return Image.fromarray(pixels.squeeze(-1) if channels == 1 else pixels, mode=mode)


IMAGE_CASES = [
    pytest.param((300, 200, "RGB"), id="downscale-free-rgb"),
    pytest.param((50, 40, "RGB"), id="upscaled-to-min-pixels"),
    pytest.param((2000, 1500, "RGB"), id="downscaled-to-max-pixels"),
    pytest.param((640, 97, "RGBA"), id="wide-rgba"),
    pytest.param((128, 512, "L"), id="tall-grayscale"),
]


@pytest.mark.parametrize("case", IMAGE_CASES)
def test_matches_huggingface(case: tuple[int, int, str]) -> None:
    width, height, mode = case
    images = [_random_image(width, height, mode, seed=0), _random_image(height, width, mode, seed=1)]

    result = CONFIG.preprocess(images, ENCODER_CONFIG)
    reference = _hf_processor()(images=images, return_tensors="np")

    assert result.grids == tuple(ImageGrid(*row) for row in reference["image_grid_thw"].tolist())
    np.testing.assert_allclose(result.patches, reference["pixel_values"], atol=1e-6, rtol=0)


def test_rejects_extreme_aspect_ratio() -> None:
    with pytest.raises(ValueError, match="Aspect ratio"):
        CONFIG.preprocess([Image.new("RGB", (2010, 10))], ENCODER_CONFIG)


def test_checkerboard_and_padding_before_normalization() -> None:
    config = replace(
        CONFIG,
        image_size_config=ImageResizePaddingConfig(padding_value=-1.0),
        alpha_background_config=ImageCheckerboardBackgroundConfig(
            cell_size=8,
            light=RgbColor(red=204, green=204, blue=204),
            dark=RgbColor(red=153, green=153, blue=153),
        ),
    )
    encoder = replace(ENCODER_CONFIG, temporal_patch_size=1)
    image = Image.new("RGBA", (17, 9), (0, 0, 0, 0))
    result = config.preprocess([image], encoder)
    assert result.grids == (ImageGrid(1, 2, 2),)
    patches = result.patches.reshape(4, 3, 16, 16)
    np.testing.assert_allclose(patches[0, :, 0, 0], 0.6, atol=1e-6)
    np.testing.assert_allclose(patches[0, :, 0, 8], 0.2, atol=1e-6)
    np.testing.assert_allclose(patches[1, :, 0, 0], 0.6, atol=1e-6)
    np.testing.assert_allclose(patches[1, :, 0, 1], -1 - 2 / 255, atol=1e-6)
    np.testing.assert_allclose(patches[2:], -1 - 2 / 255, atol=1e-6)
