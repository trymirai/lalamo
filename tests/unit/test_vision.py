import json

from lalamo.modules.vision import (
    ImagePreprocessingConfig,
    ImageResizeConfig,
    ImageSolidBackgroundConfig,
    RgbColor,
    VisionConfig,
)
from tests.unit.modules.vision.common import TINY_ENCODER_CONFIG


def test_vision_config_round_trip() -> None:
    config = VisionConfig(
        encoder_config=TINY_ENCODER_CONFIG,
        preprocessing_config=ImagePreprocessingConfig(
            image_size_config=ImageResizeConfig(min_pixels=256, max_pixels=4096),
            alpha_background_config=ImageSolidBackgroundConfig(color=RgbColor(red=255, green=255, blue=255)),
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        ),
    )
    assert VisionConfig.from_json(json.loads(json.dumps(config.to_json()))) == config
