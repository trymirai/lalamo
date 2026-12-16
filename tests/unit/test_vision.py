import json

from lalamo.modules.vision import QwenImagePreprocessingConfig, VisionConfig
from tests.unit.modules.vision.common import TINY_ENCODER_CONFIG


def test_vision_config_round_trip() -> None:
    config = VisionConfig(
        encoder_config=TINY_ENCODER_CONFIG,
        preprocessing_config=QwenImagePreprocessingConfig(
            min_pixels=256,
            max_pixels=4096,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        ),
    )
    assert VisionConfig.from_json(json.loads(json.dumps(config.to_json()))) == config
