import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cattrs import ClassValidationError
from PIL import Image

from lalamo.initializer import RandomInitializer
from lalamo.modules.vision import (
    AxisOrder,
    ImageCheckerboardBackgroundConfig,
    ImagePreprocessingConfig,
    ImageResizeConfig,
    ImageResizePaddingConfig,
    ImageSolidBackgroundConfig,
    RgbColor,
    VisionConfig,
)
from tests.unit.modules.vision.common import TINY_ENCODER_CONFIG, keychain, sharding_config


def _vision_config() -> VisionConfig:
    return VisionConfig(
        encoder_config=TINY_ENCODER_CONFIG,
        preprocessing_config=ImagePreprocessingConfig(
            image_size_config=ImageResizeConfig(min_pixels=256, max_pixels=4096),
            alpha_background_config=ImageSolidBackgroundConfig(color=RgbColor(red=255, green=255, blue=255)),
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
        ),
    )


@pytest.mark.parametrize("field_name", ["is_causal", "has_gate"])
def test_vision_rejects_unsupported_attention_in_json(field_name: str) -> None:
    config = json.loads(json.dumps(_vision_config().to_json()))
    config["encoder_config"]["layer_configs"][0]["attention_config"][field_name] = True
    with pytest.raises(ClassValidationError):
        VisionConfig.from_json(config)


def _inkling_vision_config() -> VisionConfig:
    qwen = _vision_config()
    encoder = qwen.encoder_config
    return VisionConfig(
        preprocessing_config=replace(
            qwen.preprocessing_config,
            image_size_config=ImageResizePaddingConfig(padding_value=-1.0),
            alpha_background_config=ImageCheckerboardBackgroundConfig(
                cell_size=8,
                light=RgbColor(red=204, green=204, blue=204),
                dark=RgbColor(red=153, green=153, blue=153),
            ),
        ),
        encoder_config=replace(
            encoder,
            temporal_patch_size=1,
            has_patch_embedding_biases=False,
            has_class_token=True,
            pre_encoder_norm_config=encoder.merger_norm_config,
            merger_norm_config=None,
            merger_hidden_dim=128,
            position_embedding_config=replace(encoder.position_embedding_config, align_corners=False),
            rope_config=replace(
                encoder.rope_config, axis_order=AxisOrder.WIDTH_HEIGHT, interleaved=True, position_offset=1
            ),
            layer_configs=tuple(replace(layer, has_layer_scale=True) for layer in encoder.layer_configs),
        ),
    )


def test_vision_config_round_trip() -> None:
    for config in (_vision_config(), _inkling_vision_config()):
        assert VisionConfig.from_json(json.loads(json.dumps(config.to_json()))) == config


def test_class_tokens_are_per_image_and_excluded_from_merger() -> None:
    config = _inkling_vision_config()
    encoder = config.encoder_config.init(
        RandomInitializer(default_dtype=jnp.float32, sharding_config=sharding_config(), key=jax.random.key(0)),
    )
    images = [Image.new("RGB", (8, 8), "red"), Image.new("RGB", (16, 8), "blue")]
    patches, grids = config.preprocess(images)
    result = encoder(jnp.asarray(patches), grids, return_activation_trace=True, keychain=keychain())
    assert result.outputs.shape == (3, config.encoder_config.output_dim)
    assert result.activation_trace is not None
    rope = result.activation_trace.positional_embeddings
    assert rope.sines.shape[0] == 14
    np.testing.assert_array_equal(rope.sines[jnp.array([0, 5])], 0)
    for image, expected in zip(images, (result.outputs[:1], result.outputs[1:]), strict=True):
        single, grid = config.preprocess([image])
        actual = encoder(jnp.asarray(single), grid, keychain=keychain()).outputs
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
