import json
from dataclasses import asdict
from itertools import accumulate, chain, pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from einops import rearrange
from jaxtyping import Array, Float, Int
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)

from lalamo.model_import.loaders.utils import dequantize_experts
from lalamo.model_import.model_configs import HFInkling2LoopConfig
from lalamo.model_import.model_configs.huggingface.inkling2_vision import HFInkling2VisionConfig
from lalamo.model_import.origins import LocalOrigin, load_safetensors_weights
from lalamo.models import GenerationConfig, LanguageModel
from lalamo.models.chat_codec import ChatCodecConfig
from lalamo.module import ForwardPassMode, Keychain
from lalamo.modules import Decoder, DecoderForwardPassConfig
from lalamo.modules.vision import ImageGrid, VisionConfig
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.torch_interop import torch_to_jax
from tests.common import assert_close

UNPADDED_VOCAB_SIZE = 120
NUM_LAYERS = 6
CHUNK_LENGTHS = (8, 1, 1, 1, 1, 1, 1, 1, 1, 5, 3)
LOCAL_LAYER_IDS = (0, 2, 4)
TEXT_CONFIG = {
    "model_type": "inkling2_loop_text",
    "hidden_size": 32,
    "num_hidden_layers": NUM_LAYERS,
    "vocab_size": 128,
    "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
    "rms_norm_eps": 1e-6,
    "final_logit_softcapping": 30.0,
    "eos_token_id": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 8,
    "sliding_window_size": 6,
    "local_layer_ids": list(LOCAL_LAYER_IDS),
    "d_rel": 4,
    "rel_extent": 8,
    "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1,
    "qk_l2_clip_threshold": 2.0,
    "rel_l2_clip_threshold": 1.0,
    "sconv_kernel_size": 4,
    "q_bias": False,
    "o_bias": False,
    "use_value_norm_no_gamma": True,
    "n_layers_per_attn_res_block": 2,
    "attn_res_normalize_values": True,
    "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": 16,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "use_gate_bias": True,
}


def hf_text_config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig.from_dict(
        {
            **TEXT_CONFIG,
            "layer_types": [
                "hybrid_sliding" if layer_index in LOCAL_LAYER_IDS else "hybrid" for layer_index in range(NUM_LAYERS)
            ],
        },
    )


@pytest.fixture(scope="module")
def hf_model() -> Inkling2LoopForCausalLM:
    model = Inkling2LoopForCausalLM(hf_text_config()).eval()
    torch.manual_seed(0)
    with torch.no_grad():
        for tensor in chain(model.parameters(), model.buffers()):
            if tensor.is_floating_point():
                tensor.copy_(torch.randn_like(tensor) * 0.2)
    return model


@pytest.fixture(scope="module")
def checkpoint_path(hf_model: Inkling2LoopForCausalLM, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("inkling2_loop")
    hf_model.save_pretrained(path)
    (path / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "eos_token_id": 3, "text_config": TEXT_CONFIG}),
    )
    return path


def load_model(checkpoint_path: Path, device: jax.Device, dtype: jnp.dtype = jnp.dtype(jnp.float32)) -> LanguageModel:
    foreign = HFInkling2LoopConfig.from_json(checkpoint_path / "config.json")
    with load_safetensors_weights(checkpoint_path / "model.safetensors") as (weights, metadata):
        config = foreign.to_lalamo_config(
            metadata,
            ChatCodecConfig("", None, "system", "user", "assistant", None, None),
            GenerationConfig(),
            origin=LocalOrigin(str(checkpoint_path)),
        )
        model = foreign.load(
            config, Tokenizer(WordLevel()), dtype, weights, sharding_config=ShardingConfig.replicated([device])
        )
    assert isinstance(model, LanguageModel)
    return model


def test_vision_encoder_matches_hf(tmp_path: Path) -> None:
    vision = HFInkling2VisionConfig(
        model_type="inkling2_vision",
        hidden_size=64,
        mlp_ratio=2.0,
        num_hidden_layers=2,
        num_attention_heads=4,
        native_patch_size=4,
        adapter_merge_size=2,
        posemb_grid_size=8,
        projection_hidden_dim=256,
        text_hidden_size=32,
        layer_norm_eps=1e-5,
        projector_bias=False,
    )
    hf_config = Inkling2VisionConfig.from_dict(asdict(vision))
    torch.manual_seed(0)
    model = Inkling2LoopForConditionalGeneration(
        Inkling2LoopConfig(text_config=hf_text_config(), vision_config=hf_config)
    ).eval()
    with torch.no_grad():
        for parameter in model.model.vision_tower.parameters():
            parameter.normal_(std=0.2)
    # Load BF16 source weights in float32 so premature rounding of folded parameters is visible.
    model.model.vision_tower.bfloat16()
    model.save_pretrained(tmp_path)
    reference = Inkling2VisionModel(hf_config).eval()
    reference.load_state_dict(model.model.vision_tower.state_dict())
    # Transformers saves normalized field names. Exercise the original published config.
    vision_config = {**asdict(vision), "temporal_patch_size": 2}
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"model_type": "inkling2_loop", "text_config": TEXT_CONFIG, "vision_config": vision_config})
    )
    loaded = load_model(tmp_path, jax.devices("cpu")[0])
    encoder = loaded.vision_encoder
    config = loaded.config.vision_config
    assert encoder is not None and config is not None
    config = VisionConfig.from_json(json.loads(json.dumps(config.to_json())))
    rng = np.random.default_rng(0)
    square = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    wide = rng.integers(0, 256, (17, 37, 3), dtype=np.uint8)
    patches, grids = config.preprocess([Image.fromarray(square), Image.fromarray(wide)])
    keychain = Keychain.init(0, sharding_config=loaded.sharding_config)
    with jax.set_mesh(loaded.sharding_config.mesh):
        actual = encoder(jnp.asarray(patches), grids, keychain=keychain).outputs
        with pytest.raises(ValueError, match="multi-frame"):
            encoder(jnp.asarray(patches), (ImageGrid(2, 4, 8),), keychain=keychain)

    # The padded image spans 6 x 10 patches, straddling the 8 x 8 position table.
    padded = np.pad(wide.astype(np.float32), ((0, 7), (0, 3), (0, 0)), constant_values=-1)
    tiles = rearrange(padded, "(h p) (w q) c -> (h w) p q c", p=8, q=8)
    pixels = torch.from_numpy(np.concatenate((square[None], tiles)))
    with torch.no_grad():
        expected = reference(pixels / 127.5 - 1, torch.tensor([[1, 1, 1], [1, 3, 5]])).pooler_output
    np.testing.assert_allclose(actual, torch_to_jax(expected), atol=1e-4, rtol=1e-4)


def make_token_ids() -> Int[Array, "batch tokens"]:
    return jax.random.randint(jax.random.key(0), (2, sum(CHUNK_LENGTHS)), 4, UNPADDED_VOCAB_SIZE, dtype=jnp.int32)


def token_positions_for(token_ids: Int[Array, "batch tokens"]) -> Int[Array, "batch tokens"]:
    batch_size, num_tokens = token_ids.shape
    return jnp.broadcast_to(jnp.arange(num_tokens, dtype=jnp.int32), (batch_size, num_tokens))


def hf_logits(
    hf_model: Inkling2LoopForCausalLM,
    token_ids: Int[Array, "batch tokens"],
) -> Float[Array, "batch tokens vocabulary"]:
    with torch.no_grad():
        logits = hf_model(input_ids=torch.tensor(jax.device_get(token_ids).tolist())).logits
    return torch_to_jax(logits)


BACKEND_TOLERANCES = [
    pytest.param("cpu", 1e-5, 1e-4, id="cpu"),
    pytest.param("gpu", None, None, id="gpu", marks=pytest.mark.gpu),
]


@pytest.mark.parametrize(("backend", "atol", "rtol"), BACKEND_TOLERANCES)
def test_decoder_matches_hf(
    backend: str,
    atol: float | None,
    rtol: float | None,
    hf_model: Inkling2LoopForCausalLM,
    checkpoint_path: Path,
) -> None:
    device, *_ = jax.devices(backend)
    with jax.default_device(device):
        decoder = load_model(checkpoint_path, device).decoder
        token_ids = make_token_ids()
        with jax.set_mesh(decoder.sharding_config.mesh):
            result = decoder(
                token_ids,
                token_positions_for(token_ids),
                forward_pass_config=DecoderForwardPassConfig.for_tracer_tests(),
                keychain=Keychain.init(0, sharding_config=decoder.sharding_config),
            )

    assert_close(result=result.logits, reference=hf_logits(hf_model, token_ids), atol=atol, rtol=rtol)


def chunked_logits(
    decoder: Decoder,
    token_ids: Int[Array, "batch tokens"],
    state_dtype: jnp.dtype,
    prefill_config: DecoderForwardPassConfig,
    decode_config: DecoderForwardPassConfig,
) -> Float[Array, "batch tokens vocabulary"]:
    token_positions = token_positions_for(token_ids)
    batch_size, num_tokens = token_ids.shape
    state = decoder.init_static_state(batch_size, num_tokens, state_dtype)
    chunk_logits = []
    with jax.set_mesh(decoder.sharding_config.mesh):
        for start, end in pairwise(accumulate(CHUNK_LENGTHS, initial=0)):
            result = decoder(
                token_ids[:, start:end],
                token_positions[:, start:end],
                state=state,
                return_updated_state=True,
                forward_pass_config=decode_config if end - start == 1 else prefill_config,
                keychain=Keychain.init(0, sharding_config=decoder.sharding_config),
            )
            state = result.updated_state
            chunk_logits.append(result.logits)
    return jnp.concatenate(chunk_logits, axis=1).astype(jnp.float32)


def test_bfloat16_chunked_inference_tracks_hf(hf_model: Inkling2LoopForCausalLM, checkpoint_path: Path) -> None:
    device, *_ = jax.devices("cpu")
    decoder = load_model(checkpoint_path, device, jnp.dtype(jnp.bfloat16)).decoder
    token_ids = make_token_ids()
    logits = chunked_logits(
        decoder,
        token_ids,
        jnp.dtype(jnp.bfloat16),
        DecoderForwardPassConfig.for_inference(ForwardPassMode.MULTI_TOKEN),
        DecoderForwardPassConfig.for_inference(ForwardPassMode.SINGLE_TOKEN),
    )

    assert_close(
        result=logits,
        reference=hf_logits(hf_model, token_ids),
        atol=0.05,
        rtol=0.05,
        fraction_of_allowed_violations=0.01,
    )


@pytest.mark.parametrize(("backend", "atol", "rtol"), BACKEND_TOLERANCES)
def test_chunked_decoding_matches_hf(
    backend: str,
    atol: float | None,
    rtol: float | None,
    hf_model: Inkling2LoopForCausalLM,
    checkpoint_path: Path,
) -> None:
    device, *_ = jax.devices(backend)
    with jax.default_device(device):
        decoder = load_model(checkpoint_path, device).decoder
        token_ids = make_token_ids()
        logits = chunked_logits(
            decoder,
            token_ids,
            jnp.dtype(jnp.float32),
            DecoderForwardPassConfig.for_tracer_tests(),
            DecoderForwardPassConfig.for_tracer_tests(),
        )

    assert_close(result=logits, reference=hf_logits(hf_model, token_ids), atol=atol, rtol=rtol)


def test_suffix_prefill_matches_last_token_logits(checkpoint_path: Path) -> None:
    device, *_ = jax.devices("cpu")
    decoder = load_model(checkpoint_path, device).decoder
    token_ids = make_token_ids()
    batch_size, num_tokens = token_ids.shape
    lengths = jnp.array([num_tokens, num_tokens - 3], dtype=jnp.int32)
    forward_pass_config = DecoderForwardPassConfig.for_tracer_tests()
    keychain = Keychain.init(0, sharding_config=decoder.sharding_config)
    with jax.set_mesh(decoder.sharding_config.mesh):
        full_logits = decoder(
            token_ids,
            token_positions_for(token_ids),
            forward_pass_config=forward_pass_config,
            keychain=keychain,
        ).logits
        suffix_logits = decoder(
            token_ids,
            token_positions_for(token_ids),
            state=decoder.init_static_state(batch_size, num_tokens, jnp.float32),
            return_updated_state=True,
            lengths_without_padding=lengths,
            return_suffix_tokens=1,
            forward_pass_config=forward_pass_config,
            keychain=keychain,
        ).logits

    assert_close(result=suffix_logits[:, 0], reference=full_logits[jnp.arange(batch_size), lengths - 1])


def float8_to_jax(tensor: torch.Tensor) -> Array:
    return jnp.asarray(tensor.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)


def quantized_experts(quantization: str) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    num_experts, rows, columns = 9, 4, 64
    if quantization == "nvfp4":
        return {
            "weight": torch.randint(0, 256, (num_experts, rows, columns // 2), dtype=torch.uint8, generator=generator),
            "weight_scale": (torch.rand(num_experts, rows, columns // 16, generator=generator) + 0.1).to(
                torch.float8_e4m3fn,
            ),
            "weight_amax": torch.rand(num_experts, generator=generator) + 0.5,
            "weight_outer_scale_denominator": torch.tensor([3.0]),
        }
    return {
        "weight": torch.randn(num_experts, rows, columns, generator=generator).to(torch.float8_e4m3fn),
        "weight_scale": torch.randint(
            120, 134, (num_experts, rows, columns // 32), dtype=torch.uint8, generator=generator
        ),
    }


@pytest.mark.parametrize("quantization", ["nvfp4", "mxfp8"])
def test_expert_dequantization_matches_hf(quantization: str) -> None:
    tensors = quantized_experts(quantization)
    source_patterns = ["weight", "weight_scale", "weight_amax", "weight_outer_scale_denominator"]
    reference = Inkling2LoopDequantizeExperts().convert(tensors, source_patterns, ["experts"])["experts"]
    weights_dict: dict[str, Array] = {
        ParameterPath(name): float8_to_jax(tensor) if tensor.dtype == torch.float8_e4m3fn else torch_to_jax(tensor)
        for name, tensor in tensors.items()
    }

    result = dequantize_experts(weights_dict, ParameterPath("weight"), experts_per_chunk=4)

    assert jnp.array_equal(result.astype(jnp.bfloat16), torch_to_jax(reference))
