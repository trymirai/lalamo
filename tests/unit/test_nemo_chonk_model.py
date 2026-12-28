import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise

import jax
import jax.numpy as jnp
import pytest
import torch
from jaxtyping import Array, Float, Int
from torch import Tensor
from torch.nn import functional

from lalamo.initializer import EmptyInitializer
from lalamo.model_import.loaders.nemo_chonk import load_nemo_chonk_decoder
from lalamo.model_import.model_configs import NemoChonkConfig
from lalamo.module import ForwardPassMode, Keychain
from lalamo.modules import Decoder, DecoderConfig, DecoderForwardPassConfig
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.torch_interop import torch_to_jax
from tests.common import assert_close

DIM, VOCAB, LATENT, EXPERT_HIDDEN = 40, 96, 32, 64
HEADS, KEY, VALUE, UPDATES = 2, 8, 4, 3
EXPERTS, TOP_K, BUDGET = 4, 2, 5
CHUNKS = (13, 1, 9)
PREFILL = DecoderForwardPassConfig.for_tracer_tests()
PARAMS = {
    "dim": DIM,
    "vocab_size": VOCAB,
    "n_layers": 6,
    "hybrid_layer_pattern": "M-M*EM",
    "layer_naming_convention": "megatron",
    "hidden_dim": 48,
    "n_heads": 4,
    "n_kv_heads": 1,
    "head_dim": 8,
    "norm_eps": 1e-5,
    "tied_embeddings": False,
    "nope": "nope",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "unemb_logits_in_fp32": True,
    "converted": {"PackMxfp4RoutedExperts": True},
    "gdp": {
        "n_qk_heads": HEADS,
        "n_v_heads": HEADS,
        "qk_head_dim": KEY,
        "v_head_dim": VALUE,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "num_householder": UPDATES,
        "decay": {"activation": "softplus", "lower_bound": None},
    },
    "dsa": {
        "topk": BUDGET,
        "n_heads": 4,
        "head_dim": 8,
        "rope_head_dim": 0,
        "match_nope": True,
        "ssmax_scaling": False,
        "norm_eps": 1e-6,
    },
    "moe": {
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "num_shared_experts": 1,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": EXPERT_HIDDEN,
        "expert_latent_dim": LATENT,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": True,
        "router_bias_space": "score",
    },
    "residual": {
        "residual_discount": None,
        "wide_residual": {"num_residuals": 3, "wide_embedding": False, "retention": {"max_forget": 0.1}},
    },
}


def activate(x: Tensor) -> Tensor:
    return torch.relu(16 * torch.tanh(x / 16)).square()


@dataclass
class TorchReference:
    weights: dict[str, Tensor]

    def parameter(self, name: str, *shape: int, offset: float = 0.0) -> Tensor:
        self.weights[name] = offset + 0.12 * torch.randn(*shape)
        return self.weights[name]

    def linear(self, path: str, x: Tensor, width: int) -> Tensor:
        return functional.linear(x, self.parameter(f"{path}.weight", width, x.size(-1)))

    def rms(self, path: str, x: Tensor) -> Tensor:
        scale = self.parameter(f"{path}.weight", x.size(-1), offset=1.0)
        return functional.rms_norm(x, [x.size(-1)], scale, eps=1e-5)

    def read(self, path: str, streams: Tensor) -> Tensor:
        weights = self.parameter(f"{path}.read_logit", 3).sigmoid()
        return (streams * weights[:, None]).sum(dim=2)

    def write(self, path: str, streams: Tensor, update: Tensor) -> Tensor:
        gain = 2 * self.parameter(f"{path}.writer.write_logit", 3).sigmoid()
        keep = 1 - 0.1 * (-self.parameter(f"{path}.writer.discount.retention_logit", 3)).sigmoid()
        return streams * keep[:, None] + update[:, :, None] * gain[:, None]

    def delta(self, path: str, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape

        def conv(name: str, channels: int) -> Tensor:
            projected = self.linear(f"{path}.w{name}", x, channels)
            kernel = self.parameter(f"{path}.{name}_conv1d.weight", channels, 4)
            return functional.silu(
                functional.conv1d(functional.pad(projected.mT, [3, 0]), kernel[:, None], groups=channels).mT
            )

        def unit(y: Tensor) -> Tensor:
            return y * (y.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

        q = unit(conv("q", HEADS * KEY).view(batch, tokens, HEADS, KEY))
        k = unit(conv("k", HEADS * UPDATES * KEY).view(batch, tokens, HEADS, UPDATES, KEY))
        v = conv("v", HEADS * UPDATES * VALUE).view(batch, tokens, HEADS, UPDATES, VALUE)
        beta = self.linear(f"{path}.w_beta", x, HEADS * UPDATES).sigmoid().view(batch, tokens, HEADS, UPDATES)
        dt = self.linear(f"{path}.w_decay", x, HEADS) + self.parameter(f"{path}.decay.dt_bias", HEADS)
        decay = (-self.parameter(f"{path}.decay.A_log", HEADS).exp() * functional.softplus(dt)).exp()
        state = torch.zeros(batch, HEADS, KEY, VALUE)
        outputs = []
        for t in range(tokens):
            state = state * decay[:, t, :, None, None]
            for step in range(UPDATES):
                key = k[:, t, :, step, :, None]
                error = v[:, t, :, step, None, :] - key.mT @ state
                state = state + beta[:, t, :, step, None, None] * (key @ error)
            outputs.append((q[:, t, :, None] @ state).squeeze(-2) / KEY**0.5)
        gate = functional.silu(self.linear(f"{path}.wo_gate", x, HEADS * VALUE))
        gated = torch.stack(outputs, dim=1) * gate.view(batch, tokens, HEADS, VALUE)
        out = functional.rms_norm(gated, [VALUE], eps=1e-5).flatten(2)
        return self.linear(f"{path}.wo", out * self.parameter(f"{path}.o_norm.weight", HEADS * VALUE, offset=1.0), DIM)

    def sparse(self, path: str, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        indexer = f"{path}.indexer"

        def norm(name: str, y: Tensor) -> Tensor:
            width = y.size(-1)
            scale = self.parameter(f"{indexer}.{name}.weight", width, offset=1.0)
            bias = self.parameter(f"{indexer}.{name}.bias", width)
            return functional.layer_norm(y, [width], scale, bias, 1e-6)

        iq = self.linear(f"{indexer}.wq_b", norm("q_input_norm", x), 32).view(batch, tokens, 4, 8)
        ik = norm("k_norm", self.linear(f"{indexer}.wk", x, 8))
        weights = self.linear(f"{indexer}.weights_proj", x, 4)
        scores = ((iq @ ik[:, None].mT).relu() * weights[..., None]).sum(2)
        causal = torch.ones(tokens, tokens, dtype=torch.bool).tril()
        indices = scores.masked_fill(~causal, -torch.inf).topk(BUDGET).indices
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, indices, value=True) & causal
        q = self.linear(f"{path}.wq", x, 32).view(batch, tokens, 4, 8).transpose(1, 2)
        k = self.linear(f"{path}.wk", x, 8)[:, None]
        v = self.linear(f"{path}.wv", x, 8)[:, None]
        out = functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        return self.linear(f"{path}.wo", out.transpose(1, 2).flatten(2), DIM)

    def expert(self, path: str, rows: int, columns: int) -> Tensor:
        packed = torch.randint(256, (rows, columns // 2), dtype=torch.uint8)
        scale = torch.randint(120, 124, (rows, columns // 32), dtype=torch.uint8)
        self.weights[f"{path}.weight"] = packed
        self.weights[f"{path}.weight_scale"] = scale
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        codes = torch.stack((packed & 15, packed >> 4), -1).long().view(rows, -1, 32)
        return (lut[codes] * scale.view(torch.float8_e8m0fnu).float()[..., None]).flatten(1)

    def moe(self, path: str, x: Tensor, shortcut: Tensor) -> Tensor:
        scores = self.linear(f"{path}.gate", shortcut, EXPERTS).sigmoid()
        indices = (scores + self.parameter(f"{path}.router_biases", EXPERTS)).topk(TOP_K).indices
        weights = scores.gather(-1, indices)
        weights = 3.16 * weights / weights.sum(-1, keepdim=True)
        latent = self.linear(f"{path}.routed_expert_down_proj", shortcut, LATENT)
        outputs = []
        for i in range(EXPERTS):
            up = self.expert(f"{path}.experts.{i}.w1", EXPERT_HIDDEN, LATENT)
            down = self.expert(f"{path}.experts.{i}.w2", LATENT, EXPERT_HIDDEN)
            outputs.append(functional.linear(activate(functional.linear(latent, up)), down))
        selected = torch.stack(outputs, dim=2).gather(2, indices[..., None].expand(-1, -1, -1, LATENT))
        routed = self.rms(f"{path}.routed_expert_norm", (weights[..., None] * selected).sum(2))
        shared = activate(self.linear(f"{path}.shared_experts.w1", x, EXPERT_HIDDEN))
        return self.linear(f"{path}.routed_expert_up_proj", routed, DIM) + self.linear(
            f"{path}.shared_experts.w2", shared, DIM
        )

    def logits(self, ids: Tensor) -> Tensor:
        streams = self.parameter("tok_embeddings.weight", VOCAB, DIM)[ids][:, :, None].expand(-1, -1, 3, -1)
        for i in (0, 2, 3, 5):
            path = f"layers.{i}"
            x = self.rms(f"{path}.attention_norm", self.read(f"{path}.attention_connection.reader", streams))
            mixer = self.sparse if i == 3 else self.delta
            before = streams
            streams = self.write(f"{path}.attention_connection", streams, mixer(f"{path}.attention", x))
            if i in (2, 5):
                continue
            ffn = "layers.1" if i == 0 else path
            x = self.rms(f"{ffn}.ffn_norm", self.read(f"{ffn}.ffn_connection.reader", streams))
            if i == 0:
                update = self.linear(f"{ffn}.ffn.ffn.w2", activate(self.linear(f"{ffn}.ffn.ffn.w1", x, 48)), DIM)
            else:
                shortcut = self.rms(f"{path}.shortcut_moe_pre_norm", self.read(f"{path}.shortcut_moe_reader", before))
                update = self.moe(path, x, shortcut)
            streams = self.write(f"{ffn}.ffn_connection", streams, update)
        return self.linear("output", self.rms("norm", self.read("wide_residual_readout", streams)), VOCAB)


@dataclass(frozen=True)
class DecoderCase:
    decoder: Decoder
    ids: Int[Array, "batch tokens"]
    positions: Int[Array, "batch tokens"]
    keychain: Keychain
    reference: Float[Array, "batch tokens vocab"]
    prefill: Float[Array, "batch tokens vocab"]


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DecoderCase]:
    path = tmp_path_factory.mktemp("nemo_chonk") / "params.json"
    path.write_text(json.dumps(PARAMS))
    config = NemoChonkConfig.from_json(path)
    decoder_config = config.to_decoder_config({})
    assert DecoderConfig.from_json(decoder_config.to_json()) == decoder_config
    # With this seed no indexer scores tie at zero, where the choice of blocks is arbitrary.
    torch.manual_seed(1)
    tokens = torch.randint(VOCAB, (2, sum(CHUNKS)))
    reference = TorchReference({})
    logits = torch_to_jax(reference.logits(tokens))
    decoder = decoder_config.init(EmptyInitializer(None, ShardingConfig.replicated(jax.devices("cpu")[:1])))
    weights = {name: torch_to_jax(weight) for name, weight in reference.weights.items()}
    decoder = load_nemo_chonk_decoder(decoder, weights, config.block_indices)
    ids = torch_to_jax(tokens.int())
    positions = jnp.broadcast_to(jnp.arange(ids.shape[1]), ids.shape)
    keychain = Keychain.init(0, sharding_config=decoder.sharding_config)
    with jax.set_mesh(decoder.sharding_config.mesh):
        prefill = decoder(ids, positions, forward_pass_config=PREFILL, keychain=keychain)
        yield DecoderCase(decoder, ids, positions, keychain, logits, prefill.logits)


def test_decoder_matches_torch(model: DecoderCase) -> None:
    assert_close(result=model.prefill, reference=model.reference, atol=1e-5, rtol=1e-4)


def test_chunked_decoding_matches_prefill(model: DecoderCase) -> None:
    transformer = PREFILL.transformer_forward_pass_config
    decode = replace(
        PREFILL,
        transformer_forward_pass_config=replace(
            transformer,
            mlp_forward_pass_config=replace(transformer.mlp_forward_pass_config, mode=ForwardPassMode.SINGLE_TOKEN),
        ),
    )
    batch, tokens = model.ids.shape
    state = model.decoder.init_static_state(batch, tokens, jnp.float32)
    chunks = []
    for start, end in pairwise(accumulate(CHUNKS, initial=0)):
        result = model.decoder(
            model.ids[:, start:end],
            model.positions[:, start:end],
            state=state,
            return_updated_state=True,
            forward_pass_config=decode if end - start == 1 else PREFILL,
            keychain=model.keychain,
        )
        state = result.updated_state
        chunks.append(result.logits)
    assert_close(result=jnp.concatenate(chunks, axis=1), reference=model.prefill, atol=1e-5, rtol=1e-4)


def test_padded_prefill_continues_from_real_tokens(model: DecoderCase) -> None:
    batch, tokens = model.ids.shape
    rows = jnp.arange(batch)
    lengths = jnp.array([tokens - 1, BUDGET - 1])
    padded = model.decoder(
        model.ids[:, :-1],
        model.positions[:, :-1],
        state=model.decoder.init_static_state(batch, tokens, jnp.float32),
        return_updated_state=True,
        lengths_without_padding=lengths,
        return_suffix_tokens=1,
        forward_pass_config=PREFILL,
        keychain=model.keychain,
    )
    assert_close(result=padded.logits[:, 0], reference=model.prefill[rows, lengths - 1], atol=1e-5, rtol=1e-4)
    continued = model.decoder(
        model.ids[rows, lengths][:, None],
        lengths[:, None],
        state=padded.updated_state,
        forward_pass_config=PREFILL,
        keychain=model.keychain,
    )
    assert_close(result=continued.logits[:, 0], reference=model.prefill[rows, lengths], atol=1e-5, rtol=1e-4)
