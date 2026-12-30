from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate, pairwise

import cattrs
import jax
import jax.numpy as jnp
import torch
from einops import rearrange
from torch import Tensor
from torch.nn import functional
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers.models.qwen3_next.modeling_qwen3_next import causal_conv1d_fn, torch_recurrent_gated_delta_rule

from lalamo.initializer import EmptyInitializer
from lalamo.model_import.loaders.nemo_chonk import load_nemo_chonk_decoder
from lalamo.model_import.model_configs import NemoChonkConfig
from lalamo.module import ForwardPassMode, Keychain
from lalamo.modules import DecoderForwardPassConfig
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.torch_interop import torch_to_jax
from tests.common import assert_close

DIM, VOCAB, LATENT, EXPERT_HIDDEN = 40, 96, 32, 64
HEADS, KEY, VALUE, UPDATES = 2, 8, 4, 3
EXPERTS, TOP_K, BUDGET = 4, 2, 5
CHUNKS = (13, 1, 9)
PARAMS = {
    "dim": DIM,
    "vocab_size": VOCAB,
    "n_layers": 7,
    "hybrid_layer_pattern": "M-M*EME",
    "hidden_dim": 48,
    "n_heads": 4,
    "n_kv_heads": 1,
    "head_dim": 8,
    "norm_eps": 1e-5,
    "tied_embeddings": False,
    "nope": "nope",
    "q_lora_rank": None,
    "kv_lora_rank": None,
    "kv_sharing": None,
    "ragged_attention": None,
    "softmax_tanh_gating": None,
    "llama_4_scaling": None,
    "yarn": None,
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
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
        def conv(name: str, head_dim: int, updates: int = UPDATES) -> Tensor:
            channels = HEADS * updates * head_dim
            projected = self.linear(f"{path}.w{name}", x, channels)
            kernel = self.parameter(f"{path}.{name}_conv1d.weight", channels, 4)
            return rearrange(
                causal_conv1d_fn(projected.mT, kernel, activation="silu"),
                "batch (heads updates dim) tokens -> batch (tokens updates) heads dim",
                heads=HEADS,
                updates=updates,
            )

        q = conv("q", KEY, updates=1).repeat_interleave(UPDATES, dim=1)
        k = conv("k", KEY)
        v = conv("v", VALUE)
        beta = self.linear(f"{path}.w_beta", x, HEADS * UPDATES).sigmoid()
        beta = rearrange(beta, "batch tokens (heads updates) -> batch (tokens updates) heads", heads=HEADS)
        dt = self.linear(f"{path}.w_decay", x, HEADS) + self.parameter(f"{path}.decay.dt_bias", HEADS)
        decay = torch.zeros_like(beta)
        decay[:, ::UPDATES] = -self.parameter(f"{path}.decay.A_log", HEADS).exp() * functional.softplus(dt)
        # The recurrent rule scales normalized queries by 1 / sqrt(KEY).
        outputs, _ = torch_recurrent_gated_delta_rule(q, k, v, decay, beta, use_qk_l2norm_in_kernel=True)
        gate = functional.silu(self.linear(f"{path}.wo_gate", x, HEADS * VALUE))
        gated = outputs[:, UPDATES - 1 :: UPDATES] * gate.unflatten(-1, (HEADS, VALUE))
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
        packed = torch.randint(256, (rows, columns // 32, 16), dtype=torch.uint8)
        scale = torch.randint(120, 124, (rows, columns // 32), dtype=torch.uint8)
        self.weights[f"{path}.weight"] = packed.flatten(1)
        self.weights[f"{path}.weight_scale"] = scale
        return convert_moe_packed_tensors(packed[None], scale[None], dtype=torch.float32)[0]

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
            outputs.append(activate(latent @ up) @ down)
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
            if i == 2:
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


def test_nemo_chonk_decoder() -> None:
    decoder_config = cattrs.structure(PARAMS, NemoChonkConfig).to_decoder_config({})
    # With this seed no indexer scores tie at zero, where the choice of blocks is arbitrary.
    torch.manual_seed(1)
    token_ids = torch.randint(VOCAB, (2, sum(CHUNKS)))
    reference = TorchReference({})
    logits = torch_to_jax(reference.logits(token_ids))
    decoder = decoder_config.init(EmptyInitializer(None, ShardingConfig.replicated(jax.devices("cpu")[:1])))
    weights = {name: torch_to_jax(weight) for name, weight in reference.weights.items()}
    decoder = load_nemo_chonk_decoder(decoder, weights)
    ids = torch_to_jax(token_ids.int())
    batch, tokens = ids.shape
    positions = jnp.broadcast_to(jnp.arange(tokens), ids.shape)
    keychain = Keychain.init(0, sharding_config=decoder.sharding_config)
    config = DecoderForwardPassConfig.for_tracer_tests()
    forward = partial(decoder, forward_pass_config=config, keychain=keychain)
    with jax.set_mesh(decoder.sharding_config.mesh):
        prefill = forward(ids, positions).logits
        empty_state = decoder.init_static_state(batch, tokens, jnp.float32)
        assert_close(result=prefill, reference=logits, atol=1e-5, rtol=1e-4)
        for mode in ForwardPassMode:
            inference_config = DecoderForwardPassConfig.for_inference(mode)
            inference = forward(ids, positions, forward_pass_config=inference_config).logits.astype(jnp.float32)
            # BF16 rounding can change which experts or tokens a layer selects.
            assert_close(result=inference, reference=logits, atol=0.1, fraction_of_allowed_violations=0.02)

        transformer = config.transformer_forward_pass_config
        mlp = replace(transformer.mlp_forward_pass_config, mode=ForwardPassMode.SINGLE_TOKEN)
        decode = replace(config, transformer_forward_pass_config=replace(transformer, mlp_forward_pass_config=mlp))
        state = empty_state
        chunks = []
        for start, end in pairwise(accumulate(CHUNKS, initial=0)):
            result = forward(
                ids[:, start:end],
                positions[:, start:end],
                state=state,
                return_updated_state=True,
                forward_pass_config=decode if end - start == 1 else config,
            )
            state = result.updated_state
            chunks.append(result.logits)
        assert_close(result=jnp.concatenate(chunks, axis=1), reference=prefill, atol=1e-5, rtol=1e-4)

        rows = jnp.arange(batch)
        lengths = jnp.array([tokens - 1, BUDGET - 1])
        padded = forward(
            ids[:, :-1],
            positions[:, :-1],
            state=empty_state,
            return_updated_state=True,
            lengths_without_padding=lengths,
            return_suffix_tokens=1,
        )
        assert_close(result=padded.logits[:, 0], reference=prefill[rows, lengths - 1], atol=1e-5, rtol=1e-4)
        continued = forward(ids[rows, lengths][:, None], lengths[:, None], state=padded.updated_state)
        assert_close(result=continued.logits[:, 0], reference=prefill[rows, lengths], atol=1e-5, rtol=1e-4)
