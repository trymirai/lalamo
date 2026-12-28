import json
from dataclasses import dataclass, field, replace
from itertools import chain
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import Tensor, nn
from transformers.models.hy_v4.modeling_hy_v4 import (
    HYV4MLP,
    HYV4Attention,
    HYV4Config,
    HYV4Experts,
    HYV4HyperConnection,
    HYV4HyperHead,
    HYV4RMSNorm,
    HYV4RotaryEmbedding,
    HYV4TopkRouter,
    eager_attention_forward,
)

from lalamo.initializer import EmptyInitializer
from lalamo.model_import.loaders.hy_v4_flash import load_hy_v4_flash_decoder
from lalamo.model_import.model_configs import HFHyV4FlashConfig
from lalamo.model_import.model_configs.huggingface.hy_v4_flash import HFHyV4FlashTextConfig
from lalamo.module import ForwardPassMode, Keychain
from lalamo.modules import DecoderConfig, DecoderForwardPassConfig
from lalamo.utils.sharding import ShardingConfig
from lalamo.utils.torch_interop import torch_to_jax
from tests.common import assert_close

NUM_TOKENS = 64
TEXT_CONFIG = {
    "model_type": "hy_v4_flash",
    "hidden_size": 16,
    "num_hidden_layers": 3,
    "vocab_size": 64,
    "eos_token_id": 3,
    "tie_word_embeddings": False,
    "rms_norm_eps": 1e-5,
    "sandwich_norm": True,
    "enable_ihc": True,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_magnitude": 2.0,
    "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention"],
    "num_attention_heads": 2,
    "swa_num_attention_heads": 4,
    "sliding_window": 5,
    "max_position_embeddings": NUM_TOKENS,
    "rope_parameters": {
        layer: {"rope_type": "default", "rope_theta": theta, "mrope_section": [2, 1, 1], "mrope_interleaved": True}
        for layer, theta in (("sliding_attention", 10000), ("deepseek_sparse_attention", 10000000))
    },
    "q_lora_rank": 12,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "swa_qk_nope_head_dim": 8,
    "swa_qk_rope_head_dim": 8,
    "swa_v_head_dim": 16,
    "attention_bias": False,
    "use_mla": True,
    "gated_mla": True,
    "gating_type": "elementwise",
    "learnable_sink": True,
    "qk_norm": True,
    "full_nope": False,
    "dsa_skip_attn_post_norm": False,
    "gate_lora_rank": None,
    "o_lora_rank": None,
    "gate_groups": 1,
    "o_groups": 1,
    "use_compressed_indexer": True,
    "compressed_indexer_key_pooling": "gated",
    "compressed_indexer_skip_fine_select": True,
    "compressed_indexer_reuse_fine_indexer": False,
    "compressed_indexer_num_attention_heads": 8,
    "compressed_indexer_head_dim": 12,
    "compressed_indexer_compress_ratio": 4,
    "compressed_indexer_group_topk": 3,
    "compressed_indexer_candidate_topk": 12,
    "index_topk": 12,
    "indexer_types": ["full"] * 3,
    "mlp_layer_types": ["dense", "sparse", "sparse"],
    "hidden_act": "silu",
    "intermediate_size": 32,
    "moe_intermediate_size": 12,
    "routed_expert_hidden_size": 8,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "routed_scaling_factor": 3.998,
    "swiglu_limit": 0.4,
    "moe_router_enable_expert_bias": True,
    "moe_router_use_sigmoid": True,
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "engram_layer_ids": [2],
    "engram_layer_head_vocab_sizes": {"2": [[31, 37], [41, 43]]},
    "engram_max_ngram_size": 3,
    "engram_n_embed_per_ngram": 8,
    "engram_n_head_per_ngram": 2,
    "engram_pad_id": 7,
    "engram_seed": 0,
    "engram_fp8_embedding": False,
}


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    width = cos.size(-1)
    plain, rotary = x.split([x.size(-1) - width, width], dim=-1)
    even, odd = rotary.unflatten(-1, (-1, 2)).unbind(-1)
    cos = cos[:, :, None, : width // 2]
    sin = sin[:, :, None, : width // 2]
    return torch.cat([plain, even * cos - odd * sin, even * sin + odd * cos], dim=-1)


@dataclass(frozen=True)
class TorchReference:
    config: HFHyV4FlashTextConfig
    weights: dict[str, Tensor] = field(default_factory=dict)

    def parameter(self, name: str, *shape: int) -> Tensor:
        value = torch.randn(shape) * 0.2
        self.weights[name] = value
        return value

    def module[M: nn.Module](self, prefix: str, module: M) -> M:
        for name, tensor in module.state_dict().items():
            tensor.normal_(std=0.2)
            if tensor.ndim == 1 and name.endswith("weight"):
                tensor.add_(1)
            self.weights[prefix + name.removeprefix("hc_")] = tensor
        return module

    def linear(self, path: str, x: Tensor, width: int) -> Tensor:
        return nn.functional.linear(x, self.parameter(path + ".weight", width, x.size(-1)))

    def norm(self, path: str, x: Tensor) -> Tensor:
        return self.module(path + ".", HYV4RMSNorm(x.size(-1), self.config.rms_norm_eps))(x)

    def engram(self, path: str, layer_id: int, ids: Tensor, stream: Tensor) -> Tensor:
        config = self.config
        orders = config.engram_layer_head_vocab_sizes[layer_id]
        head_dim = config.engram_n_embed_per_ngram // config.engram_n_head_per_ngram
        token_map = torch.arange(config.vocab_size - 8, dtype=torch.int32) // 2 + 1
        self.weights[path + "lookup_table"] = token_map
        bound = np.iinfo(np.int64).max // (int(token_map.max()) + 1) // 2
        random = np.random.default_rng(config.engram_seed + 10007 * layer_id)
        factors = random.integers(0, bound, size=config.engram_max_ngram_size) * 2 + 1
        tokens = token_map[torch.where(ids < token_map.size(0), ids, config.engram_pad_id)].long()
        mixed = tokens * int(factors[0])
        table = self.parameter(
            path + "multi_head_embedding.embedding.weight", sum(chain.from_iterable(orders)), head_dim
        )
        rows = []
        offset = 0
        for shift, sizes in enumerate(orders, start=1):
            previous = nn.functional.pad(tokens[:, :-shift], (shift, 0), value=int(token_map[config.engram_pad_id]))
            mixed = mixed ^ (previous * int(factors[shift]))
            for size in sizes:
                scale = self.parameter(f"{path}lookup_per_head_norms.{len(rows)}.weight", head_dim)
                rows.append(nn.functional.rms_norm(table[offset + mixed % size], (head_dim,), scale))
                offset += size
        embedding = torch.cat(rows, dim=-1)
        width = config.hidden_size
        value = self.module(path + "value_proj.", nn.Linear(embedding.size(-1), width))(embedding)
        signal = nn.functional.rms_norm(value, (width,), self.parameter(path + "unified_pre_gamma", width))
        outputs = []
        for i, residual in enumerate(stream.unbind(2)):
            key = self.module(f"{path}key_projs.{i}.", nn.Linear(embedding.size(-1), width))(embedding)
            key = nn.functional.rms_norm(key, (width,), self.parameter(f"{path}norm_key.{i}.weight", width))
            query = nn.functional.rms_norm(residual, (width,), self.parameter(f"{path}norm_query.{i}.weight", width))
            dot = (query * key).sum(-1, keepdim=True) / width**0.5
            gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
            scale = self.parameter(f"{path}unified_per_hc_scales.{i}", width)
            outputs.append(residual + (gate + scale) * signal)
        return torch.where((ids == config.engram_pad_id)[..., None, None], stream, torch.stack(outputs, dim=2))

    def compressed_mask(self, path: str, x: Tensor, latent: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        config = self.config
        ratio = config.compressed_indexer_compress_ratio
        heads = config.compressed_indexer_num_attention_heads
        width = config.compressed_indexer_head_dim
        queries = self.linear(path + "query_projection", latent, heads * width)
        queries = rotate(queries.unflatten(-1, (heads, width)), cos, sin)
        weights = self.linear(path + "head_weight_projection", x, heads)
        keys = self.linear(path + "token_key_projection", x, width)
        groups = self.norm(path + "token_key_norm", keys).unflatten(1, (-1, ratio))
        values = self.linear(path + "key_value_projection", groups, width)
        gates = self.linear(path + "key_gate_projection", groups, width)
        gates = gates + self.parameter(path + "intra_group_ape", ratio, width)
        pooled = (values * gates.softmax(dim=2)).sum(2)
        pooled = self.norm(path + "key_norm", pooled)
        pooled = rotate(pooled.unsqueeze(2), cos[:, ::ratio], sin[:, ::ratio]).squeeze(2)
        scores = torch.einsum("bthd,bgd->bthg", queries, pooled).relu()
        scores = (scores * weights.unsqueeze(-1)).sum(2) * (width * heads) ** -0.5
        current = torch.arange(x.size(1))[:, None] // ratio
        group = torch.arange(pooled.size(1))
        scores = scores.masked_fill(group >= current, -torch.inf)
        top = scores.topk(config.compressed_indexer_group_topk - 1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top, value=True)
        return ((selected & (group < current)) | (group == current)).repeat_interleave(ratio, dim=-1)

    def attention(self, path: str, index: int, x: Tensor, hf: HYV4Config) -> Tensor:
        layer_type = self.config.layer_types[index]
        sliding = layer_type == "sliding_attention"
        hf = replace(
            hf,
            num_attention_heads=self.config.swa_num_attention_heads if sliding else self.config.num_attention_heads,
            rope_parameters={"rope_type": "default", "rope_theta": self.config.rope_parameters[layer_type].rope_theta},
        )
        attention = self.module(path, HYV4Attention(hf, index))
        self.weights[path + "linear_gate.weight"] = self.weights.pop(path + "gate_proj.weight")
        self.weights[path + "learnable_sink_param"] = self.weights.pop(path + "sinks")
        positions = torch.arange(x.size(1))
        cos, sin = HYV4RotaryEmbedding(hf)(x, positions[None])
        latent = nn.functional.rms_norm(
            attention.q_a_proj(x), (hf.q_lora_rank,), attention.q_a_layernorm.weight, hf.rms_norm_eps
        )
        query = attention.q_b_proj(latent).unflatten(-1, (hf.num_attention_heads, -1))
        query = rotate(query, cos, sin).transpose(1, 2)
        kv, rotary = attention.kv_a_proj_with_mqa(x).split([hf.kv_lora_rank, hf.qk_rope_head_dim], dim=-1)
        kv = nn.functional.rms_norm(kv, (hf.kv_lora_rank,), attention.kv_a_layernorm.weight, hf.rms_norm_eps)
        key, value = attention.expand_kv(kv.unsqueeze(1), rotate(rotary.unsqueeze(2), cos, sin).transpose(1, 2))
        age = positions[:, None] - positions
        if sliding:
            visible = age[None] < self.config.sliding_window
        else:
            visible = self.compressed_mask(path + "compressed_indexer.", x, latent, cos, sin)
        mask = torch.where(visible[:, None] & (age >= 0), 0.0, -torch.inf)
        output, _ = eager_attention_forward(attention, query, key, value, mask, attention.scaling)
        return attention.o_proj(output.flatten(2) * attention.gate_proj(x).sigmoid())

    @torch.no_grad()
    def logits(self, ids: Tensor) -> Tensor:
        config = self.config
        torch.manual_seed(0)
        embedding = self.parameter("model.embed_tokens.weight", config.vocab_size, config.hidden_size)
        stream = embedding[ids].unsqueeze(2).expand(-1, -1, config.hc_mult, -1)
        hf = HYV4Config.from_dict(
            {
                **TEXT_CONFIG,
                "pad_token_id": config.engram_pad_id,
                "bos_token_id": 0,
                "layer_types": ["indexed_attention"] * config.num_hidden_layers,
                "indexer_types": ["shared"] * config.num_hidden_layers,
                "rope_parameters": None,
            }
        )
        for index, mlp_type in enumerate(config.mlp_layer_types):
            path = f"model.layers.{index}."
            if index + 1 in config.engram_layer_ids:
                stream = self.engram(path + "engram_layer.", index + 1, ids, stream)
            post, x = self.module(path + "hc_attn_layer.hc_pre.hc_", HYV4HyperConnection(hf))(stream)
            x = self.norm(path + "input_layernorm", x)
            update = self.attention(path + "self_attn.", index, x, hf)
            update = self.norm(path + "self_attn.post_proj_norm", update)
            stream = stream + post[..., None] * update.unsqueeze(2)
            post, x = self.module(path + "hc_mlp_layer.hc_pre.hc_", HYV4HyperConnection(hf))(stream)
            x = self.norm(path + "post_attention_layernorm", x)
            mlp = path + "mlp."
            if mlp_type == "dense":
                update = self.module(mlp, HYV4MLP(hf))(x)
                norm_name = "post_fc2_norm"
            else:
                _, scores, experts = self.module(mlp + "gate.", HYV4TopkRouter(hf))(x)
                shared = self.module(mlp + "shared_experts.", HYV4MLP(hf, config.moe_intermediate_size))(x)
                latent = self.linear(mlp + "routed_expert_down_proj", x, config.routed_expert_hidden_size)
                expert_config = replace(hf, hidden_size=config.routed_expert_hidden_size)
                routed = self.module(mlp + "experts.", HYV4Experts(expert_config))(
                    latent.flatten(0, 1), experts, scores
                )
                update = shared + self.linear(mlp + "routed_expert_up_proj", routed, config.hidden_size).view_as(x)
                norm_name = "combine_output_norm"
            update = self.norm(mlp + norm_name, update)
            stream = stream + post[..., None] * update.unsqueeze(2)
        x = self.module("model.hc_head.hc_head_", HYV4HyperHead(hf))(stream)
        x = self.norm("model.norm", x)
        return self.linear("lm_head", x, config.vocab_size)


@pytest.fixture
def foreign(tmp_path: Path) -> HFHyV4FlashConfig:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": "hy_v4_flash", "text_config": TEXT_CONFIG}))
    return HFHyV4FlashConfig.from_json(path)


def test_config_round_trip(foreign: HFHyV4FlashConfig) -> None:
    config = foreign.to_decoder_config({})
    assert DecoderConfig.from_json(config.to_json()) == config


def test_prefill_matches_torch_and_chunked_decoding(foreign: HFHyV4FlashConfig) -> None:
    config = foreign.text_config
    reference = TorchReference(config)
    ids = (torch.arange(NUM_TOKENS) * 7 + torch.tensor([[0], [13]])) % config.vocab_size
    expected = reference.logits(ids)
    weights = {name: torch_to_jax(tensor) for name, tensor in reference.weights.items()}
    sharding = ShardingConfig.replicated(jax.devices("cpu")[:1])
    decoder = load_hy_v4_flash_decoder(
        foreign.to_decoder_config({}).init(EmptyInitializer(jnp.float32, sharding)), weights, config.engram_seed
    )
    tokens = torch_to_jax(ids.int())
    positions = jnp.broadcast_to(jnp.arange(NUM_TOKENS, dtype=jnp.int32), tokens.shape)
    chunks = ((15, 4), (1, 1)) + ((15, 15), (1, 1)) * 3
    lengths = jnp.sum(jnp.array(chunks), axis=0)
    live = positions < lengths[:, None]
    keychain = Keychain.init(0, sharding_config=sharding)
    prefill = DecoderForwardPassConfig.for_tracer_tests()
    decode = replace(
        DecoderForwardPassConfig.for_inference(ForwardPassMode.SINGLE_TOKEN),
        embedding_forward_pass_config=prefill.embedding_forward_pass_config,
    )
    with jax.set_mesh(sharding.mesh):
        full = decoder(
            tokens, positions, lengths_without_padding=lengths, forward_pass_config=prefill, keychain=keychain
        )
        assert_close(result=full.logits[live], reference=torch_to_jax(expected)[live], atol=1e-5, rtol=1e-4)
        state = decoder.init_static_state(2, NUM_TOKENS, jnp.float32)
        start = jnp.zeros_like(lengths)
        rows = jnp.arange(2)[:, None]
        for chunk in chunks:
            size = max(chunk)
            chunk_lengths = jnp.array(chunk)
            chunk_positions = start[:, None] + jnp.arange(size)
            result = decoder(
                tokens[rows, chunk_positions],
                chunk_positions,
                lengths_without_padding=chunk_lengths,
                state=state,
                return_updated_state=True,
                forward_pass_config=decode if size == 1 else prefill,
                keychain=keychain,
            )
            state = result.updated_state
            valid = jnp.arange(size) < chunk_lengths[:, None]
            assert_close(
                result=result.logits[valid], reference=full.logits[rows, chunk_positions][valid], atol=1e-5, rtol=1e-4
            )
            start = start + chunk_lengths
