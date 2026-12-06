# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 checkpoint weights and tensor-parallel shards used by both decoder paths."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

from .experts import Glm53Experts


def _attention_tp(mapping):
    return 1 if mapping.enable_attention_dp else mapping.tp_size


def _parameter(*shape, dtype=torch.bfloat16):
    return nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)


class _Weight(nn.Module):
    def __init__(self, *shape, dtype=torch.bfloat16):
        super().__init__()
        self.weight = _parameter(*shape, dtype=dtype)


class _Fp8Projection(_Weight):
    def __init__(self, out_features, in_features):
        super().__init__(out_features, in_features, dtype=torch.float8_e4m3fn)
        self.input_scale = _parameter(dtype=torch.float32)
        self.weight_scale = _parameter(dtype=torch.float32)

    def forward(self, x):
        quantized, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
            x.contiguous(), self.input_scale
        )
        return torch.ops.trtllm.cublas_scaled_mm(
            quantized,
            self.weight.t(),
            scale_a=self.input_scale,
            scale_b=self.weight_scale,
            bias=None,
            out_dtype=x.dtype,
        )


class _DenseMLP(nn.Module):
    def __init__(self, hidden, local_intermediate):
        super().__init__()
        self.gate_proj = _Fp8Projection(local_intermediate, hidden)
        self.up_proj = _Fp8Projection(local_intermediate, hidden)
        self.down_proj = _Fp8Projection(hidden, local_intermediate)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SharedExpert(nn.Module):
    def __init__(self, hidden, local_intermediate):
        super().__init__()
        self.gate_up_proj = _Weight(2 * local_intermediate, hidden)
        self.down_proj = _Weight(hidden, local_intermediate)

    def forward(self, x):
        gate, up = F.linear(x, self.gate_up_proj.weight).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down_proj.weight)


class _MoE(nn.Module):
    def __init__(self, cfg, mapping, index):
        super().__init__()
        self.gate = _Weight(cfg.n_routed_experts, cfg.hidden_size)
        self.gate.e_score_correction_bias = _parameter(cfg.n_routed_experts)
        self.shared_experts = _SharedExpert(
            cfg.hidden_size,
            cfg.moe_intermediate_size * cfg.n_shared_experts // _attention_tp(mapping),
        )
        self.experts = Glm53Experts(mapping, index)

    def forward(self, x):
        logits = cublas_mm(x.contiguous(), self.gate.weight.t(), out_dtype=torch.float32)
        return self.experts(x, logits, self.gate.e_score_correction_bias) + self.shared_experts(x)


class _AttentionWeights(nn.Module):
    def __init__(self, cfg, mapping, owns_indexer, output_projection=None):
        super().__init__()
        heads = cfg.num_attention_heads // _attention_tp(mapping)
        q, kv, hidden = cfg.q_lora_rank, cfg.kv_lora_rank, cfg.hidden_size
        nope, rope, v = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim
        self.kv_a_proj_with_mqa = _Weight(q + kv + rope, hidden)
        self.q_b_proj = _Weight(heads * (nope + rope), q)
        self.k_b_proj_trans = _parameter(heads, kv, nope)
        self.v_b_proj = _parameter(heads, v, kv)
        self.o_proj = (
            _Weight(hidden, heads * v) if output_projection is None else output_projection()
        )
        self.q_a_layernorm = _Weight(q)
        self.kv_a_layernorm = _Weight(kv)
        self.mqa = nn.Module()
        self.mqa.indexer = None
        if owns_indexer:
            idx = self.mqa.indexer = nn.Module()
            idx.n_heads, idx.head_dim, idx.index_topk = (
                cfg.index_n_heads,
                cfg.index_head_dim,
                cfg.index_topk,
            )
            idx.use_fp4 = False
            idx.wq_b = _Weight(idx.n_heads * idx.head_dim, q)
            key_dtype = (
                torch.bfloat16 if os.getenv("TRTLLM_DSA_INDEXER_BF16") == "1" else torch.float32
            )
            idx.wk = _Weight(idx.head_dim, hidden, dtype=key_dtype)
            idx.weights_proj = _Weight(idx.n_heads, hidden, dtype=key_dtype)
            idx.k_norm = _Weight(idx.head_dim)
            idx.k_norm.bias = _parameter(idx.head_dim)
            idx.k_norm.variance_epsilon = 1e-6


class GlmLayerWeights(nn.Module):
    def __init__(self, model_config, index, output_projection=None):
        super().__init__()
        cfg, mapping = model_config.pretrained_config, model_config.mapping
        mtp = index == cfg.num_hidden_layers
        self.self_attn = _AttentionWeights(
            cfg, mapping, mtp or cfg.indexer_types[index] == "full", output_projection
        )
        self.input_layernorm = _Weight(cfg.hidden_size)
        self.post_attention_layernorm = _Weight(cfg.hidden_size)
        if index < cfg.first_k_dense_replace:
            self.mlp = _DenseMLP(cfg.hidden_size, cfg.intermediate_size // _attention_tp(mapping))
        else:
            self.mlp = _MoE(cfg, mapping, index)
        if mtp:
            self.enorm = _Weight(cfg.hidden_size)
            self.hnorm = _Weight(cfg.hidden_size)
            self.eh_proj = _Weight(cfg.hidden_size, 2 * cfg.hidden_size)
            self.shared_head_norm = _Weight(cfg.hidden_size)


class _Checkpoint(Mapping):
    def __init__(self, weights):
        self.weights = weights
        self.consumed = set()

    def __getitem__(self, key):
        value = self.weights[key]
        self.consumed.add(key)
        return value

    def __iter__(self):
        return iter(self.weights)

    def __len__(self):
        return len(self.weights)

    def read(self, key, cut=...):
        value = self[key]
        if isinstance(value, torch.Tensor):
            return value[cut]
        if cut is ...:
            return value[:] if value.get_shape() else value[()]
        return value[cut]

    def fill(self, dest, key, cut=...):
        value = self.read(key, cut)
        if value.shape != dest.shape:
            raise ValueError(f"{key}: shard {value.shape} does not fit {dest.shape}")
        dest.copy_(value, non_blocking=True)


def _shard(rank, rows):
    return slice(rank * rows, (rank + 1) * rows)


def _load_attention(reader, attn, prefix, rank):
    q = attn.q_a_layernorm.weight.numel()
    fused = attn.kv_a_proj_with_mqa.weight
    reader.fill(fused[:q], prefix + "q_a_proj.weight")
    reader.fill(fused[q:], prefix + "kv_a_proj_with_mqa.weight")
    for name in ("q_a_layernorm", "kv_a_layernorm"):
        reader.fill(getattr(attn, name).weight, prefix + name + ".weight")
    qb, out = attn.q_b_proj.weight, attn.o_proj.weight
    reader.fill(qb, prefix + "q_b_proj.weight", _shard(rank, qb.size(0)))
    if isinstance(attn.o_proj, _Weight):
        reader.fill(out, prefix + "o_proj.weight", (slice(None), _shard(rank, out.size(1))))
    else:
        attn.o_proj.load_weight(reader.read(prefix + "o_proj.weight"))

    heads, latent, nope = attn.k_b_proj_trans.shape
    v = attn.v_b_proj.size(1)
    kvb = reader.read(prefix + "kv_b_proj.weight", _shard(rank, heads * (nope + v)))
    k_weight, v_weight = kvb.reshape(heads, nope + v, latent).split([nope, v], dim=1)
    attn.k_b_proj_trans.copy_(k_weight.transpose(1, 2), non_blocking=True)
    attn.v_b_proj.copy_(v_weight, non_blocking=True)
    if attn.mqa.indexer is not None:
        for name, parameter in attn.mqa.indexer.named_parameters():
            reader.fill(parameter, prefix + "indexer." + name)


def _load_mlp(reader, mlp, prefix, rank):
    if isinstance(mlp, _DenseMLP):
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(mlp, name)
            cut = (
                (slice(None), _shard(rank, proj.weight.size(1)))
                if name == "down_proj"
                else _shard(rank, proj.weight.size(0))
            )
            reader.fill(proj.weight, prefix + name + ".weight", cut)
            for scale in ("input_scale", "weight_scale"):
                reader.fill(getattr(proj, scale), prefix + name + "." + scale)
        return

    reader.fill(mlp.gate.weight, prefix + "gate.weight")
    reader.fill(mlp.gate.e_score_correction_bias, prefix + "gate.e_score_correction_bias")
    shared = mlp.shared_experts
    gate, up = shared.gate_up_proj.weight.chunk(2, dim=0)
    rows = _shard(rank, gate.size(0))
    reader.fill(gate, prefix + "shared_experts.gate_proj.weight", rows)
    reader.fill(up, prefix + "shared_experts.up_proj.weight", rows)
    reader.fill(
        shared.down_proj.weight, prefix + "shared_experts.down_proj.weight", (slice(None), rows)
    )
    mlp.experts.load_weights(reader, prefix + "experts")


@torch.no_grad()
def load_weights(shell, weights):
    """Fill replicated weights, TP-local projections, and all local expert operands."""
    core = shell.model
    cfg, mapping = core.model_config.pretrained_config, core.model_config.mapping
    reader = _Checkpoint(weights)
    reader.fill(core.embed_tokens.weight, "model.embed_tokens.weight")
    reader.fill(core.norm.weight, "model.norm.weight")
    head = shell.lm_head.weight
    local_rank = 0 if mapping.enable_attention_dp else mapping.tp_rank
    start = local_rank * head.size(0)
    count = min(head.size(0), cfg.vocab_size - start)
    reader.fill(head[:count], "lm_head.weight", slice(start, start + count))
    head[count:].zero_()
    for index, layer in enumerate(core.layers):
        prefix = f"model.layers.{index}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            reader.fill(getattr(layer, name).weight, prefix + name + ".weight")
        _load_attention(reader, layer.self_attn, prefix + "self_attn.", local_rank)
        _load_mlp(reader, layer.mlp, prefix + "mlp.", local_rank)
        if index == cfg.num_hidden_layers:
            for name in ("enorm", "hnorm", "eh_proj"):
                reader.fill(getattr(layer, name).weight, prefix + name + ".weight")
            reader.fill(layer.shared_head_norm.weight, prefix + "shared_head.norm.weight")
    remaining = set(weights) - reader.consumed
    if mapping.moe_ep_size > 1:
        # A rank deliberately skips only the tensor operands of unheld experts.
        key = re.compile(
            r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(?:gate_proj|up_proj|down_proj)\.(weight|weight_scale)"
        )
        local = cfg.n_routed_experts // mapping.moe_ep_size

        def unheld(name):
            match = key.fullmatch(name)
            if not match:
                return False
            layer, expert = map(int, match.groups()[:2])
            return (
                cfg.first_k_dense_replace <= layer <= cfg.num_hidden_layers
                and expert < cfg.n_routed_experts
                and expert // local != mapping.moe_ep_rank
                and (layer != cfg.num_hidden_layers or match[3] == "weight")
            )

        remaining = {name for name in remaining if not unheld(name)}
    if remaining:
        raise ValueError(f"unconsumed GLM-5.3 checkpoint tensors: {sorted(remaining)[:8]}")
