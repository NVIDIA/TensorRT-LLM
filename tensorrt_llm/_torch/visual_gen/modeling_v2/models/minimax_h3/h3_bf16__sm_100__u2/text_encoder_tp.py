# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3's text-only Qwen3-VL encoder on a tensor-parallel subgroup (launch-optimized eager path)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import _swiglu, swiglu
from tensorrt_llm.functional import AllReduceStrategy

from ..components.linear import Linear, TensorParallelSubgroup, TensorParallelSum, shard_bounds
from .kernels.text_qk_norm_rope import apply_text_qk_norm_rope
from .ops.text_attention import text_causal_attention, text_causal_attn_op
from .ops.text_qk_norm_rope import text_qk_norm_rope
from .packing import MINIMAX_H3_TEXT_ENCODER_LAYER

_VALID_TEXT_ENC_MODES = ("baseline", "eager_opt")


def resolve_text_encoder_mode(mode: str | None = None) -> str:
    """Resolve active text-encoder mode from argument or ``TRTLLM_H3_TEXT_ENC_MODE``."""
    raw = mode if mode is not None else os.environ.get("TRTLLM_H3_TEXT_ENC_MODE", "eager_opt")
    norm = str(raw).strip().lower()
    if not norm:
        return "eager_opt"
    if norm not in _VALID_TEXT_ENC_MODES:
        raise ValueError(
            f"Unsupported TRTLLM_H3_TEXT_ENC_MODE={raw!r}; expected one of {_VALID_TEXT_ENC_MODES}."
        )
    return norm


def _can_direct_bf16_linear(lin: Linear) -> bool:
    return (
        not getattr(lin, "has_any_quant", False)
        and getattr(lin, "all_reduce", None) is None
        and not getattr(
            getattr(lin, "strategy", None),
            "use_quack_bf16_gemm",
            getattr(lin, "use_quack_bf16_gemm", False),
        )
        and hasattr(lin, "weight")
    )


def _direct_linear(lin: Linear, x: torch.Tensor) -> torch.Tensor:
    if _can_direct_bf16_linear(lin):
        bias = lin.bias if (lin.tp_mode != "row" or lin.tp_rank == 0) else None
        return F.linear(x, lin.weight, bias)
    return lin(x)


def _norm(x, residual, weight, eps):
    if IS_FLASHINFER_AVAILABLE:
        if residual is None:
            return flashinfer_rmsnorm(x, weight, eps), x
        return flashinfer_fused_add_rmsnorm(x, residual, weight, eps)
    total = x.float() if residual is None else x.float() + residual.float()
    normalized = total * torch.rsqrt(total.square().mean(dim=-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype), total.to(x.dtype)


def _rope_scaling(config, rope, rotary_dim, theta):
    if rope.get("rope_type") != "yarn":
        return 1.0, 0.0, 0.0, 1.0

    max_pos = rope.get("original_max_position_embeddings", config.max_position_embeddings)
    factor = (
        config.max_position_embeddings / max_pos
        if "original_max_position_embeddings" in rope
        else rope.get("factor", 1.0)
    )

    def correction_dim(rotations):
        return rotary_dim * math.log(max_pos / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = correction_dim(rope.get("beta_fast") or 32)
    high = correction_dim(rope.get("beta_slow") or 1)
    if rope.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, rotary_dim - 1)
    attention_factor = rope.get("attention_factor")
    if attention_factor is None:

        def mscale(value):
            return 1.0 + 0.1 * value * math.log(factor) if factor > 1 else 1.0

        scale, all_dim = rope.get("mscale"), rope.get("mscale_all_dim")
        attention_factor = mscale(scale) / mscale(all_dim) if scale and all_dim else mscale(1)
    return factor, low, high, attention_factor


class _TextBlock(nn.Module):
    def __init__(self, config, mapping, device):
        super().__init__()
        size, rank = mapping.tp_size, mapping.tp_rank
        hidden = config.hidden_size
        n_q, n_kv = config.num_attention_heads, config.num_key_value_heads
        if n_q < 1 or n_q % size:
            raise ValueError(
                f"num_attention_heads ({n_q}) must be positive and divisible by text_encoder_tp_size ({size})."
            )
        if n_kv < 1 or (n_kv % size and size % n_kv):
            raise ValueError(
                f"num_key_value_heads ({n_kv}) and text_encoder_tp_size ({size}) must be positive "
                "and one must divide the other."
            )
        self.dim = getattr(config, "head_dim", None) or hidden // n_q
        self.n_q = n_q // size
        self.n_kv = max(1, n_kv // size)
        self.eps = config.rms_norm_eps
        theta = getattr(config, "rope_theta", None)
        if theta is None:
            params = getattr(config, "rope_parameters", None)
            theta = params.get("rope_theta") if isinstance(params, dict) else None
        self.theta = float(theta) if theta is not None else 10000.0
        self.rotary_dim = int(self.dim * getattr(config, "partial_rotary_factor", 1.0))
        rope = (
            getattr(config, "rope_scaling", None) or getattr(config, "rope_parameters", None) or {}
        )
        self.rope_factor, self.rope_low, self.rope_high, self.rope_attention_factor = _rope_scaling(
            config, rope, self.rotary_dim, self.theta
        )
        self.q_width, self.kv_width = self.n_q * self.dim, self.n_kv * self.dim
        self.q_start = rank * self.q_width
        self.kv_start = rank * n_kv // size * self.dim
        self.ff_slice = slice(*shard_bounds(config.intermediate_size, size, rank))
        local_ffn = self.ff_slice.stop - self.ff_slice.start
        attn_bias = bool(getattr(config, "attention_bias", False))
        mlp_bias = bool(getattr(config, "mlp_bias", False))

        def projection(in_features, out_features, bias):
            return Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16).to(device)

        self.qkv_proj = projection(hidden, self.q_width + 2 * self.kv_width, attn_bias)
        self.o_proj = projection(self.q_width, hidden, attn_bias and rank == 0)
        self.gate_up_proj = projection(hidden, 2 * local_ffn, mlp_bias)
        self.down_proj = projection(local_ffn, hidden, mlp_bias and rank == 0)

        def gain(width):
            return nn.Parameter(
                torch.ones(width, device=device, dtype=torch.bfloat16), requires_grad=False
            )

        self.input_norm = gain(hidden)
        self.q_norm = gain(self.dim)
        self.k_norm = gain(self.dim)
        self.post_attn_norm = gain(hidden)
        self._softmax_scale = 1.0 / math.sqrt(self.dim)
        self._total_qkv_heads = self.n_q + 2 * self.n_kv

    def forward(self, x, residual, positions, offsets, reduce):
        x, residual = _norm(x, residual, self.input_norm, self.eps)
        qkv = text_qk_norm_rope(
            self.qkv_proj(x),
            self.q_norm,
            self.k_norm,
            positions,
            num_heads_q=self.n_q,
            num_heads_kv=self.n_kv,
            head_dim=self.dim,
            rotary_dim=self.rotary_dim,
            eps=self.eps,
            base=self.theta,
            factor=self.rope_factor,
            low=self.rope_low,
            high=self.rope_high,
            attention_factor=self.rope_attention_factor,
        )
        q, k, v = (
            part.reshape(x.shape[0], heads, self.dim).contiguous()
            for part, heads in zip(
                qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1),
                (self.n_q, self.n_kv, self.n_kv),
                strict=True,
            )
        )
        x = self.o_proj(text_causal_attention(q, k, v, offsets).flatten(1))
        if reduce is not None:
            x = reduce(x)
        x, residual = _norm(x, residual, self.post_attn_norm, self.eps)
        x = self.down_proj(swiglu(self.gate_up_proj(x)))
        if reduce is not None:
            x = reduce(x)
        return x, residual

    def forward_fast(self, x, residual, positions, offsets, reduce):
        """Launch-optimized block forward (zero QKV copy kernels)."""
        x, residual = _norm(x, residual, self.input_norm, self.eps)
        qkv = _direct_linear(self.qkv_proj, x)
        if qkv.is_cuda:
            apply_text_qk_norm_rope(
                qkv,
                self.q_norm,
                self.k_norm,
                positions,
                num_heads_q=self.n_q,
                num_heads_kv=self.n_kv,
                head_dim=self.dim,
                rotary_dim=self.rotary_dim,
                eps=self.eps,
                base=self.theta,
                factor=self.rope_factor,
                low=self.rope_low,
                high=self.rope_high,
                attention_factor=self.rope_attention_factor,
            )
        else:
            qkv = text_qk_norm_rope.reference(
                qkv,
                self.q_norm,
                self.k_norm,
                positions,
                num_heads_q=self.n_q,
                num_heads_kv=self.n_kv,
                head_dim=self.dim,
                rotary_dim=self.rotary_dim,
                eps=self.eps,
                base=self.theta,
                factor=self.rope_factor,
                low=self.rope_low,
                high=self.rope_high,
                attention_factor=self.rope_attention_factor,
            )
        qkv_3d = qkv.view(x.shape[0], self._total_qkv_heads, self.dim)
        q = qkv_3d[:, : self.n_q]
        k = qkv_3d[:, self.n_q : self.n_q + self.n_kv]
        v = qkv_3d[:, self.n_q + self.n_kv :]
        if q.is_cuda:
            attn_out = text_causal_attn_op(q, k, v, offsets, self._softmax_scale)
        else:
            attn_out = text_causal_attention.reference(q, k, v, offsets).to(q.dtype)
        x = _direct_linear(self.o_proj, attn_out.flatten(1))
        if reduce is not None:
            x = reduce(x)
        x, residual = _norm(x, residual, self.post_attn_norm, self.eps)
        gate_up = _direct_linear(self.gate_up_proj, x)
        act = _swiglu(gate_up, None) if gate_up.is_cuda else swiglu.reference(gate_up)
        x = _direct_linear(self.down_proj, act)
        if reduce is not None:
            x = reduce(x)
        return x, residual

    def load_weights(self, weights, prefix):
        def get(key):
            return weights[prefix + key]

        q_rows = slice(self.q_start, self.q_start + self.q_width)
        kv_rows = slice(self.kv_start, self.kv_start + self.kv_width)
        for suffix in ("weight", "bias"):
            qkv = getattr(self.qkv_proj, suffix)
            if qkv is not None:
                for target, name, rows in zip(
                    qkv.split((self.q_width, self.kv_width, self.kv_width)),
                    ("q", "k", "v"),
                    (q_rows, kv_rows, kv_rows),
                    strict=True,
                ):
                    target.copy_(get(f"self_attn.{name}_proj.{suffix}")[rows])
            gate_up = getattr(self.gate_up_proj, suffix)
            if gate_up is not None:
                for target, name in zip(gate_up.chunk(2), ("gate", "up"), strict=True):
                    target.copy_(get(f"mlp.{name}_proj.{suffix}")[self.ff_slice])
        self.o_proj.weight.copy_(get("self_attn.o_proj.weight")[:, q_rows])
        self.down_proj.weight.copy_(get("mlp.down_proj.weight")[:, self.ff_slice])
        for module, name in ((self.o_proj, "self_attn.o_proj"), (self.down_proj, "mlp.down_proj")):
            if module.bias is not None:
                module.bias.copy_(get(name + ".bias")[:])
        self.input_norm.copy_(get("input_layernorm.weight")[:])
        self.q_norm.copy_(get("self_attn.q_norm.weight")[:])
        self.k_norm.copy_(get("self_attn.k_norm.weight")[:])
        self.post_attn_norm.copy_(get("post_attention_layernorm.weight")[:])


class MiniMaxH3TensorParallelTextEncoder(nn.Module):
    """Encode one prompt through the first target_layer Qwen3-VL text blocks."""

    def __init__(
        self,
        text_config: Any,
        mapping: TensorParallelSubgroup,
        device: torch.device,
        *,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        max_num_tokens: int | None = None,
    ) -> None:
        super().__init__()
        if text_config.num_hidden_layers <= target_layer:
            raise ValueError(
                "MiniMax-H3 requires the unnormalized hidden state after Qwen3-VL "
                f"layer {target_layer}, but the encoder has {text_config.num_hidden_layers} layers."
            )
        self.target_layer = target_layer
        self.mapping = mapping
        self.device = device
        self.dtype = torch.bfloat16
        self.vocab_size = text_config.vocab_size
        local_vocab = math.ceil(self.vocab_size / mapping.tp_size)
        self.vocab_start = mapping.tp_rank * local_vocab
        self.vocab_stop = min(self.vocab_start + local_vocab, self.vocab_size)
        self.embedding = nn.Parameter(
            torch.empty(local_vocab, text_config.hidden_size, dtype=self.dtype, device=device),
            requires_grad=False,
        )
        self.reduce = TensorParallelSum(mapping, strategy=AllReduceStrategy.NCCL, dtype=self.dtype)
        self.layers = nn.ModuleList(
            _TextBlock(text_config, mapping, device) for _ in range(target_layer)
        )
        self._max_cached_pos = max(8192, int(max_num_tokens or 0))
        self._positions_buf: torch.Tensor | None = None
        self._offsets_cache: dict[int, torch.Tensor] = {}
        self._prewarmed_modes: set[str] = set()
        self.eval()

    @classmethod
    def from_pretrained_config(
        cls,
        checkpoint_dir: str | Path,
        mapping: TensorParallelSubgroup,
        device: torch.device,
        *,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
    ) -> MiniMaxH3TensorParallelTextEncoder:
        config = AutoConfig.from_pretrained(checkpoint_dir, subfolder="text_encoder")
        if not hasattr(config, "text_config"):
            raise ValueError("MiniMax-H3 text_encoder config must contain text_config.")
        return cls(config.text_config, mapping, device, target_layer=target_layer)

    @torch.no_grad()
    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        weights = {
            key.removeprefix("model.").removeprefix("language_model."): value
            for key, value in weights.items()
        }
        rows = weights["embed_tokens.weight"][self.vocab_start : self.vocab_stop]
        self.embedding[: len(rows)].copy_(rows)
        self.embedding[len(rows) :].zero_()
        for idx, layer in enumerate(self.layers):
            layer.load_weights(weights, f"layers.{idx}.")

    def _get_positions(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if (
            self._positions_buf is None
            or self._positions_buf.device != device
            or self._positions_buf.shape[0] < seq_len
        ):
            cap = max(self._max_cached_pos, seq_len)
            self._positions_buf = torch.arange(cap, device=device, dtype=torch.int32)
        return self._positions_buf[:seq_len]

    def _get_offsets(self, seq_len: int, device: torch.device) -> torch.Tensor:
        cached = self._offsets_cache.get(seq_len)
        if cached is None or cached.device != device:
            cached = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
            self._offsets_cache[seq_len] = cached
        return cached

    def _embed_input_ids(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, Any]:
        if self.mapping.tp_size == 1:
            return F.embedding(input_ids, self.embedding), None
        valid = (input_ids >= self.vocab_start) & (input_ids < self.vocab_stop)
        ids = (input_ids - self.vocab_start).masked_fill(~valid, 0)
        x = self.reduce(F.embedding(ids, self.embedding).masked_fill_(~valid.unsqueeze(-1), 0))
        return x, self.reduce

    def _encode_eager_opt(self, input_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        x, reduce = self._embed_input_ids(input_ids)
        seq_len = int(input_ids.shape[0])
        positions = self._get_positions(seq_len, device)
        offsets = self._get_offsets(seq_len, device)
        residual = None
        for block in self.layers:
            x, residual = block.forward_fast(x, residual, positions, offsets, reduce)
        if residual is not None:
            x = x + residual
        return x.unsqueeze(0)

    @torch.inference_mode()
    def prewarm_for_serving(self, *, mode: str | None = None) -> dict[str, Any]:
        """Pre-warm text-encoder position buffers during startup warmup."""
        resolved_mode = resolve_text_encoder_mode(mode)
        device = self.embedding.device
        info: dict[str, Any] = {
            "mode": resolved_mode,
            "tp_size": int(self.mapping.tp_size),
            "device": str(device),
            "warmed_lengths": [],
        }
        if resolved_mode == "baseline" or device.type != "cuda":
            return info
        if resolved_mode in self._prewarmed_modes:
            info["already_prewarmed"] = True
            return info

        torch.cuda.set_device(device)
        _ = self._get_positions(512, device)
        if os.environ.get("TRTLLM_H3_TEXT_ENC_PREWARM_CUBLAS", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            dummy = torch.zeros(200, device=device, dtype=torch.long)
            x, reduce = self._embed_input_ids(dummy)
            pos = self._get_positions(200, device)
            off = self._get_offsets(200, device)
            _ = self.layers[0].forward_fast(x, None, pos, off, reduce)
            info["warmed_lengths"].append(200)

        self._prewarmed_modes.add(resolved_mode)
        return info

    @torch.inference_mode()
    def encode(
        self,
        input_ids: torch.Tensor,
        *,
        mode: str | None = None,
    ) -> torch.Tensor:
        device = self.embedding.device
        input_ids = input_ids.reshape(-1).to(device=device, dtype=torch.long)
        if device.type == "cuda":
            torch.cuda.set_device(device)

        resolved_mode = resolve_text_encoder_mode(mode)
        if resolved_mode == "baseline":
            x, reduce = self._embed_input_ids(input_ids)
            seq_len = len(input_ids)
            offsets = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
            positions = torch.arange(seq_len, device=device, dtype=torch.int32)
            residual = None
            for block in self.layers:
                x, residual = block(x, residual, positions, offsets, reduce)
            if residual is not None:
                x = x + residual
            return x.unsqueeze(0)

        return self._encode_eager_opt(input_ids, device)
