# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3's text-only Qwen3-VL encoder on a tensor-parallel subgroup."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import swiglu
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger

from ..ops.text_attention import text_causal_attention
from ..ops.text_qk_norm_rope import text_qk_norm_rope
from ..packing import MINIMAX_H3_TEXT_ENCODER_LAYER
from .components.linear import Linear, TensorParallelSubgroup, TensorParallelSum, shard_bounds

_TP1_COMPILE_MIN_SEQ = 2
_TP1_COMPILE_MAX_SEQ = 4096
_TP1_GRAPH_OFF_COMPILE_OPTIONS: dict[str, Any] = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "coordinate_descent_tuning": False,
    "cpp_wrapper": True,
    "emulate_precision_casts": True,
}


def _reduce_inplace(
    tensor: torch.Tensor,
    reduce: TensorParallelSum | None,
) -> torch.Tensor:
    """Reduce a freshly allocated projection output across the text-encoder TP group."""
    if reduce is None:
        return tensor
    pg = getattr(reduce, "process_group", None) or getattr(reduce, "_process_group", None)
    if pg is not None and tensor.is_contiguous():
        dist.all_reduce(tensor, group=pg)
        return tensor
    return reduce(tensor)


def _linear_and_reduce(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    reduce: TensorParallelSum | None,
) -> torch.Tensor:
    """Linear projection followed by in-place TP all-reduce when needed."""
    x = F.linear(input_2d, weight, bias)
    return _reduce_inplace(x, reduce)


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
        # When TP exceeds the KV head count, consecutive ranks share one KV head.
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

    def forward(self, x, residual, positions, offsets, reduce):
        x, residual = _norm(x, residual, self.input_norm, self.eps)
        qkv = text_qk_norm_rope(
            F.linear(x, self.qkv_proj.weight, self.qkv_proj.bias),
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
        seq_len = x.shape[0]
        q_raw, k_raw, v_raw = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        q = q_raw.reshape(seq_len, self.n_q, self.dim).contiguous()
        k = k_raw.reshape(seq_len, self.n_kv, self.dim).contiguous()
        v = v_raw.reshape(seq_len, self.n_kv, self.dim).contiguous()
        x = _linear_and_reduce(
            text_causal_attention(q, k, v, offsets).flatten(1),
            self.o_proj.weight,
            self.o_proj.bias,
            reduce,
        )
        x, residual = _norm(x, residual, self.post_attn_norm, self.eps)
        gate_up = F.linear(x, self.gate_up_proj.weight, self.gate_up_proj.bias)
        x = _linear_and_reduce(
            swiglu(gate_up),
            self.down_proj.weight,
            self.down_proj.bias,
            reduce,
        )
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


class _CompiledExactFP32ResTextEncoder(nn.Module):
    """Graph-off Inductor-compiled TP=1 Qwen3-VL 50-layer text encoder.

    Matches FlashInfer fused_add_rmsnorm semantics (FP32 residual addition -> BF16
    residual state + FP32 RMSNorm*gain -> BF16), exact FP32 RoPE, FlashAttention SDPA,
    and FP32 SwiGLU. Keeps CUDA graphs disabled via per-compile Inductor options.
    """

    def __init__(
        self,
        src: "MiniMaxH3TensorParallelTextEncoder",
        *,
        max_pos: int = _TP1_COMPILE_MAX_SEQ,
    ) -> None:
        super().__init__()
        self.embedding = src.embedding
        self.layers = src.layers
        cfg = src.layers[0]
        self.eps = float(cfg.eps)
        self.n_q = int(cfg.n_q)
        self.n_kv = int(cfg.n_kv)
        self.dim = int(cfg.dim)
        self.rotary_dim = int(cfg.rotary_dim)
        self.q_width = int(cfg.q_width)
        self.kv_width = int(cfg.kv_width)
        self.attn_factor = float(cfg.rope_attention_factor)
        self.max_pos = int(max_pos)

        pair = torch.arange(self.rotary_dim // 2, device=src.embedding.device, dtype=torch.float32)
        freq = float(cfg.theta) ** (-2.0 * pair / float(self.rotary_dim))
        if cfg.rope_factor != 1.0:
            low, high = float(cfg.rope_low), float(cfg.rope_high)
            if abs(high - low) <= 1e-6:
                high += 0.001
            ramp = ((pair - low) / (high - low)).clamp(0.0, 1.0)
            freq = (freq / float(cfg.rope_factor)) * ramp + freq * (1.0 - ramp)
        pos = torch.arange(self.max_pos, device=src.embedding.device, dtype=torch.float32)
        angle = pos[:, None] * freq[None, :]
        self.register_buffer(
            "cos_table",
            (angle.cos() * self.attn_factor).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "sin_table",
            (angle.sin() * self.attn_factor).contiguous(),
            persistent=False,
        )

    def _qk_norm_rope(
        self,
        x_bf16: torch.Tensor,
        gain: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        xf = x_bf16.float()
        xf = xf * (torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * gain.float())
        rot = self.rotary_dim
        half = rot // 2
        x1 = xf[..., :half]
        x2 = xf[..., half:rot]
        c = cos[:, None, :]
        s = sin[:, None, :]
        y1 = x1 * c - x2 * s
        y2 = x2 * c + x1 * s
        if rot == self.dim:
            return torch.cat((y1, y2), dim=-1).to(torch.bfloat16)
        return torch.cat((y1, y2, xf[..., rot:]), dim=-1).to(torch.bfloat16)

    def _add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        gain: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            rf = x.float()
            res_out = x
        else:
            rf = residual.float() + x.float()
            res_out = rf.to(torch.bfloat16)
        normed = rf * (torch.rsqrt(rf.square().mean(-1, keepdim=True) + self.eps) * gain.float())
        return normed.to(torch.bfloat16), res_out

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[0]
        x = F.embedding(input_ids, self.embedding)
        cos = self.cos_table[:seq_len]
        sin = self.sin_table[:seq_len]
        residual: torch.Tensor | None = None
        for blk in self.layers:
            h, residual = self._add_rmsnorm(x, residual, blk.input_norm)
            qkv = F.linear(h, blk.qkv_proj.weight, blk.qkv_proj.bias)
            q_raw, k_raw, v_raw = qkv.split((self.q_width, self.kv_width, self.kv_width), dim=-1)
            q = self._qk_norm_rope(q_raw.view(seq_len, self.n_q, self.dim), blk.q_norm, cos, sin)
            k = self._qk_norm_rope(k_raw.view(seq_len, self.n_kv, self.dim), blk.k_norm, cos, sin)
            v = v_raw.view(seq_len, self.n_kv, self.dim)
            qt = q.transpose(0, 1).unsqueeze(0)
            kt = k.transpose(0, 1).unsqueeze(0)
            vt = v.transpose(0, 1).unsqueeze(0)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attn = F.scaled_dot_product_attention(
                    qt,
                    kt,
                    vt,
                    is_causal=True,
                    enable_gqa=(self.n_q != self.n_kv),
                )
            attn = attn.squeeze(0).transpose(0, 1).reshape(seq_len, self.q_width)
            x = F.linear(attn, blk.o_proj.weight, blk.o_proj.bias)
            h2, residual = self._add_rmsnorm(x, residual, blk.post_attn_norm)
            gu = F.linear(h2, blk.gate_up_proj.weight, blk.gate_up_proj.bias)
            gf, uf = gu.float().chunk(2, dim=-1)
            x = F.linear(
                (F.silu(gf) * uf).to(torch.bfloat16),
                blk.down_proj.weight,
                blk.down_proj.bias,
            )
        if residual is not None:
            return (residual + x).unsqueeze(0)
        return x.unsqueeze(0)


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
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.hidden_size = int(text_config.hidden_size)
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
        self._compiled_tp1_enabled: bool = False
        self._compiled_tp1_mod: _CompiledExactFP32ResTextEncoder | None = None
        self._compiled_tp1_fn: Any = None
        self._compiled_tp1_failed: bool = False
        self._compiled_tp1_last_error: str | None = None
        self._compiled_tp1_warmed: bool = False
        self._compiled_tp1_weight_ptr: int | None = None
        self.eval()

    def set_compiled_tp1_enabled(self, enabled: bool) -> None:
        self._compiled_tp1_enabled = (
            bool(enabled) and self.mapping.tp_size == 1 and self.device.type == "cuda"
        )
        if not self._compiled_tp1_enabled:
            self._compiled_tp1_mod = None
            self._compiled_tp1_fn = None
            self._compiled_tp1_warmed = False
            self._compiled_tp1_weight_ptr = None

    def _ensure_compiled_tp1(self) -> Any:
        if (
            not self._compiled_tp1_enabled
            or self._compiled_tp1_failed
            or self._use_cuda_graph
            or self.mapping.tp_size != 1
            or self.device.type != "cuda"
        ):
            return None
        weight_ptr = self.embedding.data_ptr()
        if self._compiled_tp1_fn is not None and self._compiled_tp1_weight_ptr == weight_ptr:
            return self._compiled_tp1_fn
        try:
            mod = _CompiledExactFP32ResTextEncoder(self, max_pos=_TP1_COMPILE_MAX_SEQ).eval()
            compiled = torch.compile(
                mod,
                backend="inductor",
                fullgraph=True,
                dynamic=True,
                options=dict(_TP1_GRAPH_OFF_COMPILE_OPTIONS),
            )
            self._compiled_tp1_mod = mod
            self._compiled_tp1_fn = compiled
            self._compiled_tp1_weight_ptr = weight_ptr
            self._compiled_tp1_warmed = False
            return compiled
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning(
                "MiniMax-H3 compiled TP=1 text encoder setup failed; falling back to eager: %s",
                exc,
            )
            self._compiled_tp1_failed = True
            self._compiled_tp1_last_error = f"{type(exc).__name__}: {exc}"
            self._compiled_tp1_mod = None
            self._compiled_tp1_fn = None
            return None

    @torch.inference_mode()
    def warm_compiled_tp1(
        self,
        warm_lengths: tuple[int, ...] = (
            128,
            129,
            130,
            132,
            136,
            144,
            160,
            176,
            192,
            208,
            224,
            240,
            256,
        ),
    ) -> bool:
        fn = self._ensure_compiled_tp1()
        if fn is None:
            return False
        if self._compiled_tp1_warmed:
            return True
        device = self.embedding.device
        if device.type != "cuda":
            return False
        torch.cuda.set_device(device)
        try:
            for length in warm_lengths:
                if not (_TP1_COMPILE_MIN_SEQ <= int(length) <= _TP1_COMPILE_MAX_SEQ):
                    continue
                dummy = torch.zeros(int(length), dtype=torch.long, device=device)
                torch._dynamo.mark_dynamic(
                    dummy, 0, min=_TP1_COMPILE_MIN_SEQ, max=_TP1_COMPILE_MAX_SEQ
                )
                _ = fn(dummy)
            torch.cuda.current_stream(device).synchronize()
            self._compiled_tp1_warmed = True
            logger.info(
                "MiniMax-H3 warmed graph-off compiled TP=1 text encoder for seq_len in [%d, %d]",
                _TP1_COMPILE_MIN_SEQ,
                _TP1_COMPILE_MAX_SEQ,
            )
            return True
        except (RuntimeError, OSError, ValueError) as exc:
            logger.warning(
                "MiniMax-H3 compiled TP=1 text encoder warmup failed; falling back to eager: %s",
                exc,
            )
            self._compiled_tp1_failed = True
            self._compiled_tp1_last_error = f"{type(exc).__name__}: {exc}"
            self._compiled_tp1_mod = None
            self._compiled_tp1_fn = None
            self._compiled_tp1_warmed = False
            return False

    def cleanup(self, *, clear_compiled: bool = False) -> None:
        """Release optional compiled text-encoder wrappers."""
        if clear_compiled:
            self._compiled_tp1_mod = None
            self._compiled_tp1_fn = None
            self._compiled_tp1_warmed = False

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
        for i, layer in enumerate(self.layers):
            layer.load_weights(weights, f"layers.{i}.")

    def _forward_layers(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        if self.mapping.tp_size == 1:
            x = F.embedding(input_ids, self.embedding)
            reduce = None
        else:
            valid = (input_ids >= self.vocab_start) & (input_ids < self.vocab_stop)
            ids = (input_ids - self.vocab_start).masked_fill(~valid, 0)
            x = F.embedding(ids, self.embedding).masked_fill_(~valid.unsqueeze(-1), 0)
            x = _reduce_inplace(x, self.reduce)
            reduce = self.reduce
        residual = None
        for block in self.layers:
            x, residual = block(x, residual, positions, offsets, reduce)
        if residual is not None:
            x = x + residual
        return x

    @torch.inference_mode()
    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.embedding.device
        if device.type == "cuda":
            torch.cuda.set_device(device)
        flat_ids = input_ids.reshape(-1)
        seq_len = int(flat_ids.numel())
        input_ids_dev = flat_ids.to(
            device=device, dtype=torch.long, non_blocking=flat_ids.is_pinned()
        )
        if (
            device.type == "cuda"
            and self._compiled_tp1_enabled
            and not self._compiled_tp1_failed
            and _TP1_COMPILE_MIN_SEQ <= seq_len <= _TP1_COMPILE_MAX_SEQ
            and not torch.is_grad_enabled()
        ):
            compiled_fn = self._ensure_compiled_tp1()
            if compiled_fn is not None:
                try:
                    if not input_ids_dev.is_inference():
                        input_ids_dev = input_ids_dev.clone()
                    if not self._compiled_tp1_warmed:
                        torch._dynamo.mark_dynamic(
                            input_ids_dev,
                            0,
                            min=_TP1_COMPILE_MIN_SEQ,
                            max=_TP1_COMPILE_MAX_SEQ,
                        )
                    return compiled_fn(input_ids_dev)
                except (RuntimeError, OSError, ValueError) as exc:
                    logger.warning(
                        "MiniMax-H3 compiled TP=1 text encoder failed at seq_len=%d; "
                        "falling back to eager: %s",
                        seq_len,
                        exc,
                    )
                    self._compiled_tp1_failed = True
                    self._compiled_tp1_last_error = f"{type(exc).__name__}: {exc}"
                    self._compiled_tp1_mod = None
                    self._compiled_tp1_fn = None
        offsets = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        positions = torch.arange(seq_len, device=device, dtype=torch.int32)
        return self._forward_layers(input_ids_dev, positions, offsets).unsqueeze(0)
