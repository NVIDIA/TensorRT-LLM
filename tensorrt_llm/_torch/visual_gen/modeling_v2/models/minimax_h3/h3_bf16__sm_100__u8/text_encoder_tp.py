# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3's text-only Qwen3-VL encoder on a tensor-parallel subgroup."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig

from tensorrt_llm._utils import prefer_pinned

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # noqa: BLE001
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.activation.swiglu import swiglu
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.logger import logger

from ..kernels.text_qk_norm_rope import text_qk_norm_rope_kernel
from ..kernels.text_swiglu import text_swiglu_kernel
from ..ops.text_attention import text_causal_attention, text_causal_attention_into
from ..ops.text_qk_norm_rope import text_qk_norm_rope
from ..packing import MINIMAX_H3_TEXT_ENCODER_LAYER
from .components.linear import Linear, TensorParallelSubgroup, TensorParallelSum, shard_bounds
from .ops.target_policy import get_target_policy

_TEXT_ENCODER_GRAPH_BUCKETS = (64, 128, 256, 512)
_CPP_RUNNER_VALID_MODES = ("auto", "cpp", "python_fast", "incumbent")
_COMPACT_NORM_MAX_ELEMS = 2**31 - 1
_OFFSETS_CACHE_MAX_ENTRIES = 64


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _te_cpp_runner_mode() -> str:
    raw = os.environ.get("H3_TE_CPP_RUNNER", "auto").strip().lower()
    return raw if raw in _CPP_RUNNER_VALID_MODES else "auto"


def _te_cpp_strided_qkv_enabled() -> bool:
    return _env_flag("H3_TE_CPP_STRIDED_QKV", True)


def _te_attn_replicated_enabled() -> bool:
    return _env_flag("H3_TE_ATTN_REPLICATED", get_target_policy().default_te_attn_replicated)


def _select_graph_bucket(seq_len: int) -> int | None:
    for bucket in _TEXT_ENCODER_GRAPH_BUCKETS:
        if seq_len <= bucket:
            return bucket
    return None


def _reduce_inplace(
    tensor: torch.Tensor,
    reduce: TensorParallelSum | None,
) -> torch.Tensor:
    """Reduce a freshly allocated contiguous projection output in place."""
    if reduce is None:
        return tensor
    pg = getattr(reduce, "process_group", None) or getattr(reduce, "_process_group", None)
    if pg is not None and tensor.is_contiguous():
        dist.all_reduce(tensor, group=pg)
        return tensor
    return reduce(tensor)


def _projection_reduce(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    reduce: TensorParallelSum | None,
    *,
    fp32_partials: bool,
) -> torch.Tensor:
    """Keep TP4 row-parallel partials and their sum in FP32 until one BF16 cast."""
    if not fp32_partials:
        return _reduce_inplace(F.linear(x, weight, bias), reduce)
    pg = (
        getattr(reduce, "process_group", None) or getattr(reduce, "_process_group", None)
        if reduce is not None
        else None
    )
    if reduce is None or pg is None:
        raise RuntimeError("FP32 TP4 text projections require the configured NCCL subgroup")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.ndim != 2:
        raise RuntimeError("FP32 TP4 text projections require 2-D BF16 inputs and BF16 weights")
    partial = torch.mm(x, weight.t(), out_dtype=torch.float32)
    if partial.dtype != torch.float32:
        raise RuntimeError("CUDA mm did not retain the FP32 projection partial")
    if bias is not None:
        partial.add_(bias.float())
    dist.all_reduce(partial, group=pg)
    return partial.to(x.dtype)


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
    def __init__(self, config, mapping, device, *, attn_replicated: bool = False):
        super().__init__()
        size, rank = mapping.tp_size, mapping.tp_rank
        self._fp32_tp_partials = (size == 4) and bool(get_target_policy().default_te_fp32_partials)
        self._attn_replicated = bool(attn_replicated) and size > 1
        attn_size = 1 if self._attn_replicated else size
        attn_rank = 0 if self._attn_replicated else rank
        hidden = config.hidden_size
        n_q, n_kv = config.num_attention_heads, config.num_key_value_heads
        if n_q < 1 or n_q % attn_size:
            raise ValueError(
                f"num_attention_heads ({n_q}) must be positive and divisible by attention TP size ({attn_size})."
            )
        if n_kv < 1 or (n_kv % attn_size and attn_size % n_kv):
            raise ValueError(
                f"num_key_value_heads ({n_kv}) and attention TP size ({attn_size}) must be positive "
                "and one must divide the other."
            )
        self.dim = getattr(config, "head_dim", None) or hidden // n_q
        self.n_q = n_q // attn_size
        self.n_kv = max(1, n_kv // attn_size)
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
        self.q_start = attn_rank * self.q_width
        # When TP exceeds the KV head count, consecutive ranks share one KV head.
        self.kv_start = attn_rank * n_kv // attn_size * self.dim
        self.ff_slice = slice(*shard_bounds(config.intermediate_size, size, rank))
        local_ffn = self.ff_slice.stop - self.ff_slice.start
        attn_bias = bool(getattr(config, "attention_bias", False))
        mlp_bias = bool(getattr(config, "mlp_bias", False))

        def projection(in_features, out_features, bias):
            return Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16).to(device)

        self.qkv_proj = projection(hidden, self.q_width + 2 * self.kv_width, attn_bias)
        self.o_proj = projection(self.q_width, hidden, attn_bias and attn_rank == 0)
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
        self._local_ffn = local_ffn
        self._qkv_width = self.q_width + 2 * self.kv_width
        self._fast_cache: tuple[Any, ...] | None = None

    def _invalidate_fast_cache(self) -> None:
        self._fast_cache = None

    def _get_fast_cache(self) -> tuple[Any, ...]:
        cache = self._fast_cache
        if cache is not None and cache[0] == int(self.qkv_proj.weight.data_ptr()):
            return cache
        o_bias = self.o_proj.bias
        down_bias = self.down_proj.bias
        cache = (
            int(self.qkv_proj.weight.data_ptr()),
            self.qkv_proj.weight.t(),
            self.o_proj.weight.t(),
            self.gate_up_proj.weight.t(),
            self.down_proj.weight.t(),
            o_bias.float()
            if (self._fp32_tp_partials and not self._attn_replicated and o_bias is not None)
            else None,
            down_bias.float() if (self._fp32_tp_partials and down_bias is not None) else None,
        )
        self._fast_cache = cache
        return cache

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
        attn_out = text_causal_attention(q, k, v, offsets).flatten(1)
        if self._attn_replicated:
            x = F.linear(attn_out, self.o_proj.weight, self.o_proj.bias)
        else:
            x = _projection_reduce(
                attn_out,
                self.o_proj.weight,
                self.o_proj.bias,
                reduce,
                fp32_partials=self._fp32_tp_partials,
            )
        x, residual = _norm(x, residual, self.post_attn_norm, self.eps)
        gate_up = F.linear(x, self.gate_up_proj.weight, self.gate_up_proj.bias)
        x = _projection_reduce(
            swiglu(gate_up),
            self.down_proj.weight,
            self.down_proj.bias,
            reduce,
            fp32_partials=self._fp32_tp_partials,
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
        self._invalidate_fast_cache()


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
        attn_replicated: bool | None = None,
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
        self._attn_replicated = (
            bool(_te_attn_replicated_enabled() if attn_replicated is None else attn_replicated)
            and mapping.tp_size > 1
        )
        self.layers = nn.ModuleList(
            _TextBlock(text_config, mapping, device, attn_replicated=self._attn_replicated)
            for _ in range(target_layer)
        )
        self._te_graph_off = bool(get_target_policy().default_te_graph_off)
        self._use_cuda_graph = (
            False if self._te_graph_off else (torch.device(device).type == "cuda")
        )
        self._graphs: dict[
            int,
            tuple[
                torch.cuda.CUDAGraph,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {}
        self._graph_pool: Any = None
        self._graph_stream: torch.cuda.Stream | None = None
        self._graph_weight_ptr: int | None = None
        self._cpp_runner: Any = None
        self._cpp_runner_failed: bool = False
        self._cpp_runner_error: str | None = None
        self._cpp_runner_logged: bool = False
        self._active_dispatch_mode: str = "incumbent"
        self._positions_cache: torch.Tensor | None = None
        self._offsets_cache: dict[int, torch.Tensor] = {}
        self._offsets_pinned_pool: torch.Tensor | None = None
        self._offsets_pinned_slot: int = 0
        self._fast_workspaces: dict[str, Any] = {}
        self._fast_norm_fns: tuple[Any, Any] | None = None
        self.eval()

    @property
    def active_dispatch_mode(self) -> str:
        return self._active_dispatch_mode

    def dispatch_diagnostics(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "requested_mode": _te_cpp_runner_mode(),
            "active_mode": self._active_dispatch_mode,
            "strided_qkv": _te_cpp_strided_qkv_enabled(),
            "attn_replicated": bool(self._attn_replicated),
            "cpp_runner_initialized": self._cpp_runner is not None,
            "cpp_runner_failed": self._cpp_runner_failed,
            "cpp_runner_error": self._cpp_runner_error,
        }
        if self._cpp_runner is not None:
            info["cpp_runner_stats"] = self._cpp_runner.stats()
        return info

    def set_cuda_graph_enabled(self, enabled: bool) -> None:
        """Toggle bucketed text-encoder CUDA graphs (disallowed when graph-off target policy is active)."""
        if self._te_graph_off and enabled:
            raise ValueError("CUDA graphs are disabled in this graph-off target")
        self._use_cuda_graph = bool(enabled) and not self._te_graph_off
        if not self._use_cuda_graph:
            self.cleanup()

    def cleanup(self) -> None:
        """Release captured bucketed text-encoder CUDA graphs, private pool, and runner workspaces."""
        self._graphs.clear()
        self._graph_pool = None
        self._graph_stream = None
        self._graph_weight_ptr = None
        if self._cpp_runner is not None:
            self._cpp_runner.reset_workspaces()
        self._positions_cache = None
        self._offsets_cache.clear()
        self._fast_workspaces.clear()

    @classmethod
    def from_pretrained_config(
        cls,
        checkpoint_dir: str | Path,
        mapping: TensorParallelSubgroup,
        device: torch.device,
        *,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        attn_replicated: bool | None = None,
    ) -> MiniMaxH3TensorParallelTextEncoder:
        config = AutoConfig.from_pretrained(checkpoint_dir, subfolder="text_encoder")
        if not hasattr(config, "text_config"):
            raise ValueError("MiniMax-H3 text_encoder config must contain text_config.")
        return cls(
            config.text_config,
            mapping,
            device,
            target_layer=target_layer,
            attn_replicated=attn_replicated,
        )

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
        self._cpp_runner = None
        self._cpp_runner_failed = False
        self._cpp_runner_error = None
        self._cpp_runner_logged = False
        self._fast_norm_fns = None

    def _ensure_fast_norm_fns(self, device: torch.device) -> tuple[Any, Any] | None:
        if self._fast_norm_fns is not None:
            return self._fast_norm_fns
        if not IS_FLASHINFER_AVAILABLE or device.type != "cuda":
            return None
        try:
            from flashinfer.norm import _use_cuda_norm, device_support_pdl
            from flashinfer.norm.kernels.fused_add_rmsnorm import (
                _get_compiled_fused_add_rmsnorm_kernel,
            )
            from flashinfer.norm.kernels.rmsnorm import (
                _get_compiled_rmsnorm_kernel,
                _torch_dtype_to_str,
                get_sm_version,
            )

            if _use_cuda_norm(device):
                return None
            pdl_env = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
            enable_pdl = device_support_pdl(device) if (pdl_env is None or pdl_env) else False
            dtype_str = _torch_dtype_to_str(torch.bfloat16)
            sm_version = get_sm_version(device)
            rmsnorm_fn = _get_compiled_rmsnorm_kernel(
                dtype_str, self.hidden_size, 0.0, enable_pdl, sm_version, contiguous=True
            )
            fused_add_fn = _get_compiled_fused_add_rmsnorm_kernel(
                dtype_str, self.hidden_size, 0.0, enable_pdl, sm_version, contiguous=True
            )
            self._fast_norm_fns = (rmsnorm_fn, fused_add_fn)
            return self._fast_norm_fns
        except Exception:  # noqa: BLE001
            return None

    def _ensure_fast_workspaces(
        self, seq_len: int, device: torch.device, layer0: _TextBlock
    ) -> dict[str, Any]:
        workspaces = self._fast_workspaces
        cap = int(workspaces.get("capacity", 0))
        if seq_len <= cap and workspaces.get("device") == device:
            return workspaces
        new_cap = max(seq_len, 256)
        if getattr(self, "_graphs", None):
            self._graphs.clear()
            self._graph_pool = None
            self._graph_weight_ptr = None
        workspaces.clear()
        workspaces["capacity"] = new_cap
        workspaces["device"] = device
        workspaces["residual"] = torch.empty(
            (new_cap, self.hidden_size), dtype=torch.bfloat16, device=device
        )
        workspaces["hidden"] = torch.empty(
            (new_cap, self.hidden_size), dtype=torch.bfloat16, device=device
        )
        workspaces["qkv"] = torch.empty(
            (new_cap, layer0._qkv_width), dtype=torch.bfloat16, device=device
        )
        workspaces["attn_out"] = torch.empty(
            (new_cap, layer0.n_q, layer0.dim), dtype=torch.bfloat16, device=device
        )
        workspaces["gate_up"] = torch.empty(
            (new_cap, 2 * layer0._local_ffn), dtype=torch.bfloat16, device=device
        )
        workspaces["swiglu"] = torch.empty(
            (new_cap, layer0._local_ffn), dtype=torch.bfloat16, device=device
        )
        if layer0._fp32_tp_partials:
            workspaces["partial_fp32"] = torch.empty(
                (new_cap, self.hidden_size), dtype=torch.float32, device=device
            )
        return workspaces

    def _forward_layers_python_fast(
        self,
        hidden_in: torch.Tensor,
        positions: torch.Tensor,
        offsets: torch.Tensor,
        reduce: TensorParallelSum | None,
        *,
        strided_qkv: bool,
    ) -> torch.Tensor:
        seq_len = int(hidden_in.shape[0])
        if seq_len == 0:
            return torch.empty(
                (0, self.hidden_size), dtype=hidden_in.dtype, device=hidden_in.device
            )
        layer0 = self.layers[0]
        workspaces = self._ensure_fast_workspaces(seq_len, hidden_in.device, layer0)
        residual_view = workspaces["residual"][:seq_len]
        hidden_view = workspaces["hidden"][:seq_len]
        qkv_view = workspaces["qkv"][:seq_len]
        attn_out_view = workspaces["attn_out"][:seq_len]
        attn_out_2d = attn_out_view.view(seq_len, layer0.q_width)
        gate_up_view = workspaces["gate_up"][:seq_len]
        swiglu_view = workspaces["swiglu"][:seq_len]
        partial_fp32_view = (
            workspaces["partial_fp32"][:seq_len] if layer0._fp32_tp_partials else None
        )
        pg = (
            (getattr(reduce, "process_group", None) or getattr(reduce, "_process_group", None))
            if reduce is not None
            else None
        )
        if layer0._fp32_tp_partials and pg is None:
            raise RuntimeError(
                "FP32 TP4 text projections require the configured NCCL subgroup and P2P off"
            )

        norm_fns = (
            self._ensure_fast_norm_fns(hidden_in.device)
            if seq_len * self.hidden_size <= _COMPACT_NORM_MAX_ELEMS
            else None
        )
        use_direct_triton = _TRITON_AVAILABLE and hidden_in.is_cuda

        residual_view.copy_(hidden_in)
        heads_per_tile = 16
        qk_grid = (
            (seq_len, triton.cdiv(layer0.n_q + layer0.n_kv, heads_per_tile))
            if use_direct_triton
            else None
        )
        swiglu_grid = (seq_len, triton.cdiv(layer0._local_ffn, 1024)) if use_direct_triton else None

        q_raw, k_raw, v_raw = qkv_view.split(
            (layer0.q_width, layer0.kv_width, layer0.kv_width), dim=-1
        )
        q_strided = q_raw.view(seq_len, layer0.n_q, layer0.dim)
        k_strided = k_raw.view(seq_len, layer0.n_kv, layer0.dim)
        v_strided = v_raw.view(seq_len, layer0.n_kv, layer0.dim)

        for layer_idx, block in enumerate(self.layers):
            (
                _,
                qkv_w_t,
                o_w_t,
                gate_up_w_t,
                down_w_t,
                o_bias_fp32,
                down_bias_fp32,
            ) = block._get_fast_cache()

            if norm_fns is not None:
                if layer_idx == 0:
                    norm_fns[0](residual_view, block.input_norm, hidden_view, seq_len, block.eps)
                else:
                    norm_fns[1](hidden_view, residual_view, block.input_norm, seq_len, block.eps)
            else:
                if layer_idx == 0:
                    normed, _ = _norm(residual_view, None, block.input_norm, block.eps)
                    hidden_view.copy_(normed)
                else:
                    hidden_view, residual_view = _norm(
                        hidden_view, residual_view, block.input_norm, block.eps
                    )

            if block.qkv_proj.bias is None:
                torch.mm(hidden_view, qkv_w_t, out=qkv_view)
            else:
                torch.addmm(block.qkv_proj.bias, hidden_view, qkv_w_t, out=qkv_view)

            if use_direct_triton:
                text_qk_norm_rope_kernel[qk_grid](
                    qkv_view,
                    block.q_norm,
                    block.k_norm,
                    positions,
                    block.n_q,
                    block.n_kv,
                    block.dim,
                    block.rotary_dim,
                    block.eps,
                    block.theta,
                    block.rope_factor,
                    block.rope_low,
                    block.rope_high,
                    block.rope_attention_factor,
                    HEADS_PER_TILE=heads_per_tile,
                )
            else:
                text_qk_norm_rope(
                    qkv_view,
                    block.q_norm,
                    block.k_norm,
                    positions,
                    num_heads_q=block.n_q,
                    num_heads_kv=block.n_kv,
                    head_dim=block.dim,
                    rotary_dim=block.rotary_dim,
                    eps=block.eps,
                    base=block.theta,
                    factor=block.rope_factor,
                    low=block.rope_low,
                    high=block.rope_high,
                    attention_factor=block.rope_attention_factor,
                )

            if strided_qkv:
                attn_res = text_causal_attention_into(
                    q_strided, k_strided, v_strided, offsets, out=attn_out_view
                )
            else:
                attn_res = text_causal_attention_into(
                    q_strided.contiguous(),
                    k_strided.contiguous(),
                    v_strided.contiguous(),
                    offsets,
                    out=attn_out_view,
                )
            attn_2d = (
                attn_out_2d
                if (attn_res.data_ptr() == attn_out_view.data_ptr() and attn_res.is_contiguous())
                else attn_res.contiguous().view(seq_len, block.q_width)
            )

            if block._attn_replicated:
                if block.o_proj.bias is None:
                    torch.mm(attn_2d, o_w_t, out=hidden_view)
                else:
                    torch.addmm(block.o_proj.bias, attn_2d, o_w_t, out=hidden_view)
            elif block._fp32_tp_partials:
                torch.mm(attn_2d, o_w_t, out_dtype=torch.float32, out=partial_fp32_view)
                if o_bias_fp32 is not None:
                    partial_fp32_view.add_(o_bias_fp32)
                dist.all_reduce(partial_fp32_view, group=pg)
                hidden_view.copy_(partial_fp32_view)
            else:
                if block.o_proj.bias is None:
                    torch.mm(attn_2d, o_w_t, out=hidden_view)
                else:
                    torch.addmm(block.o_proj.bias, attn_2d, o_w_t, out=hidden_view)
                if pg is not None:
                    dist.all_reduce(hidden_view, group=pg)
                elif reduce is not None:
                    hidden_view.copy_(reduce(hidden_view))

            if norm_fns is not None:
                norm_fns[1](hidden_view, residual_view, block.post_attn_norm, seq_len, block.eps)
            else:
                hidden_view, residual_view = _norm(
                    hidden_view, residual_view, block.post_attn_norm, block.eps
                )

            if block.gate_up_proj.bias is None:
                torch.mm(hidden_view, gate_up_w_t, out=gate_up_view)
            else:
                torch.addmm(block.gate_up_proj.bias, hidden_view, gate_up_w_t, out=gate_up_view)

            if use_direct_triton:
                text_swiglu_kernel[swiglu_grid](
                    swiglu_view,
                    gate_up_view,
                    None,
                    2 * block._local_ffn,
                    block._local_ffn,
                    False,
                    1024,
                )
            else:
                swiglu_view.copy_(swiglu(gate_up_view))

            if block._fp32_tp_partials:
                torch.mm(swiglu_view, down_w_t, out_dtype=torch.float32, out=partial_fp32_view)
                if down_bias_fp32 is not None:
                    partial_fp32_view.add_(down_bias_fp32)
                dist.all_reduce(partial_fp32_view, group=pg)
                hidden_view.copy_(partial_fp32_view)
            else:
                if block.down_proj.bias is None:
                    torch.mm(swiglu_view, down_w_t, out=hidden_view)
                else:
                    torch.addmm(block.down_proj.bias, swiglu_view, down_w_t, out=hidden_view)
                if pg is not None:
                    dist.all_reduce(hidden_view, group=pg)
                elif reduce is not None:
                    hidden_view.copy_(reduce(hidden_view))

        return hidden_view + residual_view

    def _try_get_cpp_runner(self, *, strict: bool, strided_qkv: bool) -> Any:
        if self._cpp_runner is not None:
            if self._cpp_runner.matches_encoder(self):
                return self._cpp_runner
            self._cpp_runner = None
        if self._cpp_runner_failed and not strict:
            return None
        try:
            from ._te_cpp_ext import ConsolidatedTextEncoderRunner

            runner = ConsolidatedTextEncoderRunner(self, strided_qkv=strided_qkv)
            self._cpp_runner = runner
            self._cpp_runner_failed = False
            self._cpp_runner_error = None
            return runner
        except Exception as exc:  # noqa: BLE001
            self._cpp_runner_failed = True
            self._cpp_runner_error = f"{type(exc).__name__}: {exc}"
            if strict:
                raise RuntimeError(
                    f"H3_TE_CPP_RUNNER=cpp failed to initialize: {self._cpp_runner_error}"
                ) from exc
            logger.warning(
                "H3 TextEncoder C++ runner unavailable (%s); falling back to python_fast.",
                self._cpp_runner_error,
            )
            return None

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

        mode = _te_cpp_runner_mode()
        strided_qkv = _te_cpp_strided_qkv_enabled()
        seq_len = int(x.shape[0])
        in_cuda_graph_mode = (not self._te_graph_off and self._use_cuda_graph) or (
            x.is_cuda and torch.cuda.is_current_stream_capturing()
        )
        can_consolidate = (
            mode != "incumbent"
            and not in_cuda_graph_mode
            and x.is_cuda
            and len(self.layers) > 0
            and all(type(block) is _TextBlock for block in self.layers)
        )

        if can_consolidate and mode in ("auto", "cpp"):
            within_compact_norm = seq_len * self.hidden_size <= _COMPACT_NORM_MAX_ELEMS
            if within_compact_norm:
                runner = self._try_get_cpp_runner(strict=(mode == "cpp"), strided_qkv=strided_qkv)
                if runner is not None:
                    self._active_dispatch_mode = "cpp"
                    if not self._cpp_runner_logged:
                        self._cpp_runner_logged = True
                        if self.mapping.tp_rank == 0:
                            runner_stats = runner.stats()
                            logger.info(
                                f"H3TextEncoderCppRunner[tp_rank={int(self.mapping.tp_rank)}]: "
                                f"active dispatch_mode=cpp "
                                f"marker={runner_stats.get('dispatch_marker', 'h3_te_cpp_runner_forward')} "
                                f"attn_replicated={bool(runner_stats.get('attn_replicated', False))} "
                                f"layers={int(runner_stats.get('num_layers', len(self.layers)))} "
                                f"strided_qkv={bool(strided_qkv)} "
                                f"fp32_partials={bool(runner_stats.get('fp32_partials', False))}"
                            )
                    return runner.forward(x, positions, offsets, strided_qkv=strided_qkv)
            elif mode == "cpp":
                raise RuntimeError(
                    f"seq_len * hidden_size ({seq_len * self.hidden_size}) exceeds compact norm limit"
                )

        if can_consolidate and mode in ("auto", "python_fast"):
            self._active_dispatch_mode = "python_fast"
            return self._forward_layers_python_fast(
                x, positions, offsets, reduce, strided_qkv=strided_qkv
            )

        self._active_dispatch_mode = "incumbent"
        residual = None
        for block in self.layers:
            x, residual = block(x, residual, positions, offsets, reduce)
        if residual is not None:
            x = x + residual
        return x

    @torch.inference_mode()
    def warmup_cuda_graphs(
        self,
        buckets: tuple[int, ...] = _TEXT_ENCODER_GRAPH_BUCKETS,
    ) -> list[int]:
        """Prewarm C++ runner cuBLASLt GEMM heuristics with zero CUDA graph capture."""
        device = self.embedding.device
        mode = _te_cpp_runner_mode()
        if (
            device.type == "cuda"
            and mode != "incumbent"
            and (self._te_graph_off or not self._use_cuda_graph)
        ):
            torch.cuda.set_device(device)
            runner = self._try_get_cpp_runner(
                strict=(mode == "cpp"),
                strided_qkv=_te_cpp_strided_qkv_enabled(),
            )
            if runner is not None and hasattr(runner, "warmup_gemm_buckets"):
                warmed = runner.warmup_gemm_buckets(buckets)
                if warmed:
                    logger.info(
                        "MiniMax-H3 pre-warmed text encoder C++ runner cuBLASLt GEMM buckets: %s",
                        warmed,
                    )
        if not self._te_graph_off and self._use_cuda_graph and device.type == "cuda":
            captured: list[int] = []
            try:
                for bucket in buckets:
                    dummy_ids = torch.zeros(int(bucket), dtype=torch.long, device=device)
                    self._encode_cuda_graph(dummy_ids, int(bucket), int(bucket), device)
                    captured.append(int(bucket))
                return captured
            except Exception as exc:
                logger.warning(
                    "MiniMax-H3 text encoder CUDA graph warmup failed (tp_size=%d); "
                    "falling back to eager execution: %s",
                    self.mapping.tp_size,
                    exc,
                )
                self.set_cuda_graph_enabled(False)
                return []
        return []

    def _encode_cuda_graph(
        self,
        input_ids: torch.Tensor,
        seq_len: int,
        bucket: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self._te_graph_off:
            raise RuntimeError("CUDA graph replay is disabled in this graph-off target")
        weight_ptr = self.embedding.data_ptr()
        if self._graph_weight_ptr is not None and self._graph_weight_ptr != weight_ptr:
            self.cleanup()

        entry = self._graphs.get(bucket)
        if entry is None:
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
            if self._graph_stream is None or self._graph_stream.device != device:
                self._graph_stream = torch.cuda.Stream(device=device)
            static_ids = torch.zeros(bucket, dtype=torch.long, device=device)
            static_ids[:seq_len].copy_(input_ids)
            offsets = torch.tensor([0, bucket], device=device, dtype=torch.int32)
            positions = torch.arange(bucket, device=device, dtype=torch.int32)

            capture_stream = self._graph_stream
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    _ = self._forward_layers(static_ids, positions, offsets)
            torch.cuda.current_stream(device).wait_stream(capture_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._graph_pool, stream=capture_stream):
                static_out = self._forward_layers(static_ids, positions, offsets)

            entry = (graph, static_ids, static_out, positions, offsets)
            self._graphs[bucket] = entry
            self._graph_weight_ptr = weight_ptr

        graph, static_ids, static_out, _positions, _offsets = entry
        static_ids[:seq_len].copy_(input_ids)
        if seq_len < bucket:
            static_ids[seq_len:].zero_()
        graph.replay()
        return static_out[:seq_len].clone().unsqueeze(0)

    def _get_positions_and_offsets(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._positions_cache is None
            or self._positions_cache.device != device
            or int(self._positions_cache.shape[0]) < seq_len
        ):
            new_cap = max(seq_len, 512)
            self._positions_cache = torch.arange(new_cap, device=device, dtype=torch.int32)
        positions = self._positions_cache[:seq_len]

        offsets = self._offsets_cache.get(seq_len)
        if offsets is None or offsets.device != device:
            if len(self._offsets_cache) >= _OFFSETS_CACHE_MAX_ENTRIES:
                self._offsets_cache.clear()
            if device.type == "cuda" and torch.cuda.is_available():
                if self._offsets_pinned_pool is None:
                    try:
                        self._offsets_pinned_pool = torch.zeros(
                            (_OFFSETS_CACHE_MAX_ENTRIES, 2),
                            dtype=torch.int32,
                            pin_memory=prefer_pinned(),
                        )
                    except Exception:
                        self._offsets_pinned_pool = torch.zeros(
                            (_OFFSETS_CACHE_MAX_ENTRIES, 2), dtype=torch.int32
                        )
                slot_idx = self._offsets_pinned_slot % _OFFSETS_CACHE_MAX_ENTRIES
                self._offsets_pinned_slot += 1
                pinned_row = self._offsets_pinned_pool[slot_idx]
                pinned_row[0] = 0
                pinned_row[1] = seq_len
                offsets = torch.empty(2, device=device, dtype=torch.int32)
                offsets.copy_(pinned_row, non_blocking=True)
            else:
                offsets = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
            self._offsets_cache[seq_len] = offsets
        return positions, offsets

    @torch.inference_mode()
    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        device = self.embedding.device
        input_ids = input_ids.reshape(-1).to(device=device, dtype=torch.long)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        seq_len = int(input_ids.numel())
        bucket = _select_graph_bucket(seq_len) if seq_len > 0 else None
        if (
            not self._te_graph_off
            and device.type == "cuda"
            and self._use_cuda_graph
            and bucket is not None
            and not torch.is_grad_enabled()
        ):
            try:
                return self._encode_cuda_graph(input_ids, seq_len, bucket, device)
            except Exception as exc:
                logger.warning(
                    "MiniMax-H3 text encoder CUDA graph failed (tp_size=%d, bucket=%d); "
                    "falling back to eager execution: %s",
                    self.mapping.tp_size,
                    bucket,
                    exc,
                )
                self.set_cuda_graph_enabled(False)
        if _te_cpp_runner_mode() == "incumbent":
            offsets = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
            positions = torch.arange(seq_len, device=device, dtype=torch.int32)
        else:
            positions, offsets = self._get_positions_and_offsets(seq_len, device)
        return self._forward_layers(input_ids, positions, offsets).unsqueeze(0)
