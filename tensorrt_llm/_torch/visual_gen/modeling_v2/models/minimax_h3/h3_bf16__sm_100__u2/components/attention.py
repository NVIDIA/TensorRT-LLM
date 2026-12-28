# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import os
from enum import Enum
from typing import Optional

import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig

try:
    from tensorrt_llm.logger import logger
except Exception:
    logger = logging.getLogger(__name__)

from ...components.linear import Linear, shard_bounds
from ...components.norm import PerHeadRMSNorm
from ...ops.rope import apply_minimax_h3_qk_norm_rope_bf16, apply_minimax_h3_rotary_emb
from ...ops.vsa import H3VSAMetadata, h3_vsa_attention
from ..ops.qkv_qk_rope import h3_qkv_qk_norm_rope, h3_qkv_qk_norm_rope_u2_ce
from .dense_attention import create_h3_attention
from .ulysses_attention import wrap_parallel_attention


class QKVMode(str, Enum):
    FUSE_QKV = "fuse_qkv"
    SEPARATE_QKV = "separate"


def _head_bounds(num_kv_heads: int, tp_size: int, rank: int, ulysses_size: int) -> tuple[int, int]:
    """Partition KV heads across TP ranks in complete Ulysses groups."""
    assert num_kv_heads % ulysses_size == 0
    groups = num_kv_heads // ulysses_size
    assert groups >= tp_size
    start, end = shard_bounds(groups, tp_size, rank)
    return start * ulysses_size, end * ulysses_size


def _dense_attention_model_config(model_config: DiffusionModelConfig) -> DiffusionModelConfig:
    """Return a shallow config copy with VSA disabled for non-video attention."""
    sparse_config = getattr(model_config.attention, "sparse_attention_config", None)
    if sparse_config is None or getattr(sparse_config, "algorithm", None) != "vsa":
        return model_config

    dense_config = model_config.model_copy(deep=False)
    dense_config.attention = model_config.attention.model_copy(deep=True)
    dense_config.attention.sparse_attention_config = None
    return dense_config


class MiniMaxH3RotaryPosEmbed(nn.Module):
    """Three-axis RoPE over packed ``(time, height, width)`` coordinates."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                "position_ids must have shape [sequence_length, 3], got "
                f"{list(position_ids.shape)}."
            )
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


# Weight-driven routing on ||norm_q.weight||_2 * ||norm_k.weight||_2 and
# ||norm_q.weight||_inf * ||norm_k.weight||_inf:
#   - Standard layers (norm_prod <= 2000.0 and norm_inf_prod <= 32.0; MiniMax-H3 L0..L44, L46..L47):
#     route to "incumbent" (unmodified fixed-anchor dit_attn_cute).
#   - Extreme-norm tail layers (norm_prod > 2000.0 or norm_inf_prod > 32.0, or non-finite norms;
#     MiniMax-H3 L45 inf=143.8, L48 inf=97.4, L49 prod=3408.4/inf=1248.8):
#     route to "hybrid" (single-launch dit_attn_hybrid_poly_sfu_cute with per-head GPU
#     certification from precomputed_qk_max and clamped-FMA+SFU online softmax on uncertified heads).
# Env toggles (both TRTLLM_H3_* and H3_* prefixes supported; TRTLLM_H3_* takes precedence):
#   - TRTLLM_H3_TAIL_ATTN_MODE / H3_TAIL_ATTN_MODE=incumbent|hybrid|online_sfu|fa4
#   - TRTLLM_H3_TAIL_DEFAULT_MODE / H3_TAIL_DEFAULT_MODE=hybrid|online_sfu|fa4 (default: hybrid)
#   - TRTLLM_H3_L{i}_ATTN_MODE / H3_L{i}_ATTN_MODE=auto|incumbent|hybrid|online_sfu|fa4
#   - TRTLLM_H3_SKIP_FIXED_ANCHOR_NORM_PRODUCT (default: 2000.0)
#   - TRTLLM_H3_SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT (default: 32.0)
#   - TRTLLM_H3_TAIL_ATTN_LOG=1 : log resolved layer policies once.
_SKIP_FIXED_ANCHOR_NORM_PRODUCT_DEFAULT = 2000.0
_SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT_DEFAULT = 32.0
_INCUMBENT_FA4_NORM_PRODUCT = 2000.0
_TAIL_ATTN_DEFAULT_MODE = "hybrid"
_EXTREME_TAIL_ATTN_DEFAULT_MODE = "hybrid"
_TAIL_ATTN_DEFAULT_FMA_CHUNKS = 1
_EXTREME_TAIL_ATTN_DEFAULT_FMA_CHUNKS = 0
_VALID_TAIL_ATTN_MODES = frozenset({"incumbent", "online_sfu", "hybrid", "fa4"})
_VALID_TAIL_DEFAULT_MODES = frozenset({"hybrid", "online_sfu", "fa4"})

_TAIL_ATTN_LAYER_POLICIES: dict[int, dict[str, object]] = {}
_TAIL_ATTN_ROUTE_COUNTS: dict[tuple[int, str, bool], int] = {}
_TAIL_ATTN_LOGGED_POLICIES: set[tuple[int, str]] = set()


def _get_h3_env(suffix: str, default: str = "") -> str:
    for prefix in ("TRTLLM_H3_", "H3_"):
        value = os.environ.get(f"{prefix}{suffix}")
        if value is not None and value.strip() != "":
            return value
    return default


def _normalize_tail_attn_mode(raw: str) -> str:
    norm = raw.strip().lower()
    if norm == "hybrid_poly_sfu":
        return "hybrid"
    return norm


def _record_tail_attn_route(layer_idx: int, mode: str, used_precomputed_qk_max: bool) -> None:
    key = (int(layer_idx), mode, bool(used_precomputed_qk_max))
    _TAIL_ATTN_ROUTE_COUNTS[key] = _TAIL_ATTN_ROUTE_COUNTS.get(key, 0) + 1


def get_tail_attn_route_telemetry() -> dict[str, object]:
    """Return resolved per-layer policies and observed dispatch counts for E2E verification."""
    dispatch_rows = [
        {
            "layer_idx": layer_idx,
            "mode": mode,
            "used_precomputed_qk_max": used_qk_max,
            "calls": count,
        }
        for (layer_idx, mode, used_qk_max), count in sorted(_TAIL_ATTN_ROUTE_COUNTS.items())
    ]
    return {
        "layer_policies": {
            layer_idx: dict(policy)
            for layer_idx, policy in sorted(_TAIL_ATTN_LAYER_POLICIES.items())
        },
        "dispatch_counts": dispatch_rows,
        "fa_disable_2cta": os.environ.get("FA_DISABLE_2CTA"),
    }


def reset_tail_attn_route_telemetry() -> None:
    """Clear accumulated tail-attention route counters (leaves resolved layer policies intact)."""
    _TAIL_ATTN_ROUTE_COUNTS.clear()


def _resolve_tail_attn_mode(
    layer_idx: int, norm_product: float, norm_inf_product: float = 0.0
) -> str:
    """Resolve per-layer attention route purely from Q/K norm-weight products (with env overrides)."""
    global_override = _normalize_tail_attn_mode(_get_h3_env("TAIL_ATTN_MODE", ""))
    if global_override == "incumbent":
        if not math.isfinite(norm_product) or norm_product > _INCUMBENT_FA4_NORM_PRODUCT:
            return "fa4"
        return "incumbent"
    if global_override in _VALID_TAIL_ATTN_MODES:
        return global_override

    layer_env = _normalize_tail_attn_mode(_get_h3_env(f"L{int(layer_idx)}_ATTN_MODE", ""))
    if layer_env in _VALID_TAIL_ATTN_MODES:
        return layer_env

    threshold = float(
        _get_h3_env(
            "SKIP_FIXED_ANCHOR_NORM_PRODUCT",
            str(_SKIP_FIXED_ANCHOR_NORM_PRODUCT_DEFAULT),
        )
    )
    inf_threshold = float(
        _get_h3_env(
            "SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT",
            str(_SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT_DEFAULT),
        )
    )
    tail_default = _normalize_tail_attn_mode(
        _get_h3_env("TAIL_DEFAULT_MODE", _TAIL_ATTN_DEFAULT_MODE)
    )
    if tail_default not in _VALID_TAIL_DEFAULT_MODES:
        tail_default = _TAIL_ATTN_DEFAULT_MODE

    extreme_default = _normalize_tail_attn_mode(
        _get_h3_env("EXTREME_TAIL_DEFAULT_MODE", _EXTREME_TAIL_ATTN_DEFAULT_MODE)
    )
    if extreme_default not in _VALID_TAIL_DEFAULT_MODES:
        extreme_default = _EXTREME_TAIL_ATTN_DEFAULT_MODE

    # Extreme L2 norm product (> 2000, e.g. L49) -> hybrid_fma0 (-29.72 ms vs fa4_1cta across
    # both orientations on GB200 SwPowerCap). Moderate L2 / high L_inf tail layers (L45/L48) ->
    # hybrid_fma1 (-4.25 ms vs hybrid_fma0 across both orientations).
    if not math.isfinite(norm_product) or norm_product > threshold:
        return extreme_default
    if not math.isfinite(norm_inf_product) or norm_inf_product > inf_threshold:
        return tail_default
    return "incumbent"


def _parse_optional_fma_chunks(raw: str) -> int | None:
    norm = raw.strip().lower()
    if not norm or norm == "auto":
        return None
    val = int(norm)
    if not (0 <= val <= 8):
        raise ValueError(f"Tail attention FMA chunk count must be in 0..8, got {val}.")
    return val


def _resolve_tail_attn_fma_chunks(
    layer_idx: int,
    mode: str,
    norm_product: float,
    norm_inf_product: float = 0.0,
) -> int | None:
    if mode != "hybrid":
        return None
    global_fma = _parse_optional_fma_chunks(_get_h3_env("TAIL_ATTN_FMA_CHUNKS", ""))
    if global_fma is not None:
        return global_fma
    layer_fma = _parse_optional_fma_chunks(_get_h3_env(f"L{int(layer_idx)}_ATTN_FMA_CHUNKS", ""))
    if layer_fma is not None:
        return layer_fma
    threshold = float(
        _get_h3_env(
            "SKIP_FIXED_ANCHOR_NORM_PRODUCT",
            str(_SKIP_FIXED_ANCHOR_NORM_PRODUCT_DEFAULT),
        )
    )
    inf_threshold = float(
        _get_h3_env(
            "SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT",
            str(_SKIP_FIXED_ANCHOR_NORM_INF_PRODUCT_DEFAULT),
        )
    )
    extreme_fma = _parse_optional_fma_chunks(
        _get_h3_env("EXTREME_TAIL_DEFAULT_FMA_CHUNKS", str(_EXTREME_TAIL_ATTN_DEFAULT_FMA_CHUNKS))
    )
    tail_fma = _parse_optional_fma_chunks(
        _get_h3_env("TAIL_DEFAULT_FMA_CHUNKS", str(_TAIL_ATTN_DEFAULT_FMA_CHUNKS))
    )
    if not math.isfinite(norm_product) or norm_product > threshold:
        return _EXTREME_TAIL_ATTN_DEFAULT_FMA_CHUNKS if extreme_fma is None else extreme_fma
    if not math.isfinite(norm_inf_product) or norm_inf_product > inf_threshold:
        return _TAIL_ATTN_DEFAULT_FMA_CHUNKS if tail_fma is None else tail_fma
    return None


class MiniMaxH3Attention(nn.Module):
    """Full non-causal attention over H3's packed text, video and audio rows."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm_eps: float,
        model_config: DiffusionModelConfig,
        layer_idx: int,
        module_name: str,
        use_sm100_dit_attn: bool = False,
        enable_u2_ce_fastpaths: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.head_dim = attention_head_dim
        self.qk_norm = True
        self.fuse_qk_norm_rope = True
        mapping = model_config.mapping
        vgm = model_config.visual_gen_mapping
        u = vgm.ulysses_size if vgm is not None else 1
        tp = mapping.tp_size if mapping else 1
        start, end = _head_bounds(num_attention_heads, tp, mapping.tp_rank if mapping else 0, u)
        self.local_num_attention_heads = self.local_num_key_value_heads = end - start
        self.local_q_dim = self.local_kv_dim = (end - start) * attention_head_dim
        self.use_async_ulysses = bool(u > 1 and model_config.parallel.async_ulysses)
        self.qkv_mode = QKVMode.SEPARATE_QKV if self.use_async_ulysses else QKVMode.FUSE_QKV
        dim = num_attention_heads * attention_head_dim
        shard = (start * attention_head_dim, end * attention_head_dim)
        column = "column" if tp > 1 else None
        linear_args = dict(
            bias=False,
            dtype=model_config.torch_dtype,
            mapping=mapping,
            quant_config=model_config.quant_config,
            force_dynamic_quantization=model_config.force_dynamic_quantization,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
        )
        if self.use_async_ulysses:
            for name in ("to_q", "to_k", "to_v"):
                setattr(
                    self,
                    name,
                    Linear(
                        hidden_size,
                        dim,
                        **linear_args,
                        tensor_parallel_mode=column,
                        reduce_output=False,
                        override_tp_sharding=shard,
                    ),
                )
        else:
            self.qkv_proj = Linear(
                hidden_size,
                3 * dim,
                **linear_args,
                tensor_parallel_mode=column,
                reduce_output=False,
                override_tp_sharding={name: shard for name in ("q", "k", "v")},
                fused_weight_shard_indices_mapping={
                    name: (i * self.local_q_dim, self.local_q_dim)
                    for i, name in enumerate(("q", "k", "v"))
                },
            )
        self.norm_q = PerHeadRMSNorm(
            hidden_size=attention_head_dim,
            eps=qk_norm_eps,
            dtype=model_config.torch_dtype,
            has_weights=True,
        )
        self.norm_k = PerHeadRMSNorm(
            hidden_size=attention_head_dim,
            eps=qk_norm_eps,
            dtype=model_config.torch_dtype,
            has_weights=True,
        )
        self.fuse_qkv_qk_epilogue = (
            not self.use_async_ulysses
            and h3_qkv_qk_norm_rope.supports_module(
                qkv_proj=self.qkv_proj,
                norm_q=self.norm_q,
                norm_k=self.norm_k,
                local_num_heads=self.local_num_attention_heads,
                local_num_kv_heads=self.local_num_key_value_heads,
                head_dim=self.head_dim,
            )
        )
        self.to_out = nn.ModuleList(
            [
                Linear(
                    dim,
                    hidden_size,
                    **linear_args,
                    tensor_parallel_mode="row" if tp > 1 else None,
                    reduce_output=tp > 1,
                    allreduce_strategy=model_config.allreduce_strategy,
                    override_tp_sharding=shard,
                )
            ]
        )
        self.use_sm100_dit_attn = bool(use_sm100_dit_attn)
        self.enable_u2_ce_fastpaths = bool(enable_u2_ce_fastpaths and not self.use_async_ulysses)
        dense = _dense_attention_model_config(model_config)
        inner = create_h3_attention(
            dense,
            num_heads=self.local_num_attention_heads // u,
            head_dim=attention_head_dim,
            layer_idx=layer_idx,
            module_name=module_name,
            use_sm100_dit_attn=self.use_sm100_dit_attn,
        )
        self.attn = wrap_parallel_attention(
            inner,
            visual_gen_mapping=vgm,
            async_ulysses=self.use_async_ulysses,
            config=model_config,
            enable_u2_ce_fastpaths=self.enable_u2_ce_fastpaths,
        )
        self._use_u2_fused_qkv_ce = (
            self.enable_u2_ce_fastpaths
            and not self.use_async_ulysses
            and self.fuse_qkv_qk_epilogue
            and hasattr(self.attn, "can_accept_preexchanged_qkv_u2")
            and self.attn.can_accept_preexchanged_qkv_u2()
        )
        self._use_u2_qkv_overlap = (
            self._use_u2_fused_qkv_ce
            and hasattr(self.attn, "can_overlap_qkv_u2")
            and self.attn.can_overlap_qkv_u2()
        )
        to_out_proj = self.to_out[0]
        self._use_u2_out_overlap = (
            self._use_u2_fused_qkv_ce
            and hasattr(self.attn, "can_overlap_out_linear_u2")
            and self.attn.can_overlap_out_linear_u2()
            and not to_out_proj.has_any_quant
            and to_out_proj.tp_size == 1
            and to_out_proj.all_reduce is None
        )
        self._use_u2_fused_norm_cert = (
            self._use_u2_qkv_overlap
            and bool(
                getattr(inner, "_use_dit_attn_cute", False)
                or getattr(inner, "_use_dit_attn_online_sfu", False)
            )
            and h3_qkv_qk_norm_rope_u2_ce.available_with_norm()
        )
        self._u2_h0: int = self.local_num_attention_heads // u
        self._u2_local_heads: int = self.local_num_attention_heads // u
        self._skip_fixed_anchor_attn: Optional[bool] = None
        self._tail_attn_mode: Optional[str] = None
        self._tail_attn_fma_chunks: Optional[int] = None
        self._qk_norm_versions: Optional[tuple[int, int]] = None
        self._qk_norm_stats: Optional[tuple[float, float]] = None
        self._last_route_used: Optional[tuple[str, bool]] = None

        def _refresh_qk_norm_post_load(mod: "MiniMaxH3Attention", _incompatible) -> None:
            if mod.use_sm100_dit_attn:
                mod.refresh_qk_norm_policy()

        self.register_load_state_dict_post_hook(_refresh_qk_norm_post_load)

    def configure_u2_asymmetry(self, *, h0: int, local_heads: int) -> None:
        """Configure 2-rank Ulysses head split ``(h0, total_heads - h0)`` on this layer."""
        self._u2_h0 = int(h0)
        self._u2_local_heads = int(local_heads)
        if hasattr(self.attn, "set_u2_heads"):
            self.attn.set_u2_heads(
                h0=h0,
                local_heads=local_heads,
                total_heads=self.local_num_attention_heads,
            )

    @property
    def skip_fixed_anchor_attn(self) -> bool:
        """Whether this layer routes away from incumbent fixed-anchor ``dit_attn_cute``."""
        return bool(self._skip_fixed_anchor_attn)

    @property
    def tail_attn_mode(self) -> str:
        """Resolved attention routing mode: ``incumbent|online_sfu|hybrid|fa4``."""
        return self._tail_attn_mode or "incumbent"

    def refresh_qk_norm_policy(self) -> bool:
        """Cache per-layer tail-attention mode from loaded ``norm_q``/``norm_k`` weights & env."""
        wq = getattr(self.norm_q, "weight", None)
        wk = getattr(self.norm_k, "weight", None)
        if (
            wq is None
            or wk is None
            or wq.is_meta
            or wk.is_meta
            or wq.numel() == 0
            or wk.numel() == 0
        ):
            mode = _resolve_tail_attn_mode(self.layer_idx, 0.0, 0.0)
            self._tail_attn_mode = mode
            self._tail_attn_fma_chunks = _resolve_tail_attn_fma_chunks(
                self.layer_idx, mode, 0.0, 0.0
            )
            self._skip_fixed_anchor_attn = mode != "incumbent"
            self._qk_norm_versions = None
            self._qk_norm_stats = None
            return self._skip_fixed_anchor_attn
        with torch.no_grad():
            wq_f = wq.detach().float()
            wk_f = wk.detach().float()
            prod = float(wq_f.norm().item()) * float(wk_f.norm().item())
            inf_prod = float(wq_f.abs().max().item()) * float(wk_f.abs().max().item())
        mode = _resolve_tail_attn_mode(self.layer_idx, prod, inf_prod)
        fma_chunks = _resolve_tail_attn_fma_chunks(self.layer_idx, mode, prod, inf_prod)
        self._tail_attn_mode = mode
        self._tail_attn_fma_chunks = fma_chunks
        self._skip_fixed_anchor_attn = mode != "incumbent"
        self._qk_norm_versions = (wq._version, wk._version)
        self._qk_norm_stats = (prod, inf_prod)
        _TAIL_ATTN_LAYER_POLICIES[self.layer_idx] = {
            "mode": mode,
            "fma_chunks": fma_chunks,
            "norm_product": prod,
            "norm_inf_product": inf_prod,
        }
        if _get_h3_env("TAIL_ATTN_LOG", "").strip().lower() in ("1", "true", "yes", "on"):
            log_key = (self.layer_idx, mode)
            if log_key not in _TAIL_ATTN_LOGGED_POLICIES:
                _TAIL_ATTN_LOGGED_POLICIES.add(log_key)
                logger.info(
                    "MiniMax-H3 attention route L%d -> %s (norm_prod=%.2f, norm_inf_prod=%.3f)",
                    self.layer_idx,
                    mode,
                    prod,
                    inf_prod,
                )
        return self._skip_fixed_anchor_attn

    def get_qkv(self, x):
        if self.use_async_ulysses:
            return self.to_q(x), self.to_k(x), self.to_v(x)
        return self.qkv_proj(x).split(self.local_q_dim, dim=-1)

    def _attn_impl(self, q, k, v, **kwargs):
        batch, seq = q.shape[:2]
        shape = (batch, seq, self.local_num_attention_heads, self.head_dim)
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        heads_first = self.attn.heads_first
        if heads_first:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = self.attn.forward(
            q=q, k=k, v=v, batch_size=batch, seq_len=seq, seq_len_kv=seq, **kwargs
        )
        if heads_first:
            out = out.transpose(1, 2)
        return out.flatten(2)

    def _use_fused_qk_norm_rope(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> bool:
        if not self.fuse_qk_norm_rope or not self.qk_norm or self.qkv_mode != QKVMode.FUSE_QKV:
            return False
        if self.local_num_attention_heads != self.local_num_key_value_heads or self.head_dim != 128:
            return False
        for norm in (self.norm_q, self.norm_k):
            if norm.allreduce is not None or norm.use_gemma or norm.weight.dtype != torch.bfloat16:
                return False
        cos, sin = rotary_emb
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 3
            or cos.shape != (hidden_states.shape[1], cos.shape[-1])
            or sin.shape != cos.shape
            or cos.shape[-1] % 32
            or cos.shape[-1] > self.head_dim
        ):
            return False
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (hidden_states, cos, sin, self.norm_q.weight, self.norm_k.weight)
        ):
            return False
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags: Optional[torch.Tensor] = None,
        u2_m0: Optional[int] = None,
        u2_m1: Optional[int] = None,
    ) -> torch.Tensor:
        if self.use_async_ulysses:
            return self.forward_async(
                hidden_states,
                rotary_emb,
                key_padding_mask=key_padding_mask,
                timestep=timestep,
                valid_seq_len=valid_seq_len,
                token_tags=token_tags,
            )
        is_capturing = (
            not torch.compiler.is_compiling()
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        if self.use_sm100_dit_attn and not torch.compiler.is_compiling():
            wq = getattr(self.norm_q, "weight", None)
            wk = getattr(self.norm_k, "weight", None)
            vers = (wq._version, wk._version) if (wq is not None and wk is not None) else None
            if (
                self._skip_fixed_anchor_attn is None
                or self._tail_attn_mode is None
                or self._qk_norm_versions != vers
            ):
                self.refresh_qk_norm_policy()
        tail_attn_mode = self._tail_attn_mode or "incumbent"
        skip_fixed_anchor = bool(self._skip_fixed_anchor_attn)
        need_norm_cert = tail_attn_mode in ("incumbent", "hybrid")
        if (
            self._use_u2_fused_qkv_ce
            and not is_capturing
            and h3_qkv_qk_norm_rope_u2_ce.can_use(
                enabled=self.fuse_qkv_qk_epilogue and self.fuse_qk_norm_rope,
                weight=self.qkv_proj.weight,
                norm_q_weight=self.norm_q.weight,
                norm_k_weight=self.norm_k.weight,
                hidden_states=hidden_states,
                rotary_emb=rotary_emb,
            )
        ):
            assert rotary_emb is not None
            cos, sin = rotary_emb
            sequence_length = hidden_states.shape[1]
            m0_arg = -1 if u2_m0 is None else u2_m0
            m1_arg = -1 if u2_m1 is None else u2_m1
            h0_arg = self._u2_h0
            local_heads_arg = self._u2_local_heads
            precomputed_qk_max = None
            if (
                self._use_u2_fused_norm_cert
                and need_norm_cert
                and (valid_seq_len is not None or key_padding_mask is None)
            ):
                q_full, k_full, v_full, precomputed_qk_max = (
                    h3_qkv_qk_norm_rope_u2_ce.forward_with_norm(
                        hidden_states.reshape(sequence_length, hidden_states.shape[-1]),
                        self.qkv_proj.weight,
                        self.norm_q.weight,
                        self.norm_k.weight,
                        cos,
                        sin,
                        self.attn.group_name,
                        overlap_qkv=self._use_u2_qkv_overlap,
                        valid_seq_len=valid_seq_len,
                        m0=m0_arg,
                        m1=m1_arg,
                        h0=h0_arg,
                        local_heads=local_heads_arg,
                    )
                )
            else:
                q_full, k_full, v_full = h3_qkv_qk_norm_rope_u2_ce(
                    hidden_states.reshape(sequence_length, hidden_states.shape[-1]),
                    self.qkv_proj.weight,
                    self.norm_q.weight,
                    self.norm_k.weight,
                    cos,
                    sin,
                    self.attn.group_name,
                    overlap_qkv=self._use_u2_qkv_overlap,
                    m0=m0_arg,
                    m1=m1_arg,
                    h0=h0_arg,
                    local_heads=local_heads_arg,
                )
            if self._use_u2_out_overlap:
                pass_qk_max = (
                    precomputed_qk_max
                    if precomputed_qk_max is not None
                    and (
                        tail_attn_mode == "hybrid"
                        or (
                            tail_attn_mode == "incumbent"
                            and not skip_fixed_anchor
                            and self._u2_h0 == 28
                            and self._u2_local_heads == 28
                        )
                    )
                    else None
                )
                if self.use_sm100_dit_attn and not torch.compiler.is_compiling():
                    used_qk_max = pass_qk_max is not None
                    self._last_route_used = (tail_attn_mode, used_qk_max)
                    _record_tail_attn_route(self.layer_idx, tail_attn_mode, used_qk_max)
                out_raw = self.attn.forward_preexchanged_raw(
                    q_full,
                    k_full,
                    v_full,
                    key_padding_mask=key_padding_mask,
                    discard_padded_queries=True,
                    valid_seq_len=valid_seq_len,
                    timestep=timestep,
                    token_tags=token_tags,
                    skip_fixed_anchor=skip_fixed_anchor,
                    tail_attn_mode=tail_attn_mode,
                    tail_attn_fma_chunks=self._tail_attn_fma_chunks,
                    precomputed_qk_max=pass_qk_max,
                )
                to_out_proj = self.to_out[0]
                if (
                    not is_capturing
                    and min(m0_arg, m1_arg) >= 4096
                    and getattr(
                        getattr(to_out_proj, "strategy", None),
                        "use_quack_bf16_gemm",
                        getattr(to_out_proj, "use_quack_bf16_gemm", False),
                    )
                    and out_raw.dtype == torch.bfloat16
                    and out_raw.shape[0] == 1
                    and to_out_proj.bias is None
                    and to_out_proj.weight.shape == (5376, 7168)
                    and h0_arg in (27, 28, 29)
                ):
                    from ..ops.ulysses_qkv import u2_out_fullk_two_source

                    return u2_out_fullk_two_source(
                        out_raw,
                        to_out_proj.weight,
                        self.attn.group_name,
                        m0_arg,
                        m1_arg,
                        h0_arg,
                        sequence_length,
                        row_slabs=2,
                    )
                out_4d = self.attn.exchange_output(
                    out_raw,
                    m0=m0_arg,
                    m1=m1_arg,
                    h0=h0_arg,
                    local_m=sequence_length,
                    total_heads=self.local_num_attention_heads,
                )
                return to_out_proj(out_4d.flatten(2))
            if self.use_sm100_dit_attn and not torch.compiler.is_compiling():
                used_qk_max = precomputed_qk_max is not None
                self._last_route_used = (tail_attn_mode, used_qk_max)
                _record_tail_attn_route(self.layer_idx, tail_attn_mode, used_qk_max)
            out_4d = self.attn.forward_preexchanged(
                q_full,
                k_full,
                v_full,
                m0=m0_arg,
                m1=m1_arg,
                h0=h0_arg,
                local_m=sequence_length,
                total_heads=self.local_num_attention_heads,
                key_padding_mask=key_padding_mask,
                discard_padded_queries=True,
                valid_seq_len=valid_seq_len,
                timestep=timestep,
                token_tags=token_tags,
                skip_fixed_anchor=skip_fixed_anchor,
                tail_attn_mode=tail_attn_mode,
                tail_attn_fma_chunks=self._tail_attn_fma_chunks,
                precomputed_qk_max=precomputed_qk_max,
            )
            return self.to_out[0](out_4d.flatten(2))
        if self.use_sm100_dit_attn and not torch.compiler.is_compiling():
            self._last_route_used = (tail_attn_mode, False)
            _record_tail_attn_route(self.layer_idx, tail_attn_mode, False)
        query, key, value = self._project_qkv(hidden_states, rotary_emb)
        attn_kwargs: dict[str, object] = dict(
            key_padding_mask=key_padding_mask,
            discard_padded_queries=True,
            valid_seq_len=valid_seq_len,
            timestep=timestep,
            token_tags=token_tags,
        )
        if self.use_sm100_dit_attn:
            attn_kwargs["skip_fixed_anchor"] = skip_fixed_anchor
            attn_kwargs["tail_attn_mode"] = tail_attn_mode
            attn_kwargs["tail_attn_fma_chunks"] = self._tail_attn_fma_chunks
        if u2_m0 is not None and u2_m1 is not None:
            attn_kwargs["u2_m0"] = u2_m0
            attn_kwargs["u2_m1"] = u2_m1
        hidden_states = self._attn_impl(query, key, value, **attn_kwargs)
        return self.to_out[0](hidden_states)

    def _project_qkv(self, hidden_states, rotary_emb):
        batch_size, sequence_length = hidden_states.shape[:2]
        if h3_qkv_qk_norm_rope.can_use(
            enabled=self.fuse_qkv_qk_epilogue and self.fuse_qk_norm_rope,
            weight=self.qkv_proj.weight,
            norm_q_weight=self.norm_q.weight,
            norm_k_weight=self.norm_k.weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        ):
            assert rotary_emb is not None
            cos, sin = rotary_emb
            q_2d, k_2d, v_2d = h3_qkv_qk_norm_rope(
                hidden_states.reshape(sequence_length, hidden_states.shape[-1]),
                self.qkv_proj.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
            )
            return (
                q_2d.view(batch_size, sequence_length, self.local_q_dim),
                k_2d.view(batch_size, sequence_length, self.local_kv_dim),
                v_2d.view(batch_size, sequence_length, self.local_kv_dim),
            )
        if rotary_emb is not None and self._use_fused_qk_norm_rope(hidden_states, rotary_emb):
            qkv = self.qkv_proj(hidden_states)
            value = qkv.split([self.local_q_dim, self.local_kv_dim, self.local_kv_dim], dim=-1)[2]
            cos, sin = rotary_emb
            query, key = apply_minimax_h3_qk_norm_rope_bf16(
                qkv,
                self.norm_q.weight,
                self.norm_k.weight,
                cos,
                sin,
                self.norm_q.variance_epsilon,
                self.local_num_attention_heads,
                self.head_dim,
            )
        else:
            query, key, value = self.get_qkv(hidden_states)
            query = query.view(
                batch_size, sequence_length, self.local_num_attention_heads, self.head_dim
            )
            key = key.view(
                batch_size, sequence_length, self.local_num_key_value_heads, self.head_dim
            )
            query, key = self.norm_q(query), self.norm_k(key)
            if rotary_emb is not None:
                query = apply_minimax_h3_rotary_emb(query, *rotary_emb)
                key = apply_minimax_h3_rotary_emb(key, *rotary_emb)
            query = query.flatten(2)
            key = key.flatten(2)
        return query, key, value

    def forward_async(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        valid_seq_len: Optional[int] = None,
        token_tags: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, sequence_length = hidden_states.shape[:2]
        head_dim = self.head_dim

        def project(linear: Linear, heads: int, norm: PerHeadRMSNorm) -> torch.Tensor:
            states = norm(linear(hidden_states).view(batch_size, sequence_length, heads, head_dim))
            if rotary_emb is not None:
                states = apply_minimax_h3_rotary_emb(states, *rotary_emb)
            return states

        def compute_q() -> torch.Tensor:
            return project(self.to_q, self.local_num_attention_heads, self.norm_q)

        def compute_k() -> torch.Tensor:
            return project(self.to_k, self.local_num_key_value_heads, self.norm_k)

        def compute_v() -> torch.Tensor:
            return self.to_v(hidden_states).view(
                batch_size, sequence_length, self.local_num_key_value_heads, head_dim
            )

        out_4d = self.attn.forward_async(
            compute_q,
            compute_k,
            compute_v,
            key_padding_mask=key_padding_mask,
            discard_padded_queries=True,
            valid_seq_len=valid_seq_len,
            timestep=timestep,
            token_tags=token_tags,
        )
        batch_size, local_seq_len = out_4d.shape[:2]
        return self.to_out[0](out_4d.reshape(batch_size, local_seq_len, -1))


class MiniMaxH3VSAAttention(MiniMaxH3Attention):
    """Apply a checkpoint's learned compression gate to the mixed-modality VSA output."""

    def __init__(
        self, *, model_config, hidden_size, num_attention_heads, attention_head_dim, **kwargs
    ):
        mapping = model_config.visual_gen_mapping or model_config.mapping
        if mapping.world_size != 1:
            raise ValueError("MiniMax-H3 VSA currently supports a single GPU.")
        super().__init__(
            model_config=model_config,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            **kwargs,
        )
        self._vsa_backend = model_config.attention.backend
        if self._vsa_backend not in ("TRTLLM", "CUTEDSL"):
            raise ValueError("MiniMax-H3 VSA requires the TRTLLM or CUTEDSL backend.")
        self.to_gate_compress = Linear(
            hidden_size,
            num_attention_heads * attention_head_dim,
            bias=False,
            dtype=model_config.torch_dtype,
            mapping=model_config.mapping,
            skip_create_weights_in_init=model_config.skip_create_weights_in_init,
        )

    def forward(
        self,
        hidden_states,
        rotary_emb=None,
        key_padding_mask=None,
        timestep=None,
        valid_seq_len=None,
        vsa_metadata: H3VSAMetadata | None = None,
        token_tags=None,
    ):
        if vsa_metadata is None:
            raise RuntimeError("MiniMax-H3 VSA requires packed-sequence metadata.")
        q, k, v = self._project_qkv(hidden_states, rotary_emb)
        shape = (*hidden_states.shape[:2], self.local_num_attention_heads, self.head_dim)
        gate = self.to_gate_compress(hidden_states).view(shape)
        out = h3_vsa_attention(
            q.view(shape),
            k.view(shape),
            v.view(shape),
            gate,
            vsa_metadata,
            self._attn_impl,
            backend=self._vsa_backend,
        )
        return self.to_out[0](out.flatten(2))
