# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Video VAE op wrappers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.fused_vae_extra import (
    apply_audio_activation1d_snake_beta,
    apply_vae_attention_fp16,
    apply_vae_qk_norm_rope_fp16,
    apply_vae_rmsnorm_fp16,
    apply_vae_scale_resid_add,
    apply_vae_scale_resid_rmsnorm_fp16,
    apply_vae_scale_resid_rmsnorm_fp16_fast,
    apply_vae_stitch_boxes,
    apply_vae_stitch_boxes_to_uint8,
    apply_vae_swiglu_fp16,
    apply_vae_video_to_uint8,
    cleanup_vae_attention_caches,
    vae_attention_available,
    vae_attention_backend_name,
)
from ...kernels.vae_qkv_qk_rope_cute import (
    VAE_QKV_EPS,
    VAE_QKV_HEAD_DIM,
    VAE_QKV_HIDDEN_DIM,
    VAE_QKV_NUM_HEADS,
    VAE_QKV_QKV_DIM,
    VAE_QKV_ROTARY_DIM,
    VAE_QKV_SEQ_LEN,
    vae_qkv_qk_rope_cute,
    vae_qkv_qk_rope_cute_available,
)
from ..kernels.vae_proj_res_cute import MIN_FUSED_ROWS as VAE_PROJ_MIN_FUSED_ROWS
from ..kernels.vae_proj_res_cute import N_DIM as VAE_PROJ_N_DIM
from ..kernels.vae_proj_res_cute import N_PARTIALS as VAE_PROJ_N_PARTIALS
from ..kernels.vae_proj_res_cute import SUPPORTED_K as VAE_PROJ_SUPPORTED_K
from ..kernels.vae_proj_res_cute import (
    vae_proj_res_cute_available,
    vae_proj_res_cute_shape_ok,
    vae_proj_res_sumsq_cute,
    vae_rmsnorm_from_partial_sq_cute,
)
from ..kernels.vae_rmsnorm_cute import (
    VAE_RMSNORM_HIDDEN_DIM,
    VAE_UNPATCHIFY_PATCH_SIZE,
    apply_vae_proj_in_pad_rmsnorm_fp16_cute,
    apply_vae_rmsnorm_fp16_cute,
    apply_vae_scale_resid_layernorm_slice_fp16_cute,
    apply_vae_scale_resid_rmsnorm_fp16_cute,
    apply_vae_unpatchify_fp16_cute,
    vae_extra_fusions_enabled,
    vae_rmsnorm_cute_available,
    vae_rmsnorm_cute_can_use,
    vae_rmsnorm_cute_variant,
    vae_scale_resid_rmsnorm_cute_can_use,
)
from .target_policy import get_target_policy


def _env_vae_d64_fa4_clc_enabled() -> bool:
    raw = os.environ.get("H3_VAE_D64_FA4_CLC")
    if raw is None or not raw.strip():
        return get_target_policy().default_vae_d64_fa4_clc
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def vae_rmsnorm_mode_name() -> str:
    """Return active Video VAE scaled-residual RMSNorm mode (default ``nonpers_w8``)."""
    default_mode = "nonpers_w8"
    raw = os.environ.get("TLLM_H3_VAE_RMSNORM_MODE", default_mode).strip().lower()
    if raw not in ("cute_sm100", "nonpers_w8", "stock"):
        return default_mode
    if raw == "cute_sm100" and not vae_rmsnorm_cute_available():
        return "nonpers_w8"
    return raw


def _apply_vae_qk_norm_rope_ref(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference weightless per-head FP32 RMSNorm + partial 48/64 split-half RoPE -> FP16."""
    t = t.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    t_rot, t_pass = t[..., :VAE_QKV_ROTARY_DIM], t[..., VAE_QKV_ROTARY_DIM:]
    half = VAE_QKV_ROTARY_DIM // 2
    if cos.ndim == 2:
        c = cos.unsqueeze(0).unsqueeze(2).float()
        s = sin.unsqueeze(0).unsqueeze(2).float()
    elif cos.ndim == 3:
        c = cos.unsqueeze(2).float()
        s = sin.unsqueeze(2).float()
    else:
        c = cos.float()
        s = sin.float()
    t_lo, t_hi = t_rot[..., :half], t_rot[..., half:]
    c_lo, c_hi = c[..., :half], c[..., half:]
    s_lo, s_hi = s[..., :half], s[..., half:]
    rot = torch.cat((t_lo * c_lo - t_hi * s_lo, t_hi * c_hi + t_lo * s_hi), dim=-1)
    return torch.cat((rot, t_pass), dim=-1).to(torch.float16)


class H3VaeQkvQkRope(OpWrapper):
    """Fused FP16 Video VAE QKV projection + bias + QK RMSNorm + partial 48/64 RoPE (SM100+)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE tile batch B=4, S=1797, D=2048", dict(batch=4)),)

    def available(self) -> bool:
        return vae_qkv_qk_rope_cute_available()

    def supports_module(self, attn) -> bool:
        """Check load-invariant Video VAE attention module preconditions once at load time."""
        to_qkv = getattr(attn, "to_qkv", None)
        if not self.available() or to_qkv is None or to_qkv.bias is None:
            return False
        return (
            attn.heads == VAE_QKV_NUM_HEADS
            and attn.dim_head == VAE_QKV_HEAD_DIM
            and to_qkv.weight.dtype == torch.float16
            and to_qkv.bias.dtype == torch.float16
            and to_qkv.weight.shape == (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM)
            and to_qkv.bias.shape == (VAE_QKV_QKV_DIM,)
            and abs(float(attn.norm_q.eps) - VAE_QKV_EPS) <= 1e-12
            and abs(float(attn.norm_k.eps) - VAE_QKV_EPS) <= 1e-12
        )

    def can_use(
        self,
        *,
        enabled: bool,
        weight_device: torch.device,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        """Check dynamic per-step tensor preconditions for the fused Video VAE QKV kernel."""
        if (
            not enabled
            or rotary_emb is None
            or not hidden_states.is_cuda
            or hidden_states.device != weight_device
            or hidden_states.ndim != 3
            or hidden_states.shape[1] != VAE_QKV_SEQ_LEN
            or hidden_states.shape[2] != VAE_QKV_HIDDEN_DIM
        ):
            return False
        cos, sin = rotary_emb
        return (
            cos.ndim == 3
            and sin.ndim == 3
            and cos.dtype == torch.float32
            and sin.dtype == torch.float32
            and cos.device == hidden_states.device
            and sin.device == hidden_states.device
            and cos.shape == (hidden_states.shape[0], VAE_QKV_SEQ_LEN, VAE_QKV_ROTARY_DIM)
            and sin.shape == cos.shape
            and cos.is_contiguous()
            and sin.is_contiguous()
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return vae_qkv_qk_rope_cute(x, weight, bias, cos, sin)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            qkv = F.linear(x.float(), weight.float(), bias.float()).to(torch.float16)
        hd = VAE_QKV_NUM_HEADS * VAE_QKV_HEAD_DIM
        q = qkv[..., :hd].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        k = qkv[..., hd : 2 * hd].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        v = qkv[..., 2 * hd :].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        return (
            _apply_vae_qk_norm_rope_ref(q, cos, sin, VAE_QKV_EPS),
            _apply_vae_qk_norm_rope_ref(k, cos, sin, VAE_QKV_EPS),
            v.contiguous(),
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        assert x.is_cuda and x.dtype == torch.float16 and x.ndim == 3
        assert x.shape[1] == VAE_QKV_SEQ_LEN and x.shape[2] == VAE_QKV_HIDDEN_DIM
        assert (
            weight.shape == (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM) and weight.dtype == torch.float16
        )
        assert bias.shape == (VAE_QKV_QKV_DIM,) and bias.dtype == torch.float16
        assert cos.shape == (x.shape[0], VAE_QKV_SEQ_LEN, VAE_QKV_ROTARY_DIM)
        assert sin.shape == cos.shape and cos.dtype == torch.float32 and sin.dtype == torch.float32


class H3VaeQkNormRope(OpWrapper):
    """Per-head weightless QK RMSNorm + partial 48/64 split-half RoPE from packed FP16 QKV."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT packed QKV B=2, S=1797, H=32, D=64",
            dict(batch=2, seq_len=VAE_QKV_SEQ_LEN, num_heads=VAE_QKV_NUM_HEADS),
        ),
        Cell(
            "Small non-standard seq_len fallback B=2, S=133, H=16, D=64",
            dict(batch=2, seq_len=133, num_heads=16),
        ),
    )

    def __call__(
        self,
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        num_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_vae_qk_norm_rope_fp16(qkv, cos, sin, eps, num_heads, head_dim)

    def reference(
        self,
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        num_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hd = num_heads * head_dim
        q = qkv[..., :hd].unflatten(2, (num_heads, head_dim))
        k = qkv[..., hd : 2 * hd].unflatten(2, (num_heads, head_dim))
        return (
            _apply_vae_qk_norm_rope_ref(q, cos, sin, eps),
            _apply_vae_qk_norm_rope_ref(k, cos, sin, eps),
        )

    def is_valid(
        self,
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        num_heads: int,
        head_dim: int,
    ) -> None:
        assert qkv.is_cuda and qkv.dtype == torch.float16 and qkv.ndim == 3
        assert head_dim == VAE_QKV_HEAD_DIM and num_heads >= 1
        assert qkv.shape[2] >= 2 * num_heads * head_dim and eps > 0
        assert cos.device == qkv.device and sin.device == qkv.device
        assert cos.shape[-1] == VAE_QKV_ROTARY_DIM and sin.shape == cos.shape


class H3VaeScaleResRmsNorm(OpWrapper):
    """Fused FP32 residual ``x + a * scale`` + FP16-output RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_vae_scale_resid_rmsnorm_fp16(x, a, scale, weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = x.float() + a.float() * scale.float()
        norm = (x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )
        return x1.to(x.dtype), norm

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert x.is_cuda and a.device == x.device and a.shape == x.shape
        assert weight.ndim == 1 and weight.shape[0] == x.shape[-1]
        assert scale.ndim == 1 and scale.shape[0] == x.shape[-1]
        assert eps > 0


class H3VaeScaleResAdd(OpWrapper):
    """Vectorized scaled residual ``x + a * scale`` in FP32 preserving ``x.dtype``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(self, x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return apply_vae_scale_resid_add(x, a, scale)

    def reference(self, x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (x.float() + a.float() * scale.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> None:
        assert x.is_cuda and x.dtype in (torch.float32, torch.float16)
        assert a.device == x.device and a.shape == x.shape
        assert scale.device == x.device and scale.ndim == 1 and scale.shape[0] == x.shape[-1]


class H3VaeRmsNorm(OpWrapper):
    """FP16-output RMSNorm for Video VAE ViT blocks (SM100 CuTe-DSL default, Triton fallback)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if vae_rmsnorm_mode_name() == "cute_sm100" and vae_rmsnorm_cute_can_use(x, weight):
            return apply_vae_rmsnorm_fp16_cute(x, weight, eps)
        return apply_vae_rmsnorm_fp16(x, weight, eps)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        assert x.is_cuda and weight.ndim == 1 and weight.shape[0] == x.shape[-1] and eps > 0


class H3VaeSwiGLU(OpWrapper):
    """Vectorized FP16 diffusers SwiGLU ``a * silu(gate)`` where ``a, gate = y.chunk(2, -1)``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT FFN tile-aligned intermediate I=8192", dict(rows=128, intermediate=8192)
        ),
        Cell("Non-tile-aligned intermediate I=200", dict(rows=64, intermediate=200)),
    )

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        return apply_vae_swiglu_fp16(y)

    def reference(self, y: torch.Tensor) -> torch.Tensor:
        a, gate = y.float().chunk(2, dim=-1)
        return (a * F.silu(gate)).to(torch.float16)

    def is_valid(self, y: torch.Tensor) -> None:
        assert y.is_cuda and y.dtype == torch.float16 and y.shape[-1] % 2 == 0 and y.shape[-1] > 0


class H3VaeProjResSumSq(OpWrapper):
    """SM100+ 2-CTA CuTe-DSL FP16 ffn_down (K=8192) + bias + FP32 scale_resid + partial sum_sq."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE ffn_down B=25 (M=44925, K=8192, N=2048)", dict(rows=44925, k=8192)),)

    def available(self) -> bool:
        return vae_proj_res_cute_available()

    def supports_module(self, linear: torch.nn.Module | None) -> bool:
        if not self.available() or not isinstance(linear, torch.nn.Linear):
            return False
        if not linear.weight.is_cuda or linear.weight.dtype != torch.float16:
            return False
        # Only K=8192 (ffn_down) clears cuBLASLt+Triton on GB200; K=2048 (to_out) stays on cuBLASLt.
        if int(linear.in_features) != 8192:
            return False
        if not vae_proj_res_cute_shape_ok(tuple(linear.weight.shape), int(linear.in_features)):
            return False
        if linear.bias is not None and (
            not linear.bias.is_cuda
            or linear.bias.dtype != torch.float16
            or linear.bias.shape != (VAE_PROJ_N_DIM,)
        ):
            return False
        return True

    def can_use(
        self,
        a: torch.Tensor,
        linear: torch.nn.Module | None,
        x_res: torch.Tensor,
        scale: torch.Tensor,
        *,
        min_rows: int = VAE_PROJ_MIN_FUSED_ROWS,
    ) -> bool:
        if not self.supports_module(linear):
            return False
        assert isinstance(linear, torch.nn.Linear)
        if not a.is_cuda or a.dtype != torch.float16 or a.ndim < 2:
            return False
        rows = a.numel() // a.shape[-1]
        if rows < min_rows:
            return False
        return (
            a.device == linear.weight.device
            and a.shape[-1] == linear.in_features
            and x_res.is_cuda
            and x_res.dtype == torch.float32
            and x_res.device == a.device
            and x_res.shape[:-1] == a.shape[:-1]
            and x_res.shape[-1] == VAE_PROJ_N_DIM
            and scale.is_cuda
            and scale.dtype == torch.float32
            and scale.device == a.device
            and scale.ndim == 1
            and scale.shape[0] == VAE_PROJ_N_DIM
        )

    def __call__(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        x_res: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return vae_proj_res_sumsq_cute(a, weight, bias, x_res, scale)

    def reference(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        x_res: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            proj = F.linear(
                a.float(),
                weight.float(),
                bias.float() if bias is not None else None,
            )
        x1 = x_res.float() + proj * scale.float()
        rows = x1.numel() // VAE_PROJ_N_DIM
        sum_sq = (x1 * x1).reshape(rows, VAE_PROJ_N_PARTIALS, 256).sum(dim=-1)
        return x1, sum_sq

    def is_valid(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        x_res: torch.Tensor,
        scale: torch.Tensor,
    ) -> None:
        assert a.is_cuda and a.dtype == torch.float16 and a.shape[-1] in VAE_PROJ_SUPPORTED_K
        assert weight.is_cuda and weight.dtype == torch.float16
        assert weight.shape == (VAE_PROJ_N_DIM, a.shape[-1])
        if bias is not None:
            assert bias.is_cuda and bias.dtype == torch.float16 and bias.shape == (VAE_PROJ_N_DIM,)
        assert x_res.is_cuda and x_res.dtype == torch.float32 and x_res.shape[-1] == VAE_PROJ_N_DIM
        assert scale.is_cuda and scale.dtype == torch.float32 and scale.shape == (VAE_PROJ_N_DIM,)


class H3VaeRmsNormFromPartialSq(OpWrapper):
    """Barrier-free 0-SMEM SM100 CuTe-DSL FP32 -> FP16 RMSNorm consuming partial sum_sq [M, 8]."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE partial-sq RMSNorm B=25 (M=44925, D=2048)", dict(rows=44925)),)

    def can_use(
        self,
        x1: torch.Tensor,
        sum_sq: torch.Tensor,
        weight: torch.Tensor,
    ) -> bool:
        if not vae_proj_res_cute_available():
            return False
        if (
            not x1.is_cuda
            or x1.dtype != torch.float32
            or x1.ndim < 2
            or x1.shape[-1] != VAE_PROJ_N_DIM
        ):
            return False
        rows = x1.numel() // VAE_PROJ_N_DIM
        return (
            sum_sq.is_cuda
            and sum_sq.dtype == torch.float32
            and sum_sq.device == x1.device
            and sum_sq.ndim == 2
            and sum_sq.shape == (rows, VAE_PROJ_N_PARTIALS)
            and weight.is_cuda
            and weight.dtype == torch.float32
            and weight.device == x1.device
            and weight.ndim == 1
            and weight.shape[0] == VAE_PROJ_N_DIM
        )

    def __call__(
        self,
        x1: torch.Tensor,
        sum_sq: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return vae_rmsnorm_from_partial_sq_cute(x1, sum_sq, weight, float(eps))

    def reference(
        self,
        x1: torch.Tensor,
        sum_sq: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        xf = x1.float()
        ss = sum_sq.float().sum(dim=-1, keepdim=True).reshape(*x1.shape[:-1], 1)
        rstd = torch.rsqrt(ss * (1.0 / VAE_PROJ_N_DIM) + float(eps))
        return ((xf * rstd) * weight.float()).to(torch.float16)

    def is_valid(
        self,
        x1: torch.Tensor,
        sum_sq: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert self.can_use(x1, sum_sq, weight) and eps > 0


class H3VaeStitchBoxes(OpWrapper):
    """Single-pass tile-box-major vectorized Triton spatial + temporal tile stitch."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "2x2 spatial grid with 2 temporal chunks and corner overlap",
            dict(batch=1, channels=3, t_kept=4, tile_h=16, tile_w=16, height=28, width=28),
        ),
    )

    def can_use(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[torch.Tensor, ...],
        t_luts: tuple[torch.Tensor, ...],
    ) -> bool:
        """Check device and tensor structure preconditions for the Triton tile stitch."""
        if (
            not gathered_flat.is_cuda
            or gathered_flat.ndim != 6
            or not tile_lut.is_cuda
            or tile_lut.ndim != 1
            or len(box_luts) != 8
            or len(t_luts) != 5
        ):
            return False
        device = gathered_flat.device
        return (
            tile_lut.device == device
            and all(t.is_cuda and t.device == device and t.ndim == 1 for t in box_luts)
            and all(t.is_cuda and t.device == device and t.ndim == 1 for t in t_luts)
        )

    def __call__(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> torch.Tensor:
        return apply_vae_stitch_boxes(
            gathered_flat,
            tile_lut,
            *box_luts,
            *t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
        )

    def reference(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> torch.Tensor:
        """Pure-torch fp32 reference matching Diffusers corner-blending order and temporal blend.

        ``max_box_h`` and ``max_box_w`` are Triton launch-grid bounds ignored here.
        """
        del max_box_h, max_box_w
        _, batch, channels, _, tile_h, tile_w = gathered_flat.shape
        box_y0, box_h, box_x0, box_w, box_y_ov, box_top_sp, box_x_ov, box_left_sp = box_luts
        t_chunk_b, t_frame_b, t_chunk_a, t_frame_a, t_weight = t_luts
        t_out = int(t_chunk_b.shape[0])
        num_spatial = int(box_y0.shape[0])
        device = gathered_flat.device
        out = torch.empty(
            (batch, channels, t_out, height, width), dtype=gathered_flat.dtype, device=device
        )
        if out.numel() == 0:
            return out

        def _spatial_box(chunk_idx: int, frame_idx: int, sp_idx: int) -> torch.Tensor:
            bh = int(box_h[sp_idx].item())
            bw = int(box_w[sp_idx].item())
            y_ov = int(box_y_ov[sp_idx].item())
            top_sp = int(box_top_sp[sp_idx].item())
            x_ov = int(box_x_ov[sp_idx].item())
            left_sp = int(box_left_sp[sp_idx].item())

            f_cur = int(tile_lut[chunk_idx * num_spatial + sp_idx].item())
            val = gathered_flat[f_cur, :, :, frame_idx, :bh, :bw].float().clone()

            # Step 1: vertical blend with unmodified top tile T[i - 1, j].
            if top_sp >= 0 and y_ov > 0:
                rows = min(bh, y_ov)
                f_top = int(tile_lut[chunk_idx * num_spatial + top_sp].item())
                wy = (torch.arange(rows, device=device, dtype=torch.float32) / float(y_ov)).view(
                    1, 1, rows, 1
                )
                v_top = gathered_flat[
                    f_top, :, :, frame_idx, tile_h - y_ov : tile_h - y_ov + rows, :bw
                ].float()
                val[:, :, :rows, :] = (1.0 - wy) * v_top + wy * val[:, :, :rows, :]

            # Step 2: horizontal blend with unmodified left tile T[i, j - 1].
            if left_sp >= 0 and x_ov > 0:
                cols = min(bw, x_ov)
                f_left = int(tile_lut[chunk_idx * num_spatial + left_sp].item())
                wx = (torch.arange(cols, device=device, dtype=torch.float32) / float(x_ov)).view(
                    1, 1, 1, cols
                )
                v_left = gathered_flat[
                    f_left, :, :, frame_idx, :bh, tile_w - x_ov : tile_w - x_ov + cols
                ].float()
                val[:, :, :, :cols] = (1.0 - wx) * v_left + wx * val[:, :, :, :cols]

            return val

        for t in range(t_out):
            cb = int(t_chunk_b[t].item())
            fb = int(t_frame_b[t].item())
            ca = int(t_chunk_a[t].item())
            fa = int(t_frame_a[t].item())
            wt = float(t_weight[t].item())
            for sp_idx in range(num_spatial):
                y0 = int(box_y0[sp_idx].item())
                bh = int(box_h[sp_idx].item())
                x0 = int(box_x0[sp_idx].item())
                bw = int(box_w[sp_idx].item())
                val_b = _spatial_box(cb, fb, sp_idx)
                if ca >= 0:
                    val_a = _spatial_box(ca, fa, sp_idx)
                    val_out = (1.0 - wt) * val_a + wt * val_b
                else:
                    val_out = val_b
                out[:, :, t, y0 : y0 + bh, x0 : x0 + bw] = val_out.to(gathered_flat.dtype)
        return out

    def is_valid(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
    ) -> None:
        assert self.can_use(gathered_flat, tile_lut, box_luts, t_luts)
        assert height >= 0 and width >= 0 and max_box_h >= 0 and max_box_w >= 0
        num_spatial = box_luts[0].shape[0]
        assert all(t.shape == (num_spatial,) for t in box_luts)
        t_out = t_luts[0].shape[0]
        assert all(t.shape == (t_out,) for t in t_luts)


class H3VaeVideoToUint8(OpWrapper):
    """Single-pass fused FP16/FP32 [B, 3, T, H, W] -> UINT8 [B, T, H, W, 3] video postprocess."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE uint8 postprocess", dict(frames=4, height=64, width=64)),)

    def can_use(self, video: torch.Tensor) -> bool:
        return (
            video.is_cuda
            and video.ndim == 5
            and video.shape[1] == 3
            and video.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def __call__(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        return apply_vae_video_to_uint8(video, pixel_mean, pixel_std)

    def reference(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        mean = torch.tensor(pixel_mean, device=video.device, dtype=torch.float32).view(
            1, -1, 1, 1, 1
        )
        std = torch.tensor(pixel_std, device=video.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        v = (video.float() * std + mean).clamp(0, 1)
        return (v.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)

    def is_valid(
        self,
        video: torch.Tensor,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> None:
        assert self.can_use(video)
        assert len(pixel_mean) == 3 and len(pixel_std) == 3


_VAE_FAST_DECODE_ACTIVE: ContextVar[bool] = ContextVar("_h3_vae_fast_decode_active", default=False)


def is_vae_fast_decode_active() -> bool:
    """Return whether distributed fast-path Video VAE kernels are active for this call."""
    return bool(_VAE_FAST_DECODE_ACTIVE.get())


@contextmanager
def vae_fast_decode_context(enabled: bool = True) -> Iterator[None]:
    """Scope distributed Video VAE fast kernels without perturbing single-rank reference parity."""
    token = _VAE_FAST_DECODE_ACTIVE.set(bool(enabled))
    try:
        yield
    finally:
        _VAE_FAST_DECODE_ACTIVE.reset(token)


class H3VaeAttention(OpWrapper):
    """Lossless FP16 SM100 Video VAE D=64 self-attention (FlashAttention-4 default)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT tile batch B=4, S=1797, H=32, D=64",
            dict(batch=4, seq=1797, heads=32, dim=64),
        ),
    )

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> bool:
        return (
            q.is_cuda
            and k.device == q.device
            and v.device == q.device
            and q.ndim == 4
            and k.shape == q.shape
            and v.shape == q.shape
            and q.dtype in (torch.float16, torch.bfloat16)
            and k.dtype == q.dtype
            and v.dtype == q.dtype
            and q.shape[-1] in (32, 64, 128)
            and vae_attention_available(q.device, backend=backend)
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        pol = get_target_policy()
        return apply_vae_attention_fp16(
            q,
            k,
            v,
            backend=backend,
            use_clc=_env_vae_d64_fa4_clc_enabled(),
            ex2_emu_freq=pol.vae_d64_fa4_clc_ex2_emu_freq,
            ex2_emu_start_frg=pol.vae_d64_fa4_clc_ex2_emu_start_frg,
            s0_s1_barrier=pol.vae_d64_fa4_clc_s0_s1_barrier,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        del backend
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        return out.transpose(1, 2).to(q.dtype).contiguous()

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> None:
        assert self.can_use(q, k, v, backend=backend)


class H3VaeScaleResRmsNormFast(OpWrapper):
    """High-MBU fused ``x + a * scale`` + FP16 RMSNorm (SM100 CuTe-DSL default, Triton fallback)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def can_use(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        return (
            x.is_cuda
            and x.dtype in (torch.float32, torch.float16)
            and a.device == x.device
            and a.shape == x.shape
            and a.dtype in (torch.float32, torch.float16)
            and scale.device == x.device
            and scale.ndim == 1
            and scale.shape[0] == x.shape[-1]
            and weight.device == x.device
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and eps > 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vae_rmsnorm_mode_name() == "cute_sm100" and vae_scale_resid_rmsnorm_cute_can_use(
            x, a, scale, weight
        ):
            return apply_vae_scale_resid_rmsnorm_fp16_cute(x, a, scale, weight, eps)
        return apply_vae_scale_resid_rmsnorm_fp16_fast(x, a, scale, weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = x.float() + a.float() * scale.float()
        norm = (x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )
        return x1.to(x.dtype), norm

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert self.can_use(x, a, scale, weight, eps)


class H3VaeProjInPadRmsNorm(OpWrapper):
    """Fused decoder entry: ``proj_in.bias`` + ``cat([h, reg, cls])`` + Block-0 FP16 RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE ViT entry B=4, P=1792, R=4, D=2048", dict(batch=4, patches=1792)),)

    def can_use(
        self,
        y_raw: torch.Tensor,
        bias: torch.Tensor | None,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
    ) -> bool:
        if (
            bias is None
            or weight is None
            or not y_raw.is_cuda
            or vae_rmsnorm_mode_name() == "stock"
            or not vae_extra_fusions_enabled()
            or not vae_rmsnorm_cute_available(y_raw.device)
        ):
            return False
        reg_ok = (
            reg_tokens.ndim == 3
            and reg_tokens.shape[0] == 1
            and reg_tokens.shape[2] == VAE_RMSNORM_HIDDEN_DIM
        ) or (reg_tokens.ndim == 2 and reg_tokens.shape[1] == VAE_RMSNORM_HIDDEN_DIM)
        return (
            y_raw.ndim == 3
            and y_raw.shape[2] == VAE_RMSNORM_HIDDEN_DIM
            and y_raw.dtype == torch.float16
            and bias.device == y_raw.device
            and bias.dtype == torch.float16
            and bias.ndim == 1
            and bias.shape[0] == VAE_RMSNORM_HIDDEN_DIM
            and reg_tokens.device == y_raw.device
            and reg_tokens.dtype == torch.float32
            and reg_ok
            and weight.device == y_raw.device
            and weight.dtype == torch.float32
            and weight.ndim == 1
            and weight.shape[0] == VAE_RMSNORM_HIDDEN_DIM
            and eps > 0
        )

    def __call__(
        self,
        y_raw: torch.Tensor,
        bias: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_vae_proj_in_pad_rmsnorm_fp16_cute(y_raw, bias, reg_tokens, weight, eps)

    def reference(
        self,
        y_raw: torch.Tensor,
        bias: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = y_raw.shape[0]
        h = (y_raw + bias).to(torch.float16)
        reg = (reg_tokens if reg_tokens.ndim == 3 else reg_tokens.unsqueeze(0)).expand(
            batch, -1, -1
        )
        cls_tok = torch.zeros_like(h[:, :1, :])
        x = torch.cat([h, reg, cls_tok], dim=1).float()
        m = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )
        return x, m

    def is_valid(
        self,
        y_raw: torch.Tensor,
        bias: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert self.can_use(y_raw, bias, reg_tokens, weight, eps)


class H3VaeScaleResLayerNormSlice(OpWrapper):
    """Fused decoder exit: Block-35 ``x + a * scale`` + FP32 LayerNorm + FP16 cast + ``[:, :P, :]``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE ViT exit B=4, T=1797, P=1792, D=2048", dict(batch=4, patches=1792)),)

    def can_use(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        num_patches: int,
    ) -> bool:
        return (
            weight is not None
            and bias is not None
            and x.is_cuda
            and vae_rmsnorm_mode_name() != "stock"
            and vae_extra_fusions_enabled()
            and vae_rmsnorm_cute_available(x.device)
            and x.ndim == 3
            and x.shape[2] == VAE_RMSNORM_HIDDEN_DIM
            and x.dtype == torch.float32
            and a.device == x.device
            and a.shape == x.shape
            and a.dtype == torch.float16
            and scale.device == x.device
            and scale.dtype == torch.float32
            and scale.ndim == 1
            and scale.shape[0] == VAE_RMSNORM_HIDDEN_DIM
            and weight.device == x.device
            and weight.dtype == torch.float32
            and weight.ndim == 1
            and weight.shape[0] == VAE_RMSNORM_HIDDEN_DIM
            and bias.device == x.device
            and bias.dtype == torch.float32
            and bias.ndim == 1
            and bias.shape[0] == VAE_RMSNORM_HIDDEN_DIM
            and eps > 0
            and 0 <= num_patches <= x.shape[1]
        )

    def __call__(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        num_patches: int,
    ) -> torch.Tensor:
        return apply_vae_scale_resid_layernorm_slice_fp16_cute(
            x, a, scale, weight, bias, eps, num_patches
        )

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        num_patches: int,
    ) -> torch.Tensor:
        x1 = x.float() + a.float() * scale.float()
        y = F.layer_norm(x1, (x.shape[-1],), weight.float(), bias.float(), eps)
        return y[:, :num_patches, :].to(torch.float16).contiguous()

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        num_patches: int,
    ) -> None:
        assert self.can_use(x, a, scale, weight, bias, eps, num_patches)


class H3VaeUnpatchify(OpWrapper):
    """Bit-exact SM100 CuTe-DSL 8D unpatchify ``permute(0,4,1,5,2,6,3,7)`` for ``patch_size=16``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE unpatchify B=4, F=7, H=16, W=16, C=3, pt=4, p=16", dict(batch=4)),)

    def can_use(self, hidden_states: torch.Tensor, patch_size: int) -> bool:
        return (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and patch_size == VAE_UNPATCHIFY_PATCH_SIZE
            and vae_rmsnorm_mode_name() != "stock"
            and vae_extra_fusions_enabled()
            and vae_rmsnorm_cute_available(hidden_states.device)
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size: int,
    ) -> torch.Tensor:
        return apply_vae_unpatchify_fp16_cute(
            hidden_states,
            batch_size,
            num_frames,
            height,
            width,
            out_channels,
            patch_size_t,
            patch_size,
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size: int,
    ) -> torch.Tensor:
        x = hidden_states.view(
            batch_size,
            num_frames,
            height,
            width,
            out_channels,
            patch_size_t,
            patch_size,
            patch_size,
        )
        return (
            x.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .contiguous()
            .reshape(
                batch_size,
                out_channels,
                num_frames * patch_size_t,
                height * patch_size,
                width * patch_size,
            )
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size: int,
    ) -> None:
        assert self.can_use(hidden_states, patch_size)
        expected = (
            batch_size
            * num_frames
            * height
            * width
            * out_channels
            * patch_size_t
            * patch_size
            * patch_size
        )
        assert hidden_states.numel() == expected


class H3VaeStitchBoxesToUint8(OpWrapper):
    """Single-pass fused tile-box stitch + video_to_uint8 eliminating the 768 MB FP16 intermediate."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "2x2 RGB spatial grid with 2 temporal chunks directly to uint8",
            dict(batch=1, channels=3, t_kept=4, tile_h=16, tile_w=16, height=28, width=28),
        ),
    )

    def can_use(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[torch.Tensor, ...],
        t_luts: tuple[torch.Tensor, ...],
    ) -> bool:
        return (
            h3_vae_stitch_boxes.can_use(gathered_flat, tile_lut, box_luts, t_luts)
            and gathered_flat.shape[2] == 3
            and gathered_flat.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def __call__(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        return apply_vae_stitch_boxes_to_uint8(
            gathered_flat,
            tile_lut,
            *box_luts,
            *t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
            pixel_mean,
            pixel_std,
            block_y=4,
            block_x=256,
        )

    def reference(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> torch.Tensor:
        stitched = h3_vae_stitch_boxes.reference(
            gathered_flat,
            tile_lut,
            box_luts,
            t_luts,
            height,
            width,
            max_box_h,
            max_box_w,
        )
        return h3_vae_video_to_uint8.reference(stitched, pixel_mean, pixel_std)

    def is_valid(
        self,
        gathered_flat: torch.Tensor,
        tile_lut: torch.Tensor,
        box_luts: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
        t_luts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        height: int,
        width: int,
        max_box_h: int,
        max_box_w: int,
        pixel_mean: tuple[float, float, float],
        pixel_std: tuple[float, float, float],
    ) -> None:
        assert self.can_use(gathered_flat, tile_lut, box_luts, t_luts)
        assert height >= 0 and width >= 0 and max_box_h >= 0 and max_box_w >= 0
        assert len(pixel_mean) == 3 and len(pixel_std) == 3


class H3AudioActivation1dSnakeBeta(OpWrapper):
    """Single-pass FP32 fused BigVGAN ``UpSample1d(2, k=12) -> SnakeBeta -> DownSample1d(2, k=12)``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Audio VAE BigVGAN Activation1d stage-0 B=2, C=512, T=1035",
            dict(batch=2, channels=512, length=1035),
        ),
        Cell(
            "Audio VAE BigVGAN Activation1d stage-6 B=2, C=8, T=165600",
            dict(batch=2, channels=8, length=4096),
        ),
    )

    def can_use(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> bool:
        return (
            x.is_cuda
            and x.ndim == 3
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and alpha_exp.is_cuda
            and alpha_exp.device == x.device
            and alpha_exp.ndim == 1
            and alpha_exp.shape[0] == x.shape[1]
            and inv_beta.is_cuda
            and inv_beta.device == x.device
            and inv_beta.shape == alpha_exp.shape
            and up_filter.is_cuda
            and up_filter.device == x.device
            and up_filter.numel() == 12
            and down_filter.is_cuda
            and down_filter.device == x.device
            and down_filter.numel() == 12
        )

    def __call__(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> torch.Tensor:
        return apply_audio_activation1d_snake_beta(x, alpha_exp, inv_beta, up_filter, down_filter)

    def reference(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> torch.Tensor:
        c = x.shape[1]
        xf = x.float()
        x_pad = F.pad(xf, (5, 5), mode="replicate")
        up_w = up_filter.float().reshape(1, 1, 12).expand(c, -1, -1)
        u = F.conv_transpose1d(x_pad, up_w, stride=2, groups=c)[..., 15:-15]
        a = alpha_exp.float().view(1, c, 1)
        ib = inv_beta.float().view(1, c, 1)
        s = u + ib * torch.sin(a * u).pow(2)
        s_pad = F.pad(s, (5, 6), mode="replicate")
        dn_w = down_filter.float().reshape(1, 1, 12).expand(c, -1, -1)
        out = F.conv1d(s_pad, dn_w, stride=2, groups=c)
        return out.to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        alpha_exp: torch.Tensor,
        inv_beta: torch.Tensor,
        up_filter: torch.Tensor,
        down_filter: torch.Tensor,
    ) -> None:
        assert self.can_use(x, alpha_exp, inv_beta, up_filter, down_filter)


h3_vae_qkv_qk_rope = H3VaeQkvQkRope()
h3_vae_qk_norm_rope = H3VaeQkNormRope()
h3_vae_scale_res_rmsnorm = H3VaeScaleResRmsNorm()
h3_vae_scale_res_rmsnorm_fast = H3VaeScaleResRmsNormFast()
h3_vae_scale_res_add = H3VaeScaleResAdd()
h3_vae_rmsnorm = H3VaeRmsNorm()
h3_vae_proj_in_pad_rmsnorm = H3VaeProjInPadRmsNorm()
h3_vae_scale_res_layernorm_slice = H3VaeScaleResLayerNormSlice()
h3_vae_unpatchify = H3VaeUnpatchify()
h3_vae_swiglu = H3VaeSwiGLU()
h3_vae_proj_res_sumsq = H3VaeProjResSumSq()
h3_vae_rmsnorm_from_partial_sq = H3VaeRmsNormFromPartialSq()
h3_vae_stitch_boxes = H3VaeStitchBoxes()
h3_vae_stitch_boxes_to_uint8 = H3VaeStitchBoxesToUint8()
h3_vae_video_to_uint8 = H3VaeVideoToUint8()
h3_vae_attention = H3VaeAttention()
h3_audio_activation1d_snake_beta = H3AudioActivation1dSnakeBeta()

__all__ = [
    "H3AudioActivation1dSnakeBeta",
    "H3VaeAttention",
    "H3VaeProjInPadRmsNorm",
    "H3VaeProjResSumSq",
    "H3VaeQkNormRope",
    "H3VaeQkvQkRope",
    "H3VaeRmsNorm",
    "H3VaeRmsNormFromPartialSq",
    "H3VaeScaleResAdd",
    "H3VaeScaleResLayerNormSlice",
    "H3VaeScaleResRmsNorm",
    "H3VaeScaleResRmsNormFast",
    "H3VaeStitchBoxes",
    "H3VaeStitchBoxesToUint8",
    "H3VaeSwiGLU",
    "H3VaeUnpatchify",
    "H3VaeVideoToUint8",
    "h3_audio_activation1d_snake_beta",
    "h3_vae_attention",
    "h3_vae_proj_in_pad_rmsnorm",
    "h3_vae_proj_res_sumsq",
    "h3_vae_qk_norm_rope",
    "h3_vae_qkv_qk_rope",
    "h3_vae_rmsnorm",
    "h3_vae_rmsnorm_from_partial_sq",
    "h3_vae_scale_res_add",
    "h3_vae_scale_res_layernorm_slice",
    "h3_vae_scale_res_rmsnorm",
    "h3_vae_scale_res_rmsnorm_fast",
    "h3_vae_stitch_boxes",
    "h3_vae_stitch_boxes_to_uint8",
    "h3_vae_swiglu",
    "h3_vae_unpatchify",
    "h3_vae_video_to_uint8",
    "cleanup_vae_attention_caches",
    "is_vae_fast_decode_active",
    "vae_attention_backend_name",
    "vae_extra_fusions_enabled",
    "vae_fast_decode_context",
    "vae_rmsnorm_cute_variant",
    "vae_rmsnorm_mode_name",
]
