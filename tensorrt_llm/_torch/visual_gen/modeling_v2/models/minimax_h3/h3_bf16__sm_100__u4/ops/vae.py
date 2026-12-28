# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Video VAE op wrappers."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..kernels.fused_vae import (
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
    vae_attention_available,
)
from ..kernels.fused_vae import cleanup_vae_attention_caches as _cleanup_fa4_vae_attention_caches
from ..kernels.fused_vae import vae_attention_backend_name as _fa4_vae_attention_backend_name
from ..kernels.fused_vae import vae_rmsnorm_mode_name as _triton_vae_rmsnorm_mode_name
from ..kernels.vae_qkv_qk_rope_cute import (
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
from ..kernels.vae_rmsnorm_cute import (
    can_use_vae_prologue_cat_rmsnorm_cute_static,
    can_use_vae_rmsnorm_cute_static,
    can_use_vae_scale_res_add_cute_static,
    can_use_vae_scale_res_layernorm_cute_static,
    can_use_vae_scale_res_rmsnorm_cute_static,
    can_use_vae_unpatchify_fp16_cute_static,
    cleanup_vae_rmsnorm_cute_caches,
    vae_prologue_cat_rmsnorm_cute,
    vae_rmsnorm_cute,
    vae_rmsnorm_cute_available,
    vae_scale_res_add_cute,
    vae_scale_res_layernorm_fp16_cute,
    vae_scale_res_rmsnorm_cute,
    vae_scale_res_rmsnorm_cute_with_mode,
    vae_unpatchify_fp16_cute,
    warmup_vae_rmsnorm_cute,
)
from ..kernels.vae_sdpa_kf_d64_cute import (
    KF_VAE_SDPA_HEAD_DIM,
    KF_VAE_SDPA_HEADS,
    KF_VAE_SDPA_MAX_SEQ_LEN,
    cleanup_vae_sdpa_kf_caches,
    vae_sdpa_kf_available,
    vae_sdpa_kf_d64_cute,
    warmup_vae_sdpa_kf_d64,
)
from ..kernels.vae_swiglu_cute import (
    VAE_SWIGLU_I_DIM,
    VAE_SWIGLU_K_DIM,
    VAE_SWIGLU_N_DIM,
    vae_swiglu_cute,
    vae_swiglu_cute_available,
    vae_swiglu_cute_shape_ok,
    warmup_vae_swiglu_cute,
)

apply_vae_p2p_allgather_cute = None
apply_vae_p2p_stitch_boxes_to_uint8_cute = None
apply_vae_stitch_boxes_to_uint8_cute = None
build_p2p_tile_luts = None


def cleanup_vae_post_p2p_caches() -> None:
    return None


def get_vae_post_p2p_workspace(*_args, **_kwargs):
    return None


def _resolve_vae_post_mode_kernel(mode: str | None = None) -> str:
    return "triton"


def vae_post_stitch_cute_available() -> bool:
    return False


def _warmup_vae_post_stitch_cute_kernel(_device: torch.device, *, force: bool = False) -> None:
    return None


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
        if vae_rmsnorm_mode_name() in (
            "cute_v8_2warp",
            "cute_v8_1warp",
        ) and can_use_vae_scale_res_add_cute_static(x, a, scale):
            return vae_scale_res_add_cute(x, a, scale)
        return apply_vae_scale_resid_add(x, a, scale)

    def reference(self, x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (x.float() + a.float() * scale.float()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, a: torch.Tensor, scale: torch.Tensor) -> None:
        assert x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        assert a.device == x.device and a.shape == x.shape
        assert scale.device == x.device and scale.ndim == 1 and scale.shape[0] == x.shape[-1]


class H3VaeRmsNorm(OpWrapper):
    """FP16-output RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if vae_rmsnorm_mode_name() in (
            "cute_v8_2warp",
            "cute_v8_1warp",
        ) and can_use_vae_rmsnorm_cute_static(x, weight, eps):
            return vae_rmsnorm_cute(x, weight, eps)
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


class H3VaeGateUpSwiGLU(OpWrapper):
    """Fused SM100+ CuTe-DSL FP16+bias Video VAE FFN projection + SwiGLU (``up * silu(gate)``)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE N=4 Rank-3 decode wave B=50 (M=89,850, K=2048, I=8192)",
            dict(rows=89850, hidden=VAE_SWIGLU_K_DIM, intermediate=VAE_SWIGLU_I_DIM),
        ),
        Cell(
            "Video VAE N=4 balanced wave B=48 (M=86,256, K=2048, I=8192)",
            dict(rows=86256, hidden=VAE_SWIGLU_K_DIM, intermediate=VAE_SWIGLU_I_DIM),
        ),
        Cell(
            "Video VAE N=4 Rank-0 wave B=46 (M=82,662, K=2048, I=8192)",
            dict(rows=82662, hidden=VAE_SWIGLU_K_DIM, intermediate=VAE_SWIGLU_I_DIM),
        ),
    )

    def available(self) -> bool:
        return vae_swiglu_cute_available()

    def supports_module(self, proj: torch.nn.Linear) -> bool:
        """Check load-invariant Video VAE FFN projection preconditions once at install time."""
        if not self.available() or not isinstance(proj, torch.nn.Linear):
            return False
        if proj.weight.dtype != torch.float16 or not proj.weight.is_cuda:
            return False
        if proj.bias is not None and (proj.bias.dtype != torch.float16 or not proj.bias.is_cuda):
            return False
        return vae_swiglu_cute_shape_ok(proj.in_features, proj.out_features)

    def warmup(self, device: torch.device | None = None, *, has_bias: bool = True) -> None:
        warmup_vae_swiglu_cute(device, has_bias=has_bias)

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return vae_swiglu_cute(x, weight, bias)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        y = true_fp32_matmul(x.reshape(-1, x.shape[-1]), weight.t())
        if bias is not None:
            y = y + bias.float()
        up, gate = y.chunk(2, dim=-1)
        return (up * F.silu(gate)).to(torch.float16).view(*orig_shape, weight.shape[0] // 2)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        assert (
            x.is_cuda
            and weight.is_cuda
            and x.dtype == torch.float16
            and weight.dtype == torch.float16
            and x.shape[-1] == VAE_SWIGLU_K_DIM
            and tuple(weight.shape) == (VAE_SWIGLU_N_DIM, VAE_SWIGLU_K_DIM)
            and (
                bias is None
                or (
                    bias.is_cuda
                    and bias.dtype == torch.float16
                    and bias.shape == (VAE_SWIGLU_N_DIM,)
                )
            )
        )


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
_VAE_ATTENTION_BACKEND: ContextVar[str | None] = ContextVar(
    "_h3_vae_attention_backend", default=None
)
_VAE_RMSNORM_MODE: ContextVar[str | None] = ContextVar("_h3_vae_rmsnorm_mode", default=None)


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


def _normalize_rmsnorm_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if not normalized:
        return None
    if normalized in ("triton_w8", "nonpers_w8", "triton"):
        return "nonpers_w8"
    if normalized in ("cute_v8_2warp", "cute", "cute_2warp", "2warp"):
        return "cute_v8_2warp" if vae_rmsnorm_cute_available() else "nonpers_w8"
    if normalized in ("cute_v8_1warp", "cute_1warp", "1warp"):
        return "cute_v8_1warp" if vae_rmsnorm_cute_available() else "nonpers_w8"
    if normalized == "stock":
        return "stock"
    return normalized


def vae_rmsnorm_mode_name() -> str:
    """Return the active Video VAE scaled-residual RMSNorm mode (``cute_v8_2warp`` default on SM100+)."""
    override = _normalize_rmsnorm_mode(_VAE_RMSNORM_MODE.get())
    if override is not None:
        return override
    env_override = _normalize_rmsnorm_mode(os.environ.get("TRTLLM_H3_VAE_RMSNORM_MODE"))
    if env_override is not None:
        return env_override
    if vae_rmsnorm_cute_available():
        return "cute_v8_2warp"
    return _triton_vae_rmsnorm_mode_name()


def vae_decoder_fusion_enabled() -> bool:
    """Return whether R3 decoder prologue/epilogue/unpatchify CuTe-DSL fusions are enabled."""
    raw = os.environ.get("TRTLLM_H3_VAE_DECODER_FUSION", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def vae_bf16_residual_enabled() -> bool:
    """Return whether opt-in BF16 residual stream inside Video VAE ViT blocks is enabled (default off)."""
    raw = os.environ.get("TRTLLM_H3_VAE_BF16_RESIDUAL", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


_POST_CUTE_OPT_IN_MODES = frozenset(
    {"cute", "local_cute", "local", "p2p_fused", "p2p", "p2p_allgather", "allgather", "p2p_ag"}
)


def resolve_vae_post_mode(mode: str | None = None) -> str:
    """Resolve active VAE post gather/stitch mode (default ``"triton"``; opt-in CuTe modes)."""
    if mode is None:
        raw = os.environ.get("TRTLLM_H3_VAE_POST_MODE", "").strip().lower()
        if not raw:
            flag = os.environ.get("TRTLLM_H3_VAE_POST_STITCH_CUTE", "").strip().lower()
            return "local_cute" if flag in ("1", "true", "yes", "on") else "triton"
    else:
        raw = str(mode).strip().lower()
    if raw in ("local_cute", "local", "cute"):
        return "local_cute"
    if raw in ("p2p_allgather", "allgather", "p2p_ag"):
        return "p2p_allgather"
    if raw in ("p2p_fused", "p2p"):
        return "p2p_fused"
    return "triton"


def vae_post_stitch_cute_enabled() -> bool:
    """Return True only when CuTe VAE post-stitch is explicitly opted in via env (default off).

    Default keeps ``comb-v12``'s bit-exact Triton ``apply_vae_stitch_boxes_to_uint8`` active
    with zero CuTe-DSL stitch compile overhead. Opt in explicitly via
    ``TRTLLM_H3_VAE_POST_MODE=cute`` (or ``local_cute`` / ``p2p_fused`` / ``p2p_allgather``) or
    ``TRTLLM_H3_VAE_POST_STITCH_CUTE=1``.
    """
    raw_mode = os.environ.get("TRTLLM_H3_VAE_POST_MODE", "").strip().lower()
    if raw_mode:
        return raw_mode in _POST_CUTE_OPT_IN_MODES
    raw_flag = os.environ.get("TRTLLM_H3_VAE_POST_STITCH_CUTE", "").strip().lower()
    return raw_flag in ("1", "true", "yes", "on")


def warmup_vae_post_stitch_cute(device: torch.device, *, force: bool = False) -> None:
    """Pre-compile CuTe-DSL post-stitch kernels only when explicitly opted in (or ``force=True``)."""
    if not force and not vae_post_stitch_cute_enabled():
        return
    if not vae_post_stitch_cute_available():
        return
    try:
        _warmup_vae_post_stitch_cute_kernel(device, force=force)
    except TypeError:
        _warmup_vae_post_stitch_cute_kernel(device)


@contextmanager
def vae_rmsnorm_mode_context(mode: str | None) -> Iterator[None]:
    """Temporarily override the Video VAE RMSNorm mode (e.g. ``"nonpers_w8"`` or ``"cute_v8_1warp"``)."""
    normalized = None if mode is None else mode.strip().lower()
    token = _VAE_RMSNORM_MODE.set(normalized)
    try:
        yield
    finally:
        _VAE_RMSNORM_MODE.reset(token)


def _env_vae_attention_backend() -> str | None:
    raw = os.environ.get("TRTLLM_H3_VAE_ATTN_BACKEND")
    if raw is None:
        return None
    normalized = raw.strip().lower()
    return normalized or None


def vae_attention_backend_name() -> str:
    """Return the active Video VAE D=64 attention backend (``kf_d64_cute`` default, ``fa4`` fallback)."""
    override = _VAE_ATTENTION_BACKEND.get()
    if override is not None:
        return override
    env_override = _env_vae_attention_backend()
    if env_override is not None:
        return env_override
    if vae_sdpa_kf_available():
        return "kf_d64_cute"
    if vae_attention_available(backend="fa4"):
        return "fa4"
    return _fa4_vae_attention_backend_name()


@contextmanager
def vae_attention_backend_context(backend: str | None) -> Iterator[None]:
    """Temporarily override the Video VAE attention backend (e.g. ``"fa4"``) for tests."""
    normalized = None if backend is None else backend.strip().lower()
    token = _VAE_ATTENTION_BACKEND.set(normalized)
    try:
        yield
    finally:
        _VAE_ATTENTION_BACKEND.reset(token)


def cleanup_vae_attention_caches() -> None:
    """Release cached Video VAE attention state across CuTe-DSL and FlashAttention-4 backends."""
    cleanup_vae_sdpa_kf_caches()
    _cleanup_fa4_vae_attention_caches()


class H3VaeAttentionKfD64(OpWrapper):
    """Lossless FP16 SM100 CuTe-DSL Video VAE D=64 NHD self-attention (CUDA-graph safe)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT tile batch B=4, S=1797, H=32, D=64",
            dict(
                batch=4,
                seq=VAE_QKV_SEQ_LEN,
                heads=KF_VAE_SDPA_HEADS,
                dim=KF_VAE_SDPA_HEAD_DIM,
            ),
        ),
        Cell(
            "Video VAE N=4 asymmetric wave B=50, S=1797, H=32, D=64",
            dict(
                batch=50,
                seq=VAE_QKV_SEQ_LEN,
                heads=KF_VAE_SDPA_HEADS,
                dim=KF_VAE_SDPA_HEAD_DIM,
            ),
        ),
    )

    def available(self) -> bool:
        return vae_sdpa_kf_available()

    def can_use(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
        """Check SM100+ CuTe-DSL Video VAE D=64 attention preconditions."""
        if (
            not self.available()
            or not q.is_cuda
            or k.device != q.device
            or v.device != q.device
            or q.dtype != torch.float16
            or k.dtype != torch.float16
            or v.dtype != torch.float16
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[0] < 1
            or q.shape[1] < 1
            or q.shape[1] > KF_VAE_SDPA_MAX_SEQ_LEN
            or q.shape[2] != KF_VAE_SDPA_HEADS
            or q.shape[3] != KF_VAE_SDPA_HEAD_DIM
        ):
            return False
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return False
        return True

    def warmup(
        self,
        device: torch.device,
        batch: int,
        seq: int = VAE_QKV_SEQ_LEN,
    ) -> None:
        """Pre-compile the CuTe executable for ``(batch, seq)`` outside CUDA graph capture."""
        warmup_vae_sdpa_kf_d64(device, batch, seq)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return vae_sdpa_kf_d64_cute(q, k, v)

    def reference(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        return out.transpose(1, 2).to(q.dtype).contiguous()

    def is_valid(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        assert q.is_cuda and k.device == q.device and v.device == q.device
        assert q.dtype == torch.float16 and k.dtype == torch.float16 and v.dtype == torch.float16
        assert q.ndim == 4 and k.shape == q.shape and v.shape == q.shape
        assert 1 <= q.shape[1] <= KF_VAE_SDPA_MAX_SEQ_LEN
        assert q.shape[2] == KF_VAE_SDPA_HEADS and q.shape[3] == KF_VAE_SDPA_HEAD_DIM


class H3VaeAttention(OpWrapper):
    """Lossless FP16 SM100 Video VAE self-attention (CuTe-DSL D=64 default, FA4 fallback)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT tile batch B=4, S=1797, H=32, D=64",
            dict(
                batch=4,
                seq=VAE_QKV_SEQ_LEN,
                heads=KF_VAE_SDPA_HEADS,
                dim=KF_VAE_SDPA_HEAD_DIM,
            ),
        ),
        Cell(
            "Video VAE N=4 asymmetric wave B=50, S=1797, H=32, D=64",
            dict(
                batch=50,
                seq=VAE_QKV_SEQ_LEN,
                heads=KF_VAE_SDPA_HEADS,
                dim=KF_VAE_SDPA_HEAD_DIM,
            ),
        ),
    )

    def _resolve_backend(self, backend: str | None) -> str | None:
        if backend is not None:
            return backend.strip().lower()
        override = _VAE_ATTENTION_BACKEND.get()
        if override is not None:
            return override
        return _env_vae_attention_backend()

    def warmup(
        self,
        device: torch.device,
        batch: int,
        seq: int = VAE_QKV_SEQ_LEN,
        *,
        backend: str | None = None,
    ) -> None:
        """Pre-compile the active Video VAE attention kernel outside CUDA graph capture."""
        selected = self._resolve_backend(backend)
        if selected == "kf_d64_cute" or (selected is None and vae_sdpa_kf_available()):
            h3_vae_attention_kf_d64.warmup(device, batch, seq)

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> bool:
        selected = self._resolve_backend(backend)
        if selected == "kf_d64_cute":
            return h3_vae_attention_kf_d64.can_use(q, k, v)
        if selected is None and h3_vae_attention_kf_d64.can_use(q, k, v):
            return True
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return False
        fa4_target = "fa4" if selected is None else selected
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
            and vae_attention_available(q.device, backend=fa4_target)
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        backend: str | None = None,
    ) -> torch.Tensor:
        selected = self._resolve_backend(backend)
        if selected == "kf_d64_cute":
            if h3_vae_attention_kf_d64.can_use(q, k, v):
                return h3_vae_attention_kf_d64(q, k, v)
            raise ValueError(
                "MiniMax-H3 CuTe-DSL Video VAE D=64 attention is unavailable for these inputs."
            )
        if selected is None and h3_vae_attention_kf_d64.can_use(q, k, v):
            return h3_vae_attention_kf_d64(q, k, v)
        fa4_target = "fa4" if selected is None else selected
        return apply_vae_attention_fp16(q, k, v, backend=fa4_target)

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
    """High-MBU 8-warp (1 row/CTA) fused ``x + a * scale`` + FP16 RMSNorm for Video VAE ViT blocks."""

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
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and a.device == x.device
            and a.shape == x.shape
            and a.dtype in (torch.float32, torch.float16, torch.bfloat16)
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
        mode = vae_rmsnorm_mode_name()
        if mode == "cute_v8_2warp" and can_use_vae_scale_res_rmsnorm_cute_static(
            x, a, scale, weight, eps
        ):
            return vae_scale_res_rmsnorm_cute(x, a, scale, weight, eps)
        if mode == "cute_v8_1warp" and can_use_vae_scale_res_rmsnorm_cute_static(
            x, a, scale, weight, eps
        ):
            return vae_scale_res_rmsnorm_cute_with_mode(x, a, scale, weight, eps, impl="1warp")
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
        if (
            vae_post_stitch_cute_enabled()
            and vae_post_stitch_cute_available()
            and apply_vae_stitch_boxes_to_uint8_cute is not None
        ):
            return apply_vae_stitch_boxes_to_uint8_cute(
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
            )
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


class H3VaePrologueCatRmsNorm(OpWrapper):
    """Fused Video VAE Block-0 prologue: ``cat([proj_in, reg_tokens, cls_zero])`` + FP16 RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT prologue B=12, P=1792, R=4, D=2048", dict(batch=12, patches=1792, reg=4)
        ),
    )

    def can_use(
        self,
        proj_in_out: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> bool:
        return can_use_vae_prologue_cat_rmsnorm_cute_static(proj_in_out, reg_tokens, weight, eps)

    def __call__(
        self,
        proj_in_out: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_bf16_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return vae_prologue_cat_rmsnorm_cute(
            proj_in_out, reg_tokens, weight, eps, use_bf16_residual
        )

    def reference(
        self,
        proj_in_out: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_bf16_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = proj_in_out.shape[0]
        reg_exp = reg_tokens.expand(batch_size, -1, -1)
        cls_zero = torch.zeros_like(proj_in_out[:, :1, :])
        x_full = torch.cat([proj_in_out, reg_exp, cls_zero], dim=1)
        out_res_dtype = torch.bfloat16 if use_bf16_residual else torch.float32
        x_res = x_full.to(out_res_dtype)
        xf = x_res.float()
        norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            torch.float16
        )
        return x_res, norm

    def is_valid(
        self,
        proj_in_out: torch.Tensor,
        reg_tokens: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_bf16_residual: bool = False,
    ) -> None:
        del use_bf16_residual
        assert proj_in_out.is_cuda and proj_in_out.ndim == 3
        assert (
            reg_tokens.is_cuda
            and reg_tokens.ndim == 3
            and reg_tokens.shape[2] == proj_in_out.shape[2]
        )
        assert weight.is_cuda and weight.ndim == 1 and weight.shape[0] == proj_in_out.shape[2]
        assert eps > 0


class H3VaeScaleResLayerNorm(OpWrapper):
    """Fused Video VAE Block-35 epilogue: ``(x + a * scale)[:, :N]`` + LayerNorm -> FP16."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT epilogue B=12, T=1797, N=1792, D=2048",
            dict(batch=12, total=1797, keep=1792),
        ),
    )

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
        return can_use_vae_scale_res_layernorm_cute_static(
            x, a, scale, weight, bias, eps, num_patches
        )

    def __call__(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        num_patches: int,
    ) -> torch.Tensor:
        return vae_scale_res_layernorm_fp16_cute(x, a, scale, weight, bias, eps, num_patches)

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        num_patches: int,
    ) -> torch.Tensor:
        y = x[:, :num_patches, :].float() + a[:, :num_patches, :].float() * scale.float()
        return F.layer_norm(
            y,
            (y.shape[-1],),
            weight=weight.float() if weight is not None else None,
            bias=bias.float() if bias is not None else None,
            eps=float(eps),
        ).to(torch.float16)

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        num_patches: int,
    ) -> None:
        assert x.is_cuda and a.is_cuda and x.shape == a.shape and x.ndim == 3
        assert scale.is_cuda and scale.ndim == 1 and scale.shape[0] == x.shape[-1]
        assert 0 < int(num_patches) <= int(x.shape[1]) and eps > 0
        assert (weight is None) == (bias is None)


class H3VaeUnpatchifyFp16(OpWrapper):
    """256-bit destination-coalesced Video VAE 3D unpatchify ``[B, F*H*W, C*pt*ph*16] -> [B, C, T, H*ph, W*16]``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT unpatchify B=12, F=7, H=16, W=16, pw=16", dict(batch=12, f=7, h=16, w=16)
        ),
    )

    def can_use(self, x: torch.Tensor, patch_size_w: int) -> bool:
        return can_use_vae_unpatchify_fp16_cute_static(x, patch_size_w)

    def __call__(
        self,
        x: torch.Tensor,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size_h: int,
        patch_size_w: int,
        t_start: int = 0,
        t_count: int | None = None,
    ) -> torch.Tensor:
        eff_t = int(num_frames * patch_size_t) if t_count is None else int(t_count)
        return vae_unpatchify_fp16_cute(
            x,
            int(num_frames),
            int(height),
            int(width),
            int(out_channels),
            int(patch_size_t),
            int(patch_size_h),
            int(patch_size_w),
            int(t_start),
            eff_t,
        )

    def reference(
        self,
        x: torch.Tensor,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size_h: int,
        patch_size_w: int,
        t_start: int = 0,
        t_count: int | None = None,
    ) -> torch.Tensor:
        eff_t = int(num_frames * patch_size_t) if t_count is None else int(t_count)
        batch_size = x.shape[0]
        y = (
            x.view(
                batch_size,
                num_frames,
                height,
                width,
                out_channels,
                patch_size_t,
                patch_size_h,
                patch_size_w,
            )
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(
                batch_size,
                out_channels,
                num_frames * patch_size_t,
                height * patch_size_h,
                width * patch_size_w,
            )
        )
        return y[:, :, t_start : t_start + eff_t].contiguous()

    def is_valid(
        self,
        x: torch.Tensor,
        num_frames: int,
        height: int,
        width: int,
        out_channels: int,
        patch_size_t: int,
        patch_size_h: int,
        patch_size_w: int,
        t_start: int = 0,
        t_count: int | None = None,
    ) -> None:
        eff_t = int(num_frames * patch_size_t) if t_count is None else int(t_count)
        assert x.is_cuda and x.dtype == torch.float16
        assert int(patch_size_w) == 16
        assert 0 <= int(t_start) and int(t_start) + eff_t <= int(num_frames * patch_size_t)


h3_vae_qkv_qk_rope = H3VaeQkvQkRope()
h3_vae_qk_norm_rope = H3VaeQkNormRope()
h3_vae_scale_res_rmsnorm = H3VaeScaleResRmsNorm()
h3_vae_scale_res_rmsnorm_fast = H3VaeScaleResRmsNormFast()
h3_vae_scale_res_add = H3VaeScaleResAdd()
h3_vae_rmsnorm = H3VaeRmsNorm()
h3_vae_prologue_cat_rmsnorm = H3VaePrologueCatRmsNorm()
h3_vae_scale_res_layernorm = H3VaeScaleResLayerNorm()
h3_vae_unpatchify_fp16 = H3VaeUnpatchifyFp16()
h3_vae_swiglu = H3VaeSwiGLU()
h3_vae_gate_up_swiglu = H3VaeGateUpSwiGLU()
h3_vae_stitch_boxes = H3VaeStitchBoxes()
h3_vae_stitch_boxes_to_uint8 = H3VaeStitchBoxesToUint8()
h3_vae_video_to_uint8 = H3VaeVideoToUint8()
h3_vae_attention_kf_d64 = H3VaeAttentionKfD64()
h3_vae_attention = H3VaeAttention()
h3_audio_activation1d_snake_beta = H3AudioActivation1dSnakeBeta()

_VAE_AFTER_FIRST_BLOCK_CB: ContextVar[Callable[[], None] | None] = ContextVar(
    "_VAE_AFTER_FIRST_BLOCK_CB", default=None
)


@contextmanager
def vae_after_first_block_callback(cb: Callable[[], None] | None) -> Iterator[None]:
    """Run a one-shot callback immediately after Video VAE transformer block 0 is enqueued."""
    if cb is None:
        token = _VAE_AFTER_FIRST_BLOCK_CB.set(None)
    else:
        fired = False

        def _once() -> None:
            nonlocal fired
            if fired:
                return
            fired = True
            cb()

        token = _VAE_AFTER_FIRST_BLOCK_CB.set(_once)
    try:
        yield
    finally:
        _VAE_AFTER_FIRST_BLOCK_CB.reset(token)


def get_vae_after_first_block_callback() -> Callable[[], None] | None:
    return _VAE_AFTER_FIRST_BLOCK_CB.get()


__all__ = [
    "H3AudioActivation1dSnakeBeta",
    "H3VaeAttention",
    "H3VaeAttentionKfD64",
    "H3VaeGateUpSwiGLU",
    "H3VaePrologueCatRmsNorm",
    "H3VaeQkNormRope",
    "H3VaeQkvQkRope",
    "H3VaeRmsNorm",
    "H3VaeScaleResAdd",
    "H3VaeScaleResLayerNorm",
    "H3VaeScaleResRmsNorm",
    "H3VaeScaleResRmsNormFast",
    "H3VaeStitchBoxes",
    "H3VaeStitchBoxesToUint8",
    "H3VaeSwiGLU",
    "H3VaeUnpatchifyFp16",
    "H3VaeVideoToUint8",
    "h3_audio_activation1d_snake_beta",
    "h3_vae_attention",
    "h3_vae_attention_kf_d64",
    "h3_vae_gate_up_swiglu",
    "h3_vae_prologue_cat_rmsnorm",
    "h3_vae_qk_norm_rope",
    "h3_vae_qkv_qk_rope",
    "h3_vae_rmsnorm",
    "h3_vae_scale_res_add",
    "h3_vae_scale_res_layernorm",
    "h3_vae_scale_res_rmsnorm",
    "h3_vae_scale_res_rmsnorm_fast",
    "h3_vae_stitch_boxes",
    "h3_vae_stitch_boxes_to_uint8",
    "h3_vae_swiglu",
    "h3_vae_unpatchify_fp16",
    "h3_vae_video_to_uint8",
    "apply_vae_p2p_allgather_cute",
    "apply_vae_p2p_stitch_boxes_to_uint8_cute",
    "apply_vae_stitch_boxes_to_uint8_cute",
    "build_p2p_tile_luts",
    "cleanup_vae_attention_caches",
    "cleanup_vae_post_p2p_caches",
    "cleanup_vae_rmsnorm_cute_caches",
    "get_vae_after_first_block_callback",
    "get_vae_post_p2p_workspace",
    "is_vae_fast_decode_active",
    "resolve_vae_post_mode",
    "vae_after_first_block_callback",
    "vae_attention_backend_context",
    "vae_attention_backend_name",
    "vae_bf16_residual_enabled",
    "vae_decoder_fusion_enabled",
    "vae_fast_decode_context",
    "vae_post_stitch_cute_available",
    "vae_post_stitch_cute_enabled",
    "vae_rmsnorm_cute_available",
    "vae_rmsnorm_mode_context",
    "vae_rmsnorm_mode_name",
    "warmup_vae_post_stitch_cute",
    "warmup_vae_rmsnorm_cute",
]
