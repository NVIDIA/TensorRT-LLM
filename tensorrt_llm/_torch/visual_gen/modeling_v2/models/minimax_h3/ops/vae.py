# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Video VAE op wrappers."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..kernels.fused_vae import (
    apply_vae_qk_norm_rope_fp16,
    apply_vae_rmsnorm_fp16,
    apply_vae_scale_resid_add,
    apply_vae_scale_resid_rmsnorm_fp16,
    apply_vae_swiglu_fp16,
)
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

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (Cell("Video VAE tile batch B=4, S=1797, D=2048", dict(batch=4)),)

    def available(self, device: torch.device | None = None) -> bool:
        return vae_qkv_qk_rope_cute_available(device)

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
            or not self.available(hidden_states.device)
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

    ARCHS = frozenset({Arch.SM_100})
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

    ARCHS = frozenset({Arch.SM_100})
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

    ARCHS = frozenset({Arch.SM_100})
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
    """FP16-output RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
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

    ARCHS = frozenset({Arch.SM_100})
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


h3_vae_qkv_qk_rope = H3VaeQkvQkRope()
h3_vae_qk_norm_rope = H3VaeQkNormRope()
h3_vae_scale_res_rmsnorm = H3VaeScaleResRmsNorm()
h3_vae_scale_res_add = H3VaeScaleResAdd()
h3_vae_rmsnorm = H3VaeRmsNorm()
h3_vae_swiglu = H3VaeSwiGLU()

__all__ = [
    "H3VaeQkNormRope",
    "H3VaeQkvQkRope",
    "H3VaeRmsNorm",
    "H3VaeScaleResAdd",
    "H3VaeScaleResRmsNorm",
    "H3VaeSwiGLU",
    "h3_vae_qk_norm_rope",
    "h3_vae_qkv_qk_rope",
    "h3_vae_rmsnorm",
    "h3_vae_scale_res_add",
    "h3_vae_scale_res_rmsnorm",
    "h3_vae_swiglu",
]
