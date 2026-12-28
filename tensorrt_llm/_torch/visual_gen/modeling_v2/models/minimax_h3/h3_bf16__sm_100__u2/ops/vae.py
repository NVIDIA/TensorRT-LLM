# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Video VAE op wrappers (FP16 & native BF16; FA4, cuDNN, FlashInfer, CuTe-DSL)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._utils import get_sm_version

from ..kernels.fused_vae import (
    apply_vae_attn_cute,
    apply_vae_attn_cute_2cta,
    apply_vae_cudnn_sdpa,
    apply_vae_flashinfer,
    apply_vae_qk_norm_rope,
    apply_vae_qk_norm_rope_fp16,
    apply_vae_rmsnorm_bf16,
    apply_vae_rmsnorm_fp16,
    apply_vae_scale_resid_add,
    apply_vae_scale_resid_rmsnorm_bf16,
    apply_vae_scale_resid_rmsnorm_fp16,
    apply_vae_swiglu_fp16,
    vae_attn_cute_2cta_available,
    vae_attn_cute_available,
    vae_flashinfer_available,
)
from ..kernels.vae_attn_persistent_cute import (
    apply_vae_attn_persistent_cute,
    vae_attn_persistent_cute_available,
)
from ..kernels.vae_qkv_qk_rope_cute import (
    VAE_Q_SCALE_LOG2,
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

_FA4_CACHE: tuple[bool, object, object] = (False, None, None)


def _get_catalog_fa4():
    global _FA4_CACHE
    loaded, fa4_mod, cat_fa4 = _FA4_CACHE
    if not loaded:
        try:
            from .....catalog.attention import flash_attention_4 as fa4_mod
            from .....catalog.attention.flash_attention_4 import flash_attention_4 as cat_fa4
        except (AttributeError, ImportError, OSError):
            fa4_mod = None
            cat_fa4 = None
        _FA4_CACHE = (True, fa4_mod, cat_fa4)
    return fa4_mod, cat_fa4


def _apply_vae_qk_norm_rope_ref(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference weightless per-head FP32 RMSNorm + partial 48/64 split-half RoPE -> ``t.dtype``."""
    out_dtype = t.dtype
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
    return torch.cat((rot, t_pass), dim=-1).to(out_dtype)


class H3VaeQkvQkRope(OpWrapper):
    """Fused FP16/BF16 Video VAE QKV projection + bias + QK RMSNorm + partial 48/64 RoPE (SM100+)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE tile batch B=4, S=1797, D=2048", dict(batch=4)),)

    def available(self) -> bool:
        return vae_qkv_qk_rope_cute_available()

    def supports_module(self, attn) -> bool:
        """Check load-invariant Video VAE attention module preconditions once at load time."""
        to_qkv = getattr(attn, "to_qkv", None)
        if not self.available() or to_qkv is None or to_qkv.bias is None:
            return False
        w_dtype = to_qkv.weight.dtype
        return (
            attn.heads == VAE_QKV_NUM_HEADS
            and attn.dim_head == VAE_QKV_HEAD_DIM
            and w_dtype in (torch.float16, torch.bfloat16)
            and to_qkv.bias.dtype == w_dtype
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
            or hidden_states.dtype not in (torch.float16, torch.bfloat16)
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
        *,
        prescale_q_log2: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return vae_qkv_qk_rope_cute(x, weight, bias, cos, sin, prescale_q_log2=prescale_q_log2)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        prescale_q_log2: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            qkv = F.linear(x.float(), weight.float(), bias.float()).to(x.dtype)
        hd = VAE_QKV_NUM_HEADS * VAE_QKV_HEAD_DIM
        q = qkv[..., :hd].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        k = qkv[..., hd : 2 * hd].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        v = qkv[..., 2 * hd :].unflatten(2, (VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM))
        q_out = _apply_vae_qk_norm_rope_ref(q, cos, sin, VAE_QKV_EPS)
        if prescale_q_log2:
            q_out = (q_out.float() * VAE_Q_SCALE_LOG2).to(x.dtype)
        return (
            q_out,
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
        *,
        prescale_q_log2: bool = False,
    ) -> None:
        del prescale_q_log2
        assert x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and x.ndim == 3
        assert x.shape[1] == VAE_QKV_SEQ_LEN and x.shape[2] == VAE_QKV_HIDDEN_DIM
        assert weight.shape == (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM) and weight.dtype == x.dtype
        assert bias.shape == (VAE_QKV_QKV_DIM,) and bias.dtype == x.dtype
        assert cos.shape == (x.shape[0], VAE_QKV_SEQ_LEN, VAE_QKV_ROTARY_DIM)
        assert sin.shape == cos.shape and cos.dtype == torch.float32 and sin.dtype == torch.float32


class H3VaeQkNormRope(OpWrapper):
    """Per-head weightless QK RMSNorm + partial 48/64 split-half RoPE from packed FP16/BF16 QKV."""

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
        if qkv.dtype == torch.bfloat16:
            return apply_vae_qk_norm_rope(qkv, cos, sin, eps, num_heads, head_dim)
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
        assert qkv.is_cuda and qkv.dtype in (torch.float16, torch.bfloat16) and qkv.ndim == 3
        assert head_dim == VAE_QKV_HEAD_DIM and num_heads >= 1
        assert qkv.shape[2] >= 2 * num_heads * head_dim and eps > 0
        assert cos.device == qkv.device and sin.device == qkv.device
        assert cos.shape[-1] == VAE_QKV_ROTARY_DIM and sin.shape == cos.shape


class H3VaeScaleResRmsNorm(OpWrapper):
    """Fused FP32 residual ``x + a * scale`` + FP16/BF16-output RMSNorm for Video VAE ViT blocks."""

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
        *,
        out_dtype: torch.dtype = torch.float16,
        use_cute_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if out_dtype == torch.bfloat16:
            return apply_vae_scale_resid_rmsnorm_bf16(
                x, a, scale, weight, eps, use_cute_norm=use_cute_norm
            )
        return apply_vae_scale_resid_rmsnorm_fp16(
            x, a, scale, weight, eps, use_cute_norm=use_cute_norm
        )

    def reference(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float16,
        use_cute_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_cute_norm
        x1 = x.float() + a.float() * scale.float()
        norm = (x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            out_dtype
        )
        return x1.to(x.dtype), norm

    def is_valid(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        scale: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float16,
        use_cute_norm: bool = False,
    ) -> None:
        del use_cute_norm
        assert out_dtype in (torch.float16, torch.bfloat16)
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
        assert x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        assert a.device == x.device and a.shape == x.shape
        assert scale.device == x.device and scale.ndim == 1 and scale.shape[0] == x.shape[-1]


class H3VaeRmsNorm(OpWrapper):
    """FP16/BF16-output RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        if out_dtype == torch.bfloat16:
            return apply_vae_rmsnorm_bf16(x, weight, eps)
        return apply_vae_rmsnorm_fp16(x, weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(
            out_dtype
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float16,
    ) -> None:
        assert out_dtype in (torch.float16, torch.bfloat16)
        assert x.is_cuda and weight.ndim == 1 and weight.shape[0] == x.shape[-1] and eps > 0


class H3VaeSwiGLU(OpWrapper):
    """Vectorized FP16/BF16 diffusers SwiGLU ``a * silu(gate)`` where ``a, gate = y.chunk(2, -1)``."""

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
        return (a * F.silu(gate)).to(y.dtype)

    def is_valid(self, y: torch.Tensor) -> None:
        assert (
            y.is_cuda
            and y.dtype in (torch.float16, torch.bfloat16)
            and y.shape[-1] % 2 == 0
            and y.shape[-1] > 0
        )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_fa4_u2",
    mutates_args=(),
    device_types="cuda",
)
def _vae_fa4_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Opaque SM100 FlashAttention-4 dense BSHD attention for torch.compile-clean VAE blocks."""
    _, cat_fa4 = _get_catalog_fa4()
    if cat_fa4 is None:
        raise RuntimeError("FlashAttention-4 catalog op is unavailable")
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()
    out, _ = cat_fa4(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=False,
        seqused_k=None,
    )
    return out


@_vae_fa4_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    del k, v, softmax_scale
    return torch.empty_like(q)


class H3VaeCudnnSdpa(OpWrapper):
    """cuDNN SDPA dense BSHD attention wrapper (FP16 & BF16)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = ()

    def available(self) -> bool:
        return torch.cuda.is_available() and torch.backends.cuda.cudnn_sdp_enabled()

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        enabled: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        backend: object = None,
        parallel_config: object = None,
        causal: bool = False,
    ) -> bool:
        if enabled is None:
            if not self.available():
                return False
        elif not enabled:
            return False
        if attn_mask is not None or backend is not None or parallel_config is not None or causal:
            return False
        return (
            q.is_cuda
            and k.is_cuda
            and v.is_cuda
            and q.device == k.device == v.device
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.dtype == k.dtype == v.dtype
            and q.ndim == 4
            and k.ndim == 4
            and v.ndim == 4
            and q.shape[0] > 0
            and q.shape[1] > 0
            and k.shape[1] > 0
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        return apply_vae_cudnn_sdpa(q, k, v, softmax_scale=softmax_scale)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        qh = q.transpose(1, 2).float()
        kh = k.transpose(1, 2).float()
        vh = v.transpose(1, 2).float()
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
        )
        return out.transpose(1, 2).contiguous().to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> None:
        del softmax_scale
        assert q.is_cuda and k.device == q.device and v.device == q.device
        assert q.dtype in (torch.float16, torch.bfloat16) and q.dtype == k.dtype == v.dtype
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        assert q.shape[0] == k.shape[0] == v.shape[0] and k.shape[1] == v.shape[1]
        assert q.shape[3] == k.shape[3] == v.shape[3] and q.shape[3] in (64, 128)


class H3VaeFlashInfer(OpWrapper):
    """FlashInfer dense BSHD attention wrapper (FP16 & BF16)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = ()

    def available(self) -> bool:
        return vae_flashinfer_available()

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        enabled: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        backend: object = None,
        parallel_config: object = None,
        causal: bool = False,
    ) -> bool:
        if enabled is None:
            if not self.available():
                return False
        elif not enabled:
            return False
        if attn_mask is not None or backend is not None or parallel_config is not None or causal:
            return False
        return (
            q.is_cuda
            and k.is_cuda
            and v.is_cuda
            and q.device == k.device == v.device
            and q.dtype in (torch.float16, torch.bfloat16)
            and q.dtype == k.dtype == v.dtype
            and q.ndim == 4
            and k.ndim == 4
            and v.ndim == 4
            and q.shape[0] == k.shape[0] == v.shape[0]
            and k.shape[1] == v.shape[1]
            and q.shape[3] == k.shape[3] == v.shape[3]
            and q.shape[3] in (64, 128)
            and q.shape[0] > 0
            and q.shape[1] > 0
            and k.shape[1] > 0
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
        backend: str | None = None,
    ) -> torch.Tensor:
        return apply_vae_flashinfer(q, k, v, softmax_scale=softmax_scale, backend=backend)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
        backend: str | None = None,
    ) -> torch.Tensor:
        del backend
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        qh = q.transpose(1, 2).float()
        kh = k.transpose(1, 2).float()
        vh = v.transpose(1, 2).float()
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
        )
        return out.transpose(1, 2).contiguous().to(q.dtype)


class H3VaeFlashAttention4(OpWrapper):
    """SM100 FlashAttention-4 (1CTA) dense BSHD attention for MiniMax-H3 Video VAE blocks."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "Video VAE tile batch B=14, S=1797, H=32, D=64 FP16",
            dict(
                batch=14,
                seq_len=VAE_QKV_SEQ_LEN,
                num_heads=VAE_QKV_NUM_HEADS,
                head_dim=VAE_QKV_HEAD_DIM,
            ),
        ),
        Cell(
            "Video VAE small batch B=2, S=133, H=16, D=64 FP16",
            dict(batch=2, seq_len=133, num_heads=16, head_dim=64),
        ),
    )

    def available(self) -> bool:
        fa4_mod, cat_fa4 = _get_catalog_fa4()
        return (
            cat_fa4 is not None
            and fa4_mod is not None
            and getattr(fa4_mod, "_flash_attn_fwd", None) is not None
            and torch.cuda.is_available()
            and get_sm_version() == 100
        )

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        enabled: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        backend: object = None,
        parallel_config: object = None,
        causal: bool = False,
    ) -> bool:
        """Centralized eligibility check for Video VAE SM100 FlashAttention-4."""
        if enabled is None:
            if not self.available():
                return False
        elif not enabled:
            return False
        if attn_mask is not None or backend is not None or parallel_config is not None or causal:
            return False
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            return False
        if not (q.device == k.device == v.device):
            return False
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            return False
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
            return False
        if k.shape[1] != v.shape[1] or q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
            return False
        if q.shape[3] not in (64, 128):
            return False
        if k.shape[2] != v.shape[2] or k.shape[2] <= 0 or q.shape[2] % k.shape[2] != 0:
            return False
        return q.shape[0] > 0 and q.shape[1] > 0 and k.shape[1] > 0

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        return _vae_fa4_op(q, k, v, scale)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        qh = q.transpose(1, 2).float()
        kh = k.transpose(1, 2).float()
        vh = v.transpose(1, 2).float()
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
        )
        return out.transpose(1, 2).contiguous().to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
    ) -> None:
        del softmax_scale
        assert q.is_cuda and k.device == q.device and v.device == q.device
        assert q.dtype in (torch.float16, torch.bfloat16) and q.dtype == k.dtype == v.dtype
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        assert q.shape[0] == k.shape[0] == v.shape[0] and k.shape[1] == v.shape[1]
        assert q.shape[3] == k.shape[3] == v.shape[3] and q.shape[3] in (64, 128)


class H3VaeAttnCute(OpWrapper):
    """SM100 CuTe-DSL D=64 dense BSHD attention (1-CTA / 2-CTA, online / bounded-QK, hybrid FMA+SFU)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE tile batch B=14, S=1797, H=32, D=64 BF16",
            dict(
                batch=14,
                seq_len=VAE_QKV_SEQ_LEN,
                num_heads=VAE_QKV_NUM_HEADS,
                head_dim=VAE_QKV_HEAD_DIM,
            ),
        ),
    )

    def available(self) -> bool:
        return (
            vae_attn_persistent_cute_available()
            or vae_attn_cute_available()
            or vae_attn_cute_2cta_available()
        )

    def persistent_available(self) -> bool:
        return vae_attn_persistent_cute_available()

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        enabled: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        backend: object = None,
        parallel_config: object = None,
        causal: bool = False,
    ) -> bool:
        if enabled is None:
            if not self.available():
                return False
        elif not enabled:
            return False
        if attn_mask is not None or backend is not None or parallel_config is not None or causal:
            return False
        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            return False
        if not (q.device == k.device == v.device):
            return False
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
        ):
            return False
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False
        if q.shape != k.shape or q.shape != v.shape:
            return False
        return (
            q.shape[0] > 0 and q.shape[1] > 0 and q.shape[2] > 0 and q.shape[3] == VAE_QKV_HEAD_DIM
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
        two_cta: bool = False,
        bounded_qk: bool = False,
        fma_pairs: int = 4,
        legacy_2cta: bool = False,
        persistent: bool = False,
        poly_mode: str = "v2_deg2",
        prescaled_q: bool = False,
    ) -> torch.Tensor:
        if persistent and not two_cta and not legacy_2cta and vae_attn_persistent_cute_available():
            return apply_vae_attn_persistent_cute(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                persistent=True,
                poly_mode=poly_mode,
                fma_pairs=fma_pairs,
                prescaled_q=prescaled_q,
                skip_oob_warps=True,
            )
        eff_scale = math.log(2.0) if prescaled_q else softmax_scale
        if legacy_2cta:
            return apply_vae_attn_cute_2cta(q, k, v, softmax_scale=eff_scale)
        return apply_vae_attn_cute(
            q,
            k,
            v,
            softmax_scale=eff_scale,
            two_cta=two_cta,
            bounded_qk=bounded_qk,
            fma_pairs=fma_pairs,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
        two_cta: bool = False,
        bounded_qk: bool = False,
        fma_pairs: int = 4,
        legacy_2cta: bool = False,
        persistent: bool = False,
        poly_mode: str = "v2_deg2",
        prescaled_q: bool = False,
    ) -> torch.Tensor:
        del two_cta, bounded_qk, fma_pairs, legacy_2cta, persistent, poly_mode
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        # Match _vae_cudnn_sdpa_fallback verbatim: when q was prescaled upstream by
        # softmax_scale * log2(e), multiplying by ln(2) restores exact softmax_scale dot products.
        eff_scale = math.log(2.0) if prescaled_q else float(scale)
        qh = q.transpose(1, 2).float()
        kh = k.transpose(1, 2).float()
        vh = v.transpose(1, 2).float()
        out = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=None, dropout_p=0.0, is_causal=False, scale=eff_scale
        )
        return out.transpose(1, 2).contiguous().to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        softmax_scale: float | None = None,
        two_cta: bool = False,
        bounded_qk: bool = False,
        fma_pairs: int = 4,
        legacy_2cta: bool = False,
        persistent: bool = False,
        poly_mode: str = "v2_deg2",
        prescaled_q: bool = False,
    ) -> None:
        del (
            softmax_scale,
            two_cta,
            bounded_qk,
            fma_pairs,
            legacy_2cta,
            persistent,
            poly_mode,
            prescaled_q,
        )
        assert q.is_cuda and k.device == q.device and v.device == q.device
        assert q.dtype in (torch.float16, torch.bfloat16) and q.dtype == k.dtype == v.dtype
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.shape[3] == VAE_QKV_HEAD_DIM


h3_vae_attn_cute = H3VaeAttnCute()
h3_vae_cudnn_sdpa = H3VaeCudnnSdpa()
h3_vae_flashinfer = H3VaeFlashInfer()
h3_vae_fa4 = H3VaeFlashAttention4()
h3_vae_qkv_qk_rope = H3VaeQkvQkRope()
h3_vae_qk_norm_rope = H3VaeQkNormRope()
h3_vae_scale_res_rmsnorm = H3VaeScaleResRmsNorm()
h3_vae_scale_res_add = H3VaeScaleResAdd()
h3_vae_rmsnorm = H3VaeRmsNorm()
h3_vae_swiglu = H3VaeSwiGLU()

__all__ = [
    "H3VaeAttnCute",
    "H3VaeCudnnSdpa",
    "H3VaeFlashAttention4",
    "H3VaeFlashInfer",
    "H3VaeQkNormRope",
    "H3VaeQkvQkRope",
    "H3VaeRmsNorm",
    "H3VaeScaleResAdd",
    "H3VaeScaleResRmsNorm",
    "H3VaeSwiGLU",
    "h3_vae_attn_cute",
    "h3_vae_cudnn_sdpa",
    "h3_vae_fa4",
    "h3_vae_flashinfer",
    "h3_vae_qk_norm_rope",
    "h3_vae_qkv_qk_rope",
    "h3_vae_rmsnorm",
    "h3_vae_scale_res_add",
    "h3_vae_scale_res_rmsnorm",
    "h3_vae_swiglu",
]
