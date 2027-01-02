# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Video VAE op wrappers for the SM100 fused decoder block and pixel post-processing."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.fused_vae import (
    apply_vae_qk_norm_rope_fp16,
    apply_vae_rmsnorm_fp16,
    apply_vae_scale_resid_add,
    apply_vae_scale_resid_rmsnorm_fp16,
    apply_vae_swiglu_fp16,
)
from ..kernels.vae_attn_cute import vae_attn_cute, vae_attn_cute_available
from ..kernels.vae_ffn_cute import (
    VAE_FFN_I_DIM,
    VAE_FFN_K_DIM,
    VAE_FFN_N_DIM,
    apply_vae_ffn_cute,
    vae_ffn_cute_available,
    vae_ffn_cute_shape_ok,
)
from ..kernels.vae_gemm_res_cute import (
    VAE_DOWN_PROJ_K_DIM,
    VAE_PROJ_N_DIM,
    VAE_TO_OUT_K_DIM,
    apply_vae_gemm_res_ss_cute,
    apply_vae_rmsnorm_rstd_fp16_cute,
    vae_gemm_res_cute_available,
    vae_gemm_res_cute_down_proj_shape_ok,
    vae_gemm_res_cute_shape_ok,
    vae_gemm_res_cute_to_out_shape_ok,
)
from ..kernels.vae_post_stitch_cute import apply_vae_pixel_to_uint8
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
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference weightless per-head FP32 RMSNorm + partial 48/64 split-half RoPE -> FP16."""
    tensor_fp32 = tensor.float()
    tensor_fp32 = tensor_fp32 * torch.rsqrt(tensor_fp32.pow(2).mean(-1, keepdim=True) + eps)
    t_rot, t_pass = tensor_fp32[..., :VAE_QKV_ROTARY_DIM], tensor_fp32[..., VAE_QKV_ROTARY_DIM:]
    half = VAE_QKV_ROTARY_DIM // 2
    if cos.ndim == 2:
        cos_b = cos.unsqueeze(0).unsqueeze(2).float()
        sin_b = sin.unsqueeze(0).unsqueeze(2).float()
    elif cos.ndim == 3:
        cos_b = cos.unsqueeze(2).float()
        sin_b = sin.unsqueeze(2).float()
    else:
        cos_b = cos.float()
        sin_b = sin.float()
    t_lo, t_hi = t_rot[..., :half], t_rot[..., half:]
    c_lo, c_hi = cos_b[..., :half], cos_b[..., half:]
    s_lo, s_hi = sin_b[..., :half], sin_b[..., half:]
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
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> bool:
        """Check per-call tensor preconditions for the fused Video VAE QKV+RoPE kernel."""
        if not enabled or rotary_emb is None:
            return False
        cos, sin = rotary_emb
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.float16
            or hidden_states.ndim != 3
            or hidden_states.shape[-1] != VAE_QKV_HIDDEN_DIM
            or hidden_states.shape[0] < 1
            or hidden_states.shape[1] < 1
            or weight_device != hidden_states.device
            or cos.device != hidden_states.device
            or sin.device != hidden_states.device
            or cos.ndim != 3
            or sin.ndim != 3
            or cos.dtype != torch.float32
            or sin.dtype != torch.float32
            or tuple(cos.shape)
            != (hidden_states.shape[0], hidden_states.shape[1], VAE_QKV_ROTARY_DIM)
            or tuple(sin.shape)
            != (hidden_states.shape[0], hidden_states.shape[1], VAE_QKV_ROTARY_DIM)
        ):
            return False
        if weight is not None and (
            weight.device != hidden_states.device
            or weight.dtype != torch.float16
            or tuple(weight.shape) != (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM)
        ):
            return False
        if bias is not None and (
            bias.device != hidden_states.device
            or bias.dtype != torch.float16
            or tuple(bias.shape) != (VAE_QKV_QKV_DIM,)
        ):
            return False
        grad_tensors = [hidden_states, cos, sin]
        if weight is not None:
            grad_tensors.append(weight)
        if bias is not None:
            grad_tensors.append(bias)
        if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in grad_tensors):
            return False
        return True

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
        batch_size, seq_len, _ = x.shape
        with true_fp32_matmul():
            qkv = F.linear(x.float(), weight.float(), bias.float()).to(torch.float16)
        q, k, v = qkv.chunk(3, dim=-1)
        q = _apply_vae_qk_norm_rope_ref(
            q.view(batch_size, seq_len, VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM),
            cos,
            sin,
            VAE_QKV_EPS,
        )
        k = _apply_vae_qk_norm_rope_ref(
            k.view(batch_size, seq_len, VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM),
            cos,
            sin,
            VAE_QKV_EPS,
        )
        v = v.view(batch_size, seq_len, VAE_QKV_NUM_HEADS, VAE_QKV_HEAD_DIM).contiguous()
        return q, k, v

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        assert x.is_cuda and x.dtype == torch.float16 and x.ndim == 3
        assert x.shape[0] >= 1 and x.shape[1] >= 1 and x.shape[2] == VAE_QKV_HIDDEN_DIM
        assert (
            weight.device == x.device
            and weight.shape == (VAE_QKV_QKV_DIM, VAE_QKV_HIDDEN_DIM)
            and weight.dtype == torch.float16
        )
        assert (
            bias.device == x.device
            and bias.shape == (VAE_QKV_QKV_DIM,)
            and bias.dtype == torch.float16
        )
        expected_rope = (x.shape[0], x.shape[1], VAE_QKV_ROTARY_DIM)
        assert (
            cos.device == x.device
            and cos.dtype == torch.float32
            and cos.ndim == 3
            and tuple(cos.shape) == expected_rope
        )
        assert (
            sin.device == x.device
            and sin.dtype == torch.float32
            and sin.ndim == 3
            and tuple(sin.shape) == expected_rope
        )


class H3VaeAttn(OpWrapper):
    """Zero-transpose BSHD SM100 FP16/BF16 D=64 Video VAE self-attention."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (Cell("Video VAE tile batch B=4, S=1797, H=32, D=64", dict(batch=4, seq=1797)),)

    def available(self) -> bool:
        return vae_attn_cute_available()

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return vae_attn_cute(q, k, v)

    def reference(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            attn_mask=None,
            is_causal=False,
        )
        return out.transpose(1, 2).to(q.dtype).contiguous()

    def is_valid(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        assert (
            q.is_cuda
            and k.device == q.device
            and v.device == q.device
            and q.ndim == 4
            and k.shape == q.shape
            and v.shape == q.shape
        )
        assert (
            q.dtype in (torch.float16, torch.bfloat16) and k.dtype == q.dtype and v.dtype == q.dtype
        )


class H3VaeFfnSwiGLU(OpWrapper):
    """SM100+ CuTe-DSL fused FP16 Video VAE FFN gate_up projection + SwiGLU."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT FFN gate_up+SwiGLU M=50316, K=2048, I=8192",
            dict(rows=4096, k_dim=VAE_FFN_K_DIM, i_dim=VAE_FFN_I_DIM),
        ),
    )

    def available(self) -> bool:
        return vae_ffn_cute_available()

    def shape_ok(
        self, weight_shape: tuple[int, ...], in_features: int, m_rows: int | None = None
    ) -> bool:
        return vae_ffn_cute_shape_ok(weight_shape, in_features, m_rows)

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gate_first: bool = False,
    ) -> torch.Tensor:
        return apply_vae_ffn_cute(x, weight, bias, gate_first=gate_first)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gate_first: bool = False,
    ) -> torch.Tensor:
        with true_fp32_matmul():
            proj = F.linear(
                x.float(),
                weight.float(),
                bias.float() if bias is not None else None,
            )
        first, second = proj.chunk(2, dim=-1)
        gate, up = (first, second) if gate_first else (second, first)
        return (up * F.silu(gate)).to(torch.float16)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        gate_first: bool = False,
    ) -> None:
        del gate_first
        assert x.is_cuda and x.dtype == torch.float16 and x.shape[-1] == VAE_FFN_K_DIM
        assert (
            weight.device == x.device
            and weight.shape == (VAE_FFN_N_DIM, VAE_FFN_K_DIM)
            and weight.dtype == torch.float16
        )
        if bias is not None:
            assert (
                bias.device == x.device
                and bias.shape == (VAE_FFN_N_DIM,)
                and bias.dtype in (torch.float16, torch.float32)
            )


class H3VaeGemmResNorm(OpWrapper):
    """SM100+ CuTe-DSL fused FP16 projection + bias + scaled residual + next RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE to_out GEMM+res+norm2 K=2048, N=2048",
            dict(rows=4096, k_dim=VAE_TO_OUT_K_DIM, n_dim=VAE_PROJ_N_DIM),
        ),
        Cell(
            "Video VAE down_proj GEMM+res+norm1 K=8192, N=2048",
            dict(rows=4096, k_dim=VAE_DOWN_PROJ_K_DIM, n_dim=VAE_PROJ_N_DIM),
        ),
    )

    def available(self) -> bool:
        return vae_gemm_res_cute_available()

    def shape_ok(self, in_features: int, out_features: int) -> bool:
        return vae_gemm_res_cute_shape_ok(in_features, out_features)

    def to_out_shape_ok(
        self, in_features: int, out_features: int, m_rows: int | None = None
    ) -> bool:
        return vae_gemm_res_cute_to_out_shape_ok(in_features, out_features, m_rows)

    def down_proj_shape_ok(
        self, in_features: int, out_features: int, m_rows: int | None = None
    ) -> bool:
        return vae_gemm_res_cute_down_proj_shape_ok(in_features, out_features, m_rows)

    def __call__(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, partial_ss = apply_vae_gemm_res_ss_cute(inp, weight, bias, scale, residual)
        normed = apply_vae_rmsnorm_rstd_fp16_cute(out, partial_ss, norm_weight, eps)
        return out, normed

    def reference(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            proj = F.linear(
                inp.float(),
                weight.float(),
                bias.float() if bias is not None else None,
            )
        out_fp32 = residual.float() + proj * scale.float()
        out = out_fp32.to(residual.dtype)
        rstd = torch.rsqrt(out.float().pow(2).mean(-1, keepdim=True) + eps)
        normed = (out.float() * rstd * norm_weight.float()).to(torch.float16)
        return out, normed

    def is_valid(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert inp.is_cuda and inp.dtype == torch.float16
        assert weight.is_cuda and weight.device == inp.device and weight.dtype == torch.float16
        assert (
            residual.device == inp.device
            and scale.device == inp.device
            and norm_weight.device == inp.device
        )
        assert self.shape_ok(weight.shape[1], weight.shape[0])
        assert inp.shape[-1] == weight.shape[1]
        assert residual.shape[:-1] == inp.shape[:-1] and residual.shape[-1] == weight.shape[0]
        assert scale.shape == (weight.shape[0],) and norm_weight.shape == (weight.shape[0],)
        assert eps > 0
        if bias is not None:
            assert bias.device == inp.device and bias.shape == (weight.shape[0],)


class H3VaeGemmResAdd(OpWrapper):
    """SM100+ CuTe-DSL fused FP16 projection + bias + scaled residual add (final block)."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE final down_proj GEMM+res K=8192, N=2048",
            dict(rows=4096, k_dim=VAE_DOWN_PROJ_K_DIM, n_dim=VAE_PROJ_N_DIM),
        ),
    )

    def available(self) -> bool:
        return vae_gemm_res_cute_available()

    def shape_ok(self, in_features: int, out_features: int) -> bool:
        return vae_gemm_res_cute_shape_ok(in_features, out_features)

    def __call__(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        out, _ = apply_vae_gemm_res_ss_cute(inp, weight, bias, scale, residual)
        return out

    def reference(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        with true_fp32_matmul():
            proj = F.linear(
                inp.float(),
                weight.float(),
                bias.float() if bias is not None else None,
            )
        return (residual.float() + proj * scale.float()).to(residual.dtype)

    def is_valid(
        self,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        residual: torch.Tensor,
        scale: torch.Tensor,
    ) -> None:
        assert inp.is_cuda and inp.dtype == torch.float16
        assert weight.is_cuda and weight.device == inp.device and weight.dtype == torch.float16
        assert residual.device == inp.device and scale.device == inp.device
        assert self.shape_ok(weight.shape[1], weight.shape[0])
        assert inp.shape[-1] == weight.shape[1]
        assert residual.shape[:-1] == inp.shape[:-1] and residual.shape[-1] == weight.shape[0]
        assert scale.shape == (weight.shape[0],)
        if bias is not None:
            assert bias.device == inp.device and bias.shape == (weight.shape[0],)


class H3VaeQkNormRope(OpWrapper):
    """Fused Triton per-head FP32 QK RMSNorm + partial 48/64 RoPE fallback."""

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
        batch_size, seq_len, _ = qkv.shape
        head_total = num_heads * head_dim
        q = qkv[..., :head_total].view(batch_size, seq_len, num_heads, head_dim)
        k = qkv[..., head_total : 2 * head_total].view(batch_size, seq_len, num_heads, head_dim)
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
        assert qkv.is_cuda and qkv.dtype == torch.float16
        assert qkv.ndim == 3 and qkv.shape[-1] == 3 * num_heads * head_dim
        assert cos.device == qkv.device and sin.device == qkv.device
        assert sin.shape == cos.shape
        assert cos.shape[-1] == VAE_QKV_ROTARY_DIM and sin.shape[-1] == VAE_QKV_ROTARY_DIM
        assert eps > 0 and num_heads >= 1 and head_dim == VAE_QKV_HEAD_DIM


class H3VaeScaleResRmsNorm(OpWrapper):
    """Fused Triton scaled residual add + FP16-output RMSNorm."""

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
        assert x.is_cuda and x.dtype in (torch.float32, torch.float16)
        assert a.device == x.device and a.shape == x.shape
        assert scale.device == x.device and scale.ndim == 1 and scale.shape[0] == x.shape[-1]
        assert (
            weight.device == x.device
            and weight.ndim == 1
            and weight.shape[0] == x.shape[-1]
            and eps > 0
        )


class H3VaeScaleResAdd(OpWrapper):
    """Fused Triton scaled residual add preserving ``x.dtype``."""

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
    """FP16-output RMSNorm for Video VAE ViT blocks."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("Video VAE ViT power-of-two width D=2048", dict(rows=256, hidden=VAE_QKV_HIDDEN_DIM)),
        Cell("Video VAE ViT non-power-of-two width D=1536", dict(rows=64, hidden=1536)),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return apply_vae_rmsnorm_fp16(x, weight, eps)

    def reference(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_fp32 = x.float()
        return (
            x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        ).to(torch.float16)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        assert x.is_cuda and weight.ndim == 1 and weight.shape[0] == x.shape[-1] and eps > 0


class H3VaeSwiGLU(OpWrapper):
    """Vectorized FP16 diffusers SwiGLU ``a * silu(gate)`` where ``a, gate = y.chunk(2, -1)``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Video VAE ViT FFN tile-aligned intermediate I=8192",
            dict(rows=128, intermediate=8192),
        ),
        Cell("Non-tile-aligned intermediate I=200", dict(rows=64, intermediate=200)),
    )

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        return apply_vae_swiglu_fp16(y)

    def reference(self, y: torch.Tensor) -> torch.Tensor:
        up, gate = y.float().chunk(2, dim=-1)
        return (up * F.silu(gate)).to(torch.float16)

    def is_valid(self, y: torch.Tensor) -> None:
        assert y.is_cuda and y.dtype == torch.float16 and y.shape[-1] % 2 == 0 and y.shape[-1] > 0


class H3VaePixelToUint8(OpWrapper):
    """Bit-exact fused Triton ``[B, 3, T, H, W] -> [B, T, H, W, 3] uint8`` pixel post-processing."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell("FP16 decoded video clip [1, 3, 16, 128, 128]", dict(dtype=torch.float16)),
        Cell("FP32 decoded video clip [1, 3, 16, 128, 128]", dict(dtype=torch.float32)),
    )

    def __call__(
        self,
        video: torch.Tensor,
        pixel_mean: Sequence[float],
        pixel_std: Sequence[float],
    ) -> torch.Tensor:
        return apply_vae_pixel_to_uint8(video, pixel_mean, pixel_std)

    def reference(
        self,
        video: torch.Tensor,
        pixel_mean: Sequence[float],
        pixel_std: Sequence[float],
    ) -> torch.Tensor:
        mean = torch.tensor(pixel_mean, device=video.device, dtype=torch.float32).view(
            1, 3, 1, 1, 1
        )
        std = torch.tensor(pixel_std, device=video.device, dtype=torch.float32).view(1, 3, 1, 1, 1)
        scaled = (video.float() * std + mean).clamp(0, 1)
        return (scaled.permute(0, 2, 3, 4, 1) * 255).round().to(torch.uint8)

    def is_valid(
        self,
        video: torch.Tensor,
        pixel_mean: Sequence[float],
        pixel_std: Sequence[float],
    ) -> None:
        assert video.is_cuda and video.ndim == 5 and video.shape[1] == 3
        assert len(pixel_mean) == 3 and len(pixel_std) == 3


h3_vae_qkv_qk_rope = H3VaeQkvQkRope()
h3_vae_attn = H3VaeAttn()
h3_vae_ffn_swiglu = H3VaeFfnSwiGLU()
h3_vae_gemm_res_norm = H3VaeGemmResNorm()
h3_vae_gemm_res_add = H3VaeGemmResAdd()
h3_vae_qk_norm_rope = H3VaeQkNormRope()
h3_vae_scale_res_rmsnorm = H3VaeScaleResRmsNorm()
h3_vae_scale_res_add = H3VaeScaleResAdd()
h3_vae_rmsnorm = H3VaeRmsNorm()
h3_vae_swiglu = H3VaeSwiGLU()
h3_vae_pixel_to_uint8 = H3VaePixelToUint8()

__all__ = [
    "H3VaeAttn",
    "H3VaeFfnSwiGLU",
    "H3VaeGemmResAdd",
    "H3VaeGemmResNorm",
    "H3VaePixelToUint8",
    "H3VaeQkNormRope",
    "H3VaeQkvQkRope",
    "H3VaeRmsNorm",
    "H3VaeScaleResAdd",
    "H3VaeScaleResRmsNorm",
    "H3VaeSwiGLU",
    "h3_vae_attn",
    "h3_vae_ffn_swiglu",
    "h3_vae_gemm_res_add",
    "h3_vae_gemm_res_norm",
    "h3_vae_pixel_to_uint8",
    "h3_vae_qk_norm_rope",
    "h3_vae_qkv_qk_rope",
    "h3_vae_rmsnorm",
    "h3_vae_scale_res_add",
    "h3_vae_scale_res_rmsnorm",
    "h3_vae_swiglu",
]
