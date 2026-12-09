# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import Fp4Quantize
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_quantize import (
    native_static_fp8_per_tensor_quantize,
)
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.quantization.utils.fp8_utils import (
    per_token_quant_and_transform,
    unpack_col_major_tma_aligned_packed_tensor,
)

from ..kernels.kf_fp8_down_proj import K as KF_FP8_DOWN_PROJ_K
from ..kernels.kf_fp8_down_proj import N as KF_FP8_DOWN_PROJ_N
from ..kernels.kf_fp8_down_proj import kf_fp8_down_proj_available
from ..kernels.kf_fp8_qkv_rope import EPS as _KF_FP8_QKV_EPS
from ..kernels.kf_fp8_qkv_rope import HEAD_DIM as _KF_FP8_QKV_HEAD_DIM
from ..kernels.kf_fp8_qkv_rope import K_DIM as _KF_FP8_QKV_K
from ..kernels.kf_fp8_qkv_rope import N_QKV as _KF_FP8_QKV_N
from ..kernels.kf_fp8_qkv_rope import NUM_HEADS as _KF_FP8_QKV_NUM_HEADS
from ..kernels.kf_fp8_qkv_rope import ROT as _KF_FP8_QKV_ROT
from ..kernels.kf_fp8_qkv_rope import kf_fp8_qkv_rope, kf_fp8_qkv_rope_available
from ..kernels.sp_fp8_ffn_cutedsl import K_DIM as _SP_FP8_FFN_K
from ..kernels.sp_fp8_ffn_cutedsl import N_DIM as _SP_FP8_FFN_N2
from ..kernels.sp_fp8_ffn_cutedsl import sp_fp8_ffn_cutedsl, sp_fp8_ffn_cutedsl_available
from .rope import apply_minimax_h3_rotary_emb


class TunableFp4Quantize(Fp4Quantize):
    CELLS = (
        Cell(
            why="Unaligned token count and swizzled activation scales",
            spec=dict(shape=(17, 256), swizzled=True),
        ),
        Cell(
            "FlashInfer with swizzled scale factors",
            dict(shape=(128, 512), swizzled=True, flashinfer=True),
        ),
        Cell(
            "FlashInfer with unpadded scale factors",
            dict(shape=(17, 512), swizzled=False, flashinfer=True),
        ),
    )

    def __call__(
        self,
        input: torch.Tensor,
        global_scale: torch.Tensor,
        sf_vec_size: int,
        sf_use_ue8m0: bool = False,
        is_sf_swizzled_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, scales = torch.ops.trtllm.tunable_fp4_quantize(
            input, global_scale, sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout
        )
        return q, scales


tunable_fp4_quantize = TunableFp4Quantize()


class Fp8ScaledGemm(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(why="Packed activation rows with a per-tensor scale", spec=dict(m=17, n=128, k=128)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale_x: torch.Tensor,
        scale_w: torch.Tensor,
        dtype: torch.dtype,
        cuda_core: bool = False,
        rubin: bool = False,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
        group: list[int] | None = None,
    ) -> torch.Tensor:
        if rubin:
            return torch.ops.trtllm.cute_dsl_fp8_per_tensor_gemm_rubin(
                x, weight, input_scale=scale_x, weight_scale=scale_w, output_dtype=dtype
            )
        if (
            not cuda_core
            and dtype == torch.bfloat16
            and output_buffer_kind == int(BufferKind.DEFAULT)
            and x.is_cuda
            and weight.is_cuda
            and x.dtype == torch.float8_e4m3fn
            and weight.dtype == torch.float8_e4m3fn
            and x.ndim == 2
            and weight.shape == (KF_FP8_DOWN_PROJ_N, KF_FP8_DOWN_PROJ_K)
            and x.shape[1] == KF_FP8_DOWN_PROJ_K
            and kf_fp8_down_proj_available(x.device)
        ):
            return torch.ops.trtllm.minimax_h3_kf_fp8_down_proj(x, weight, scale_x, scale_w)
        mm = torch.ops.trtllm.cuda_scaled_mm if cuda_core else torch.ops.trtllm.cublas_scaled_mm
        return mm(
            x,
            weight.t(),
            scale_a=scale_x,
            scale_b=scale_w,
            bias=None,
            out_dtype=dtype,
            output_buffer_kind=output_buffer_kind,
            group=group,
        )

    def reference(
        self,
        x,
        weight,
        scale_x,
        scale_w,
        dtype,
        cuda_core=False,
        rubin=False,
        output_buffer_kind=int(BufferKind.DEFAULT),
        group=None,
    ):
        with true_fp32_matmul():
            return ((x.float() @ weight.float().t()) * scale_x * scale_w).to(dtype)

    def is_valid(
        self,
        x,
        weight,
        scale_x,
        scale_w,
        dtype,
        cuda_core=False,
        rubin=False,
        output_buffer_kind=int(BufferKind.DEFAULT),
        group=None,
    ):
        assert x.shape[-1] == weight.shape[-1]
        assert scale_x.numel() == scale_w.numel() == 1


fp8_scaled_gemm = Fp8ScaledGemm()


def low_m_limit(n: int, k: int) -> int:
    from tensorrt_llm._torch.kernels.blackwell.fp8_block_scale_low_m_gemm import max_m_for

    return max_m_for(n, k)


class Fp8BlockGemm(OpWrapper):
    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Two K scale blocks and an odd token count", dict(m=17, k=256, n=128, scales=(0.5, 2.0))
        ),
        Cell(
            "Mid-M block-scaled H3 context projection",
            dict(m=80, n=5376, k=5120, low_m=True, scales=(2**-9, 2**-6)),
        ),
    )

    def __call__(self, x, weight, weight_scale, packed_sm100, packed_sm120, low_m_limit):
        if isinstance(x, tuple):
            x, scale = x
            return torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
                x, scale, weight, weight_scale, disable_ue8m0_cast=True
            )
        if packed_sm100:
            if 1 <= x.shape[0] <= low_m_limit and x.is_contiguous():
                return torch.ops.trtllm.fp8_block_scale_low_m_gemm(x, weight, weight_scale)
            return torch.ops.trtllm.fp8_swap_ab_gemm(
                x, weight, weight_scale, output_dtype=torch.bfloat16, disable_ue8m0_cast=True
            )
        if packed_sm120:
            act, scale = per_token_quant_and_transform(x)
        else:
            act, scale = torch.ops.trtllm.fp8_quantize_1x128(x)
        return torch.ops.trtllm.fp8_block_scaling_gemm(act, weight, scale, weight_scale)

    def reference(self, x, weight, weight_scale, packed_sm100, packed_sm120, low_m_limit):
        n, k = weight.shape
        k_blocks = (k + 127) // 128
        if packed_sm100 or packed_sm120:
            scale = unpack_col_major_tma_aligned_packed_tensor(weight_scale, n, k_blocks)
        else:
            scale = weight_scale.repeat_interleave(128, dim=0)[:n]
        w = weight.float() * scale.repeat_interleave(128, dim=1)[:, :k]
        if isinstance(x, tuple):
            xq, xs = x
            xs = unpack_col_major_tma_aligned_packed_tensor(xs, xq.shape[0], k_blocks)
            x = xq.float() * xs.repeat_interleave(128, dim=1)[:, :k]
        with true_fp32_matmul():
            return (x.float() @ w.t()).to(torch.bfloat16)

    def is_valid(self, x, weight, weight_scale, packed_sm100, packed_sm120, low_m_limit):
        xvals = x[0] if isinstance(x, tuple) else x
        assert xvals.shape[-1] == weight.shape[-1]
        if isinstance(x, tuple):
            assert packed_sm100 and x[1].dtype == torch.int32


fp8_block_gemm = Fp8BlockGemm()


class H3Fp8QkvQkNormRope(OpWrapper):
    """Fused SM100 static-FP8 QKV GEMM + per-head Q/K RMSNorm + partial RoPE."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="MiniMax-H3 static-FP8 QKV + QK-RMSNorm + partial RoPE (K=5376, N=21504, H=56, D=128, ROT=96)",
            spec=dict(rows=257, k=5376, heads=56, head_dim=128, rot=96),
        ),
    )

    def can_use_module(
        self,
        *,
        use_async_ulysses: bool,
        qkv_proj: object,
        norm_q: object,
        norm_k: object,
        local_num_heads: int,
        local_num_kv_heads: int,
        head_dim: int,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        if (
            not hidden_states.is_cuda
            or not kf_fp8_qkv_rope_available(hidden_states.device)
            or use_async_ulysses
            or rotary_emb is None
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[2] != _KF_FP8_QKV_K
            or hidden_states.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            return False
        if (
            not qkv_proj.has_fp8_qdq
            or qkv_proj.force_dynamic_quantization
            or qkv_proj.bias is not None
            or qkv_proj.tp_size != 1
            or qkv_proj.all_reduce is not None
            or qkv_proj.input_scale is None
            or qkv_proj.weight_scale is None
            or qkv_proj.weight.shape != (_KF_FP8_QKV_N, _KF_FP8_QKV_K)
            or qkv_proj.weight.dtype != torch.float8_e4m3fn
            or qkv_proj.weight.device != hidden_states.device
        ):
            return False
        if (
            local_num_heads != _KF_FP8_QKV_NUM_HEADS
            or local_num_kv_heads != _KF_FP8_QKV_NUM_HEADS
            or head_dim != _KF_FP8_QKV_HEAD_DIM
            or norm_q.weight is None
            or norm_k.weight is None
            or norm_q.weight.shape != (_KF_FP8_QKV_HEAD_DIM,)
            or norm_k.weight.shape != (_KF_FP8_QKV_HEAD_DIM,)
            or norm_q.weight.dtype != torch.bfloat16
            or norm_k.weight.dtype != torch.bfloat16
            or norm_q.weight.device != hidden_states.device
            or norm_k.weight.device != hidden_states.device
            or abs(float(norm_q.variance_epsilon) - _KF_FP8_QKV_EPS) > 1e-12
            or abs(float(norm_k.variance_epsilon) - _KF_FP8_QKV_EPS) > 1e-12
        ):
            return False
        cos, sin = rotary_emb
        seq_len = hidden_states.shape[1]
        if (
            not cos.is_cuda
            or not sin.is_cuda
            or cos.device != hidden_states.device
            or sin.device != hidden_states.device
            or cos.shape != (seq_len, _KF_FP8_QKV_ROT)
            or sin.shape != (seq_len, _KF_FP8_QKV_ROT)
            or cos.dtype not in (torch.float32, torch.bfloat16)
            or sin.dtype not in (torch.float32, torch.bfloat16)
        ):
            return False
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (
                hidden_states,
                qkv_proj.weight,
                norm_q.weight,
                norm_k.weight,
                cos,
                sin,
            )
        ):
            return False
        return True

    def __call__(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_2d.dtype != torch.float8_e4m3fn:
            x_2d = native_static_fp8_per_tensor_quantize(x_2d.contiguous(), scale_a)
        return kf_fp8_qkv_rope(x_2d, weight, scale_a, scale_b, weight_q, weight_k, cos, sin)

    def reference(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_2d.dtype != torch.float8_e4m3fn:
            x_2d = (
                (x_2d.float() * scale_a.float().reciprocal())
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
        rows = x_2d.shape[0]
        qkv = fp8_scaled_gemm.reference(x_2d, weight, scale_a, scale_b, torch.bfloat16)
        q_dim = qkv.shape[-1] // 3
        head_dim = weight_q.shape[0]
        num_heads = q_dim // head_dim
        q, k, v = qkv.split(q_dim, dim=-1)

        def _norm_rope(t: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
            tf = t.view(1, rows, num_heads, head_dim).float()
            tf = (
                tf
                * torch.rsqrt(tf.square().mean(dim=-1, keepdim=True) + _KF_FP8_QKV_EPS)
                * nw.float()
            )
            return (
                apply_minimax_h3_rotary_emb(tf, cos.float(), sin.float())
                .reshape(rows, q_dim)
                .bfloat16()
            )

        return _norm_rope(q, weight_q), _norm_rope(k, weight_k), v.contiguous()

    def is_valid(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        assert x_2d.is_cuda and x_2d.ndim == 2 and x_2d.shape[1] == _KF_FP8_QKV_K
        assert (
            weight.shape == (_KF_FP8_QKV_N, _KF_FP8_QKV_K) and weight.dtype == torch.float8_e4m3fn
        )
        assert scale_a.numel() == 1 and scale_b.numel() == 1
        assert weight_q.shape == (_KF_FP8_QKV_HEAD_DIM,) and weight_k.shape == (
            _KF_FP8_QKV_HEAD_DIM,
        )
        assert cos.shape == (x_2d.shape[0], _KF_FP8_QKV_ROT) and sin.shape == (
            x_2d.shape[0],
            _KF_FP8_QKV_ROT,
        )


h3_fp8_qkv_qk_norm_rope = H3Fp8QkvQkNormRope()


class H3Fp8GateUpSwiGLUFp8(OpWrapper):
    """Fused SM100 static-FP8 gate_up GEMM + SwiGLU + static FP8 quantization."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="MiniMax-H3 static-FP8 gate_up + SwiGLU + FP8 quant (K=5376, N=28672 -> I=14336)",
            spec=dict(rows=257, k=5376, inter=14336),
        ),
    )

    def can_use_module(
        self,
        *,
        gate_up_proj: object,
        down_proj: object,
        x: torch.Tensor,
    ) -> bool:
        return (
            x.is_cuda
            and sp_fp8_ffn_cutedsl_available(x.device)
            and gate_up_proj.has_fp8_qdq
            and down_proj.has_fp8_qdq
            and not gate_up_proj.force_dynamic_quantization
            and not down_proj.force_dynamic_quantization
            and gate_up_proj.bias is None
            and gate_up_proj.input_scale is not None
            and gate_up_proj.weight_scale is not None
            and down_proj.input_scale is not None
            and gate_up_proj.weight.shape == (_SP_FP8_FFN_N2, _SP_FP8_FFN_K)
            and gate_up_proj.weight.dtype == torch.float8_e4m3fn
            and x.is_cuda
            and x.ndim >= 2
            and x.shape[-1] == _SP_FP8_FFN_K
            and x.dtype in (torch.float8_e4m3fn, torch.bfloat16)
            and gate_up_proj.weight.device == x.device
            and not torch.is_grad_enabled()
        )

    def __call__(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        down_scale: torch.Tensor,
    ) -> torch.Tensor:
        return sp_fp8_ffn_cutedsl(
            x_2d, weight, scale_a.reshape(1), scale_b.reshape(1), down_scale.reshape(1)
        )

    def reference(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        down_scale: torch.Tensor,
    ) -> torch.Tensor:
        if x_2d.dtype != torch.float8_e4m3fn:
            x_2d = (
                (x_2d.float() * scale_a.float().reciprocal())
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
        h = fp8_scaled_gemm.reference(x_2d, weight, scale_a, scale_b, torch.bfloat16)
        gate, up = h.float().chunk(2, dim=-1)
        y = (F.silu(gate) * up).to(torch.bfloat16)
        return (
            (y.float() * down_scale.float().reciprocal())
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )

    def is_valid(
        self,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        down_scale: torch.Tensor,
    ) -> None:
        assert x_2d.is_cuda and x_2d.ndim == 2 and x_2d.shape[1] == _SP_FP8_FFN_K
        assert weight.shape == (_SP_FP8_FFN_N2, _SP_FP8_FFN_K)
        assert weight.dtype == torch.float8_e4m3fn
        assert scale_a.numel() == 1 and scale_b.numel() == 1 and down_scale.numel() == 1


h3_fp8_gate_up_swiglu_fp8 = H3Fp8GateUpSwiGLUFp8()
