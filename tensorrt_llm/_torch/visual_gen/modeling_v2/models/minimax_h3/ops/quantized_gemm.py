# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import Nvfp4Gemm, nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import Fp4Quantize
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.utils.fp8_utils import (
    per_token_quant_and_transform,
    unpack_col_major_tma_aligned_packed_tensor,
)

from ....catalog.activation.swiglu import swiglu
from ..kernels.comb_nvfp4_ffn_cutedsl import (
    comb_nvfp4_ffn_cutedsl_available,
    comb_nvfp4_ffn_cutedsl_shape_ok,
    comb_nvfp4_ffn_cutedsl_weight_shape_ok,
    nvfp4_gate_up_swiglu_nvfp4_cutedsl,
)
from ..kernels.comb_nvfp4_qkv_cutedsl import EPS as _NVFP4_QKV_EPS
from ..kernels.comb_nvfp4_qkv_cutedsl import HEAD_DIM as _NVFP4_QKV_HEAD_DIM
from ..kernels.comb_nvfp4_qkv_cutedsl import NUM_HEADS as _NVFP4_QKV_NUM_HEADS
from ..kernels.comb_nvfp4_qkv_cutedsl import PROJECTION as _NVFP4_QKV_PROJECTION
from ..kernels.comb_nvfp4_qkv_cutedsl import ROT as _NVFP4_QKV_ROT
from ..kernels.comb_nvfp4_qkv_cutedsl import (
    comb_nvfp4_qkv_cutedsl_available,
    comb_nvfp4_qkv_cutedsl_shape_ok,
    comb_nvfp4_qkv_cutedsl_weight_shape_ok,
    nvfp4_qkv_qk_norm_rope_cutedsl,
)
from ..kernels.nvfp4_gemm_kf import (
    nvfp4_gemm_kf,
    nvfp4_gemm_kf_available,
    nvfp4_gemm_kf_prepacked,
    nvfp4_gemm_kf_shape_ok,
    nvfp4_gemm_kf_weight_shape_ok,
    pack_sfb_kf,
)
from .rope import apply_minimax_h3_qk_norm_rope_bf16, apply_minimax_h3_rotary_emb

if IS_FLASHINFER_AVAILABLE:
    from flashinfer import SfLayout
    from flashinfer.fp4_quantization import nvfp4_quantize as _flashinfer_nvfp4_quantize


def _fp4_quant_shapes(
    input_shape: tuple[int, ...], sf_vec_size: int, is_sf_swizzled_layout: bool
) -> tuple[tuple[int, ...], int]:
    """Return packed FP4 uint8 shape and flat block-scale element count."""
    output_shape = (*input_shape[:-1], input_shape[-1] // 2)
    m = 1
    for dim in input_shape[:-1]:
        m *= dim
    k_blocks = (input_shape[-1] + sf_vec_size - 1) // sf_vec_size
    if is_sf_swizzled_layout:
        m_pad = ((m + 127) // 128) * 128
        k_pad = ((k_blocks + 3) // 4) * 4
        return output_shape, m_pad * k_pad
    return output_shape, m * k_blocks


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_fp4_quantize",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _flashinfer_fp4_quantize_op(
    input: torch.Tensor,
    global_scale: torch.Tensor,
    sf_vec_size: int = 16,
    is_sf_swizzled_layout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not input.is_contiguous():
        input = input.contiguous()
    try:
        sf_layout = SfLayout.layout_128x4 if is_sf_swizzled_layout else SfLayout.layout_linear
        act_fp4, act_sf = _flashinfer_nvfp4_quantize(
            input,
            global_scale,
            sfLayout=sf_layout,
            do_shuffle=False,
            sf_vec_size=sf_vec_size,
            enable_pdl=os.environ.get("TRTLLM_ENABLE_PDL") == "1",
        )
        _, expected_sf_shape = _fp4_quant_shapes(
            tuple(input.shape), sf_vec_size, is_sf_swizzled_layout
        )
        act_sf = act_sf.reshape(expected_sf_shape)
        return act_fp4, act_sf
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        logger.warning(
            f"FlashInfer FP4 quantize failed for input shape {input.shape}, "
            "falling back to TRTLLM kernel."
        )
        act_fp4, act_sf = torch.ops.trtllm.fp4_quantize(
            input, global_scale, sf_vec_size, False, is_sf_swizzled_layout
        )
        return act_fp4, act_sf


@_flashinfer_fp4_quantize_op.register_fake
def _(
    input: torch.Tensor,
    global_scale: torch.Tensor,
    sf_vec_size: int = 16,
    is_sf_swizzled_layout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    del global_scale
    output_shape, scale_shape = _fp4_quant_shapes(
        tuple(input.shape), sf_vec_size, is_sf_swizzled_layout
    )
    return (
        input.new_empty(output_shape, dtype=torch.uint8),
        input.new_empty((scale_shape,), dtype=torch.uint8),
    )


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
        if (
            IS_FLASHINFER_AVAILABLE
            and not sf_use_ue8m0
            and global_scale is not None
            and input.is_cuda
        ):
            q, scales = _flashinfer_fp4_quantize_op(
                input, global_scale, sf_vec_size, is_sf_swizzled_layout
            )
            return q, scales
        q, scales = torch.ops.trtllm.tunable_fp4_quantize(
            input, global_scale, sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout
        )
        return q, scales


tunable_fp4_quantize = TunableFp4Quantize()


class H3Nvfp4GateUpSwiGLUNvfp4(OpWrapper):
    """Fused SM100 NVFP4 gate_up GEMM + SwiGLU + static NVFP4 quant (CuTe-DSL r02 + live-PTX stock epilogue)."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="MiniMax-H3 NVFP4 gate_up + SwiGLU + static NVFP4 quant (K=5376, N=28672 -> I=14336)",
            spec=dict(rows=257, k=5376, inter=14336),
        ),
    )

    def can_use_module(
        self,
        *,
        gate_up_proj: object,
        down_proj: object,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> bool:
        if not (
            gate_up_proj.has_nvfp4
            and down_proj.has_nvfp4
            and not gate_up_proj.force_dynamic_quantization
            and not down_proj.force_dynamic_quantization
            and gate_up_proj.input_scale is not None
            and gate_up_proj.alpha is not None
            and down_proj.input_scale is not None
            and gate_up_proj.tp_size == 1
            and down_proj.tp_size == 1
            and gate_up_proj.bias is None
            and down_proj.bias is None
        ):
            return False
        if isinstance(x, tuple):
            if len(x) != 2:
                return False
            qx, sfx = x
            if qx.ndim < 2:
                return False
            return self.can_use(
                qx.reshape(-1, qx.shape[-1]),
                sfx,
                gate_up_proj.weight,
                gate_up_proj.weight_scale,
                gate_up_proj.alpha,
                down_proj.input_scale,
            )
        return (
            x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.ndim >= 2
            and x.shape[-1] == gate_up_proj.in_features
            and not (torch.is_grad_enabled() and x.requires_grad)
            and self.can_use_projection(
                gate_up_proj.weight,
                gate_up_proj.weight_scale,
                gate_up_proj.alpha,
                down_proj.input_scale,
                x.device,
            )
        )

    def can_use_projection(
        self,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_input_scale: torch.Tensor,
        device: torch.device,
    ) -> bool:
        return (
            comb_nvfp4_ffn_cutedsl_available(device)
            and b_fp4.device == device
            and b_sf.device == device
            and alpha.device == device
            and out_input_scale.device == device
            and b_fp4.dtype == torch.uint8
            and b_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and alpha.numel() == 1
            and out_input_scale.numel() == 1
            and comb_nvfp4_ffn_cutedsl_weight_shape_ok(tuple(b_fp4.shape), b_sf.numel())
        )

    def can_use(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_input_scale: torch.Tensor,
    ) -> bool:
        return (
            a_fp4.is_cuda
            and a_fp4.dtype == torch.uint8
            and a_sf.device == a_fp4.device
            and a_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and not (
                torch.is_grad_enabled()
                and (
                    a_fp4.requires_grad
                    or b_fp4.requires_grad
                    or alpha.requires_grad
                    or out_input_scale.requires_grad
                )
            )
            and self.can_use_projection(b_fp4, b_sf, alpha, out_input_scale, a_fp4.device)
            and comb_nvfp4_ffn_cutedsl_shape_ok(
                tuple(a_fp4.shape), a_sf.numel(), tuple(b_fp4.shape), b_sf.numel()
            )
        )

    def __call__(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_input_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h3_nvfp4_gate_up_swiglu_nvfp4.can_use(a_fp4, a_sf, b_fp4, b_sf, alpha, out_input_scale):
            return nvfp4_gate_up_swiglu_nvfp4_cutedsl(
                a_fp4, a_sf, b_fp4, b_sf, alpha, out_input_scale
            )
        h = nvfp4_gemm(
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            int(BufferKind.DEFAULT),
            "cutlass,cublaslt,cutedsl,cuda_core",
        )
        y = swiglu(h, None)
        return tunable_fp4_quantize(y, out_input_scale, 16)

    def reference(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_input_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = Nvfp4Gemm().reference(a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16)
        gate, up = h.float().chunk(2, dim=-1)
        y = (F.silu(gate) * up).to(torch.bfloat16)
        return Fp4Quantize().reference(y, out_input_scale, 16, False, True)

    def is_valid(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        out_input_scale: torch.Tensor,
    ) -> None:
        assert a_fp4.is_cuda and a_sf.device == a_fp4.device
        assert b_fp4.device == a_fp4.device and b_sf.device == a_fp4.device
        assert alpha.device == a_fp4.device and out_input_scale.device == a_fp4.device
        assert a_fp4.ndim == 2 and b_fp4.ndim == 2 and a_fp4.shape[1] == b_fp4.shape[1]
        assert b_fp4.shape[0] % 32 == 0
        assert alpha.numel() == 1 and out_input_scale.numel() == 1


h3_nvfp4_gate_up_swiglu_nvfp4 = H3Nvfp4GateUpSwiGLUNvfp4()


class H3Nvfp4QkvQkNormRope(OpWrapper):
    """Fused SM100 NVFP4 QKV GEMM + per-head Q/K RMSNorm + partial split-half RoPE."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="MiniMax-H3 NVFP4 qkv_proj + Q/K RMSNorm + partial RoPE (K=5376, N=21504, H=56, D=128, ROT=96)",
            spec=dict(rows=257, k=5376, heads=56, head_dim=128, rot=96),
        ),
    )

    def can_use_module(
        self,
        *,
        enabled: bool,
        qkv_proj: object | None,
        norm_q: object,
        norm_k: object,
        local_num_heads: int,
        local_num_kv_heads: int,
        head_dim: int,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        if not enabled or qkv_proj is None or rotary_emb is None:
            return False
        if (
            not qkv_proj.has_nvfp4
            or qkv_proj.force_dynamic_quantization
            or qkv_proj.tp_size != 1
            or qkv_proj.has_bias
            or getattr(qkv_proj, "bias", None) is not None
            or qkv_proj.all_reduce is not None
            or qkv_proj.use_fused_gemm_allreduce
            or getattr(qkv_proj, "input_scale", None) is None
            or getattr(qkv_proj, "weight", None) is None
            or getattr(qkv_proj, "weight_scale", None) is None
            or getattr(qkv_proj, "alpha", None) is None
        ):
            return False
        if (
            local_num_heads != _NVFP4_QKV_NUM_HEADS
            or local_num_kv_heads != _NVFP4_QKV_NUM_HEADS
            or head_dim != _NVFP4_QKV_HEAD_DIM
        ):
            return False
        for norm in (norm_q, norm_k):
            if (
                norm.allreduce is not None
                or norm.use_gemma
                or norm.weight is None
                or norm.weight.dtype != torch.bfloat16
                or norm.weight.shape != (_NVFP4_QKV_HEAD_DIM,)
                or abs(float(norm.variance_epsilon) - _NVFP4_QKV_EPS) > 1e-12
            ):
                return False
        cos, sin = rotary_emb
        if isinstance(hidden_states, tuple):
            q_3d, sfx = hidden_states
            if q_3d.ndim != 3 or q_3d.shape[0] != 1:
                return False
            return self.can_use(
                q_3d.reshape(q_3d.shape[1], q_3d.shape[2]),
                sfx,
                qkv_proj.weight,
                qkv_proj.weight_scale,
                qkv_proj.alpha,
                norm_q.weight,
                norm_k.weight,
                cos,
                sin,
            )
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 3
            or hidden_states.shape[0] != 1
            or hidden_states.shape[2] != qkv_proj.in_features
            or cos.device != hidden_states.device
            or sin.device != hidden_states.device
            or cos.dtype not in (torch.float32, torch.bfloat16)
            or sin.dtype not in (torch.float32, torch.bfloat16)
            or cos.shape != (hidden_states.shape[1], _NVFP4_QKV_ROT)
            or sin.shape != (hidden_states.shape[1], _NVFP4_QKV_ROT)
        ):
            return False
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (
                hidden_states,
                qkv_proj.weight,
                qkv_proj.alpha,
                norm_q.weight,
                norm_k.weight,
                cos,
                sin,
            )
        ):
            return False
        return self.can_use_projection(
            qkv_proj.weight,
            qkv_proj.weight_scale,
            qkv_proj.alpha,
            norm_q.weight,
            norm_k.weight,
            hidden_states.device,
        )

    def can_use_projection(
        self,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        device: torch.device,
    ) -> bool:
        return (
            comb_nvfp4_qkv_cutedsl_available(device)
            and b_fp4.device == device
            and b_sf.device == device
            and alpha.device == device
            and weight_q.device == device
            and weight_k.device == device
            and b_fp4.dtype == torch.uint8
            and b_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and alpha.numel() == 1
            and weight_q.dtype == torch.bfloat16
            and weight_k.dtype == torch.bfloat16
            and weight_q.shape == (_NVFP4_QKV_HEAD_DIM,)
            and weight_k.shape == (_NVFP4_QKV_HEAD_DIM,)
            and comb_nvfp4_qkv_cutedsl_weight_shape_ok(tuple(b_fp4.shape), b_sf.numel())
        )

    def can_use(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> bool:
        return (
            a_fp4.is_cuda
            and a_fp4.dtype == torch.uint8
            and a_sf.device == a_fp4.device
            and a_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and cos.device == a_fp4.device
            and sin.device == a_fp4.device
            and cos.dtype in (torch.float32, torch.bfloat16)
            and sin.dtype in (torch.float32, torch.bfloat16)
            and not (
                torch.is_grad_enabled()
                and any(
                    t.requires_grad for t in (a_fp4, b_fp4, alpha, weight_q, weight_k, cos, sin)
                )
            )
            and self.can_use_projection(b_fp4, b_sf, alpha, weight_q, weight_k, a_fp4.device)
            and comb_nvfp4_qkv_cutedsl_shape_ok(
                tuple(a_fp4.shape),
                a_sf.numel(),
                tuple(b_fp4.shape),
                b_sf.numel(),
                tuple(weight_q.shape),
                tuple(weight_k.shape),
                tuple(cos.shape),
                tuple(sin.shape),
            )
        )

    def __call__(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h3_nvfp4_qkv_qk_norm_rope.can_use(
            a_fp4, a_sf, b_fp4, b_sf, alpha, weight_q, weight_k, cos, sin
        ):
            return nvfp4_qkv_qk_norm_rope_cutedsl(
                a_fp4, a_sf, b_fp4, b_sf, alpha, weight_q, weight_k, cos, sin
            )
        rows = a_fp4.shape[0]
        qkv = nvfp4_gemm(
            a_fp4,
            b_fp4,
            a_sf,
            b_sf,
            alpha,
            torch.bfloat16,
            int(BufferKind.DEFAULT),
            "cutlass,cublaslt,cutedsl,cuda_core",
        ).view(1, rows, -1)
        q_dim = qkv.shape[-1] // 3
        head_dim = weight_q.shape[0]
        num_heads = q_dim // head_dim
        q, k = apply_minimax_h3_qk_norm_rope_bf16(
            qkv, weight_q, weight_k, cos, sin, _NVFP4_QKV_EPS, num_heads, head_dim
        )
        v = qkv[:, :, 2 * q_dim :].contiguous()
        return q.reshape(rows, q_dim), k.reshape(rows, q_dim), v.reshape(rows, q_dim)

    def reference(
        self,
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = a_fp4.shape[0]
        qkv = Nvfp4Gemm().reference(a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16)
        q_dim = qkv.shape[-1] // 3
        head_dim = weight_q.shape[0]
        num_heads = q_dim // head_dim
        q, k, v = qkv.split(q_dim, dim=-1)

        def _norm_rope(t: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
            tf = t.view(1, rows, num_heads, head_dim).float()
            tf = (
                tf
                * torch.rsqrt(tf.square().mean(dim=-1, keepdim=True) + _NVFP4_QKV_EPS)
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
        a_fp4: torch.Tensor,
        a_sf: torch.Tensor,
        b_fp4: torch.Tensor,
        b_sf: torch.Tensor,
        alpha: torch.Tensor,
        weight_q: torch.Tensor,
        weight_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> None:
        assert a_fp4.is_cuda and a_sf.device == a_fp4.device
        assert b_fp4.device == a_fp4.device and b_sf.device == a_fp4.device
        assert alpha.device == a_fp4.device
        assert weight_q.device == a_fp4.device and weight_k.device == a_fp4.device
        assert cos.device == a_fp4.device and sin.device == a_fp4.device
        assert a_fp4.ndim == 2 and b_fp4.ndim == 2 and a_fp4.shape[1] == b_fp4.shape[1]
        assert b_fp4.shape[0] == 3 * _NVFP4_QKV_PROJECTION
        assert alpha.numel() == 1
        assert weight_q.shape == (_NVFP4_QKV_HEAD_DIM,) and weight_k.shape == (_NVFP4_QKV_HEAD_DIM,)
        assert cos.shape == (a_fp4.shape[0], _NVFP4_QKV_ROT)
        assert sin.shape == (a_fp4.shape[0], _NVFP4_QKV_ROT)


h3_nvfp4_qkv_qk_norm_rope = H3Nvfp4QkvQkNormRope()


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


class H3Nvfp4Gemm(OpWrapper):
    """MiniMax-H3 SM100 CuTe-DSL NVFP4 GEMM (KF r03 prepacked) with stock fallback."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="H3 gate_up shape", spec=dict(m=37757, n=28672, k=5376)),
        Cell(why="H3 qkv shape", spec=dict(m=37757, n=21504, k=5376)),
        Cell(why="H3 down shape", spec=dict(m=37757, n=5376, k=14336)),
        Cell(why="H3 to_out shape", spec=dict(m=37757, n=5376, k=7168)),
    )

    @staticmethod
    def prepare_staged_sfb(linear_mod: object) -> torch.Tensor | None:
        """Pre-pack static NVFP4 weight scale during weight load when the KF kernel applies."""
        weight_n = int(linear_mod.weight.shape[0])
        weight_k = int(linear_mod.weight.shape[1]) * 2
        if (
            linear_mod.dtype == torch.bfloat16
            and linear_mod.bias is None
            and linear_mod.tp_size == 1
            and not linear_mod.use_fused_gemm_allreduce
            and linear_mod.weight_scale.device.type in ("cuda", "cpu")
            and (weight_n, weight_k) != (21504, 5376)
            and nvfp4_gemm_kf_available()
            and nvfp4_gemm_kf_weight_shape_ok(
                weight_n,
                weight_k,
                int(linear_mod.weight_scale.numel()),
            )
        ):
            return pack_sfb_kf(linear_mod.weight_scale.data, weight_n, weight_k)
        return None

    def __call__(
        self,
        act_fp4: torch.Tensor,
        weight: torch.Tensor,
        act_sf: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
        allowed_backends: str = "cutlass,cublaslt,cutedsl,cuda_core",
        group: list[int] | None = None,
        bias: torch.Tensor | None = None,
        staged_sfb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            output_dtype == torch.bfloat16
            and int(output_buffer_kind) == int(BufferKind.DEFAULT)
            and group is None
            and bias is None
            and act_fp4.is_cuda
            and act_fp4.ndim == 2
            and weight.ndim == 2
            and act_fp4.shape[1] == weight.shape[1]
            and nvfp4_gemm_kf_available(act_fp4.device)
            and nvfp4_gemm_kf_shape_ok(
                act_fp4.shape[0],
                weight.shape[0],
                act_fp4.shape[1] * 2,
                act_sf.numel(),
                weight_scale.numel(),
            )
        ):
            if staged_sfb is not None:
                return nvfp4_gemm_kf_prepacked(act_fp4, act_sf, weight, staged_sfb, alpha)
            return nvfp4_gemm_kf(act_fp4, act_sf, weight, weight_scale, alpha)
        return torch.ops.trtllm.nvfp4_gemm(
            act_fp4,
            weight,
            act_sf,
            weight_scale,
            alpha,
            output_dtype,
            int(output_buffer_kind),
            allowed_backends,
            group,
            bias,
        )

    def reference(
        self,
        act_fp4: torch.Tensor,
        weight: torch.Tensor,
        act_sf: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype,
        output_buffer_kind: int = int(BufferKind.DEFAULT),
        allowed_backends: str = "",
        group: list[int] | None = None,
        bias: torch.Tensor | None = None,
        staged_sfb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del staged_sfb
        from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

        return nvfp4_gemm.reference(
            act_fp4,
            weight,
            act_sf,
            weight_scale,
            alpha,
            output_dtype,
            output_buffer_kind,
            allowed_backends,
            group,
            bias,
        )

    def is_valid(
        self,
        act_fp4: torch.Tensor,
        weight: torch.Tensor,
        act_sf: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        *unused_args: object,
        **unused_kwargs: object,
    ) -> None:
        from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

        nvfp4_gemm.is_valid(
            act_fp4,
            weight,
            act_sf,
            weight_scale,
            alpha,
            output_dtype,
            *unused_args,
            **unused_kwargs,
        )


h3_nvfp4_gemm = H3Nvfp4Gemm()
