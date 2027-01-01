# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU activation and dynamic 1x128 FP8 quantization with packed UE8M0 scales.

Emits DeepGEMM's MN-major packed ``int32`` UE8M0 scale layout (``use_r128c4_layout=False``),
replacing ``flashinfer_silu_and_mul`` + ``fp8_quantize_1x128_packed_ue8m0`` on the dense layer-0
and shared-expert down projections of the SM103 DEP target.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (
    quantize_k128_ue8m0_exponents,
    round_bf16,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

_TRITON_MIN_ROWS = 1024
_TRITON_BLOCK_N = 2048
_TRITON_NUM_WARPS = 4


@triton.jit
def _silu_mul_fp8_quant_kernel(
    x_ptr,  # bf16 [M, 2N] contiguous
    codes_ptr,  # e4m3 [M, N] contiguous
    scale_ptr,  # int32 [num_words, scale_ld] MN-major
    rows,
    scale_ld,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    WORDS: tl.constexpr = BLOCKS // 4
    w_base = tile * WORDS
    wc = w_base + tl.arange(0, WORDS)
    scale_off = wc.to(tl.int64) * scale_ld + row_i64
    if USE_PDL:
        gdc_wait()
    if row < rows:
        c0 = tile * BLOCK_N
        cols = c0 + tl.arange(0, BLOCK_N)
        x_row = x_ptr + row_i64 * (2 * N)
        gate = tl.load(x_row + cols, eviction_policy="evict_first").to(tl.float32)
        up = tl.load(x_row + N + cols, eviction_policy="evict_first").to(tl.float32)
        act = round_bf16((gate * tl.sigmoid(gate)) * up)
        y = tl.reshape(act, [BLOCKS, 128])
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(codes_ptr + row_i64 * N + cols2, codes)
        exp4 = tl.reshape(exponent.to(tl.uint32), [WORDS, 4])
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
        tl.store(scale_ptr + scale_off, scale_word)
    else:
        tl.store(scale_ptr + scale_off, tl.zeros([WORDS], dtype=tl.int32))


class SiluAndMulFp8Quantize(OpWrapper):
    """Fused ``fp8_1x128(silu(x[:, :N]) * x[:, N:])`` into DeepGEMM's MN-major packed UE8M0 layout.

    ``x`` is contiguous bf16 ``[M, 2N]`` with ``N % 16 == 0`` (6144 for shared experts, 24576 for
    dense layer 0). Returns ``(codes, scale)`` where ``codes`` is e4m3 ``[M, N]`` and ``scale`` is
    int32 ``[M, ceil(ceil(N / 128) / 4)]`` with strides ``(1, align(M, 4))``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep shared expert decode (N=6144, M=4, 128), captured",
            spec=dict(rows=(4, 128), inter=6144, graph=True),
        ),
        Cell(
            why="dep shared expert prefill (N=6144, M=1025), eager",
            spec=dict(rows=(1025,), inter=6144, graph=False),
        ),
        Cell(
            why="dep dense layer 0 decode (N=24576, M=4, 64), captured",
            spec=dict(rows=(4, 64), inter=24576, graph=True),
        ),
        Cell(
            why="dep dense layer 0 prefill (N=24576, M=513), eager",
            spec=dict(rows=(513,), inter=24576, graph=False),
        ),
        Cell(
            why="dep dense layer 0 prefill triton path (N=24576, M=1024), eager",
            spec=dict(rows=(1024,), inter=24576, graph=False),
        ),
    )

    note = """
    Dispatches ``M >= 1024`` with ``N % 2048 == 0`` to a vectorized Triton kernel (``BLOCK_N=2048``,
    4 warps, PDL) and smaller rows to
    ``torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, False)`` for
    DeepGEMM ``fp8_prequantized_swap_ab_gemm`` consumption on SM103.
    """

    def __call__(
        self, x: torch.Tensor, *, use_pdl: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, two_n = x.shape
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and m >= _TRITON_MIN_ROWS
            and two_n % (2 * _TRITON_BLOCK_N) == 0
        ):
            n = two_n // 2
            scale_ld = (m + 3) // 4 * 4
            num_words = ((n + 127) // 128 + 3) // 4
            codes = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=x.device)
            scale_buf = torch.empty((num_words, scale_ld), dtype=torch.int32, device=x.device)
            pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
            _silu_mul_fp8_quant_kernel[(scale_ld, n // _TRITON_BLOCK_N)](
                x,
                codes,
                scale_buf,
                m,
                scale_ld,
                N=n,
                BLOCK_N=_TRITON_BLOCK_N,
                USE_PDL=pdl,
                num_warps=_TRITON_NUM_WARPS,
                launch_pdl=pdl,
            )
            return codes, scale_buf[:, :m].t()
        return torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, False)

    def reference(
        self, x: torch.Tensor, *, use_pdl: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        gate, up = x.float().chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(torch.bfloat16)
        return fp8_quantize_1x128_packed_ue8m0.reference(act)

    def is_valid(self, x: torch.Tensor, *, use_pdl: bool | None = None) -> None:
        del use_pdl
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
            raise ValueError(
                f"silu_and_mul_fp8_quantize: x must be contiguous 2-D bf16, got {x.dtype} "
                f"{tuple(x.shape)} strides {x.stride()}"
            )
        if x.shape[1] % 32 != 0:
            raise ValueError(
                f"silu_and_mul_fp8_quantize: x.shape[1] must be divisible by 32, got {x.shape[1]}"
            )


silu_and_mul_fp8_quantize = SiluAndMulFp8Quantize()
