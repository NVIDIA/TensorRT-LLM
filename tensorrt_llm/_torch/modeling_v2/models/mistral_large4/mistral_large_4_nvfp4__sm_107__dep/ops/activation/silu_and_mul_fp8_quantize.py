# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(op): SM107 Rubin R128c4 uint8 UE8M0 variant of fused SwiGLU + FP8 quantize
# (distinct from SM103's DeepGEMM MN-major int32 scale layout).
"""Fused SwiGLU activation and dynamic 1x128 FP8 quantization with SM107 R128c4 UE8M0 scales.

Emits SM107 Rubin MXFP8's R128c4 packed ``uint8`` UE8M0 scale layout
(``use_r128c4_layout=True``), replacing unfused ``flashinfer_silu_and_mul`` +
``fp8_quantize_1x128_packed_ue8m0(..., use_r128c4_layout=True)`` on the dense layer-0
and shared-expert down projections of the SM107 DEP target.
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
    R128C4_TILE_ROWS,
    quantize_k128_ue8m0_exponents,
    r128c4_scale_word_index,
    round_bf16,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    E4M3_MAX,
    UE8M0_BIAS,
    block_exponents,
)

_TRITON_MIN_ROWS = 1024
_TRITON_BLOCK_N = 2048
_TRITON_NUM_WARPS = 4


def _pack_r128c4_reference(exponents_biased: torch.Tensor) -> torch.Tensor:
    """Pack ``[M, N // 128]`` uint8 biased UE8M0 exponents into flat SM107 R128c4 uint8."""
    m, num_blocks = exponents_biased.shape
    padded = (m + R128C4_TILE_ROWS - 1) // R128C4_TILE_ROWS * R128C4_TILE_ROWS
    if padded > m:
        exponents_biased = torch.nn.functional.pad(exponents_biased, (0, 0, 0, padded - m))
    # Each K128 exponent replicates across its 4 K32 slots: [padded // 128, 4, 32, num_blocks, 4]
    replicated = exponents_biased.reshape(padded // 128, 4, 32, num_blocks, 1).expand(
        padded // 128, 4, 32, num_blocks, 4
    )
    return replicated.permute(0, 3, 2, 1, 4).contiguous().reshape(-1)


@triton.jit
def _silu_mul_fp8_quant_r128c4_kernel(
    x_ptr,  # bf16 [M, 2N] contiguous
    codes_ptr,  # e4m3 [M, N] contiguous
    scale_i32_ptr,  # int32 view of uint8 R128c4 [ceil(M / 128) * 128 * (N // 128)]
    rows,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    NUM_BLOCKS: tl.constexpr = N // 128
    b_base = tile * BLOCKS
    kb = b_base + tl.arange(0, BLOCKS)
    word = r128c4_scale_word_index(row, kb, NUM_BLOCKS)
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
        tl.store(scale_i32_ptr + word, exponent * 0x01010101)
    else:
        tl.store(scale_i32_ptr + word, tl.zeros([BLOCKS], dtype=tl.int32))


class SiluAndMulFp8Quantize(OpWrapper):
    """Fused ``fp8_1x128(silu(x[:, :N]) * x[:, N:])`` into SM107's R128c4 packed UE8M0 layout.

    ``x`` is contiguous bf16 ``[M, 2N]`` with ``N % 128 == 0`` (6144 for shared experts, 24576 for
    dense layer 0). Returns ``(codes, scale)`` where ``codes`` is e4m3 ``[M, N]`` and ``scale`` is
    flat uint8 R128c4 of length ``ceil(M / 128) * 128 * (N // 32)``, feeding
    ``torch.ops.trtllm.cute_dsl_mxfp8_gemm_rubin`` directly.
    """

    ARCHS = frozenset({Arch.SM_107})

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
    4 warps, PDL) emitting R128c4 scales, and smaller rows to
    ``torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, True)`` for
    SM107 ``cute_dsl_mxfp8_gemm_rubin`` consumption.
    """

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, two_n = x.shape
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and m >= _TRITON_MIN_ROWS
            and two_n % (2 * _TRITON_BLOCK_N) == 0
        ):
            n = two_n // 2
            padded = (m + R128C4_TILE_ROWS - 1) // R128C4_TILE_ROWS * R128C4_TILE_ROWS
            codes = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=x.device)
            scale = torch.empty((padded * n // 32,), dtype=torch.uint8, device=x.device)
            pdl = get_env_enable_pdl()
            _silu_mul_fp8_quant_r128c4_kernel[(padded, n // _TRITON_BLOCK_N)](
                x,
                codes,
                scale.view(torch.int32),
                m,
                N=n,
                BLOCK_N=_TRITON_BLOCK_N,
                USE_PDL=pdl,
                num_warps=_TRITON_NUM_WARPS,
                launch_pdl=pdl,
            )
            return codes, scale
        return torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(x, None, True)

    def reference(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate, up = x.float().chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(torch.bfloat16)
        m, k = act.shape
        e = block_exponents(act)
        s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e)
        q = (act.double() / s.repeat_interleave(128, dim=1)[:, :k]).float()
        codes = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        scale = _pack_r128c4_reference((e + UE8M0_BIAS).to(torch.uint8))
        return codes, scale

    def is_valid(self, x: torch.Tensor) -> None:
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
            raise ValueError(
                f"silu_and_mul_fp8_quantize: x must be contiguous 2-D bf16, got {x.dtype} "
                f"{tuple(x.shape)} strides {x.stride()}"
            )
        if x.shape[1] % 256 != 0:
            raise ValueError(
                "silu_and_mul_fp8_quantize: x.shape[1] must be divisible by 256 "
                f"(N % 128 == 0 for R128c4), got {x.shape[1]}"
            )


silu_and_mul_fp8_quantize = SiluAndMulFp8Quantize()
