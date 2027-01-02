# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MTP draft passes' vocabulary projection over the FP8 copy of the LM head shard
(``ops/quantization/fp8_head``): ``x [M, K] bf16 @ dequant(codes, scales)^T``, BF16 logits, on the
shared FP8 block-scale low-M GEMM (``kernels/blackwell/fp8_block_scale_low_m_gemm``)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm as _gemm
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..quantization.fp8_head import BLOCK, dequantize_head, pow2, scale_bytes

#: The LM head shard of GLM-5.3-Flash at TP4: 154880 / 4 vocabulary rows of hidden 4096.
GLM_HEAD = dict(n=38720, k=4096)

#: Largest row count the op takes; a draft pass has one row per request.
MAX_ROWS = _gemm.MAX_M

#: Kernel specialization per token tile (the row count rounded up to ``_gemm.mma_n_for`` up to 32
#: rows, ``_gemm.mid_mma_n_for`` above). Every tactic streams the whole K per CTA (no split-K), and
#: up to 224 rows two CTAs fit one SM: on GB300 (152 SMs) the 303 weight tiles of the head shard
#: then run as one wave. Measured on GB300 for that shard (CUDA graph, weights not L2-resident) at
#: 24.6 us for 1 to 16 rows, 25.0 us at 32, 27.6 us at 64, 28.4 us at 96, 30.1 us at 128, 34.0 us at
#: 192 and 39.2 us at 256 (160 and 224 rows: the same rule, not measured), against 44 to 54 us for
#: the BF16 head.
_TACTICS = {
    8: _gemm.LowMTactic(mma_n=8, split_k=1, a_stages=4, x_stages=4, b_stages=4, quant_warps=4),
    16: _gemm.LowMTactic(mma_n=16, split_k=1, a_stages=4, x_stages=4, b_stages=4, quant_warps=8),
    32: _gemm.LowMTactic(
        mma_n=32, split_k=1, a_stages=4, x_stages=4, b_stages=2, quant_warps=8, quant_groups=2
    ),
    64: _gemm.MidMTactic(mma_n=64, split_k=1, a_stages=4, b_stages=2),
    96: _gemm.MidMTactic(mma_n=96, split_k=1, a_stages=4, b_stages=2),
    128: _gemm.MidMTactic(mma_n=128, split_k=1, a_stages=3, b_stages=2),
    160: _gemm.MidMTactic(mma_n=160, split_k=1, a_stages=3, b_stages=2),
    192: _gemm.MidMTactic(mma_n=192, split_k=1, a_stages=2, b_stages=2),
    224: _gemm.MidMTactic(mma_n=224, split_k=1, a_stages=2, b_stages=2),
    256: _gemm.MidMTactic(mma_n=256, split_k=1, a_stages=4, b_stages=3),
}


def tactic(m: int) -> "_gemm.LowMTactic | _gemm.MidMTactic":
    """The kernel specialization ``m`` rows run (1 <= m <= MAX_ROWS)."""
    bucket = _gemm.mma_n_for(m) if m <= 32 else _gemm.mid_mma_n_for(m)
    return _TACTICS[bucket]


class Fp8HeadGemm(OpWrapper):
    """``x @ dequant(codes, scales).T`` for BF16 rows ``x [M, K]`` and an FP8 head copy
    (``ops/quantization/fp8_head``): E4M3 ``codes [N, K]`` and DeepGEMM-packed UE8M0 ``scales``
    (int32 ``[N, ceil(K / 512)]``, strides ``(1, N)``) with one power of two per 128 x 128 block.
    Returns new BF16 logits ``[M, N]``.

    The kernel quantizes each row of ``x`` to MXFP8 (E4M3 with one UE8M0 scale per 32 values, the
    smallest power of two that keeps the group's maximum at most 448), multiplies the E4M3 codes
    exactly on tensor cores, accumulates in FP32 and rounds once to BF16. Each output row depends
    only on its own input row. ``tactic`` picks the kernel and its tile by the row count."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one row: a draft pass of one request", spec=dict(m=1, **GLM_HEAD)),
        Cell(why="16 rows: the last row count of the 16-row tile", spec=dict(m=16, **GLM_HEAD)),
        Cell(why="28 rows: a partial 32-row tile", spec=dict(m=28, **GLM_HEAD)),
        Cell(
            why="33 rows: the first row count of the two-kernel path", spec=dict(m=33, **GLM_HEAD)
        ),
        Cell(why="96 rows: the RL rollout engine's largest batch", spec=dict(m=96, **GLM_HEAD)),
        Cell(why="256 rows: the largest row count", spec=dict(m=256, **GLM_HEAD)),
        Cell(why="a small shard whose last weight tile is partial", spec=dict(m=5, n=208, k=512)),
    )

    note = """
    Source: the CuTe DSL kernels `Fp8BlockScaleLowMGemmKernel` (up to 32 rows, the rows quantized
    inside the GEMM) and `MxFp8QuantKernel` + `Fp8BlockScaleMidMGemmKernel` (33 to 256 rows, chained
    with programmatic dependent launch) behind `run_low_m_gemm`. Each tactic compiles once, at
    `precompile` (about 0.3 s each); the row count is a runtime argument. The weight is streamed
    before the kernel waits on the previous grid. The output is allocated per call, inside a CUDA
    graph capture from the graph's pool.

    The weight-scale operand is the copy's block exponent replicated over each block's rows, which
    the kernel reads once per 128-row tile and K tile; the activation scales are its own. A row
    group whose maximum is below about 1e-4 takes the scale of that floor.

    Tactics: measured on GB300 (152 SMs). With fewer SMs the 303 weight tiles of the head shard
    take a second, partial wave.
    """

    def __call__(self, x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], codes.shape[0]), dtype=torch.bfloat16, device=x.device)
        return _gemm.run_low_m_gemm(
            x, codes, scales, out, tactic=tactic(x.shape[0]), use_pdl=TRTLLM_ENABLE_PDL
        )

    def reference(self, x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """The kernel's MXFP8 rows (``mxfp8_quantize_reference``, the kernel's arithmetic) times the
        dequantized copy, one IEEE FP32 matmul, one rounding to BF16."""
        m, k = x.shape
        xq, xs = _gemm.mxfp8_quantize_reference(x)
        rows = xq.float().view(m, k // _gemm.SF_VEC, _gemm.SF_VEC)
        rows = (rows * pow2(xs.to(torch.int32) - 127).unsqueeze(-1)).view(m, k)
        with true_fp32_matmul():
            return (rows @ dequantize_head(codes, scales).t()).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
        """The kernels read every operand through a raw pointer with a fixed layout.

        A strided ``x`` or ``codes`` is read as if dense, and scales in another layout are read as
        packed bytes of the wrong blocks; ``check_inputs`` states the layouts. The weight-scale
        operand must be uniform over each 128-row block: the kernel reads one row of it per tile."""
        _gemm.check_inputs(x, codes, scales)
        assert 1 <= x.shape[0] <= MAX_ROWS, f"{x.shape[0]} rows (1 to {MAX_ROWS})"
        rows = scale_bytes(scales)
        n = rows.shape[0]
        blocks = -(-n // BLOCK)
        tiled = torch.nn.functional.pad(rows, (0, 0, 0, blocks * BLOCK - n), value=0)
        first = (
            tiled.view(blocks, BLOCK, -1)[:, :1].expand(-1, BLOCK, -1).reshape(-1, rows.shape[1])
        )
        assert torch.equal(rows, first[:n]), "the weight scales differ within a 128-row block"

    def precompile(self, codes: torch.Tensor, scales: torch.Tensor, max_rows: int) -> int:
        """Compile every kernel the op launches for 1 to ``max_rows`` rows of this copy, by one
        call per tactic on zero rows; returns the number of tactics."""
        rows = sorted({tactic(m).mma_n for m in range(1, min(max_rows, MAX_ROWS) + 1)})
        for m in rows:
            x = torch.zeros(
                (min(m, max_rows), codes.shape[1]), dtype=torch.bfloat16, device=codes.device
            )
            self(x, codes, scales)
        torch.cuda.synchronize(codes.device)
        return len(rows)


fp8_head_gemm = Fp8HeadGemm()
