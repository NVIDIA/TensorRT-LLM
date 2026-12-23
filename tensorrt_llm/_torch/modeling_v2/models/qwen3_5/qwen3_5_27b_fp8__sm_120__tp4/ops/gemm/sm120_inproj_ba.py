# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 projection ``y[M, N] = x[M, K] @ W[N, K].T`` for the GDN ``in_proj_ba`` (N = 24 per rank at TP4, K = 5120).

cuBLAS runs this shape (M <= 64) with a 32-thread-per-CTA WMMA kernel. Here K is split over ``splits`` CTAs; each
accumulates an fp32 partial with ``mma.sync`` (bf16 in, fp32 accumulate). The last CTA to finish an output block
(a device-scope counter, reset by that CTA) sums the partials in fixed split order and writes BF16. One launch,
CUDA-graph safe, bitwise repeatable.

The product is not bit-identical to cuBLAS: only the fp32 summation order differs. Its error against an fp64
product is no larger than cuBLAS's.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.sm120_inproj_ba import ba_kernel

MAX_ROWS = 64
_ROW_BUCKETS = (16, 32, 64)

# (block_n, splits, block_k, num_warps, num_stages), tuned on RTX PRO 4500 (SM120), K = 5120.
_CFG_SMALL = (32, 40, 64, 4, 3)
_CFG_LARGE = (32, 2, 128, 4, 4)


def _cfg(n: int) -> tuple[int, int, int, int, int]:
    return _CFG_SMALL if n <= 128 else _CFG_LARGE


class BaWorkspace:
    """Split-K partial sums and arrival counters of one weight shape ``n``, one pair per row bucket.

    Owned by the caller (one per model, allocated after weight loading and before CUDA-graph capture) and
    passed to every call. The counters must start at zero; the last CTA of an output block resets its own.
    Launches that share a workspace must be ordered on one stream.
    """

    def __init__(self, n: int, device: torch.device | str) -> None:
        bn, splits = _cfg(n)[:2]
        self.n = n
        nblocks = triton.cdiv(n, bn)
        self._buckets = {
            bm: (
                torch.empty(nblocks * splits * bm * bn, dtype=torch.float32, device=device),
                torch.zeros(nblocks, dtype=torch.int32, device=device),
            )
            for bm in _ROW_BUCKETS
        }

    def get(self, bm: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._buckets[bm]


def supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel serves these operands; a caller falls back to its GEMM otherwise."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.dim() == 2
        and weight.dim() == 2
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and 1 <= x.shape[0] <= MAX_ROWS
    ):
        return False
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        return False
    _, splits, bk, _, _ = _cfg(weight.shape[0])
    return x.shape[1] % (splits * bk) == 0


def _cell(why: str, m: int, n: int = 24) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=n, k=5120))


class Sm120InprojBa(OpWrapper):
    """``x @ weight.T`` in BF16, fp32 split-K accumulation, one rounding: ``x`` ``[M, K]``, ``weight``
    ``[N, K]``, a fresh ``[M, N]`` BF16 result. ``workspace`` is the caller's `BaWorkspace` for this ``N``.
    Up to ``MAX_ROWS`` rows the split-K kernel runs; more rows run a plain BF16 GEMM (``F.linear``)."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("decode M=1, the per-rank in_proj_ba (N=24)", 1),
        _cell("decode M=4 (MTP-3 verify of one request)", 4),
        _cell("decode M=16, the first row bucket's edge", 16),
        _cell("decode M=17, the second row bucket", 17),
        _cell("decode M=64, the kernel's last row", 64),
        _cell("M=65, one row past the kernel: the BF16 GEMM", 65),
        _cell("N=128, the largest narrow-split width", 8, n=128),
        _cell("N=256, the two-split width", 8, n=256),
    )

    note = """
    Metadata consumed: none.

    Preconditions: SM120, BF16 operands, dense row-major `x` and `weight`, M >= 1 (M > 64 runs the BF16 GEMM),
    K a multiple of `splits * block_k` (2560 for N <= 128, 256 otherwise; 5120 satisfies both),
    `workspace` built for this N. `supports` states them for the kernel rows; the op does not check them.

    Numerics: products exact in fp32, fp32 sums in split order, one BF16 rounding. Bitwise repeatable; not
    bit-identical to cuBLAS (summation order only).
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, workspace: BaWorkspace
    ) -> torch.Tensor:
        m, k = x.shape
        if (
            m > MAX_ROWS
        ):  # the split-K kernel is for decode batches; a larger batch is a plain BF16 GEMM
            return F.linear(x, weight)
        n = weight.shape[0]
        bn, splits, bk, nw, ns = _cfg(n)
        bm = max(16, triton.next_power_of_2(m))
        nblocks = triton.cdiv(n, bn)
        ws, cnt = workspace.get(bm)
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        ba_kernel[(splits, nblocks)](
            x,
            weight,
            y,
            ws,
            cnt,
            m,
            n,
            k,
            k // splits,
            SPLITS=splits,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=nw,
            num_stages=ns,
        )
        return y

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, workspace: BaWorkspace
    ) -> torch.Tensor:
        """fp32-accumulated (TF32 off), one rounding. ``workspace`` is ignored."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(x.dtype)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, workspace: BaWorkspace) -> None:
        assert x.dim() == 2 and x.shape[0] >= 1, "x must be [M, K] with M >= 1"
        if x.shape[0] <= MAX_ROWS:
            assert supports(x, weight), (
                "x and weight must be dense BF16 on SM120, K a multiple of the split width"
            )
        assert workspace.n == weight.shape[0], "workspace was built for another N"


sm120_inproj_ba = Sm120InprojBa()
