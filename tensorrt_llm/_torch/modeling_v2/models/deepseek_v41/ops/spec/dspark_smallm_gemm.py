# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's BF16 attention projections ``wq_b`` and the grouped ``wo_a`` at attention-DP decode rows as one
SM107 small-M GEMM launch each (``speculative/dspark_smallm_gemm_sm107.py``), bit for bit the stock call."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec import sm107_kernel_available

#: A step's draft rows the draft routes here: one M group of the kernel (<= 256), from where it beats the stock call.
MIN_ROWS = 129
MAX_ROWS = 256
WQ_B = (32768, 1280, 1)
WO_A = (1024, 4096, 8)


def _kernel():
    from tensorrt_llm._torch.speculative import dspark_smallm_gemm_sm107

    return dspark_smallm_gemm_sm107


class V41DSparkSmallMGemm(OpWrapper):
    """``out[:, g*N:(g+1)*N] = x[:, g*K:(g+1)*K] @ weight[g*N:(g+1)*N].T`` per group, all BF16: ``F.linear`` for one
    group, the draft's grouped ``torch.bmm`` written group-major into ``out`` for more."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MID DEP16 rank, cap 51 x k5: wq_b at 255 rows", spec=dict(shape="wq_b", rows=255)
        ),
        Cell(
            why="MID DEP16 rank, cap 42 x k5: wq_b at 210 rows", spec=dict(shape="wq_b", rows=210)
        ),
        Cell(
            why="the band's lower edge: wq_b at 129 rows (CTA 1 holds one row)",
            spec=dict(shape="wq_b", rows=129),
        ),
        Cell(why="the band's top: wq_b at 256 rows", spec=dict(shape="wq_b", rows=256)),
        Cell(why="MID DEP16 rank: the grouped wo_a at 255 rows", spec=dict(shape="wo_a", rows=255)),
        Cell(why="MID DEP16 rank: the grouped wo_a at 210 rows", spec=dict(shape="wo_a", rows=210)),
        Cell(
            why="strided rows: q_a's view of a fused q_a|wkv output feeding wq_b, out into a wider buffer",
            spec=dict(shape="wq_b", rows=200, x_stride=1792, out_stride=32768 + 64),
        ),
    )
    note = """
    Bitwise is the contract: the test compares every output's bits with the stock call's (F.linear / torch.bmm, the
    cuBLAS kernels the draft runs without split-K at these rows) on several input distributions, eager and in a CUDA
    graph with changed inputs. `reference` is the true-FP32 product rounded once to BF16; the stock call and this op
    both sit within one BF16 ulp of it (their FP32 sums differ from the true sum in order only).

    Compiled per (N, K, groups, PDL) on the first eager call; a capture before it raises, which the draft's per-shape
    eager warm-up provides. Not certified: rows above 256 (two M groups: refused by `takes`), other projection shapes
    (refused: no configuration).
    """

    @staticmethod
    def available() -> bool:
        """Whether this process can run the op: an SM107 device and a CuTe DSL build with tcgen05 (load time)."""
        return sm107_kernel_available(_kernel)

    @staticmethod
    def takes(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, groups: int = 1) -> bool:
        """Whether the draft routes this projection here: a configured shape, the kernel's layouts, the row band."""
        return MIN_ROWS <= x.shape[0] <= MAX_ROWS and _kernel().supported(x, weight, out, groups)

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, groups: int = 1
    ) -> torch.Tensor:
        _kernel().smallm_gemm(x, weight, out, groups)
        return out

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, groups: int = 1
    ) -> torch.Tensor:
        """The true-FP32 product of the BF16 operands, rounded once to BF16, per group (``out`` is not written)."""
        m = x.shape[0]
        n, k = weight.shape[0] // groups, weight.shape[1]
        with true_fp32_matmul():
            y = torch.bmm(
                x.float().view(m, groups, k).transpose(0, 1),
                weight.float().view(groups, n, k).transpose(1, 2),
            )
        return y.transpose(0, 1).reshape(m, groups * n).to(torch.bfloat16)

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, groups: int = 1
    ) -> None:
        # The kernel moves x / weight / out through TMA boxes of these layouts; outside them it touches the wrong bytes.
        assert _kernel().supported(x, weight, out, groups), (
            "a configured shape and the kernel's layouts"
        )
        # One M group: rows past 256 are never computed.
        assert x.shape[0] <= MAX_ROWS, "at most 256 rows"
        # out must not alias x or weight (the epilogue stores while other CTAs still read their operands).
        assert out.data_ptr() not in (x.data_ptr(), weight.data_ptr()), "out aliases an operand"


def stock(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, groups: int = 1
) -> torch.Tensor:
    """The draft's stock call for these operands (the bits the op must equal)."""
    if groups == 1:
        return torch.mm(x, weight.t(), out=out)
    m = x.shape[0]
    n, k = weight.shape[0] // groups, weight.shape[1]
    torch.bmm(
        x.view(m, groups, k).transpose(0, 1)
        if x.is_contiguous()
        else x.reshape(m, groups, k).transpose(0, 1),
        weight.view(groups, n, k).transpose(1, 2),
        out=out.view(m, groups, n).transpose(0, 1),
    )
    return out


v41_dspark_smallm_gemm = V41DSparkSmallMGemm()
