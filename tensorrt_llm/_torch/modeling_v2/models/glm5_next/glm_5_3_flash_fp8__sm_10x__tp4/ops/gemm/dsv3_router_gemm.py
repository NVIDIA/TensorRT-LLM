# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MoE router logits: BF16 hidden rows times the column-major BF16 router weight, FP32 out: the
trtllm dsv3_router_gemm_op (a small-M kernel for the router shapes it is built for, cuBLASLt
otherwise), or on GB300 for decode-sized steps the target's cluster split-K kernel."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .low_m_bf16_gemm import gb300_gemms

#: GLM-5.3-Flash's router: hidden 4096 -> 288 routed experts, replicated on every rank.
GLM_ROUTER = dict(hidden=4096, experts=288)

#: The cluster split-K kernel's config for the router (``kernels/gemm/splitk_chunked``): 64 experts by
#: 24 rows per CTA, K in 4 even chunks over a cluster, 6 pipeline stages. One config serves every row
#: count it takes, so a row's logits do not depend on the other rows of the step.
SPLITK_CONFIG = (64, 24, 4, 6)
#: Row counts the split-K kernel takes on GB300; fewer take the small-M kernel, more cuBLASLt.
SPLITK_ROWS = range(12, 129)
#: The kernel reads its operands with 32-byte vector loads.
_ALIGN = 32


def splitk_router(mat_a: torch.Tensor, mat_b: torch.Tensor, bias, out_dtype) -> bool:
    """Whether the call runs the split-K kernel: GB300 (``gb300_gemms``), no bias, FP32 out, BF16 operands with a dense
    ``[M, K]`` ``mat_a`` and the ``[N, K]`` weight's transpose as ``mat_b``, both 32-byte aligned, and an
    M in ``SPLITK_ROWS``."""
    return (
        bias is None
        and out_dtype == torch.float32
        and gb300_gemms()
        and mat_a.dim() == 2
        and mat_a.shape[0] in SPLITK_ROWS
        and mat_a.dtype == mat_b.dtype == torch.bfloat16
        and mat_a.stride() == (mat_a.shape[1], 1)
        and mat_b.stride() == (1, mat_b.shape[0])
        and mat_a.shape[1] % 128 == 0
        and mat_a.data_ptr() % _ALIGN == 0
        and mat_b.data_ptr() % _ALIGN == 0
    )


class Dsv3RouterGemm(OpWrapper):
    """`mat_a @ mat_b (+ bias)`, accumulated in fp32: one `dsv3_router_gemm_op` call, or on GB300
    for the decode steps' row counts one launch of the target's cluster split-K kernel.

    `mat_a` is `[M, K]` row-major, `mat_b` is `[K, N]` read column-major -- the stored
    `[N, K]` router weight's `.t()`, so no transpose kernel runs. GLM-5.3-Flash calls it with
    BF16 `[M, 4096]` hidden rows, its BF16 `[288, 4096]` router weight `.t()`, no bias and
    `out_dtype=torch.float32`: FP32 `[M, 288]` logits, the input of the in-kernel routing of
    `fp8_block_scale_moe_runner`.

    Three kernels behind one call, all fp32-accumulated over exact bf16 products:

    * On GB300 (sm_103), `M` in `SPLITK_ROWS`, BF16 operands, FP32 out, no bias, a dense
      `[M, K]` `mat_a` and the `[N, K]` weight's `.t()` as `mat_b`, both 32-byte aligned, and
      `K % 128 == 0` (`splitk_router`): the cluster split-K kernel of `kernels/gemm/splitk_chunked`
      at `SPLITK_CONFIG`. Each CTA of a cluster of 4 accumulates one quarter of K on the tensor
      cores for 64 experts by 24 rows; rank 0 adds the other quarters in rank order with IEEE
      fp32 adds and stores FP32. The config is the same at every such M, so a row's logits do
      not depend on the step's other rows, and the result does not depend on scheduling.
    * Otherwise `1 <= M <= 16`, BF16 operands, FP32 out, no bias, and `(K, N)` one of the
      shapes the op is built for -- `(4096, 288)` is GLM-5.3-Flash's -- run a small-M kernel
      (`invokeRouterGemm`): one 128-thread CTA per expert column, each thread summing 32
      products in order with IEEE fp32 adds, then a warp butterfly and a 4-warp sum.
    * Everything else falls back to cuBLASLt (`cublas_mm_out`, compute type 32F) on the
      tensor cores, whose fp32 accumulation is coarser than IEEE round-to-nearest -- tens of
      fp32 ulp of the row scale at GLM's shape rather than about one: at GLM's shape, every
      step of more than 16 rows (beyond `SPLITK_ROWS` on GB300), and any call with a bias or
      a non-FP32 output.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # Only GLM-5.3-Flash calls this entry. Its own cells are the boundaries between the
    # kernels at GLM's router shape; the target's row counts are in the test.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="11 rows: the small-M kernel's last row count on GB300",
            spec=dict(rows=11, **GLM_ROUTER),
        ),
        Cell(
            why="16 rows: the small-M kernel's last row count (split-K on GB300)",
            spec=dict(rows=16, **GLM_ROUTER),
        ),
        Cell(
            why="17 rows: the first row count on the cuBLASLt fallback (split-K on GB300)",
            spec=dict(rows=17, **GLM_ROUTER),
        ),
        Cell(
            why="129 rows: the first row count on the cuBLASLt fallback on GB300",
            spec=dict(rows=129, **GLM_ROUTER),
        ),
    )

    note = """
    Source: compiled-in C++, `torch.ops.trtllm.dsv3_router_gemm_op` (thop/dsv3RouterGemmOp.cpp).
    The small-M kernel is instantiated per row count (1..16) and per built-in `(K, N)`; the
    `(4096, 288)` instantiation is GLM-5.3-Flash's. Above 16 rows, or for any other shape,
    dtype, output dtype or a bias, the op runs cuBLASLt instead -- slower at small M, and
    accumulated on the tensor cores. The split-K kernel (CuTe DSL, FlashInfer's cluster
    split-K GEMM) compiles on its first call, which `precompile` makes at load; it is launched
    with PDL as `TRTLLM_ENABLE_PDL` says and reads the weight before its dependency wait. The
    kernels' logits are not bitwise equal; all stay within a few times 1e-5 of the row scale
    (the test's band), far below what a bf16 rounding of the logits would move.

    Layout handling is the op's own and loud: `mat_a` must have a unit column stride and
    `mat_b` a unit row stride (it raises otherwise); an operand with padded rows or a
    misaligned start is copied into a dense 16-byte-aligned layout before either kernel
    reads it. So no layout guard is needed.

    The output is a new `[M, N]` tensor in `out_dtype` (default `mat_a.dtype`). For the
    routing that consumes it the FP32 output is what matters: rounding the logits to bf16 can
    reorder near-equal experts.

    Not certified: a bias (it goes to the same cuBLASLt call as `cublas_mm`, whose hazards
    `is_valid` repeats), outputs other than FP32, operand dtypes other than BF16, router
    shapes other than GLM-5.3-Flash's, CUDA-graph capture of the op's own kernels (the
    split-K kernel's is tested).
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if splitk_router(mat_a, mat_b, bias, out_dtype):
            from ...kernels.gemm.splitk_chunked import run_chunked_splitk

            out = torch.empty(
                (mat_a.shape[0], mat_b.shape[1]), dtype=torch.float32, device=mat_a.device
            )
            return run_chunked_splitk(
                mat_a, mat_b.detach(), out, get_env_enable_pdl(), SPLITK_CONFIG
            )
        return torch.ops.trtllm.dsv3_router_gemm_op(mat_a, mat_b, bias, out_dtype)

    def precompile(self, mat_b: torch.Tensor) -> int:
        """Compile the split-K kernel for the router weight's `.t()` `mat_b`: one FP32-out call on
        zeros per row count of `SPLITK_ROWS` that takes it. Returns the number of such calls; run
        it outside CUDA-graph capture."""
        rows = torch.zeros(
            (SPLITK_ROWS[-1], mat_b.shape[0]), dtype=mat_b.dtype, device=mat_b.device
        )
        calls = 0
        for m in SPLITK_ROWS:
            if splitk_router(rows[:m], mat_b, None, torch.float32):
                self(rows[:m], mat_b, None, torch.float32)
                calls += 1
        if calls:
            torch.cuda.synchronize()
        return calls

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Accumulated in float64 and rounded once to `out_dtype`.

        The op's own output is FP32, so an fp32-accumulated reference would be no more
        accurate than the op and the test's band would measure the reference. In float64 the
        bf16 products and their 4096-term sums are exact to well below one fp32 ulp, and no
        TF32 setting applies.
        """
        ref = mat_a.double() @ mat_b.double()
        if bias is not None:
            ref = ref + bias.double()
        return ref.to(out_dtype if out_dtype is not None else mat_a.dtype)

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Only the bias can be wrong without a loud error.

        Every layout mistake the op either rejects or repairs (see the note). A bias sends the
        call to the cuBLASLt epilogue that `cublas_mm` runs, which takes a bias of the wrong
        dtype or shape and returns a wrong answer, and ignores a bias on fp32 operands; those
        conditions are repeated here from that entry. GLM-5.3-Flash passes no bias.
        """
        if bias is None:
            return
        out_dt = out_dtype if out_dtype is not None else mat_a.dtype
        assert mat_a.dtype != torch.float32, "bias is silently ignored for fp32 inputs"
        assert bias.dtype == out_dt, f"bias dtype {bias.dtype} must equal the output dtype {out_dt}"
        assert bias.shape == (mat_b.shape[1],) and bias.is_contiguous(), (
            "bias must be a contiguous [N] tensor"
        )


dsv3_router_gemm = Dsv3RouterGemm()
