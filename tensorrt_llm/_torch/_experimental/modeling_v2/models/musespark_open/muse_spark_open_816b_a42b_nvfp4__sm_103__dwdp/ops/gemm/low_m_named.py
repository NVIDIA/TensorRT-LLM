# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 ``y = x @ weight.T`` for at most 32 rows on a built-in low-M runner named by the caller.

The built-in low-M dispatcher (``_torch/modules/low_m_gemm.py``) races three runners per
``(M bucket, K, N)`` -- cuBLAS (``torch.mm``), flashinfer's CuTe-DSL split-K tensor-core
kernel and its SIMT direct kernel -- through the autotuner and launches the winner with
the winning tactic, the choice kept per rank. This entry launches one of those runners
with a tactic the caller names, through the runner classes themselves, so the kernel and
its launch are exactly what the dispatcher would launch for that (runner, tactic): same
bits. The dep8 target's ``dense_gemm_table`` names them per (site, rows), the same on every
rank (``kernels/dense_gemm_table/table.py``).
"""

from __future__ import annotations

from typing import Any, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import (
    Arch,
    Cell,
    OpWrapper,
    true_fp32_matmul,
)

#: The built-in runner families this entry launches, by the name the table uses.
CUBLAS = "cublas"
SPLITK = "splitk"
DIRECT = "direct"
RUNNERS = (CUBLAS, SPLITK, DIRECT)
#: The tactic length of each family: cuBLAS has one sentinel tactic; split-K is
#: ``(mma_m, mma_n, split_k, ab_stages)``; direct is ``(block_size, outputs_per_block, rows_per_block)``.
TACTIC_LENGTH = {CUBLAS: 1, SPLITK: 4, DIRECT: 3}
#: The built-in dispatcher's row limit (``low_m_gemm._MAX_M``).
MAX_ROWS = 32

#: One runner object per (family, PDL): the built-in classes hold only these two facts.
_RUNNERS: dict = {}


def runner(name: str, enable_pdl: bool) -> Any:
    """The built-in runner object of family ``name`` (no bias) with PDL ``enable_pdl``."""
    key = (name, bool(enable_pdl))
    found = _RUNNERS.get(key)
    if found is None:
        from tensorrt_llm._torch.modules import low_m_gemm as builtin

        if name == CUBLAS:
            found = builtin._CuBLASGemmRunner(has_bias=False)
        elif name == SPLITK:
            found = builtin._SplitKGemmRunner(has_bias=False, pdl=bool(enable_pdl))
        elif name == DIRECT:
            found = builtin._DirectGemmRunner(pdl=bool(enable_pdl))
        else:
            raise ValueError(f"low_m_named: unknown runner {name!r} (known: {RUNNERS})")
        _RUNNERS[key] = found
    return found


def takes(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the built-in dispatcher's candidate check admits these operands (no bias):
    BF16, contiguous, 32-byte aligned, ``x [M, K]`` with 1 <= M <= 32 and K % 128 == 0."""
    return (
        x.dim() == 2
        and weight.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == weight.shape[1]
        and x.shape[1] % 128 == 0
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
    )


def tactic_compatible(name: str, tactic: Tuple[int, ...], m: int, k: int, n: int) -> bool:
    """Whether a direct tactic serves the runtime ``m`` (the built-in dispatcher's re-check);
    always True for cuBLAS and split-K, whose tactics serve every M of their bucket."""
    if name != DIRECT:
        return True
    from flashinfer.gemm.kernels.dense_bf16_gemm_direct import DirectTactic, validate_tactic

    try:
        validate_tactic(DirectTactic(*tactic), m, n, k)
    except (TypeError, ValueError):
        return False
    return True


class LowMNamed(OpWrapper):
    """``x [M, K] @ weight [N, K].T -> [M, N]`` BF16 on the built-in runner ``name`` at ``tactic``."""

    ARCHS = frozenset({Arch.SM_107})

    # The four dense projections of the dep8 target at the row counts where the table's
    # family or tactic changes (the dispatcher's buckets: 1..8 exact, 9..16, 17..32).
    CELLS: Tuple[Cell, ...] = (
        Cell(
            why="qkv+gate 18432x8192, one decode row: the direct SIMT kernel",
            spec=dict(n=18432, k=8192, m=1, name=DIRECT, tactic=(256, 2, 1)),
        ),
        Cell(
            why="qkv+gate at 3 rows: split-K with split_k 1",
            spec=dict(n=18432, k=8192, m=3, name=SPLITK, tactic=(64, 8, 1, 12)),
        ),
        Cell(
            why="o_proj 8192x8192 at 8 rows: split-K with split_k 4",
            spec=dict(n=8192, k=8192, m=8, name=SPLITK, tactic=(128, 8, 4, 6)),
        ),
        Cell(
            why="o_proj at 9 and 16 rows (bucket 16): cuBLAS",
            spec=dict(n=8192, k=8192, m=9, name=CUBLAS, tactic=("cublas",)),
        ),
        Cell(
            why="o_proj at 32 rows: split-K (64, 32, 1, 8)",
            spec=dict(n=8192, k=8192, m=32, name=SPLITK, tactic=(64, 32, 1, 8)),
        ),
        Cell(
            why="pool 4096x8192 at 17 rows (bucket 32): split-K with split_k 2",
            spec=dict(n=4096, k=8192, m=17, name=SPLITK, tactic=(64, 32, 2, 8)),
        ),
        Cell(
            why="unpool 8192x4096 at 2 rows: direct with 2 rows per block",
            spec=dict(n=8192, k=4096, m=2, name=DIRECT, tactic=(128, 4, 2)),
        ),
        Cell(
            why="unpool at 32 rows: cuBLAS",
            spec=dict(n=8192, k=4096, m=32, name=CUBLAS, tactic=("cublas",)),
        ),
    )

    note = """
    Metadata consumed: none. Launches ``tensorrt_llm._torch.modules.low_m_gemm``'s
    ``_CuBLASGemmRunner`` (``torch.mm``), ``_SplitKGemmRunner`` (flashinfer
    ``run_splitk_dense``) or ``_DirectGemmRunner`` (flashinfer ``run_direct_dense``) --
    the built-in dispatcher's candidates, read-only use of their private classes -- with
    the weight as the ``[K, N]`` column-major view and a fresh output per call. The
    CuTe-DSL kernels JIT-compile per (tactic, shape) on first use, so the first call of a
    (tactic, shape) must not be inside a CUDA-graph capture.

    Numerics: the runner's own; for a given (runner, tactic) the bits are the built-in
    dispatcher's for the same operands (its test compares them). fp32 accumulation, one
    rounding to BF16; split-K and direct differ from cuBLAS in the K order.

    PDL: split-K and direct are launched with the PDL attribute when ``enable_pdl`` is
    set (``TRTLLM_ENABLE_PDL``); cuBLAS without it.

    Hard limits: ``takes`` (BF16, contiguous, 32-byte aligned, 1 <= M <= 32,
    K % 128 == 0), no bias; a direct tactic must serve the runtime M
    (``tactic_compatible``).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        name: str,
        tactic: Tuple[Any, ...],
        enable_pdl: bool,
    ) -> torch.Tensor:
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        # DLPack refuses tensors that require grad; a Linear weight may still carry it.
        return runner(name, enable_pdl).forward(
            [x.detach(), weight.detach().t()],
            tactic=tuple(tactic) if name != CUBLAS else -1,
            out=out,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        name: str,
        tactic: Tuple[Any, ...],
        enable_pdl: bool,
    ) -> torch.Tensor:
        """fp32 product, one rounding to BF16. ``name``, ``tactic`` and ``enable_pdl`` are ignored."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        name: str,
        tactic: Tuple[Any, ...],
        enable_pdl: bool,
    ) -> None:
        if not takes(x, weight):
            raise ValueError(
                "operands must be BF16, contiguous, 32-byte aligned, x [1..32, K] with K % 128 == 0 "
                f"matching weight [N, K]; got x {tuple(x.shape)} {x.dtype}, weight "
                f"{tuple(weight.shape)} {weight.dtype}"
            )
        if name not in RUNNERS or len(tuple(tactic)) != TACTIC_LENGTH[name]:
            raise ValueError(f"unknown runner/tactic {name!r} {tuple(tactic)}")
        m, k = int(x.shape[0]), int(x.shape[1])
        if not tactic_compatible(name, tuple(tactic), m, k, int(weight.shape[0])):
            raise ValueError(f"direct tactic {tuple(tactic)} does not serve M={m}")


low_m_named = LowMNamed()
