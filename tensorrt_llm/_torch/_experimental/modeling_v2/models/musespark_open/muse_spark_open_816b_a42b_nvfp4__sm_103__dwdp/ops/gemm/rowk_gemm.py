# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 ``y = x @ weight.T`` for at most 32 rows on the row-balanced one-wave kernel (``_rowk``).

At M <= 32 the dep8 dense projections only stream their weights, and one SM streams
far less than its share of the HBM bandwidth, so every SM must stay busy to the end with no
global reduction at the tail: ``_rowk/kernel.py`` gives each cluster a contiguous block
of weight rows over the whole K. The dep8 target runs it on the qkv+gate projection at
8 and 9..32 rows (``kernels/dense_gemm_table``), where it is bitwise the split-K kernel
the built-in dispatcher picks there (split_k 1: the same per-element K order) and faster
in place.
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

#: The (N, K) shapes the kernel is offered for: qkv+gate, o_proj, pooler, unpooler.
SHAPES = frozenset({(18432, 8192), (8192, 8192), (4096, 8192), (8192, 4096)})
#: The kernel's row limit.
MAX_ROWS = 32

_CAPTURE_MISS_LOGGED = [False]


def _kernel():
    from ._rowk import kernel

    return kernel


def num_sms(device: torch.device) -> int:
    return _kernel()._dep8_num_sms(device.index or 0)


def tactic_error(tactic: Tuple[int, int, int], m: int, n: int, k: int, sms: int) -> Any:
    """Why ``(split, ab_stages, ctas)`` cannot serve ``m x k -> n`` on ``sms`` SMs, or None."""
    kern = _kernel()
    try:
        kern._dep8_validate_tactic(kern._Dep8RowKTactic(*tactic), m, n, k, sms)
    except (TypeError, ValueError) as error:
        return str(error)
    return None


def takes(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """BF16, ``x [1..32, K]`` contiguous, ``weight [N, K]`` contiguous with (N, K) in ``SHAPES``."""
    return (
        x.dim() == 2
        and weight.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and (int(weight.shape[0]), int(weight.shape[1])) in SHAPES
        and int(x.shape[1]) == int(weight.shape[1])
        and 1 <= int(x.shape[0]) <= MAX_ROWS
        and x.is_contiguous()
        and weight.is_contiguous()
    )


class RowKGemm(OpWrapper):
    """``x [M, K] @ weight [N, K].T -> [M, N]`` BF16 on the row-balanced kernel at ``tactic``."""

    ARCHS = frozenset({Arch.SM_107})

    # The three cells the dep8 table ships (qkv+gate at the dispatcher's buckets 8, 16 and
    # 32) at the rows that bound each bucket, plus the split-2 variant the kernel offers.
    CELLS: Tuple[Cell, ...] = (
        Cell(
            why="qkv+gate 18432x8192 at 8 rows (bucket 8): tactic (1, 13, 212)",
            spec=dict(n=18432, k=8192, m=8, tactic=(1, 13, 212)),
        ),
        Cell(
            why="qkv+gate at 9 rows, the low end of bucket 16: tactic (1, 12, 212)",
            spec=dict(n=18432, k=8192, m=9, tactic=(1, 12, 212)),
        ),
        Cell(
            why="qkv+gate at 16 rows: tactic (1, 12, 212)",
            spec=dict(n=18432, k=8192, m=16, tactic=(1, 12, 212)),
        ),
        Cell(
            why="qkv+gate at 17 rows, the low end of bucket 32: tactic (1, 11, 212)",
            spec=dict(n=18432, k=8192, m=17, tactic=(1, 11, 212)),
        ),
        Cell(
            why="qkv+gate at 32 rows, the decode step of the workload: tactic (1, 11, 212)",
            spec=dict(n=18432, k=8192, m=32, tactic=(1, 11, 212)),
        ),
        Cell(
            why="o_proj 8192x8192 at 32 rows with the two-CTA (split 2) DSMEM reduction",
            spec=dict(n=8192, k=8192, m=32, tactic="split2"),
        ),
    )

    note = """
    Metadata consumed: none. The weight's tensor maps (128 B each, per weight and box
    height) are encoded on the host by the first eager call (``__call__`` encodes them inline),
    copied to the device once and never modified or freed; a call inside a CUDA-graph capture that finds
    no map for its weight runs ``torch.mm`` instead (logged once; not this kernel's bits),
    so the first call per weight must be eager -- the engine's eager warm-up forwards
    before every capture are. The kernel JIT-compiles per (tile, stages, PDL, layouts) on
    first use.

    Numerics: fp32 accumulation in TMEM over the whole K per output row (split 1), one
    rounding to BF16: bitwise the flashinfer split-K kernel with split_k 1 at the tactics
    the dep8 table uses (the test compares them). Split 2 adds the two K halves in a fixed
    order; deterministic, not bitwise split 1.

    PDL: launched with the PDL attribute when ``enable_pdl``; weights (immutable) and the
    tensor-map prefetch are read before ``griddepcontrol.wait``, activations after it.

    Hard limits: ``takes``; ``tactic`` must validate (``tactic_error``) for the runtime M;
    ``ctas`` must not exceed the SM count; the grid is one CTA per SM, so a kernel
    co-running on another stream delays it (it cannot deadlock: no CTA waits outside its
    own cluster).
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        tactic: Tuple[int, int, int],
        enable_pdl: bool,
    ) -> torch.Tensor:
        kern = _kernel()
        m, k, n = int(x.shape[0]), int(x.shape[1]), int(weight.shape[0])
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        t = kern._Dep8RowKTactic(*tactic)
        kern._dep8_validate_tactic(t, m, n, k, kern._dep8_num_sms(x.device.index or 0))
        w = weight.detach()
        b_t = w.t()
        _, rows_box, mma_m = kern._dep8_geometry(n, t.ctas, t.split)
        desc = kern._DEP8_DESC_CACHE.get(kern._dep8_desc_key(w, rows_box))
        if desc is None:
            if torch.cuda.is_current_stream_capturing():
                if not _CAPTURE_MISS_LOGGED[0]:
                    _CAPTURE_MISS_LOGGED[0] = True
                    from tensorrt_llm.logger import logger

                    logger.warning(
                        "[musespark_open] dep8 rowk_gemm: tensor map of a weight first seen inside "
                        "CUDA-graph capture; this call runs torch.mm"
                    )
                torch.mm(x, b_t, out=out)
                return out
            kern._dep8_ensure_descs(w, t.ctas)
            desc = kern._DEP8_DESC_CACHE[kern._dep8_desc_key(w, rows_box)]
        tens, lds = kern._dep8_swap(x.detach(), b_t, out)
        fn = kern._dep8_compiled(
            x.dtype,
            mma_m,
            kern._dep8_mma_n_for(m),
            t.split,
            t.ab_stages,
            rows_box,
            bool(enable_pdl),
            lds,
        )
        stream = kern._dep8_cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn(*tens, kern.Int64(desc), kern.Int32(t.ctas), stream)
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        tactic: Tuple[int, int, int],
        enable_pdl: bool,
    ) -> torch.Tensor:
        """fp32 product, one rounding to BF16. ``tactic`` and ``enable_pdl`` are ignored."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        tactic: Tuple[int, int, int],
        enable_pdl: bool,
    ) -> None:
        if not takes(x, weight):
            raise ValueError(
                f"rowk_gemm takes BF16 x [1..{MAX_ROWS}, K] and weight [N, K] with (N, K) in "
                f"{sorted(SHAPES)}; got x {tuple(x.shape)} {x.dtype}, weight {tuple(weight.shape)}"
            )
        error = tactic_error(
            tuple(tactic), int(x.shape[0]), int(weight.shape[0]), int(x.shape[1]), num_sms(x.device)
        )
        if error is not None:
            raise ValueError(f"rowk_gemm tactic {tuple(tactic)}: {error}")


rowk_gemm = RowKGemm()
