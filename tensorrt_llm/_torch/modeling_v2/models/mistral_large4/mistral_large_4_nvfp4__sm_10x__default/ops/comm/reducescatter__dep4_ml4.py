# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sum across ranks and keep this rank's slice, via the trtllm reducescatter op.

Local variant for `mistral_large_4_nvfp4__sm_10x__default` (dep4 attention-DP
routed-expert partial reduce-scatter at hidden=6144, bfloat16, sizes=None,
4 ranks, decode graphs 1/2/4/8/16 and eager prefill up to rows_per_rank=32768).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The dtypes whose NCCL mapping performs the sum the caller means by it.
#: `getDtypeMap` in `cpp/tensorrt_llm/common/opUtils.cpp` is the whole table:
#: these entries land on a native NCCL float or int type, so `ncclSum` is a
#: float or integer sum of the values. Every other entry, and every dtype the
#: table omits, is refused below -- see `is_valid` for the two distinct ways
#: they go wrong.
_SUMMABLE_DTYPES = frozenset(
    {
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
        torch.int8,
        torch.uint8,
    }
)


class Reducescatter(OpWrapper):
    """Sum `input` across every rank in `group`, then keep this rank's slice.

    Every rank passes a tensor of the same full shape; the elementwise sum is
    split along dim 0 in ascending rank order and rank `i` of the group gets
    slice `i`. `sizes` gives each rank's slice height in that order, or is
    `None` when the split is even. The result is a freshly allocated tensor on
    every rank; `input` is left untouched.

    Origin: compiled-in C++ op `torch.ops.trtllm.reducescatter` (MPI session,
    `ReducescatterOp`) and `torch.ops.trtllm.reducescatter_pg` (boxed c10d
    ProcessGroup, `ReducescatterPgOp`), registered in
    `cpp/tensorrt_llm/thop/reducescatterOp.cpp`.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # Mistral Large 4 dep4 attention-DP routed-expert partial reduce-scatter:
    # hidden 6144, bfloat16, sizes=None (every rank pads to the step's max
    # per-rank row count before allgather and slices `[:rows]` after
    # reducescatter), world size 4. Covers decode CUDA-graph batch sizes
    # 1/2/4/8/16, unpadded small row counts 3/13, and eager prefill chunks
    # 2048/8192 up to max_num_tokens=32768 per rank (131072 input rows).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 dep4 decode graph batch 1: 1 row/rank (4 input rows), hidden 6144",
            spec=dict(rows_per_rank=1, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 2: 2 rows/rank (8 input rows), hidden 6144",
            spec=dict(rows_per_rank=2, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 unpadded small batch: 3 rows/rank (12 input rows), hidden 6144",
            spec=dict(rows_per_rank=3, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 4: 4 rows/rank (16 input rows), hidden 6144",
            spec=dict(rows_per_rank=4, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 8: 8 rows/rank (32 input rows), hidden 6144",
            spec=dict(rows_per_rank=8, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 unpadded small batch: 13 rows/rank (52 input rows), hidden 6144",
            spec=dict(rows_per_rank=13, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 16: 16 rows/rank (64 input rows), hidden 6144",
            spec=dict(rows_per_rank=16, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 eager prefill 2048 rows/rank (8192 input rows), hidden 6144",
            spec=dict(rows_per_rank=2048, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 eager prefill 8192 rows/rank (32768 input rows), hidden 6144",
            spec=dict(rows_per_rank=8192, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 max_num_tokens prefill 32768 rows/rank (131072 input rows), hidden 6144",
            spec=dict(rows_per_rank=32768, trailing=(6144,), dtype=torch.bfloat16, sizes=None),
        ),
    )

    note = """
    Compiled-in C++ op (`cpp/tensorrt_llm/thop/reducescatterOp.cpp`):
    `torch.ops.trtllm.reducescatter` (MPI session, `ReducescatterOp` via
    `ncclReduceScatter` for even splits / grouped `ncclReduce` for ragged) and
    `torch.ops.trtllm.reducescatter_pg` (boxed c10d `ProcessGroup`,
    `ReducescatterPgOp` via `mProcessGroup->reduce_scatter`). Both communicator
    flavors are driven by the matrix on 4x sm_103 GPUs and agree identically.

    Numerics (measured on 4x sm_103 GPUs, hidden=6144, bf16, `sizes=None`,
    inexact standard-normal payloads across rows_per_rank in {1, 16, 2048,
    32768}, both `reducescatter` and `reducescatter_pg`):
      - deterministic across repeated eager calls and captured CUDA-graph
        replays (bitwise equal between eager and captured replays);
      - exact match to ring-order sequential bf16 summation (ring_match=1.0000);
      - differs from fp32-accumulated exact sum on ~32.9%-33.2% of elements;
      - 0 elements exceed the sequential-summation bound `(WORLD-1)*u*sum|x_r|`,
        worst ratio 0.6248 (1 row) to 0.9388 (32768 rows);
      - distribution vs fp32 exact sum: rel_l2=2.681e-3..2.695e-3,
        cosine_similarity=0.9999964..0.9999965.
    On exact-sum payloads (multiples of 1/8 with |k| <= 31), every certified
    cell matches `reference` bitwise (atol=0, rtol=0).

    The ragged form and dtypes other than bf16 work and are exercised by the
    shared catalog op matrix, but Mistral Large 4 dep4 reaches only
    `sizes=None`, `bfloat16`, `trailing=(6144,)`, world size 4, so they are not
    cells here. CUDA graph behaviour -- capture at ML4 decode batch sizes
    {1, 2, 4, 8, 16} (including full 71 MoE layers per decode graph, 355
    captured reduce-scatters in one shared pool), interleaved checked and burst
    replays, and eager prefill calls up to 32768 rows/rank -- is carried by the
    matrix's named checks rather than as a cell axis. Note that the MPI-session
    path builds `getComm(mGroup)` lazily on first use, so a warm-up precedes
    the first CUDA graph capture (whereas c10d `_pg` captures even a cold first
    call).

    Hard limits (sm_103, world size 4, hidden 6144, bf16):
      envelope max input   131072 x 6144 = 805,306,368 elements (1,610,612,736 B,
                           37.5% of 2^31 elements, 75.0% of 2^31 bytes)
      envelope max output  32768 x 6144 = 201,326,592 elements (402,653,184 B,
                           9.4% of 2^31 elements)
      2^31 element bound   rows_per_rank = floor(2^31 / (4 * 6144)) = 87381
                           (2.67x the 32768 max_num_tokens envelope; unprobed)
      index math           `ReducescatterOp` / `ReducescatterPgOp` use `int64_t`
                           shapes and `size_t` element counts (`output.numel()`,
                           `numel_base * split_size`); no fp32 index math.

    Not certified here: world sizes other than 4 (e.g. dep8 on 2 nodes),
    rows_per_rank > 32768, ragged `sizes` lists, dtypes other than bfloat16,
    sm_107, `torch.compile`.
    """

    def __call__(
        self,
        input: torch.Tensor,
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        """`process_group` selects the communicator flavor, mirroring the
        product router in `_torch/distributed/ops.py`: None runs the
        MPI-session symbol -- the one a dep4 serving world calls -- and a boxed
        c10d ProcessGroup runs the `_pg` symbol the non-MPI backends use.
        """
        if process_group is None:
            return torch.ops.trtllm.reducescatter(input, sizes, group)
        return torch.ops.trtllm.reducescatter_pg(input, sizes, group, process_group)

    def reference(
        self,
        contributions_to_this_slice: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """The sum of what every rank sent to this rank's slice.

        The documented exception to mirroring `__call__`, for the same reason as
        allgather: a collective's output is not a function of what the calling
        rank holds. It takes the one block each rank contributed to *this*
        position, in ascending rank order -- not their whole inputs, because a
        rank can regenerate exactly those WORLD blocks from the shared seed
        convention and never has to materialize anybody else's full tensor.

        Accumulated in fp32 (int64 for integer dtypes) and rounded once. The op
        sums in the input dtype in whatever order NCCL picks; on a cell's payload
        that costs nothing, because every partial sum there is exact in the input
        dtype either way -- which is what lets the matrix gate it bitwise.
        """
        first = contributions_to_this_slice[0]
        acc_dtype = torch.float32 if first.dtype.is_floating_point else torch.int64
        acc = torch.zeros(first.shape, dtype=acc_dtype, device=first.device)
        for block in contributions_to_this_slice:
            acc += block.to(acc_dtype)
        return acc.to(first.dtype)

    def is_valid(
        self,
        input: torch.Tensor,
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        # Each guard is for a violation measured to end in silent corruption, a
        # wedge, or a process kill rather than an error.
        assert input.dim() >= 1, (
            "input must have at least one dimension; a 0-d tensor segfaults inside "
            "ReducescatterOp::run_list"
        )
        assert input.is_contiguous(), (
            "input must be contiguous; the op reads it as packed memory and a "
            "strided view is silently reduced over the wrong elements"
        )
        # An allowlist rather than a list of known-bad dtypes, because the two
        # ways a dtype goes wrong here are both silent and the second is not
        # confined to this call:
        #
        #   mapped to the wrong arithmetic -- float8_e4m3fn and bool both land
        #   on ncclInt8, so ncclSum adds their raw bytes. fp8 comes back as
        #   nonsense and bool behaves like OR, neither with an error.
        #
        #   not in the map at all -- float64, quint4x2 and the rest reach
        #   `TorchUtils::dataType()`, which throws. That call is *inside* the
        #   group: reducescatterOp.cpp opens with ncclGroupStart(), converts,
        #   and the matching ncclGroupEnd() is never reached. The communicator
        #   is left mid-group, and the collectives after this one return invalid
        #   data. A guard here turns that into a Python error before the group
        #   opens.
        assert input.dtype in _SUMMABLE_DTYPES, (
            f"{input.dtype} is not summable by this op; it is accepted and then "
            f"either summed as raw bytes or thrown on inside an open NCCL group, "
            f"which corrupts later collectives. Reduce in one of "
            f"{sorted(str(d) for d in _SUMMABLE_DTYPES)} and cast afterwards"
        )
        if sizes is None:
            assert input.shape[0] % len(group) == 0, (
                f"input.shape[0]={input.shape[0]} must be divisible by "
                f"len(group)={len(group)} when sizes is None; the op takes "
                "shape[0] // len(group) rows per rank and silently drops the remainder"
            )
        else:
            assert len(sizes) == len(group), (
                f"len(sizes)={len(sizes)} must equal len(group)={len(group)}; a short "
                "list raises on the highest rank and wedges the others, a long one "
                "reduces more rows than the input holds and returns garbage"
            )
            assert sum(sizes) == input.shape[0], (
                f"sum(sizes)={sum(sizes)} must equal input.shape[0]={input.shape[0]}; "
                "the op sizes the reduction from `sizes` alone, so a short split "
                "silently drops the trailing rows and a long one reads past the input"
            )


reducescatter = Reducescatter()
