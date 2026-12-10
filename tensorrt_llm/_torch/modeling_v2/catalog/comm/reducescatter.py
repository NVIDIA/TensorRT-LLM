# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sum across ranks and keep this rank's slice, via the trtllm reducescatter op."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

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
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # deepseek-r1 at dep4, the gpt-oss default target under attention DP, and
    # hy4-flash at dep4 (latent MoE reduce-scatter at width 1536 and hidden
    # width 3072) are the callers, and all always pass `sizes=None`: each pads
    # to a common height first. The row counts span one decode token through
    # the 8192-token prefill chunk envelope; the full input height is world
    # size times `rows_per_rank`.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one row per rank after the split, hidden 7168",
            spec=dict(rows_per_rank=1, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="a small padded batch",
            spec=dict(rows_per_rank=32, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="prefill chunk height",
            spec=dict(rows_per_rank=2048, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE reduce-scatter: one decode row per rank, width 1536, bf16",
            spec=dict(rows_per_rank=1, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE reduce-scatter: max decode batch per rank, width 1536, bf16",
            spec=dict(rows_per_rank=64, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE reduce-scatter: mid prefill chunk per rank, width 1536, bf16",
            spec=dict(rows_per_rank=512, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE reduce-scatter: envelope max prefill chunk per rank, width 1536, bf16",
            spec=dict(rows_per_rank=8192, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden reduce-scatter: one decode row per rank, width 3072, bf16",
            spec=dict(rows_per_rank=1, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden reduce-scatter: max decode batch per rank, width 3072, bf16",
            spec=dict(rows_per_rank=64, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden reduce-scatter: mid prefill chunk per rank, width 3072, bf16",
            spec=dict(rows_per_rank=512, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden reduce-scatter: envelope max prefill chunk per rank, width 3072, bf16",
            spec=dict(rows_per_rank=8192, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
    )

    note = """
    Compiled-in C++ wheel ops (`cpp/tensorrt_llm/thop/reducescatterOp.cpp`, no
    JIT): `torch.ops.trtllm.reducescatter` (`ReducescatterOp`, MPI-session NCCL
    communicator via `ncclReduceScatter` for uniform splits and grouped
    `ncclReduce` for ragged splits) and `torch.ops.trtllm.reducescatter_pg`
    (`ReducescatterPgOp`, c10d `ProcessGroup::reduce_scatter`).
    `getDtypeMap()` in `cpp/tensorrt_llm/common/ncclCommUtils.cpp` maps
    `bfloat16` (and the other `_SUMMABLE_DTYPES`) to native NCCL types so
    `ncclSum` performs true floating-point or integer summation. `is_valid`
    admits all widths in `CELLS` -- including `(1536,)` and `(3072,)` -- while
    guarding 0-d inputs, non-contiguous views, non-summable dtypes, non-divisible
    uniform row counts, and mismatched `sizes`.

    Certified at world=4 on SM_103 bitwise against `reference` for all cells in
    `CELLS`, up to `rows_per_rank=8192, trailing=(3072,), bfloat16`
    (100,663,296 input elements, 201,326,592 bytes; 25,165,824 output elements).
    On general bf16 payloads without exact partial sums, NCCL accumulates
    sequentially in bf16 ring order within `(WORLD - 1) * 2^-8 * sum_r |x_r|`.

    CUDA graph behaviour -- cold first capture, capture at every engine batch
    size, replays surviving eager calls of other shapes, captured `sizes`
    retention, and capture/replay across the Hy4-Flash `(1536,)` and `(3072,)`
    bf16 shapes -- is carried by the matrix's own named checks rather than as a
    cell axis.

    Uncertified:
    - The MPI-session symbol (`process_group=None`): the certification matrix
      spawns ranks with `TLLM_DISABLE_MPI=1` and drives `reducescatter_pg`;
      both symbols wrap NCCL reduce-scatter in
      `cpp/tensorrt_llm/thop/reducescatterOp.cpp`.
    - World sizes other than 4 for `CELLS` (e.g. world=2 or world=8; the matrix
      checks 2-rank subsets at hidden 2560 bf16 only).
    - Ragged `sizes` vectors and dtypes outside `bfloat16` (exercised in the
      matrix's non-cell checks at hidden 2560, not in `CELLS`).
    - Trailing widths outside `{1536, 3072, 7168}` and `rows_per_rank > 8192`
      (`ReducescatterOp::run_list` accumulates trailing `numel_base` with a
      32-bit `int` initial value `1` in `std::accumulate` on the ragged path,
      unreachable within widths <= 7168).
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
        #   group: reducescatterOp.cpp opens with ncclGroupStart() on line 21,
        #   converts on line 25, and the matching ncclGroupEnd() on line 57 is
        #   never reached. The communicator is left mid-group, and the
        #   collectives after this one return invalid data. A guard here turns
        #   that into a Python error before the group opens.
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
