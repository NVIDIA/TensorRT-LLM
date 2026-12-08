# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather every rank's rows into one tensor, via the trtllm allgather op.

Local variant of `catalog/comm/allgather.py` for
`mistral_large_4_nvfp4__sm_10x__default` under dep4 attention-DP: certifies
`trailing=(6144,)`, bfloat16, `sizes=None` across 4 ranks on sm_103, from
single-token decode through 32768 rows/rank prefill (131072 gathered rows),
plus CUDA graph capture/replay at batches 1, 2, 4, 8, 16 (71 MoE layers per
graph).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

HIDDEN = 6144


class Allgather(OpWrapper):
    """Gather `input` from every rank in `group`, concatenated along dim 0.

    `sizes` gives each rank's `input.shape[0]` in ascending rank order, or is
    `None` when every rank holds the same number of rows. The result is a
    freshly allocated tensor on every rank; `input` is left untouched.

    Wraps compiled-in C++ ops `torch.ops.trtllm.allgather` (MPI-session NCCL
    communicator, `AllgatherOp` in `cpp/tensorrt_llm/thop/allgatherOp.cpp`) and
    `torch.ops.trtllm.allgather_pg` (boxed c10d `ProcessGroupNCCL`,
    `AllgatherPgOp` in the same file).
    """

    ARCHS = frozenset({Arch.SM_103})

    # Mistral Large 4 dep4 attention-DP hidden-state gather before routed MoE
    # (`PrefillTarget._moe` and `DecodeTarget._moe`, layers 1..71): every rank
    # zero-pads to `padded = max(all_rank_num_tokens)` and passes `sizes=None`,
    # bf16, `trailing=(6144,)` over the 4-rank DP group.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 dep4 decode graph batch 1: 1 row/rank, hidden 6144",
            spec=dict(rows=1, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 2: 2 rows/rank, hidden 6144",
            spec=dict(rows=2, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 unpadded decode batch 3: odd row count, hidden 6144",
            spec=dict(rows=3, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 4: 4 rows/rank, hidden 6144",
            spec=dict(rows=4, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 unpadded decode batch 5: odd row count, hidden 6144",
            spec=dict(rows=5, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 8: 8 rows/rank, hidden 6144",
            spec=dict(rows=8, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 unpadded decode batch 13: odd row count, hidden 6144",
            spec=dict(rows=13, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 decode graph batch 16 (max_batch_size): 16 rows/rank, hidden 6144",
            spec=dict(rows=16, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 prefill mid chunk: 2048 rows/rank (8192 gathered), hidden 6144",
            spec=dict(rows=2048, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 prefill chunk: 8192 rows/rank (32768 gathered), hidden 6144",
            spec=dict(rows=8192, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="ML4 dep4 max_num_tokens prefill: 32768 rows/rank (131072 gathered = 1.5 GiB), hidden 6144",
            spec=dict(rows=32768, trailing=(HIDDEN,), dtype=torch.bfloat16, sizes=None),
        ),
    )

    note = """
    Compiled-in C++ custom ops (`cpp/tensorrt_llm/thop/allgatherOp.cpp`, part of
    the TensorRT-LLM wheel, no JIT):
    - `process_group is None`: `torch.ops.trtllm.allgather` -> `AllgatherOp`
      (`ncclAllGather` when `sizes is None` or uniform; `ncclBroadcast` loop
      otherwise) on the MPI-session NCCL communicator (`getComm(group)`).
    - `process_group is not None`: `torch.ops.trtllm.allgather_pg` ->
      `AllgatherPgOp` (`PgHelper::allgather` / `ProcessGroup::allgather`) on a
      boxed c10d `ProcessGroupNCCL`.

    The certification matrix drives both communicator flavors on 4 sm_103 GPUs
    at `hidden=6144`, bf16, `sizes=None`:
    - `allgather_pg` (boxed c10d `ProcessGroupNCCL`): cold first-call CUDA
      graph capture, all 11 certified cells (1..32768 rows/rank, bitwise equal
      to `reference`), 5 captured decode graphs (`[1, 2, 4, 8, 16]`) at 1 site
      and at 71 MoE sites per graph (355 captured gathers in one pool, checked
      and burst replays in ascending/descending/shuffled/extremes orders),
      eager prefill calls up to 32768 rows/rank interleaved with graph replays,
      ragged/dtype/subgroup/stream/order-disagreement checks, and wrapper
      guards.
    - `allgather` (`process_group=None`, MPI-session NCCL communicator): all 11
      certified cells (1..32768 rows/rank, bitwise equal to `reference`),
      captured decode graphs at `[1, 2, 4, 8, 16]` (1 site and 71 MoE sites),
      and unguarded silent-corruption hazard proofs (non-contiguous strided
      view corrupts 87.14% of elements; oversized uniform `sizes` of length 5
      returns shape `(20, 6144)` without raising) followed by `is_valid`
      refusals.
    CUDA graph behaviour is carried by the matrix's named checks rather than as
    a cell axis.

    Preconditions:
    - All ranks in `group` must call in the same order with identical `(shape,
      dtype, sizes)`. Argument disagreement wedges NCCL; call-order disagreement
      between equal-sized calls corrupts outputs silently without raising.
    - `input` must be CUDA, contiguous, and have `dim() >= 1` (a 0-d tensor
      segfaults in `AllgatherOp::run_list`; a non-contiguous view is silently
      gathered from packed storage).
    - When `sizes` is given, `len(sizes) == len(group)` and `sizes[rank] ==
      input.shape[0]`.

    Hard index limits (sm_103, hidden=6144, bf16 = 2 bytes/element, 4 ranks):
    - `AllgatherOp::run_list` and `AllgatherPgOp::run` compute output dimensions
      in `int64_t` and pass `size_t` element counts (`input.numel()`) to
      `ncclAllGather` / `ProcessGroupNCCL::allgather` (NCCL `size_t` count, no
      int32 truncation).
    - Envelope peak (rows=32768/rank, 4 ranks): input is 201,326,592 elements
      (384 MiB); gathered output is 131,072 x 6144 = 805,306,368 elements
      (1,610,612,736 bytes = 1.50 GiB), 37.5% of 2^31 elements and 75.0% of 2^31
      bytes. No index passes through fp32.
    - 2^31 elements at hidden=6144 would require 349,526 gathered rows (87,382
      rows/rank, 2.67x past max_num_tokens=32768); 2^31 bytes would require
      174,763 gathered rows (43,691 rows/rank, 1.33x past max_num_tokens). Not
      probed past the 32768 rows/rank envelope.

    Uncertified on this local variant:
    - world sizes other than 4 (e.g., dep8 on 2 nodes)
    - architectures other than sm_103 (e.g., sm_100, sm_107)
    - rows/rank > 32768 (> 131072 gathered rows), dtypes other than bfloat16 as
      cells, and non-6144 trailing shapes as cells.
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
            return torch.ops.trtllm.allgather(input, sizes, group)
        return torch.ops.trtllm.allgather_pg(input, sizes, group, process_group)

    def reference(
        self,
        per_rank_inputs: Sequence[torch.Tensor],
        sizes: Optional[List[int]] = None,
        group: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """The concatenation the collective is supposed to make.

        The documented exception to mirroring `__call__`: a collective's output
        is not a function of what the calling rank holds, so a reference given
        only `input` could not state anything at all. It takes the group's
        inputs in ascending rank order instead. The matrix builds that list on
        one rank from the seed convention every rank shares, which is what keeps
        the reference arithmetic rather than a second collective.
        """
        return torch.cat(list(per_rank_inputs), dim=0)

    def is_valid(
        self,
        input: torch.Tensor,
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        # Each guard is for a violation measured to end in silent corruption or
        # a process kill rather than an error.
        assert input.dim() >= 1, (
            "input must have at least one dimension; a 0-d tensor segfaults inside "
            "AllgatherOp::run_list"
        )
        assert input.is_contiguous(), (
            "input must be contiguous; the op reads it as packed memory and a "
            "strided view is silently gathered from the wrong elements"
        )
        assert sizes is None or len(sizes) == len(group), (
            f"len(sizes)={len(sizes) if sizes is not None else None} must equal "
            f"len(group)={len(group)}; the op sizes its output from `sizes` alone, "
            "so a short list silently drops the trailing ranks and a long one "
            "appends uninitialized rows"
        )


allgather = Allgather()
