# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather every rank's rows into one tensor, via the trtllm allgather op."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class Allgather(OpWrapper):
    """Gather `input` from every rank in `group`, concatenated along dim 0.

    `sizes` gives each rank's `input.shape[0]` in ascending rank order, or is
    `None` when every rank holds the same number of rows. The result is a
    freshly allocated tensor on every rank; `input` is left untouched.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    # deepseek-r1 at dep4, the gpt-oss default target under attention DP, and
    # hy4-flash (dep4 latent MoE gather and TP4 vocab-parallel logits gather)
    # are the callers, and all pass `sizes=None`: each pads every rank to a
    # common height first, so the ragged form the op also supports is not
    # something a shipped target reaches. Row counts span decode through the
    # 8192-token prefill chunk envelope (and 384 = 64 * 6 for DFly2 verify).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode: one row per rank, hidden 7168",
            spec=dict(rows=1, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="a small padded batch, the common case between decode and prefill",
            spec=dict(rows=32, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="prefill chunk height",
            spec=dict(rows=2048, trailing=(7168,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE gather: one decode row, width 1536, bf16",
            spec=dict(rows=1, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE gather: max decode batch, width 1536, bf16",
            spec=dict(rows=64, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE gather: mid prefill chunk, width 1536, bf16",
            spec=dict(rows=512, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 latent MoE gather: envelope max prefill chunk, width 1536, bf16",
            spec=dict(rows=8192, trailing=(1536,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden gather: max decode batch, width 3072, bf16",
            spec=dict(rows=64, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 hidden gather: envelope max prefill chunk, width 3072, bf16",
            spec=dict(rows=8192, trailing=(3072,), dtype=torch.bfloat16, sizes=None),
        ),
        Cell(
            why="dep4 MoE top-16 routing weights: max decode batch, width 16, fp32",
            spec=dict(rows=64, trailing=(16,), dtype=torch.float32, sizes=None),
        ),
        Cell(
            why="dep4 MoE top-16 routing weights: envelope max prefill chunk, width 16, fp32",
            spec=dict(rows=8192, trailing=(16,), dtype=torch.float32, sizes=None),
        ),
        Cell(
            why="dep4 MoE top-16 routing expert ids: max decode batch, width 16, int32",
            spec=dict(rows=64, trailing=(16,), dtype=torch.int32, sizes=None),
        ),
        Cell(
            why="dep4 MoE top-16 routing expert ids: envelope max prefill chunk, width 16, int32",
            spec=dict(rows=8192, trailing=(16,), dtype=torch.int32, sizes=None),
        ),
        Cell(
            why="TP4 vocab-parallel logits gather: one decode token, width 30208, fp32",
            spec=dict(rows=1, trailing=(30208,), dtype=torch.float32, sizes=None),
        ),
        Cell(
            why="TP4 vocab-parallel logits gather: max decode batch, width 30208, fp32",
            spec=dict(rows=64, trailing=(30208,), dtype=torch.float32, sizes=None),
        ),
        Cell(
            why="TP4 vocab-parallel logits gather: dflash verify batch (64*6), width 30208, fp32",
            spec=dict(rows=384, trailing=(30208,), dtype=torch.float32, sizes=None),
        ),
        Cell(
            why="TP4 vocab-parallel logits gather: envelope max rows (3.69 GiB > 2^31 bytes), width 30208, fp32",
            spec=dict(rows=8192, trailing=(30208,), dtype=torch.float32, sizes=None),
        ),
    )

    note = """
    Compiled-in C++ wheel ops (`cpp/tensorrt_llm/thop/allgatherOp.cpp`, no JIT):
    `torch.ops.trtllm.allgather` (`AllgatherOp`, MPI-session NCCL communicator
    via `ncclAllGather`/`ncclBroadcast`) and `torch.ops.trtllm.allgather_pg`
    (`AllgatherPgOp`, c10d `ProcessGroup::_allgather_base`/`allgather`).
    `getDtypeMap()` in `cpp/tensorrt_llm/common/ncclCommUtils.cpp` maps
    bfloat16, float32, and int32 to native NCCL types (`ncclBfloat16`,
    `ncclFloat32`, `ncclInt32`), and `is_valid` admits all three dtypes and all
    widths in `CELLS` while guarding 0-d inputs, non-contiguous views, and
    mismatched `len(sizes)`. CPU tensors raise `NotImplementedError` loudly
    from PyTorch dispatch.

    Certified at world=4 on SM_103 (NVIDIA GB300) bitwise against `reference`
    for all cells in `CELLS`, including `rows=8192, trailing=(30208,), float32`
    (989,855,744 gathered elements, 3,959,422,976 bytes > 2^31 bytes).

    CUDA graph behaviour -- capture at every engine batch size, replays
    surviving eager calls of other shapes, the captured sizes vector being held,
    and capture/replay across the bf16/fp32/int32 Hy4-Flash shapes -- is not a
    cell axis: it is about the op across capture and replay rather than about an
    input configuration, and the matrix carries it as its own named checks.

    Uncertified:
    - The MPI-session symbol (`process_group=None`): the certification matrix
      spawns ranks with `TLLM_DISABLE_MPI=1` and drives `allgather_pg`; both
      symbols wrap NCCL allgather in `cpp/tensorrt_llm/thop/allgatherOp.cpp`.
    - World sizes other than 4 for `CELLS` (e.g. world=2 TEP2 or world=8 TEP8;
      the matrix checks a 2-rank subset at hidden 2560 bf16 only).
    - Trailing widths outside `CELLS` (e.g. `(1,)` for DFly2 argmax gather,
      `(60416,)` for TP2 logits, `(15104,)` for TP8 logits).
    - Ragged `sizes` vectors and dtypes outside `{bfloat16, float32, int32}`
      (exercised in the matrix's non-cell checks at hidden 2560, not in `CELLS`).
    - Row counts > 8192 per rank or `sum(sizes)` / trailing product > 2^31 - 1
      (`AllgatherOp` and `AllgatherPgOp` accumulate `sizes` and `numel_base`
      with a 32-bit `int` initial value in `std::accumulate`, unreachable within
      the 1..8192 row and <= 30208 width envelope).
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
