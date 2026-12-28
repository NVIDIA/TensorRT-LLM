# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/comm/allgather_list.py (ARCHS=SM_103 vs SM_107);
# sm_103 and sm_107 are tuned separately and sm_107 is not modified here, so the two copies are kept apart.
"""Gather several tensors' rows from every rank in one NCCL group, via the trtllm
allgather_list op."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import mpi_rank

_ML4_PAYLOAD = (
    ((3072,), torch.uint8),
    ((384,), torch.uint8),
    ((4,), torch.int32),
    ((4,), torch.bfloat16),
)
_DEP4 = dict(payload=_ML4_PAYLOAD, world_size=4, process_group=None)
_DEP8 = dict(payload=_ML4_PAYLOAD, world_size=8, nodes=2, process_group=None)


class AllgatherList(OpWrapper):
    """Gather each tensor of ``input_list`` from every rank in ``group``, concatenated along
    dim 0.

    Every tensor of the list has the same ``shape[0]`` on a rank. ``sizes`` gives each rank's
    ``shape[0]`` in ascending rank order, or is None when every rank holds the same number of
    rows. Returns one freshly allocated tensor per input, in order; the inputs are untouched.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 equal counts past the one-shot workspace: ncclAllGather path",
            spec=dict(_DEP4, counts=(513, 513, 513, 513), sizes=None),
        ),
        Cell(
            why="dep4 ragged counts beside a prefilling peer: ncclBroadcast path",
            spec=dict(_DEP4, counts=(16352, 1, 64, 16)),
        ),
        Cell(
            why="dep4 max_num_tokens on every rank, equal counts",
            spec=dict(_DEP4, counts=(32768,) * 4, sizes=None),
        ),
        Cell(
            why="dep8 over two nodes beside a prefilling peer: ragged counts",
            spec=dict(_DEP8, counts=(16352, 1, 64, 16, 1, 600, 3, 17)),
        ),
    )

    note = """
    ``torch.ops.trtllm.allgather_list`` on the MPI-session communicator (``process_group=None``),
    or ``allgather_list_pg`` on a boxed c10d group. One ``ncclGroupStart``/``End`` around the
    list: with ``sizes=None`` (or every entry equal) one ``ncclAllGather`` per tensor, otherwise
    one ``ncclBroadcast`` per rank and tensor. A 1-D tensor in the ragged form broadcasts
    ``sizes[i]`` elements rather than rows, so ragged inputs must be at least 2-D.

    ``allgather_list_pg`` with ragged ``sizes`` returns before its broadcasts land because c10d
    ends the outer coalescing group early; ``is_valid`` refuses that form.
    """

    def __call__(
        self,
        input_list: List[torch.Tensor],
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> List[torch.Tensor]:
        if process_group is None:
            return torch.ops.trtllm.allgather_list(input_list, sizes, group)
        return torch.ops.trtllm.allgather_list_pg(input_list, sizes, group, process_group)

    def reference(
        self,
        per_rank_inputs: Sequence[Sequence[torch.Tensor]],
        sizes: Optional[List[int]] = None,
        group: Optional[List[int]] = None,
    ) -> List[torch.Tensor]:
        """Each tensor's concatenation over the group, from every rank's list in rank order
        (the collective exception to mirroring ``__call__``)."""
        return [torch.cat(list(parts), dim=0) for parts in zip(*per_rank_inputs)]

    def is_valid(
        self,
        input_list: List[torch.Tensor],
        sizes: Optional[List[int]],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        rows = {t.shape[0] for t in input_list}
        assert len(rows) == 1, f"every tensor must hold the rank's rows; heights {sorted(rows)}"
        for t in input_list:
            assert t.dim() >= 1 and t.is_contiguous(), "inputs are read as packed rows"
            assert sizes is None or t.dim() >= 2, (
                "a 1-D tensor in the ragged form broadcasts sizes[i] elements rather than rows"
            )
        assert sizes is None or len(sizes) == len(group), (len(sizes), len(group))
        assert process_group is None or sizes is None, (
            "ragged sizes on a c10d group: allgather_list_pg returns before the broadcasts land, "
            "and the stream reads rows that are not there yet"
        )
        if process_group is None and sizes is not None and mpi_rank() in group:
            mine = sorted(set(group)).index(mpi_rank())
            assert sizes[mine] == next(iter(rows)), (
                f"sizes[{mine}]={sizes[mine]} must equal this rank's rows {next(iter(rows))}"
            )


allgather_list = AllgatherList()
