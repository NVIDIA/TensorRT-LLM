# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-launch LL-protocol peer-memory all-gather of small 2-D tensors."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather

from .._op import Arch, Cell, OpWrapper


def build_ll_allgather(mapping) -> Optional[LowLatencyAllGather]:
    """Collectively create ``LowLatencyAllGather`` for ``mapping`` (or None without peer mem)."""
    return LowLatencyAllGather.create(mapping)


class LlAllgather(OpWrapper):
    """Gather ``x [rows, width]`` across every TP rank along ``dim=-1`` via LL-protocol packets.

    Each 32-bit payload word travels as an 8-byte ``(word, epoch)`` packet over IPC or fabric peer
    memory, eliminating slot-clearing and matching ``torch.cat(allgather, dim=-1)`` bit for bit.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="small decode hidden gather, TP4 BF16, 13 x 256",
            spec=dict(world=4, rows=13, width=256, dtype=torch.bfloat16),
        ),
        Cell(
            why="unaligned mid-batch gather, TP4 BF16, 48 x 1536",
            spec=dict(world=4, rows=48, width=1536, dtype=torch.bfloat16),
        ),
        Cell(
            why="TP2 FP32 index/value gather, 16 x 512",
            spec=dict(world=2, rows=16, width=512, dtype=torch.float32),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.distributed.ll_allgather.LowLatencyAllGather.gather``. Requires
    contiguous 2-D CUDA ``x`` with 4-byte-aligned row size and total bytes <= ``max_shard_bytes``.
    """

    def __call__(self, gatherer: LowLatencyAllGather, x: torch.Tensor) -> torch.Tensor:
        out = gatherer.gather(x)
        assert out is not None
        return out

    def reference(self, inputs_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """Collective exception: exact concatenation along ``dim=-1``."""
        return torch.cat([t.contiguous() for t in inputs_in_rank_order], dim=-1)

    def is_valid(self, gatherer: LowLatencyAllGather, x: torch.Tensor) -> None:
        assert gatherer.supports(x), (
            f"LowLatencyAllGather rejected shape={tuple(x.shape)} dtype={x.dtype}"
        )


ll_allgather = LlAllgather()
