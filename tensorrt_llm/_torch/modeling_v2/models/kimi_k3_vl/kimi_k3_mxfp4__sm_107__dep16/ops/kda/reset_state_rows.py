# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero the recurrent-state rows of the fresh requests of a KDA prefill (CuTe DSL ``ResetStateRows``)."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.kda.reset_state_rows import reset_state_rows as _reset_state_rows
from ...kernels.kda.reset_state_rows import supports


class ResetStateRows(OpWrapper):
    """Zero ``pool[slots[i]]`` where ``has_init[i]`` is False; in place, returns None.

    Slots outside ``[0, pool.shape[0])`` are skipped. Other rows and the slot padding stay as they are.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="96 KDA heads, FP32 pool with V2 slot padding: fresh and continuing prefill rows",
            spec=dict(slots=(5, 0, 9, 3), fresh=(True, False, True, False), pool_slots=12, pad=64),
        ),
        Cell(
            why="one fresh request in a dense pool",
            spec=dict(slots=(2,), fresh=(True,), pool_slots=4, pad=0),
        ),
        Cell(
            why="padding slot -1 and an out-of-range slot are skipped",
            spec=dict(slots=(-1, 3, 8), fresh=(True, True, True), pool_slots=8, pad=0),
        ),
        Cell(
            why="a prefill step of 64 requests, every other one fresh",
            spec=dict(
                slots=tuple(range(64)),
                fresh=tuple(i % 2 == 0 for i in range(64)),
                pool_slots=70,
                pad=64,
            ),
        ),
    )
    note = """
    pool is the KDA recurrent-state pool [slots, H, 128, 128] FP32 (any slot
    stride that is a multiple of 4 elements, 16-byte aligned base), slots int32
    and has_init bool, both [N] and contiguous. One CTA covers 4096 elements of
    one request's row; a CTA of a continuing request exits after two loads.
    Stores are 16-byte vectors of zeros, so the result is exact.
    """

    def __call__(self, pool: torch.Tensor, slots: torch.Tensor, has_init: torch.Tensor) -> None:
        _reset_state_rows(pool, slots, has_init)

    def reference(self, pool: torch.Tensor, slots: torch.Tensor, has_init: torch.Tensor) -> None:
        for slot, keep in zip(slots.tolist(), has_init.tolist()):
            if not keep and 0 <= slot < pool.shape[0]:
                pool[slot].zero_()

    def is_valid(self, pool: torch.Tensor, slots: torch.Tensor, has_init: torch.Tensor) -> None:
        assert supports(pool, slots, has_init), "unsupported pool, slots or has_init layout"


reset_state_rows = ResetStateRows()
