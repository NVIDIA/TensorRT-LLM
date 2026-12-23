# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count logical expert choices before routing to their physical slots."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class RouteSlots(OpWrapper):
    """Map each expert to one slot. Skip padding and zero-logit rows when counting."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="Short decoder pass with padding", spec=dict(rows=11)),
        Cell(why="Four rows per count program and a partial tail", spec=dict(rows=2051)),
    )
    note = "Compare slot IDs and integer route counters exactly, including after the freeze."

    def __call__(self, ids, logits, table, counters):
        if counters is not None:
            from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import count_routing

            count_routing(ids, counters, logits)
        return torch.where(ids < 0, ids, table[ids])

    def reference(self, ids, logits, table, counters):
        if counters is not None:
            rows = torch.arange(ids.shape[0], device=ids.device)
            live = ((counters.bound < 0) | (rows < counters.bound)) & (counters.flag != 0)
            picks = ids[live & logits.ne(0).any(1)]
            counts = torch.bincount(picks[picks >= 0].long(), minlength=table.numel())
            counters.hist.add_(counts.to(torch.int32))
        mapped = ids.clone()
        valid = ids >= 0
        mapped[valid] = table.index_select(0, ids[valid])
        return mapped

    def is_valid(self, ids, logits, table, counters):
        assert ids.ndim == 2 and ids.dtype == torch.int32
        assert logits.shape == (ids.shape[0], table.numel()) and logits.is_contiguous()
        assert logits.dtype == torch.float32 and logits.device == ids.device == table.device
        assert table.ndim == 1 and table.dtype == torch.int32
        if counters is not None:
            assert counters.row_offset == 0 and counters.mask is None
            assert counters.hist.shape == table.shape
            for tensor in (counters.hist, counters.flag, counters.bound):
                assert tensor.dtype == torch.int32 and tensor.device == ids.device
                assert tensor.is_contiguous()
            assert counters.flag.numel() == counters.bound.numel() == 1


route_slots = RouteSlots()
