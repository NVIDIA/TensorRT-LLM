# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exchange shared-expert inputs or BF16 output contributions between a pair of ranks."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class ErgoPairExchange(OpWrapper):
    """Gather [N, H] inputs or return each owner's half of [2N, H] projections.

    Both shapes produce [2, N, H] BF16 values in source-rank order.
    The residual join sums the two projection contributions in FP32.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (Cell(why="paired shared-expert verification", spec=dict(rows=(126, 144))),)

    def __call__(
        self,
        x: torch.Tensor,
        rank: int,
        channel: tuple[int, int, torch.Tensor],
        slot_bytes: int,
        *,
        scatter: bool,
        timeout_ns: int,
    ) -> torch.Tensor:
        local, remote, state = channel
        rows = x.size(0) // 2 if scatter else x.size(0)
        size = rows * x.size(1) * x.element_size()
        stride = size if scatter else 0
        out = x.new_empty((2, rows, x.size(1)))
        peer = 1 - rank
        torch.ops.trtllm.ep2_p2p_exchange_v256(
            x.data_ptr() + peer * stride,
            size,
            x.data_ptr() + rank * stride,
            out.data_ptr() + rank * size,
            size,
            out.data_ptr() + peer * size,
            size,
            local,
            remote,
            slot_bytes,
            state,
            128,
            16,
            False,
            timeout_ns,
        )
        return out

    def reference(
        self,
        x: Sequence[torch.Tensor],
        rank: int,
        channel: tuple[int, int, torch.Tensor],
        slot_bytes: int,
        *,
        scatter: bool,
        timeout_ns: int,
    ) -> torch.Tensor:
        """Take both ranks' inputs. The reference ignores channel, slot_bytes and timeout_ns."""
        return torch.stack([v.chunk(2)[rank] if scatter else v for v in x])

    def is_valid(
        self,
        x: torch.Tensor,
        rank: int,
        channel: tuple[int, int, torch.Tensor],
        slot_bytes: int,
        *,
        scatter: bool,
        timeout_ns: int,
    ) -> None:
        local, remote, state = channel
        assert timeout_ns > 0
        assert rank in (0, 1)
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert (
            x.ndim == 2
            and x.size(1) == 8192
            and x.size(0) in ((252, 288) if scatter else (126, 144))
        )
        assert slot_bytes % 256 == 0 and x.nbytes <= (2 if scatter else 1) * slot_bytes
        assert 0 < min(local, remote) and local % 256 == remote % 256 == 0
        channel_bytes = 2 * slot_bytes + 512
        assert abs(local - remote) >= channel_bytes
        start = x.data_ptr()
        assert start % 32 == 0
        for base in (local, remote):
            assert start + x.nbytes <= base or base + channel_bytes <= start
        assert state.device == x.device and state.dtype == torch.int32
        assert state.is_contiguous() and state.shape == (2,)
        assert state.data_ptr() == local + 2 * slot_bytes + 256


ergo_pair_exchange = ErgoPairExchange()
