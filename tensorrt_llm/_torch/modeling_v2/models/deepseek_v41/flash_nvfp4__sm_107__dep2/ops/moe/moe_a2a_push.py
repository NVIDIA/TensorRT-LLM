# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep2 target's fence dispatch of large steps on SM107: the engine's two-rank dispatch written by a tiled kernel
(`kernels/moe_a2a_push.py`), then the engine's sanitize."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.moe_a2a import (
    INVALID_EXPERT,
    moe_a2a_dispatch,
)
from tensorrt_llm.bindings import internal as _tllm_internal

GRID = 48  # persistent CTAs stealing 128-token tiles
# rows per bulk-copy stage: larger stages beat smaller CTAs that would fit beside the encoder pass's shared expert
STAGE_ROWS = 16
_CACHELINE = 128  # the engine op's alignment of each payload's receive region


@dataclass(frozen=True)
class PushLayout:
    """Byte offsets of the workspace entries the dispatch writes, the same on every rank (a load-time helper's
    result: `push_layout`)."""

    flag: int
    counter: int
    send: int
    recv: int
    flags: int
    ranks: int
    indices: int
    payload: int
    payload_size: int
    combine: int


@dataclass(frozen=True)
class PushDispatch:
    """The tiled dispatch a target engaged at load: the workspace's layout and the busiest rank's rows from which it
    runs."""

    layout: PushLayout
    min_rows: int


def push_layout(metainfo: torch.Tensor) -> PushLayout:
    """The layout entries of a workspace's `metainfo` (a setup helper, not an entry)."""
    thop = _tllm_internal.thop

    def at(name: str) -> int:
        return int(metainfo[int(getattr(thop, f"MOE_A2A_{name}_INDEX"))])

    return PushLayout(
        flag=at("FLAG_VAL_OFFSET"),
        counter=at("LOCAL_TOKEN_COUNTER_OFFSET"),
        send=at("SEND_COUNTERS_OFFSET"),
        recv=at("RECV_COUNTERS_OFFSET"),
        flags=at("DISPATCH_COMPLETION_FLAGS_OFFSET"),
        ranks=at("TOPK_TARGET_RANKS_OFFSET"),
        indices=at("TOPK_TARGET_INDICES_OFFSET"),
        payload=at("DISPATCH_PAYLOAD_OFFSET"),
        payload_size=at("DISPATCH_PAYLOAD_SIZE"),
        combine=at("COMBINE_INPUT_OFFSET"),
    )


def _recv_offsets(
    layout: PushLayout, payloads, ep_size: int, max_rows: int
) -> Tuple[List[int], int]:
    """Each payload's receive region as the engine op places it, and the end of the last one."""
    offsets, cur = [], layout.payload
    for p in payloads:
        offsets.append(cur)
        cur += ep_size * max_rows * p.shape[1] * p.element_size()
        cur = -(-cur // _CACHELINE) * _CACHELINE
    return offsets, cur


class MoeA2APushDispatch(OpWrapper):
    """`moe_a2a_dispatch` whose fence steps of at least `push.min_rows` rows at two EP ranks run the tiled kernel: the
    same received rows, routes, counters and flags. `push` None, or a smaller step, runs `moe_a2a_dispatch` itself."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="dep2 encoder pass at the dispatch's boundary: 8192 rows on both ranks, top-6 of 384, H 5120",
            spec=dict(rows=(8192, 8192), top_k=6, experts=384, hidden=5120),
        ),
        Cell(
            why="uneven ranks with partial tail tiles: 12000 and 9001 rows",
            spec=dict(rows=(12000, 9001), top_k=6, experts=384, hidden=5120),
        ),
        Cell(
            why="rows whose experts all sit on one rank and rows routed nowhere (runs of destinations break)",
            spec=dict(rows=(8192, 8192), top_k=6, experts=384, hidden=5120, skew=True),
        ),
        Cell(
            why="a rank whose only row is a dummy routed nowhere beside a busy one",
            spec=dict(rows=(8192, 1), top_k=6, experts=384, hidden=5120, none=1),
        ),
        Cell(
            why="below the boundary: the engine's fence dispatch",
            spec=dict(rows=(4096, 4000), top_k=6, experts=384, hidden=5120),
        ),
    )
    note = """
    No arithmetic: the received live rows from each source are compared as sets with `moe_a2a_dispatch.reference`,
    the dead rows' ids must be -1, and the engine's combine of exact partials over the routes this dispatch wrote is
    checked bitwise. Rows land in tile order rather than the engine kernel's per-token atomic order, which the
    consumers never depended on. Where `push` is None (every deployment but SM107 EP2) the op is `moe_a2a_dispatch`.
    """

    def __call__(
        self,
        ids: torch.Tensor,
        payloads: List[torch.Tensor],
        ids_index: int,
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        max_rows: int,
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        sentinel_max_rows: int,
        push: Optional[PushDispatch],
        timeout_s: float,
    ) -> Tuple[List[torch.Tensor], int]:
        if push is None or max_rows < push.min_rows or max_rows <= sentinel_max_rows:
            return moe_a2a_dispatch(
                ids, payloads, ids_index, workspace, metainfo, max_rows, ep_rank, ep_size, num_experts,
                sentinel_max_rows,
            )  # fmt: skip
        from ...kernels import moe_a2a_push as kernel

        layout = push.layout
        offsets, _ = _recv_offsets(layout, payloads, ep_size, max_rows)
        kernel.launch(
            workspace[ep_rank], workspace[1 - ep_rank], layout, offsets, payloads, ids, max_rows, ep_rank,
            num_experts, ids.shape[1], timeout_s, GRID, STAGE_ROWS,
        )  # fmt: skip
        recv = []
        for p, off in zip(payloads, offsets):
            nbytes = ep_size * max_rows * p.shape[1] * p.element_size()
            view = workspace[ep_rank, off : off + nbytes].view(p.dtype)
            recv.append(view.view(ep_size * max_rows, p.shape[1]))
        # MV2-EXCEPTION(op): the sanitize kernel is the fence dispatch's companion, as in moe_a2a_dispatch.
        torch.ops.trtllm.moe_a2a_sanitize_expert_ids(
            recv[ids_index].view(ep_size, max_rows, -1),
            workspace,
            metainfo,
            ep_rank,
            INVALID_EXPERT,
        )
        return recv, layout.combine

    def reference(
        self,
        all_ids: Sequence[torch.Tensor],
        all_payloads: Sequence[Sequence[torch.Tensor]],
        ids_index: int,
        ep_rank: int,
        num_experts: int,
    ) -> List[List[torch.Tensor]]:
        """What this rank receives per source rank, as `moe_a2a_dispatch.reference` (the collective exception: every
        rank's `ids` and `payloads` in rank order; compare the live rows as sets)."""
        return moe_a2a_dispatch.reference(all_ids, all_payloads, ids_index, ep_rank, 2, num_experts)

    def is_valid(
        self,
        ids: torch.Tensor,
        payloads: List[torch.Tensor],
        ids_index: int,
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        max_rows: int,
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        sentinel_max_rows: int,
        push: Optional[PushDispatch],
        timeout_s: float,
    ) -> None:
        moe_a2a_dispatch.is_valid(
            ids, payloads, ids_index, workspace, metainfo, max_rows, ep_rank, ep_size, num_experts,
            sentinel_max_rows,
        )  # fmt: skip
        if push is None:
            return
        from ...kernels import moe_a2a_push as kernel

        assert ep_size == 2 and workspace.shape[0] == 2, "two EP ranks"
        assert ids.shape[1] <= 32 and len(payloads) == 4 and ids_index == 2, (
            "codes, scales, ids, weights"
        )
        row_bytes = tuple(p.shape[1] * p.element_size() for p in payloads)
        assert kernel.supported(row_bytes), (
            "bulk copies take 16-byte rows, the small payloads 4-byte words"
        )
        assert kernel.smem_bytes(row_bytes, STAGE_ROWS) <= 227 * 1024
        _, end = _recv_offsets(push.layout, payloads, ep_size, max_rows)
        assert end - push.layout.payload <= push.layout.payload_size, (
            "the receive regions fit the workspace"
        )
        assert push.layout == push_layout(metainfo)


moe_a2a_push_dispatch = MoeA2APushDispatch()
