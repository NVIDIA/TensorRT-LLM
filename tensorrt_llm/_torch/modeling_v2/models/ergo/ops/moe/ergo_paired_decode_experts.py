# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a DEP16 verification step and this rank's half of the paired BF16 shared
expert in one launch. The launch also returns the partner's rows to the partner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .ergo_shared_decode_experts import ergo_shared_decode_experts

if TYPE_CHECKING:
    from .context_experts import DecodeExperts

# The routes of the 32-rank cells, as `_ergo_dep32_decode_experts_rank_job.py` draws them.
_DEP32_ROUTES = {
    "skewed": "every route to the experts of ranks 8 to 12",
    "padded": "uniform routes and one padding request",
    "concentrated": "most routes to the eight experts of rank 3, many M blocks each",
}
# The pair's rows over the shared expert's 128-row M blocks, by requests per rank.
_DEP32_PAIR_ROWS = {
    6: "the pair's 108 rows take one shared M block",
    8: "the pair's 144 rows put 16 rows in a second shared M block",
    12: "the pair's 216 rows fill more than half of a second shared M block",
    16: "the pair's 288 rows take three shared M blocks",
}
# What the replica slots hold, as `_ergo_decode_replicas_rank_job.py` fills them.
_DEP32_COPIES = {
    "skewed": "copies of hot experts",
    "padded": "one copy each of 32 experts",
    "concentrated": "three copies of each of rank 3's experts",
}


class ErgoPairedDecodeExperts(OpWrapper):
    """`ergo_shared_decode_experts` that also stores its shared rows in the pair partials of both
    ranks. Block j of each rank's partials holds the half of rank j for the rows of that rank."""

    ARCHS = frozenset({Arch.SM_103})

    # The shared expert's M blocks set which tiles store the rows of each rank. Without a route to
    # the partner's experts, the combine never acquires the partner's readiness signal.
    CELLS: tuple[Cell, ...] = (
        *ergo_shared_decode_experts.CELLS,
        Cell(
            why="six requests per rank, no route to the partner's experts and one padding "
            "request: one shared M block holds both ranks' rows",
            spec=dict(requests=6, routes="no_partner"),
        ),
        Cell(
            why="ten requests per rank, no route to the partner's experts and one padding "
            "request: the second shared M block holds 52 odd-rank rows",
            spec=dict(requests=10, routes="no_partner"),
        ),
        Cell(
            why="twelve requests per rank, no route to the partner's experts and one padding "
            "request: the second shared M block holds 88 odd-rank rows",
            spec=dict(requests=12, routes="no_partner"),
        ),
        Cell(
            why="sixteen requests per rank, no route to the partner's experts and one padding "
            "request: the rank boundary splits the second of three M blocks",
            spec=dict(requests=16, routes="no_partner"),
        ),
        # The DEP32 worker's launch: 32 ranks over eight trays, eight experts per rank.
        *(
            Cell(
                why=f"32 ranks, {requests} requests per rank, {routes}: {pair_rows}",
                spec=dict(ranks=32, requests=requests, routes=name),
            )
            for name, routes in _DEP32_ROUTES.items()
            for requests, pair_rows in _DEP32_PAIR_ROWS.items()
        ),
        # Its launch with one replica slot per rank: routes name slots, and a copy takes part of
        # its expert's routes.
        *(
            Cell(
                why=f"32 ranks and a replica slot per rank, {requests} requests per rank, "
                f"{routes}: the slots hold {_DEP32_COPIES[name]}",
                spec=dict(ranks=32, replicas=1, requests=requests, routes=name),
            )
            for name, routes in _DEP32_ROUTES.items()
            for requests in _DEP32_PAIR_ROWS
        ),
    )

    note = """
    The arguments are those of `ergo_shared_decode_experts`. The outputs are this rank's routed
    sums, `[T, 8192]`, and `[2, T, 8192]` BF16 rows in `exchange.pair.partials`. Block j holds the
    shared expert half of rank j of the pair for the rows of this rank.

    The shared down projection stores this rank's rows locally and the partner's rows over
    NVLink, at the same offset of the partner's workspace. The launch ends after it acquires the
    partner's readiness signal, so the next kernel reads both blocks complete. The second output
    depends on the call of the partner in the same step.

    No CI stage launches one process per rank across trays, so
    `ops/moe/_ergo_paired_decode_experts_rank_job.py` runs the 16-rank cells by hand under srun.
    It compares the op with its reference. It also compares the op bit for bit with
    `ergo_shared_decode_experts` and `ergo_pair_exchange` on the same inputs, eagerly and in CUDA
    graph replays.

    The DEP32 worker runs the op on a 32-rank exchange, with or without one replica slot per rank.
    With replica slots the routes name slots and the expert weights hold every slot of this rank.
    `_ergo_dep32_decode_experts_rank_job.py` runs the 32-rank cells without replica slots on eight
    trays. It compares the op with its reference, and bit for bit with the 16-rank launch on the
    same tokens. `_ergo_decode_replicas_rank_job.py` runs the cells with replica slots. It compares
    the op with its reference, and bit for bit with the plain launch on the same tokens.
    """

    def __call__(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        eps: float,
        shared_x: torch.Tensor,
        shared_up: torch.Tensor,
        shared_down: torch.Tensor,
        *,
        exchange: DecodeExperts,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = x[0].shape[0]
        partials = exchange.pair.partials[: 2 * rows]
        # The attention join placed the MXFP8 rows, and the router the routes, in the exchange.
        routed = exchange.launch(
            exchange.peer_buffers,
            exchange.ep_rank,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            expert_norm_scale,
            rows,
            eps,
            exchange.timeout.timeout_ns // 1_000_000_000,
            shared_x,
            shared_up,
            shared_down,
            partials,
        )
        return routed, partials.view(2, rows, -1)

    def reference(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        eps: float,
        shared_x: torch.Tensor,
        shared_up: torch.Tensor,
        shared_down: torch.Tensor,
        *,
        exchange: DecodeExperts,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`ergo_shared_decode_experts.reference`, with this rank's half copied where the launch
        stores it. The second output is complete after both ranks of the pair run it."""
        routed, shared = ergo_shared_decode_experts.reference(
            x,
            topk_ids,
            topk_weights,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            expert_norm_scale,
            eps,
            shared_x,
            shared_up,
            shared_down,
            exchange=exchange,
        )
        rows, index = x[0].shape[0], exchange.ep_rank % 2
        mine = slice(index * rows, (index + 1) * rows)
        theirs = slice((1 - index) * rows, (2 - index) * rows)
        partials = exchange.pair.partials[: 2 * rows]
        partials[mine].copy_(shared[mine])
        exchange.pair.peer_partials[mine].copy_(shared[theirs])
        return routed, partials.view(2, rows, -1)

    def is_valid(
        self,
        x: tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        expert_norm_scale: torch.Tensor,
        eps: float,
        shared_x: torch.Tensor,
        shared_up: torch.Tensor,
        shared_down: torch.Tensor,
        *,
        exchange: DecodeExperts,
    ) -> None:
        # The kernel reads the rows and routes in the exchange, not the tensors it is given.
        assert exchange.owns_inputs(*x, topk_ids, topk_weights)


ergo_paired_decode_experts = ErgoPairedDecodeExperts()
