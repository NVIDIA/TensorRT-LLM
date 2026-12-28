# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of a DEP16 verification step and this rank's half of the paired BF16 shared
expert in one launch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..activation.ergo_relu2 import ergo_relu2
from .ergo_mxfp4_experts import ergo_mxfp4_experts

if TYPE_CHECKING:
    from .context_experts import DecodeExperts


class ErgoSharedDecodeExperts(OpWrapper):
    """`ergo_mxfp4_experts` on a DEP16 `DecodeExperts` exchange, whose launch also returns this
    rank's shared expert half `(relu(shared_x @ shared_up^T))^2 @ shared_down^T` for both ranks."""

    ARCHS = frozenset({Arch.SM_103})

    # Each of the sixteen ranks verifies `requests` requests of nine rows. Skewed routes give
    # every route to the experts of ranks 4 to 6, so the other ranks run only shared tiles.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="six requests per rank, the fewest on the cooperative kernel: the pair's 108 "
            "rows take one shared M block",
            spec=dict(requests=6, routes="uniform"),
        ),
        Cell(
            why="six requests per rank, every route to ranks 4 to 6: the other ranks run only "
            "the tiles of one shared M block",
            spec=dict(requests=6, routes="skewed"),
        ),
        Cell(
            why="ten requests per rank: the pair's 180 rows fill less than half of a second "
            "shared M block",
            spec=dict(requests=10, routes="uniform"),
        ),
        Cell(
            why="ten requests per rank, every route to ranks 4 to 6: the other ranks run only "
            "the tiles of two shared M blocks",
            spec=dict(requests=10, routes="skewed"),
        ),
        Cell(
            why="twelve requests per rank, the default verification limit: the pair's 216 rows "
            "fill more than half of a second shared M block",
            spec=dict(requests=12, routes="uniform"),
        ),
        Cell(
            why="twelve requests per rank, every route to ranks 4 to 6: the other ranks run "
            "only the tiles of two shared M blocks",
            spec=dict(requests=12, routes="skewed"),
        ),
        Cell(
            why="sixteen requests per rank, the largest verification batch: the pair's 288 rows "
            "take three shared M blocks",
            spec=dict(requests=16, routes="uniform"),
        ),
        Cell(
            why="sixteen requests per rank, every route to ranks 4 to 6: the other ranks run "
            "only the tiles of three shared M blocks",
            spec=dict(requests=16, routes="skewed"),
        ),
    )

    note = """
    `x` is this rank's MXFP8 rows in the exchange (`DecodeExperts.inputs`), and `topk_ids` and
    `topk_weights` are the exchange's route slots. The kernel reads all three from the
    workspace. `shared_x` holds the BF16 rows of both ranks of the pair, the even rank's rows
    first. The outputs are this rank's routed sums, `[T, 8192]`, and its shared expert half for
    `shared_x`, `[2 T, 8192]`, both BF16.

    The shared tiles run on the routed stages of the same cooperative launch. The up projection
    runs before the routed tasks, and the down projection between and after them. Both round to
    BF16 as the BF16 GEMMs do, and the up projection takes `relu(x)^2` in fp32 as `ergo_relu2`
    does.

    The cells run on sixteen ranks over four GB300 trays. No CI stage launches one process per
    rank across trays, so `ops/moe/_ergo_shared_decode_experts_rank_job.py` runs them by hand
    under srun. It also checks the routed rows bit for bit against the decode kernel without the
    shared expert, and the shared rows against `cublas_mm`, `ergo_relu2` and `cublas_mm`.

    The generation worker runs `ergo_paired_decode_experts`, which also returns the partner's
    rows. This op followed by `ergo_pair_exchange` is the bitwise reference of that op.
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
        # The attention join placed the MXFP8 rows, and the router the routes, in the exchange.
        return exchange.launch(
            exchange.peer_buffers,
            exchange.ep_rank,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            expert_norm_scale,
            x[0].shape[0],
            eps,
            exchange.timeout.timeout_ns // 1_000_000_000,
            shared_x,
            shared_up,
            shared_down,
        )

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
        """`ergo_mxfp4_experts.reference` of the routes, on its checkpoint-layout expert weights,
        and the shared expert half in fp32, rounded to BF16 where its GEMMs and `ergo_relu2` round.
        With replica slots the routes name slots, and the weights hold every slot of this rank."""
        local = 256 // exchange.ep_size + exchange.replicas
        routed = ergo_mxfp4_experts.reference(
            x,
            topk_ids,
            topk_weights,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            scale_ones=None,
            expert_norm_scale=expert_norm_scale,
            num_experts=256,
            top_k=8,
            intermediate_size=4096,
            local_expert_offset=exchange.ep_rank * local,
            local_num_experts=local,
            eps=eps,
            out_dtype=torch.bfloat16,
            append=None,
            enable_pdl=True,
            dep16_verify=True,
            exchange=exchange,
        )
        with true_fp32_matmul():
            up = ergo_relu2.reference((shared_x.float() @ shared_up.float().t()).to(shared_x.dtype))
            shared = (up.float() @ shared_down.float().t()).to(shared_x.dtype)
        return routed, shared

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


ergo_shared_decode_experts = ErgoSharedDecodeExperts()
