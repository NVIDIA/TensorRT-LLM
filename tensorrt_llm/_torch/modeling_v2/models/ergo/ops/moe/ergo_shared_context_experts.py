# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts of the DEP8 context exchange and the BF16 shared expert in one launch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..activation.ergo_relu2 import ergo_relu2
from .ergo_mxfp4_experts import ergo_mxfp4_experts

if TYPE_CHECKING:
    from .context_experts import ContextExperts

# Every rank's rows of an uneven context step: partial M blocks and an idle rank's dummy row.
_UNEVEN_ROWS = (8192, 8192, 6000, 8192, 1, 8192, 4097, 8192)


class ErgoSharedContextExperts(OpWrapper):
    """`ergo_mxfp4_experts` on a DEP8 `ContextExperts` exchange, whose launch also returns the BF16
    shared expert of the same rows, `(relu(shared_x @ shared_up^T))^2 @ shared_down^T`."""

    ARCHS = frozenset({Arch.SM_103})

    # Rank r of eight sends `exchange_rows[r]` rows. Skewed routes give every route to the experts
    # of ranks 2 and 3, so the other ranks run only the shared expert's tiles.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="every DEP8 context rank sends a full step, all of it to two ranks' experts",
            spec=dict(exchange_rows=(8192,) * 8, routes="skewed"),
        ),
        Cell(
            why="every DEP8 context rank sends a full step over all experts",
            spec=dict(exchange_rows=(8192,) * 8, routes="uniform"),
        ),
        Cell(
            why="uneven DEP8 context ranks: partial shared M blocks and an idle rank's dummy row",
            spec=dict(exchange_rows=_UNEVEN_ROWS, routes="skewed"),
        ),
        Cell(
            why="uneven DEP8 context ranks over all experts: one wave holds the idle rank's shared "
            "down projection",
            spec=dict(exchange_rows=_UNEVEN_ROWS, routes="uniform"),
        ),
        Cell(
            why="two full DEP8 context ranks beside 16-row ranks: little routed work, so the full "
            "ranks project the shared expert down before their routed tasks",
            spec=dict(exchange_rows=(8192, 8192) + (16,) * 6, routes="uniform"),
        ),
    )

    note = """
    `x` is this rank's MXFP8 rows in the exchange (`ContextExperts.inputs`) and `shared_x` the
    same rows in BF16. Both outputs are `[T, 8192]` BF16.

    The shared expert's tiles run on the routed stages of the same persistent launch: its up
    projection before the routed tasks, and its down projection after them, or before them when
    this rank's routed work is light or one wave holds it. Both round to BF16 as the BF16 GEMMs
    do, and the up projection takes `relu(x)^2` in fp32 as `ergo_relu2` does.

    The cells run on eight ranks over two GB300 trays. No CI stage launches one process per rank
    across trays, so `ops/moe/_ergo_shared_context_experts_rank_job.py` runs them by hand under
    srun. It also checks both outputs bit for bit against `ergo_mxfp4_experts` on the same
    exchange and the shared expert through `ergo_mm`, `ergo_relu2` and `ergo_mm`.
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
        exchange: ContextExperts,
        exchange_rows: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The residual join already placed the MXFP8 rows in the exchange.
        tokens = x[0].shape[0]
        exchange.ids[:tokens].copy_(topk_ids)
        exchange.weights[:tokens].copy_(topk_weights)
        return exchange.launch(
            exchange.peer_buffers,
            exchange.ep_rank,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            expert_norm_scale,
            tokens,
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
        exchange: ContextExperts,
        exchange_rows: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`ergo_mxfp4_experts.reference` of the routes, on its checkpoint-layout expert weights,
        and the shared expert in fp32, rounded to BF16 where its GEMMs and `ergo_relu2` round."""
        local = 256 // exchange.ep_size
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
            exchange=exchange,
            exchange_rows=exchange_rows,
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
        exchange: ContextExperts,
        exchange_rows: list[int],
    ) -> None:
        data, scales = x
        tokens = data.shape[0]
        # The kernel reads the rows in the exchange, not the tensors it is given.
        assert data.data_ptr() == exchange.data.data_ptr()
        assert scales.data_ptr() == exchange.scales.data_ptr()
        assert data.shape == (tokens, 8192) and scales.shape == (tokens * 256,)
        assert exchange.ep_size == len(exchange_rows) == 8
        assert exchange_rows[exchange.ep_rank] == tokens
        assert 0 < min(exchange_rows) <= max(exchange_rows) <= exchange.max_num_tokens_per_rank
        assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
        assert topk_ids.shape == topk_weights.shape == (tokens, 8), "one route row per token"
        assert shared_x.shape == (tokens, 8192), "shared_x holds the same rows before quantization"


ergo_shared_context_experts = ErgoSharedContextExperts()
