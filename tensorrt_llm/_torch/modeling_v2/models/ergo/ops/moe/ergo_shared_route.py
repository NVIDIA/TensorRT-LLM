# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert and the top-8 routing of a TEP8 joint-projected verification step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..activation.ergo_relu2 import ergo_relu2
from .ergo_router import DOT_ROWS, ergo_router, ergo_router_logits

if TYPE_CHECKING:
    from ...kernels.small_projection import SharedProjectionPlan


class ErgoSharedRoute(OpWrapper):
    """Compute a TEP8 rank's shared expert rows and route the step's experts.

    `x` is [T, 8192] BF16. `shared_up` [8192, 1024] and `shared_down` [1024, 8192] are
    column-major BF16 views, `router` holds the [256, 8192] BF16 rows and `bias` is FP32 [256].
    Return the [T, 8192] BF16 shared rows, [T, 8] int32 global expert IDs and [T, 8] FP32
    weights. The joint projection squares the shared units after their BF16 rounding. One
    launch then projects them down and routes the FP32 logits with `ergo_router`'s arithmetic.
    With `ready`, its routing CTAs also count themselves on `plan.route_ready(T)` for the
    balanced slot assignment that must follow.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="one verification block, the first joint step without or with online replicas",
            spec=dict(tokens=9),
        ),
        Cell(why="two verification blocks fill three routing CTAs", spec=dict(tokens=18)),
        Cell(why="four verification blocks, the largest short join", spec=dict(tokens=36)),
        Cell(
            why="five verification blocks, the first joint step with static replicas",
            spec=dict(tokens=45),
        ),
        Cell(why="seven verification blocks: 64-token tiles in nine stages", spec=dict(tokens=63)),
        Cell(why="eight verification blocks: 80-token tiles", spec=dict(tokens=72)),
        Cell(why="ten verification blocks at capacity", spec=dict(tokens=90)),
        Cell(why="twelve verification blocks: 112-token tiles", spec=dict(tokens=108)),
        Cell(why="fourteen verification blocks: 128-token tiles", spec=dict(tokens=126)),
        Cell(
            why="sixteen verification blocks: 144-token tiles in six stages",
            spec=dict(tokens=144),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        shared_up: torch.Tensor,
        router: torch.Tensor,
        shared_down: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        plan: SharedProjectionPlan,
        ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        up, logits = plan.up_router(x, shared_up, router)
        return plan.down_route(up, shared_down, logits, bias, scale, ready)

    def is_valid(
        self,
        x: torch.Tensor,
        shared_up: torch.Tensor,
        router: torch.Tensor,
        shared_down: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        plan: SharedProjectionPlan,
        ready: bool = False,
    ) -> None:
        assert plan.supports(x, shared_up, router)
        assert shared_down.shape == (1024, 8192) and shared_down.stride() == (1, 1024)
        assert shared_down.dtype == torch.bfloat16 and shared_down.device == x.device
        assert shared_down.data_ptr() % 128 == 0
        assert bias.shape == (256,) and bias.dtype == torch.float32 and bias.is_contiguous()
        assert bias.device == x.device and bias.data_ptr() % 16 == 0, "bias loads are 16-byte"

    def reference(
        self,
        x: torch.Tensor,
        shared_up: torch.Tensor,
        router: torch.Tensor,
        shared_down: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        plan: SharedProjectionPlan,
        ready: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """FP32 accumulation; the shared units round to BF16 before and after their square.
        `plan` does not change the value."""
        with true_fp32_matmul():
            up = ergo_relu2.reference((x.float() @ shared_up.float()).to(x.dtype))
            shared = (up.float() @ shared_down.float()).to(x.dtype)
        logits = ergo_router_logits.reference(x, router, DOT_ROWS)
        ids, weights = ergo_router.reference(logits, bias, 8, scale)
        return shared, ids, weights


ergo_shared_route = ErgoSharedRoute()
