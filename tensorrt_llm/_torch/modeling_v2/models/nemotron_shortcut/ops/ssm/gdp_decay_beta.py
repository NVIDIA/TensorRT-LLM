# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for Gated Delta Product log-decay, linear decay, and sigmoid beta."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_decay_beta import launch_gdp_decay_beta


class GdpDecayBeta(OpWrapper):
    """Compute clamped FP32 log-decay, exp(log-decay), and sigmoid beta in one launch."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="single decode row with 2 substeps",
            spec=dict(rows=1, heads=16, m=2, clamp=5.0, g_lin_start=0),
        ),
        Cell(
            why="pure prefill batch skips linear gates",
            spec=dict(rows=67, heads=32, m=2, clamp=5.0, g_lin_start=67),
        ),
        Cell(
            why="mixed prefill and decode inside one tile",
            spec=dict(rows=23, heads=16, m=2, clamp=5.0, g_lin_start=5),
        ),
    )

    def __call__(
        self,
        time: torch.Tensor,
        beta: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        g_clamp: float,
        m: int,
        *,
        g_lin_start: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return launch_gdp_decay_beta(
            time, beta, a_log, dt_bias, g_clamp, m, g_lin_start=g_lin_start
        )

    def reference(
        self,
        time: torch.Tensor,
        beta: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        g_clamp: float,
        m: int,
        *,
        g_lin_start: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_decay = -a_log.float().exp() * F.softplus(time.float() + dt_bias.float())
        if g_clamp > 0.0:
            log_decay = log_decay.clamp_min(-float(g_clamp))
        g_lin = log_decay[g_lin_start:].exp()
        beta_out = torch.sigmoid(beta.float()).to(beta.dtype).view(time.shape[0], m, time.shape[1])
        return log_decay, g_lin, beta_out

    def is_valid(
        self,
        time: torch.Tensor,
        beta: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        g_clamp: float,
        m: int,
        *,
        g_lin_start: int = 0,
    ) -> None:
        assert time.is_cuda and beta.is_cuda and a_log.is_cuda and dt_bias.is_cuda
        assert time.ndim == 2 and beta.ndim == 2
        assert time.shape[0] == beta.shape[0] and m >= 1
        assert beta.shape[1] == m * time.shape[1]
        assert time.stride(1) == 1 and beta.stride(1) == 1
        assert a_log.ndim == 1 and dt_bias.ndim == 1
        assert a_log.shape[0] == dt_bias.shape[0] == time.shape[1]
        assert a_log.is_contiguous() and dt_bias.is_contiguous()
        assert g_clamp >= 0.0
        assert (
            isinstance(g_lin_start, int)
            and not isinstance(g_lin_start, bool)
            and 0 <= g_lin_start <= time.shape[0]
        )


gdp_decay_beta = GdpDecayBeta()
