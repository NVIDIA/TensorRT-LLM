# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lockstep token balance of attention-DP context passes (``TLLM_ADP_CTX_TOKEN_BALANCE=1``, default off).

Why. Under attention DP every MoE layer ends in an all-rank join, so a context step costs, layer by layer, the slowest
rank's work (a ctx DEP4 torch trace: the per-layer dispatch waits are 10.2 % of the step). The layers
want different things:

* the 46 sliding-window layers, and the dense projections of all 62 layers, cost a rank 20.55 us per new token (trace
  fit, the 46 window layers): they want equal TOKENS on every rank;
* the 16 global layers cost a rank its query x key pairs; the context head split already moves 2-KV-head shares of the
  deepest chunk to the other ranks (it removes ~90 % of the pair excess; what is left is ~0.37 of one share).

Equal-cost chunking prices a chunk of n tokens at depth d at (K + d) n against the same budget on every rank. That
equalises a sum over the layers, not every layer: a deep chunk gets fewer tokens than the shallow ranks (4.8k at depth
500k next to 8.2k), and its rank idles in every window layer.

Rule, per pass, from the fill estimates the ranks already all-gather (``TLLM_V2_CTX_COST_DYNAMIC``; no new collective):

* the token target n* is the largest token count any rank reaches under the static rule; no rank goes above it (a rank
  above it lengthens every window layer for all ranks);
* a chunk shallower than the growth depth d* is not charged to the cost budget, so it grows up to n*. Growing it by one
  token removes ``ALPHA`` of window-layer idle on its rank and enlarges its head-split share, i.e. the residual every
  other rank waits for in the global layers, by ``RESIDUAL_PER_SHARE * BETA * d / SHARES_PER_CHUNK``; it pays while
  ``ALPHA > (R - 1) * RESIDUAL_PER_SHARE * BETA * d / SHARES_PER_CHUNK``, i.e. below
  ``d* = SHARES_PER_CHUNK * ALPHA / ((R - 1) * RESIDUAL_PER_SHARE * BETA)`` (~467k tokens for DEP4, ~200k for DEP8);
* deeper chunks keep the equal-cost cap at the static budget (no lowered B*), and shallower chunks fill the rank's
  remaining tokens (shallow fill is free in the cost ledger).

A scheduling decision only: which tokens a rank computes in which step. Kernels, dtypes and numerics are unchanged.
Every rank derives the same plan from the same gathered rows; rows of another width (a rank started without the knob)
give no plan on every rank, and the executor's pass then runs the static budget.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

from tensorrt_llm.logger import logger

ENV = "TLLM_ADP_CTX_TOKEN_BALANCE"
DEPTH_ENV = "TLLM_ADP_CTX_TOKEN_BALANCE_DEPTH"

#: Window-layer work per new token on a rank, ms (46 window layers: unpool .. window attention .. router; a
#: ctx DEP4 trace, per-rank work between joins vs tokens over 31 steps x 4 ranks).
ALPHA_MS_PER_TOKEN = 20.55e-3
#: Global attention per query x key pair over the 16 global layers, ms (one trace: 1.41e11 pairs in 44.7 s of
#: global-attention kernel time).
BETA_MS_PER_PAIR = 0.317e-6
#: Head-split residual in units of one share (one trace: mean global-layer dispatch wait 32.8 ms per step / mean size
#: of one 2-KV-head share of the busiest rank 88.2 ms).
RESIDUAL_PER_SHARE = 0.37
#: 2-KV-head shares per chunk (16 KV heads).
SHARES_PER_CHUNK = 8

#: Fields of a gathered fill estimate under the token balance: (cost in FILL_COST_UNIT, fill class, tokens).
ROW_WIDTH = 3

_ROW_WIDTH_LOGGED = [False]


def enabled_from_env(environ=None) -> bool:
    """``TLLM_ADP_CTX_TOKEN_BALANCE``: 1 turns the rule on, 0 / unset keeps the equal-cost passes."""
    raw = (os.environ if environ is None else environ).get(ENV, "") or "0"
    if raw not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def depth_override_from_env(environ=None) -> int:
    """``TLLM_ADP_CTX_TOKEN_BALANCE_DEPTH``: the growth depth in tokens; 0 / unset derives it from the rank count."""
    raw = (os.environ if environ is None else environ).get(DEPTH_ENV, "") or "0"
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{DEPTH_ENV} must be a non-negative integer, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{DEPTH_ENV} must be a non-negative integer, got {raw!r}")
    return value


def growth_depth(num_ranks: int, depth_override: int = 0) -> int:
    """The depth below which a chunk may grow past its equal-cost cap: the override when set, else the break-even depth
    of the lockstep model (module docstring); 0 (nothing grows) without a lockstep partner."""
    if depth_override > 0:
        return int(depth_override)
    if num_ranks < 2:
        return 0
    return int(
        SHARES_PER_CHUNK
        * ALPHA_MS_PER_TOKEN
        / ((num_ranks - 1) * RESIDUAL_PER_SHARE * BETA_MS_PER_PAIR)
    )


@dataclass(frozen=True)
class PassPlan:
    """One pass's token balance, the same on every rank."""

    token_target: int  # n*: no rank schedules more context tokens than this
    grow_depth: int  # d*: chunks shallower than this are free in the cost ledger


def plan_pass(rows: Sequence[Sequence[int]], depth_override: int = 0) -> Optional[PassPlan]:
    """The pass plan from the gathered rows (row r = rank r's ``(cost, class, tokens)``), or None: rows of another width
    (one ERROR line; every rank sees the same rows, so every rank falls back alike), or no context work anywhere."""
    if not rows:
        return None
    widths = sorted({len(r) for r in rows})
    if widths != [ROW_WIDTH]:
        if not _ROW_WIDTH_LOGGED[0]:
            _ROW_WIDTH_LOGGED[0] = True
            logger.error(
                f"lockstep token balance: the gathered fill estimates have {widths} fields, this build sends "
                f"{ROW_WIDTH} with {ENV}=1: every attention-DP rank must run the same build and setting; such passes "
                f"run the equal-cost budget"
            )
        return None
    target = max(int(r[2]) for r in rows)
    if target <= 0:
        return None
    return PassPlan(token_target=target, grow_depth=growth_depth(len(rows), depth_override))
