# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switch for the MiniMax-H3 Ulysses-8 BF16 GateUp bundle on SM100.

On when ``TRTLLM_H3_U8_PROJECTION_BUNDLE`` is unset or ``1``; any other value turns it off.
On SM100 at Ulysses size 8, trunk calls with 1,024 <= M <= 8,192 rows use the U8 2-CTA
GateUp + SwiGLU kernel, which produces the same bytes as the default path at the served rows;
every other configuration keeps the default dispatch. ``u8_projection_variants`` decides once per
model load which kernel variants the trunk layers use.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import torch
from torch import nn

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..kernels.ffn_swiglu_cute_u8 import (
    BANDED_THRESHOLD,
    ffn_swiglu_cute_u8_available,
    ffn_swiglu_cute_u8_variants,
)

U8_PROJECTION_BUNDLE_ENV = "TRTLLM_H3_U8_PROJECTION_BUNDLE"
U8_PROJECTION_ULYSSES_SIZE = 8
U8_PROJECTION_MIN_ROWS = 1024
U8_PROJECTION_MAX_ROWS = 8192


def u8_projection_bundle_enabled(ulysses_size: int) -> bool:
    """Return True when the bundle is on (flag unset or ``1``) and the topology and device match."""
    return (
        os.environ.get(U8_PROJECTION_BUNDLE_ENV, "1") == "1"
        and int(ulysses_size) == U8_PROJECTION_ULYSSES_SIZE
        and torch.cuda.is_available()
        and get_sm_version() == 100
    )


def u8_projection_rows_ok(rows: int) -> bool:
    """Return True for the per-rank trunk row counts the bundle covers."""
    return U8_PROJECTION_MIN_ROWS <= int(rows) <= U8_PROJECTION_MAX_ROWS


def u8_projection_variants(ulysses_size: int) -> frozenset[bool]:
    """The U8 kernel variants, by ``ffn_swiglu_cute_u8_banded`` value, that compile for this load.

    Empty when the bundle is off here or neither variant compiles. Called once per model load;
    each trunk ``GatedMLP`` then keeps them only if its projection has the kernel's shape.
    """
    if not (u8_projection_bundle_enabled(ulysses_size) and ffn_swiglu_cute_u8_available()):
        return frozenset()
    return ffn_swiglu_cute_u8_variants()


def report_u8_projection_use(variants: frozenset[bool], mlps: Iterable[nn.Module]) -> None:
    """On rank 0, say once per load how many trunk MLPs kept the U8 kernel, and for which rows."""
    if not variants or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
        return
    mlps = list(mlps)
    users = sum(bool(getattr(mlp, "u8_projection_bundle", False)) for mlp in mlps)
    spans = {
        False: f"{U8_PROJECTION_MIN_ROWS} to {BANDED_THRESHOLD - 1}",
        True: f"{BANDED_THRESHOLD} to {U8_PROJECTION_MAX_ROWS}",
    }
    rows = " and ".join(spans[banded] for banded in sorted(variants))
    logger.info(
        f"MiniMax-H3 Ulysses-8 GateUp bundle: {users} of {len(mlps)} trunk MLPs use the U8 "
        f"kernel for {rows} rows; other calls keep the default kernel."
    )
