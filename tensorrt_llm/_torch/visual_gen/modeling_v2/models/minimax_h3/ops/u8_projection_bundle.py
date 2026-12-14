# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switch for the MiniMax-H3 Ulysses-8 BF16 GateUp bundle on SM100.

On when ``TRTLLM_H3_U8_PROJECTION_BUNDLE`` is unset or ``1``; any other value turns it off.
On SM100 at Ulysses size 8, trunk calls with 1,024 <= M <= 8,192 rows use the U8 2-CTA
GateUp + SwiGLU kernel, which produces the same bytes as the default path at the served rows;
every other configuration keeps the default dispatch.
"""

from __future__ import annotations

import os

import torch

from tensorrt_llm._utils import get_sm_version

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
