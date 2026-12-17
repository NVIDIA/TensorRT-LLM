# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_MAINST: at small decode widths, work the decode graph forks onto a side stream runs on the main stream instead.

At a few rows a rank the forked kernels are short and the main stream leaves little to hide them under, while every fork
costs an event edge in the captured graph and lets the side kernel take SMs next to the main chain. Each item below
names one fork; at the widths ``on_main`` takes, ``stream_for`` hands the item the current stream in place of its side
stream. The fork's event record / wait then orders the stream after itself (no edge), so the same kernels run on the
same inputs in stream order at the fork point: every output is bitwise the forked form's.

Items (``ITEMS``):

- ``ws``: DEP_MSA_WS_EARLY's reader-scheduler build (and the early pad masks) at the start of the forward.
- ``fold``: DEP_ROUTER_FOLD's operand and fold GEMM beside o_proj.
- ``prod``: DEP_IDXQ_FOLD's horizontal producer beside the decode top-k.

``MAINST_ITEMS`` take the main stream up to ``MAINST_MAX_ROWS`` query rows a rank. In-model decode reads (DEP8, each
item alone against the forked form, us a step at 16 / 24 / 32 rows a rank): ``ws`` -124..-201 / -127..-139 /
-134..-152 (taken); ``prod`` -11 / -31 / -50 at DEP8 but +89 at DEP4 32 rows, and ``fold`` +422 / +329 / +330 (the
fold GEMM beside o_proj pays): both keep their fork. Above 32 rows every fork stays.
"""

from __future__ import annotations

from typing import FrozenSet, Optional

import torch

from tensorrt_llm.logger import logger

ITEMS: FrozenSet[str] = frozenset(("ws", "fold", "prod"))
#: The items that run on the main stream at small widths.
MAINST_ITEMS: FrozenSet[str] = frozenset(("ws",))
MAINST_MAX_ROWS = 32  # capacity: fixed: in-model DEP4 / DEP8 reads at 16 / 24 / 32 rows a rank
_LOGGED: set = set()


def on_main(item: str, rows: Optional[int]) -> bool:
    """Whether ``item``'s side-stream work runs on the main stream for a decode step of ``rows`` query rows a rank."""
    return item in MAINST_ITEMS and rows is not None and 0 < int(rows) <= MAINST_MAX_ROWS


def stream_for(item: str, rows: Optional[int], side: torch.cuda.Stream) -> torch.cuda.Stream:
    """``side``, or the current stream of its device where ``on_main`` takes ``item`` at ``rows``."""
    if not on_main(item, rows):
        return side
    key = (item, int(rows), torch.cuda.is_current_stream_capturing())
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"[M3.1 DEP] DEP_MAINST {item} on the main stream at {int(rows)} rows "
            f"({'captured' if key[2] else 'eager'})"
        )
    return torch.cuda.current_stream(side.device)


def engagement() -> str:
    return f"on: {','.join(sorted(MAINST_ITEMS))} up to {MAINST_MAX_ROWS} rows"
