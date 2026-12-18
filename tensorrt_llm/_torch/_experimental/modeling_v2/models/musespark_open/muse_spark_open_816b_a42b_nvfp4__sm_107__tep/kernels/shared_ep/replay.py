# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing replay for performance comparisons (default off; changes the model's outputs).

``MUSESPARK_OPEN_ROUTE_REPLAY=<npz>`` with ``ids`` [S, L, N, 8] (captured top-k ids: S sequences, L layers, N tokens):
the decode placement -- ``ring_buddy_assign`` (TEP8) and ``shared_ep_assign`` (shared EP) -- sees replayed ids
instead of the router's. Each request (8 consecutive rows) takes 8 consecutive tokens of one captured sequence at a
pseudo-random position, picked by a hash of (the call site's call counter, the attention group, the request); the
recorded layer is the counter mod L. The counter lives on the device and advances once per call (graph-safe: the
last of the call's programs advances it); every
rank of a group, and every group of a shared domain, makes the same calls in the same order, so all ranks replay the
same ids. Rows the router left unused (< 0) stay unused; the router's weights are kept.
``MUSESPARK_OPEN_ROUTE_REPLAY_SALT=<int>`` (default 0): the group number of an independent TEP8 server, so that
reference server g samples like group g of a shared domain (whose rows carry their group already).
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

REPLAY_ENV = "MUSESPARK_OPEN_ROUTE_REPLAY"
SALT_ENV = "MUSESPARK_OPEN_ROUTE_REPLAY_SALT"
TOP_K = 8
ROWS_PER_REQUEST = 8
MAX_ROWS = 1024
ROWS_PER_PROGRAM = 32

_ids: Optional[torch.Tensor] = None


def path() -> str:
    return os.environ.get(REPLAY_ENV, "").strip()


def salt() -> int:
    return int(os.environ.get(SALT_ENV, "0") or 0)


@triton.jit
def _replay_kernel(
    sel_in, sel_out, ids, ctr, ticket, rows, rows_per_group, salt, S, L, N, BLOCK: tl.constexpr
):
    # BLOCK rows per program; the last program to finish advances the counter (after every program has read it)
    c = tl.load(ctr)
    e = tl.program_id(0) * (BLOCK * 8) + tl.arange(0, BLOCK * 8)
    row = e // 8
    k = e % 8
    mask = row < rows
    g = row // rows_per_group + salt
    q = row % rows_per_group
    req = q // 8
    j = q % 8
    x = (c * 1000003 + g * 7919 + req) & 0x7FFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    s = x % S
    p = (x // S) % (N - 8)
    lyr = c % L
    v = tl.load(ids + ((s * L + lyr) * N + p + j) * 8 + k, mask=mask, other=0).to(tl.int32)
    old = tl.load(sel_in + e, mask=mask, other=-1)
    tl.store(sel_out + e, tl.where(old >= 0, v, old), mask=mask)
    tl.debug_barrier()
    last = tl.atomic_add(ticket, 1) == tl.num_programs(0) - 1
    tl.store(ctr, c + 1, mask=last)
    tl.store(ticket, 0, mask=last)


def _load(device) -> torch.Tensor:
    global _ids
    if _ids is None:
        import numpy as np

        _ids = torch.from_numpy(np.ascontiguousarray(np.load(path())["ids"]).astype(np.int16)).to(
            device
        )
        assert _ids.dim() == 4 and _ids.shape[3] == TOP_K and _ids.shape[2] > 8, tuple(_ids.shape)
    return _ids


class ReplaySite:
    """One call site's counter (and output buffer when it does not replay in place)."""

    def __init__(self, device, max_rows: int = 0):
        self.ids = _load(device)
        self.ctr = torch.zeros(1, dtype=torch.int64, device=device)
        self.ticket = torch.zeros(1, dtype=torch.int32, device=device)
        self.out = (
            torch.empty((max_rows, TOP_K), dtype=torch.int32, device=device) if max_rows else None
        )

    def __call__(
        self, selected: torch.Tensor, rows_per_group: int, salt: int = 0, inplace: bool = False
    ):
        rows = selected.shape[0]
        out = selected if inplace else self.out[:rows]
        S, L, N, _ = self.ids.shape
        block = ROWS_PER_PROGRAM
        _replay_kernel[(triton.cdiv(rows, block),)](
            selected,
            out,
            self.ids,
            self.ctr,
            self.ticket,
            rows,
            int(rows_per_group),
            int(salt),
            S,
            L,
            N,
            BLOCK=block,
            num_warps=4,
        )
        return out


def install(mapping) -> None:
    """Wrap the TEP8 placement entry (the shared path replays itself when its state is built)."""
    if not path():
        return
    from ..replicated_experts import ring_buddy as _ring_buddy

    device = torch.device("cuda", torch.cuda.current_device())
    site = ReplaySite(device, MAX_ROWS)
    original = _ring_buddy.ring_buddy_assign
    s = salt()

    def ring_buddy_assign(selected, weights, rank, *args, **kwargs):
        if (
            0 < selected.shape[0] <= MAX_ROWS
            and selected.dtype == torch.int32
            and selected.is_contiguous()
        ):
            selected = site(selected, selected.shape[0], s)
        return original(selected, weights, rank, *args, **kwargs)

    _ring_buddy.ring_buddy_assign = ring_buddy_assign
