# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement statistics for A/B runs of ``shared_ep`` against TEP8 (default off).

``MUSESPARK_OPEN_TEP8_SHARED_EP_STATS=<path prefix>``: every call of the decode placement -- ``ring_buddy_assign``
(TEP8) or ``shared_ep_assign`` (shared EP) -- adds this rank's expert count before and after the balanced placement
to a device accumulator indexed by the attention group's rows of the call -- one call in ``SAMPLE`` (a few layers a
step; each record is a handful of small kernels on the step's critical path) -- and copies the accumulator into pinned
host memory in stream order (captured with the graphs); a host thread, which makes no CUDA call, writes that copy to
``<prefix>.r<rank>.json`` every 20 s (``rows``: the served decode placement; ``rows_ring``: the
ring_buddy calls beside a shared path, i.e. its BF16 layers). The rows of a call identify
its decode batch (8 rows per request), so a phase's per-rank expert counts are its row bucket.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional

import torch

from tensorrt_llm._utils import prefer_pinned

STATS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_STATS"
MAX_ROWS = 1024
SAMPLE = 31

_acc: Optional[torch.Tensor] = None
_host: Optional[torch.Tensor] = None
_calls = [0, 0]
SITES = 2  # 0: the decode placement of the served MoE path; 1: ring_buddy calls beside a shared path (BF16 layers)


def prefix() -> str:
    return os.environ.get(STATS_ENV, "").strip()


def _accumulator(device) -> torch.Tensor:
    global _acc, _host
    if _acc is None:
        # per site and rows: [sum of experts after placement, sum before, calls]
        _acc = torch.zeros((SITES * (MAX_ROWS + 1), 3), dtype=torch.float32, device=device)
        _host = torch.zeros(
            (SITES * (MAX_ROWS + 1), 3), dtype=torch.float32, pin_memory=prefer_pinned()
        )
    return _acc


def record(stats: torch.Tensor, rank: int, ranks: int, rows: int, site: int = 0) -> None:
    """Add one placement call: ``stats`` [2 * ranks] (loads before, loads after), this rank's entries."""
    acc = _accumulator(stats.device)
    if not 0 < rows <= MAX_ROWS:
        return
    _calls[site] += 1
    if _calls[site] % SAMPLE:
        return
    row = site * (MAX_ROWS + 1) + rows
    acc[row, 0] += stats[ranks + rank].float()
    acc[row, 1] += stats[rank].float()
    acc[row, 2] += 1.0
    _host.copy_(acc, non_blocking=True)


def _dump_loop(path: str, rank: int) -> None:
    while True:
        time.sleep(20)
        if _host is None:
            continue
        host = (
            _host.clone()
        )  # host memory only: no CUDA call from this thread (graphs may be capturing)
        n = MAX_ROWS + 1
        sites = [
            {
                int(r) - k * n: [float(v) for v in host[r].tolist()]
                for r in torch.nonzero(host[k * n : (k + 1) * n, 2]).flatten().add(k * n).tolist()
            }
            for k in range(SITES)
        ]
        tmp = f"{path}.r{rank}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(t=time.time(), rank=rank, rows=sites[0], rows_ring=sites[1]), f)
        os.replace(tmp, f"{path}.r{rank}.json")


def install(mapping) -> None:
    """Wrap the TEP8 placement entry (the shared path records itself) and start the dump thread."""
    path = prefix()
    if not path:
        return
    from ..replicated_experts import ring_buddy as _ring_buddy

    original = _ring_buddy.ring_buddy_assign

    site = (
        1
        if os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_GROUPS", "").strip() not in ("", "0", "1")
        else 0
    )

    def ring_buddy_assign(selected, weights, rank, *args, **kwargs):
        out = original(selected, weights, rank, *args, **kwargs)
        ranks = kwargs.get("ranks", 8)
        record(out[2], int(rank), int(ranks), int(selected.shape[0]), site)
        return out

    _ring_buddy.ring_buddy_assign = ring_buddy_assign
    device = torch.device("cuda", torch.cuda.current_device())
    _accumulator(device)
    threading.Thread(target=_dump_loop, args=(path, int(mapping.rank)), daemon=True).start()


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_LOADS=<path prefix>`` (default off): live per-layer expert loads of the
#: shared path. The placement adds its census of every call (slots per global expert over all groups' rows; the
#: same on every rank) and a call count into a device accumulator ``[layers, 257]`` (int64; inside the placement
#: kernel, no extra launch); the last NVFP4 layer of each forward copies it into pinned host memory in stream order
#: (captured with the graphs); a host thread writes ``<prefix>.r<rank>.json`` every 20 s:
#: ``{"t": unix time, "rank": r, "experts": 256, "layers": [[slots of expert 0..255, calls, busy calls], ...]}``
#: (cumulative; per-layer loads over a window = the difference of two dumps; busy calls: calls with at least one valid
#: slot, so idle always-step calls do not dilute per-call loads).
LOADS_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_LOADS"
_loads: Optional[torch.Tensor] = None
_loads_host: Optional[torch.Tensor] = None


def loads_prefix() -> str:
    return os.environ.get(LOADS_ENV, "").strip()


def _loads_dump_loop(path: str, rank: int) -> None:
    while True:
        time.sleep(20)
        host = _loads_host.clone()  # host memory only
        tmp = f"{path}.r{rank}.json.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(t=time.time(), rank=rank, experts=256, layers=host.tolist()), f)
        os.replace(tmp, f"{path}.r{rank}.json")


def loads_accumulator(device, layers: int, rank: int) -> torch.Tensor:
    """The ``[layers, 258]`` device accumulator (allocated and, with a prefix, the dump thread started once; the online
    expert placement reads the pinned copy without one)."""
    global _loads, _loads_host
    if _loads is None:
        _loads = torch.zeros((layers, 258), dtype=torch.int64, device=device)
        _loads_host = torch.zeros((layers, 258), dtype=torch.int64, pin_memory=prefer_pinned())
        if loads_prefix():
            threading.Thread(
                target=_loads_dump_loop, args=(loads_prefix(), int(rank)), daemon=True
            ).start()
    return _loads


def loads_host() -> torch.Tensor:
    """The pinned copy of the accumulator (written once per forward, in stream order)."""
    return _loads_host


def loads_copy() -> None:
    """Copy the accumulator to pinned host memory (stream order; once per forward)."""
    _loads_host.copy_(_loads, non_blocking=True)
