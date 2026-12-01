# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-resetting int32 arrival counters for last-CTA-finishes kernels (CUDA-graph safe).

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/linear_fp8_smallm.py``
(``_counters``, ``counters_all_zero``). czie shares one pool between the folded split-K linears,
the routed-MoE decode split-K (tag ``moe``) and the split-row hyper-connection boundary
(tag ``hc_split``, ``ops/mhc/czie_boundary.py``). Any port here that needs counters takes them from
this module, so one device keeps one pool.

Protocol (every user follows it):
  * a kernel gets ``n`` int32 counters that are 0 between calls;
  * each CTA of a group, after ALL its global stores, runs a block barrier and ONE
    ``atomic_add(+1, sem="acq_rel", scope="gpu")`` on its group's counter; the CTA that sees
    ``old == group_size - 1`` is the last arriver: it reads the others' data (``.cg`` loads),
    finishes, and stores 0 back. No CTA ever spins, so any launch order / residency completes;
  * so a region is 0 after every launch and at every graph replay: no memset node.

Pool: one zeroed ``[_SLOTS, _TILES]`` int32 tensor per device, allocated and synchronized once, at
the first call made OUTSIDE a stream capture (call :func:`ensure_pool` from warmup to be sure).
Rows are handed out per key ``(device, capturing, current stream, tag)``: calls on one stream are
stream-ordered and share their row; two streams never share one; a captured graph bakes a row
that no eager call uses. A tagged key gets ``_MAX_TILES // _TILES`` consecutive rows (one flat view).
:func:`counters` returns None when no pool exists yet during a capture, the pool is full, or the
request exceeds the region: the caller then takes its counter-free fallback.

Caveat: two graphs that share a capture stream share rows, which is safe only because graph
replays on one stream never overlap (true for TensorRT-LLM's CUDA-graph runner).
"""

from typing import Optional

import torch

_SLOTS = 256
_TILES = 2048
_MAX_TILES = 8 * _TILES

_POOL: dict = {}  # device index -> [_SLOTS, _TILES] int32
_ROWS: dict = {}  # key -> flat int32 view
_USED: dict = {}  # device index -> rows handed out


def _index(device) -> int:
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def ensure_pool(device) -> bool:
    """Allocate (zeroed, synchronized) the device's pool if it does not exist. Eager only."""
    idx = _index(device)
    if idx in _POOL:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    pool = torch.zeros((_SLOTS, _TILES), device=torch.device("cuda", idx), dtype=torch.int32)
    torch.cuda.synchronize(idx)  # once per device: the zeros are visible to every stream
    _POOL[idx] = pool
    return True


def counters(device, n: int = _TILES, tag: Optional[str] = None) -> Optional[torch.Tensor]:
    """``>= n`` zeroed int32 counters for the current stream (and tag), or None (take the fallback)."""
    idx = _index(device)
    capturing = torch.cuda.is_current_stream_capturing()
    key = (idx, capturing, torch.cuda.current_stream(idx).cuda_stream, tag)
    if tag is not None and n > _MAX_TILES:
        return None
    row = _ROWS.get(key)
    if row is not None:
        return row if row.numel() >= n else None
    if idx not in _POOL and not ensure_pool(idx):
        return None
    nrows = 1 if tag is None else _MAX_TILES // _TILES
    used = _USED.get(idx, 0)
    if used + nrows > _SLOTS:
        return None
    pool = _POOL[idx]
    row = pool[used : used + nrows].reshape(-1) if tag is not None else pool[used]
    _ROWS[key] = row
    _USED[idx] = used + nrows
    return row if row.numel() >= n else None


def counters_all_zero() -> bool:
    """Every counter of every pool is 0 (a check helper: synchronizes)."""
    return all(int(p.abs().max()) == 0 for p in _POOL.values())
