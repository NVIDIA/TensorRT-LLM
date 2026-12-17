# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8_SMALL_M: a CUTLASS tactic for the native MXFP8 x MXFP8 GEMM at row counts no tuning bucket covers, for the
M3.1 sm_107 context targets.

``trtllm::mxfp8_mxfp8_gemm`` serves a shape from the native tactic cache (keyed by the exact row count below the
large-M tuning bands) and otherwise runs its generic configuration (128x256x256 tiles, 4x4x1 cluster). The startup
tuning pass only profiles the large-M buckets, so every prefill row count below them (the breakable-graph prefill
buckets 256 / 512 / 768 / 1024 included) runs the generic configuration. On sm_107 the 128x128x256 / 2x2x1 tactic is
2.3-3.2x faster at <= 512 rows and 1.5-2.3x at 768-6552 rows on the M3.1 projections (microbenchmark, bitwise in every
cell), and every compiled tactic of the
runner gives the generic configuration's bytes (one FP32 accumulation in K order, no split-K), so the swap is exact.

``install`` registers that tactic, by its CUTLASS configuration name (the runner's tactic index order is a build
detail), for each given ``(N, K)`` at every row count in ``[1, max_rows]`` that the cache does not already serve
(a tuned entry is kept). The cache is process-wide and host-side: a lookup is a map read at launch (or at capture
time inside a CUDA graph), so ``install`` must run before the first capture. A target owns its shapes, its row bound
and the engagement line. A runner without ``get_config_name`` (the tactic cannot be found by name) installs nothing.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch

#: The registered tactic's CUTLASS configuration (tile shape, cluster shape), matched against the runner's names.
TILE = "128x128x256"
CLUSTER = "2x2x1"
#: The native cache's cache-miss sentinel (mxfp8Gemm.cpp kMxfp8TacticCacheMiss).
_MISS = -2
#: The first row count of the native large-M tuning bands (mxfp8Gemm.cpp kMxfp8LargeMMin): rows below it key the
#: cache by their exact count, so registering them never shadows a tuned bucket.
LARGE_M_MIN = 6553

_STATE: dict = {}


def _runner():
    """The native BF16-output MXFP8 runner (torch.classes.trtllm.MXFP8GemmRunner), or None without the build."""
    if "runner" not in _STATE:
        cls = getattr(getattr(torch.classes, "trtllm", None), "MXFP8GemmRunner", None)
        _STATE["runner"] = cls(torch.bfloat16) if cls is not None else None
    return _STATE["runner"]


def tactic_index(runner=None) -> Optional[int]:
    """The runner's tactic index whose configuration is ``TILE`` tiles with a ``CLUSTER`` cluster, or None."""
    runner = runner if runner is not None else _runner()
    if runner is None or not hasattr(runner, "get_config_name"):
        return None
    for i in range(int(runner.get_num_configs())):
        name = runner.get_config_name(i)
        if f"tile shape ID: {TILE}" in name and f"cluster shape ID: {CLUSTER}" in name:
            return i
    return None


def install(shapes: Iterable[Tuple[int, int]], max_rows: int) -> Tuple[Optional[int], int]:
    """Register the tactic for every ``(N, K)`` in ``shapes`` at rows ``1 .. min(max_rows, LARGE_M_MIN - 1)`` where the
    native cache misses. Returns (the tactic index or None when the runner or the tactic is unavailable, the number of
    entries registered)."""
    runner = _runner()
    index = tactic_index(runner)
    if index is None:
        return None, 0
    top = min(int(max_rows), LARGE_M_MIN - 1)
    added = 0
    for n, k in sorted(set((int(n), int(k)) for n, k in shapes)):
        for m in range(1, top + 1):
            if int(runner.get_cached_tactic(m, n, k)) == _MISS:
                runner.register_tactic(m, n, k, index)
                added += 1
    return index, added
