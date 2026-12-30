# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python's cyclic garbage collector in the worker processes (``TRTLLM_WORKER_DISABLE_GC``)."""

import gc
import os
import threading
import time

import psutil

# Every 5 s: a young collection then pauses the worker only for the objects of those 5 s.
_YOUNG_GC_PERIOD_S = 5.0
# RSS growth since the last full collection that runs the next one, so old cyclic garbage stays bounded.
_FULL_GC_RSS_GROWTH_BYTES = 1 << 30  # 1 GiB


class FreezePostprocHeap:
    """The worker's message that makes a postprocess worker run ``disable_postprocess_worker_gc``."""


def worker_gc_disabled() -> bool:
    """Whether ``TRTLLM_WORKER_DISABLE_GC=1`` turns automatic collection off in the worker processes."""
    return os.getenv("TRTLLM_WORKER_DISABLE_GC", "0") == "1"


def disable_postprocess_worker_gc() -> None:
    """Freeze a postprocess worker's live heap and turn its automatic GC off; a thread still collects."""
    # Start-up garbage would never be freed once frozen; the inherited heap is already in the oldest generation.
    gc.collect(1)
    gc.freeze()
    gc.disable()
    threading.Thread(target=_collect_periodically, name="postproc_gc", daemon=True).start()


def _collect_periodically() -> None:
    try:
        process = psutil.Process()
        full_at = process.memory_info().rss + _FULL_GC_RSS_GROWTH_BYTES
        while True:
            time.sleep(_YOUNG_GC_PERIOD_S)
            gc.collect(1)
            if process.memory_info().rss >= full_at:
                gc.collect()
                full_at = process.memory_info().rss + _FULL_GC_RSS_GROWTH_BYTES
    finally:
        # Should this thread stop, the automatic collector takes over again.
        gc.enable()
