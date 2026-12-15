# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tactic pins shipped with the MiniMax-M3.1-Flash sm_107 targets.

Each target names its topology (``tp2``, ``tp4``, ``tp8``, ...). Before the warmup tuning pass, ``install`` loads the
topology's files from ``m31_tuning/sm107/<topology>/`` in this package:

* ``autotuner_cache.json``: an ordinary TensorRT-LLM AutoTuner cache file (``AutoTunerProfilingCache.save_cache``
  format) whose entries carry their tactic's name (``TunableRunner.tactic_name``). The AutoTuner loads it
  (``load_bundle``) and checks each entry against its runner on the first lookup: a tactic of that name is served,
  otherwise the entry is dropped with an ``[M31_PIN] unresolved`` line and tuned again. Every shape the warmup tunes
  that the file does not cover logs ``[M31_PIN] retune``. Both are counted per rank and reported at exit. An entry
  without a name (an index a rebuild may reorder) is not loaded; it is reported as unresolved and tuned again.

``TLLM_AUTOTUNER_CACHE_PATH`` (an explicit AutoTuner cache) takes precedence over the bundle; the path
``tensorrt_llm`` derives from ``TRTLLM_CACHE_DIR`` is not explicit, so the bundle is installed and the AutoTuner then
loads and saves that cache file over it. Without a bundle file for the topology nothing is loaded.
"""

import atexit
import os
from pathlib import Path
from typing import Any, Optional, Tuple

AUTOTUNER_FILE = "autotuner_cache.json"
AUTOTUNER_CACHE_ENV = "TLLM_AUTOTUNER_CACHE_PATH"
UNIFIED_CACHE_ENV = "TRTLLM_CACHE_DIR"
BUNDLE_ROOT = Path(__file__).resolve().parent / "m31_tuning" / "sm107"


def _explicit_autotuner_cache() -> Optional[str]:
    """The AutoTuner cache path set for this process, or None when there is none or it is the unified cache's
    default (``tensorrt_llm`` sets it at import from ``TRTLLM_CACHE_DIR``)."""
    path = os.environ.get(AUTOTUNER_CACHE_ENV)
    root = os.environ.get(UNIFIED_CACHE_ENV)
    if path and root:
        from tensorrt_llm._bootstrap import _unified_cache_defaults

        if path == _unified_cache_defaults(root)[AUTOTUNER_CACHE_ENV]:
            return None
    return path or None


def bundle_dir(topology: str) -> Path:
    """The bundle directory of ``topology`` (it may not exist)."""
    return BUNDLE_ROOT / topology


def _info(message: str) -> None:
    from tensorrt_llm.logger import logger

    logger.info(message)


class PinReporter:
    """Counts and logs the bundled entries no tactic matches and the shapes the bundle does not cover."""

    def __init__(self, topology: str, rank: int) -> None:
        self.topology = topology
        self.rank = rank
        self.unresolved_count = 0
        self.retune_count = 0
        self._final_logged = False

    def unresolved(self, cache_key: Tuple, name: Optional[str]) -> None:
        self.unresolved_count += 1
        _info(
            f"[M31_PIN] unresolved rank={self.rank} op={cache_key[0]} runner={cache_key[1]} "
            f"shapes={cache_key[3]} tactic={name!r}"
        )

    def retune(self, custom_op: str, shapes: Any) -> None:
        self.retune_count += 1
        _info(f"[M31_PIN] retune rank={self.rank} op={custom_op} shapes={shapes}")

    def final(self) -> None:
        if self._final_logged:
            return
        self._final_logged = True
        _info(
            f"[M31_PIN] final rank={self.rank} topology={self.topology}: unresolved {self.unresolved_count} "
            f"retune {self.retune_count}"
        )


def install(topology: str, rank: int, tuner: Optional[Any] = None) -> Optional[PinReporter]:
    """Load this rank's bundled pins into the AutoTuner. Returns the reporter, or
    None when nothing was loaded (an explicit AutoTuner cache, or no bundle)."""
    if _explicit_autotuner_cache():
        _info(f"[M31_PIN] bundled pins not loaded rank={rank}: {AUTOTUNER_CACHE_ENV} is set")
        return None
    directory = bundle_dir(topology)
    path = directory / AUTOTUNER_FILE
    if not path.is_file():
        _info(f"[M31_PIN] no bundle rank={rank} topology={topology} ({directory})")
        return None

    if tuner is None:
        from tensorrt_llm._torch.autotuner import AutoTuner

        tuner = AutoTuner.get()
    reporter = PinReporter(topology, rank)
    cache = tuner.profiling_cache
    before = len(cache.bundled_names)
    for key in cache.load_bundle(path, rank):
        reporter.unresolved(key, None)
    loaded = len(cache.bundled_names) - before
    tuner.bundle_reporter = reporter
    atexit.register(reporter.final)
    _info(f"[M31_PIN] loaded rank={rank} topology={topology}: {loaded} AutoTuner entries")
    return reporter
