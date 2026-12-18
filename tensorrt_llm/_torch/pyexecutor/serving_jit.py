# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Serving-time Triton JIT detector (TLLM_SERVING_JIT_DETECT=1, default off).

No heavy driver work in an engine process while it serves: a Triton kernel specialization first used
after the start-up warm-up loads a module at its first launch, and compiles first when the on-disk cache misses too --
seconds of host time inside a lockstep step (a ctx server compiled the router kernel for a new token count, 49, twelve
minutes into serving). Installed at import with the switch on; armed once the executor's warm-up is done
(``PyExecutor._event_loop_wrapper``). From then on every specialization this process had not used yet logs a WARNING
with its kernel name and constexpr key, and a line every REPORT_S counts ``serving_jit_compiles`` (the cache manager
stored a new compile) and ``serving_module_loads`` (any in-process cache miss) since arming; the run criterion for both
is 0. Off: nothing is installed. Triton's own JIT path only (``triton.knobs.runtime.jit_cache_hook``; a compile is a
``FileCacheManager.put_group``); other libraries' module loads are not seen.
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Optional

ENV = "TLLM_SERVING_JIT_DETECT"
REPORT_S = 60.0
#: The serving-kernel warm-up (default off; its name is its first scope's): before serving, every specialization of
#: the routers (modeling_musespark_open, the dep8 flat chain), the store's scan kernel and the keepalive spin is
#: compiled or loaded.
WARMUP_ENV = "TLLM_MUSESPARK_ROUTER_WARMUP"
_LOCK = threading.Lock()
_DETECTOR: Optional["ServingJitDetector"] = None


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def warmup_enabled() -> bool:
    return os.environ.get(WARMUP_ENV, "0") == "1"


class ServingJitDetector:
    """Counts the Triton specializations a process first uses after ``arm()``."""

    def __init__(
        self, log: Optional[Callable[[str], None]] = None, report_s: float = REPORT_S
    ) -> None:
        if log is None:
            from tensorrt_llm.logger import logger

            log = logger.warning
        self._log = log
        self.report_s = report_s
        self.rank: Optional[int] = None
        self.armed = False
        self.compiles = 0
        self.loads = 0
        self.installed = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- hooks ---------------------------------------------------------------------------------------------------
    def install(self) -> None:
        """Chain into Triton's JIT cache hook and the file cache manager's group store (idempotent)."""
        if self.installed:
            return
        from triton import knobs
        from triton.runtime import cache

        previous = knobs.runtime.jit_cache_hook
        detector = self

        def jit_cache_hook(*, key, repr, fn, compile, is_manual_warmup, already_compiled):
            if detector.armed:
                detector.note_load(
                    getattr(fn, "name", "?"), _named(fn, compile.get("constants") or {}), repr
                )
            if previous is not None:
                return previous(
                    key=key,
                    repr=repr,
                    fn=fn,
                    compile=compile,
                    is_manual_warmup=is_manual_warmup,
                    already_compiled=already_compiled,
                )
            return False

        knobs.runtime.jit_cache_hook = jit_cache_hook
        put_group = cache.FileCacheManager.put_group

        def counted_put_group(manager, filename, group):
            if detector.armed:
                detector.note_compile(filename)
            return put_group(manager, filename, group)

        cache.FileCacheManager.put_group = counted_put_group
        self.installed = True

    def note_load(self, name: str, constants: dict, repr_: str) -> None:
        with _LOCK:
            self.loads += 1
            n = self.loads
        self._log(
            f"serving JIT (rank {self.rank}): module load #{n} after warm-up: {name} constants {constants} "
            f"({str(repr_)[:300]})"
        )

    def note_compile(self, filename: str) -> None:
        with _LOCK:
            self.compiles += 1
            n = self.compiles
        self._log(f"serving JIT (rank {self.rank}): compile #{n} after warm-up stored {filename}")

    # -- arming --------------------------------------------------------------------------------------------------
    def arm(self, rank: int) -> None:
        """The start-up warm-up is done: count from here on, and report every report_s."""
        if self.armed:
            return
        self.rank = rank
        self.armed = True
        self._log(
            f"serving JIT (rank {rank}): {ENV}=1 armed after the start-up warm-up; every Triton specialization "
            "first used from here on is logged (run criterion: 0)"
        )
        if self.report_s > 0:
            self._thread = threading.Thread(
                target=self._report_loop, daemon=True, name="serving-jit"
            )
            self._thread.start()

    def stats_line(self) -> str:
        return (
            f"serving JIT (rank {self.rank}): serving_jit_compiles {self.compiles}, serving_module_loads "
            f"{self.loads} since the start-up warm-up"
        )

    def _report_loop(self) -> None:
        while not self._stop.wait(self.report_s):
            self._log(self.stats_line())

    def stop(self) -> None:
        self._stop.set()


def _named(fn, constants: dict) -> dict:
    """Triton keys constexprs by argument index paths; name them after the kernel's parameters."""
    names = list(getattr(getattr(fn, "jit_function", None), "arg_names", None) or [])
    out = {}
    for k, v in constants.items():
        i = k[0] if isinstance(k, tuple) and k and isinstance(k[0], int) else k
        out[names[i] if isinstance(i, int) and 0 <= i < len(names) else str(k)] = v
    return out


def detector() -> Optional[ServingJitDetector]:
    """The process's detector, installed on first use when the switch is on; None when off."""
    global _DETECTOR
    if not enabled():
        return None
    with _LOCK:
        if _DETECTOR is None:
            _DETECTOR = ServingJitDetector()
            _DETECTOR.install()
    return _DETECTOR


def arm_from_env(rank: int) -> None:
    """``PyExecutor``: its warm-up is done (no-op with the switch off)."""
    d = detector()
    if d is not None:
        d.arm(rank)
