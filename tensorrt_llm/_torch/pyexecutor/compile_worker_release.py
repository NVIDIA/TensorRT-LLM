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
"""Release torch inductor's compile-worker pools once warmup is over (TRTLLM_RELEASE_COMPILE_WORKERS=1; unset = off).

Why. The first torch.compile of a rank starts a compile-worker pool: a forked Python process
(torch/_inductor/compile_worker/__main__.py) that imported torch and keeps it for the life of the rank, idle once
warmup has compiled what it needs. On a GB300 node of the Muse Spark disaggregated recipes every rank has one, about
3.1 GiB of private memory each (PSS, four per node: ~12.6 GiB per node, ~150 GiB over a 12-node job).
That host memory is worth more lent to the shared KV pool.

When. Once per rank, after `PyExecutor.__init__` has run the model engines' warmup (torch.compile, CUDA graph capture)
and before the worker loop starts, so the donor services, which start after every worker reports ready, already see
the memory as free.

How. `torch._inductor.async_compile.shutdown_compile_workers()` (each pool's own shutdown), then
`torch._inductor.config.compile_threads = 1` unless TRTLLM_RELEASE_COMPILE_WORKERS_KEEP_THREADS=1, so that a compile
after warmup runs in the rank's own process instead of starting a new pool. Setting TORCHINDUCTOR_COMPILE_THREADS=1
in the environment avoids the pool altogether, at the cost of compiling warmup's graphs serially; this switch keeps the
parallel warmup compile and only drops the pool afterwards.

Never fatal: a torch without the API, or any error, logs a warning and leaves the pool alone.
"""

import importlib
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

try:
    from tensorrt_llm.logger import logger
except Exception:  # noqa: BLE001 - the module is also loaded on its own (unit tests, tools) without the package
    import logging

    logger = logging.getLogger(__name__)

__all__ = [
    "RELEASE_COMPILE_WORKERS_ENV",
    "KEEP_THREADS_ENV",
    "ReleaseResult",
    "compile_worker_pools",
    "release_compile_workers",
    "release_compile_workers_enabled",
]

#: Set to 1 to shut down torch inductor's compile-worker pools after warmup. Anything else, or unset, is off.
RELEASE_COMPILE_WORKERS_ENV = "TRTLLM_RELEASE_COMPILE_WORKERS"
#: Set to 1 to leave torch inductor's compile_threads as it is after the release (a later compile may start a pool).
KEEP_THREADS_ENV = "TRTLLM_RELEASE_COMPILE_WORKERS_KEEP_THREADS"

#: What identifies a compile-worker pool process in its command line.
_POOL_MARKER = "compile_worker/__main__"
_GIB = 1 << 30


def release_compile_workers_enabled() -> bool:
    """RELEASE_COMPILE_WORKERS_ENV, the only setting read when the release is off."""
    return os.environ.get(RELEASE_COMPILE_WORKERS_ENV, "0") == "1"


@dataclass
class ReleaseResult:
    """What a release found and did."""

    #: Compile-worker pool processes that were children of this process before the release: pid -> bytes (PSS when
    #: readable, else RSS).
    pools_before: Dict[int, int] = field(default_factory=dict)
    #: Of those, the ones still running after the release.
    pools_after: List[int] = field(default_factory=list)
    #: Whether torch's shutdown was called.
    shutdown_called: bool = False
    #: compile_threads before and after (None when torch's config could not be read).
    threads_before: Optional[int] = None
    threads_after: Optional[int] = None
    #: Why nothing was done, when that is the case.
    skipped: Optional[str] = None

    @property
    def released_bytes(self) -> int:
        """Memory of the pools that are gone now."""
        return sum(size for pid, size in self.pools_before.items() if pid not in self.pools_after)


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return None


def _process_bytes(proc_root: str, pid: int) -> int:
    """PSS of `pid` (smaps_rollup), else its RSS (status), else 0; bytes."""
    rollup = _read_text(os.path.join(proc_root, str(pid), "smaps_rollup"))
    if rollup:
        for line in rollup.splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    status = _read_text(os.path.join(proc_root, str(pid), "status"))
    if status:
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def compile_worker_pools(
    parent_pid: Optional[int] = None, proc_root: str = "/proc"
) -> Dict[int, int]:
    """Running compile-worker pools whose parent is `parent_pid` (default: this process): pid -> bytes."""
    parent_pid = os.getpid() if parent_pid is None else parent_pid
    pools = {}
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return pools
    for entry in entries:
        if not entry.isdigit():
            continue
        stat = _read_text(os.path.join(proc_root, entry, "stat"))
        if not stat:
            continue
        # "pid (comm) state ppid ...": comm may hold spaces and parentheses, so split after the last ')'.
        try:
            ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        except (ValueError, IndexError):
            continue
        if ppid != parent_pid:
            continue
        cmdline = _read_text(os.path.join(proc_root, entry, "cmdline")) or ""
        if _POOL_MARKER in cmdline.replace("\0", " "):
            pools[int(entry)] = _process_bytes(proc_root, int(entry))
    return pools


def _import(name: str):
    return importlib.import_module(name)


def release_compile_workers(
    *,
    rank: Optional[int] = None,
    proc_root: str = "/proc",
    importer: Callable[[str], object] = _import,
) -> Optional[ReleaseResult]:
    """Shut down this process's torch inductor compile-worker pools; None when the switch is off.

    Args:
        rank: Only used in the log line.
        proc_root: Where to look for the pool processes (tests point it at a fake tree).
        importer: How to import torch's modules (tests pass fakes).
    """
    if not release_compile_workers_enabled():
        return None
    who = f"rank {rank}" if rank is not None else f"pid {os.getpid()}"
    result = ReleaseResult()
    try:
        result.pools_before = compile_worker_pools(proc_root=proc_root)
        try:
            config = importer("torch._inductor.config")
            result.threads_before = getattr(config, "compile_threads", None)
        except Exception:  # noqa: BLE001 - torch without inductor: nothing to release
            config = None
        try:
            async_compile = importer("torch._inductor.async_compile")
        except Exception as exc:  # noqa: BLE001
            result.skipped = (
                f"torch._inductor.async_compile is not importable ({type(exc).__name__}: {exc})"
            )
            logger.warning(
                f"{RELEASE_COMPILE_WORKERS_ENV}: {who}: {result.skipped}; nothing released"
            )
            return result
        shutdown = getattr(async_compile, "shutdown_compile_workers", None)
        if shutdown is None:
            result.skipped = (
                "this torch has no torch._inductor.async_compile.shutdown_compile_workers"
            )
            logger.warning(
                f"{RELEASE_COMPILE_WORKERS_ENV}: {who}: {result.skipped}; nothing released"
            )
            return result
        shutdown()
        result.shutdown_called = True
        if config is not None and os.environ.get(KEEP_THREADS_ENV, "0") != "1":
            # A later compile then runs in this process rather than starting a new pool of the same size.
            config.compile_threads = 1
        result.threads_after = (
            getattr(config, "compile_threads", None) if config is not None else None
        )
        result.pools_after = sorted(compile_worker_pools(proc_root=proc_root))
        logger.info(
            f"{RELEASE_COMPILE_WORKERS_ENV}: {who}: shut down torch inductor's compile workers: "
            f"{len(result.pools_before)} pool process(es) before, {len(result.pools_after)} after, "
            f"{result.released_bytes / _GIB:.2f} GiB released; compile_threads {result.threads_before} -> "
            f"{result.threads_after}"
        )
    except Exception as exc:  # noqa: BLE001 - a failed release must not stop the server
        result.skipped = f"{type(exc).__name__}: {exc}"
        logger.warning(
            f"{RELEASE_COMPILE_WORKERS_ENV}: {who}: release failed ({result.skipped}); continuing"
        )
    return result
