# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Page-locked host memory for Engram tables."""

import contextlib
import fcntl
import os
import signal
import subprocess  # nosec B404 - runs this package's eviction helper with sys.executable and fixed arguments
import sys
import time

import pynvml

from tensorrt_llm._torch.host_numa import (
    HostNumaMem,
    HostNumaOutOfMemoryError,
    HostRegisteredMem,
    ImportedHostMem,
    host_numa_node,
    round_up,
)
from tensorrt_llm.logger import logger

__all__ = [
    "HostNumaMem",
    "HostNumaOutOfMemoryError",
    "HostRegisteredMem",
    "ImportedHostMem",
    "evict_numa_node_page_cache",
    "host_numa_mem",
    "host_numa_node",
    "node_gpu_numa_nodes",
    "round_up",
]

# "0" turns off page-cache eviction, and the lock around it, for a node that is out of memory.
_EVICT_ENV = "TRTLLM_ENGRAM_EVICT_PAGE_CACHE"
# Eviction faults memory in 4 GiB steps until about 16 GiB of clean cache is left on the node.
_EVICT_CHUNK = 4 << 30  # 4 GiB
_EVICT_MARGIN = 16 << 30  # 16 GiB
# One eviction at a time for every process that sees this sysfs, so only one NUMA node is ever drained.
_EVICT_LOCK = "/sys/devices/system/node/online"
_EVICT_LOCK_WAIT_S = 600  # 10 min
# Caps how long a stuck child keeps every other rank's allocation waiting on the lock.
_EVICT_TIMEOUT_S = 120  # 2 min


def node_gpu_numa_nodes() -> list[int]:
    """Closest host NUMA node of every GPU of this node, hidden ones included (-1 if NVML gives none);
    empty if NVML cannot tell."""
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return []
    try:
        nodes = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            mask = pynvml.nvmlDeviceGetMemoryAffinity(handle, 1, pynvml.NVML_AFFINITY_SCOPE_NODE)[0]
            nodes.append((mask & -mask).bit_length() - 1)
        return nodes
    except pynvml.NVMLError:
        return []
    finally:
        with contextlib.suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()


def evict_numa_node_page_cache(node: int, lock_fd: int) -> bool:
    """Evict host NUMA ``node``'s clean page cache from a child process; False if the child could not run."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_evict_page_cache.py")
    command = [sys.executable, script, str(node), str(_EVICT_CHUNK), str(_EVICT_MARGIN)]
    try:
        # The child inherits the lock, so it stays held even if this process dies first.
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            pass_fds=(lock_fd,),
            timeout=_EVICT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning(f"Engram: page-cache eviction on NUMA node {node} failed: {error}")
        return False
    return result.returncode in (0, -signal.SIGKILL)


@contextlib.contextmanager
def _eviction_lock(mode: int):
    """Hold the eviction lock in ``mode``; yields ``(fd, waited)``, or None if it cannot be taken in time."""
    try:
        lock = open(_EVICT_LOCK)
    except OSError as error:
        logger.debug(f"Engram: no page-cache eviction lock: {error}")
        yield None
        return
    with lock:
        deadline, waited = time.monotonic() + _EVICT_LOCK_WAIT_S, False
        while True:
            try:
                fcntl.flock(lock, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    logger.warning("Engram: timed out waiting for the page-cache eviction lock")
                    yield None
                    return
                waited = True
                time.sleep(0.5)
            except OSError as error:
                logger.debug(f"Engram: no page-cache eviction lock: {error}")
                yield None
                return
        yield lock.fileno(), waited


def host_numa_mem(size: int, device: int, numa_node: int, shareable: bool = False) -> HostNumaMem:
    """``HostNumaMem``, retried after evicting the node's page cache if the node is out of memory,
    unless ``TRTLLM_ENGRAM_EVICT_PAGE_CACHE=0``."""
    if os.environ.get(_EVICT_ENV, "1").lower() in ("0", "false"):
        return HostNumaMem(size, device, numa_node, shareable=shareable)
    try:
        # Shared: wait out an eviction in progress, whose child this allocation could push into the OOM killer.
        with _eviction_lock(fcntl.LOCK_SH):
            return HostNumaMem(size, device, numa_node, shareable=shareable)
    except HostNumaOutOfMemoryError as error:
        # cuMemCreate needs 2 MiB blocks, which a node full of page cache often cannot provide.
        with _eviction_lock(fcntl.LOCK_EX) as taken:
            if taken is None:
                raise
            lock_fd, waited = taken
            if waited:
                # The process that held the lock may have evicted this node already.
                with contextlib.suppress(HostNumaOutOfMemoryError):
                    return HostNumaMem(size, device, numa_node, shareable=shareable)
            logger.warning(
                f"Engram: {error}; evicting the page cache of NUMA node {numa_node}, which every "
                f"process on the node loses ({_EVICT_ENV}=0 turns this off)"
            )
            if not evict_numa_node_page_cache(numa_node, lock_fd):
                raise
            logger.info(f"Engram: evicted page cache on NUMA node {numa_node}, retrying")
            return HostNumaMem(size, device, numa_node, shareable=shareable)
