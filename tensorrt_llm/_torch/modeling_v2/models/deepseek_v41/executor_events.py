# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor events of the latency-bound DeepSeek-V4.1 targets (``RuntimeHooks.executor_events``): ``CpuSetSplit``
gives ranks that share one NUMA node's CPU set each their own share of its cores (CPU affinity only)."""

from __future__ import annotations

import os
from collections.abc import Sequence

from tensorrt_llm.logger import logger


def _read_cpu_list(path: str) -> list[int]:
    """The CPUs of a sysfs cpu list (``0-3,8``); empty when unreadable."""
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return []
    cpus: list[int] = []
    for part in text.split(","):
        if "-" in part:
            first, last = part.split("-")
            cpus.extend(range(int(first), int(last) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def _siblings(cpu: int) -> list[int]:
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    return _read_cpu_list(path) or [cpu]


def _numa_nodes() -> list[set[int]]:
    root = "/sys/devices/system/node"
    try:
        names = [n for n in os.listdir(root) if n.startswith("node") and n[4:].isdigit()]
    except OSError:
        return []
    return [set(_read_cpu_list(f"{root}/{n}/cpulist")) for n in sorted(names)]


def split_shared_cpu_set(masks: Sequence[Sequence[int]], rank: int) -> list[int] | None:
    """The CPUs of ``rank``'s share of its CPU set (``masks``: per node-local rank), or None to leave it alone: ranks
    with the same set share it when it lies within one NUMA node with a physical core per sharing rank."""
    mine = sorted(set(masks[rank]))
    sharing = [r for r, mask in enumerate(masks) if sorted(set(mask)) == mine]
    if len(sharing) < 2:
        return None
    nodes = _numa_nodes()
    if not nodes or not any(set(mine) <= node for node in nodes):
        return None
    cores: list[list[int]] = []
    seen: set[int] = set()
    for cpu in mine:
        if cpu in seen:
            continue
        core = sorted({c for c in _siblings(cpu) if c in mine} | {cpu})
        seen.update(core)
        cores.append(core)
    count, index = len(sharing), sharing.index(rank)
    if len(cores) < count:
        return None
    share = cores[index * len(cores) // count : (index + 1) * len(cores) // count]
    return sorted(cpu for core in share for cpu in core)


def _children(pid: int, tid: str) -> list[int]:
    try:
        with open(f"/proc/{pid}/task/{tid}/children") as f:
            return [int(child) for child in f.read().split()]
    except (OSError, ValueError):
        return []


def _move_threads(cpus: list[int]) -> int:
    """Move every thread of this process and of its descendant processes (the forked postprocess workers) into
    ``cpus`` (a thread pinned inside it keeps its pin); the count moved."""
    target = set(cpus)
    moved = 0
    pids, seen = [os.getpid()], set()
    while pids:
        pid = pids.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            names = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for name in names:
            try:
                tid = int(name)
                os.sched_setaffinity(tid, (os.sched_getaffinity(tid) & target) or target)
                moved += 1
            except (OSError, ValueError):
                pass
            pids.extend(_children(pid, name))
    return moved


class CpuSetSplit:
    """``ExecutorEvents``: split a CPU set shared by node-local ranks (``split_shared_cpu_set``) before the loop; under
    the affinity opt-out (``worker_affinity_managed()`` false) every CPU set stays as the user configured it."""

    def __init__(self) -> None:
        self._share: list[int] | None = None
        self._applied = False

    def after_warmup(self) -> None:
        # Collective over the node's ranks: every rank reaches this point after warmup.
        from tensorrt_llm._utils import local_mpi_comm

        comm = local_mpi_comm()
        masks = comm.allgather(sorted(os.sched_getaffinity(0)))
        self._share = split_shared_cpu_set(masks, comm.Get_rank())

    def before_overlap_loop(self) -> None:
        from tensorrt_llm.llmapi.utils import worker_affinity_managed

        if self._share is None or self._applied or not worker_affinity_managed():
            return
        self._applied = True
        try:
            moved = _move_threads(self._share)
        except OSError as error:
            logger.warning(f"CPU set split not applied: {error!r}")
            return
        logger.info(
            f"CPU set split: {len(self._share)} CPUs ({self._share[0]}..{self._share[-1]}) for {moved} threads"
        )

    def at_shutdown(self) -> None:
        return


#: One instance per process: hooks built twice compare equal, and a second executor reuses the share.
CPU_SET_SPLIT = CpuSetSplit()
