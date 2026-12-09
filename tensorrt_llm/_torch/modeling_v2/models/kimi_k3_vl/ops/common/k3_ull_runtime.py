# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GEN worker's step shell and ``device_copy.CopyPlan`` for the K3 ULL target.

Each piece maps onto its engine contract:

* ``pin_executor`` and ``gil_switch_us`` (:class:`StepShellEvents`, declared via
  :func:`make_runtime_hooks`): before the overlap loop starts, the executor thread is pinned to
  one physical core of the process's CPU set, and other threads of the process are moved off that
  core and its SMT siblings when their affinity permits it. New threads are checked every
  ``PIN_REFRESH_ITERS`` iterations (``on_iteration``). The interpreter's thread switch interval is
  set to ``GIL_SWITCH_US``.
* Per-step host/device copies (:func:`make_copy_plan`, declared on the model as ``copy_plan``):
  routes the step's small metadata and static-input copies through
  ``tensorrt_llm._torch.pyexecutor.device_copy`` and issues the final segment in-graph through the
  one-launch CuTe DSL ``copy_plan_prologue``.

The executor pin reads ``CUDA_VISIBLE_DEVICES`` to identify the node-local GPU.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import replace
from typing import Iterable, Optional, Set

import torch

from tensorrt_llm._torch.pyexecutor.device_copy import (
    CopyPlan,
    CopySite,
    CopySiteEnum,
    Direction,
    InGraph,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks
from tensorrt_llm.logger import logger

from ...kernels.k3r_step.copy_plan_prologue import copy_plan_prologue

_LOG = "K3 ULL step shell"

# The interpreter's thread switch interval while serving (sys.setswitchinterval; Python's default is 5000 us).
GIL_SWITCH_US = 200
# Iterations between two scans that move new threads off the executor's CPU.
PIN_REFRESH_ITERS = 512


class KimiK3UllCopySite(CopySiteEnum):
    """Kimi K3 ULL model-specific per-step host-to-device copy sites."""

    MAMBA_STATE_INDICES = ("k3_ull.mamba_state_indices", Direction.H2D)


_ULL_MERGED_SITES: frozenset[CopySiteEnum] = frozenset(
    {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_IDS,
        CopySite.INPUT_DRAFT_TOKENS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.ATTN_HELIX_POSITION_OFFSETS,
        CopySite.ATTN_HELIX_IS_INACTIVE_RANK,
        CopySite.ATTN_HELIX_GLOBAL_KV_LENS,
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
        CopySite.SPEC_BATCH_SLOT_IDS,
        KimiK3UllCopySite.MAMBA_STATE_INDICES,
    }
)


def make_copy_plan() -> CopyPlan:
    """The target's ``device_copy.CopyPlan`` with the one-launch CuTe DSL in-graph prologue."""
    return CopyPlan(
        merge=_ULL_MERGED_SITES,
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True, prologue_op=copy_plan_prologue),
    )


def smt_siblings(cpu: int) -> Set[int]:
    """``cpu`` and its SMT siblings (just ``cpu`` when sysfs does not say)."""
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return {cpu}
    siblings: Set[int] = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            siblings.update(range(int(a), int(b) + 1))
        elif part:
            siblings.add(int(part))
    return siblings | {cpu}


def physical_gpu_index() -> Optional[int]:
    """Return the node-local GPU index when it can be determined."""
    try:
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
    except RuntimeError:
        return None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return device
    devices = visible.split(",")
    if device < len(devices):
        identifier = devices[device].strip()
        if identifier.isdecimal():
            return int(identifier)
    # A UUID mask may give each rank the same logical device ordinal.
    return None


def pin_executor_cpu(available: Set[int], gpu_index: Optional[int] = None) -> Optional[int]:
    """The CPU the executor thread is pinned to: the ``gpu_index``-th physical core of ``available``.

    A physical core is the lowest CPU of an SMT group; the core of CPU 0 (housekeeping
    interrupts) is skipped. Ranks that share one NUMA-wide set thus get one core per GPU.
    """
    cpus = sorted(available)
    if not cpus:
        return None
    if gpu_index is None:
        gpu_index = physical_gpu_index()
        if gpu_index is None:
            return None
    cores, seen = [], set()
    for cpu in cpus:
        if cpu in seen:
            continue
        siblings = smt_siblings(cpu)
        seen |= siblings
        if 0 not in siblings:
            cores.append(cpu)
    if not cores:
        return cpus[0]
    return cores[gpu_index % len(cores)]


class ExecutorThreadPin:
    """Reserves one CPU for the executor loop where other threads' affinity permits it.

    The calling thread gets ``{cpu}``. Other threads keep their own affinity, minus the reserved
    core's CPUs when that leaves an allowed CPU. Threads started later inherit their creator's
    affinity, so :meth:`maybe_refresh` checks new threads every ``refresh_iters`` iterations.
    """

    def __init__(
        self,
        cpu: int,
        refresh_iters: int = PIN_REFRESH_ITERS,
        fallback_cpus: Optional[Iterable[int]] = None,
    ):
        self.cpu = cpu
        self.tid = threading.get_native_id()
        self._reserved_cpus = smt_siblings(cpu)
        self._fallback_cpus = frozenset(fallback_cpus or ())
        self.refresh_iters = max(1, refresh_iters)
        self._known: Set[int] = set()

    @classmethod
    def create(cls) -> Optional["ExecutorThreadPin"]:
        """Pin the calling thread; None when no CPU can be chosen or the kernel refuses."""
        try:
            available = os.sched_getaffinity(0)
            cpu = pin_executor_cpu(available)
            if cpu is None:
                return None
            pin = cls(cpu, fallback_cpus=frozenset(available) - smt_siblings(cpu))
            os.sched_setaffinity(0, {cpu})
            pin.refresh()
        except (OSError, ValueError) as error:
            logger.warning(f"{_LOG}: executor thread not pinned ({error})")
            return None
        logger.info(f"{_LOG}: executor thread {pin.tid} pinned to CPU {cpu}")
        return pin

    def refresh(self) -> int:
        """Move the threads not seen before off the executor's CPU; returns how many moved."""
        moved = 0
        try:
            tids = [int(t) for t in os.listdir("/proc/self/task")]
        except OSError:
            return 0
        for tid in tids:
            if tid == self.tid or tid in self._known:
                continue
            try:
                current = os.sched_getaffinity(tid)
                if current == {self.cpu} and self._fallback_cpus:
                    target = self._fallback_cpus
                else:
                    target = current - self._reserved_cpus
                if target and target != current:
                    os.sched_setaffinity(tid, target)
                    moved += 1
            except OSError:
                # The thread exited, or its affinity is not ours to change.
                pass
            self._known.add(tid)
        self._known.intersection_update(tids)
        return moved

    def maybe_refresh(self, iteration: int) -> None:
        if iteration % self.refresh_iters == 0:
            self.refresh()


class StepShellEvents:
    """Executor events of the step shell (``ExecutorEvents``): executor pinning and the GIL switch
    interval before the overlap loop; :meth:`on_iteration` rescans threads."""

    _gil_lock = threading.Lock()
    _gil_users = 0
    _gil_original = 0.0

    def __init__(self, *, pin_executor: bool = True) -> None:
        self._pin_executor = pin_executor
        self._gil_active = False
        self.pin: Optional[ExecutorThreadPin] = None

    def after_warmup(self) -> None:
        return

    def before_overlap_loop(self) -> None:
        # Runs on the executor thread. ExecutorThreadPin.create logs and returns None on an OS refusal.
        if self._pin_executor:
            self.pin = ExecutorThreadPin.create()
        with StepShellEvents._gil_lock:
            if self._gil_active:
                return
            if StepShellEvents._gil_users == 0:
                StepShellEvents._gil_original = sys.getswitchinterval()
                sys.setswitchinterval(GIL_SWITCH_US * 1e-6)
                logger.info(
                    f"{_LOG}: thread switch interval {sys.getswitchinterval() * 1e6:.0f} us"
                )
            StepShellEvents._gil_users += 1
            self._gil_active = True

    def at_shutdown(self) -> None:
        with StepShellEvents._gil_lock:
            if self._gil_active:
                StepShellEvents._gil_users -= 1
                self._gil_active = False
                if StepShellEvents._gil_users == 0:
                    sys.setswitchinterval(StepShellEvents._gil_original)

    def on_iteration(self, iteration: int) -> None:
        if self.pin is not None:
            self.pin.maybe_refresh(iteration)


def make_runtime_hooks(
    base: Optional[RuntimeHooks] = None, *, pin_executor: bool = True
) -> RuntimeHooks:
    """``base`` (the defaults when None) plus the step-shell executor events.

    Per-step copies are declared separately on the model via :func:`make_copy_plan`
    (``device_copy.CopyPlan``), leaving all legacy step-input pack switches off.
    """
    events = StepShellEvents(pin_executor=pin_executor)
    return replace(
        base or DEFAULT_RUNTIME_HOOKS,
        pack_step_inputs=False,
        pack_spec_rng_uploads=False,
        skip_unchanged_h2d=False,
        step_input_pack_factory=None,
        spec_step_fold=None,
        executor_events=events,
    )


__all__ = [
    "GIL_SWITCH_US",
    "PIN_REFRESH_ITERS",
    "ExecutorThreadPin",
    "KimiK3UllCopySite",
    "StepShellEvents",
    "make_copy_plan",
    "make_runtime_hooks",
    "pin_executor_cpu",
    "smt_siblings",
]
