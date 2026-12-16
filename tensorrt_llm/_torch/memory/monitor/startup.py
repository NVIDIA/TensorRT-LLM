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
"""What executor startup already measures, handed to the monitor.

Startup keeps its own accounts, and the report reuses them rather than
measuring again:

* ``_ExecutorMemoryMonitor`` in ``py_executor_creator`` records free device
  memory around each creation step and knows which step failed. It also
  owns the tuning advice for each step.
* KV cache sizing profiles a forward pass and turns the result into a plan:
  a peak for everything outside the KV cache, with the KV cache sized into
  what is left.

Those producers push into this module; nothing here reaches back into them.

The executor's own step figures are device-wide (``total - free``), so on a
shared GPU another process allocating or freeing memory mid-step changes
what the step appears to take. Outside ``off`` mode, each step is therefore
also measured per process through NVML, and that figure is the one shown
whenever it is available. The KV sizing plan is device-wide too, so it is
compared only with device-wide usage.

A startup that sizes the KV cache builds a temporary executor first and
releases it before building the final one. Regions for resources each
executor owns (KV transfer buffers, the LoRA device cache) are recorded for
the final executor only (:func:`set_sizing_pass`); what the temporary one
allocates and frees shows in the steps that allocate and free it. Regions
for resources that outlive it, such as communicators, are recorded either
way.

Only the executor that owns the record writes to it: while another executor
is built alongside a running one, every writer is a no-op
(:func:`recording_paused`).

The module holds one startup's record. ``startup_window`` clears it when an
executor's startup begins; :func:`clear` is the reset.
"""

from __future__ import annotations

import contextlib
import functools
import os
from dataclasses import dataclass
from typing import Iterator

import torch

from tensorrt_llm.logger import logger

from .capability import nvml_process_usage
from .providers import collect_all
from .schema import GIB, Category, Group, Placement, signed_gib
from .settings import OFF, full_mode, mode

__all__ = [
    "DEVICE_WIDE_NOTE",
    "KvSizingBudget",
    "MemoryPlan",
    "Reading",
    "RegionSample",
    "region",
    "set_sizing_pass",
    "residual_breakdown",
    "begin_stage",
    "StageSample",
    "StartupReport",
    "advice_for_stage",
    "baseline",
    "baseline_runtime_claimed",
    "baseline_sites",
    "clear",
    "failed_stage",
    "memory_plan",
    "record_baseline",
    "record_memory_plan",
    "record_stage",
    "set_stage_advice",
    "stages",
    "recording_paused",
    "step_name",
]


@dataclass(frozen=True)
class StageSample:
    stage: str
    name: str
    free_before: int
    free_after: int | None  # None for the step that failed
    #: This process's growth over the step, from NVML; ``None`` if unknown.
    process_taken: int | None = None
    #: Growth that neither PyTorch nor any component accounts for -- the
    #: step's share of the "CUDA and library overhead" row.
    residual_taken: int | None = None

    @property
    def device_taken(self) -> int | None:
        return None if self.free_after is None else self.free_before - self.free_after

    def format_completed(self) -> str:
        """Render net growth with the scope of the two readings used."""
        if self.process_taken is not None:
            taken, scope = self.process_taken, "this process"
        elif self.device_taken is not None:
            taken, scope = self.device_taken, "device-wide"
        else:
            raise ValueError(f"stage {self.stage!r} has neither process nor device completion data")
        return f"    {signed_gib(taken, 8)} GiB  {self.name} ({scope})"


@dataclass(frozen=True)
class KvSizingBudget:
    """Device-wide inputs and applied deductions, in bytes, for one rank."""

    #: Device capacity reported by CUDA.
    device_total: int
    #: Peak PyTorch allocation during the profiling forward pass.
    torch_peak: int
    #: Estimated device usage outside the PyTorch allocator during profiling.
    outside_torch: int
    #: Temporary KV pools credited back to the sizing budget.
    temporary_kv: int
    #: Multimodal encoder memory reserved before applying the fraction.
    encoder: int
    #: Fixed attention workspace reserved before applying the fraction.
    attention: int
    #: Sampler penalty workspace reserved before applying the fraction.
    penalty: int
    #: Configured share of the available memory assigned to KV.
    fraction: float
    #: Available bytes after the temporary pool credit and pre-fraction reserves.
    before_fraction: int
    #: Bytes assigned to KV by applying the fraction, before further deductions.
    fraction_budget: int
    #: PyTorch headroom reserved for the context-KV-only drafter.
    drafter: int
    #: Indexer logits workspace deducted from the fraction budget.
    indexer: int
    #: Whole bytes deducted for the context-MLA staging workspace.
    context_mla: int
    #: Balance after workspace deductions and before sizing applies user limits.
    before_limits: int
    #: Configured max_gpu_total_bytes passed to the KV cache manager.
    final_budget: int
    #: Driver safety margin reserved before applying the fraction.
    driver_safety_margin: int = 0

    @property
    def profiled_peak(self) -> int:
        return self.torch_peak + self.outside_torch

    @property
    def non_kv_peak(self) -> int:
        # Drafter tensors are already in the profiled peak; their reserve protects PyTorch headroom.
        return self.device_total - self.before_fraction + self.indexer + self.context_mla

    def render(self) -> list[str]:
        other = (
            self.device_total
            - self.profiled_peak
            + self.temporary_kv
            - self.encoder
            - self.attention
            - self.penalty
            - self.driver_safety_margin
            - self.before_fraction
        )
        driver_reserve = (
            f", driver safety margin {self.driver_safety_margin / GIB:.3f}"
            if self.driver_safety_margin
            else ""
        )
        other_reserve = f", other {other / GIB:.3f}" if other else ""
        return [
            "  KV sizing budget (GiB):",
            f"    Device total {self.device_total / GIB:.3f}; profiled peak {self.profiled_peak / GIB:.3f} "
            f"(PyTorch allocated peak {self.torch_peak / GIB:.3f} + estimated outside PyTorch "
            f"{self.outside_torch / GIB:.3f}); temporary KV added back {self.temporary_kv / GIB:.3f}",
            f"    Reserves before fraction: multimodal encoder {self.encoder / GIB:.3f}, "
            f"fixed attention {self.attention / GIB:.3f}, sampler penalty {self.penalty / GIB:.3f}"
            f"{driver_reserve}{other_reserve}",
            f"    Available {self.before_fraction / GIB:.3f} x {self.fraction:.6g} "
            f"= {self.fraction_budget / GIB:.3f} for KV "
            f"({(self.before_fraction - self.fraction_budget) / GIB:.3f} held back)",
            f"    Reserves after fraction: drafter headroom {self.drafter / GIB:.3f}, "
            f"indexer logits {self.indexer / GIB:.3f}, context MLA {self.context_mla / GIB:.3f}",
            f"    Before sizing limits {self.before_limits / GIB:.3f}; deducted during sizing "
            f"{(self.before_limits - self.final_budget) / GIB:.3f}; max_gpu_total_bytes passed to KV manager "
            f"{self.final_budget / GIB:.3f} ({self.final_budget} bytes)",
        ]


@dataclass(frozen=True)
class MemoryPlan:
    """KV cache sizing's plan, device-wide."""

    #: Peak for everything except the KV cache, reserves included.
    non_kv_peak: int
    #: PyTorch allocations made by the profiled forward pass, if profiled.
    activation: int | None
    budget: KvSizingBudget | None = None


@dataclass(frozen=True)
class Reading:
    """This process's memory, split the way the report splits it.

    ``torch`` and ``known`` are populated while this executor records its
    startup (full mode, recording not paused) and ``None`` for a lightweight
    per-process NVML reading outside full recording.
    """

    process: int  # NVML, this process
    torch: int | None = None  # memory_reserved()
    known: int | None = None  # what components account for outside PyTorch

    @property
    def residual(self) -> int | None:
        if self.torch is None or self.known is None:
            return None
        return self.process - self.torch - self.known


@dataclass(frozen=True)
class RegionSample:
    """Unexplained growth across a named piece of code, e.g. a library's init."""

    name: str
    stage: str | None
    residual_taken: int
    #: Recorded before the first step's reading, which therefore includes it.
    before_first: bool = False


_stages: list[StageSample] = []
_regions: list[RegionSample] = []
#: Residual taken by regions nested in each open region, innermost last, so
#: a region inside another is not counted twice.
_open_regions: list[int] = []
_first: Reading | None = None
_active_stage: str | None = None
_failed: StageSample | None = None
_names: dict[str, str] = {}
_advice: dict[str, str] = {}
_plan: MemoryPlan | None = None


#: Group totals recorded once startup (including warmup) completes. Later
#: reports show each group's change against it.
_baseline: dict[Group, int | None] | None = None
#: Per-site untagged PyTorch bytes present when the warmup baseline was taken,
#: so serving-time growth suggestions rank sites by post-warmup growth.
_baseline_sites: dict[str, int] | None = None
#: Bytes in runtime-claimed buffer/workspace categories at the warmup baseline,
#: so post-warmup buffer regrowth moved out of unattributed is subtracted from
#: the profiled forward-pass activation allowance.
_baseline_runtime_claimed: dict[Category, int] | None = None


#: Nesting depth of :func:`recording_paused`; writers are no-ops while positive.
_paused: int = 0
#: Whether the temporary executor that sizes the KV cache is being built.
_sizing: bool = False


def _on() -> bool:
    return full_mode() and _paused == 0


@contextlib.contextmanager
def recording_paused() -> Iterator[None]:
    """Make every writer a no-op, for an executor that does not own the record."""
    global _paused
    _paused += 1
    try:
        yield
    finally:
        _paused -= 1


def set_sizing_pass(active: bool) -> None:
    """Mark whether the temporary KV-sizing executor is being built."""
    global _sizing
    _sizing = active


# Linux kernel ``PROC_PID_INIT_INO`` (include/linux/proc_ns.h): the inode
# number of the initial (host) PID namespace at ``/proc/self/ns/pid``.
_LINUX_HOST_PID_NS_INO = 0xEFFFFFFC


@functools.cache
def _host_pid_namespace_verified() -> bool:
    """Whether ``os.getpid()`` is verified to match the host PID namespace.

    In a container without ``--pid=host``, ``os.getpid()`` is container-local
    and could collide with another GPU process's host PID in NVML's compute
    process list. Returning ``False`` makes both ``oom`` and ``full`` startup
    sampling fall back to device-wide deltas instead of misattributing another
    process's memory as ``this process``.
    """
    try:
        return os.stat("/proc/self/ns/pid").st_ino == _LINUX_HOST_PID_NS_INO
    except OSError:
        return False


def _process_used() -> int | None:
    if not _host_pid_namespace_verified():
        return None
    try:
        return nvml_process_usage(torch.cuda.current_device())[0]
    except Exception as exc:  # Diagnostic reads must preserve the startup error.
        logger.debug(f"memory monitor: process usage unavailable ({exc})")
        return None


def _known_outside_torch() -> int:
    return sum(
        e.size_bytes
        for e in collect_all(device_index=torch.cuda.current_device())
        if e.placement is Placement.NON_TORCH and e.counts_toward_total and e.size_bytes
    )


def _reading() -> Reading | None:
    """This process's memory now, or ``None`` if it cannot be read.

    Runs on failure paths (a failed step, the end of a region whose code
    raised), so a failure here -- after a sticky CUDA error, say -- must
    not replace the error being handled.
    """
    try:
        process = _process_used()
        if process is None:
            return None
        return Reading(process, torch.cuda.memory_reserved(), _known_outside_torch())
    except Exception as exc:  # diagnostic boundary: never replace the caller's error
        logger.debug(f"memory monitor: no process reading ({type(exc).__name__}: {exc})")
        return None


def _process_reading() -> Reading | None:
    """Lightweight per-process NVML reading (without PyTorch/provider walks)."""
    process = _process_used()
    return None if process is None else Reading(process)


def begin_stage(stage: str | None = None) -> Reading | None:
    """Read this process's memory as a step starts; pass it to :func:`record_stage`.

    While this executor records its startup (full mode, recording not paused),
    returns a full :class:`Reading` (or ``None`` when the host PID namespace
    cannot be verified or NVML is unavailable) and keeps the first reading so
    unexplained memory before the first step is separated out. Outside full
    recording, returns ``None`` in ``off`` mode (without calling NVML) or when
    this process cannot be verified to share the host PID namespace (so both
    ``oom`` and ``full`` startup sampling fall back to device-wide deltas rather
    than risking a container-local PID collision in NVML); otherwise returns a
    lightweight per-process NVML :class:`Reading` without modifying module-level
    startup state.
    """
    global _first, _active_stage
    if not _on():
        return None if mode() == OFF else _process_reading()
    reading = _reading()
    if _first is None:
        _first = reading
    _active_stage = stage
    return reading


@contextlib.contextmanager
def region(name: str, *, per_executor: bool = False) -> Iterator[None]:
    """Attribute unexplained memory that appears inside this block to ``name``.

    For code that allocates outside PyTorch and keeps no account of its own,
    such as a library creating its communicators. A no-op when the monitor
    is off. ``per_executor`` marks a resource each executor creates and
    frees with itself; it is not recorded for the temporary KV-sizing
    executor, whose copy is gone before startup ends.
    """
    if not _on() or (per_executor and _sizing):
        yield
        return
    before = _reading()
    _open_regions.append(0)
    try:
        yield
    finally:
        nested = _open_regions.pop()
        after = _reading() if before is not None else None
        if after is not None and before is not None:
            before_residual = before.residual
            after_residual = after.residual
            if before_residual is not None and after_residual is not None:
                taken = after_residual - before_residual
                _regions.append(
                    RegionSample(name, _active_stage, taken - nested, before_first=_first is None)
                )
                if _open_regions:
                    _open_regions[-1] += taken


def set_stage_advice(names: dict[str, str], advice: dict[str, str]) -> None:
    """Adopt the executor's step names and tuning advice, keyed by step value."""
    _names.update(names)
    _advice.update(advice)


def record_stage(
    stage: str,
    free_before: int,
    free_after: int | None,
    process_before: Reading | None = None,
    *,
    name: str | None = None,
) -> StageSample:
    """Finish one executor step and return its sample.

    ``free_after=None`` marks the step that failed. While this executor records
    its startup (full mode, recording not paused), the sample is also kept for
    the startup report.
    """
    global _active_stage, _failed
    process_taken = residual_taken = None
    if process_before is not None:
        after = _reading() if process_before.torch is not None else _process_reading()
        if after is not None:
            process_taken = after.process - process_before.process
            if process_before.residual is not None and after.residual is not None:
                residual_taken = after.residual - process_before.residual
    display_name = name if name is not None else _names.get(stage, stage)
    sample = StageSample(
        stage, display_name, free_before, free_after, process_taken, residual_taken
    )
    if _on():
        if free_after is None:
            _failed = sample
        else:
            _stages.append(sample)
        _active_stage = None
    return sample


def record_baseline(
    sizes: dict[Group, int | None],
    sites: dict[str, int] | None = None,
    runtime_claimed: dict[Category, int] | None = None,
) -> None:
    """Keep the group totals, per-site untagged sizes, and runtime-claimed sizes at startup end."""
    global _baseline, _baseline_sites, _baseline_runtime_claimed
    _baseline = dict(sizes)
    _baseline_sites = dict(sites) if sites else {}
    _baseline_runtime_claimed = dict(runtime_claimed) if runtime_claimed is not None else {}


def baseline() -> dict[Group, int | None] | None:
    """Group totals when startup completed, or ``None`` before that."""
    return _baseline


def baseline_sites() -> dict[str, int] | None:
    """Per-site untagged bytes at the warmup baseline, or ``None`` before that."""
    return _baseline_sites


def baseline_runtime_claimed() -> dict[Category, int] | None:
    """Runtime-claimed buffer/workspace bytes at the warmup baseline, or ``None`` before that."""
    return _baseline_runtime_claimed


def record_memory_plan(
    non_kv_peak: int, activation: int | None, budget: KvSizingBudget | None = None
) -> None:
    global _plan
    if _on():
        _plan = MemoryPlan(
            non_kv_peak=int(non_kv_peak), activation=activation or None, budget=budget
        )


def stages() -> tuple[StageSample, ...]:
    return tuple(_stages)


def failed_stage() -> StageSample | None:
    return _failed


def memory_plan() -> MemoryPlan | None:
    return _plan


def step_name(stage: str) -> str:
    """The executor's own name for a creation step, or ``stage`` itself."""
    return _names.get(stage, stage)


def advice_for_stage(stage: str) -> str | None:
    return _advice.get(stage)


def clear() -> None:
    """Forget everything recorded, the baseline included; called as each executor's startup begins."""
    global _sizing, _failed, _plan, _first, _active_stage, _baseline, _baseline_sites
    global _baseline_runtime_claimed
    _stages.clear()
    _regions.clear()
    _open_regions.clear()
    _failed = None
    _plan = None
    _first = None
    _active_stage = None
    _names.clear()
    _advice.clear()
    _baseline = None
    _baseline_sites = None
    _baseline_runtime_claimed = None
    _sizing = False


@dataclass(frozen=True)
class StartupReport:
    """Startup metadata retained by a single GPU memory capture."""

    plan: MemoryPlan | None
    steps: tuple[StageSample, ...] | None
    failed: StageSample | None

    @classmethod
    def capture(cls, include_steps: bool, include_failed: bool = True) -> StartupReport:
        return cls(
            memory_plan(),
            stages() if include_steps else None,
            failed_stage() if include_failed else None,
        )


DEVICE_WIDE_NOTE = "    (device-wide lines include other processes' allocations and frees)"


def render_stage_lines(steps: tuple[StageSample, ...], failed: StageSample | None) -> list[str]:
    """Memory taken by each startup step, and the step that failed, if any."""
    if not steps and failed is None:
        return []
    out = ["  Memory taken by each startup step:"]
    out.extend(sample.format_completed() for sample in steps)
    if any(sample.process_taken is None for sample in steps):
        out.append(DEVICE_WIDE_NOTE)
    if failed is not None:
        taken = (
            f"; this process took {signed_gib(failed.process_taken)} GiB by exception handling"
            if failed.process_taken is not None
            else ""
        )
        out.append(
            f"      FAILED      {failed.name} "
            f"(free device memory before it: {failed.free_before / GIB:.2f} GiB{taken})"
        )
    return out


#: Differences below this are sampling noise between two device-wide reads,
#: not a workload outgrowing its plan.
_PLAN_TOLERANCE = 256 << 20


def render_plan_lines(
    plan: MemoryPlan | None, device_used: int, kv_capacity: int | None, reusable: int | None = None
) -> list[str]:
    """Compare device usage now against the plan KV cache sizing made.

    ``reusable`` is memory the PyTorch allocator holds but is not using.
    Sizing measured after emptying that cache, and the workload can reuse it,
    so it is not counted against the plan.
    """
    if plan is None:
        return []
    out = []
    planned = plan.non_kv_peak + (kv_capacity or 0)
    in_use = device_used - (reusable or 0)
    over = in_use - planned
    kv = f" + KV cache {kv_capacity / GIB:.2f} GiB" if kv_capacity else ""
    cache = f", excluding {reusable / GIB:.2f} GiB of free PyTorch cache" if reusable else ""
    out.append(
        f"  Startup plan: peak outside the KV cache {plan.non_kv_peak / GIB:.2f} GiB{kv} "
        f"= {planned / GIB:.2f} GiB; device now {in_use / GIB:.2f} GiB{cache} ({signed_gib(over)})."
    )
    if plan.activation is not None:
        out.append(
            f"    of which the profiled forward pass allocated {plan.activation / GIB:.2f} GiB "
            "in PyTorch."
        )
    if over > _PLAN_TOLERANCE:
        out.append(
            f"  Usage exceeds the startup plan by {over / GIB:.2f} GiB: the workload needs more "
            "than profiling measured, or another process grew."
        )
    if plan.budget is not None:
        out.extend(plan.budget.render())
    return out


def residual_breakdown(current_residual: int) -> list[tuple[str, int]]:
    """Split today's unexplained memory by when, and where, it appeared.

    The parts sum to ``current_residual`` exactly: whatever the recorded
    steps and regions do not cover is reported as having appeared after
    startup (or, if negative, as released since). Each part is measured when
    it happened, so a part freed later shows up as a negative remainder
    rather than silently overstating what is held now.
    """
    if _first is None or _first.residual is None:
        return []
    # A region that ran before the first step is inside that first reading;
    # it is listed under its own name and taken out of the first part.
    early = sum(r.residual_taken for r in _regions if r.before_first)
    parts = [("before the first startup step", _first.residual - early)]
    for region_sample in _regions:
        parts.append((region_sample.name, region_sample.residual_taken))
    for sample in _stages:
        if sample.residual_taken is None:
            continue
        # Every region inside the step comes out of it.
        inside = [r.residual_taken for r in _regions if r.stage == sample.stage]
        parts.append(
            (
                f"{sample.name} (other)" if inside else sample.name,
                sample.residual_taken - sum(inside),
            )
        )
    # The remainder is what the parts leave over, so the parts always sum to
    # the residual.
    remainder = current_residual - sum(size for _, size in parts)
    parts.append(("since startup" if remainder >= 0 else "released since startup", remainder))
    # A region entered more than once -- one workspace per mapping, say --
    # is one part; listing it twice would let a caller keying by name drop
    # all but one.
    merged: dict[str, int] = {}
    for name, size in parts:
        merged[name] = merged.get(name, 0) + size
    return list(merged.items())
