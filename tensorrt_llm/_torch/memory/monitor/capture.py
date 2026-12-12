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
"""Taking a snapshot of this process's GPU memory and rendering it.

One allocator snapshot serves the PyTorch reading, the split by pool and the
tags, so the figures in one report describe one moment. Reading memory never
changes it: no ``empty_cache()``, no synchronisation, no peak-stat reset.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field

import torch

from tensorrt_llm.logger import logger

from . import settings, startup
from .capability import NVML_UNAVAILABLE, Capability, nvml_process_usage, probe_capability
from .checks import CheckResult, check_kv_pool_conservation, check_tag_coverage
from .frame import DeviceReading, Frame, TorchReading, build_frame
from .names import ATTENTION_WORKSPACE, CUDA_GRAPHS, MEMORY_BUFFERS, UNTAGGED, WEIGHTS
from .pools import pool_usage, released_tags_pinned
from .providers import collect_all
from .report import render
from .schema import Basis, Category, Entry, Group, Placement, Source
from .summary import GroupTotals, group_totals
from .tagging import TagSnapshot, get_frozen_map, live_attribution

__all__ = [
    "MonitorCapture",
    "capture",
    "read_device",
    "read_torch",
    "render_capture",
    "structured_report",
]


@dataclass(frozen=True)
class MonitorCapture:
    """One resolved snapshot plus the context needed to read it."""

    frame: Frame
    capability: Capability
    tag: str
    pid: int
    rank: int | None
    device_index: int
    timestamp_ns: int
    totals: GroupTotals
    startup_tagging_supported: bool
    startup_report: startup.StartupReport = field(
        default_factory=lambda: startup.StartupReport(None, None, None)
    )
    checks: tuple[CheckResult, ...] = ()
    #: One line saying what happened, shown above the summary (e.g. the
    #: failed allocation on OOM).
    headline: str = ""
    #: Group totals at the post-warmup baseline, when one was recorded.
    baseline: dict[Group, int | None] | None = None
    #: Per-site untagged PyTorch bytes at the post-warmup baseline.
    baseline_sites: dict[str, int] | None = None
    #: Runtime-claimed buffer/workspace category bytes at the post-warmup baseline.
    baseline_runtime_claimed: dict[Category, int] | None = None
    #: Advice that overrides the summary's own, when the cause is known.
    suggestion: str = ""
    #: The executor's tuning suggestions at capture time.
    advice: dict[Group, str] = field(default_factory=dict)
    #: Untagged PyTorch memory by allocating code for blocks carrying recorded
    #: stacks (live startup allocations in full mode, or serving allocations
    #: when ``TLLM_MEM_MONITOR_STACKS=1`` is on).
    unattributed_sites: dict[str, int] | None = None


def read_device(device_index: int) -> DeviceReading:
    """Device totals and this process's usage according to NVML."""
    free, total = torch.cuda.mem_get_info(device_index)
    used, reason = nvml_process_usage(device_index)
    return DeviceReading(
        total=total, free=free, process_used=used, process_missing_reason=reason or ""
    )


def read_torch(device_index: int, segments: list[dict] | None = None) -> TorchReading:
    """Read the caching allocator, refusing a reserved figure it cannot mean.

    Whether ``reserved`` is populated depends on the backend *and* the torch
    version -- on 2.14 ``cudaMallocAsync`` reports it, older versions leave
    it at zero -- so it is judged from the data rather than from the backend
    name. Reserved below live is impossible for a populated reading, and is
    taken to mean "not reported".

    With ``segments`` (this device's allocator snapshot), ``reserved`` and
    ``live`` are taken from it as well: the same snapshot splits memory by
    pool and by tag, and figures read at a different moment would drift from
    those splits, so the groups would no longer add up.
    """
    stats = torch.cuda.memory_stats(device_index)
    live = stats.get("allocated_bytes.all.current")
    if live is None:
        live = torch.cuda.memory_allocated(device_index)
    reserved = torch.cuda.memory_reserved(device_index)
    if reserved < live:
        return TorchReading(reserved=None, live=live)
    if segments is None:
        return TorchReading(reserved=reserved, live=live)
    pools = tuple(pool_usage(segments))
    # A pool sleep mode has released is not resident; it is kept in
    # ``pools`` so the report can say what is asleep.
    resident = [p for p in pools if not p.released]
    return TorchReading(
        reserved=sum(p.reserved for p in resident),
        live=sum(p.allocated for p in resident),
        pools=pools,
    )


def device_segments(segments: list[dict], device: int) -> tuple[list[dict], bool]:
    """Select one device and flag segments whose ownership could not be established."""
    missing_device = any("device" not in segment for segment in segments)
    assume_current = missing_device and torch.cuda.device_count() == 1 and device == 0
    fallback = device if assume_current else None
    return [
        s for s in segments if s.get("device", fallback) == device
    ], missing_device and not assume_current


def _segments(device_index: int) -> list[dict] | None:
    """This device's allocator segments, or ``None`` if they cannot be read."""
    try:
        segments = torch.cuda.memory._snapshot()["segments"]
    except (RuntimeError, KeyError):
        return None
    return device_segments(segments, device_index)[0]


#: Labels attached during startup or claimed at report time, by the category
#: they report under. ``WEIGHTS`` comes from claiming the model;
#: ``MEMORY_BUFFERS`` and ``ATTENTION_WORKSPACE`` come from report-time runtime
#: claims; ``CUDA_GRAPHS`` comes from graph-pool classification; the rest are
#: the executor's creation steps (``ExecutorMemoryType`` values), each of which
#: tags what it allocates. A step whose allocations are temporary maps to the
#: same category as its permanent counterpart, so anything it leaks lands there.
#: A label with no mapping is still reported, under its own name, rather
#: than dropped -- an unmapped label is a gap in this table, not absent
#: memory.
_TAG_CATEGORIES: dict[str, Category] = {
    WEIGHTS: Category.WEIGHTS,
    CUDA_GRAPHS: Category.CUDA_GRAPHS,
    MEMORY_BUFFERS: Category.MEMORY_BUFFERS,
    ATTENTION_WORKSPACE: Category.ATTENTION_WORKSPACE,
    "model": Category.MODEL_RUNTIME,
    "model_extra": Category.MODEL_RUNTIME,
    "sampler": Category.SAMPLER,
    "drafter": Category.SPECULATIVE,
    "draft_model": Category.SPECULATIVE,
    "spec_resource_manager": Category.SPECULATIVE,
    "guided_decoder": Category.GUIDED_DECODER,
    "kv_cache": Category.KV_CACHE_AUX,
    "_no_capture_init_kv_cache": Category.KV_CACHE_AUX,
    "executor_extra": Category.EXECUTOR_RUNTIME,
    "_no_capture_init_extra_resources": Category.EXECUTOR_RUNTIME,
}

_TAG_OWNERS: dict[str, str] = {
    CUDA_GRAPHS: "in use by graphs",
    MEMORY_BUFFERS: "reusable memory buffers",
    ATTENTION_WORKSPACE: "attention workspace",
}


def _tag_entries(by_tag: dict[str, int]) -> list[Entry]:
    """Monitor entries for startup tags, claimed modules, and runtime claims.

    Returns nothing when nothing was attributed, so the torch-side rows stay
    absent rather than appearing as zeros.

    ``untagged`` is deliberately not emitted here: the frame already derives
    an ``unattributed_live`` row from ``torch_live`` minus the tagged total,
    and emitting both would double count.
    """
    entries: list[Entry] = []
    for label, size in sorted(by_tag.items()):
        if label == UNTAGGED or not size:
            continue
        entries.append(
            Entry(
                category=_TAG_CATEGORIES.get(label, Category.TAGGED_OTHER),
                size_bytes=size,
                source=Source.TAG,
                basis=Basis.LOGICAL,
                owner=_TAG_OWNERS.get(label) or startup.step_name(label),
                placement=(
                    Placement.TORCH_GRAPH_POOL if label == CUDA_GRAPHS else Placement.TORCH_DEFAULT
                ),
            )
        )
    return entries


def _check_failed(name: str, exc: Exception) -> CheckResult:
    return CheckResult(
        name=name,
        passed=True,
        detail=f"could not run ({type(exc).__name__}: {exc})",
        informational=True,
    )


def _run_checks(
    by_tag: dict[str, int],
    torch_live: int,
    pool_rows: dict[str, list[dict]] | None = None,
) -> tuple[CheckResult, ...]:
    """Conservation checks over this reading; a check that cannot run is listed, not raised.

    Each compares figures that come from independent sources, so a failure
    means the sources disagree -- which is worth more than any single number
    in the report. Check C runs on ``pool_rows``, the pool statistics each
    KV cache provider read for this same report, so the check and the KV
    row describe one reading even when two reports run at once.
    """
    results: list[CheckResult] = []
    try:
        results.extend(check_tag_coverage(by_tag, torch_live))
    except (KeyError, TypeError, ValueError) as exc:
        results.append(_check_failed("B:tag_coverage", exc))

    for name, rows in (pool_rows or {}).items():
        try:
            results.extend(check_kv_pool_conservation(rows, name=name))
        except (KeyError, TypeError, ValueError) as exc:
            results.append(_check_failed(f"C:{name}", exc))
    return tuple(results)


def capture(
    *,
    tag: str = "",
    rank: int | None = None,
    device_index: int | None = None,
    headline: str = "",
    record_baseline: bool = False,
    suggestion: str = "",
    advise: bool = True,
    startup_steps: bool = False,
    force: bool = False,
    segments: list[dict] | None = None,
    tag_map: TagSnapshot | None = None,
) -> MonitorCapture | None:
    """Collect a snapshot, or ``None`` when the monitor is disabled.

    ``force`` collects even then, for a report somebody asked for. Without
    the monitor on during startup it has no startup steps or tags, but every
    component, pool and the per-process total are still read.

    Every available provider on ``device_index`` is read (component groups
    registered on other devices are skipped) and the startup tags and claimed
    modules are resolved. ``rank`` defaults to :func:`current_rank` and labels the report, so
    interleaved logs from several ranks can be told apart. Supply ``segments``
    already filtered to ``device_index`` to reuse a fault-time allocator
    snapshot without reading the allocator again.
    """
    if rank is None:
        rank = settings.current_rank()
    if not force and not settings.full_mode(rank):
        return None
    if not torch.cuda.is_available():
        return None

    if device_index is None:
        device_index = torch.cuda.current_device()

    # One allocator snapshot serves the torch reading, the pool split and the
    # tags: a snapshot costs milliseconds, and two would disagree. The sleep
    # release state is pinned for the same reason: sleep or wakeup on another
    # thread must not change it between the readings below.
    timestamp_ns = time.time_ns()
    if segments is None:
        segments = _segments(device_index)
    with released_tags_pinned():
        torch_reading = read_torch(device_index, segments)
        # One tag reading feeds the entries, check B and the stack breakdown;
        # reading twice would let the allocator move between them.
        resolved_tag_map = tag_map if tag_map is not None else get_frozen_map()
        by_tag, sites = live_attribution(resolved_tag_map, segments, device_index=device_index)
        pool_rows: dict[str, list[dict]] = {}
        entries = collect_all(pool_rows=pool_rows, device_index=device_index) + _tag_entries(by_tag)
    if (
        tag in ("startup_complete", "startup_failed")
        and resolved_tag_map.supported
        and not any(size for label, size in by_tag.items() if label != UNTAGGED)
    ):
        logger.warning("memory monitor: startup attributed no bytes")
    checks = _run_checks(by_tag, torch_reading.live, pool_rows)

    frame = build_frame(read_device(device_index), torch_reading, entries)
    totals = group_totals(frame)
    baseline = None if record_baseline else startup.baseline()
    baseline_sites = None if record_baseline else startup.baseline_sites()
    baseline_runtime_claimed = None if record_baseline else startup.baseline_runtime_claimed()
    if record_baseline:
        runtime_claimed = {
            Category.MEMORY_BUFFERS: by_tag.get(MEMORY_BUFFERS, 0),
            Category.ATTENTION_WORKSPACE: by_tag.get(ATTENTION_WORKSPACE, 0),
        }
        startup.record_baseline(totals.sizes, sites, runtime_claimed)

    return MonitorCapture(
        frame=frame,
        capability=probe_capability(
            nvml_available=frame.device.process_missing_reason != NVML_UNAVAILABLE
        ),
        tag=tag,
        pid=os.getpid(),
        rank=rank,
        device_index=device_index,
        timestamp_ns=timestamp_ns,
        totals=totals,
        startup_tagging_supported=resolved_tag_map.supported,
        startup_report=startup.StartupReport.capture(startup_steps, tag == "startup_failed"),
        checks=checks,
        headline=headline,
        baseline=baseline,
        baseline_sites=baseline_sites,
        baseline_runtime_claimed=baseline_runtime_claimed,
        suggestion=suggestion,
        advice=_advice() if advise else {},
        unattributed_sites=sites or None,
    )


def structured_report(snapshot: MonitorCapture) -> dict:
    """One rank's JSON-compatible report. All memory quantities are bytes."""
    frame = snapshot.frame
    totals = snapshot.totals
    device = frame.device
    context = snapshot.startup_report
    return {
        "timestamp_ns": snapshot.timestamp_ns,
        "tag": snapshot.tag,
        "status": "ok",
        "rank": snapshot.rank,
        "pid": snapshot.pid,
        "device": snapshot.device_index,
        "device_total_bytes": device.total,
        "device_free_bytes": device.free,
        "process_used_bytes": device.process_used,
        "process_missing_reason": device.process_missing_reason
        if device.process_used is None
        else None,
        "residual_is_negative": frame.residual_is_negative,
        "residual_is_upper_bound": frame.residual_is_upper_bound,
        "accounted_bytes": totals.process_total,
        "accounted_bytes_is_upper_bound": totals.process_total_is_upper_bound,
        "groups": {group.name.lower(): size for group, size in totals.sizes.items()},
        "baseline_bytes": (
            {group.name.lower(): size for group, size in snapshot.baseline.items()}
            if snapshot.baseline is not None
            else None
        ),
        "torch": {
            "reserved_bytes": frame.torch.reserved,
            "live_bytes": frame.torch.live,
            "pools": [{**asdict(pool), "pool_id": list(pool.pool_id)} for pool in frame.torch.pools]
            if frame.torch.pools is not None
            else None,
        },
        "entries": [asdict(entry) for entry in frame.entries],
        "group_members_bytes": {
            group.name.lower(): dict(members) for group, members in totals.members.items()
        },
        "unmeasured": list(totals.unmeasured),
        "startup_tagging_supported": snapshot.startup_tagging_supported,
        "checks": [asdict(check) for check in snapshot.checks],
        "capability": asdict(snapshot.capability),
        "startup_plan": asdict(context.plan)
        if context.plan is not None and not totals.released
        else None,
        "startup_steps": [asdict(stage) for stage in context.steps]
        if context.steps is not None
        else None,
        "failed_stage": asdict(context.failed) if context.failed is not None else None,
        "unattributed_sites": dict(snapshot.unattributed_sites)
        if snapshot.unattributed_sites is not None
        else None,
        "headline": snapshot.headline,
        "suggestion": snapshot.suggestion,
    }


def render_capture(snapshot: MonitorCapture) -> str:
    """Render a capture produced by :func:`capture`."""
    return render(
        snapshot.frame,
        snapshot.capability,
        tag=snapshot.tag,
        pid=snapshot.pid,
        rank=snapshot.rank,
        device_index=snapshot.device_index,
        checks=list(snapshot.checks),
        headline=snapshot.headline,
        baseline=snapshot.baseline,
        baseline_sites=snapshot.baseline_sites,
        baseline_runtime_claimed=snapshot.baseline_runtime_claimed,
        advice=snapshot.advice,
        suggestion=snapshot.suggestion,
        startup_report=snapshot.startup_report,
        totals=snapshot.totals,
        unattributed_sites=snapshot.unattributed_sites,
    )


#: Summary group -> the executor creation step whose tuning advice applies.
#: The advice text itself is the executor's (``_ExecutorMemoryMonitor``),
#: handed over at startup, so the two never drift apart.
_ADVICE_STEP: dict[Group, str] = {
    Group.KV_CACHE: "kv_cache",
    Group.WEIGHTS: "model",
    Group.WORKSPACE: "executor_extra",
    Group.TORCH_UNATTRIBUTED: "executor_extra",
}


def _advice() -> dict[Group, str]:
    result = {}
    for group, step in _ADVICE_STEP.items():
        text = startup.advice_for_stage(step)
        if text:
            result[group] = text
    return result
