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
"""When the monitor reports.

The memory lives in the executor's process, not the one that created the
``LLM``. A report taken from the parent describes the parent -- its CUDA
context and nothing else -- so every trigger here has to fire inside the
worker.

The monitor follows one executor per process (see
:func:`providers.begin_executor`); the triggers below describe that
executor's device, and an executor that is not monitored arms nothing.

In full mode startup ends with one breakdown -- tagged ``startup_failed`` if
startup raised, unless :func:`startup_snapshot_window` already publishes a
matching fault-time startup OOM report. After that, an out-of-memory error
reports, which is the moment the breakdown answers a question somebody is
actually asking.

A captured report is published only for an out-of-memory error nobody handled. Some
callers allocate optimistically and fall back when that fails -- KV cache
sizing, warmup and graph capture, optional workspaces in attention and MoE
kernels -- so the report is published when the error is seen to escape: the
executor's error handling and the sleep/wakeup path pass the error to
:func:`notify_error`. In default and full modes the allocator observer captures the
failure before exception unwinding.

Full mode also watches the rest of the process: TensorRT-LLM's logger passes
every ERROR message through :func:`notify_error` -- background threads such as
the KV transfer workers catch their failures and log them -- a thread that
dies of an out-of-memory error reaches it through ``threading.excepthook``,
and torch's OOM observer records the failed PyTorch allocation. Torch calls
the observer before any caller can catch the error, so it only records; the
recorded allocation goes into the report's headline only when the error is
that failure -- PyTorch's message names the same size on the same device.

Errors are classified with TensorRT-LLM's one out-of-memory test
(:func:`tensorrt_llm._startup_errors.out_of_memory_kind`), by exception type
where the exception is at hand and by message otherwise. Host-memory failures
are not GPU memory and are ignored; a failure that does not say which memory
ran out -- CUDA's generic "out of memory", NCCL's "unhandled cuda error" -- is
taken for a GPU one only when the device is nearly full.

Serving OOM reporting is suspended while the monitored executor is being
created (:func:`suspend_reporting`), since creation runs allocations into the
wall on purpose; :func:`startup_snapshot_window` separately retains fault-time
snapshots on the construction thread and publishes only when the escaping error
matches. The executor releases serving reporting when it shuts down
(:func:`release_oom_reporter`).

In full mode with ``periodic_report_interval_s`` (``TLLM_MEM_MONITOR_INTERVAL``)
set to a number of seconds, a background thread also reports at that interval, so
memory that grows slowly while serving shows up before it runs out. It only
wakes on its timer; nothing is added to the executor loop.

With ``report_dir`` (``TLLM_MEM_MONITOR_DIR``) set, every report except on-demand ones is
also written to its own file there, named by rank, process, UTC time and tag.
The directory is created readable by its owner only (``0o700``) and each
file likewise (``0o600``); only the newest :data:`MAX_PERIODIC_FILES`
periodic files a process wrote are kept.

Reports are built on the executor's device, recorded when reporting is
armed: the thread that logs an error may never have selected a device, and
reading device 0 from it would describe the wrong GPU and could create a
CUDA context there.

The handlers allocate no device memory and never raise. Out-of-memory
reports are logged at ERROR, so that the default log level shows them, and
limited by time rather than by count: a retry loop that fails repeatedly
collapses to one report per interval, while an unrelated failure hours later
is still reported. A report that could not be built does not use up the
interval.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import re
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from typing import Iterator, Literal, overload

import torch

from tensorrt_llm._startup_errors import OomKind, out_of_memory_kind
from tensorrt_llm.logger import logger

from . import providers
from . import startup as startup_state
from .capability import tagging_supported
from .capture import capture, device_segments, render_capture, structured_report
from .schema import GIB
from .settings import (
    DEFAULT_OOM_INTERVAL_S,
    DIR_VAR,
    FULL,
    MIN_PERIODIC_INTERVAL_S,
    OOM_INTERVAL_VAR,
    PERIODIC_INTERVAL_VAR,
    STACKS_ENV_VAR,
    check_rank_filter,
    current_rank,
    full_mode,
    mode,
    oom_reports_enabled,
    oom_snapshot_enabled,
    seconds_setting,
    selected_ranks,
    setting,
    stacks_requested,
    warn_once,
)
from .stacks import site_of
from .tagging import freeze_tag_map, tagging_window_active

__all__ = [
    "DIR_VAR",
    "MAX_PERIODIC_FILES",
    "OOM_INTERVAL_VAR",
    "PERIODIC_INTERVAL_VAR",
    "has_matching_startup_oom",
    "install_oom_reporter",
    "is_device_oom",
    "notify_error",
    "notify_recovered_oom",
    "release_oom_reporter",
    "report_now",
    "report_log_message",
    "report_startup_oom",
    "startup_snapshot_window",
    "unavailable_report",
    "suspend_reporting",
    "uninstall_oom_reporter",
]

#: Periodic report files a process keeps in ``TLLM_MEM_MONITOR_DIR``; the
#: oldest it wrote are deleted as new ones are written.
MAX_PERIODIC_FILES = 100

#: A failed PyTorch allocation older than this is not linked to an error.
_FAILED_ALLOCATION_WINDOW_S = 30.0

#: Whether the callback is attached to torch. Never cleared: torch keeps
#: every observer it is handed and offers no way to remove one, so a second
#: attach would double every report.
_attached = False


@dataclass(frozen=True)
class _Armed:
    """The executor that armed reporting and has not released it."""

    owner: object | None
    rank: int | None
    device: int | None
    #: Whether the process-wide hooks are installed for it (full mode).
    hooks: bool
    snapshot_on_oom: bool = False


#: The armed executor, or ``None`` when reporting is not armed.
_armed: _Armed | None = None
#: Serialises arming, releasing and disarming.
_arm_lock = threading.RLock()
#: Device reports are built on: the armed executor's.
_device: int | None = None
#: Nesting depth of :func:`suspend_reporting`.
_suspended = 0
_last_report_at: float | None = None
_last_notice_at: float | None = None
#: Whether a thread is building an OOM report right now.
_report_in_flight = False
_rate_lock = threading.Lock()
#: Set on a thread while it builds a report, so the report's own logging
#: cannot trigger another.
_reporting = threading.local()
#: The thread building a report for a logged error, while it runs.
_background_report: threading.Thread | None = None
#: How long disarming waits for a report still being built for a logged error.
_BACKGROUND_REPORT_JOIN_S = 30.0

#: A device this full makes an allocation failure that does not say which
#: memory ran out (:attr:`OomKind.UNSURE`) a GPU one.
_NEARLY_FULL_FRACTION = 0.02
_NEARLY_FULL_BYTES = GIB


def _format_size(nbytes: int) -> str:
    """``nbytes`` in the largest fitting binary unit, as PyTorch's OOM message writes it."""
    for unit, size in (("GiB", GIB), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if abs(nbytes) >= size:
            return f"{nbytes / size:.2f} {unit}"
    return f"{nbytes} bytes"


def _allocator_snapshot_summary(device: int, segments: list[dict]) -> str:
    """Keep the failed device's largest live allocation sites before unwinding."""
    by_site: collections.Counter[str] = collections.Counter()
    largest_by_site: dict[str, int] = {}
    live = largest = count = reserved = 0
    incomplete = False
    for segment in segments:
        total = segment.get("total_size")
        if isinstance(total, int):
            reserved += total
        else:
            incomplete = True
        if "blocks" not in segment:
            incomplete = True
        for block in segment.get("blocks") or ():
            state = block.get("state")
            if state is None:
                incomplete = True
            if state != "active_allocated":
                continue
            size = block.get("size")
            if not isinstance(size, int):
                incomplete = True
                continue
            count += 1
            live += size
            largest = max(largest, size)
            site = site_of(block.get("frames") or []) or "no recorded stack"
            by_site[site] += size
            largest_by_site[site] = max(largest_by_site.get(site, 0), size)
    lines = [
        f"PyTorch allocator snapshot at OOM (device {device}): {_format_size(live)} live "
        f"(blocks: {count}), {_format_size(reserved)} reserved, largest block {_format_size(largest)}."
    ]
    if incomplete:
        lines.append("Incomplete allocator fields; totals cover only known blocks and segments.")
    for site, size in by_site.most_common(8):
        lines.append(
            f"    {_format_size(size)}  {site} (largest block {_format_size(largest_by_site[site])})"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class _FailedAllocation:
    """What torch's observer saw when a PyTorch allocation failed."""

    device: int
    requested_bytes: int
    #: What PyTorch may hold on the device: the device total, or the
    #: per-process limit once ``set_per_process_memory_fraction`` set one.
    pytorch_limit: int
    device_free: int
    live_bytes: int | None
    reserved_bytes: int | None
    at: float
    snapshot_summary: str = ""
    ambiguous: bool = False
    has_capture: bool = False
    site: str = ""
    snapshot_age_s: float | None = None
    snapshot_at: float | None = None

    def describe(self) -> str:
        held = ""
        if self.live_bytes is not None and self.reserved_bytes is not None:
            held = (
                f"; PyTorch held {_format_size(self.live_bytes)} live, "
                f"{_format_size(self.reserved_bytes)} reserved"
            )
        return (
            f"PyTorch could not allocate {_format_size(self.requested_bytes)} on device "
            f"{self.device} (device free {_format_size(self.device_free)}; PyTorch may use "
            f"up to {_format_size(self.pytorch_limit)}{held})"
        )

    def is_reported_by(self, message: str) -> bool:
        """Whether ``message`` is PyTorch's error for this failed allocation.

        PyTorch's message names the size with two decimals in the largest
        fitting unit and the device by index, e.g. "Tried to allocate
        20.00 MiB. GPU 0"; the size matches within that rounding.
        """
        match = _TRIED_TO_ALLOCATE.search(message)
        if match is None or int(match.group("device")) != self.device:
            return False
        unit = _SIZE_UNITS[match.group("unit")]
        stated = float(match.group("size")) * unit
        return abs(stated - self.requested_bytes) <= 0.005 * unit + 1


#: PyTorch's "CUDA out of memory" message: the size it tried and the device.
_TRIED_TO_ALLOCATE = re.compile(
    r"Tried to allocate (?P<size>\d+(?:\.\d+)?) (?P<unit>bytes|KiB|MiB|GiB)\. "
    r"GPU (?P<device>\d+)"
)
_SIZE_UNITS: dict[str, int] = {"bytes": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": GIB}

_recent_failures: dict[tuple[int, int], _FailedAllocation] = {}
_MAX_RECENT_FAILURES = 8
_overflow_until = 0.0
#: Timestamps of recent serving-path fault-time captures (pruned to
#: :data:`_FAILED_ALLOCATION_WINDOW_S`, capped at :data:`_MAX_RECENT_FAILURES`).
_recent_captures: collections.deque[float] = collections.deque()


def _prune_failures(now: float) -> None:
    for key, failure in list(_recent_failures.items()):
        if now - failure.at > _FAILED_ALLOCATION_WINDOW_S:
            del _recent_failures[key]


def _oom_interval_s() -> float:
    return seconds_setting(OOM_INTERVAL_VAR, DEFAULT_OOM_INTERVAL_S)


def _periodic_interval_s() -> float:
    """Seconds between periodic reports; ``0`` for none."""
    interval = seconds_setting(PERIODIC_INTERVAL_VAR, 0.0)
    if 0 < interval < MIN_PERIODIC_INTERVAL_S:
        warn_once(
            PERIODIC_INTERVAL_VAR,
            setting(PERIODIC_INTERVAL_VAR) or "",
            f"is below the minimum of {MIN_PERIODIC_INTERVAL_S:g} s; using the minimum",
        )
        return MIN_PERIODIC_INTERVAL_S
    return interval


def _check_settings(world_size: int | None) -> None:
    """Read every setting once, so an invalid or inert one is reported when arming.

    A periodic interval and allocation stacks act only in full mode; asking
    for them in another mode, or for stacks where the allocator drops the
    tags they are stored in, is reported rather than silently ignored.
    """
    current = mode()
    selected_ranks()
    if world_size is not None:
        check_rank_filter(world_size)
    stacks = stacks_requested()
    _oom_interval_s()
    interval = _periodic_interval_s()
    if current != FULL:
        if interval > 0:
            warn_once(
                PERIODIC_INTERVAL_VAR,
                setting(PERIODIC_INTERVAL_VAR) or "",
                f"takes effect only in full mode, and the mode is {current}; "
                "no periodic report is taken",
            )
        if stacks:
            warn_once(
                STACKS_ENV_VAR,
                setting(STACKS_ENV_VAR) or "",
                f"takes effect only in full mode, and the mode is {current}; "
                "stacks are not recorded",
            )
    elif stacks and not tagging_supported():
        warn_once(
            STACKS_ENV_VAR,
            setting(STACKS_ENV_VAR) or "",
            "needs an allocator that keeps allocation metadata, and this one does "
            "not; stacks are not recorded",
        )


def unavailable_report(rank: int | None, reason: str) -> dict:
    """Return the unavailable rank and its diagnostic reason as an on-demand record."""
    return {"tag": "on_demand", "rank": rank, "status": "unavailable", "reason": reason}


def report_log_message(report: dict | str) -> str:
    """Format a structured report as one JSON line or preserve a text OOM report."""
    return json.dumps(report, separators=(",", ":")) if isinstance(report, dict) else report


@overload
def report_now(
    tag: Literal["on_demand", "periodic", "startup_complete"],
    rank: int | None = None,
    *,
    headline: str = "",
    record_baseline: bool = False,
    suggestion: str = "",
    advise: bool = True,
    startup_steps: bool = False,
    force: bool = False,
    device_index: int | None = None,
    save: bool = True,
    startup_oom: bool = False,
) -> dict | None: ...


@overload
def report_now(
    tag: str,
    rank: int | None = None,
    *,
    headline: str = "",
    record_baseline: bool = False,
    suggestion: str = "",
    advise: bool = True,
    startup_steps: bool = False,
    force: bool = False,
    device_index: int | None = None,
    save: bool = True,
    startup_oom: bool = False,
    incident: str = "",
) -> dict | str | None: ...


def report_now(
    tag: str,
    rank: int | None = None,
    *,
    headline: str = "",
    record_baseline: bool = False,
    suggestion: str = "",
    advise: bool = True,
    startup_steps: bool = False,
    force: bool = False,
    device_index: int | None = None,
    save: bool = True,
    startup_oom: bool = False,
    incident: str = "",
) -> dict | str | None:
    """Render the monitor for this process, or ``None`` if it is disabled.

    ``force`` renders it even when disabled; see :func:`capture`.

    Returns a JSON-compatible record for machine consumers and text for OOM diagnostics.
    The caller chooses the destination (log, exception message, or crash dump). With ``save`` it is also
    written to ``TLLM_MEM_MONITOR_DIR`` when that is set. ``record_baseline``
    makes this reading the one later reports compare against. Without
    ``advise`` the report gives no tuning advice, for a failure that tuning
    memory would not fix.
    ``device_index`` is the device to describe, by default the calling
    thread's current one; the report is built with it selected.
    For an OOM, ``incident`` is the text retained by the allocator observer.
    When ``incident`` is empty (for example, a native NCCL/cuBLAS OOM, a
    disabled snapshot, or an unmatched failure), falls back to a post-failure
    capture labelled as taken after the failure.
    """
    if tag == "out_of_memory" and incident:
        if not force and not oom_reports_enabled(rank):
            return None
        banner = "=== TensorRT-LLM GPU memory monitor: out_of_memory ==="
        body = incident.removeprefix(banner).lstrip("\n")
        lines = [banner]
        if headline:
            lines.append(f"  {headline}")
        lines.append(body)
        text = "\n".join(lines)
        if save:
            _save(text, tag, rank if rank is not None else current_rank())
        return text

    effective_headline = headline
    if tag == "out_of_memory":
        post_note = (
            "No matching fault-time memory snapshot available; "
            "the breakdown below was taken after the failure."
        )
        effective_headline = f"{headline}\n{post_note}" if headline else post_note

    selected = (
        torch.cuda.device(device_index) if device_index is not None else contextlib.nullcontext()
    )
    try:
        with selected:
            snapshot = capture(
                tag=tag,
                rank=rank,
                device_index=device_index,
                headline=effective_headline,
                record_baseline=record_baseline,
                suggestion=suggestion,
                advise=advise,
                startup_steps=startup_steps,
                force=force or (tag == "out_of_memory" and oom_reports_enabled(rank)),
            )
    except Exception as exc:  # a report must not add a failure
        logger.warning(f"memory monitor: capture for {tag!r} failed ({type(exc).__name__}: {exc})")
        if tag != "out_of_memory":
            return None
        snapshot = None

    if snapshot is None:
        if tag == "out_of_memory" and (force or oom_reports_enabled(rank)):
            # When capture() cannot produce a post-failure breakdown (for example,
            # no CUDA device is available), still emit the unavailable notice.
            banner = "=== TensorRT-LLM GPU memory monitor: out_of_memory ==="
            lines = [banner]
            if headline:
                lines.append(f"  {headline}")
            lines.append("  No matching fault-time memory snapshot available.")
            text = "\n".join(lines)
            if save:
                _save(text, tag, rank if rank is not None else current_rank())
            return text
        return None

    try:
        structured = tag in ("on_demand", "periodic", "startup_complete") or (
            tag == "startup_failed" and not startup_oom
        )
        report = structured_report(snapshot) if structured else render_capture(snapshot)
    except Exception as exc:  # a report must not add a failure
        logger.warning(f"memory monitor: rendering {tag!r} failed ({type(exc).__name__}: {exc})")
        return None
    if save:
        _save(report, tag, snapshot.rank)
    return report


_UNSAFE_FILE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
#: Tag of the reports :data:`MAX_PERIODIC_FILES` applies to.
_PERIODIC_TAG = "periodic"


def _save(text: str | dict, tag: str, rank: int | None) -> str | None:
    """Write a report to ``TLLM_MEM_MONITOR_DIR``; the path, or ``None``.

    The directory is created ``0o700`` and the file ``0o600``: a report
    names the job's layout and sizes, and the directory may be shared.
    Only the newest :data:`MAX_PERIODIC_FILES` periodic reports this
    process wrote are kept. A file that cannot be written is reported once
    per directory and never raises.
    """
    directory = (setting(DIR_VAR) or "").strip()
    if not directory:
        return None
    # UTC, so that names sort in the order they were written across a
    # daylight-saving change.
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + (
        f"-{time.time_ns() % 1_000_000_000:09d}"
    )
    rank_part = "x" if rank is None else str(rank)
    safe_tag = _UNSAFE_FILE_CHARS.sub("_", tag) or "report"
    prefix = f"memory_rank{rank_part}_pid{os.getpid()}_"
    extension = "jsonl" if isinstance(text, dict) else "log"
    path = os.path.join(directory, f"{prefix}{stamp}_{safe_tag}.{extension}")
    try:
        payload = report_log_message(text) + "\n"
        os.makedirs(directory, mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
        if safe_tag == _PERIODIC_TAG:
            _prune_periodic(os.path.join(directory, prefix), path)
    except (OSError, TypeError, ValueError) as exc:
        # ValueError: a path with a NUL byte.
        logger.warning_once(
            f"memory monitor: {DIR_VAR}={directory!r} cannot be written to "
            f"({type(exc).__name__}: {exc}); reports are not saved there",
            key=("memory monitor: save", directory),
        )
        return None
    return path


#: Periodic report files this process wrote, oldest first, by directory
#: and file-name prefix (rank and process).
_periodic_files: dict[str, collections.deque[str]] = {}


def _prune_periodic(key: str, path: str) -> None:
    """Record ``path`` and delete the oldest periodic files under ``key`` beyond the cap.

    The files are pruned in the order they were written, which no clock
    change can reorder; another process's files are left alone.
    """
    written = _periodic_files.setdefault(key, collections.deque())
    written.append(path)
    while len(written) > MAX_PERIODIC_FILES:
        with contextlib.suppress(FileNotFoundError):
            os.remove(written.popleft())


def _claim_report_slot(has_capture: bool) -> bool:
    """Whether this thread may build the next OOM report."""
    global _report_in_flight
    with _rate_lock:
        if _report_in_flight:
            return False
        now = time.monotonic()
        last = _last_report_at if has_capture else _last_notice_at
        if last is not None and now - last < _oom_interval_s():
            return False
        _report_in_flight = True
        return True


def _finish_report_slot(produced: bool, has_capture: bool) -> None:
    """Free the slot; only a report that was produced starts the interval."""
    global _report_in_flight, _last_report_at, _last_notice_at
    with _rate_lock:
        _report_in_flight = False
        if produced:
            _last_notice_at = time.monotonic()
            if has_capture:
                _last_report_at = _last_notice_at


def _report_oom(
    headline: str,
    *,
    armed: _Armed,
    background: bool = False,
    incident: str = "",
    has_capture: bool = False,
) -> None:
    """Emit one OOM report, subject to the shared rate limit. Never raises.

    With ``background`` the report is built on a short-lived thread, so the
    caller -- a thread logging an error -- returns at once. The rate-limit
    slot is still taken here, so a burst of errors starts one report.
    """
    global _background_report
    with _arm_lock:
        if _armed is not armed or _suspended or getattr(_reporting, "active", False):
            return
        if not _claim_report_slot(has_capture):
            return
        if background:
            thread = threading.Thread(
                target=_build_oom_report,
                args=(headline, armed.device, armed.rank, incident, has_capture),
                name="memory-monitor-oom-report",
            )
            try:
                thread.start()
                _background_report = thread
                return
            except RuntimeError:
                pass  # At interpreter shutdown, emit the report on the caller's thread.
    _build_oom_report(headline, armed.device, armed.rank, incident, has_capture)


def _build_oom_report(
    headline: str, device: int | None, rank: int | None, incident: str, has_capture: bool
) -> None:
    """Build and log the OOM report for a slot already claimed. Never raises."""
    produced = False
    _reporting.active = True
    try:
        # Forced: in the default mode the full monitor is off, and an armed
        # reporter is all the permission this report needs.
        report = report_now(
            tag="out_of_memory",
            rank=rank,
            headline=headline,
            force=True,
            device_index=device,
            incident=incident,
        )
        produced = report is not None
        logger.error(f"memory monitor:\n{report}" if produced else f"memory monitor: {headline}")
    except Exception as exc:  # never add a second failure to an OOM
        # Formatted here: TensorRT-LLM's logger takes no exc_info.
        logger.debug(f"memory monitor: OOM report failed ({type(exc).__name__}: {exc})")
    finally:
        _reporting.active = False
        _finish_report_slot(produced, has_capture)


def _startup_oom_headline(failed: _FailedAllocation, error: BaseException) -> str:
    """Format the multi-line headline for a matched startup OOM report."""
    lines = [f"STARTUP OUT OF MEMORY: {failed.describe()}."]
    if failed.site:
        lines.append(f"Failed allocation site: {failed.site}")
    if failed.snapshot_age_s is not None:
        lines.append(
            f"The allocator snapshot below was taken {failed.snapshot_age_s:.1f}s earlier, "
            "at a failure of the same size on this device."
        )
    lines.append(f"Error: {error}")
    return "\n  ".join(lines)


@dataclass
class _StartupCapture:
    rank: int | None
    failed: _FailedAllocation | None = None
    #: ``(device, requested_bytes) -> (snapshot_summary, taken_at, has_capture)``
    #: kept for the matching window (bounded to :data:`_MAX_RECENT_FAILURES`) so
    #: a repeated same-key failure reuses the cached snapshot without taking a
    #: second one while recording the newest failure's own counters and failing site.
    recent: dict[tuple[int, int], tuple[str, float, bool]] = field(default_factory=dict)
    #: Timestamps of recent synchronous fault-time startup captures, pruned to
    #: :data:`_FAILED_ALLOCATION_WINDOW_S` and capped at :data:`_MAX_RECENT_FAILURES`.
    captures: collections.deque[float] = field(default_factory=collections.deque)
    #: Until this timestamp, matching is paused because a competing entry was
    #: evicted from ``recent`` before expiring.
    overflow_until: float = 0.0
    #: Failures observed on other threads while this startup window is open:
    #: ``(device, requested_bytes) -> latest_at``, bounded to :data:`_MAX_RECENT_FAILURES`.
    foreign: dict[tuple[int, int], float] = field(default_factory=dict)
    #: Until this timestamp, matching is paused because a competing foreign entry
    #: was evicted from ``foreign`` before expiring.
    foreign_overflow_until: float = 0.0
    #: Cached match decision ``(error, failed)`` shared between
    #: :func:`has_matching_startup_oom` and :func:`report_startup_oom` so
    #: full mode decides once per escaping exception.
    decision: tuple[BaseException, _FailedAllocation | None] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, device: int, size: int, limit: int, free: int) -> None:
        now = time.monotonic()
        self.recent = {
            key: entry
            for key, entry in self.recent.items()
            if now - entry[1] <= _FAILED_ALLOCATION_WINDOW_S
        }
        while self.captures and now - self.captures[0] > _FAILED_ALLOCATION_WINDOW_S:
            self.captures.popleft()
        key = (device, size)
        cached = self.recent.get(key)
        if cached is not None:
            cached_summary, taken_at, cached_has_capture = cached
            if cached_has_capture:
                allocation = _capture_allocation(
                    device, size, limit, free, rank=self.rank, snapshot_on_oom=False, startup=True
                )
                age_s = max(0.0, allocation.at - taken_at)
                self.failed = replace(
                    allocation,
                    snapshot_summary=cached_summary,
                    has_capture=True,
                    snapshot_age_s=age_s,
                    snapshot_at=taken_at,
                )
                return
        want_snapshot = len(self.captures) < _MAX_RECENT_FAILURES
        allocation = _capture_allocation(
            device, size, limit, free, rank=self.rank, snapshot_on_oom=want_snapshot, startup=True
        )
        if want_snapshot and allocation.has_capture:
            self.captures.append(now)
        if key not in self.recent and len(self.recent) >= _MAX_RECENT_FAILURES:
            oldest = min(self.recent, key=lambda k: self.recent[k][1])
            _, dropped_at, _ = self.recent.pop(oldest)
            self.overflow_until = max(self.overflow_until, dropped_at + _FAILED_ALLOCATION_WINDOW_S)
        taken_at = (
            cached[1] if (cached is not None and not allocation.has_capture) else allocation.at
        )
        self.recent[key] = (
            allocation.snapshot_summary if allocation.has_capture else "",
            taken_at,
            allocation.has_capture,
        )
        self.failed = (
            replace(allocation, snapshot_at=allocation.at) if allocation.has_capture else allocation
        )

    def record_foreign(self, device: int, size: int) -> None:
        now = time.monotonic()
        key = (device, size)
        with self._lock:
            self.foreign = {
                k: at for k, at in self.foreign.items() if now - at <= _FAILED_ALLOCATION_WINDOW_S
            }
            if key not in self.foreign and len(self.foreign) >= _MAX_RECENT_FAILURES:
                oldest = min(self.foreign, key=self.foreign.__getitem__)
                dropped_at = self.foreign.pop(oldest)
                self.foreign_overflow_until = max(
                    self.foreign_overflow_until, dropped_at + _FAILED_ALLOCATION_WINDOW_S
                )
            self.foreign[key] = now

    def match(self, error: BaseException) -> _FailedAllocation | None:
        failed = self.failed
        if failed is None:
            return None
        now = time.monotonic()
        if now <= self.overflow_until:
            return None
        fresh_since = failed.snapshot_at if failed.snapshot_at is not None else failed.at
        messages = tuple(_allocation_messages(error))
        if (
            now - failed.at > _FAILED_ALLOCATION_WINDOW_S
            or now - fresh_since > _FAILED_ALLOCATION_WINDOW_S
            or not is_device_oom(error)
            or not any(failed.is_reported_by(msg) for msg in messages)
        ):
            return None
        if any(
            now - taken_at <= _FAILED_ALLOCATION_WINDOW_S
            and device == failed.device
            and size != failed.requested_bytes
            and any(replace(failed, requested_bytes=size).is_reported_by(msg) for msg in messages)
            for (device, size), (_, taken_at, _) in self.recent.items()
        ):
            return None
        with self._lock:
            foreign_overflow_until = self.foreign_overflow_until
            foreign = list(self.foreign.items())
        if now <= foreign_overflow_until:
            return None
        if any(
            now - at <= _FAILED_ALLOCATION_WINDOW_S
            and device == failed.device
            and any(replace(failed, requested_bytes=size).is_reported_by(msg) for msg in messages)
            for (device, size), at in foreign
        ):
            return None
        return failed


# The allocator calls its observer synchronously on the thread that requested memory.
_startup_thread = threading.local()
# Active startup window, visible to worker threads so their OOMs cannot be
# misattributed to an earlier construction-thread probe.
_active_startup: _StartupCapture | None = None


@contextlib.contextmanager
def startup_snapshot_window(rank: int | None = None) -> Iterator[None]:
    """Retain allocator failures on the construction thread and publish on matching OOM.

    Nested outside :func:`tagging.startup_window` inside ``_monitor_startup_scope``:
    when an escaping exception matches a captured construction-thread failure,
    ``startup_window`` skips its post-unwinding freeze/breakdown and this window
    publishes the retained fault-time report before re-raising.
    """
    global _active_startup
    resolved_rank = current_rank() if rank is None else rank
    if (
        providers.unmonitored_executor_current()
        or not oom_reports_enabled(resolved_rank)
        or not oom_snapshot_enabled()
    ):
        yield
        return
    window = _StartupCapture(resolved_rank)
    previous_thread_window = getattr(_startup_thread, "window", None)
    with _arm_lock:
        _attach_observer()
        previous_active = _active_startup
        _active_startup = window
    _startup_thread.window = window
    try:
        yield
    except Exception as exc:
        report_startup_oom(exc)
        raise
    finally:
        with _arm_lock:
            if _active_startup is window:
                _active_startup = previous_active
        if previous_thread_window is None:
            with contextlib.suppress(AttributeError):
                del _startup_thread.window
        else:
            _startup_thread.window = previous_thread_window


def has_matching_startup_oom(error: BaseException) -> bool:
    """Whether ``error`` matches a usable construction-thread startup capture.

    Called by :func:`tagging.startup_window` so it can skip the post-unwinding
    tag freeze and breakdown when :func:`startup_snapshot_window` will publish
    the retained fault-time report for ``error``. Requires ``failed.has_capture``
    so a failed allocator snapshot read still lets full mode emit its
    ``startup_failed`` breakdown. Records the matched failure on the active
    window so :func:`report_startup_oom` reuses the same match result.
    """
    window = getattr(_startup_thread, "window", None)
    if window is None:
        return False
    try:
        failed = window.match(error)
    except Exception as exc:  # Diagnostic failures must preserve the startup error.
        logger.debug(f"memory monitor: could not match startup allocation ({exc})")
        failed = None
    window.decision = (error, failed)
    return failed is not None and failed.has_capture


def report_startup_oom(error: Exception) -> bool:
    """Publish the retained startup snapshot when ``error`` matches it.

    Args:
        error: Exception escaping executor startup on the construction thread.

    Returns:
        ``True`` if a matching fault-time startup OOM report was published
        (meaning a post-unwinding startup breakdown is unnecessary), else
        ``False``.
    """
    window = getattr(_startup_thread, "window", None)
    if window is None:
        return False
    failed: _FailedAllocation | None = None
    try:
        if window.decision is not None and window.decision[0] is error:
            failed = window.decision[1]
        else:
            failed = window.match(error)
        if failed is None:
            return False
        if not failed.has_capture:
            _reporting.active = True
            try:
                logger.error(f"memory monitor: {_startup_oom_headline(failed, error)}")
            finally:
                _reporting.active = False
            return False
        headline = _startup_oom_headline(failed, error)
        incident = failed.snapshot_summary
        if full_mode(window.rank):
            try:
                steps = startup_state.render_stage_lines(
                    startup_state.stages(), startup_state.failed_stage()
                )
            except Exception as exc:
                logger.debug(f"memory monitor: could not format startup stages ({exc})")
                steps = []
            if steps:
                incident = "\n".join(
                    [
                        incident or "No matching fault-time memory snapshot available.",
                        "Startup stage boundary measurements:",
                        *steps,
                    ]
                )
        _reporting.active = True
        try:
            text = report_now(
                tag="out_of_memory",
                rank=window.rank,
                headline=headline,
                force=True,
                device_index=failed.device,
                incident=incident,
            )
            logger.error(
                f"memory monitor:\n{text}" if text is not None else f"memory monitor: {headline}"
            )
        finally:
            _reporting.active = False
        return True
    except Exception as exc:  # Diagnostic failures must preserve the startup error.
        if failed is not None:
            _reporting.active = True
            try:
                logger.warning(
                    f"memory monitor: could not publish matched startup OOM report "
                    f"({type(exc).__name__}: {exc})"
                )
                try:
                    logger.error(f"memory monitor: {_startup_oom_headline(failed, error)}")
                except Exception:
                    pass
                if failed.snapshot_summary:
                    try:
                        logger.error(f"memory monitor:\n{failed.snapshot_summary}")
                    except Exception:
                        pass
            finally:
                _reporting.active = False
        else:
            logger.debug(f"memory monitor: could not report startup allocation ({exc})")
        return False


def _capture_allocation(
    device: int,
    requested_bytes: int,
    pytorch_limit: int,
    device_free: int,
    *,
    rank: int | None,
    snapshot_on_oom: bool,
    startup: bool = False,
) -> _FailedAllocation:
    """Read allocator counters and, when enabled, a fault-time memory snapshot."""
    live = reserved = None
    try:
        live = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
    except RuntimeError:
        pass
    site = ""
    if startup:
        # Observer runs synchronously on the failing thread, so its Python stack
        # names the failing caller in every mode without relying on trace event
        # size matching or a fresh snapshot. Pass an explicit frame limit so an
        # application setting sys.tracebacklimit=0 does not hide the caller.
        try:
            stack = traceback.StackSummary.extract(
                traceback.walk_stack(None), limit=64, lookup_lines=False
            )
            site = (
                site_of([{"filename": f.filename, "line": f.lineno, "name": f.name} for f in stack])
                or ""
            )
        except Exception:
            site = ""
    summary = ""
    has_capture = False
    if snapshot_on_oom:
        _reporting.active = True
        try:
            with torch.cuda.device(device):
                snapshot = torch.cuda.memory._snapshot()
                raw = snapshot["segments"]
                segments, unknown_device = device_segments(raw, device)
                summary = _allocator_snapshot_summary(device, segments)
                has_capture = True
                if unknown_device:
                    summary += (
                        "\nIncomplete allocator attribution: excluded segments without a device."
                    )
                scene = capture(
                    tag="out_of_memory",
                    rank=rank,
                    device_index=device,
                    headline=summary,
                    force=True,
                    segments=segments,
                    tag_map=freeze_tag_map(snapshot, device_index=device, warn_on_wrap=False)
                    if startup and tagging_window_active()
                    else None,
                )
                if scene is not None:
                    summary = render_capture(scene)
        except Exception as exc:  # Diagnostics must preserve the original allocator error.
            notice = f"Fault-time memory capture incomplete ({type(exc).__name__})."
            summary = "\n".join(filter(None, (summary, notice)))
        finally:
            _reporting.active = False
    return _FailedAllocation(
        device=device,
        requested_bytes=requested_bytes,
        pytorch_limit=pytorch_limit,
        device_free=device_free,
        live_bytes=live,
        reserved_bytes=reserved,
        at=time.monotonic(),
        snapshot_summary=summary,
        has_capture=has_capture,
        site=site,
    )


def _on_out_of_memory(
    device: int, requested_bytes: int, pytorch_limit: int, device_free: int
) -> None:
    """torch's OOM observer: record the failed allocation, report nothing.

    torch passes the device total as ``pytorch_limit``, or the per-process
    limit when one is set.

    torch calls it before the caller can catch the error; whether the error
    is a failure is decided later, when it reaches :func:`notify_error` (or
    :func:`report_startup_oom` during startup).
    """
    global _overflow_until
    window = getattr(_startup_thread, "window", None)
    if window is not None:
        if not getattr(_reporting, "active", False):
            window.record(device, requested_bytes, pytorch_limit, device_free)
        return
    active_startup = _active_startup
    if active_startup is not None and not getattr(_reporting, "active", False):
        active_startup.record_foreign(device, requested_bytes)
    armed = _armed
    if (
        armed is None
        or _suspended
        or getattr(_reporting, "active", False)
        or not (armed.hooks or armed.snapshot_on_oom)
    ):
        return
    with _arm_lock:
        if _armed is not armed:
            return
        now = time.monotonic()
        _prune_failures(now)
        key = (device, requested_bytes)
        previous = _recent_failures.get(key)
        if previous is not None:
            # Keep the original ``at`` so the 30 s window expires even under a
            # steady retry loop and the next failure is captured fresh.
            _recent_failures[key] = replace(previous, ambiguous=True, snapshot_summary="")
            return
        if len(_recent_failures) == _MAX_RECENT_FAILURES:
            oldest = min(_recent_failures, key=lambda k: _recent_failures[k].at)
            dropped = _recent_failures.pop(oldest)
            _overflow_until = max(_overflow_until, dropped.at + _FAILED_ALLOCATION_WINDOW_S)
        want_snapshot = armed.snapshot_on_oom and device == armed.device
        capture_ts: float | None = None
        if want_snapshot:
            while _recent_captures and now - _recent_captures[0] > _FAILED_ALLOCATION_WINDOW_S:
                _recent_captures.popleft()
            with _rate_lock:
                last_report_at = _last_report_at
            if (
                last_report_at is not None
                and now - last_report_at < _oom_interval_s() - _FAILED_ALLOCATION_WINDOW_S
            ):
                want_snapshot = False
            elif len(_recent_captures) >= _MAX_RECENT_FAILURES:
                want_snapshot = False
            else:
                capture_ts = now
                _recent_captures.append(now)
        pending = _FailedAllocation(
            device, requested_bytes, pytorch_limit, device_free, None, None, now, ambiguous=True
        )
        _recent_failures[key] = pending
    allocation = _capture_allocation(
        device,
        requested_bytes,
        pytorch_limit,
        device_free,
        rank=armed.rank,
        snapshot_on_oom=want_snapshot,
    )
    with _arm_lock:
        if capture_ts is not None and not allocation.has_capture:
            with contextlib.suppress(ValueError):
                _recent_captures.remove(capture_ts)
        if _armed is armed and _recent_failures.get(key) is pending:
            _recent_failures[key] = replace(
                pending,
                live_bytes=allocation.live_bytes,
                reserved_bytes=allocation.reserved_bytes,
                snapshot_summary=allocation.snapshot_summary,
                has_capture=allocation.has_capture,
                ambiguous=False,
            )


def _allocation_messages(error: BaseException | str) -> Iterator[str]:
    """Match explicit causes. An implicit context may be a recovered probe
    that preceded an unrelated fallback failure, even on the same device.
    """
    if isinstance(error, str):
        # Python's formatted traceback includes handled implicit contexts first
        # and separates explicit causes with a distinct banner. Split explicit
        # cause blocks so matching checks every cause, not just the first regex hit.
        tail = error.rpartition(
            "\nDuring handling of the above exception, another exception occurred:\n"
        )[2]
        yield from tail.split(
            "\nThe above exception was the direct cause of the following exception:\n"
        )
        return
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield str(current)
        current = current.__cause__


def _failed_allocation_of(armed: _Armed, *messages: str) -> _FailedAllocation | None:
    """The recorded allocation for this executor, if the reported error chain matches.

    Consumed when it matches. Matched by size and device rather than by
    time alone: callers catch some PyTorch OOMs and recover, and a later,
    unrelated failure must not be blamed on the allocation they handled.
    """
    with _arm_lock:
        now = time.monotonic()
        if _armed is not armed or now <= _overflow_until:
            return None
        _prune_failures(now)
        matches = [
            f for f in _recent_failures.values() if any(f.is_reported_by(msg) for msg in messages)
        ]
        if len(matches) != 1 or matches[0].ambiguous:
            return None
        failed = matches[0]
        # Keep the key until expiry: a repeated notification for this error
        # must not consume a later allocation with the same rounded size.
        _recent_failures[failed.device, failed.requested_bytes] = replace(
            failed, snapshot_summary="", ambiguous=True
        )
        return failed


def _device_nearly_full() -> bool:
    """Whether the reporting device has almost no free memory left."""
    try:
        if _device is None:
            free, total = torch.cuda.mem_get_info()
        else:
            free, total = torch.cuda.mem_get_info(_device)
    except RuntimeError:
        return False
    return free < max(_NEARLY_FULL_BYTES, _NEARLY_FULL_FRACTION * total)


def is_device_oom(error: BaseException | str) -> bool:
    """Whether ``error`` -- an exception or a message -- is a failed device allocation.

    The monitor's test for a GPU out-of-memory error, built on
    :func:`tensorrt_llm._startup_errors.out_of_memory_kind`: an exception is
    read by type and along its cause chain, a message by its text.
    Host-memory failures are not; a failure that does not say which memory
    ran out is only when the reporting device is nearly full.
    """
    kind = out_of_memory_kind(error)
    if kind is OomKind.DEVICE:
        return True
    return kind is OomKind.UNSURE and _device_nearly_full()


def _headline_line(message: str) -> str:
    """The line of ``message`` that names the error, at most 200 characters.

    The first line, or for a formatted traceback the last one, which holds
    the exception.
    """
    lines = [line.strip() for line in message.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    line = lines[-1] if lines[0].startswith("Traceback (most recent call last)") else lines[0]
    return line[:200]


def notify_error(
    message: str | None = None,
    *,
    error: BaseException | None = None,
    owner: object | None = None,
    background: bool = False,
) -> None:
    """Report if the error is a failed device allocation. Never raises.

    Called with errors that escaped their caller: the executor's error
    handling and the sleep/wakeup path, and in full mode logged ERROR
    messages and uncaught thread exceptions. ``error`` is the exception when
    the caller has it, and decides the classification; ``message``, its
    text otherwise, heads the report. ``owner`` is the executor reporting
    the error; another executor's error is ignored, since reports describe
    the armed executor. Cheap when reporting is not armed or the error is
    unrelated. With ``background`` the report is built on its own thread;
    see :func:`_report_oom`.
    """
    _notify_oom(
        message=message,
        error=error,
        owner=owner,
        background=background,
        prefix="OUT OF MEMORY",
    )


def notify_recovered_oom(
    error: BaseException,
    *,
    site: str = "",
    recovery: str = "",
    owner: object | None = None,
    background: bool = True,
) -> None:
    """Record a device OOM that triggered runtime recovery, using the standard OOM report format.

    Never raises. Emits the same ``out_of_memory`` report, fault-time snapshot,
    rate limit, and ``TLLM_MEM_MONITOR_DIR`` artifact as :func:`notify_error`,
    while annotating the headline with the recovery site and action so operators
    can see both the OOM root cause and that KV-cache borrowing handled it.
    """
    details: list[str] = []
    if site:
        details.append(f"site={site}")
    if recovery:
        details.append(recovery)
    suffix = f" ({'; '.join(details)})" if details else ""
    _notify_oom(
        message=None,
        error=error,
        owner=owner,
        background=background,
        prefix=f"OUT OF MEMORY [RECOVERED{suffix}]",
    )


def _notify_oom(
    *,
    message: str | None,
    error: BaseException | None,
    owner: object | None,
    background: bool,
    prefix: str,
) -> None:
    try:
        armed = _armed
        if armed is None or _suspended or (owner is not None and owner is not armed.owner):
            return
        text = message or ("" if error is None else f"{type(error).__name__}: {error}")
        if not text or getattr(_reporting, "active", False):
            return
        if not is_device_oom(text if error is None else error):
            return
        first_line = _headline_line(text)
        failed = _failed_allocation_of(
            armed, *_allocation_messages(error if error is not None else text)
        )
        if failed is not None:
            headline = f"{prefix}: {failed.describe()}. Error: {first_line}"
        else:
            headline = f"{prefix}: {first_line}"
        _report_oom(
            headline,
            armed=armed,
            background=background,
            incident=failed.snapshot_summary if failed else "",
            has_capture=failed is not None and failed.has_capture,
        )
    except Exception as exc:  # an error path must not gain a second error
        # A monitor bug would otherwise turn OOM reports off without a trace.
        logger.debug(
            f"memory monitor: could not handle a reported error ({type(exc).__name__}: {exc})"
        )


class _ErrorLogFilter(logging.Filter):
    """Passes ERROR messages to :func:`notify_error`; filters nothing out.

    The report is built on its own thread: the thread logging the error is
    often the executor's, which still has error responses to send and a
    crash watchdog to arm.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR:
            notify_error(record.getMessage(), background=True)
        return True


_log_filter = _ErrorLogFilter()
_previous_thread_hook = None
#: Set on a thread while :func:`_thread_excepthook` runs on it.
_in_thread_hook = threading.local()


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    """Report an uncaught thread exception, then hand it to the previous hook.

    A hook installed after this one may chain back to it; re-entered on the
    same thread, it hands the exception to ``threading.__excepthook__``
    instead, which prints it, rather than recursing until ``RecursionError``.
    """
    if getattr(_in_thread_hook, "active", False):
        threading.__excepthook__(args)
        return
    _in_thread_hook.active = True
    try:
        try:
            if args.exc_value is not None:
                notify_error(error=args.exc_value)
        finally:
            (_previous_thread_hook or threading.__excepthook__)(args)
    finally:
        _in_thread_hook.active = False


def _install_error_hooks() -> None:
    global _previous_thread_hook
    py_logger = logger.python_logger
    if _log_filter not in py_logger.filters:
        py_logger.addFilter(_log_filter)
    if threading.excepthook is not _thread_excepthook:
        _previous_thread_hook = threading.excepthook
        threading.excepthook = _thread_excepthook


def _remove_error_hooks() -> None:
    global _previous_thread_hook
    logger.python_logger.removeFilter(_log_filter)
    if threading.excepthook is _thread_excepthook:
        threading.excepthook = _previous_thread_hook or threading.__excepthook__
        _previous_thread_hook = None


class _PeriodicReporter:
    """Reports every ``interval`` seconds from a daemon thread until stopped."""

    def __init__(self, interval: float, rank: int | None, device: int | None) -> None:
        self._stop = threading.Event()
        self._interval = interval
        self._rank = rank
        self._device = device
        self._thread = threading.Thread(
            target=self._run, name="memory-monitor-periodic", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            report = report_now(tag="periodic", rank=self._rank, device_index=self._device)
            if report is not None:
                try:
                    message = report_log_message(report)
                except (TypeError, ValueError) as exc:
                    logger.warning(f"memory monitor: could not serialize periodic report ({exc})")
                    continue
                logger.info(message)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            logger.warning("memory monitor: the periodic reporter did not stop within 5 s")


_periodic: _PeriodicReporter | None = None


def _start_periodic(rank: int | None, device: int | None) -> None:
    """Start the periodic reporter on ``device``, if an interval is set."""
    global _periodic
    interval = _periodic_interval_s()
    if interval > 0:
        _periodic = _PeriodicReporter(interval, rank, device)


@contextlib.contextmanager
def suspend_reporting() -> Iterator[None]:
    """Suspend serving OOM reports while the monitored executor is being created.

    Opened around executor creation, which deliberately runs allocations
    out of memory and catches the error. Startup OOM capture and publication
    are handled separately by :func:`startup_snapshot_window`. Creating an
    executor the monitor does not follow suspends nothing: the monitored
    executor may be serving meanwhile, and the new executor's own errors are
    not reported anyway.
    """
    global _suspended
    if providers.unmonitored_executor_current():
        yield
        return
    with _rate_lock:
        _suspended += 1
    try:
        yield
    finally:
        with _rate_lock:
            _suspended -= 1


def install_oom_reporter(
    rank: int | None = None,
    device: int | None = None,
    *,
    owner: object | None = None,
    world_size: int | None = None,
) -> bool:
    """Arm OOM reporting for an executor that has finished starting.

    See the module docstring for why arming earlier is wrong. ``device`` is
    the executor's device, by default the calling thread's current one;
    reports describe it. ``owner`` is the executor's token from
    :func:`providers.begin_executor`: an executor the monitor does not
    follow arms nothing, and :func:`release_oom_reporter` with the same
    owner disarms. ``world_size`` is the job's rank count: a rank filter
    that selects none of its ranks is reported and ignored.

    In full mode this also installs the process-wide hooks: a filter on
    TensorRT-LLM's logger, ``threading.excepthook`` and torch's OOM
    observer. The default mode attaches only the observer when snapshots are enabled.

    Returns whether reporting is armed. The callback is attached to torch
    at most once per process, because torch keeps every observer it is
    handed and cannot remove one.
    """
    global _armed, _device

    if owner is not None and not providers.executor_monitored(owner):
        return False
    _check_settings(world_size)
    if not oom_reports_enabled(rank):
        return False
    if device is None and torch.cuda.is_available():
        device = torch.cuda.current_device()
    hooks = full_mode(rank)
    with _arm_lock:
        if _armed is not None:
            if _armed.owner is owner:
                return True
            logger.warning(
                "memory monitor: out-of-memory reporting is already armed for another "
                "executor; not arming it again"
            )
            return False
        armed = _Armed(
            owner=owner,
            rank=rank,
            device=device,
            hooks=hooks,
            snapshot_on_oom=oom_snapshot_enabled(),
        )
        _armed = armed
        _device = device
        try:
            if hooks:
                _install_error_hooks()
                _start_periodic(rank, device)
        except RuntimeError as exc:
            # A diagnostic must not fail the executor it serves.
            _disarm()
            logger.warning(f"memory monitor: could not arm out-of-memory reporting ({exc})")
            return False
        if hooks or armed.snapshot_on_oom:
            _attach_observer()
    return True


def _attach_observer() -> None:
    """Attach :func:`_on_out_of_memory` to torch, once per process."""
    global _attached
    if _attached:
        return
    attach = getattr(torch._C, "_cuda_attach_out_of_memory_observer", None)
    if attach is None:
        logger.debug("memory monitor: this torch has no OOM observer")
        return
    try:
        attach(_on_out_of_memory)
    except RuntimeError as exc:
        logger.debug(f"memory monitor: could not attach the OOM observer ({exc})")
        return
    _attached = True


def release_oom_reporter(owner: object | None = None) -> None:
    """Disarm reporting armed by ``owner``'s :func:`install_oom_reporter`.

    ``None`` releases whatever is armed. Another owner's arming is left alone.
    """
    with _arm_lock:
        if _armed is None or (owner is not None and _armed.owner is not owner):
            return
    uninstall_oom_reporter()


def _disarm() -> tuple[threading.Thread | None, _PeriodicReporter | None]:
    """Clear the arming and the hooks; returns the threads left to join.

    Holds :data:`_arm_lock`; the threads are joined after it is released, so
    a report still being built never blocks another thread's arming.
    """
    global _armed, _device, _last_report_at, _last_notice_at, _overflow_until, _background_report
    global _periodic
    with _arm_lock:
        _armed = None
        _device = None
        with _rate_lock:
            _last_report_at = None
            _last_notice_at = None
        _overflow_until = 0.0
        _recent_failures.clear()
        _recent_captures.clear()
        _remove_error_hooks()
        building, _background_report = _background_report, None
        periodic, _periodic = _periodic, None
    return building, periodic


def uninstall_oom_reporter() -> None:
    """Stop OOM reporting and remove the hooks, whoever armed it.

    torch offers no way to detach an observer, so the callback stays
    attached and is made inert instead. ``_attached`` deliberately survives:
    re-installing must not attach a second copy. A report still being
    built for a logged error, and the periodic reporter, are waited for.
    """
    building, periodic = _disarm()
    if periodic is not None:
        periodic.stop()
    if building is not None and building is not threading.current_thread():
        building.join(_BACKGROUND_REPORT_JOIN_S)
