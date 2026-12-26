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
"""Attributing torch-visible memory to the code that asked for it.

There are three ways in, and they suit different memory.

**Claiming a module.** :func:`claim_module_memory` records a weak reference
to a module; when a report is built, the module's current parameters and
buffers are mapped onto the allocator's live blocks. This is how weights
are attributed. It needs no history recording, costs nothing until a report
is built, and follows the module through anything that replaces its
storage -- fused or quantised weights, a weight update, sleep and wake.

**Claiming runtime buffer pools and attention workspaces.**
:func:`claim_buffer_pool` and :func:`claim_attention_metadata` record weak
references to ``Buffers`` pools and attention metadata objects so their
current reusable blocks and workspaces are attributed at report time, even
when allocated or grown after startup (or in ``oom`` mode).

**Tagging allocations.** :func:`tag` labels allocations made inside a
block, for memory that no module owns. ``_set_memory_metadata`` does not put
the label on the block: snapshot blocks carry only ``address``, ``size``,
``requested_size``, ``state`` and ``frames``, and the label lives on the
*allocation event* in ``device_traces`` as ``user_metadata``. Attributing
live memory therefore means replaying the trace, and two properties of the
trace shape how:

* The trace is a ring buffer: once it wraps, the earliest events are gone
  and the blocks they allocated carry no label. The address-to-tag map is
  therefore **frozen once, while the trace is still intact**, and reused
  afterwards. Each frozen owner keeps the size of the block it labelled, and
  a live block is labelled only while address and size both still match, so
  a block allocated after the freeze at a freed block's address is not
  mistaken for it.
* Full mode records the 1,000,000-entry startup trace without per-event stacks
  while keeping each live startup block's Python allocation stack
  (``context="state", stacks="python"``). Recording stops before the startup
  report is built.

The label is per thread: an allocation made by a worker thread while the
main thread holds a tag carries none. Startup steps hand work to thread
pools -- weight loading, for one -- so each tag's time window is kept too,
and an allocation event that carries no label but falls inside a window
takes the innermost window's label. Trace events carry wall-clock
``time_us``, the same clock as ``time.time()``. Memory a background thread
allocates while a step runs is therefore named after that step; an explicit
label and a claimed module still take precedence.

Tags survive a ``torch.cuda.MemPool``, including the pluggable-allocator
pool behind ``virtual_memory.scope``. They do not survive a process-wide
non-native backend such as ``cudaMallocAsync``, where the native caching
allocator and its trace are not in use at all; :func:`tagging_supported`
refuses up front there rather than produce a small, plausible, wrong number.

A history recording that someone else started -- a user or a framework
calling ``_record_memory_history`` before building the executor -- is left
alone: tagging is skipped for that startup rather than replacing it.

Whatever is live but carries no label is always reported as ``untagged``
rather than dropped. A breakdown that omits it cannot be checked against
``torch_live`` and quietly reads as complete.
"""

from __future__ import annotations

import bisect
import contextlib
import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import torch

from tensorrt_llm.logger import logger

from . import providers, startup
from .capability import tagging_supported
from .claims import (
    claim_module_memory,
    claimed_modules,
    claimed_runtime_storage_spans,
    claimed_storages,
    clear_claims,
)
from .names import CUDA_GRAPHS, UNTAGGED
from .pools import classify_all, is_released
from .schema import GIB
from .settings import full_mode
from .stacks import site_of, stacks_enabled, start_stack_recording, stop_stack_recording

__all__ = [
    "CUDA_GRAPHS",
    "UNTAGGED",
    "claim_module_memory",
    "claimed_modules",
    "clear_claims",
    "forget_startup_of",
    "TagSnapshot",
    "freeze_tag_map",
    "get_frozen_map",
    "history_recording_active",
    "live_attribution",
    "live_bytes_by_tag",
    "set_frozen_map",
    "start_tagging_window",
    "startup_window",
    "stop_tagging_window",
    "tag",
    "tagging_supported",
    "tagging_window_active",
]

_FREE_ACTIONS = ("free_completed", "segment_free")

#: Generous enough for a typical startup; a wrap is detected and reported.
#: The buffer is discarded as soon as the map is frozen, so the cost is
#: bounded and temporary.
_DEFAULT_MAX_ENTRIES = 1_000_000

#: Ring size of the recording in progress, so a wrap is judged against it.
_max_entries: int = _DEFAULT_MAX_ENTRIES

#: Whether the tagging window this module started is recording. Tags are
#: written only then: outside it the metadata lands on nobody's trace, or on
#: a trace someone else is recording.
_recording = False


def history_recording_active() -> bool:
    """Whether PyTorch is recording allocator history right now, by anyone.

    Asks only once CUDA is initialised: the query reads allocator state that
    does not exist before then, and nothing can be recording before it.
    """
    probe = getattr(torch._C, "_cuda_isHistoryEnabled", None)
    if probe is None or not torch.cuda.is_initialized():
        return False
    return bool(probe())


@contextlib.contextmanager
def tag(name: str) -> Iterator[None]:
    """Label allocations made inside this block.

    Restores the previous label rather than clearing it, so nesting a
    narrower tag inside a broader one leaves the outer one in effect
    afterwards.

    A no-op unless this module's tagging window is recording, so call sites
    need no guard, and a recording someone else started -- or the stack
    recording that follows startup -- never carries these labels.
    """
    if not _recording:
        yield
        return

    memory = torch.cuda.memory
    try:
        previous = memory._get_memory_metadata()
    except RuntimeError:
        previous = ""

    try:
        memory._set_memory_metadata(name)
        applied = True
    except RuntimeError:
        logger.debug(f"memory monitor: could not set tag {name!r}")
        applied = False
    # Yielded outside the handler, so an exception from the tagged code does
    # not carry the monitor's error as its context.
    if not applied:
        yield
        return

    start_us = time.time() * 1e6
    open_entry = (start_us, name)
    _open_windows.append(open_entry)
    try:
        yield
    finally:
        try:
            _open_windows.remove(open_entry)
        except ValueError:
            pass
        _windows.append((start_us, time.time() * 1e6, name))
        try:
            memory._set_memory_metadata(previous)
        except RuntimeError:
            logger.debug("memory monitor: could not restore the previous tag")


#: ``(start_us, end_us, label)`` of every tag completed in the current window.
_windows: list[tuple[float, float, str]] = []
#: ``(start_us, label)`` of tags currently open on the construction thread,
#: included when a fault-time snapshot freezes ownership before tag exit.
_open_windows: list[tuple[float, str]] = []


def _window_lookup(
    windows: list[tuple[float, float, str]],
) -> Callable[[float], str | None]:
    """Map a timestamp to the innermost window containing it, or ``None``.

    Flattened once into sorted boundaries, so each lookup is a bisection.
    Windows nest (a tag inside a tag), never partially overlap, so the
    innermost is the one that started last.
    """
    if not windows:
        return lambda _t: None
    bounds = sorted({t for start, end, _ in windows for t in (start, end)})
    labels = []
    for left, right in itertools.pairwise(bounds):
        middle = (left + right) / 2
        inside = [w for w in windows if w[0] <= middle < w[1]]
        labels.append(max(inside)[2] if inside else None)

    def lookup(t: float) -> str | None:
        position = bisect.bisect_right(bounds, t) - 1
        if 0 <= position < len(labels):
            return labels[position]
        return None

    return lookup


def start_tagging_window() -> bool:
    """Begin recording startup allocation history and live-block Python stacks.

    Returns whether recording started. Keep the window to startup.

    ``enabled="all", context="state", stacks="python"`` keeps the full
    1,000,000-entry allocate/free event ring with ``user_metadata`` tags (no
    per-event stacks) while attaching Python stacks to currently live blocks
    for fault-time and post-startup site attribution.

    Does nothing, and returns False, while a recording someone else started
    is active: replacing it would discard their trace.
    """
    global _max_entries, _recording
    if not tagging_supported():
        return False
    if history_recording_active():
        logger.info(
            "memory monitor: allocator history is already being recorded; leaving it alone "
            "and skipping startup tagging, so PyTorch rows are not split by startup step"
        )
        return False
    try:
        max_entries = _DEFAULT_MAX_ENTRIES
        torch.cuda.memory._record_memory_history(
            enabled="all", context="state", stacks="python", max_entries=max_entries
        )
    except RuntimeError as exc:
        logger.debug(f"memory monitor: could not start history recording ({exc})")
        return False
    _windows.clear()
    _open_windows.clear()
    _max_entries = max_entries
    _recording = True
    return True


def tagging_window_active() -> bool:
    """Whether the startup tagging window is recording right now."""
    return _recording


def stop_tagging_window() -> None:
    """Stop recording and discard the trace. Safe to call when it was never started."""
    global _recording
    _recording = False
    # The windows describe the discarded trace.
    _windows.clear()
    _open_windows.clear()
    try:
        torch.cuda.memory._record_memory_history(None)
    except RuntimeError as exc:
        logger.debug(f"memory monitor: could not stop history recording ({exc})")


def _stack_key(frames: list[dict]) -> int:
    """Compact process-local fingerprint of a live block's allocation stack."""
    return hash(tuple((f.get("filename"), f.get("line"), f.get("name")) for f in frames))


@dataclass(frozen=True)
class TagSnapshot:
    """A frozen address-to-tag map, taken while the trace was intact.

    ``supported`` distinguishes "nothing was tagged" from "tagging could not
    work here"; collapsing the two would make an unsupported allocator look
    like a process that allocates nothing.
    """

    supported: bool
    owners: dict[int, str] = field(default_factory=dict)
    #: Requested size of the allocation each owner labelled. A live block at
    #: an owner's address takes the label only if its requested size matches;
    #: an owner without a recorded size matches any size.
    sizes: dict[int, int] = field(default_factory=dict)
    #: Stack fingerprints of live tagged blocks at freeze time, so a later
    #: allocation reusing the same address and size with a different (or absent)
    #: stack does not inherit the old tag. Note: address, requested size, and
    #: stack hash identify a call site rather than a block identity; with
    #: ``record_stacks`` enabled, a startup block freed during serving and later
    #: reallocated at the same address and size by the exact same call site can
    #: still inherit the startup tag instead of being counted as unattributed.
    stack_keys: dict[int, int] = field(default_factory=dict)

    def owner_of(self, address: int, size: int, frames: list[dict] | None = None) -> str | None:
        """The label of the block at ``address``, if it is still that block."""
        label = self.owners.get(address)
        if label is None:
            return None
        expected = self.sizes.get(address)
        if expected is not None and expected != size:
            return None
        key = self.stack_keys.get(address)
        if frames:
            if key != _stack_key(frames):
                return None
        elif key is not None:
            return None
        return label


def freeze_tag_map(
    snapshot: dict | None = None,
    *,
    device_index: int | None = None,
    warn_on_wrap: bool = True,
) -> TagSnapshot:
    """Capture address-to-tag ownership from the current trace.

    Use the supplied allocator ``snapshot`` at a fault or take one at window
    exit. Replays allocate/free events in order so that an address which was
    reused carries its most recent tag rather than the first one. Open tag
    intervals are closed at the current timestamp so worker-thread allocations
    made inside an in-flight tag are attributed when freezing at a fault.

    When ``device_index`` is given (or resolved from ``torch.cuda.current_device()``
    when CUDA is available), ``device_traces`` and ``segments`` are filtered to
    that device so blocks on another GPU in a multi-GPU process cannot collide
    on address or overwrite ``stack_keys``.
    """
    if not tagging_supported():
        return TagSnapshot(supported=False)

    if snapshot is None:
        try:
            snapshot = torch.cuda.memory._snapshot()
        except RuntimeError as exc:
            logger.debug(f"memory monitor: snapshot failed while freezing tags ({exc})")
            return TagSnapshot(supported=False)

    if device_index is None and torch.cuda.is_available():
        try:
            device_index = torch.cuda.current_device()
        except RuntimeError:
            device_index = None

    owners: dict[int, str] = {}
    sizes: dict[int, int] = {}
    now_us = time.time() * 1e6
    windows = list(_windows)
    for start_us, label in list(_open_windows):
        windows.append((start_us, max(now_us, start_us + 1.0), label))
    window_label = _window_lookup(windows)
    device_traces = snapshot.get("device_traces") or []
    if device_index is not None:
        selected_traces = (
            [device_traces[device_index]] if 0 <= device_index < len(device_traces) else []
        )
    else:
        selected_traces = list(device_traces)
    for device_trace in selected_traces:
        if warn_on_wrap and len(device_trace) >= _max_entries:
            # The ring buffer kept only the latest events; blocks allocated
            # before them carry no tag and are reported as unattributed.
            logger.warning(
                f"memory monitor: startup made more than {_max_entries} allocation "
                "events; the earliest are not attributed to a startup step"
            )
        for event in device_trace:
            action = event.get("action")
            address = event.get("addr")
            if address is None:
                continue
            if action == "alloc":
                label = event.get("user_metadata") or ""
                if not label and event.get("time_us") is not None:
                    label = window_label(event["time_us"]) or ""
                if label:
                    owners[address] = label
                    sizes[address] = event.get("size")
                else:
                    # An untagged reuse must clear the previous owner, or the
                    # block would keep a tag it no longer belongs to.
                    owners.pop(address, None)
                    sizes.pop(address, None)
            elif action in _FREE_ACTIONS:
                owners.pop(address, None)
                sizes.pop(address, None)

    segments = snapshot.get("segments") or ()
    if device_index is not None:
        segments = [s for s in segments if s.get("device", device_index) == device_index]

    return TagSnapshot(
        supported=True,
        owners=owners,
        sizes={address: size for address, size in sizes.items() if size is not None},
        stack_keys={
            block["address"]: _stack_key(block["frames"])
            for segment in segments
            for block in segment.get("blocks") or ()
            if block.get("state") == "active_allocated"
            and block.get("address") in owners
            and block.get("frames")
        },
    )


def _live_blocks(
    segments: list[dict] | None = None,
) -> list[tuple[int, int, bool, list, int]] | None:
    """Sorted ``(address, size, in_graph_pool, frames, requested)`` of every live block.

    ``None`` if the allocator could not be read. ``frames`` is the allocating
    Python stack for blocks allocated while stack recording was active (full-mode
    startup or ``record_stacks``), else empty. ``requested`` is the size
    the allocation asked for, which is what trace events record.
    ``segments`` is an allocator snapshot already taken; if not, one is
    taken and limited to the current device, since the snapshot covers every
    device the process has touched.
    """
    if segments is None:
        try:
            segments = torch.cuda.memory._snapshot()["segments"]
            device = torch.cuda.current_device()
        except RuntimeError as exc:
            logger.debug(f"memory monitor: snapshot failed while reading tags ({exc})")
            return None
        segments = [s for s in segments if s.get("device", device) == device]
    kinds = classify_all(segment.get("segment_pool_id", (0, 0)) for segment in segments)
    blocks = []
    for segment in segments:
        pool_id = tuple(segment.get("segment_pool_id", (0, 0)))
        if is_released(pool_id):
            continue  # asleep: not resident, so not attributed
        in_graph = kinds[pool_id][0] == "graph"
        for block in segment["blocks"]:
            if block["state"] == "active_allocated":
                blocks.append(
                    (
                        block["address"],
                        block["size"],
                        in_graph,
                        block.get("frames") or [],
                        block.get("requested_size", block["size"]),
                    )
                )
    blocks.sort()
    return blocks


def live_bytes_by_tag(snapshot: TagSnapshot) -> dict[str, int]:
    """Split currently live torch memory across tags and claimed modules."""
    return live_attribution(snapshot)[0]


def live_attribution(
    snapshot: TagSnapshot,
    segments: list[dict] | None = None,
    *,
    device_index: int | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Live torch memory by label, and the untagged part by allocating code.

    Labels come from claimed modules, CUDA graph pools, claimed runtime buffer
    pools / attention workspaces, and startup allocation tags.

    A block held by a claimed module is labelled from the module; next come
    private CUDA graph pools, then claimed runtime workspaces and reusable
    ``Buffers`` pools, and finally the frozen trace map. The ``untagged`` entry
    is always present when anything is live, even at zero, so a caller cannot
    mistake a partial breakdown for a complete one. Returns an empty mapping
    when no source has anything -- not a dict of zeros, which would read as a
    measurement.

    Args:
        snapshot: Frozen startup tag map.
        segments: Optional allocator snapshot the caller already holds, so the
            tags describe the same moment as its other figures.
        device_index: Optional CUDA device ordinal; when given, only claimed
            tensors on that device are matched.
    """
    module_claims = claimed_storages(device_index=device_index)
    runtime_claims = claimed_runtime_storage_spans(device_index=device_index)
    blocks = _live_blocks(segments)
    if blocks is None:
        return {}, {}
    addresses = [block[0] for block in blocks]

    # Each snapshot block is one allocation, so a storage lies inside exactly
    # one block, and storages sharing a block (tied weights) claim it once.
    def _match_module_claims(claims: list[tuple[int, str]]) -> dict[int, str]:
        matched: dict[int, str] = {}
        for pointer, label in claims:
            position = bisect.bisect_right(addresses, pointer) - 1
            if position >= 0:
                address, size = blocks[position][:2]
                if pointer < address + size:
                    matched.setdefault(address, label)
        return matched

    # Runtime claims are walked after the allocator snapshot was taken (for
    # example in a periodic capture), so an address could have been freed and
    # reused by a different-sized allocation in the meantime. Require the live
    # tensor's storage span to match the snapshot block's address and requested
    # size (when positive) so a reused smaller buffer never claims a stale larger
    # block and hides its allocation site.
    def _match_runtime_claims(claims: list[tuple[int, int, str]]) -> dict[int, str]:
        matched: dict[int, str] = {}
        for pointer, nbytes, label in claims:
            position = bisect.bisect_right(addresses, pointer) - 1
            if position >= 0:
                address, size, _in_graph, _frames, requested = blocks[position]
                if pointer >= address + size:
                    continue
                if nbytes > 0:
                    if pointer != address:
                        continue
                    if requested != nbytes and size != nbytes:
                        continue
                matched.setdefault(address, label)
        return matched

    claimed_module_addrs = _match_module_claims(module_claims)
    claimed_runtime_addrs = _match_runtime_claims(runtime_claims)
    in_graphs = any(block[2] for block in blocks)
    with_stacks = any(block[3] for block in blocks)
    if (
        not snapshot.supported
        and not claimed_module_addrs
        and not claimed_runtime_addrs
        and not in_graphs
        and not with_stacks
    ):
        return {}, {}

    # Precedence: a claimed module (weights), then the graph pool a block sits
    # in (so graph-pool buffers stay counted in CUDA_GRAPHS), then claimed
    # runtime workspaces / reusable Buffers, then the creation step's tag when
    # the live allocation matches its frozen record (address, requested size,
    # and stack fingerprint).
    totals: dict[str, int] = {UNTAGGED: 0}
    # What is left untagged, by the code that allocated it -- populated for any
    # block carrying a recorded stack (full-mode startup or ``record_stacks``).
    untagged_sites: dict[str, int] = {}
    for address, size, in_graph, frames, requested in blocks:
        label = claimed_module_addrs.get(address)
        if label is None:
            if in_graph:
                label = CUDA_GRAPHS
            else:
                label = (
                    claimed_runtime_addrs.get(address)
                    or snapshot.owner_of(address, requested, frames)
                    or UNTAGGED
                )
        totals[label] = totals.get(label, 0) + size
        if label == UNTAGGED:
            site = site_of(frames)
            if site is not None:
                untagged_sites[site] = untagged_sites.get(site, 0) + size
    return totals, untagged_sites


_frozen: TagSnapshot = TagSnapshot(supported=False)


def set_frozen_map(snapshot: TagSnapshot) -> None:
    """Publish the map captured at the end of the startup window."""
    global _frozen
    _frozen = snapshot


def get_frozen_map() -> TagSnapshot:
    """The published map, or an unsupported one if startup never ran."""
    return _frozen


#: The executor whose startup the process-wide startup records describe.
_startup_executor: object | None = None


def forget_startup_of(token: object) -> None:
    """Drop the startup records if they describe the executor ``token``.

    Called when that executor shuts down, so a later report does not
    describe the startup of an executor that no longer exists. Stack
    recording, which only that executor's startup can have started, stops
    with it.
    """
    global _startup_executor
    if token is None or token is not _startup_executor:
        return
    _startup_executor = None
    stop_stack_recording()
    startup.clear()
    set_frozen_map(TagSnapshot(supported=False))


@contextlib.contextmanager
def startup_window(rank: int | None = None) -> Iterator[bool]:
    """Record tags for the duration of startup, then freeze, stop and report.

    In non-full mode, yields ``False`` and performs no recording; an enclosing
    :func:`triggers.startup_snapshot_window` handles fault-time startup OOM
    capture and publication.

    In full mode, recording stops before the report is built so snapshots do
    not pay for event history. Freezing and reporting run in ``finally`` so an
    unmatched startup failure still publishes a breakdown, except when a
    matching fault-time startup OOM is already queued for publication by
    :func:`triggers.startup_snapshot_window` or a rank-crash watchdog kill is
    pending.
    """
    global _startup_executor, _recording
    if not full_mode(rank):
        yield False
        return
    if providers.unmonitored_executor_current():
        # Startup records -- steps, regions, the warmup baseline and the
        # frozen tags -- are per process. Recording this executor's startup
        # would overwrite those of the executor still serving, whose reports
        # would then compare against the wrong warmup and lose the names of
        # its buffers. ``begin_executor`` has already said so in the log.
        # Steps, regions and the KV sizing plan of this startup must not be
        # written into the running executor's record either.
        with startup.recording_paused():
            yield False
        return

    # A process can build more than one executor in turn; what the previous
    # one recorded would otherwise be reported as this one's.
    startup.clear()
    _startup_executor = providers.current_executor()
    recording = start_tagging_window()
    failed = interrupted = out_of_memory = matched_startup_oom = False
    try:
        yield recording
    except Exception as exc:
        failed = True
        out_of_memory = _is_out_of_memory(exc)
        if out_of_memory:
            # Imported here: ``triggers`` imports ``freeze_tag_map`` from this module.
            from .triggers import has_matching_startup_oom

            matched_startup_oom = has_matching_startup_oom(exc)
        raise
    except BaseException:
        # Ctrl-C or exit: nobody is waiting for a memory report.
        interrupted = True
        raise
    finally:
        kill_pending = failed and _crash_kill_pending()
        snapshot = TagSnapshot(supported=False)
        try:
            if recording and not matched_startup_oom and not kill_pending:
                snapshot = freeze_tag_map()
        except Exception as exc:  # diagnostic boundary: must not replace startup's own error
            logger.warning(
                f"memory monitor: could not read startup tags ({type(exc).__name__}: {exc})"
            )
        finally:
            if recording:
                # Either way the event history ends here. Stack mode keeps
                # only each live block's allocating stack from now on, and
                # only after a completed startup: a failed one has no
                # executor left to stop it.
                if failed or interrupted or not (stacks_enabled() and start_stack_recording()):
                    stop_tagging_window()
                else:
                    _recording = False
        set_frozen_map(snapshot)
        if matched_startup_oom:
            pass  # Enclosing startup_snapshot_window publishes the fault-time OOM report.
        elif kill_pending:
            # The watchdog kills this rank after its grace period; building a
            # report first could use that time up before the error that
            # explains the failure reaches the client.
            logger.warning(
                "memory monitor: startup failed while a rank-crash kill is pending; "
                "the startup breakdown is skipped so the error is delivered first"
            )
        elif not interrupted:
            _log_window_result(rank, failed=failed, out_of_memory=out_of_memory)


def _crash_kill_pending() -> bool:
    # Imported here: the executor package imports this module.
    from ...pyexecutor.hang_detector import rank_crash_kill_pending

    return rank_crash_kill_pending()


def _is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc``, or an exception it was raised from, is a device OOM.

    Uses the same test as the runtime OOM report, so startup and serving
    agree on what counts as running out of device memory.
    """
    # Imported here: ``triggers`` builds reports through ``capture``, which
    # reads this module's tags.
    from .triggers import is_device_oom

    return is_device_oom(exc)


def _log_window_result(
    rank: int | None = None,
    failed: bool = False,
    out_of_memory: bool = False,
) -> None:
    """Emit the startup report once the allocation tags have been frozen."""
    # Imported here: ``triggers`` builds reports through ``capture``, which
    # reads this module's tags.
    from .triggers import report_log_message, report_now

    tag_name = "startup_failed" if failed else "startup_complete"
    headline, suggestion = "", ""
    step = startup.failed_stage() if failed else None
    if step is not None:
        headline = (
            f"STARTUP FAILED while creating: {step.name} "
            f"(free device memory before it: {step.free_before / GIB:.2f} GiB)."
        )
        # A step's tuning advice is about its memory; any other failure
        # (a missing checkpoint key, say) gets none.
        suggestion = (startup.advice_for_stage(step.stage) or "") if out_of_memory else ""
    elif failed:
        headline = "STARTUP FAILED."
    # A completed startup, warmup included, is the baseline later reports
    # compare against: every static allocation exists by now, and warmup
    # has already run the largest shapes, so later growth is the workload's.
    report = report_now(
        tag=tag_name,
        rank=rank,
        record_baseline=not failed,
        headline=headline,
        suggestion=suggestion,
        advise=out_of_memory or not failed,
        startup_steps=True,
        startup_oom=failed and out_of_memory,
    )
    if report is not None:
        log = logger.warning if failed else logger.info
        log(report_log_message(report))
