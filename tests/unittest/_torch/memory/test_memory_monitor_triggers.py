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
"""Trigger points, and the provider registry they depend on.

Without these the monitor is unreachable in practice: the memory sits in the
executor's process while the obvious place to ask for a report is the parent,
where there is nothing to see. A report that never reaches anyone is the same
as no report.
"""

import gc
import os
import stat
import threading

import pytest
import torch
from memory_monitor_test_utils import GIB, MB, FakeKvManager, capture_warnings, kv_stats

from tensorrt_llm._torch.memory.monitor import providers, settings, startup
from tensorrt_llm._torch.memory.monitor.providers import collect_all, register_provider
from tensorrt_llm._torch.memory.monitor.providers.kv_cache import KvCacheProviderV2
from tensorrt_llm._torch.memory.monitor.schema import Category
from tensorrt_llm._torch.memory.monitor.triggers import (
    install_oom_reporter,
    release_oom_reporter,
    report_now,
    suspend_reporting,
)
from tensorrt_llm.logger import logger


@pytest.mark.cpu_only
def test_manager_is_held_weakly():
    """The pool is the largest allocation in the process."""
    manager = FakeKvManager(kv_stats(100, 0, 0))
    provider = KvCacheProviderV2(manager)
    register_provider(provider)
    assert provider.available()

    del manager
    gc.collect()

    # Keeping it alive would stop tens of GiB from ever being released.
    assert not provider.available(), "the monitor must not keep the KV cache manager alive"
    assert provider.collect() == []
    # A dead manager is skipped, not reported as zero.
    assert not [e for e in collect_all() if e.category is Category.KV_CACHE_POOL]


@pytest.mark.cpu_only
def test_reports_only_where_enabled(monkeypatch):
    from tensorrt_llm._torch.memory import monitor

    monkeypatch.delenv("TLLM_MEM_MONITOR", raising=False)
    assert report_now(tag="t", rank=0) is None, "an unforced report needs TLLM_MEM_MONITOR=1"
    monkeypatch.setenv("TLLM_MEM_MONITOR", "0")
    assert report_now(tag="out_of_memory", rank=0, incident="cached") is None, (
        "an unforced OOM report respects mode=off"
    )

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setenv("TLLM_MEM_MONITOR_RANKS", "0")
    monkeypatch.setattr(settings, "current_rank", lambda: 3)
    # Every call site passes no rank; resolving it here is what makes the
    # filter do anything at all.
    assert monitor.full_mode() is False
    assert monitor.full_mode_requested() is True, "the rank-independent check"
    monkeypatch.setattr(settings, "current_rank", lambda: 0)
    assert monitor.full_mode() is True
    # An unknown rank does not silently skip.
    monkeypatch.setattr(settings, "current_rank", lambda: None)
    assert monitor.full_mode() is True


@pytest.mark.cpu_only
def test_rank_filter_is_parsed_strictly(monkeypatch):
    from tensorrt_llm._torch.memory import monitor

    warnings = capture_warnings(monkeypatch)
    for raw, expected, warns in [
        ("0,4", frozenset({0, 4}), False),
        (" 1 , 2 ", frozenset({1, 2}), False),
        ("0-3,8", frozenset({0, 1, 2, 3, 8}), False),
        ("", None, False),
        (" ", None, False),  # blank: unset
        (",", None, True),
        ("garbage", None, True),
        ("0;4", None, True),
        ("3-1", None, True),
        # Bounded: a rank above the maximum, or a huge range, is refused, not expanded.
        (f"{settings.MAX_RANK + 1}", None, True),
        ("0-4294967295", None, True),
        (f"0-{settings.MAX_RANK}", frozenset(range(settings.MAX_RANK + 1)), False),
    ]:
        warnings.clear()
        monkeypatch.setenv("TLLM_MEM_MONITOR_RANKS", raw)
        assert monitor.selected_ranks() == expected, raw
        assert bool(warnings) is warns, f"warning for {raw!r}"
    # A filter that cannot be read selects every rank rather than none, so
    # it never silences out-of-memory reports.
    monkeypatch.setenv("TLLM_MEM_MONITOR_RANKS", ",")
    assert monitor.oom_reports_enabled(rank=7)


@pytest.mark.cpu_only
def test_rank_filter_is_parsed_once_per_value(monkeypatch):
    parsed = []
    real_parse = settings._parse_ranks
    monkeypatch.setattr(settings, "_parse_ranks", lambda raw: parsed.append(raw) or real_parse(raw))
    monkeypatch.setenv(settings.RANK_ENV_VAR, "0-3")
    for _ in range(100):
        settings.rank_selected(2)
    monkeypatch.setenv(settings.RANK_ENV_VAR, "5")
    settings.rank_selected(2)
    assert parsed == ["0-3", "5"]


@pytest.mark.cpu_only
def test_a_rank_filter_outside_the_job_reports_on_every_rank(monkeypatch):
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    monkeypatch.setattr(mod, "_attached", True)
    warnings = capture_warnings(monkeypatch)
    # Rank 8 of an eight-rank job does not exist: every rank would be silent.
    monkeypatch.setenv(settings.RANK_ENV_VAR, "8")
    assert install_oom_reporter(rank=0, device=0, world_size=8) is True
    assert settings.rank_selected(3), "falls back to every rank"
    assert [w for w in warnings if "selects none of this job's ranks 0-7" in w]
    release_oom_reporter()

    # A filter naming one of the job's ranks still applies.
    monkeypatch.setenv(settings.RANK_ENV_VAR, "1,8")
    assert install_oom_reporter(rank=0, device=0, world_size=8) is False
    assert install_oom_reporter(rank=1, device=0, world_size=8) is True


@pytest.mark.cpu_only
def test_settings_are_validated(monkeypatch):
    from tensorrt_llm._torch.memory import monitor
    from tensorrt_llm._torch.memory.monitor import triggers

    warnings = capture_warnings(monkeypatch)
    for raw, expected in [
        ("abc", 60.0),
        ("-1", 60.0),
        ("nan", 60.0),
        ("inf", 60.0),
        ("1e10", 60.0),  # threading.Event.wait would overflow
        ("5", 5.0),
    ]:
        monkeypatch.setenv(triggers.OOM_INTERVAL_VAR, raw)
        assert triggers._oom_interval_s() == expected, raw
    assert len(warnings) == 5, "one warning per invalid value"
    triggers._oom_interval_s()
    assert len(warnings) == 5, "warned once, not on every read"

    for raw, expected in [("", 0.0), ("0", 0.0), ("0.001", 1.0), ("30", 30.0), ("x", 0.0)]:
        monkeypatch.setenv(triggers.PERIODIC_INTERVAL_VAR, raw)
        assert triggers._periodic_interval_s() == expected, raw

    for raw, expected in [("1", True), ("true", True), ("0", False), ("", False), ("maybe", False)]:
        monkeypatch.setenv(monitor.STACKS_ENV_VAR, raw)
        assert monitor.stacks_requested() is expected, raw


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_oom_observer_is_attached_once(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    import tensorrt_llm._torch.memory.monitor.triggers as trig

    monkeypatch.setattr(trig, "_attached", False)
    attaches = []
    monkeypatch.setattr(
        torch._C, "_cuda_attach_out_of_memory_observer", lambda cb: attaches.append(cb)
    )

    assert install_oom_reporter(rank=0) is True
    assert install_oom_reporter(rank=0) is True
    # torch keeps every observer it is handed, so a second attach would
    # print every report twice.
    assert len(attaches) == 1


@pytest.fixture
def armed(monkeypatch):
    """OOM reporting armed on device 3, with reports recorded instead of built."""
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mod, "_armed", mod._Armed(owner=None, rank=None, device=3, hooks=True))
    monkeypatch.setattr(mod, "_device", 3)
    monkeypatch.setattr(mod, "_device_nearly_full", lambda: False)
    emitted = []
    monkeypatch.setattr(mod, "report_now", lambda **kw: emitted.append(kw) or "report")

    def reset():
        monkeypatch.setattr(mod, "_last_report_at", None)
        monkeypatch.setattr(mod, "_last_notice_at", None)
        monkeypatch.setattr(mod, "_overflow_until", 0.0)
        monkeypatch.setattr(mod, "_recent_failures", {})
        mod._recent_captures.clear()
        emitted.clear()

    reset()
    return mod, clock, emitted, reset


_TORCH_OOM = (
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB. GPU 0 has a "
    "total capacity of 80.00 GiB of which 512.00 MiB is free."
)


def _oom(mod):
    mod._on_out_of_memory(0, 1 << 30, 80 << 30, 1 << 29)


@pytest.mark.cpu_only
def test_torch_observer_only_records(armed, monkeypatch):
    mod, clock, emitted, reset = armed

    # A caller that catches the OOM and falls back must not cause a report.
    _oom(mod)
    assert emitted == [], "the observer must not build a report"

    # The error escaping to the executor reports it, with what the observer saw.
    mod.notify_error(_TORCH_OOM)
    assert len(emitted) == 1
    headline = emitted[0]["headline"]
    assert "PyTorch could not allocate 1.00 GiB on device 0" in headline
    assert "device free 512.00 MiB; PyTorch may use up to 80.00 GiB" in headline
    assert "CUDA out of memory" in headline
    assert emitted[0]["device_index"] == 3, "built on the executor's device"

    # A failed allocation long before the error is not linked to it.
    reset()
    _oom(mod)
    clock[0] += 3600.0
    mod.notify_error(_TORCH_OOM)
    assert "could not allocate" not in emitted[0]["headline"]

    # Neither error may consume an ambiguous snapshot, even after the first lookup.
    reset()
    _oom(mod)
    _oom(mod)
    assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is None
    assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is None
    # Repeated identical probes remain ambiguous without hiding a different fatal OOM.
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "memory_allocated", lambda _: pytest.fail("redundant OOM read"))
        _oom(mod)
    mod._on_out_of_memory(0, 2 << 30, 80 << 30, 0)
    assert (
        mod._failed_allocation_of(mod._armed, _TORCH_OOM.replace("1.00 GiB", "2.00 GiB"))
        is not None
    )
    reset()
    _oom(mod)
    mod._on_out_of_memory(0, (1 << 30) + 512, 80 << 30, 0)
    assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is None
    clock[0] += mod._FAILED_ALLOCATION_WINDOW_S + 1
    _oom(mod)
    assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is not None

    # Overflowing the bounded failure buffer withholds attribution until the evicted entry expires.
    reset()
    for i in range(1, mod._MAX_RECENT_FAILURES + 2):
        clock[0] += 1.0
        mod._on_out_of_memory(0, i << 30, 80 << 30, 0)
    ninth = _TORCH_OOM.replace("1.00 GiB", f"{mod._MAX_RECENT_FAILURES + 1}.00 GiB")
    assert mod._failed_allocation_of(mod._armed, ninth) is None
    clock[0] += mod._FAILED_ALLOCATION_WINDOW_S - mod._MAX_RECENT_FAILURES + 1
    assert mod._failed_allocation_of(mod._armed, ninth) is not None

    # Repeated same-key failures spaced under 30 s must not reset the original
    # expiry: once the first entry ages past the window, the next failure captures fresh.
    reset()
    _oom(mod)
    for _ in range(2):
        clock[0] += 12.0
        _oom(mod)
        assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is None
    clock[0] += 12.0  # 36 s since original failure -> expired
    _oom(mod)
    assert mod._failed_allocation_of(mod._armed, _TORCH_OOM) is not None

    # Serving fault-time captures do not let one recovered OOM steal the next
    # escaping OOM's snapshot; they are capped at _MAX_RECENT_FAILURES per 30 s
    # and skipped during the unmatchable portion of a published report's interval.
    seen_snapshots = []

    def _recording_capture(device, size, limit, free, *, rank, snapshot_on_oom, startup=False):
        seen_snapshots.append((size, snapshot_on_oom))
        return mod._FailedAllocation(
            device, size, limit, free, None, None, clock[0], has_capture=snapshot_on_oom
        )

    with monkeypatch.context() as m:
        m.setattr(
            mod,
            "_armed",
            mod._Armed(owner=None, rank=0, device=0, hooks=True, snapshot_on_oom=True),
        )
        m.setattr(mod, "_capture_allocation", _recording_capture)

        # Two distinct sizes 1 s apart both capture (a recovered OOM does not spend the next).
        reset()
        seen_snapshots.clear()
        mod._on_out_of_memory(0, 1 << 30, 80 << 30, 0)
        clock[0] += 1.0
        mod._on_out_of_memory(0, 2 << 30, 80 << 30, 0)
        assert seen_snapshots == [(1 << 30, True), (2 << 30, True)]

        # Nine distinct sizes within 30 s capture the first 8 and skip the 9th;
        # a new size after the 30 s window captures again.
        reset()
        seen_snapshots.clear()
        for i in range(1, mod._MAX_RECENT_FAILURES + 2):
            clock[0] += 1.0
            mod._on_out_of_memory(0, i << 30, 80 << 30, 0)
        assert [flag for _, flag in seen_snapshots] == [True] * mod._MAX_RECENT_FAILURES + [False]
        clock[0] += mod._FAILED_ALLOCATION_WINDOW_S + 1.0
        mod._on_out_of_memory(0, 99 << 30, 80 << 30, 0)
        assert seen_snapshots[-1] == (99 << 30, True)

        # After a published captured report, failures before (interval - 30 s) skip capture
        # (even 8 of them), and one at (interval - 30 s) captures again.
        reset()
        seen_snapshots.clear()
        mod._finish_report_slot(True, True)
        cutoff = mod._oom_interval_s() - mod._FAILED_ALLOCATION_WINDOW_S
        for i in range(1, mod._MAX_RECENT_FAILURES + 1):
            clock[0] += 1.0
            mod._on_out_of_memory(0, i << 30, 80 << 30, 0)
        assert all(not flag for _, flag in seen_snapshots)
        assert not mod._recent_captures
        clock[0] = mod._last_report_at + cutoff
        mod._on_out_of_memory(0, 50 << 30, 80 << 30, 0)
        assert seen_snapshots[-1] == (50 << 30, True)

        # A notice-only report does not suppress the next capture, and uninstall clears the deque.
        reset()
        seen_snapshots.clear()
        mod._finish_report_slot(True, False)
        clock[0] += 1.0
        mod._on_out_of_memory(0, 1 << 30, 80 << 30, 0)
        assert seen_snapshots == [(1 << 30, True)]
        assert len(mod._recent_captures) == 1
        mod.uninstall_oom_reporter()
        assert not mod._recent_captures

    # A formatted explicit-cause traceback naming two retained sizes matches both
    # blocks independently and therefore withholds ambiguous attribution.
    reset()
    monkeypatch.setattr(mod, "_armed", mod._Armed(owner=None, rank=None, device=3, hooks=True))
    _oom(mod)
    mod._on_out_of_memory(0, 2 << 30, 80 << 30, 0)
    chained_tb = (
        f"Traceback (most recent call last):\n{_TORCH_OOM}\n"
        "\nThe above exception was the direct cause of the following exception:\n\n"
        f"Traceback (most recent call last):\n{_TORCH_OOM.replace('1.00 GiB', '2.00 GiB')}"
    )
    assert mod._failed_allocation_of(mod._armed, *mod._allocation_messages(chained_tb)) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("broken", ["is_device_oom", "_failed_allocation_of", "report_now"])
def test_a_failing_report_leaves_a_debug_line_and_never_raises(armed, monkeypatch, broken):
    """A monitor bug must not add an error to an OOM, nor turn reports off without a trace."""
    mod, _, emitted, _ = armed

    def fail(*args, **kwargs):
        raise ValueError("monitor bug")

    monkeypatch.setattr(mod, broken, fail)
    debug = []
    monkeypatch.setattr(mod.logger, "debug", debug.append)
    monkeypatch.setattr(mod.logger, "error", lambda message: None)

    mod.notify_error(_TORCH_OOM)

    assert emitted == []
    assert [line for line in debug if "ValueError: monitor bug" in line], debug


@pytest.mark.cpu_only
def test_only_the_failed_allocation_the_error_names_is_in_the_headline(armed):
    mod, _, emitted, reset = armed

    # A caller recovered from a PyTorch OOM; then a native allocation fails.
    _oom(mod)
    mod.notify_error("[TensorRT-LLM][ERROR] CUBLAS_STATUS_ALLOC_FAILED")
    headline = emitted[0]["headline"]
    assert headline == "OUT OF MEMORY: [TensorRT-LLM][ERROR] CUBLAS_STATUS_ALLOC_FAILED"

    for other in (
        _TORCH_OOM.replace("1.00 GiB", "2.00 GiB"),  # another size
        _TORCH_OOM.replace("GPU 0", "GPU 1"),  # another device
    ):
        reset()
        _oom(mod)
        mod.notify_error(other)
        assert "could not allocate" not in emitted[0]["headline"], other

    # PyTorch rounds the size to two decimals of the unit it prints.
    reset()
    mod._on_out_of_memory(0, (1 << 30) + (4 << 20), 80 << 30, 1 << 29)
    mod.notify_error(_TORCH_OOM)
    assert "PyTorch could not allocate 1.00 GiB on device 0" in emitted[0]["headline"]


@pytest.mark.cpu_only
def test_the_headline_reads_like_pytorchs_own_message(armed):
    """A full device failing a small request is the most common real OOM."""
    mod, _, emitted, reset = armed

    mod._on_out_of_memory(0, 20 << 20, 80 << 30, 3 << 20)
    mod.notify_error("CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total")
    assert (
        "PyTorch could not allocate 20.00 MiB on device 0 (device free 3.00 MiB; "
        "PyTorch may use up to 80.00 GiB" in emitted[0]["headline"]
    )
    reset()
    mod._on_out_of_memory(0, 512, 80 << 30, 0)
    mod.notify_error("CUDA out of memory. Tried to allocate 512 bytes. GPU 0 has a total")
    assert (
        "could not allocate 512 bytes on device 0 (device free 0 bytes" in (emitted[0]["headline"])
    )

    # An error logged as a whole traceback is headed by the exception, its last line.
    reset()
    mod.notify_error(
        "Traceback (most recent call last):\n"
        '  File "worker.py", line 723, in run\n'
        "    step()\n"
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0\n"
    )
    assert emitted[0]["headline"] == (
        "OUT OF MEMORY: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
        "GPU 0"
    )


@pytest.mark.cpu_only
def test_oom_reports_are_rate_limited(armed, monkeypatch):
    mod, clock, emitted, reset = armed

    for _ in range(5):
        mod.notify_error(_TORCH_OOM)
        clock[0] += 1.0
    # A retry loop must not bury the first report under identical copies.
    assert len(emitted) == 1, "repeated OOMs within the interval"

    mod._report_oom("matched", armed=mod._armed, incident="retained snapshot", has_capture=True)
    assert emitted[-1]["incident"] == "retained snapshot", "a notice must not delay a capture"

    reset()
    mod._report_oom("matched", armed=mod._armed, incident="first capture", has_capture=True)
    mod._report_oom("matched", armed=mod._armed, incident="second capture", has_capture=True)
    assert len(emitted) == 1, "a capture within the interval"
    mod.notify_error(_TORCH_OOM)
    assert len(emitted) == 1, "a notice after a produced capture"

    reset()
    monkeypatch.setattr(mod, "_report_in_flight", True)
    mod._report_oom("matched", armed=mod._armed, incident="in flight", has_capture=True)
    assert emitted == [], "a capture while a report is in flight"
    monkeypatch.setattr(mod, "_report_in_flight", False)

    # A once-per-process budget would leave an OOM hours into serving
    # unreported because something earlier used it up.
    reset()
    mod.notify_error(_TORCH_OOM)
    clock[0] += 3600.0
    mod.notify_error(_TORCH_OOM)
    assert len(emitted) == 2, "a later OOM"

    reset()
    monkeypatch.setenv("TLLM_MEM_MONITOR_OOM_INTERVAL", "0")
    for _ in range(3):
        mod.notify_error(_TORCH_OOM)
    assert len(emitted) == 3, "a configured interval of 0"

    # A report that could not be built does not use up the interval.
    reset()
    monkeypatch.delenv("TLLM_MEM_MONITOR_OOM_INTERVAL")
    failed = []
    monkeypatch.setattr(mod, "report_now", lambda **kw: failed.append(kw) and None)
    mod.notify_error(_TORCH_OOM)
    monkeypatch.setattr(mod, "report_now", lambda **kw: emitted.append(kw) or "report")
    mod.notify_error(_TORCH_OOM)
    assert len(failed) == 1 and len(emitted) == 1, "the slot after a failed report"


_NCCL_CUDA_ERROR = (
    "Failed, NCCL error /src/cpp/tensorrt_llm/common/opUtils.cpp:212 "
    "'unhandled cuda error (run with NCCL_DEBUG=INFO for details)'"
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "message",
    [
        "[TensorRT-LLM][ERROR] CUDA runtime error in cudaMallocAsync: out of memory",
        "cudaErrorMemoryAllocation",
        "CUDA driver error: CUDA_ERROR_OUT_OF_MEMORY",
        _TORCH_OOM,
        "[TensorRT-LLM][ERROR] CUBLAS_STATUS_ALLOC_FAILED",
        "Failed to create cublas handle. Status: 3, Context: 0x5a1, Free Memory: 12 MB "
        "(0.0%), Total: 81559 MB. Consider reducing kv_cache_config.free_gpu_memory_fraction.",
    ],
)
def test_device_out_of_memory_messages_are_reported(armed, message):
    mod, _, emitted, _ = armed
    mod.notify_error(message)
    assert len(emitted) == 1 and emitted[0]["headline"].startswith("OUT OF MEMORY: ")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "message",
    [
        "Encountered an error in decode: index out of range",
        "error",
        "",
        None,
        "Failed to create cublas handle. Status: 1, Context: 0x5a1, Free Memory: 40000 MB",
        # Host memory, not the GPU's.
        "cuMemHostRegister failed: out of memory",
        "HostOOMError: Host out of memory",
        "[TensorRT-LLM][ERROR] CUDA runtime error in cudaHostRegister(ptr, size, "
        "cudaHostRegisterDefault): out of memory",
        "mmap failed: Cannot allocate memory",
    ],
)
def test_other_errors_and_host_memory_are_not_reported(armed, message):
    mod, _, emitted, _ = armed
    mod.notify_error(message)
    assert emitted == []


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "message",
    [
        # PyTorch's pinned host allocator and a raw cudaMalloc alike.
        "CUDA error: out of memory",
        # The KV cache manager's CuOOMError, for any CUDA_ERROR_OUT_OF_MEMORY.
        "tensorrt_llm.runtime.kv_cache_manager_v2.CuOOMError: CUDA out of memory",
        _NCCL_CUDA_ERROR,
    ],
)
def test_a_failure_that_names_no_memory_is_a_gpu_oom_only_on_a_full_device(
    armed, monkeypatch, message
):
    mod, _, emitted, reset = armed
    mod.notify_error(message)
    assert emitted == [], "plenty of device memory free: not the GPU's"
    reset()
    monkeypatch.setattr(mod, "_device_nearly_full", lambda: True)
    mod.notify_error(message)
    assert len(emitted) == 1, "the device is nearly full"


class _PinnedAllocationError(RuntimeError):
    """Shaped like ``torch.AcceleratorError`` for a failed ``cudaHostAlloc``."""

    __module__ = "torch"
    error_code = 2


_PinnedAllocationError.__name__ = "AcceleratorError"


class HostOOMError(RuntimeError):
    """Named like the KV cache manager's host-memory error."""


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "error, reported",
    [
        # The type decides where it can: PyTorch raises OutOfMemoryError only
        # from its device allocators, whatever the message says.
        (torch.OutOfMemoryError("CUDA error: out of memory"), True),
        (_PinnedAllocationError("CUDA error: out of memory"), False),
        (HostOOMError("cuMemHostRegister failed: out of memory"), False),
        (MemoryError(), False),
        (ValueError("index out of range"), False),
    ],
)
def test_an_exception_is_classified_by_its_type(armed, error, reported):
    mod, _, emitted, _ = armed
    mod.notify_error(error=error)
    assert bool(emitted) is reported


@pytest.mark.cpu_only
def test_an_exception_is_classified_along_its_cause_chain(armed):
    mod, _, emitted, _ = armed
    try:
        try:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0")
        except torch.OutOfMemoryError as inner:
            raise RuntimeError("Executor step failed") from inner
    except RuntimeError as outer:
        mod.notify_error(str(outer), error=outer)
    assert len(emitted) == 1
    assert emitted[0]["headline"] == "OUT OF MEMORY: Executor step failed"


@pytest.mark.cpu_only
def test_another_executors_error_is_not_reported(armed, monkeypatch):
    mod, _, emitted, _ = armed
    mine, other = object(), object()
    monkeypatch.setattr(mod, "_armed", mod._Armed(owner=mine, rank=None, device=3, hooks=False))
    mod.notify_error(_TORCH_OOM, owner=other)
    assert emitted == [], "reports describe the armed executor"
    mod.notify_error(_TORCH_OOM, owner=mine)
    assert len(emitted) == 1


@pytest.mark.cpu_only
def test_oom_handlers_never_get_in_the_way(armed, monkeypatch):
    mod, _, emitted, _ = armed
    armed_state = mod._armed

    # torch cannot detach an observer, so the callback stays attached
    # and must simply do nothing once uninstalled.
    monkeypatch.setattr(mod, "_armed", None)
    _oom(mod)
    mod.notify_error(_TORCH_OOM)
    assert emitted == [] and not mod._recent_failures, "inert when not armed"

    monkeypatch.setattr(mod, "_armed", armed_state)
    with suspend_reporting():
        _oom(mod)
        mod.notify_error(_TORCH_OOM)
    assert emitted == [] and not mod._recent_failures, "inert while suspended"

    def explode(**kwargs):
        raise RuntimeError("reporting failed")

    monkeypatch.setattr(mod, "report_now", explode)
    # Raising here would replace an out-of-memory error, which the user
    # needs to see, with a diagnostic's own failure.
    _oom(mod)
    mod.notify_error(_TORCH_OOM)


@pytest.mark.cpu_only
def test_oom_report_is_visible_at_the_default_log_level(armed, monkeypatch):
    import logging

    from tensorrt_llm.logger import logger

    mod, _, _, _ = armed
    monkeypatch.setattr(mod, "report_now", lambda **kw: "OOM REPORT BODY")
    records = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Collect()
    level = logger.level
    logger._logger.addHandler(handler)
    logger.set_level("error")
    try:
        mod.notify_error(_TORCH_OOM)
    finally:
        logger.set_level(level)
        logger._logger.removeHandler(handler)
    assert any(
        r.levelno >= logging.ERROR and "OOM REPORT BODY" in r.getMessage() for r in records
    ), "the report must pass the default 'error' level"


@pytest.mark.cpu_only
def test_report_files_have_safe_names(monkeypatch, tmp_path):
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    monkeypatch.setenv(mod.DIR_VAR, str(tmp_path))
    path = mod._save("text", "warmup/before_warmup", rank=1)
    assert path is not None and os.path.dirname(path) == str(tmp_path)
    assert path.endswith("_warmup_before_warmup.log")
    assert "Z-" in os.path.basename(path), "named in UTC"


@pytest.mark.cpu_only
def test_report_files_are_private_and_periodic_ones_are_capped(monkeypatch, tmp_path):
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    directory = tmp_path / "reports"
    monkeypatch.setenv(mod.DIR_VAR, str(directory))
    monkeypatch.setattr(mod, "MAX_PERIODIC_FILES", 3)
    monkeypatch.setattr(mod, "_periodic_files", {})
    path = mod._save("text", "out_of_memory", rank=0)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700, "only the owner may list it"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600, "only the owner may read it"

    periodic = [mod._save({"sequence": i}, "periodic", rank=0) for i in range(5)]
    mod._save({"rank": 1}, "periodic", rank=1)
    kept = sorted(p.name for p in directory.glob("memory_rank0_*_periodic.jsonl"))
    assert kept == sorted(os.path.basename(p) for p in periodic[-3:]), "the newest three"
    assert len(list(directory.glob("memory_rank1_*"))) == 1, "another rank's are its own"
    assert os.path.exists(path), "reports other than periodic ones are kept"


@pytest.mark.cpu_only
def test_periodic_files_are_kept_in_the_order_they_were_written(monkeypatch, tmp_path):
    """The clock going back, as in the hour a daylight-saving change repeats."""
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    monkeypatch.setenv(mod.DIR_VAR, str(tmp_path))
    monkeypatch.setattr(mod, "MAX_PERIODIC_FILES", 3)
    monkeypatch.setattr(mod, "_periodic_files", {})
    hours = iter(["02", "02", "02", "01", "01", "01"])

    def strftime(fmt, *args):
        return f"20261101T{next(hours)}0000Z"

    monkeypatch.setattr(mod.time, "strftime", strftime)
    written = [mod._save({"sequence": i}, "periodic", rank=0) for i in range(6)]
    kept = {p.name for p in tmp_path.glob("*_periodic.jsonl")}
    assert kept == {os.path.basename(p) for p in written[-3:]}, "the newest three written"


@pytest.mark.cpu_only
def test_an_unwritable_report_directory_warns_once_and_never_raises(monkeypatch, tmp_path):
    import tensorrt_llm._torch.memory.monitor.triggers as mod
    from tensorrt_llm.llmapi import MemoryMonitorConfig

    warnings = capture_warnings(monkeypatch)
    # A NUL byte from a YAML or Python config raises ValueError, not OSError.
    settings.configure(MemoryMonitorConfig(report_dir=f"{tmp_path}/bad\0dir"))
    assert mod._save("text", "startup", rank=0) is None
    assert mod._save("text", "startup", rank=0) is None
    settings.reset()
    monkeypatch.setenv(mod.DIR_VAR, str(tmp_path))
    assert mod._save({"bad": object()}, "periodic", rank=0) is None
    assert not list(tmp_path.iterdir())
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv(mod.DIR_VAR, str(blocker / "sub"))
    assert mod._save("text", "startup", rank=0) is None
    assert len(warnings) == 3 and all("cannot be written to" in w for w in warnings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_report_now(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.delenv("TLLM_MEM_MONITOR_RANKS", raising=False)
    text = report_now(tag="unit", rank=0)
    assert text is not None and "memory monitor" in text

    monkeypatch.setattr(settings, "current_rank", lambda: 5)
    text = report_now(tag="unit")
    assert "rank=5" in text, "interleaved multi-rank logs must be separable"

    class _Boom:
        name = "boom"
        category = Category.KV_CACHE_POOL

        def available(self):
            return True

        def collect(self):
            raise RuntimeError("provider exploded")

    register_provider(_Boom())
    assert report_now(tag="unit", rank=0) is not None, "a broken provider broke the report"


@pytest.mark.cpu_only
def test_failed_startup_is_labelled(monkeypatch):
    import contextlib

    import tensorrt_llm._torch.memory.monitor.triggers as mod
    from tensorrt_llm._torch.memory.monitor import tagging

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setattr(tagging, "tagging_supported", lambda: False)
    monkeypatch.setattr(mod, "_attached", True)

    real_report_now = mod.report_now
    reports = []
    monkeypatch.setattr(mod, "report_now", lambda **kw: reports.append(kw) or "report")

    with pytest.raises(torch.OutOfMemoryError):
        with tagging.startup_window():
            raise torch.OutOfMemoryError("loading weights")
    # An unhandled OOM during load is the startup failure people most
    # need a breakdown for, so it is reported, and named for what it is.
    assert [r["tag"] for r in reports] == ["startup_failed"]

    # Direct _capture_allocation startup path: names the caller via observer stack
    # and reports per-site largest block.
    def _synthetic_warmup_caller():
        return mod._capture_allocation(
            0, 20 * MB, 80 * GIB, 4 * MB, rank=0, snapshot_on_oom=True, startup=True
        )

    with monkeypatch.context() as m:
        import sys

        m.setattr(sys, "tracebacklimit", 0, raising=False)
        m.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
        m.setattr(torch.cuda, "memory_allocated", lambda _d: 40 * MB)
        m.setattr(torch.cuda, "memory_reserved", lambda _d: 64 * MB)
        m.setattr(
            torch.cuda.memory,
            "_snapshot",
            lambda: {
                "segments": [
                    {
                        "device": 0,
                        "total_size": 64 * MB,
                        "blocks": [
                            {
                                "state": "active_allocated",
                                "size": 30 * MB,
                                "frames": [
                                    {
                                        "filename": "/repo/tensorrt_llm/_torch/autotuner.py",
                                        "name": "profile",
                                    }
                                ],
                            },
                            {
                                "state": "active_allocated",
                                "size": 10 * MB,
                                "frames": [
                                    {
                                        "filename": "/repo/tensorrt_llm/_torch/autotuner.py",
                                        "name": "profile",
                                    }
                                ],
                            },
                        ],
                    }
                ],
                "device_traces": [],
            },
        )
        m.setattr(mod, "capture", lambda **kw: None)
        captured = _synthetic_warmup_caller()
    assert "_synthetic_warmup_caller" in captured.site
    assert "Failed allocation site:" not in captured.snapshot_summary
    assert "(largest block 30.00 MiB)" in captured.snapshot_summary

    # Startup snapshot matching: full mode, default mode, recovered probe,
    # repeated same-size reuse, cross-size ambiguity, expiry, worker-thread
    # foreign OOM withholding, watchdog kill interaction, and opt-out.
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])

    # Repeated same-size startup failure must report the second caller's site
    # (not the earlier recovered probe's site) and print the banner once.
    def _first_site():
        mod._on_out_of_memory(0, 20 * MB, 80 * GIB, 8 * MB)

    def _second_site():
        mod._on_out_of_memory(0, 20 * MB, 80 * GIB, 4 * MB)

    rendered_texts = []
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
        m.setattr(torch.cuda, "memory_allocated", lambda _d: 40 * MB)
        m.setattr(torch.cuda, "memory_reserved", lambda _d: 64 * MB)
        m.setattr(
            torch.cuda.memory,
            "_snapshot",
            lambda: {
                "segments": [{"device": 0, "total_size": 64 * MB, "blocks": []}],
                "device_traces": [],
            },
        )
        m.setattr(mod, "capture", lambda **kw: kw["headline"])
        m.setattr(
            mod,
            "render_capture",
            lambda headline: (
                "=== TensorRT-LLM GPU memory monitor: out_of_memory ===\n  " + headline
            ),
        )
        m.setattr(
            mod,
            "report_now",
            lambda **kw: rendered_texts.append(real_report_now(**kw)) or rendered_texts[-1],
        )
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                _first_site()
                clock[0] += 5.0
                _second_site()
                raise torch.OutOfMemoryError(
                    "CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total"
                )
    assert len(rendered_texts) == 1
    assert "_second_site" in rendered_texts[0] and "_first_site" not in rendered_texts[0]
    assert "taken 5.0s earlier" in rendered_texts[0]
    assert rendered_texts[0].count("=== TensorRT-LLM GPU memory monitor: out_of_memory ===") == 1

    capture_calls = []

    def _stub_capture(device, size, limit, free, *, rank, snapshot_on_oom, startup=False):
        capture_calls.append((device, size, snapshot_on_oom))
        return mod._FailedAllocation(
            device=device,
            requested_bytes=size,
            pytorch_limit=limit,
            device_free=free,
            live_bytes=40 * MB,
            reserved_bytes=64 * MB,
            at=clock[0],
            snapshot_summary=f"snap-{len(capture_calls)}" if snapshot_on_oom else "",
            has_capture=snapshot_on_oom,
        )

    monkeypatch.setattr(mod, "_capture_allocation", _stub_capture)

    # Full-mode matched startup OOM includes stage lines and skips startup_failed.
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            startup.set_stage_advice({"model": "Model", "kv_cache": "KV cache"}, {})
            startup.record_stage("model", 80 * GIB, 70 * GIB)
            startup.record_stage("kv_cache", 70 * GIB, None)
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert [r["tag"] for r in reports] == ["out_of_memory"]
    assert "STARTUP OUT OF MEMORY:" in reports[0]["headline"]
    assert "Startup stage boundary measurements:" in reports[0]["incident"]
    assert "Model" in reports[0]["incident"] and "FAILED      KV cache" in reports[0]["incident"]

    # Full-mode decision is cached once per escaping error: advancing the clock past
    # the match window during startup_window cleanup still publishes the matched report.
    with monkeypatch.context() as m:
        m.setattr(tagging, "start_tagging_window", lambda: True)
        m.setattr(
            tagging,
            "stop_tagging_window",
            lambda: clock.__setitem__(0, clock[0] + mod._FAILED_ALLOCATION_WINDOW_S + 5.0),
        )
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert [r["tag"] for r in reports] == ["out_of_memory"]

    # If publishing a matched startup OOM fails, a warning and fallback headline/snapshot
    # are still logged rather than silently dropping the report.
    with monkeypatch.context() as m:
        warns, errs = [], []
        m.setattr(mod.logger, "warning", warns.append)
        m.setattr(mod.logger, "error", errs.append)
        m.setattr(mod, "report_now", lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert any("could not publish matched startup OOM report" in w for w in warns), warns
        assert any("STARTUP OUT OF MEMORY:" in e for e in errs), errs

    # Pending watchdog kill: matched startup OOM still publishes; unmatched
    # full-mode failure skips freeze_tag_map and breakdown.
    with monkeypatch.context() as m:
        freeze_calls = []
        m.setattr(tagging, "_crash_kill_pending", lambda: True)
        m.setattr(tagging, "start_tagging_window", lambda: True)
        m.setattr(tagging, "stop_tagging_window", lambda: None)
        m.setattr(tagging, "freeze_tag_map", lambda *a, **k: freeze_calls.append(1))
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert [r["tag"] for r in reports] == ["out_of_memory"] and freeze_calls == []
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                raise torch.OutOfMemoryError("unmatched")
        assert reports == [] and freeze_calls == []

    # Failed allocator snapshot (has_capture=False) must neither be cached as reusable
    # nor suppress full mode's startup_failed fallback when no watchdog kill is pending.
    with monkeypatch.context() as m:
        attempts = [0]

        def _flaky_capture(device, size, limit, free, *, rank, snapshot_on_oom, startup=False):
            attempts[0] += 1
            ok = attempts[0] > 1 and snapshot_on_oom
            return mod._FailedAllocation(
                device=device,
                requested_bytes=size,
                pytorch_limit=limit,
                device_free=free,
                live_bytes=40 * MB,
                reserved_bytes=64 * MB,
                at=clock[0],
                snapshot_summary="ok-snap" if ok else "Fault-time memory capture incomplete.",
                has_capture=ok,
            )

        m.setattr(mod, "_capture_allocation", _flaky_capture)
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert [r["tag"] for r in reports] == ["startup_failed"]

        # Same-key retry after an incomplete capture takes a fresh snapshot and succeeds.
        attempts[0] = 0
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                clock[0] += 5.0
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 128 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert attempts[0] == 2
        assert [r["tag"] for r in reports] == ["out_of_memory"]
        assert reports[0]["incident"].startswith("ok-snap")

    # Default oom mode: recovered probe is silent; repeated same-size reuses cached
    # snapshot with second failure's counters; foreign thread OOM withholds; expiry
    # and opt-out withhold.
    monkeypatch.setenv("TLLM_MEM_MONITOR", "oom")
    reports.clear()
    with mod.startup_snapshot_window(), tagging.startup_window():
        mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
    assert reports == [], "recovered probe"

    capture_calls.clear()
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            clock[0] += 5.0
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 128 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert [c[2] for c in capture_calls] == [True, False], "repeat reuses snapshot"
    assert [r["tag"] for r in reports] == ["out_of_memory"]
    assert "device free 128.00 MiB" in reports[0]["headline"]
    assert "taken 5.0s earlier" in reports[0]["headline"]

    # Foreign worker-thread OOM of the same rounded size withholds publication
    # whether it happened before or after the construction-thread probe.
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            clock[0] += 1.0
            worker = threading.Thread(
                target=mod._on_out_of_memory, args=(0, 1 << 30, 80 * GIB, 64 * MB)
            )
            worker.start()
            worker.join()
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], "worker-thread OOM after probe must not publish construction-thread probe"

    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            worker = threading.Thread(
                target=mod._on_out_of_memory, args=(0, 1 << 30, 80 * GIB, 64 * MB)
            )
            worker.start()
            worker.join()
            clock[0] += 1.0
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], (
        "worker-thread OOM before probe must not publish construction-thread probe"
    )

    # Startup captures are bounded to _MAX_RECENT_FAILURES per 30 s, recent is capped,
    # and evicting an older entry sets overflow_until so match() withholds until it expires.
    capture_calls.clear()
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window():
            win = mod._startup_thread.window
            for i in range(1, mod._MAX_RECENT_FAILURES + 2):
                clock[0] += 1.0
                mod._on_out_of_memory(0, i << 30, 80 * GIB, 512 * MB)
            assert len(win.recent) == mod._MAX_RECENT_FAILURES
            assert win.overflow_until > clock[0]
            # Even a matching failure after overflow is withheld while overflow_until holds.
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], "eviction from recent pauses matching until overflow_until expires"
    assert [c[2] for c in capture_calls[: mod._MAX_RECENT_FAILURES + 1]] == [
        True
    ] * mod._MAX_RECENT_FAILURES + [False]

    # A reused cached snapshot is still checked against its original taken_at timestamp,
    # so a reuse at t=28 followed by an escape at t=31 (>30s since taken_at) is withheld.
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            clock[0] += 28.0
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 128 * MB)
            clock[0] += 3.0  # 3s since second failure, but 31s since cached snapshot
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], "expired cached snapshot must not be published after reuse"

    # report_startup_oom sets _reporting.active while publishing so logging cannot re-enter,
    # and tolerates a failing render_stage_lines by omitting stage lines instead of aborting.
    reporting_flags = []
    with monkeypatch.context() as m:
        m.setenv("TLLM_MEM_MONITOR", "1")
        m.setattr(
            mod.startup_state,
            "render_stage_lines",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("stage fmt error")),
        )
        m.setattr(
            mod,
            "report_now",
            lambda **kw: reporting_flags.append(getattr(mod._reporting, "active", False)) or "ok",
        )
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reporting_flags == [True] and not getattr(mod._reporting, "active", False)

    # A foreign thread OOM while a startup window is open still records into _recent_failures
    # when an armed serving executor is active and unsuspended, deduplicates by (device, size),
    # and caps self.foreign to _MAX_RECENT_FAILURES.
    with monkeypatch.context() as m:
        m.setattr(mod, "_armed", mod._Armed(owner=None, rank=0, device=0, hooks=True))
        m.setattr(mod, "_suspended", 0)
        m.setattr(mod, "_recent_failures", {})
        with mod.startup_snapshot_window():
            win = mod._startup_thread.window
            for _ in range(5):
                worker = threading.Thread(
                    target=mod._on_out_of_memory, args=(0, 1 << 30, 80 * GIB, 64 * MB)
                )
                worker.start()
                worker.join()
            assert (0, 1 << 30) in mod._recent_failures
            assert len(win.foreign) == 1
            for i in range(1, mod._MAX_RECENT_FAILURES + 3):
                win.record_foreign(0, i << 30)
            assert len(win.foreign) == mod._MAX_RECENT_FAILURES
            assert win.foreign_overflow_until > clock[0]

    # startup_snapshot_window is a no-op for an unmonitored executor and does not overwrite
    # _active_startup.
    with mod.startup_snapshot_window(rank=0):
        outer_active = mod._active_startup
        with monkeypatch.context() as m:
            m.setattr(mod.providers, "unmonitored_executor_current", lambda: True)
            with mod.startup_snapshot_window(rank=1):
                assert mod._active_startup is outer_active

    # Nested startup_snapshot_window restores outer thread/active state, and rank filter applies.
    with mod.startup_snapshot_window(rank=0):
        outer_win = mod._startup_thread.window
        with mod.startup_snapshot_window(rank=1):
            inner_win = mod._startup_thread.window
            assert inner_win is not outer_win and mod._active_startup is inner_win
        assert mod._startup_thread.window is outer_win and mod._active_startup is outer_win
    assert getattr(mod._startup_thread, "window", None) is None and mod._active_startup is None

    with monkeypatch.context() as m:
        m.setenv("TLLM_MEM_MONITOR_RANKS", "1")
        with mod.startup_snapshot_window(rank=0):
            assert getattr(mod._startup_thread, "window", None) is None
        with mod.startup_snapshot_window(rank=1):
            assert getattr(mod._startup_thread, "window", None) is not None

    # An incomplete capture (has_capture=False) returns False from report_startup_oom
    # without publishing a full report, logs the matched headline at error level so
    # default mode still names the allocation/site (while full mode keeps its
    # startup_failed breakdown), does not burn the capture budget, and preserves
    # original taken_at on same-key retries.
    with monkeypatch.context() as m:
        m.setattr(
            mod,
            "_capture_allocation",
            lambda device, size, limit, free, *, rank, snapshot_on_oom, startup=False: (
                mod._FailedAllocation(
                    device,
                    size,
                    limit,
                    free,
                    40 * MB,
                    64 * MB,
                    clock[0],
                    snapshot_summary="Fault-time memory capture incomplete.",
                    has_capture=False,
                    site="tensorrt_llm/_torch/autotuner.py:42 in profile",
                )
            ),
        )
        # Default oom mode (active since line 1046): matched has_capture=False returns
        # False without publishing a full report, still logs the headline at error level,
        # does not burn the capture budget, and preserves original taken_at on retries.
        error_logs = []
        m.setattr(mod.logger, "error", lambda msg, *_a, **_kw: error_logs.append(str(msg)))
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                win = mod._startup_thread.window
                t0 = clock[0]
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                assert len(win.captures) == 0, "failed capture must not burn startup budget"
                clock[0] += 10.0
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                assert win.recent[(0, 1 << 30)][1] == t0, (
                    "failed retry must keep original taken_at so competitors still expire"
                )
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert reports == []
        assert any(
            "STARTUP OUT OF MEMORY: PyTorch could not allocate 1.00 GiB on device 0" in line
            and "autotuner.py:42" in line
            for line in error_logs
        ), error_logs

        # In full mode, the same matched has_capture=False failure still emits
        # startup_failed AND logs the headline at error level.
        m.setenv("TLLM_MEM_MONITOR", "1")
        error_logs.clear()
        reports.clear()
        with pytest.raises(torch.OutOfMemoryError):
            with mod.startup_snapshot_window(), tagging.startup_window():
                mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
                raise torch.OutOfMemoryError(_TORCH_OOM)
        assert [r["tag"] for r in reports] == ["startup_failed"]
        assert any(
            "STARTUP OUT OF MEMORY: PyTorch could not allocate 1.00 GiB on device 0" in line
            and "autotuner.py:42" in line
            for line in error_logs
        ), error_logs

        # Serving path also rolls back _recent_captures on has_capture=False.
        m.setattr(mod, "_armed", mod._Armed(owner=None, rank=0, device=0, hooks=True))
        m.setattr(mod, "_suspended", 0)
        m.setattr(mod, "_recent_failures", {})
        m.setattr(mod, "_recent_captures", mod.collections.deque())
        mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
        assert len(mod._recent_captures) == 0

    # report_now(tag="out_of_memory") with empty incident in default oom mode and force=False
    # passes force=True to capture() with post_note joined by "\n" (not "\n  "), and if
    # capture() raises it still falls through to the unavailable-notice fallback with headline.
    with monkeypatch.context() as m:
        seen_kw = []
        m.setattr(mod, "capture", lambda **kw: seen_kw.append(kw) or None)
        real_report_now(tag="out_of_memory", rank=0, headline="OOM", save=False)
        assert [k["force"] for k in seen_kw] == [True]
        assert seen_kw[0]["headline"].startswith("OOM\nNo matching fault-time")

        m.setattr(
            mod, "capture", lambda **kw: (_ for _ in ()).throw(RuntimeError("nvml read failed"))
        )
        fallback = real_report_now(tag="out_of_memory", rank=0, headline="NATIVE OOM", save=False)
        assert fallback is not None and "NATIVE OOM" in fallback
        assert "No matching fault-time memory snapshot available." in fallback

    # Cross-size ambiguity withholds while the competitor is fresh (t=29),
    # and ignores it once the competitor expires past the 30s cutoff (t=31).
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, (1 << 30) + 512, 80 * GIB, 512 * MB)
            clock[0] += 29.0
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], "ambiguous rounded sizes while competitor is fresh"

    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, (1 << 30) + 512, 80 * GIB, 512 * MB)
            clock[0] += 29.0
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            clock[0] += 2.0  # t=31: competitor expired, candidate is 2s old
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert [r["tag"] for r in reports] == ["out_of_memory"]

    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            clock[0] += mod._FAILED_ALLOCATION_WINDOW_S + 1.0
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [], "expired startup capture"

    # TLLM_MEM_MONITOR_OOM_SNAPSHOT=0 disables startup snapshot capture altogether.
    monkeypatch.setenv("TLLM_MEM_MONITOR_OOM_SNAPSHOT", "0")
    capture_calls.clear()
    reports.clear()
    with pytest.raises(torch.OutOfMemoryError):
        with mod.startup_snapshot_window(), tagging.startup_window():
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 512 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
    assert reports == [] and capture_calls == []


@pytest.mark.cpu_only
def test_the_monitor_follows_one_executor_per_process(monkeypatch):
    import tensorrt_llm._torch.memory.monitor.triggers as trig
    from tensorrt_llm.llmapi import MemoryMonitorConfig

    monkeypatch.setattr(trig, "_attached", True)
    warnings = capture_warnings(monkeypatch)
    settings.configure(MemoryMonitorConfig(mode="full", periodic_report_interval_s=60))
    first = providers.begin_executor()
    assert providers.executor_monitored(first)
    first_manager = FakeKvManager(kv_stats(100, 0, 0))
    register_provider(KvCacheProviderV2(first_manager, role="first"))
    assert install_oom_reporter(rank=0, device=1, owner=first)
    periodic = trig._periodic

    # A second LLM in the same process, with the default configuration.
    settings.configure(MemoryMonitorConfig(mode="off"))
    second = providers.begin_executor()
    assert not providers.executor_monitored(second)
    assert [w for w in warnings if "this executor is not" in w]
    assert settings.mode() == "full", "the monitored executor's settings stay"
    manager = FakeKvManager(kv_stats(200, 0, 0))
    register_provider(KvCacheProviderV2(manager, role="second"))
    assert [p.name for _, p in providers._registered] == ["kv_cache.first"], (
        "no providers of its own"
    )
    with suspend_reporting():
        assert trig._suspended == 0, "building it does not silence the serving executor"
    assert install_oom_reporter(rank=0, device=2, owner=second) is False
    assert trig._device == 1 and trig._periodic is periodic, "reports describe the first"

    # The unmonitored executor shuts down first: nothing changes.
    providers.end_executor(second)
    assert trig._armed is not None and trig._armed.owner is first
    # The monitored one shuts down: the slot is free for the next executor.
    providers.end_executor(first)
    assert trig._armed is None and trig._periodic is None and not providers._registered
    settings.configure(None)
    assert settings.mode() == "oom", "the next executor's configuration applies"
    third = providers.begin_executor()
    assert providers.executor_monitored(third)
    providers.end_executor(third)


@pytest.mark.cpu_only
def test_arming_is_released_only_by_its_owner(monkeypatch):
    import tensorrt_llm._torch.memory.monitor.triggers as trig

    monkeypatch.setattr(trig, "_attached", True)
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    owner, stranger = providers.begin_executor(), providers.begin_executor()
    assert install_oom_reporter(rank=0, device=1, owner=stranger) is False, "not monitored"
    assert install_oom_reporter(rank=0, device=1, owner=owner)
    assert install_oom_reporter(rank=0, device=1, owner=owner), "arming twice is harmless"
    release_oom_reporter(owner=stranger)
    assert trig._armed is not None and trig._armed.owner is owner
    release_oom_reporter(owner=owner)
    assert trig._armed is None
    release_oom_reporter(owner=owner)  # released twice: no effect


@pytest.mark.cpu_only
def test_disarming_clears_the_state_before_waiting_for_a_report(monkeypatch):
    """A report still being built is waited for after disarming, not during."""
    import tensorrt_llm._torch.memory.monitor.triggers as trig

    monkeypatch.setattr(trig, "_attached", True)
    assert install_oom_reporter(rank=0, device=0)
    seen_while_waiting = []

    class _Building:
        def join(self, timeout=None):
            seen_while_waiting.append((trig._armed, trig._device))
            # Another thread may arm meanwhile without waiting for this join.
            acquired = trig._arm_lock.acquire(blocking=False)
            seen_while_waiting.append(acquired)
            if acquired:
                trig._arm_lock.release()

    monkeypatch.setattr(trig, "_background_report", _Building())
    waiter = threading.Thread(target=trig.uninstall_oom_reporter)
    waiter.start()
    waiter.join()
    assert seen_while_waiting == [(None, None), True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_baseline_is_taken_when_startup_completes(monkeypatch):
    """The baseline is taken when startup, warmup included, completes."""
    from tensorrt_llm._torch.memory.monitor import tagging, triggers

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setattr(tagging, "tagging_supported", lambda: False)
    startup.clear()
    try:
        texts = []
        real = triggers.report_now
        monkeypatch.setattr(
            triggers, "report_now", lambda **kw: texts.append(real(**kw)) or texts[-1]
        )
        # A half-built executor is not a state to measure growth from.
        with pytest.raises(RuntimeError):
            with tagging.startup_window():
                startup.record_stage("kv_cache", 123456789, None)
                raise RuntimeError("load failed")
        failed = texts.pop()["failed_stage"]
        assert (failed["stage"], failed["free_before"], failed["free_after"]) == (
            "kv_cache",
            123456789,
            None,
        )
        assert startup.baseline() is None
        assert "since warmup" not in report_now(tag="later"), "after a failed startup"

        with tagging.startup_window():
            pass
        assert texts[0]["tag"] == "startup_complete" and texts[0]["baseline_bytes"] is None

        held = torch.empty(512 * MB, dtype=torch.uint8, device="cuda")
        try:
            text = real(tag="later")
            assert "since warmup" in text
            assert "PyTorch, unattributed grew the most (+0.50 GiB)" in text
        finally:
            del held

        # Verify capture() records per-site baselines and passes them to growth suggestions:
        # site_a starts at 8 GiB at warmup and grows +1 GiB; site_b grows +3 GiB -> names site_b.
        from tensorrt_llm._torch.memory.monitor.capture import capture as capture_fn
        from tensorrt_llm._torch.memory.monitor.capture import render_capture

        def _fake_segments(blocks):
            total = sum(b["size"] for b in blocks)
            return [
                {
                    "device": 0,
                    "address": 0x1000,
                    "total_size": total,
                    "allocated_size": total,
                    "active_size": total,
                    "segment_pool_id": (0, 0),
                    "blocks": blocks,
                }
            ]

        site_a = [
            {"filename": "/repo/tensorrt_llm/_torch/site_a.py", "line": 10, "name": "alloc_a"}
        ]
        site_b = [
            {"filename": "/repo/tensorrt_llm/_torch/site_b.py", "line": 20, "name": "alloc_b"}
        ]
        startup.clear()
        warmup_segs = _fake_segments(
            [{"address": 0x1000, "state": "active_allocated", "size": 8 * GIB, "frames": site_a}]
        )
        later_segs = _fake_segments(
            [
                {
                    "address": 0x1000,
                    "state": "active_allocated",
                    "size": 9 * GIB,
                    "frames": site_a,
                },
                {
                    "address": 0x2000,
                    "state": "active_allocated",
                    "size": 3 * GIB,
                    "frames": site_b,
                },
            ]
        )
        assert (
            capture_fn(
                tag="startup_complete",
                rank=0,
                record_baseline=True,
                force=True,
                segments=warmup_segs,
            )
            is not None
        )
        assert startup.baseline_sites() == {"site_a.py:alloc_a": 8 * GIB}
        later_cap = capture_fn(tag="out_of_memory", rank=0, force=True, segments=later_segs)
        assert later_cap is not None
        rendered = render_capture(later_cap)
        assert "site_b.py:alloc_b" in rendered
        assert "site_a.py:alloc_a" not in rendered.split("Suggestion:", 1)[-1]
    finally:
        startup.clear()


@pytest.mark.cpu_only
def test_the_default_mode_only_attaches_the_allocator_observer(monkeypatch):
    import logging

    import tensorrt_llm._torch.memory.monitor.triggers as trig

    monkeypatch.setattr(trig, "_attached", False)
    attaches = []
    monkeypatch.setattr(
        torch._C, "_cuda_attach_out_of_memory_observer", lambda cb: attaches.append(cb)
    )
    excepthook = threading.excepthook
    reported = []
    monkeypatch.setattr(trig, "_report_oom", lambda headline, **kw: reported.append(headline))

    assert install_oom_reporter(rank=0, device=0)  # the default mode, oom
    assert trig._log_filter not in logger.python_logger.filters
    assert threading.excepthook is excepthook and attaches == [trig._on_out_of_memory]
    # A logged error is not reported; the executor's own error handling is.
    logger.python_logger.handle(
        logging.LogRecord("TRT-LLM", logging.ERROR, __file__, 1, _TORCH_OOM, None, None)
    )
    assert reported == []
    trig.notify_error(error=torch.OutOfMemoryError(_TORCH_OOM))
    assert len(reported) == 1
    release_oom_reporter()

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    assert install_oom_reporter(rank=0, device=0)
    assert trig._log_filter in logger.python_logger.filters
    assert threading.excepthook is trig._thread_excepthook and len(attaches) == 1
    release_oom_reporter()
    assert trig._log_filter not in logger.python_logger.filters
    assert threading.excepthook is excepthook


@pytest.mark.cpu_only
def test_armed_even_without_a_torch_observer(monkeypatch):
    import tensorrt_llm._torch.memory.monitor.triggers as mod

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setattr(mod, "_attached", False)
    monkeypatch.delattr(torch._C, "_cuda_attach_out_of_memory_observer", raising=False)
    assert mod.install_oom_reporter() is True
    assert mod._armed is not None


@pytest.mark.cpu_only
def test_a_failed_arming_is_undone(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import triggers

    monkeypatch.setattr(triggers, "_attached", True)  # leave torch's observer alone
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setenv(triggers.PERIODIC_INTERVAL_VAR, "60")
    hooks_before = triggers._previous_thread_hook

    def no_threads(*_args, **_kwargs):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as failing:
        failing.setattr(triggers, "_start_periodic", no_threads)
        assert install_oom_reporter(rank=0) is False, "a failed arming reports reporting as off"
    assert triggers._armed is None
    assert triggers._previous_thread_hook is hooks_before, "its hooks are removed again"
    assert install_oom_reporter(rank=0) is True, "and a later arming succeeds"
    release_oom_reporter()


@pytest.mark.cpu_only
def test_settings_that_act_only_in_full_mode_are_reported(monkeypatch):
    import tensorrt_llm._torch.memory.monitor.triggers as trig
    from tensorrt_llm.llmapi import MemoryMonitorConfig

    monkeypatch.setattr(trig, "_attached", True)
    warnings = capture_warnings(monkeypatch)
    monkeypatch.setenv(trig.PERIODIC_INTERVAL_VAR, "30")
    monkeypatch.setenv(settings.STACKS_ENV_VAR, "1")
    assert install_oom_reporter(rank=0, device=0)  # the default mode, oom
    assert any(
        "TLLM_MEM_MONITOR_INTERVAL='30' takes effect only in full mode" in w for w in warnings
    )
    assert any("TLLM_MEM_MONITOR_STACKS='1' takes effect only in full mode" in w for w in warnings)
    release_oom_reporter()

    # Set in the configuration, a setting is named by its field.
    warnings.clear()
    monkeypatch.delenv(trig.PERIODIC_INTERVAL_VAR)
    monkeypatch.delenv(settings.STACKS_ENV_VAR)
    settings.configure(MemoryMonitorConfig(periodic_report_interval_s=30))
    assert install_oom_reporter(rank=0, device=0)
    assert [w for w in warnings if "takes effect only in full mode" in w] == [
        "memory monitor: memory_monitor_config.periodic_report_interval_s='30.0' takes effect "
        "only in full mode, and the mode is oom; no periodic report is taken"
    ]
    release_oom_reporter()
    settings.reset()

    warnings.clear()
    monkeypatch.setenv(settings.STACKS_ENV_VAR, "1")
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setattr(trig, "tagging_supported", lambda: False)
    assert install_oom_reporter(rank=0, device=0)
    assert warnings == [
        "memory monitor: TLLM_MEM_MONITOR_STACKS='1' needs an allocator that keeps "
        "allocation metadata, and this one does not; stacks are not recorded"
    ]
    release_oom_reporter()


@pytest.mark.cpu_only
def test_a_thread_hook_that_chains_back_does_not_recurse(monkeypatch):
    """A library hook saved ours as its previous; re-arming saved it as ours."""
    import tensorrt_llm._torch.memory.monitor.triggers as trig

    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")  # the hooks are installed in full mode
    monkeypatch.setattr(trig, "_attached", True)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    printed = []
    monkeypatch.setattr(threading, "__excepthook__", lambda args: printed.append(args.exc_type))
    assert install_oom_reporter(rank=0, device=0)
    ours = threading.excepthook

    def library_hook(args):
        ours(args)  # chains to the hook it found: ours

    threading.excepthook = library_hook
    release_oom_reporter()  # leaves the library hook in place
    assert install_oom_reporter(rank=0, device=0)  # saves library_hook as previous

    def run():
        raise ValueError("boom")

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert printed == [ValueError], "printed once by the default hook, no RecursionError"
    release_oom_reporter()


@pytest.mark.cpu_only
def test_oom_kv_borrow_and_monitor_interaction(armed, monkeypatch):
    """Runtime OOM KV-cache borrow shrinks quota, raises PyTorch cap, and preserves monitor reporting."""
    import types
    from dataclasses import dataclass

    from tensorrt_llm._torch.memory import oom_kv_borrow
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        CUDA_GRAPH_DUMMY_REQUEST_ID,
        GpuCacheTierConfig,
        KVCacheManagerV2,
    )

    mod, _, emitted, reset = armed

    @dataclass
    class _FakePyConfig:
        cache_tiers: list[object]

    class _FakeImpl:
        def __init__(self, quota: int, min_quota: int) -> None:
            self.quota = quota
            self.min_quota = min_quota
            self.calls: list[tuple[int, int, bool, list[list[tuple[int, int, int]]]]] = []

        def get_quota(self, level: int) -> int:
            return self.quota

        def resize(
            self,
            level: int,
            target: int,
            best_efforts: bool = False,
            min_batch_constraints=(),
        ) -> bool:
            recorded_descs = [
                [
                    (int(d.capacity), int(d.history_length), int(d.beam_width))
                    for d in batch.kv_caches
                ]
                for batch in min_batch_constraints
            ]
            self.calls.append((int(level), int(target), bool(best_efforts), recorded_descs))
            assert best_efforts is True
            if target < self.quota:
                new_quota = max(self.min_quota, target)
                moved = new_quota < self.quota
                self.quota = new_quota
                return moved
            return True

    def _make_fake_kv_mgr(impl: _FakeImpl) -> KVCacheManagerV2:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.impl = impl
        mgr.is_estimating_kv_cache = False
        mgr.is_draft = False
        mgr.is_disagg = False
        mgr._sleep_restore_mode = None
        mgr.kv_connector_manager = None
        mgr._sharing = None
        mgr.pool_generation = 0
        mgr._oom_borrow_baseline_quota = None
        mgr.max_seq_len = 4096
        mgr.max_num_tokens = 1024
        mgr.max_beam_width = 1
        mgr.num_extra_kv_tokens = 0
        mgr._shared_draft_block_width = 0
        mgr.max_draft_len = 0
        mgr._generation_kv_capacity_headroom = 1
        mgr.kv_cache_map = {
            42: types.SimpleNamespace(capacity=128, history_length=64, beam_width=1),
            CUDA_GRAPH_DUMMY_REQUEST_ID: types.SimpleNamespace(
                capacity=16, history_length=0, beam_width=1
            ),
        }
        mgr.mapping = types.SimpleNamespace(
            tp_size=1, pp_size=1, cp_size=1, enable_attention_dp=False
        )
        mgr.kv_cache_manager_py_config = _FakePyConfig(
            cache_tiers=[GpuCacheTierConfig(quota=impl.quota)]
        )
        return mgr

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        mod,
        "_armed",
        mod._Armed(owner=object(), rank=0, device=0, hooks=True, snapshot_on_oom=True),
    )
    monkeypatch.setattr(
        mod,
        "_capture_allocation",
        lambda device, req, limit, free, *, rank, snapshot_on_oom: mod._FailedAllocation(
            device,
            req,
            limit,
            free,
            10 * GIB,
            12 * GIB,
            0.0,
            snapshot_summary="stub-snapshot" if snapshot_on_oom else "",
            has_capture=bool(snapshot_on_oom),
        ),
    )

    cap_raises: list[int] = []
    impl = _FakeImpl(quota=2 * GIB, min_quota=512 * MB)
    kv_mgr = _make_fake_kv_mgr(impl)
    borrower = oom_kv_borrow.OomKvCacheBorrower(
        kv_mgr,
        device=0,
        on_memory_freed=cap_raises.append,
    )

    # 1. Successful borrow shrinks KV quota (1.25x headroom), raises PyTorch cap, keeps smaller
    # quota, and does NOT consume the fatal OOM monitor report slot for a subsequent fatal OOM.
    attempts = [0]

    def _alloc_succeeds_on_retry() -> str:
        attempts[0] += 1
        if attempts[0] == 1:
            mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 16 * MB)
            raise torch.OutOfMemoryError(_TORCH_OOM)
        return "allocated-after-borrow"

    with oom_kv_borrow.use_kv_cache_borrower(borrower):
        result = oom_kv_borrow.alloc_with_oom_kv_borrow(
            _alloc_succeeds_on_retry,
            1 << 30,
            site="Buffers.get_buffer:test_buf",
            device=0,
        )
    assert result == "allocated-after-borrow"
    assert attempts[0] == 2
    expected_borrow = ((1 << 30) * 5) // 4
    expected_descs = [
        [(4095, 3071, 1), (16, 0, 1)],
        [(4097, 4095, 1), (16, 0, 1)],
    ]
    assert impl.calls == [(0, 2 * GIB - expected_borrow, True, expected_descs)]
    assert impl.quota == 2 * GIB - expected_borrow
    assert cap_raises == [expected_borrow]
    assert kv_mgr.pool_generation == 1
    assert kv_mgr.get_oom_borrow_quota_status() == (impl.quota, 2 * GIB)
    assert kv_mgr.kv_cache_manager_py_config.cache_tiers[0].quota == impl.quota
    assert borrower.borrow_events == 1
    assert borrower.total_borrowed_bytes == expected_borrow
    assert emitted == []

    # A fatal OOM of another size immediately after a recovered borrow is still reported.
    other_oom_bytes = 512 * MB
    other_oom_msg = (
        "CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity "
        "of 80.00 GiB of which 16.00 MiB is free."
    )
    mod._on_out_of_memory(0, other_oom_bytes, 80 * GIB, 16 * MB)
    mod.notify_error(error=torch.OutOfMemoryError(other_oom_msg), background=False)
    assert len(emitted) == 1
    assert "PyTorch could not allocate 512.00 MiB on device 0" in emitted[0]["headline"]
    assert emitted[0]["incident"] == "stub-snapshot"

    # 2. Failed retry: the retry fires _on_out_of_memory with the same (device, size) key, and
    # oom_retry_guard keeps the first failure's matched allocation & snapshot intact for notify_error.
    reset()
    impl.quota = 2 * GIB
    impl.min_quota = 512 * MB
    impl.calls.clear()
    failed_attempts = [0]

    def _always_oom() -> str:
        failed_attempts[0] += 1
        mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 16 * MB)
        raise torch.OutOfMemoryError(_TORCH_OOM)

    with oom_kv_borrow.use_kv_cache_borrower(borrower):
        with pytest.raises(torch.OutOfMemoryError):
            oom_kv_borrow.alloc_with_oom_kv_borrow(
                _always_oom,
                1 << 30,
                site="Buffers.get_buffer:insufficient_borrow",
                device=0,
            )
    assert failed_attempts[0] == 2
    assert impl.quota < 2 * GIB
    assert emitted == []
    mod.notify_error(error=torch.OutOfMemoryError(_TORCH_OOM), background=False)
    assert len(emitted) == 1
    assert "PyTorch could not allocate 1.00 GiB on device 0" in emitted[0]["headline"]
    assert emitted[0]["incident"] == "stub-snapshot"

    # 3. 64 MiB floor is applied for small allocations; zero-byte borrow propagates cleanly.
    reset()
    impl.quota = 2 * GIB
    impl.min_quota = 512 * MB
    impl.calls.clear()
    buf = torch.empty((16,), dtype=torch.uint8)
    orig_storage = buf.untyped_storage()
    storage_attempts = [0]

    class _FlakyTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self._inner = inner
            self.device = torch.device("cuda:0")

        @property
        def shape(self):
            return self._inner.shape

        def stride(self):
            return self._inner.stride()

        def storage_offset(self) -> int:
            return self._inner.storage_offset()

        def element_size(self) -> int:
            return self._inner.element_size()

        def untyped_storage(self):
            inner_storage = self._inner.untyped_storage()

            class _ProxyStorage:
                def nbytes(self) -> int:
                    return inner_storage.nbytes()

                def resize_(self, nbytes: int) -> None:
                    storage_attempts[0] += 1
                    if storage_attempts[0] == 1:
                        raise torch.OutOfMemoryError(_TORCH_OOM)
                    inner_storage.resize_(nbytes)

            return _ProxyStorage()

        def resize_(self, shape):
            return self._inner.resize_(shape)

        def as_strided_(self, size, stride, offset):
            return self._inner.as_strided_(size, stride, offset)

    proxy = _FlakyTensor(buf)
    with oom_kv_borrow.use_kv_cache_borrower(borrower):
        resized = oom_kv_borrow.resize_tensor_with_oom_kv_borrow(
            proxy,  # type: ignore[arg-type]
            (128,),
            site="CuteDslMlaFmha.prepare_workspace",
        )
    assert resized is buf
    assert storage_attempts[0] == 2
    assert impl.calls == [(0, 2 * GIB - (64 << 20), True, expected_descs)]
    assert tuple(buf.shape) == (128,)
    assert buf.untyped_storage().nbytes() >= 128
    assert orig_storage.nbytes() >= 128

    # Zero-byte borrow propagates without retrying.
    impl.min_quota = impl.quota
    zero_attempts = [0]

    def _zero_oom() -> str:
        zero_attempts[0] += 1
        raise torch.OutOfMemoryError(_TORCH_OOM)

    with oom_kv_borrow.use_kv_cache_borrower(borrower):
        with pytest.raises(torch.OutOfMemoryError):
            oom_kv_borrow.alloc_with_oom_kv_borrow(
                _zero_oom,
                1 << 30,
                site="ContextLogitsPlan.project:sampling",
                device=0,
            )
    assert zero_attempts[0] == 1

    # 4. Eligibility gates: subclasses, env kill switch, disagg, sleeping, draft, estimating,
    # sharing, non-capacity-only connectors, and lockstep parallel groups refuse borrowing.
    class _SubclassKvManager(KVCacheManagerV2):
        pass

    sub_mgr = object.__new__(_SubclassKvManager)
    sub_mgr.impl = impl
    sub_mgr.is_estimating_kv_cache = False
    sub_mgr.is_draft = False
    sub_mgr.is_disagg = False
    sub_mgr._sleep_restore_mode = None
    sub_mgr.kv_connector_manager = None
    sub_mgr._sharing = None
    sub_mgr.mapping = kv_mgr.mapping
    assert not sub_mgr.can_borrow_gpu_memory_for_oom()

    monkeypatch.setenv(oom_kv_borrow.OOM_KV_BORROW_ENV_VAR, "0")
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    monkeypatch.delenv(oom_kv_borrow.OOM_KV_BORROW_ENV_VAR, raising=False)
    assert kv_mgr.can_borrow_gpu_memory_for_oom()

    kv_mgr.is_disagg = True
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.is_disagg = False
    kv_mgr._sleep_restore_mode = "discard"
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr._sleep_restore_mode = None
    kv_mgr.is_draft = True
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.is_draft = False
    kv_mgr.is_estimating_kv_cache = True
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.is_estimating_kv_cache = False
    kv_mgr._sharing = object()
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr._sharing = None
    kv_mgr._sparse_kv_offload = object()
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr._sparse_kv_offload = None
    kv_mgr._enable_kv_pool_rebalance = True
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr._enable_kv_pool_rebalance = False
    kv_mgr.max_beam_width = 4
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.max_beam_width = 1
    kv_mgr.kv_connector_manager = types.SimpleNamespace(capacity_only=False)
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.kv_connector_manager = types.SimpleNamespace(capacity_only=True)
    assert kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.kv_connector_manager = None

    kv_mgr.mapping = types.SimpleNamespace(
        tp_size=2, pp_size=1, cp_size=1, enable_attention_dp=False
    )
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.mapping = types.SimpleNamespace(
        tp_size=2, pp_size=1, cp_size=1, enable_attention_dp=True
    )
    assert kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.mapping = types.SimpleNamespace(
        tp_size=1, pp_size=2, cp_size=1, enable_attention_dp=True
    )
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.mapping = types.SimpleNamespace(
        tp_size=1, pp_size=1, cp_size=2, enable_attention_dp=True
    )
    assert not kv_mgr.can_borrow_gpu_memory_for_oom()
    kv_mgr.mapping = types.SimpleNamespace(
        tp_size=1, pp_size=1, cp_size=1, enable_attention_dp=False
    )
    assert kv_mgr.can_borrow_gpu_memory_for_oom()

    # 5. Two-executor isolation via use_kv_cache_borrower (no fallback registry).
    assert oom_kv_borrow.get_active_kv_borrower() is None
    impl_a = _FakeImpl(quota=2 * GIB, min_quota=512 * MB)
    impl_b = _FakeImpl(quota=2 * GIB, min_quota=512 * MB)
    kv_a = _make_fake_kv_mgr(impl_a)
    kv_b = _make_fake_kv_mgr(impl_b)
    borrower_a = oom_kv_borrow.OomKvCacheBorrower(kv_a, device=0)
    borrower_b = oom_kv_borrow.OomKvCacheBorrower(kv_b, device=0)
    attempts_a = [0]

    def _alloc_a() -> str:
        attempts_a[0] += 1
        if attempts_a[0] == 1:
            raise torch.OutOfMemoryError(_TORCH_OOM)
        return "ok-a"

    with oom_kv_borrow.use_kv_cache_borrower(borrower_b):
        with oom_kv_borrow.use_kv_cache_borrower(borrower_a):
            assert oom_kv_borrow.get_active_kv_borrower() is borrower_a
            assert (
                oom_kv_borrow.alloc_with_oom_kv_borrow(
                    _alloc_a, 1 << 30, site="Buffers.get_buffer:exec_a", device=0
                )
                == "ok-a"
            )
        assert oom_kv_borrow.get_active_kv_borrower() is borrower_b
    assert oom_kv_borrow.get_active_kv_borrower() is None
    assert impl_a.quota < 2 * GIB
    assert impl_b.quota == 2 * GIB

    # 6. Post-shrink helper failure in OomKvCacheBorrower.borrow() still returns freed_bytes
    #    so the allocation retry proceeds instead of aborting after a committed shrink.
    impl_c = _FakeImpl(quota=2 * GIB, min_quota=512 * MB)
    kv_c = _make_fake_kv_mgr(impl_c)

    def _failing_on_freed(_bytes: int) -> None:
        raise RuntimeError("cap raise failed")

    borrower_c = oom_kv_borrow.OomKvCacheBorrower(
        kv_c,
        device=0,
        on_memory_freed=_failing_on_freed,
    )
    attempts_c = [0]

    def _alloc_c() -> str:
        attempts_c[0] += 1
        if attempts_c[0] == 1:
            raise torch.OutOfMemoryError(_TORCH_OOM)
        return "ok-after-callback-error"

    with oom_kv_borrow.use_kv_cache_borrower(borrower_c):
        assert (
            oom_kv_borrow.alloc_with_oom_kv_borrow(
                _alloc_c, 1 << 30, site="Buffers.get_buffer:exec_c", device=0
            )
            == "ok-after-callback-error"
        )
    assert attempts_c[0] == 2
    assert impl_c.quota < 2 * GIB
    assert borrower_c.borrow_events == 1

    # 7. Buffers internal OOM retries (unreserved eviction & shared-pool fallback) keep the
    #    first fault-time snapshot instead of marking the same-size record ambiguous.
    from tensorrt_llm._torch import memory_buffer_utils as mbu

    mod._recent_failures.clear()
    bufs = mbu.Buffers()
    bufs.buffers["evict_me"] = [
        mbu.BufferBlock(buffer=torch.empty((64,), dtype=torch.uint8), is_reserved=False)
    ]
    monkeypatch.setattr(mbu, "_current_cuda_device_index", lambda: -1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    raw_calls = [0]

    def _always_oom_empty(shape, *, device=None, dtype=torch.uint8):
        raw_calls[0] += 1
        mod._on_out_of_memory(0, 1 << 30, 80 * GIB, 16 * MB)
        raise torch.OutOfMemoryError(_TORCH_OOM)

    monkeypatch.setattr(torch, "empty", _always_oom_empty)
    with pytest.raises(torch.OutOfMemoryError):
        bufs.get_buffer([1 << 30], torch.uint8, "target_buf", False)
    assert raw_calls[0] == 2
    rec = mod._recent_failures.get((0, 1 << 30))
    assert rec is not None
    assert not rec.ambiguous
    assert rec.snapshot_summary == "stub-snapshot"
