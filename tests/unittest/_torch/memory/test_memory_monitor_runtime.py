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
"""Reporting while serving: periodic, on request, and from other threads,
plus startup attribution of memory that worker threads allocate."""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from memory_monitor_test_utils import MB, needs_gpu

from tensorrt_llm._torch.memory.monitor import tagging, triggers
from tensorrt_llm.logger import logger


@pytest.fixture(autouse=True)
def _armed_cleanly(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    monkeypatch.setenv("TLLM_MEM_MONITOR_OOM_INTERVAL", "0")


@pytest.fixture
def reports(monkeypatch):
    """Record OOM reports instead of building them."""
    seen = []

    def fake_report_now(tag, rank=None, **kw):
        seen.append((tag, kw.get("headline", "")))
        # A real report logs; that must not loop back through the filter.
        logger.error("memory monitor report mentioning out of memory")
        return "report"

    monkeypatch.setattr(triggers, "report_now", fake_report_now)
    monkeypatch.setattr(triggers, "_attached", True)  # leave torch's observer alone
    return seen


def _wait_for_logged_report():
    """A logged error's report is built on its own thread; wait for it."""
    building = triggers._background_report
    if building is not None:
        building.join(30)
        assert not building.is_alive()


class TestPeriodic:
    @needs_gpu
    def test_reports_on_its_interval_and_stops(self, monkeypatch, tmp_path):
        monkeypatch.setenv(triggers.PERIODIC_INTERVAL_VAR, "0.05")
        monkeypatch.setattr(triggers, "MIN_PERIODIC_INTERVAL_S", 0.01)
        monkeypatch.setattr(triggers, "_attached", True)
        monkeypatch.setenv(triggers.DIR_VAR, str(tmp_path))
        report_now = triggers.report_now
        first_tick = True

        def periodic_report(**kwargs):
            nonlocal first_tick
            if first_tick:
                first_tick = False
                return {"bad": object()}
            return report_now(**kwargs)

        monkeypatch.setattr(triggers, "report_now", periodic_report)
        assert triggers.install_oom_reporter()
        deadline = time.monotonic() + 30
        while not list(tmp_path.glob("*_periodic.jsonl")) and time.monotonic() < deadline:
            time.sleep(0.05)
        triggers.uninstall_oom_reporter()
        (first, *_) = sorted(tmp_path.glob("*_periodic.jsonl"))
        record = json.loads(first.read_text())
        assert record["tag"] == "periodic" and record["status"] == "ok"
        assert not any(t.name == "memory-monitor-periodic" for t in threading.enumerate())


@pytest.mark.cpu_only
def test_errors_from_other_threads(reports, monkeypatch):
    def periodic_running():
        return any(t.name == "memory-monitor-periodic" for t in threading.enumerate())

    logger.error("CUDA out of memory")
    assert reports == [], "nothing is reported before arming"

    previous = threading.excepthook
    monkeypatch.delenv(triggers.PERIODIC_INTERVAL_VAR, raising=False)
    triggers.install_oom_reporter()
    assert not periodic_running(), "periodic reports are off unless an interval is set"

    # How the KV transfer workers report a failed delivery.
    logger.error(
        "_process_task_queue[0]: unhandled exception: CUDA out of memory. "
        "Tried to allocate 2.00 GiB. GPU 0"
    )
    _wait_for_logged_report()
    assert len(reports) == 1 and reports[0][0] == "out_of_memory", "a logged OOM"

    level = logger.level
    logger.set_level("info")  # let the warning reach the filter
    try:
        logger.error("request 7 failed: invalid token id")
        # Runtime autotuning skips tactics this way; not a failure.
        logger.warning("autotuner: tactic 3 ran out of memory, skipping")
    finally:
        logger.set_level(level)
    _wait_for_logged_report()
    assert len(reports) == 1, "other errors and warnings are ignored"

    def run():
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert len(reports) == 2, "a thread dying of an OOM"

    triggers.uninstall_oom_reporter()
    assert threading.excepthook is previous, "the hooks are removed with the reporter"
    logger.error("CUDA out of memory")
    _wait_for_logged_report()
    assert len(reports) == 2


@pytest.mark.cpu_only
def test_a_logged_oom_is_reported_without_holding_up_the_logging_thread(monkeypatch):
    """The executor logs an OOM before it sends error responses and arms its
    crash watchdog; the report must not be built on that thread first."""
    release = threading.Event()
    started = threading.Event()
    seen = []

    def slow_report_now(tag, rank=None, **kw):
        started.set()
        release.wait(30)
        seen.append((tag, kw.get("headline", ""), threading.current_thread().name))
        return "report"

    monkeypatch.setattr(triggers, "report_now", slow_report_now)
    monkeypatch.setattr(triggers, "_attached", True)
    triggers.install_oom_reporter()
    try:
        logger.error(
            "Encountered an error in forward function: CUDA out of memory. "
            "Tried to allocate 2.00 GiB. GPU 0"
        )
        assert seen == [], "logger.error returned before the report was built"
        assert started.wait(30), "the report is being built meanwhile"
        logger.error("CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0")  # one report
        release.set()
        _wait_for_logged_report()
    finally:
        release.set()
        triggers.uninstall_oom_reporter()
    assert len(seen) == 1
    tag, headline, thread_name = seen[0]
    assert tag == "out_of_memory" and "forward function" in headline
    assert thread_name != threading.current_thread().name


class TestOnRequest:
    @needs_gpu
    def test_worker_reports_even_with_the_monitor_off(self, monkeypatch, tmp_path):
        from tensorrt_llm.executor.base_worker import BaseWorker

        monkeypatch.setenv("TLLM_MEM_MONITOR", "0")
        monkeypatch.setenv(triggers.DIR_VAR, str(tmp_path))
        worker = SimpleNamespace(engine=SimpleNamespace(device_id=torch.cuda.current_device()))
        (record,) = BaseWorker.get_memory_report(worker)
        assert record["status"] == "ok" and record["device_total_bytes"] > 0
        assert json.loads(json.dumps(record)) == record
        assert not list(tmp_path.iterdir()), "on-demand reports are not written to files"


@pytest.mark.cpu_only
def test_an_encode_only_llm_reports_its_own_process(monkeypatch):
    from tensorrt_llm.llmapi.llm import LLM

    monkeypatch.setattr(triggers, "report_now", lambda **kw: {"tag": kw["tag"], "rank": kw["rank"]})
    llm = SimpleNamespace(_encode_only=True)
    assert LLM.get_memory_report(llm) == [{"tag": "on_demand", "rank": 0}]

    monkeypatch.setattr(triggers, "report_now", lambda **kw: None)
    assert LLM.get_memory_report(llm) == [
        triggers.unavailable_report(0, "the report could not be built; see this process's log")
    ]


@pytest.mark.cpu_only
def test_async_llm_gathers_every_workers_reports():
    import asyncio

    from tensorrt_llm.llmapi.async_llm import AsyncLLM

    async def collective_rpc(method):
        assert method == "get_memory_report"
        return [
            [{"rank": 0, "status": "ok"}, {"rank": 1, "status": "ok"}],
            None,
            ["", {"rank": 2, "status": "ok"}],
        ]

    llm = SimpleNamespace(collective_rpc=collective_rpc)
    reports = asyncio.run(AsyncLLM.get_memory_report(llm))
    assert reports == [
        {"rank": 0, "status": "ok"},
        {"rank": 1, "status": "ok"},
        {"rank": 2, "status": "ok"},
    ]


@pytest.mark.cpu_only
def test_every_rank_has_an_entry(monkeypatch):
    from tensorrt_llm._torch.memory.monitor.providers import NOT_MONITORED
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.executor.base_worker import BaseWorker

    # Under MPI without full mode only rank 0 answers; the rest are named.
    engine = SimpleNamespace(
        dist=SimpleNamespace(rank=0, world_size=3),
        _disable_mpi=False,
        _rank_reporter=None,
        _memory_monitor_released=False,
        _memory_monitor_token=None,
        llm_args=SimpleNamespace(memory_monitor_config=None),
    )
    engine.gather_memory_reports = lambda: PyExecutor.gather_memory_reports(engine)
    monkeypatch.setattr(triggers, "report_now", lambda **kw: None)
    reports = BaseWorker.get_memory_report(SimpleNamespace(engine=engine))
    assert reports[0] == triggers.unavailable_report(
        0, "the report could not be built; see this rank's log"
    )
    assert [r["rank"] for r in reports[1:]] == [1, 2]
    assert "TLLM_MEM_MONITOR=1" in reports[1]["reason"]

    # Ray workers each answer for themselves; nothing to add.
    engine._disable_mpi = True
    assert PyExecutor.gather_memory_reports(engine) == []
    engine._memory_monitor_token = SimpleNamespace(monitored=False)
    assert BaseWorker.get_memory_report(SimpleNamespace(engine=engine)) == [
        triggers.unavailable_report(0, NOT_MONITORED)
    ]


@needs_gpu
def test_real_out_of_memory_is_reported_once_it_escapes(monkeypatch, tmp_path):
    """A real PyTorch OOM through the armed observer, in full mode."""
    monkeypatch.setenv(triggers.DIR_VAR, str(tmp_path))
    assert triggers.install_oom_reporter(rank=0)
    from tensorrt_llm._torch.memory.monitor.claims import claim_module_memory
    from tensorrt_llm._torch.memory.monitor.names import WEIGHTS

    model = torch.nn.Module()
    model.register_buffer("weights", torch.empty(64 * MB, device="cuda", dtype=torch.uint8))
    claim_module_memory(model, WEIGHTS)
    with pytest.raises(torch.OutOfMemoryError) as exc_info:
        torch.empty(1 << 50, dtype=torch.uint8, device="cuda")
    error = f"{exc_info.type.__name__}: {exc_info.value}"
    # Caught by its caller: nothing is reported.
    assert not list(tmp_path.iterdir()), "a caught OOM"
    del model
    # What the executor's error handler passes on once the error escapes.
    triggers.notify_error(error)
    (path,) = tmp_path.glob("*_out_of_memory.log")
    text = path.read_text()
    assert "PyTorch could not allocate 1048576.00 GiB" in text
    assert "This process uses" in text
    assert any(
        "0.06 GiB" in row for row in text.splitlines() if row.strip().startswith("Model weights")
    )

    # An unmatched native OOM falls back to a post-failure breakdown labelled as such.
    path.unlink()
    triggers.notify_error("[TensorRT-LLM][ERROR] CUBLAS_STATUS_ALLOC_FAILED")
    (fallback_path,) = tmp_path.glob("*_out_of_memory.log")
    fallback_text = fallback_path.read_text()
    assert "taken after the failure" in fallback_text
    assert "This process uses" in fallback_text
    fallback_path.unlink()
    triggers.uninstall_oom_reporter()

    # Real startup OOM through startup_snapshot_window + full-mode tagging window:
    # exercises torch's live observer, freeze_tag_map on a real trace, and site naming.
    def _real_startup_oom_probe():
        torch.empty(1 << 50, dtype=torch.uint8, device="cuda")

    startup_model = torch.nn.Module()
    startup_model.register_buffer("weights", torch.empty(64 * MB, device="cuda", dtype=torch.uint8))
    claim_module_memory(startup_model, WEIGHTS)
    try:
        with pytest.raises(torch.OutOfMemoryError):
            with triggers.startup_snapshot_window(), tagging.startup_window():
                _real_startup_oom_probe()
    finally:
        del startup_model
    (startup_path,) = tmp_path.glob("*_out_of_memory.log")
    startup_text = startup_path.read_text()
    assert "STARTUP OUT OF MEMORY:" in startup_text
    assert "_real_startup_oom_probe" in startup_text
    assert startup_text.count("=== TensorRT-LLM GPU memory monitor: out_of_memory ===") == 1
    assert any(
        "0.06 GiB" in row
        for row in startup_text.splitlines()
        if row.strip().startswith("Model weights")
    )


@needs_gpu
def test_worker_thread_allocation_is_named_after_the_running_step(monkeypatch):
    if not tagging.start_tagging_window():
        pytest.skip("tagging unsupported here")
    held = {}
    try:
        with tagging.tag("model"):
            worker = threading.Thread(
                target=lambda: held.setdefault(
                    "x", torch.empty(64 * MB, dtype=torch.uint8, device="cuda")
                )
            )
            worker.start()
            worker.join()
            # Freeze while the tag is still open (as a fault-time snapshot does)
            # and verify worker-thread allocations inside the open interval are attributed.
            in_flight = tagging.freeze_tag_map()
        after = torch.empty(16 * MB, dtype=torch.uint8, device="cuda")
        frozen = tagging.freeze_tag_map()
    finally:
        tagging.stop_tagging_window()
    assert tagging.live_bytes_by_tag(in_flight).get("model", 0) >= 64 * MB
    by_tag = tagging.live_bytes_by_tag(frozen)
    # The thread carried no tag of its own; the step's window names it.
    assert by_tag.get("model", 0) >= 64 * MB
    # Outside every window stays untagged.
    assert by_tag.get(tagging.UNTAGGED, 0) >= 16 * MB
    held.clear()
    del after


@pytest.mark.cpu_only
def test_llm_returns_each_workers_report():
    from tensorrt_llm import LLM
    from tensorrt_llm.executor.utils import _check_collective_rpc_guard

    llm = object.__new__(LLM)
    llm._encode_only = False
    # Rank 0's worker answers for every rank under MPI; Ray workers each
    # answer for themselves. Either way one flat list comes back.
    llm._collective_rpc = MagicMock(
        return_value=[
            [{"rank": 0, "status": "ok"}, {"rank": 1, "status": "ok"}],
            None,
            [{"rank": 2, "status": "ok"}],
        ]
    )
    assert llm.get_memory_report() == [
        {"rank": 0, "status": "ok"},
        {"rank": 1, "status": "ok"},
        {"rank": 2, "status": "ok"},
    ]
    llm._collective_rpc.assert_called_once_with("get_memory_report")
    # Allowed on a multi-rank MPI executor.
    _check_collective_rpc_guard(2, None, None, method="get_memory_report")


@pytest.mark.cpu_only
def test_nested_windows_resolve_to_the_innermost():
    lookup = tagging._window_lookup([(0, 100, "outer"), (40, 60, "inner")])
    assert [lookup(t) for t in (10, 50, 70, 150)] == ["outer", "inner", "outer", None]


class _Pkl5Request:
    """Shaped like ``mpi4py.util.pkl5.Request``: ``test()`` but no ``Test()``."""

    def __init__(self, done):
        self._done = done

    def test(self):
        return self._done, None


class _FakeComm:
    """Point-to-point messages between in-process ranks, mpi4py-shaped."""

    def __init__(self, rank, mailbox, lock):
        self.rank, self._box, self._lock = rank, mailbox, lock

    def send(self, obj, dest, tag):
        with self._lock:
            self._box.setdefault((self.rank, dest, tag), []).append(obj)

    def Iprobe(self, source, tag):
        with self._lock:
            return bool(self._box.get((source, self.rank, tag)))

    def recv(self, source, tag):
        with self._lock:
            return self._box[(source, self.rank, tag)].pop(0)

    def isend(self, obj, dest, tag):
        self.send(obj, dest, tag)
        return _Pkl5Request(done=True)

    freed = 0

    def Free(self):
        self.freed += 1


def _ranks(monkeypatch, world, listening):
    from tensorrt_llm._torch.memory.monitor import ranks

    monkeypatch.setattr(ranks, "_POLL_S", 0.005)
    monkeypatch.setattr(ranks, "_SEND_POLL_S", 0.005)
    monkeypatch.setattr(
        triggers, "report_now", lambda tag, rank=None, **_: {"rank": rank, "status": "ok"}
    )
    box, lock = {}, threading.Lock()
    reporters = [
        ranks.RankReporter(_FakeComm(r, box, lock), r, world, None)
        for r in range(world)
        if r == 0 or r in listening
    ]
    return reporters, box, lock


@pytest.mark.cpu_only
def test_rank_zero_gathers_every_rank(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import ranks

    reporters, _, _ = _ranks(monkeypatch, 3, {1, 2})
    try:
        got = reporters[0].gather(timeout=10)
        assert got == [{"rank": 1, "status": "ok"}, {"rank": 2, "status": "ok"}], "in rank order"
    finally:
        for r in reporters:
            r.stop()

    reporters, _, _ = _ranks(monkeypatch, 3, {1})
    try:
        got = reporters[0].gather(timeout=0.3)
        assert got == [
            {"rank": 1, "status": "ok"},
            triggers.unavailable_report(2, "no report within 0.3 s"),
        ], "a silent rank"
    finally:
        for r in reporters:
            r.stop()

    reporters, box, lock = _ranks(monkeypatch, 2, set())
    with lock:  # rank 1's answer to request 0, which timed out long ago
        box.setdefault((1, 0, ranks._REPLY_TAG), []).append((0, "stale"))
    got = reporters[0].gather(timeout=0.2)
    assert got == [triggers.unavailable_report(1, "no report within 0.2 s")], (
        "a late answer is dropped"
    )


@pytest.mark.cpu_only
def test_a_reply_nobody_collects_does_not_hold_up_shutdown(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import ranks

    warnings = []
    monkeypatch.setattr(ranks.logger, "warning", warnings.append)
    reporters, box, lock = _ranks(monkeypatch, 2, {1})
    listener = reporters[1]
    # A report above MPI's eager limit completes only when rank 0 receives it.
    sent = threading.Event()
    pending = _Pkl5Request(done=False)
    listener._comm.isend = lambda obj, dest, tag: sent.set() or pending
    monkeypatch.setattr(ranks, "_abandoned_sends", [])
    with lock:
        box.setdefault((0, 1, ranks._REQUEST_TAG), []).append(1)
    assert sent.wait(5), "the listener answered"
    started = time.monotonic()
    listener.stop()
    assert time.monotonic() - started < 1.0, "stop() returned while the reply was pending"
    assert not listener._thread.is_alive()
    assert any("before rank 0 collected" in w for w in warnings)
    assert not any("listener failed" in w for w in warnings), "the request was polled as pkl5's"
    assert ranks._abandoned_sends == [pending], "MPI may still read its buffer: keep it"

    # Rank 0 drains replies that arrive after their gather gave up.
    with lock:
        box.setdefault((1, 0, ranks._REPLY_TAG), []).append((7, "late"))
    reporters[0].stop()
    assert not box[(1, 0, ranks._REPLY_TAG)], "drained when rank 0 stops"


@pytest.mark.cpu_only
def test_a_gather_overlapping_shutdown_returns_at_once(monkeypatch):
    reporters, _, _ = _ranks(monkeypatch, 3, set())  # nobody answers
    result = []
    gathering = threading.Thread(target=lambda: result.extend(reporters[0].gather(timeout=30)))
    started = time.monotonic()
    gathering.start()
    time.sleep(0.1)
    reporters[0].stop()
    gathering.join(5)
    assert not gathering.is_alive() and time.monotonic() - started < 5, "not the 30 s timeout"
    assert result == [
        triggers.unavailable_report(1, "not gathered; shutting down"),
        triggers.unavailable_report(2, "not gathered; shutting down"),
    ]
    assert reporters[0].gather() == result, "a gather after stop() does not ask at all"


@pytest.mark.cpu_only
def test_stopping_frees_each_ranks_communicator(monkeypatch):
    """mpi4py frees no communicator on garbage collection; each LLM would leak one."""
    reporters, _, _ = _ranks(monkeypatch, 3, {1, 2})
    comms = [r._comm for r in reporters]
    for r in reporters:
        r.stop()
        r.stop()  # a second stop frees nothing more
    assert [c.freed for c in comms] == [1, 1, 1]

    # A gather still running when rank 0 stops frees it once it has drained.
    reporters, _, _ = _ranks(monkeypatch, 2, set())
    comm = reporters[0]._comm
    gathering = threading.Thread(target=lambda: reporters[0].gather(timeout=30))
    gathering.start()
    time.sleep(0.1)
    reporters[0].stop()
    assert comm.freed == 0, "not freed under the running gather"
    gathering.join(5)
    assert comm.freed == 1


@pytest.mark.cpu_only
def test_stopping_logs_an_mpi_error_instead_of_raising(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import ranks

    warnings = []
    monkeypatch.setattr(ranks.logger, "warning", warnings.append)
    reporters, _, _ = _ranks(monkeypatch, 2, set())

    def broken(*_args, **_kwargs):
        raise RuntimeError("MPI_ERR_COMM: invalid communicator")

    reporters[0]._comm.Iprobe = broken
    reporters[0].stop()  # must not raise into PyExecutor.shutdown
    assert any("could not drain rank reports" in w and "MPI_ERR_COMM" in w for w in warnings)


@pytest.mark.cpu_only
def test_nvml_is_initialised_once_per_process(monkeypatch):
    """Readings share one NVML session per process and one handle per device."""
    import os

    from tensorrt_llm._torch.memory.monitor import capability

    calls = {"init": 0, "shutdown": 0, "handle": 0}

    class NVMLError(Exception):
        pass

    def count(name, result=None):
        def call(*_args):
            calls[name] += 1
            return result

        return call

    fake = SimpleNamespace(
        NVMLError=NVMLError,
        nvmlInit=count("init"),
        nvmlShutdown=count("shutdown"),
        nvmlDeviceGetHandleByUUID=count("handle", "handle"),
        nvmlDeviceGetComputeRunningProcesses_v3=lambda handle: [
            SimpleNamespace(pid=os.getpid(), usedGpuMemory=7 * MB)
        ],
        nvmlDeviceGetCount=lambda: 1,
    )
    monkeypatch.setattr(capability, "pynvml", fake)
    session = capability._NvmlSession()
    monkeypatch.setattr(capability, "_nvml", session)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid="x"))
    for _ in range(5):
        assert capability.nvml_process_usage(0) == (7 * MB, "")
    assert calls == {"init": 1, "shutdown": 0, "handle": 1}, "one session, one handle"

    def fails(*_args):
        raise NVMLError("NVML_ERROR_GPU_IS_LOST")

    # A handle NVML rejects is looked up again next time.
    fake.nvmlDeviceGetComputeRunningProcesses_v3 = fails
    assert capability.nvml_process_usage(0) == (None, capability.NVML_UNAVAILABLE)
    assert calls["handle"] == 1, "the cached handle was used and then dropped"
    assert capability.nvml_process_usage(0) == (None, capability.NVML_UNAVAILABLE)
    assert calls["handle"] == 2, "so the next reading looked it up again"

    session._shutdown()
    assert calls["shutdown"] == 1, "closed once, at exit"

    # NVML that cannot initialise is not retried on every report.
    failing = capability._NvmlSession()
    monkeypatch.setattr(capability, "_nvml", failing)

    def init_fails():
        calls["init"] += 1
        raise NVMLError("NVML_ERROR_DRIVER_NOT_LOADED")

    fake.nvmlInit = init_fails
    assert capability.nvml_process_usage(0) == (None, capability.NVML_UNAVAILABLE)
    assert capability.nvml_process_usage(0) == (None, capability.NVML_UNAVAILABLE)
    assert calls["init"] == 2
