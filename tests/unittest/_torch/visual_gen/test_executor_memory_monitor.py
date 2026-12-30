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
"""A VisualGen worker registers with the GPU memory monitor while it loads,
reports the out-of-memory errors it catches, and unregisters when it stops."""

import contextlib
import os
import queue
import select
import socket
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.memory.monitor import (
    claims,
    providers,
    settings,
    startup,
    tagging,
    triggers,
)
from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.memory_monitor import MemoryReportGatherer, WorkerMemoryMonitor
from tensorrt_llm.visual_gen.args import ParallelConfig, VisualGenArgs
from tensorrt_llm.visual_gen.visual_gen import VisualGen

_TORCH_OOM = (
    "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 79.10 GiB"
)


def _reset() -> None:
    providers.clear_registered_providers()
    settings.configure(None)
    startup.clear()
    claims.clear_claims()
    if tagging.tagging_window_active():
        tagging.stop_tagging_window()
    tagging.set_frozen_map(tagging.TagSnapshot(supported=False))
    triggers.uninstall_oom_reporter()


@pytest.fixture(autouse=True)
def _monitor_state_is_reset(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(settings.ENV_VAR, raising=False)
    monkeypatch.delenv(settings.RANK_ENV_VAR, raising=False)
    monkeypatch.delenv(settings.PERIODIC_INTERVAL_VAR, raising=False)
    _reset()
    yield
    _reset()


def _executor(monitor: object) -> executor_module.DiffusionExecutor:
    """A rank-0 executor with a pipeline whose inference raises a device OOM."""

    def run_inference(req):
        raise torch.OutOfMemoryError(_TORCH_OOM)

    executor = object.__new__(executor_module.DiffusionExecutor)
    executor.rank = 0
    executor.device_id = 0
    executor.response_queue = queue.Queue()
    executor.memory_monitor = monitor
    executor.pipeline = SimpleNamespace(
        default_generation_params={},
        extra_param_specs={},
        prepare_request=lambda req: None,
        request_warmup_cache_key=lambda req: (None,),
        _warmed_up_shapes=set(),
        run_inference=run_inference,
        classify_request_failure=lambda exc: "server",
    )
    return executor


@pytest.mark.cpu_only
def test_a_failed_request_is_reported_after_its_error_response(monkeypatch):
    """The OOM a request dies of reaches the monitor once its error response is queued."""
    executor = _executor(WorkerMemoryMonitor(device_id=0, rank=0, world_size=1))
    seen = []
    monkeypatch.setattr(
        triggers,
        "notify_error",
        lambda message=None, *, error=None, **kw: seen.append(
            (type(error), executor.response_queue.qsize())
        ),
    )
    request = SimpleNamespace(
        request_id=7, batch_info=None, params=SimpleNamespace(extra_params=None)
    )

    executor.process_request(request)

    response = executor.response_queue.get_nowait()
    assert response.request_id == 7 and "CUDA out of memory" in response.error_msg
    assert seen == [(torch.OutOfMemoryError, 1)]


@pytest.mark.cpu_only
def test_unrecoverable_ce_failure_exits_worker_after_error_response() -> None:
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError

    monitor = MagicMock()
    executor = _executor(monitor)
    failure = CeTransportUnrecoverableError("restart the process group")
    executor.pipeline.run_inference = MagicMock(side_effect=failure)
    request = SimpleNamespace(
        request_id=7, batch_info=None, params=SimpleNamespace(extra_params=None)
    )

    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group"):
        executor.process_request(request)

    response = executor.response_queue.get_nowait()
    assert response.request_id == 7 and response.error_msg == str(failure)
    monitor.report_error.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure_stage", ["inference", "handoff"])
def test_deferred_error_after_ce_retires_worker(failure_stage: str) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError

    monitor = MagicMock()
    executor = _executor(monitor)
    executor.in_client_process = False
    executor.pipeline.ulysses_ce_use_count = 0

    def run_inference(_: object) -> object:
        executor.pipeline.ulysses_ce_use_count += 1
        if failure_stage == "inference":
            raise RuntimeError("deferred CUDA failure")
        return SimpleNamespace(
            to_handle=MagicMock(side_effect=RuntimeError("CUDA handoff failed")),
            release_handles=MagicMock(),
        )

    executor.pipeline.run_inference = run_inference
    request = SimpleNamespace(
        request_id=7, batch_info=None, params=SimpleNamespace(extra_params=None)
    )

    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group"):
        executor.process_request(request)

    response = executor.response_queue.get_nowait()
    assert response.request_id == 7 and "restart the process group" in response.error_msg
    monitor.report_error.assert_not_called()


@pytest.mark.cpu_only
def test_ce_batch_handoff_failure_publishes_no_stale_ipc_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError

    monitor = MagicMock()
    executor = _executor(monitor)
    executor.in_client_process = False
    executor.pipeline.ulysses_ce_use_count = 0
    first = SimpleNamespace(to_handle=MagicMock(), release_handles=MagicMock())
    second = SimpleNamespace(
        to_handle=MagicMock(side_effect=RuntimeError("CUDA handoff failed")),
        release_handles=MagicMock(),
    )
    monkeypatch.setattr(executor_module, "split_batch_output", lambda *_: [first, second])

    def run_inference(_: object) -> object:
        executor.pipeline.ulysses_ce_use_count += 1
        return object()

    executor.pipeline.run_inference = run_inference
    request = SimpleNamespace(
        request_id=7,
        batch_info=SimpleNamespace(request_ids=(7, 8)),
        params=SimpleNamespace(extra_params=None),
    )

    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group"):
        executor.process_request(request)

    assert first.to_handle.call_count == second.to_handle.call_count == 1
    assert first.release_handles.call_count >= 1
    assert second.release_handles.call_count >= 1
    responses = [executor.response_queue.get_nowait() for _ in range(2)]
    assert [response.request_id for response in responses] == [7, 8]
    assert all(
        response.output is None and "restart the process group" in response.error_msg
        for response in responses
    )
    monitor.report_error.assert_not_called()


@pytest.mark.cpu_only
def test_loading_registers_the_pipeline_then_arms(monkeypatch):
    """The load runs inside the monitor's startup, names the weights, then arms."""
    events = []

    class _Monitor:
        @contextlib.contextmanager
        def startup(self):
            events.append("startup")
            yield
            events.append("loaded")

        def claim_weights(self, pipeline):
            events.append(("claim", pipeline))

        def arm(self):
            events.append("arm")

        def release(self):
            events.append("release")

    pipeline = torch.nn.Linear(2, 2)

    class _Loader:
        def __init__(self, args, device):
            pass

        def load(self, skip_warmup):
            events.append("load")
            return pipeline

    monkeypatch.setattr(executor_module, "PipelineLoader", _Loader)
    monkeypatch.setattr(executor_module.dist, "barrier", lambda: None)
    executor = object.__new__(executor_module.DiffusionExecutor)
    executor.rank = 1
    executor.device_id = 0
    executor.memory_monitor = _Monitor()
    executor.visual_gen_args = SimpleNamespace(compilation_config=SimpleNamespace(skip_warmup=True))

    executor._load_pipeline()

    assert events == ["startup", "load", ("claim", pipeline), "loaded", "arm"]

    # If the post-arm barrier raises, _load_pipeline releases the monitor so
    # the background listener is not leaked (critical for external-launch rank 0).
    events.clear()
    monkeypatch.setattr(
        executor_module.dist, "barrier", lambda: (_ for _ in ()).throw(RuntimeError("barrier boom"))
    )
    with pytest.raises(RuntimeError, match="barrier boom"):
        executor._load_pipeline()
    assert events == ["startup", "load", ("claim", pipeline), "loaded", "arm", "release"]


@pytest.mark.cpu_only
def test_the_worker_is_one_monitored_executor_from_load_to_shutdown(monkeypatch):
    """Loading registers the worker, arming follows the load and serves on-demand reports, and release undoes both."""
    from tensorrt_llm._torch.visual_gen import memory_monitor as mm_mod

    startup_windows = []
    real_window = triggers.startup_snapshot_window

    @contextlib.contextmanager
    def _track_window(rank=None):
        startup_windows.append(rank)
        with real_window(rank):
            yield

    monkeypatch.setattr(triggers, "startup_snapshot_window", _track_window)
    key = os.urandom(32)
    gatherer = MemoryReportGatherer("tcp://127.0.0.1:*", key, world_size=2)
    endpoint = f"tcp://127.0.0.1:{gatherer.port}"
    report_kwargs = []

    def _fake_report_now(tag, rank=None, **kw):
        report_kwargs.append((tag, rank, dict(kw)))
        return {"tag": tag, "rank": rank, "status": "ok", "groups": {}}

    monkeypatch.setattr(triggers, "report_now", _fake_report_now)
    monitor = WorkerMemoryMonitor(
        device_id=None, rank=0, world_size=2, report_addr=endpoint, report_hmac_key=key
    )
    try:
        with monitor.startup():
            assert providers.current_executor() is not None
        assert startup_windows == [0]
        assert monitor.monitored and providers.monitor_held()
        monitor.arm()
        assert triggers._armed is not None, "the default mode arms OOM reporting once loaded"

        # Rank 0 answers over the ZMQ channel; unregistered rank 1 times out with an explicit reason.
        reports = gatherer.gather(timeout=1.0)
        assert [r["rank"] for r in reports] == [0, 1]
        assert reports[0]["status"] == "ok" and reports[0]["tag"] == "on_demand"
        assert reports[1]["status"] == "unavailable"
        assert "not registered" in reports[1]["reason"]
        assert report_kwargs and report_kwargs[-1][2]["force"] is True
        assert report_kwargs[-1][2]["save"] is False

        # Concurrent gather respects its own timeout budget even while the lock is held.
        lock_held = threading.Event()
        release_lock = threading.Event()

        def _hold_lock():
            with gatherer._lock:
                lock_held.set()
                release_lock.wait(5.0)

        holder = threading.Thread(target=_hold_lock)
        holder.start()
        assert lock_held.wait(2.0)
        try:
            t0 = time.monotonic()
            bounded = gatherer.gather(timeout=0.05)
            assert time.monotonic() - t0 < 1.0
            assert [r["rank"] for r in bounded] == [0, 1]
            assert all(
                r["status"] == "unavailable"
                and "another report request is in progress" in r["reason"]
                for r in bounded
            )
        finally:
            release_lock.set()
            holder.join(timeout=2.0)

        # DiffusionRemoteClient and VisualGen expose the gathered reports and handle failure/shutdown.
        client = object.__new__(executor_module.DiffusionRemoteClient)
        client.n_workers = 2
        client._worker_failure = None
        client._memory_report_gatherer = gatherer
        vg = object.__new__(VisualGen)
        vg.args = VisualGenArgs(parallel_config=ParallelConfig(cfg_size=2))
        vg.executor = client
        assert vg.get_memory_report(timeout=0.3)[0]["status"] == "ok"

        # Concurrent shutdown clearing self.executor between check and delegation must not raise AttributeError.
        reads = [0]

        class _RacingVisualGen(VisualGen):
            @property
            def executor(self):
                reads[0] += 1
                return client if reads[0] == 1 else None

        racing_vg = object.__new__(_RacingVisualGen)
        racing_vg.args = vg.args
        assert racing_vg.get_memory_report(timeout=0.3)[0]["status"] == "ok"
        assert reads[0] == 1, "executor must be read once"

        client._worker_failure = "worker exited"
        failed = vg.get_memory_report()
        assert [r["reason"] for r in failed] == ["worker exited", "worker exited"]

        for bad_timeout in (-1.0, float("nan"), 1e10):
            with pytest.raises(ValueError, match="timeout"):
                vg.get_memory_report(timeout=bad_timeout)

        vg.executor = None
        stopped = vg.get_memory_report()
        assert [r["reason"] for r in stopped] == [
            MemoryReportGatherer.SHUTTING_DOWN,
            MemoryReportGatherer.SHUTTING_DOWN,
        ]

        # DiffusionExecutor.__init__ broadcasts (report_addr, report_hmac_key) from rank 0
        # so externally launched non-zero ranks receive the same endpoint and HMAC key.
        shared_box = []

        def _fake_broadcast(obj_list, src=0):
            if obj_list[0] != (None, None):
                shared_box[:] = [obj_list[0]]
            else:
                obj_list[0] = shared_box[0]

        with monkeypatch.context() as m:
            m.setattr(executor_module.dist, "get_world_size", lambda: 2)
            m.setattr(executor_module.dist, "broadcast_object_list", _fake_broadcast)
            m.setattr(executor_module, "ZeroMqQueue", lambda *a, **k: SimpleNamespace())
            m.setattr(executor_module.DiffusionExecutor, "_sender_loop", lambda self: None)
            m.setattr(executor_module.DiffusionExecutor, "_load_pipeline", lambda self: None)
            m.setattr(executor_module.dist, "get_rank", lambda: 0)
            exec0 = executor_module.DiffusionExecutor(
                request_queue_addr="tcp://127.0.0.1:1",
                response_queue_addr="tcp://127.0.0.1:2",
                device_id=0,
                visual_gen_args=None,
                req_hmac_key=b"a" * 32,
                resp_hmac_key=b"b" * 32,
                report_addr=endpoint,
                report_hmac_key=key,
            )
            if exec0.sender_thread is not None:
                exec0.sender_thread.join(timeout=2.0)
            m.setattr(executor_module.dist, "get_rank", lambda: 1)
            exec1 = executor_module.DiffusionExecutor(
                request_queue_addr=None,
                response_queue_addr=None,
                device_id=1,
                visual_gen_args=None,
            )
        assert exec0.memory_monitor._report_addr == endpoint
        assert exec0.memory_monitor._report_hmac_key == key
        assert exec1.memory_monitor._report_addr == endpoint
        assert exec1.memory_monitor._report_hmac_key == key

        # _drain_registrations bounds continuously readable traffic by count, deadline, and stop.
        recv_count = [0]

        class _AlwaysReadableQueue:
            socket = SimpleNamespace(poll=lambda timeout=0: 1)

            def setup_lazily(self):
                pass

            def poll(self, timeout: float = 0) -> bool:
                return True

            def _recv_data(self, return_identity=False):
                recv_count[0] += 1
                if recv_count[0] > 64:
                    raise AssertionError("unbounded registration drain")
                return ("hello", 0, recv_count[0]), b"peer-0"

        fake_gatherer = object.__new__(MemoryReportGatherer)
        fake_gatherer._world_size = 2
        fake_gatherer._queue = _AlwaysReadableQueue()
        fake_gatherer._stop = threading.Event()
        fake_gatherer._peers = {}
        fake_gatherer._peer_stamps = {}
        fake_gatherer._drain_registrations(time.monotonic() + 10.0)
        assert recv_count[0] == 16 and fake_gatherer._peers == {0: b"peer-0"}

        recv_count[0] = 0
        fake_gatherer._drain_registrations(time.monotonic() - 1.0)
        assert recv_count[0] == 0, "expired deadline must stop registration drain"

        fake_gatherer._stop.set()
        fake_gatherer._drain_registrations(time.monotonic() + 10.0)
        assert recv_count[0] == 0, "stop event must stop registration drain"

        # Worker DEALER and coordinator ROUTER recover via a local TCP proxy:
        # dropping after a gather, dropping before any gather, and freezing a live
        # pair without closing it (recovered on both ends by ZMTP heartbeats).
        class _TcpProxy:
            def __init__(self, target_port: int):
                self._target_port = target_port
                self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self._srv.bind(("127.0.0.1", 0))
                self._srv.listen(8)
                self._srv.setblocking(False)
                self.port = self._srv.getsockname()[1]
                self._stop = threading.Event()
                self._lock = threading.Lock()
                self._pairs: list[tuple[socket.socket, socket.socket]] = []
                self._frozen: list[tuple[socket.socket, socket.socket]] = []
                self._connected = threading.Event()
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

            def _run(self):
                while not self._stop.is_set():
                    with self._lock:
                        conns = [s for pair in self._pairs for s in pair]
                    rlist = [self._srv] + conns
                    try:
                        readable, _, _ = select.select(rlist, [], [], 0.02)
                    except (OSError, ValueError):
                        continue
                    for sock in readable:
                        if sock is self._srv:
                            try:
                                c, _ = self._srv.accept()
                                u = socket.create_connection(("127.0.0.1", self._target_port), 1.0)
                                c.setblocking(False)
                                u.setblocking(False)
                            except OSError:
                                continue
                            with self._lock:
                                self._pairs.append((c, u))
                                self._connected.set()
                        else:
                            peer = None
                            pair = None
                            with self._lock:
                                for p in self._pairs:
                                    if sock is p[0]:
                                        pair, peer = p, p[1]
                                        break
                                    if sock is p[1]:
                                        pair, peer = p, p[0]
                                        break
                            if pair is None or peer is None:
                                continue
                            try:
                                data = sock.recv(65536)
                            except OSError:
                                data = b""
                            if not data:
                                self._close_pair(pair)
                                continue
                            try:
                                peer.sendall(data)
                            except OSError:
                                self._close_pair(pair)

            def _close_pair(self, pair):
                with self._lock:
                    if pair in self._pairs:
                        self._pairs.remove(pair)
                for s in pair:
                    with contextlib.suppress(OSError):
                        s.close()

            def drop_connections(self):
                with self._lock:
                    pairs, self._pairs = list(self._pairs), []
                for p in pairs:
                    for s in p:
                        with contextlib.suppress(OSError):
                            s.close()

            def freeze(self) -> list[tuple[socket.socket, socket.socket]]:
                with self._lock:
                    frozen, self._pairs = list(self._pairs), []
                    self._frozen.extend(frozen)
                return frozen

            def close(self):
                self._stop.set()
                self.drop_connections()
                with self._lock:
                    frozen, self._frozen = list(self._frozen), []
                for p in frozen:
                    for s in p:
                        with contextlib.suppress(OSError):
                            s.close()
                with contextlib.suppress(OSError):
                    self._srv.close()
                self._thread.join(timeout=2.0)

        # (a) Drop proxied connection after a first gather, (b) before any gather,
        # and (c) freeze the live pair without closing it so ZMTP heartbeats recover
        # the worker and close the stale connection on the coordinator router.
        with monkeypatch.context() as m:
            m.setattr(mm_mod, "_HEARTBEAT_IVL_MS", 200)
            m.setattr(mm_mod, "_HEARTBEAT_TIMEOUT_MS", 600)
            for scenario in ("after_first_gather", "before_any_gather", "heartbeat_frozen"):
                pk = os.urandom(32)
                pg = MemoryReportGatherer("tcp://127.0.0.1:*", pk, world_size=1)
                proxy = _TcpProxy(pg.port)
                pm = WorkerMemoryMonitor(
                    device_id=None,
                    rank=0,
                    world_size=1,
                    report_addr=f"tcp://127.0.0.1:{proxy.port}",
                    report_hmac_key=pk,
                )
                pm._token = SimpleNamespace(monitored=True)
                try:
                    pm._start_report_listener()
                    assert proxy._connected.wait(2.0), scenario
                    frozen_pairs: list[tuple[socket.socket, socket.socket]] = []
                    if scenario == "after_first_gather":
                        assert pg.gather(timeout=2.0)[0]["status"] == "ok"
                        proxy.drop_connections()
                    elif scenario == "before_any_gather":
                        time.sleep(0.05)
                        proxy.drop_connections()
                    else:
                        assert pg.gather(timeout=2.0)[0]["status"] == "ok"
                        # Keep both TCP legs open while forwarding nothing; new
                        # connections still pass through once heartbeats fire.
                        frozen_pairs = proxy.freeze()
                        assert frozen_pairs
                    assert pg.gather(timeout=4.0)[0]["status"] == "ok", scenario
                    if frozen_pairs:
                        # Coordinator ROUTER heartbeat must also close the frozen leg.
                        router_leg = frozen_pairs[0][1]
                        deadline = time.monotonic() + 5.0
                        eof = False
                        while time.monotonic() < deadline:
                            ready, _, _ = select.select(
                                [router_leg], [], [], max(0.0, deadline - time.monotonic())
                            )
                            if not ready:
                                break
                            try:
                                chunk = router_leg.recv(65536)
                            except OSError:
                                eof = True
                                break
                            if chunk == b"":
                                eof = True
                                break
                        assert eof, (
                            "coordinator ROUTER must close frozen peer connection via heartbeat"
                        )
                finally:
                    pm._stop_report_listener()
                    proxy.close()
                    pg.close()

        # _stop_report_listener retains the live thread reference if a report is still in flight,
        # then clears it and stops cleanly once the report finishes.
        report_started = threading.Event()
        release_report = threading.Event()

        def _blocking_report(tag, rank=None, **kw):
            report_started.set()
            release_report.wait(10.0)
            return {"tag": tag, "rank": rank, "status": "ok", "groups": {}}

        gather_thread = None
        try:
            with monkeypatch.context() as m:
                m.setattr(triggers, "report_now", _blocking_report)
                gather_thread = threading.Thread(target=lambda: gatherer.gather(timeout=5.0))
                gather_thread.start()
                assert report_started.wait(2.0)
                live_thread = monitor._report_thread
                assert live_thread is not None
                t0 = time.monotonic()
                assert monitor._stop_report_listener() is False
                assert time.monotonic() - t0 < 5.0
                assert monitor._report_thread is live_thread and live_thread.is_alive()
                release_report.set()
                assert monitor._stop_report_listener() is True
                assert monitor._report_thread is None and not live_thread.is_alive()
        finally:
            release_report.set()
            if gather_thread is not None:
                gather_thread.join(timeout=5.0)
    finally:
        monitor.release()
        monitor.release()
        gatherer.close()
    assert not providers.monitor_held()
    assert triggers._armed is None
    assert [r["reason"] for r in gatherer.gather()] == [
        MemoryReportGatherer.SHUTTING_DOWN,
        MemoryReportGatherer.SHUTTING_DOWN,
    ]


@pytest.mark.cpu_only
def test_a_worker_started_next_to_a_monitored_executor_runs_without_the_monitor(monkeypatch):
    """The monitor follows one executor per process; a second one is not armed and answers NOT_MONITORED."""
    startup_windows = []
    monkeypatch.setattr(
        triggers,
        "startup_snapshot_window",
        lambda rank=None: startup_windows.append(rank) or contextlib.nullcontext(),
    )
    held = providers.begin_executor()
    key = os.urandom(32)
    gatherer = MemoryReportGatherer("tcp://127.0.0.1:*", key, world_size=1)
    endpoint = f"tcp://127.0.0.1:{gatherer.port}"
    monitor = WorkerMemoryMonitor(
        device_id=None, rank=0, world_size=1, report_addr=endpoint, report_hmac_key=key
    )
    try:
        with monitor.startup():
            pass
        assert not monitor.monitored
        assert startup_windows == [], "unmonitored worker must not open a startup snapshot window"
        monitor.arm()
        assert triggers._armed is None
        reports = gatherer.gather(timeout=2.0)
        assert reports == [triggers.unavailable_report(0, providers.NOT_MONITORED)]
        monitor.release()
        assert providers.monitor_held(), "the first executor still holds the monitor"
    finally:
        monitor.release()
        gatherer.close()
        providers.end_executor(held)


@pytest.mark.cpu_only
def test_a_failed_load_leaves_no_registered_worker():
    monitor = WorkerMemoryMonitor(device_id=None, rank=0, world_size=1)
    with pytest.raises(RuntimeError, match="checkpoint"):
        with monitor.startup():
            raise RuntimeError("missing checkpoint key")
    assert not providers.monitor_held()
    monitor.arm()
    assert triggers._armed is None, "a worker that failed to load is not armed"


@pytest.mark.cpu_only
def test_a_stopping_worker_releases_the_monitor_even_when_serving_raised(monkeypatch):
    """``run_diffusion_worker`` releases the monitor whichever way serving ends."""
    released = []

    class _Executor:
        def __init__(self, **kwargs):
            self.pipeline = None
            self.memory_monitor = SimpleNamespace(release=lambda: released.append(True))

        def serve_forever(self):
            raise RuntimeError("serving failed")

    for var in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.setenv(var, "0")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(executor_module, "init_torch_distributed", lambda **kwargs: None)
    monkeypatch.setattr(executor_module, "DiffusionExecutor", _Executor)

    with pytest.raises(RuntimeError, match="serving failed"):
        executor_module.run_diffusion_worker(
            rank=0,
            world_size=1,
            master_addr="127.0.0.1",
            master_port=0,
            request_queue_addr=None,
            response_queue_addr=None,
            visual_gen_args=None,
        )
    assert released == [True]


@pytest.mark.cpu_only
def test_gatherer_stays_bounded_and_preserves_identity_after_unauthenticated_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MemoryReportGatherer honors timeout, close(), and worker routing after invalid frames."""
    import zmq

    key = os.urandom(32)
    gatherer = MemoryReportGatherer("tcp://127.0.0.1:*", key, world_size=1)
    endpoint = f"tcp://127.0.0.1:{gatherer.port}"
    raw_ctx = zmq.Context()
    raw_dealer = raw_ctx.socket(zmq.DEALER)
    raw_dealer.setsockopt(zmq.LINGER, 0)
    raw_dealer.setsockopt(zmq.IDENTITY, b"unauthenticated-peer")
    monitor = None
    rejected = threading.Event()
    report_started = threading.Event()
    release_report = threading.Event()
    owned_threads: list[threading.Thread] = []
    try:
        assert gatherer._queue is not None
        orig_verify = gatherer._queue._verify_hmac

        def tracked_verify(data: bytes | memoryview, actual_hmac: bytes | memoryview) -> bool:
            valid = orig_verify(data, actual_hmac)
            if not valid:
                rejected.set()
            return valid

        gatherer._queue._verify_hmac = tracked_verify
        raw_dealer.connect(endpoint)
        raw_dealer.send(b"forged-before-gather" + b"\x00" * 32)
        assert gatherer._queue.socket is not None
        assert gatherer._queue.socket.poll(timeout=2000)

        # Independent timeout catches unbounded blocking in _drain_registrations after a drop.
        drain_box: list[list[dict]] = []
        drain_thread = threading.Thread(
            target=lambda: drain_box.append(gatherer.gather(timeout=0.3)), daemon=True
        )
        owned_threads.append(drain_thread)
        drain_thread.start()
        drain_thread.join(timeout=2.0)
        assert not drain_thread.is_alive(), (
            "gatherer.gather() blocked past timeout after an unauthenticated frame"
        )
        assert rejected.is_set()
        assert len(drain_box) == 1 and len(drain_box[0]) == 1
        assert drain_box[0][0]["status"] == "unavailable"

        def _blocking_report(tag: str, rank: int | None = None, **kw: object) -> dict:
            report_started.set()
            release_report.wait(5.0)
            return {"tag": tag, "rank": rank, "status": "ok", "groups": {}}

        monkeypatch.setattr(triggers, "report_now", _blocking_report)
        release_report.set()
        monitor = WorkerMemoryMonitor(
            device_id=None, rank=0, world_size=1, report_addr=endpoint, report_hmac_key=key
        )
        with monitor.startup():
            pass
        monitor.arm()

        valid_box: list[list[dict]] = []
        valid_thread = threading.Thread(
            target=lambda: valid_box.append(gatherer.gather(timeout=3.0)), daemon=True
        )
        owned_threads.append(valid_thread)
        valid_thread.start()
        valid_thread.join(timeout=5.0)
        assert not valid_thread.is_alive(), "gatherer.gather() blocked during valid reply"
        assert len(valid_box) == 1 and len(valid_box[0]) == 1
        assert valid_box[0][0]["status"] == "ok"
        assert valid_box[0][0]["rank"] == 0

        # With the worker reply withheld, an invalid frame during reply-wait must not
        # block past concurrent close() or leave the gatherer lock held.
        report_started.clear()
        release_report.clear()
        rejected.clear()
        reply_box: list[list[dict]] = []
        reply_thread = threading.Thread(
            target=lambda: reply_box.append(gatherer.gather(timeout=5.0)), daemon=True
        )
        owned_threads.append(reply_thread)
        reply_thread.start()
        assert report_started.wait(timeout=2.0), "worker did not start second report"
        raw_dealer.send(b"forged-during-reply-wait" + b"\x00" * 32)
        assert rejected.wait(timeout=2.0), "reply-wait loop did not reject unauthenticated frame"

        close_thread = threading.Thread(target=gatherer.close, daemon=True)
        owned_threads.append(close_thread)
        close_thread.start()
        reply_thread.join(timeout=2.0)
        assert not reply_thread.is_alive(), (
            "gatherer.gather() blocked in reply-wait loop after invalid frame"
        )
        close_thread.join(timeout=2.0)
        assert not close_thread.is_alive(), "gatherer.close() blocked on shutdown lock"
        assert len(reply_box) == 1 and len(reply_box[0]) == 1
        assert reply_box[0][0]["status"] == "unavailable"
    finally:
        release_report.set()
        gatherer._stop.set()
        report_queue = gatherer._queue
        if any(thread.is_alive() for thread in owned_threads) and report_queue is not None:
            try:
                raw_dealer.send(report_queue._prepare_data(("wake",)), flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass
        for thread in owned_threads:
            thread.join(timeout=3.0)
        all_exited = all(not thread.is_alive() for thread in owned_threads)
        if monitor is not None:
            monitor.release()
        raw_dealer.close()
        raw_ctx.term()
        if all_exited:
            gatherer.close()
        elif gatherer._queue is not None:
            gatherer._queue.abandon_on_del()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_full_mode_records_the_load_and_names_the_pipeline_weights(monkeypatch):
    """In full mode the load is a startup step, and the pipeline's weights are named."""
    monkeypatch.setenv(settings.ENV_VAR, "1")
    device = torch.cuda.current_device()
    monitor = WorkerMemoryMonitor(device_id=device, rank=0, world_size=1)
    with monitor.startup():
        pipeline = torch.nn.Linear(4096, 4096, device="cuda")
        monitor.claim_weights(pipeline)
        # A buffer the pipeline keeps outside its parameters, e.g. a workspace.
        workspace = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    try:
        monitor.arm()
        report = triggers.report_now(tag="test", rank=0, save=False)
        assert report is not None
        assert "Model weights" in report
        by_label = tagging.live_bytes_by_tag(tagging.get_frozen_map())
        assert by_label.get("WEIGHTS", 0) >= pipeline.weight.nbytes
        assert by_label.get("model", 0) >= workspace.nbytes, "the load is the 'model' step"
    finally:
        monitor.release()
    assert not providers.monitor_held()
