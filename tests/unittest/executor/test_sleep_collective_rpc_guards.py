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
"""Pure-Python guard tests for MPI sleep/wakeup and collective_rpc.

No GPU or model weights required; all CUDA/MPI/ZMQ machinery is bypassed
via object.__new__ + manual attribute injection.
"""

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, Mock, patch

import pytest

if TYPE_CHECKING:
    from tensorrt_llm.executor.worker import GenerationExecutorWorker

pytestmark = pytest.mark.cpu_only


# Sentinel used as the default sleep_config value in _make_worker so that
# callers who omit sleep_config get a truthy non-None object (simulating a
# configured SleepConfig), while callers who pass sleep_config=None test the
# "feature not enabled" guard.  Module-level placement avoids Ruff B008.
_SLEEP_CONFIG_DEFAULT = object()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_worker(backend="pytorch", world_size=1, sleep_config=_SLEEP_CONFIG_DEFAULT):
    """Construct a BaseWorker shell without triggering MPI/CUDA init."""
    from tensorrt_llm.executor.base_worker import BaseWorker

    w = object.__new__(BaseWorker)
    w.doing_shutdown = True
    w._backend = backend
    w.llm_args = SimpleNamespace(
        backend=backend,
        parallel_config=SimpleNamespace(world_size=world_size),
        sleep_config=sleep_config,
    )
    w.engine = SimpleNamespace(
        begin_sleep_transition=MagicMock(),
        complete_sleep_transition=MagicMock(),
        abort_sleep_transition=MagicMock(),
        begin_wakeup_transition=MagicMock(),
        complete_wakeup_transition=MagicMock(),
        abort_wakeup_transition=MagicMock(),
        fail_sleep_wakeup_transition=MagicMock(),
        validate_sleep_tags=MagicMock(),
        validate_sleep_config=MagicMock(),
        invalidate_v1_prefix_cache_for_sleep=MagicMock(),
    )
    return w


class TestRegisteredV2KvCacheSleepRejection:
    @pytest.mark.parametrize("external_kv", ["transceiver", "connector"])
    def test_rejection_keeps_v2_and_allows_weights_only(self, external_kv: str) -> None:
        from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, KvCacheConfig, SleepConfig

        creator = object.__new__(KvCacheCreator)
        creator._max_beam_width = 1
        creator._llm_args = SimpleNamespace(sleep_config=SleepConfig())
        model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"], num_hidden_layers=2
            ),
            sparse_attention_config=None,
        )
        selected = creator._validate_or_fallback_kv_cache_manager_v2(
            KVCacheManagerV2, model_config, KvCacheConfig(use_kv_cache_manager_v2=True)
        )
        assert selected is KVCacheManagerV2
        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = issubclass(selected, KVCacheManagerV2)
        manager = executor.kv_cache_manager = MagicMock(spec=selected)
        executor.resource_manager = SimpleNamespace(resource_managers={"main": manager})
        executor.kv_cache_transceiver = object() if external_kv == "transceiver" else None
        executor.kv_connector_manager = (
            SimpleNamespace(capacity_only=False) if external_kv == "connector" else None
        )
        executor.executor_request_queue = MagicMock()

        with pytest.raises(NotImplementedError, match="memory re-registration"):
            executor.begin_sleep_transition([ExecutorMemoryType.KV_CACHE])

        assert executor._is_kv_manager_v2
        assert executor.kv_cache_manager is manager
        manager.release_memory.assert_not_called()
        executor.executor_request_queue.begin_sleep_transition.assert_not_called()
        executor.begin_sleep_transition([ExecutorMemoryType.MODEL_WEIGHTS_MAIN])
        executor.executor_request_queue.begin_sleep_transition.assert_called_once()

    @pytest.mark.parametrize("use_v2", [False, True])
    @pytest.mark.parametrize("has_transceiver", [False, True])
    @pytest.mark.parametrize("connector_capacity_only", [None, False, True])
    @pytest.mark.parametrize("tags", [["kv_cache"], ["model", "kv_cache"], ["model"]])
    def test_validation_conditions(self, use_v2, has_transceiver, connector_capacity_only, tags):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = use_v2
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        executor.resource_manager = SimpleNamespace(
            resource_managers={"main": MagicMock(spec=KVCacheManagerV2)} if use_v2 else {}
        )
        executor.kv_cache_transceiver = object() if has_transceiver else None
        executor.kv_connector_manager = (
            None
            if connector_capacity_only is None
            else SimpleNamespace(capacity_only=connector_capacity_only)
        )
        parsed_tags = [ExecutorMemoryType(tag) for tag in tags]
        should_raise = (
            use_v2 and "kv_cache" in tags and (has_transceiver or connector_capacity_only is False)
        )

        if should_raise:
            with pytest.raises(
                NotImplementedError,
                match="memory re-registration",
            ):
                executor.validate_sleep_tags(parsed_tags)
        else:
            executor.validate_sleep_tags(parsed_tags)

    def test_connector_rejected_before_admission_changes(self):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = True
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        executor.resource_manager = SimpleNamespace(
            resource_managers={"main": MagicMock(spec=KVCacheManagerV2)}
        )
        executor.kv_cache_transceiver = None
        executor.kv_connector_manager = SimpleNamespace(capacity_only=False)
        executor.executor_request_queue = MagicMock()

        with pytest.raises(NotImplementedError, match="connector"):
            executor.begin_sleep_transition([ExecutorMemoryType.KV_CACHE])

        executor.executor_request_queue.begin_sleep_transition.assert_not_called()

    def test_rejected_before_transition_or_mpi_dispatch(self):
        worker = _make_worker(world_size=2)
        worker.engine.validate_sleep_tags.side_effect = NotImplementedError(
            "remote memory re-registration"
        )

        with pytest.raises(
            NotImplementedError,
            match="remote memory re-registration",
        ):
            worker.sleep(["kv_cache"])

        worker.engine.begin_sleep_transition.assert_not_called()


class TestV1PrefixCacheInvalidation:
    @pytest.mark.parametrize(
        "use_v2,enable_reuse,tags,restore_mode,should_reset",
        [
            (False, True, ["kv_cache"], "NONE", True),
            (False, True, ["kv_cache"], "MEMSET", True),
            (False, True, ["kv_cache"], "CPU", False),
            (False, True, ["model"], "NONE", False),
            (True, True, ["kv_cache"], "NONE", False),
            (False, False, ["kv_cache"], "NONE", False),
        ],
    )
    def test_invalidation_conditions(self, use_v2, enable_reuse, tags, restore_mode, should_reset):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

        executor = object.__new__(PyExecutor)
        executor._is_kv_manager_v2 = use_v2
        executor.enable_kv_cache_reuse = enable_reuse
        executor.llm_args = SimpleNamespace(
            sleep_config=SleepConfig(restore_modes={ExecutorMemoryType.KV_CACHE: restore_mode})
        )
        executor.reset_prefix_cache = MagicMock()

        executor.invalidate_v1_prefix_cache_for_sleep([ExecutorMemoryType(tag) for tag in tags])

        assert executor.reset_prefix_cache.called is should_reset


def _make_proxy(cls_name, model_world_size=1, rpc_client=None):
    """Construct an IPC or RPC proxy shell without triggering ZMQ/MPI init."""
    if cls_name == "ipc":
        from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

        p = object.__new__(GenerationExecutorProxy)
        p.workers_started = False
    else:
        from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy

        p = object.__new__(GenerationExecutorRpcProxy)
    p.model_world_size = model_world_size
    p.rpc_client = rpc_client
    return p


# ---------------------------------------------------------------------------
# BaseWorker.sleep() / wakeup()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["sleep", "wakeup"])
class TestBaseWorkerSleepGuards:
    """Guard-path tests for BaseWorker.sleep() and wakeup()."""

    def test_wrong_backend_raises(self, method):
        """Raises ValueError when backend is not 'pytorch'."""
        w = _make_worker(backend="tensorrt")
        with pytest.raises(ValueError, match="only available for the PyTorch"):
            getattr(w, method)(["kv_cache"])

    def test_missing_sleep_config_raises(self, method):
        """Raises ValueError when sleep_config is not set on llm_args."""
        w = _make_worker(sleep_config=None)
        with pytest.raises(ValueError, match="Sleep feature is not enabled"):
            getattr(w, method)(["kv_cache"])

    def test_multirank_dispatches_to_helper(self, method):
        """world_size > 1 must route to _multi_rank_sleep_wakeup, not raise.

        The precondition check no longer blocks multi-rank; the helper
        handles coordination via the control communicator.
        """
        from unittest.mock import patch

        w = _make_worker(world_size=2)
        with patch.object(w, "_multi_rank_sleep_wakeup") as mock_helper:
            getattr(w, method)(["kv_cache"])
        mock_helper.assert_called_once()
        call_action, call_tags = mock_helper.call_args[0]
        assert call_action == method
        assert len(call_tags) == 1
        getattr(w.engine, f"begin_{method}_transition").assert_called_once_with(call_tags)
        getattr(w.engine, f"complete_{method}_transition").assert_called_once_with()
        getattr(w.engine, f"abort_{method}_transition").assert_not_called()

    def test_multirank_recoverable_failure_restores_admission(self, method):
        """A helper failure before mutation restores the prior admission state."""
        from unittest.mock import patch

        w = _make_worker(world_size=2)
        with (
            patch.object(
                w,
                "_multi_rank_sleep_wakeup",
                side_effect=RuntimeError("prepare failed"),
            ),
            pytest.raises(RuntimeError, match="prepare failed"),
        ):
            getattr(w, method)(["kv_cache"])

        getattr(w.engine, f"abort_{method}_transition").assert_called_once_with()
        getattr(w.engine, f"complete_{method}_transition").assert_not_called()
        w.engine.fail_sleep_wakeup_transition.assert_not_called()

    def test_backend_checked_before_sleep_config(self, method):
        """Backend check fires even when sleep_config is also absent."""
        w = _make_worker(backend="tensorrt", sleep_config=None)
        with pytest.raises(ValueError, match="only available for the PyTorch"):
            getattr(w, method)(["kv_cache"])

    def test_sleep_config_check_fires_for_multirank(self, method):
        """sleep_config check fires even for multi-rank callers.

        The precondition check runs before the world_size dispatch, so a
        multi-rank caller without sleep_config still gets an actionable error.
        """
        w = _make_worker(world_size=2, sleep_config=None)
        with pytest.raises(ValueError, match="Sleep feature is not enabled"):
            getattr(w, method)(["kv_cache"])


class TestBaseWorkerRetrySemantics:
    def test_releasing_an_already_parked_tag_is_a_noop(self):
        w = _make_worker()
        w.engine.get_memory_status = MagicMock(
            return_value={
                "state": "parked",
                "parked_tags": ["model"],
            }
        )

        w.sleep(["model"])

        w.engine.begin_sleep_transition.assert_not_called()

    def test_releasing_an_additional_tag_while_parked_conflicts(self):
        w = _make_worker()
        w.engine.get_memory_status = MagicMock(
            return_value={
                "state": "parked",
                "parked_tags": ["model"],
            }
        )

        with pytest.raises(RuntimeError, match="additional tags"):
            w.sleep(["model", "kv_cache"])

    def test_resuming_active_tags_is_a_noop(self):
        w = _make_worker()
        w.engine.get_memory_status = MagicMock(
            return_value={
                "state": "running",
                "parked_tags": [],
            }
        )

        w.wakeup(["model"])

        w.engine.begin_wakeup_transition.assert_not_called()

    def test_resuming_mixed_parked_and_active_tags_restores_only_parked(self):
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        from tensorrt_llm.llmapi import ExecutorMemoryType

        w = _make_worker()
        w.doing_shutdown = True
        w.engine.get_memory_status = MagicMock(
            return_value={
                "state": "parked",
                "parked_tags": ["model"],
            }
        )

        @contextmanager
        def _noop_control_action():
            yield None

        w.engine._sleep_wakeup_lock = threading.Lock()
        w.engine.control_action = _noop_control_action

        with (
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag") as materialize,
            patch("torch.cuda.synchronize"),
        ):
            w.wakeup(["model", "kv_cache"])

        expected = [ExecutorMemoryType.MODEL_ENGINE_MAIN]
        w.engine.begin_wakeup_transition.assert_called_once_with(expected)
        materialize.assert_called_once_with(*expected, resource=w.engine, deadline=None)
        w.engine.complete_wakeup_transition.assert_called_once_with()

    def test_transitional_state_rejects_operations(self):
        w = _make_worker()
        w.engine.get_memory_status = MagicMock(
            return_value={
                "state": "parking",
                "parked_tags": [],
            }
        )

        with pytest.raises(RuntimeError, match="state is 'parking'"):
            w.sleep(["model"])


# ---------------------------------------------------------------------------
# _multi_rank_sleep_wakeup serialisation via _sleep_wakeup_lock
# ---------------------------------------------------------------------------


class TestMultiRankSleepWakeupLock:
    """Verify that _multi_rank_sleep_wakeup holds engine._sleep_wakeup_lock.

    The lock prevents two concurrent RPC calls from interleaving their
    control_action + _sleep_wakeup_comm send/recv sequences.  We test this by
    spying on the lock's __enter__/__exit__ calls while driving
    _multi_rank_sleep_wakeup directly (bypassing the sleep/wakeup dispatch
    layer), with all MPI/CUDA machinery stubbed out.
    """

    def _make_multi_rank_worker(self):
        """BaseWorker shell wired for a 2-rank deployment."""
        import threading
        from contextlib import contextmanager

        from tensorrt_llm.executor.base_worker import BaseWorker

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w._backend = "pytorch"
        w.rank = 0
        w.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=2),
            sleep_config=object(),
        )

        # A real lock so the actual acquire/release semantics are exercised.
        real_lock = threading.Lock()
        lock_events: list = []

        class SpyLock:
            """Wraps a real Lock and records enter/exit order."""

            def __enter__(self_inner):
                lock_events.append("acquire")
                return real_lock.__enter__()

            def __exit__(self_inner, *args):
                lock_events.append("release")
                return real_lock.__exit__(*args)

        # Stub out _sleep_wakeup_comm; send captures op_id, recv returns ok ACK.
        class MockComm:
            def __init__(self):
                self.op_id = None
                self.phase_by_source = {}

            def send(self, payload, *args, **kwargs):
                self.op_id = payload.get("op_id", self.op_id)
                dest = kwargs.get("dest")
                if dest is not None:
                    self.phase_by_source[dest] = payload.get("action")

            def iprobe(self, *args, **kwargs):
                return True

            def recv(self, *args, **kwargs):
                source = kwargs.get("source")
                return {
                    "status": "ok",
                    "op_id": self.op_id,
                    "phase": self.phase_by_source.get(source),
                }

        mock_comm = MockComm()

        @contextmanager
        def _noop_control_action(**kwargs):
            yield None

        w.engine = SimpleNamespace(
            _sleep_wakeup_lock=SpyLock(),
            _sleep_wakeup_comm=mock_comm,
            control_action=_noop_control_action,
        )

        return w, lock_events

    def test_lock_acquired_and_released(self):
        """_sleep_wakeup_lock must be acquired before and released after.

        Covers the full control_action + send/recv sequence.
        """
        from unittest.mock import patch

        w, lock_events = self._make_multi_rank_worker()

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

            w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        assert lock_events == ["acquire", "release"], (
            f"Expected ['acquire', 'release'], got {lock_events}"
        )

    def test_concurrent_calls_do_not_interleave(self):
        """Two concurrent _multi_rank_sleep_wakeup calls must not overlap.

        We use a threading.Barrier to maximise the chance of a race, then
        check that the critical section (between acquire and release) is
        never entered by both threads simultaneously.

        All CUDA/VMM patches are applied once in the main thread so both
        worker threads share the same mock objects.  Per-thread patch contexts
        for the same globals can restore each other's mocks in the wrong order
        and leave patched state behind for later tests.
        """
        import threading
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        w, _ = self._make_multi_rank_worker()

        overlap_detected = threading.Event()
        inside = threading.Event()  # set while a thread is in the critical sec.

        def slow_send(*args, **kwargs):
            """Simulate work inside the critical section."""
            payload = args[0]
            w.engine._sleep_wakeup_comm.op_id = payload.get(
                "op_id", w.engine._sleep_wakeup_comm.op_id
            )
            if inside.is_set():
                overlap_detected.set()
            inside.set()
            import time

            time.sleep(0.01)
            inside.clear()

        w.engine._sleep_wakeup_comm.send = slow_send
        barrier = threading.Barrier(2)
        thread_exceptions: list = []

        def run():
            barrier.wait()
            try:
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])
            except Exception as exc:  # noqa: BLE001
                thread_exceptions.append(exc)

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            t1 = threading.Thread(target=run)
            t2 = threading.Thread(target=run)
            t1.start()
            t2.start()
            t1.join()
            t2.join()

        if thread_exceptions:
            raise AssertionError(
                f"Worker thread(s) raised unexpected exceptions: {thread_exceptions}"
            )
        assert not overlap_detected.is_set(), (
            "Two _multi_rank_sleep_wakeup calls overlapped in the critical "
            "section; _sleep_wakeup_lock is not being held correctly."
        )


# ---------------------------------------------------------------------------
# _multi_rank_sleep_wakeup protocol error paths
# ---------------------------------------------------------------------------


def _make_proto_worker(recv_responses, world_size=3):
    """Return a BaseWorker shell whose _sleep_wakeup_comm drives recv_responses.

    ``recv_responses`` is a list consumed left-to-right by each recv() call.
    send() is a no-op.  The engine has a real Lock and a no-op control_action.
    ``world_size`` defaults to 3 so tests cover more than one peer ACK.
    """
    import threading
    from contextlib import contextmanager

    from tensorrt_llm.executor.base_worker import BaseWorker

    responses = list(recv_responses)

    w = object.__new__(BaseWorker)
    w.doing_shutdown = True
    w._backend = "pytorch"
    w.rank = 0
    w.llm_args = SimpleNamespace(
        backend="pytorch",
        parallel_config=SimpleNamespace(world_size=world_size),
        sleep_config=object(),
    )

    recv_calls: list = []

    class FakeComm:
        def __init__(self):
            self.op_id = None
            self.phase_by_source = {}

        def send(self, payload, *args, **kwargs):
            self.op_id = payload.get("op_id", self.op_id)
            dest = kwargs.get("dest")
            if dest is not None:
                self.phase_by_source[dest] = payload.get("action")

        def iprobe(self, *args, **kwargs):
            return True

        def recv(self, source, tag):
            recv_calls.append(source)
            ack = responses.pop(0) if responses else {"status": "ok"}
            ack.setdefault("op_id", self.op_id)
            ack.setdefault("phase", self.phase_by_source.get(source))
            return ack

    @contextmanager
    def _noop_control_action(**kwargs):
        yield None

    w.engine = SimpleNamespace(
        _sleep_wakeup_lock=threading.Lock(),
        _sleep_wakeup_comm=FakeComm(),
        control_action=_noop_control_action,
    )
    return w, recv_calls


class TestMultiRankAckErrorPropagation:
    """Peer ACK errors must surface in the RuntimeError raised by _multi_rank_sleep_wakeup().

    Covers both single-peer and multi-peer error aggregation.
    """

    @pytest.mark.parametrize(
        "peer_backup", [{"host_backup_bytes": 4, "disk_backup_bytes": 8}, None]
    )
    def test_managed_sleep_requires_backup_counts_from_every_rank(
        self,
        peer_backup: dict[str, int] | None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch

        from tensorrt_llm._torch import virtual_memory
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
        from tensorrt_llm.executor.standby import StandbyInstance
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [{"status": "ok"}, {"status": "ok", "backup": peer_backup}], world_size=2
        )
        queue = worker.engine.executor_request_queue = ExecutorRequestQueue(
            SimpleNamespace(rank=0), 2, False, 0
        )
        owner = queue.standby = StandbyInstance(queue, "active")
        owner.thread.authorized = True
        monkeypatch.setattr(owner, "begin_mutation", Mock())
        comm = worker.engine._sleep_wakeup_comm
        comm.send = Mock(wraps=comm.send)

        worker._fail_stop_divergent_sleep_wakeup = Mock()
        monkeypatch.setattr(virtual_memory, "release_with_tag", Mock())
        monkeypatch.setattr(
            virtual_memory,
            "backup_bytes",
            lambda tags: {"host_backup_bytes": 10, "disk_backup_bytes": 20},
            raising=False,
        )
        monkeypatch.setattr(torch.cuda, "synchronize", Mock())
        monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
        if peer_backup is None:
            with pytest.raises(RuntimeError, match="invalid backup counts"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])
            worker._fail_stop_divergent_sleep_wakeup.assert_called_once()
        else:
            worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])
            assert owner.backup == {"host_backup_bytes": 14, "disk_backup_bytes": 28}
        prepare = comm.send.call_args_list[0].args[0]
        assert prepare["standby"] and prepare["managed"]

    @pytest.mark.parametrize("action", ["sleep", "wakeup"])
    def test_disk_io_overlaps_peer_and_allows_slow_ack(
        self, action: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.executor import base_worker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

        worker, _ = _make_proto_worker([], world_size=2)
        worker.engine.llm_args = worker.llm_args
        worker.llm_args.sleep_config = SleepConfig(
            disk_backup_dir="/scratch", restore_modes={"model_weights": "DISK", "kv_cache": "NONE"}
        )
        assert not py_executor._sleep_wakeup_profile(worker.engine, [ExecutorMemoryType.KV_CACHE])[
            1
        ]
        comm = worker.engine._sleep_wakeup_comm
        phases = py_executor._SleepWakeupAction
        io_phase = phases.COMMIT if action == "sleep" else phases.MATERIALIZE
        now = [100.0]
        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _: None)
        monkeypatch.setattr(base_worker, "time", clock)
        monkeypatch.setattr(py_executor, "time", clock)
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 30.0)
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        tags = [ExecutorMemoryType.KV_CACHE, ExecutorMemoryType.MODEL_WEIGHTS_MAIN]

        def release_native(selected: tuple) -> None:
            assert selected == tuple(tags)
            assert comm.phase_by_source[1] == phases.PREPARE

        def local_io(*args: object, **kwargs: object) -> None:
            assert comm.phase_by_source[1] == io_phase
            now[0] += 20

        def probe(source: int, tag: object) -> bool:
            if comm.phase_by_source[source] == io_phase and now[0] == 120:
                now[0] += 35
                return False
            return True

        worker.engine.release_memory = Mock(side_effect=release_native)
        comm.iprobe = probe
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.empty_cache"),
            patch("gc.collect"),
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag", side_effect=local_io
            ) as write,
            patch(
                "tensorrt_llm._torch.virtual_memory.materialize_with_tag", side_effect=local_io
            ) as read,
        ):
            worker._multi_rank_sleep_wakeup(action, tags)
        if action == "sleep":
            worker.engine.release_memory.assert_called_once()
            write.assert_called_once_with(*tags)
        else:
            read.assert_called_once_with(*tags, resource=worker.engine, deadline=None)
        assert now[0] == 155
        worker._fail_stop_divergent_sleep_wakeup.assert_not_called()

    @pytest.mark.parametrize("peer_ready", [True, False])
    def test_mnnvl_waits_for_materialization(self, monkeypatch, peer_ready):
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        action = py_executor._SleepWakeupAction
        reply = {"status": "ok"} if peer_ready else {"status": "error", "error": "out of memory"}
        worker, _ = _make_proto_worker(
            [{"status": "ok", "has_mnnvl_resources": True, "rebuilding_v2_kv": True}, reply],
            world_size=2,
        )
        comm = worker.engine._sleep_wakeup_comm
        phases = []
        send = comm.send
        polls = 0

        def observe(payload, **kwargs):
            phases.append(payload["action"])
            if payload["action"] == action.COMMIT:
                assert polls == 3 and payload["materialized"]
            send(payload, **kwargs)

        def ready(source, tag):
            nonlocal polls
            if comm.phase_by_source[source] == action.MATERIALIZE:
                polls += 1
                return polls >= 3
            return True

        comm.send, comm.iprobe = observe, ready
        worker.engine._run_mnnvl_checkpoint_resources = Mock()
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S", 0.0)
        tags = [ExecutorMemoryType.KV_CACHE, ExecutorMemoryType.MODEL_ENGINE_MAIN]
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag") as materialize,
        ):
            if peer_ready:
                worker._multi_rank_sleep_wakeup("wakeup", tags)
                assert phases == [action.PREPARE, action.MATERIALIZE, action.COMMIT]
                worker.engine._run_mnnvl_checkpoint_resources.assert_called_once_with(
                    action.WAKEUP, tags
                )
            else:
                with pytest.raises(RuntimeError, match="out of memory"):
                    worker._multi_rank_sleep_wakeup("wakeup", tags)
                assert phases == [action.PREPARE, action.MATERIALIZE]
                worker.engine._run_mnnvl_checkpoint_resources.assert_not_called()
                worker._fail_stop_divergent_sleep_wakeup.assert_called_once()
            materialize.assert_called_once_with(*tags, resource=worker.engine, deadline=None)

    def test_wakeup_commit_waits_without_fixed_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Wait for slow reconstruction without relaxing the PREPARE deadline.

        Args:
            monkeypatch: Fixture used to make bounded ACK waits expire immediately.
        """
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, received = _make_proto_worker(
            [{"status": "ok", "rebuilding_v2_kv": True}, {"status": "ok"}], world_size=3
        )
        comm = worker.engine._sleep_wakeup_comm
        polls = 0

        def probe(source: int, tag: object) -> bool:
            """Delay only the COMMIT acknowledgement past the bounded timeout."""
            nonlocal polls
            if (
                source == 1
                and comm.phase_by_source[source] == py_executor._SleepWakeupAction.COMMIT
            ):
                polls += 1
                return polls > 2
            return True

        comm.iprobe = probe
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S", 0.0)
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag") as materialize,
        ):
            worker._multi_rank_sleep_wakeup("wakeup", [ExecutorMemoryType.KV_CACHE])
        assert polls == 3
        assert received == [1, 2, 2, 1]
        materialize.assert_called_once()

    @pytest.mark.parametrize(
        "profile", ["weights_only", "v1_kv", "v2_leader_only", "mnnvl_after_materialize"]
    )
    def test_wakeup_without_v2_reconstruction_times_out(self, monkeypatch, profile):
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        mnnvl = profile == "mnnvl_after_materialize"
        worker, _ = _make_proto_worker(
            [{"status": "ok", "has_mnnvl_resources": mnnvl, "rebuilding_v2_kv": mnnvl}],
            world_size=2,
        )
        worker.engine._kv_memory_resources = lambda: () if profile == "v1_kv" else (object(),)
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        comm = worker.engine._sleep_wakeup_comm
        # PREPARE succeeds; the first COMMIT poll misses its deadline.
        comm.iprobe = Mock(side_effect=[True, True, False] if mnnvl else [True, False])
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        tag = (
            ExecutorMemoryType.MODEL_WEIGHTS_MAIN
            if profile == "weights_only"
            else ExecutorMemoryType.KV_CACHE
        )
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            pytest.raises(
                RuntimeError, match=r"Timed out waiting for wake .* ACK from ranks \[1\]"
            ),
        ):
            worker._multi_rank_sleep_wakeup("wakeup", [tag])
        worker._fail_stop_divergent_sleep_wakeup.assert_called_once()

    @pytest.mark.parametrize("transport_error", [False, True])
    def test_wakeup_failure_not_hidden_by_silent_rank(self, transport_error):
        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, received = _make_proto_worker(
            [{"status": "ok"} for _ in range(3)] + [{"status": "error", "error": "peer failed"}],
            world_size=4,
        )
        comm = worker.engine._sleep_wakeup_comm
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        silent_polls = 0

        def probe(source, tag):
            nonlocal silent_polls
            if comm.phase_by_source[source] == _SleepWakeupAction.COMMIT:
                if source == 1:
                    silent_polls += 1
                    assert silent_polls == 1, "blocked on the silent rank"
                    return False
                if source == 2 and transport_error:
                    raise RuntimeError("peer failed")
            return True

        comm.iprobe = probe
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            pytest.raises(RuntimeError, match="peer failed"),
        ):
            worker._multi_rank_sleep_wakeup("wakeup", [ExecutorMemoryType.KV_CACHE])
        worker._fail_stop_divergent_sleep_wakeup.assert_called_once()

        assert silent_polls == 1
        assert received == ([1, 2, 3] if transport_error else [1, 2, 3, 2])

    def test_rebuilding_peer_does_not_extend_another_peers_deadline(self, monkeypatch):
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [{"status": "ok", "rebuilding_v2_kv": True}, {"status": "ok"}], world_size=3
        )
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        # Both peers prepare, then neither replies to the first COMMIT poll.
        worker.engine._sleep_wakeup_comm.iprobe = Mock(side_effect=[True, True, False, False])
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            pytest.raises(RuntimeError, match=r"ACK from ranks \[2\]"),
        ):
            worker._multi_rank_sleep_wakeup("wakeup", [ExecutorMemoryType.KV_CACHE])
        worker._fail_stop_divergent_sleep_wakeup.assert_called_once()

    @pytest.mark.parametrize("recovered", [False, True])
    @pytest.mark.parametrize("reuse_state_changed", [False, True])
    def test_local_release_abort_requires_proven_recovery(self, recovered, reuse_state_changed):
        from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, received = _make_proto_worker([{"status": "ok"} for _ in range(4)])
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        error = (
            MemoryReleaseAbortedError("release failed", reuse_state_changed=reuse_state_changed)
            if recovered
            else RuntimeError("release failed")
        )
        with (
            patch("torch.cuda.synchronize"),
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=error,
            ),
            pytest.raises(RuntimeError, match="release failed"),
        ):
            worker._multi_rank_sleep_wakeup(
                "sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN, ExecutorMemoryType.KV_CACHE]
            )

        assert len(received) == 4
        assert worker._fail_stop_divergent_sleep_wakeup.call_count == int(
            not recovered or reuse_state_changed
        )

    def test_capacity_failure_aborts_peers_before_release(self):
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, received = _make_proto_worker([{"status": "ok"} for _ in range(4)])
        worker.engine.validate_memory_release = Mock(
            side_effect=RuntimeError("insufficient offload capacity")
        )
        worker._fail_stop_divergent_sleep_wakeup = Mock()
        with (
            patch("torch.cuda.synchronize"),
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            pytest.raises(RuntimeError, match="insufficient offload capacity"),
        ):
            worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        release.assert_not_called()
        assert len(received) == 4
        worker._fail_stop_divergent_sleep_wakeup.assert_not_called()

    def test_peer_error_ack_raises(self):
        """A non-ok ACK from a peer rank must cause RuntimeError with detail."""
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        # Two peers (world_size=3): rank-1 ok, rank-2 error.
        responses = [
            {"status": "ok"},
            {"status": "error", "error": "rank 2 exploded"},
        ]
        w, _ = _make_proto_worker(responses)

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="rank 2 exploded"):
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

    def test_multiple_peer_errors_aggregated(self):
        """Errors from several peers must all appear in the raised message."""
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        responses = [
            {"status": "error", "error": "rank 1 OOM"},
            {"status": "error", "error": "rank 2 OOM"},
        ]
        w, _ = _make_proto_worker(responses)

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        msg = str(exc_info.value)
        assert "rank 1 OOM" in msg
        assert "rank 2 OOM" in msg


class TestMnnvlSleepWakeupCoordination:
    """Native MNNVL hooks enter COMMIT collectively and remain tag-scoped."""

    def test_pyexecutor_discovers_shared_native_resource_once(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from tensorrt_llm._torch.moe.fused_moe.communication.base import CheckpointableCommunication
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        class FutureCheckpointCommunication:
            def __init__(self, resource_key):
                self.resource_key = resource_key
                self.checkpoint_prepare = Mock()
                self.checkpoint_restore = Mock()

            def checkpoint_resource_key(self):
                return self.resource_key

        shared_resource_key = object()
        resources = []
        modules = []
        for _ in range(2):
            resource = FutureCheckpointCommunication(shared_resource_key)
            assert isinstance(resource, CheckpointableCommunication)
            resources.append(resource)
            modules.append(SimpleNamespace(comm=resource))

        executor = object.__new__(PyExecutor)
        executor.model_engine = SimpleNamespace(model=SimpleNamespace(modules=lambda: modules))
        executor.draft_model_engine = None

        tags = [ExecutorMemoryType.MODEL_ENGINE_MAIN]
        assert executor._mnnvl_checkpoint_resources(tags) == [resources[0]]
        executor._run_mnnvl_checkpoint_resources(_SleepWakeupAction.SLEEP, tags)
        resources[0].checkpoint_prepare.assert_called_once_with()
        resources[1].checkpoint_prepare.assert_not_called()
        assert not executor._has_mnnvl_checkpoint_resources([ExecutorMemoryType.KV_CACHE])

    def test_allreduce_sleep_uses_fabric_workspaces_and_their_tp_comm(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torch

        from tensorrt_llm._torch.distributed import ops
        from tensorrt_llm._torch.distributed.mnnvl_fused_allreduce import _SlotWorkspace
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        def make_workspace(fabric_handle: bool) -> dict:
            return {
                "handle": Mock(),
                "comm": Mock(),
                "use_fabric_handle": fabric_handle,
                "buffer_flags_tag": None,
            }

        fabric, captured, ipc = (make_workspace(value) for value in (True, True, False))
        mapping = object()
        monkeypatch.setattr(ops.MNNVLAllReduce, "allreduce_mnnvl_workspaces", {mapping: fabric})
        monkeypatch.setattr(
            ops.MNNVLAllReduce, "allreduce_mnnvl_retired_workspaces", {mapping: [captured, ipc]}
        )
        monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
        reset = Mock()
        monkeypatch.setattr(ops, "_initialize_allreduce_mnnvl_protocol", reset)

        slot = object.__new__(_SlotWorkspace)
        slot.handle = Mock()
        slot.state_tag = str(ExecutorMemoryType.MODEL_ENGINE_MAIN)
        slot.use_fabric_handle = True
        with torch.inference_mode():
            slot._buffers = (torch.ones(3), Mock())
            slot.state = torch.ones(1, dtype=torch.int32)
        monkeypatch.setattr(torch.cuda, "synchronize", Mock())
        layers = torch.nn.ModuleList()
        for _ in range(2):
            layer = object.__new__(ops.MNNVLAllReduce)
            torch.nn.Module.__init__(layer)
            layer.mapping = mapping
            layer.fused_norm = SimpleNamespace(slot=slot)
            layers.append(layer)
        executor = object.__new__(PyExecutor)
        executor.model_engine = SimpleNamespace(model=layers)
        executor.draft_model_engine = None
        tags = [ExecutorMemoryType.MODEL_ENGINE_MAIN]
        executor.executor_request_queue = SimpleNamespace(standby=None)
        executor.validate_sleep_config(tags)
        assert not executor._has_mnnvl_checkpoint_resources(tags)
        control = executor.executor_request_queue.standby = SimpleNamespace(
            thread=SimpleNamespace()
        )
        executor.validate_sleep_config(tags)
        assert not executor._has_mnnvl_checkpoint_resources(tags)
        executor._run_mnnvl_checkpoint_resources(_SleepWakeupAction.SLEEP, tags)
        slot.handle.checkpoint_prepare.assert_not_called()
        control.thread.authorized = True
        assert not executor._has_mnnvl_checkpoint_resources([ExecutorMemoryType.KV_CACHE])
        for current, retired in ((fabric, [captured, ipc]), (ipc, [captured])):
            monkeypatch.setattr(
                ops.MNNVLAllReduce, "allreduce_mnnvl_workspaces", {mapping: current}
            )
            monkeypatch.setattr(
                ops.MNNVLAllReduce, "allreduce_mnnvl_retired_workspaces", {mapping: retired}
            )
            with pytest.raises(
                ValueError, match="MNNVL workspace sleep requires fabric memory handles"
            ):
                executor.validate_sleep_config(tags)
            for workspace in (fabric, captured, ipc):
                workspace["handle"].checkpoint_prepare.assert_not_called()
        monkeypatch.setattr(ops.MNNVLAllReduce, "allreduce_mnnvl_workspaces", {mapping: fabric})
        monkeypatch.setattr(
            ops.MNNVLAllReduce, "allreduce_mnnvl_retired_workspaces", {mapping: [captured]}
        )
        extra = ExecutorMemoryType.EXTRA_RESOURCES
        fabric["buffer_flags_tag"] = str(extra)
        slot.use_fabric_handle = False
        with pytest.raises(ValueError, match="requires fabric memory handles"):
            executor.validate_sleep_config(tags)
        slot.use_fabric_handle = True
        executor.validate_sleep_config([*tags, extra])
        executor._run_mnnvl_checkpoint_resources(_SleepWakeupAction.SLEEP, [*tags, extra])
        executor._run_mnnvl_checkpoint_resources(_SleepWakeupAction.WAKEUP, tags)
        fabric["handle"].checkpoint_restore.assert_not_called()
        reset.assert_called_once_with(captured, converge_errors=False)
        executor._run_mnnvl_checkpoint_resources(_SleepWakeupAction.WAKEUP, [extra])
        for workspace in (captured, fabric):
            handle, comm = workspace["handle"], workspace["comm"]
            handle.checkpoint_prepare.assert_called_once_with()
            handle.checkpoint_restore.assert_called_once_with(comm.py2f.return_value)
            reset.assert_any_call(workspace, converge_errors=False)
            handle.checkpoint_restore_complete.assert_called_once_with(True)
            comm.Free.assert_not_called()
            comm.Dup.assert_not_called()
        assert ipc["handle"].mock_calls == []
        slot.handle.checkpoint_prepare.assert_called_once_with()
        slot.handle.checkpoint_restore.assert_called_once_with(fabric["comm"].py2f.return_value)
        slot.handle.checkpoint_restore_complete.assert_called_once_with(True)
        assert torch.all(slot._buffers[0] == 0) and torch.all(torch.signbit(slot._buffers[0]))
        assert not torch.count_nonzero(slot.state)
        control.thread.authorized = False
        assert not executor._has_mnnvl_checkpoint_resources(tags)

    @pytest.mark.parametrize("draft", [False, True], ids=["main", "draft"])
    def test_live_megamoe_workspace_blocks_sleep_without_mnnvl_hooks(self, draft: bool) -> None:
        from torch import nn

        from tensorrt_llm._torch.moe.core.mega_moe.workspace import SymmWorkspace
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

        # The fused layer holds a workspace directly, without an external comm.
        workspace = object.__new__(SymmWorkspace)
        workspace._providers = {32: Mock()}
        workspace._buckets = {}
        workspace._weight_cache = {}
        layer = nn.Module()
        layer.workspace = workspace
        model = nn.ModuleList([layer])
        executor = object.__new__(PyExecutor)
        executor.model_engine = SimpleNamespace(model=nn.Module() if draft else model)
        executor.draft_model_engine = SimpleNamespace(model=model) if draft else None
        executor.llm_args = SimpleNamespace(sleep_config=None)
        executor._validate_moe_a2a_checkpoint_support()

        executor.llm_args.sleep_config = SleepConfig()
        assert not executor._has_mnnvl_checkpoint_resources(list(ExecutorMemoryType))
        with pytest.raises(ValueError, match="sleep_config.*MegaMoE symmetric workspace"):
            executor._validate_moe_a2a_checkpoint_support()

        workspace.close()
        executor._validate_moe_a2a_checkpoint_support()

    def test_sleep_checks_external_communication_but_not_v1_megamoe_buffers(self) -> None:
        from torch import nn

        from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl, MegaMoEDeepGemm
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        # Both leaves bypass external communication and own their workspace.
        cute = MegaMoECuteDsl.__new__(MegaMoECuteDsl)
        nn.Module.__init__(cute)
        cute._symm_providers = {32: object()}
        dg = MegaMoEDeepGemm.__new__(MegaMoEDeepGemm)
        nn.Module.__init__(dg)
        dg._symm_buffer = object()
        dg.ep_size = 2
        executor = object.__new__(PyExecutor)
        executor.model_engine = SimpleNamespace(model=nn.ModuleList([cute]))
        executor.draft_model_engine = SimpleNamespace(model=nn.ModuleList([dg]))
        executor.llm_args = SimpleNamespace(sleep_config=object())
        executor._validate_moe_a2a_checkpoint_support()
        assert not executor._mnnvl_checkpoint_resources(list(ExecutorMemoryType))

        external = nn.Module()
        external.comm = SimpleNamespace(
            checkpoint_resource_key=lambda: "external",
            checkpoint_prepare=Mock(),
            checkpoint_restore=Mock(),
            checkpoint_blocked_reason=lambda: "blocked external communication",
        )
        executor.draft_model_engine.model.append(external)
        with pytest.raises(ValueError, match="blocked external communication"):
            executor._validate_moe_a2a_checkpoint_support()

    def test_mnnvl_commit_reaches_peer_before_rank_zero_hook(self):
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [
                {"status": "ok", "has_mnnvl_resources": True},
                {"status": "ok"},
            ],
            world_size=2,
        )
        events = []
        original_send = worker.engine._sleep_wakeup_comm.send

        worker.engine.executor_request_queue = SimpleNamespace(standby=object())

        def record_send(payload, *args, **kwargs):
            if payload["action"] == _SleepWakeupAction.PREPARE:
                assert payload["standby"] and not payload["managed"]
            events.append(("send", payload["action"]))
            return original_send(payload, *args, **kwargs)

        worker.engine._sleep_wakeup_comm.send = record_send
        # Model partitions can differ: rank 0 may own no MoE layer while a
        # peer does. The PREPARE ACK must still select peer-first COMMIT.
        worker.engine._has_mnnvl_checkpoint_resources = lambda tags: False
        worker.engine._run_mnnvl_checkpoint_resources = lambda action, tags: events.append(
            ("local_mnnvl", action)
        )

        def _record_release(*tags: str, resource: object = None) -> int:
            events.append(("local_vmm", "sleep"))
            return 0

        with (
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=_record_release,
            ),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])

        commit_index = events.index(("send", _SleepWakeupAction.COMMIT))
        hook_index = events.index(("local_mnnvl", _SleepWakeupAction.SLEEP))
        vmm_index = events.index(("local_vmm", "sleep"))
        assert commit_index < hook_index < vmm_index

    def test_kv_only_sleep_does_not_run_mnnvl_hook(self):
        from unittest.mock import Mock, patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker([{"status": "ok"}, {"status": "ok"}], world_size=2)
        run_mnnvl = Mock()
        worker.engine._has_mnnvl_checkpoint_resources = lambda tags: False
        worker.engine._run_mnnvl_checkpoint_resources = run_mnnvl

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        run_mnnvl.assert_not_called()


class TestMultiRankSendFailureRecovery:
    """Partial rank-0 broadcast failures must not leave peer ACKs undrained."""

    def test_mid_broadcast_send_failure_drains_action_and_abort_acks(self):
        """If one peer received the action before send() fails, rank-0 drains it.

        The peer that did not receive the original action gets a best-effort
        abort message so its executor loop can leave the control barrier.
        """
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction, _SleepWakeupTag
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        send_calls = []
        recv_calls = []

        class FakeComm:
            def __init__(self):
                self.op_id = None

            def send(self, payload, dest, tag):
                self.op_id = payload.get("op_id", self.op_id)
                send_calls.append((payload["action"], dest, tag))
                if payload["action"] == _SleepWakeupAction.PREPARE and dest == 2:
                    raise RuntimeError("simulated mid-broadcast send failure")

            def iprobe(self, source, tag):
                return True

            def recv(self, source, tag):
                recv_calls.append((source, tag))
                if source == 1:
                    return {"status": "ok", "op_id": self.op_id}
                return {
                    "status": "ok",
                    "error": None,
                    "reason": "rank 0 aborted sleep/wakeup before local execution",
                    "op_id": self.op_id,
                }

        @contextmanager
        def _noop_control_action(**kwargs):
            yield None

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w._backend = "pytorch"
        w.rank = 0
        w.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=3),
            sleep_config=object(),
        )
        w.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            _sleep_wakeup_comm=FakeComm(),
            control_action=_noop_control_action,
        )
        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        msg = str(exc_info.value)
        assert "simulated mid-broadcast send failure" in msg
        assert release.call_count == 0
        assert send_calls == [
            (_SleepWakeupAction.PREPARE, 1, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.PREPARE, 2, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.ABORT, 1, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.ABORT, 2, _SleepWakeupTag.ACTION),
        ]
        assert recv_calls == [
            (1, _SleepWakeupTag.ACK),
            (1, _SleepWakeupTag.ACK),
            (2, _SleepWakeupTag.ACK),
        ]

    def test_non_rank_call_raises_runtime_error(self):
        """Rank precondition uses a production RuntimeError, not assert."""
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w.rank = 1

        with pytest.raises(RuntimeError, match="rank 0"):
            w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

    def test_missing_sleep_wakeup_comm_raises_runtime_error(self):
        """Communicator precondition uses a production RuntimeError, not assert."""
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w.rank = 0
        w.engine = SimpleNamespace(_sleep_wakeup_comm=None)

        with pytest.raises(RuntimeError, match="_sleep_wakeup_comm"):
            w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

    def test_action_ack_drain_is_bounded(self, monkeypatch):
        """A missing action ACK must not block _multi_rank_sleep_wakeup forever."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        class FakeComm:
            def send(self, payload, dest, tag):
                pass

            def iprobe(self, source, tag):
                return False

            def recv(self, source, tag):
                raise AssertionError("ACK drain must probe before recv")

        @contextmanager
        def _noop_control_action(**kwargs):
            yield None

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w._backend = "pytorch"
        w.rank = 0
        w.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=2),
            sleep_config=object(),
        )
        w.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            _sleep_wakeup_comm=FakeComm(),
            control_action=_noop_control_action,
        )
        fail_stop = MagicMock()
        w._fail_stop_divergent_sleep_wakeup = fail_stop

        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S", 0.0)

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="timed out waiting"):
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        fail_stop.assert_called_once()

    def test_abort_send_failure_fail_stops_prepared_worker(self):
        """Rank 0 must not resume if a prepared peer cannot be aborted."""
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [{"status": "error", "error": "prepare failed"}],
            world_size=2,
        )
        original_send = worker.engine._sleep_wakeup_comm.send

        def fail_abort(payload, *args, **kwargs):
            original_send(payload, *args, **kwargs)
            if payload["action"] == _SleepWakeupAction.ABORT:
                raise RuntimeError("abort send failed")

        worker.engine._sleep_wakeup_comm.send = fail_abort
        fail_stop = MagicMock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="abort send failed"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        release.assert_not_called()
        fail_stop.assert_called_once()

    def test_abort_error_ack_fail_stops_prepared_worker(self):
        """A genuine ABORT handler error leaves peer recovery inconclusive."""
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [
                {"status": "error", "error": "prepare failed"},
                {"status": "error", "error": "abort handler failed"},
            ],
            world_size=2,
        )
        fail_stop = MagicMock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="abort handler failed"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        release.assert_not_called()
        fail_stop.assert_called_once()

    def test_commit_send_failure_aborts_uncommitted_rank(self):
        """A prepared rank that misses COMMIT must receive ABORT to unblock."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction, _SleepWakeupTag
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        send_calls = []
        recv_calls = []

        class FakeComm:
            def __init__(self):
                self.op_id = None
                self.ack_phases = {}

            def send(self, payload, dest, tag):
                self.op_id = payload.get("op_id", self.op_id)
                send_calls.append((payload["action"], dest, tag))
                self.ack_phases.setdefault(dest, []).append(payload["action"])
                if payload["action"] == _SleepWakeupAction.COMMIT and dest == 2:
                    raise RuntimeError("simulated commit send failure")

            def iprobe(self, source, tag):
                return True

            def recv(self, source, tag):
                recv_calls.append((source, tag))
                return {
                    "status": "ok",
                    "op_id": self.op_id,
                    "phase": self.ack_phases[source].pop(0),
                }

        @contextmanager
        def _noop_control_action(**kwargs):
            yield None

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w._backend = "pytorch"
        w.rank = 0
        w.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=3),
            sleep_config=object(),
        )
        w.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            _sleep_wakeup_comm=FakeComm(),
            control_action=_noop_control_action,
        )
        fail_stop = MagicMock()
        w._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="commit send failure"):
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        release.assert_called_once()
        fail_stop.assert_called_once()
        assert send_calls == [
            (_SleepWakeupAction.PREPARE, 1, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.PREPARE, 2, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.COMMIT, 1, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.COMMIT, 2, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.ABORT, 2, _SleepWakeupTag.ACTION),
        ]
        assert recv_calls == [
            (1, _SleepWakeupTag.ACK),
            (2, _SleepWakeupTag.ACK),
            (2, _SleepWakeupTag.ACK),
            (2, _SleepWakeupTag.ACK),
            (1, _SleepWakeupTag.ACK),
        ]

    def test_mnnvl_partial_commit_still_runs_rank_zero_bounded_phase(self):
        """Once a peer sees MNNVL COMMIT, rank 0 must enter the local phase."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import Mock, patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        class FakeComm:
            def __init__(self):
                self.op_id = None
                self.ack_phases = {1: [], 2: []}

            def send(self, payload, dest, tag):
                self.op_id = payload.get("op_id", self.op_id)
                if payload["action"] == _SleepWakeupAction.COMMIT and dest == 2:
                    raise RuntimeError("injected MNNVL commit send failure")
                self.ack_phases[dest].append(payload["action"])

            def iprobe(self, source, tag):
                return True

            def recv(self, source, tag):
                return {
                    "status": "ok",
                    "op_id": self.op_id,
                    "phase": self.ack_phases[source].pop(0),
                    "has_mnnvl_resources": True,
                }

        @contextmanager
        def control_action(**kwargs):
            yield None

        worker = object.__new__(BaseWorker)
        worker.doing_shutdown = True
        worker._backend = "pytorch"
        worker.rank = 0
        worker.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=3),
            sleep_config=object(),
        )
        run_mnnvl = Mock()
        worker.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            _sleep_wakeup_comm=FakeComm(),
            control_action=control_action,
            _has_mnnvl_checkpoint_resources=lambda tags: True,
            _run_mnnvl_checkpoint_resources=run_mnnvl,
        )
        fail_stop = Mock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="commit send failure"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])

        run_mnnvl.assert_called_once_with(
            _SleepWakeupAction.SLEEP,
            [ExecutorMemoryType.MODEL_ENGINE_MAIN],
        )
        release.assert_called_once_with(
            ExecutorMemoryType.MODEL_ENGINE_MAIN, resource=worker.engine
        )
        fail_stop.assert_called_once()

    def test_mnnvl_all_commit_send_errors_are_treated_as_uncertain_delivery(self):
        """A send error cannot prove that no peer received MNNVL COMMIT."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import Mock, patch

        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction
        from tensorrt_llm.executor.base_worker import BaseWorker
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        class FakeComm:
            def __init__(self):
                self.op_id = None
                self.ack_phases = {1: []}

            def send(self, payload, dest, tag):
                self.op_id = payload.get("op_id", self.op_id)
                if payload["action"] == _SleepWakeupAction.COMMIT:
                    raise RuntimeError("injected MNNVL commit send failure")
                self.ack_phases[dest].append(payload["action"])

            def iprobe(self, source, tag):
                return True

            def recv(self, source, tag):
                return {
                    "status": "ok",
                    "op_id": self.op_id,
                    "phase": self.ack_phases[source].pop(0),
                    "has_mnnvl_resources": True,
                }

        @contextmanager
        def control_action(**kwargs):
            yield None

        worker = object.__new__(BaseWorker)
        worker.doing_shutdown = True
        worker._backend = "pytorch"
        worker.rank = 0
        worker.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=2),
            sleep_config=object(),
        )
        run_mnnvl = Mock()
        worker.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            _sleep_wakeup_comm=FakeComm(),
            control_action=control_action,
            _has_mnnvl_checkpoint_resources=lambda tags: True,
            _run_mnnvl_checkpoint_resources=run_mnnvl,
        )
        fail_stop = Mock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="commit send failure"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])

        run_mnnvl.assert_called_once_with(
            _SleepWakeupAction.SLEEP,
            [ExecutorMemoryType.MODEL_ENGINE_MAIN],
        )
        release.assert_called_once_with(
            ExecutorMemoryType.MODEL_ENGINE_MAIN, resource=worker.engine
        )
        fail_stop.assert_called_once()

    def test_postcommit_non_runtime_error_fail_stops_worker(self):
        """Every ordinary exception after COMMIT must take the fail-stop path."""
        from unittest.mock import Mock, patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [{"status": "ok"}, {"status": "ok"}],
            world_size=2,
        )
        worker.engine._has_mnnvl_checkpoint_resources = lambda tags: True
        worker.engine._run_mnnvl_checkpoint_resources = Mock(
            side_effect=ValueError("invalid checkpoint state")
        )
        fail_stop = Mock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="invalid checkpoint state"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.MODEL_ENGINE_MAIN])

        fail_stop.assert_called_once()

    def test_divergent_commit_fail_stops_worker(self):
        """A potentially divergent operation poisons the worker before returning."""
        from unittest.mock import patch

        from tensorrt_llm.executor.base_worker import BaseWorker

        worker = object.__new__(BaseWorker)
        worker.doing_shutdown = True
        worker._fatal_error = None
        worker.engine = SimpleNamespace(
            _fatal_error=None,
            is_shutdown=False,
            fail_sleep_wakeup_transition=MagicMock(),
        )
        error = RuntimeError("divergent sleep state")

        with patch("tensorrt_llm._torch.pyexecutor.hang_detector.propagate_hard_kill") as hard_kill:
            worker._fail_stop_divergent_sleep_wakeup(error)

        assert worker._fatal_error is error
        assert worker.engine._fatal_error is error
        assert worker.engine.is_shutdown
        worker.engine.fail_sleep_wakeup_transition.assert_called_once_with()
        hard_kill.assert_called_once_with()

    def test_precommit_local_failure_remains_recoverable(self):
        """A failure before local mutation aborts peers without fail-stopping."""
        from unittest.mock import Mock, patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker, _ = _make_proto_worker(
            [{"status": "ok"}, {"status": "ok"}],
            world_size=2,
        )
        fail_stop = Mock()
        worker._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize", side_effect=RuntimeError("sync failed")),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="sync failed"):
                worker._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        fail_stop.assert_not_called()


class TestListenerUncaughtExceptionSendsErrorAck:
    """Control failures produce error ACKs without killing the listener."""

    @pytest.mark.parametrize("ack_failure", [False, True])
    def test_materialized_peer_stays_parked_until_mnnvl_commit(self, ack_failure):
        import threading

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        executor = object.__new__(PyExecutor)
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1)
        executor.control_request_barrier = threading.Event()
        executor.control_request_barrier.set()
        executor.control_action_done = threading.Event()
        executor._active_control_id = "wake-1"
        msg = {"target_action": "wakeup", "op_id": "wake-1", "tags": ["kv_cache"]}
        comm = Mock()
        comm.recv.side_effect = [
            dict(msg, action="materialize"),
            dict(msg, action="commit", materialized=True),
            {"action": "shutdown"},
        ]
        states = []

        def send_ack(ack, **kwargs):
            states.append((ack["phase"], ack["status"], executor.control_action_done.is_set()))
            if ack_failure:
                raise OSError("MPI send failed")

        comm.send.side_effect = send_ack
        executor._sleep_wakeup_comm = comm
        executor._run_mnnvl_checkpoint_resources = Mock()
        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.propagate_hard_kill") as terminate,
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag") as materialize,
            patch("torch.cuda.synchronize"),
        ):
            if ack_failure:
                with pytest.raises(OSError, match="MPI send failed"):
                    executor._sleep_wakeup_listener_loop()
                terminate.assert_called_once_with(diagnostics=False, communicator=comm)
                assert states == [("materialize", "ok", False)]
                executor._run_mnnvl_checkpoint_resources.assert_not_called()
                return
            executor._sleep_wakeup_listener_loop()
            terminate.assert_not_called()
        assert states == [
            ("materialize", "ok", False),
            ("commit", "ok", True),
            ("shutdown", "ok", True),
        ]
        materialize.assert_called_once()
        executor._run_mnnvl_checkpoint_resources.assert_called_once()

    def test_uncaught_exception_sends_error_ack(self):
        """MemoryError must reach rank 0 while the listener remains available."""
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch

        sent_acks = []

        class FakeComm:
            messages = iter([{"action": "sleep", "tags": ["kv_cache"]}, {"action": "shutdown"}])

            def recv(self, source, tag):
                return next(self.messages)

            def send(self, payload, dest, tag):
                sent_acks.append(payload)

        # Populate the fields used by the listener loop.
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        executor = object.__new__(PyExecutor)
        executor._sleep_wakeup_comm = FakeComm()
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1)
        executor.control_request_barrier = threading.Event()
        executor.control_request_barrier.set()
        executor.control_action_done = threading.Event()
        executor._active_control_id = None
        executor._is_kv_manager_v2 = False
        executor.enable_kv_cache_reuse = False

        def fail_release(*tags, resource):
            assert resource is executor
            raise MemoryError("simulated OOM outside except list")

        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=fail_release,
            ),
            patch("torch.cuda.synchronize"),
        ):
            executor._sleep_wakeup_listener_loop()

        assert sent_acks, "finally block must send an ACK even for uncaught exceptions"
        assert sent_acks[0]["status"] == "error", (
            f"ACK status must be 'error' after MemoryError; got {sent_acks[0]!r}"
        )
        assert sent_acks[0]["error"] is not None
        assert "MemoryError" in sent_acks[0]["error"]
        assert not executor.control_request_barrier.is_set()
        assert executor.control_action_done.is_set()


class TestListenerAbortAndShutdown:
    """Listener control messages must unblock cleanly and ACK rank-0."""

    @pytest.mark.parametrize(
        "failure_stage", [None, "sync", "owner", "config", "capacity", "standby", "managed"]
    )
    def test_prepare_does_not_execute_vmm_or_release_control(self, failure_stage):
        """Prepare quiesces the peer but leaves VMM and control_action_done untouched."""
        import threading
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        sent_acks = []
        op_id = "prepare-only-op"

        class FakeComm:
            def __init__(self):
                self.recv_count = 0

            def recv(self, source, tag):
                self.recv_count += 1
                if self.recv_count > 1:
                    raise StopIteration
                return {
                    "action": _SleepWakeupAction.PREPARE,
                    "standby": failure_stage not in ("standby", "managed"),
                    "managed": failure_stage in (None, "managed"),
                    "target_action": _SleepWakeupAction.SLEEP,
                    "tags": ["kv_cache", "model"],
                    "op_id": op_id,
                }

            def send(self, payload, dest, tag):
                sent_acks.append(payload)

        executor = object.__new__(PyExecutor)
        executor._sleep_wakeup_comm = FakeComm()
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1)
        executor.control_request_barrier = threading.Event()
        executor.control_request_barrier.set()
        executor.control_action_done = threading.Event()
        executor._active_control_id = op_id
        executor.executor_request_queue = SimpleNamespace(
            standby=None if failure_stage == "managed" else object()
        )
        provider = SimpleNamespace(checkpoint_workspaces=lambda: iter([(None, Mock())]))
        executor.model_engine = SimpleNamespace(model=SimpleNamespace(modules=lambda: [provider]))
        executor.resource_manager = SimpleNamespace(resource_managers={})
        if failure_stage == "owner":
            from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

            executor.resource_manager.resource_managers["kv"] = object.__new__(KVCacheManagerV2)
            executor.kv_cache_transceiver = object()
        executor.validate_sleep_config = MagicMock()
        executor.validate_memory_release = MagicMock()
        if failure_stage == "config":
            executor.validate_sleep_config.side_effect = MemoryError("config failed")
        elif failure_stage == "capacity":
            executor.validate_memory_release.side_effect = MemoryError("capacity failed")

        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
            patch(
                "torch.cuda.synchronize",
                side_effect=MemoryError("sync failed") if failure_stage == "sync" else None,
            ),
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag") as release,
        ):
            try:
                executor._sleep_wakeup_listener_loop()
            except StopIteration:
                pass

        release.assert_not_called()
        assert executor.validate_sleep_config.call_count == int(
            failure_stage not in ("sync", "owner", "standby", "managed")
        )
        assert executor.validate_memory_release.call_count == int(
            failure_stage not in ("sync", "owner", "config", "standby", "managed")
        )
        assert executor.control_request_barrier.is_set()
        assert not executor.control_action_done.is_set()
        if failure_stage is not None:
            assert len(sent_acks) == 1
            assert sent_acks[0]["status"] == "error"
            expected = (
                "memory re-registration" if failure_stage == "owner" else f"{failure_stage} failed"
            )
            if failure_stage in ("standby", "managed"):
                expected = "Ranks disagree on standby enrollment"
            assert expected in sent_acks[0]["error"]
            return
        executor._active_control_id = "next-operation"
        assert not executor._has_mnnvl_checkpoint_resources([ExecutorMemoryType.MODEL_ENGINE_MAIN])
        assert sent_acks == [
            {
                "status": "ok",
                "error": None,
                "op_id": op_id,
                "phase": _SleepWakeupAction.PREPARE,
                "has_mnnvl_resources": True,
            }
        ]

    def test_abort_unblocks_control_request_and_sends_success_ack(self):
        """Abort messages release the non-rank executor control barrier."""
        import threading
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction

        sent_acks = []
        op_id = "abort-active-op"

        class FakeComm:
            def __init__(self):
                self.recv_count = 0

            def recv(self, source, tag):
                self.recv_count += 1
                if self.recv_count > 1:
                    raise StopIteration
                return {
                    "action": _SleepWakeupAction.ABORT,
                    "tags": [],
                    "op_id": op_id,
                    "reason": "rank 0 send failed",
                }

            def send(self, payload, dest, tag):
                sent_acks.append(payload)

        executor = object.__new__(PyExecutor)
        executor._sleep_wakeup_comm = FakeComm()
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1)
        executor.control_request_barrier = threading.Event()
        executor.control_request_barrier.set()
        executor.control_action_done = threading.Event()
        executor._active_control_id = op_id

        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
            patch("torch.cuda.synchronize"),
        ):
            try:
                executor._sleep_wakeup_listener_loop()
            except StopIteration:
                pass

        assert executor.control_action_done.is_set()
        assert not executor.control_request_barrier.is_set()
        assert sent_acks
        assert sent_acks[0]["status"] == "ok"
        assert sent_acks[0]["error"] is None
        assert "rank 0 send failed" in sent_acks[0]["reason"]

    @pytest.mark.parametrize("during_publication", [False, True])
    def test_abort_before_control_barrier_unblocks_later_control_request(self, during_publication):
        """ABORT retires the matching sentinel, including during publication of its barrier."""
        import threading
        from contextlib import nullcontext
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
            CONTROL_REQUEST_ID,
            RequestQueueItem,
        )
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction

        sent_acks = []
        op_id = "abort-before-barrier-op"

        class FakeComm:
            def __init__(self):
                self.recv_count = 0

            def recv(self, source, tag):
                self.recv_count += 1
                if self.recv_count > 1:
                    raise StopIteration
                return {
                    "action": _SleepWakeupAction.ABORT,
                    "tags": [],
                    "op_id": op_id,
                    "reason": "rank 0 send failed",
                }

            def send(self, payload, dest, tag):
                sent_acks.append(payload)

        executor = object.__new__(PyExecutor)
        executor.kv_connector_manager = None
        executor._sleep_wakeup_comm = FakeComm()
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1, pp_size=1, world_size=2)
        executor.disable_overlap_scheduler = True
        executor.enable_attention_dp = False
        executor.control_request_barrier = threading.Event()
        executor.control_action_done = threading.Event()
        executor.control_requests = [RequestQueueItem(id=CONTROL_REQUEST_ID, control_id=op_id)]
        executor.active_requests = []
        executor.waiting_queue = []
        executor.dwdp_manager = None
        executor.hang_detector = SimpleNamespace(pause=nullcontext)
        executor._sleep_wakeup_pending_abort_lock = threading.Lock()
        executor._sleep_wakeup_pending_aborts = {}
        publishing = threading.Event()
        recording = threading.Event()
        if during_publication:
            set_barrier = executor.control_request_barrier.set
            record_abort = executor._record_sleep_wakeup_abort

            def publish():
                publishing.set()
                assert recording.wait(5)
                set_barrier()

            def record(*args, **kwargs):
                recording.set()
                return record_abort(*args, **kwargs)

            executor.control_request_barrier.set = publish
            executor._record_sleep_wakeup_abort = record

        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
            patch("torch.cuda.synchronize"),
        ):
            if during_publication:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=1) as pool:
                    handled = pool.submit(executor._handle_control_request)
                    try:
                        assert publishing.wait(5)
                        with pytest.raises(StopIteration):
                            executor._sleep_wakeup_listener_loop()
                        handled.result(timeout=5)
                    finally:
                        executor.control_action_done.set()
            else:
                with pytest.raises(StopIteration):
                    executor._sleep_wakeup_listener_loop()
                assert not executor.control_request_barrier.is_set()
                executor._handle_control_request()

        assert executor.control_requests == []
        assert not executor.control_request_barrier.is_set()
        assert sent_acks
        assert sent_acks[0]["status"] == "ok"
        assert sent_acks[0]["error"] is None
        assert "rank 0 send failed" in sent_acks[0]["reason"]

    def test_shutdown_sends_ack_before_listener_exits(self):
        """Shutdown messages are acknowledged so rank-0 can drain them."""
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _SleepWakeupAction

        sent_acks = []

        class FakeComm:
            def recv(self, source, tag):
                return {"action": _SleepWakeupAction.SHUTDOWN, "tags": []}

            def send(self, payload, dest, tag):
                sent_acks.append(payload)

        executor = object.__new__(PyExecutor)
        executor._sleep_wakeup_comm = FakeComm()
        executor.device_id = 0
        executor.dist = SimpleNamespace(rank=1)

        with (
            patch("torch.cuda.set_device"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart.cudaSetDevice"),
            patch("tensorrt_llm._torch.pyexecutor.py_executor.set_thread_local_mpi_comm"),
        ):
            executor._sleep_wakeup_listener_loop()

        assert sent_acks == [
            {
                "status": "ok",
                "error": None,
                "phase": _SleepWakeupAction.SHUTDOWN,
            }
        ]

    def test_rank0_shutdown_ack_drain_is_bounded(self, monkeypatch):
        """Rank 0 shutdown must not block forever if listener ACKs never arrive."""
        from tensorrt_llm._torch.pyexecutor import py_executor
        from tensorrt_llm._torch.pyexecutor.py_executor import (
            PyExecutor,
            _SleepWakeupAction,
            _SleepWakeupTag,
        )

        sent_messages = []

        class FakeComm:
            def send(self, payload, dest, tag):
                sent_messages.append((payload["action"], dest, tag))

            def iprobe(self, source, tag):
                return False

            def recv(self, source, tag):
                raise AssertionError("shutdown ACK drain must probe before recv")

        executor = object.__new__(PyExecutor)
        executor._sleep_wakeup_comm = FakeComm()
        executor._sleep_wakeup_listener_thread = None
        executor.dist = SimpleNamespace(rank=0, world_size=3)

        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_TIMEOUT_S", 0.0)
        monkeypatch.setattr(py_executor, "_SLEEP_WAKEUP_ACK_POLL_INTERVAL_S", 0.0)

        executor._shutdown_sleep_wakeup_listeners()

        assert sent_messages == [
            (_SleepWakeupAction.SHUTDOWN, 1, _SleepWakeupTag.ACTION),
            (_SleepWakeupAction.SHUTDOWN, 2, _SleepWakeupTag.ACTION),
        ]


class TestMultiRankRank0LocalFailureDrainsAcks:
    """When rank-0's local VMM op raises, all peer ACKs must still be drained.

    Draining before raising keeps the communicator clean for subsequent calls.
    """

    def test_local_failure_drains_all_peer_acks(self):
        """release_with_tag() raises on rank-0; recv() must still be called for every peer.

        If recv() is skipped, stale ACKs would corrupt the next sleep/wakeup call.
        """
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        # Two peers prepare ok, then abort ok after rank-0 local failure.
        responses = [{"status": "ok"}, {"status": "ok"}]
        w, recv_calls = _make_proto_worker(responses, world_size=3)
        fail_stop = MagicMock()
        w._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=RuntimeError("rank 0 VMM fault"),
            ),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError, match="rank 0 VMM fault"):
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        # Both peers must have prepare and abort ACKs drained despite the local
        # failure.
        assert len(recv_calls) == 4, (
            f"Expected 4 recv() calls (prepare + abort per peer), got "
            f"{len(recv_calls)}; stale ACKs would corrupt the next "
            "sleep/wakeup call."
        )
        fail_stop.assert_called_once()

    def test_local_failure_plus_peer_error_both_reported(self):
        """When rank-0 fails locally and a peer also errors, both messages must appear.

        Verifies that the error aggregation path collects failures from all sources.
        """
        from unittest.mock import patch

        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        responses = [
            {"status": "ok"},
            {"status": "ok"},
            {"status": "ok"},
            {"status": "error", "error": "rank 2 also failed"},
        ]
        w, _ = _make_proto_worker(responses)
        fail_stop = MagicMock()
        w._fail_stop_divergent_sleep_wakeup = fail_stop

        with (
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=RuntimeError("rank 0 VMM fault"),
            ),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                w._multi_rank_sleep_wakeup("sleep", [ExecutorMemoryType.KV_CACHE])

        msg = str(exc_info.value)
        assert "rank 0 VMM fault" in msg
        assert "rank 2 also failed" in msg
        fail_stop.assert_called_once()


class TestSingleRankLockAcquired:
    """sleep() / wakeup() with world_size == 1 must also hold engine._sleep_wakeup_lock.

    The same Event-barrier race exists on the single-rank path.
    """

    @pytest.mark.parametrize("recovered", [False, True])
    def test_release_abort_only_reopens_known_good_state(self, recovered):
        import threading
        from contextlib import nullcontext

        from tensorrt_llm._torch.virtual_memory import MemoryReleaseAbortedError

        worker = _make_worker()
        worker.engine._sleep_wakeup_lock = threading.Lock()
        worker.engine.control_action = nullcontext
        error_type = MemoryReleaseAbortedError if recovered else RuntimeError
        with (
            patch("torch.cuda.synchronize"),
            patch(
                "tensorrt_llm._torch.virtual_memory.release_with_tag",
                side_effect=error_type("release failed"),
            ),
            pytest.raises(RuntimeError, match="release failed"),
        ):
            worker.sleep(["kv_cache"])
        worker.engine.abort_sleep_transition.assert_called_once_with()
        assert worker.engine.fail_sleep_wakeup_transition.call_count == int(not recovered)
        worker.engine.complete_sleep_transition.assert_not_called()

    @pytest.mark.parametrize("method", ["sleep", "wakeup"])
    def test_single_rank_acquires_lock(self, method):
        """The world_size == 1 branch enters _sleep_wakeup_lock."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        from tensorrt_llm.executor.base_worker import BaseWorker

        w = object.__new__(BaseWorker)
        w.doing_shutdown = True
        w._backend = "pytorch"
        w.llm_args = SimpleNamespace(
            backend="pytorch",
            parallel_config=SimpleNamespace(world_size=1),
            sleep_config=object(),
        )

        lock_entered = []
        real_lock = threading.Lock()

        class SpyLock:
            def __enter__(self_inner):
                lock_entered.append(True)
                return real_lock.__enter__()

            def __exit__(self_inner, *args):
                return real_lock.__exit__(*args)

        @contextmanager
        def _noop_control_action():
            yield None

        w.engine = SimpleNamespace(
            _sleep_wakeup_lock=SpyLock(),
            control_action=_noop_control_action,
            begin_sleep_transition=MagicMock(),
            complete_sleep_transition=MagicMock(),
            abort_sleep_transition=MagicMock(),
            begin_wakeup_transition=MagicMock(),
            complete_wakeup_transition=MagicMock(),
            abort_wakeup_transition=MagicMock(),
            fail_sleep_wakeup_transition=MagicMock(),
            invalidate_v1_prefix_cache_for_sleep=MagicMock(),
        )

        with (
            patch("tensorrt_llm._torch.virtual_memory.release_with_tag"),
            patch("tensorrt_llm._torch.virtual_memory.materialize_with_tag"),
            patch("torch.cuda.synchronize"),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
        ):
            getattr(w, method)(["kv_cache"])

        assert lock_entered, f"{method}() with world_size=1 did not acquire _sleep_wakeup_lock"
        if method == "sleep":
            w.engine.invalidate_v1_prefix_cache_for_sleep.assert_called_once()
        else:
            w.engine.invalidate_v1_prefix_cache_for_sleep.assert_not_called()

    @pytest.mark.parametrize(
        ("method", "mutation"),
        [("sleep", "release_with_tag"), ("wakeup", "materialize_with_tag")],
    )
    def test_post_mutation_failure_permanently_closes_admission(self, method, mutation):
        """A single-rank error after VMM mutation starts is fail-closed."""
        import threading
        from contextlib import contextmanager
        from unittest.mock import patch

        w = _make_worker()

        @contextmanager
        def _noop_control_action():
            yield None

        w.engine._sleep_wakeup_lock = threading.Lock()
        w.engine.control_action = _noop_control_action

        with (
            patch(f"tensorrt_llm._torch.virtual_memory.{mutation}"),
            patch(
                "torch.cuda.synchronize",
                side_effect=[None, RuntimeError("post-mutation sync failed")],
            ),
            patch("gc.collect"),
            patch("torch.cuda.empty_cache"),
            pytest.raises(RuntimeError, match="post-mutation sync failed"),
        ):
            getattr(w, method)(["kv_cache"])

        w.engine.fail_sleep_wakeup_transition.assert_called_once_with()
        getattr(w.engine, f"abort_{method}_transition").assert_called_once_with()
        getattr(w.engine, f"complete_{method}_transition").assert_not_called()


# ---------------------------------------------------------------------------
# GenerationExecutorProxy / GenerationExecutorRpcProxy collective_rpc()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", ["ipc", "rpc"])
class TestProxyCollectiveRpcGuards:
    """Guard-path tests for both IPC and RPC proxy collective_rpc() shims."""

    def test_multirank_allowed_for_runtime_memory_control(self, cls):
        """Runtime-memory methods may be called with model_world_size > 1.

        All three are in _MULTI_RANK_ALLOWED_METHODS; the guard must not raise,
        and each call must be forwarded with the worker method's real signature.
        """
        from unittest.mock import MagicMock as _MM

        method_args = (
            ("get_memory_status", ()),
            ("sleep", (["kv_cache"],)),
            ("wakeup", (["kv_cache"],)),
        )
        for method_name, args in method_args:
            mock_call = _MM()
            mock_call.remote.return_value = "ok"
            mock_client = _MM()
            mock_method = getattr(mock_client, method_name)
            mock_method.return_value = mock_call
            p = _make_proxy(cls, model_world_size=2, rpc_client=mock_client)
            result = p.collective_rpc(method_name, args=args)

            assert result == ["ok"]
            mock_method.assert_called_once_with(*args)
            if cls == "ipc":
                p.workers_started = False
            mock_call.remote.assert_called_once_with()

    def test_multirank_raises_for_non_allowlisted_method(self, cls):
        """Non-allowlisted methods still raise NotImplementedError for world_size > 1."""
        p = _make_proxy(cls, model_world_size=2, rpc_client=MagicMock())
        with pytest.raises(NotImplementedError):
            p.collective_rpc("update_weights")

    def test_raises_for_unique_reply_rank(self, cls):
        """Raises NotImplementedError when unique_reply_rank is provided."""
        p = _make_proxy(cls, rpc_client=MagicMock())
        with pytest.raises(NotImplementedError):
            p.collective_rpc("sleep", unique_reply_rank=0)

    def test_raises_for_target_ranks(self, cls):
        """Raises NotImplementedError when target_ranks is provided."""
        p = _make_proxy(cls, rpc_client=MagicMock())
        with pytest.raises(NotImplementedError):
            p.collective_rpc("sleep", target_ranks=[0, 1])

    def test_single_rank_routes_to_rpc_client(self, cls):
        """Blocking call returns [result] and forwards args/kwargs."""
        mock_call = MagicMock()
        mock_call.remote.return_value = "ok"
        mock_client = MagicMock()
        mock_client.my_method.return_value = mock_call

        p = _make_proxy(cls, model_world_size=1, rpc_client=mock_client)
        result = p.collective_rpc("my_method", args=(1,), kwargs={"k": "v"})

        mock_client.my_method.assert_called_once_with(1, k="v")
        assert result == ["ok"]

    def test_single_rank_non_block_returns_future(self, cls):
        """non_block=True returns [Future] without calling .remote()."""
        mock_future = MagicMock()
        mock_call = MagicMock()
        mock_call.remote_future.return_value = mock_future
        mock_client = MagicMock()
        mock_client.my_method.return_value = mock_call

        p = _make_proxy(cls, model_world_size=1, rpc_client=mock_client)
        result = p.collective_rpc("my_method", non_block=True)

        mock_call.remote.assert_not_called()
        assert result == [mock_future]


# IPC proxy additionally validates the rpc_client initialisation guard.
class TestIpcProxyRpcClientGuard:
    """IPC-proxy-specific guard: rpc_client must be initialised."""

    def test_raises_when_rpc_client_is_none(self):
        """Raises RuntimeError when rpc_client has not been set."""
        p = _make_proxy("ipc", rpc_client=None)
        with pytest.raises(RuntimeError, match="RPC client is not initialised"):
            p.collective_rpc("sleep")


class TestWorkerCollectiveRpc:
    @staticmethod
    def _make_worker(world_size: int = 1) -> "GenerationExecutorWorker":
        from tensorrt_llm.executor.worker import GenerationExecutorWorker

        worker = object.__new__(GenerationExecutorWorker)
        worker.doing_shutdown = True
        worker.llm_args = SimpleNamespace(parallel_config=SimpleNamespace(world_size=world_size))
        worker.sleep = MagicMock()
        worker.wakeup = MagicMock()
        worker.get_memory_status = MagicMock(
            return_value={"state": "parked", "parked_tags": ["kv_cache"]}
        )
        return worker

    def test_llm_runtime_memory_dispatch(self) -> None:
        from tensorrt_llm.llmapi.llm import LLM
        from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

        worker = self._make_worker()
        llm = object.__new__(LLM)
        llm.shutdown = MagicMock()
        llm._executor = worker
        llm._encode_only = False
        llm._orchestrator_type = None
        llm.args = SimpleNamespace(sleep_config=object())

        llm.release(["kv_cache"])
        status = llm.get_memory_status()
        llm.resume()

        assert status.state == "parked"
        assert status.parked_tags == [ExecutorMemoryType.KV_CACHE]
        worker.sleep.assert_called_once_with(["kv_cache"])
        worker.get_memory_status.assert_called_with()
        assert worker.get_memory_status.call_count == 2
        worker.wakeup.assert_called_once_with(["kv_cache"])

    @pytest.mark.parametrize("world_size", [1, 2])
    @pytest.mark.parametrize("method", ["sleep", "wakeup", "get_memory_status"])
    def test_blocking_dispatch(self, world_size: int, method: str) -> None:
        worker = self._make_worker(world_size)
        worker_method = getattr(worker, method)
        args = () if method == "get_memory_status" else (["kv_cache"],)
        result = worker.collective_rpc(method, args=args)

        assert result == [worker_method.return_value]
        worker_method.assert_called_once_with(*args)

    def test_forwards_keyword_arguments(self) -> None:
        worker = self._make_worker()
        worker.collective_rpc("sleep", kwargs={"sleep_tags": ["kv_cache"]})
        worker.sleep.assert_called_once_with(sleep_tags=["kv_cache"])

    @pytest.mark.parametrize(
        "options",
        [{"non_block": True}, {"unique_reply_rank": 0}, {"target_ranks": [0]}],
    )
    def test_unsupported_options_rejected_before_dispatch(self, options: dict) -> None:
        worker = self._make_worker()
        with pytest.raises(NotImplementedError):
            worker.collective_rpc("sleep", args=(["kv_cache"],), **options)
        worker.sleep.assert_not_called()

    def test_multirank_other_method_rejected_before_dispatch(self) -> None:
        worker = self._make_worker(world_size=2)
        with patch.object(worker, "update_weights", create=True) as update_weights:
            with pytest.raises(NotImplementedError, match="model_world_size > 1"):
                worker.collective_rpc("update_weights")
            update_weights.assert_not_called()

    def test_worker_error_propagates(self) -> None:
        worker = self._make_worker()
        worker.sleep.side_effect = RuntimeError("transition failed")
        with pytest.raises(RuntimeError, match="transition failed"):
            worker.collective_rpc("sleep", args=(["kv_cache"],))
