# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native control ordering tests with CUDA and model work kept at the boundary."""

import socket
import threading
import time
from array import array
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import make_dataclass
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mpi4py import MPI
from mpi4py.util import pkl5

from tensorrt_llm._torch.models.modeling_qwen3 import Qwen3ForCausalLM
from tensorrt_llm._torch.pyexecutor.checkpoint import (
    NativeCheckpoint,
    _checkpoint_configuration,
    _CheckpointTag,
    _resident_graph_inventory,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    ExecutorRequestQueue,
    RequestAdmissionState,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.profiling import ProfileController
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.checkpoint import (
    CheckpointContext,
    CheckpointLifecycle,
    CheckpointProfile,
    CheckpointStep,
    PrepareCaptureRequest,
    RankCheckpointEvidence,
    checkpoint_digest,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
from tensorrt_llm.serve.checkpoint import ExecutorCheckpointBackend

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "backend,extra_runner,reject",
    [("disabled", None, False), ("disabled", object(), True), ("piecewise", None, True)],
)
def test_resident_decoder_checks_resolved_graph_owners(backend, extra_runner, reject) -> None:
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import DecoderRunner
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    decoder = object.__new__(DecoderRunner)
    decoder._config = SimpleNamespace(prefill_cuda_graph_backend=PrefillCudaGraphBackend(backend))
    decoder._graphs = SimpleNamespace(
        cuda_graph_runner=SimpleNamespace(graphs={"warm": object()}),
        breakable_cuda_graph_runner=extra_runner,
    )
    control = object.__new__(NativeCheckpoint)
    control.engine = SimpleNamespace(model_engine=SimpleNamespace(_runner=decoder))
    if reject:
        with pytest.raises(RuntimeError, match="prefill CUDA graphs"):
            control._resident_decoder()
    else:
        assert control._resident_decoder() is decoder


def test_pending_pickle_sends_retire_only_after_completion() -> None:
    """Use the pickle request contract and retain an incomplete send across polls."""
    checkpoint = object.__new__(NativeCheckpoint)
    pending = MagicMock(spec=pkl5.Request)
    pending.test.side_effect = [(False, None), (True, None)]
    checkpoint._pending_sends = [pending, pkl5.Request([MPI.REQUEST_NULL])]
    checkpoint._retire_sends()
    assert checkpoint._pending_sends == [pending]
    checkpoint._retire_sends()
    assert checkpoint._pending_sends == []
    assert pending.test.call_count == 2


@pytest.mark.parametrize("completes", [True, False])
def test_shutdown_waits_for_pickle_sends(native_control, completes: bool) -> None:
    """Complete pickle sends or retain their ownership when the close budget expires."""
    pending = MagicMock(spec=pkl5.Request)
    pending.test.return_value = (False, None)
    if completes:
        pending.test.side_effect = [(False, None), (True, None)]
    native_control._pending_sends = [pending]
    if completes:
        native_control.close(timeout=0.1)
        assert native_control._pending_sends == []
        assert pending.test.call_count == 2
    else:
        with pytest.raises(TimeoutError, match="sends are still active"):
            native_control.close(timeout=0.001)
        assert native_control._pending_sends == [pending]
    assert (
        native_control.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
    )


@pytest.mark.parametrize(
    "change", ["graph", "metadata", "nested_output", "input_ids", "position_ids"]
)
def test_unprobed_graph_binding_participates_in_resident_inventory(change: str) -> None:
    import torch

    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

    # The runner's capture filter selects GPU tensors. Supply just that
    # boundary here; the per-key inventory and pointer comparison are real.
    indices = MagicMock(spec=torch.Tensor)
    indices.is_cuda = True
    indices.data_ptr.return_value = 1000
    owner = SimpleNamespace(indices=indices)
    runner = SimpleNamespace(
        _snapshot_graph_tensor_ptrs=CUDAGraphRunner._snapshot_graph_tensor_ptrs
    )
    runner.graphs = {key: SimpleNamespace(pool=lambda: (1, 0)) for key in (1, 2)}
    runner.graph_metadata = {
        key: {"attn_metadata": owner if key == 2 else None, "spec_metadata": None}
        for key in runner.graphs
    }
    runner.graph_outputs = {key: {"logits": torch.zeros(1)} for key in runner.graphs}
    runner.shared_static_tensors = {"input_ids": torch.zeros(4), "position_ids": torch.zeros(1, 4)}
    before = _resident_graph_inventory(runner)
    assert before == _resident_graph_inventory(runner)
    if change == "graph":
        runner.graphs[2] = runner.graphs[1]
    elif change == "metadata":
        indices.data_ptr.return_value = 2000
    elif change == "nested_output":
        runner.graph_outputs[2]["logits"] = runner.graph_outputs[2]["logits"].clone()
    elif change == "input_ids":
        runner.shared_static_tensors[change] = runner.shared_static_tensors[change].clone()
    else:
        runner.shared_static_tensors[change] = runner.shared_static_tensors[change].view(4, 1)
    after = _resident_graph_inventory(runner)
    assert before != after
    if change in runner.shared_static_tensors:
        assert before["keys"] == after["keys"]
        assert before["shared_inputs"][change] != after["shared_inputs"][change]
    else:
        assert before["keys"]["1"] == after["keys"]["1"]
        assert before["keys"]["2"] != after["keys"]["2"]


def test_replay_observer_is_scoped_to_private_validation(native_control) -> None:
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner

    class ReplayHooks:
        _pre_replay_hooks: list[Callable[[object, int, dict, dict], None]]
        register_pre_replay_hook = CUDAGraphRunner.register_pre_replay_hook
        unregister_pre_replay_hook = CUDAGraphRunner.unregister_pre_replay_hook

    runner = ReplayHooks()
    other = MagicMock()
    runner._pre_replay_hooks = [other]
    native_control.engine.model_engine = SimpleNamespace(cuda_graph_runner=runner)
    native_control._phase = CheckpointStep.VALIDATION_START
    native_control._start_observing_replays()
    for hook in runner._pre_replay_hooks:
        hook(None, 1, {}, {})
    assert native_control._validation_replays == 1
    native_control._stop_observing_replays()
    native_control._release_checkpoint_control()
    assert runner._pre_replay_hooks == [other]


def test_rank_capacity_is_distinct_from_shared_configuration() -> None:
    """Preserve local GPU budgets without rejecting equivalent shared settings."""
    first = TorchLlmArgs(
        model="/tmp/dummy_model", kv_cache_config=KvCacheConfig(max_gpu_total_bytes=1024)
    )
    second = first.model_copy(deep=True)
    second.kv_cache_config.max_gpu_total_bytes = 2048
    shared_first, local_first = _checkpoint_configuration(first)
    shared_second, local_second = _checkpoint_configuration(second)
    assert shared_first == shared_second
    assert local_first == {"max_gpu_total_bytes": 1024}
    assert local_second == {"max_gpu_total_bytes": 2048}
    assert checkpoint_digest(local_first) != checkpoint_digest(local_second)
    assert first.kv_cache_config.max_gpu_total_bytes == 1024
    second.max_batch_size = first.max_batch_size + 1
    assert _checkpoint_configuration(second)[0] != shared_first


@pytest.mark.parametrize(
    "size,level,passes_thread_check",
    [
        (1, MPI.THREAD_SERIALIZED, True),
        (2, MPI.THREAD_SERIALIZED, False),
        (2, MPI.THREAD_MULTIPLE, True),
    ],
)
def test_thread_support_enters_startup_agreement(monkeypatch, size, level, passes_thread_check):
    """Fail collectively before starting a listener when a peer lacks thread support."""
    rank = size - 1
    engine = SimpleNamespace(_disable_mpi=False, dist=SimpleNamespace(world_size=size, rank=rank))
    comm = MagicMock()
    comm.Dup.return_value = comm
    comm.allgather.side_effect = lambda local: [dict(local, rank=0, error=None), local]
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.checkpoint.mpi_comm", lambda: comm)
    query = MagicMock(return_value=level)
    monkeypatch.setattr(MPI, "Query_thread", query)
    profile = MagicMock(side_effect=RuntimeError("reached profile validation"))
    monkeypatch.setattr(NativeCheckpoint, "_check_profile", profile)
    message = "reached profile validation" if passes_thread_check else "MPI_THREAD_MULTIPLE"
    with pytest.raises(RuntimeError, match=message):
        NativeCheckpoint(engine)
    assert profile.call_count == int(passes_thread_check)
    assert query.call_count == int(size > 1)
    assert comm.allgather.call_count == int(size > 1)


def _protected_engine():
    """Use the production queue and control context without starting a GPU loop."""
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(rank=0, world_size=1, pp_size=1, cp_size=1)
    engine.executor_request_queue = ExecutorRequestQueue(engine.dist, 4, False, 0)
    engine._control_action_lock = threading.Lock()
    engine.control_request_barrier = threading.Event()
    engine.control_action_done = threading.Event()
    engine.checkpoint = SimpleNamespace(session_id="source")
    engine.executor_request_queue.close_checkpoint_admission("source")
    return engine


@pytest.fixture
def protected_engine():
    return _protected_engine()


def test_checkpoint_memory_status_identifies_failure(protected_engine) -> None:
    """Expose checkpoint failure through the real engine's memory status API."""
    assert protected_engine.get_memory_status() == {
        "state": "running",
        "parked_tags": [],
        "failure_reason": None,
    }
    protected_engine.executor_request_queue.fail_checkpoint()
    assert protected_engine.get_memory_status() == {
        "state": "failed",
        "parked_tags": [],
        "failure_reason": "checkpoint",
    }


def test_competing_control_rejected_before_wait(protected_engine) -> None:
    """An unrelated control action cannot wait behind a persistent capture park."""
    protected_engine._control_action_lock.acquire()
    finished = threading.Event()
    errors = []

    def compete():
        try:
            with protected_engine.control_action():
                errors.append(AssertionError("Competing control entered."))
        except RuntimeError as error:
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=compete, daemon=True)
    thread.start()
    try:
        assert finished.wait(1), "Competing control waited for the held scheduler lock."
    finally:
        protected_engine._control_action_lock.release()
        thread.join(timeout=1)
    assert len(errors) == 1 and "Checkpoint owns" in str(errors[0])
    assert protected_engine.executor_request_queue.get_request_queue_size() == 0


def test_timed_control_requires_cancellable_identity(protected_engine) -> None:
    """Reject an anonymous timed sentinel before it can reach the scheduler."""
    with pytest.raises(ValueError, match="control ID"):
        with protected_engine.control_action(
            checkpoint_owner=protected_engine.checkpoint, timeout=1
        ):
            pytest.fail("A timed control needs an identity for cancellation.")
    assert protected_engine.executor_request_queue.get_request_queue_size() == 0


def test_control_timeout_marks_late_sentinel_aborted(protected_engine) -> None:
    """A late scheduler sentinel cannot leave an abandoned capture context parked."""
    with pytest.raises(TimeoutError):
        with protected_engine.control_action(
            checkpoint_owner=protected_engine.checkpoint, control_id="late", timeout=0.001
        ):
            pytest.fail("The scheduler never acknowledged this control.")
    assert protected_engine._pop_sleep_wakeup_abort("late")
    assert protected_engine.get_memory_status()["failure_reason"] == "checkpoint"
    assert not protected_engine.control_action_done.is_set()
    assert protected_engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
    assert protected_engine._control_action_lock.acquire(blocking=False)
    protected_engine._control_action_lock.release()


@pytest.mark.parametrize("acknowledged", [False, True])
def test_control_timeout_handshake_does_not_leak_completion(
    protected_engine, monkeypatch, acknowledged
) -> None:
    """Cancellation either skips a late sentinel or releases the acknowledged one."""
    engine = protected_engine
    engine._active_control_id = "late"
    if acknowledged:
        assert engine._pop_sleep_wakeup_abort("late", acknowledge=True) is None
    engine._record_sleep_wakeup_abort("late", "timeout", release_active=True)
    assert engine.control_action_done.is_set() == acknowledged
    assert not engine.control_request_barrier.is_set()
    if acknowledged:
        # The parked scheduler consumes the completion before its next iteration.
        engine.control_action_done.clear()
        assert engine._pop_sleep_wakeup_abort("late") is None
    else:
        engine.control_requests = [SimpleNamespace(control_id="late", control_requires_drain=False)]
        engine.active_requests = []
        engine.waiting_queue = []
        engine._retire_inflight_batch_for_control = lambda: None
        monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
        engine._handle_control_request()
    assert not engine.control_action_done.is_set()
    assert not engine.control_request_barrier.is_set()
    assert engine._pop_sleep_wakeup_abort("next", acknowledge=True) is None
    assert engine.control_request_barrier.is_set()
    assert not engine.control_action_done.is_set()


def test_releasing_control_does_not_release_admission(protected_engine) -> None:
    """The independent admission latch outlives the scoped scheduler action."""
    protected_engine.control_request_barrier.set()
    with protected_engine.control_action(
        checkpoint_owner=protected_engine.checkpoint, control_id="ready", timeout=1
    ):
        assert not protected_engine.executor_request_queue.can_enqueue_request()
    assert protected_engine.control_action_done.is_set()
    assert protected_engine.executor_request_queue.checkpoint_admission_closed()


@pytest.mark.parametrize("bound_session", [None, "source", "destination"])
def test_abort_revokes_the_rank_local_session(native_control, bound_session) -> None:
    """ABORT stops ranks before, during and after a partial restore binding."""
    checkpoint = native_control
    queue = checkpoint.engine.executor_request_queue
    checkpoint._phase = CheckpointStep.PREPARE
    checkpoint._baseline = {"resident": "unchanged"}
    checkpoint.profile = CheckpointProfile(
        profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0]
    )
    if bound_session == "destination":
        queue.bind_checkpoint_restore("source", "destination")
    checkpoint.session_id = bound_session
    if bound_session is not None:
        queue.set_checkpoint_validation(bound_session, "probe")
    context = CheckpointContext(
        protocol_version=1,
        operation_id="abort",
        session_id="destination",
        session_kind="restore",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=1,
    )
    evidence = checkpoint._apply_step(
        CheckpointStep.ABORT, context, time.monotonic() + 1, None, None
    )
    assert "progression_stopped" in evidence.checks
    assert evidence.session_id == "destination"
    assert checkpoint._parked is None
    assert checkpoint._failed
    assert not queue.can_enqueue_request()
    assert queue._checkpoint_validation_token is None


@pytest.mark.parametrize(
    "owner",
    [
        "discovery",
        "active_profile",
        "scheduled_profile",
        "completed_profile",
        "rank_reporter",
        "remote_donor",
        "failed_remote_level",
        "shared_weights",
        "mx_weights",
        "pending_profile",
        "resource",
        "cached_nccl",
    ],
)
def test_profile_rejects_present_external_owners(monkeypatch, owner: str) -> None:
    """Absent owners are supported; actual auxiliary owners or profiling are not."""
    for key in (
        "TLLM_NCCL_SYMMETRIC_ZERO_COPY",
        "TRTLLM_PROXY_BATCH_REQUESTS",
        "TRTLLM_GPU_KEEPALIVE",
    ):
        monkeypatch.setenv(key, "0")
    monkeypatch.setattr("tensorrt_llm._torch.distributed.ops._NCCL_SYMMETRIC_ZERO_COPY", False)
    manager = object.__new__(KVCacheManagerV2)
    manager._sharing = None
    manager.impl = SimpleNamespace(cache_tier_list=["gpu"])
    engine = SimpleNamespace(
        _rank_reporter=None,
        _disable_mpi=False,
        enable_attention_dp=False,
        dist=SimpleNamespace(world_size=2, pp_size=1, cp_size=1),
        llm_args=SimpleNamespace(
            memory_monitor_config=None,
            num_serve_frontends=1,
            num_postprocess_workers=0,
            enable_resource_governor=False,
            allreduce_strategy="NCCL",
            torch_compile_config=None,
            guided_decoding_backend=None,
            kv_cache_config=SimpleNamespace(kv_events_config=None),
        ),
        model_engine=SimpleNamespace(
            model=object.__new__(Qwen3ForCausalLM),
            model_loader=SimpleNamespace(_gms_backend=None, _checkpoint_loader=None),
        ),
        kv_cache_transceiver=None,
        kv_connector_manager=None,
        draft_model_engine=None,
        drafter=None,
        dwdp_manager=None,
        _openengine_discovery={},
        kv_cache_manager=manager,
        enable_kv_cache_reuse=False,
        resource_manager=SimpleNamespace(
            resource_managers={
                ResourceManagerType.KV_CACHE_MANAGER: manager,
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER: None,
                ResourceManagerType.CROSS_KV_CACHE_MANAGER: None,
            }
        ),
    )
    checkpoint = object.__new__(NativeCheckpoint)
    checkpoint.engine = engine
    engine.get_openengine_discovery = lambda: engine._openengine_discovery
    controller = ProfileController(
        rank=0,
        current_iteration=lambda: 1,
        is_warmup=lambda: False,
        broadcast_start=lambda config: None,
        broadcast_stop=lambda: None,
    )
    controller.profile_start_iters.clear()
    engine._profile_controller = controller
    checkpoint._check_profile()
    if owner == "discovery":
        engine._openengine_discovery = {"publisher": "present"}
    elif owner == "active_profile":
        controller._profile_enabled = True
    elif owner == "scheduled_profile":
        controller.profile_start_iters.add(10)
    elif owner == "completed_profile":
        controller.profile_start_iters.add(0)
        checkpoint._check_profile()
        return
    elif owner == "cached_nccl":
        monkeypatch.setattr("tensorrt_llm._torch.distributed.ops._NCCL_SYMMETRIC_ZERO_COPY", True)
    elif owner == "rank_reporter":
        engine._rank_reporter = object()
    elif owner == "remote_donor":
        manager._remote_donor = object()
    elif owner == "failed_remote_level":
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

        manager.impl.cache_tier_list = [CacheTier.GPU_MEM, CacheTier.REMOTE]
        manager.impl.any_remote_level_failed = True
        assert not manager.has_cache_tier_below_gpu
    elif owner == "shared_weights":
        engine.model_engine.model_loader._gms_backend = object()
    elif owner == "mx_weights":
        engine.model_engine.model_loader._checkpoint_loader = SimpleNamespace(
            checkpoint_format="MX"
        )
    elif owner == "pending_profile":
        controller._runtime_profile_pending_start_iter = 0
    else:
        engine.resource_manager.resource_managers[ResourceManagerType.CROSS_KV_CACHE_MANAGER] = (
            object()
        )
    with pytest.raises(
        RuntimeError,
        match=(
            "MX weight"
            if owner == "mx_weights"
            else "external KV|profiling window|resource manager|effective NCCL|rank reports|remote KV|GMS-backed"
        ),
    ):
        checkpoint._check_profile()


def test_rank_rejects_out_of_order_activation(protected_engine) -> None:
    """A valid session alone cannot bypass restore and validation ordering."""
    checkpoint = object.__new__(NativeCheckpoint)
    checkpoint.engine = protected_engine
    checkpoint._phase = CheckpointStep.PREPARE
    ctx = CheckpointContext(
        protocol_version=1,
        operation_id="activate",
        session_id="source",
        session_kind="source",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=1,
    )
    with pytest.raises(RuntimeError, match="out of order"):
        checkpoint._apply_step(
            CheckpointStep.ACTIVATION_COMMIT, ctx, time.monotonic() + 1, None, None
        )
    assert protected_engine.executor_request_queue.checkpoint_admission_closed()


def _native_control(protected_engine):
    """Retain native shutdown ownership with only the scheduler context mocked."""
    checkpoint = object.__new__(NativeCheckpoint)
    checkpoint.engine = protected_engine
    checkpoint.session_id = "source"
    checkpoint._stop = threading.Event()
    checkpoint._command_lock = threading.Lock()
    checkpoint._listener = None
    checkpoint._close_complete = False
    checkpoint._parked = MagicMock()
    checkpoint._comm = None
    checkpoint._pending_close_acks = None
    checkpoint._pending_sends = []
    checkpoint._failed = False
    checkpoint._completed = {}
    checkpoint._phase = None
    return checkpoint


@pytest.fixture
def native_control(protected_engine):
    return _native_control(protected_engine)


_TP1_PREPARE_ERRORS = {
    "negative_history": "invalid history length",
    "history_over_capacity": "invalid history length",
    "zero_beams": "invalid beam width",
    "too_many_beams": "invalid beam width",
    "wrong_block_count": "invalid block count",
    "negative_row": "row -1) has an out-of-range scheduler row",
    "row_at_limit": "row 4) has an out-of-range scheduler row",
    "duplicate_row": "owner 43 (row 0) shares a scheduler row",
    "missing_live_page": "group 0, beam 0: missing live page at block 0",
    "native_prepare": "untracked native cache",
}


@pytest.mark.parametrize(
    "change,error",
    [
        *_TP1_PREPARE_ERRORS.items(),
        ("unused_tail", None),
        ("missing_backing", "backing"),
        ("orphan_row", "owners do not match"),
        ("unexpected_owner", "owners do not match"),
        ("user_owner", "user KV owner: 42"),
        ("swapped_rows", "resident storage"),
        ("wrong_owner", "owner 42 (row 0) has cache ID 41"),
        ("suspended", "owner 42 (row 0) is inactive"),
        ("committed_prefix", "owner 42 (row 0) has committed tokens"),
        ("batch_member", "Batch-owned page table"),
        ("evictable_prefix", "evictable"),
        ("stale_table", "page table"),
        ("stale_host_row", "page table"),
        ("expired_window_page", None),
        ("scaled_guard", None),
        ("wrong_guard", "guard"),
        ("moved_page", "resident storage"),
        ("leaked_page", "resident storage"),
        ("validation_end", "Validation left stale owners"),
        ("activation_prepare", "Activation lacks current protected runtime evidence"),
        ("native_restore", "untracked native cache"),
        ("native_validation_end", "untracked native cache"),
        ("native_activation_prepare", "untracked native cache"),
        ("unchanged", None),
    ],
)
def test_resident_tp1_restore_gates_admission(
    native_control: NativeCheckpoint,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    error: str | None,
) -> None:
    """Exercise real rank restore and admission with native KV/CUDA reads at the boundary."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _GUARD_PAGE_REQUEST_ID

    control = native_control
    engine = control.engine
    queue = engine.executor_request_queue
    control._host = socket.gethostname()
    control._device_uuid = "test-gpu"
    engine.device_id = 0
    engine.control_action = MagicMock()
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    monkeypatch.setattr(
        "torch.cuda.get_device_properties", lambda device: SimpleNamespace(uuid="test-gpu")
    )
    control._check_profile = MagicMock()
    engine.active_requests, engine.waiting_queue, engine.previous_batch = [], [], None
    engine._has_pending_connector_transfers = lambda: False
    engine.model_engine = MagicMock()
    engine.resource_manager = MagicMock()
    engine.llm_args = SimpleNamespace(kv_cache_config=SimpleNamespace(max_gpu_total_bytes=128))
    runner = MagicMock()
    guard = change in ("scaled_guard", "wrong_guard")
    owner = _GUARD_PAGE_REQUEST_ID if guard else 42
    runner.retiring_padding_ids.return_value = set() if guard else {owner}
    control._resident_decoder = lambda: SimpleNamespace(
        cuda_graph_runner=runner, _buffers=make_dataclass("Buffers", [])()
    )
    manager = engine.kv_cache_manager = MagicMock(spec=KVCacheManagerV2)
    manager.layer_offsets = {3: 0} if guard else {}
    manager.guard_page_index.return_value = 6
    manager.get_batch_cache_indices.return_value = [[6]]
    manager.get_buffers.return_value = SimpleNamespace(
        data_ptr=lambda: 123, shape=(8,), stride=lambda: (1,)
    )
    manager.tokens_per_block = 16
    manager.max_beam_width = 1
    manager.num_pools = 1
    manager.impl = MagicMock()
    manager.impl.get_num_bytes.return_value = 128
    manager.impl.is_memory_ready.return_value = True
    manager.impl.is_stats_excluded.return_value = True
    pool = SimpleNamespace(total=8, free=7, evictable=0)
    manager.get_storage_statistics.return_value = [pool]
    manager.index_mapper = MagicMock()
    manager.index_mapper.size.return_value = 1
    rows = {owner: 0}
    manager.index_mapper.get_index.side_effect = rows.__getitem__
    manager.index_mapper.num_free_slots.return_value = 3
    slot = -1 if change in ("missing_live_page", "expired_window_page") else 3
    manager._stale_block_range.return_value = (0, int(change == "expired_window_page"))
    owned, table, host_row = [slot], [slot, -1], array("i", [slot, -1])
    manager.host_kv_cache_block_offsets = {(0, 0, 0): host_row}
    cache = SimpleNamespace(
        id=owner,
        batch_row=None,
        is_active=True,
        num_committed_tokens=0,
        capacity=1,
        history_length=1,
        num_blocks=1,
        beam_width=1,
        get_aggregated_page_indices=lambda group, beam: owned,
        get_base_page_indices=lambda group, beam: table,
    )
    manager.kv_cache_map = {owner: cache}
    validate = manager.impl.validate_resident_owners
    if change == "native_prepare":
        # An empty engine inventory does not prove that the native registry is empty.
        manager.kv_cache_map.clear()
        runner.retiring_padding_ids.return_value = set()
        manager.index_mapper.size.return_value = 0
        pool.free = pool.total
        validate.side_effect = RuntimeError("untracked native cache")
    elif change in ("swapped_rows", "duplicate_row"):
        rows[43] = 1
        runner.retiring_padding_ids.return_value = set(rows)
        manager.index_mapper.size.return_value = 2
        manager.index_mapper.num_free_slots.return_value = 2
        other = SimpleNamespace(**vars(cache))
        other.id = 43
        other.get_aggregated_page_indices = lambda group, beam: [4]
        other.get_base_page_indices = lambda group, beam: [4, -1]
        manager.kv_cache_map[other.id] = other
        manager.host_kv_cache_block_offsets[0, 1, 0] = array("i", [4, -1])
        pool.free -= 1
    # Reject malformed source state before it can become the comparison baseline.
    if change == "negative_history":
        cache.history_length = -1
    elif change == "history_over_capacity":
        cache.history_length = cache.capacity + 1
    elif change == "zero_beams":
        cache.beam_width = 0
    elif change == "too_many_beams":
        cache.beam_width = manager.max_beam_width + 1
    elif change == "wrong_block_count":
        cache.num_blocks += 1
    elif change == "negative_row":
        rows[owner] = -1
    elif change == "row_at_limit":
        rows[owner] = 4
    elif change == "duplicate_row":
        rows[43] = rows[owner]
    control.profile = CheckpointProfile(profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0])
    queue.open_checkpoint_admission("source")
    assert queue.can_enqueue_request()
    control.session_id = None
    control._parked = None
    control._baseline = None
    source = CheckpointContext(
        protocol_version=1,
        operation_id="prepare",
        session_id="source",
        session_kind="source",
        template_id="template",
        profile_digest=control.profile.profile_digest,
        cohort_digest=control.profile.cohort_digest,
        expected_state_version=0,
        time_budget_seconds=60,
    )
    prepared = control._run_message(
        {
            "step": CheckpointStep.PREPARE.value,
            "context": source.model_dump(),
            "remaining_seconds": source.time_budget_seconds,
        }
    )
    assert not queue.can_enqueue_request()
    if change in _TP1_PREPARE_ERRORS:
        if change == "native_prepare":
            validate.assert_called_once_with([])
        else:
            validate.assert_not_called()
        assert error is not None and error in (prepared["error"] or "")
        assert control._baseline is None
        assert control._phase is None
        assert queue.admission_state is RequestAdmissionState.FAILED
        return
    assert prepared["error"] is None
    assert control._phase is CheckpointStep.PREPARE
    if change == "unused_tail":
        table[1] = 5
    elif change == "native_restore":
        validate.reset_mock()
        validate.side_effect = RuntimeError("untracked native cache")
    elif change == "missing_backing":
        manager.impl.is_memory_ready.return_value = False
        manager.impl.is_stats_excluded.reset_mock()
    elif change == "orphan_row":
        manager.index_mapper.size.return_value += 1
    elif change == "unexpected_owner":
        manager.kv_cache_map[43] = SimpleNamespace(num_committed_tokens=0)
    elif change == "user_owner":
        manager.impl.is_stats_excluded.return_value = False
    elif change == "swapped_rows":
        # Keep both page tables valid. Only the retained owner-to-row mapping changes.
        rows[owner], rows[43] = rows[43], rows[owner]
        offsets = manager.host_kv_cache_block_offsets
        offsets[0, 0, 0], offsets[0, 1, 0] = offsets[0, 1, 0], offsets[0, 0, 0]
    elif change == "wrong_owner":
        cache.id = 41
    elif change == "suspended":
        cache.is_active = False
    elif change == "committed_prefix":
        cache.num_committed_tokens = 1
    elif change == "batch_member":
        cache.batch_row = 0
    elif change == "evictable_prefix":
        pool.evictable = 1
    elif change == "stale_table":
        table[0] = 4
    elif change == "stale_host_row":
        host_row[0] = 4
    elif change == "moved_page":
        owned[0] = table[0] = host_row[0] = 4
    elif change == "wrong_guard":
        manager.guard_page_index.return_value = 7
    elif change == "leaked_page":
        pool.free -= 1
    else:
        assert change in (
            "expired_window_page",
            "scaled_guard",
            "validation_end",
            "activation_prepare",
            "native_validation_end",
            "native_activation_prepare",
            "unchanged",
        )
    ctx = source.model_copy(
        update={
            "operation_id": "restore",
            "session_id": "destination",
            "session_kind": "restore",
            "expected_state_version": 1,
        }
    )
    message = {
        "step": CheckpointStep.RESTORE.value,
        "context": ctx.model_dump(),
        "remaining_seconds": ctx.time_budget_seconds,
        "source_session_id": source.session_id,
    }
    if change == "scaled_guard":
        manager.get_batch_cache_indices.reset_mock()
    reply = control._run_message(message)
    assert not queue.can_enqueue_request()
    if change == "missing_backing":
        manager.impl.is_stats_excluded.assert_not_called()
    if change == "scaled_guard":
        manager.get_batch_cache_indices.assert_called_once_with(
            [_GUARD_PAGE_REQUEST_ID], layer_idx=3
        )
    if change.removeprefix("native_") in ("validation_end", "activation_prepare", "unchanged"):
        assert reply["error"] is None
        assert control._phase is CheckpointStep.RESTORE
        reply = _validate_resident_tp1(control, ctx, pool, change)
        if change == "unchanged":
            assert reply["error"] is None
            assert queue.can_enqueue_request()
            return
    if error is None:
        assert reply["error"] is None
        assert control._phase is CheckpointStep.RESTORE
    else:
        assert error in reply["error"]
        if change.startswith("native_"):
            validate.assert_called_once_with([cache])
            previous = {
                "native_restore": CheckpointStep.PREPARE,
                "native_validation_end": CheckpointStep.VALIDATION_START,
                "native_activation_prepare": CheckpointStep.VALIDATION_END,
            }
            assert control._phase is previous[change]
        assert queue.admission_state is RequestAdmissionState.FAILED
        with pytest.raises(RuntimeError):
            queue.open_checkpoint_admission("destination")
        assert not queue.can_enqueue_request()


def _validate_resident_tp1(
    control: NativeCheckpoint, ctx: CheckpointContext, pool: SimpleNamespace, change: str
) -> dict:
    """Inject a pool or native ownership failure after a successful restore."""
    queue = control.engine.executor_request_queue

    def run(step: CheckpointStep, **kwargs: str) -> dict:
        assert not queue.can_enqueue_request()
        return control._run_message(
            {
                "step": step.value,
                "context": dict(ctx.model_dump(), operation_id=step.value),
                "remaining_seconds": ctx.time_budget_seconds,
                **kwargs,
            }
        )

    assert run(CheckpointStep.VALIDATION_START, validation_token="probe")["error"] is None
    control._observe_replay("probe", 1, {}, {})
    for step in (CheckpointStep.VALIDATION_END, CheckpointStep.ACTIVATION_PREPARE):
        if change == f"native_{step.value}":
            validate = control.engine.kv_cache_manager.impl.validate_resident_owners
            validate.reset_mock()
            validate.side_effect = RuntimeError("untracked native cache")
            return run(step)
        if change == step.value:
            pool.free -= 1
            return run(step)
        assert run(step)["error"] is None
    return run(CheckpointStep.ACTIVATION_COMMIT)


def test_shutdown_retains_resources_while_command_is_active(native_control) -> None:
    """A timed-out shutdown must not unpark a command that still owns the engine."""
    parked = native_control._parked
    native_control._command_lock.acquire()
    try:
        with pytest.raises(TimeoutError, match="command is still active"):
            native_control.close(timeout=0.001)
        parked.__exit__.assert_not_called()
        assert native_control._parked is parked
        assert native_control._stop.is_set()
        assert not native_control.engine.executor_request_queue.can_enqueue_request()
    finally:
        native_control._command_lock.release()
    native_control.close()
    parked.__exit__.assert_called_once_with(None, None, None)
    assert native_control._parked is None
    native_control.close()
    parked.__exit__.assert_called_once()


def test_shutdown_requires_listener_retirement(native_control) -> None:
    """A listener that cannot stop requires host cleanup, not native resource release."""
    native_control.engine.dist.rank = 1
    native_control._comm = MagicMock()
    native_control._listener = MagicMock(spec=threading.Thread)
    native_control._listener.is_alive.return_value = True
    with pytest.raises(TimeoutError, match="listener is still active"):
        native_control.close(timeout=0.001)


def test_shutdown_timeout_reports_required_supervisor_cleanup(
    protected_engine, monkeypatch
) -> None:
    """Do not release native resources when a checkpoint command still owns them."""
    engine = protected_engine
    engine.worker_started = True
    engine.checkpoint = MagicMock(spec=NativeCheckpoint)
    engine.checkpoint.close.side_effect = TimeoutError("command is still active")
    shutdown = MagicMock()
    monkeypatch.setattr(engine.executor_request_queue, "enqueue_shutdown_request", shutdown)
    log = MagicMock()
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.py_executor.logger.error", log)
    with pytest.raises(TimeoutError, match="command is still active"):
        engine._release_execution_resources()
    shutdown.assert_not_called()
    assert "entire worker job" in log.call_args.args[0]


def test_shutdown_rejects_more_command_work(native_control) -> None:
    """A command cannot continue after shutdown starts, even with unexpired budget."""
    native_control.close()
    with pytest.raises(RuntimeError, match="shutting down"):
        native_control._remaining(time.monotonic() + 10)


def test_revocation_during_restore_rebind(native_control) -> None:
    """Queue ownership can advance before the rank's session field is assigned."""
    queue = native_control.engine.executor_request_queue
    queue.bind_checkpoint_restore("source", "destination")
    queue.set_checkpoint_validation("destination", "probe")
    native_control.fail_closed()
    assert native_control.session_id == "source"
    assert queue.admission_state is RequestAdmissionState.FAILED
    assert queue._checkpoint_validation_token is None


def test_late_cancel_is_not_executable_work(protected_engine: PyExecutor) -> None:
    """A disconnected response can leave cancellation behind a parked sentinel."""
    queue = protected_engine.executor_request_queue
    worker = SimpleNamespace(engine=protected_engine, _client_id_to_request_id={1: 123})
    assert not protected_engine.can_enqueue_requests()
    BaseWorker.abort_request(worker, 1)
    assert queue.get_request_queue_size() == 1
    assert not queue.has_pending_non_cancellation_requests()
    queue.enqueue_control_request(checkpoint_session="source")
    assert queue.has_pending_non_cancellation_requests()
    queue.fail_checkpoint()
    BaseWorker.abort_request(worker, 1)
    assert queue.get_request_queue_size() == 2


def test_standard_loaded_tokenizer_has_stable_profile() -> None:
    """Hash tokenizer behavior, not a runtime object's address or repr."""
    from test_common.serve.fakes import make_fake_tokenizer

    from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer

    first = TorchLlmArgs(model="/tmp/dummy_model", tokenizer=make_fake_tokenizer())
    second = TorchLlmArgs(model="/tmp/dummy_model", tokenizer=make_fake_tokenizer())
    assert _checkpoint_configuration(first) == _checkpoint_configuration(second)
    assert isinstance(second.tokenizer, TransformersTokenizer)
    second.tokenizer.tokenizer.add_tokens(["new_token"])
    assert _checkpoint_configuration(first) != _checkpoint_configuration(second)


@pytest.mark.parametrize("acknowledged", [True, False])
def test_shutdown_waits_for_peer_release(native_control, acknowledged) -> None:
    """Do not release the leader's resources without peer shutdown evidence."""
    checkpoint = native_control
    checkpoint.engine.dist.world_size = 2
    comm = MagicMock()
    comm.Iprobe.return_value = acknowledged
    comm.isend.return_value.test.side_effect = lambda: (comm.recv.called, None)
    checkpoint._comm = comm
    parked = checkpoint._parked
    if acknowledged:
        checkpoint.close(timeout=0.1)
        comm.recv.assert_called_once()
        parked.__exit__.assert_called_once()
    else:
        with pytest.raises(TimeoutError, match="peer shutdown"):
            checkpoint.close(timeout=0.001)
        parked.__exit__.assert_not_called()
        assert checkpoint._pending_sends == [comm.isend.return_value]
        assert not checkpoint.engine.can_enqueue_requests()
        # A retry must await the original CLOSE, not post to a listener that may have exited.
        comm.Iprobe.return_value = True
        checkpoint.close(timeout=1)
        parked.__exit__.assert_called_once()
    comm.isend.assert_called_once()


def test_failed_prepare_cancels_unowned_sentinel(native_control, monkeypatch) -> None:
    """A peer can fail before entering control_action while a sentinel is in flight."""
    checkpoint = native_control
    checkpoint.engine.device_id = 0
    checkpoint._completed = {}
    checkpoint._phase = None
    checkpoint.session_id = None
    checkpoint._parked = None
    checkpoint.profile = CheckpointProfile(
        profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0]
    )
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    checkpoint._check_profile = MagicMock(side_effect=RuntimeError("profiling window"))
    context = CheckpointContext(
        protocol_version=1,
        operation_id="prepare",
        session_id="source",
        session_kind="source",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=1,
    )
    message = {"step": "prepare", "context": context.model_dump(), "remaining_seconds": 1}
    reply = checkpoint._run_message(message)
    assert reply["error"] == "profiling window"
    assert checkpoint.engine._pop_sleep_wakeup_abort("checkpoint:prepare")
    assert checkpoint._run_message(message) == reply
    checkpoint._check_profile.assert_called_once()


@pytest.mark.parametrize("step", [CheckpointStep.PREPARE, CheckpointStep.VALIDATION_END])
def test_failed_park_owner_retires_scheduler_once(native_control, monkeypatch, step) -> None:
    """A failure after acquiring control must not wake the scheduler ahead of its owner."""
    checkpoint = native_control
    engine = checkpoint.engine
    engine.checkpoint = checkpoint
    engine.device_id = 0
    engine.model_engine = MagicMock()
    engine._active_control_id = "checkpoint:hold"
    engine.control_request_barrier.set()
    checkpoint._parked = None
    if step == CheckpointStep.PREPARE:
        checkpoint.session_id = None
        checkpoint._check_profile = MagicMock()
    else:
        checkpoint._phase = CheckpointStep.VALIDATION_START
        checkpoint._validation_replays = 1
    checkpoint.profile = CheckpointProfile(
        profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0]
    )
    checkpoint._inventory = MagicMock(side_effect=RuntimeError("inventory failed after park"))
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
    ctx = CheckpointContext(
        protocol_version=1,
        operation_id="hold",
        session_id="source",
        session_kind="source" if step == CheckpointStep.PREPARE else "restore",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=1,
    )
    message = {"step": step.value, "context": ctx.model_dump(), "remaining_seconds": 1}
    try:
        reply = checkpoint._run_message(message)
        assert reply["error"] == "inventory failed after park"
        assert checkpoint._run_message(message) == reply
        assert checkpoint._parked is not None and engine._control_action_lock.locked()
        assert engine.control_request_barrier.is_set() and not engine.control_action_done.is_set()
        assert engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
    finally:
        checkpoint.close()
    assert engine.control_action_done.is_set() and not engine.control_request_barrier.is_set()
    assert not engine._control_action_lock.locked()
    assert engine._pop_sleep_wakeup_abort("checkpoint:hold") is None
    engine.control_action_done.clear()  # The scheduler consumes its one completion.
    checkpoint.close()
    assert not engine.control_action_done.is_set()
    assert engine._pop_sleep_wakeup_abort("checkpoint:hold") is None


def test_failed_group_does_not_dispatch_late_prepare(native_control) -> None:
    checkpoint = native_control
    checkpoint._failed = True
    checkpoint._comm = MagicMock()
    context = CheckpointContext(
        protocol_version=1,
        operation_id="prepare",
        session_id="source",
        session_kind="source",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=1,
    )
    with pytest.raises(RuntimeError, match="group failed"):
        checkpoint.group_step("prepare", context.model_dump(), 1)
    checkpoint._comm.isend.assert_not_called()


@pytest.mark.parametrize("local_close", [False, True])
def test_peer_listener_releases_park_before_shutdown_ack(
    native_control, monkeypatch, local_close: bool
) -> None:
    checkpoint = native_control
    checkpoint.engine.device_id = 0
    checkpoint.engine.dist.rank = 1
    comm = MagicMock()
    comm.Iprobe.return_value = False

    def receive(*, source, tag, status):
        assert source == MPI.ANY_SOURCE and tag == MPI.ANY_TAG
        status.Set_source(0)
        status.Set_tag(_CheckpointTag.CLOSE)
        return 1.0

    comm.recv.side_effect = receive
    checkpoint._comm = comm
    parked = checkpoint._parked
    events = []
    parked.__exit__.side_effect = lambda *args: events.append("release")
    pending = MagicMock(spec=pkl5.Request)
    pending.test.return_value = (True, None)

    def send_ack(*args, **kwargs):
        events.append("ack")
        return pending

    comm.isend.side_effect = send_ack
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.checkpoint.set_thread_local_mpi_comm", lambda comm: None
    )
    checkpoint._listen()
    if local_close:
        # The receive loop has ended, but thread-local cleanup can still be running.
        checkpoint._listener = MagicMock(spec=threading.Thread)
        checkpoint._listener.is_alive.return_value = False
        checkpoint.close(timeout=1)
        checkpoint._listener.join.assert_called_once()
    assert events == ["release", "ack"]
    comm.isend.assert_called_once_with(True, dest=0, tag=_CheckpointTag.CLOSE_ACK)
    comm.Iprobe.assert_not_called()
    pending.test.assert_called_once()
    assert checkpoint._pending_sends == []
    assert checkpoint._stop.is_set()
    assert checkpoint.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED


def test_peer_listener_failure_logs_and_retains_park(native_control, monkeypatch) -> None:
    """A receive error is not authority to release a scheduler park."""
    checkpoint = native_control
    checkpoint.engine.device_id = 0
    checkpoint._comm = MagicMock()
    checkpoint._comm.recv.side_effect = RuntimeError("checkpoint receive failed")
    checkpoint.engine.dist.rank = 1
    parked = checkpoint._parked
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    mpi_context = MagicMock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.checkpoint.set_thread_local_mpi_comm", mpi_context
    )
    log = MagicMock()
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.checkpoint.logger.error", log)

    checkpoint._listen()

    parked.__exit__.assert_not_called()
    assert checkpoint._parked is parked
    assert not checkpoint._close_complete
    with pytest.raises(TimeoutError, match="leader shutdown is unconfirmed"):
        checkpoint.close(timeout=0.01)
    parked.__exit__.assert_not_called()
    assert checkpoint.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
    mpi_context.assert_called_with(None)
    log.assert_called_once()
    assert "host cleanup is required" in log.call_args.args[0]
    assert "RuntimeError: checkpoint receive failed" in log.call_args.args[1]


@pytest.mark.parametrize("fault", ["receive_error", "peer_shutdown"])
def test_source_fence_after_tp2_prepare(monkeypatch, fault) -> None:
    """Run both PREPAREs and challenge the parked cohort over a fault-injected transport."""
    leader, peer = (_native_control(_protected_engine()) for _ in range(2))
    for rank, control in enumerate((leader, peer)):
        engine = control.engine
        engine.dist.rank, engine.dist.world_size = rank, 2
        engine.executor_request_queue.open_checkpoint_admission("source")
        engine.checkpoint = control
        engine.device_id = 0
        engine.model_engine = MagicMock()
        # Supply the scheduler acknowledgement; control_action owns the real park lock/events.
        engine._active_control_id = "checkpoint:prepare"
        engine.control_request_barrier.set()
        control.session_id = control._parked = None
        control._inventory = MagicMock(return_value={"resident": rank})
        control._check_profile = MagicMock()
        control.profile = CheckpointProfile(
            profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0, 1]
        )
        control._comm = MagicMock()
    inbox, acks = Queue(), Queue()
    sent = MagicMock()
    sent.test.return_value = (True, None)
    dropped = []
    drop_next = threading.Event()

    def leader_send(message, *, dest, tag):
        assert dest == 1 and tag in (_CheckpointTag.ACTION, _CheckpointTag.CLOSE)
        inbox.put((tag, message))
        return sent

    def peer_receive(*, source, tag, status):
        assert source == MPI.ANY_SOURCE and tag == MPI.ANY_TAG
        received, message = inbox.get(timeout=5)
        if received is None:
            raise RuntimeError("injected receive failure after PREPARE")
        status.Set_source(0)
        status.Set_tag(received)
        return message

    def peer_send(message, *, dest, tag):
        assert dest == 0 and tag in (_CheckpointTag.ACK, _CheckpointTag.CLOSE_ACK)
        if drop_next.is_set():
            dropped.append(message)
            drop_next.clear()
        else:
            acks.put((tag, message))
        return sent

    def leader_receive(*, source, tag):
        actual, message = acks.get_nowait()
        assert source == 1 and actual == tag
        return message

    leader._comm.isend.side_effect = leader_send
    leader._comm.Iprobe.side_effect = lambda **kwargs: not acks.empty()
    leader._comm.recv.side_effect = leader_receive
    peer._comm.recv.side_effect = peer_receive
    peer._comm.isend.side_effect = peer_send
    peer._comm.Iprobe.return_value = False
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    monkeypatch.setattr("torch.cuda.synchronize", lambda: None)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.checkpoint.set_thread_local_mpi_comm", lambda comm: None
    )

    def rpc(method, args, non_block):
        assert non_block
        future = Future()
        if method == "checkpoint_profile":
            future.set_result(leader.profile.model_dump())
        else:
            assert method == "checkpoint_step"
            future.set_result(leader.group_step(*args))
        return (future,)

    life = CheckpointLifecycle(ExecutorCheckpointBackend(SimpleNamespace(_collective_rpc=rpc)))
    source = life.get_lifecycle_status().source_session_id
    ctx = CheckpointContext(
        protocol_version=1,
        operation_id="prepare",
        session_id=source,
        session_kind="source",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=0,
        time_budget_seconds=10,
    )
    peer.start()
    try:
        result = life.prepare_capture(PrepareCaptureRequest(context=ctx))
        assert result.status == "completed", result.error
        assert len(result.rank_results) == 2
        assert life.get_lifecycle_status().readiness.capture_safe
        monkeypatch.setattr("tensorrt_llm.executor.checkpoint._CAPTURE_CHECK_TIMEOUT_SECONDS", 0.15)
        drop_next.set()
        assert not life.get_lifecycle_status().readiness.capture_safe
        assert len(dropped) == 1
        assert life.get_lifecycle_status().readiness.capture_safe  # Fresh retry is possible.
        if fault == "receive_error":
            inbox.put((None, None))
            peer._listener.join(timeout=1)
            assert not peer._listener.is_alive()
        with pytest.raises(TimeoutError):
            peer.close(timeout=0.02)
        assert peer._parked is not None and peer.engine._control_action_lock.locked()
        assert not peer.engine.control_action_done.is_set()
        acks.put((_CheckpointTag.ACK, dropped[0]))  # Delayed, positive, but for another nonce.
        status = life.get_lifecycle_status()
        assert status.operation == result and not status.readiness.capture_safe
        assert not life.admission_open()
        assert len(leader._completed) == len(peer._completed) == len(life._operations) == 1
        if fault == "peer_shutdown":
            leader.close(timeout=1)
            peer.close(timeout=1)
            assert peer.engine.control_action_done.is_set()
        else:
            # Exercise worker teardown after this peer listener has actually exited.
            # Only shorten the close budget; the engine must stop before scheduler teardown.
            leader.engine.worker_started = True
            close = leader.close
            monkeypatch.setattr(leader, "close", lambda: close(timeout=0.02))
            shutdown = MagicMock()
            monkeypatch.setattr(
                leader.engine.executor_request_queue, "enqueue_shutdown_request", shutdown
            )
            with pytest.raises(TimeoutError, match="peer shutdown"):
                leader.engine._release_execution_resources()
            shutdown.assert_not_called()
            assert leader._parked is not None and leader.engine._control_action_lock.locked()
            assert not leader.engine.control_action_done.is_set()
    finally:
        if peer._listener.is_alive():
            inbox.put((_CheckpointTag.CLOSE, 1))
            peer._listener.join(timeout=1)


@pytest.mark.parametrize(
    "phase", [None, CheckpointStep.VALIDATION_END, CheckpointStep.ACTIVATION_COMMIT]
)
def test_peer_first_shutdown_waits_for_matched_leader_close(monkeypatch, phase) -> None:
    """Start local close first; neither send completes until the other rank receives it."""
    leader, peer = (_native_control(_protected_engine()) for _ in range(2))
    for rank, control in enumerate((leader, peer)):
        control.engine.dist.rank, control.engine.dist.world_size = rank, 2
        control.engine.device_id = 0
        control._comm = MagicMock()
        control._phase = phase
        if phase != CheckpointStep.VALIDATION_END:
            control._parked = None
    peer_park, leader_park = peer._parked, leader._parked
    inbox = Queue()
    ack_posted, ack_matched = threading.Event(), threading.Event()
    close_matched = threading.Event()
    local_sent, local_matched, local_probed = (threading.Event() for _ in range(3))

    def send_close(message, *, dest, tag):
        assert dest == 1 and tag == _CheckpointTag.CLOSE
        if local_sent.is_set():
            assert local_probed.wait(1)
        inbox.put((0, message, close_matched))
        return SimpleNamespace(test=lambda: (close_matched.is_set(), None))

    def receive_close(*, source, tag, status):
        assert source in (0, MPI.ANY_SOURCE) and tag == MPI.ANY_TAG
        sender, budget, matched = inbox.get(timeout=3)
        status.Set_source(sender)
        status.Set_tag(_CheckpointTag.CLOSE)
        matched.set()
        return budget

    def send_ack(message, *, dest, tag):
        if dest == 1 and tag == _CheckpointTag.CLOSE:
            local_sent.set()
            inbox.put((1, message, local_matched))
            return SimpleNamespace(test=lambda: (local_matched.is_set(), None))
        assert dest == 0 and tag == _CheckpointTag.CLOSE_ACK and message is True
        if peer_park is not None:
            peer_park.__exit__.assert_called_once()
        ack_posted.set()
        return SimpleNamespace(test=lambda: (ack_matched.is_set(), None))

    def receive_ack(*, source, tag):
        assert source == 1 and tag == _CheckpointTag.CLOSE_ACK and ack_posted.is_set()
        if leader_park is not None:
            leader_park.__exit__.assert_not_called()
        ack_matched.set()
        return True

    leader._comm.isend.side_effect = send_close
    leader._comm.Iprobe.side_effect = lambda **kwargs: ack_posted.is_set()
    leader._comm.recv.side_effect = receive_ack
    peer._comm.recv.side_effect = receive_close
    peer._comm.isend.side_effect = send_ack

    def probe_close(*, source, tag):
        available = not inbox.empty()
        local_probed.set()
        return available

    peer._comm.Iprobe.side_effect = probe_close
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.checkpoint.set_thread_local_mpi_comm", lambda comm: None
    )
    peer.start()
    joining = threading.Event()
    join = peer._listener.join

    def join_listener(timeout):
        joining.set()
        join(timeout)

    monkeypatch.setattr(peer._listener, "join", join_listener)
    with ThreadPoolExecutor(1) as pool:
        closing = pool.submit(peer.close, timeout=2)
        try:
            assert joining.wait(1)
            assert (
                peer.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
            )
            leader.close(timeout=1)
            closing.result(timeout=1)
        finally:
            if not close_matched.is_set():
                inbox.put((0, 0.1, close_matched))
            join(2)
    assert ack_matched.is_set() and not peer._listener.is_alive()
    assert not leader._pending_sends and not peer._pending_sends
    leader._comm.isend.assert_called_once()
    peer._comm.isend.assert_called_once()
    if leader_park is not None:
        leader_park.__exit__.assert_called_once()


@pytest.fixture
def activation_group(native_control, monkeypatch):
    """Drive production group coordination and rank transitions over a fake MPI boundary."""
    checkpoint = native_control
    checkpoint.engine.dist.world_size = 2
    checkpoint.engine.device_id = 0
    checkpoint.profile = CheckpointProfile(
        profile_digest="a" * 64, cohort_digest="b" * 64, ranks=[0, 1]
    )
    checkpoint._baseline = {"storage": "unchanged"}
    checkpoint._phase = CheckpointStep.ACTIVATION_PREPARE
    context = CheckpointContext(
        protocol_version=1,
        operation_id="activate",
        session_id="source",
        session_kind="source",
        template_id="template",
        profile_digest="a" * 64,
        cohort_digest="b" * 64,
        expected_state_version=3,
        time_budget_seconds=1,
    )
    reply = dict(
        operation_id=context.operation_id,
        step="activation_commit",
        error=None,
        evidence=RankCheckpointEvidence(
            rank=1,
            session_id=context.session_id,
            profile_digest=context.profile_digest,
            cohort_digest=context.cohort_digest,
            checks=["activation_committed"],
            state_digest="c" * 64,
        ).model_dump(),
    )
    checkpoint._comm = MagicMock()
    checkpoint._comm.Iprobe.return_value = True
    checkpoint._comm.isend.return_value.test.return_value = (True, None)
    checkpoint._comm.recv.return_value = reply
    monkeypatch.setattr("torch.cuda.set_device", lambda device: None)
    return checkpoint, context, reply


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "error",
        "session",
        "profile",
        "cohort",
        "checks",
        "rank",
        "digest",
    ],
)
def test_group_commit_keeps_leader_closed_on_bad_peer_evidence(activation_group, failure) -> None:
    checkpoint, context, reply = activation_group
    parked = checkpoint._parked
    if failure == "missing":
        checkpoint._comm.Iprobe.return_value = False
    elif failure == "error":
        reply["error"] = "peer failed"
    else:
        field, value = {
            "session": ("session_id", "stale"),
            "profile": ("profile_digest", "d" * 64),
            "cohort": ("cohort_digest", "d" * 64),
            "checks": ("checks", ["runtime_valid"]),
            "rank": ("rank", 0),
            "digest": ("state_digest", ""),
        }[failure]
        reply["evidence"][field] = value
    with pytest.raises((RuntimeError, TimeoutError)):
        checkpoint.group_step("activation_commit", context.model_dump(), 0.03)
    parked.__exit__.assert_not_called()
    assert checkpoint.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
    assert checkpoint._phase == CheckpointStep.ACTIVATION_PREPARE


def test_group_commit_ignores_stale_ack_and_retries_once(activation_group) -> None:
    checkpoint, context, reply = activation_group
    parked = checkpoint._parked
    responses = iter([{**reply, "operation_id": "old"}, reply, reply])

    def receive(**kwargs):
        response = next(responses)
        if not checkpoint._completed:
            assert checkpoint.engine.executor_request_queue.checkpoint_admission_closed()
            parked.__exit__.assert_not_called()
        return response

    checkpoint._comm.recv.side_effect = receive
    first = checkpoint.group_step("activation_commit", context.model_dump(), 1)
    assert sorted(item["rank"] for item in first) == [0, 1]
    assert not checkpoint.engine.executor_request_queue.checkpoint_admission_closed()
    assert checkpoint.group_step("activation_commit", context.model_dump(), 1) == first
    parked.__exit__.assert_called_once()


def test_group_rejects_conflicting_retry(activation_group) -> None:
    checkpoint, context, _ = activation_group
    checkpoint.group_step("activation_commit", context.model_dump(), 1)
    changed = context.model_copy(update={"template_id": "different"})
    with pytest.raises(RuntimeError, match="Conflicting"):
        checkpoint.group_step("activation_commit", changed.model_dump(), 1)
    assert checkpoint.engine.executor_request_queue.admission_state is RequestAdmissionState.FAILED
