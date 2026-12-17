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
"""GLM's BF16 draft transport survives fallback and retires with the executor."""

import gc
import sys
import weakref
from importlib import import_module
from importlib.util import find_spec, module_from_spec
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tensorrt_llm._torch.modeling_v2._native import namespace_of
from tensorrt_llm._torch.models import modeling_utils
from tensorrt_llm._torch.moe.fused_moe import nccl_ep_utils as ep
from tensorrt_llm._torch.moe.fused_moe.communication import AllGatherReduceScatter, NcclEP
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of
from tensorrt_llm.executor import rpc_worker
from tensorrt_llm.executor import worker as ipc_worker
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only
_TARGET = (
    "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"
)


@pytest.fixture
def glm(monkeypatch: pytest.MonkeyPatch):
    # Import the scheduler without loading the SM107 native library.
    spec = find_spec(_TARGET)
    assert spec is not None
    package = module_from_spec(spec)
    package.native_ops = getattr(torch.ops, namespace_of(_TARGET))
    monkeypatch.setitem(sys.modules, _TARGET, package)
    target = import_module(f"{_TARGET}._speculative")

    def init_decoder(model, trunk, *, config, **kwargs) -> None:
        nn.Module.__init__(model)
        model.model_config = config
        model.model = trunk
        model.lm_head = nn.Identity()
        model.epilogue = []

    monkeypatch.setattr(target.DecoderModelForCausalLM, "__init__", init_decoder)
    monkeypatch.setattr(target.DecoderModelForCausalLM, "__post_init__", lambda self: None)
    monkeypatch.setattr(target, "should_use_separate_draft_kv_cache", lambda spec: False)
    monkeypatch.setattr(target, "RubinMTPEagleWorker", Mock())
    monkeypatch.setattr(target, "Glm52MTPForCausalLM", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(
        sys.modules, "nccl.ep", SimpleNamespace(Layout=SimpleNamespace(RANK_MAJOR=0))
    )
    monkeypatch.setattr(ep, "_nccl_ep_installed", True)
    monkeypatch.setattr(ep, "_ep_comm_cache", {((0, 1, 2, 3), 0): ep._EpCommState()})
    monkeypatch.setattr(ep, "_ep_group_cache", {})
    monkeypatch.setattr(ep, "_ep_group_refcounts", {})
    monkeypatch.setattr(ep, "NcclEpContext", Mock(side_effect=lambda *args: Mock()))
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=Mock(size=Mock(return_value=4))))
    monkeypatch.setattr(dist, "get_backend_config", lambda group: "cuda:nccl,cpu:gloo")

    def gather(votes, vote, *, async_op: bool):
        assert async_op and vote.device.type == "cpu"
        for peer in votes:
            peer.copy_(vote)
        return Mock()

    monkeypatch.setattr(dist, "all_gather", Mock(side_effect=gather))
    return target


def _worker(
    glm: ModuleType, capacity: int, *, rank: int = 0
) -> tuple[PyExecutor, nn.Module, NcclEP]:
    mapping = Mapping(world_size=4, rank=rank, tp_size=4, moe_ep_size=4, enable_attention_dp=True)
    primary = NcclEP(mapping, 8, 512, max_num_tokens=capacity, top_k=2)
    experts = glm.Glm52CutlassBf16Experts.__new__(glm.Glm52CutlassBf16Experts)
    nn.Module.__init__(experts)
    experts.mapping = mapping
    experts.routing = SimpleNamespace(layer_idx=1)
    experts._capacity = capacity
    experts.moe_max_num_tokens = capacity * 4
    experts.comm = primary
    experts._gather = AllGatherReduceScatter(mapping)
    mlp = Mock(spec=glm.Glm52MoE, experts=experts)
    glm.Glm52MTPForCausalLM.return_value = SimpleNamespace(mtp_layers=[SimpleNamespace(mlp=mlp)])
    config = SimpleNamespace(
        mapping=mapping,
        pretrained_config=SimpleNamespace(hidden_size=512, vocab_size=8, num_hidden_layers=1),
        spec_config=SimpleNamespace(
            spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
            uses_external_draft_model=False,
            uses_replacement_heads=False,
        ),
    )
    model = glm.Glm52SpecDecOneEngineForCausalLM(SimpleNamespace(layers=[]), config, mapping)
    executor = PyExecutor.__new__(PyExecutor)
    executor._closed = False
    executor._event_loop_completed = True
    executor._event_loop_error = executor._fatal_error = None
    executor._resources_released = True
    executor._torch_mem_fraction = None
    executor.store_host_donor = None
    executor.model_engine = Mock(model=model)
    executor.draft_model_engine = None
    executor.release_rank_local_caches = Mock()
    return executor, experts, primary


@pytest.fixture
def teardown(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record worker-owned cleanup outside the model and executor."""
    from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_deepgemm as dg

    calls = Mock()
    monkeypatch.setenv("TRTLLM_WORKER_PRINT_STACKS_PERIOD", "-1")
    monkeypatch.setenv("TRTLLM_WORKER_DISABLE_GC", "0")
    monkeypatch.setattr(modeling_utils, "register_external_model_modules", Mock())
    monkeypatch.setattr(ipc_worker, "mpi_rank", lambda: 1)
    monkeypatch.setattr(ipc_worker, "mpi_comm", Mock())
    monkeypatch.setattr(ipc_worker, "set_mpi_session_cpp", Mock())
    monkeypatch.setattr(ipc_worker, "capture_worker_process_identity", Mock())
    monkeypatch.setattr(ipc_worker, "get_zmq_wire_mode", lambda: "off")
    monkeypatch.setattr(ipc_worker, "_failed_model_shutdowns", [])
    monkeypatch.setattr(dg, "release_symm_buffer_cache", calls.release_deepgemm)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", calls.destroy_pg)
    monkeypatch.setattr(torch.cuda, "empty_cache", calls.empty_cache)
    return calls


def _subordinate(executor: PyExecutor, teardown: Mock) -> ipc_worker.GenerationExecutorWorker:
    executor.shutdown_event = Event()
    executor.shutdown_event.set()
    worker = object.__new__(ipc_worker.GenerationExecutorWorker)
    worker.rank = 1
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.llm_args = SimpleNamespace(backend="pytorch")
    worker.engine = executor
    worker.checkpoint_loader = teardown.loader
    worker._handle_background_error = Mock()
    return worker


def _run_worker(worker: ipc_worker.GenerationExecutorWorker) -> None:
    # A follower needs no IPC sockets but exits through the same worker context as rank zero.
    ipc_worker.worker_main(
        worker_queues=Mock(frontend_result_queue_addrs=None),
        log_level="info",
        worker_cls=Mock(return_value=worker),
    )


def test_non_eplb_shutdown_releases_only_the_draft_reference(glm) -> None:
    for capacity in (2, 4):
        executor, experts, primary = _worker(glm, capacity)
        engine = executor.model_engine
        launches = []

        def dispatch(comm, x, *args):
            launches.append(comm)
            if comm is primary:
                primary._get_context()
                primary._handle = Mock()
            return x

        experts._chunk = dispatch
        for n in (capacity + 1, 1):
            x = torch.ones(n, 1)
            experts(
                x, x, router_bias=x, all_rank_num_tokens=[n, 1, 1, 1], allow_deferred_topk=False
            )
        assert launches == [experts._gather, experts._gather, primary]
        ctx, handle = primary._ctx, primary._handle
        other = NcclEP(experts.mapping, 8, 512, max_num_tokens=capacity, top_k=2)
        assert other._get_context() is ctx
        executor.shutdown()
        engine.release_executor_resources.assert_called_once_with(release_model_owned_graphs=True)
        handle.destroy.assert_not_called()
        executor.local_cleanup()
        executor.local_cleanup()
        handle.destroy.assert_called_once()
        assert experts.comm is None
        ctx.destroy.assert_not_called()
        other.destroy()
        ctx.destroy.assert_called_once()
        assert not ep._ep_group_cache


def test_sole_draft_owner_releases_context_before_capacity_change(glm) -> None:
    previous = None
    for capacity in (2, 4):
        executor, experts, primary = _worker(glm, capacity)
        ctx = primary._get_context()
        assert ctx is not previous
        ctx.destroy.return_value = True
        primary._handle = handle = Mock()
        assert primary.release_state().references == 1
        executor.shutdown()
        ctx.destroy.assert_not_called()
        executor.local_cleanup()
        handle.destroy.assert_called_once()
        ctx.destroy.assert_called_once()
        assert experts.comm is None
        assert not ep._ep_group_cache
        assert not ep._ep_group_refcounts
        previous = ctx
    dist.group.WORLD.monitored_barrier.assert_called()


def test_cuda_only_release_vote_uses_weight_device(
    glm: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, experts, _ = _worker(glm, 2)
    experts.w2_weight = SimpleNamespace(device=torch.device("cuda:1"))
    monkeypatch.setattr(dist, "get_backend_config", lambda group: "cuda:nccl")
    tensor = torch.tensor

    def make_vote(
        state: tuple[int, ...], *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        assert device == experts.w2_weight.device
        return tensor(state, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "tensor", make_vote)
    assert experts._agree_on_release((1,))
    dist.group.WORLD.monitored_barrier.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "partial",
        "unclosed",
        "execution",
        "graphs",
        "ownership",
        "missing",
        "late",
        "peer",
        "handle",
        "exception",
    ],
)
def test_unsafe_shutdown_retains_the_model(glm: ModuleType, teardown: Mock, failure: str) -> None:
    executor, experts, primary = _worker(glm, 2, rank=1)
    model_engine = executor.model_engine
    worker = _subordinate(executor, teardown)
    unused = NcclEP(experts.mapping, 8, 512, max_num_tokens=2, top_k=2)
    ctx = primary._get_context()
    primary._handle = handle = Mock()
    gather = dist.all_gather
    original = gather.side_effect

    def fail_peer(votes, vote, *, async_op: bool):
        work = original(votes, vote, async_op=async_op)
        if gather.call_count == (2 if failure == "peer" else 1):
            votes[1].bitwise_not_()
        return work

    original_error = None
    if failure == "partial":
        executor._event_loop_completed = False
    elif failure == "unclosed":
        executor._resources_released = False
        executor._release_execution_resources = Mock(return_value=False)
    elif failure == "execution":
        # A fatal error can still reach the normal loop exit.
        executor._fatal_error = original_error = RuntimeError("execution failed")
    elif failure == "graphs":
        original_error = TimeoutError("graph release timed out")
        model_engine.release_executor_resources.side_effect = original_error
    elif failure == "missing":
        gather.side_effect = None
        gather.return_value.wait.return_value = False
    elif failure == "late":
        dist.group.WORLD.monitored_barrier.side_effect = RuntimeError("late worker shutdown")
    elif failure in ("ownership", "peer"):
        gather.side_effect = fail_peer
    elif failure == "handle":
        handle.destroy.side_effect = RuntimeError("handle release failed")
    else:
        primary.destroy = Mock(side_effect=RuntimeError("local release failed"))
    with pytest.raises(
        (RuntimeError, TimeoutError),
        match="worker shutdown|ownership differs|release failed|timed out|execution failed|quiesce",
    ) as raised:
        _run_worker(worker)
    if original_error is not None:
        assert raised.value is original_error
    with pytest.raises(RuntimeError, match="Restart the worker") as retry:
        worker.shutdown()
    assert retry.value.__cause__ is raised.value
    assert worker.engine is executor
    assert executor._terminal_model_engines == (model_engine,)
    executor.release_rank_local_caches.assert_not_called()
    assert teardown.mock_calls == []
    unsafe = failure in ("partial", "unclosed", "execution", "graphs")
    if unsafe or failure in ("ownership", "missing", "late"):
        handle.destroy.assert_not_called()
        ctx.destroy.assert_not_called()
    if unsafe:
        gather.assert_not_called()
    if failure == "missing":
        assert isinstance(raised.value, TimeoutError)
        assert gather.return_value.wait.call_args.kwargs["timeout"].total_seconds() > 0
    if failure in ("exception", "handle", "peer"):
        assert gather.call_count == 2
    with pytest.raises(RuntimeError, match="Restart the worker"):
        unused._get_context()
    with pytest.raises(RuntimeError, match="Restart the worker"):
        NcclEP(experts.mapping, 8, 512, max_num_tokens=2, top_k=2)


@pytest.mark.parametrize("failure", [None, "missing"])
def test_worker_task_retains_failed_owners_until_exit(
    glm: ModuleType, teardown: Mock, failure: str | None
) -> None:
    executor, experts, primary = _worker(glm, 2, rank=1)
    executor_ref = weakref.ref(executor)
    model_ref = weakref.ref(executor.model_engine)
    ctx = primary._get_context()
    ctx.destroy.return_value = True
    worker = _subordinate(executor, teardown)

    if failure == "missing":
        dist.all_gather.side_effect = None
        dist.all_gather.return_value.wait.return_value = False
        with pytest.raises(TimeoutError, match="transport release timed out"):
            _run_worker(worker)
        assert teardown.mock_calls == []
    else:
        _run_worker(worker)
        worker.shutdown()
        ctx.destroy.assert_called_once()
        assert experts.comm is None
        assert teardown.mock_calls == [
            call.loader.cleanup(),
            call.release_deepgemm(),
            call.destroy_pg(),
            call.empty_cache(),
        ]

    # The pool need not keep the worker or its exception once the task has returned.
    del worker, executor
    gc.collect()
    assert (executor_ref() is None) == (failure is None)
    assert (model_ref() is None) == (failure is None)


def test_worker_exit_preserves_the_original_error(glm: ModuleType, teardown: Mock) -> None:
    executor, _, _ = _worker(glm, 2, rank=1)
    worker = _subordinate(executor, teardown)
    original = ValueError("worker failed")
    executor.wait_shutdown = Mock(side_effect=original)
    dist.all_gather.side_effect = None
    dist.all_gather.return_value.wait.return_value = False
    with pytest.raises(ValueError, match="worker failed") as raised:
        _run_worker(worker)
    assert raised.value is original
    dist.all_gather.assert_called_once()
    assert teardown.mock_calls == []


def test_gather_only_draft_needs_no_worker_rendezvous(glm) -> None:
    executor, experts, _ = _worker(glm, 2)
    experts.comm = experts._gather
    assert runtime_hooks_of(executor.model_engine.model).release_model_resources is None
    executor.shutdown()
    executor.local_cleanup()
    dist.all_gather.assert_not_called()
    experts.destroy()
    assert experts.comm is None


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("failure", [False, True])
def test_rpc_model_cleanup_on_each_rank(
    glm: ModuleType, teardown: Mock, monkeypatch: pytest.MonkeyPatch, rank: int, failure: bool
) -> None:
    executor, experts, primary = _worker(glm, 2, rank=rank)
    owner = executor.model_engine
    # A deferred load does not have a transport until it binds the weights.
    experts.comm = None
    assert runtime_hooks_of(owner.model).release_model_resources is None
    experts.comm = primary
    executor.requires_model_cleanup = (
        runtime_hooks_of(owner.model).release_model_resources is not None
    )
    ctx = primary._get_context()
    ctx.destroy.return_value = True
    executor.worker_started = False
    executor.shutdown_event = Event()
    executor.shutdown_event.set()
    if failure:
        owner.release_executor_resources.side_effect = TimeoutError("graph release timed out")
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: rank)
    monkeypatch.setattr(rpc_worker, "mpi_comm", lambda: Mock(Get_size=lambda: 4))
    monkeypatch.setattr(
        BaseWorker, "setup_engine", lambda worker: setattr(worker, "engine", executor)
    )

    def run() -> None:
        if rank:
            rpc_worker.RpcWorker.main_task(rpc_addr="unused")
            return
        leader = rpc_worker.RpcWorker()
        assert leader.setup_engine()
        try:
            assert leader.drain_requests()
        finally:
            assert not leader.shutdown_event.is_set()
            leader.shutdown()
            assert leader.shutdown_event.is_set()

    if failure:
        with pytest.raises(TimeoutError, match="graph release timed out"):
            run()
        assert ipc_worker._failed_model_shutdowns == [(executor, owner)]
        ctx.destroy.assert_not_called()
        dist.all_gather.assert_not_called()
    else:
        run()
        assert experts.comm is None
        ctx.destroy.assert_called_once()
        assert dist.all_gather.call_count == 2


def test_rpc_leader_retains_model_if_drain_is_interrupted(
    glm: ModuleType, teardown: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, _, primary = _worker(glm, 2)
    ctx = primary._get_context()
    monkeypatch.setattr(rpc_worker, "mpi_rank", lambda: 0)

    def server(leader: rpc_worker.RpcWorker, **kwargs) -> Mock:
        leader.engine = executor
        leader._requires_model_cleanup = True
        return Mock(start=Mock(side_effect=leader.shutdown))

    monkeypatch.setattr(rpc_worker, "RPCServer", server)
    with pytest.raises(RuntimeError, match="before worker shutdown"):
        rpc_worker.RpcWorker.main_task(rpc_addr="unused", hmac_key=b"test-key")
    assert ipc_worker._failed_model_shutdowns == [(executor, executor.model_engine)]
    dist.all_gather.assert_not_called()
    ctx.destroy.assert_not_called()
