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

"""Availability checks retain the real communicator for the lazy EP context."""

from __future__ import annotations

import multiprocessing
import sys
from collections.abc import Iterator
from datetime import timedelta
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock, PropertyMock

import pytest
import torch

import tensorrt_llm._utils as trtllm_utils
from tensorrt_llm._errors import RuntimeInitError
from tensorrt_llm._torch.moe.fused_moe import nccl_ep_utils as ep_utils
from tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep import NcclEP

pytestmark = pytest.mark.cpu_only
_Layout = IntEnum("Layout", {"RANK_MAJOR": 0})
_GIN = SimpleNamespace(NONE=0, PROXY=2, GDAKI=3)


class _NativeError(Exception):
    pass


class _UniqueId:
    def __init__(self, data: bytes = bytes(128)) -> None:
        self.as_bytes = data

    @classmethod
    def from_bytes(cls, data: bytes) -> "_UniqueId":
        return cls(data)


def _mock_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    ep_utils.destroy_all_nccl_ep_contexts()
    comm = Mock(device_api_support=True, n_lsa_teams=1, gin_type=_GIN.NONE)
    bindings = SimpleNamespace(
        NCCLError=_NativeError,
        comm_query_properties=Mock(
            side_effect=AssertionError("use public communicator properties")
        ),
    )
    core = SimpleNamespace(
        UniqueId=_UniqueId,
        get_unique_id=Mock(return_value=_UniqueId(b"x" * 128)),
        Communicator=SimpleNamespace(init=Mock(return_value=comm)),
    )
    ep = SimpleNamespace(
        Layout=_Layout,
        GroupConfig=SimpleNamespace,
        Group=SimpleNamespace(create=Mock(return_value=Mock())),
        DispatchConfig=SimpleNamespace,
        DispatchOutputs=SimpleNamespace,
        DispatchQuantizationRecipe=SimpleNamespace(NONE=0),
        Algorithm=SimpleNamespace(LOW_LATENCY=0),
        LayoutInfo=SimpleNamespace,
        Tensor=lambda tensor: tensor,
        get_lib_version=Mock(return_value="0.2.0"),
    )
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(core=core, ep=ep))
    monkeypatch.setitem(sys.modules, "nccl.core", core)
    monkeypatch.setitem(sys.modules, "nccl.bindings", SimpleNamespace(nccl=bindings))
    monkeypatch.setitem(sys.modules, "nccl.bindings.nccl", bindings)
    monkeypatch.setitem(
        sys.modules, "nccl.core.typing", SimpleNamespace(NcclGinType=_GIN, NcclInvalid=_NativeError)
    )
    mpi_module = SimpleNamespace(Exception=_NativeError)
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi_module))
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", mpi_module)
    monkeypatch.setitem(sys.modules, "nccl.ep", ep)
    mpi = Mock()
    mpi.Get_rank.return_value, mpi.Get_size.return_value = 0, 2
    mpi.bcast.side_effect = lambda value, root: value
    mpi.allreduce.side_effect = mpi.allgather.side_effect = AssertionError(
        "unexpected capability vote"
    )
    session = Mock()
    session.Create_group.return_value = mpi
    monkeypatch.setattr(trtllm_utils, "mpi_disabled", lambda: False)
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: session)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ep_utils, "_nccl_ep_installed", None)
    monkeypatch.setattr(ep_utils, "register_moe_comm_timeout_proxy", Mock())
    monkeypatch.setattr(ep_utils, "unregister_moe_comm_timeout_proxy", Mock())
    mapping = SimpleNamespace(
        moe_ep_group=[4, 7],
        moe_ep_group_pg=object(),
        moe_ep_size=2,
        moe_ep_rank=0,
        has_cp_helix=lambda: False,
        has_cp_ulysses=lambda: False,
    )
    yield SimpleNamespace(
        comm=comm, core=core, bindings=bindings, ep=ep, mpi=mpi, session=session, mapping=mapping
    )
    ep_utils.destroy_all_nccl_ep_contexts()


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    yield from _mock_runtime(monkeypatch)


def test_module_only_check_does_not_initialize_cuda_or_nccl(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", Mock(side_effect=AssertionError("CUDA init")))
    assert ep_utils.is_nccl_ep_installed() and ep_utils.is_nccl_ep_installed()
    runtime.ep.get_lib_version.assert_called_once()
    runtime.core.Communicator.init.assert_not_called()


@pytest.mark.parametrize(
    ("device_api", "teams", "gin", "supported"),
    [
        (True, 1, _GIN.NONE, True),
        (False, 1, _GIN.NONE, False),
        (True, 2, _GIN.NONE, False),
        (True, 2, _GIN.PROXY, True),
        (True, 2, _GIN.GDAKI, True),
        (True, 2, 5, True),
    ],
)
def test_capabilities_and_cached_decision(
    runtime: SimpleNamespace, device_api: bool, teams: int, gin: int, supported: bool
) -> None:
    runtime.comm.device_api_support, runtime.comm.n_lsa_teams, runtime.comm.gin_type = (
        device_api,
        teams,
        gin,
    )
    assert ep_utils.is_nccl_ep_installed(runtime.mapping) is supported
    assert ep_utils.is_nccl_ep_installed(runtime.mapping) is supported
    runtime.core.Communicator.init.assert_called_once()
    runtime.mpi.bcast.assert_called_once_with(runtime.core.get_unique_id.return_value, root=0)
    runtime.ep.Group.create.assert_not_called()
    runtime.session.Split.assert_not_called()
    runtime.session.Get_group.return_value.Incl.assert_called_once_with([4, 7])
    if not supported:
        runtime.comm.destroy.assert_called_once()
        runtime.mpi.Free.assert_called_once()
    runtime.mpi.allreduce.assert_not_called()
    runtime.mpi.allgather.assert_not_called()


def test_lazy_context_consumes_checked_comm_and_preserves_refcount(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = torch.empty
    allocate = Mock(
        side_effect=lambda *args, **kwargs: empty(*args, **(kwargs | {"device": "cpu"}))
    )
    monkeypatch.setattr(torch, "empty", allocate)
    first = NcclEP(runtime.mapping, 4, 512, max_num_tokens=8, top_k=2)
    second = NcclEP(runtime.mapping, 4, 512, max_num_tokens=8, top_k=2)
    allocate.assert_not_called()
    assert first._ctx is second._ctx is None
    assert first._get_context() is second._get_context()
    runtime.ep.Group.create.assert_called_once()
    assert runtime.ep.Group.create.call_args.args[0] is runtime.comm
    runtime.core.Communicator.init.assert_called_once()
    first.destroy()
    runtime.comm.destroy.assert_not_called()
    second.destroy()
    runtime.comm.finalize.assert_called_once()
    runtime.comm.destroy.assert_called_once()


@pytest.mark.parametrize("finalize_fails", [False, True])
def test_unused_comm_cleanup(runtime: SimpleNamespace, finalize_fails: bool) -> None:
    strategy = NcclEP(runtime.mapping, 4, 512, max_num_tokens=8, top_k=2)
    if finalize_fails:
        runtime.comm.finalize.side_effect = _NativeError("finalize failed")
    strategy.destroy()
    runtime.comm.finalize.assert_called_once()
    runtime.comm.destroy.assert_called_once()
    runtime.mpi.Free.assert_called_once()


@pytest.mark.parametrize(
    "failure", ["group", "allocation", "allocation_and_abort", "allocation_and_unregister"]
)
def test_context_initialization_failure_aborts_without_collective_cleanup(
    runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    failure: Literal["group", "allocation", "allocation_and_abort", "allocation_and_unregister"],
) -> None:
    strategy = NcclEP(runtime.mapping, 4, 512, max_num_tokens=8, top_k=2)
    error = (
        _NativeError("group creation failed")
        if failure == "group"
        else torch.OutOfMemoryError("receive-buffer allocation failed")
    )
    group = runtime.ep.Group.create.return_value
    for release in (group.destroy, runtime.comm.finalize, runtime.comm.destroy, runtime.mpi.Free):
        release.side_effect = AssertionError("collective cleanup on initialization failure")
    if failure == "group":
        runtime.ep.Group.create.side_effect = error
    else:
        empty = torch.empty
        monkeypatch.setattr(torch, "empty", Mock(side_effect=[empty(2), error]))
        if failure == "allocation_and_abort":
            runtime.comm.abort.side_effect = _NativeError("abort failed")
        elif failure == "allocation_and_unregister":
            ep_utils.unregister_moe_comm_timeout_proxy.side_effect = _NativeError(
                "unregister failed"
            )
    contexts = []
    abort = ep_utils.NcclEpContext._abort_initialization

    def record_abort(context: ep_utils.NcclEpContext) -> None:
        contexts.append(context)
        abort(context)

    monkeypatch.setattr(ep_utils.NcclEpContext, "_abort_initialization", record_abort)
    with pytest.raises(type(error)) as raised:
        strategy._get_context()
    assert raised.value is error
    assert strategy._ctx is None
    (context,) = contexts
    assert (
        context.comm is context._ep_mpi_comm is context.ep_group is context._timeout_proxy is None
    )
    assert context.output_tokens_buf is context.recv_topk_idx_buf is None
    assert not ep_utils._ep_group_cache
    strategy.destroy()
    context.destroy()
    ep_utils.destroy_all_nccl_ep_contexts()
    runtime.comm.abort.assert_called_once()
    for release in (group.destroy, runtime.comm.finalize, runtime.comm.destroy, runtime.mpi.Free):
        release.assert_not_called()
    if failure != "group":
        ep_utils.unregister_moe_comm_timeout_proxy.assert_called_once()


@pytest.mark.parametrize("failure", ["alignment", "version"])
def test_bf16_transport_fallback_reuses_checked_communicator(
    runtime: SimpleNamespace, failure: Literal["alignment", "version"]
) -> None:
    quant = SimpleNamespace(
        layer_quant_mode=SimpleNamespace(has_fp8_qdq=lambda: False, has_nvfp4=lambda: True)
    )
    if failure == "version":
        runtime.ep.get_lib_version.return_value = "0.1.0"
    first = NcclEP(runtime.mapping, 4, 128 if failure == "alignment" else 512, quant_config=quant)
    second = NcclEP(runtime.mapping, 4, 512)
    assert not first.supports_post_quant_dispatch()
    assert not first.use_low_precision_combine
    runtime.core.Communicator.init.assert_called_once()
    runtime.session.Create_group.assert_called_once()
    first.destroy()
    second.destroy()
    runtime.comm.destroy.assert_called_once()


def test_pending_cleanup_uses_owning_device(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_comm = Mock(device_api_support=True, n_lsa_teams=1, gin_type=_GIN.NONE)
    other_comm.ptr = other_comm
    other_mpi = Mock()
    other_mpi.Get_rank.return_value, other_mpi.Get_size.return_value = 0, 2
    other_mpi.bcast.side_effect = lambda value, root: value
    runtime.core.Communicator.init.side_effect = [runtime.comm, other_comm]
    runtime.session.Create_group.side_effect = [runtime.mpi, other_mpi]
    first = NcclEP(runtime.mapping, 4, 512)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    second = NcclEP(runtime.mapping, 4, 512)
    first.destroy()
    runtime.comm.destroy.assert_called_once()
    runtime.mpi.Free.assert_called_once()
    other_comm.destroy.assert_not_called()
    other_mpi.Free.assert_not_called()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    second.destroy()
    first.destroy()
    ep_utils.destroy_all_nccl_ep_contexts()
    for comm, mpi in ((runtime.comm, runtime.mpi), (other_comm, other_mpi)):
        comm.finalize.assert_called_once()
        comm.destroy.assert_called_once()
        mpi.Free.assert_called_once()


def test_unsupported_gate_and_cache_reset(runtime: SimpleNamespace) -> None:
    runtime.comm.device_api_support = False
    with pytest.raises(RuntimeError, match="Device API unavailable"):
        NcclEP(runtime.mapping, 4, 512)
    runtime.comm.device_api_support = True
    assert not ep_utils.is_nccl_ep_installed(runtime.mapping)
    ep_utils.destroy_all_nccl_ep_contexts()
    assert ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert runtime.core.Communicator.init.call_count == 2


@pytest.mark.parametrize("failure", ["init", "query"])
def test_errors_are_not_cached_as_unsupported(
    runtime: SimpleNamespace, failure: Literal["init", "query"]
) -> None:
    if failure == "init":
        runtime.core.Communicator.init.side_effect = _NativeError("init failed")
    else:
        type(runtime.comm).device_api_support = PropertyMock(
            side_effect=_NativeError("query failed")
        )
    with pytest.raises(RuntimeInitError, match="initialization/capability query failed"):
        ep_utils.is_nccl_ep_installed(runtime.mapping)
    runtime.comm.finalize.assert_not_called()
    runtime.comm.destroy.assert_not_called()
    runtime.mpi.Free.assert_not_called()
    assert runtime.comm.abort.call_count == (0 if failure == "init" else 1)
    runtime.core.Communicator.init.side_effect = None
    if failure == "query":
        del type(runtime.comm).device_api_support
    runtime.comm.device_api_support = True
    assert ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert runtime.core.Communicator.init.call_count == 2


@pytest.mark.parametrize("error_type", [_NativeError, TypeError, AttributeError])
def test_mpi_unique_id_failure_uses_the_existing_bootstrap_broadcast(
    runtime: SimpleNamespace, error_type: type[Exception]
) -> None:
    runtime.core.get_unique_id.side_effect = error_type("unique ID failed")
    with pytest.raises(RuntimeInitError, match="unique ID"):
        ep_utils.is_nccl_ep_installed(runtime.mapping)
    runtime.mpi.bcast.assert_called_once_with(None, root=0)
    runtime.core.Communicator.init.assert_not_called()
    runtime.comm.abort.assert_not_called()
    runtime.mpi.Free.assert_not_called()


def test_torch_bootstrap_uses_ep_group_without_capability_collectives(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(trtllm_utils, "mpi_disabled", lambda: True)
    monkeypatch.setattr(
        trtllm_utils, "mpi_comm", Mock(side_effect=AssertionError("MPI used on Ray branch"))
    )
    monkeypatch.setattr(dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(dist, "get_backend", lambda _: "gloo")
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: [4, 7])
    broadcast, reduce = Mock(), Mock()
    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    assert ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert ep_utils._take_ep_nccl_comm(runtime.mapping) == (runtime.comm, None)
    ep_utils._release_ep_nccl_comm(runtime.comm, None)
    assert runtime.core.Communicator.init.call_args.kwargs["unique_id"].as_bytes == b"x" * 128
    broadcast.assert_called_once()
    assert broadcast.call_args.kwargs == {"src": 4, "group": runtime.mapping.moe_ep_group_pg}
    reduce.assert_not_called()
    runtime.session.Create_group.assert_not_called()


@pytest.mark.parametrize(
    ("property_name", "teams", "gin"),
    [
        ("gin_type", 2, 6),
        ("gin_type", 2, ValueError("6 is not a valid NcclGinType")),
        ("device_api_support", 1, ValueError("6 is not a valid NcclGinType")),
        ("device_api_support", 2, ValueError("6 is not a valid NcclGinType")),
        ("n_lsa_teams", 1, ValueError("6 is not a valid NcclGinType")),
        ("n_lsa_teams", 2, ValueError("6 is not a valid NcclGinType")),
    ],
)
def test_gin_property_accepts_transport_unknown_to_old_enum(
    runtime: SimpleNamespace, property_name: str, teams: int, gin: int | ValueError
) -> None:
    runtime.comm.n_lsa_teams = teams
    prop = (
        PropertyMock(side_effect=gin)
        if isinstance(gin, ValueError)
        else PropertyMock(return_value=gin)
    )
    setattr(type(runtime.comm), property_name, prop)
    assert ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert ep_utils.is_nccl_ep_installed(runtime.mapping)
    prop.assert_called_once()
    runtime.core.Communicator.init.assert_called_once()
    runtime.mpi.bcast.assert_called_once()
    runtime.comm.abort.assert_not_called()
    runtime.comm.destroy.assert_not_called()
    runtime.bindings.comm_query_properties.assert_not_called()


@pytest.mark.parametrize(
    "error", [_NativeError("GIN query failed"), RuntimeError("GIN query failed")]
)
def test_gin_query_failure_is_fatal(runtime: SimpleNamespace, error: Exception) -> None:
    runtime.comm.n_lsa_teams = 2
    type(runtime.comm).gin_type = PropertyMock(side_effect=error)
    with pytest.raises(RuntimeInitError) as raised:
        ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert raised.value.__cause__ is error
    runtime.comm.abort.assert_called_once()


def _check_ep_bootstrap(rank: int, rendezvous: str, scenario: str) -> None:
    """Run the actual factory and EP control collectives with fake native endpoints."""
    import torch.distributed as dist

    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory

    patch = pytest.MonkeyPatch()
    fixture = _mock_runtime(patch)
    state = next(fixture)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=5),
    )
    try:
        patch.setattr(trtllm_utils, "mpi_disabled", lambda: True)
        patch.setattr(
            trtllm_utils, "mpi_comm", Mock(side_effect=AssertionError("MPI used on Ray branch"))
        )
        state.mapping.moe_ep_group, state.mapping.moe_ep_group_pg = [0, 1], dist.group.WORLD
        state.mapping.moe_ep_rank = rank
        state.mapping.moe_tp_size, state.mapping.dp_size = 1, 2
        state.mapping.enable_attention_dp = True
        factory = communication_factory.CommunicationFactory
        patch.setattr(factory, "_get_nccl_ep_unavailable_reason", lambda *args: None)
        patch.setattr(
            communication_factory, "get_nccl_ep_colocated_nvlink_unavailable_reason", lambda _: None
        )
        for backend in ("NVLinkOneSided", "NVLinkTwoSided", "DeepEP", "DeepEPLowLatency"):
            patch.setattr(
                communication_factory, backend, Mock(side_effect=RuntimeError("unavailable"))
            )
        config = SimpleNamespace(
            mapping=state.mapping,
            pretrained_config=SimpleNamespace(hidden_size=512),
            torch_dtype=torch.bfloat16,
            quant_config=None,
            max_num_tokens=8,
            moe_max_num_tokens=None,
            use_cuda_graph=False,
            use_low_precision_moe_combine=False,
            moe_load_balancer=None,
        )
        if scenario in ("root_id_failure", "root_type_error") and rank == 0:
            error_type = TypeError if scenario == "root_type_error" else _NativeError
            state.core.get_unique_id.side_effect = error_type("unique ID failed")
        elif scenario == "unsupported":
            state.comm.device_api_support = False
        elif scenario == "no_gin":
            state.comm.n_lsa_teams = 2
        elif scenario == "query_failure":
            type(state.comm).device_api_support = PropertyMock(
                side_effect=_NativeError("query failed")
            )
        elif scenario == "init_failure":
            state.core.Communicator.init.side_effect = _NativeError("init failed")
        elif scenario == "unknown_gin":
            state.comm.n_lsa_teams = 2
            type(state.comm).gin_type = PropertyMock(side_effect=ValueError("unknown GIN type 5"))
        broadcast, reduce = Mock(wraps=dist.broadcast), Mock(wraps=dist.all_reduce)
        patch.setattr(dist, "broadcast", broadcast)
        patch.setattr(dist, "all_reduce", reduce)
        with MetaInitMode():
            if scenario in ("root_id_failure", "root_type_error", "query_failure", "init_failure"):
                with pytest.raises(RuntimeInitError):
                    factory.create_strategy(config, 4, 4, 2, 2)
            else:
                strategy = factory.create_strategy(config, 4, 4, 2, 2)
                expected = (
                    communication_factory.AllGatherReduceScatter
                    if scenario in ("unsupported", "no_gin")
                    else NcclEP
                )
                assert isinstance(strategy, expected)
                assert ep_utils.is_nccl_ep_installed(state.mapping) is (scenario == "unknown_gin")
                strategy.destroy()
        broadcast.assert_called_once()
        assert broadcast.call_args.kwargs == {"src": 0, "group": dist.group.WORLD}
        reduce.assert_not_called()
        if scenario in ("root_id_failure", "root_type_error"):
            state.core.Communicator.init.assert_not_called()
        elif scenario in ("init_failure", "query_failure"):
            state.comm.finalize.assert_not_called()
            state.comm.destroy.assert_not_called()
            assert state.comm.abort.call_count == (1 if scenario == "query_failure" else 0)
        else:
            state.comm.finalize.assert_called_once()
            state.comm.destroy.assert_called_once()
            state.comm.abort.assert_not_called()
        if scenario not in ("root_id_failure", "root_type_error"):
            assert state.core.Communicator.init.call_args.kwargs["unique_id"].as_bytes == b"x" * 128
        state.session.Create_group.assert_not_called()
    finally:
        dist.destroy_process_group()
        next(fixture, None)
        patch.undo()


@pytest.mark.parametrize(
    "scenario",
    [
        "root_id_failure",
        "root_type_error",
        "unsupported",
        "no_gin",
        "query_failure",
        "init_failure",
        "unknown_gin",
    ],
)
def test_two_rank_ep_bootstrap(tmp_path: Path, scenario: str) -> None:
    """Uniform EP configurations bootstrap under MetaInitMode without a capability vote."""
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(
            target=_check_ep_bootstrap, args=(rank, (tmp_path / "store").as_uri(), scenario)
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


@pytest.mark.parametrize("failure", [TypeError("bad argument"), AttributeError("missing field")])
def test_programming_errors_abort_without_translation(
    runtime: SimpleNamespace, failure: Exception
) -> None:
    class BrokenProperties(SimpleNamespace):
        @property
        def device_api_support(self) -> bool:
            raise failure

    runtime.core.Communicator.init.return_value = BrokenProperties(abort=runtime.comm.abort)
    with pytest.raises(type(failure)) as raised:
        ep_utils.is_nccl_ep_installed(runtime.mapping)
    assert raised.value is failure
    runtime.comm.abort.assert_called_once()
    runtime.comm.finalize.assert_not_called()


@pytest.mark.parametrize("device_api,teams", [(False, 1), (True, 2)])
def test_strategy_reports_cached_rejection(
    runtime: SimpleNamespace, device_api: bool, teams: int
) -> None:
    runtime.comm.device_api_support, runtime.comm.n_lsa_teams = device_api, teams
    with pytest.raises(
        RuntimeError, match="Device API unavailable" if not device_api else "requires GIN"
    ):
        NcclEP(runtime.mapping, 4, 512)
    runtime.core.Communicator.init.assert_called_once()


def test_ep_memberships_have_distinct_contexts(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *args, **kwargs: empty(*args, **(kwargs | {"device": "cpu"}))
    )
    other_comm = Mock(device_api_support=True, n_lsa_teams=1, gin_type=_GIN.NONE)
    runtime.core.Communicator.init.side_effect = [runtime.comm, other_comm]
    other_mapping = SimpleNamespace(**(vars(runtime.mapping) | {"moe_ep_group": [4, 9]}))
    first = NcclEP(runtime.mapping, 4, 512, max_num_tokens=8, top_k=2)
    second = NcclEP(other_mapping, 4, 512, max_num_tokens=8, top_k=2)
    assert first._get_context() is not second._get_context()
    assert runtime.core.Communicator.init.call_count == 2
    first.destroy()
    runtime.comm.destroy.assert_called_once()
    other_comm.destroy.assert_not_called()
    second.destroy()
    other_comm.destroy.assert_called_once()


class _FakeNvmlUninitialized(Exception):
    pass


def _install_fake_pynvml(
    monkeypatch: pytest.MonkeyPatch,
    p2p_matrix: dict[tuple[str, str], int],
    *,
    require_init: bool = False,
) -> SimpleNamespace:
    state = SimpleNamespace(initialized=not require_init, init_calls=0, queries=[])

    def nvml_init() -> None:
        state.initialized = True
        state.init_calls += 1

    def nvml_device_get_count() -> int:
        if not state.initialized:
            raise _FakeNvmlUninitialized("not initialized")
        return 8

    def nvml_get_handle_by_uuid(uuid: str) -> str:
        return uuid

    def nvml_get_p2p_status(src: str, dst: str, cap: int) -> int:
        assert cap == 2
        state.queries.append((src, dst))
        return p2p_matrix.get((src, dst), 5)

    fake_pynvml = SimpleNamespace(
        NVMLError_Uninitialized=_FakeNvmlUninitialized,
        NVML_P2P_CAPS_INDEX_NVLINK=2,
        NVML_P2P_STATUS_OK=0,
        NVML_P2P_STATUS_NOT_SUPPORTED=5,
        nvmlInit=nvml_init,
        nvmlDeviceGetCount=nvml_device_get_count,
        nvmlDeviceGetHandleByUUID=nvml_get_handle_by_uuid,
        nvmlDeviceGetP2PStatus=nvml_get_p2p_status,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    return state


def test_colocated_nvlink_check_skips_when_module_uninstalled_or_ep1(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No CUDA or MPI calls occur when nccl.ep is absent or moe_ep_size <= 1."""
    monkeypatch.setattr(torch.cuda, "current_device", Mock(side_effect=AssertionError("CUDA init")))
    runtime.ep.get_lib_version.side_effect = RuntimeError("missing lib")
    assert ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping) == (
        "nccl.ep is unavailable"
    )
    runtime.session.Create_group.assert_not_called()

    monkeypatch.setattr(ep_utils, "_nccl_ep_installed", True)
    ep1_mapping = SimpleNamespace(
        **(vars(runtime.mapping) | {"moe_ep_size": 1, "moe_ep_group": [0]})
    )
    assert ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(ep1_mapping) is None
    runtime.session.Create_group.assert_not_called()


def test_colocated_nvlink_check_rejects_pcie_peers_and_caches(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Colocated PCIe peers without NVLink P2P are rejected, cached, and reset on teardown."""
    nvml = _install_fake_pynvml(monkeypatch, p2p_matrix={})
    monkeypatch.setattr(ep_utils, "_get_local_host_id", lambda: "node-a")
    monkeypatch.setattr("tensorrt_llm._torch.utils.get_device_uuid", lambda _: "GPU-0")
    peers = [("node-a", "GPU-0"), ("node-a", "GPU-1")]
    runtime.mpi.allgather.side_effect = [
        peers,
        ["colocated EP peers GPU-0 and GPU-1 lack NVLink P2P (NVML P2P status=5)", None],
    ]

    reason = ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping)
    assert reason is not None and "lack NVLink P2P" in reason
    assert nvml.queries == [("GPU-0", "GPU-1")]
    runtime.session.Create_group.assert_called_once()
    runtime.mpi.Free.assert_called_once()

    # Second call hits the cache without repeating MPI collectives or NVML queries.
    assert ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping) == reason
    runtime.session.Create_group.assert_called_once()
    assert len(nvml.queries) == 1

    # Teardown clears the cache.
    ep_utils.destroy_all_nccl_ep_contexts()
    runtime.mpi.allgather.side_effect = [peers, [reason, None]]
    assert ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping) == reason
    assert runtime.session.Create_group.call_count == 2


@pytest.mark.parametrize(
    ("ep_peers", "expected_ok", "expected_queries"),
    [
        # Bridged 4-GPU NVLink island (GPUs 0-3) on an 8-GPU node with a second island (GPUs 4-7).
        (
            [("node-a", "GPU-0"), ("node-a", "GPU-1"), ("node-a", "GPU-2"), ("node-a", "GPU-3")],
            True,
            [("GPU-0", "GPU-1"), ("GPU-0", "GPU-2"), ("GPU-0", "GPU-3")],
        ),
        # EP spanning across the two bridged islands on the same host (GPU-0 -> GPU-4 lacks NVLink).
        (
            [("node-a", "GPU-0"), ("node-a", "GPU-1"), ("node-a", "GPU-4"), ("node-a", "GPU-5")],
            False,
            [("GPU-0", "GPU-1"), ("GPU-0", "GPU-4")],
        ),
        # 1-GPU/node multi-node GIN: no colocated peers on node-a, so NVML is never queried.
        (
            [("node-a", "GPU-0"), ("node-b", "GPU-1"), ("node-c", "GPU-2"), ("node-d", "GPU-3")],
            True,
            [],
        ),
    ],
    ids=["within_bridged_island", "across_bridged_islands", "one_gpu_per_node_gin"],
)
def test_colocated_nvlink_check_topologies(
    runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    ep_peers: list[tuple[str, str]],
    expected_ok: bool,
    expected_queries: list[tuple[str, str]],
) -> None:
    """Preserves bridged NVLink islands and 1-GPU/node GIN while rejecting cross-island PCIe."""
    island0 = {"GPU-0", "GPU-1", "GPU-2", "GPU-3"}
    p2p_matrix = {(a, b): 0 for a in island0 for b in island0 if a != b}
    nvml = _install_fake_pynvml(monkeypatch, p2p_matrix=p2p_matrix, require_init=True)
    monkeypatch.setattr(ep_utils, "_get_local_host_id", lambda: "node-a")
    monkeypatch.setattr("tensorrt_llm._torch.utils.get_device_uuid", lambda _: "GPU-0")
    runtime.mapping.moe_ep_size = len(ep_peers)
    runtime.mapping.moe_ep_group = list(range(len(ep_peers)))

    captured_reasons: list[str | None] = []

    def fake_allgather(value: object) -> list[object]:
        if isinstance(value, tuple):
            return list(ep_peers)
        captured_reasons.append(value)
        return [value] + [None] * (len(ep_peers) - 1)

    runtime.mpi.allgather.side_effect = fake_allgather

    reason = ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping)
    assert (reason is None) is expected_ok
    assert nvml.queries == expected_queries
    assert nvml.init_calls == (1 if expected_queries else 0)
    runtime.mpi.Free.assert_called_once()


def test_colocated_nvlink_check_propagates_remote_node_rejection(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All EP ranks agree to reject NcclEP when any remote node lacks colocated NVLink P2P."""
    _install_fake_pynvml(monkeypatch, p2p_matrix={("GPU-0", "GPU-1"): 0})
    monkeypatch.setattr(ep_utils, "_get_local_host_id", lambda: "node-a")
    monkeypatch.setattr("tensorrt_llm._torch.utils.get_device_uuid", lambda _: "GPU-0")
    peers = [("node-a", "GPU-0"), ("node-a", "GPU-1"), ("node-b", "GPU-2"), ("node-b", "GPU-3")]
    remote_reason = "colocated EP peers GPU-2 and GPU-3 lack NVLink P2P (NVML P2P status=5)"
    runtime.mpi.allgather.side_effect = [peers, [None, None, remote_reason, remote_reason]]

    assert (
        ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping) == remote_reason
    )
    runtime.mpi.Free.assert_called_once()


def test_colocated_nvlink_check_wraps_mpi_failure_without_collective_free(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Operational collective errors raise RuntimeInitError and do not block in MPI_Comm_free."""
    monkeypatch.setattr(ep_utils, "_get_local_host_id", lambda: "node-a")
    monkeypatch.setattr("tensorrt_llm._torch.utils.get_device_uuid", lambda _: "GPU-0")
    runtime.mpi.allgather.side_effect = _NativeError("MPI transport failed")

    with pytest.raises(RuntimeInitError, match="colocated NVLink P2P check failed"):
        ep_utils.get_nccl_ep_colocated_nvlink_unavailable_reason(runtime.mapping)
    runtime.mpi.Free.assert_not_called()


def _check_ray_colocated_nvlink_gate(rank: int, rendezvous: str, topology: str) -> None:
    """Run the Ray/torch.distributed AUTO gate end-to-end under MetaInitMode."""
    import torch.distributed as dist

    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
    from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory

    patch = pytest.MonkeyPatch()
    fixture = _mock_runtime(patch)
    state = next(fixture)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=5),
    )
    try:
        patch.setattr(trtllm_utils, "mpi_disabled", lambda: True)
        patch.setattr(
            trtllm_utils, "mpi_comm", Mock(side_effect=AssertionError("MPI used on Ray branch"))
        )
        state.mapping.moe_ep_group, state.mapping.moe_ep_group_pg = [0, 1], dist.group.WORLD
        state.mapping.moe_ep_rank = rank
        state.mapping.moe_tp_size, state.mapping.dp_size = 1, 2
        state.mapping.enable_attention_dp = True

        host_id = f"node-{rank}" if topology == "one_gpu_per_node" else "node-0"
        patch.setattr(ep_utils, "_get_local_host_id", lambda: host_id)
        patch.setattr("tensorrt_llm._torch.utils.get_device_uuid", lambda _: f"GPU-{rank}")
        p2p_matrix = {("GPU-0", "GPU-1"): 0, ("GPU-1", "GPU-0"): 0} if topology == "nvlink" else {}
        nvml = _install_fake_pynvml(patch, p2p_matrix=p2p_matrix)

        factory = communication_factory.CommunicationFactory
        patch.setattr(factory, "_get_nccl_ep_unavailable_reason", lambda *args: None)
        for backend in ("NVLinkOneSided", "NVLinkTwoSided", "DeepEP", "DeepEPLowLatency"):
            patch.setattr(
                communication_factory, backend, Mock(side_effect=RuntimeError("unavailable"))
            )
        config = SimpleNamespace(
            mapping=state.mapping,
            pretrained_config=SimpleNamespace(hidden_size=512),
            torch_dtype=torch.bfloat16,
            quant_config=None,
            max_num_tokens=8,
            moe_max_num_tokens=None,
            use_cuda_graph=False,
            use_low_precision_moe_combine=False,
            moe_load_balancer=None,
        )

        with MetaInitMode():
            strategy = factory.create_strategy(config, 4, 4, 2, 2)
            expected = (
                communication_factory.AllGatherReduceScatter if topology == "pcie" else NcclEP
            )
            assert isinstance(strategy, expected)
            strategy.destroy()

        if topology == "pcie":
            state.core.Communicator.init.assert_not_called()
        else:
            state.core.Communicator.init.assert_called_once()
        if topology == "one_gpu_per_node":
            assert nvml.queries == []
    finally:
        dist.destroy_process_group()
        next(fixture, None)
        patch.undo()


@pytest.mark.parametrize("topology", ["pcie", "nvlink", "one_gpu_per_node"])
def test_two_rank_ray_colocated_nvlink_gate_under_meta_init(tmp_path: Path, topology: str) -> None:
    """Two-rank Ray EP AUTO selection enforces colocated NVLink P2P safely under MetaInitMode."""
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(
            target=_check_ray_colocated_nvlink_gate,
            args=(rank, (tmp_path / "store").as_uri(), topology),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)
