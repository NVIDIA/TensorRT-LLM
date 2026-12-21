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

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from packaging.version import Version

from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.moe.fused_moe import deep_ep_utils, moe_comm_timeout_guard, nccl_ep_utils
from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory
from tensorrt_llm._torch.moe.fused_moe.communication import deep_ep as deep_ep_module
from tensorrt_llm._torch.moe.fused_moe.communication.allgather_reducescatter import (
    AllGatherReduceScatter,
)
from tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep import NcclEP
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "hosts,ep_ranks,feasible",
    [
        (["a", "a"], [0, 1], True),
        (["a", "b"], [0, 1], False),
        (["a", "b", "c", "c"], [2, 3], True),  # second PP stage
        (["a"] * 8 + ["b"] * 8, list(range(16)), True),
        (["a", "b"] * 8, list(range(16)), False),
        (["a"] * 16, list(range(16)), False),
    ],
)
def test_deepep_uses_ray_ep_rank_placement(monkeypatch, hosts, ep_ranks, feasible):
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(deep_ep_module.DeepEP, "is_platform_supported", staticmethod(lambda: True))
    monkeypatch.setattr(deep_ep_module, "local_mpi_size", Mock(side_effect=AssertionError))
    cluster = SimpleNamespace(cluster_info=[(host, i) for i, host in enumerate(hosts)])
    monkeypatch.setattr(deep_ep_module, "torch_comm", lambda: cluster, raising=False)
    get_buffer = Mock()
    monkeypatch.setattr(deep_ep_module.buffer_pool, "get_buffer", get_buffer)
    mapping = SimpleNamespace(moe_ep_size=len(ep_ranks), moe_ep_rank=0, moe_ep_group=ep_ranks)
    args = (mapping, len(ep_ranks), 4096, torch.bfloat16, None)
    if feasible:
        deep_ep_module.DeepEP(*args)
        get_buffer.return_value.reserve.assert_called_once_with(4096, torch.bfloat16)
    else:
        with pytest.raises(RuntimeError, match="not feasible"):
            deep_ep_module.DeepEP(*args)
        get_buffer.assert_not_called()


@pytest.mark.parametrize("low_latency", [False, True])
@pytest.mark.parametrize("using_mpi", [False, True])
def test_deepep_buffer_uses_orchestrator_group(monkeypatch, low_latency, using_mpi):
    monkeypatch.setenv("TLLM_DISABLE_MPI", "0" if using_mpi else "1")
    torch_group, mpi_world = Mock(), Mock()
    mpi_group = mpi_world.Split.return_value
    torch_group.size.return_value = 4
    mpi_group.Get_size.return_value = 4
    get_mpi = Mock(return_value=mpi_world)
    monkeypatch.setattr(deep_ep_utils, "mpi_comm", get_mpi)
    monkeypatch.setattr(deep_ep_utils, "register_moe_comm_timeout_proxy", lambda _: None)
    from tensorrt_llm._torch.memory.monitor import providers

    register_component = Mock()
    monkeypatch.setattr(providers, "register_component", register_component)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    native = Mock()
    native.get_low_latency_rdma_size_hint.return_value = 2048

    # Torch object collectives allocate real staging storage while the model
    # is built under MetaInitMode. MPI bootstrap doesn't use torch staging.
    def create_buffer(group, num_nvl_bytes, num_rdma_bytes, **kwargs):
        if group is not None:
            assert torch.empty(1, device="cpu").device.type == "cpu"
        return SimpleNamespace(num_nvl_bytes=num_nvl_bytes, num_rdma_bytes=num_rdma_bytes)

    native.side_effect = create_buffer
    monkeypatch.setattr(deep_ep_utils, "Buffer", native, raising=False)
    mapping = SimpleNamespace(pp_rank=1, moe_ep_rank=2, moe_ep_group_pg=torch_group)
    if low_latency:
        wrapper = deep_ep_utils.VariableLengthLowLatencyBuffer(mapping)
        with MetaInitMode():
            wrapper.reserve(8, 4096, 16)
        native.get_low_latency_rdma_size_hint.assert_called_once_with(8, 4096, 4, 16)
        assert native.call_args.kwargs["num_qps_per_rank"] == 4
    else:
        config = Mock()
        config.get_nvl_buffer_size_hint.return_value = 1024
        config.get_rdma_buffer_size_hint.return_value = 0
        native.get_dispatch_config.return_value = native.get_combine_config.return_value = config
        wrapper = deep_ep_utils.VariableLengthBuffer(mapping)
        with MetaInitMode():
            wrapper.reserve(4096, torch.bfloat16)
        native.get_dispatch_config.assert_called_once_with(4)
        native.get_combine_config.assert_called_once_with(4)
    assert native.call_args.args[0] is (None if using_mpi else torch_group)
    assert native.call_args.kwargs["comm"] is (mpi_group if using_mpi else None)
    record = wrapper._monitor_record
    assert (record.num_nvl_bytes, record.num_rdma_bytes) == (
        (0, 2048) if low_latency else (1024, 0)
    )
    register_component.assert_called_once_with(providers.DeepEpProvider, record, 0)
    del wrapper
    if using_mpi:
        mpi_world.Split.assert_called_once_with(1, 2)
        mpi_group.Free.assert_called_once_with()
    else:
        get_mpi.assert_not_called()
    torch_group.Free.assert_not_called()


def _ep_mapping() -> Mapping:
    return Mapping(world_size=2, tp_size=2, moe_ep_size=2, enable_attention_dp=True)


def _make_model_config(
    act_dtype: torch.dtype = torch.bfloat16,
    moe_max_num_tokens: int | None = 1024,
):
    return SimpleNamespace(
        mapping=_ep_mapping(),
        pretrained_config=SimpleNamespace(hidden_size=4096),
        torch_dtype=act_dtype,
        quant_config=None,
        max_num_tokens=1024,
        moe_max_num_tokens=moe_max_num_tokens,
        use_cuda_graph=False,
        use_low_precision_moe_combine=False,
        moe_load_balancer=None,
    )


def _strategy_unavailable(*args, **kwargs):
    raise RuntimeError("strategy unavailable")


def _mock_nccl_ep_v02(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model the v0.2 runtime contract and bypass the AUTO colocated NVLink P2P gate."""
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_version", lambda _: True)
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_group_timeout", lambda: True)
    monkeypatch.setattr(
        communication_factory, "get_nccl_ep_colocated_nvlink_unavailable_reason", lambda _: None
    )


def test_create_strategy_rejects_invalid_comm_timeout_before_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selection treats constructor errors as "unavailable", so validation must come first."""
    guard = moe_comm_timeout_guard.MoECommTimeoutGuard(
        environ={moe_comm_timeout_guard.SERVING_TIMEOUT_ENV: "soon"}
    )
    monkeypatch.setattr(moe_comm_timeout_guard, "_DEFAULT_GUARD", guard)
    one_sided = Mock(side_effect=AssertionError("backend construction reached"))
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", one_sided)

    with pytest.raises(ValueError, match=moe_comm_timeout_guard.SERVING_TIMEOUT_ENV):
        communication_factory.CommunicationFactory.create_strategy(
            _make_model_config(),
            num_experts=32,
            num_slots=32,
            top_k=8,
            expert_size_per_partition=16,
            hidden_size=4096,
        )

    one_sided.assert_not_called()


def _cp_mapping(cp_type: str) -> Mapping:
    return Mapping(
        world_size=4,
        tp_size=2,
        cp_size=2,
        cp_config={"cp_type": cp_type},
        moe_ep_size=4,
        enable_attention_dp=cp_type == "Helix",
    )


@pytest.mark.parametrize("cp_type", ["Helix", "Ulysses"])
@pytest.mark.parametrize("one_sided", [True, False], ids=["one_sided", "two_sided"])
def test_nvlink_rejects_cp_before_workspace_allocation(
    monkeypatch: pytest.MonkeyPatch, cp_type: str, one_sided: bool
) -> None:
    mapping = _cp_mapping(cp_type)
    for backend in (communication_factory.NVLinkOneSided, communication_factory.NVLinkTwoSided):
        monkeypatch.setattr(backend, "is_platform_supported", Mock(return_value=True))
    native_initialize = Mock(side_effect=AssertionError("native allocation reached"))
    monkeypatch.setattr(MnnvlMemory, "initialize", native_initialize)

    with pytest.raises(ValueError, match=f"does not support {cp_type} context parallelism"):
        if one_sided:
            communication_factory.NVLinkOneSided(
                mapping, num_slots=4, top_k=1, max_num_tokens_per_rank=1
            )
        else:
            communication_factory.NVLinkTwoSided(mapping, num_experts=4, num_slots=4)

    native_initialize.assert_not_called()


@pytest.mark.parametrize(
    ("cp_type", "match"), [("Helix", "repurpose_helix_cp_to_tp"), ("Ulysses", "Ulysses")]
)
def test_auto_selection_rejects_cp_before_trying_backends(
    monkeypatch: pytest.MonkeyPatch, cp_type: str, match: str
) -> None:
    model_config = _make_model_config()
    model_config.mapping = _cp_mapping(cp_type)
    one_sided = Mock()
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", one_sided)
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)

    with pytest.raises(ValueError, match=match):
        communication_factory.CommunicationFactory.create_strategy(
            model_config,
            num_experts=4,
            num_slots=4,
            top_k=1,
            expert_size_per_partition=1,
            hidden_size=128,
        )

    one_sided.assert_not_called()


def _install_failing_nccl_module(monkeypatch: pytest.MonkeyPatch, error: BaseException):
    def fail_get_lib_version():
        raise error

    monkeypatch.setattr(nccl_ep_utils, "_nccl_ep_installed", None)
    fake_ep = SimpleNamespace(get_lib_version=fail_get_lib_version)
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)


def test_nccl_ep_installed_handles_runtime_probe_failure(monkeypatch: pytest.MonkeyPatch):
    _install_failing_nccl_module(monkeypatch, RuntimeError("missing libnccl_ep"))

    assert nccl_ep_utils.is_nccl_ep_installed() is False
    assert nccl_ep_utils._nccl_ep_installed is False


@pytest.mark.parametrize(
    ("installed_version", "supported"),
    [("0.1", False), ("0.2", True), ("0.2.1", True)],
)
def test_nccl_ep_version_gate(
    monkeypatch: pytest.MonkeyPatch,
    installed_version: str,
    supported: bool,
):
    """NCCL-EP v0.2 features must never silently enable on an older wheel."""
    fake_ep = SimpleNamespace(get_lib_version=lambda: Version(installed_version))
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)

    assert nccl_ep_utils.nccl_ep_supports_version("0.2") is supported


def test_nccl_ep_invalid_version_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    """A malformed version must allow CommunicationFactory to fall back."""
    fake_ep = SimpleNamespace(get_lib_version=lambda: "not-a-version")
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)

    assert nccl_ep_utils.get_nccl_ep_version() is None
    assert not nccl_ep_utils.nccl_ep_supports_version("0.2")

    quant_config = SimpleNamespace(layer_quant_mode=SimpleNamespace(has_any_quant=lambda **_: True))
    assert (
        communication_factory.CommunicationFactory._get_nccl_ep_unavailable_reason(
            torch.bfloat16, quant_config, 32, 4096, 1024, 1024, 8
        )
        == "NcclEP v0.1 does not support quantized MoE communication."
    )


@pytest.mark.parametrize(("has_setter", "supported"), [(False, False), (True, True)])
def test_nccl_ep_group_timeout_probe(
    monkeypatch: pytest.MonkeyPatch,
    has_setter: bool,
    supported: bool,
):
    methods = {"set_timeout_ns": lambda self, timeout_ns: None} if has_setter else {}
    fake_ep = SimpleNamespace(Group=type("Group", (), methods))
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)

    assert nccl_ep_utils.nccl_ep_supports_group_timeout() is supported


def test_nccl_ep_without_runtime_group_timeout_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    """A wheel without the carried nccl-extensions patch cannot follow warmup timeouts."""
    _mock_nccl_ep_v02(monkeypatch)
    monkeypatch.setattr(communication_factory, "is_nccl_ep_installed", lambda: True)
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_group_timeout", lambda: False)

    reason = communication_factory.CommunicationFactory._get_nccl_ep_unavailable_reason(
        torch.bfloat16, None, 32, 4096, 1024, 1024, 8
    )

    assert reason is not None and "set_timeout_ns" in reason


@pytest.mark.parametrize(
    ("num_slots", "smem_optin", "match"),
    [
        (32, 232448, None),
        (32, 101376, "requires 202240 bytes of dynamic shared memory"),
        (2632, 232448, None),
        (4096, 232448, "at most 14 expert warp groups"),
    ],
    ids=["fits", "smem-too-small", "max-warp-groups", "too-many-warp-groups"],
)
def test_nccl_ep_v01_low_latency_combine_device_limits(
    monkeypatch: pytest.MonkeyPatch, num_slots: int, smem_optin: int, match: str | None
):
    """NCCL-EP v0.1 LL combine is limited by the device's dynamic SMEM and 14 expert warp groups."""
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_version", lambda _: False)
    monkeypatch.setattr(communication_factory, "is_nccl_ep_installed", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_block_optin=smem_optin,
            shared_memory_per_block=49152,
        ),
    )

    reason = communication_factory.CommunicationFactory._get_nccl_ep_unavailable_reason(
        torch.bfloat16, None, num_slots, 4096, 1024, 1024, 8
    )

    if match is None:
        assert reason is None
    else:
        assert reason is not None and match in reason


class _FakeNcclEP:
    def __init__(
        self,
        mapping,
        num_slots,
        hidden_size,
        max_num_tokens,
        moe_max_num_tokens,
        top_k=8,
        quant_config=None,
        use_low_precision_combine=False,
    ):
        self.mapping = mapping
        self.num_slots = num_slots
        self.hidden_size = hidden_size
        self.max_num_tokens = max_num_tokens
        self.moe_max_num_tokens = moe_max_num_tokens
        self.top_k = top_k
        self.use_low_precision_combine = use_low_precision_combine


@pytest.mark.parametrize(
    ("act_dtype", "moe_max_num_tokens", "match"),
    [
        (torch.float16, 1024, "act_dtype=torch.bfloat16"),
    ],
)
def test_forced_nccl_ep_validates_preconditions(
    act_dtype: torch.dtype,
    moe_max_num_tokens: int | None,
    match: str,
):
    model_config = _make_model_config(act_dtype, moe_max_num_tokens)

    with pytest.raises(ValueError, match=match):
        communication_factory.CommunicationFactory._create_forced_method(
            "NCCL_EP",
            model_config,
            num_experts=32,
            num_slots=32,
            top_k=8,
            expert_size_per_partition=16,
            payload_in_workspace=False,
            alltoall_result_do_sum=True,
            hidden_size=4096,
        )


def test_forced_nccl_ep_does_not_apply_host_smem_gate(
    monkeypatch: pytest.MonkeyPatch,
):
    """NCCL-EP v0.2 owns LL kernel and shared-memory selection."""
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config(torch.bfloat16, 1024)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: pytest.fail("NCCL-EP factory must not probe host SMEM limits"),
    )
    monkeypatch.setattr(communication_factory, "NcclEP", _FakeNcclEP)

    strategy = communication_factory.CommunicationFactory._create_forced_method(
        "NCCL_EP",
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        payload_in_workspace=False,
        alltoall_result_do_sum=True,
        hidden_size=4096,
    )

    assert isinstance(strategy, _FakeNcclEP)


def test_forced_nccl_ep_allows_missing_moe_max_num_tokens(
    monkeypatch: pytest.MonkeyPatch,
):
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config(torch.bfloat16, None)
    monkeypatch.setattr(communication_factory, "NcclEP", _FakeNcclEP)

    strategy = communication_factory.CommunicationFactory._create_forced_method(
        "NCCL_EP",
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        payload_in_workspace=False,
        alltoall_result_do_sum=True,
        hidden_size=4096,
    )

    assert isinstance(strategy, _FakeNcclEP)
    assert strategy.max_num_tokens == model_config.max_num_tokens
    assert strategy.moe_max_num_tokens is None


def test_nccl_ep_downgrades_unsupported_low_precision_combine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strategy selection may request combine quantization for BF16 workloads."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda mapping=None: True)
    monkeypatch.setattr(nccl_ep_utils, "_ep_comm_key", lambda _: ())

    strategy = NcclEP(
        mapping=_ep_mapping(),
        num_slots=32,
        hidden_size=4096,
        use_low_precision_combine=True,
    )

    assert not strategy.use_low_precision_combine


@pytest.mark.parametrize("window_available", [False, True])
def test_nccl_ep_dispatch_window(monkeypatch: pytest.MonkeyPatch, window_available: bool) -> None:
    """Dispatch uses a registered window or the persistent output on allocation refusal."""

    class FakeTensor:
        def __init__(self, tensor: torch.Tensor, **kwargs: object) -> None:
            self.tensor = tensor
            self.__dict__.update(kwargs)

    class FakeHandle:
        def dispatch(self, _: object, outputs: SimpleNamespace, **__: object) -> None:
            """Check dispatch's selected destination and emulate its output write."""
            if window_available:
                assert outputs.tokens.window.handle == 123
                assert outputs.tokens.window_offset == 0
                outputs.tokens.tensor.fill_(7)
            else:
                assert outputs is context.dispatch_outputs
                context.output_tokens_buf.fill_(7)

    fake_ep = SimpleNamespace(
        DispatchInputs=lambda **kwargs: SimpleNamespace(**kwargs),
        DispatchOutputs=lambda **kwargs: SimpleNamespace(**kwargs),
        Tensor=FakeTensor,
    )
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)

    persistent_tokens = torch.zeros(1, 1, 4, dtype=torch.bfloat16)
    context = SimpleNamespace(
        get_stream=lambda: None,
        output_tokens_buf=persistent_tokens,
        recv_topk_idx_buf=torch.full((1, 1, 1), -1, dtype=torch.int32),
        recv_topk_weights_buf=torch.zeros(1, 1, 1),
        recv_topk_weights_nd=object(),
        recv_topk_idx_nd=object(),
        scales_nd=None,
        topk_idx_dtype=torch.int32,
        kernel_resets_recv_topk_idx=True,
        kernel_writes_global_ids=True,
        zerocopy_enabled=True,
        dispatch_outputs=SimpleNamespace(tokens=object()),
        layout=object(),
        dispatch_layout_info=object(),
        dispatch_config=object(),
    )
    comm = NcclEP.__new__(NcclEP)
    comm.mapping = SimpleNamespace(moe_ep_group=[0])
    comm.ep_size = comm.ep_rank = 1
    comm.num_local_experts = comm.max_top_k = 1
    comm.max_tokens_per_rank = comm.max_recv_tokens = 1
    comm.hidden_size = 4
    comm.uses_internal_fp8_dispatch = False
    comm._ctx = None
    comm.set_quant_config(None)
    comm._dispatch_state = {}
    monkeypatch.setattr(comm, "_get_context", lambda: context)
    monkeypatch.setattr(comm, "_setup_handle", lambda *_: FakeHandle())
    window_tokens = torch.zeros_like(persistent_tokens)
    window_kind = int(BufferKind.NCCL_WINDOW if window_available else BufferKind.DEFAULT)
    allocate = Mock(return_value=(window_tokens, window_kind, 123 if window_available else 0))
    monkeypatch.setattr(
        torch.ops.trtllm,
        "allocate_output_with_nccl_window",
        allocate,
    )

    recv_hs, *_ = comm.dispatch(
        torch.zeros(1, 4, dtype=torch.bfloat16),
        None,
        torch.zeros(1, 1, dtype=torch.int32),
        torch.ones(1, 1),
        [1],
    )

    assert torch.equal(recv_hs, torch.full_like(recv_hs, 7))
    allocate.assert_called_once()
    expected = window_tokens if window_available else persistent_tokens
    assert recv_hs.data_ptr() == expected.data_ptr()
    assert context.output_tokens_buf is persistent_tokens


def test_forced_nccl_ep_forwards_low_precision_combine(
    monkeypatch: pytest.MonkeyPatch,
):
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config(torch.bfloat16, 1024)
    model_config.use_low_precision_moe_combine = True
    monkeypatch.setattr(communication_factory, "NcclEP", _FakeNcclEP)

    strategy = communication_factory.CommunicationFactory._create_forced_method(
        "NCCL_EP",
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        payload_in_workspace=False,
        alltoall_result_do_sum=True,
        hidden_size=4096,
    )

    assert isinstance(strategy, _FakeNcclEP)
    assert strategy.use_low_precision_combine


def test_auto_selection_uses_nccl_ep_with_missing_moe_max_num_tokens(
    monkeypatch: pytest.MonkeyPatch,
):
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config(torch.bfloat16, None)

    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "0")
    monkeypatch.setattr(communication_factory, "NcclEP", _FakeNcclEP)

    strategy = communication_factory.CommunicationFactory.create_strategy(
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
    )

    assert isinstance(strategy, _FakeNcclEP)
    assert strategy.max_num_tokens == model_config.max_num_tokens
    assert strategy.moe_max_num_tokens is None


@pytest.mark.parametrize(
    ("act_dtype", "moe_max_num_tokens"),
    [
        (torch.float16, 1024),
    ],
)
def test_auto_selection_skips_nccl_ep_when_preconditions_fail(
    monkeypatch: pytest.MonkeyPatch,
    act_dtype: torch.dtype,
    moe_max_num_tokens: int | None,
):
    model_config = _make_model_config(act_dtype, moe_max_num_tokens)

    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "0")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("NcclEP should not be constructed")

    monkeypatch.setattr(communication_factory, "NcclEP", fail_if_called)

    strategy = communication_factory.CommunicationFactory.create_strategy(
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
    )

    assert isinstance(strategy, AllGatherReduceScatter)


_NCCL_EP_QUANT_ALGOS = [
    None,
    QuantAlgo.W4A16_MXFP4,
    QuantAlgo.W4A8_MXFP4_FP8,
    QuantAlgo.W4A8_MXFP4_MXFP8,
    QuantAlgo.FP8,
    QuantAlgo.FP8_BLOCK_SCALES,
    QuantAlgo.NVFP4,
]


@pytest.mark.parametrize("quant_algo", _NCCL_EP_QUANT_ALGOS)
@pytest.mark.parametrize("low_precision_combine", [False, True])
def test_nccl_ep_quantized_transport_selection(
    monkeypatch: pytest.MonkeyPatch,
    quant_algo: QuantAlgo | None,
    low_precision_combine: bool,
) -> None:
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda mapping=None: True)
    monkeypatch.setattr(nccl_ep_utils, "_ep_comm_key", lambda _: ())
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: True)
    strategy = NcclEP(
        mapping=_ep_mapping(),
        num_slots=128,
        hidden_size=3072,
        top_k=4,
        quant_config=QuantConfig(quant_algo=quant_algo),
        use_low_precision_combine=low_precision_combine,
    )
    assert strategy.use_external_fp8 == (quant_algo == QuantAlgo.FP8)
    assert strategy.use_external_nvfp4 == (quant_algo == QuantAlgo.NVFP4)
    assert not strategy.uses_internal_dispatch_quantization()
    assert strategy.supports_post_quant_dispatch() == (
        quant_algo in (QuantAlgo.FP8, QuantAlgo.NVFP4)
    )
    assert strategy.use_low_precision_combine == (
        low_precision_combine and quant_algo == QuantAlgo.NVFP4
    )


@pytest.mark.parametrize("force_nccl_ep", [False, True], ids=["auto", "forced"])
@pytest.mark.parametrize("quant_algo", _NCCL_EP_QUANT_ALGOS)
@pytest.mark.parametrize("low_precision_combine", [False, True])
@pytest.mark.parametrize(
    ("hidden_size", "supported"),
    [(2880, False), (3328, False), (3072, True)],
    ids=["gpt_oss", "dispatch_aligned_only", "dispatch_and_combine_aligned"],
)
def test_nccl_ep_hidden_size_selection(
    monkeypatch: pytest.MonkeyPatch,
    force_nccl_ep: bool,
    quant_algo: QuantAlgo | None,
    hidden_size: int,
    supported: bool,
    low_precision_combine: bool,
) -> None:
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config()
    model_config.quant_config = QuantConfig(quant_algo=quant_algo)
    model_config.use_low_precision_moe_combine = low_precision_combine
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "0")
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
    if force_nccl_ep:
        monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", "NCCL_EP")
    constructor = Mock(side_effect=_FakeNcclEP)
    monkeypatch.setattr(communication_factory, "NcclEP", constructor)

    def create_strategy() -> _FakeNcclEP | AllGatherReduceScatter:
        return communication_factory.CommunicationFactory.create_strategy(
            model_config,
            num_experts=128,
            num_slots=128,
            top_k=4,
            expert_size_per_partition=64,
            hidden_size=hidden_size,
        )

    if force_nccl_ep and not supported:
        with pytest.raises(
            ValueError, match=f"hidden_size divisible by 512, got hidden_size={hidden_size}"
        ):
            create_strategy()
    else:
        strategy = create_strategy()
        assert isinstance(strategy, _FakeNcclEP if supported else AllGatherReduceScatter)

    if supported:
        constructor.assert_called_once()
    else:
        constructor.assert_not_called()


def test_auto_selection_falls_back_when_nccl_probe_runtime_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    model_config = _make_model_config(torch.bfloat16, None)
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "0")
    _install_failing_nccl_module(monkeypatch, OSError("missing native NCCL EP library"))

    strategy = communication_factory.CommunicationFactory.create_strategy(
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
    )

    assert isinstance(strategy, AllGatherReduceScatter)


def test_nccl_ep_context_init_rejects_cuda_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
):
    strategy = object.__new__(NcclEP)
    strategy._ctx = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    with pytest.raises(RuntimeError, match="context must be initialized before CUDA graph capture"):
        strategy._get_context()


def test_nccl_ep_handle_init_rejects_cuda_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
):
    strategy = object.__new__(NcclEP)
    strategy._handle = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def fail_create_handle(*args, **kwargs):
        raise AssertionError("create_handle should not run during CUDA graph capture")

    ctx = SimpleNamespace(
        ep_group=SimpleNamespace(create_handle=fail_create_handle),
        layout=object(),
    )

    with pytest.raises(
        RuntimeError, match="dispatch handle must be initialized before CUDA graph capture"
    ):
        strategy._setup_handle(ctx, object(), 0)


def test_nccl_ep_rejects_format_change_after_context_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allocated context cannot switch to a different transport format."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda mapping=None: True)
    monkeypatch.setattr(nccl_ep_utils, "_ep_comm_key", lambda _: ())
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: True)
    comm = NcclEP(
        mapping=_ep_mapping(),
        num_slots=32,
        hidden_size=4096,
    )
    context = comm._ctx = object()
    comm.set_quant_config(QuantConfig())  # An unchanged transport remains valid.
    with pytest.raises(RuntimeError, match="after context initialization"):
        comm.set_quant_config(QuantConfig(quant_algo=QuantAlgo.NVFP4))
    assert comm._ctx is context
    assert not comm.supports_post_quant_dispatch()


@pytest.mark.parametrize(
    ("quant_algo", "version_supported", "hidden_size", "reason"),
    [
        (QuantAlgo.FP8, False, 4096, "libnccl_ep >= 0.2"),
        (QuantAlgo.NVFP4, False, 4096, "libnccl_ep >= 0.2"),
        (QuantAlgo.NVFP4, True, 384, "hidden_size divisible by 256"),
    ],
)
def test_nccl_ep_falls_back_for_unsupported_quantized_configuration(
    monkeypatch: pytest.MonkeyPatch,
    quant_algo: QuantAlgo,
    version_supported: bool,
    hidden_size: int,
    reason: str,
) -> None:
    """Unsupported quantized transport keeps BF16 dispatch and disables LP combine."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda mapping=None: True)
    monkeypatch.setattr(nccl_ep_utils, "_ep_comm_key", lambda _: ())
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: version_supported)
    warning = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep.logger.warning", warning
    )
    comm = NcclEP(
        mapping=_ep_mapping(),
        num_slots=32,
        hidden_size=hidden_size,
        use_low_precision_combine=True,
    )
    comm.set_quant_config(QuantConfig(quant_algo=quant_algo))
    assert not comm.supports_post_quant_dispatch()
    assert not comm.use_low_precision_combine
    warning.assert_called_once()
    assert reason in warning.call_args.args[0]
    assert "falling back to BF16" in warning.call_args.args[0]

    # Reapplying a config that resolves to the same transport preserves the context.
    context = comm._ctx = object()
    comm.set_quant_config(QuantConfig(quant_algo=quant_algo))
    assert comm._ctx is context


@pytest.mark.parametrize("ep_size,tokens,capacity", [(2, 1, 2), (2, 3, 4), (2, 2, 2), (4, 3, 3)])
def test_deepep_low_latency_aligns_native_capacity(monkeypatch, ep_size, tokens, capacity):
    from tensorrt_llm._torch.moe.fused_moe.communication import deep_ep_low_latency

    strategy = deep_ep_low_latency.DeepEPLowLatency
    monkeypatch.setattr(strategy, "is_platform_supported", staticmethod(lambda: True))
    monkeypatch.delenv("TRTLLM_DEEP_EP_TOKEN_LIMIT", raising=False)
    monkeypatch.setenv("NVSHMEM_QP_DEPTH", "128")
    native = Mock()
    monkeypatch.setattr(deep_ep_low_latency.buffer_pool, "get_low_latency_buffer", lambda _: native)
    mapping = SimpleNamespace(moe_ep_size=ep_size, moe_ep_rank=0)
    comm = strategy(mapping, ep_size, 4096, torch.bfloat16, None, 1, 3, moe_max_num_tokens=3)
    native.reserve.assert_called_once_with(4 if ep_size == 2 else 3, 4096, ep_size)
    assert not comm.is_workload_feasible([4] * ep_size, 1)

    hidden = torch.ones(tokens, 4096, dtype=torch.bfloat16)
    slots = torch.zeros(tokens, 1, dtype=torch.int32)
    weights = torch.ones(tokens, 1)
    received = torch.ones(1, ep_size * capacity, 4096, dtype=torch.bfloat16)
    counts = torch.tensor([tokens], dtype=torch.int32)
    handle = object()
    native.low_latency_dispatch.return_value = received, counts, handle
    dispatched, _, out_slots, _ = comm.dispatch(hidden, None, slots, weights, [tokens] * ep_size)
    native.low_latency_dispatch.assert_called_once_with(hidden, slots, capacity, ep_size)
    assert comm.get_expert_major_dispatch_metadata()[1] == ep_size * capacity
    assert out_slots.size(0) == dispatched.size(0) == ep_size * capacity
    assert out_slots[:tokens].eq(0).all()
    assert out_slots[tokens:].eq(ep_size).all()
    comm.combine(dispatched, all_rank_max_num_tokens=tokens)
    assert native.low_latency_combine.call_args.args[0].shape == received.shape


def test_deepep_adapter_free_placeholders_cover_aligned_capacity():
    from tensorrt_llm._torch.moe.fused_moe.communication.deep_ep_low_latency import DeepEPLowLatency

    comm = DeepEPLowLatency.__new__(DeepEPLowLatency)
    comm.mapping = SimpleNamespace(moe_ep_size=2)
    comm.deep_ep_max_num_tokens = 3
    comm._adapter_free_placeholder_cache = {}
    received = torch.ones(1, 8, 32, dtype=torch.bfloat16)
    counts = torch.tensor([3], dtype=torch.int32)

    hidden, scales, slots, final_scales = comm._modify_output_to_adapt_fused_moe(
        received, None, counts, torch.float32, remove_adapter=True
    )

    assert hidden.shape == (8, 32)
    assert scales is None
    assert slots.shape == final_scales.shape == (8, 1)
    assert slots.dtype == torch.int32
    assert torch.all(slots == -1)
    torch.testing.assert_close(final_scales, torch.ones(8, 1))


def test_auto_selection_skips_nccl_ep_without_colocated_nvlink_p2p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AUTO returns AllGather directly without trying NcclEP or DeepEP when colocated NVLink P2P is absent."""
    _mock_nccl_ep_v02(monkeypatch)
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.delenv("TRTLLM_CAN_USE_DEEP_EP", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
    nvlink_gate = Mock(return_value="EP rank 0: colocated EP peers lack NVLink P2P")
    monkeypatch.setattr(
        communication_factory, "get_nccl_ep_colocated_nvlink_unavailable_reason", nvlink_gate
    )
    constructor = Mock(side_effect=AssertionError("NcclEP should not be constructed"))
    deep_ep = Mock(side_effect=RuntimeError("unavailable"))
    deep_ep_ll = Mock(
        MAX_TOP_K=communication_factory.DeepEPLowLatency.MAX_TOP_K,
        side_effect=RuntimeError("unavailable"),
    )
    monkeypatch.setattr(communication_factory, "NcclEP", constructor)
    monkeypatch.setattr(communication_factory, "DeepEP", deep_ep)
    monkeypatch.setattr(communication_factory, "DeepEPLowLatency", deep_ep_ll)

    model_config = _make_model_config()
    strategy = communication_factory.CommunicationFactory.create_strategy(
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
    )
    assert isinstance(strategy, AllGatherReduceScatter)
    nvlink_gate.assert_called_once_with(model_config.mapping)
    constructor.assert_not_called()
    deep_ep.assert_not_called()
    deep_ep_ll.assert_not_called()


@pytest.mark.parametrize("via_env", [True, False], ids=["env_var", "argument"])
def test_forced_nccl_ep_bypasses_colocated_nvlink_p2p_gate(
    monkeypatch: pytest.MonkeyPatch, via_env: bool
) -> None:
    """Explicit NCCL_EP overrides still work without colocated NVLink P2P."""
    _mock_nccl_ep_v02(monkeypatch)
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
    nvlink_check = Mock(side_effect=AssertionError("AUTO NVLink gate must not run when forced"))
    monkeypatch.setattr(
        communication_factory, "get_nccl_ep_colocated_nvlink_unavailable_reason", nvlink_check
    )
    monkeypatch.setattr(communication_factory, "NcclEP", _FakeNcclEP)
    kwargs = {}
    if via_env:
        monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", "NCCL_EP")
    else:
        kwargs["communication_method"] = "NCCL_EP"

    strategy = communication_factory.CommunicationFactory.create_strategy(
        _make_model_config(),
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
        **kwargs,
    )
    assert isinstance(strategy, _FakeNcclEP)
    nvlink_check.assert_not_called()
