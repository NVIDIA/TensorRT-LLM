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

from tensorrt_llm._torch.moe.fused_moe import moe_comm_timeout_guard, nccl_ep_utils
from tensorrt_llm._torch.moe.fused_moe.communication import communication_factory
from tensorrt_llm._torch.moe.fused_moe.communication import nccl_ep as nccl_ep_module
from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided as one_sided_module
from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_two_sided as two_sided_module
from tensorrt_llm._torch.moe.fused_moe.communication.allgather_reducescatter import (
    AllGatherReduceScatter,
)
from tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep import NcclEP
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

pytestmark = pytest.mark.cpu_only


def _make_model_config(
    act_dtype: torch.dtype = torch.bfloat16,
    moe_max_num_tokens: int | None = 1024,
):
    mapping = SimpleNamespace(
        enable_attention_dp=True,
        dp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
        moe_ep_rank=0,
        has_cp_helix=Mock(return_value=False),
    )
    return SimpleNamespace(
        mapping=mapping,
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
    """Model the v0.2 runtime contract required by these factory tests."""
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_version", lambda _: True)
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_group_timeout", lambda: True)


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


def test_forced_two_sided_rejects_helix_before_workspace_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = _make_model_config()
    model_config.mapping.has_cp_helix = Mock(return_value=True)
    monkeypatch.setattr(
        communication_factory.NVLinkTwoSided,
        "is_platform_supported",
        Mock(return_value=True),
    )
    native_initialize = Mock(side_effect=AssertionError("native allocation reached"))
    monkeypatch.setattr(two_sided_module.MnnvlMemory, "initialize", native_initialize)

    with pytest.raises(ValueError, match="does not support Helix context parallelism"):
        communication_factory.CommunicationFactory._create_forced_method(
            "NVLINK_TWO_SIDED",
            model_config,
            num_experts=32,
            num_slots=32,
            top_k=8,
            expert_size_per_partition=16,
            payload_in_workspace=False,
            alltoall_result_do_sum=True,
            hidden_size=4096,
        )

    native_initialize.assert_not_called()


def test_forced_one_sided_rejects_helix_before_workspace_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = _make_model_config()
    model_config.mapping.world_size = model_config.mapping.moe_ep_size
    model_config.mapping.has_cp_helix = Mock(return_value=True)
    monkeypatch.setattr(
        communication_factory.NVLinkOneSided,
        "is_platform_supported",
        Mock(return_value=True),
    )
    native_initialize = Mock(side_effect=AssertionError("native allocation reached"))
    monkeypatch.setattr(one_sided_module.MnnvlMemory, "initialize", native_initialize)

    with pytest.raises(ValueError, match="does not support Helix context parallelism"):
        communication_factory.CommunicationFactory._create_forced_method(
            "NVLINK_ONE_SIDED",
            model_config,
            num_experts=32,
            num_slots=32,
            top_k=8,
            expert_size_per_partition=16,
            payload_in_workspace=False,
            alltoall_result_do_sum=True,
            hidden_size=4096,
        )

    native_initialize.assert_not_called()


def test_auto_selection_rejects_unrepurposed_helix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_config = _make_model_config()
    model_config.mapping.world_size = model_config.mapping.moe_ep_size
    model_config.mapping.has_cp_helix = Mock(return_value=True)
    monkeypatch.setattr(
        communication_factory.NVLinkOneSided,
        "is_platform_supported",
        Mock(return_value=True),
    )
    monkeypatch.setattr(
        communication_factory.NVLinkTwoSided,
        "is_platform_supported",
        Mock(return_value=True),
    )
    native_initialize = Mock(side_effect=AssertionError("native allocation reached"))
    monkeypatch.setattr(one_sided_module.MnnvlMemory, "initialize", native_initialize)
    with pytest.raises(ValueError, match="repurpose_helix_cp_to_tp"):
        communication_factory.CommunicationFactory.create_strategy(
            model_config,
            num_experts=32,
            num_slots=32,
            top_k=8,
            expert_size_per_partition=16,
            hidden_size=4096,
        )

    native_initialize.assert_not_called()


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
        routing_scales_dtype=None,
    ):
        self.mapping = mapping
        self.num_slots = num_slots
        self.hidden_size = hidden_size
        self.max_num_tokens = max_num_tokens
        self.moe_max_num_tokens = moe_max_num_tokens
        self.top_k = top_k
        self.use_low_precision_combine = use_low_precision_combine
        self.routing_scales_dtype = routing_scales_dtype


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
):
    """Strategy selection may request combine quantization for BF16 workloads."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)

    strategy = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
        num_slots=32,
        hidden_size=4096,
        use_low_precision_combine=True,
    )

    assert not strategy.use_low_precision_combine


class _FakeNdTensor:
    def __init__(self, tensor: torch.Tensor, **kwargs: object) -> None:
        self.tensor = tensor
        self.__dict__.update(kwargs)


def _make_cpu_dispatch_nccl_ep(
    monkeypatch: pytest.MonkeyPatch,
    handle: object,
    *,
    zerocopy_enabled: bool = False,
    native_topk_weights_dtype: torch.dtype | None = None,
) -> tuple[NcclEP, SimpleNamespace]:
    """Build a one-row NcclEP whose dispatch runs on CPU against a fake nccl.ep."""
    fake_ep = SimpleNamespace(
        DispatchInputs=lambda **kwargs: SimpleNamespace(**kwargs),
        DispatchOutputs=lambda **kwargs: SimpleNamespace(**kwargs),
        Tensor=_FakeNdTensor,
    )
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)

    context = SimpleNamespace(
        get_stream=lambda: None,
        output_tokens_buf=torch.zeros(1, 1, 4, dtype=torch.bfloat16),
        recv_topk_idx_buf=torch.full((1, 1, 1), -1, dtype=torch.int32),
        recv_topk_weights_buf=torch.zeros(
            1, 1, 1, dtype=native_topk_weights_dtype or torch.float32
        ),
        recv_topk_weights_nd=object(),
        recv_topk_idx_nd=object(),
        scales_nd=None,
        topk_idx_dtype=torch.int32,
        kernel_resets_recv_topk_idx=True,
        kernel_writes_global_ids=True,
        zerocopy_enabled=zerocopy_enabled,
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
    comm.use_fp8 = comm.uses_internal_fp8_dispatch = False
    comm._ctx = None
    comm.set_quant_config(None)
    comm._native_topk_weights_dtype = native_topk_weights_dtype
    comm._dispatch_state = {}
    monkeypatch.setattr(comm, "_get_context", lambda: context)
    monkeypatch.setattr(comm, "_setup_handle", lambda *_: handle)
    return comm, context


@pytest.mark.parametrize("window_available", [False, True])
def test_nccl_ep_dispatch_window(monkeypatch: pytest.MonkeyPatch, window_available: bool) -> None:
    """Dispatch uses a registered window or the persistent output on allocation refusal."""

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

    comm, context = _make_cpu_dispatch_nccl_ep(monkeypatch, FakeHandle(), zerocopy_enabled=True)
    persistent_tokens = context.output_tokens_buf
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


@pytest.mark.parametrize(
    ("declared_dtype", "lib_version", "expected_native_dtype"),
    [
        (torch.bfloat16, "0.3.1", torch.bfloat16),
        (torch.bfloat16, "0.4.0", torch.bfloat16),
        (torch.bfloat16, "0.3.0", None),
        (torch.bfloat16, None, None),
        (torch.float32, "0.3.0", torch.float32),
        (torch.float32, "0.3.1", torch.float32),
        (torch.float16, "0.3.1", None),
        (None, "0.3.1", None),
    ],
)
def test_nccl_ep_topk_weights_transport_dtype(
    monkeypatch: pytest.MonkeyPatch,
    declared_dtype: torch.dtype | None,
    lib_version: str | None,
    expected_native_dtype: torch.dtype | None,
) -> None:
    """The declared routing dtype travels natively only when the loaded library carries it."""
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)

    def read_version() -> Version:
        if lib_version is None:
            raise RuntimeError("libnccl_ep version query failed")
        return Version(lib_version)

    monkeypatch.setattr(nccl_ep_utils, "_read_nccl_ep_version", read_version)
    info, info_once = Mock(), Mock()
    monkeypatch.setattr(nccl_ep_utils.logger, "info", info)
    monkeypatch.setattr(nccl_ep_utils.logger, "info_once", info_once)
    warning_once = Mock()
    monkeypatch.setattr(nccl_ep_module.logger, "warning_once", warning_once)
    comm = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
        num_slots=32,
        hidden_size=4096,
        routing_scales_dtype=declared_dtype,
    )
    assert comm._native_topk_weights_dtype == expected_native_dtype
    assert comm.topk_weights_dtype == (expected_native_dtype or torch.float32)

    # A BF16 fallback logs one deduplicated line that says why.
    info.assert_not_called()
    if declared_dtype == torch.bfloat16 and expected_native_dtype is None:
        info_once.assert_called_once()
        expected_reason = "version is unknown" if lib_version is None else f"{lib_version} < 0.3.1"
        assert expected_reason in info_once.call_args.args[0]
    else:
        info_once.assert_not_called()
    if declared_dtype == torch.float16:
        warning_once.assert_called_once()
        assert "torch.float16" in warning_once.call_args.args[0]
    else:
        warning_once.assert_not_called()

    # The context, and so its receive buffer, is created in the transport dtype.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_ep = SimpleNamespace(Layout=SimpleNamespace(RANK_MAJOR=object()))
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)
    get_context = Mock(return_value=object())
    monkeypatch.setattr(nccl_ep_utils, "get_nccl_ep_context", get_context)
    assert comm._get_context() is get_context.return_value
    assert get_context.call_args.kwargs["topk_weights_dtype"] == comm.topk_weights_dtype


class _RecordingDispatchHandle:
    """Emulates LL dispatch by copying the input top-k weights into the receive descriptor."""

    def __init__(self, context: SimpleNamespace) -> None:
        self.context = context
        self.sent_weights: torch.Tensor | None = None

    def dispatch(self, inputs: SimpleNamespace, _outputs: object, **__: object) -> None:
        self.sent_weights = inputs.topk_weights.tensor
        recv = self.context.recv_topk_weights_buf
        assert recv.dtype == self.sent_weights.dtype, "NCCL-EP requires matching weight dtypes"
        recv.view(-1).copy_(self.sent_weights.view(-1))


@pytest.mark.parametrize(
    ("native_dtype", "routing_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (None, torch.bfloat16),
        (None, torch.float16),
        (None, torch.float32),
    ],
    ids=["native_bf16", "native_fp32", "compat_bf16", "compat_fp16", "compat_fp32"],
)
def test_nccl_ep_dispatch_topk_weights_dtype(
    monkeypatch: pytest.MonkeyPatch,
    native_dtype: torch.dtype | None,
    routing_dtype: torch.dtype,
) -> None:
    """Native transport sends and returns the weights without conversion copies."""
    handle = _RecordingDispatchHandle(SimpleNamespace())
    comm, context = _make_cpu_dispatch_nccl_ep(
        monkeypatch, handle, native_topk_weights_dtype=native_dtype
    )
    handle.context = context
    weights = torch.tensor([[0.3]], dtype=routing_dtype)

    *_, recv_weights = comm.dispatch(
        torch.zeros(1, 4, dtype=torch.bfloat16),
        None,
        torch.zeros(1, 1, dtype=torch.int32),
        weights,
        [1],
    )

    assert recv_weights.dtype == routing_dtype
    assert torch.equal(recv_weights, weights)
    if native_dtype is None:
        assert handle.sent_weights.dtype == torch.float32
    else:
        assert handle.sent_weights is weights
        assert recv_weights.data_ptr() == context.recv_topk_weights_buf.data_ptr()


@pytest.mark.parametrize(
    ("native_dtype", "routing_dtype"),
    [
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_nccl_ep_dispatch_rejects_undeclared_topk_weights_dtype(
    monkeypatch: pytest.MonkeyPatch,
    native_dtype: torch.dtype,
    routing_dtype: torch.dtype,
) -> None:
    """A native receive buffer cannot hold another dtype, so dispatch fails loudly."""
    handle = Mock()
    comm, _ = _make_cpu_dispatch_nccl_ep(
        monkeypatch, handle, native_topk_weights_dtype=native_dtype
    )

    with pytest.raises(ValueError, match="routing_scales_dtype"):
        comm.dispatch(
            torch.zeros(1, 4, dtype=torch.bfloat16),
            None,
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, 1, dtype=routing_dtype),
            [1],
        )
    handle.dispatch.assert_not_called()


def test_nccl_ep_context_cache_separates_topk_weights_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strategies declaring different weight dtypes must not share a receive buffer."""
    fake_ep = SimpleNamespace(Layout=lambda value: value)
    monkeypatch.setitem(sys.modules, "nccl", SimpleNamespace(ep=fake_ep))
    monkeypatch.setitem(sys.modules, "nccl.ep", fake_ep)
    monkeypatch.setattr(nccl_ep_utils, "_ep_group_cache", {})
    monkeypatch.setattr(nccl_ep_utils, "_ep_group_refcounts", {})

    class FakeContext:
        def __init__(self, *args: object) -> None:
            self.topk_weights_dtype = args[-1]

        def destroy(self) -> None:
            pass

    monkeypatch.setattr(nccl_ep_utils, "NcclEpContext", FakeContext)
    mapping = SimpleNamespace(moe_ep_size=2, moe_ep_rank=0)

    def get(dtype: torch.dtype) -> FakeContext:
        return nccl_ep_utils.get_nccl_ep_context(
            mapping, 32, 128, 4096, 8, layout=0, topk_weights_dtype=dtype
        )

    bf16_ctx = get(torch.bfloat16)
    fp32_ctx = get(torch.float32)
    assert bf16_ctx is not fp32_ctx
    assert bf16_ctx.topk_weights_dtype == torch.bfloat16
    assert fp32_ctx.topk_weights_dtype == torch.float32
    assert get(torch.bfloat16) is bf16_ctx
    assert nccl_ep_utils.get_nccl_ep_context(mapping, 32, 128, 4096, 8, layout=0) is fp32_ctx, (
        "The default transport dtype is FP32"
    )


@pytest.mark.parametrize("force_nccl_ep", [False, True], ids=["auto", "forced"])
@pytest.mark.parametrize("routing_scales_dtype", [None, torch.bfloat16, torch.float32])
def test_factory_forwards_routing_scales_dtype_to_nccl_ep(
    monkeypatch: pytest.MonkeyPatch,
    force_nccl_ep: bool,
    routing_scales_dtype: torch.dtype | None,
) -> None:
    _mock_nccl_ep_v02(monkeypatch)
    model_config = _make_model_config()
    monkeypatch.setattr(communication_factory, "NVLinkOneSided", _strategy_unavailable)
    monkeypatch.setattr(communication_factory, "NVLinkTwoSided", _strategy_unavailable)
    monkeypatch.setenv("TRTLLM_CAN_USE_DEEP_EP", "0")
    monkeypatch.delenv("TRTLLM_FORCE_COMM_METHOD", raising=False)
    if force_nccl_ep:
        monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", "NCCL_EP")
    constructor = Mock(side_effect=_FakeNcclEP)
    monkeypatch.setattr(communication_factory, "NcclEP", constructor)

    strategy = communication_factory.CommunicationFactory.create_strategy(
        model_config,
        num_experts=32,
        num_slots=32,
        top_k=8,
        expert_size_per_partition=16,
        hidden_size=4096,
        routing_scales_dtype=routing_scales_dtype,
    )

    assert isinstance(strategy, _FakeNcclEP)
    assert strategy.routing_scales_dtype == routing_scales_dtype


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
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: True)
    strategy = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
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
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: True)
    comm = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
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
    monkeypatch.setattr(nccl_ep_utils, "is_nccl_ep_installed", lambda: True)
    monkeypatch.setattr(nccl_ep_utils, "nccl_ep_supports_version", lambda _: version_supported)
    warning = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.moe.fused_moe.communication.nccl_ep.logger.warning", warning
    )
    comm = NcclEP(
        mapping=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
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
