# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for skipping custom AllReduce IPC workspaces without NVLink."""

import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.autotuner import OptimizationProfile
from tensorrt_llm._torch.custom_ops import torch_custom_ops as tco
from tensorrt_llm._torch.distributed import ops
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_nvlink_cache():
    fn = ops._local_devices_support_nvlink
    fn.cache_clear()
    ops._tp_nvlink_support.clear()
    yield
    fn.cache_clear()
    ops._tp_nvlink_support.clear()


class _FakeNvmlError(Exception):
    pass


def _install_fake_nvml(monkeypatch: pytest.MonkeyPatch, pair_statuses: dict[tuple[int, int], int]):
    fake_nvml = SimpleNamespace(
        NVML_P2P_CAPS_INDEX_NVLINK=2,
        NVML_P2P_STATUS_OK=0,
        NVML_P2P_STATUS_NOT_SUPPORTED=5,
        NVML_P2P_STATUS_UNKNOWN=6,
        NVMLError=_FakeNvmlError,
        nvmlDeviceGetP2PStatus=lambda h1, h2, cap: pair_statuses[(h1, h2)],
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ops.MnnvlMemory, "_ensure_nvml_initialized", staticmethod(lambda: None))
    monkeypatch.setattr(ops.MnnvlMemory, "_nvml_device_handle", staticmethod(lambda dev: dev))
    return fake_nvml


def test_tp_group_supports_nvlink_detects_pcie_and_nvlink(monkeypatch: pytest.MonkeyPatch) -> None:
    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    tp4 = Mapping(world_size=4, rank=0, gpus_per_node=4, tp_size=4)

    _install_fake_nvml(monkeypatch, {(0, 1): 5})
    assert ops._tp_group_supports_nvlink(tp2) is False

    ops._local_devices_support_nvlink.cache_clear()
    ops._tp_nvlink_support.clear()
    _install_fake_nvml(monkeypatch, {(0, 1): 0})
    assert ops._tp_group_supports_nvlink(tp2) is True

    # Partial NVLink islands (0-1 and 2-3 linked, 0-2 PCIe) return False.
    ops._local_devices_support_nvlink.cache_clear()
    ops._tp_nvlink_support.clear()
    _install_fake_nvml(
        monkeypatch,
        {
            (0, 1): 0,
            (0, 2): 5,
            (0, 3): 5,
            (1, 2): 5,
            (1, 3): 5,
            (2, 3): 0,
        },
    )
    assert ops._tp_group_supports_nvlink(tp4) is False


def test_tp_group_supports_nvlink_inter_node_returns_false() -> None:
    inter_node = Mapping(world_size=4, rank=0, gpus_per_node=2, tp_size=4)
    assert ops._tp_group_supports_nvlink(inter_node) is False


def test_tp_group_supports_nvlink_falls_back_to_true_on_nvml_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    fake_nvml = _install_fake_nvml(monkeypatch, {})

    def _raise(_h1, _h2, _cap):
        raise fake_nvml.NVMLError("nvml blocked")

    fake_nvml.nvmlDeviceGetP2PStatus = _raise
    assert ops._tp_group_supports_nvlink(tp2) is True


@pytest.mark.parametrize("has_nvlink", [False, True])
@pytest.mark.parametrize(
    "strategy",
    [AllReduceStrategy.AUTO, AllReduceStrategy.ONESHOT, AllReduceStrategy.TWOSHOT],
)
def test_allreduce_init_skips_ipc_workspace_without_nvlink(
    monkeypatch: pytest.MonkeyPatch,
    has_nvlink: bool,
    strategy: AllReduceStrategy,
) -> None:
    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    workspace_sentinel = object()
    alloc_calls = []

    monkeypatch.setattr(ops, "_tp_group_supports_nvlink", lambda _m: has_nvlink)
    monkeypatch.setattr(
        ops,
        "get_allreduce_workspace",
        lambda m: (alloc_calls.append(m), workspace_sentinel)[1],
    )
    monkeypatch.setattr(ops.MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: False))
    monkeypatch.setattr(ops, "get_model_extra_attrs", lambda: None)

    ar = ops.AllReduce(mapping=tp2, strategy=strategy)
    if has_nvlink:
        assert ar.workspace is workspace_sentinel
        assert alloc_calls == [tp2]
    else:
        assert ar.workspace is None
        assert alloc_calls == []


@pytest.mark.parametrize("workspace_present", [False, True])
def test_allreduce_runner_omits_custom_tactics_without_workspace(
    monkeypatch: pytest.MonkeyPatch,
    workspace_present: bool,
) -> None:
    monkeypatch.setattr(tco, "_AR_TUNE_NCCL_SYMMETRIC", False)
    runner = tco.AllReduceRunner(
        2,
        [0, 1],
        torch.bfloat16,
        int(AllReduceFusionOp.NONE),
        1e-6,
        False,
        exclude_nccl_symmetric=True,
    )
    workspace = torch.empty(8, dtype=torch.int64) if workspace_present else None
    inputs = [torch.empty((8, 128), dtype=torch.bfloat16), None, None, None, None, workspace]
    tactics = runner.get_valid_tactics(inputs, OptimizationProfile())
    assert AllReduceStrategy.NCCL.value in tactics
    assert (AllReduceStrategy.ONESHOT.value in tactics) is workspace_present
    assert (AllReduceStrategy.TWOSHOT.value in tactics) is workspace_present


@pytest.mark.parametrize(
    "gathered,expected",
    [
        ([False, True], False),
        ([True, False], False),
        ([True, True], True),
        ([False, False], False),
    ],
)
def test_tp_group_supports_nvlink_coordinates_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
    gathered: list[bool],
    expected: bool,
) -> None:
    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    gather_calls: list[bool] = []

    class _FakeDist:
        def tp_allgather(self, obj, *, small_payload: bool = False):
            assert small_payload is True
            gather_calls.append(bool(obj))
            return list(gathered)

    from tensorrt_llm._torch.distributed import communicator

    monkeypatch.setattr(ops, "mpi_disabled", lambda: False)
    monkeypatch.setattr(ops, "mpi_world_size", lambda: 2)
    monkeypatch.setattr(ops, "_local_devices_support_nvlink", lambda _devs: gathered[0])
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda _m: _FakeDist()))

    assert ops._tp_group_supports_nvlink(tp2) is expected
    assert ops._tp_group_supports_nvlink(tp2) is expected
    assert gather_calls == [gathered[0]]


def test_agree_tp_nvlink_support_suspends_meta_init_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.models.modeling_utils import MetaInitMode

    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    staging_devices: list[str] = []

    class _FakeDist:
        def tp_allgather(self, obj, *, small_payload: bool = False):
            assert small_payload is True
            buf = torch.empty((1,), dtype=torch.int64, device="cpu")
            buf[0] = int(bool(obj))
            staging_devices.append(buf.device.type)
            return [bool(obj), False]

    monkeypatch.setattr(ops, "mpi_disabled", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda _m: _FakeDist()))

    with MetaInitMode():
        assert ops._agree_tp_nvlink_support(tp2, True) is False
    assert staging_devices == ["cpu"]


@pytest.mark.parametrize(
    "strategy",
    [AllReduceStrategy.ONESHOT, AllReduceStrategy.TWOSHOT, AllReduceStrategy.MIN_LATENCY],
)
def test_allreduce_forward_falls_back_to_nccl_without_workspace(
    monkeypatch: pytest.MonkeyPatch,
    strategy: AllReduceStrategy,
) -> None:
    tp2 = Mapping(world_size=2, rank=0, gpus_per_node=2, tp_size=2)
    seen_strategies: list[AllReduceStrategy] = []

    monkeypatch.setattr(ops, "_tp_group_supports_nvlink", lambda _m: False)
    monkeypatch.setattr(ops.MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: False))
    monkeypatch.setattr(ops, "get_model_extra_attrs", lambda: None)

    ar = ops.AllReduce(mapping=tp2, strategy=strategy)
    assert ar.workspace is None

    def _fake_all_reduce_op(*, input, strategy, workspace, **_kwargs):
        assert workspace is None
        seen_strategies.append(strategy)
        return [input]

    ar.all_reduce_op = _fake_all_reduce_op
    x = torch.zeros((4, 16), dtype=torch.bfloat16)
    out = ar(x)
    assert out is x
    assert seen_strategies == [AllReduceStrategy.NCCL]
