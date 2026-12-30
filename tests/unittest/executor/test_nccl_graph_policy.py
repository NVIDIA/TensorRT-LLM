# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression coverage for rank-agreed NCCL graph defaults."""

from __future__ import annotations

import ctypes
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, SimpleNamespace]:
    source = Path(__file__).resolve().parents[3] / "tensorrt_llm/_torch/nccl_graph_policy.py"
    ops = SimpleNamespace(configure_nccl_graph_default=lambda value: None)
    for name, module in {
        "torch": SimpleNamespace(ops=SimpleNamespace(trtllm=ops)),
        "pynvml": ModuleType("pynvml"),
        "tensorrt_llm.logger": SimpleNamespace(logger=SimpleNamespace(info=lambda message: None)),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("tested_nccl_graph_policy", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.delenv("TRTLLM_NCCL_GRAPH_POLICY", raising=False)
    return module, ops


def _domain(
    module: ModuleType,
    uuid: str = "GPU-a",
    *,
    host: str = "one",
    peers: tuple[str, ...] = ("GPU-a", "GPU-b"),
    fabric: tuple[bytes, int] | None = None,
    local: bool = True,
    remote: bool = False,
) -> object:
    return module._NvlinkDomain(host, uuid, frozenset(peers), fabric, local, remote)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("local", True),
        ("asymmetric", False),
        ("islands", False),
        ("unknown", False),
        ("duplicate", False),
        ("disabled", False),
        ("cross_host", False),
        ("fabric", True),
        ("fabric_disabled", False),
        ("different_fabric", False),
        ("different_clique", False),
        ("empty", False),
    ],
)
def test_rank_agreed_domain(
    policy: tuple[ModuleType, SimpleNamespace], case: str, expected: bool
) -> None:
    module, _ = policy
    a = _domain(module)
    b = _domain(module, "GPU-b")
    rows = [a, b]
    if case == "asymmetric":
        rows[1] = _domain(module, "GPU-b", peers=())
    elif case == "islands":
        rows[0] = _domain(module, peers=())
    elif case == "unknown":
        rows[1] = None
    elif case == "duplicate":
        rows[1] = a
    elif case == "disabled":
        rows[1] = _domain(module, "GPU-b", local=False)
    elif case == "cross_host":
        rows[1] = _domain(module, "GPU-b", host="two")
    elif case.startswith("fabric") or case.startswith("different"):
        fabric = (b"cluster-one", 7)
        peer_fabric = (
            (b"cluster-two", 7)
            if case == "different_fabric"
            else ((b"cluster-one", 8) if case == "different_clique" else fabric)
        )
        rows = [
            _domain(module, fabric=fabric, remote=True),
            _domain(
                module, "GPU-b", host="two", fabric=peer_fabric, remote=case != "fabric_disabled"
            ),
        ]
    elif case == "empty":
        rows = []
    assert module._one_nvlink_domain(rows) is expected


@pytest.mark.parametrize("selection", ["nccl_graph_mixing", "sync", "split", "none", "invalid"])
def test_explicit_policy_skips_topology(
    policy: tuple[ModuleType, SimpleNamespace], monkeypatch: pytest.MonkeyPatch, selection: str
) -> None:
    module, ops = policy
    monkeypatch.setenv("TRTLLM_NCCL_GRAPH_POLICY", selection)
    ops.configure_nccl_graph_default = lambda value: pytest.fail(
        "Explicit policy must be untouched"
    )
    module._probe_nvlink_domain = lambda: pytest.fail("Explicit policy must not probe CUDA")
    module.configure_nccl_graph_policy(SimpleNamespace(world_size=2))


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("local", True),
        ("unknown", False),
        ("wrong_size", False),
        ("single", True),
        ("no_dist", False),
    ],
)
def test_startup_configures_default_from_gathered_ranks(
    policy: tuple[ModuleType, SimpleNamespace], kind: str, expected: bool
) -> None:
    module, ops = policy
    calls = []
    ops.configure_nccl_graph_default = calls.append
    a, b = _domain(module), _domain(module, "GPU-b")
    module._probe_nvlink_domain = lambda: a
    rows = [a, b] if kind == "local" else [a, None]
    if kind == "wrong_size":
        rows = [a]
    dist = SimpleNamespace(world_size=1 if kind == "single" else 2, allgather=lambda record: rows)
    module.configure_nccl_graph_policy(None if kind == "no_dist" else dist)
    assert calls == [expected]


@pytest.mark.parametrize("mode", ["local", "fabric", "unhealthy", "unavailable"])
def test_nvml_probe_uses_cuda_uuid_and_checks_peer_paths(
    policy: tuple[ModuleType, SimpleNamespace], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    module, ops = policy

    class NvmlError(Exception):
        pass

    queried = []
    nvml = module.pynvml
    nvml.NVMLError = NvmlError
    nvml.NVML_P2P_CAPS_INDEX_NVLINK = 9
    nvml.NVML_P2P_STATUS_OK = 0
    nvml.NVML_GPU_FABRIC_STATE_COMPLETED = 3
    nvml.NVML_SUCCESS = 0
    lifecycle = []
    nvml.nvmlInit = lambda: lifecycle.append("init")
    nvml.nvmlShutdown = lambda: lifecycle.append("shutdown")
    nvml.nvmlDeviceGetHandleByUUID = lambda uuid: uuid
    nvml.nvmlDeviceGetCount = lambda: 2
    nvml.nvmlDeviceGetHandleByIndex = lambda index: ["GPU-a", "GPU-b"][index]
    nvml.nvmlDeviceGetUUID = lambda handle: handle

    def p2p(handle: str, peer: str, capability: int) -> int:
        queried.append((handle, peer, capability))
        if mode == "unavailable":
            raise NvmlError("Unavailable")
        assert handle != peer
        return 0

    nvml.nvmlDeviceGetP2PStatus = p2p
    if mode in {"fabric", "unhealthy"}:

        class FabricInfo(ctypes.Structure):
            _fields_ = [
                ("version", ctypes.c_uint32),
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("cliqueId", ctypes.c_uint32),
                ("state", ctypes.c_uint32),
                ("status", ctypes.c_uint32),
                ("healthMask", ctypes.c_uint32),
            ]

        def fabric_query(handle: str, output: object) -> None:
            info = ctypes.cast(output, ctypes.POINTER(FabricInfo)).contents
            assert handle == "GPU-a" and info.version == 2
            info.clusterUuid[:] = b"cluster" + bytes(9)
            info.cliqueId, info.state, info.status = 7, 3, 0
            info.healthMask = 1 if mode == "unhealthy" else 0

        nvml.c_nvmlGpuFabricInfo_v2_t = FabricInfo
        nvml.nvmlGpuFabricInfo_v2 = 2
        nvml.nvmlDeviceGetGpuFabricInfoV = fabric_query
    module.torch.cuda = SimpleNamespace(
        current_device=lambda: 0, get_device_properties=lambda device: SimpleNamespace(uuid="a")
    )
    ops.nccl_graph_local_transport_allowed = lambda multi: not multi
    result = module._probe_nvlink_domain()
    if mode == "unavailable":
        assert result is None
    else:
        assert result.uuid == "GPU-a"
        assert result.peers == frozenset({"GPU-b"})
        assert result.fabric == ((b"cluster" + bytes(9), 7) if mode == "fabric" else None)
        assert result.local_transport and not result.fabric_transport
    assert queried == [("GPU-a", "GPU-b", 9)]
    assert lifecycle == ["init", "shutdown"]
