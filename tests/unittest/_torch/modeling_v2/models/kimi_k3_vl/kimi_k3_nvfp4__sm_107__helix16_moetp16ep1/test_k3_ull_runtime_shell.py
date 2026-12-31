# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ULL target's GEN-step shell (``ops/common/k3_ull_runtime.py``), host-side.

Covered without a GPU: ``make_runtime_hooks`` declares the served shell; the executor selects the
expected core on synthetic topologies, and the pin and the GIL switch interval are applied.
The engine hook points are tested in ``tests/unittest/_torch/pyexecutor/``
(``test_runtime_hooks.py``, ``test_device_copy.py``)."""

import ast
import hashlib
import importlib.util
import json
import pathlib
import sys
import types

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_step.copy_plan_prologue import (
    copy_plan_prologue,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import (  # noqa: E501
    k3_ull_runtime as runtime,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, InGraph
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import check_one_copy_path
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks

pytestmark = pytest.mark.cpu_only

_REPO = pathlib.Path(__file__).resolve().parents[7]
_FAM_DIR = _REPO / "tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl"
_RUNTIME_SOURCE = _FAM_DIR / "ops/common/k3_ull_runtime.py"


def test_make_runtime_hooks_and_copy_plan_declare_the_served_shell():
    base = RuntimeHooks(skip_greedy_rng_upload=True)
    hooks = runtime.make_runtime_hooks(base)
    plan = runtime.make_copy_plan()
    assert isinstance(plan, CopyPlan) and bool(plan)
    assert plan.parallel_scatter is True
    assert plan.final_flush == InGraph(early_copy=True, prologue_op=copy_plan_prologue)
    for site in (
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_IDS,
        CopySite.INPUT_DRAFT_TOKENS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.ATTN_HELIX_POSITION_OFFSETS,
        CopySite.ATTN_HELIX_IS_INACTIVE_RANK,
        CopySite.ATTN_HELIX_GLOBAL_KV_LENS,
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
        CopySite.SPEC_BATCH_SLOT_IDS,
    ):
        assert site in plan.merge, site
    # Legacy step-input pack hooks stay off so check_one_copy_path accepts the CopyPlan.
    assert not hooks.pack_step_inputs
    assert not hooks.pack_spec_rng_uploads
    assert not hooks.skip_unchanged_h2d
    assert hooks.step_input_pack_factory is None
    assert hooks.spec_step_fold is None
    check_one_copy_path(object(), plan, hooks)
    assert isinstance(hooks.executor_events, runtime.StepShellEvents)
    assert callable(getattr(hooks.executor_events, "on_iteration", None))
    assert hooks.skip_greedy_rng_upload is base.skip_greedy_rng_upload
    for name in (
        "pack_parallel_scatter",
        "pack_in_graph",
        "loop_on_execution_stream",
    ):
        assert getattr(hooks, name) == getattr(DEFAULT_RUNTIME_HOOKS, name), name
    assert runtime.GIL_SWITCH_US == 200


def test_copy_plan_prologue_imports_without_cutlass_or_cuda_bindings(monkeypatch):
    """Importing copy_plan_prologue must succeed on CPU-only hosts without CuTe DSL installed."""
    for name in list(sys.modules):
        if (
            name == "cutlass"
            or name.startswith("cutlass.")
            or name == "cuda"
            or name.startswith("cuda.")
        ):
            monkeypatch.setitem(sys.modules, name, None)
    for root in ("cutlass", "cuda", "cuda.bindings", "cuda.bindings.driver"):
        monkeypatch.setitem(sys.modules, root, None)
    spec = importlib.util.spec_from_file_location(
        "_test_copy_plan_prologue_cpu_only",
        _FAM_DIR / "kernels/k3r_step/copy_plan_prologue.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.copy_plan_prologue)


def _topology(siblings_of):
    return lambda cpu: set(siblings_of.get(cpu, {cpu})) | {cpu}


_TOPOLOGIES = [
    # 8 CPUs, SMT pairs (i, i + 4): physical cores 0..3, core 0 skipped.
    {i: {i % 4, i % 4 + 4} for i in range(8)},
    # No SMT.
    {},
    # A NUMA set with CPU 0's core outside it.
    {i: {i, i + 72} for i in range(72)} | {i + 72: {i, i + 72} for i in range(72)},
]


@pytest.mark.parametrize("topo", range(len(_TOPOLOGIES)))
@pytest.mark.parametrize("gpu", range(8))
def test_pinned_core_choice(topo, gpu, monkeypatch):
    monkeypatch.setattr(runtime, "smt_siblings", _topology(_TOPOLOGIES[topo]))
    available = set(range(8)) if topo < 2 else set(range(36, 72)) | set(range(108, 144))
    cpu = runtime.pin_executor_cpu(available, gpu_index=gpu)
    assert cpu in available
    assert 0 not in runtime.smt_siblings(cpu) or available == {0}
    expected = (
        (1, 2, 3, 1, 2, 3, 1, 2),
        (1, 2, 3, 4, 5, 6, 7, 1),
        (36, 37, 38, 39, 40, 41, 42, 43),
    )
    assert cpu == expected[topo][gpu]


@pytest.mark.parametrize(
    ("visible", "device", "expected_cpu"),
    [
        (None, 2, 3),
        ("6,1", 1, 2),
        ("3", 0, 4),
        ("GPU-00000000-0000-0000-0000-000000000001", 0, None),
        ("MIG-00000000-0000-0000-0000-000000000001", 0, None),
        ("3", None, None),
    ],
)
def test_executor_pin_requires_a_known_gpu_index(visible, device, expected_cpu, monkeypatch):
    cuda = types.SimpleNamespace(
        is_available=lambda: device is not None, current_device=lambda: device
    )
    monkeypatch.setattr(runtime, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(runtime, "smt_siblings", lambda cpu: {cpu})
    affinity_changes = []
    monkeypatch.setattr(
        runtime,
        "os",
        types.SimpleNamespace(
            environ={} if visible is None else {"CUDA_VISIBLE_DEVICES": visible},
            sched_getaffinity=lambda pid: set(range(1, 9)),
            sched_setaffinity=lambda pid, cpus: affinity_changes.append((pid, cpus)),
            listdir=lambda path: [],
        ),
    )

    pin = runtime.ExecutorThreadPin.create()
    if expected_cpu is None:
        assert pin is None
        assert affinity_changes == []
    else:
        assert pin is not None and pin.cpu == expected_cpu
        assert affinity_changes == [(0, {expected_cpu})]


def test_executor_pin_moves_the_other_threads(monkeypatch):
    monkeypatch.setattr(runtime, "smt_siblings", _topology(_TOPOLOGIES[0]))
    monkeypatch.setattr(runtime, "physical_gpu_index", lambda: 1)
    me = runtime.threading.get_native_id()
    affinities = {
        0: set(range(8)),
        111: set(range(8)),
        222: {2, 3, 6},
        333: {3},
        444: {2, 6},
    }
    tasks = [str(me), "111", "222", "333", "444"]
    calls = []
    fake_os = types.SimpleNamespace(
        sched_getaffinity=affinities.__getitem__,
        sched_setaffinity=lambda pid, cpus: calls.append((pid, frozenset(cpus))),
        listdir=lambda path: list(tasks),
        environ={},
    )
    monkeypatch.setattr(runtime, "os", fake_os)
    pin = runtime.ExecutorThreadPin.create()
    assert pin is not None and pin.cpu == 2
    others = frozenset(range(8)) - {2, 6}
    assert calls == [(0, frozenset({2})), (111, others), (222, frozenset({3}))]
    calls.clear()
    tasks.extend(["555", "666"])
    affinities[555] = {4, 6}
    affinities[666] = {2}
    pin.maybe_refresh(runtime.PIN_REFRESH_ITERS - 1)
    assert calls == []
    pin.maybe_refresh(runtime.PIN_REFRESH_ITERS)
    assert calls == [(555, frozenset({4})), (666, others)]


def test_overlap_loops_restore_the_switch_interval_after_the_last_exit(monkeypatch):
    pin_calls = []
    monkeypatch.setattr(
        runtime.ExecutorThreadPin, "create", classmethod(lambda cls: pin_calls.append(True))
    )
    previous = sys.getswitchinterval()
    events = runtime.StepShellEvents()
    unpinned = runtime.StepShellEvents(pin_executor=False)
    try:
        events.before_overlap_loop()
        unpinned.before_overlap_loop()
        assert pin_calls == [True]
        # CPython keeps the interval in whole microseconds (200e-6 reads back as 199e-6).
        assert round(sys.getswitchinterval() * 1e6) in (199, 200)
        events.on_iteration(runtime.PIN_REFRESH_ITERS)  # no pin: on_iteration is a no-op
        events.after_warmup()
        events.at_shutdown()
        assert round(sys.getswitchinterval() * 1e6) in (199, 200)
        unpinned.at_shutdown()
        assert abs(sys.getswitchinterval() - previous) < 2e-6
    finally:
        events.at_shutdown()
        unpinned.at_shutdown()
        sys.setswitchinterval(previous)


def test_the_only_environment_read_is_the_gpu_index():
    source = _RUNTIME_SOURCE.read_text()
    tree = ast.parse(source)
    reads = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv")
    ]
    assert reads == ["os.environ"]
    assert '"CUDA_VISIBLE_DEVICES"' in source


def test_ull_step_kernels_match_the_source_manifest():
    files = json.loads((_FAM_DIR / "kernels" / "SOURCE.json").read_text())["files"]
    name = "kernels/k3r_step/step_upload_kernels.py"
    entry = files[name]
    assert entry["source"] == f"tensorrt_llm/_torch/pyexecutor/{pathlib.Path(name).name}"
    assert hashlib.sha256((_FAM_DIR / name).read_bytes()).hexdigest() == entry["sha256"]
    assert entry["local_edits"]
    text = (_FAM_DIR / name).read_text()
    assert "os.environ" not in text.split("def _cdiv")[0]


def test_rendezvous_broadcasts_a_listening_store(monkeypatch):
    from datetime import timedelta

    import tensorrt_llm._utils as trtllm_utils
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling as layer0,
    )

    dist = torch.distributed
    client = None

    def bcast(endpoint, *, root):
        nonlocal client
        assert root == 0
        host, port, error = endpoint
        assert error is None
        client = dist.TCPStore(host, port, is_master=False, timeout=timedelta(seconds=2))
        client.set("ready", "set before init_process_group")
        return endpoint

    def init_process_group(**kwargs):
        assert kwargs["store"].get("ready") == b"set before init_process_group"

    comm = types.SimpleNamespace(Get_size=lambda: 1, Get_rank=lambda: 0, bcast=bcast)
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: comm)
    monkeypatch.setattr(layer0.socket, "gethostbyname", lambda host: "127.0.0.1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", init_process_group)
    layer0.native_process_group(rank=0, world=1)


@pytest.mark.parametrize(
    ("gloo_ifname", "nccl_ifname", "expect_ok"),
    [
        ("eth0", "eth0", True),
        ("", "eth0", False),
        ("^lo,docker0", "", False),
        ("a", "", False),
    ],
    ids=[
        "gloo_and_nccl",
        "nccl_only_without_gloo_control",
        "exclusion_only_control",
        "one_byte_gloo_control",
    ],
)
def test_native_process_group_uses_socket_ifname_on_loopback_hosts(
    monkeypatch, gloo_ifname, nccl_ifname, expect_ok
):
    """16-rank Helix16 rendezvous resolves GLOO_SOCKET_IFNAME when hostname maps to loopback."""
    from _torch.distributed._ioctl_stub import stub_interface_ioctl

    import tensorrt_llm._utils as trtllm_utils
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling as layer0,
    )

    dist = torch.distributed
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    if gloo_ifname:
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", gloo_ifname)
    if nccl_ifname:
        monkeypatch.setenv("NCCL_SOCKET_IFNAME", nccl_ifname)
    stub_interface_ioctl(
        monkeypatch, {b"eth0": "10.0.0.42", b"docker0": "172.17.0.1", b"a": "10.0.0.43"}
    )

    broadcast, created_stores, init_calls = [], [], []

    class FakeStore:
        def __init__(self, host, port, world, **kwargs):
            self.host = host
            self.port = 45123
            created_stores.append((host, port, world, kwargs))

    def bcast(endpoint, *, root):
        assert root == 0
        broadcast.append(endpoint)
        return endpoint

    comm = types.SimpleNamespace(Get_size=lambda: 16, Get_rank=lambda: 0, bcast=bcast)
    monkeypatch.setattr(trtllm_utils, "mpi_comm", lambda: comm)
    monkeypatch.setattr(layer0.socket, "gethostbyname", lambda _host: "127.0.1.1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "TCPStore", FakeStore)
    monkeypatch.setattr(dist, "init_process_group", lambda **kwargs: init_calls.append(kwargs))

    if expect_ok:
        layer0.native_process_group(rank=0, world=16)
        assert created_stores and created_stores[0][:3] == ("10.0.0.42", 0, 16)
        assert broadcast == [("10.0.0.42", 45123, None)]
        assert len(init_calls) == 1
    else:
        with pytest.raises(RuntimeError, match="must be reachable from the other nodes"):
            layer0.native_process_group(rank=0, world=16)
        assert created_stores == []
        assert init_calls == []
