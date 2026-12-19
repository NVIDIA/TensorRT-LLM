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

"""CPU coverage for DeepEP communicator selection and Ray worker sizing."""

import gc
import weakref
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from tensorrt_llm._torch.memory.monitor import providers
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode
from tensorrt_llm._torch.moe.fused_moe import deep_ep_utils
from tensorrt_llm._torch.moe.fused_moe.communication import deep_ep as deep_ep_module

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("ray", [False, True], ids=["mpi", "torch_group"])
@pytest.mark.parametrize("low_latency", [False, True], ids=["normal", "low_latency"])
def test_buffer_bootstrap_and_growth(monkeypatch, ray: bool, low_latency: bool) -> None:
    """Ray must never touch MPI; both paths size and rebuild within their EP group."""
    ep_size = 4
    group = Mock()
    group.size.return_value = ep_size
    group.rank.return_value = 1
    comm = Mock()
    comm.Get_size.return_value = ep_size
    world = Mock()
    world.Split.return_value = comm
    mpi_comm = Mock(return_value=world)
    if ray:
        mpi_comm.side_effect = AssertionError("Ray must not initialize MPI")
    mapping = SimpleNamespace(
        pp_rank=2, moe_ep_rank=1, moe_ep_size=ep_size, tp_size=ep_size, moe_tp_size=1
    )
    if ray:
        mapping.tp_group_pg = group
    monkeypatch.setattr(deep_ep_utils, "mpi_disabled", lambda: ray)
    monkeypatch.setattr(deep_ep_utils, "mpi_comm", mpi_comm)
    monkeypatch.setattr(deep_ep_utils, "register_moe_comm_timeout_proxy", Mock())

    native_buffer = Mock()
    config = Mock()
    config.get_nvl_buffer_size_hint.side_effect = lambda hidden, size: hidden * size
    config.get_rdma_buffer_size_hint.side_effect = lambda hidden, size: hidden * size * 2
    native_buffer.get_dispatch_config.return_value = config
    native_buffer.get_combine_config.return_value = config
    native_buffer.get_low_latency_rdma_size_hint.side_effect = (
        lambda tokens, hidden, size, experts: tokens * hidden * size
    )

    def construct(group, nvl, rdma, **kwargs):
        assert _get_current_dispatch_mode() is None
        assert not torch.empty(1).is_meta
        return SimpleNamespace(num_nvl_bytes=nvl, num_rdma_bytes=rdma)

    native_buffer.side_effect = construct
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(providers, "register_component", Mock())
    monkeypatch.setattr(deep_ep_utils, "Buffer", native_buffer, raising=False)
    wrapper_type = (
        deep_ep_utils.VariableLengthLowLatencyBuffer
        if low_latency
        else deep_ep_utils.VariableLengthBuffer
    )
    wrapper = wrapper_type(mapping)

    def reserve(buffer, hidden: int) -> None:
        with MetaInitMode():
            if low_latency:
                buffer.reserve(64, hidden, 32)
            else:
                buffer.reserve(hidden, torch.bfloat16)

    reserve(wrapper, 4096)
    first_buffer = wrapper.buffer
    reserve(wrapper, 4096)
    assert wrapper.buffer is first_buffer
    reserve(wrapper, 8192)
    assert wrapper.buffer is not first_buffer
    assert native_buffer.call_count == 2
    assert wrapper.buffer.num_rdma_bytes == (
        64 * 8192 * ep_size if low_latency else 8192 * 2 * ep_size * 2
    )
    for call in native_buffer.call_args_list:
        assert call.args[0] is (group if ray else None)
        assert call.kwargs["comm"] is (None if ray else comm)
        if low_latency:
            assert call.kwargs["low_latency_mode"] is True
            assert call.kwargs["num_qps_per_rank"] == 32 // ep_size
    if not low_latency:
        native_buffer.get_dispatch_config.assert_called_with(ep_size)
        native_buffer.get_combine_config.assert_called_with(ep_size)

    del wrapper
    group.Free.assert_not_called()
    if ray:
        mpi_comm.assert_not_called()
        comm.Free.assert_not_called()
    else:
        world.Split.assert_called_once_with(2, 1)
        comm.Free.assert_called_once_with()


@pytest.mark.parametrize(
    "hosts,ep_start,gpus_per_node,feasible",
    [
        (["a"] * 2, 0, 8, True),
        (["a"] * 8, 0, 4, True),
        (["a"] * 8 + ["b"] * 8, 0, 16, True),
        (["a"] * 8 + ["b"] * 8 + ["c"] * 4, 0, 8, False),
        (["a"] * 4 + ["b"] * 4, 0, 8, False),
        (["a"] * 16, 0, 8, False),
        (["a", "b"] * 8, 0, 8, False),
        (["a"] * 8 + ["b"] * 8 + ["a"] * 8 + ["c"] * 8, 0, 8, False),
        (["a"] * 8 + ["b"] * 8 + ["c"] * 8, 8, 8, True),
    ],
    ids=[
        "ep2",
        "configured_four",
        "eight_plus_eight",
        "partial_node",
        "four_plus_four",
        "two_blocks_one_host",
        "interleaved",
        "repeated_host",
        "pipeline_stage",
    ],
)
def test_worker_placement(
    monkeypatch, hosts, ep_start: int, gpus_per_node: int, feasible: bool
) -> None:
    """Use realized rank order and placement, including a subgroup within a larger job."""
    ep_ranks = list(range(ep_start, len(hosts)))
    ep_size = len(ep_ranks)
    monkeypatch.setattr(deep_ep_utils, "mpi_disabled", lambda: True)
    monkeypatch.setattr(deep_ep_module, "mpi_disabled", lambda: True)
    monkeypatch.setattr(
        deep_ep_module,
        "torch_comm",
        lambda: SimpleNamespace(cluster_info=[(host, i % 8) for i, host in enumerate(hosts)]),
    )
    local_mpi_size = Mock(side_effect=AssertionError("Non-MPI workers have no MPI topology"))
    monkeypatch.setattr(deep_ep_module, "local_mpi_size", local_mpi_size)
    monkeypatch.setattr(deep_ep_module.DeepEP, "is_platform_supported", staticmethod(lambda: True))
    group = SimpleNamespace(size=lambda: ep_size, rank=lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _: ep_ranks)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group: out.__setitem__(slice(None), [obj] * ep_size),
    )
    pool = Mock()
    monkeypatch.setattr(deep_ep_module, "buffer_pool", pool)
    mapping = SimpleNamespace(
        moe_ep_size=ep_size,
        moe_ep_rank=0,
        moe_tp_size=1,
        tp_size=ep_size,
        tp_group=ep_ranks,
        tp_group_pg=group,
        world_size=len(hosts),
        gpus_per_node=gpus_per_node,
    )
    with MetaInitMode():
        if feasible:
            strategy = deep_ep_module.DeepEP(mapping, ep_size * 2, 4096, torch.bfloat16, None)
            pool.get_buffer.assert_called_once_with(mapping)
            strategy.deep_ep_buffer.reserve.assert_called_once_with(4096, torch.bfloat16)
        else:
            with pytest.raises(RuntimeError, match=f"DeepEP is not feasible for {ep_size} ranks"):
                deep_ep_module.DeepEP(mapping, ep_size * 2, 4096, torch.bfloat16, None)
            pool.get_buffer.assert_not_called()
    local_mpi_size.assert_not_called()


@pytest.mark.parametrize(
    "ep_size,local_size,expected", [(4, 1, False), (4, 4, True), (20, 8, False), (16, 8, True)]
)
def test_mpi_feasibility_uses_local_comm(
    monkeypatch, ep_size: int, local_size: int, expected: bool
) -> None:
    local_mpi_size = Mock(return_value=local_size)
    monkeypatch.setattr(deep_ep_module, "local_mpi_size", local_mpi_size)
    assert deep_ep_module.DeepEP._is_deepep_feasible(ep_size) is expected
    local_mpi_size.assert_called_once_with()


@pytest.mark.parametrize("low_latency", [False, True], ids=["normal", "low_latency"])
def test_failed_native_init_is_not_retried(monkeypatch, low_latency: bool) -> None:
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    mapping = SimpleNamespace(
        moe_tp_size=1, tp_size=2, moe_ep_size=2, moe_ep_rank=0, tp_group_pg=group
    )
    monkeypatch.setattr(deep_ep_utils, "mpi_disabled", lambda: True)
    monkeypatch.setattr(deep_ep_utils, "register_moe_comm_timeout_proxy", Mock())
    native = Mock(side_effect=RuntimeError("native init failed"))
    native.get_low_latency_rdma_size_hint.return_value = 1024
    config = SimpleNamespace(
        get_nvl_buffer_size_hint=lambda *_: 1024, get_rdma_buffer_size_hint=lambda *_: 1024
    )
    native.get_dispatch_config.return_value = config
    native.get_combine_config.return_value = config
    monkeypatch.setattr(deep_ep_utils, "Buffer", native, raising=False)
    wrapper = (
        deep_ep_utils.VariableLengthLowLatencyBuffer
        if low_latency
        else deep_ep_utils.VariableLengthBuffer
    )(mapping)
    for _ in range(2):
        with pytest.raises(deep_ep_utils.DeepEPBootstrapError, match="initialization failed"):
            if isinstance(wrapper, deep_ep_utils.VariableLengthLowLatencyBuffer):
                wrapper.reserve(4, 4096, 4)
            else:
                wrapper.reserve(4096, torch.bfloat16)
        assert wrapper.buffer is None
    native.assert_called_once()


def test_group_mismatch_reports_cause() -> None:
    with pytest.raises(RuntimeError, match="matching the TP group"):
        deep_ep_utils.get_deep_ep_group(SimpleNamespace(moe_tp_size=2, moe_ep_size=2, tp_size=4))


def _object_collective_worker(rank: int, store_path: str) -> None:
    """Exercise real Gloo staging and rank-consistent refusal under MetaInitMode."""
    from unittest.mock import patch

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    group = torch.distributed.group.WORLD
    mapping = SimpleNamespace(
        moe_tp_size=1, tp_size=2, moe_ep_size=2, moe_ep_rank=rank, tp_group_pg=group
    )
    try:
        with patch.object(deep_ep_utils, "mpi_disabled", return_value=True):
            with MetaInitMode():
                with deep_ep_utils.deep_ep_preflight(mapping):
                    pass
                # A local refusal must reach the peer before either can allocate.
                with pytest.raises(RuntimeError, match="unsupported on rank zero"):
                    with deep_ep_utils.deep_ep_preflight(mapping):
                        if rank == 0:
                            raise RuntimeError("unsupported on rank zero")

            def construct(pg, nvl, rdma, **kwargs):
                assert _get_current_dispatch_mode() is None
                values = [None] * 2
                torch.distributed.all_gather_object(values, (rank, b"ipc-or-nvshmem-id"), group=pg)
                assert values == [(0, b"ipc-or-nvshmem-id"), (1, b"ipc-or-nvshmem-id")]
                return SimpleNamespace(num_nvl_bytes=nvl, num_rdma_bytes=rdma)

            with patch.object(deep_ep_utils, "Buffer", construct, create=True):
                wrapper = deep_ep_utils._DeepEPBufferGroup(mapping)
                with MetaInitMode():
                    wrapper._create_buffer(1024, 2048)
                    assert torch.empty(1).is_meta  # The caller's mode is restored.
                assert wrapper.buffer.num_rdma_bytes == 2048
    finally:
        torch.distributed.destroy_process_group()


def test_object_collectives_under_meta_init(tmp_path) -> None:
    # CPU-only: two local Gloo workers cover object staging and cross-rank refusal.
    torch.multiprocessing.start_processes(
        _object_collective_worker,
        args=(str(tmp_path / "store"),),
        nprocs=2,
        start_method="fork",
        join=True,
    )


def test_failed_collective_does_not_rebuild_model(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints import memory_init

    build = Mock(side_effect=deep_ep_utils.DeepEPBootstrapError("collective failed"))
    monkeypatch.setattr(memory_init.AutoModelForCausalLM, "from_config", build)
    with pytest.raises(deep_ep_utils.DeepEPBootstrapError, match="collective failed"):
        memory_init.create_model_with_meta_tensors(SimpleNamespace())
    build.assert_called_once()


@pytest.mark.parametrize("low_latency", [False, True], ids=["normal", "low_latency"])
@pytest.mark.parametrize(
    "collect_abandoned_layer", [False, True], ids=["retain_cycle", "collect_cycle"]
)
def test_meta_rebuild_reuses_buffer_across_gc(
    monkeypatch, low_latency, collect_abandoned_layer
) -> None:
    """Different per-rank GC timing must not change which ranks recreate a native buffer."""
    from tensorrt_llm._torch.models.checkpoints import memory_init
    from tensorrt_llm._torch.models.modeling_utils import MetaInitException

    pool = deep_ep_utils.BufferPool()
    monkeypatch.setattr(deep_ep_utils, "buffer_pool", pool)
    allocations = 0

    class Wrapper:
        def __init__(self, mapping: object) -> None:
            nonlocal allocations
            allocations += 1

    monkeypatch.setattr(deep_ep_utils, "VariableLengthBuffer", Wrapper)
    monkeypatch.setattr(deep_ep_utils, "VariableLengthLowLatencyBuffer", Wrapper)
    get_buffer = pool.get_low_latency_buffer if low_latency else pool.get_buffer
    mapping = object()
    wrapper_ref: weakref.ReferenceType[object] | None = None

    def build_abandoned_layer() -> None:
        nonlocal wrapper_ref
        layer = SimpleNamespace()
        layer.scheduler = SimpleNamespace(moe=layer)
        layer.buffer = get_buffer(mapping)
        wrapper_ref = weakref.ref(layer.buffer)

    def build(config: object) -> object:
        if wrapper_ref is None:
            # Return before failing so the traceback cannot keep this layer alive.
            build_abandoned_layer()
            if collect_abandoned_layer:
                gc.collect()
            raise MetaInitException("a later layer requires ordinary initialization")
        return get_buffer(mapping)

    monkeypatch.setattr(memory_init.AutoModelForCausalLM, "from_config", build)
    enabled = gc.isenabled()
    gc.disable()
    try:
        model, _, used_meta = memory_init.create_model_with_meta_tensors(SimpleNamespace())
        assert not used_meta
        assert allocations == 1
        assert wrapper_ref is not None
        assert wrapper_ref() is model
    finally:
        if enabled:
            gc.enable()
        gc.collect()


def test_nested_buffer_pinning_releases_at_outer_exit(monkeypatch) -> None:
    pool = deep_ep_utils.BufferPool()

    class Wrapper:
        def __init__(self, mapping: object) -> None:
            pass

    monkeypatch.setattr(deep_ep_utils, "VariableLengthBuffer", Wrapper)
    mapping = object()
    with pool.pinned():
        with pool.pinned():
            wrapper = pool.get_buffer(mapping)
            ref = weakref.ref(wrapper)
            del wrapper
        assert ref() is not None
    assert ref() is None


@pytest.mark.parametrize("backend_name", ["normal", "low_latency"])
@pytest.mark.parametrize("sm,expected", [(80, False), (100, True)])
def test_deepep_platform_requires_compiled_architecture(
    monkeypatch, backend_name, sm, expected
) -> None:
    from tensorrt_llm._torch.moe.fused_moe.communication import deep_ep_low_latency

    backend = deep_ep_module if backend_name == "normal" else deep_ep_low_latency
    cls = backend.DeepEP if backend_name == "normal" else backend.DeepEPLowLatency
    monkeypatch.setattr(backend, "deep_ep_installed", True)
    monkeypatch.setattr(backend, "get_sm_version", lambda: sm, raising=False)
    monkeypatch.setattr(backend.MnnvlMemory, "supports_mnnvl", staticmethod(lambda: True))
    monkeypatch.setattr(backend.MnnvlMemory, "_is_pcie_nvl_sku", staticmethod(lambda _: False))
    monkeypatch.setattr(backend.torch.cuda, "current_device", lambda: 0)
    if backend_name == "low_latency":
        monkeypatch.setattr(backend, "is_sm_120f", lambda: False)
    assert cls.is_platform_supported() is expected
