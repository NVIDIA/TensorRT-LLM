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
"""Unit tests for the Mooncake store connector on an NVLink pool, and the GPU lend.

Runs without Mooncake and without a GPU: the store handle, the native bridge,
the fabric allocator and the device memory readings are in-process fakes.
"""

import contextlib
import ctypes
import dataclasses
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import gpu_lend as gpu_lend_module
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import nvlink
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import (
    MooncakeStoreConnectorConfig,
)
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.gpu_lend import (
    GpuLend,
    GpuLendPlan,
    gpu_lend_bytes,
)

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30
TOKENS_PER_BLOCK = 4


# ---- client config ----


def nvlink_config(**fields):
    base = dict(
        master_server_address="10.0.0.1:50051",
        protocol="nvlink",
        device_name="mlx5_0",
        global_segment_size=0,
        stage_through_host=True,
        model_key="m",
    )
    base.update(fields)
    return MooncakeStoreConnectorConfig(**base)


def test_nvlink_pool_copies_directly_and_mounts_no_segment():
    config = nvlink_config().for_nvlink_pool()
    assert config.uses_nvlink
    assert (config.stage_through_host, config.device_name) == (False, "")
    with pytest.raises(ValueError, match="cannot mount EGM"):
        nvlink_config(global_segment_size=GIB).for_nvlink_pool()
    rdma = nvlink_config(protocol="rdma", global_segment_size=GIB)
    assert rdma.for_nvlink_pool() is rdma and not rdma.uses_nvlink


# ---- GPU lend ----


PLAN = GpuLendPlan(
    size=112 * GIB, min_size=64 * GIB, reserve=8 * GIB, margin=2 * GIB, bridge_path="/b.so"
)


@pytest.mark.parametrize(
    ("plan", "free", "expected"),
    [
        # Room for the target with reserve and margin.
        (PLAN, 200 * GIB, 112 * GIB),
        # Shrinks to keep reserve and margin, in whole GiB.
        (PLAN, 120 * GIB + GIB // 2, 110 * GIB),
        # Never below the floor; the margin is best effort there.
        (PLAN, 72 * GIB, 64 * GIB),
        # A target equal to its floor never shrinks.
        (dataclasses.replace(PLAN, size=64 * GIB), 80 * GIB, 64 * GIB),
    ],
)
def test_gpu_lend_bytes(plan, free, expected):
    assert gpu_lend_bytes(plan, free) == expected


def test_gpu_lend_refuses_to_break_the_reserve():
    with pytest.raises(RuntimeError, match="reserve"):
        gpu_lend_bytes(PLAN, 71 * GIB)


class LendStore:
    def __init__(self, events, status=0):
        self.events, self.status = events, status

    def setup(self, *args):
        self.events.append(("setup", args[2], args[3], args[4]))
        return self.status

    def _get_pyclient_capsule(self):
        return "capsule"

    def close(self):
        self.events.append(("store_close",))
        return 0


class Bridge:
    def __init__(self, events, mount_status=0, retire_status=0):
        self.events = events
        self.mount_status, self.retire_status = mount_status, retire_status

    def gpu_lend_mount(self, capsule, pointer, size, protocol, high, low, error, length):
        self.events.append(("mount", capsule, pointer, size, protocol))
        high._obj.value, low._obj.value = 7, 9
        return self.mount_status

    def gpu_lend_endpoint(self, capsule, endpoint, length, error, error_length):
        endpoint.value = b"10.0.0.2:15000"
        return 0

    def gpu_lend_retire(self, capsule, high, low, error, length):
        self.events.append(("retire", high, low))
        return self.retire_status


class Buffer:
    def __init__(self, events, size, device):
        self.events, self.pointer = events, 0x7000_0000
        events.append(("alloc", size, device))

    def free(self):
        self.events.append(("free",))
        self.pointer = 0


def make_lend(events, *, free=(200 * GIB, 100 * GIB), bridge=None, store_status=0):
    readings = iter(free)
    return GpuLend(
        PLAN,
        master="10.0.0.1:50051",
        metadata_server="P2PHANDSHAKE",
        hostname="10.0.0.2",
        device=3,
        rank=5,
        store_factory=lambda: LendStore(events, store_status),
        bridge_loader=lambda path, store: bridge or Bridge(events),
        allocate=lambda size, device, path: Buffer(events, size, device),
        mem_get_info=lambda device: (next(readings), 0),
        synchronize=lambda device: None,
    )


def test_gpu_lend_mounts_a_fabric_buffer_and_retires_it_before_freeing():
    events = []
    lend = make_lend(events)
    lend.mount()
    assert events[0] == ("setup", 0, 0, "nvlink")
    assert ("alloc", 112 * GIB, 3) in events
    assert ("mount", "capsule", 0x7000_0000, 112 * GIB, b"nvlink") in events
    assert lend.identity == (7, 9) and lend.endpoint == "10.0.0.2:15000"
    events.clear()
    assert lend.close()
    assert events == [("retire", 7, 9), ("free",), ("store_close",)]
    assert lend.close()


def test_gpu_lend_that_breaks_the_reserve_after_mounting_is_retired():
    events = []
    lend = make_lend(events, free=(200 * GIB, 4 * GIB))
    with pytest.raises(RuntimeError, match="below the 8.0 GiB reserve"):
        lend.mount()
    assert events[-3:] == [("retire", 7, 9), ("free",), ("store_close",)]


def test_gpu_lend_keeps_the_buffer_when_retiring_fails():
    events = []
    lend = make_lend(events, bridge=Bridge(events, retire_status=-2))
    lend.mount()
    assert not lend.close()
    assert ("free",) not in events and ("store_close",) not in events


def test_gpu_lend_failed_mount_releases_the_buffer_and_client():
    events = []
    lend = make_lend(events, bridge=Bridge(events, mount_status=-2))
    with pytest.raises(RuntimeError, match="mounting"):
        lend.mount()
    assert events[-2:] == [("free",), ("store_close",)]
    assert not any(event[0] == "retire" for event in events)


def test_gpu_lend_failed_setup_closes_the_client():
    events = []
    with pytest.raises(RuntimeError, match="setup failed"):
        make_lend(events, store_status=-1).mount()
    assert events[-1] == ("store_close",)


class _ThisModuleStore:
    """A store whose type is defined in this file, so this file is its "library"."""


def test_bridge_record_must_name_the_loaded_store_library(tmp_path):
    store = _ThisModuleStore()
    bridge = tmp_path / "bridge.so"
    bridge.write_bytes(b"")
    with pytest.raises(RuntimeError, match="is missing"):
        gpu_lend_module.load_bridge(str(bridge), store)
    library = os.path.realpath(__file__)
    record = tmp_path / ("bridge.so" + gpu_lend_module.STORE_RECORD_SUFFIX)
    record.write_text(f"{'0' * 64}  {library}\n")
    with pytest.raises(RuntimeError, match="was built for"):
        gpu_lend_module.load_bridge(str(bridge), store)
    with open(library, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    record.write_text(f"{digest}  {library}\n")
    # The record matches, so the bridge itself is loaded (an empty file is no library).
    with pytest.raises(OSError):
        gpu_lend_module.load_bridge(str(bridge), store)


# ---- worker on an NVLink pool (needs the full package) ----


class FakeStore:
    def __init__(self, *, grouped=True):
        self.objects = set()
        self.registered = []
        self.get_calls = []
        self.grouped = grouped

    def register_buffer(self, address, size):
        self.registered.append((address, size))
        return 0

    def unregister_buffer(self, address):
        return 0

    def batch_is_exist(self, keys):
        return [1 if key in self.objects else 0 for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, *_args, **_kwargs):
        self.objects.update(keys)
        return [sum(size) for size in sizes]

    def batch_get_into_multi_buffers(self, keys, addresses, sizes, *grouped):
        if grouped and not self.grouped:
            raise TypeError("incompatible function arguments")
        self.get_calls.append((list(keys), grouped))
        return [sum(size) if key in self.objects else -1 for key, size in zip(keys, sizes)]

    def close(self):
        pass


@pytest.fixture
def nvlink_pool(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text(
        json.dumps(
            {
                "master_server_address": "127.0.0.1:50051",
                "protocol": "nvlink",
                "global_segment_size": 0,
                "stage_through_host": True,
                "model_key": "test-model",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    # Restored after the test: the worker latches the NVLink environment.
    for name in (*nvlink._ENV_SET, *nvlink._ENV_POP):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(nvlink, "_STATE", {"clients": 0})
    return path


def make_layout(num_slots=8, page_codec=None):
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
        KvCacheBufferRef,
        KvCacheLayerGroupLayout,
        KvCacheLayout,
        KvCacheRegion,
    )

    region = KvCacheRegion(
        base=0x1000,
        size=64,
        stride=64,
        num_slots=num_slots,
        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
    )
    group = KvCacheLayerGroupLayout(
        layer_group_id=0, layer_ids=(0,), window_size=None, regions=(region,)
    )
    return KvCacheLayout(tokens_per_block=TOKENS_PER_BLOCK, groups=(group,), page_codec=page_codec)


def llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


@contextlib.contextmanager
def make_worker(store, monkeypatch, layout=None):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

    opened = []
    monkeypatch.setattr(
        worker_module, "_open_store", lambda config: opened.append(config) or (store, "10.0.0.1")
    )
    monkeypatch.setattr(worker_module, "validate_node_budget", lambda _config, **_kwargs: None)
    worker = worker_module.MooncakeStoreConnectorWorker(llm_args())
    try:
        if layout is not None:
            worker.register_kv_cache_layout(layout)
        yield worker, opened
    finally:
        worker.shutdown()
        worker_module._LOCAL_WORKER = None
        worker_module._LOCAL_WORKER_READY.clear()


def bind_one_load(worker, store, block_hash):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
        PageTransfer,
        RequestTransfers,
    )

    store.objects.add(worker._namespaces[0].key(block_hash))
    worker.bind_allocation_fence(lambda request_ids: None)
    worker.bind_connector_meta(
        SimpleNamespace(loads=[RequestTransfers(7, [PageTransfer(block_hash, 0, 1)])], saves=[])
    )


def test_worker_on_an_nvlink_pool_registers_nothing_and_groups_loads(nvlink_pool, monkeypatch):
    store = FakeStore()
    with make_worker(store, monkeypatch) as (worker, opened):
        (config,) = opened
        assert config.protocol == "nvlink" and not config.stage_through_host
        assert os.environ["MC_MS_AUTO_DISC"] == "0"
        assert os.environ["MC_ENABLE_PARALLEL_REG_MR"] == "0"
        assert not worker.wants_private_loop_stream
        worker.register_kv_cache_layout(make_layout())
        assert store.registered == [] and worker._load_staging is None
        assert worker.wants_private_loop_stream
        bind_one_load(worker, store, b"\x01" * 16)
        worker.start_load_kv(None)
    assert [grouped for _, grouped in store.get_calls] == [(True,)]


def test_worker_falls_back_to_page_by_page_loads(nvlink_pool, monkeypatch):
    store = FakeStore(grouped=False)
    with make_worker(store, monkeypatch, layout=make_layout()) as (worker, _):
        bind_one_load(worker, store, b"\x02" * 16)
        worker.start_load_kv(None)
        assert not worker._grouped_loads
    assert [grouped for _, grouped in store.get_calls] == [()]


def test_worker_on_an_nvlink_pool_refuses_a_cold_page_codec(nvlink_pool, monkeypatch):
    with make_worker(FakeStore(), monkeypatch) as (worker, _):
        with pytest.raises(ValueError, match="cold-page codec"):
            worker.register_kv_cache_layout(make_layout(page_codec=object()))


def test_worker_on_an_nvlink_pool_refuses_its_own_segment(nvlink_pool, monkeypatch):
    raw = json.loads(nvlink_pool.read_text())
    nvlink_pool.write_text(json.dumps({**raw, "global_segment_size": "16GiB"}))
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

    with pytest.raises(ValueError, match="cannot mount EGM"):
        worker_module.MooncakeStoreConnectorWorker(llm_args())


def test_executor_loop_stream_follows_the_connector(monkeypatch):
    """The private loop stream is taken only when the connector worker asks for it."""
    import torch

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    entered = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(wait_stream=entered.append)
    )
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda: SimpleNamespace(wait_stream=lambda other: entered.append("loop_waits")),
    )
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    executor = SimpleNamespace(kv_connector_manager=None)
    with PyExecutor._private_loop_stream_scope(executor):
        pass
    assert entered == []
    worker = SimpleNamespace(wants_private_loop_stream=True)
    executor = SimpleNamespace(kv_connector_manager=SimpleNamespace(worker=worker))
    with PyExecutor._private_loop_stream_scope(executor):
        pass
    assert entered[0] == "loop_waits" and len(entered) == 2


def test_ctypes_by_reference_exposes_the_target():
    """The bridge fakes above write through `byref(...)._obj`, as ctypes allows."""
    value = ctypes.c_uint64()
    ctypes.byref(value)._obj.value = 3
    assert value.value == 3
