# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for independent-process tensor exports."""

import base64
import gc
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch.multiprocessing import get_sharing_strategy, reductions

from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm._torch.shared_tensor.shared_tensor import (
    _LocalTensorStore,
    _SharedTensorRebuildMethodRegistry,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("shape", [(8,), (0,), (3, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_filename_roundtrip_preserves_storage_views(shape, dtype):
    source = torch.arange(torch.Size(shape).numel(), dtype=dtype).reshape(shape)
    if source.ndim == 2:
        source = source.T
    strategy = get_sharing_strategy()
    exported = SharedTensorContainer.from_tensor(source).dump_to_dict()
    restored = SharedTensorContainer.from_dict(exported).get_local_view()
    torch.testing.assert_close(restored, source)
    assert restored.stride() == source.stride()
    assert get_sharing_strategy() == strategy


def test_concurrent_filename_exports_do_not_change_global_strategy(monkeypatch):
    strategy = get_sharing_strategy()
    barrier = threading.Barrier(3, timeout=5)
    original = torch.storage.TypedStorage._share_filename_cpu_

    def share(storage):
        assert get_sharing_strategy() == strategy
        barrier.wait()
        result = original(storage)
        barrier.wait()
        return result

    monkeypatch.setattr(torch.storage.TypedStorage, "_share_filename_cpu_", share)

    def export(value):
        source = torch.full((1024,), value)
        return SharedTensorContainer.from_tensor(source).dump_to_dict()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(export, value) for value in (1, 2)]
        barrier.wait()
        assert get_sharing_strategy() == strategy
        barrier.wait()
        exports = [future.result(timeout=5) for future in futures]
    for value, exported in zip((1, 2), exports):
        restored = SharedTensorContainer.from_dict(exported).get_local_view()
        torch.testing.assert_close(restored, torch.full((1024,), value))


def test_export_failure_does_not_change_global_strategy(monkeypatch):
    strategy = get_sharing_strategy()

    def fail(*args):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(SharedTensorContainer, "cpu_handle_to_dict", fail)
    with pytest.raises(RuntimeError, match="serialization failed"):
        SharedTensorContainer.from_tensor(torch.ones(8)).dump_to_dict()
    assert get_sharing_strategy() == strategy


def test_release_unconsumed_export_reclaims_shared_memory():
    exported = SharedTensorContainer.from_tensor(torch.ones(1024 * 1024)).dump_to_dict()
    path = Path("/dev/shm") / base64.b64decode(exported["storage_handle"]).decode().lstrip("/")
    assert path.exists()
    gc.collect()
    assert path.exists()
    SharedTensorContainer.release_dict(exported)
    gc.collect()
    assert not path.exists()


def test_release_cuda_export_does_not_reopen_producer_ipc(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.UntypedStorage,
        "_release_ipc_counter",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    SharedTensorContainer.release_dict(
        {
            "method_key": 1,
            "ref_counter_handle": base64.b64encode(b"counter"),
            "ref_counter_offset": 2,
            "storage_device": 0,
        }
    )
    assert calls == [((b"counter", 2), {"device": 0})]


def test_failed_local_decode_returns_token(monkeypatch):
    output = PipelineOutput(video=torch.ones(1))
    output.to_handle(local=True)
    token = output.video["local_token"]
    released = []
    pop = _LocalTensorStore.pop

    def record_pop(key):
        released.append(key)
        return pop(key)

    def fail(info):
        raise MemoryError("decode")

    monkeypatch.setattr(_LocalTensorStore, "pop", record_pop)
    monkeypatch.setattr(SharedTensorContainer, "from_dict", fail)
    with pytest.raises(MemoryError, match="decode"):
        output.to_tensor()
    output.release_handles()
    assert released == [token]
    assert token not in _LocalTensorStore._store


@pytest.mark.parametrize("before_open", [True, False])
def test_failed_cpu_view_consumes_filename_once(monkeypatch, before_open):
    output = PipelineOutput(video=torch.ones(8))
    output.to_handle()
    path = Path("/dev/shm") / base64.b64decode(output.video["storage_handle"]).decode().lstrip("/")
    open_storage = reductions.rebuild_storage_filename
    attempts = []

    def storage(*args):
        attempts.append(1)
        if before_open and len(attempts) == 1:
            raise MemoryError("open")
        return open_storage(*args)

    monkeypatch.setattr(reductions, "rebuild_storage_filename", storage)
    if not before_open:
        del output.video["tensor_stride"]
    with pytest.raises((KeyError, ValueError)):
        output.to_tensor()
    output.release_handles()
    gc.collect()
    assert len(attempts) == (2 if before_open else 1)
    assert not path.exists()


@pytest.mark.parametrize("stage", ["open_failure", "cache_hit", "cache_miss"])
def test_cuda_view_failure_consumes_export_once(monkeypatch, stage):
    info = dict(
        method_key=_SharedTensorRebuildMethodRegistry.REBUILD_CUDA,
        tensor_size=[1],
        tensor_stride=[1],
        tensor_offset=0,
        dtype="torch.float32",
        storage_device=0,
        storage_handle="YQ==",
        storage_size_bytes=4,
        storage_offset_bytes=0,
        requires_grad=False,
        ref_counter_handle="Yg==",
        ref_counter_offset=0,
        event_handle="",
        event_sync_required=False,
    )
    output = PipelineOutput(video=info)
    storage = torch.UntypedStorage(4)
    ownership = []

    def open_storage(*args):
        if stage == "open_failure":
            raise RuntimeError("open")
        ownership.append("acquired")
        return storage

    def fail_view(*args):
        raise RuntimeError("view")

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: None)
    monkeypatch.setattr(reductions, "shared_cache", {})
    monkeypatch.setattr(
        reductions, "storage_from_cache", lambda *args: storage if stage == "cache_hit" else None
    )
    monkeypatch.setattr(torch.storage.TypedStorage, "_new_shared_cuda", open_storage)
    monkeypatch.setattr(
        torch.storage.TypedStorage,
        "_release_ipc_counter",
        lambda *args, **kwargs: ownership.append("cache_hit"),
    )
    monkeypatch.setattr(
        torch.UntypedStorage,
        "_release_ipc_counter",
        lambda *args, **kwargs: ownership.append("rollback"),
    )
    monkeypatch.setattr(torch._utils, "_rebuild_tensor", fail_view)
    with pytest.raises(RuntimeError, match="open|view"):
        output.to_tensor()
    output.release_handles()
    assert ownership == [
        {"open_failure": "rollback", "cache_hit": "cache_hit", "cache_miss": "acquired"}[stage]
    ]


def test_unreachable_cpu_storage_preserves_open_error(monkeypatch, caplog):
    output = PipelineOutput(video=torch.ones(8))
    output.to_handle()
    exported = output.video
    errors = []

    def unavailable(*args):
        errors.append(RuntimeError(f"open attempt {len(errors) + 1}"))
        raise errors[-1]

    with monkeypatch.context() as patch:
        patch.setattr(reductions, "rebuild_storage_filename", unavailable)
        with pytest.raises(ValueError, match="open attempt 1"):
            output.to_tensor()
        output.release_handles()
    assert len(errors) == 2
    assert "Could not release unconsumed video handle" in caplog.text
    SharedTensorContainer.release_dict(exported)
