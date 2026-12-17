# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for independent-process tensor exports."""

import base64
import gc
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torch.multiprocessing import get_sharing_strategy

from tensorrt_llm._torch.pyexecutor.llm_request import PyResult
from tensorrt_llm._torch.shared_tensor import (
    SharedTensorContainer,
    _SharedTensorRebuildMethodRegistry,
)
from tensorrt_llm.inputs.multimodal import MultimodalParams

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


@pytest.mark.parametrize("shape", [(3, 1, 7), (1, 1), (0,), (3, 1, 0)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_inline_roundtrip(shape, dtype):
    source = (torch.arange(torch.Size(shape).numel(), dtype=dtype) - 3).reshape(shape)
    exported = SharedTensorContainer.from_tensor(source, inline=True).dump_to_dict()
    assert exported["method_key"] == _SharedTensorRebuildMethodRegistry.REBUILD_INLINE
    assert exported["dtype"] == str(dtype)
    assert exported["tensor_size"] == list(shape)
    exported = json.loads(json.dumps(exported))
    restored = SharedTensorContainer.from_dict(exported).get_local_view()
    assert restored.device.type == "cpu"
    assert restored.dtype == dtype
    assert torch.equal(restored, source)


def test_inline_rejects_empty_data_for_nonempty_shape():
    exported = SharedTensorContainer.from_tensor(
        torch.ones(3, 1, 5, dtype=torch.int32), inline=True
    ).dump_to_dict()
    exported["data"] = ""
    with pytest.raises(ValueError, match="no data"):
        SharedTensorContainer.from_dict(exported).get_local_view()


def test_inline_export_of_non_contiguous_view():
    source = torch.arange(5, dtype=torch.int32).view(1, 1, 5).expand(3, 1, 5)
    exported = SharedTensorContainer.from_tensor(source, inline=True).dump_to_dict()
    restored = SharedTensorContainer.from_dict(exported).get_local_view()
    assert torch.equal(restored, source)
    restored.add_(1)
    assert torch.equal(source[0, 0], torch.arange(5, dtype=torch.int32))


def test_inline_rebuilds_in_independent_process(tmp_path):
    source = torch.arange(12, dtype=torch.int32).reshape(3, 1, 4) - 5
    exported = SharedTensorContainer.from_tensor(source, inline=True).dump_to_dict()
    script = """
import json, sys
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
tensor = SharedTensorContainer.from_dict(json.load(sys.stdin)).get_local_view()
print(json.dumps([str(tensor.dtype), tensor.tolist()]))
"""
    # Run outside the checkout so the child imports the installed package.
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(exported),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == [str(source.dtype), source.tolist()]


def test_release_inline_export_is_noop(monkeypatch):
    exported = SharedTensorContainer.from_tensor(torch.ones(3, 1, 4), inline=True).dump_to_dict()
    before = dict(exported)
    rebuilt = []
    with monkeypatch.context() as m:
        m.setattr(SharedTensorContainer, "get_local_view", lambda self: rebuilt.append(self))
        SharedTensorContainer.release_dict(exported)
        SharedTensorContainer.release_dict(exported)
    assert rebuilt == []
    assert exported == before
    torch.testing.assert_close(
        SharedTensorContainer.from_dict(exported).get_local_view(), torch.ones(3, 1, 4)
    )


def test_multimodal_params_rebuilds_inline_mrope_config():
    ids = torch.arange(15, dtype=torch.int64).reshape(3, 1, 5)
    deltas = torch.tensor([[-2]], dtype=torch.int64)
    params = MultimodalParams(
        multimodal_data={
            "mrope_config": {
                "mrope_position_ids": SharedTensorContainer.from_tensor(
                    ids, inline=True
                ).dump_to_dict(),
                "mrope_position_deltas": SharedTensorContainer.from_tensor(
                    deltas, inline=True
                ).dump_to_dict(),
            }
        }
    )
    params.to_tensor("multimodal_data")
    mrope_config = params.multimodal_data["mrope_config"]
    assert torch.equal(mrope_config["mrope_position_ids"], ids)
    assert torch.equal(mrope_config["mrope_position_deltas"], deltas)


@pytest.mark.parametrize("inline", [False, True])
def test_set_mrope_position_method(inline):
    ids = torch.arange(6, dtype=torch.int32).reshape(3, 1, 2)
    deltas = torch.tensor([[4]], dtype=torch.int32)
    result = PyResult(prompt_len=2, max_new_tokens=1)
    result.set_mrope_position(ids, deltas, inline=inline)
    handles = (result.mrope_position_ids_handle, result.mrope_position_deltas_handle)
    expected_key = (
        _SharedTensorRebuildMethodRegistry.REBUILD_INLINE
        if inline
        else _SharedTensorRebuildMethodRegistry.REBUILD_CPU
    )
    for handle, tensor in zip(handles, (ids, deltas)):
        assert handle["method_key"] == expected_key
        assert torch.equal(SharedTensorContainer.from_dict(handle).get_local_view(), tensor)
