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
"""CPU-only exception-safety tests for ItemHolderBase, CachedCudaEvent, and TemporaryCudaStream."""

import enum
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

_UTILS_PATH = Path(__file__).resolve().parent / "cuda_test_utils.py"


def _load_cuda_test_utils() -> Any:
    """Import cuda_test_utils, using scoped stub bindings only when cuda-bindings is absent."""
    try:
        import cuda.bindings.driver  # noqa: F401
        import cuda.bindings.runtime  # noqa: F401
    except ModuleNotFoundError:
        cuda_mod = types.ModuleType("cuda")
        bindings_mod = types.ModuleType("cuda.bindings")
        drv_mod = types.ModuleType("cuda.bindings.driver")
        cudart_mod = types.ModuleType("cuda.bindings.runtime")

        class _CUresult(enum.IntEnum):
            CUDA_SUCCESS = 0
            CUDA_ERROR_OUT_OF_MEMORY = 2
            CUDA_ERROR_NOT_READY = 600

        class _CUevent_flags:
            CU_EVENT_DISABLE_TIMING = 2

        class _CUstream_flags:
            CU_STREAM_NON_BLOCKING = 1

        drv_mod.CUresult = _CUresult
        drv_mod.CUevent = int
        drv_mod.CUevent_flags = _CUevent_flags
        drv_mod.CUstream_flags = _CUstream_flags
        drv_mod.CU_STREAM_WAIT_VALUE_COMPLETED = 0
        drv_mod.cuGetErrorString = lambda code: (_CUresult.CUDA_SUCCESS, f"err-{code}")
        drv_mod.cuEventCreate = lambda _flags: (_CUresult.CUDA_SUCCESS, 1)
        drv_mod.cuEventDestroy = lambda _ev: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuEventQuery = lambda _ev: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuEventSynchronize = lambda _ev: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuEventRecord = lambda _ev, _stream: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuStreamCreate = lambda _flags: (_CUresult.CUDA_SUCCESS, 1)
        drv_mod.cuStreamDestroy = lambda _stream: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuStreamWaitEvent = lambda _stream, _ev, _flags: (_CUresult.CUDA_SUCCESS,)
        drv_mod.cuStreamSynchronize = lambda _stream: (_CUresult.CUDA_SUCCESS,)

        cudart_mod.cudaError_t = types.SimpleNamespace(cudaSuccess=0)
        cudart_mod.cudaFree = lambda _ptr: (0,)

        cuda_mod.bindings = bindings_mod
        bindings_mod.driver = drv_mod
        bindings_mod.runtime = cudart_mod

        stub_modules = {
            "cuda": cuda_mod,
            "cuda.bindings": bindings_mod,
            "cuda.bindings.driver": drv_mod,
            "cuda.bindings.runtime": cudart_mod,
        }
        spec = importlib.util.spec_from_file_location("_cuda_test_utils_cpu", _UTILS_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, stub_modules):
            spec.loader.exec_module(module)
        return module

    if "cuda_test_utils" in sys.modules:
        return sys.modules["cuda_test_utils"]
    spec = importlib.util.spec_from_file_location("cuda_test_utils", _UTILS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cuda_test_utils"] = module
    spec.loader.exec_module(module)
    return module


cuda_test_utils = _load_cuda_test_utils()


class _FakePool(cuda_test_utils.SimplePool):
    def __init__(self, fail_get: bool = False) -> None:
        self._next_id = 1
        self._fail_get = fail_get
        super().__init__(self._create, lambda _x: None, init_size=0)

    def _create(self) -> int:
        val = self._next_id
        self._next_id += 1
        return val

    def get(self) -> int:
        if self._fail_get:
            raise RuntimeError("pool exhausted")
        return super().get()


@pytest.mark.cpu_only
class TestStreamPoolExceptionSafety(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_stream_pool = cuda_test_utils.CachedCudaStream._pool
        self._orig_event_pool = cuda_test_utils.CachedCudaEvent._pool

    def tearDown(self) -> None:
        cuda_test_utils.CachedCudaStream._pool = self._orig_stream_pool
        cuda_test_utils.CachedCudaEvent._pool = self._orig_event_pool

    def test_item_holder_base_init_failure_has_closed_state(self) -> None:
        pool = _FakePool(fail_get=True)
        cuda_test_utils.CachedCudaStream._pool = pool

        obj = cuda_test_utils.CachedCudaStream.__new__(cuda_test_utils.CachedCudaStream)
        with self.assertRaisesRegex(RuntimeError, "pool exhausted"):
            cuda_test_utils.ItemHolderBase.__init__(obj)

        self.assertTrue(obj.is_closed())
        obj.close()
        self.assertEqual(pool.outstanding_count, 0)

    def test_cached_cuda_event_init_failure_returns_event(self) -> None:
        pool = _FakePool()
        cuda_test_utils.CachedCudaEvent._pool = pool

        obj = cuda_test_utils.CachedCudaEvent.__new__(cuda_test_utils.CachedCudaEvent)
        with patch.object(
            cuda_test_utils.CachedCudaEvent, "_record", side_effect=RuntimeError("record failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "record failed"):
                obj.__init__(cuda_test_utils.CudaStream(1))

        # Verify explicit cleanup occurred in __init__, before obj.__del__ can run.
        self.assertTrue(obj.is_closed())
        self.assertEqual(pool.outstanding_count, 0)
        self.assertEqual(pool.cached_count, 1)

    def test_temp_stream_init_pool_get_failure_allows_clean_del(self) -> None:
        pool = _FakePool(fail_get=True)
        cuda_test_utils.CachedCudaStream._pool = pool

        obj = cuda_test_utils.TemporaryCudaStream.__new__(cuda_test_utils.TemporaryCudaStream)
        with self.assertRaisesRegex(RuntimeError, "pool exhausted"):
            obj.__init__([])

        self.assertTrue(obj.is_closed())
        obj.__del__()
        self.assertEqual(pool.outstanding_count, 0)

    def test_temp_stream_init_wait_events_failure_returns_stream(self) -> None:
        pool = _FakePool()
        cuda_test_utils.CachedCudaStream._pool = pool

        obj = cuda_test_utils.TemporaryCudaStream.__new__(cuda_test_utils.TemporaryCudaStream)
        with patch.object(
            cuda_test_utils.TemporaryCudaStream,
            "wait_events",
            side_effect=RuntimeError("wait failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "wait failed"):
                obj.__init__([])

        # Verify explicit cleanup occurred in __init__, before obj.__del__ can run.
        self.assertTrue(obj.is_closed())
        self.assertEqual(pool.outstanding_count, 0)
        self.assertEqual(pool.cached_count, 1)

    def test_temp_stream_exit_returns_stream_and_keeps_finish_event(self) -> None:
        stream_pool = _FakePool()
        event_pool = _FakePool()
        cuda_test_utils.CachedCudaStream._pool = stream_pool
        cuda_test_utils.CachedCudaEvent._pool = event_pool

        with patch.object(cuda_test_utils.CachedCudaEvent, "_record"):
            with cuda_test_utils.TemporaryCudaStream([]) as s:
                self.assertEqual(stream_pool.outstanding_count, 1)

        self.assertTrue(s.is_closed())
        self.assertEqual(stream_pool.outstanding_count, 0)
        self.assertEqual(stream_pool.cached_count, 1)
        ev = s.take_finish_event()
        self.assertFalse(ev.is_closed())
        ev.close()

    def test_temp_stream_exit_record_failure_still_returns_stream(self) -> None:
        pool = _FakePool()
        cuda_test_utils.CachedCudaStream._pool = pool

        with patch.object(
            cuda_test_utils.TemporaryCudaStream,
            "record_event",
            side_effect=RuntimeError("record failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "record failed"):
                with cuda_test_utils.TemporaryCudaStream([]) as s:
                    self.assertEqual(pool.outstanding_count, 1)

        self.assertTrue(s.is_closed())
        self.assertEqual(pool.outstanding_count, 0)
        self.assertEqual(pool.cached_count, 1)

    def test_temp_stream_exit_body_exception_returns_stream_without_record(self) -> None:
        pool = _FakePool()
        cuda_test_utils.CachedCudaStream._pool = pool

        with patch.object(cuda_test_utils.TemporaryCudaStream, "record_event") as mock_record:
            with self.assertRaisesRegex(RuntimeError, "body failed"):
                with cuda_test_utils.TemporaryCudaStream([]) as s:
                    raise RuntimeError("body failed")

        mock_record.assert_not_called()
        self.assertTrue(s.is_closed())
        self.assertEqual(pool.outstanding_count, 0)
        self.assertEqual(pool.cached_count, 1)


if __name__ == "__main__":
    unittest.main()
