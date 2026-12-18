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
"""atrium/mover/streams.py: with TRTLLM_ATRIUM_OWN_STREAMS=1 every stream atrium makes is a CUDA stream of its own
(cudaStreamCreateWithPriority, non-blocking, wrapped in ExternalStream); off (the default) a PyTorch pooled stream as
before. Stand-ins for torch and the CUDA runtime record what was asked."""
import contextlib
import types

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import streams as M


class _Torch:
    def __init__(self):
        self.asked = []

        def stream(device=None, priority=None, _a=self.asked):
            _a.append(("pool", device, priority))
            return types.SimpleNamespace(cuda_stream=1000 + len(_a))

        def external(handle, device=None, _a=self.asked):
            _a.append(("external", handle, device))
            return types.SimpleNamespace(cuda_stream=handle)

        self.cuda = types.SimpleNamespace(Stream=stream, ExternalStream=external,
                                          device=lambda d: contextlib.nullcontext())


class _Cudart:
    cudaStreamNonBlocking = 1
    cudaError_t = types.SimpleNamespace(cudaSuccess=0)

    def __init__(self):
        self.made = []

    def cudaStreamCreateWithPriority(self, flags, priority):
        self.made.append((flags, priority))
        return 0, 7000 + len(self.made)


def test_off_a_pooled_stream_as_before(monkeypatch):
    monkeypatch.delenv("TRTLLM_ATRIUM_OWN_STREAMS", raising=False)
    t, rt = _Torch(), _Cudart()
    assert M.make_stream(3, torch_mod=t, cudart=rt).cuda_stream == 1001
    M.make_stream(3, -5, torch_mod=t, cudart=rt)
    assert t.asked == [("pool", 3, None), ("pool", 3, -5)] and rt.made == []


def test_on_a_cuda_stream_of_its_own_at_the_priority_asked(monkeypatch):
    monkeypatch.setenv("TRTLLM_ATRIUM_OWN_STREAMS", "1")
    t, rt = _Torch(), _Cudart()
    a = M.make_stream(2, torch_mod=t, cudart=rt)
    b = M.make_stream(2, -5, torch_mod=t, cudart=rt)
    assert rt.made == [(1, 0), (1, -5)]  # non-blocking; the default priority, then the one asked
    assert (a.cuda_stream, b.cuda_stream) == (7001, 7002) and t.asked == [("external", 7001, 2), ("external", 7002, 2)]
    assert all(h in (7001, 7002) for _, h in M._MADE[-2:])  # kept for the process's lifetime


def test_a_failed_create_is_an_error(monkeypatch):
    monkeypatch.setenv("TRTLLM_ATRIUM_OWN_STREAMS", "1")
    rt = _Cudart()
    rt.cudaStreamCreateWithPriority = lambda f, p: (2, None)
    with pytest.raises(RuntimeError):
        M.make_stream(0, torch_mod=_Torch(), cudart=rt)


def test_the_copy_pacer_and_the_backend_make_their_streams_here():
    import inspect

    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import backend
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import pacer

    assert "make_stream(self.device, torch_mod=torch_mod)" in inspect.getsource(pacer.CopyPacer.__init__)
    src = inspect.getsource(backend.KvcmBackend.__init__)
    assert "torch.cuda.Stream(" not in src.replace("torch.cuda.Stream.priority_range", "")
