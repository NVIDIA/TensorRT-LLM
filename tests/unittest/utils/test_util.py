# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import faulthandler
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

import tensorrt_llm._torch.hostfunc as hostfunc_mod

from . import util as util_mod
from .util import (DeviceSleepCtl, assert_no_cuda_sync, device_sleep,
                   force_ampere)


@force_ampere
@pytest.mark.parametrize(
    "cancel",
    [False, True],
)
def test_device_sleep(cancel: bool):
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    sleep_ctl = DeviceSleepCtl()
    sleep_time = 0.3

    start_event.record()
    device_sleep(sleep_time, ctl=sleep_ctl, spin_s=0.01)
    end_event.record()

    if cancel:
        sleep_ctl.cancel()
    end_event.synchronize()
    # NB: torch.cuda.Event.elapsed_time returns millis
    elapsed_time = start_event.elapsed_time(end_event) / 1000
    if cancel:
        assert elapsed_time < sleep_time
    else:
        assert elapsed_time >= sleep_time


@force_ampere
@pytest.mark.parametrize(
    "uut_syncs",
    [False, True],
)
def test_assert_no_cuda_sync(uut_syncs: bool):

    def _uut():
        if uut_syncs:
            torch.cuda.synchronize()

    ctx = pytest.raises(AssertionError, match="sync code should return quickly"
                        ) if uut_syncs else nullcontext()
    with ctx:
        with assert_no_cuda_sync(sync_timeout_s=0.2):
            _uut()


@force_ampere
def test_device_sleep_does_not_deadlock_while_holding_gil():
    """A GIL-holding CUDA stream sync must not deadlock with device_sleep."""
    unittest_dir = str(Path(__file__).resolve().parents[1])
    probe = textwrap.dedent(f"""
        import ctypes, sys, torch

        sys.path.insert(0, {unittest_dir!r})
        from utils.util import DeviceSleepCtl, device_sleep

        # PyDLL keeps the Python GIL held across the C call.
        cudart = ctypes.PyDLL("libcudart.so")
        cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        cudart.cudaStreamSynchronize.restype = ctypes.c_int

        stream = torch.cuda.Stream()
        ctl = DeviceSleepCtl()
        with torch.cuda.stream(stream):
            device_sleep(0.15, ctl=ctl, spin_s=0.01)
            err = cudart.cudaStreamSynchronize(ctypes.c_void_p(stream.cuda_stream))
        assert err == 0, f"cudaStreamSynchronize returned {{err}}"
    """)
    proc = subprocess.Popen([sys.executable, "-c", probe],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True)
    try:
        stdout, stderr = proc.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        pytest.fail("device_sleep deadlocked with GIL-holding CUDA stream sync")
    assert proc.returncode == 0, f"probe failed ({proc.returncode}): {stdout}\n{stderr}"


@force_ampere
def test_native_launch_sleep_hostfunc_rejects_cuda_graph_capture():
    """The C++ binding itself must reject a capturing stream and allow an ordinary stream."""
    # pyrefly: ignore [missing-attribute]
    launch_sleep_hostfunc = hostfunc_mod.bindings.launch_sleep_hostfunc
    capture_stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        with torch.cuda.graph(graph, stream=capture_stream):
            launch_sleep_hostfunc(capture_stream.cuda_stream, DeviceSleepCtl(),
                                  0.1, 0.01)

    ordinary_stream = torch.cuda.Stream()
    ctl = DeviceSleepCtl()
    launch_sleep_hostfunc(ordinary_stream.cuda_stream, ctl, 0.05, 0.01)
    ctl.cancel()
    ordinary_stream.synchronize()


@force_ampere
def test_launch_sleep_hostfunc_rejects_cuda_graph_capture(monkeypatch):
    """launch_sleep_hostfunc must reject CUDA graph capture before invoking bindings."""
    called = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        hostfunc_mod.bindings,
        "launch_sleep_hostfunc",
        lambda *args, **kwargs: called.append((args, kwargs)),
    )
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        hostfunc_mod.launch_sleep_hostfunc(DeviceSleepCtl(), 0.1)
    assert called == []


@force_ampere
@pytest.mark.parametrize(
    ("duration_s", "spin_s"),
    [
        (-0.1, 0.01),
        (float("nan"), 0.01),
        (float("inf"), 0.01),
        (1e20, 0.01),
        (0.1, 0.0),
        (0.1, -0.01),
        (0.1, float("nan")),
        (0.1, float("inf")),
        (0.1, 1e20),
    ],
)
def test_device_sleep_rejects_invalid_timings(duration_s: float, spin_s: float):
    """Non-finite or out-of-range sleep timings must raise before enqueueing."""
    with pytest.raises(ValueError):
        device_sleep(duration_s, ctl=DeviceSleepCtl(), spin_s=spin_s)


@force_ampere
def test_assert_no_cuda_sync_cleans_up_on_exception(monkeypatch):
    """Cleanup in assert_no_cuda_sync must run even when the guarded body raises."""
    orig_mode = torch.cuda.get_sync_debug_mode()
    cancelled_tracebacks = []
    orig_cancel = faulthandler.cancel_dump_traceback_later

    def _track_cancel():
        cancelled_tracebacks.append(1)
        orig_cancel()

    created_ctls = []
    orig_ctl_cls = DeviceSleepCtl

    def _track_ctl():
        ctl = orig_ctl_cls()
        created_ctls.append(ctl)
        return ctl

    synced_events = []
    orig_sync = torch.cuda.Event.synchronize

    def _track_sync(self):
        synced_events.append(self)
        return orig_sync(self)

    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later",
                        _track_cancel)
    monkeypatch.setattr(util_mod, "DeviceSleepCtl", _track_ctl)
    monkeypatch.setattr(torch.cuda.Event, "synchronize", _track_sync)

    with pytest.raises(ValueError, match="boom"):
        with assert_no_cuda_sync(sync_timeout_s=0.5):
            raise ValueError("boom")

    assert torch.cuda.get_sync_debug_mode() == orig_mode
    assert len(cancelled_tracebacks) == 1
    assert len(created_ctls) == 1 and created_ctls[0].cancellation_requested
    assert len(synced_events) == 1
