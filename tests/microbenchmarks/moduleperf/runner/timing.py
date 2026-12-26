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

"""Callable-first CUDA timing implementation.

``time_callable`` knows nothing about MoE, attention, modules, or forward
signatures.  Adapters return a zero-argument callable; this file times exactly
that callable in eager mode or in an unrolled CUDA graph.
"""

from __future__ import annotations

import ctypes
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_TIMED_RANGE_NAME = "moduleperf_timed_call"


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("moduleperf timing requires torch and a CUDA device") from exc
    return torch


def _sync(torch: Any) -> None:
    torch.cuda.synchronize()


def _resolve_device(torch: Any, device: Optional[Any]) -> Any:
    if device is not None:
        return torch.device(device)
    if not torch.cuda.is_available():
        raise RuntimeError("moduleperf timing requires a CUDA device")
    return torch.device("cuda", torch.cuda.current_device())


def _device_index(torch: Any, device: Any) -> int:
    index = getattr(device, "index", None)
    if index is not None:
        return int(index)
    return int(torch.cuda.current_device())


def _gpu_clock_lock_class() -> Any:
    """Import the integration-test clock lock without modifying that harness."""
    try:
        from defs.perf.gpu_clock_lock import GPUClockLock  # type: ignore

        return GPUClockLock
    except ImportError:
        integration_dir = Path(__file__).resolve().parents[3] / "integration"
        if not integration_dir.exists():
            raise RuntimeError("lock_clock=true requires tests/integration/defs GPUClockLock")
        inserted = False
        if str(integration_dir) not in sys.path:
            sys.path.insert(0, str(integration_dir))
            inserted = True
        try:
            from defs.perf.gpu_clock_lock import GPUClockLock  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"lock_clock=true requested but GPUClockLock is unavailable: {exc}"
            ) from exc
        finally:
            if inserted:
                try:
                    sys.path.remove(str(integration_dir))
                except ValueError:
                    pass
        return GPUClockLock


def _verify_clock_lock(lock: Any) -> Tuple[bool, str]:
    """Verify application clocks through NVML after the lock context starts."""
    try:
        target = lock.get_target_gpu_clocks()
    except Exception as exc:
        return False, f"target_clock_query_failed:{type(exc).__name__}:{exc}"
    if not target:
        return False, "target_clocks_unavailable"
    target_sm, target_mem = (int(target[0]), int(target[1]))
    try:
        import pynvml  # type: ignore
    except ImportError as exc:
        return False, f"pynvml_unavailable:{exc}"
    try:
        gpu_ids = [int(part) for part in str(lock.get_gpu_id()).split(",")]
    except Exception as exc:
        return False, f"gpu_id_parse_failed:{exc}"

    mismatches = []
    for gpu_index in gpu_ids:
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            actual_sm = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_SM))
            actual_mem = int(pynvml.nvmlDeviceGetApplicationsClock(handle, pynvml.NVML_CLOCK_MEM))
        except Exception as exc:
            return False, f"nvml_clock_verify_failed:gpu{gpu_index}:{type(exc).__name__}:{exc}"
        if (actual_sm, actual_mem) != (target_sm, target_mem):
            mismatches.append(
                f"gpu{gpu_index}:sm={actual_sm}/{target_sm},mem={actual_mem}/{target_mem}"
            )
    if mismatches:
        return False, "application_clocks_not_at_target:" + ";".join(mismatches)
    return True, "verified"


@contextmanager
def _clock_lock_context(torch: Any, device: Any, enabled: bool, status: Dict[str, str]):
    """Apply a requested clock lock, or fail the candidate before measurement."""
    if not enabled:
        status["value"] = "not_requested"
        yield
        return
    lock_class = _gpu_clock_lock_class()
    gpu_id = str(_device_index(torch, device))
    try:
        lock = lock_class(gpu_id=gpu_id, interval_ms=100.0, enable_clock_locking=True)
    except Exception as exc:
        raise RuntimeError(
            f"lock_clock=true requested but clock locking is unavailable: {exc}"
        ) from exc
    status["value"] = "verifying"
    try:
        with lock:
            verified, detail = _verify_clock_lock(lock)
            if not verified:
                raise RuntimeError(
                    "lock_clock=true requested but the GPU clock lock was not verified: " + detail
                )
            status["value"] = "locked"
            yield
    finally:
        try:
            lock.teardown()
        except Exception as exc:
            status["value"] = "locked_teardown_warning"
            print(f"[warn] moduleperf clock-lock teardown failed: {exc}", flush=True)


def _l2_flush_buffer(torch: Any, device: Any) -> Any:
    """Allocate a 2x-L2 int32 buffer used to clear L2 between iterations."""
    properties = torch.cuda.get_device_properties(device)
    flush_elems = max(1, (int(properties.L2_cache_size) * 2) // 4)
    return torch.empty(flush_elems, dtype=torch.int32, device=device)


class _NsysProfiler:
    """Small cudaProfilerApi wrapper used only when explicitly requested."""

    def __init__(self, torch: Any, enabled: bool):
        self._torch = torch
        self._enabled = bool(enabled)

    def start(self) -> None:
        if self._enabled:
            self._torch.cuda.profiler.start()

    def stop(self) -> None:
        if self._enabled:
            self._torch.cuda.profiler.stop()


@contextmanager
def _measured_range(torch: Any, enabled: bool):
    """Emit one NVTX range around exactly the measured callable invocation."""
    if not enabled:
        yield
        return
    torch.cuda.nvtx.range_push(_TIMED_RANGE_NAME)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def _kernel_times_to_summary_list(kernel_times: Dict[str, List[float]]) -> List[Dict[str, Any]]:
    """Convert ``{name: [times_ms]}`` to the raw-result kernel summary shape."""
    out = [
        {"name": name, "count": len(times), "_times": list(times)}
        for name, times in kernel_times.items()
    ]
    out.sort(
        key=lambda entry: (sum(entry["_times"]) / len(entry["_times"])) if entry["_times"] else 0.0,
        reverse=True,
    )
    return out


def _collect_kernel_breakdown(
    fn: Callable[[], Any],
    *,
    torch: Any,
    l2_buffer: Any,
    iters: int,
) -> Dict[str, Any]:
    """Best-effort Kineto kernel breakdown; never affects the latency score."""
    empty = {"module_kernels": [], "other_kernels": []}
    breakdown_iters = max(1, min(int(iters), 3))
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
            record_shapes=False,
            with_stack=False,
        ) as profiler:
            _sync(torch)
            if l2_buffer is not None:
                l2_buffer.zero_()
            with torch.inference_mode():
                fn()
            for _ in range(breakdown_iters):
                if l2_buffer is not None:
                    l2_buffer.zero_()
                with torch.profiler.record_function(_TIMED_RANGE_NAME):
                    with torch.inference_mode():
                        fn()
        _sync(torch)

        module_times: Dict[str, List[float]] = {}
        other_times: Dict[str, List[float]] = {}
        for event in profiler.events():
            # CPU operator events also report inclusive device time.
            if event.device_type != torch.autograd.DeviceType.CUDA:
                continue
            device_time = float(getattr(event, "device_time", 0.0) or 0.0)
            if device_time <= 0.0:
                continue
            name = str(getattr(event, "name", ""))
            if not name or name == _TIMED_RANGE_NAME:
                continue
            # The L2 flush is the only framework-owned GPU work inside the timed
            # region.  Everything else is attributed to the measured callable;
            # adapter recipes can refine this breakdown with kernel metadata.
            bucket = other_times if name.lower().startswith(("memset", "memcpy")) else module_times
            # PyTorch reports device_time in microseconds.
            bucket.setdefault(name, []).append(device_time / 1.0e3)
        return {
            "module_kernels": _kernel_times_to_summary_list(module_times),
            "other_kernels": _kernel_times_to_summary_list(other_times),
        }
    except Exception as exc:  # best-effort instrumentation must not fail a case
        empty["error"] = f"{type(exc).__name__}: {exc}"
        return empty


def _time_eager(
    fn: Callable[[], Any],
    *,
    torch: Any,
    device: Any,
    warmup: int,
    iters: int,
    flush_l2: bool,
    collect_kernels: bool,
    nsys: bool,
    on_warmup_start: Optional[Callable[[], None]] = None,
    on_timed_start: Optional[Callable[[], None]] = None,
    on_iteration_start: Optional[Callable[[int], None]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    l2_buffer = _l2_flush_buffer(torch, device) if flush_l2 else None
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    profiler = _NsysProfiler(torch, nsys)

    _sync(torch)
    if on_warmup_start is not None:
        on_warmup_start()
    for _ in range(warmup):
        if l2_buffer is not None:
            l2_buffer.zero_()
        with torch.inference_mode():
            fn()
    _sync(torch)

    if on_timed_start is not None:
        on_timed_start()
    profiler.start()
    for iteration in range(iters):
        if l2_buffer is not None:
            l2_buffer.zero_()
        if on_iteration_start is not None:
            on_iteration_start(iteration)
        starts[iteration].record()
        with _measured_range(torch, nsys):
            with torch.inference_mode():
                fn()
        ends[iteration].record()
    _sync(torch)
    profiler.stop()

    times = [starts[i].elapsed_time(ends[i]) for i in range(iters)]
    kernel_breakdown = (
        _collect_kernel_breakdown(fn, torch=torch, l2_buffer=l2_buffer, iters=iters)
        if collect_kernels and not nsys
        else {"module_kernels": [], "other_kernels": []}
    )
    return times, kernel_breakdown


def _cuda_event_external_recorder(torch: Any) -> Callable[..., None]:
    """Return a record function using cudaEventRecordWithFlags EXTERNAL."""
    try:
        cudart = ctypes.CDLL("libcudart.so")
    except OSError:
        # Some PyTorch builds load versioned CUDA runtime libraries; symbols
        # already present in the process remain callable through RTLD_DEFAULT.
        cudart = ctypes.CDLL(None)
    cudart.cudaEventRecordWithFlags.restype = ctypes.c_int
    cudart.cudaEventRecordWithFlags.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    cuda_event_record_external = 0x1

    def _record(event: Any, stream: Optional[Any] = None) -> None:
        active_stream = torch.cuda.current_stream() if stream is None else stream
        result = cudart.cudaEventRecordWithFlags(
            event.cuda_event, active_stream.cuda_stream, cuda_event_record_external
        )
        if result != 0:
            raise RuntimeError(f"cudaEventRecordWithFlags failed with code {result}")

    return _record


def _load_nccl_window_graph() -> Optional[Any]:
    """Return TRT-LLM's NCCL-window graph-ownership module, if installed."""
    try:
        return importlib.import_module("tensorrt_llm._torch.nccl_window_graph")
    except ImportError:
        return None


def _time_cuda_graph(
    fn: Callable[[], Any],
    *,
    torch: Any,
    device: Any,
    warmup: int,
    iters: int,
    flush_l2: bool,
    nsys: bool,
    on_warmup_start: Optional[Callable[[], None]] = None,
    on_timed_start: Optional[Callable[[], None]] = None,
    on_iteration_start: Optional[Callable[[int], None]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    # One eager pass completes lazy initialization and shape discovery before
    # capture.  The callable may return any object; only the call itself is timed.
    if on_warmup_start is not None:
        on_warmup_start()
    with torch.inference_mode():
        fn()
    _sync(torch)

    l2_buffer = _l2_flush_buffer(torch, device) if flush_l2 else None
    record_external = _cuda_event_external_recorder(torch)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for event in starts + ends:
        event.record()
    if on_timed_start is not None:
        on_timed_start()
    _sync(torch)

    graph = torch.cuda.CUDAGraph()
    # TRT-LLM collectives may request NCCL symmetric-window buffers during
    # capture; those requests must be bound to the graph's memory pool, and the
    # pool released only after the graph is gone.
    nccl_window_graph = _load_nccl_window_graph()
    graph_pool = torch.cuda.graph_pool_handle() if nccl_window_graph is not None else None
    completed = False
    try:
        if nccl_window_graph is not None:
            capture = nccl_window_graph.nccl_window_graph_capture(graph, graph_pool)
        else:
            capture = torch.cuda.graph(graph)
        with capture:
            for iteration in range(iters):
                if l2_buffer is not None:
                    l2_buffer.zero_()
                if on_iteration_start is not None:
                    on_iteration_start(iteration)
                record_external(starts[iteration])
                with torch.inference_mode():
                    fn()
                record_external(ends[iteration])

        _sync(torch)
        for _ in range(warmup):
            graph.replay()
        _sync(torch)

        profiler = _NsysProfiler(torch, nsys)
        profiler.start()
        with _measured_range(torch, nsys):
            graph.replay()
        _sync(torch)
        profiler.stop()
        times = [starts[i].elapsed_time(ends[i]) for i in range(iters)]
        completed = True
    finally:
        # ``reset`` is safe both after successful capture and while unwinding a
        # failed capture; it releases the graph-private memory pool reference.
        graph.reset()
        if nccl_window_graph is not None:
            if completed:
                nccl_window_graph.release_nccl_window_graph_owner(graph_pool)
            else:
                # A local failure need not happen on every rank; keep its
                # buffers unreusable until communicator teardown.
                nccl_window_graph.abandon_nccl_window_graph_owner(graph_pool)

    # CUPTI kernel separation inside CUDA graphs requires a process-wide CUPTI
    # setup that is deliberately not initialized by this minimal core.  Keep the
    # schema stable and let later instrumentation fill these lists.
    return times, {"module_kernels": [], "other_kernels": []}


def time_callable(
    fn: Callable[[], Any],
    mode: str = "eager",
    warmup: int = 1,
    iters: int = 12,
    flush_l2: bool = True,
    *,
    collect_kernels: bool = False,
    nsys: bool = False,
    lock_clock: bool = False,
    device: Optional[Any] = None,
    on_warmup_start: Optional[Callable[[], None]] = None,
    on_timed_start: Optional[Callable[[], None]] = None,
    on_iteration_start: Optional[Callable[[int], None]] = None,
) -> dict[str, Any]:
    """Time a zero-argument callable and return per-iteration milliseconds.

    Args:
        fn: Zero-argument callable supplied by an adapter.
        mode: ``"eager"`` or ``"cuda_graph"``.
        warmup: Number of untimed calls/eager warmups or graph replay warmups.
        iters: Number of timed iterations.  In graph mode this many calls are
            unrolled into one graph and each has external before/after events.
        flush_l2: Whether to clear L2 before every iteration.
        collect_kernels: Best-effort eager-mode kernel breakdown collection.
        nsys: Bracket the measured region for an external nsys capture.
        lock_clock: Require GPU clock locking during the timed section.  If the
            lock cannot be acquired the candidate fails before measurement.
        device: Optional CUDA device override.
        on_warmup_start: Optional hook called before warmup / pre-capture pass.
        on_timed_start: Optional hook called before timed loop / graph capture.
        on_iteration_start: Optional hook called with iteration index before
            each timed iteration.

    Returns:
        A dict with ``forward_times_ms``, ``kernel_breakdown``, and
        ``latency_source`` as specified by the timing contract.
    """
    if not callable(fn):
        raise TypeError("time_callable expects a zero-argument callable")
    if mode not in {"eager", "cuda_graph"}:
        raise ValueError("mode must be 'eager' or 'cuda_graph'")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if iters <= 0:
        raise ValueError("iters must be > 0")
    if nsys:
        # CUPTI/Kineto conflicts with external nsys capture.
        collect_kernels = False

    torch = _require_torch()
    resolved_device = _resolve_device(torch, device)
    lock_status: Dict[str, str] = {}
    with _clock_lock_context(torch, resolved_device, lock_clock, lock_status):
        with torch.cuda.device(resolved_device):
            if mode == "eager":
                times, kernel_breakdown = _time_eager(
                    fn,
                    torch=torch,
                    device=resolved_device,
                    warmup=warmup,
                    iters=iters,
                    flush_l2=flush_l2,
                    collect_kernels=collect_kernels,
                    nsys=nsys,
                    on_warmup_start=on_warmup_start,
                    on_timed_start=on_timed_start,
                    on_iteration_start=on_iteration_start,
                )
                latency_source = "cuda_event_eager"
            else:
                times, kernel_breakdown = _time_cuda_graph(
                    fn,
                    torch=torch,
                    device=resolved_device,
                    warmup=warmup,
                    iters=iters,
                    flush_l2=flush_l2,
                    nsys=nsys,
                    on_warmup_start=on_warmup_start,
                    on_timed_start=on_timed_start,
                    on_iteration_start=on_iteration_start,
                )
                latency_source = "cuda_event_external"

    return {
        "forward_times_ms": [float(v) for v in times],
        "kernel_breakdown": kernel_breakdown,
        "latency_source": latency_source,
        "lock_clock_status": lock_status.get("value", "not_requested"),
    }


__all__ = ["time_callable"]
