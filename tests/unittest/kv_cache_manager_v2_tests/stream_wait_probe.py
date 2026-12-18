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
"""One case of test_stream_memory_wait_hazard.py (run as a script, one case per process: a stalled case wedges it).

Which CUDA call of a loader thread never completes while a stream memory wait is pending?

The first in-pass design (an earlier landing_gate.py) made the execution stream wait on the GPU
(cuStreamWaitValue32 GEQ) for a counter that only the loader's later CUDA work released. CUDA cannot see that
dependency. One case per process:

  thread A ("executor"): enqueue the GEQ wait on s1, then a kernel behind it on s1, then block the way A_KIND says
                         (none / item / tolist / sync / event / devsync) -- the executor's host sync inside a forward;
                         nothing_behind: only the wait; copy_behind: the wait and a device-to-device copy behind it;
  thread B ("loader"):   0.5 s later, one loader-side operation (B_KIND) on its own stream s2;
  main:                  B gets B_WAIT_S; then the release (cuStreamWriteValue32 on s3, from a helper thread that may
                         itself block); then A and B get FINISH_S more.

One JSON line on stdout: whether B finished before the release (a False with A_KIND=none is a call that waits for the
whole device; a False only with A blocked is a call serialized behind the blocked executor thread), whether the release
call returned, and whether everything finished after it. The runner kills a process that never prints.
Usage: stream_wait_probe.py A_KIND B_KIND
"""

import json
import os
import random
import sys
import threading
import time

import torch

B_WAIT_S = float(os.environ.get("STREAM_WAIT_PROBE_B_WAIT_S", "3.0"))
FINISH_S = float(os.environ.get("STREAM_WAIT_PROBE_FINISH_S", "5.0"))
RELEASE_WAIT_S = float(os.environ.get("STREAM_WAIT_PROBE_RELEASE_WAIT_S", "3.0"))
A_KINDS = ("none", "item", "tolist", "sync", "event", "devsync", "nothing_behind", "copy_behind")
B_KINDS = (
    "pageable_h2d",
    "item",
    "tolist",
    "pinned_copy",
    "cudart_h2d_sync",
    "event_record",
    "triton_warm",
    "triton_new",
    "alloc_new_stream",
    "alloc_grow",
    "scanlike",
    "pinned_alloc",
    "cuda_malloc",
    "cuda_free",
    "release_write",
)


def _driver():
    try:
        from cuda.bindings import driver
    except ImportError:
        from cuda import cuda as driver
    return driver


def _runtime():
    try:
        from cuda.bindings import runtime
    except ImportError:
        from cuda import cudart as runtime
    return runtime


def _ok(result):
    err = result[0] if isinstance(result, tuple) else result
    return int(err) == 0


def wait_geq(stream, address, value):
    drv = _driver()
    assert _ok(
        drv.cuStreamWaitValue32(
            drv.CUstream(int(stream.cuda_stream)),
            drv.CUdeviceptr(int(address)),
            int(value),
            drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
        )
    )


def write_value(stream, address, value):
    drv = _driver()
    assert _ok(
        drv.cuStreamWriteValue32(
            drv.CUstream(int(stream.cuda_stream)),
            drv.CUdeviceptr(int(address)),
            int(value),
            drv.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT,
        )
    )


def _triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def add_one(x_ptr, n, SALT: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0)
        tl.store(x_ptr + offs, x + 1 + SALT * 0, mask=m)

    return add_one


def main():
    a_kind, b_kind = sys.argv[1], sys.argv[2]
    assert a_kind in A_KINDS and b_kind in B_KINDS, (a_kind, b_kind)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    s1, s2, s3 = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    handles = {"s1": s1.cuda_stream, "s2": s2.cuda_stream, "s3": s3.cuda_stream}
    gate = torch.zeros(1, dtype=torch.int32, device=dev)
    add_one = _triton_kernels()
    # What a long-running loader has done before: its stream's memory, its staging, the warmed scan kernel.
    with torch.cuda.stream(s2):
        warm = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
        add_one[(64,)](warm, warm.numel(), SALT=0, BLOCK=1024)
        staging = torch.empty(16 << 20, dtype=torch.uint8, pin_memory=True)
        dst = torch.empty(16 << 20, dtype=torch.uint8, device=dev)
        rt_dst = torch.empty(16 << 20, dtype=torch.uint8, device=dev)
    rt = _runtime()
    free_me = None
    if b_kind == "cuda_free":
        err, free_me = rt.cudaMalloc(64 << 20)
        assert _ok(err)
    torch.cuda.synchronize()

    a_started, a_done, b_done = threading.Event(), threading.Event(), threading.Event()
    errors = []
    s1_done = torch.cuda.Event()
    # Host-mapped words the streams write after their work: whether s1 ran past its wait, and whether s3 (the
    # release) ran at all -- read by the host without a CUDA call.
    mirror = torch.zeros(2, dtype=torch.int32).pin_memory()
    copy_src = torch.ones(1 << 20, dtype=torch.uint8, device=dev)
    copy_dst = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()

    def thread_a():
        try:
            with torch.cuda.stream(s1):
                wait_geq(s1, gate.data_ptr(), 1)
                if a_kind == "copy_behind":
                    copy_dst.copy_(copy_src, non_blocking=True)
                    x = None
                elif a_kind == "nothing_behind":
                    x = None
                else:
                    x = torch.ones(1 << 20, device=dev).sum()  # behind the wait on s1
                s1_done.record(s1)
                write_value(s1, mirror.data_ptr(), 1)
                a_started.set()
                if a_kind == "item":
                    x.item()
                elif a_kind == "tolist":
                    x.reshape(1).tolist()
                elif a_kind == "sync":
                    s1.synchronize()
                elif a_kind == "event":
                    e = torch.cuda.Event()
                    e.record(s1)
                    e.synchronize()
                elif a_kind == "devsync":
                    torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            errors.append(f"A: {type(exc).__name__}: {exc}")
        finally:
            a_started.set()
            a_done.set()

    def thread_b():
        try:
            if b_kind == "release_write":
                write_value(s3, gate.data_ptr(), 1)
                return
            with torch.cuda.stream(s2):
                if b_kind == "pageable_h2d":
                    torch.tensor(list(range(4096)), dtype=torch.int64).to(dev, non_blocking=True)
                    s2.synchronize()
                elif b_kind == "item":
                    torch.ones(16, device=dev).sum().item()
                elif b_kind == "tolist":
                    torch.arange(64, device=dev).tolist()
                elif b_kind == "pinned_copy":
                    dst.copy_(staging, non_blocking=True)
                    s2.synchronize()
                elif (
                    b_kind == "cudart_h2d_sync"
                ):  # the loader's scatter + _sync_stream (staging.py:203)
                    assert _ok(
                        rt.cudaMemcpyAsync(
                            rt_dst.data_ptr(),
                            staging.data_ptr(),
                            staging.numel(),
                            rt.cudaMemcpyKind.cudaMemcpyHostToDevice,
                            s2.cuda_stream,
                        )
                    )
                    assert _ok(rt.cudaStreamSynchronize(s2.cuda_stream))
                elif b_kind == "event_record":
                    e = torch.cuda.Event()
                    e.record(s2)
                    e.synchronize()
                elif b_kind == "triton_warm":
                    add_one[(64,)](warm, warm.numel(), SALT=0, BLOCK=1024)
                    s2.synchronize()
                elif (
                    b_kind == "triton_new"
                ):  # a variant never compiled in this process: JIT + module load
                    add_one[(64,)](warm, warm.numel(), SALT=random.randint(1, 1 << 30), BLOCK=1024)
                    s2.synchronize()
                elif (
                    b_kind == "alloc_new_stream"
                ):  # a stream with no memory yet: a new (expandable) segment
                    s4 = torch.cuda.Stream()
                    with torch.cuda.stream(s4):
                        z = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
                        z.fill_(1)
                    s4.synchronize()
                elif b_kind == "alloc_grow":  # more memory on the loader's own stream
                    z = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
                    z.fill_(1)
                    s2.synchronize()
                elif (
                    b_kind == "scanlike"
                ):  # the CUDA calls of worker._scan_load / scan_nonfinite, in order
                    rows = [(dst.data_ptr() + 4096 * i, 4096, 1, i, 0) for i in range(3000)]
                    counts = torch.zeros(2, dtype=torch.int64, device=dev)
                    per = torch.zeros(len(rows), dtype=torch.int32, device=dev)
                    sums = torch.zeros(len(rows), dtype=torch.int64, device=dev)
                    table = torch.tensor(rows, dtype=torch.int64).to(dev, non_blocking=True)
                    cols = [table[:, k].contiguous() for k in range(5)]
                    add_one[(64,)](warm, warm.numel(), SALT=0, BLOCK=1024)
                    s2.synchronize()
                    int(counts[0].item())
                    per.tolist()
                    sums.tolist()
                    del cols
                elif b_kind == "pinned_alloc":
                    torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
                elif b_kind == "cuda_malloc":
                    err, ptr = rt.cudaMalloc(64 << 20)
                    assert _ok(err)
                elif b_kind == "cuda_free":
                    assert _ok(rt.cudaFree(free_me))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"B: {type(exc).__name__}: {exc}")
        finally:
            b_done.set()

    t0 = time.monotonic()
    ta = threading.Thread(target=thread_a, daemon=True, name="executor")
    ta.start()
    a_started.wait(10)
    time.sleep(0.5)
    tb = threading.Thread(target=thread_b, daemon=True, name="loader")
    tb.start()
    b_before = b_done.wait(B_WAIT_S)
    b_ms = (time.monotonic() - t0) * 1000.0
    released = threading.Event()

    def release():
        try:
            write_value(s3, gate.data_ptr(), 1)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"release: {type(exc).__name__}: {exc}")
        released.set()

    if b_kind != "release_write":
        threading.Thread(target=release, daemon=True, name="release").start()
        release_ok = released.wait(RELEASE_WAIT_S)
    else:
        release_ok = b_before
    try:
        write_value(s3, mirror.data_ptr() + 4, 1)  # right behind the release on s3
    except Exception as exc:  # noqa: BLE001
        errors.append(f"mirror: {type(exc).__name__}: {exc}")
    a_after = a_done.wait(FINISH_S)
    b_after = b_done.wait(FINISH_S)
    deadline = time.monotonic() + RELEASE_WAIT_S
    while time.monotonic() < deadline and not (int(mirror[0]) and int(mirror[1])):
        time.sleep(0.01)
    verdict = "ok" if b_before else ("blocked_until_release" if b_after else "deadlock")
    print(
        json.dumps(
            {
                "a": a_kind,
                "b": b_kind,
                "verdict": verdict,
                "b_done_before_release": b_before,
                "b_wait_ms": round(b_ms, 1),
                "release_call_returned": release_ok,
                "release_stream_ran": bool(int(mirror[1])),
                "s1_ran_past_wait": bool(int(mirror[0])),
                "a_done_after": a_after,
                "b_done_after": b_after,
                "errors": errors,
                "streams": handles,
                "env": {
                    k: os.environ.get(k)
                    for k in (
                        "CUDA_MODULE_LOADING",
                        "CUDA_DEVICE_MAX_CONNECTIONS",
                        "PYTORCH_CUDA_ALLOC_CONF",
                        "CUDA_SCALE_LAUNCH_QUEUES",
                    )
                },
            }
        ),
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()
