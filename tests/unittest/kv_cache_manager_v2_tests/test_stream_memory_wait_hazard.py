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
"""The platform hazard of stream memory waits, kept as a test.

(A GPU-side synchronization primitive gets a micro-test under the real environment before any design relies on
it; this one failed it.)

A stream memory wait (cuStreamWaitValue32 GEQ) on one stream with kernels queued behind it, advanced only by a later
write of the same process: every loader-side operation on another stream -- copies, kernels, host reads, an event
record on an idle stream, the post-load scan's sequence, cudaFree -- must NOT complete while it is pending, whatever
the executor thread does meanwhile (the 6 x 12 cells of the micro-test), and the write that would release it
never runs. The controls must complete: the same wait with nothing or only a copy behind it lets every operation and
the release run -- so a stalled cell is the wait's doing, not the probe's. Host-only calls are reported, not
asserted. One case per process (a stalled case wedges it), under the prefill server's CUDA environment, spread over the
visible GPUs. If a driver ever stops stalling, the first assertion fails: re-measure before relying on it.

That the executor never issues such a wait is test_no_gpu_stream_memory_waits.py (static) and
test_landing_gate_gpu.py's in-pass cases run with the stream memory calls disabled (dynamic).
"""

import json
import os
import subprocess
import sys
import threading

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stream_wait_probe.py")
#: The prefill server's CUDA environment.
BED_ENV = {
    "CUDA_MODULE_LOADING": "EAGER",
    "CUDA_DEVICE_MAX_CONNECTIONS": "32",
    "CUDA_DEVICE_MAX_COPY_CONNECTIONS": "32",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_SCALE_LAUNCH_QUEUES": "4x",
}
#: Shorter waits than the diagnostic run; a stalled case still shows in each of them.
FAST = {
    "STREAM_WAIT_PROBE_B_WAIT_S": "1.5",
    "STREAM_WAIT_PROBE_RELEASE_WAIT_S": "1.5",
    "STREAM_WAIT_PROBE_FINISH_S": "2.0",
}
CASE_TIMEOUT_S = 40.0

EXECUTOR = ("none", "item", "tolist", "sync", "event", "devsync")
STREAM_OPS = (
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
    "cuda_free",
)
HOST_ONLY = ("pinned_alloc", "cuda_malloc", "release_write")
CONTROLS = [
    (a, b)
    for a in ("nothing_behind", "copy_behind")
    for b in ("event_record", "pinned_copy", "cudart_h2d_sync", "release_write")
]


def _run(cases):
    """{(a, b): result dict} -- each case in its own process, one at a time per visible GPU."""
    devices = [str(i) for i in range(torch.cuda.device_count())]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = visible.split(",")
    work = list(cases)
    results = {}
    lock = threading.Lock()

    def worker(device):
        while True:
            with lock:
                if not work:
                    return
                a, b = work.pop(0)
            env = dict(os.environ)
            env.update(BED_ENV)
            env.update(FAST)
            env["CUDA_VISIBLE_DEVICES"] = device
            try:
                out = subprocess.run(
                    [sys.executable, PROBE, a, b],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=CASE_TIMEOUT_S,
                )
                line = next((ln for ln in out.stdout.splitlines() if ln.startswith("{")), None)
                result = (
                    json.loads(line)
                    if line
                    else {"verdict": "no_output", "stderr": out.stderr[-500:]}
                )
            except subprocess.TimeoutExpired:
                result = {"verdict": "process_hung"}
            with lock:
                results[(a, b)] = result

    threads = [threading.Thread(target=worker, args=(d,), daemon=True) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _table(results, rows, cols):
    lines = ["A \\ B: " + " | ".join(cols)]
    for a in rows:
        lines.append(
            f"{a}: " + " | ".join(results.get((a, b), {}).get("verdict", "-") for b in cols)
        )
    return "\n".join(lines)


@pytest.mark.timeout(3600)
def test_a_wait_with_kernels_behind_it_stalls_every_loader_stream_operation_and_the_controls_complete():
    cases = [(a, b) for a in EXECUTOR for b in STREAM_OPS + HOST_ONLY] + CONTROLS
    results = _run(cases)
    print(_table(results, EXECUTOR + ("nothing_behind", "copy_behind"), STREAM_OPS + HOST_ONLY))
    bad_controls = {
        case: results.get(case)
        for case in CONTROLS
        if results.get(case, {}).get("verdict") != "ok"
        or not results[case].get("release_stream_ran")
    }
    assert not bad_controls, (
        f"the probe itself is broken (a control did not complete): {bad_controls}"
    )
    completed = sorted(
        f"{a}/{b}"
        for a in EXECUTOR
        for b in STREAM_OPS
        if results.get((a, b), {}).get("verdict") == "ok"
    )
    assert not completed, (
        "a loader-side stream operation completed while a stream memory wait with kernels behind it was pending: the "
        f"platform changed -- re-measure before relying on such a wait: {completed}"
    )
    released = sorted(
        f"{a}/{b}"
        for a in EXECUTOR
        for b in STREAM_OPS
        if results.get((a, b), {}).get("release_stream_ran")
    )
    assert not released, f"the release stream ran behind a stalled wait: {released}"
