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
"""GEN exit of the CUDA engine with a return copy held on its copy stream (on GPU).

A spin kernel enqueued on the GEN engine's copy stream (``NativeGen.stream``) before the return is submitted
holds the copy behind it, so the copy is still pending when the GEN shuts down:

- ``released``: the spin ends before the copy bound C. ``shutdown`` returns within ``stop_wait_s`` (plus the
  socket linger) and reports that it did not drain, with no blocking ``cuStreamSynchronize`` on the way out.
  The watchdog then queries the left copier's stream from its own thread (``cuCtxSetCurrent`` first) and
  disarms once it is idle: the process is still alive after issue + C, the copy has landed, and it exits 0.
- ``never_released``: the spin outlasts C. The watchdog ends the process with SIGKILL at about issue + C.

Each case runs in a child process (this file run as a script), because the watchdog ends the whole process.
The child reports its milestones as ``RETURN_PATH_EXIT <json>`` lines on stdout.
"""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "RETURN_PATH_EXIT "
FRAG = 8192
LPS = 4
N_BLOCKS = 64
STOP_WAIT_S = 0.3
# shutdown = the exit drain (stop_wait_s, the copy stream not idle) + the transport thread join; the socket
# linger does not block the close. A blocking stream wait would take the whole hold instead.
STOP_BOUND_S = STOP_WAIT_S + 2.0
RELEASED = dict(copy_bound_s=12.0, hold_s=6.0)
NEVER = dict(copy_bound_s=4.0, hold_s=120.0)


# ---- child ---------------------------------------------------------------------------------------------


def _emit(kind, **kw):
    sys.stdout.write(TAG + json.dumps(dict(kind=kind, t=time.monotonic(), **kw)) + "\n")
    sys.stdout.flush()


def _spin_cycles_per_s(dev: int) -> float:
    with torch.cuda.device(dev):
        n = int(2e7)
        torch.cuda._sleep(n)  # warm-up
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda._sleep(10 * n)
        end.record()
        end.synchronize()
        return 10 * n / (start.elapsed_time(end) / 1e3)


def _until(cond, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


def _child(mode: str) -> int:
    from return_path_fakes import (
        FakeCtxCore,
        FakeGenCore,
        cfg,
        make_request,
        pp4_tep4_layout,
        transport_return_path,
    )

    params = RELEASED if mode == "released" else NEVER
    copy_bound_s, hold_s = params["copy_bound_s"], params["hold_s"]
    ndev = torch.cuda.device_count()
    gen_dev = 1 if ndev > 1 else 0
    ctx_dev = torch.device("cuda", 0)
    _s, _d, _z, _o, gen_slot, ctx_slot = pp4_tep4_layout(
        1, 0, 0, 0, 0, frag=FRAG, layers_per_stage=LPS, n_gen=1
    )
    slots = N_BLOCKS + 8
    ctx_pool = torch.zeros(slots * ctx_slot, dtype=torch.uint8, device=ctx_dev)
    g = torch.Generator(device="cpu").manual_seed(21)
    gen_pool = torch.randint(0, 256, (slots * gen_slot,), dtype=torch.uint8, generator=g).to(
        f"cuda:{gen_dev}"
    )
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(gen_dev)
    rate = _spin_cycles_per_s(gen_dev)

    ctx_core = FakeCtxCore(0)
    ctx = transport_return_path.ReturnPathTransport(
        "ctx",
        instance_name="ctx",
        instance_rank=0,
        device_id=0,
        config=cfg(),
        pool_ranges=[(ctx_pool.data_ptr(), ctx_pool.numel())],
        identity=True,
    )
    ctx.bind(ctx_core, None)
    src, dst, _sz, _o, _gs, _cs = pp4_tep4_layout(
        N_BLOCKS,
        0,
        1,
        gen_pool.data_ptr(),
        ctx_pool.data_ptr(),
        frag=FRAG,
        layers_per_stage=LPS,
        n_gen=1,
    )
    ctx_core.add_return(5, 1, N_BLOCKS)
    ctx_core.metas[(5, 0)] = (src, dst, _sz)
    ref = torch.zeros_like(ctx_pool)
    si = torch.as_tensor((src - gen_pool.data_ptr()) // FRAG, dtype=torch.long)
    di = torch.as_tensor((dst - ctx_pool.data_ptr()) // FRAG, dtype=torch.long)
    ref.view(-1, FRAG)[di.to(ctx_dev)] = gen_pool.view(-1, FRAG)[si.to(gen_pool.device)].to(ctx_dev)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(gen_dev)

    gen_core = FakeGenCore(0)
    gen = transport_return_path.ReturnPathTransport(
        "gen",
        instance_name="gen",
        instance_rank=0,
        device_id=gen_dev,
        config=cfg(
            copy_bound_s=copy_bound_s,
            reuse_after_s=copy_bound_s + 100.0,
            stop_wait_s=STOP_WAIT_S,
        ),
        source_ranges=[(gen_pool.data_ptr(), gen_pool.numel())],
    )
    gen.bind(None, gen_core)
    assert gen.connect_peer("ctx", 0, ctx.local_info())
    assert _until(lambda: gen.native_gen.stream != 0, 10.0), "the GEN copy stream never appeared"
    stream = torch.cuda.ExternalStream(gen.native_gen.stream, device=f"cuda:{gen_dev}")
    with torch.cuda.device(gen_dev), torch.cuda.stream(stream):
        torch.cuda._sleep(int(hold_s * rate))
    _emit("held", hold_s=hold_s, copy_bound_s=copy_bound_s, gen_dev=gen_dev, ndev=ndev)

    gen.gen_submit(make_request(5, 0, N_BLOCKS))
    assert _until(lambda: gen.stats()["gen_pending_tokens"] >= 1, 10.0), (
        "the return copy was never issued"
    )
    t_issue = time.monotonic()
    st = gen.stats()
    _emit("issued", t_issue=t_issue, pending=st["gen_pending_tokens"], calls=st["gen_copy_calls"])

    t0 = time.monotonic()
    gen.shutdown()
    stop_s = time.monotonic() - t0
    st = gen.stats()
    _emit(
        "stopped",
        stop_s=stop_s,
        drained=st["gen_exit_drained"],
        pending_left=st["gen_exit_pending_left"],
    )

    if mode == "never_released":
        time.sleep(hold_s)
        _emit("survived")
        os._exit(3)

    # Past issue + C (+ a margin): the watchdog disarmed on the idle stream instead of ending the process.
    time.sleep(max(0.0, t_issue + copy_bound_s + 3.0 - time.monotonic()))
    torch.cuda.synchronize(gen_dev)
    torch.cuda.synchronize(0)
    _emit(
        "alive",
        since_issue=time.monotonic() - t_issue,
        landed=bool(torch.equal(ctx_pool, ref)),
    )
    ctx.shutdown()
    _emit("done")
    return 0


# ---- tests ---------------------------------------------------------------------------------------------

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _run_child(mode: str, tmp_path, timeout: float):
    out_p, err_p = tmp_path / f"{mode}.out", tmp_path / f"{mode}.err"
    with open(out_p, "w") as out, open(err_p, "w") as err:
        proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), mode],
            cwd=HERE,
            stdout=out,
            stderr=err,
        )
        t0 = time.monotonic()
        while proc.poll() is None and time.monotonic() - t0 < timeout:
            time.sleep(0.01)
        t_end = time.monotonic()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
            pytest.fail(
                f"the child ({mode}) did not end within {timeout} s:\n{err_p.read_text()[-4000:]}"
            )
    events = {}
    for line in out_p.read_text().splitlines():
        if line.startswith(TAG):
            ev = json.loads(line[len(TAG) :])
            events[ev["kind"]] = ev
    return proc.returncode, t_end, events, err_p.read_text()


def _check_stopped(events, err):
    assert "stopped" in events, f"the child never got past the shutdown:\n{err[-4000:]}"
    st = events["stopped"]
    assert st["stop_s"] < STOP_BOUND_S, st  # bounded by stop_wait_s, no blocking stream wait
    assert st["drained"] == 0 and st["pending_left"] == 1, (
        st
    )  # the copy really was held at the exit
    assert events["issued"]["pending"] >= 1, events["issued"]


def test_gen_exit_with_a_held_copy_is_bounded_and_the_watchdog_disarms_once_the_stream_is_idle(
    tmp_path,
):
    rc, _t_end, events, err = _run_child("released", tmp_path, timeout=120.0)
    _check_stopped(events, err)
    assert rc == 0, f"exit code {rc}:\n{err[-4000:]}"
    assert "FATAL" not in err
    alive = events["alive"]
    assert alive["since_issue"] > RELEASED["copy_bound_s"], alive
    assert alive["landed"], "the held copy did not land once the stream was released"
    assert "done" in events


def test_gen_exit_with_a_copy_never_released_ends_the_process_at_issue_plus_the_copy_bound(
    tmp_path,
):
    rc, t_end, events, err = _run_child("never_released", tmp_path, timeout=120.0)
    _check_stopped(events, err)
    assert rc == -signal.SIGKILL, f"exit code {rc}:\n{err[-4000:]}"
    assert "survived" not in events
    assert "[kv-round-trip-return] FATAL" in err
    c = NEVER["copy_bound_s"]
    age = t_end - events["issued"]["t_issue"]
    # The issue stamp precedes the observed issue; the watchdog ticks every min(0.05, C / 20) s.
    assert c - 0.25 <= age <= c + 3.0, age


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1]))
