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
"""kv_pool/fastpass.py on CPU: the mover's C pass (xxh3_64 through python-xxhash's own exported XXH3 functions and the
per-region non-finite scan, a job's pages in one call without the interpreter lock) built with this machine's C
compiler -- skipped where there is none -- and bit-exact with the numpy pass (mover.page_pass) on pages of every
element width, cut into pieces anywhere a grain may end, non-finite elements included; the mover's choice of pass;
and both benches (the raw pass and the real check path) run by path.

xxhash is required (the signatures are xxh3_64): without it the module is skipped."""

__extra_import_path__ = ["."]

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from dataplane_fakes import load_kv_pool

xxhash = pytest.importorskip("xxhash")
pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import fastpass as kf  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402

KIB = 1 << 10
#: every element width, two regions of one width in a row (the numpy pass scans them as one run), a u8 region
REGIONS = (
    (48 * KIB, "e4m3"),
    (16 * KIB, "e4m3"),
    (32 * KIB, "bf16"),
    (16 * KIB, "fp16"),
    (32 * KIB, "fp32"),
    (8 * KIB, "u8"),
)


def plan():
    regions, off = [], 0
    for size, element in REGIONS:
        regions.append((off, size, element))
        off += size
    return km.PagePlan(0, None, off, tuple(regions))


@pytest.fixture(scope="module")
def fast():
    got, why = kf.load()
    if got is None:
        pytest.skip(f"no C pass here: {why}")
    return got


def test_the_c_pass_is_built_checked_and_says_what_it_is(fast):
    info = fast.info
    assert info["impl"] == "c" and os.path.exists(info["lib"]) and len(info["sha256"]) == 64
    assert info["cc"] and "-O3" in info["flags"]
    assert km.pass_info() == info and km.pass_info("numpy")["impl"] == "numpy"


@pytest.mark.parametrize("seed", range(4))
def test_the_c_pass_is_bit_exact_with_the_numpy_pass_on_every_width_and_every_cut(fast, seed):
    p = plan()
    rng = np.random.default_rng(seed)
    pages = rng.integers(
        0, 0x100, (6, p.page_bytes), dtype=np.uint8
    )  # random: non-finite in every width
    pages[1] &= 0x3F  # finite in every width
    pages[2] = 0xFF  # every element not finite, read with any width
    base = int(pages.ctypes.data)
    cuts = []
    for i in range(
        6
    ):  # cut at element-aligned places, inside regions and on their seams; the last run longer
        at = sorted(
            set(int(x) * 4 for x in rng.integers(1, p.page_bytes // 4, int(rng.integers(0, 4))))
        )
        edges = [0] + at + [p.page_bytes]
        pieces = [(base + i * p.page_bytes + a, b - a) for a, b in zip(edges, edges[1:])]
        if i == 5:
            pieces[-1] = (pieces[-1][0], pieces[-1][1] + 4096)
        cuts.append(pieces)
    got = fast.run(p, cuts)
    want = [km.page_pass(pieces, p) for pieces in cuts]
    assert got == want
    assert [h for h, _ in got] == [xxhash.xxh3_64_intdigest(pages[i].tobytes()) for i in range(6)]
    assert all(c == kf.numpy_counts(pages[i], p.regions) for i, (_, c) in enumerate(got))
    assert (
        got[2][1][:5] == [48 * KIB, 16 * KIB, 16 * KIB, 8 * KIB, 8 * KIB] and got[1][1] == [0] * 6
    )


def test_a_page_the_runs_hold_less_of_is_refused(fast):
    p = plan()
    data = np.zeros(p.page_bytes, dtype=np.uint8)
    with pytest.raises(ValueError, match="hold"):
        fast.run(p, [[(int(data.ctypes.data), p.page_bytes - 4096)]])


def test_the_c_pass_holds_no_interpreter_lock_while_it_runs(fast):
    """Python keeps running in another thread inside one long call of the C pass (a held lock would stop it)."""
    p = plan()
    n = 2000  # about 300 MB: tens of milliseconds in one call
    data = np.random.default_rng(1).integers(0, 0x7F, n * p.page_bytes, dtype=np.uint8)
    pages = [[(int(data.ctypes.data) + i * p.page_bytes, p.page_bytes)] for i in range(n)]
    window, stop, ticks = [], threading.Event(), []

    def call():
        window.append(time.perf_counter())
        fast.run(p, pages)
        window.append(time.perf_counter())

    def ticker():
        while not stop.is_set() and len(ticks) < 10**6:
            ticks.append(time.perf_counter())

    t = threading.Thread(target=ticker)
    t.start()
    worker = threading.Thread(target=call)
    worker.start()
    worker.join()
    stop.set()
    t.join()
    start, end = window
    inside = [x for x in ticks if start + 0.003 < x < end - 0.003]
    assert end - start > 0.01 and len(inside) > 100, (end - start, len(inside))


def test_a_mover_on_the_numpy_pass_signs_as_one_on_the_c_pass(fast):
    import ctypes

    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka
    from tensorrt_llm._torch.pyexecutor.kv_pool.layout import GroupSpec, PoolLayout, RegionSpec

    layout = PoolLayout(
        32, (GroupSpec(0, None, tuple(RegionSpec(32 * KIB, 32 * KIB, "e4m3") for _ in range(32))),)
    )
    arena = ka.AnonArena.create("m0", {0: 16 << 20}, segment_bytes=16 << 20, lock=False)
    try:
        buf = np.frombuffer(
            (ctypes.c_ubyte * (16 << 20)).from_address(arena.base(0, 0)), dtype=np.uint8
        )
        buf[:] = np.random.default_rng(2).integers(0, 0x100, buf.size, dtype=np.uint8)
        task = {
            "kind": "sign",
            "machine": "m0",
            "group": 0,
            "pages": [[[0, 0, 2 * i, 2]] for i in range(8)],
        }
        answers = {}
        for impl in ("c", "numpy"):
            mover = km.Mover(arena, layout, threads=2, pass_impl=impl)
            try:
                assert mover.pass_info["impl"] == impl and mover.stats()["pass"] == impl
                op, fields, sigs = mover.run(dict(task, task=1), timeout=30)
                answers[impl] = (
                    op,
                    fields["ok"],
                    fields["nonfinite"],
                    fields["bad"],
                    fields["regions"],
                    sigs,
                )
            finally:
                mover.close()
        assert (
            answers["c"] == answers["numpy"] and answers["c"][2] > 0
        )  # random bytes: NaNs found by both
    finally:
        arena.close()


def test_both_benches_run_by_path_and_say_which_pass_they_measured(fast):
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    raw = subprocess.run(
        [
            sys.executable,
            "-B",
            script,
            "--bench",
            "--bench-mib",
            "8",
            "--threads",
            "1,2",
            "--impl",
            "c,numpy",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert raw.returncode == 0, raw.stderr[-3000:]
    rows = [json.loads(line) for line in raw.stdout.splitlines() if line.startswith("{")]
    assert [(r["pass"], r["threads"]) for r in rows] == [
        ("c", 1),
        ("c", 2),
        ("numpy", 1),
        ("numpy", 2),
    ]
    path = subprocess.run(
        [sys.executable, "-B", script, "--bench-path", "--pages", "8", "--threads", "1,2"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert path.returncode == 0, path.stderr[-3000:]
    rows = [json.loads(line) for line in path.stdout.splitlines() if line.startswith("{")]
    assert {(r["pass"], r["kind"], r["op"], r["threads"]) for r in rows} == {
        (impl, kind, op, t)
        for impl in ("c", "numpy")
        for kind in ("fa", "win")
        for op in ("sign", "readback")
        for t in (1, 2)
    }
    assert all(
        r["gbps_per_numa_node"] > 0
        and r["gbps_machine"] >= r["gbps_per_numa_node"]
        and r["pages"] >= 2
        and r["gbps_per_busy_core"] > 0
        and r["cores"] == r["threads"] * r["numa_nodes"]
        for r in rows
    )


def test_without_a_compiler_the_mover_falls_back_to_the_numpy_pass_and_says_so(tmp_path):
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    env = dict(
        os.environ,
        CC=str(tmp_path / "no-such-cc"),
        TRTLLM_KV_POOL_PASS_CACHE=str(tmp_path / "cache"),
    )
    done = subprocess.run(
        [sys.executable, "-B", script, "--bench", "--bench-mib", "4", "--threads", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    assert [r["pass"] for r in rows] == ["numpy"] and rows[0]["gbps_per_core"] > 0
    forced = subprocess.run(
        [
            sys.executable,
            "-B",
            script,
            "--bench",
            "--bench-mib",
            "4",
            "--threads",
            "1",
            "--impl",
            "c",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert (
        forced.returncode != 0 and "the C pass is not to be had" in forced.stderr
    )  # never quietly numpy


def test_a_burst_saturates_a_mover_of_its_own_for_its_seconds_and_says_when(fast):
    """The interference check: a saturated mover on demand, by path, directory-free, on the cores it may use."""
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    t0 = time.time()
    done = subprocess.run(
        [sys.executable, "-B", script, "--burst-s", "1", "--threads", "2", "--burst-mib", "16"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    start, end = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
    assert (
        start["burst"] == "start"
        and end["burst"] == "end"
        and t0 <= start["t"] <= end["t"] <= time.time()
    )
    assert end["seconds"] >= 1.0 and end["tasks"] >= 1 and end["gbps_machine"] > 0
    assert end["pass"] == ("native" if km.mover_native() else "c")
    assert all(len(c) == 2 for c in start["cpus"].values())


def test_the_stats_line_says_when_and_what_waits_per_kind():
    import ctypes

    from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka
    from tensorrt_llm._torch.pyexecutor.kv_pool.layout import GroupSpec, PoolLayout, RegionSpec

    layout = PoolLayout(32, (GroupSpec(0, None, (RegionSpec(1 << 20, 1 << 20, "e4m3"),)),))
    arena = ka.AnonArena.create("m0", {0: 16 << 20}, segment_bytes=16 << 20, lock=False)
    mover = km.Mover(
        arena, layout, threads=1, native=False
    )  # (the Python path's pool: its one worker held)
    gate = threading.Event()
    try:
        ctypes.memset(arena.base(0, 0), 0, 16 << 20)
        first = mover.submit(
            {"kind": "sign", "machine": "m0", "group": 0, "pages": [[[0, 0, 0, 2]]], "task": 1}
        )
        stuck = mover._pools[0].submit(
            gate.wait
        )  # the node's only worker held: what comes next waits
        later = mover.submit(
            {
                "kind": "readback",
                "machine": "m0",
                "group": 0,
                "task": 2,
                "pages": [[[0, 0, 2, 2]], [[0, 0, 4, 2]]],
            },
            km.pack_sigs([1, 2]),
        )
        time.sleep(0.2)
        stats = mover.stats()
        assert abs(stats["t"] - time.time()) < 5
        queue = stats["queue"]
        assert queue["readback"]["jobs"] == 1 and queue["readback"]["bytes"] == 2 << 20
        assert queue["readback"]["oldest_s"] >= 0.15 and queue["sign"]["jobs"] == 0
        gate.set()
        stuck.result(10)
        assert first.done.wait(10) and later.done.wait(10)
        assert mover.stats()["queue"]["readback"] == {"jobs": 0, "bytes": 0, "oldest_s": 0.0}
    finally:
        gate.set()
        mover.close()
        arena.close()
