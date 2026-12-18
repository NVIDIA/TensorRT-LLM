# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native helper's copy loops (atrium/mover/_pacer.c) as they run on a GPU, without one: a stand-in driver
(fake_libcuda.c, built with the soname libcuda.so.1) copies host memory and does the gather kernel's work. It is
loaded first, in a process of its own, so the helper's driver look-up finds it, never a real driver. What runs is the
helper itself: the paced copy (batched and range by range, its failure, its rate carried from call to call) and the
page gather with its kernel launch, page numbers sent to the device and staging copied back."""
import json
import os
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CC = os.environ.get("CC", "cc")
from vendored import LAUNCHER_PATH  # noqa: E402
pytestmark = pytest.mark.skipif(not shutil.which(CC), reason="no C compiler")

SCRIPT = r"""
import ctypes, json, sys, time
import numpy as np

fake = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)  # (first: the helper's dlopen of libcuda.so.1 finds it)
from atrium.mover import pacer as pm
from atrium.mover import pagegather as pg

out = {"lib": pm.native_loop() is not None, "why": pm.NATIVE_WHY}
lib = pm.native_loop()
MIB = 1 << 20
rng = np.random.default_rng(0)
src = rng.integers(0, 256, 8 * MIB, dtype=np.uint8)
dst = np.zeros_like(src)
d = (dst.ctypes.data + np.arange(8) * MIB).astype(np.uint64)
s = (src.ctypes.data + np.arange(8) * MIB).astype(np.uint64)
sz = np.full(8, MIB, np.uint64)


def paced(n, slice_bytes, rate=0.0, nxt=None):
    done, ns = ctypes.c_size_t(0), (ctypes.c_longlong * 2)()
    nxt = nxt if nxt is not None else ctypes.c_longlong(0)
    r = lib.atrium_paced_copy(d.ctypes.data, s.ctypes.data, sz.ctypes.data, n, slice_bytes, None,
                              ctypes.c_double(rate), ctypes.byref(nxt), ctypes.byref(done), ns)
    return r, done.value, ns[0], ns[1]


for batched in (1, 0):
    fake.fake_batched(batched)
    dst[:] = 0
    r, done, issue, wait = paced(8, 2 * MIB)
    out[f"batched{batched}"] = [r, done, bool(np.array_equal(dst, src)), issue >= 0 and wait >= 0,
                                fake.fake_batches()]
fake.fake_batched(1)
fake.fake_fail_after(3)
dst[:] = 0
r, done, _, _ = paced(8, MIB)  # one range per slice: three slices, then the failure
out["fail"] = [r, done, bool(np.array_equal(dst[:3 * MIB], src[:3 * MIB])), int(dst[3 * MIB:].any())]
fake.fake_fail_after(-1)
nxt = ctypes.c_longlong(0)  # 4 + 4 slices of 1 MiB at 100 MiB/s, two calls: 7 gaps of 10 ms
t0 = time.monotonic()
paced(4, MIB, 100.0 * MIB, nxt)
paced(4, MIB, 100.0 * MIB, nxt)
out["rate_s"] = time.monotonic() - t0

steps, pool_pages, slots, batch = [48, 16, 64], 100, 90, 7
pool = [rng.integers(0, 256, pool_pages * k, dtype=np.uint8) for k in steps]
arena = [np.full(slots * k, 0xEE, np.uint8) for k in steps]
host = [np.zeros(batch * sum(steps), np.uint8) for _ in range(2)]
dev_stage = np.zeros(batch * sum(steps), np.uint8)  # ("device" memory: the stand-in's is the host's)
dev_pages = np.zeros(64, np.int64)
st = pg.GatherStage([a.ctypes.data for a in pool], steps, [a.ctypes.data for a in arena], [h.ctypes.data for h in host],
                    batch, pool_pages=pool_pages, slots=slots, threads=2, max_pages=64, fn=1,
                    dev_pages=dev_pages.ctypes.data, dev_stage=dev_stage.ctypes.data)
pages, pos = rng.permutation(pool_pages)[:40], rng.permutation(slots)[:40]
try:
    st.copy(pages, pos)  # (no table on the device yet)
    out["no_table"] = "copied"
except RuntimeError as exc:
    out["no_table"] = str(exc)
tab = st.table()
st.cfg.tab = tab.ctypes.data
st.copy(pages, pos)
ok = all((dst_.reshape(slots, k)[pos] == src_.reshape(-1, k)[pages]).all() for src_, dst_, k in zip(pool, arena, steps))
untouched = all((np.delete(dst_.reshape(slots, k), pos, axis=0) == 0xEE).all() for dst_, k in zip(arena, steps))
out["gather"] = [bool(ok), bool(untouched)]
st.close()
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run SCRIPT with the stand-in driver: its JSON."""
    d = tmp_path_factory.mktemp("fake_driver")
    so = str(d / "libcuda.so.1")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_libcuda.c")
    subprocess.run([CC, "-O2", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", "-o", so, src], check=True)
    path = [LAUNCHER_PATH] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = dict(os.environ, TRTLLM_ATRIUM_NATIVE_DIR=str(d / "native"), PYTHONPATH=os.pathsep.join(path))
    env.pop("TRTLLM_ATRIUM_PACER_NATIVE", None)
    r = subprocess.run([sys.executable, "-c", SCRIPT, so], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_native_loop_loads_on_the_stand_in_driver(run):
    assert run["lib"] and run["why"].startswith("native") and "batched True" in run["why"], run["why"]


def test_a_paced_copy_copies_every_byte_batched_or_range_by_range(run):
    assert run["batched1"] == [0, 8, True, True, 4]  # 4 slices of 2 MiB, each one batched call
    assert run["batched0"] == [0, 8, True, True, 0]  # refused: one copy per range


def test_a_failed_slice_says_what_completed_before_it(run):
    assert run["fail"] == [700, 3, True, 0]


def test_the_rate_holds_across_calls(run):
    assert run["rate_s"] >= 0.069


def test_the_page_gather_runs_its_kernel_path(run):
    assert run["gather"] == [True, True]
    assert "no table on the device" in run["no_table"]
