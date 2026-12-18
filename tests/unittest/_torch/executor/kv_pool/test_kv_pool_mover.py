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
"""kv_pool/mover.py on CPU, over a real anonymous arena: the per-width non-finite rules, writer-side signing, landing
and read-back checks, and the spec's fault injections -- a landed byte one bit off (refused), a BF16 region scanned
as e4m3 (only a wrong layout can make the mover do it, and then it reports false NaNs), a window page whose regions
straddle grain runs of a fragmented free list (signed and checked as the contiguous page). Plus the per-node thread
pools, the shared-memory task ring (torn records, wrap-around, another process producing), the engines' socket
(arena FDs as SCM_RIGHTS, results back), and the mover started by path without importing tensorrt_llm.

xxhash is required (the signatures are xxh3_64): without it the module is skipped."""

__extra_import_path__ = ["."]

import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from dataplane_fakes import FakeCuMemDriver, load_kv_pool

xxhash = pytest.importorskip("xxhash")
pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import (  # noqa: E402
    GroupSpec,
    PoolLayout,
    RegionSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import (  # noqa: E402
    GRAIN_BYTES,
    MESSAGES,
    Grains,
)

MIB = 1 << 20
SEG = 16 * MIB  # 32 grains per segment here
WIN, FA = 0, 1  # ours: layer group 0 is a window group
E4M3_BYTES, BF16_BYTES = 3014656, 655360
WIN_PAGE = E4M3_BYTES + BF16_BYTES  # 7 grains
#: finite BF16 values whose bytes include 0x7F / 0xFF (e4m3 NaN bytes): 0.996, -3.4e38, 7.97, -3.99
TRAP_BF16 = np.array([0x3F7F, 0xFF7F, 0x40FF, 0xC07F], dtype="<u2")
#: the false NaNs of a draft region of TRAP_BF16 read as e4m3: 5 of its every 8 bytes are 0x7F / 0xFF
TRAP_FALSE_NANS = int(
    np.isin(np.resize(TRAP_BF16, BF16_BYTES // 2).view(np.uint8), [0x7F, 0xFF]).sum()
)


def muse_layout(draft: str = "bf16") -> PoolLayout:
    win = GroupSpec(
        WIN,
        128,
        (RegionSpec(E4M3_BYTES, E4M3_BYTES, "e4m3"), RegionSpec(BF16_BYTES, BF16_BYTES, draft)),
    )
    fa = GroupSpec(
        FA, None, (RegionSpec(MIB // 2, MIB // 2, "e4m3"), RegionSpec(MIB // 2, MIB // 2, "e4m3"))
    )
    layout = PoolLayout(32, (win, fa))
    return layout.check_muse_spark() if draft == "bf16" else layout.check()


def fa_page(seed: int) -> bytes:
    return (
        np.random.default_rng(seed).integers(0, 0x7F, MIB, dtype=np.uint8).tobytes()
    )  # finite e4m3


def win_page(seed: int, draft: np.ndarray = None) -> bytes:
    rng = np.random.default_rng(seed)
    e4m3 = rng.integers(0, 0x7F, E4M3_BYTES, dtype=np.uint8)
    if draft is None:  # finite BF16: the top half of finite float32 values
        draft = (
            rng.standard_normal(BF16_BYTES // 2).astype(np.float32).view(np.uint32) >> 16
        ).astype("<u2")
    return e4m3.tobytes() + np.resize(draft, BF16_BYTES // 2).astype("<u2").tobytes()


def put(arena, runs, data: bytes) -> None:
    """Write `data` over the grain runs ([numa, segment, offset, count]) in order."""
    done = 0
    for numa, seg, off, count in runs:
        n = min(count * GRAIN_BYTES, len(data) - done)
        ctypes.memmove(
            arena.address(Grains(arena.machine, numa, seg, off, count)), data[done : done + n], n
        )
        done += n
    assert done == len(data)


def set_byte(arena, runs, pos: int, value: int) -> None:
    for numa, seg, off, count in runs:
        if pos < count * GRAIN_BYTES:
            ctypes.memmove(
                arena.address(Grains(arena.machine, numa, seg, off, count)) + pos, bytes([value]), 1
            )
            return
        pos -= count * GRAIN_BYTES
    raise IndexError(pos)


def task(kind, group, pages, **kw):
    return dict(
        kind=kind,
        machine="m0",
        group=group,
        pages=pages,
        task=kw.pop("task", 1),
        rid="r7",
        version=3,
        **kw,
    )


@pytest.fixture(params=["c", "numpy"])
def pool(request):
    """An arena on two nodes and a Mover over it -- on the C pass (where this machine builds it) and on the numpy
    pass: every check below holds on both, bit for bit."""
    if request.param == "c" and km.pass_info()["impl"] != "c":
        pytest.skip(f"no C pass here: {km.pass_info()['why']}")
    arena = ka.AnonArena.create("m0", {0: 4 * SEG, 1: 2 * SEG}, segment_bytes=SEG, lock=False)
    mover = km.Mover(
        arena, muse_layout(), threads={0: 2, 1: 1}, pages_per_job=2, pass_impl=request.param
    )
    assert mover.pass_info["impl"] == request.param
    yield arena, mover
    mover.close()
    arena.close()


# ---------------------------------------------------------------------------------------------------------------
# the scan


def test_each_element_width_has_its_own_non_finite_rule():
    e4m3 = np.array([0x00, 0x7E, 0x7F, 0x80, 0xFE, 0xFF, 0x3F], dtype=np.uint8)
    assert km.nonfinite(e4m3.tobytes(), "e4m3") == 2  # S.1111.111 only
    bf16 = np.array([0x7F80, 0xFF80, 0x7FC1, 0x7F7F, 0x0080, 0xFFFF, 0x3F80], dtype="<u2")
    assert km.nonfinite(bf16.tobytes(), "bf16") == 4  # +-Inf and NaNs: the exponent all ones
    as_fp32 = (bf16.astype(np.uint32) << 16).view(np.float32)
    assert km.nonfinite(bf16.tobytes(), "bf16") == int((~np.isfinite(as_fp32)).sum())
    rng = np.random.default_rng(3)
    for element, dtype in (("fp16", np.float16), ("fp32", np.float32)):
        raw = rng.integers(0, 256, 1 << 16, dtype=np.uint8).tobytes()
        assert km.nonfinite(raw, element) == int((~np.isfinite(np.frombuffer(raw, dtype))).sum())
    assert km.nonfinite(bytes([0xFF]) * 64, "u8") == 0  # bytes only: never scanned
    with pytest.raises(km.MoverError):
        km.nonfinite(b"\x00" * 4, "int4")  # no rule: never a guessed width
    with pytest.raises(km.MoverError):
        km.nonfinite(b"\x00" * 3, "bf16")


def test_bf16_read_as_e4m3_shows_false_nans_which_the_layout_widths_never_do():
    draft = np.resize(TRAP_BF16, BF16_BYTES // 2).tobytes()
    assert km.nonfinite(draft, "bf16") == 0  # finite BF16
    assert (
        km.nonfinite(draft, "e4m3") == TRAP_FALSE_NANS == BF16_BYTES * 5 // 8
    )  # worker.py:477-485's bug
    plan = km.PagePlan.of(muse_layout().group(WIN))
    assert plan.regions == ((0, E4M3_BYTES, "e4m3"), (E4M3_BYTES, BF16_BYTES, "bf16"))
    with pytest.raises(ValueError):
        muse_layout(
            draft="e4m3"
        ).check_muse_spark()  # the start-up assertion refuses the wrong width too


def test_every_answer_is_a_protocol_message():
    assert set(km.RESULT_OPS) <= set(MESSAGES) and "copied" in MESSAGES


def test_a_layout_whose_region_would_cut_elements_is_refused():
    with pytest.raises(km.MoverError, match="cuts elements"):
        km.PagePlan.of(GroupSpec(5, None, (RegionSpec(3, 3, "u8"), RegionSpec(4, 4, "bf16"))))
    with pytest.raises(km.MoverError, match="rule"):
        km.PagePlan.of(GroupSpec(5, None, (RegionSpec(4, 4, "int4"),)))
    layout = muse_layout()
    again = km.layout_from_doc(json.loads(json.dumps(km.layout_doc(layout))))
    assert again.fingerprint() == layout.fingerprint()


# ---------------------------------------------------------------------------------------------------------------
# sign / land / read-back


def fa_runs(n, numa=0, seg=0, first=0):
    return [[[numa, seg, first + 2 * i, 2]] for i in range(n)]


def test_sign_answers_the_xxh3_of_each_written_page_and_its_scan(pool):
    arena, mover = pool
    pages = fa_runs(5)
    data = [fa_page(i) for i in range(5)]
    for runs, d in zip(pages, data):
        put(arena, runs, d)
    op, fields, payload = mover.run(task("sign", FA, pages, meta={"first_block": 64}), timeout=30)
    assert op == "sig" and fields["ok"] and fields["pages"] == 5 and fields["bytes"] == 5 * MIB
    assert km.unpack_sigs(payload) == [xxhash.xxh3_64_intdigest(d) for d in data]
    assert (
        fields["nonfinite"] == 0
        and fields["bad"] == []
        and fields["regions"] == [["e4m3", 0], ["e4m3", 0]]
    )
    assert (fields["task"], fields["rid"], fields["version"], fields["meta"]) == (
        1,
        "r7",
        3,
        {"first_block": 64},
    )
    set_byte(arena, pages[2][0:1], MIB // 2 + 10, 0xFF)  # a NaN in page 2's second region
    op, fields, _ = mover.run(task("sign", FA, pages), timeout=30)
    assert (
        not fields["ok"]
        and fields["bad"] == [2]
        and fields["regions"] == [["e4m3", 0], ["e4m3", 1]]
    )


def test_a_window_snapshot_is_signed_with_bf16_rules_for_its_draft_region(pool):
    arena, mover = pool
    runs = [[[0, 1, 0, 7]], [[0, 1, 7, 7]]]
    pages = [win_page(1, TRAP_BF16), win_page(2)]
    for r, d in zip(runs, pages):
        put(arena, r, d)
    op, fields, payload = mover.run(task("sign", WIN, runs), timeout=30)
    assert (
        op == "win_landed" and fields["ok"] and fields["nonfinite"] == 0
    )  # no false NaN from 0x7F / 0xFF bytes
    assert fields["regions"] == [["e4m3", 0], ["bf16", 0]]
    assert km.unpack_sigs(payload) == [xxhash.xxh3_64_intdigest(d) for d in pages]
    set_byte(
        arena, runs[1], E4M3_BYTES, 0x80
    )  # the draft region's first element (little-endian) becomes
    set_byte(arena, runs[1], E4M3_BYTES + 1, 0x7F)  # 0x7F80: BF16 +Inf
    _, fields, _ = mover.run(task("sign", WIN, runs), timeout=30)
    assert (
        not fields["ok"]
        and fields["bad"] == [1]
        and fields["regions"] == [["e4m3", 0], ["bf16", 1]]
    )


def test_forcing_e4m3_on_the_draft_region_reports_false_nans(pool):
    """The ablation: a mover given a layout that calls the BF16 draft region e4m3 flags every finite element whose
    bytes hold 0x7F / 0xFF. The real layout (check_muse_spark) never does: the width comes from it, per region."""
    arena, _ = pool
    put(arena, [[0, 2, 0, 7]], win_page(5, TRAP_BF16))
    wrong = km.Mover(arena, muse_layout(draft="e4m3"), pass_impl=pool[1].pass_info["impl"])
    try:
        _, fields, _ = wrong.run(task("sign", WIN, [[[0, 2, 0, 7]]]), timeout=30)
        assert not fields["ok"] and fields["regions"] == [["e4m3", 0], ["e4m3", TRAP_FALSE_NANS]]
    finally:
        wrong.close()


def test_a_landing_one_bit_off_is_refused_and_an_exact_one_passes(pool):
    arena, mover = pool
    pages = fa_runs(6, numa=0, seg=2)
    data = [fa_page(10 + i) for i in range(6)]
    want = km.pack_sigs([xxhash.xxh3_64_intdigest(d) for d in data])  # the writer's signatures
    for runs, d in zip(pages, data):
        put(arena, runs, d)
    op, fields, _ = mover.run(task("land", FA, pages), want, timeout=30)
    assert (
        op == "landed"
        and fields["ok"]
        and fields["mismatch"] == []
        and fields["mismatch_pages"] == 0
    )
    byte = data[3][777]
    set_byte(
        arena, pages[3], 777, byte ^ 0x01
    )  # one bit, still finite: only the signature can see it
    op, fields, _ = mover.run(task("land", FA, pages), want, timeout=30)
    assert not fields["ok"] and fields["mismatch"] == [3] and fields["mismatch_pages"] == 1
    assert fields["nonfinite"] == 0 and fields["first"][0][0] == 3
    op, fields, _ = mover.run(task("readback", FA, pages), want, timeout=30)
    assert op == "verified" and not fields["ok"] and fields["mismatch"] == [3]
    set_byte(arena, pages[3], 777, byte)
    assert mover.run(task("readback", FA, pages), want, timeout=30)[1]["ok"]


def test_checks_that_cannot_be_made_as_asked_are_refused_never_passed(pool):
    arena, mover = pool
    pages = fa_runs(2)
    want = km.pack_sigs([1, 2])
    cases = {
        "no writer signatures": (task("land", FA, pages), b""),
        "one signature short": (task("readback", FA, pages), km.pack_sigs([1])),
        "another machine's grains": (dict(task("land", FA, pages), machine="m9"), want),
        "runs short of a page": (task("land", FA, [[[0, 0, 0, 1]], [[0, 0, 2, 2]]]), want),
        "grains outside the arena": (task("land", FA, [[[0, 9, 0, 2]], [[0, 0, 2, 2]]]), want),
        "unknown group": (task("sign", 7, pages), b""),
        "unknown kind": (task("hash", FA, pages), b""),
        "no pages": (task("land", FA, []), b""),
    }
    for why, (header, payload) in cases.items():
        _, fields, _ = mover.run(header, payload, timeout=30)
        assert fields["ok"] is False and fields["error"].startswith("refused"), why
    assert mover.stats()["kinds"]["land"]["refused"] == 5


def test_a_window_page_split_across_grain_runs_is_signed_and_checked_as_the_contiguous_page(pool):
    """The free list had no 7 grains in a row: the page sits in three runs on two segments, out of order, and the
    region boundary (byte 3,014,656) falls inside the third run. A second shape puts the BF16 region across two runs.
    Signatures equal the contiguous page's; a NaN either side of the boundary is counted in its own region."""
    arena, mover = pool
    shapes = [
        [
            [0, 3, 20, 3],
            [0, 0, 30, 2],
            [0, 2, 25, 2],
        ],  # grains 0-2 | 3-4 | 5-6 (boundary in grain 5)
        [[1, 1, 0, 6], [1, 0, 31, 1]],
    ]  # the BF16 region: 131,072 B in run one, 524,288 B in run two
    data = win_page(9)
    for runs in shapes:
        put(arena, runs, data)
    want = km.pack_sigs([xxhash.xxh3_64_intdigest(data)] * 2)
    _, signed, payload = mover.run(task("sign", WIN, shapes), timeout=30)
    assert signed["ok"] and payload == want
    assert mover.run(task("land", WIN, shapes), want, timeout=30)[1]["ok"]
    set_byte(arena, shapes[0], E4M3_BYTES - 1, 0x7F)  # the last e4m3 byte: NaN
    set_byte(arena, shapes[0], E4M3_BYTES, 0x80)  # the first BF16 element: 0xFF80, -Inf
    set_byte(arena, shapes[0], E4M3_BYTES + 1, 0xFF)
    set_byte(
        arena, shapes[1], WIN_PAGE - 2, 0x80
    )  # the last BF16 element, in the second run: 0x7F80, +Inf
    set_byte(arena, shapes[1], WIN_PAGE - 1, 0x7F)
    _, fields, _ = mover.run(task("land", WIN, shapes), want, timeout=30)
    assert not fields["ok"] and fields["mismatch"] == [0, 1] and fields["bad"] == [0, 1]
    assert fields["regions"] == [["e4m3", 1], ["bf16", 2]]


def test_pages_on_both_nodes_run_on_each_node_pool_in_jobs(pool):
    arena, mover = pool
    pages = fa_runs(4, numa=0, seg=3) + fa_runs(3, numa=1, seg=1)
    data = [fa_page(30 + i) for i in range(7)]
    for runs, d in zip(pages, data):
        put(arena, runs, d)
    _, fields, payload = mover.run(task("sign", FA, pages), timeout=30)
    assert fields["ok"] and km.unpack_sigs(payload) == [xxhash.xxh3_64_intdigest(d) for d in data]
    nodes = mover.stats()["nodes"]
    assert nodes[0]["bytes"] == 4 * MIB and nodes[0]["jobs"] == 2 and nodes[0]["threads"] == 2
    assert nodes[1]["bytes"] == 3 * MIB and nodes[1]["jobs"] == 2 and nodes[1]["gbps_per_core"] > 0


def test_workers_are_pinned_to_their_node_cores():
    arena = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    cpu = sorted(os.sched_getaffinity(0))[-1]
    # the Python path's workers (the native core's: test_kv_pool_mover_native)
    mover = km.Mover(arena, muse_layout(), threads=1, cpus={0: [cpu]}, native=False)
    try:
        seen = mover._pools[0].submit(lambda: sorted(os.sched_getaffinity(0))).result()
        assert seen == [cpu] and mover.stats()["nodes"][0]["cpus"] == [cpu]
    finally:
        mover.close()
        arena.close()


# ---------------------------------------------------------------------------------------------------------------
# the task ring


def test_the_ring_keeps_order_across_its_end_and_never_drops():
    ring = km.TaskRing(4096)
    reader = km.TaskRing(fd=ring.fd)  # the consumer's own mapping of the same memfd
    sent, got = [], []
    rng = np.random.default_rng(1)
    for i in range(400):
        payload = bytes(rng.integers(0, 256, int(rng.integers(0, 700)), dtype=np.uint8))
        while not ring.put({"i": i}, payload):
            got.append(reader.get())
        sent.append(({"i": i}, payload))
        if rng.random() < 0.4:
            item = reader.get()
            if item is not None:
                got.append(item)
    while (item := reader.get()) is not None:
        got.append(item)
    assert got == sent and ring.backlog() == 0
    with pytest.raises(km.MoverError):
        ring.put({}, b"x" * 4096)  # larger than half the ring


def test_a_record_is_taken_only_once_its_bytes_match_their_crc():
    """A consumer on a weakly ordered CPU may see the head counter before the record's bytes: it must wait, not
    take a torn record."""
    ring = km.TaskRing(4096)
    reader = km.TaskRing(fd=ring.fd)
    assert ring.put({"op": "x"}, b"payload")
    body = km.RING_HEADER + km._REC.size + 4  # the first header byte of the record's JSON
    keep = ring._map[body]
    ring._map[body] = keep ^ 0x20  # as if this byte were not visible yet
    assert reader.get() is None and reader.backlog() > 0
    ring._map[body] = keep
    assert reader.get() == ({"op": "x"}, b"payload")
    full = km.TaskRing(4096)
    assert full.put({}, b"a" * 1500) and full.put({}, b"b" * 1500)
    assert not full.put(
        {}, b"c" * 1500, timeout=0.01
    )  # no room: the producer is told, nothing is lost


def test_another_process_produces_into_the_ring():
    ring = km.TaskRing(1 << 16)
    pkg = os.path.dirname(km.__file__)
    child = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('kv_pool', {os.path.join(pkg, '__init__.py')!r}, "
        f"submodule_search_locations=[{pkg!r}])\n"
        "pkg = importlib.util.module_from_spec(spec); sys.modules['kv_pool'] = pkg; spec.loader.exec_module(pkg)\n"
        "from kv_pool import mover\n"
        f"r = mover.TaskRing(fd={ring.fd})\n"
        "for i in range(300):\n"
        "    assert r.put({'i': i}, bytes([i % 256]) * (i % 97), timeout=10)\n"
        "print('TRTLLM', any(m.split('.')[0] == 'tensorrt_llm' for m in sys.modules))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", child],
        pass_fds=[ring.fd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    got, deadline = [], time.monotonic() + 60
    while len(got) < 300 and time.monotonic() < deadline:
        item = ring.get()
        if item is None:
            time.sleep(0.001)
        else:
            got.append(item)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    assert "TRTLLM False" in out  # the ring (and the mover) load without tensorrt_llm
    assert got == [({"i": i}, bytes([i % 256]) * (i % 97)) for i in range(300)]


# ---------------------------------------------------------------------------------------------------------------
# the engines' socket


def short_socket_path(name: str) -> str:
    return (
        f"/tmp/kvpm-{os.getpid()}-{name}.sock"  # AF_UNIX paths are short; the file itself is empty
    )


def test_an_engine_attaches_gets_the_arena_by_fd_and_its_results_back():
    owner = ka.CuMemArena.create(
        "m0", {0: 2 * SEG}, devices_by_numa={0: [0]}, segment_bytes=SEG, driver=FakeCuMemDriver()
    )
    layout = muse_layout()
    mover = km.Mover(owner, layout, threads=2)
    to_directory = []
    path = short_socket_path("attach")
    server = km.MoverServer(mover, path, directory=lambda op, f, p: to_directory.append((op, f, p)))
    link = None
    try:
        with pytest.raises(km.MoverError, match="refused"):
            km.MoverLink(path, fingerprint="0" * 32, rank=9)
        link = km.MoverLink(path, fingerprint=layout.fingerprint(), rank=1, role="ctx")
        mine = link.import_arena(
            device=0, driver=FakeCuMemDriver()
        )  # by the POSIX FDs the mover passed
        pages = fa_runs(3, seg=1)
        data = [fa_page(50 + i) for i in range(3)]
        for runs, d in zip(
            pages, data
        ):  # what this engine's copy engine wrote (its D2H, after its event)
            put(mine, runs, d)
        results, done = [], threading.Event()

        def on_result(op, fields, payload):
            results.append((op, fields, payload))
            done.set()

        link.post({"kind": "sign", "group": FA, "pages": pages, "rid": "q1"}, on_result=on_result)
        assert done.wait(30)
        op, fields, payload = results[0]
        assert (
            op == "sig"
            and fields["ok"]
            and km.unpack_sigs(payload) == [xxhash.xxh3_64_intdigest(d) for d in data]
        )
        done.clear()
        link.post(
            {"kind": "readback", "group": FA, "pages": pages, "rid": "q1"},
            payload,
            on_result=on_result,
        )
        assert done.wait(30) and results[1][0] == "verified" and results[1][1]["ok"]
        server.on_directory(
            {"op": "copied", "task": 77, "group": FA, "pages": pages, "rid": "g5", "version": 2},
            payload,
        )
        server.on_directory({"op": "gen_end", "rid": "g5"})
        deadline = time.monotonic() + 30
        while len(to_directory) < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        answers = {
            op: fields for op, fields, _ in to_directory
        }  # each worker thread replies on its own
        assert sorted(answers) == ["landed", "sig", "verified"]
        assert (
            answers["landed"]["task"] == 77
            and answers["landed"]["ok"]
            and answers["verified"]["ok"]
        )
        assert server.counts == {
            "attached": 1,
            "refused": 1,
            "tasks": 2,
            "copied": 1,
            "ignored": 1,
            "stuck": 0,
        }
        mine.close()
    finally:
        if link is not None:
            link.close()
        server.close()
        mover.close()
        owner.close()
    assert not os.path.exists(path)


def test_the_mover_runs_by_path_without_tensorrt_llm():
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    child = (
        "import runpy, sys\n"
        "sys.argv = ['mover.py', '--bench', '--bench-mib', '8', '--threads', '1,2']\n"
        "try:\n"
        f"    runpy.run_path({script!r}, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    assert not e.code, e.code\n"
        "print('TRTLLM', any(m.split('.')[0] == 'tensorrt_llm' for m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-B", "-c", child], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    rows = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    assert [r["threads"] for r in rows] == [1, 2] and all(r["gbps_per_core"] > 0 for r in rows)
    assert "TRTLLM False" in out.stdout


def json_rows(path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.startswith("{")]


def rows_with(path, keys, timeout: float = 60.0, proc=None) -> list:
    """The first JSON line holding each of `keys`, in that order (a mover prints `listening`, then its started line
    with the `selftest`, then `serving`; or `error`)."""
    deadline = time.monotonic() + timeout
    while True:
        exited = (
            proc is not None and proc.poll() is not None
        )  # before the read: then it read all there will be
        rows = json_rows(path)
        found = [next((r for r in rows if key in r), None) for key in keys]
        if all(r is not None for r in found):
            return found
        if exited or time.monotonic() > deadline:
            raise AssertionError(
                f"{path}: no JSON lines with {keys} (exited: {exited}): {open(path).read()[-3000:]}"
            )
        time.sleep(0.05)


def test_the_mover_serves_by_path_and_reports_that_it_never_imported_tensorrt_llm(tmp_path):
    layout = muse_layout()
    path = short_socket_path("main")
    cfg = {
        "machine": "m0",
        "arena": "anon",
        "numa_bytes": {"0": 2 * SEG},
        "segment_bytes": SEG,
        "layout": km.layout_doc(layout),
        "socket": path,
        "threads": 2,
    }
    (tmp_path / "mover.json").write_text(json.dumps(cfg))
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    with open(tmp_path / "mover.out", "w") as out:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                script,
                "--config",
                str(tmp_path / "mover.json"),
                "--no-directory",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    try:
        listening, started, serving = rows_with(
            tmp_path / "mover.out", ("listening", "selftest", "serving")
        )
        assert (
            started["tensorrt_llm"] is False
            and serving["tensorrt_llm"] is False
            and started["pid"] == proc.pid
        )
        assert (
            started["selftest"]["ok"]
            and started["arena"]["kind"] == "anon"
            and serving["serving"] == path
        )
        assert (
            listening["listening"] == path
            and listening["engines"] == 0
            and serving["answered"] == 0
        )
        assert started["attach"]["expected"] == 0 and not started["attach"]["timed_out"]
        link = km.MoverLink(path, fingerprint=layout.fingerprint(), rank=0, role="cpu-test")
        try:
            view = link.import_arena()  # a private arena: reached with process_vm_writev / readv
            data = fa_page(77)
            src = ctypes.create_string_buffer(data, len(data))
            view.write(Grains("m0", 0, 1, 4, 2), ctypes.addressof(src), len(data))
            got, done = [], threading.Event()
            link.post(
                {"kind": "sign", "group": FA, "pages": [[[0, 1, 4, 2]]]},
                on_result=lambda op, fields, payload: (
                    got.append((op, fields, payload)),
                    done.set(),
                ),
            )
            assert done.wait(30)
            assert got[0][0] == "sig" and km.unpack_sigs(got[0][2]) == [
                xxhash.xxh3_64_intdigest(data)
            ]
        finally:
            link.close()
    finally:
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=60)
    assert rc == 0 and not os.path.exists(path)


# ---------------------------------------------------------------------------------------------------------------
# attach, then plan: the arena is sized once the engines are loaded; they wait for it


def engines_attaching(path, layout, ranks, role="ctx"):
    """Fake engines: each attaches from its own thread (a MoverLink blocks until the mover answers).
    Returns ({rank: link}, {rank: error}, threads)."""
    links, errors = {}, {}

    def engine(rank):
        try:
            links[rank] = km.MoverLink(path, fingerprint=layout.fingerprint(), rank=rank, role=role)
        except Exception as exc:  # noqa: BLE001 - the test reads it
            errors[rank] = exc

    threads = [threading.Thread(target=engine, args=(r,), daemon=True) for r in ranks]
    for t in threads:
        t.start()
    return links, errors, threads


def test_attaches_wait_for_the_arena_and_are_answered_once_it_is_there():
    layout = muse_layout()
    path = short_socket_path("held")
    with pytest.raises(km.MoverError, match="fingerprint"):
        km.MoverServer(None, path)
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    links, errors, threads = engines_attaching(path, layout, (0, 1))
    arena = mover = None
    try:
        with pytest.raises(
            km.MoverError, match="F16"
        ):  # a wrong layout is refused at once, arena or not
            km.MoverLink(path, fingerprint="0" * 32, rank=9)
        held, timed_out = server.wait_attached(2, 30)
        assert (
            not timed_out
            and sorted(a["rank"] for a in held) == [0, 1]
            and {a["role"] for a in held} == {"ctx"}
        )
        time.sleep(0.3)
        assert (
            not links and not errors and all(t.is_alive() for t in threads)
        )  # blocked: no arena yet
        server.from_directory({"op": "gen_end", "rid": "g1"})  # waits with them
        assert server.counts["ignored"] == 0
        arena = ka.AnonArena.create("m0", {0: 2 * SEG}, segment_bytes=SEG, lock=False)
        mover = km.Mover(arena, layout, threads=1)
        assert server.start(mover) == 2 and server.counts["ignored"] == 1
        for t in threads:
            t.join(30)
        assert not errors and sorted(links) == [0, 1]
        assert all(
            link.machine == "m0" and link.export["kind"] == "anon" for link in links.values()
        )
        links[2] = km.MoverLink(
            path, fingerprint=layout.fingerprint(), rank=2
        )  # after start: answered at once
        view = links[2].import_arena()
        data = fa_page(5)
        src = ctypes.create_string_buffer(data, len(data))
        view.write(Grains("m0", 0, 1, 4, 2), ctypes.addressof(src), len(data))
        got, done = [], threading.Event()
        links[0].post(
            {"kind": "sign", "group": FA, "pages": [[[0, 1, 4, 2]]]},
            on_result=lambda op, fields, payload: (got.append((op, payload)), done.set()),
        )
        assert (
            done.wait(30)
            and got[0][0] == "sig"
            and km.unpack_sigs(got[0][1]) == [xxhash.xxh3_64_intdigest(data)]
        )
        assert server.counts["attached"] == 3 and server.counts["refused"] == 1
        with pytest.raises(km.MoverError, match="already started"):
            server.start(mover)
    finally:
        for link in links.values():
            link.close()
        server.close()
        if mover is not None:
            mover.close()
        if arena is not None:
            arena.close()


def test_on_timeout_the_mover_plans_with_those_that_came_and_a_mover_that_cannot_start_refuses_them():
    layout = muse_layout()
    path = short_socket_path("timeout")
    server = km.MoverServer(None, path, fingerprint=layout.fingerprint())
    links, errors, threads = engines_attaching(path, layout, (3,), role="gen")
    try:
        assert server.wait_attached(1, 30)[1] is False
        t0 = time.monotonic()
        held, timed_out = server.wait_attached(4, 0.3)
        assert timed_out and [a["rank"] for a in held] == [3] and time.monotonic() - t0 >= 0.3
        assert server.refuse_held("the plan leaves no arena") == 1
        threads[0].join(30)
        assert not links and "the plan leaves no arena" in str(errors[3])
        links2, errors2, threads2 = engines_attaching(path, layout, (5,))
        assert server.wait_attached(1, 30)[1] is False
    finally:
        server.close()  # an engine still waiting hears that the mover closed
    threads2[0].join(30)
    assert not links2 and "closed" in str(errors2[5]) and server.counts["refused"] == 2


def start_mover(tmp_path, cfg, name="mover", env=None):
    (tmp_path / f"{name}.json").write_text(json.dumps(cfg))
    script = os.path.join(os.path.dirname(km.__file__), "mover.py")
    with open(tmp_path / f"{name}.out", "w") as out:
        return subprocess.Popen(
            [
                sys.executable,
                "-B",
                script,
                "--config",
                str(tmp_path / f"{name}.json"),
                "--no-directory",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
        )


def test_the_mover_by_path_plans_only_once_its_engines_attached_and_refuses_them_after_the_attach_timeout(
    tmp_path,
):
    layout = muse_layout()
    base = {
        "machine": "m0",
        "arena": "anon",
        "numa_bytes": {"0": 2 * SEG},
        "segment_bytes": SEG,
        "layout": km.layout_doc(layout),
        "threads": 1,
    }
    path = short_socket_path("wait")
    proc = start_mover(tmp_path, dict(base, socket=path, engines=2, attach_timeout_s=120))
    engines = []
    try:
        (listening,) = rows_with(tmp_path / "mover.out", ("listening",), proc=proc)
        assert listening["engines"] == 2 and listening["pid"] == proc.pid
        engines.append(engines_attaching(path, layout, (0,), role="gen"))
        time.sleep(1.0)  # one of two: nothing planned, nobody answered
        assert (
            not [r for r in json_rows(tmp_path / "mover.out") if "selftest" in r]
            and not engines[0][0]
        )
        engines.append(engines_attaching(path, layout, (1,), role="gen"))
        started, serving = rows_with(tmp_path / "mover.out", ("selftest", "serving"), proc=proc)
        for _, _, threads in engines:
            threads[0].join(30)
        assert (
            sorted(r for links, _, _ in engines for r in links) == [0, 1]
            and serving["answered"] == 2
        )
        assert not [e for _, errors, _ in engines for e in errors.values()]
        attach = started["attach"]
        assert (
            attach["attached"] == 2
            and not attach["timed_out"]
            and sorted(attach["ranks"]) == [0, 1]
        )
        assert (
            started["rss_gib"]["VmRSS"] > 0 and "RssAnon" in started["rss_gib"]
        )  # the mover's own memory
    finally:
        for links, _, _ in engines:
            for link in links.values():
                link.close()
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=60)
    assert rc == 0 and not os.path.exists(path)
    # two expected, one comes: after attach_timeout_s the mover refuses it, loudly, plans nothing and exits 2
    path = short_socket_path("late")
    proc = start_mover(
        tmp_path, dict(base, socket=path, engines=2, attach_timeout_s=2.0), name="late"
    )
    links, errors, threads = engines_attaching(path, layout, (7,), role="ctx")
    threads[0].join(60)
    rc = proc.wait(timeout=60)
    late, error = rows_with(tmp_path / "late.out", ("attach_timeout", "error"))
    assert rc == 2 and not links and "attach timeout: 1 of 2 engines attached" in str(errors[7])
    assert (
        late["attach_timeout"]["ranks"] == [7]
        and error["refused"] == 1
        and not os.path.exists(path)
    )
    assert "ATTACH TIMEOUT: 1 of 2 engines attached" in (tmp_path / "late.out").read_text()
    assert not [
        r for r in json_rows(tmp_path / "late.out") if "selftest" in r
    ]  # nothing planned, nothing made


def test_a_mover_by_path_whose_plan_leaves_no_arena_refuses_its_engines_and_exits_2(tmp_path):
    layout = muse_layout()
    path = short_socket_path("noplan")
    plan = {
        "growth_gib": 1 << 30,
        "floor_gib": 25,
    }  # more than any node has: the rule lends nothing
    proc = start_mover(
        tmp_path,
        {
            "machine": "m0",
            "arena": "anon",
            "numa_plan": plan,
            "segment_bytes": SEG,
            "layout": km.layout_doc(layout),
            "socket": path,
            "engines": 1,
        },
    )
    links, errors, threads = engines_attaching(path, layout, (0,))
    threads[0].join(60)
    rc = proc.wait(timeout=60)
    text = (tmp_path / "mover.out").read_text()
    assert (
        rc == 2
        and not links
        and "could not start" in str(errors[0])
        and "leaves no arena" in str(errors[0])
    )
    assert (
        "plan by MemAvailable" in text and "by free + clean file" in text
    )  # both numbers, every time
    (error,) = rows_with(tmp_path / "mover.out", ("error",))
    assert error["refused"] == 1 and not os.path.exists(path)


def test_a_mover_that_requires_the_c_pass_and_cannot_build_it_refuses_its_engines(tmp_path):
    """require_pass c: a C pass that cannot be built or verified -- here no compiler -- is no
    numpy fallback: said before the mover listens (a launcher can stop at once), every engine that attaches refused
    with the reason, no arena made, rc 2."""
    layout = muse_layout()
    path = short_socket_path("needc")
    env = dict(
        os.environ,
        CC=str(tmp_path / "no-such-cc"),
        TRTLLM_KV_POOL_PASS_CACHE=str(tmp_path / "empty-cache"),
        TRTLLM_KV_POOL_MOVER_NATIVE="0",
    )  # (the C pass's requirement; a native mover's pass is its core's)
    proc = start_mover(
        tmp_path,
        {
            "machine": "m0",
            "arena": "anon",
            "numa_bytes": {"0": 2 * SEG},
            "segment_bytes": SEG,
            "layout": km.layout_doc(layout),
            "socket": path,
            "engines": 1,
            "require_pass": "c",
        },
        env=env,
    )
    links, errors, threads = engines_attaching(path, layout, (0,))
    threads[0].join(60)
    rc = proc.wait(timeout=60)
    rows = json_rows(tmp_path / "mover.out")
    assert (
        rc == 2
        and not links
        and "require_pass c" in str(errors[0])
        and "no-such-cc" in str(errors[0])
    )
    assert "error" in rows[0] and "listening" not in rows[0] and rows[0]["pass"]["impl"] == "numpy"
    assert not [r for r in rows if "selftest" in r] and not os.path.exists(
        path
    )  # nothing made, socket gone
    # without require_pass the same mover checks on numpy, loudly, and serves
    proc = start_mover(
        tmp_path,
        {
            "machine": "m0",
            "arena": "anon",
            "numa_bytes": {"0": 2 * SEG},
            "segment_bytes": SEG,
            "layout": km.layout_doc(layout),
            "socket": path,
            "engines": 0,
        },
        name="fallback",
        env=env,
    )
    try:
        started, serving = rows_with(tmp_path / "fallback.out", ("selftest", "serving"), proc=proc)
        assert started["pass"]["impl"] == "numpy" and "no-such-cc" in started["pass"]["why"]
        assert "WARNING: pass: numpy" in (tmp_path / "fallback.out").read_text()
    finally:
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=60) == 0


def test_a_planned_arena_is_sized_by_the_mainline_donors_rule():
    rule = km.host_lend_rule()
    sock = rule.SocketSnapshot
    # a context head node when its donor started: mainline lent 204 GiB there (node-bound)
    off = rule.NodeSnapshot(
        254.4,
        [sock("node0", 44.6, 127.2, 0.0, 0.0, 31.1), sock("node1", 195.0, 6.3, 0.1, 0.0, 30.7)],
        5.1,
        362,
    )
    mainline = {"growth_gib": 25, "floor_gib": 25, "cap_gib": 320, "min_gib": 16}
    _, report = km.plan_numa_bytes(mainline, 2 << 30, snapshot=off, rule=rule)
    assert report["lend_gib"] == 204 and report["binding"] == "node"
    # pooled there: its ctx workers mount no 4 x 96 GiB Mooncake segments and their 4 x 4 GiB copy-on-save rings are
    # in the arena -- 400 GiB more, 200 on each socket; the cap grows by as much
    m1 = rule.NodeSnapshot(
        654.4,
        [sock("node0", 244.6, 127.2, 0.0, 0.0, 31.1), sock("node1", 395.0, 6.3, 0.1, 0.0, 30.7)],
        5.1,
        362,
    )
    numa, report = km.plan_numa_bytes(dict(mainline, cap_gib=720), 2 << 30, snapshot=m1, rule=rule)
    assert report["lend_gib"] == 604 == 204 + 4 * 96 + 4 * 4 and report["rounding_gib"] == 0
    assert numa == {
        0: 302 << 30,
        1: 302 << 30,
    }  # equal shares per socket, as Mooncake binds a donor's segment
    numa16, report16 = km.plan_numa_bytes(
        dict(mainline, cap_gib=720), 16 << 30, snapshot=m1, rule=rule
    )
    assert (
        numa16 == {0: 288 << 30, 1: 288 << 30} and report16["rounding_gib"] == 28
    )  # 16 GiB segments lose 28 GiB
    # planned before the engines start: their footprint comes off MemAvailable and off every socket
    _, before = km.plan_numa_bytes(
        dict(mainline, cap_gib=720, engines_gib=100), 2 << 30, snapshot=m1, rule=rule
    )
    assert before["mem_available_gib"] == 554.4 and before["lend_gib"] == 504
    with pytest.raises(km.MoverError):
        km.plan_numa_bytes({"floor_gib": 25}, 2 << 30, snapshot=m1, rule=rule)


GIB_KB = 1 << 20  # kB in a GiB


def fake_node_tree(root, *, available, sockets, dying=0, pagesize=4096) -> dict:
    """/proc/meminfo, /sys/devices/system/node/node*/meminfo, /proc/zoneinfo and cgroup.stat as host_lend_plan
    reads them, GiB: `sockets` [(free, active file, inactive file, dirty, writeback, high watermark)], plus a GPU
    node without memory (not a socket). Returns read_snapshot's paths."""
    root.mkdir(parents=True, exist_ok=True)
    kb = lambda gib: int(gib * GIB_KB)  # noqa: E731
    total_free = sum(s[0] for s in sockets)
    (root / "meminfo").write_text(
        f"MemTotal:       {kb(1000)} kB\nMemFree:        {kb(total_free)} kB\n"
        f"MemAvailable:   {kb(available)} kB\nPercpu:         {kb(2)} kB\n"
    )
    zones = []
    for i, (free, active, inactive, dirty, writeback, wm_high) in enumerate(sockets):
        (root / "node" / f"node{i}").mkdir(parents=True)
        (root / "node" / f"node{i}" / "meminfo").write_text(
            f"Node {i} MemTotal:       {kb(480)} kB\nNode {i} MemFree:        {kb(free)} kB\n"
            f"Node {i} Active(file):   {kb(active)} kB\nNode {i} Inactive(file): {kb(inactive)} kB\n"
            f"Node {i} Dirty:          {kb(dirty)} kB\nNode {i} Writeback:      {kb(writeback)} kB\n"
        )
        zones.append(
            f"Node {i}, zone   Normal\n  pages free     4\n        min      1\n        low      2\n"
            f"        high     {int(wm_high * (1 << 30)) // pagesize}\n"
        )
    gpu = len(sockets)
    (root / "node" / f"node{gpu}").mkdir(parents=True)
    (root / "node" / f"node{gpu}" / "meminfo").write_text(f"Node {gpu} MemTotal:       0 kB\n")
    (root / "zoneinfo").write_text("".join(zones))
    (root / "cgroup").mkdir()
    (root / "cgroup" / "cgroup.stat").write_text(
        f"nr_descendants 40\nnr_dying_descendants {dying}\n"
    )
    return {
        "meminfo": str(root / "meminfo"),
        "node_root": str(root / "node"),
        "zoneinfo": str(root / "zoneinfo"),
        "cgroup_root": str(root / "cgroup"),
        "pagesize": pagesize,
    }


#: MemAvailable 300 GiB; socket 0: 150 free + 95 clean file (100 file, 4 dirty, 1 writeback); socket 1: 160 + 50
NODE = {"available": 300, "sockets": [(150, 60, 40, 4, 1, 1.0), (160, 30, 20, 0, 0, 1.0)]}


def test_the_free_clean_file_basis_plans_from_free_and_clean_file_pages_and_both_are_reported(
    tmp_path,
):
    rule = km.host_lend_rule()
    snap = rule.read_snapshot(**fake_node_tree(tmp_path / "clean", **NODE))
    assert [s.name for s in snap.sockets] == ["node0", "node1"] and snap.mem_available == 300.0
    plan = {"growth_gib": 15, "floor_gib": 25, "cap_gib": 720}
    seg = 4 << 30
    # rooms: 150 + 95 - 1 - 8 = 236 and 160 + 50 - 1 - 8 = 201, so 2 x 201 = 402 for the sockets
    both = {
        "memavailable": {
            "lend_gib": 260,
            "binding": "node",
            "node_limit_gib": 260.0,
        },  # 300 - 15 - 25
        "free_clean_file": {"lend_gib": 402, "binding": "socket", "node_limit_gib": 415.0},
    }  # 455 - 40
    numa, report = km.plan_numa_bytes(
        plan, seg, snapshot=snap, rule=rule
    )  # the default: mainline's rule
    assert report["basis"] == "memavailable" and report["by_basis"] == both
    assert report["mem_available_gib"] == 300.0 and report["free_clean_file_gib"] == 455.0
    assert (
        numa == {0: 128 << 30, 1: 128 << 30} and report["rounding_gib"] == 4
    )  # 130 a socket, 4 GiB segments
    numa, report = km.plan_numa_bytes(
        dict(plan, basis="free_clean_file"), seg, snapshot=snap, rule=rule
    )
    assert (
        report["basis"] == "free_clean_file"
        and report["by_basis"] == both
        and report["lend_gib"] == 402
    )
    assert (
        report["binding"] == "socket"
        and numa == {0: 200 << 30, 1: 200 << 30}
        and report["rounding_gib"] == 2
    )
    _, capped = km.plan_numa_bytes(
        dict(plan, basis="free_clean_file", cap_gib=300), seg, snapshot=snap, rule=rule
    )
    assert capped["lend_gib"] == 300 and capped["binding"] == "cap"
    # a reference arm's share: half the rule's lend (its store services, sized after the arena, take the rest)
    numa, half = km.plan_numa_bytes(dict(plan, share=0.5), seg, snapshot=snap, rule=rule)
    assert (
        half["rule_lend_gib"] == 260
        and half["lend_gib"] == 130
        and numa == {0: 64 << 30, 1: 64 << 30}
    )
    assert half["rounding_gib"] == 2 and half["by_basis"] == both
    for bad in (0, 1.5):
        with pytest.raises(km.MoverError, match="share"):
            km.plan_numa_bytes(dict(plan, share=bad), seg, snapshot=snap, rule=rule)
    assert km.memory_now(plan, snapshot=snap, rule=rule) == {
        "mem_available_gib": 300.0,
        "free_clean_file_gib": 455.0,
    }
    with pytest.raises(km.MoverError, match="basis"):
        km.plan_numa_bytes(dict(plan, basis="memfree"), seg, snapshot=snap, rule=rule)
    # a dirty node (dying cgroups): 70 GiB more floor and half its clean file pages, on either basis
    dirty = rule.read_snapshot(**fake_node_tree(tmp_path / "dirty", dying=5000, **NODE))
    _, report = km.plan_numa_bytes(
        dict(plan, basis="free_clean_file"), seg, snapshot=dirty, rule=rule
    )
    assert report["dirty"] and report["free_clean_file_gib"] == 382.5  # 150 + 47.5 + 160 + 25
    assert report["by_basis"] == {
        "memavailable": {"lend_gib": 190, "binding": "node", "node_limit_gib": 190.0},
        "free_clean_file": {"lend_gib": 272, "binding": "node", "node_limit_gib": 272.5},
    }


def test_per_socket_sizes_each_numa_node_from_its_own_socket_and_both_rules_are_reported(tmp_path):
    """Mainline's NUMA-segmented mount sizes both sockets to the smaller one's room. A host arena is not lock-step
    memory, so per_socket sizes each node from its own socket (off by default)."""
    rule = km.host_lend_rule()
    sockets = [
        (120, 0, 0, 0, 0, 0.0),
        (328, 0, 0, 0, 0, 0.0),
    ]  # one socket far fuller than the other
    snap = rule.read_snapshot(**fake_node_tree(tmp_path / "asym", available=600, sockets=sockets))
    plan = {"growth_gib": 15, "floor_gib": 25, "cap_gib": 720}
    seg = 4 << 30
    # rooms 120 - 8 = 112 and 328 - 8 = 320: symmetric 2 x 112; per socket each less its (15 + 25) / 2 = 20
    sym = {"lend_gib": 224, "binding": "socket", "numa_gib": {0: 112.0, 1: 112.0}}
    own = {"lend_gib": 392, "binding": "socket", "numa_gib": {0: 92.0, 1: 300.0}}
    numa, report = km.plan_numa_bytes(
        plan, seg, snapshot=snap, rule=rule
    )  # the default: mainline's symmetric mount
    assert not report["per_socket"] and report["by_socket"] == {"symmetric": sym, "per_socket": own}
    assert numa == {0: 112 << 30, 1: 112 << 30} and report["lend_gib"] == 224
    numa, report = km.plan_numa_bytes(dict(plan, per_socket=True), seg, snapshot=snap, rule=rule)
    assert report["per_socket"] and report["by_socket"] == {"symmetric": sym, "per_socket": own}
    assert (
        numa == {0: 92 << 30, 1: 300 << 30}
        and report["lend_gib"] == 392
        and report["binding"] == "socket"
    )
    assert (
        "per socket {0: 92.0, 1: 300.0} GiB (socket) [used]; symmetric {0: 112.0, 1: 112.0}"
        in km._plan_text(report)
    )
    # the node's limit still holds (MemAvailable 236 - 40 = 196): both sockets scaled down alike
    tight = rule.read_snapshot(**fake_node_tree(tmp_path / "tight", available=236, sockets=sockets))
    numa, report = km.plan_numa_bytes(dict(plan, per_socket=True), seg, snapshot=tight, rule=rule)
    assert (
        report["binding"] == "node"
        and report["lend_gib"] == 196
        and numa == {0: 44 << 30, 1: 148 << 30}
    )
    assert report["by_socket"]["symmetric"] == {
        "lend_gib": 196,
        "binding": "node",
        "numa_gib": {0: 96.0, 1: 96.0},
    }
    _, capped = km.plan_numa_bytes(
        dict(plan, per_socket=True, cap_gib=300), seg, snapshot=snap, rule=rule
    )
    assert capped["binding"] == "cap" and capped["lend_gib"] == 300  # and the cap
    _, half = km.plan_numa_bytes(
        dict(plan, per_socket=True, share=0.5), seg, snapshot=snap, rule=rule
    )
    assert half["lend_gib"] == 196 and half["numa_gib"] == {
        0: 44.0,
        1: 148.0,
    }  # a reference arm's share of each
    numa, none = km.plan_numa_bytes(
        dict(plan, per_socket=True, growth_gib=1000), seg, snapshot=snap, rule=rule
    )
    assert numa == {} and none["binding"].endswith("+below-min")


def test_the_mover_sizes_its_arena_by_the_plan_and_logs_both_bases_before_and_after(
    tmp_path, monkeypatch, capsys
):
    real_rule, real_plan = km.host_lend_rule(), km.plan_numa_bytes
    tree = fake_node_tree(tmp_path / "proc", **NODE)
    fake = types.SimpleNamespace(
        PlanSettings=real_rule.PlanSettings,
        plan_host_lend=real_rule.plan_host_lend,
        read_snapshot=lambda: real_rule.read_snapshot(**tree),
    )
    monkeypatch.setattr(km, "host_lend_rule", lambda: fake)
    asked = []

    def plan(
        cfg, segment_bytes
    ):  # the real plan of the fake node, made into an arena this test machine can hold
        asked.append((dict(cfg), segment_bytes))
        return {0: 2 * SEG}, real_plan(cfg, segment_bytes)[1]

    monkeypatch.setattr(km, "plan_numa_bytes", plan)
    numa_plan = {"growth_gib": 15, "floor_gib": 25, "basis": "free_clean_file"}
    cfg = {
        "machine": "m0",
        "arena": "anon",
        "numa_plan": numa_plan,
        "segment_bytes": SEG,
        "layout": km.layout_doc(muse_layout()),
        "socket": short_socket_path("plan"),
    }
    (tmp_path / "mover.json").write_text(json.dumps(cfg))
    assert km.main(["--config", str(tmp_path / "mover.json"), "--selftest-only"]) == 0
    out = capsys.readouterr()
    first = json.loads(
        [line for line in out.out.splitlines() if line.startswith("{") and '"selftest"' in line][0]
    )
    assert (
        asked == [(numa_plan, SEG)]
        and first["arena"]["segments"] == {"0": 2}
        and first["selftest"]["ok"]
    )
    report = first["plan"]
    assert (
        report["basis"] == "free_clean_file"
        and report["binding"] == "socket"
        and report["lend_gib"] == 402
    )
    assert report["by_basis"]["memavailable"]["lend_gib"] == 260
    assert report["after"] == {
        "mem_available_gib": 300.0,
        "free_clean_file_gib": 455.0,
        "took_gib": 0.0,
    }
    assert (
        "plan by free + clean file 455.0 GiB -> lend 402 GiB (socket) [used]; by MemAvailable 300.0 GiB -> "
        "lend 260 GiB (node)" in out.err
    )
    assert "MemAvailable 300.0 GiB (took 0.0), free + clean file 455.0 GiB" in out.err


def test_a_movers_sigint_bounds_its_exit_and_says_every_threads_stack(monkeypatch):
    """An orphan mover could spin long after its SIGINT: main's SIGINT raises the serve loop's
    KeyboardInterrupt as before and arms faulthandler's dump of every thread's stack, then the exit, `grace_s` later."""
    armed, installed = [], {}
    monkeypatch.setattr(
        km.faulthandler, "dump_traceback_later", lambda t, exit=False: armed.append((t, exit))
    )
    monkeypatch.setattr(km.signal, "signal", lambda sig, fn: installed.setdefault(sig, fn))
    km.exit_watchdog(7.0)
    assert list(installed) == [km.signal.SIGINT] and not armed
    with pytest.raises(KeyboardInterrupt):
        installed[km.signal.SIGINT](km.signal.SIGINT, None)
    assert (
        armed == [(7.0, True)] and km.EXIT_GRACE_S == 300.0 and km.signal.SIGTERM not in installed
    )


def test_the_mover_says_its_effective_mode_at_once_as_it_reads_it(monkeypatch, tmp_path):
    """Launchers compare each component's "effective" line and stop a run whose components disagree (say a
    pool run with pull_lazy on its movers only): the write-back mode itself (not a bool), P as the directory
    parses it, keep-on-gen, the pool switch -- printed before the mover waits for anything."""
    for k in (
        km.GEN_WRITEBACK_ENV,
        km.PULL_GIBPS_FIXED_ENV,
        "TRTLLM_KV_POOL_KEEP_ON_GEN",
        km.POOL_ENV,
        km.ARENA_FIT_ENV,
        km.ARENA_FIT_PASS_MODE_ENV,
        km.ARENA_FIT_TOPUP_ENV,
    ):
        monkeypatch.delenv(k, raising=False)
    doc = json.loads(km.effective_text().split(" ", 1)[1])
    assert doc == {
        "component": "mover",
        "keep_on_gen": False,
        "pool": "",
        "pull_gibps_fixed": None,
        "writeback": "d2h",
        "arena_fit_topup": "off",
    }
    monkeypatch.setenv(km.GEN_WRITEBACK_ENV, "pull_lazy")
    monkeypatch.setenv(km.PULL_GIBPS_FIXED_ENV, "4")
    monkeypatch.setenv("TRTLLM_KV_POOL_KEEP_ON_GEN", "1")
    monkeypatch.setenv(km.POOL_ENV, "unique")
    text = km.effective_text()
    assert text == (
        'effective {"arena_fit_topup": "off", "component": "mover", "keep_on_gen": true, "pool": "unique", '
        '"pull_gibps_fixed": 4.0, "writeback": "pull_lazy"}'
    )
    assert km.gen_writeback() is True and km.gen_writeback_mode() == "pull_lazy"
    monkeypatch.setenv(km.PULL_GIBPS_FIXED_ENV, "0")  # not fixed, as the directory reads it
    assert json.loads(km.effective_text().split(" ", 1)[1])["pull_gibps_fixed"] is None
    monkeypatch.setenv(km.GEN_WRITEBACK_ENV, "pull_soon")
    with pytest.raises(km.MoverError, match="pull_soon"):
        km.effective_text()
    # by path: the line comes first, before the mover listens
    layout = muse_layout()
    cfg = {
        "machine": "m0",
        "arena": "anon",
        "numa_bytes": {"0": 2 * SEG},
        "segment_bytes": SEG,
        "layout": km.layout_doc(layout),
        "threads": 1,
        "socket": short_socket_path("effective"),
        "engines": 1,
        "attach_timeout_s": 1,
    }
    env = dict(os.environ, **{km.GEN_WRITEBACK_ENV: "pull"})
    proc = start_mover(tmp_path, cfg, env=env)
    try:
        rows_with(tmp_path / "mover.out", ("listening",), proc=proc)
        out = (tmp_path / "mover.out").read_text()
        line = next(x for x in out.splitlines() if " effective {" in x)
        assert line.startswith("[kv-pool mover] m0: effective ") and '"writeback": "pull"' in line
        assert out.index(" effective {") < out.index('"listening"')
    finally:
        proc.kill()
        proc.wait(30)
