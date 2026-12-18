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
"""The mover's native core (TRTLLM_KV_POOL_MOVER_NATIVE, kv_pool/mover.py and _kvpool_native.MoverCore): the same
answers as the Python path, field for field and byte for byte -- signatures, scans, verdicts, refusals and their
words, pulls and their parts --, a pull's descriptors the Python loop's rows, every task answered exactly once
whatever fails on the way, its hashing never waiting for the interpreter lock, and the stats line's new parts on both
paths. The native tests skip where the extension is not built (_kvpool_native in the package directory)."""

__extra_import_path__ = ["."]

import ctypes
import random
import sys
import threading
import time

import numpy as np
import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from ctx_fakes import FA, SEG, Device, FakeGenSource, mover_config, page_data, small_layout, xxh3
from dataplane_fakes import load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import (  # noqa: E402
    GroupSpec,
    PoolLayout,
    RegionSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

NAT, NAT_INFO = km.native_module()
native = pytest.mark.skipif(NAT is None, reason=f"no native core here: {NAT_INFO.get('why')}")
C_PASS = km.pass_info()["impl"] == "c"
MIB = 1 << 20
MWIN, MFA = 0, 1
BIG_SEG = 64 << 20  # 128 grains
TIMING = ("busy_s", "elapsed_s", "read_s")


def muse_layout() -> PoolLayout:
    """Muse Spark's: a full-attention page of 32 e4m3 regions (1 MiB), a window page of e4m3 + BF16 (3,670,016 B)."""
    fa = GroupSpec(MFA, None, tuple(RegionSpec(32 << 10, 32 << 10, "e4m3") for _ in range(32)))
    win = GroupSpec(
        MWIN, 128, (RegionSpec(3014656, 3014656, "e4m3"), RegionSpec(655360, 655360, "bf16"))
    )
    return PoolLayout(32, (win, fa)).check_muse_spark()


def strip(answer):
    op, fields, payload = answer
    return op, {k: v for k, v in fields.items() if k not in TIMING}, payload


def put(arena, runs, data: bytes) -> None:
    done = 0
    for numa, seg, off, count in runs:
        n = min(count * GRAIN_BYTES, len(data) - done)
        ctypes.memmove(
            arena.address(Grains(arena.machine, numa, seg, off, count)), data[done : done + n], n
        )
        done += n


def finite_page(rng, nbytes: int, nan_at=(), inf_bf16_at=()) -> bytes:
    page = rng.integers(0, 0x7F, nbytes, dtype=np.uint8)
    for at in nan_at:
        page[at] = 0x7F  # an e4m3 NaN
    for at in inf_bf16_at:
        page[at : at + 2] = (0x80, 0x7F)  # a BF16 +Inf (0x7F80, little-endian)
    return page.tobytes()


@pytest.fixture
def pair():
    """One arena on two nodes, a Python mover (C pass) and a native one over it."""
    if NAT is None or not C_PASS:
        pytest.skip(f"no native core or C pass here: {NAT_INFO.get('why')}")
    arena = ka.AnonArena.create(
        "m0", {0: 2 * BIG_SEG, 1: 2 * BIG_SEG}, segment_bytes=BIG_SEG, lock=False
    )
    layout = muse_layout()
    py = km.Mover(arena, layout, threads={0: 2, 1: 1}, pages_per_job=3, native=False, pass_impl="c")
    nv = km.Mover(arena, layout, threads={0: 2, 1: 1}, pages_per_job=3, native=True)
    assert py.pass_info["impl"] == "c" and nv.pass_info["impl"] == "native" and nv._core is not None
    yield arena, py, nv
    py.close()
    nv.close()
    arena.close()


def both(py, nv, header, payload=b"", **kw):
    a = strip(py.run(dict(header), payload, timeout=60, **kw))
    b = strip(nv.run(dict(header), payload, timeout=60, **kw))
    assert a == b, f"python {a[:2]} != native {b[:2]}"
    return a


def task(kind, group, pages, **kw):
    return dict(
        kind=kind,
        machine="m0",
        group=group,
        pages=pages,
        task=kw.pop("task", 7),
        rid="r1",
        version=3,
        **kw,
    )


# ---------------------------------------------------------------------------------------------------------------
# the same answers


@native
def test_signs_checks_and_scans_are_the_python_paths_on_both_nodes_in_one_and_two_runs_a_page(pair):
    """Full-attention pages on both nodes in turn, some in two runs (one grain each, apart), some with a non-finite
    element in a region: the signatures (the payload), the scan's counts per region, the bad pages, and a check's
    mismatches -- the same answer on both paths, and the signatures python-xxhash's."""
    arena, py, nv = pair
    rng = np.random.default_rng(1)
    pages, data = [], []
    for i in range(40):
        numa = (i // 3) % 2
        if i % 5 == 4:  # two runs: its two grains far apart in the segment
            runs = [[numa, 1, 2 * i, 1], [numa, 1, 120 - i, 1]]
        else:
            runs = [[numa, 0, 2 * i, 2]]
        d = finite_page(rng, MIB, nan_at=[(i % 32) * (32 << 10) + 7] if i % 7 == 3 else ())
        put(arena, runs, d)
        pages.append(runs)
        data.append(d)
    op, fields, sigs = both(py, nv, task("sign", MFA, pages))
    assert op == "sig" and km.unpack_sigs(sigs) == [xxh3(d) for d in data]
    assert fields["bad_pages"] == len([i for i in range(40) if i % 7 == 3]) and not fields["ok"]
    want = bytearray(sigs)
    want[8 * 5] ^= 1  # page 5's writer said otherwise
    want[8 * 33 + 3] ^= 0x10
    for kind in ("readback", "land"):
        op, fields, _ = both(py, nv, task(kind, MFA, pages), bytes(want))
        assert (
            fields["mismatch"] == [5, 33]
            and fields["mismatch_pages"] == 2
            and len(fields["first"]) == 2
        )


@native
def test_a_window_snapshot_is_signed_with_its_bf16_rules_as_the_python_path_signs_it(pair):
    arena, py, nv = pair
    rng = np.random.default_rng(2)
    pages = [[[0, 1, 7 * k, 7]] for k in range(3)] + [[[1, 0, 0, 3], [1, 1, 50, 4]]]
    for k, runs in enumerate(pages):
        put(arena, runs, finite_page(rng, 3670016, inf_bf16_at=[3014656 + 64] if k == 1 else ()))
    op, fields, _ = both(py, nv, task("sign", MWIN, pages, meta={"task": 9}))
    assert op == "win_landed" and fields["bad"] == [1] and fields["regions"][1][1] >= 1


@native
@pytest.mark.parametrize(
    "pages, payload_pages",
    [
        ([], 0),  # no pages
        ([[[0, 0, 0, 2]], []], 2),  # a page without grains
        ([[[0, 9, 0, 2]]], 1),  # a segment past the node's
        ([[[0, 0, 127, 2]]], 1),  # grains past the segment's end
        ([[[0, 0, 4, 0]]], 1),  # no grains
        ([[[0, 0, 4, 1]]], 1),  # half a page
        ([[[3, 0, 0, 2]]], 1),  # a node the arena is not on
        ([[[-1, 0, 0, 2]]], 1),  # nor this one
        ([[[0, 0, 0]]], 1),  # a run cut short
        ([[[0, 0, 0, 2, 5]]], 1),  # a run with a field too many (taken as the Python path takes it)
        ([[[0, 0, 0, 2]], [[1, 0, 2, 2]]], 3),  # a signature too many
    ],
)
def test_refusals_are_the_python_paths_in_its_words(pair, pages, payload_pages):
    _arena, py, nv = pair
    op, fields, _ = both(py, nv, task("readback", MFA, pages), bytes(8 * payload_pages))
    assert op == "verified" and fields["ok"] is False


@native
def test_refusals_of_the_task_itself_are_the_python_paths(pair):
    _arena, py, nv = pair
    page = [[[0, 0, 0, 2]]]
    for header, payload in (
        (dict(task("readback", MFA, page), machine="m9"), bytes(8)),
        (task("readback", 5, page), bytes(8)),
        (task("probe", MFA, page), b""),
        (task("readback", MFA, page), bytes(7)),
        (task("land", MFA, page), b""),
    ):
        op, fields, _ = both(py, nv, header, payload)
        assert fields["ok"] is False and fields["error"].startswith("refused: ")


def pull_rig(native_on: bool, source):
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=8))
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=source,
        pull_areas=km.pad_areas(export),
        reserved=export.get("reserved") or (),
        native=native_on,
    )
    return arena, export, mover


def pull_task(export, gen_pages, **kw):
    numa, seg, off, _count = km.pad_areas(export)[0]
    return dict(
        {
            "kind": "pull",
            "group": FA,
            "rid": "r1",
            "version": 0,
            "machine": "m0",
            "pages": [[[numa, seg, off + j, 1]] for j in range(len(gen_pages))],
            "source": {"instance": "g", "rank": 0, "generation": 3, "pages": list(gen_pages)},
            "timeout_s": 5.0,
            "meta": {"grants": [5], "stage": "pad"},
        },
        **kw,
    )


@native
@pytest.mark.parametrize("fault", ["", "flip", "fail", "unsafe", "outside"])
def test_pulls_and_their_failures_are_answered_as_the_python_path_answers_them(fault):
    """A pad pull read and checked, one with a page off on its way (a mismatch and its evidence), one whose read
    failed, one that may still write (unsafe, its follow-up), one into grains outside the pads (refused)."""
    answers = []
    for native_on in (False, True):
        source = FakeGenSource()
        device = source.hbm.setdefault(("g", 0), Device(16))
        data = {p: page_data(FA, 40 + p) for p in (2, 3, 5)}
        for p, b in data.items():
            device.write(FA, p, b)
        sigs = km.pack_sigs([xxh3(data[p]) for p in (2, 3, 5)])
        arena, export, mover = pull_rig(native_on, source)
        try:
            setattr(source, fault, 1) if fault in ("flip", "fail", "unsafe") else None
            header = pull_task(export, [2, 3, 5])
            if fault == "outside":
                header["pages"][1] = [[0, 0, 0, 1]]
            follow = []
            answer = mover.run(
                header, sigs, timeout=30, replies=[lambda op, f, p: follow.append(op)]
            )
            for e in source.ended:
                e.set()
            deadline = time.monotonic() + 10
            while (
                fault == "unsafe" and follow.count("pull_ended") < 1 and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            answers.append((strip(answer), follow))
        finally:
            mover.close()
            arena.close()
    assert answers[0] == answers[1]
    if fault == "flip":
        assert answers[1][0][1]["mismatch"] == [0] and "mismatch_shift" in answers[1][0][1]


@native
def test_a_land_pull_in_parts_checks_only_the_parts_that_read_as_the_python_path_does():
    answers = []
    for native_on in (False, True):
        source = FakeGenSource()
        device = source.hbm.setdefault(("g", 0), Device(16))
        pages = list(range(6))
        data = {p: page_data(FA, 70 + p) for p in pages}
        for p, b in data.items():
            device.write(FA, p, b)
        sigs = bytearray(km.pack_sigs([xxh3(data[p]) for p in pages]))
        sigs[8 * 4] ^= 1  # page 4 (the third part's first) not what its writer said
        arena, export, mover = pull_rig(native_on, source)
        try:
            header = {
                "kind": "pull",
                "group": FA,
                "rid": "r2",
                "version": 1,
                "machine": "m0",
                "land": True,
                "pages": [[[0, 2, 2 * j, 1]] for j in pages],
                "parts": [[0, 2], [2, 2], [4, 2]],
                "source": {"instance": "g", "rank": 0, "generation": 3, "pages": pages},
                "timeout_s": 5.0,
            }
            real = source.read
            calls = []

            def read(instance, rank, generation, pgs, dsts, timeout_s):
                calls.append(list(pgs))
                if len(calls) == 2:  # the second part's read fails: it is not checked
                    raise RuntimeError("an injected failure")
                return real(instance, rank, generation, pgs, dsts, timeout_s)

            source.read = read
            t = mover.submit(header, bytes(sigs), trusted=True)
            assert t.done.wait(30)
            answers.append(strip(t.answer))
        finally:
            mover.close()
            arena.close()
    assert answers[0] == answers[1]
    parts = answers[1][1]["parts"]
    assert [p[2] for p in parts] == ["read", "failed", "read"] and [p[3] for p in parts] == [
        True,
        False,
        False,
    ]
    assert parts[2][4] == 1 and answers[1][1]["bytes"] == 4 * small_layout().group(FA).page_bytes


# ---------------------------------------------------------------------------------------------------------------
# a pull's descriptors


def bare_source(registered, merge=False):
    src = object.__new__(km.NixlPullSource)
    src.merge, src.fast_descs, src.counts, src.registered, src.extra_registered = (
        merge,
        False,
        {},
        registered,
        [],
    )
    src._nat = NAT
    return src


@native
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("merge", [False, True])
def test_native_descriptors_are_the_python_loops_rows_in_its_order(seed, merge):
    """Random reads: pages of 1-3 regions with strides, cut by 1-3 destination runs a page, by this agent's
    registrations (one of them across a run), by the source's VMM chunks, over two source spans on two devices --
    and merged or not: the native rows are the Python loop's, and both count the same."""
    rng = random.Random(seed)
    region_n = rng.randint(1, 3)
    sizes = [rng.choice([4096, 12288, 65536]) for _ in range(region_n)]
    page_bytes = sum(sizes)
    src_base = 1 << 40
    stride = page_bytes * rng.choice([1, 2])
    regions = []
    for k, size in enumerate(sizes):  # region k of page p at its base + stride * p
        regions.append((src_base + k * (64 * stride), stride, size))
    span_bytes = 64 * stride * region_n
    spans = [
        (src_base, span_bytes // 2, 0),
        (src_base + span_bytes // 2, span_bytes - span_bytes // 2, 1),
    ]
    chunk = rng.choice([8192, 65536, 1 << 20])
    chunks = [(src_base, span_bytes, chunk)] if seed % 3 else [(src_base, span_bytes // 2, chunk)]
    dst_base = 1 << 36
    regs = [(dst_base, 3 * page_bytes + 4096), (dst_base + 3 * page_bytes + 4096, 1 << 30)]
    pages = rng.sample(range(40), 8) if seed % 2 else list(range(8, 16))
    dsts, at = [], dst_base
    for _ in pages:
        cuts = sorted(
            rng.sample(range(1, page_bytes // 4096), rng.randint(0, min(2, page_bytes // 4096 - 1)))
        )
        bounds = [0] + [c * 4096 for c in cuts] + [page_bytes + rng.choice([0, 4096])]
        dsts.append([(at + a, b - a) for a, b in zip(bounds, bounds[1:])])
        at += bounds[-1] + rng.choice([0, 0, 8192])
    peer = km._Peer("p", "", regions, spans, chunks)
    py, nv = bare_source(regs, merge), bare_source(regs, merge)
    want = py._page_descs(peer, regions, pages, dsts, merge)
    got = nv._page_descs(peer, regions, pages, km.PageRuns.of_spans(dsts), merge)
    assert isinstance(got[0], np.ndarray) and nv.counts.get("descs_native") == 1
    assert got[0].tolist() == [list(r) for r in want[0]] and got[1].tolist() == [
        list(r) for r in want[1]
    ]
    assert {k: v for k, v in nv.counts.items() if k != "descs_native"} == py.counts


@native
def test_native_descriptors_refuse_an_address_no_span_holds_as_the_python_loop_does():
    regions = [(1 << 40, 8192, 8192)]
    peer = km._Peer("p", "", regions, [(1 << 40, 4 * 8192, 0)], [])
    dsts = [[(1 << 36, 8192)], [((1 << 36) + 8192, 8192)]]
    with pytest.raises(LookupError, match="no span holding address") as py_err:
        bare_source([])._page_descs(peer, regions, [1, 9], dsts)
    with pytest.raises(LookupError, match="no span holding address") as nv_err:
        bare_source([])._page_descs(peer, regions, [1, 9], km.PageRuns.of_spans(dsts))
    assert str(py_err.value) == str(nv_err.value)


@native
def test_overlapping_registrations_leave_the_reads_to_the_python_loop():
    regions = [(1 << 40, 8192, 8192)]
    peer = km._Peer("p", "", regions, [(1 << 40, 1 << 20, 0)], [])
    regs = [
        (1 << 36, 1 << 20),
        (1 << 36, 1 << 20),
    ]  # (never one byte twice in production: the rows hold anyway)
    dsts = [[(1 << 36, 8192)]]
    src = bare_source(regs)
    got = src._page_descs(peer, regions, [3], km.PageRuns.of_spans(dsts))
    assert peer.tables is False and isinstance(got[0], list) and "descs_native" not in src.counts


# ---------------------------------------------------------------------------------------------------------------
# never dropped, never twice


class FakeCore:
    """The native core with faults: `refuse` (submit raises), `wait_raises` (that many waits raise), `lose` (task keys
    taken and never handed back), `bogus` (an unknown key handed back once)."""

    def __init__(self, real):
        self.real = real
        self.refuse = None
        self.wait_raises = 0
        self.lose = set()
        self.lost = []
        self.bogus = False

    def submit(self, key, *args):
        if self.refuse is not None:
            raise self.refuse
        if key in self.lose:
            self.lost.append(key)
            return
        self.real.submit(key, *args)

    def wait(self, timeout_s, max_n):
        if self.wait_raises:
            self.wait_raises -= 1
            raise RuntimeError("an injected wait failure")
        rows = list(self.real.wait(timeout_s, max_n))
        if self.bogus:
            self.bogus = False
            z = np.zeros(0, dtype=np.uint64)
            rows.append((987654, "", 0.0, z, z.astype(np.uint32), z.astype(np.uint32), z, 0))
        return rows

    def stats(self):
        return self.real.stats()

    def close(self):
        self.real.close()


@pytest.fixture
def faulty():
    if NAT is None or not C_PASS:
        pytest.skip(f"no native core or C pass here: {NAT_INFO.get('why')}")
    arena = ka.AnonArena.create("m0", {0: 2 * BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    mover = km.Mover(arena, muse_layout(), threads=2, pages_per_job=2, native=True)
    fake = mover._core = FakeCore(mover._core)
    yield arena, mover, fake
    mover.close()
    arena.close()


def post_all(mover, n, replies_per_task=1):
    got, lock = {}, threading.Lock()

    def reply_for(i):
        def reply(op, fields, payload):
            with lock:
                got.setdefault(i, []).append((op, fields))

        return reply

    for i in range(n):
        pages = [[[0, 0, 2 * (i % 50), 2]], [[0, 0, 2 * (i % 50) + 2, 2]]]
        mover.submit(task("sign", MFA, pages, task=i), b"", [reply_for(i)] * replies_per_task)
    return got, lock


def wait_answers(got, lock, n, per=1, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with lock:
            if len(got) == n and all(len(v) == per for v in got.values()):
                return
        time.sleep(0.01)
    raise AssertionError(f"{len(got)} of {n} tasks answered: {sorted(got)[:20]}")


@native
def test_a_task_the_core_refuses_is_answered_at_once_as_an_internal_error(faulty):
    _arena, mover, fake = faulty
    fake.refuse = RuntimeError("the core is closed")
    got, lock = post_all(mover, 5)
    wait_answers(got, lock, 5)
    assert all(
        not f["ok"] and "internal error in start" in f["error"]
        for v in got.values()
        for _op, f in v
    )
    assert mover.stats()["internal"]["start"] == 5


@native
def test_waits_that_fail_and_an_unknown_key_keep_the_completion_thread_answering(faulty):
    _arena, mover, fake = faulty
    fake.wait_raises, fake.bogus = 3, True
    got, lock = post_all(mover, 20)
    wait_answers(got, lock, 20)
    assert all(f["ok"] for v in got.values() for _op, f in v)
    internal = mover.stats()["internal"]
    assert internal["native wait"] == 3 and internal["native done"] == 1


@native
def test_a_task_the_core_never_hands_back_is_answered_at_close_never_dropped(faulty):
    _arena, mover, fake = faulty
    fake.lose = {3, 7}  # the keys of the 3rd and 7th tasks
    got, lock = post_all(mover, 10)
    deadline = time.monotonic() + 20
    while len(got) < 8 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(got) == 8 and len(fake.lost) == 2
    mover.close()
    wait_answers(got, lock, 10)
    lost = [f for v in got.values() for _op, f in v if not f["ok"]]
    assert len(lost) == 2 and all(
        "closed without handing this task back" in f["error"] for f in lost
    )


@native
def test_a_broken_receiver_or_a_broken_answer_keeps_every_task_answered_once(faulty):
    _arena, mover, _fake = faulty
    seen = []

    def broken(op, fields, payload):
        raise OSError("a receiver that is gone")

    pages = [[[0, 0, 0, 2]]]
    mover.submit(task("sign", MFA, pages, task=1), b"", [broken, lambda op, f, p: seen.append(f)])
    real = mover._answer_of
    mover._answer_of = lambda t: (_ for _ in ()).throw(KeyError("an injected bug"))
    mover.submit(task("sign", MFA, pages, task=2), b"", [lambda op, f, p: seen.append(f)])
    deadline = time.monotonic() + 20
    while len(seen) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    mover._answer_of = real
    assert sorted(f["task"] for f in seen) == [1, 2]
    short = next(f for f in seen if f["task"] == 2)
    assert short["ok"] is False and "internal error in finish" in short["error"]


@native
def test_every_answer_of_a_native_mover_is_made_on_its_completion_thread(faulty):
    _arena, mover, _fake = faulty
    names = []
    mover.submit(
        task("sign", MFA, [[[0, 0, 0, 2]]], task=1),
        b"",
        [lambda op, f, p: names.append(threading.current_thread().name)],
    )
    deadline = time.monotonic() + 20
    while not names and time.monotonic() < deadline:
        time.sleep(0.01)
    assert names == ["kvpool-mover-done"]


@native
def test_native_workers_are_named_and_pinned_to_their_node_cores():
    import os

    cores = sorted(os.sched_getaffinity(0))
    if len(cores) < 2:
        pytest.skip("one core")
    arena = ka.AnonArena.create("m0", {0: SEG, 1: SEG}, segment_bytes=SEG, lock=False)
    mover = km.Mover(
        arena, small_layout(), threads={0: 2, 1: 1}, cpus={0: cores[:1], 1: cores[1:2]}, native=True
    )
    try:
        assert mover.run(task("sign", FA, [[[1, 0, 0, 1]]]), b"", timeout=30)[1][
            "ok"
        ]  # (every worker started)
        seen = {}
        for tid in os.listdir("/proc/self/task"):
            with open(f"/proc/self/task/{tid}/comm") as f:
                name = f.read().strip()
            if name.startswith("kvpool-mvw"):
                with open(f"/proc/self/task/{tid}/status") as f:
                    allowed = next(
                        line.split(":")[1].strip()
                        for line in f
                        if line.startswith("Cpus_allowed_list")
                    )
                seen.setdefault(name, []).append(allowed)
        assert seen == {"kvpool-mvw0": [str(cores[0])] * 2, "kvpool-mvw1": [str(cores[1])]}
        assert (
            mover.stats()["nodes"][0]["cpus"] == cores[:1]
            and mover.stats()["nodes"][1]["threads"] == 1
        )
    finally:
        mover.close()
        arena.close()


def test_an_explicit_pass_keeps_the_python_path_whatever_the_switch(monkeypatch):
    monkeypatch.setenv(km.MOVER_NATIVE_ENV, "1")
    arena = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    mover = km.Mover(arena, small_layout(), threads=1, pass_impl="numpy")
    try:
        assert mover._core is None and mover.pass_info["impl"] == "numpy"
    finally:
        mover.close()
        arena.close()


# ---------------------------------------------------------------------------------------------------------------
# the interpreter lock


def hashed_while_the_lock_is_held(mover, arena, pages: int) -> float:
    """The share of a task's bytes the mover's workers hashed while this thread held the interpreter lock for a
    second (no switch to any other Python thread: the switch interval far above it)."""
    runs = [[[0, 0, 2 * (k % 60), 2]] for k in range(pages)]
    before = sum(n["bytes"] for n in mover.stats()["nodes"].values())
    old = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        mover.submit(task("sign", MFA, runs, task=1), b"", [])
        t0 = time.perf_counter()
        x = 0
        while time.perf_counter() - t0 < 1.0:  # pure Python: the lock never let go
            x += 1
        nodes = (
            mover._core.stats()[0] if mover._core is not None else mover._node_stats
        )  # (the lock still held)
        done = sum(n["bytes"] for n in nodes.values())
    finally:
        sys.setswitchinterval(old)
    return (done - before) / (pages * MIB)


@native
def test_native_workers_hash_while_python_holds_the_lock_and_the_python_paths_cannot():
    if not C_PASS:
        pytest.skip("no C pass here")
    arena = ka.AnonArena.create("m0", {0: BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    shares = {}
    try:
        for native_on in (True, False):
            mover = km.Mover(
                arena, muse_layout(), threads=2, pages_per_job=4, native=native_on, pass_impl="c"
            )
            try:
                shares[native_on] = hashed_while_the_lock_is_held(mover, arena, 96)
            finally:
                mover.close()
    finally:
        arena.close()
    assert shares[True] == 1.0, shares  # every byte, the lock held throughout
    assert shares[False] < 0.5, shares  # the Python path's workers wait for it between jobs


# ---------------------------------------------------------------------------------------------------------------
# the stats line, on both paths


@pytest.mark.parametrize("native_on", [False, True])
def test_the_stats_line_says_the_process_cpu_the_gil_probe_the_bytes_checked_and_each_kinds_latency(
    native_on,
):
    if native_on and NAT is None:
        pytest.skip(f"no native core here: {NAT_INFO.get('why')}")
    arena = ka.AnonArena.create("m0", {0: BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    mover = km.Mover(arena, muse_layout(), threads=1, native=native_on)
    try:
        first = mover.stats()
        assert set(first["proc"]) == {
            "cpu_s",
            "cpu_per_s",
            "python_cpu_per_s",
            "interval_s",
            "gil_probe",
        }
        assert set(first["latency_ms"]) == {"sign", "land", "readback"}
        pages = [[[0, 0, 2 * k, 2]] for k in range(8)]
        _op, _f, sigs = mover.run(task("sign", MFA, pages), b"", timeout=30)
        assert mover.run(task("readback", MFA, pages), sigs, timeout=30)[1]["ok"]
        time.sleep(0.2)
        st = mover.stats()
        assert st["verify"]["bytes"] == 16 * MIB and st["verify"]["gbps"] > 0
        assert st["latency_ms"]["readback"]["n"] == 1 and st["latency_ms"]["sign"]["n"] == 1
        assert (
            st["latency_ms"]["readback"]["p50"] is not None and st["latency_ms"]["land"]["n"] == 0
        )
        probe = st["proc"]["gil_probe"]
        assert (
            probe["n"] > 0 and sum(probe["buckets"]) == probe["n"] and 0 <= probe["held_share"] <= 1
        )
        assert st["proc"]["cpu_s"] >= first["proc"]["cpu_s"] and st["proc"]["python_cpu_per_s"] >= 0
        assert st["pass"] == ("native" if native_on else mover.pass_info["impl"])
    finally:
        mover.close()
        arena.close()


def test_the_native_switch_takes_0_or_1_and_a_native_mover_that_cannot_load_its_core_refuses(
    monkeypatch,
):
    monkeypatch.setenv(km.MOVER_NATIVE_ENV, "yes")
    with pytest.raises(km.MoverError, match="0 or 1"):
        km.mover_native()
    monkeypatch.setenv(km.MOVER_NATIVE_ENV, "1")
    assert km.mover_native() is True
    monkeypatch.setattr(
        km, "native_module", lambda: (None, {"impl": "native", "why": "ImportError: not built"})
    )
    arena = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    try:
        with pytest.raises(km.MoverError, match="not to be had: ImportError: not built"):
            km.Mover(arena, small_layout(), threads=1)
        info, refusal = km.required_pass({}, "m0")
        assert "does not serve" in refusal and info["why"] == "ImportError: not built"
    finally:
        arena.close()


# ---------------------------------------------------------------------------------------------------------------
# a native mover's lifetime: never kept alive by its own thread, its core stopped before the interpreter finalizes


def done_threads():
    return [t for t in threading.enumerate() if t.name == "kvpool-mover-done"]


@native
def test_a_native_mover_dropped_unclosed_is_collected_and_its_core_and_thread_stopped():
    import gc
    import weakref

    arena = ka.AnonArena.create("m0", {0: 2 * BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    try:
        before = len(done_threads())
        mover = km.Mover(arena, muse_layout(), threads=2, native=True)
        assert mover.run(task("sign", MFA, [[[0, 0, 0, 2]]], task=1), b"", timeout=30)[1]["ok"]
        assert len(done_threads()) == before + 1
        ref, stop = weakref.ref(mover), mover._native_stop
        del mover
        gc.collect()
        assert ref() is None and not stop.alive  # (its completion thread held no reference to it)
        deadline = time.monotonic() + 10
        while len(done_threads()) > before and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(done_threads()) == before
    finally:
        arena.close()


@native
def test_a_native_mover_starts_while_the_module_s_mover_name_is_replaced(monkeypatch):
    """A factory in the module's place (as the world's scan test makes its movers): the mover starts its completion
    loop by itself, never by the module's name."""
    real = km.Mover
    monkeypatch.setattr(km, "Mover", lambda *a, **kw: real(*a, **kw))
    arena = ka.AnonArena.create("m0", {0: 2 * BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    mover = km.Mover(arena, muse_layout(), threads=1, native=True)
    try:
        assert mover.run(task("sign", MFA, [[[0, 0, 0, 2]]], task=1), b"", timeout=30)[1]["ok"]
    finally:
        mover.close()
        arena.close()


@native
def test_a_native_mover_alive_at_exit_has_its_core_stopped_by_the_exit_hook_and_the_process_exits_cleanly():
    import os
    import subprocess

    arena = ka.AnonArena.create("m0", {0: 2 * BIG_SEG}, segment_bytes=BIG_SEG, lock=False)
    mover = km.Mover(arena, muse_layout(), threads=2, native=True)
    try:
        assert (
            mover._native_stop.atexit
        )  # (weakref.finalize: run at the interpreter's exit if still alive)
        thread = mover._done_thread
        mover._native_stop()  # what the exit hook runs
        assert not thread.is_alive() and not mover._native_stop.alive
    finally:
        mover.close()  # (once stopped, close stops nothing twice)
        arena.close()
    # a process that leaves a native mover open with work queued exits 0, not through std::terminate
    here = os.path.dirname(os.path.abspath(__file__))
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from dataplane_fakes import load_kv_pool; load_kv_pool()\n"
        "from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka, mover as km\n"
        "import test_kv_pool_mover_native as t\n"
        "a = ka.AnonArena.create('m0', {0: 2 * t.BIG_SEG}, segment_bytes=t.BIG_SEG, lock=False)\n"
        "m = km.Mover(a, t.muse_layout(), threads=2, native=True)\n"
        "for i in range(32):\n"
        "    m.submit(t.task('sign', t.MFA, [[[0, 0, 2 * (i %% 60), 2]]], task=i), b'')\n"
        "print('left open', flush=True)\n"
    ) % here
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=here
    )
    assert out.returncode == 0 and "left open" in out.stdout, (out.returncode, out.stderr[-2000:])
    assert "terminate called" not in out.stderr


@native
def test_a_second_copy_of_the_package_in_one_process_uses_the_native_library_already_loaded():
    import os
    import subprocess

    pkg = os.path.dirname(km.__file__)
    code = (
        "import importlib.util, os, sys\n"
        "def load(name):\n"
        "    spec = importlib.util.spec_from_file_location(name, os.path.join(%r, '__init__.py'),\n"
        "                                                  submodule_search_locations=[%r])\n"
        "    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)\n"
        "    return importlib.import_module(name + '.mover')\n"
        "first, second = load('kv_pool_a'), load('kv_pool_b')\n"
        "na, ia = first.native_module()\n"
        "nb, ib = second.native_module()\n"
        "print(na is not None, nb is not None, nb is na, ia.get('sha256') == ib.get('sha256'), ib.get('why'))\n"
    ) % (pkg, pkg)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[:4] == ["True", "True", "True", "True"], out.stdout
