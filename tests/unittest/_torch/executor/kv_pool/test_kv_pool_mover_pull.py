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
"""The mover's `pull` (a context rank's load of pages a generation rank's HBM holds): read
into the rank's landing pad through the mover's GenSource, then checked as a read-back would be, answered `verified`
with `pull` read / refused / failed / unsafe. Only the pads are ever written; the directory hears only of pulls that
checked something; the sources the directory forwards are connected ahead.

NixlPullSource (the mover's own NIXL agent, NIXL Python only) against a stand-in of NIXL's API -- the descriptors
it builds, VMM chunks never crossed, a read that times out waited for until it ended -- and against a real NIXL agent
pair (DRAM loopback over UCX) when NIXL Python is importable (KVPOOL_TEST_NIXL_PATH may name a directory holding
it): the generation side's description in tensorrt_llm's AgentDesc format, as gen_side.NixlGenSource publishes it.
"""

__extra_import_path__ = ["."]

import ctypes
import os
import random
import struct
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from ctx_fakes import FA, SEG, Device, FakeGenSource, mover_config, page_data, small_layout, xxh3
from dataplane_fakes import load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

PAGE = sum(
    n for n, _el in ((24 << 10, "e4m3"), (40 << 10, "e4m3"))
)  # the small layout's full-attention page


def rig(source=None, pad_grains=4):
    """An arena (one node, 4 segments), its hello export with one rank's ring, check area and pad, and a Mover that
    may write that pad only."""
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=pad_grains))
    mover = km.Mover(
        arena, small_layout(), threads=1, gen_source=source, pull_areas=km.pad_areas(export)
    )
    return arena, export, mover


def pull(export, gen_pages, *, rank=0, runs=None, timeout_s=5.0):
    """A pull of `gen_pages` of generation rank g/`rank` into the first pad grains, one grain a page."""
    numa, seg, off, _count = km.pad_areas(export)[0]
    runs = runs or [[[numa, seg, off + j, 1]] for j in range(len(gen_pages))]
    return {
        "kind": "pull",
        "group": FA,
        "rid": "r1",
        "version": 0,
        "machine": "m0",
        "pages": runs,
        "source": {"instance": "g", "rank": rank, "generation": 3, "pages": list(gen_pages)},
        "timeout_s": timeout_s,
        "meta": {"grants": [5], "stage": "pad"},
    }


def held(source, pages, rank=0, seed=40):
    """Pages `pages` of generation rank g/`rank`'s HBM: their bytes and writer signatures."""
    device = source.hbm.setdefault(("g", rank), Device(16))
    data = {p: page_data(FA, seed + p) for p in pages}
    for p, b in data.items():
        device.write(FA, p, b)
    return data, km.pack_sigs([xxh3(data[p]) for p in pages])


def pad_bytes(arena, export, index):
    numa, seg, off, _count = km.pad_areas(export)[0]
    return ctypes.string_at(arena.address(Grains("m0", numa, seg, off + index, 1)), PAGE)


def test_a_pull_is_read_into_the_pad_then_checked_and_answered_verified():
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        data, sigs = held(source, (3, 5))
        op, fields, _ = mover.run(pull(export, [3, 5]), sigs, timeout=10)
        assert (
            op == "verified"
            and fields["ok"]
            and fields["pull"] == "read"
            and fields["mismatch_pages"] == 0
        )
        assert fields["meta"] == {"grants": [5], "stage": "pad"} and fields["read_s"] >= 0
        assert [pad_bytes(arena, export, i) for i in (0, 1)] == [data[3], data[5]]
        assert source.reads == [("g", 0, 3, [3, 5])]
        assert mover.stats()["pulls"]["read"] == 1 and mover.stats()["pulls"]["bytes"] == 2 * PAGE
    finally:
        mover.close()
        arena.close()


def test_the_stats_line_carries_each_pulls_latency_and_queue_time():
    """pulls.latency_ms (pads; pulls.land's for the write-back): a cumulative histogram on LATENCY_EDGES_MS of each
    pull's arrival-to-answer time, its run p50 / p99 / max, and queue_s, the time pulls waited for a pull thread --
    what a readout differences between two lines for a window's numbers."""
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (3, 5))
        for _ in range(3):
            assert mover.run(pull(export, [3, 5]), sigs, timeout=10)[1]["ok"]
        stats = mover.stats()["pulls"]
        lat = stats["latency_ms"]
        assert (
            lat["n"] == 3
            and sum(lat["buckets"]) == 3
            and len(lat["buckets"]) == len(km.LATENCY_EDGES_MS) + 1
        )
        assert 0 < lat["max"] <= lat["sum"] and lat["p50"] is not None and lat["p50"] <= lat["p99"]
        assert stats["queue_s"] >= 0 and stats["land"]["latency_ms"]["n"] == 0
        assert stats["land"]["latency_ms"]["p99"] is None  # no land pull yet
    finally:
        mover.close()
        arena.close()


def test_a_latency_histograms_quantiles_are_its_buckets_upper_edges_at_most_its_max():
    lat = km.Latency()
    for ms in [0.1] * 50 + [3.0] * 49 + [10_000.0]:
        lat.add(ms)
    edges = km.LATENCY_EDGES_MS
    assert edges[0] == 0.25 and edges[-1] > 100_000  # 0.25 ms .. past 100 s, x 1.25 each
    assert lat.quantile(0.5) == 0.25  # 0.1 ms: the first bucket
    assert lat.quantile(0.99) == min(e for e in edges if e >= 3.0)
    assert lat.quantile(1.0) == 10_000.0  # its bucket's edge is above it: never more than the max
    lat.add(1e9)  # past the last edge: the last bucket, reported as the max
    assert lat.buckets[-1] == 1 and lat.quantile(1.0) == 1e9
    assert km.Latency().stats() == {
        "n": 0,
        "sum": 0.0,
        "max": 0.0,
        "p50": None,
        "p99": None,
        "buckets": [0] * (len(edges) + 1),
    }


def test_a_pulled_page_that_differs_from_its_writer_is_a_mismatch_of_the_pull():
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (2, 4))
        source.flip = 1  # one bit off in the first page, on its way
        _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
        assert not fields["ok"] and fields["pull"] == "read" and fields["mismatch"] == [0]
        assert (
            fields["mismatch_pages"] == 1 and mover.stats()["kinds"]["pull"]["mismatch_pages"] == 1
        )
    finally:
        mover.close()
        arena.close()


def test_a_mismatching_pull_is_counted_and_said_and_never_read_again_into_its_own_pages(capsys):
    """A pull's pages not their signatures -- counted (pull_mismatch) and said on stderr with the task, rid,
    source and pages; the answer a mismatch. Never read again into the task's own pages (earlier code did: that read,
    one the unsafe-read protocol does not track, could still write them after the answer gave them back -- the
    world's `late_landing` and `freed`): a source without a scratch of its own says nothing more."""
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (2, 4))
        source.flip = 1
        _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
        assert (
            not fields["ok"]
            and fields["mismatch"] == [0]
            and "reread" not in fields
            and fields["scratch"] is None
        )
        assert fields["mismatch_shift"] is None and fields["mismatch_shifted"] == 0
        assert source.reads == [("g", 0, 3, [2, 4])]  # the task's read alone
        source.hbm[("g", 0)].write(
            FA, 4, page_data(FA, 99)
        )  # the rank's page 4 is not what was signed
        _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
        assert fields["mismatch"] == [1] and len(source.reads) == 2
        m = mover.stats()["pull_mismatch"]
        assert (m["tasks"], m["pages"], m["land_pages"]) == (2, 2, 0) and not any(
            k.startswith("reread") for k in m
        )
        err = capsys.readouterr().err
        assert "pages not their signatures" in err and "of r1 (pad) from ('g', 0, 3)" in err
        assert "source pages [4]" in err
    finally:
        mover.close()
        arena.close()


def test_a_pull_whose_pages_carry_each_others_signatures_is_a_shifted_mismatch():
    """Pages read from the wrong places -- here the signatures of pages 2 and 4 in each other's order --: each
    mismatching page carries another page's signature of the task, the shift says by how much."""
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (2, 4))
        swapped = sigs[8:16] + sigs[:8]
        _, fields, _ = mover.run(pull(export, [2, 4]), swapped, timeout=10)
        assert (
            fields["mismatch"] == [0, 1]
            and fields["mismatch_shifted"] == 2
            and fields["mismatch_shift"] in (1, -1)
        )
        assert mover.stats()["pull_mismatch"]["shifted_pages"] == 2 and len(source.reads) == 1
    finally:
        mover.close()
        arena.close()


class DestFaultSource(FakeGenSource):
    """Bytes read into destination addresses in `bad` come out one bit off (a fault of that destination region), the
    source's own scratch is read right (NixlPullSource.read_scratch as a stand-in)."""

    def __init__(self):
        super().__init__()
        self.bad = set()
        self.scratch_reads = []

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        super().read(instance, rank, generation, pages, dsts, timeout_s)
        for spans in dsts:
            if int(spans[0][0]) in self.bad:
                byte = ctypes.c_ubyte.from_address(int(spans[0][0]) + 11)
                byte.value ^= 0x10

    def read_scratch(self, instance, rank, generation, pages, page_bytes, timeout_s, check):
        buf = ctypes.create_string_buffer(int(page_bytes) * len(pages))
        addresses = [ctypes.addressof(buf) + i * int(page_bytes) for i in range(len(pages))]
        self.scratch_reads.append(list(pages))
        FakeGenSource.read(
            self,
            instance,
            rank,
            generation,
            pages,
            [[(a, int(page_bytes))] for a in addresses],
            timeout_s,
        )
        return check(addresses)

    def where(self, address, instance=None, rank=None, page=None):
        return {
            "dest": [0, int(address) % 4096, 1 << 32],
            "source": [0, int(page) * PAGE, 8 * PAGE],
        }


def test_a_destination_regions_fault_reads_wrong_into_its_places_but_right_into_the_sources_scratch():
    """A suspected fault (DMA regions of 2^32 bytes wrapping at 4 GiB-aligned addresses): a destination's
    fault reads wrong into its places, right into the source's own scratch (scratch ok: not the source's bytes);
    the rank's page not what was signed reads wrong there too (scratch bad). The answer carries where each page sits
    in what both sides registered; the task's pages are read once, by the task."""
    source = DestFaultSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (2, 4))
        numa, seg, off, _count = km.pad_areas(export)[0]
        source.bad.add(arena.address(Grains("m0", numa, seg, off, 1)))  # the pad's first page
        _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
        assert (
            fields["mismatch"] == [0] and "reread" not in fields and len(source.reads) == 2
        )  # the task's, scratch
        assert fields["scratch"] == {"ok": 1, "bad": 0} and source.scratch_reads == [[2]]
        assert fields["where"][0]["dest"][2] == 1 << 32 and fields["where"][0]["source"] == [
            0,
            2 * PAGE,
            8 * PAGE,
        ]
        source.bad.clear()
        source.hbm[("g", 0)].write(
            FA, 4, page_data(FA, 99)
        )  # the rank's page 4 is not what was signed
        _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
        assert fields["mismatch"] == [1] and fields["scratch"] == {"ok": 0, "bad": 1}
        m = mover.stats()["pull_mismatch"]
        assert (m["scratch_ok_pages"], m["scratch_bad_pages"], m["scratch_failed"]) == (1, 1, 0)
    finally:
        mover.close()
        arena.close()


def test_a_nixl_sources_scratch_is_one_small_registration_of_its_own_read_into_and_checked_there():
    base0 = 1 << 40
    mod, box = fake_nixl()
    src = km.NixlPullSource("kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod)
    agent = box[0]
    src.connect({"g/0": gen_published([[base0, PAGE, PAGE]], [[base0, 16 * PAGE, 4]])})
    seen = []
    assert src.read_scratch(
        "g", 0, 9, [3, 5], PAGE, 5.0, lambda addrs: seen.extend(addrs) or ["a", "b"]
    ) == ["a", "b"]
    src.read_scratch("g", 0, 9, [6], PAGE, 5.0, lambda addrs: [None])
    scratch = [d for mem, descs in agent.registered for d in descs if d[1] == km.SCRATCH_BYTES]
    assert (
        len(scratch) == 1 and km.SCRATCH_BYTES < 1 << 31 and scratch[0][0] % 4096 == 0
    )  # once, under 2 GiB
    assert (
        seen == [scratch[0][0], scratch[0][0] + PAGE]
        and agent.xfers[0].local[1][0][0] == scratch[0][0]
    )
    assert src.where(0x1000 + 5, "g", 0, 3) == {
        "dest": [0, 5, 1 << 20],
        "source": [0, 3 * PAGE, 16 * PAGE],
    }
    assert src.where(0x9000_0000) == {"dest": None, "source": None}


class UnsafeScratchSource(FakeGenSource):
    """A source whose scratch read cannot be stopped (PadUnsafe): it may still write that scratch, never the task's
    pages."""

    def read_scratch(self, instance, rank, generation, pages, page_bytes, timeout_s, check):
        raise km.PadUnsafe(
            "an injected scratch read that could not be stopped", ended=threading.Event()
        )

    def where(self, address, instance=None, rank=None, page=None):
        return {"dest": None, "source": None}


def test_a_scratch_read_that_went_unsafe_leaves_the_tasks_answer_and_pages_as_without_evidence():
    """The task's answer says what its own read did: a scratch read that may still write (the scratch only, the
    source's own) changes neither the answer -- a mismatch, pull "read", no `ends` -- nor the task's pages, against
    the same task with a source that has no scratch (no evidence read at all)."""
    seen = {}
    for name, source in (("none", FakeGenSource()), ("unsafe", UnsafeScratchSource())):
        arena, export, mover = rig(source)
        try:
            _data, sigs = held(source, (2, 4))
            source.flip = 1
            _, fields, _ = mover.run(pull(export, [2, 4]), sigs, timeout=10)
            seen[name] = (
                {
                    k: v
                    for k, v in fields.items()
                    if k not in ("read_s", "busy_s", "elapsed_s", "scratch", "where")
                },
                [pad_bytes(arena, export, i) for i in range(2)],
                fields["scratch"],
                list(source.reads),
            )
        finally:
            mover.close()
            arena.close()
    (plain, plain_pages, plain_scratch, plain_reads), (unsafe, unsafe_pages, scratch, reads) = (
        seen["none"],
        seen["unsafe"],
    )
    assert (
        unsafe == plain and unsafe["pull"] == "read" and not unsafe["ok"] and "ends" not in unsafe
    )
    assert unsafe_pages == plain_pages and reads == plain_reads == [("g", 0, 3, [2, 4])]
    assert plain_scratch is None and "PadUnsafe" in scratch["error"]


def test_a_scratch_read_that_may_still_write_retires_the_scratch_for_the_run():
    """A read into the scratch that did not end cleanly (PadUnsafe: it may still write the scratch) retires it,
    counted: no later mismatch reads into it or checks it -- its evidence would be the late bytes'."""
    mod, box = fake_nixl(states=("ERR",))
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, hard_s=0.05, flush_s=0.0
    )
    src.connect({"g/0": gen_published([[1 << 40, PAGE, PAGE]], [[1 << 40, 16 * PAGE, 4]])})
    checked = []
    with pytest.raises(km.PadUnsafe):
        src.read_scratch("g", 0, 9, [3], PAGE, 5.0, lambda addrs: checked.append(addrs) or [None])
    assert src.counts["scratch_retired"] == 1 and not checked and len(box[0].xfers) == 1
    box[0].states = ["DONE"]
    with pytest.raises(km.MoverError, match="scratch is retired"):
        src.read_scratch("g", 0, 9, [3], PAGE, 5.0, lambda addrs: checked.append(addrs) or [None])
    assert not checked and len(box[0].xfers) == 1  # never read into again
    src.close()


def test_a_read_that_fails_or_may_still_write_is_answered_without_a_check():
    source = FakeGenSource()
    arena, export, mover = rig(source)
    try:
        _data, sigs = held(source, (1,))
        source.fail = 1
        _, failed, _ = mover.run(pull(export, [1]), sigs, timeout=10)
        source.unsafe = 1
        _, unsafe, _ = mover.run(pull(export, [1]), sigs, timeout=10)
        for fields, how in ((failed, "failed"), (unsafe, "unsafe")):
            assert (
                not fields["ok"] and fields["pull"] == how and fields["error"].startswith("pull: ")
            )
            assert "mismatch_pages" not in fields  # nothing was checked
        stats = mover.stats()["pulls"]
        assert (stats["failed"], stats["unsafe"], stats["read"]) == (1, 1, 0)
        assert mover.stats()["unsafe"] == {
            "pad": 1,
            "victim": 0,
            "land": 0,
            "scratch_retired": 0,
        }  # by path
    finally:
        mover.close()
        arena.close()


@pytest.mark.parametrize("native_on", [False, True])
def test_a_read_done_past_its_timeout_is_answered_failed_and_timed_out(monkeypatch, native_on):
    """NixlPullSource's TimeoutError -- the read said DONE, but past its timeout_s: its status is the transfer's last
    request's, so a GET of it may still land -- answered failed (nothing checked) and `timed_out`, on both paths: the
    rank retires that pad slice for good (ctx_side). A read that failed otherwise says no timed_out."""
    if native_on and km.native_module()[0] is None:
        pytest.skip("no native core here")
    source = FakeGenSource()
    _data, sigs = held(source, [1, 2])
    arena, export, mover = rig(source)
    mover.close()
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=source,
        pull_areas=km.pad_areas(export),
        native=native_on,
    )
    try:
        real = source.read

        def late(*a, **kw):
            real(*a, **kw)
            raise TimeoutError("a NIXL read of 2 pages of g/0 took over 5 s")

        monkeypatch.setattr(source, "read", late)
        op, fields, _ = mover.run(pull(export, [1, 2]), sigs, timeout=30)
        assert (op, fields["pull"], fields["ok"], fields.get("timed_out")) == (
            "verified",
            "failed",
            False,
            True,
        )
        source.fail = 1
        monkeypatch.setattr(source, "read", real)
        op, fields, _ = mover.run(pull(export, [1, 2]), sigs, timeout=30)
        assert fields["pull"] == "failed" and "timed_out" not in fields
    finally:
        mover.close()
        arena.close()


def test_a_pull_is_refused_without_a_source_outside_a_pad_or_with_its_pages_off():
    source = FakeGenSource()
    arena, export, mover = rig(source)
    bare = km.Mover(arena, small_layout(), threads=1, pull_areas=km.pad_areas(export))
    try:
        _data, sigs = held(source, (1, 2))
        ring = export["rank_areas"]["0"]["ring"][0]
        before = ctypes.string_at(arena.address(Grains("m0", ring[0], ring[1], ring[2], 1)), PAGE)
        cases = {
            "no gen_source": (bare, pull(export, [1, 2]), sigs),
            "landing pad": (
                mover,
                pull(export, [1], runs=[[[ring[0], ring[1], ring[2], 1]]]),
                sigs[:8],
            ),
            "generation pages": (
                mover,
                dict(pull(export, [1, 2]), source={"instance": "g", "rank": 0, "pages": [1]}),
                sigs,
            ),
            "writer signatures": (mover, pull(export, [1, 2]), sigs[:8]),
        }
        for why, (m, header, payload) in cases.items():
            op, fields, _ = m.run(header, payload, timeout=10)
            assert op == "verified" and not fields["ok"] and fields["pull"] == "refused", why
            assert fields["error"].startswith("refused") and why in fields["error"], (
                why,
                fields["error"],
            )
        assert source.reads == []  # nothing was read for a refused pull
        assert (
            ctypes.string_at(arena.address(Grains("m0", ring[0], ring[1], ring[2], 1)), PAGE)
            == before
        )
    finally:
        bare.close()
        mover.close()
        arena.close()


def test_the_server_tells_the_directory_only_of_pulls_that_checked_and_connects_forwarded_sources(
    tmp_path,
):
    source = FakeGenSource()
    arena, export, mover = rig(source)
    told = []
    server = km.MoverServer(
        mover, str(tmp_path / "mover.sock"), directory=lambda op, f, p: told.append((op, f))
    )
    link = km.MoverLink(
        str(tmp_path / "mover.sock"), fingerprint=mover.fingerprint, rank=0, role="ctx"
    )
    try:
        server.on_directory({"op": "hello", "gen_sources": {"g/0": {"kind": "fake"}, "g/1": None}})
        deadline = time.monotonic() + 10
        while "g/0" not in source.connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert source.connected == {"g/0": {"kind": "fake"}} and server.counts["gen_sources"] == 1
        _data, sigs = held(source, (1, 2))
        answers, done = [], threading.Semaphore(0)
        for fail in (False, True):
            source.fail = int(fail)
            link.post(
                pull(export, [1, 2]),
                sigs,
                on_result=lambda op, f, p: (answers.append(f), done.release()),
            )
            assert done.acquire(timeout=10)
        assert [f["pull"] for f in answers] == ["read", "failed"]
        while (
            not told and time.monotonic() < deadline
        ):  # (the ok verdict merged, sent by the poll loop: _OkVerdicts)
            time.sleep(0.01)
        assert [(op, f["ok"], f["tasks"]) for op, f in told] == [
            ("verified", True, 1)
        ]  # the failed one: the rank's
    finally:
        link.close()
        server.close()
        mover.close()
        arena.close()


def test_a_pad_pull_answered_unsafe_is_followed_by_pull_ended_to_its_rank_alone_once_its_read_ended(
    tmp_path,
):
    """An unsafe pad pull's answer carries `ends`; the link keeps the rank's callback for the `pull_ended` the mover
    sends once the read has ended (its PadUnsafe's `ended`), and the directory hears neither. A read that never says
    it ended gets no follow-up, and a closing mover waits no more."""
    source = FakeGenSource()
    arena, export, mover = rig(source)
    told = []
    server = km.MoverServer(
        mover, str(tmp_path / "mover.sock"), directory=lambda op, f, p: told.append((op, f))
    )
    link = km.MoverLink(
        str(tmp_path / "mover.sock"), fingerprint=mover.fingerprint, rank=0, role="ctx"
    )
    try:
        _data, sigs = held(source, (1, 2))
        got, more = [], threading.Semaphore(0)
        source.unsafe = 1
        task = link.post(
            pull(export, [1, 2]),
            sigs,
            on_result=lambda op, f, p: (got.append((op, f)), more.release()),
        )
        assert more.acquire(timeout=10)
        ((op, answer),) = got
        assert (
            op == "verified" and answer["pull"] == "unsafe" and answer["ends"] and not answer["ok"]
        )
        assert not more.acquire(
            timeout=3 * km.AFTER_UNSAFE_POLL_S
        )  # its read has not ended: nothing more
        assert task in link._waiting  # kept for the follow-up
        source.ended[0].set()
        assert more.acquire(timeout=10)
        op, ended = got[1]
        assert (
            op == "pull_ended"
            and ended["task"] == task
            and ended["pull"] == "unsafe"
            and ended["ended"]
        )
        assert task not in link._waiting and told == []  # the rank's alone, then forgotten
        assert mover.stats()["pulls"]["ended"] == 1 and mover.stats()["pulls"]["land"]["ended"] == 0
        source.unsafe = 1
        link.post(
            pull(export, [1, 2]),
            sigs,
            on_result=lambda op, f, p: (got.append((op, f)), more.release()),
        )
        assert more.acquire(timeout=10) and got[2][1]["ends"]
    finally:
        link.close()
        server.close()
        mover.close()  # its follow-up waits no more (that read never ended): given up, counted
        arena.close()
    deadline = time.monotonic() + 10
    while not mover.stats()["pulls"]["abandoned"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert (
        len(got) == 3
        and mover.stats()["pulls"]["ended"] == 1
        and mover.stats()["pulls"]["abandoned"] == 1
    )


# ---------------------------------------------------------------------------------------------------------------
# NixlPullSource


def agent_desc(blob: bytes, regions=(), handshake: bytes = b"") -> bytes:
    """tensorrt_llm's AgentDesc::serialize: u64 length + the NIXL metadata, u64 count + (base, total, chunk)
    triples, u64 length + the bounce handshake."""
    out = struct.pack("<Q", len(blob)) + blob + struct.pack("<Q", len(regions))
    for region in regions:
        out += struct.pack("<QQQ", *region)
    return out + struct.pack("<Q", len(handshake)) + handshake


def test_an_agent_description_is_read_as_tensorrt_llm_serializes_it():
    blob, regions = b"\x01nixl-metadata\x00", [(1 << 40, 3 << 20, 1 << 20), (2 << 40, 4096, 0)]
    assert km.parse_agent_desc(agent_desc(blob, regions, b"bounce")) == (blob, regions)
    assert km.parse_agent_desc(agent_desc(blob)[:-8]) == (
        blob,
        [],
    )  # a peer from before the handshake field
    for cut in (
        agent_desc(blob)[:5],
        agent_desc(blob, regions)[:-30],
        struct.pack("<Q", 99) + b"x",
    ):
        with pytest.raises(km.MoverError):
            km.parse_agent_desc(cut)


class FakeAgent:
    """NIXL Python's nixl_agent as NixlPullSource calls it: registrations, remote agents, connections and transfers
    recorded; a transfer's states come from `states` (one per call of transfer / check_xfer_state, the last one
    repeating); `release_fails`: release_xfer_handle raises (NIXL keeps a handle it cannot cancel)."""

    def __init__(self, name, config, states=("DONE",), release_fails=False):
        self.name, self.config = name, config
        self.states, self.release_fails = list(states), release_fails
        self.registered, self.remotes, self.connected, self.xfers, self.released = [], [], [], [], 0
        self.polls = 0

    def register_memory(self, descs, mem):
        self.registered.append((mem, list(descs)))

    def add_remote_agent(self, blob):
        self.remotes.append(blob)
        return blob.decode()

    def make_connection(self, name):
        self.connected.append(name)

    def remove_remote_agent(self, name):
        self.remotes.append(("removed", name))

    def get_xfer_descs(self, descs, mem):
        return (mem, list(descs))

    def initialize_xfer(self, op, local, remote, name):
        handle = SimpleNamespace(op=op, local=local, remote=remote, name=name)
        self.xfers.append(handle)
        return handle

    def _next(self):
        self.polls += 1
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def transfer(self, handle):
        return self._next()

    def check_xfer_state(self, handle):
        return self._next()

    def release_xfer_handle(self, handle):
        if self.release_fails:
            raise RuntimeError("NIXL_ERR_REPOST_ACTIVE")
        self.released += 1


def fake_nixl(**agent):
    box = []

    def make(name, config):
        box.append(FakeAgent(name, config, **agent))
        return box[-1]

    return SimpleNamespace(nixl_agent=make, nixl_agent_config=lambda **kw: kw), box


def gen_published(regions, spans, chunks=(), name="kvpool-gen-g-0"):
    return {
        "kind": "nixl",
        "name": name,
        "desc": agent_desc(name.encode(), chunks).hex(),
        "spans": spans,
        "regions": {str(FA): regions},
        "page_bytes": PAGE,
    }


def test_a_nixl_read_names_every_region_of_a_page_and_never_crosses_a_vmm_chunk():
    base0, base1, chunk = 1 << 40, 2 << 40, 64 << 10
    mod, box = fake_nixl()
    src = km.NixlPullSource("kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod)
    agent = box[0]
    assert agent.registered == [("DRAM", [(0x1000, 1 << 20, 0, "")])] and agent.config[
        "backends"
    ] == ["UCX"]
    src.connect(
        {
            "g/0": gen_published(
                [[base0, 24 << 10, 24 << 10], [base1, 40 << 10, 40 << 10]],
                [[base0, 1 << 20, 4], [base1, 1 << 20, 5]],
                [(base1, 1 << 20, chunk)],
            ),
            "g/1": {"kind": "fabric"},
        }
    )
    assert list(src.peers) == ["g/0"] and agent.connected == ["kvpool-gen-g-0"]
    src.read("g", 0, 9, [1, 3], [[(0x1000, PAGE)], [(0x1000 + PAGE, PAGE)]], 5.0)
    (xfer,) = agent.xfers
    assert xfer.op == "READ" and xfer.name == "kvpool-gen-g-0" and agent.released == 1
    assert xfer.local[0] == "DRAM" and xfer.remote[0] == "VRAM"
    # page 1: region 0 [24K, 48K) of pool 0; region 1 [40K, 80K) of pool 1 crosses the 64 KiB chunk at 64K
    assert xfer.remote[1] == [
        (base0 + (24 << 10), 24 << 10, 4),
        (base1 + (40 << 10), 24 << 10, 5),
        (base1 + (64 << 10), 16 << 10, 5),
        (base0 + (72 << 10), 24 << 10, 4),
        (base1 + (120 << 10), 8 << 10, 5),
        (base1 + (128 << 10), 32 << 10, 5),
    ]
    assert xfer.local[1] == [
        (0x1000, 24 << 10, 0),
        (0x1000 + (24 << 10), 24 << 10, 0),
        (0x1000 + (48 << 10), 16 << 10, 0),
        (0x1000 + PAGE, 24 << 10, 0),
        (0x1000 + PAGE + (24 << 10), 8 << 10, 0),
        (0x1000 + PAGE + (32 << 10), 32 << 10, 0),
    ]
    with pytest.raises(LookupError):
        src.read("g", 1, 9, [1], [[(0x1000, PAGE)]], 5.0)  # a rank that published no NIXL source
    src.connect(
        {
            "g/0": gen_published(
                [[base0, 24 << 10, 24 << 10]], [[base0, 1 << 20, 4]], name="g0-again"
            )
        }
    )
    assert src.peers["g/0"].name == "g0-again" and ("removed", "kvpool-gen-g-0") in agent.remotes


def test_a_read_counts_how_long_it_waited_for_the_agents_lock_and_held_it():
    """The agent's calls are serialized (one lock): gen_source's lock_wait_s / lock_wait_max_ms / lock_held_s on the
    stats line say what that costs the reads -- here one waits for another thread's 50 ms hold."""
    base, chunk = 1 << 40, 1 << 20
    mod, box = fake_nixl()
    src = km.NixlPullSource("kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod)
    src.connect(
        {"g/0": gen_published([[base, PAGE, PAGE]], [[base, 1 << 20, 4]], [(base, 1 << 20, chunk)])}
    )
    src.read("g", 0, 9, [1], [[(0x1000, PAGE)]], 5.0)
    first = dict(src.counts)
    assert first["lock_held_s"] > 0 and first["lock_wait_s"] >= 0 and first["lock_wait_max_ms"] >= 0
    holding, go = threading.Event(), threading.Event()

    def hold():
        with src._lock:
            holding.set()
            go.wait(5)
            time.sleep(0.05)

    t = threading.Thread(target=hold)
    t.start()
    holding.wait(5)
    go.set()
    src.read("g", 0, 9, [2], [[(0x1000, PAGE)]], 5.0)
    t.join()
    assert (
        src.counts["lock_wait_s"] - first["lock_wait_s"] >= 0.04
        and src.counts["lock_wait_max_ms"] >= 40
    )


def test_merged_descriptors_join_neighbours_only_inside_one_vmm_chunk_on_one_device():
    """mover._merged: one descriptor where both sides continue the one before, on the same device, inside one chunk
    of one registration; never across a chunk boundary, a gap on either side, a device change, or outside every
    registration -- the same bytes to the same places."""
    base, chunk, M = 1 << 40, 4 << 20, 1 << 20
    regions = [(base, 16 << 20, chunk)]
    local = [
        (0x1000, M, 0),
        (0x1000 + M, M, 0),
        (0x1000 + 2 * M, M, 0),
        (0x1000 + 3 * M, M, 0),
        (0x1000 + 4 * M, M, 0),
        (0x1000 + 6 * M, M, 0),
        (0x1000 + 7 * M, M, 0),
        (0x1000 + 8 * M, M, 0),
    ]
    remote = [
        (base, M, 4),
        (base + M, M, 4),
        (base + 2 * M, M, 4),
        (base + 3 * M, M, 4),  # chunk 0, joined
        (base + 4 * M, M, 4),  # chunk 1: not joined to chunk 0
        (base + 5 * M, M, 4),  # a gap on the local side before it
        (base + 6 * M, M, 5),  # another device
        (1 << 30, M, 4),
    ]  # no registration holds it
    pads = [(0x1000, 16 << 20)]  # this agent's one DRAM registration
    lo, re_ = km._merged(local, remote, regions, pads)
    assert re_ == [
        (base, 4 * M, 4),
        (base + 4 * M, M, 4),
        (base + 5 * M, M, 4),
        (base + 6 * M, M, 5),
        (1 << 30, M, 4),
    ]
    assert lo == [
        (0x1000, 4 * M, 0),
        (0x1000 + 4 * M, M, 0),
        (0x1000 + 6 * M, M, 0),
        (0x1000 + 7 * M, M, 0),
        (0x1000 + 8 * M, M, 0),
    ]
    assert (
        sum(n for _a, n, _d in lo) == sum(n for _a, n, _d in local) == sum(n for _a, n, _d in re_)
    )
    whole = [(base, 16 << 20, 0)]  # a registration with no chunks: one chunk
    assert km._merged(local[:2], remote[:2], whole, pads) == (
        [(0x1000, 2 * M, 0)],
        [(base, 2 * M, 4)],
    )


def test_merged_descriptors_never_join_across_two_local_registrations():
    """mover._merged on the local side: two of this agent's registrations that are neighbours in memory (a pad's grain
    runs, the arena's segments: each registered on its own) are still two -- a descriptor never covers both -- and a
    local address no registration holds is never merged; inside one registration neighbours join as before."""
    base, M = 1 << 40, 1 << 20
    regions = [(base, 16 << 20, 16 << 20)]
    local = [(0x1000 + j * M, M, 0) for j in range(4)]
    remote = [(base + j * M, M, 4) for j in range(4)]
    one = [(0x1000, 4 * M)]
    two = [(0x1000, 2 * M), (0x1000 + 2 * M, 2 * M)]  # neighbours in memory, registered apart
    assert km._merged(local, remote, regions, one) == ([(0x1000, 4 * M, 0)], [(base, 4 * M, 4)])
    assert km._merged(local, remote, regions, two) == (
        [(0x1000, 2 * M, 0), (0x1000 + 2 * M, 2 * M, 0)],
        [(base, 2 * M, 4), (base + 2 * M, 2 * M, 4)],
    )
    assert km._merged(local, remote, regions, []) == (
        local,
        remote,
    )  # no registration holds them: as they are
    straddle = [
        (0x1000, M + M // 2),
        (0x1000 + M + M // 2, 3 * M),
    ]  # page 1 is in neither whole: never joined
    lo, _re = km._merged(local, remote, regions, straddle)
    assert lo == [(0x1000, M, 0), (0x1000 + M, M, 0), (0x1000 + 2 * M, 2 * M, 0)]


def test_a_merging_source_counts_its_descriptors_and_keeps_them_inside_its_pads(monkeypatch):
    """NixlPullSource(merge=True) over two pads registered apart that are neighbours in memory: a read whose pages run
    over both sends one descriptor a pad, never one over the two; `descs` / `descs_merged` say what went out and what
    the merge saved."""
    base, chunk = 1 << 40, 64 * PAGE
    pads = [(0x1000, 3 * PAGE), (0x1000 + 3 * PAGE, 3 * PAGE)]
    mod, box = fake_nixl()
    src = km.NixlPullSource("kvpool-mover-m0", pads, fa_group=FA, nixl=mod, merge=True)
    src.connect(
        {
            "g/0": gen_published(
                [[base, PAGE, PAGE]], [[base, 64 * PAGE, 4]], [(base, 64 * PAGE, chunk)]
            )
        }
    )
    src.read("g", 0, 9, list(range(1, 7)), [[(0x1000 + j * PAGE, PAGE)] for j in range(6)], 5.0)
    (xfer,) = box[0].xfers
    assert xfer.remote[1] == [(base + PAGE, 3 * PAGE, 4), (base + 4 * PAGE, 3 * PAGE, 4)]
    assert [(a, n) for a, n, _d in xfer.local[1]] == pads
    assert src.counts["descs"] == 2 and src.counts["descs_merged"] == 4


def test_a_source_that_merges_sends_a_runs_pages_as_one_descriptor_per_chunk(monkeypatch):
    """NixlPullSource(merge=True) -- PAD_MERGE_ENV=1 in the mover's environment (make_gen_source) --: pages that follow
    each other in the source and in the pad go as one descriptor a VMM chunk; without it, one a page. The depth
    (PAD_INFLIGHT_ENV) no longer turns it on; a value but 0 / 1 is refused."""
    base, chunk = 1 << 40, 4 * PAGE
    for merge, want in ((False, 6), (True, 2)):
        mod, box = fake_nixl()
        src = km.NixlPullSource(
            "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, merge=merge
        )
        src.connect(
            {
                "g/0": gen_published(
                    [[base, PAGE, PAGE]], [[base, 64 * PAGE, 4]], [(base, 64 * PAGE, chunk)]
                )
            }
        )
        src.read("g", 0, 9, list(range(1, 7)), [[(0x1000 + j * PAGE, PAGE)] for j in range(6)], 5.0)
        (xfer,) = box[0].xfers
        assert len(xfer.remote[1]) == want and sum(n for _a, n, _d in xfer.remote[1]) == 6 * PAGE
        if merge:  # pages 1-3 in chunk 0, pages 4-6 in chunk 1
            assert xfer.remote[1] == [(base + PAGE, 3 * PAGE, 4), (base + 4 * PAGE, 3 * PAGE, 4)]
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    try:
        monkeypatch.setenv("TRTLLM_KV_POOL_PAD_INFLIGHT", "8")  # the depth alone: no merge
        for value, merged in (("", False), ("0", False), ("1", True)):
            monkeypatch.setenv(km.PAD_MERGE_ENV, value)
            mod, _box = fake_nixl()
            got = km.make_gen_source(
                {"kind": "nixl"}, arena, [], fa_group=FA, name="kvpool-mover-m0", nixl=mod
            )
            assert got.merge is merged
        monkeypatch.setenv(km.PAD_MERGE_ENV, "8")
        with pytest.raises(km.MoverError, match="0 or 1"):
            km.make_gen_source(
                {"kind": "nixl"},
                arena,
                [],
                fa_group=FA,
                name="kvpool-mover-m0",
                nixl=fake_nixl()[0],
            )
    finally:
        arena.close()


def _slow_source(registered):
    """A NixlPullSource's descriptor half alone (no agent): the Python way (`fast_descs` off)."""
    src = km.NixlPullSource.__new__(km.NixlPullSource)
    src.registered, src.counts, src.fast_descs = list(registered), {}, False
    return src


def _rows(x):
    return [tuple(int(v) for v in r) for r in x]


@pytest.mark.parametrize("seed", range(40))
def test_the_numpy_descriptors_are_the_python_loops_row_for_row(seed):
    """mover._fast_descs (TRTLLM_KV_POOL_PAD_FAST_DESCS) against NixlPullSource._page_descs' Python loop over random
    layouts -- one to four regions, strides of a page or of a region (V2: a pool a region), page runs and scattered
    pages, pads of whole pages or of grains, VMM chunks that cut pieces or not, two devices, one or two local
    registrations --, merged and not: the same rows in the same order wherever it takes the read; it declines (None)
    only for a piece over a VMM chunk, a page in two spans or an address outside every span."""
    rng = random.Random(seed)
    nreg = rng.choice((1, 2, 4))
    sizes = [rng.choice((8, 24, 32, 40)) << 10 for _ in range(nreg)]
    page = sum(sizes)
    slots = 64
    interleaved = rng.random() < 0.5
    base = 1 << 40
    if interleaved:
        regions = [(base + sum(sizes[:r]), page, sizes[r]) for r in range(nreg)]
        spans = [(base, page * slots, 4)]
    else:
        regions = [(base + r * (1 << 30), sizes[r], sizes[r]) for r in range(nreg)]
        spans = [(base + r * (1 << 30), sizes[r] * slots, 4 + r % 2) for r in range(nreg)]
    chunk = rng.choice((0, 1 << 20, 3 * page, page * slots * 2, 96 << 10))
    chunks = [(b, n, chunk) for b, n, _d in spans]
    k = rng.randint(1, 12)
    pages = (
        list(range(rng.randint(0, slots - k), slots))[:k]
        if rng.random() < 0.5
        else rng.sample(range(slots), k)
    )
    grain = rng.choice((page, 512 << 10)) if page <= 512 << 10 else page
    pad = 0x10000000
    dsts = [[(pad + j * grain, grain)] for j in range(k)]
    if rng.random() < 0.1:  # a page in two spans: the Python way
        dsts[0] = [(pad, sizes[0]), (pad + sizes[0], page)]
    regs = (
        [(pad, k * grain)] if rng.random() < 0.7 else [(pad, grain), (pad + grain, (k - 1) * grain)]
    )
    peer = km._Peer("p", "", regions, spans, chunks)
    for merge in (False, True):
        want = _slow_source(regs)._page_descs(peer, regions, pages, dsts, merge)
        got = km._fast_descs(regions, pages, dsts, chunks, spans, regs, merge)
        if got is None:
            crosses = any(
                (ra - b) // c != (ra + n - 1 - b) // c
                for b, t, c in chunks
                if 0 < c < t
                for ra, n in [(rb + st * p, sz) for p in pages for rb, st, sz in regions]
                if b <= ra < b + t
            )
            assert crosses or len(dsts[0]) > 1, (seed, merge)
            continue
        assert got[0].dtype == np.int64 and got[0].shape == (len(want[0]), 3)
        assert _rows(got[0]) == want[0] and _rows(got[1]) == want[1], (seed, merge)


def test_a_source_with_fast_descriptors_hands_nixl_arrays_and_the_same_rows(monkeypatch):
    """NixlPullSource(fast_descs=True) -- PAD_FAST_DESCS_ENV=1 in the mover's environment (make_gen_source) --: a
    read's descriptors go to the agent as a uint64 array, the same rows as without it (descs_fast counts the reads it
    took); a page in two spans goes the Python way; an agent that refuses arrays gets tuples (descs_array_refused)."""
    base, chunk = 1 << 40, 4 * PAGE
    published = gen_published(
        [[base, PAGE, PAGE]], [[base, 64 * PAGE, 4]], [(base, 64 * PAGE, chunk)]
    )
    seen = {}
    for fast in (False, True):
        mod, box = fake_nixl()
        src = km.NixlPullSource(
            "kvpool-mover-m0",
            [(0x1000, 8 << 20)],
            fa_group=FA,
            nixl=mod,
            merge=True,
            fast_descs=fast,
        )
        src.connect({"g/0": published})
        src.read("g", 0, 9, list(range(1, 7)), [[(0x1000 + j * PAGE, PAGE)] for j in range(6)], 5.0)
        (xfer,) = box[0].xfers
        seen[fast] = (_rows(xfer.local[1]), _rows(xfer.remote[1]))
        assert isinstance(xfer.remote[1][0], np.ndarray) is fast and src.counts.get(
            "descs_fast", 0
        ) == int(fast)
    assert seen[True] == seen[False] and seen[True][1] == [
        (base + PAGE, 3 * PAGE, 4),
        (base + 4 * PAGE, 3 * PAGE, 4),
    ]
    mod, box = fake_nixl()
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(0x1000, 8 << 20)], fa_group=FA, nixl=mod, fast_descs=True
    )
    src.connect({"g/0": published})
    src.read(
        "g", 0, 9, [1], [[(0x1000, PAGE // 2), (0x1000 + PAGE // 2, PAGE // 2)]], 5.0
    )  # two spans: Python
    assert "descs_fast" not in src.counts
    assert _rows(box[0].xfers[0].remote[1]) == [
        (base + PAGE, PAGE // 2, 4),
        (base + PAGE + PAGE // 2, PAGE // 2, 4),
    ]

    def refuse(descs, mem):
        if isinstance(descs, np.ndarray):
            raise TypeError("descs must be a list")
        return (mem, list(descs))

    box[0].get_xfer_descs = refuse
    src.read("g", 0, 9, [2], [[(0x1000, PAGE)]], 5.0)
    assert src.counts["descs_array_refused"] == 1 and box[0].xfers[-1].remote[1] == [
        (base + 2 * PAGE, PAGE, 4)
    ]
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    try:
        for value, on in (("", False), ("0", False), ("1", True)):
            monkeypatch.setenv(km.PAD_FAST_DESCS_ENV, value)
            got = km.make_gen_source(
                {"kind": "nixl"},
                arena,
                [],
                fa_group=FA,
                name="kvpool-mover-m0",
                nixl=fake_nixl()[0],
            )
            assert got.fast_descs is on
        monkeypatch.setenv(km.PAD_FAST_DESCS_ENV, "yes")
        with pytest.raises(km.MoverError, match="0 or 1"):
            km.make_gen_source(
                {"kind": "nixl"},
                arena,
                [],
                fa_group=FA,
                name="kvpool-mover-m0",
                nixl=fake_nixl()[0],
            )
    finally:
        arena.close()


@pytest.mark.parametrize(
    "states,release_fails,error",
    [
        (
            ("PROC",) * 6 + ("DONE",),
            False,
            TimeoutError,
        ),  # late: waited for until it completed, then failed
        (("PROC",), False, km.PadUnsafe),  # never ends: it may still write
        (("ERR",), False, km.PadUnsafe),  # an error: other requests of it may still be in flight
        (("ERR",), True, km.PadUnsafe),  # NIXL keeps its handle
    ],
    ids=["late", "hung", "error", "kept"],
)
def test_a_nixl_read_that_does_not_finish_in_time_is_never_left_writing_unannounced(
    states, release_fails, error
):
    """Only a read NIXL says completed is "failed" (nothing of it writes any more); one that ended in an error or
    still runs may still write: PadUnsafe."""
    mod, box = fake_nixl(states=states, release_fails=release_fails)
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, hard_s=0.05, flush_s=0.0
    )
    src.connect({"g/0": gen_published([[1 << 40, PAGE, PAGE]], [[1 << 40, 1 << 20, 0]])})
    with pytest.raises(error):
        src.read("g", 0, 1, [0], [[(0x1000, PAGE)]], 0.0005)
    if error is TimeoutError:
        assert (
            box[0].states == ["DONE"] and box[0].released == 1
        )  # polled on past the timeout until it ended
    assert src.counts["unsafe"] == int(error is km.PadUnsafe)
    src.close()


class LoggedAgent(FakeAgent):
    """FakeAgent, the order of its endpoint closes, adds and releases kept (`log`)."""

    def __init__(self, name, config, **kw):
        super().__init__(name, config, **kw)
        self.log = []

    def add_remote_agent(self, blob):
        self.log.append(("add", blob.decode()))
        return super().add_remote_agent(blob)

    def remove_remote_agent(self, name):
        self.log.append(("remove", name))
        super().remove_remote_agent(name)

    def release_xfer_handle(self, handle):
        super().release_xfer_handle(handle)
        self.log.append(("release", handle.name))


def logged_nixl(**agent):
    box = []

    def make(name, config):
        box.append(LoggedAgent(name, config, **agent))
        return box[-1]

    return SimpleNamespace(nixl_agent=make, nixl_agent_config=lambda **kw: kw), box


def test_a_read_that_failed_in_flight_ends_only_once_its_peers_endpoints_were_closed_after_it():
    """NIXL says ERR while other requests of the read may still be in flight: unsafe, and its Event is set only
    after the endpoints to that rank were closed (remove_remote_agent: UCX flushes their queue pairs), FLUSH_S more
    and the transfer let go -- the rank added back for later reads. A second read posted to the same endpoints is
    covered by that one close; one posted to the new ones gets its own."""
    mod, box = logged_nixl(states=("ERR",))
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, hard_s=0.05, flush_s=0.01
    )
    src.connect({"g/0": gen_published([[1 << 40, PAGE, PAGE]], [[1 << 40, 1 << 20, 0]])})
    agent, first_peer = box[0], src.peers["g/0"]
    posted, reset = threading.Event(), src._reset
    src._reset = lambda key, peer: posted.wait(10) and reset(
        key, peer
    )  # both reads posted before any close
    caught = []
    for _ in range(2):  # both posted to the endpoints there are now
        with pytest.raises(km.PadUnsafe) as e:
            src.read("g", 0, 1, [0], [[(0x1000, PAGE)]], 0.01)
        caught.append(e.value)
    assert not any(c.ended.is_set() for c in caught)  # nothing said before the close
    posted.set()
    assert all(c.ended.wait(10) for c in caught)
    assert agent.log[:2] == [("add", "kvpool-gen-g-0"), ("remove", "kvpool-gen-g-0")]
    assert (
        agent.log[2] == ("add", "kvpool-gen-g-0")
        and agent.log.count(("release", "kvpool-gen-g-0")) == 2
    )
    assert agent.log.index(("remove", "kvpool-gen-g-0")) < agent.log.index(
        ("release", "kvpool-gen-g-0")
    )
    assert (
        src.counts["endpoint_resets"] == 1
        and src.counts["unsafe_ended"] == 2
        and src.counts["unsafe"] == 2
    )
    assert (
        src.peers["g/0"] is not first_peer and src.peers["g/0"].name == "kvpool-gen-g-0"
    )  # readable again
    with pytest.raises(km.PadUnsafe) as e:
        src.read(
            "g", 0, 1, [0], [[(0x1000, PAGE)]], 0.01
        )  # on the new endpoints: closed again for it
    assert e.value.ended.wait(10) and src.counts["endpoint_resets"] == 2
    src.close()


def test_with_errors_classed_as_drained_again_a_read_in_flight_is_answered_failed(monkeypatch):
    """The earlier classification (only a read still running may write) put back: an ERR read whose handle NIXL lets go
    is answered failed -- nothing would hold its destination while the rest of it lands. The test above fails then."""
    monkeypatch.setattr(km, "read_may_still_write", lambda state: state == "PROC")
    mod, _box = logged_nixl(states=("ERR",))
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, hard_s=0.05, flush_s=0.0
    )
    src.connect({"g/0": gen_published([[1 << 40, PAGE, PAGE]], [[1 << 40, 1 << 20, 0]])})
    with pytest.raises(RuntimeError) as e:
        src.read("g", 0, 1, [0], [[(0x1000, PAGE)]], 0.01)
    assert not isinstance(e.value, km.PadUnsafe) and src.counts["endpoint_resets"] == 0
    src.close()


def ucx_unset(monkeypatch) -> None:
    """No UCX setting of this process survives the test (make_gen_source writes os.environ itself)."""
    for env in ("UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_GID_INDEX"):
        monkeypatch.setenv(env, "")  # recorded first, so that teardown puts back what was there
        monkeypatch.delenv(env)


def test_the_mover_config_makes_the_nixl_source_with_ucx_set_first_and_the_pads_registered(
    monkeypatch,
):
    ucx_unset(monkeypatch)
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    try:
        cfg = dict(
            mover_config(2, 2, pad_grains=3), gen_source={"kind": "nixl", "net_devices": "mlx5_0:1"}
        )
        export = km.hello_export(arena, cfg)
        assert export["pulls"] == "nixl" and "pulls" not in km.hello_export(
            arena, mover_config(2, 2, pad_grains=3)
        )
        pads = km.pad_areas(export)
        mod, box = fake_nixl()
        src = km.make_gen_source(
            cfg["gen_source"], arena, pads, fa_group=FA, name="kvpool-mover-m0", nixl=mod
        )
        assert isinstance(src, km.NixlPullSource) and os.environ["UCX_TLS"] == "rc,self"
        assert os.environ["UCX_NET_DEVICES"] == "mlx5_0:1" and "UCX_IB_GID_INDEX" not in os.environ
        spans = arena.spans([Grains("m0", *run) for run in pads])
        assert box[0].registered == [("DRAM", [(a, n, 0, "") for a, n in spans])]
        assert sum(n for _a, n in spans) == 3 * GRAIN_BYTES
        with pytest.raises(km.MoverError):
            km.make_gen_source({"kind": "fabric"}, arena, pads, fa_group=FA, name="x", nixl=mod)
    finally:
        arena.close()


def _real_nixl():
    extra = os.environ.get("KVPOOL_TEST_NIXL_PATH", "").strip()
    if extra and extra not in sys.path:
        sys.path.append(extra)
    try:
        return km._nixl_module()
    except km.MoverError:
        pytest.skip(
            "NIXL Python is not importable here (KVPOOL_TEST_NIXL_PATH may name a directory holding it)"
        )


def test_the_nixl_pull_source_reads_a_generation_ranks_pages_through_a_real_agent(monkeypatch):
    """A real NIXL agent pair in this process (DRAM loopback over UCX): the "generation rank" registers its two
    region pools, the second one 64 KiB chunk by chunk as a VMM pool would be, and publishes tensorrt_llm's AgentDesc
    of its metadata; the mover's source reads pages 1 and 3 -- the second region of page 1 crosses a chunk -- into
    its pad, byte for byte."""
    mod = _real_nixl()
    ucx_unset(monkeypatch)
    monkeypatch.setenv("UCX_TLS", os.environ.get("KVPOOL_TEST_UCX_TLS", "tcp,sm,self"))
    chunk = 64 << 10
    pool0 = np.random.default_rng(1).integers(0, 0x7F, 8 * (24 << 10), dtype=np.uint8)
    pool1 = np.random.default_rng(2).integers(0, 0x7F, 8 * (40 << 10), dtype=np.uint8)
    pad = np.zeros(2 * PAGE, dtype=np.uint8)
    b0, b1, bp = (int(x.ctypes.data) for x in (pool0, pool1, pad))
    holder = mod.nixl_agent(
        f"kvpool-gen-test-{os.getpid()}", mod.nixl_agent_config(backends=["UCX"])
    )
    holder.register_memory(
        [(b0, pool0.nbytes, 0, "")]
        + [(b1 + k, min(chunk, pool1.nbytes - k), 0, "") for k in range(0, pool1.nbytes, chunk)],
        "DRAM",
    )
    published = {
        "kind": "nixl",
        "name": holder.name,
        "desc": agent_desc(holder.get_agent_metadata(), [(b1, pool1.nbytes, chunk)]).hex(),
        "spans": [[b0, pool0.nbytes, 0], [b1, pool1.nbytes, 0]],
        "regions": {str(FA): [[b0, 24 << 10, 24 << 10], [b1, 40 << 10, 40 << 10]]},
        "page_bytes": PAGE,
    }
    src = km.NixlPullSource(
        f"kvpool-mover-test-{os.getpid()}",
        [(bp, pad.nbytes)],
        fa_group=FA,
        nixl=mod,
        remote_mem="DRAM",
    )
    try:
        src.connect({"g/0": published})
        assert list(src.peers) == ["g/0"], src.counts
        src.read("g", 0, 1, [1, 3], [[(bp, PAGE)], [(bp + PAGE, PAGE)]], 10.0)
        want = b"".join(
            pool0[p * (24 << 10) : (p + 1) * (24 << 10)].tobytes()
            + pool1[p * (40 << 10) : (p + 1) * (40 << 10)].tobytes()
            for p in (1, 3)
        )
        assert pad.tobytes() == want and src.counts["reads"] == 1 and src.counts["read_errors"] == 0
    finally:
        src.close()


def test_the_mover_by_path_serves_pulls_through_its_own_nixl_agent(tmp_path, monkeypatch):
    """mover.py run by path (serve(), attach then plan, no directory) with a gen_source: its NIXL agent is made and
    its pads registered before it serves (`pulls`, `pad_runs` on its serving line), still without tensorrt_llm; a
    pull from a generation rank it has no source of is answered `failed` -- never refused, never checked."""
    import json
    import signal
    import subprocess

    _real_nixl()
    extra = os.environ.get("KVPOOL_TEST_NIXL_PATH", "").strip()
    env = dict(os.environ)
    if extra:
        env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH", ""), extra) if p)
    layout = small_layout()
    sock = f"/tmp/kvpm-{os.getpid()}-pull.sock"  # AF_UNIX paths are short; the file itself is empty
    cfg = dict(
        mover_config(2, 2, pad_grains=4),
        machine="m0",
        arena="anon",
        numa_bytes={"0": 4 * SEG},
        segment_bytes=SEG,
        layout=km.layout_doc(layout),
        socket=sock,
        threads=1,
        gen_source={
            "kind": "nixl",
            "ucx_tls": os.environ.get("KVPOOL_TEST_UCX_TLS", "tcp,sm,self"),
        },
    )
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
            env=env,
        )
    try:
        deadline, serving = time.monotonic() + 60, None
        while serving is None and proc.poll() is None and time.monotonic() < deadline:
            for line in (tmp_path / "mover.out").read_text().splitlines():
                if line.startswith("{") and '"serving"' in line:
                    serving = json.loads(line)
            time.sleep(0.05)
        assert serving is not None, (tmp_path / "mover.out").read_text()[-3000:]
        assert (
            serving["pulls"] == "nixl"
            and serving["pad_runs"] >= 1
            and serving["tensorrt_llm"] is False
        )
        twin = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
        export = km.hello_export(
            twin, mover_config(2, 2, pad_grains=4)
        )  # the same carve as the mover's
        twin.close()
        link = km.MoverLink(sock, fingerprint=layout.fingerprint(), rank=0, role="ctx")
        try:
            got, done = [], threading.Event()
            link.post(
                pull(export, [1]),
                km.pack_sigs([7]),
                on_result=lambda op, fields, payload: (got.append(fields), done.set()),
            )
            assert done.wait(30)
            assert (
                got[0]["pull"] == "failed"
                and "no NIXL source of generation rank g/0" in got[0]["error"]
            )
        finally:
            link.close()
    finally:
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=60)
    assert rc == 0, (tmp_path / "mover.out").read_text()[-3000:]


def test_the_nic_is_given_no_registration_above_2_gib_and_a_read_is_cut_at_its_ends(
    monkeypatch, capsys
):
    """Mooncake's MC_MAX_MR_SIZE rule (a direct MR past 2^32 bytes may wrap): the arena's segments (4 GiB
    here, SEGMENT_BYTES 16 GiB by default) are registered in pieces of at most NIC_REG_MAX_BYTES, said at the
    start; a destination across the end of one piece is cut there, the source's bytes cut alike; a registration above
    the limit is refused before the NIC sees it."""
    assert km.NIC_REG_MAX_BYTES == 2 << 30
    assert km.nic_pieces([(0, 5 << 30)]) == [(0, 2 << 30), (2 << 30, 2 << 30), (4 << 30, 1 << 30)]
    mod, box = fake_nixl()
    seg = 4 << 30
    src = km.NixlPullSource("kvpool-mover-m0", [(1 << 40, seg)], fa_group=FA, nixl=mod)
    assert box[0].registered == [
        ("DRAM", [(1 << 40, 2 << 30, 0, ""), ((1 << 40) + (2 << 30), 2 << 30, 0, "")])
    ]
    assert (
        "NIC registrations: 2 DRAM descriptors, the largest 2048 MiB, 4.0 GiB in all (each at most 2 GiB)"
        in (capsys.readouterr().err)
    )
    base0 = 1 << 41
    src.connect({"g/0": gen_published([[base0, PAGE, PAGE]], [[base0, 1 << 30, 4]])})
    edge = (1 << 40) + (2 << 30) - (16 << 10)  # 16 KiB before the pieces' boundary
    src.read("g", 0, 9, [2], [[(edge, PAGE)]], 5.0)
    (xfer,) = box[0].xfers
    assert xfer.local[1] == [(edge, 16 << 10, 0), (edge + (16 << 10), PAGE - (16 << 10), 0)]
    assert xfer.remote[1] == [
        (base0 + 2 * PAGE, 16 << 10, 4),
        (base0 + 2 * PAGE + (16 << 10), PAGE - (16 << 10), 4),
    ]
    with pytest.raises(km.MoverError, match="above 2147483648 B"):
        src._register([(1 << 42, (2 << 30) + 1)])


def test_fast_descriptors_hand_a_read_across_a_registration_end_to_the_cutting_path(monkeypatch):
    mod, box = fake_nixl()
    src = km.NixlPullSource(
        "kvpool-mover-m0", [(1 << 40, 4 << 30)], fa_group=FA, nixl=mod, fast_descs=True
    )
    base0 = 1 << 41
    src.connect({"g/0": gen_published([[base0, PAGE, PAGE]], [[base0, 1 << 30, 4]])})
    edge = (1 << 40) + (2 << 30) - (16 << 10)
    src.read("g", 0, 9, [2], [[(edge, PAGE)]], 5.0)
    (xfer,) = box[0].xfers
    rows = [tuple(int(x) for x in r) for r in xfer.local[1]]
    assert rows == [(edge, 16 << 10, 0), (edge + (16 << 10), PAGE - (16 << 10), 0)]
    assert src.counts.get("descs_fast", 0) == 0  # (the numpy way did not take it)


def test_a_real_agent_reads_across_its_registration_ends_byte_for_byte(monkeypatch):
    """The same cut through a real NIXL agent pair (DRAM loopback over UCX), the limit made small so that the pad
    is several registrations and a page straddles two of them: every byte where it belongs."""
    mod = _real_nixl()
    ucx_unset(monkeypatch)
    monkeypatch.setenv("UCX_TLS", os.environ.get("KVPOOL_TEST_UCX_TLS", "tcp,sm,self"))
    monkeypatch.setattr(
        km, "NIC_REG_MAX_BYTES", 96 << 10
    )  # pieces of 96 KiB: the second page crosses one
    pool = np.random.default_rng(3).integers(0, 0x7F, 8 * PAGE, dtype=np.uint8)
    pad = np.zeros(4 * PAGE, dtype=np.uint8)
    b0, bp = int(pool.ctypes.data), int(pad.ctypes.data)
    holder = mod.nixl_agent(
        f"kvpool-gen-cut-{os.getpid()}", mod.nixl_agent_config(backends=["UCX"])
    )
    holder.register_memory([(b0, pool.nbytes, 0, "")], "DRAM")
    published = {
        "kind": "nixl",
        "name": holder.name,
        "desc": agent_desc(holder.get_agent_metadata(), []).hex(),
        "spans": [[b0, pool.nbytes, 0]],
        "regions": {str(FA): [[b0, PAGE, PAGE]]},
        "page_bytes": PAGE,
    }
    src = km.NixlPullSource(
        f"kvpool-mover-cut-{os.getpid()}",
        [(bp, pad.nbytes)],
        fa_group=FA,
        nixl=mod,
        remote_mem="DRAM",
    )
    try:
        assert len(src.registered) == -(-pad.nbytes // (96 << 10)) > 2
        src.connect({"g/0": published})
        a, b = PAGE, 3 * PAGE - (16 << 10)  # [64K, 128K) crosses 96K, [176K, 240K) crosses 192K
        src.read("g", 0, 1, [5, 1], [[(bp + a, PAGE)], [(bp + b, PAGE)]], 10.0)
        assert pad[a : a + PAGE].tobytes() == pool[5 * PAGE : 6 * PAGE].tobytes()
        assert pad[b : b + PAGE].tobytes() == pool[PAGE : 2 * PAGE].tobytes()
        assert src.counts["read_errors"] == 0
    finally:
        src.close()
