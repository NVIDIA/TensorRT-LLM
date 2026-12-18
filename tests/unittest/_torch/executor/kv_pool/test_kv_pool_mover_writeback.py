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
"""The write-back by pull (TRTLLM_KV_POOL_GEN_WRITEBACK=pull): the
directory orders the destination machine's mover to read a generation rank's finished blocks over the NIC into arena
grains it reserved for them (`pull` with `land`), the mover -- the writer, so I15 holds -- checks every block against
its writer's signature and answers `landed` for every outcome: read and ok (the owner may change), read and not ok,
refused, failed, unsafe (the grains are quarantined). Only the directory orders a land pull, never into a rank area.
The pad pulls of a bind's gen_reads keep their own rules (test_kv_pool_mover_pull.py)."""

__extra_import_path__ = ["."]

import ctypes
import gc
import os
import threading
import time

import numpy as np
import pytest
from ctx_fakes import FA, SEG, Device, FakeGenSource, mover_config, page_data, small_layout, xxh3
from dataplane_fakes import load_kv_pool
from test_kv_pool_mover_pull import _real_nixl, agent_desc, fake_nixl, gen_published, ucx_unset

pytest.importorskip("xxhash")
pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import Grains  # noqa: E402

PAGE = sum(
    n for n, _el in ((24 << 10, "e4m3"), (40 << 10, "e4m3"))
)  # the small layout's full-attention page


def rig(source=None):
    """An arena (one node, 4 segments), its hello export with one rank's ring, check area and pad at the top of the
    last segment, and a Mover that pulls through `source` and knows the reserved rank areas."""
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=4))
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=source,
        pull_areas=km.pad_areas(export),
        reserved=export["reserved"],
    )
    return arena, export, mover


def writeback(gen_pages, *, runs=None, rank=0, task=11):
    """The directory's order: blocks `gen_pages` of generation rank g/`rank` into free grains of segment 0, a grain a
    block (the directory reserved them for this task)."""
    runs = runs or [[[0, 0, 2 * j, 1]] for j in range(len(gen_pages))]
    return {
        "kind": "pull",
        "land": True,
        "task": task,
        "group": FA,
        "rid": "r1",
        "version": 2,
        "machine": "m0",
        "pages": runs,
        "source": {"instance": "g", "rank": rank, "generation": 3, "pages": list(gen_pages)},
        "timeout_s": 5.0,
    }


def held(source, pages, rank=0, seed=60):
    device = source.hbm.setdefault(("g", rank), Device(16))
    data = {p: page_data(FA, seed + p) for p in pages}
    for p, b in data.items():
        device.write(FA, p, b)
    return data, km.pack_sigs([xxh3(data[p]) for p in pages])


def grain(arena, run):
    return ctypes.string_at(arena.address(Grains("m0", *run)), PAGE)


def run_trusted(mover, header, payload):
    task = mover.submit(header, payload, trusted=True)
    assert task.done.wait(10)
    return task.answer


def test_a_write_back_pull_lands_in_its_grains_is_checked_and_answered_landed():
    source = FakeGenSource()
    arena, _export, mover = rig(source)
    try:
        data, sigs = held(source, (3, 5))
        op, fields, _ = run_trusted(mover, writeback([3, 5]), sigs)
        assert (
            op == "landed"
            and fields["ok"]
            and fields["pull"] == "read"
            and fields["mismatch_pages"] == 0
        )
        assert fields["task"] == 11 and fields["version"] == 2 and fields["mover"] == "m0"
        assert [grain(arena, [0, 0, 2 * j, 1]) for j in (0, 1)] == [data[3], data[5]]
        assert source.reads == [("g", 0, 3, [3, 5])]
        pulls = mover.stats()["pulls"]
        assert (
            pulls["land"]["read"] == 1 and pulls["land"]["bytes"] == 2 * PAGE and pulls["read"] == 0
        )
    finally:
        mover.close()
        arena.close()


def test_a_block_that_differs_from_its_writer_never_lands_and_every_failure_is_answered_landed():
    source = FakeGenSource()
    arena, _export, mover = rig(source)
    try:
        _data, sigs = held(source, (2, 4))
        source.flip = 1  # one bit off in the first block, on its way
        op, bad, _ = run_trusted(mover, writeback([2, 4]), sigs)
        assert op == "landed" and not bad["ok"] and bad["pull"] == "read" and bad["mismatch"] == [0]
        source.fail = 1
        _, failed, _ = run_trusted(mover, writeback([2, 4], task=12), sigs)
        source.unsafe = 1
        _, unsafe, _ = run_trusted(mover, writeback([2, 4], task=13), sigs)
        for fields, how in ((failed, "failed"), (unsafe, "unsafe")):
            assert not fields["ok"] and fields["pull"] == how and "mismatch_pages" not in fields
        land = mover.stats()["pulls"]["land"]
        assert (land["read"], land["failed"], land["unsafe"]) == (1, 1, 1)
    finally:
        mover.close()
        arena.close()


def test_only_the_directory_orders_a_land_pull_and_never_into_a_rank_area():
    source = FakeGenSource()
    arena, export, mover = rig(source)
    bare = km.Mover(arena, small_layout(), threads=1, reserved=export["reserved"])
    try:
        _data, sigs = held(source, (1,))
        ring = export["rank_areas"]["0"]["ring"][0]
        pad = km.pad_areas(export)[0]
        before = {
            name: grain(arena, [r[0], r[1], r[2], 1]) for name, r in (("ring", ring), ("pad", pad))
        }
        op, fields, _ = mover.run(
            writeback([1]), sigs, timeout=10
        )  # an engine's ring: not the directory
        assert (
            op == "landed"
            and not fields["ok"]
            and fields["pull"] == "refused"
            and "directory" in fields["error"]
        )
        for name, r in (("ring", ring), ("pad", pad)):
            op, fields, _ = run_trusted(mover, writeback([1], runs=[[[r[0], r[1], r[2], 1]]]), sigs)
            assert (
                not fields["ok"] and fields["pull"] == "refused" and "rank area" in fields["error"]
            ), name
        _, fields, _ = run_trusted(bare, writeback([1]), sigs)
        assert fields["pull"] == "refused" and "no gen_source" in fields["error"]
        assert source.reads == [] and before == {
            name: grain(arena, [r[0], r[1], r[2], 1]) for name, r in (("ring", ring), ("pad", pad))
        }
        assert mover.stats()["pulls"]["land"]["refused"] == 3
    finally:
        bare.close()
        mover.close()
        arena.close()


def landings(told):
    """What the server told the directory, a batch of ok landings (mover._OkLandings) row by row."""
    return [(op, r) for op, f in told for r in (f["batch"] if "batch" in f else [f])]


def test_the_server_takes_land_pulls_from_the_directory_and_tells_it_every_outcome(tmp_path):
    source = FakeGenSource()
    arena, _export, mover = rig(source)
    told, done = [], threading.Semaphore(0)
    server = km.MoverServer(
        mover,
        str(tmp_path / "mover.sock"),
        directory=lambda op, f, p: (told.append((op, f)), done.release()),
    )
    try:
        _data, sigs = held(source, (1, 2))
        for fail in (
            False,
            True,
        ):  # a pad pull that fails is the rank's alone; a land pull's is the directory's
            source.fail = int(fail)
            msg = {k: v for k, v in writeback([1, 2], task=20 + fail).items() if k != "kind"}
            server.on_directory(dict(msg, op="pull"), sigs)
            assert done.acquire(timeout=10)
        assert [(op, f["task"], f["pull"], f["ok"]) for op, f in landings(told)] == [
            ("landed", 20, "read", True),
            ("landed", 21, "failed", False),
        ]
        assert server.counts["pulls"] == 2
    finally:
        server.close()
        mover.close()
        arena.close()


def test_with_write_back_the_nixl_source_registers_every_arena_segment(monkeypatch):
    registered = []

    class Agent:
        def __init__(self, name, config):
            pass

        def register_memory(self, descs, mem):
            registered.append((mem, [(a, n) for a, n, _dev, _ in descs]))

    nixl = type("nixl", (), {"nixl_agent": Agent, "nixl_agent_config": lambda **kw: kw})
    for env in ("UCX_TLS", "UCX_NET_DEVICES", "UCX_IB_GID_INDEX"):
        monkeypatch.delenv(env, raising=False)
    arena, export, mover = rig()
    try:
        pads = km.pad_areas(export)
        km.make_gen_source({"kind": "nixl"}, arena, pads, fa_group=FA, name="m-pad", nixl=nixl)
        km.make_gen_source(
            {"kind": "nixl"}, arena, pads, fa_group=FA, name="m-wb", nixl=nixl, writeback=True
        )
        pad_only, segments = registered
        assert pad_only[0] == "DRAM" and pad_only[1] == arena.spans(
            [Grains("m0", *r) for r in pads]
        )
        assert segments == (
            "DRAM",
            [(arena.base(0, s), SEG) for s in range(arena.segments(0))],
        )  # pads inside
    finally:
        mover.close()
        arena.close()


@pytest.mark.parametrize("mode", ["pull", "pull_lazy"])
def test_a_pull_lazy_mover_starts_and_serves_land_pulls_as_pull(monkeypatch, tmp_path, mode):
    """pull_lazy is pull's data path -- only the directory plans its pulls at other times: the switch reads as
    write-back, the hello export says writeback, the mover's source is made to register every arena segment, and
    its server takes the directory's land pulls and answers every outcome, alike in both modes."""
    monkeypatch.setenv(km.GEN_WRITEBACK_ENV, mode)
    assert km.gen_writeback() is True
    source, made = FakeGenSource(), []
    monkeypatch.setattr(
        km, "make_gen_source", lambda cfg, arena, pads, **kw: made.append(kw["writeback"]) or source
    )
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    cfg = dict(mover_config(2, 2, pad_grains=4), gen_source={"kind": "nixl"}, threads=1)
    export = km.hello_export(arena, cfg)
    assert export["writeback"] is True and export["pulls"] == "nixl"
    mover = km._mover_of(arena, small_layout(), cfg, km.pad_areas(export), export["reserved"])
    told, done = [], threading.Semaphore(0)
    server = km.MoverServer(
        mover,
        str(tmp_path / "mover.sock"),
        directory=lambda op, f, p: (told.append((op, f)), done.release()),
    )
    try:
        assert made == [True]  # every arena segment registered with its NIXL agent
        data, sigs = held(source, (1, 2))
        msg = {k: v for k, v in writeback([1, 2], task=30).items() if k != "kind"}
        server.on_directory(dict(msg, op="pull"), sigs)
        assert done.acquire(timeout=10)
        assert [(op, f["task"], f["pull"], f["ok"]) for op, f in landings(told)] == [
            ("landed", 30, "read", True)
        ]
        assert [grain(arena, [0, 0, 2 * j, 1]) for j in (0, 1)] == [data[1], data[2]]
    finally:
        server.close()
        mover.close()
        arena.close()


def test_the_mover_reads_the_write_back_switch_from_its_environment(monkeypatch):
    for value, want in (
        ("", False),
        ("d2h", False),
        ("pull", True),
        (" PULL ", True),
        ("pull_lazy", True),
    ):
        monkeypatch.setenv(km.GEN_WRITEBACK_ENV, value)
        assert km.gen_writeback() is want
    monkeypatch.setenv(km.GEN_WRITEBACK_ENV, "push")
    with pytest.raises(km.MoverError, match="d2h"):
        km.gen_writeback()
    monkeypatch.delenv(km.GEN_WRITEBACK_ENV)
    assert km.gen_writeback() is False


def test_a_land_pull_through_a_real_nixl_agent_reads_into_a_registered_segment_and_lands(
    monkeypatch,
):
    """With NIXL Python (KVPOOL_TEST_NIXL_PATH): the source made for the write-back registers the arena's every
    segment (no pad twice); a land pull reads a "generation rank"'s pages 1 and 3 over a DRAM loopback into free grains
    of segment 0 -- outside every pad -- and the mover answers landed, ok."""
    mod = _real_nixl()
    ucx_unset(monkeypatch)
    pool0 = np.random.default_rng(5).integers(0, 0x7F, 8 * (24 << 10), dtype=np.uint8)
    pool1 = np.random.default_rng(6).integers(0, 0x7F, 8 * (40 << 10), dtype=np.uint8)
    b0, b1 = int(pool0.ctypes.data), int(pool1.ctypes.data)
    holder = mod.nixl_agent(f"kvpool-gen-wb-{os.getpid()}", mod.nixl_agent_config(backends=["UCX"]))
    holder.register_memory([(b0, pool0.nbytes, 0, ""), (b1, pool1.nbytes, 0, "")], "DRAM")
    published = {
        "kind": "nixl",
        "name": holder.name,
        "desc": agent_desc(holder.get_agent_metadata()).hex(),
        "spans": [[b0, pool0.nbytes, 0], [b1, pool1.nbytes, 0]],
        "regions": {str(FA): [[b0, 24 << 10, 24 << 10], [b1, 40 << 10, 40 << 10]]},
        "page_bytes": PAGE,
    }
    pages = {
        p: pool0[p * (24 << 10) : (p + 1) * (24 << 10)].tobytes()
        + pool1[p * (40 << 10) : (p + 1) * (40 << 10)].tobytes()
        for p in (1, 3)
    }
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=4))
    src = km.make_gen_source(
        {
            "kind": "nixl",
            "ucx_tls": os.environ.get("KVPOOL_TEST_UCX_TLS", "tcp,sm,self"),
            "remote_mem": "DRAM",
        },
        arena,
        km.pad_areas(export),
        fa_group=FA,
        name=f"kvpool-mover-wb-{os.getpid()}",
        nixl=mod,
        writeback=True,
    )
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=src,
        pull_areas=km.pad_areas(export),
        reserved=export["reserved"],
    )
    try:
        src.connect({"g/0": published})
        assert list(src.peers) == ["g/0"], src.counts
        op, fields, _ = run_trusted(
            mover, writeback([1, 3]), km.pack_sigs([xxh3(pages[p]) for p in (1, 3)])
        )
        assert op == "landed" and fields["ok"] and fields["pull"] == "read", fields
        assert [grain(arena, [0, 0, 2 * j, 1]) for j in (0, 1)] == [pages[1], pages[3]]
        assert src.counts["reads"] == 1 and src.counts["read_errors"] == 0
    finally:
        mover.close()
        src.close()
        del src, holder
        gc.collect()  # the agents (and their registrations) go before the memory they registered
        arena.close()


class EndingGenSource(FakeGenSource):
    """FakeGenSource whose unsafe read really ends `after_s` later (its PadUnsafe carries the Event a source sets)."""

    def __init__(self, after_s=0.2):
        super().__init__()
        self.after_s = after_s

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        if self.unsafe:
            self.unsafe -= 1
            self.reads.append((instance, int(rank), int(generation), list(pages)))
            ended = threading.Event()
            threading.Timer(self.after_s, ended.set).start()
            raise km.PadUnsafe("an injected read that could not be stopped", ended=ended)
        return super().read(instance, rank, generation, pages, dsts, timeout_s)


def test_once_an_unsafe_land_pull_really_ended_the_directory_hears_it_failed(tmp_path):
    """The directory quarantines the grains of an unsafe pull until the mover's next landed on that task."""
    source = EndingGenSource()
    arena, export, mover = rig(source)
    told, done = [], threading.Semaphore(0)
    server = km.MoverServer(
        mover,
        str(tmp_path / "mover.sock"),
        directory=lambda op, f, p: (told.append((op, dict(f))), done.release()),
    )
    try:
        _data, sigs = held(source, (1, 2))
        source.unsafe = 1
        msg = {k: v for k, v in writeback([1, 2], task=30).items() if k != "kind"}
        server.on_directory(dict(msg, op="pull"), sigs)
        assert done.acquire(timeout=10) and done.acquire(
            timeout=10
        )  # the unsafe answer, then the follow-up
        (op1, first), (op2, then) = told
        assert (op1, first["pull"], first["ok"]) == ("landed", "unsafe", False)
        assert (op2, then["task"], then["pull"], then["ok"], then["land"]) == (
            "landed",
            30,
            "failed",
            False,
            True,
        )
        assert "has ended" in then["error"] and mover.stats()["pulls"]["land"]["ended"] == 1
        # a pad pull that was unsafe: its follow-up is the rank's alone (`pull_ended`), nothing to the directory
        source.unsafe = 1
        pad = km.pad_areas(export)[0]
        _, fields, _ = mover.run(
            dict(writeback([1], runs=[[[pad[0], pad[1], pad[2], 1]]], task=31), land=False),
            sigs[:8],
            timeout=10,
        )
        assert fields["pull"] == "unsafe" and not fields.get("land") and fields["ends"]
        time.sleep(0.5)
        assert (
            len(told) == 2
            and mover.stats()["pulls"]["land"]["ended"] == 1
            and mover.stats()["pulls"]["ended"] == 1
        )
    finally:
        server.close()
        mover.close()
        arena.close()


def test_a_nixl_read_given_up_as_unsafe_is_watched_until_it_really_ended():
    """An unsafe read ends once the endpoints to its peer were closed after it, NIXL no longer says it runs and it
    let go of its transfer; never while NIXL says it runs or keeps the handle."""
    for states, release_fails, ends in (
        (("PROC",) * 60 + ("DONE",), False, True),
        (("PROC",), False, False),
        (("ERR",), True, False),
    ):
        mod, box = fake_nixl(states=states, release_fails=release_fails)
        src = km.NixlPullSource(
            "kvpool-mover-m0", [(0x1000, 1 << 20)], fa_group=FA, nixl=mod, hard_s=0.05, flush_s=0.01
        )
        src.connect({"g/0": gen_published([[1 << 40, PAGE, PAGE]], [[1 << 40, 1 << 20, 0]])})
        with pytest.raises(km.PadUnsafe) as caught:
            src.read("g", 0, 1, [0], [[(0x1000, PAGE)]], 0.01)
        ended = caught.value.ended
        assert ended is not None
        assert ended.wait(10 if ends else 0.5) is ends, (states, release_fails)
        assert src.counts.get("unsafe_ended", 0) == int(ends) and src.counts["endpoint_resets"] == 1
        assert ("removed", "kvpool-gen-g-0") in box[0].remotes
        src.close()  # stops a watcher still waiting: its destination stays given up


class PartSource(FakeGenSource):
    """FakeGenSource whose reads are counted: the k-th read raises if k is in `fail_at`, may still write (PadUnsafe,
    its end the shared `read_end`) if in `unsafe_at`, and finds one bit off in its first page if in `flip_at`."""

    def __init__(self, fail_at=(), unsafe_at=(), flip_at=()):
        super().__init__()
        self.n, self.fail_at, self.unsafe_at, self.flip_at = (
            0,
            set(fail_at),
            set(unsafe_at),
            set(flip_at),
        )
        self.read_end = threading.Event()

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        k, self.n = self.n, self.n + 1
        if k in self.unsafe_at:
            self.reads.append((instance, int(rank), int(generation), list(pages)))
            raise km.PadUnsafe("an injected read that could not be stopped", ended=self.read_end)
        self.fail += int(k in self.fail_at)
        self.flip += int(k in self.flip_at)
        return super().read(instance, rank, generation, pages, dsts, timeout_s)


def chain_pull(gen_pages, parts, task=21, timeout_s=5.0):
    """The directory's order of one chain in parts: blocks `gen_pages`, a grain each in
    segment 0, `parts` [[first_block, count], ...] in order."""
    return dict(
        writeback(gen_pages, task=task), parts=[list(p) for p in parts], timeout_s=timeout_s
    )


def test_a_chains_land_pull_reads_part_by_part_and_answers_one_verdict_a_part(monkeypatch):
    """Three parts (blocks 40-42, 43-44, 45), reads of at most two pages (PULL_READ_BYTES): part 0 in two reads,
    none spanning two parts; one `landed` with every part's verdict, the top-level fields an old directory reads."""
    monkeypatch.setattr(km, "PULL_READ_BYTES", 2 * PAGE)
    source = PartSource()
    arena, _export, mover = rig(source)
    try:
        data, sigs = held(source, range(6))
        op, fields, _ = run_trusted(
            mover, chain_pull(list(range(6)), [[40, 3], [43, 2], [45, 1]]), sigs
        )
        assert (
            op == "landed"
            and fields["ok"]
            and fields["pull"] == "read"
            and fields["mismatch_pages"] == 0
        )
        assert fields["parts"] == [
            [40, 3, "read", True, 0],
            [43, 2, "read", True, 0],
            [45, 1, "read", True, 0],
        ]
        assert [r[3] for r in source.reads] == [[0, 1], [2], [3, 4], [5]]  # never across a part
        assert [grain(arena, [0, 0, 2 * j, 1]) for j in range(6)] == [data[p] for p in range(6)]
        land = mover.stats()["pulls"]["land"]
        assert (land["read"], land["part_tasks"], land["part_reads"], land["parts"]["read"]) == (
            1,
            1,
            4,
            3,
        )
        assert land["bytes"] == 6 * PAGE
    finally:
        mover.close()
        arena.close()


def test_one_bad_part_voids_only_itself():
    """Part 1's read fails, part 2's first page breaks a bit on its way: part 0 lands ok, part 1 failed (never
    checked), part 2 read but a mismatch -- each its own verdict; the task's top level: the worst (failed), not ok."""
    source = PartSource(fail_at={1}, flip_at={2})
    arena, _export, mover = rig(source)
    try:
        data, sigs = held(source, range(5))
        _, fields, _ = run_trusted(
            mover, chain_pull(list(range(5)), [[0, 2], [2, 2], [4, 1]]), sigs
        )
        assert fields["parts"] == [
            [0, 2, "read", True, 0],
            [2, 2, "failed", False, 0],
            [4, 1, "read", False, 1],
        ]
        assert (
            fields["pull"] == "failed"
            and not fields["ok"]
            and fields["mismatch"] == [4]
            and fields["error"]
        )
        assert [grain(arena, [0, 0, 2 * j, 1]) for j in (0, 1)] == [
            data[0],
            data[1],
        ]  # part 0 landed as read
        assert fields["bytes"] == 3 * PAGE  # what was read and checked: parts 0 and 2
    finally:
        mover.close()
        arena.close()


def test_an_unsafe_part_is_answered_unsafe_and_its_end_followed_up_for_that_part_alone():
    source = PartSource(unsafe_at={1})
    arena, _export, mover = rig(source)
    heard = []
    try:
        _data, sigs = held(source, range(4))
        task = mover.submit(
            chain_pull(list(range(4)), [[0, 2], [2, 2]]),
            sigs,
            trusted=True,
            replies=[lambda op, f, p: heard.append(dict(f))],
        )
        assert task.done.wait(10)
        first = heard[0]
        assert first["pull"] == "unsafe" and first["parts"] == [
            [0, 2, "read", True, 0],
            [2, 2, "unsafe", False, 0],
        ]
        assert len(heard) == 1
        source.read_end.set()  # the unstoppable read really ended
        for _ in range(200):
            if len(heard) == 2:
                break
            time.sleep(0.01)
        assert heard[1]["pull"] == "failed" and heard[1]["parts"] == [[2, 2, "failed", False, 0]]
        assert mover.stats()["unsafe"]["land"] == 1  # the unsafe part, counted on its path
    finally:
        mover.close()
        arena.close()


def test_a_closing_mover_lets_an_unsafe_parts_wait_go_and_gives_its_follow_up_up():
    """A part's read that never says it ended keeps no thread past the mover's close: the parts' waiter and the
    follow-up's both go, the follow-up given up (pulls.land abandoned), nothing more said."""
    source = PartSource(unsafe_at={1})
    arena, _export, mover = rig(source)
    heard = []
    try:
        _data, sigs = held(source, range(4))
        task = mover.submit(
            chain_pull(list(range(4)), [[0, 2], [2, 2]]),
            sigs,
            trusted=True,
            replies=[lambda op, f, p: heard.append(dict(f))],
        )
        assert task.done.wait(10) and heard[0]["pull"] == "unsafe"
    finally:
        mover.close()  # its read never ended
        arena.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and (
        any(t.name == "kvpool-mover-parts-ended" for t in threading.enumerate())
        or not mover.stats()["pulls"]["land"]["abandoned"]
    ):
        time.sleep(0.01)
    assert not any(t.name == "kvpool-mover-parts-ended" for t in threading.enumerate())
    assert mover.stats()["pulls"]["land"]["abandoned"] == 1 and len(heard) == 1


def test_a_chain_pull_out_of_time_fails_its_parts_unread_and_parts_are_checked_as_given():
    source = PartSource()
    arena, _export, mover = rig(source)
    try:
        _data, sigs = held(source, range(3))
        _, fields, _ = run_trusted(
            mover, chain_pull(list(range(3)), [[0, 2], [2, 1]], timeout_s=1e-9), sigs
        )
        assert fields["pull"] == "failed" and [p[2] for p in fields["parts"]] == [
            "failed",
            "failed",
        ]
        assert source.reads == [] and not fields["ok"]
        _, bad, _ = run_trusted(
            mover, chain_pull(list(range(3)), [[0, 2]], task=22), sigs
        )  # 2 blocks of 3
        assert bad["error"].startswith("refused") and bad["pull"] == "refused"
        pad = dict(
            chain_pull(list(range(3)), [[0, 3]], task=23), land=False
        )  # parts are a land pull's
        assert mover.run(pad, sigs, timeout=10)[1]["error"].startswith("refused")
    finally:
        mover.close()
        arena.close()


def test_a_mover_that_pulls_says_it_takes_chains_in_parts_at_hello():
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    try:
        export = km.hello_export(
            arena, dict(mover_config(2, 2, pad_grains=4), gen_source={"kind": "nixl"})
        )
        assert export["pull_parts"] is True
        assert "pull_parts" not in km.hello_export(arena, mover_config(2, 2, pad_grains=4))
    finally:
        arena.close()
