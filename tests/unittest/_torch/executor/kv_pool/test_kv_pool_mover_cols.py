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
"""cols v1 on the mover's side (protocol.py's module doc): a task whose pages come as columns (sig, page_run_lo,
run_seg / run_off / run_cnt in the header's numa, src_page for a pull, src_slot / src_gen for a victim pull) is
answered as the same task with JSON pages -- on the Python path and on the native core, refusals in the same words
--; the mover says cols at its hello and in its attach answer; with a directory that said cols, its ok landings go
as columns of one layer group a batch (a row the columns do not hold as it is, as JSON) and expand_cols gives the
rows back; a directory or an engine of before cols keeps everything JSON; a message to the directory is encoded
once."""

__extra_import_path__ = ["."]

import ctypes
import json
import os
import threading

import numpy as np
import pytest
from child_reaper import no_child_outlives_its_test  # noqa: F401, E402
from ctx_fakes import FA, SEG, Device, FakeGenSource, mover_config, page_data, small_layout, xxh3
from dataplane_fakes import FakeCuMemDriver, load_kv_pool
from directory_fakes import FP, export

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import client as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import Grains  # noqa: E402

NAT, NAT_INFO = km.native_module()
PATHS = [False] + ([True] if NAT is not None else [])
TIMING = ("busy_s", "elapsed_s", "read_s")


def strip(answer):
    op, fields, payload = answer
    return op, {k: v for k, v in fields.items() if k not in TIMING}, payload


def as_cols(header, sigs, numa=None, src_pages=None):
    """The JSON task `header` (pages [[[numa, seg, off, cnt], ...] ...], signatures `sigs`) as cols v1."""
    pages = header["pages"]
    numa = pages[0][0][0] if numa is None else numa
    lo = np.cumsum([0] + [len(p) for p in pages])
    runs = [r for p in pages for r in p]
    arrays = [("sig", "u64", km.unpack_sigs(sigs))] if sigs else []
    arrays += [
        ("page_run_lo", "u32", lo),
        ("run_seg", "u32", [r[1] for r in runs]),
        ("run_off", "u32", [r[2] for r in runs]),
        ("run_cnt", "u32", [r[3] for r in runs]),
    ]
    h = {k: v for k, v in header.items() if k != "pages"}
    h["numa"] = numa
    if src_pages is not None:
        h["source"] = {k: v for k, v in h["source"].items() if k != "pages"}
        arrays.append(("src_page", "i32", src_pages))
    return kp.pack_cols(h, arrays)


def rig(native_on, source=None):
    arena = ka.AnonArena.create("m0", {0: 4 * SEG}, segment_bytes=SEG, lock=False)
    export = km.hello_export(arena, mover_config(2, 2, pad_grains=8))
    mover = km.Mover(
        arena,
        small_layout(),
        threads=1,
        gen_source=source,
        pull_areas=km.pad_areas(export),
        native=native_on,
    )
    return arena, export, mover


def write(arena, runs, data):
    for (numa, seg, off, count), d in zip(runs, data):
        ctypes.memmove(arena.address(Grains("m0", numa, seg, off, count)), d, len(d))


@pytest.mark.parametrize("native_on", PATHS)
def test_a_cols_task_is_answered_as_the_same_task_with_json_pages(native_on):
    arena, _export, mover = rig(native_on)
    try:
        pages = [[[0, 1, j, 1]] for j in range(6)]
        data = [page_data(FA, 90 + j) for j in range(6)]
        write(arena, [p[0] for p in pages], data)
        sign = {
            "kind": "sign",
            "group": FA,
            "pages": pages,
            "rid": "r",
            "version": 1,
            "machine": "m0",
            "task": 3,
        }
        want = strip(mover.run(sign, b"", timeout=30))
        assert km.unpack_sigs(want[2]) == [xxh3(d) for d in data]
        assert strip(mover.run(*as_cols(sign, b""), timeout=30)) == want
        sigs = bytearray(want[2])
        sigs[8 * 4] ^= 1
        check = dict(sign, kind="readback", meta={"grants": [2]})
        json_answer = strip(mover.run(check, bytes(sigs), timeout=30))
        assert json_answer[1]["mismatch"] == [4]
        assert strip(mover.run(*as_cols(check, bytes(sigs)), timeout=30)) == json_answer
    finally:
        mover.close()
        arena.close()


@pytest.mark.parametrize("native_on", PATHS)
def test_a_cols_pull_is_answered_as_the_json_one(native_on):
    answers = []
    for form in ("json", "cols"):
        source = FakeGenSource()
        device = source.hbm.setdefault(("g", 0), Device(16))
        data = {p: page_data(FA, 50 + p) for p in (1, 4)}
        for p, b in data.items():
            device.write(FA, p, b)
        sigs = km.pack_sigs([xxh3(data[p]) for p in (1, 4)])
        arena, export, mover = rig(native_on, source)
        try:
            numa, seg, off, _count = km.pad_areas(export)[0]
            header = {
                "kind": "pull",
                "group": FA,
                "rid": "r1",
                "version": 0,
                "machine": "m0",
                "timeout_s": 5.0,
                "pages": [[[numa, seg, off + j, 1]] for j in range(2)],
                "meta": {"grants": [5], "stage": "pad"},
                "source": {"instance": "g", "rank": 0, "generation": 3, "pages": [1, 4]},
            }
            msg = (header, sigs) if form == "json" else as_cols(header, sigs, src_pages=[1, 4])
            answers.append(strip(mover.run(*msg, timeout=30)))
            assert [list(map(int, r[3])) for r in source.reads] == [[1, 4]]
        finally:
            mover.close()
            arena.close()
    assert answers[0] == answers[1] and answers[0][1]["ok"]


@pytest.mark.parametrize("native_on", PATHS)
@pytest.mark.parametrize("bad", ["segment", "tiling", "dtype"])
def test_a_cols_task_is_refused_in_the_words_of_its_json_twin(native_on, bad):
    arena, _export, mover = rig(native_on)
    try:
        pages = [[[0, 1, 0, 1]], [[0, 9, 0, 1]] if bad == "segment" else [[0, 1, 1, 1]]]
        check = {
            "kind": "readback",
            "group": FA,
            "pages": pages,
            "rid": "r",
            "version": 1,
            "machine": "m0",
            "task": 4,
        }
        sigs = km.pack_sigs([1, 2])
        header, payload = as_cols(check, sigs)
        if (
            bad == "tiling"
        ):  # page_run_lo [0, 1, 1]: its last page has no runs, and a run belongs to no page
            payload = payload[:24] + np.array([1], dtype="<u4").tobytes() + payload[28:]
        if bad == "dtype":
            header["cols"] = [
                c if c[0] != "run_cnt" else [c[0], "f32", c[2]] for c in header["cols"]
            ]
        op, fields, _ = mover.run(header, payload, timeout=30)
        assert fields["ok"] is False and fields["pages"] == 2
        if bad == "segment":
            assert fields["error"] == mover.run(check, sigs, timeout=30)[1]["error"]
            assert "has 4 segments, not 10" in fields["error"]
        else:
            assert fields["error"].startswith("refused: cols: ")
            assert ("do not tile" in fields["error"]) == (bad == "tiling")
    finally:
        mover.close()
        arena.close()


class Lender(FakeGenSource):
    """FakeGenSource with one lender's lent slots (victim.py): slot s of a group holds `data[s]`, its generation
    word `generation`."""

    def __init__(self, data, generation):
        super().__init__()
        self.data, self.generation, self.victim_reads = data, generation, []

    def read_victim(self, instance, rank, group, slots, dsts, timeout_s):
        self.victim_reads.append((instance, int(rank), int(group), list(map(int, slots))))
        for slot, spans in zip(slots, dsts):
            data, done = self.data[int(slot)], 0
            for address, n in spans:
                n = min(int(n), len(data) - done)
                if n <= 0:
                    break
                ctypes.memmove(address, data[done : done + n], n)
                done += n
        words = [self.generation] * len(slots)
        return words, list(words)


@pytest.mark.parametrize("native_on", PATHS)
def test_a_cols_victim_pull_is_answered_as_the_json_one(native_on):
    data = {s: page_data(FA, 70 + s) for s in (2, 5)}
    answers = []
    for form in ("json", "cols"):
        source = Lender(data, 4)
        arena, export_, mover = rig(native_on, source)
        try:
            numa, seg, off, _count = km.pad_areas(export_)[0]
            header = {
                "kind": "pull",
                "group": FA,
                "rid": "r1",
                "version": 0,
                "machine": "m0",
                "timeout_s": 5.0,
                "pages": [[[numa, seg, off + j, 1]] for j in range(2)],
                "meta": {"grants": [7], "stage": "pad"},
                "source": {
                    "kind": "victim",
                    "instance": "ctx:m1:0",
                    "rank": 0,
                    "group": FA,
                    "slots": [[2, 4], [5, 4]],
                },
            }
            sigs = km.pack_sigs([xxh3(data[s]) for s in (2, 5)])
            if form == "json":
                msg = (header, sigs)
            else:
                h, payload = as_cols(header, sigs)
                h["source"] = {k: v for k, v in h["source"].items() if k != "slots"}
                cols = kp.unpack_cols(h, payload)
                arrays = [(c[0], c[1], cols[c[0]]) for c in h["cols"]] + [
                    ("src_slot", "u32", [2, 5]),
                    ("src_gen", "u64", [4, 4]),
                ]
                msg = kp.pack_cols({k: v for k, v in h.items() if k != "cols"}, arrays)
            answers.append(strip(mover.run(*msg, timeout=30)))
            assert source.victim_reads == [("ctx:m1:0", 0, FA, [2, 5])]
        finally:
            mover.close()
            arena.close()
    assert answers[0] == answers[1] and answers[0][1]["ok"] and answers[0][1]["pull"] == "read"


@pytest.mark.parametrize("native_on", PATHS)
@pytest.mark.parametrize("missing", ["numa", "run_off", "src_page", "src_slot"])
def test_a_cols_task_without_one_of_its_arrays_is_refused_naming_it(native_on, missing):
    source = Lender({}, 1) if missing == "src_slot" else FakeGenSource()
    arena, export_, mover = rig(native_on, source)
    try:
        numa, seg, off, _count = km.pad_areas(export_)[0]
        header = {
            "kind": "pull",
            "group": FA,
            "rid": "r1",
            "version": 0,
            "machine": "m0",
            "timeout_s": 5.0,
            "pages": [[[numa, seg, off, 1]]],
            "meta": {"grants": [7], "stage": "pad"},
            "source": {"instance": "g", "rank": 0, "generation": 3},
        }
        if missing == "src_slot":
            header["source"] = {"kind": "victim", "instance": "ctx:m1:0", "rank": 0, "group": FA}
        h, payload = as_cols(header, km.pack_sigs([1]))
        if missing == "numa":
            del h["numa"]
        if missing == "run_off":  # (the arrays packed again without it)
            cols = kp.unpack_cols(h, payload)
            h, payload = kp.pack_cols(
                {k: v for k, v in h.items() if k != "cols"},
                [(c[0], c[1], cols[c[0]]) for c in h["cols"] if c[0] != "run_off"],
            )
        fields = mover.run(h, payload, timeout=30)[1]
        assert fields["ok"] is False and fields["pull"] == "refused" and source.reads == []
        assert fields["error"] == f"refused: cols: a task without its {missing}"
    finally:
        mover.close()
        arena.close()


def landed_row(task, group=FA, regions=(("e4m3", 0), ("e4m3", 0)), **kw):
    row = {
        "task": task,
        "rid": "r",
        "version": 2,
        "group": group,
        "pages": 3,
        "mover": "m0",
        "bytes": 3 * 65536,
        "ok": True,
        "nonfinite": 0,
        "bad": [],
        "bad_pages": 0,
        "regions": [list(r) for r in regions],
        "mismatch": [],
        "mismatch_pages": 0,
        "first": [],
        "busy_s": 0.001234,
        "elapsed_s": 0.0567891,
    }
    row.update(kw)
    return row


def test_ok_landings_go_as_columns_of_one_group_a_batch_to_a_directory_that_said_cols():
    sent = []
    ok = km._OkLandings(lambda op, f, p: sent.append((op, f, p)), cols=True)
    ok.add(landed_row(11, pull="read", read_s=0.004, land=True))
    ok.add(landed_row(12))
    ok.add(landed_row(13, group=0, regions=(("e4m3", 0), ("bf16", 0))))
    ok.add(landed_row(14, parts=[[0, 2, "read", True, 0]], pull="read", land=True))
    ok.flush()
    ops = [op for op, _f, _p in sent]
    assert ops == ["landed"] * 3 and ok.counts == {
        "merged_landings": 4,
        "merged_landing_messages": 3,
    }
    json_batch = sent[0][1]
    assert [r["task"] for r in json_batch["batch"]] == [14] and sent[0][2] == b""  # (parts: JSON)
    by_group = {f["group"]: (f, kp.unpack_cols(f, p)) for _op, f, p in sent[1:]}
    fa, cols = by_group[FA]
    assert fa["regions"] == [["e4m3", 0], ["e4m3", 0]] and fa["ok"] is True and fa["mover"] == "m0"
    assert [c[0] for c in fa["cols"]] == [n for n, _d in kp.LANDED_COLS]
    assert (
        cols["task"].tolist() == [11, 12]
        and cols["ok"].tolist() == [1, 1]
        and cols["pages"].tolist() == [3, 3]
    )
    assert cols["elapsed_us"].tolist() == [56789, 56789] and cols["read_us"].tolist() == [4000, 0]
    assert cols["busy_us"].tolist() == [1234, 1234] and cols["mismatch_pages"].tolist() == [0, 0]
    assert by_group[0][0]["regions"] == [["e4m3", 0], ["bf16", 0]] and by_group[0][1][
        "task"
    ].tolist() == [13]
    json.dumps([f for _op, f, _p in sent])  # (every header is JSON)


def test_expand_cols_gives_back_every_field_the_directory_reads_of_each_row():
    rows = [
        landed_row(11, pull="read", read_s=0.004, land=True),
        landed_row(12, pages=7, busy_s=0.0),
        landed_row(2**40 + 3, elapsed_s=0.25),
    ]
    sent = []
    ok = km._OkLandings(lambda op, f, p: sent.append((op, f, p)), cols=True)
    for row in rows:
        ok.add(dict(row))
    ok.flush()
    ((op, fields, payload),) = sent
    got = kp.expand_cols(fields, payload)
    assert op == "landed" and len(got) == len(rows)
    for want, row in zip(rows, got):
        for k in ("task", "nonfinite", "bad_pages", "mismatch_pages", "pages", "group", "ok"):
            assert row[k] == want[k], k
        assert [r[0] for r in row["regions"]] == [r[0] for r in want["regions"]]
        for k in ("elapsed_s", "read_s", "busy_s"):
            assert abs(row[k] - float(want.get(k) or 0.0)) <= 0.5e-6, k
    # the verdict a directory gives each row is its JSON twin's
    d = kd.Directory(FP, clock=lambda: 100.0)
    d.regions[FA] = ["e4m3", "e4m3"]
    assert [d._verdict(r, FA) for r in got] == [d._verdict(r, FA) for r in rows] == ["accept"] * 3
    with pytest.raises(ValueError, match="landed batch's columns"):
        kp.expand_cols(*kp.pack_cols({"ok": True}, [("task", "u64", [1])]))


def test_rows_the_columns_do_not_hold_as_they_are_stay_json():
    sent = []
    ok = km._OkLandings(lambda op, f, p: sent.append((op, f, p)), cols=True)
    ok.add(
        landed_row(1, nonfinite=300, regions=(("e4m3", 300), ("e4m3", 0)))
    )  # (u8, and a region count)
    ok.add(landed_row(2, regions=(("e4m3", 0), ("bf16", 1))))
    ok.add(landed_row(3, pages=1 << 32))
    ok.add(landed_row(4))
    ok.flush()
    assert [r["task"] for r in sent[0][1]["batch"]] == [1, 2, 3]
    assert kp.unpack_cols(sent[1][1], sent[1][2])["task"].tolist() == [4]


def test_a_directory_of_before_cols_answers_a_cols_hello_without_it_and_hears_json_landings():
    d = kd.Directory(FP, clock=lambda: 100.0)
    out = d.handle(
        {
            "op": "hello",
            "peer": "mv:m0",
            "role": "mover",
            "machine": "m0",
            "fingerprint": FP,
            "export": export("m0", 2, 64),
            "cols": kp.COLS,
            "seq": 1,
        },
        b"",
    )
    answer = next(m for _dest, m, _p in out if m.get("re") == 1)
    assert answer["status"] == "ok" and "cols" not in answer

    def directory(op, f, p):
        pass

    directory.hello = answer
    assert km.MoverServer._directory_cols(directory) is False


def test_without_cols_ok_landings_go_as_before():
    sent = []
    ok = km._OkLandings(lambda op, f, p: sent.append((op, f, p)))
    ok.add(landed_row(11))
    ok.flush()
    assert (
        len(sent) == 1
        and [r["task"] for r in sent[0][1]["batch"]] == [11]
        and "cols" not in sent[0][1]
    )


def test_the_server_batches_as_columns_only_for_a_directory_whose_hello_said_cols(monkeypatch):
    monkeypatch.setenv(
        km.LANDED_BATCH_ENV, "1"
    )  # (the landings in batches at all: TRTLLM_KV_POOL_MOVER_LANDED_BATCH)
    arena = ka.AnonArena.create("m0", {0: SEG}, segment_bytes=SEG, lock=False)
    mover = km.Mover(arena, small_layout(), threads=1, native=False)

    def directory(op, f, p):
        pass

    try:
        for said, want in ((None, False), ({"cols": 1}, True), ({}, False)):
            if said is not None:
                directory.hello = said
            server = km.MoverServer(
                None, f"/tmp/kvpc-{os.getpid()}.sock", fingerprint=mover.fingerprint
            )
            try:
                server.start(mover, directory=directory)
                assert server._landed_ok.cols is want
            finally:
                server.close()
    finally:
        mover.close()
        arena.close()


def test_the_mover_says_cols_at_its_hello_and_sends_each_message_encoded_once(monkeypatch):
    hello, sends = {}, []

    class Link:
        hello = {"status": "ok", "cols": 1}

        def send(self, op, payload=b"", **fields):
            sends.append((op, fields))

    def connect(address, role, machine, on_message=None, **kw):
        hello.update(kw, role=role, machine=machine)
        return Link()

    monkeypatch.setattr(kc, "connect", connect)
    send = km._directory_link("h:1", "m0", lambda m, p: None, export={"x": 1}, fingerprint="f")
    assert hello["cols"] == kp.COLS == 1 and hello["export"] == {"x": 1} and send.hello["cols"] == 1
    dumps, calls = json.dumps, []
    monkeypatch.setattr(json, "dumps", lambda *a, **k: calls.append(1) or dumps(*a, **k))
    send("landed", {"task": 1, "ok": True}, b"")
    assert (
        sends == [("landed", {"task": 1, "ok": True})] and calls == []
    )  # (the link encodes it, once)
    with pytest.raises(ValueError, match="unknown pool message"):
        send("no_such_op", {}, b"")


def test_an_engine_hears_the_cols_version_of_its_mover_at_attach_and_posts_columns():
    owner = ka.CuMemArena.create(
        "m0", {0: 2 * SEG}, devices_by_numa={0: [0]}, segment_bytes=SEG, driver=FakeCuMemDriver()
    )
    mover = km.Mover(owner, small_layout(), threads=1, native=False)
    path = f"/tmp/kvpc-{os.getpid()}-attach.sock"
    server = km.MoverServer(mover, path)
    link = None
    try:
        link = km.MoverLink(path, fingerprint=small_layout().fingerprint(), rank=0, role="ctx")
        assert link.cols == kp.COLS
        mine = link.import_arena(device=0, driver=FakeCuMemDriver())
        data = [page_data(FA, 30 + j) for j in range(3)]
        write(mine, [[0, 1, 2 * j, 1] for j in range(3)], data)
        got = []
        done = threading.Event()

        def on_result(op, fields, payload):
            got.append((op, fields, payload))
            done.set()

        link.post_cols(
            {"kind": "sign", "group": FA, "rid": "q"},
            numa=0,
            page_run_lo=[0, 1, 2, 3],
            run_seg=[1, 1, 1],
            run_off=[0, 2, 4],
            run_cnt=[1, 1, 1],
            on_result=on_result,
        )
        assert done.wait(30)
        op, fields, payload = got[0]
        assert op == "sig" and fields["ok"] and fields["pages"] == 3
        assert km.unpack_sigs(payload) == [xxh3(d) for d in data]
        mine.close()
        link.cols = 0
        with pytest.raises(km.MoverError, match="takes no cols"):
            link.post_cols(
                {"kind": "sign", "group": FA},
                numa=0,
                page_run_lo=[0, 1],
                run_seg=[1],
                run_off=[0],
                run_cnt=[1],
            )
    finally:
        if link is not None:
            link.close()
        server.close()
        mover.close()
        owner.close()
