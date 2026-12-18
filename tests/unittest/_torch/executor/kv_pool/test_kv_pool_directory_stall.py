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
"""The directory's stalls (one `copied` took 527 ms in Directory.handle): the cyclic collector's full passes
over tables that held every retired task's hosts and rows for 15 minutes. What keeps a message short: clean retired
tasks go after retired_clean_s, a dead unit and its window form no cycle (reference counts free them), the server
freezes what survived out of the collector's passes (gc_probe, DirectoryServer's freeze_s), the LRU keeps each arena's
heap top instead of rescanning; the stats line shows per message type p99 / max and the collector's pauses."""

__extra_import_path__ = ["."]

import gc
import socket
import threading
import time

import pytest
from directory_fakes import FA, FP, Pool, chain, export, kd, kp

pytestmark = pytest.mark.cpu_only


def test_a_clean_retired_task_goes_after_retired_clean_s_a_quarantined_one_stays():
    p = Pool(retired_clean_s=5.0)
    p.turn("r1", chain("a", 8))  # its pre-copies landed: retired, nothing pending
    clean = set(p.d.retired)
    assert clean and p.d.stats()["retired"] == len(clean)
    c2 = chain("b", 8)
    p.prefill("r2", c2)
    p.handoff("r2", c2, 0)
    t = p.plan("r2")["tasks"][0]
    p.copied(
        "r2", [], failed=[t[0]]
    )  # failed, not drained: its grains quarantined until the rank drains it
    assert t[0] in p.d.retired and p.d.quarantine
    p.tick(6.0)
    assert (
        not clean & set(p.d.retired) and t[0] in p.d.retired
    )  # (its late `drained` still finds it)
    p.copied("r2", [], drained=[t[0]])
    assert not p.d.quarantine
    p.tick(6.0)
    assert t[0] not in p.d.retired  # nothing of it pending any more


def test_a_dead_unit_and_its_window_form_no_cycle():
    p = Pool()
    c = chain("a", 8)
    p.turn("r1", c)
    u = p.unit(c, 8)
    p.d._void(u, "evicted")
    assert (
        u.win.unit is None
    )  # (u -> its window, one way: freed by reference counts once nothing holds u)


def test_a_unit_that_becomes_a_leaf_again_is_evictable_again():
    """The heap drops a unit with an end below it (never evictable while so); when that end goes, the unit is pushed
    back and the next eviction finds it."""
    p = Pool()
    c1 = chain("a", 8)
    p.turn("r1", c1)
    kids = [
        chain("b", 12, c1),
        chain("c", 12, c1),
    ]  # two ends below r1's: a branch point, never superseded
    for i, c in enumerate(kids):
        p.prefill(f"k{i}", c, hit=8)
        p.handoff(f"k{i}", c, 8)
    for i in range(2):
        p.land_all(f"k{i}")
        p.gen_end(f"k{i}")
    parent = p.unit(c1, 8)
    assert parent is not None and len(parent.kids) == 2
    a = p.d.arenas[("m0", 0)]
    assert p.d._heap_top(a) is not parent
    for c in kids:
        p.d._void(p.unit(c, 12), "evicted")
    assert p.d._heap_top(a) is parent


def test_the_stats_line_shows_per_message_p99_and_max_and_the_collectors_pauses():
    p = Pool()
    p.turn("r1", chain("a", 8))
    p.tick(0.1)
    st = p.d.stats()
    assert set(st["msg_us"]) >= {
        "lookup",
        "bind",
        "handoff",
        "gen_end",
        "precopy_plan",
        "copied",
        "landed",
        "tick",
    }
    assert all(v["p99"] is not None and v["max"] >= v["p99"] > 0 for v in st["msg_us"].values()), (
        st["msg_us"]
    )
    assert set(st["gc"]) == {"count", "total_ms", "max_ms", "by_generation"}
    assert st["gc_frozen"] == gc.get_freeze_count() and st["retired"] == len(p.d.retired)
    assert st["cpu_s"] == pytest.approx(sum(c[1] for c in p.d.cpu.values()), abs=1e-3)
    cpu_ms = sum(c[1] for c in p.d.cpu.values()) * 1e3  # (unrounded: cpu_s is rounded to the ms)
    assert st["cpu_ms_per_handoff"] == pytest.approx(cpu_ms, abs=2e-3)  # (one hand-off)


def test_the_stats_lines_full_table_audit_runs_every_tenth_line_and_the_last_and_the_server_times_each_line(
    tmp_path,
):
    """orphan_bytes and reachability walk every row on the one thread; they run on the first line and
    every stats_audit_every-th after it (the lines between repeat their values, audit_age_s old), on every line with
    debug, and on the last one (full); the server times each line it makes and writes (msg_us stats)."""
    p = Pool(debug=False, stats_audit_every=10)
    p.turn("r1", chain("a", 8))
    calls = []
    real = p.d.orphan_bytes
    p.d.orphan_bytes = lambda: calls.append(p.t) or real()
    lines = []
    for _ in range(21):
        lines.append(p.d.stats())
        p.t += 30.0
    assert len(calls) == 3 and [x["audit_age_s"] for x in lines[:2]] == [
        0.0,
        30.0,
    ]  # lines 0, 10 and 20
    assert (
        lines[10]["audit_age_s"] == lines[20]["audit_age_s"] == 0.0
        and lines[19]["audit_age_s"] == 270.0
    )
    assert all(
        {"orphan_bytes", "unreachable_bytes", "stranded_windows", "stranded_fa_heads"} <= set(x)
        for x in lines
    )
    p.d.stats(full=True)
    assert len(calls) == 4
    q = Pool(debug=True)
    q.d.stats()
    assert q.d.stats()["audit_age_s"] == 0.0  # debug: every line
    seen = []
    srv = kd.DirectoryServer(
        p.d,
        "127.0.0.1",
        0,
        str(tmp_path / "address"),
        tick_s=0.01,
        stats_s=0.0,
        log=lambda line: seen.append(line) or (len(seen) >= 3 and srv.stop()),
    )
    srv.serve_forever()
    assert len(seen) >= 3 and p.d.msg_stats()["stats"]["max"] > 0 and p.d.cpu["stats"][0] >= 2


def test_the_stats_lines_table_walks_run_a_slice_a_tick_and_the_audit_only_on_the_last_line():
    """A stats line took 66 ms on average and 334 ms at most on the directory's one thread. Its
    table walks (unique_bytes, dup_*_bytes, the ranks' oldest segment not landed) run stats_slice_ms a tick, a pass
    over several ticks; a line shows the last whole pass (walks_age_s) -- the same values as walked all at once while
    nothing changes. The full-table audit (orphan_bytes, reachability) is the last line's only by default."""
    p = Pool(debug=False)
    for i in range(6):
        p.turn(f"r{i}", chain(f"c{i}", 12))
    want = p.d.stats(full=True)
    assert "orphan_bytes" in want and want["walks_age_s"] == 0.0
    p.d.stats_slice_ms, p.d._slice_rows, p.d._slice_reqs = (
        1e-6,
        1,
        1,
    )  # (a row a tick: the pass spans ticks)
    ticks = 0
    while p.d._sliced is None and ticks < 1000:
        p.tick(0.1)
        ticks += 1
    assert 1 < ticks < 1000 and p.d._pass is None
    got = p.d.stats()
    assert got["unique_bytes"] == want["unique_bytes"]
    assert got["dup_ctx_inflight_bytes"] == want["dup_ctx_inflight_bytes"]
    assert (
        got["walks_age_s"] > 0 and got["audit_age_s"] > 0
    )  # (the last line's audit repeated: none ran)
    assert "orphan_bytes" not in Pool(debug=False).d.stats()  # (no audit before the last line)
    assert got["precopy"].keys() == want["precopy"].keys()


def test_a_recording_replays_through_a_fresh_directory(tmp_path):
    """The recorder (--record, TRTLLM_KV_POOL_DIR_RECORD; off by default) queues every input -- frames, ticks,
    departures -- for its writer thread; `replay` drives the file through a fresh directory, its clocks the recorded
    ones, and reports the time per input kind: here the turn's messages and the tick, the same tables as live."""
    p = Pool(debug=False)
    path = str(tmp_path / "dir.rec.gz")
    rec = kd._Recorder(
        path,
        {
            "fingerprint": p.d.fingerprint,
            "arenas": None,
            "options": {"segment_blocks": 4, "pull_plan_gap_s": 0.0},
        },
    )
    handle, tick = p.d.handle, p.d.tick

    def recorded(msg, payload=b""):
        rec.put({"k": "msg", "t": p.t, "w": p.t, "msg": dict(msg)}, bytes(payload))
        return handle(msg, payload)

    p.d.handle = recorded
    p.d.tick = lambda now=None: rec.put({"k": "tick", "t": p.t, "w": p.t}) or tick(now)
    # (the Pool's hellos went out before the recorder: say them again, as the live movers and ranks did)
    for m in ("m0", "m1"):
        p.ask(
            {
                "op": "hello",
                "peer": f"mv:{m}",
                "role": "mover",
                "machine": m,
                "fingerprint": p.d.fingerprint,
                "export": export(m, 2, 64),
            }
        )
    p.ask(
        {
            "op": "hello",
            "peer": "ctx0",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": p.d.fingerprint,
        }
    )
    for r in (0, 1):
        p.ask(
            {
                "op": "hello",
                "peer": f"gen{r}",
                "role": "gen",
                "machine": "m1",
                "instance": "g",
                "rank": r,
                "numa": 0,
                "fingerprint": p.d.fingerprint,
            }
        )
    p.turn("r1", chain("a", 8))
    p.tick(0.1)
    rec.close()
    assert rec.counts["records"] > 10 and not rec.counts["dropped_full"]
    got = kd.replay(path)
    assert got["handoff"]["n"] == 1 and got["tick"]["n"] == 1 and got["_handoffs"] == 1
    assert set(got) >= {
        "hello",
        "lookup",
        "bind",
        "sig",
        "win_landed",
        "handoff",
        "precopy_plan",
        "copied",
        "landed",
        "gen_end",
    }


def _busy_turns(p):
    """Turns that share prefixes, ticks between them: lookups that hit, binds that load, pre-copies and checks."""
    base = chain("s", 12)
    for i in range(6):
        p.turn(f"r{i}", base[: (8 + i % 3) * kp.HASH_BYTES] + chain(f"t{i}", 4))
        p.tick(0.1)
    p.tick(0.1)


def test_a_recording_of_the_held_clock_replays_the_live_decisions(tmp_path):
    """clock_per_input (on by default): one clock reading per input, held while it runs -- the one the server
    records with it. The replay then makes the live run's decisions: every tick's recorded digest (the tables'
    version, tasks, segments, units) is the replay's then; no input raises; the code is this file's. With a profile:
    one per input kind besides the whole."""
    path = str(tmp_path / "held.rec.gz")
    p = Pool(debug=False, record=path)
    _busy_turns(p)
    live = p.d.digest()
    p.rec.close()
    prof = tmp_path / "held.prof"
    got = kd.replay(path, profile=str(prof), top=5, stats_s=0.15)
    assert all(
        (tmp_path / f"held.prof.{k}").exists()
        for k in ("gen_end", "handoff", "tick", "landed", "stats")
    )
    assert got["_checked_ticks"] == 7 and got["_diverged"] is None and got["_mismatched_ticks"] == 0
    assert got["_errors"] == {} and got["_code_match"] is True and got["_truncated"] is False
    assert (
        got["_recorder"]["dropped_full"] == 0 and got["_handoffs"] == 6 and got["stats"]["n"] >= 2
    )
    assert live[1:] == [len(p.d.tasks), len(p.d.segs), len(p.d.units)]


def test_a_replay_that_lacks_an_input_says_where_it_diverged_and_goes_on(tmp_path):
    """A recording without one of its inputs (a recorder's drop, a cut file): the replay names the first tick
    whose digest differs, counts what raised, and still times every input."""
    path, cut = str(tmp_path / "all.rec.gz"), str(tmp_path / "cut.rec.gz")
    p = Pool(debug=False, record=path)
    _busy_turns(p)
    p.rec.close()
    records = list(kd.read_recording(path))
    header = {k: v for k, v in records[0][0].items() if k != "k"}
    drop = next(
        i
        for i, (r, _) in enumerate(records)
        if r.get("msg", {}).get("op") == "handoff" and r["msg"].get("rid") == "r2"
    )
    rec = kd._Recorder(cut, header)
    for i, (r, payload) in enumerate(records[1:], 1):
        if i != drop and r["k"] != "end":
            rec.put(r, payload)
    rec.close()
    got = kd.replay(cut)
    assert got["_diverged"] is not None and got["_diverged"]["live"] != got["_diverged"]["replay"]
    assert got["_mismatched_ticks"] >= 1 and got["handoff"]["n"] == 5 and got["tick"]["n"] == 7


def test_a_copied_naming_a_window_write_is_ignored_not_checked():
    """`copied` reports a context rank's FA write (fa_write) or a generation rank's pre-copy; a window's write is
    signed (`win_landed`). In a replay, a `copied` naming a window's task had it checked, the mover's
    `landed` applied it, and `_apply` raised AttributeError on the directory's one thread. Now such a `copied` is
    ignored and counted, copied_wrong_task; the window and the pre-copies land as ever."""
    p = Pool(debug=True)
    c = chain("w", 8)
    p.lookup("r1", c)
    answer, _ = p.bind("r1", 0, 2)
    tid = answer["write"]["task"]
    p.box.clear()
    p.send({"op": "copied", "peer": "ctx0", "rid": "r1", "tasks": [tid]})
    assert p.d.counts["copied_wrong_task"] == 1 and p.d.tasks[tid].state == "planned"
    assert not [
        m for _, m, _ in p.box if m.get("op") == "copied"
    ]  # nothing went to a mover to check
    p.send(
        {"op": "landed", "peer": "mv:m0", "task": tid, "rid": "r1", "group": FA}
    )  # a stray answer: not applied
    assert p.d.counts["landed_unexpected"] == 1 and p.d.tasks[tid].state == "planned"
    p.sign("r1", c, 0, 8)
    p.win("r1", answer["write"])
    assert tid not in p.d.tasks and p.d.counts.get("landed_tasks", 0) == 0
    p.handoff("r1", c, 0)
    plan = p.plan("r1", 0)
    t0 = plan["tasks"][0][0]
    p.copied("r1", [t0], 0)
    assert p.d.tasks[t0].state == "checking"
    p.land(t0)
    assert t0 not in p.d.tasks and p.d.counts["landed_tasks"] == 1


def test_the_stats_walks_start_a_pass_at_most_every_stats_pass_s():
    """At the M1x3 shape the walks restarted a pass as soon as one ended -- 2 ms of every tick, 70 % of the
    tick's time, for a line every 60 s. A pass starts at most every stats_pass_s (0: back to back, as before)."""
    p = Pool(debug=False, stats_pass_s=5.0)
    for i in range(3):
        p.turn(f"r{i}", chain(f"c{i}", 12))
    p.tick(0.1)
    first = p.d._sliced
    assert first is not None and p.d._pass is None
    for _ in range(40):  # 4 s: no pass
        p.tick(0.1)
        assert p.d._sliced is first and p.d._pass is None
    for _ in range(15):
        p.tick(0.1)
    assert p.d._sliced is not first and p.d._sliced["t0"] - first["t1"] >= 5.0
    q = Pool(debug=False, stats_pass_s=0.0)
    q.tick(0.1)
    one = q.d._sliced
    q.tick(0.1)
    assert q.d._sliced is not one  # (back to back)


def test_a_landing_keeps_its_chains_cached_rest_a_new_pull_task_forgets_it():
    """The rest a chain may still pull (`_chain_rest`, the planner's cache) counts its gen-owned segments without a
    task: a change of a segment that counts neither before nor after -- a landing's owner, task, gen, attempt --
    leaves it as it was, and the cache keeps it (I31's _resv_trim at every plan recomputed every landed chain);
    one that counts before or after forgets it."""
    p = Pool(debug=False)
    p.turn("r1", chain("a", 8))
    s = next(iter(p.d.segs.values()))
    book = p.d._rest
    book["r1"] = (5, 0)
    s.rid = "r1"
    assert "r1" not in book  # (a rid: both chains forget)
    book["r1"] = (5, 0)
    s.owner, s.task = kd.HOST, None
    s.gen, s.attempt = None, 0
    assert book["r1"] == (5, 0)  # counts neither before nor after
    s.task = object()
    s.owner = kd.GEN
    assert book["r1"] == (5, 0)  # gen-owned with a task: does not count either
    s.task = None
    assert "r1" not in book  # counts now
    book["r1"] = (5, 0)
    s.attempt = 1
    assert "r1" not in book  # counts before (and after)
    book["r1"] = (5, 0)
    s.owner = kd.HOST
    assert "r1" not in book


def _split_pages_one_grain_at_a_time(runs, pages, gpp):
    """split_pages as it was (each page cut grain run by grain run): its fast path's reference."""
    out, page, need = [], [], gpp
    for numa, seg, off, count in runs:
        while count > 0:
            take = min(count, need)
            page.append([int(numa), int(seg), int(off), int(take)])
            off, count, need = off + take, count - take, need - take
            if need == 0:
                out.append(page)
                page, need = [], gpp
    assert not page and len(out) == pages
    return out


def test_split_pages_whole_pages_at_once_are_the_pages_cut_grain_by_grain():
    """split_pages' fast path (a pull task's pages: 17 us of its 27 at the M1x3 shape) cuts the same pages."""
    import random

    rng = random.Random(7)
    for _ in range(2000):
        gpp = rng.choice((1, 2, 3, 4, 7))
        pages = rng.randint(1, 70)
        left, runs = pages * gpp, []
        while left:
            n = min(left, rng.choice((1, gpp, 2 * gpp + 1, rng.randint(1, 3 * gpp + 2), 64 * gpp)))
            runs.append([rng.randint(0, 1), rng.randint(0, 31), rng.randint(0, 4096), n])
            left -= n
        assert kp.split_pages(runs, pages, gpp) == _split_pages_one_grain_at_a_time(
            runs, pages, gpp
        )
    with pytest.raises(ValueError):
        kp.split_pages([[0, 0, 0, 5]], 2, 2)


def test_the_servers_log_lines_are_written_off_its_thread_in_order():
    """Each stats line held the serving thread 127-143 ms live (print and flush to directory.log on a
    network filesystem), 4.3 ms in a replay that writes nothing. The server's lines go to a writer thread:
    queueing one waits for no write; flush_log waits for them all, in order; a full queue waits for room."""
    import time

    class Slow:
        def __init__(self):
            self.lines = []

        def write(self, text):
            time.sleep(0.05)
            self.lines.append(text)

        def flush(self):
            pass

    f = Slow()
    w = kd._LineWriter(f, queue_len=2)
    t0 = time.perf_counter()
    w.put("a")
    w.put("b")
    assert time.perf_counter() - t0 < 0.04  # (queued: nothing written on this thread)
    for line in "cdef":
        w.put(line)  # (the queue full at times: a wait for room)
    w.flush()
    assert "".join(x for x in f.lines if x != "\n") == "abcdef" and w.written == 6 and w.waited >= 1


def test_the_stats_line_counts_evictions_by_age_since_the_start():
    """evict_age_hist_s: every LRU eviction since the start by its age, 0-30 / 30-120 / 120-240 / 240-300 /
    300-600 / 600+ s (a readout only)."""
    p = Pool(debug=False)
    for age in (0.0, 29.9, 30.0, 299.0, 300.0, 1e4):
        p.d._evict_hist[kd.bisect.bisect_right(kd.EVICT_AGE_EDGES, age)] += 1
    assert p.d.stats()["evict_age_hist_s"] == {
        "0-30": 2,
        "30-120": 1,
        "120-240": 0,
        "240-300": 1,
        "300-600": 1,
        "600+": 1,
    }


def test_gen_ends_pages_are_checked_at_c_speed_and_judged_as_one_page_at_a_time():
    """gen_end's full-attention page list (~1000 pages): each page's type checked at C speed, then its least page;
    the same verdict as a check of each page in turn (an int or a bool, at least -1), on JSON's every kind of value."""
    import random

    def one_at_a_time(row):
        return (
            row
            if isinstance(row, list) and all(isinstance(x, int) and x >= -1 for x in row)
            else None
        )

    d = Pool(debug=False).d
    rng = random.Random(3)
    kinds = (
        lambda: rng.randint(-1, 5000),
        lambda: -1,
        lambda: -2,
        lambda: True,
        lambda: False,
        lambda: 1.0,
        lambda: "7",
        lambda: None,
        lambda: [1],
        lambda: {"a": 1},
    )
    for _ in range(3000):
        n = rng.choice((0, 1, 3, 50, 1000))
        odd = rng.random() < 0.5
        row = [kinds[0]() for _ in range(n)]
        if odd and row:
            row[rng.randrange(n)] = rng.choice(kinds)()
        for pages in ({str(FA): row}, {FA: row}, {str(FA): tuple(row)}, {}):
            want = one_at_a_time(pages.get(str(FA), pages.get(FA, [])))
            assert d._fa_pages(pages) == want
    assert d._fa_pages([1, 2]) is None and d._fa_pages({str(FA): "x"}) is None


def _sliced_pool(**options):
    p = Pool(debug=False, stats_audit_every=0, **options)
    p.d.wall = lambda: p.t  # (the quiet schedule on the world's clock: two pools alike)
    _busy_turns(p)
    for i in range(3):  # (and some still on their way: rows held, pulls and checks planned)
        p.lookup(f"x{i}", chain(f"x{i}", 6))
    return p


def test_a_stats_line_in_parts_is_the_line_at_once_word_for_word():
    """stats_sliced (off by default; env TRTLLM_KV_POOL_STATS_SLICED=1): the server's stats line in parts between
    inputs -- the arenas, the walks' slices, the message types, its JSON a top-level key at a time. On the same state
    it is the line computed at once word for word (but its wall time, stats_age_s -- its parts' time -- and the
    handlers' measured times)."""
    import json

    once, parts = _sliced_pool(), _sliced_pool(stats_sliced=True)
    whole = json.loads(once.d.stats_line()[len("[kv-pool directory] ") :])
    assert (
        parts.d.stats_begin() and not parts.d.stats_begin()
    )  # (one at a time: the second counted)
    n, line = 0, None
    while line is None:
        line = parts.d.stats_step(0.0)  # a part a call
        n += 1
    assert line.startswith("[kv-pool directory] {") and parts.d._line is None
    got = json.loads(line[len("[kv-pool directory] ") :])
    assert got.pop("stats_age_s") == 0.0 and got.pop("t") and whole.pop("t")
    got["counts"].pop("stats_line_overlap")
    for timed in ("us_per_msg", "cpu_s", "cpu_ms_per_handoff", "msg_us", "gc"):
        assert timed in got and got.pop(timed) is not None and whole.pop(timed) is not None
    assert got == whole and n > 20


def test_a_stats_line_on_its_way_never_holds_an_input_back():
    """The server's part of a sliced line: none while inputs keep coming (until the line is a quarter of stats_s
    late: a part a loop even so), and a part stops as soon as an input waits; each call timed as the stats line."""
    d = kd.Directory(FP, stats_sliced=True)
    logged = []
    server = kd.DirectoryServer(d, "127.0.0.1", 0, log=logged.append, stats_s=60.0)
    try:
        ran = []

        def line():
            for i in range(6):
                ran.append(i)
                yield
            return "LINE"

        d._line, server._line_at = line(), 100.0
        server._waiting = lambda: True
        server._stats_parts(idle=True, now=100.0)
        assert ran == [0]  # (an input waits: one part, then it goes first)
        server._stats_parts(idle=False, now=110.0)
        assert ran == [0]  # (inputs keep coming, the line not late: no part)
        server._stats_parts(idle=False, now=115.0)
        assert ran == [0, 1]  # (a quarter of stats_s late: a part even so)
        server._waiting = lambda: False
        server._stats_parts(idle=True, now=116.0)
        assert ran == list(range(6)) and logged == ["LINE"] and d._line is None
        assert d._lat["stats"][0] and len(d._lat["stats"][0]) == 3
    finally:
        server.close()


class _OrderDirectory:
    """A directory that notes the order it handles frames in (the server's priority_inputs scheduling)."""

    def __init__(self):
        self.seen, self.stats_sliced, self.stats_every_s, self._line = [], False, 60.0, None

    def handle(self, msg, payload=b""):
        self.seen.append((msg["peer"], msg["op"], msg.get("n")))
        return []

    def peer_gone(self, peer):
        self.seen.append((peer, "gone", None))
        return []


def test_priority_inputs_handle_lookups_and_binds_first_and_each_links_frames_in_order():
    """priority_inputs (env TRTLLM_KV_POOL_DIR_PRIORITY=1; off by default): the frames read are queued per link; a
    link whose next frame is not bulk (the movers' and ranks' results, precopy_plan) goes first, the bulk after in
    arrival order, each link's own frames in their order -- a mover's 200 landings never hold a context rank's lookup
    or bind back (lookup p99 8.4 ms round trip, 0.48 ms of it in the directory). A link that closes goes once
    its frames are handled."""
    d = _OrderDirectory()
    server = kd.DirectoryServer(
        d,
        "127.0.0.1",
        0,
        log=lambda line: None,
        stats_s=60.0,
        priority_inputs=True,
        bulk_slice_s=10.0,
        dispatch_slice_s=10.0,
    )
    try:
        mover, ctx, gen = (kd._Conn(socket.socketpair()[0], p) for p in ("mv", "ctx", "gen"))
        for c in (mover, ctx, gen):
            server._conns[c.peer] = c
        for i in range(200):
            server._enqueue(mover, {"op": "landed", "peer": "mv", "n": i}, b"")
        server._enqueue(gen, {"op": "precopy_plan", "peer": "gen", "n": 0}, b"")
        server._enqueue(gen, {"op": "gen_end", "peer": "gen", "n": 1}, b"")
        server._enqueue(ctx, {"op": "lookup", "peer": "ctx", "n": 0}, b"")
        server._enqueue(ctx, {"op": "copied", "peer": "ctx", "n": 1}, b"")
        server._enqueue(ctx, {"op": "bind", "peer": "ctx", "n": 2}, b"")
        ctx.eof = True  # (its link closed after these: it goes once they are handled)
        server._dispatch()
        assert d.seen[0] == ("ctx", "lookup", 0)  # (ahead of 200 landings that came first)
        assert [x for x in d.seen if x[0] == "ctx"] == [
            ("ctx", "lookup", 0),
            ("ctx", "copied", 1),
            ("ctx", "bind", 2),
            ("ctx", "gone", None),
        ]
        assert [x[2] for x in d.seen if x[0] == "mv"] == list(range(200))
        assert [x[1] for x in d.seen if x[0] == "gen"] == ["precopy_plan", "gen_end"]
        assert d.seen.index(("ctx", "bind", 2)) < d.seen.index(("mv", "landed", 199))
        assert "ctx" not in server._conns and not server._urgent and not server._bulk
    finally:
        server.close()


def test_priority_inputs_give_the_links_a_read_after_bulk_slice_s():
    """The rest goes at most bulk_slice_s at a time: then the server reads its links again (a lookup that came
    meanwhile goes next), the frames left stay queued in order."""
    d = _OrderDirectory()
    server = kd.DirectoryServer(
        d,
        "127.0.0.1",
        0,
        log=lambda line: None,
        stats_s=60.0,
        priority_inputs=True,
        bulk_slice_s=0.0,
    )
    try:
        mover = kd._Conn(socket.socketpair()[0], "mv")
        server._conns["mv"] = mover
        for i in range(5):
            server._enqueue(mover, {"op": "landed", "peer": "mv", "n": i}, b"")
        server._dispatch()
        assert [x[2] for x in d.seen] == [0] and server._waiting()  # (one, then back to the links)
        server._dispatch()
        assert [x[2] for x in d.seen] == [0, 1]
    finally:
        server.close()


def test_alloc_extents_takes_the_same_grains_count_in_whole_pages_from_free_extents():
    """A near-full, fragmented arena (objects of 1-64 two-grain pages, a random share freed): a whole chain's 1,300
    pages carved from whole extents take as many grains as page by page, only free ones, each page's grains in one
    run, every run inside a segment -- and in fewer runs."""
    import copy
    import random

    for seed in range(4):
        rng = random.Random(seed)
        a = kd.GrainArena("m0", 0, 16, 4096)
        held = []
        while a.free > 64:
            r = a.alloc(min(rng.randint(1, 64), a.free // 2), 2)
            if r is None:
                break
            held.append(r)
        rng.shuffle(held)
        while a.free < (0.02 + 0.03 * seed) * a.total and held:
            a.release(held.pop())
        free_before = {(st // a.gps, st % a.gps, n) for st, n in a.extents()}
        page, carved = copy.deepcopy(a), copy.deepcopy(a)
        carved.extents_first = True
        pages = min(1300, a.free // 2 - 1)
        r0, r1 = page.alloc(pages, 2), carved.alloc(pages, 2)
        assert page.free == carved.free and sum(n for _, _, n in r1) == pages * 2
        assert all(n % 2 == 0 and 0 <= off and off + n <= a.gps for _, off, n in r1)
        assert all(
            any(s == seg and o <= off and off + n <= o + m for s, o, m in free_before)
            for seg, off, n in r1
        )
        assert len(r1) <= len(r0)


def test_gc_probe_freezes_what_exists_and_times_every_pause():
    thresholds = gc.get_threshold()
    try:
        kd.gc_probe()
        assert gc.get_freeze_count() > 0 and kd._gc_callback in gc.callbacks
        before = kd.GC_PAUSES["count"]
        gc.collect()
        assert kd.GC_PAUSES["count"] > before and kd.GC_PAUSES["max_ms"] >= 0
        n = kd.GC_PAUSES["count"]
        kd.gc_unprobe()
        gc.collect()
        assert (
            kd._gc_callback not in gc.callbacks and kd.GC_PAUSES["count"] == n
        )  # (out: no pause timed now)
    finally:
        kd.gc_unprobe()
        gc.unfreeze()
        gc.set_threshold(*thresholds)


def test_stop_wakes_the_loop_at_once_and_only_a_server_given_freeze_s_freezes():
    """A test's server (tick_s 3600) heard its stop() only at its select's timeout an hour later, and froze
    whatever test ran by then (gc.freeze is process-wide). stop() wakes the loop whatever tick_s, a stopping server
    never freezes, and freeze_s is off unless given (main() gives the production period)."""

    def serving(tick_s: float, freeze_s):
        srv = kd.DirectoryServer(
            kd.Directory(FP, segment_blocks=4),
            "127.0.0.1",
            0,
            tick_s=tick_s,
            stats_s=3600.0,
            log=lambda line: None,
            freeze_s=freeze_s,
        )
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, th

    def stopped(srv, th) -> float:
        t0 = time.monotonic()
        srv.stop()
        th.join(5)
        assert not th.is_alive()
        return time.monotonic() - t0

    frozen = gc.get_freeze_count()
    srv, th = serving(
        3600.0, 0.0
    )  # a freeze due on every round: its only round is the one stop() wakes
    time.sleep(0.05)
    assert stopped(srv, th) < 2.0 and gc.get_freeze_count() == frozen
    srv, th = serving(0.01, None)  # ~10 rounds, none of them freezing
    time.sleep(0.1)
    stopped(srv, th)
    assert gc.get_freeze_count() == frozen
    fresh = [[] for _ in range(8)]  # noqa: F841 - tracked, young: what a freeze moves
    srv, th = serving(0.01, 0.0)
    try:
        deadline = time.monotonic() + 5.0
        while gc.get_freeze_count() == frozen and time.monotonic() < deadline:
            time.sleep(0.01)
        assert gc.get_freeze_count() > frozen
    finally:
        stopped(srv, th)
        gc.unfreeze()
