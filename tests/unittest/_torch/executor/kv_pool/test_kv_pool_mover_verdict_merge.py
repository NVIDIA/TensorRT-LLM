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
"""kv_pool on CPU: the movers' ok verdicts to the directory merged per request, and their ok landings in batches.

A directory took 813,111 `verified` messages in six minutes, one per ~35-page check slice of a load, and did
nothing with an ok one but count it. A mover now merges a request's ok checks into one message -- `tasks`, `pages` --
at FLUSH_N of them or FLUSH_S after the first; a failed check still goes at once with its pages; the directory counts
the merged ones as before (verified_ok by task) and their pages. A directory took ~40,000 `landed` in 300 s, one
message each: with TRTLLM_KV_POOL_MOVER_LANDED_BATCH=1 (off by default) a mover's ok landings go as one `landed` with
a `batch` of rows -- each the landing it is, the directory takes them in order, to the same tables and the same
release rows -- and anything else alone, at once."""

__extra_import_path__ = ["."]


import pytest
from dataplane_fakes import load_kv_pool
from directory_fakes import Pool

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402


def test_a_requests_ok_checks_go_as_one_message_at_flush_n_or_flush_s(monkeypatch):
    sent = []
    ok = km._OkVerdicts(lambda op, f, p: sent.append((op, f)))
    for i in range(300):
        ok.add({"rid": "r1", "ok": True, "pages": 35})
    ok.add({"rid": "r2", "ok": True, "pages": 4})
    assert sent == [("verified", {"rid": "r1", "ok": True, "tasks": 256, "pages": 256 * 35})]
    ok.flush(due=True)  # (nothing past FLUSH_S yet)
    assert len(sent) == 1
    monkeypatch.setattr(km._OkVerdicts, "FLUSH_S", 0.0)
    ok.flush(due=True)
    assert sorted((f["rid"], f["tasks"], f["pages"]) for _, f in sent[1:]) == [
        ("r1", 44, 44 * 35),
        ("r2", 1, 4),
    ]
    assert ok.counts == {"merged_tasks": 301, "merged_messages": 3}


def test_the_server_merges_ok_verdicts_and_sends_a_failed_one_at_once():
    told = []
    server = km.MoverServer.__new__(
        km.MoverServer
    )  # (its directory reply alone: no socket, no rings)
    server._directory = lambda op, f, p: told.append((op, f))
    server._ok = km._OkVerdicts(lambda op, f, p: server._directory(op, f, p))
    server._landed_ok = None  # (landed batches off: the default)
    reply = server._to_directory()[0]
    for _ in range(3):
        reply("verified", {"rid": "r1", "ok": True, "pages": 64, "meta": {"grants": [7]}}, b"")
    reply(
        "verified",
        {"rid": "r1", "ok": False, "pages": 64, "mismatch": [3], "mismatch_pages": 1},
        b"",
    )
    reply("landed", {"rid": "r1", "ok": False, "task": 9, "land": True, "pull": "failed"}, b"")
    assert [(op, f.get("mismatch")) for op, f in told] == [
        ("verified", [3]),
        ("landed", None),
    ]  # at once
    server._ok.flush()
    assert told[-1] == ("verified", {"rid": "r1", "ok": True, "tasks": 3, "pages": 192})


def test_ok_landings_go_as_one_batch_at_flush_n_or_flush_s_and_the_rest_at_once(monkeypatch):
    told = []
    server = km.MoverServer.__new__(km.MoverServer)
    server._directory = lambda op, f, p: told.append((op, f, p))
    server._ok = km._OkVerdicts(lambda op, f, p: server._directory(op, f, p))
    server._landed_ok = km._OkLandings(lambda op, f, p: server._directory(op, f, p))
    reply = server._to_directory()[0]
    for i in range(130):
        reply(
            "landed",
            {
                "task": i,
                "rid": "r1",
                "version": 3,
                "group": 1,
                "pages": 4,
                "ok": True,
                "mover": "m0",
                "pull": "read",
                "land": True,
                "read_s": 0.01,
                "regions": [["e4m3", 0]],
            },
            b"",
        )
    assert (
        len(told) == 1
        and told[0][1]["mover"] == "m0"
        and [r["task"] for r in told[0][1]["batch"]] == list(range(128))
        and "mover" not in told[0][1]["batch"][0]
    )
    for bad in (
        {"ok": False, "error": "x"},
        {"ok": True, "mismatch_pages": 1},
        {"ok": True, "bad_pages": 2},
        {"ok": True, "pull": "unsafe", "land": True},
        {"ok": True, "ends": True},
    ):
        reply("landed", dict({"task": 999, "rid": "r2", "pages": 4}, **bad), b"")
    reply(
        "landed", {"task": 998, "rid": "r2", "pages": 4, "ok": True}, b"\x01" * 8
    )  # (a payload: alone)
    assert len(told) == 7 and all("batch" not in f for _, f, _ in told[1:])
    server._landed_ok.flush(due=True)  # (its first row is not FLUSH_S old yet)
    assert len(told) == 7
    monkeypatch.setattr(km._OkLandings, "FLUSH_S", 0.0)
    server._landed_ok.flush(due=True)
    assert [r["task"] for r in told[-1][1]["batch"]] == [128, 129]
    assert server._landed_ok.counts == {"merged_landings": 130, "merged_landing_messages": 2}


def _landing_checks(p: Pool, n: int = 3):
    """`n` requests prefilled and handed to gen0, their pre-copies copied: the check orders their mover was sent."""
    from directory_fakes import chain

    orders = []
    for i in range(n):
        c = chain(f"b{i}", 8)
        p.prefill(f"r{i}", c)
        p.handoff(f"r{i}", c, 0)
        for t in p.plan(f"r{i}")["tasks"]:
            p.copied(f"r{i}", [t[0]])
            orders.append(p.check_order(t[0]))
    return orders


def _landing(dest: str, order: dict) -> dict:
    return {
        "op": "landed",
        "peer": dest,
        "task": order["task"],
        "rid": order["rid"],
        "version": order["version"],
        "group": order["group"],
        "pages": len(order["pages"]),
        "ok": True,
        "nonfinite": 0,
        "bad_pages": 0,
        "mismatch_pages": 0,
        "mismatch": [],
        "mover": "m0",
    }


def test_the_directory_takes_a_batch_of_landings_as_each_landing_in_its_order():
    """The same checks answered one landed each (A) and as one batch (B): the same tables (digest), the same counts
    but the batch's own, the same release rows to the generation rank."""
    a, b = Pool(), Pool()
    oa, ob = _landing_checks(a), _landing_checks(b)
    assert [o[1]["task"] for o in oa] == [o[1]["task"] for o in ob] and len(oa) >= 3
    na, nb = len(a.box), len(b.box)
    for dest, order, _ in oa:
        a.send(_landing(dest, order))
    dest = ob[0][0]
    b.send(
        {
            "op": "landed",
            "peer": dest,
            "mover": "m0",
            "ok": True,
            "batch": [
                {k: v for k, v in _landing(dest, o).items() if k not in ("op", "peer", "mover")}
                for _, o, _ in ob
            ],
        }
    )
    assert a.d.digest() == b.d.digest()
    ca = {k: v for k, v in a.d.counts.items() if k != "in_landed"}
    cb = {
        k: v
        for k, v in b.d.counts.items()
        if k not in ("in_landed", "landed_batches", "landed_batched")
    }
    assert (
        ca == cb and b.d.counts["landed_batches"] == 1 and b.d.counts["landed_batched"] == len(ob)
    )

    def rows(p, n):
        return sorted(
            (d, m["rid"], tuple(map(tuple, m["tasks"])))
            for d, m, _ in p.box[n:]
            if m.get("op") == "landed"
        )

    assert rows(a, na) and [(d, r, sorted(t)) for d, r, t in rows(a, na)] == [
        (d, r, sorted(t)) for d, r, t in rows(b, nb)
    ]


def test_the_directory_counts_merged_ok_checks_by_task_and_page():
    p = Pool()
    p.send(
        {"op": "verified", "peer": "mv:m0", "rid": "r9", "ok": True, "tasks": 256, "pages": 8960}
    )
    p.send(
        {"op": "verified", "peer": "mv:m0", "rid": "r9", "ok": True, "pages": 35}
    )  # (one, as before)
    assert p.d.counts["verified_ok"] == 257 and p.d.counts["verified_ok_pages"] == 8995
    assert p.d.counts["in_verified"] == 2
