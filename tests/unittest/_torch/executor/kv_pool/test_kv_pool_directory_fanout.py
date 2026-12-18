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
"""kv_pool on CPU: the directory's start-up fan-out of the gen sources.

A generation rank's hello carries its NIXL agent description, 1.27 MB for a 188.9 GiB pool (two runs'
recordings). The directory pushed each to every mover, packed once per mover, and answered every hello -- context
and generation ranks' too -- with every gen source so far, which only the movers read: one run (11 nodes, 16 gen
ranks, 11 movers) sent 617 MB at its start, a generation rank's answer up to 20.8 MB, and each partial send copied
the rest of its frame. Now only a mover's answer carries the sources, a push is packed once for all its links, a frame
cut short stays a memoryview of its rest, and the packing and the writing are timed into the stats ("encode",
"send")."""

__extra_import_path__ = ["."]

import ast
import os
import time

import pytest
from directory_fakes import FP, GEN_SOURCE, Pool, export, kd

pytestmark = pytest.mark.cpu_only

#: The modules of the context and generation ranks' side (and what they share): none may read the sources.
RANK_SIDE = (
    "ctx_side.py",
    "gen_side.py",
    "victim_lender.py",
    "client.py",
    "remote.py",
    "fastpass.py",
    "keep_check.py",
    "layout.py",
    "arena.py",
    "__init__.py",
)


def test_only_a_movers_hello_answer_carries_the_gen_and_victim_sources():
    p = Pool(victim=True)
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": "ctx9",
            "role": "ctx",
            "machine": "m0",
            "numa": 0,
            "fingerprint": FP,
        }
    )
    assert (
        a["status"] == "ok"
        and "gen_sources" not in a
        and "victim_sources" not in a
        and a["exports"]
    )
    a, _ = p.ask(
        {
            "op": "hello",
            "peer": "gen7",
            "role": "gen",
            "machine": "m1",
            "instance": "g",
            "rank": 7,
            "numa": 0,
            "fingerprint": FP,
            "gen_source": dict(GEN_SOURCE, name="gen7"),
        }
    )
    assert (
        a["status"] == "ok"
        and "gen_sources" not in a
        and "victim_sources" not in a
        and "gen_writeback" in a
    )
    a, _ = p.ask(
        {"op": "hello", "peer": "mv:m9", "role": "mover", "machine": "m9", "fingerprint": FP}
    )
    assert set(a["gen_sources"]) == {"g/0", "g/1", "g/7"} and a["victim_sources"] == {}


def test_no_context_or_generation_rank_reads_the_sources():
    """The answers above dropped them; nothing on the ranks' side may want them: no module of it names the fields."""
    here = os.path.dirname(os.path.abspath(kd.__file__))
    named = {}
    for name in RANK_SIDE:
        path = os.path.join(here, name)
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path).read(), path)
        hits = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and n.value in ("gen_sources", "victim_sources")
        ]
        if hits:
            named[name] = hits
    assert named == {}, f"the ranks' side names the movers' sources: {named}"


class Link:
    """A connection's socket that takes `take` bytes a send (the kernel's buffer), counts them, and keeps the frames'
    first bytes (their headers) when asked."""

    def __init__(self, take: int = 256 << 10):
        self.take, self.bytes, self.sends, self.views = take, 0, 0, 0

    def send(self, buf) -> int:
        self.sends += 1
        self.views += isinstance(buf, memoryview)
        n = min(len(buf), self.take)
        self.bytes += n
        return n

    def shutdown(self, how) -> None:
        pass

    def close(self) -> None:
        pass


def drain(server, conns) -> None:
    for c in conns:
        while c.out:
            server._write(c)


def test_48_gen_ranks_and_33_movers_push_each_source_once_and_send_it_without_copies(monkeypatch):
    """One pool over 33 machines (a design case: 48 generation ranks, 33 movers; each 11-node arm today has 16 and
    11). Each 1.27 MB source is packed once for its 33 links (48 packings, not 1,584), sent 256 KiB a write without
    copying the rest, and no generation rank's answer carries any source (each a few KB, not up to 61 MB). The
    packing and writing seconds land in the stats (us_per_msg, msg_us, cpu_s) and are printed."""
    packs = {"n": 0, "bytes": 0}
    real = kd.pack_frame

    def counted(msg, payload=b""):
        frame = real(msg, payload)
        packs["n"] += 1
        packs["bytes"] += len(frame)
        return frame

    monkeypatch.setattr(kd, "pack_frame", counted)
    d = kd.Directory(FP, segment_blocks=4)
    server = kd.DirectoryServer(d, "127.0.0.1", 0, log=lambda line: None, stats_s=3600.0)
    try:
        movers, gens = [], []
        for i in range(33):
            c = kd._Conn(Link(), f"mv{i}")
            server._conns[c.peer] = c
            movers.append(c)
            server._handle_frame(
                c,
                {
                    "op": "hello",
                    "seq": 1,
                    "peer": c.peer,
                    "role": "mover",
                    "machine": f"m{i}",
                    "fingerprint": FP,
                    "export": export(f"m{i}", 2, 64),
                },
                b"",
            )
            drain(server, movers)
        desc = "ab" * 635654  # a 188.9 GiB pool: 1,271,308 hex characters
        packs.update(n=0, bytes=0)
        shared0 = server.counts["frames_shared"]
        t0 = time.perf_counter()
        for r in range(48):
            c = kd._Conn(Link(), f"gen{r}")
            server._conns[c.peer] = c
            gens.append(c)
            src = dict(GEN_SOURCE, name=f"kvpool-gen-g-{r}", desc=desc)
            server._handle_frame(
                c,
                {
                    "op": "hello",
                    "seq": 1,
                    "peer": c.peer,
                    "role": "gen",
                    "machine": f"m{r % 12}",
                    "instance": "g",
                    "rank": r,
                    "numa": 0,
                    "fingerprint": FP,
                    "gen_source": src,
                },
                b"",
            )
            drain(server, movers + gens)
        wall = time.perf_counter() - t0
        frame = len(
            real(
                {
                    "op": "hello",
                    "gen_sources": {"g/0": dict(GEN_SOURCE, name="kvpool-gen-g-0", desc=desc)},
                }
            )
        )
        assert packs["n"] == 48 + 48  # one push and one answer a rank
        assert server.counts["frames_shared"] - shared0 == 48 * 32
        assert all(m.sock.bytes >= 48 * frame for m in movers)
        assert all(g.sock.bytes < 64 << 10 for g in gens)  # its answer alone: no source in it
        assert sum(m.sock.views for m in movers) >= 48 * 33 * (
            frame // (256 << 10)
        )  # the rest a view, no copy
        st = d.stats()
        assert {"encode", "send"} <= set(st["us_per_msg"]) and {"encode", "send"} <= set(
            st["msg_us"]
        )
        enc, snd = d.cpu["encode"], d.cpu["send"]
        moved = sum(m.sock.bytes for m in movers)
        print(
            f"[fanout] 48 gen x 33 movers: {packs['n']} packings of {packs['bytes'] / 1e6:.1f} MB in "
            f"{enc[1]:.3f} s (all {enc[0]} frames), {moved / 1e9:.2f} GB written to the movers in {snd[1]:.3f} s "
            f"({snd[0]} writes; a stand-in link copies nothing: the loop's own cost), {wall:.2f} s in all; "
            "before: 1,584 packings of 2.0 GB, 1.5 GB of answers, the rest of a frame copied at every write"
        )
        assert (
            enc[1] < 10.0 and snd[1] < 10.0
        )  # (generous: a loaded CPU node; the line above says what it took)
        late = kd._Conn(
            Link(), "mv-late"
        )  # a mover that comes last (a restart): every source in its answer
        server._conns[late.peer] = late
        server._handle_frame(
            late,
            {
                "op": "hello",
                "seq": 1,
                "peer": late.peer,
                "role": "mover",
                "machine": "m40",
                "fingerprint": FP,
            },
            b"",
        )
        drain(server, [late])
        assert late.sock.bytes >= 48 * (frame - 100)
    finally:
        server.close()
