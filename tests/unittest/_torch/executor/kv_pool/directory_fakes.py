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
"""A directory driven by hand, for the directory's protocol tests and fault injections (kv_pool/directory.py).
Not a test module (no test_ prefix): the tests import it from their own directory."""

import hashlib
import itertools
import time
from typing import List, Optional, Tuple

from dataplane_fakes import load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402

WIN, FA = 0, 1
SB = 4  # blocks per segment in these tests (32 in the pool)
FP = "f" * 32
GEN_SOURCE = {
    "kind": "nixl",
    "name": "gen",
    "desc": "00",
    "spans": [],
    "regions": {"1": [[0, 1 << 20, 1 << 20]]},
    "page_bytes": 1 << 20,
}  # a readable KV pool (protocol.FIELDS hello gen_source)


def chain(name: str, n: int, base: bytes = b"") -> bytes:
    """`base` (a chain) followed by blocks of `name` up to `n` blocks: chains that share a base share its hashes."""
    out = bytearray(base[: n * kp.HASH_BYTES])
    prev = bytes(out[-kp.HASH_BYTES :]) if out else name.encode()
    for i in range(len(out) // kp.HASH_BYTES, n):
        prev = hashlib.blake2b(
            prev + name.encode() + i.to_bytes(4, "little"), digest_size=16
        ).digest()
        out += prev
    return bytes(out)


def sig_of(block_hash: bytes) -> int:
    """The writer's signature of a block: a function of its content, i.e. of its chain hash."""
    return int.from_bytes(hashlib.blake2b(block_hash + b"kv", digest_size=8).digest(), "little")


def device_export(machine: str, device: int, segments: int = 1, gps: int = 64) -> dict:
    """A rank's device arena (arena.CuMemDeviceArena's export, kind cumem_device): grains at location 65536 + device."""
    loc = 65536 + device
    return {
        "kind": "cumem_device",
        "machine": machine,
        "device": device,
        "location": loc,
        "owner": "lender",
        "pid": 7,
        "segment_bytes": gps * kp.GRAIN_BYTES,
        "grain_bytes": kp.GRAIN_BYTES,
        "align": 2 << 20,
        "posix_fd": False,
        "numa": {
            str(loc): [
                {"seg": s, "fabric": "", "fd": None, "forward": device} for s in range(segments)
            ]
        },
    }


def export(machine: str, segments: int, gps: int, numas: int = 1, pid: int = 1) -> dict:
    return {
        "kind": "anon",
        "machine": machine,
        "pid": pid,
        "segment_bytes": gps * kp.GRAIN_BYTES,
        "grain_bytes": kp.GRAIN_BYTES,
        "numa": {str(n): [[0, 0]] * segments for n in range(numas)},
    }


class Pool:
    """A directory with a ctx machine m0 (ctx0, its mover) and a gen machine m1 (gen0, gen1 of instance g, its
    mover), and helpers that play each side of one request."""

    def __init__(
        self,
        ablate=(),
        segments: int = 2,
        gps: int = 64,
        debug: bool = True,
        pullers=(),
        record: str = "",
        **options,
    ):
        """`pullers`: the machines whose movers land pulls from gen HBM in their arena (their export says
        `writeback`: the M1b write-back, gen_writeback "pull"). `record`: a path -- every input recorded there as
        the server records it (`directory._Recorder`, the tick's digest too; the wall clock this clock); `close`."""
        self.t = 100.0
        options.setdefault("segment_blocks", SB)
        # (the hand-driven protocol tests: pulls planned at every landing, hand-off and gen_end, a bucket of one pull
        # task, no cap on a plan's tasks, a held request's plan every plan_eta_s -- the planner's pacing has tests of
        # its own)
        options.setdefault("pull_plan_gap_s", 0.0)
        options.setdefault("pull_burst_s", 0.0)
        options.setdefault("pull_recheck_s", 0.0)
        options.setdefault("pull_plan_max_tasks", 0)
        options.setdefault("pull_plan_hand_tasks", -1)
        self.rec = None
        if record:
            self.rec = kd._Recorder(
                record,
                {
                    "fingerprint": FP,
                    "arenas": None,
                    "code": kd.code_digest(),
                    "options": dict(
                        options, ablate=sorted(ablate), debug=debug, record_events=True
                    ),
                },
            )
            options["wall"] = lambda: self.t
        self.d = kd.Directory(
            FP,
            clock=lambda: self.t,
            ablate=frozenset(ablate),
            debug=debug,
            record_events=True,
            **options,
        )
        self.box: List[Tuple[str, dict, bytes]] = []
        self.times: List[Tuple[str, float]] = []  # (op, seconds in Directory.handle)
        self._seq = itertools.count(1)
        for m in ("m0", "m1"):
            self.ask(
                {
                    "op": "hello",
                    "peer": f"mv:{m}",
                    "role": "mover",
                    "machine": m,
                    "fingerprint": FP,
                    "export": dict(export(m, segments, gps), writeback=m in pullers),
                }
            )
        self.ask(
            {
                "op": "hello",
                "peer": "ctx0",
                "role": "ctx",
                "machine": "m0",
                "numa": 0,
                "fingerprint": FP,
            }
        )
        for r in (0, 1):
            self.ask(
                {
                    "op": "hello",
                    "peer": f"gen{r}",
                    "role": "gen",
                    "machine": "m1",
                    "instance": "g",
                    "rank": r,
                    "numa": 0,
                    "fingerprint": FP,
                    "gen_source": GEN_SOURCE,
                }
            )

    def send(self, msg: dict, payload: bytes = b"") -> List[Tuple[str, dict, bytes]]:
        if self.rec is not None:
            self.rec.put({"k": "msg", "t": self.t, "w": self.t, "msg": dict(msg)}, bytes(payload))
        t0 = time.perf_counter()
        out = self.d.handle(msg, payload)
        self.times.append((msg["op"], time.perf_counter() - t0))
        self.box += out
        return out

    def ask(self, msg: dict, payload: bytes = b"") -> Tuple[dict, bytes]:
        msg = dict(msg, seq=next(self._seq))
        for _, m, p in self.send(msg, payload):
            if m.get("re") == msg["seq"]:
                return m, p
        raise AssertionError(f"no answer to {msg['op']}")

    def tick(self, dt: float) -> List[Tuple[str, dict, bytes]]:
        self.t += dt
        if self.rec is not None:
            self.rec.put({"k": "tick", "t": self.t, "w": self.t, "d": self.d.digest()})
        out = self.d.tick()
        self.box += out
        return out

    # ---- the context side ----

    def lookup(self, rid: str, c: bytes) -> dict:
        return self.ask({"op": "lookup", "peer": "ctx0", "rid": rid}, c)[0]

    def bind(self, rid: str, hit: int, win_pages: int = 2, **kw) -> Tuple[dict, bytes]:
        return self.ask(
            {"op": "bind", "peer": "ctx0", "rid": rid, "hit": hit, "win_pages": win_pages, **kw}
        )

    def load_done(self, rid: str, grant: int) -> None:
        self.send({"op": "load_done", "peer": "ctx0", "rid": rid, "grant": grant})

    def sign(
        self, rid: str, c: bytes, first: int, n: int, ok: bool = True, nonfinite: int = 0
    ) -> None:
        sigs = [
            sig_of(c[b * kp.HASH_BYTES : (b + 1) * kp.HASH_BYTES]) for b in range(first, first + n)
        ]
        self.send(
            {
                "op": "sig",
                "peer": "mv:m0",
                "rid": rid,
                "group": FA,
                "pages": n,
                "meta": {"first": first},
                "ok": ok and not nonfinite,
                "nonfinite": nonfinite,
                "bad_pages": int(bool(nonfinite)),
                "mismatch_pages": 0,
            },
            kp.pack_u64(sigs),
        )

    def win(self, rid: str, write: dict, regions=None, nonfinite: int = 0) -> None:
        pages = write["pages"]
        self.send(
            {
                "op": "win_landed",
                "peer": "mv:m0",
                "rid": rid,
                "group": WIN,
                "pages": pages,
                "meta": {"task": write["task"]},
                "ok": not nonfinite,
                "nonfinite": nonfinite,
                "bad_pages": int(bool(nonfinite)),
                "regions": regions,
            },
            kp.pack_u64(list(range(1, pages + 1))),
        )

    def handoff(self, rid: str, c: bytes, loaded: int, gen: int = 0, **fields) -> None:
        """`fields`: max_new (default 1: scored, so with the threshold at 0 a private chain moves; None sends none:
        inclusive); signed_from (default `loaded`: this writer signs every block it computed; None sends none)."""
        fields.setdefault("max_new", 1)
        fields.setdefault("signed_from", loaded)
        if fields["signed_from"] is None:
            del fields["signed_from"]
        if fields["max_new"] is None:
            del fields["max_new"]
        self.send(
            {
                "op": "handoff",
                "peer": "ctx0",
                "rid": rid,
                "gen": ["g", gen, f"u-{rid}"],
                "blocks": len(c) // kp.HASH_BYTES,
                "loaded": loaded,
                **fields,
            }
        )

    # ---- the generation side ----

    def plan(self, rid: str, gen: int = 0, pages: Optional[int] = None, **fields) -> dict:
        """precopy_plan of gen rank `gen`; `fields`: step_s, tok_per_step."""
        msg = {
            "op": "precopy_plan",
            "peer": f"gen{gen}",
            "rid": rid,
            "gen": ["g", gen, f"u-{rid}"],
            **fields,
        }
        if pages is not None:
            msg["pages"] = pages
        return self.ask(msg)[0]

    def copied(self, rid: str, tids, gen: int = 0, **kw) -> List[Tuple[str, dict, bytes]]:
        return self.send(
            {"op": "copied", "peer": f"gen{gen}", "rid": rid, "tasks": list(tids), **kw}
        )

    def check_order(self, tid: int) -> Tuple[str, dict, bytes]:
        """The `copied` the directory sent a mover for task `tid` (the last one)."""
        got = [x for x in self.box if x[1].get("op") == "copied" and x[1].get("task") == tid]
        assert got, f"no landing check of task {tid} was sent"
        return got[-1]

    def land(
        self, tid: int, ok: bool = True, mismatch: int = 0, nonfinite: int = 0, payload: bytes = b""
    ) -> List[Tuple[str, dict, bytes]]:
        dest, order, _ = self.check_order(tid)
        return self.send(
            {
                "op": "landed",
                "peer": dest,
                "task": tid,
                "rid": order["rid"],
                "version": order["version"],
                "group": FA,
                "pages": len(order["pages"]),
                "ok": ok and not mismatch and not nonfinite,
                "nonfinite": nonfinite,
                "bad_pages": int(bool(nonfinite)),
                "mismatch_pages": mismatch,
                "mismatch": list(range(mismatch)),
            },
            payload,
        )

    def gen_end(self, rid: str, gen: int = 0, **fields) -> dict:
        """`fields`: generation and pages {group: [page of block k, ...]} (the first one of an ended request)."""
        return self.ask(
            {
                "op": "gen_end",
                "peer": f"gen{gen}",
                "rid": rid,
                "gen": ["g", gen, f"u-{rid}"],
                **fields,
            }
        )[0]

    def lost(self, rid: str, side: str = "gen", drained: bool = True, peer: str = "gen0") -> None:
        self.send(
            {
                "op": "lost",
                "peer": peer,
                "rid": rid,
                "why": "test",
                "side": side,
                "drained": drained,
            }
        )

    # ---- whole turns ----

    def prefill(
        self, rid: str, c: bytes, hit: Optional[int] = None, win_pages: int = 2, **bind_fields
    ) -> dict:
        """lookup, bind at `hit` (default: the lookup's resume; `bind_fields`: max_new), load, sign, window, and the
        new FA blocks when the bind has the context rank write them (fa_write): everything up to the hand-off.
        Returns the bind answer (with `payload`)."""
        n = len(c) // kp.HASH_BYTES
        if hit is None:
            hit = self.lookup(rid, c)["resume"]
        else:
            self.lookup(rid, c)
        answer, payload = self.bind(rid, hit, win_pages, **bind_fields)
        answer = dict(answer, payload=payload)
        if answer.get("grant"):
            self.load_done(rid, answer["grant"])
        self.sign(rid, c, hit, n - hit)
        if answer.get("write"):
            self.win(rid, answer["write"])
        for t in (
            answer.get("fa_write") or ()
        ):  # predicted inclusive: this context rank writes the new blocks
            self.send({"op": "copied", "peer": "ctx0", "rid": rid, "tasks": [t[0]]})
            self.land(t[0])
        return answer

    def land_all(self, rid: str, gen: int = 0) -> List[dict]:
        """The generation rank pre-copies everything the request owns and every check passes."""
        plans = []
        while True:
            p = self.plan(rid, gen)
            plans.append(p)
            if not p["tasks"]:
                return plans
            for t in p["tasks"]:
                self.copied(rid, [t[0]], gen)
                self.land(t[0])

    def turn(self, rid: str, c: bytes, hit: Optional[int] = None, win_pages: int = 2) -> dict:
        answer = self.prefill(rid, c, hit, win_pages)
        self.handoff(rid, c, answer["hit"])
        self.land_all(rid)
        self.gen_end(rid)
        return answer

    # ---- reading the tables ----

    def unit(self, c: bytes, end: int):
        u = self.d.by_end.get(c[(end - 1) * kp.HASH_BYTES : end * kp.HASH_BYTES])
        return u if u is not None and u.live and u.end == end else None

    def seg(self, c: bytes, start: int):
        return self.d.segs.get(c[start * kp.HASH_BYTES : (start + 1) * kp.HASH_BYTES])

    def grain_codes(self, machine: str, runs) -> List[int]:
        a = self.d.arenas[(machine, runs[0][0])]
        return [int(a.state[s * a.gps + o + i]) for _, s, o, n in runs for i in range(n)]
