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
"""Where pulls land, at two cluster shapes (kv_pool/directory.py's pull_source_rule): the real directory
in pull mode under sustained multi-turn load, every machine's mover landing pulls in its two NUMA arenas.

- STAGE1: two context machines, one generation machine of four ranks. Its one generation
  machine held a third of the host pool and stayed empty (fill 0.0, inflow 0) while the context machines
  evicted at an age p50 of 317 s: the old rule (pull_source_rule evict) took a pull's source machine only when no
  other machine could take the chain, even by evicting.
- M1X3: seven context machines and four generation machines (one DEP16 instance, four
  ranks a machine): 22 arenas.

Under the default rule (room: the source machine last among those with free room, before any eviction; then the
pool's one LRU over every offered machine) every arena of both shapes is at least 90 % full over the last third of
the run and the per-arena eviction-age p50s agree within 10 %. The old rule fails the stage-1 shape (its generation
machine's arenas stay empty); at the M1x3 shape it does not -- four generation machines take each other's ranks'
pulls -- and needs no loopback there. The loopback share (pulled bytes whose destination is their source machine) is
what the new rule costs: about a quarter of the pulls at the stage-1 shape, about 2 % at the M1x3 one."""

__extra_import_path__ = ["."]

import gc
import heapq
import itertools
import os
import random
import time

import pytest
from directory_fakes import FA, FP, GEN_SOURCE, WIN, chain, export, kd, kp, sig_of

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
STEP = 0.05  # s: one world step, a directory tick
GPS = 1024  # grains per arena segment (0.5 MiB each in the pool: only the proportions matter here)
SEGS = 2  # ... segments per NUMA arena: 2048 grains, tens of ends each (a FA block is 2 grains, a window 14)
STAGE1 = dict(ctx=("c0", "c1"), gen=("g0",), ctx_ranks=2, gen_ranks=4, sessions=24)
M1X3 = dict(
    ctx=tuple(f"c{i}" for i in range(7)),
    gen=tuple(f"g{i}" for i in range(4)),
    ctx_ranks=2,
    gen_ranks=4,
    sessions=80,
)
SMALL, DEEP = (
    (12, 30),
    (48, 96),
)  # the demotion world's first turns, blocks (small: under DEMOTE_BLOCKS)
OPTS = dict(
    segment_blocks=16,
    quiet_s=0.0,
    hold_valve=False,
    pull_gibps_fixed=64.0,
    theta_every_s=1e9,
    lookup_ttl_s=60.0,
    stats_audit_every=1000,
)


class PlacementWorld:
    """Sessions of growing chains (a first turn of 24-48 blocks, each next one 4-12 more after an idle gap) on random
    context ranks, handed to random generation ranks; a decode of 0.25-2 s; each pull landed 1-3 steps after its
    order. Run for `steps`, the arenas read at the end."""

    def __init__(
        self,
        shape: dict,
        seed: int,
        steps: int = 3000,
        small_share: float = 0.0,
        deep_gap: float = 60.0,
        gap=(0.5, 2.0),
        first=(24, 48),
        grow=(4, 12),
        decode=(5, 40),
        idle: float = 60.0,
        gps: int = 0,
        segs: int = 0,
        **options,
    ):
        """`small_share` (the demotion world): that share of new sessions is one short turn (SMALL blocks) that never
        comes back, the rest deep (DEEP blocks first) and back after deep_gap x uniform(*gap) steps, 4-12 turns; 0:
        every session as described above. `computed` records every turn's (time, blocks computed, blocks)."""
        self.rng = random.Random(seed)  # the workload: sessions, their chains, gaps and ranks
        self.net = random.Random(
            seed + 1000
        )  # the movers' latencies (apart: two arms see the same workload)
        self.small_share, self.deep_gap, self.kind, self.computed = small_share, deep_gap, {}, []
        self.lo, self.hi = gap
        self.first, self.grow, self.decode, self.idle = (
            first,
            grow,
            decode,
            idle,
        )  # blocks, blocks, steps, steps
        self.t = 100.0
        self.d = kd.Directory(
            FP,
            clock=lambda: self.t,
            wall=lambda: self.t,
            gen_writeback="pull",
            **dict(OPTS, **options),
        )
        self.steps = steps
        self._seq = itertools.count(1)
        self._q = []
        self._ids = itertools.count()
        self.ctx, self.gens = [], []
        for m in shape["ctx"] + shape["gen"]:
            self.ask(
                {
                    "op": "hello",
                    "peer": f"mv:{m}",
                    "role": "mover",
                    "machine": m,
                    "fingerprint": FP,
                    "export": dict(export(m, segs or SEGS, gps or GPS, numas=2), writeback=True),
                }
            )
        for m in shape["ctx"]:
            for i in range(shape["ctx_ranks"]):
                peer = f"ctx:{m}:{i}"
                self.ask(
                    {
                        "op": "hello",
                        "peer": peer,
                        "role": "ctx",
                        "machine": m,
                        "numa": i % 2,
                        "fingerprint": FP,
                    }
                )
                self.ctx.append((peer, m))
        for j, m in enumerate(shape["gen"]):
            for i in range(shape["gen_ranks"]):
                r = j * shape["gen_ranks"] + i
                peer = f"gen:{r}"
                self.ask(
                    {
                        "op": "hello",
                        "peer": peer,
                        "role": "gen",
                        "machine": m,
                        "instance": "G",
                        "rank": r,
                        "numa": i * 2 // shape["gen_ranks"],
                        "fingerprint": FP,
                        "gen_source": GEN_SOURCE,
                    }
                )
                self.gens.append(peer)
        self.pages = {g: itertools.count(1000) for g in self.gens}
        for sid in range(shape["sessions"]):
            self.later(self.rng.uniform(0, 40), self.turn, sid, b"", 0)

    # ---- plumbing ----

    def later(self, steps: float, fn, *args) -> None:
        heapq.heappush(self._q, (self.t + steps * STEP, next(self._ids), fn, args))

    def send(self, msg: dict, payload: bytes = b""):
        out = self.d.handle(msg, payload)
        for dest, m, _ in out:
            if m.get("op") == "pull":
                self.later(self.net.randint(1, 3), self.land, dest, m)
        return out

    def ask(self, msg: dict, payload: bytes = b"") -> dict:
        msg = dict(msg, seq=next(self._seq))
        for _, m, _ in self.send(msg, payload):
            if m.get("re") == msg["seq"]:
                return m
        raise AssertionError(f"no answer to {msg['op']}")

    def land(self, mover: str, order: dict) -> None:
        self.send(
            {
                "op": "landed",
                "peer": mover,
                "task": order["task"],
                "rid": order["rid"],
                "version": order["version"],
                "group": order["group"],
                "pages": len(order["pages"]),
                "pull": "read",
                "ok": True,
                "mismatch": [],
                "mismatch_pages": 0,
                "bad": [],
                "bad_pages": 0,
                "nonfinite": 0,
                "regions": [["e4m3", 0]],
                "read_s": 0.01,
                "mover": mover[3:],
            }
        )

    # ---- one turn: lookup, bind, loads, the writer's sigs and window, hand-off; then the decode's end ----

    def turn(self, sid: int, prev: bytes, k: int) -> None:
        if not prev and self.small_share:
            self.kind[sid] = "small" if self.rng.random() < self.small_share else "deep"
        kind = self.kind.get(sid)
        first = SMALL if kind == "small" else DEEP if kind == "deep" else self.first
        n = len(prev) // H + (
            self.rng.randint(*first) if not prev else self.rng.randint(*self.grow)
        )
        c = chain(f"s{sid}", n, prev)
        rid = f"s{sid}t{k}"
        peer, m = self.rng.choice(self.ctx)
        ready = self.ask({"op": "lookup", "peer": peer, "rid": rid}, c)["ready"]
        bind = self.ask(
            {"op": "bind", "peer": peer, "rid": rid, "hit": ready, "win_pages": 2, "max_new": 1}, c
        )
        if bind.get("status") != "ok":
            return self.later(1, self.turn, sid, prev, k)
        if bind.get("grant"):
            self.send({"op": "load_done", "peer": peer, "rid": rid, "grant": bind["grant"]})
        hit = bind["hit"]
        self.computed.append((self.t, n - hit, n))
        self.send(
            {
                "op": "sig",
                "peer": f"mv:{m}",
                "rid": rid,
                "group": FA,
                "pages": n - hit,
                "meta": {"first": hit},
                "ok": True,
                "nonfinite": 0,
                "bad_pages": 0,
                "mismatch_pages": 0,
            },
            kp.pack_u64([sig_of(c[b * H : (b + 1) * H]) for b in range(hit, n)]),
        )
        if bind.get("write"):
            w = bind["write"]
            self.send(
                {
                    "op": "win_landed",
                    "peer": f"mv:{m}",
                    "rid": rid,
                    "group": WIN,
                    "pages": w["pages"],
                    "meta": {"task": w["task"]},
                    "ok": True,
                    "nonfinite": 0,
                    "bad_pages": 0,
                    "regions": None,
                },
                kp.pack_u64(list(range(1, w["pages"] + 1))),
            )
        g = self.rng.choice(self.gens)
        r = int(g.split(":")[1])
        self.send(
            {
                "op": "handoff",
                "peer": peer,
                "rid": rid,
                "gen": ["G", r, f"u-{rid}"],
                "blocks": n,
                "loaded": hit,
                "max_new": 1,
                "signed_from": hit,
            }
        )
        self.later(self.rng.randint(*self.decode), self.end, sid, c, k, rid, g, r)

    def end(self, sid: int, c: bytes, k: int, rid: str, g: str, r: int) -> None:
        n = len(c) // H
        pages = [next(self.pages[g]) for _ in range(n)]
        self.send(
            {
                "op": "gen_end",
                "peer": g,
                "rid": rid,
                "gen": ["G", r, f"u-{rid}"],
                "generation": 3,
                "pages": {str(FA): pages},
                "seq": next(self._seq),
            }
        )
        kind = self.kind.get(sid)
        if kind == "small":  # its conversation's last turn
            self.later(self.rng.expovariate(1 / 20), self.turn, sid + 10000, b"", 0)
        elif kind == "deep" and k < self.rng.randint(4, 12):  # back after a long idle gap
            self.later(self.deep_gap * self.rng.uniform(self.lo, self.hi), self.turn, sid, c, k + 1)
        elif kind is None and k < self.rng.randint(
            1, 12
        ):  # its next turn after an idle gap; else a new session in
            self.later(self.rng.expovariate(1 / self.idle), self.turn, sid, c, k + 1)  # its place
        else:
            self.later(self.rng.expovariate(1 / 20), self.turn, sid + 10000, b"", 0)

    def run(self) -> dict:
        """The stats line at the end, its arenas' `fill` the mean of a sample every 20 steps over the last third of
        the run (one arena's fill at one moment moves by a whole end's grains: a few % here)."""
        end = self.t + self.steps * STEP
        samples = {key: [] for key in self.d.arenas}
        step = 0
        while self.t < end:
            step += 1
            if step > 2 * self.steps // 3 and step % 20 == 0:
                for key, a in self.d.arenas.items():
                    samples[key].append(1 - a.free / a.usable)
            nxt = self.t + STEP
            while self._q and self._q[0][0] <= nxt:
                t, _, fn, args = heapq.heappop(self._q)
                self.t = max(self.t, t)
                fn(*args)
            self.t = nxt
            for dest, m, _ in self.d.tick():
                if m.get("op") == "pull":
                    self.later(self.net.randint(1, 3), self.land, dest, m)
        st = self.d.stats(full=True)
        for (m, numa), v in samples.items():
            st["arenas"][f"{m}/{numa}"]["fill"] = round(sum(v) / len(v), 4)
        return st


def spread(stats: dict):
    """(the lowest arena fill (mean over the run's last third), the eviction-age p50s' spread (max - min) / median,
    the arenas below 90 %)."""
    arenas = stats["arenas"]
    fills = {k: a["fill"] for k, a in arenas.items()}
    p50 = sorted(a["evict_p50_s"] for a in arenas.values() if a["evict_p50_s"] is not None)
    if len(p50) < len(arenas):
        return min(fills.values()), float("inf"), sorted(k for k, f in fills.items() if f < 0.90)
    return (
        min(fills.values()),
        (p50[-1] - p50[0]) / p50[len(p50) // 2],
        sorted(k for k, f in fills.items() if f < 0.90),
    )


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shape", ["stage1", "multi3"])
def test_every_arena_fills_and_ages_alike_at_the_gates_shapes(shape, seed):
    st = PlacementWorld(STAGE1 if shape == "stage1" else M1X3, seed).run()
    low, ages, below = spread(st)
    print(
        f"\n[placement] {shape} seed {seed} room: lowest fill {low:.3f}, age p50 spread {ages:.3f}, loopback "
        f"{st['pull_loopback_share']}, machines {st['machines']}"
    )
    assert not below and ages <= 0.10, (
        low,
        ages,
        below,
        {k: (a["fill"], a["evict_p50_s"]) for k, a in st["arenas"].items()},
    )
    assert st["counts"].get("evicted_local") and st["counts"].get("pull_on_source")
    assert 0 < st["pull_loopback_share"] < (0.4 if shape == "stage1" else 0.05)


@pytest.mark.parametrize("seed", range(3))
def test_with_the_old_rule_the_stage1_gen_machine_stays_empty(seed):
    """pull_source_rule evict: every pull of the one generation machine's ranks lands on a context machine (evicting
    there) -- its arenas stay empty, as at the stage-1 shape."""
    st = PlacementWorld(STAGE1, seed, pull_source_rule="evict").run()
    low, ages, below = spread(st)
    print(
        f"\n[placement] stage1 seed {seed} evict: lowest fill {low:.3f}, age p50 spread {ages:.3f}, below {below}"
    )
    assert (
        below == ["g0/0", "g0/1"]
        and st["machines"]["g0"]["fill"] == 0.0
        and not st["counts"].get("pull_on_source")
    )


@pytest.mark.parametrize("seed", range(3))
def test_the_old_rule_at_the_multi3_shape(seed):
    """pull_source_rule evict at the M1x3 shape: four generation machines take each other's ranks' pulls, so
    none stays empty -- the readout of what the old rule does there (no loopback at all)."""
    st = PlacementWorld(M1X3, seed, pull_source_rule="evict").run()
    low, ages, below = spread(st)
    print(
        f"\n[placement] multi3 seed {seed} evict: lowest fill {low:.3f}, age p50 spread {ages:.3f}, below {below}, "
        f"loopback {st['pull_loopback_share']}"
    )
    assert not below and ages <= 0.10 and not st["counts"].get("pull_on_source")


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("shape", ["stage1", "multi3"])
def test_with_rule_never_no_pull_lands_on_its_source_machine(shape, seed):
    """pull_source_rule never (no NIC loopback pull): no pull
    lands on its source machine at either shape. At the stage-1 shape the one generation machine's arenas stay empty
    (the capacity this rule gives up); at the M1x3 shape every arena still fills and ages alike."""
    st = PlacementWorld(STAGE1 if shape == "stage1" else M1X3, seed, pull_source_rule="never").run()
    low, ages, below = spread(st)
    print(
        f"\n[placement] {shape} seed {seed} never: lowest fill {low:.3f}, age p50 spread {ages:.3f}, below {below}, "
        f"loopback {st['pull_loopback_share']}, excluded {st['counts'].get('pull_source_excluded')}"
    )
    assert not st["counts"].get("pull_on_source") and not st["pull_loopback_share"]
    assert st["counts"].get("pull_off_source")
    if shape == "stage1":
        assert below == ["g0/0", "g0/1"] and st["machines"]["g0"]["fill"] == 0.0
    else:
        assert not below and ages <= 0.10


# ---------------------------------------------------------------------------------------------------------------
# small-end demotion (as mainline's evictor's --demote-small-tokens / --demote-small-s; off by default)

TPB = 16  # tokens per block in the demotion world
DEMOTE = dict(
    tokens_per_block=TPB, demote_small_tokens=32 * TPB, demote_small_s=40.0
)  # (ends under 32 blocks)


MIX = dict(
    steps=6000, small_share=0.8, deep_gap=400.0, gap=(0.8, 1.4)
)  # deep ends back 16-28 s later: about the
MIXED = dict(STAGE1, sessions=48)  # ... pool's eviction age without demotion (20-22 s here)


def recomputed(w: PlacementWorld) -> float:
    """U: blocks computed per turn over the run's last half (the pool full, evicting)."""
    scored = [c for t, c, _ in w.computed if t > 100.0 + w.steps * STEP / 2]
    return sum(scored) / len(scored)


@pytest.mark.parametrize("seed", range(8))
def test_small_end_demotion_lowers_what_deep_conversations_recompute(seed):
    """Four sessions in five are one short turn that never comes back, the others deep and back after about the
    pool's eviction age -- a workload where small-end demotion pays. With demotion on (here 32 blocks / 40 s) the
    small ends leave first and fewer deep returns miss: U is lower than with small ends evicted at their normal age
    (demote_small_s 0, the default) on every seed (34-51 % here). The stats keep the real ages: evicted_demoted counts
    the small ends that went early, never as evicted_young."""
    on = PlacementWorld(MIXED, seed, **MIX, **DEMOTE)
    st = on.run()
    off = PlacementWorld(MIXED, seed, **MIX, **dict(DEMOTE, demote_small_s=0.0))
    st_off = off.run()
    u_on, u_off = recomputed(on), recomputed(off)
    print(
        f"\n[demote] seed {seed}: U {u_on:.2f} on, {u_off:.2f} off ({100 * (u_on / u_off - 1):+.1f} %); evicted "
        f"{st['counts'].get('evicted_local')} ({st['counts'].get('evicted_demoted')} demoted, "
        f"{st['counts'].get('demoted_reused', 0)} reused), age p50 {st['evict_age_s']['p50']} / "
        f"{st_off['evict_age_s']['p50']} s"
    )
    assert u_on < u_off, (u_on, u_off)
    c = st["counts"]
    assert c.get("evicted_demoted") and not st_off["counts"].get("evicted_demoted")
    assert c.get("evicted_young", 0) <= st_off["counts"].get("evicted_young", 0)


# ---------------------------------------------------------------------------------------------------------------
# the directory's time per message at the M1x3 shape (a microbench)

#: The M1x3 shape: 7 context machines of 4 ranks, 4 generation machines of 4 ranks (one DEP16 instance), 22 arenas of
#: a world whose arenas fill with chains still landing: the room valve gives one up hundreds of times a run
VALVE = dict(gps=512, segs=1, first=(200, 400), grow=(20, 60))


def _valve_messages(shape: dict, seed: int, **options):
    """Every message the directory sent in a valve-world run, in order, and how often the valve looked."""
    w = PlacementWorld(shape, seed, steps=800, **dict(VALVE, **options))
    out, handle, tick = [], w.d.handle, w.d.tick

    def keep(got):
        out.extend((dest, repr(m), bytes(p)) for dest, m, p in got)
        return got

    w.d.handle = lambda msg, payload=b"": keep(handle(msg, payload))
    w.d.tick = lambda now=None: keep(tick(now))
    w.run()
    return out, w.d.counts.get("void_room_scans", 0)


@pytest.mark.parametrize("shape", ["stage1", "multi3"])
def test_the_room_valve_on_its_landing_index_decides_as_over_every_unit_where_it_is_busy(shape):
    """void_index (the room valve looks among the units still landing) against void_index False (over every unit)
    in the valve world: the very same messages on all 8 seeds, the valve looking hundreds of times (a recorded
    replay: 520k looks, each a pass over every unit)."""
    looks = 0
    for seed in range(8):
        every, _ = _valve_messages(STAGE1 if shape == "stage1" else M1X3, seed, void_index=False)
        index, n = _valve_messages(STAGE1 if shape == "stage1" else M1X3, seed)
        first = next(
            (i for i, (a, b) in enumerate(zip(every, index)) if a != b), min(len(every), len(index))
        )
        assert every == index, (
            f"{shape} seed {seed}: {len(every)} / {len(index)} messages, the first differing {first}"
        )
        looks += n
        print(
            f"\n[void index] {shape} seed {seed}: {len(every)} messages identical, {n} valve looks"
        )
    assert looks >= 100


#: 256 GiB (8 GiB segments of 0.5 MiB grains); chains of 600-1400 blocks (1 MiB pages, 32-block segments), 20-80 more
#: a turn, decodes of 2-10 s, idle gaps of 10 s; P 4 GiB/s a gen GPU (a fixed P), quiet 2 s of every 30 s.
#: KVPOOL_DIR_BENCH=old: the planner as it was (no caches, a plan at every event, a one-task bucket, a plan ask every
#: plan_eta_s) -- the before; =steps:N: run N steps (default 5000).
BENCH_SHAPE = dict(M1X3, ctx_ranks=4, sessions=400)
BENCH = dict(
    segment_blocks=32,
    quiet_s=2.0,
    quiet_period_s=30.0,
    pull_gibps_fixed=4.0,
    first=(600, 1400),
    grow=(20, 80),
    decode=(40, 200),
    idle=200.0,
    gps=16384,
    segs=32,
)
OLD_PLANNER = dict(pull_plan_cache=False, pull_plan_gap_s=0.0, pull_burst_s=0.0, pull_recheck_s=0.0)


@pytest.mark.skipif(
    not os.environ.get("KVPOOL_DIR_BENCH"), reason="the microbench (minutes): KVPOOL_DIR_BENCH=1"
)
def test_the_directory_answers_every_message_within_2_ms_p99_at_the_multi3_shape():
    env = os.environ["KVPOOL_DIR_BENCH"]
    steps = int(env.split("steps:")[1]) if "steps:" in env else 5000
    opts = dict(BENCH, **(OLD_PLANNER if env.startswith("old") else {}))
    w = PlacementWorld(BENCH_SHAPE, 0, steps=steps, **opts)
    tick, ticks = w.d.tick, itertools.count(1)

    def freezing_tick(
        now=None,
    ):  # (as the server: its collector policy, what survived frozen every 2 s)
        if next(ticks) % 40 == 0:
            gc.freeze()
        return tick(now)

    w.d.tick = freezing_tick
    thresholds = gc.get_threshold()
    kd.gc_probe()
    try:
        t0 = time.perf_counter()
        st = w.run()
        wall = time.perf_counter() - t0
    finally:
        kd.gc_unprobe()
        gc.unfreeze()
        gc.set_threshold(*thresholds)
    c = st["counts"]
    cpu = {op: n for op, n in ((op, v[1]) for op, v in w.d.cpu.items())}
    turns = len(w.computed)
    print(
        f"\n[bench] {'old' if env.startswith('old') else 'new'} planner, {steps} steps: wall {wall:.0f} s, "
        f"directory {sum(cpu.values()):.1f} s ({1e3 * sum(cpu.values()) / max(1, turns):.2f} ms a turn, {turns} "
        f"turns); segments {st['segments']}, ends {st['units']}, requests {st['requests']}, pulls "
        f"{c.get('pull_tasks')}, evicted {c.get('evicted_local')}, host_used {st['host_used']}, pull_wait_s "
        f"{st['pull_wait_s']}, splits {c.get('splits')}, gc {st['gc']}\n[bench] msg_us {st['msg_us']}\n[bench] "
        f"us_per_msg {st['us_per_msg']}"
    )
    if not env.startswith("old"):
        slow = {
            op: v["p99"]
            for op, v in st["msg_us"].items()
            if v["p99"] is not None and v["p99"] > 2000
        }
        assert not slow, slow
