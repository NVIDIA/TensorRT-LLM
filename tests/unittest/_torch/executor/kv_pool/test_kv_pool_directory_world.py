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
"""A randomized world around the real kv_pool directory: two context machines and one generation
machine (two ranks of one DEP instance, their GPUs on its two NUMA nodes), a mover on each, every one a stand-in holding
real bytes -- numpy arrays as each machine's arena (8 B a grain here, 0.5 MiB in the pool) and as the ranks' GPU pages
(each page an id in its rank's HBM). Many multi-turn sessions share a system prompt; a session's next turn may come as
soon as the previous decode ended, while its rank still pre-copies, so it reads what has not landed from that rank's HBM
(gen_reads, after the first gen_end named the pages; a rank without a gen source is never read); sub-agent siblings fork
from a parent's chain at random blocks (cutting segments); some turns run twice at once (a retry). Every message travels
on a link of its own (sender, receiver) with a random delay, in order per link, so reports from different senders cross.
Copies are queued on copy engines and run later; a page a generation rank releases is overwritten at once (another
request takes it). Injected faults: cancelled context and generation requests, a generation rank that never got the KV
while the context rank's hand-off is late, a pre-copy corrupted on its way (first attempts only), a copy that fails and
still writes later, a copy slower than its plan, a write given up (at once with failed + drained, or silently: drained
when told to retry), a landing check slower than its timeout, NaN in new FA blocks or in a window's BF16 region, a
window's BF16 region scanned as e4m3, a corrupted load (read back and caught), a writer's sig that comes late (after the
hand-off) or never (its save was dropped), a context rank's hand-off so late that a short decode ends first. The
generation ranks run gen_side.py's rules: a block is held until a hold or a task makes it needed or a plan with nothing
left lets it go; a needed one goes only on a `landed` row (task-0, or the first row about a live task -- later ones are
stale); its copies queue at its budget; a request is released once none of its blocks is needed and no write of it runs,
its tasks never retired reported drained (drained_at_forget), and one answered `gone` drains every task it still has in
one message, once none of its copies runs. Odd seeds write back by pull: every machine's mover lands pulls from
the ranks' HBM in its own arena -- the generation machine's too -- (refused, failed,
unsafe -- written later anyway --, slow, corrupted on the wire). The lazy world
writes back by pull_lazy, its pulls as faulty: each rank has LAZY_FA full-attention and LAZY_WIN window pages, a
request's admission waits until both groups have its pages (its need reported, decaying) and keeps them until the
request is released whole, so a finished chain the directory holds on its rank takes room from the next admissions;
each rank sends its `room` as gen_side does (a group's free share or need moved by 1 %, its shortness flipped, its
held finished requests' number changed, at least every 1 s, never two within 0.1 s); in the drain every admission
needs all (every held chain is pulled).

Checked every 5 steps, from the bytes and the tables, independently of the directory's reasoning:
  tables    Directory.check_invariants()
  bytes     every host-owned page in the arena is the writer's bytes (I1, I3, I11, I12)
  owner     no grain is held by two objects, and none is held by nobody (I1)
  closed    every listed end unit has every segment of its path and its window (I7, I13)
  finite    no host-owned page has a non-finite value (I10)
  dangling  every generation-owned segment is held by a live generation request with that page (I2, I4, I8)
Checked at the moment it happens:
  release   a generation rank never releases a page the directory still needs from it (I2, I4; pull_lazy: a held
            finished chain's before its pull landed, I24)
  freed     no grain is on the free list while a copy or a check still reads or writes it (I3, I11)
  handout   grains are never handed to a writer while a copy or a check still reads or writes them (I3, I11)
  answer    a lookup's answer is the tables' (an oracle walk): nothing registered is answered absent (I5)
  lru       an evicted end unit's age was its last touch, and it was the oldest by last touch of all the units
            evictable then in every arena the allocation could use -- the pool's one LRU (I6, I7, I40)
  source    no chain lands on its source rank's machine while another machine has free room for it, offered or
            only busy, and no pull evicts while an offered machine -- its source's too -- has free room for it: that
            machine last among those with room, before any eviction (I41; pull_source_rule evict, the old rule: no
            chain lands there while another machine could take it, even by evicting, or was only busy)
  pin       a segment a bound request moves at its hand-off is never evicted before it (I14)
  move      a moved segment was private to the end the request continued (I14)
  supersede an end is deleted for its successor only once that one has landed whole (I13) -- or, I53 ablated,
            readable whole: its window landed, each row landed or held on the pages its rank's gen_end named (the
            world's HBM holds them; or its rank lost them, the `lost` on its way: it must come), signed
  demote    an end is demoted for its successor (early_demote) only once that one is readable whole, as above --
            and at once: no successor still landing is readable whole without having demoted it (a row landing
            on the host with the rest gen-held makes it so, as a gen_end or a signature does)
  recover   a successor that demoted the end it continued and went before it landed whole leaves that end an end
            again, unless that end went itself (evicted, lost, superseded by an end that landed whole): the next
            turn resumes there (I53)
  pinned    the lazy world: host windows of ends hanging from them, neither stranded nor demoted, never more than
            the live leaf ends
  strand    an end whose line a landed end continued -- the end it continued, and on while those never completed --
            is gone once that one landed whole, up to a branch point (I51)
  quota     one per-step quota and one budget per instance epoch; an epoch a rank holds never goes back (I9)
  local     every write lands on its writer's machine: a pre-copy on the generation rank's, on its GPU's NUMA node
            (the generation machine has two, its ranks one each: the node its hello names, I21), a window write on
            the context rank's (I15)
  exclusive a chain whose private segments moved had the score the selective rule asks for: private bytes (moved +
            new blocks) x expected decode >= the threshold (no deadline); its generation rank owns exactly the moved
            segments and the new blocks
  delta     an inclusive chain's generation rank owns exactly the blocks past the chain's registered run
  predicted a chain the bind predicted inclusive (fa_write: its context rank writes the new blocks) gives its
            generation rank no plan and nothing to own
  both      no block is written by both a request's context rank and its generation rank
  genread   a gen read finds its page still holding that block of that generation: the generation rank released
            nothing a reader still read (I16; only a lost request's pages go under their readers)
  gensig    every gen read comes with its block's writer signature (a late sig makes the bind wait, never read)
  orphan    no allocated grain without an owner -- row, window, task, grant or quarantine entry -- at any check
  egress    what bind grants from a gen GPU's HBM, all readers together, is scheduled within rate x window + burst:
            each gen_reads row's done_s no earlier than the world's own bucket covers it (bookings in turn, the
            bucket in debt for the ones behind); a pull (odd seeds) leaves at least half of the burst
  superseded  keep_superseded: no live end is evicted while a superseded end kept is evictable in an arena the
            allocation could use (they go first, whatever their age)
  quiet     no pull of a gen GPU's HBM is granted in its instance's quiet part (the write-back pauses; reads go on)
  pace      a gen GPU's pulls stay within the instance's budget P x window + its bucket (max(a pull task, P x
            pull_burst_s) + P x quiet_s: a burst and what a quiet part held back)
  unsigned  a generation rank is planned a pre-copy of no block of its request that the request's writer did not
            sign -- one it loaded, or whose save it dropped -- unless it moved there with its signatures (I22)
  pull      a pull order carries its blocks' writer signatures; no block is planned a pre-copy while a live pull of
            it writes (never both)
  leaf      an evicted end has no end registered below it on its chain: a chain goes tail first (I17) -- but a
            stranded one (one end below it, evict_stranded), which no live end that has not landed continues
  stranded  no window without its end's rows, no end without its window, no row no end reaches (I18)
  load      a load that passed its read-back is the writer's bytes; a check fails only on an injected fault (I3, I12)
  lazy_eager pull_lazy: a chain is pulled -- or pre-copied by a rank with a gen source -- only once selected, and
            selected only while its rank's room as the directory heard it is short in a pool group: under
            max(lazy_low, need / total) x total free pages (I23)
  lazy_order pull_lazy: no chain is selected while an older held finished chain of its rank (by gen_end) is not (I26)
  lazy_count pull_lazy: under one room report a rank's chains are selected at most as many as that report asks for --
            its short groups' high marks over its pages per held finished request -- whatever landed since (a
            chain that left the rank counts until a report shows its pages free, I30; LAZY_ROOM_MUTE: a rank's
            reports held back a while, its chains landing meanwhile)
  device    device arenas (World(device=True)): no window write, pre-copy or pull lands in a device arena -- only a
            context rank's FA writes do (device_fa)
  revoked   device arenas: a device arena's grains are never used once its owner unmapped it at `revoked` -- no row left
            there, read or written (I37)
  halfland  a chain that began landing by pull never waits for room for the rest of it: its room was reserved whole
            at its first pull (I31; but a chain larger than every destination arena, or one an unsafe pull left
            short: its quarantined grains, or one whose arena had no room for a failed pre-copy's blocks coming back
            to it: pull_resv_short)
  lazy_drop pull_lazy: a held finished chain never loses a block for room, an eviction or a lagging pull -- only for
            its own reasons (lost, superseded, a failed check) (I25)
  long      a long prefill (`long_prefill`: minutes, its window written as late) registers its end at its
            hand-off: never expired meanwhile, its writes never timed out before it (I52) -- unless rows it
            registers on went meanwhile (long_rows_gone: its resumed prefix, or its own bind-written rows)
  ctxroom   a context rank's window or FA write that finds no room on its machine finds no unit still landing there
            that it could give up -- one with landed grains there, a leaf nobody reads, nothing of it moving or held
            for pull_lazy, no end of the writer's own chain (I56: the valve gave every such unit up first)
  pins      after a load_done with `used`, its grant marks and pins nothing to move that its loads did not write (I60:
            a pin would hold that host copy to the hand-off for a move that never comes)
  sigcopy   a copy the directory hands over (a move: the request's copy the one copy) holds the bytes its stored
            signatures describe -- never a block the request served from its own tree instead of loading it (I61;
            I60: moves take only what the loads wrote, the `used` the context rank reports)
  misses    a hand-off counts no more blocks as missed (the pool had them, the turn recomputed them) than its
            context rank computed -- never one it served from its own tree (its `local`)
  drop      every hand-off asks to drop its chain (want_drop); drop_ok goes out only when that hand-off registered
            the request's end, live -- never for one that registered none (a refused or conflicting signature, its
            window gone, an unsigned prefix, a duplicate), whose context rank's copy may be the only one
At the end (after a drain without new turns):
  hold      no generation rank holds a block the directory does not list in its hold, nor anything at all (I19)
  quarantine no grain is still quarantined: every writer that may still have written drained (I11, I20)
  stuck     every request finished
and in a clean run every rule was exercised and
the adaptive budget settled: each rank's active step is base x (1 + STEP_TAX x its budget in GiB/s) -- B, what it
pre-copies at (d2h), or P, what the movers pull from it at (pull: `pace` holds them to it) --, its quiet step base,
reported per quiet window with its plans; the tax at the final budget is at most 0.4 % (p99: 1.5 %).

What the directory alone cannot exercise, and what is tested instead:
- I9 is about lock-step cards (no kernels on them, copy engine only, the pre-copy per-step quota identical on the 16
  cards of an instance, context loads not paced per step, one executor-thread call per request). The directory sees
  only the quota it hands out: the `quota` check (the ablation gives each rank the quota of its own step).
- I10 is about the mover's scan (element width per region) and the network path's registrations (not here). The
  directory sees the scan's verdict and per-region element names: it must never register a page whose signing or
  landing found non-finite values or used another width than the layout's (`finite`; the ablation registers them).
- I4 is about every page-release path of the generation and context ranks (gen-side audit net). The directory's part
  is what it tells the generation rank to hold at its end (`gen_end`), checked by `release` and `dangling`.

With nothing ablated the world must pass on 8 seeds; with any one of I1..I22 ablated it must fail on all 8. A roomy
world (ROOMY_SEGMENTS, 8 sessions and four paced ones, PROBES) runs every check too, and must supersede ends and make
binds wait for late writer sigs a few times on every seed (ROOMY_COVERAGE): the stressed world gets there now and
then only. The chase world (CHASE) runs every check too: on every seed a turn's end and the end it continued land
on one message (landed_together), and with I51 ablated it fails on all 8 (strand). The lazy world (LAZY_SEGMENTS)
runs every check as well, must select and land chains in shortness episodes of both pool groups and serve next turns
from held chains on every seed (LAZY_COVERAGE), ends with nothing held, and fails on all 8 seeds with any one of
I23..I26 and I30 ablated, each by its own check (LAZY_CAUGHT_BY).
"""

__extra_import_path__ = ["."]

import hashlib
import heapq
import math
import random
from collections import deque
from typing import Optional

import numpy as np
import pytest
from directory_fakes import FA, FP, WIN, device_export, export, kd, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
GW = 8  # bytes per grain in this world
GIB = 1 << 30
PAGE_BYTES = 2 * kp.GRAIN_BYTES  # what the directory counts per FA page (block)
FA_GPP, WIN_GPP = 2, 7
FA_W, WIN_W = FA_GPP * GW, WIN_GPP * GW
WIN_E4M3 = 40  # a window page: 40 B e4m3 (target layers), then 16 B BF16 (drafter layers)
WIN_PAGES = 2
SB = 4
STEP = 0.01
GPS = 64
#: Arena segments per machine: the context machines hold the windows (their own writes), the generation machine every
#: pre-copy of its ranks (I15).
SEGMENTS = {"c0": 2, "c1": 2, "g0": 12}
#: ... over its NUMA nodes (the generation machine's two, its GPUs split across them: GEN_NUMA; each rank pre-copies
#: into its own node's 6 segments)
NUMAS = {"c0": 1, "c1": 1, "g0": 2}
#: ... and in the roomy world: most ends register and live to be resumed -- what the stressed one, its context
#: machines full of windows whose ends are still landing, gets to now and then only (supersedes, binds waiting for a
#: late writer sig on a rank's copy)
ROOMY_SEGMENTS = {"c0": 8, "c1": 8, "g0": 30}
#: ... and on the pull seeds: every chain lands on a context machine now (a pull's source machine last, I41), so they
#: hold twice the d2h seeds' (the windows and every pull)
PULL_SEGMENTS = {"c0": 4, "c1": 4, "g0": 12}
#: ... and in the lazy world (pull_lazy): the pulled chains land on the context machines, the held ones sit on the
#: ranks -- each with LAZY_FA pages of full attention and LAZY_WIN of window, a request taking its blocks + 1 and
#: LAZY_WIN_REQ window pages until it is released whole (the window group binds first, as on Muse Spark)
LAZY_SEGMENTS = {"c0": 6, "c1": 6, "g0": 12}
LAZY_FA, LAZY_WIN, LAZY_WIN_REQ = 320, 20, 2
LAZY_NEED_HALF_LIFE_S = (
    1.0  # a refused admission's need halves this often (the pool's 10 s, scaled)
)
LAZY_RELEASE_STEPS = (
    2  # a released request's pages are free this many steps later (its rank's next steps)
)
#: ... and the steps each rank's room reports are held back (a slow link): its chains land meanwhile, the report in
#: the directory's hand older than every one of those landings
LAZY_ROOM_MUTE = (range(100, 2000, 200), range(200, 2000, 200))
LAZY_ROOM_MUTE_STEPS = 40
#: Device arenas (World(device=True)): a device arena's grains carry location DEVICE_LOCATION + its GPU
#: (arena.DEVICE_LOCATION_BASE), and the step each context rank gives its device arena back (its clean shutdown)
DEVICE_LOCATION = 1 << 16
DEVICE_REVOKE = {"ctx:c0": 900, "ctx:c1": 1400}
#: ... and its paced sessions (`Session.probe`), PROBE_WAIT steps at most for an end to land
PROBES = ("land", "fast", "land", "fast", "fast", "fast")
#: ... and the small world's: two turning once their end landed whole, so every seed supersedes an end there too (a turn
#: whose prefix rows went since its lookup registers no end, I22: fewer of the others' do)
SMALL_PROBES = ("land", "land")
PROBE_WAIT = 300
MACHINES = ("c0", "c1", "g0")
CTX_PEERS = {"c0": "ctx:c0", "c1": "ctx:c1"}
GEN_PEERS = ("gen:g0:0", "gen:g0:1")
GEN_NUMA = (0, 1)  # each rank's GPU's NUMA node (its hello's `numa`): where its pre-copies land
GEN_INSTANCE = "G"
SYS_BLOCKS = 6
#: The generation instance's decode step: a regime of 10 ms (one world step), then 6.7 ms, each rank's report jittered
#: by +-2 %. At the 0.3 GiB/s starting budget the per-step quota is 49.2 units of 64 KiB at 10 ms, so the jitter
#: crosses unit boundaries (rank by rank: what the I9 ablation hands out). The quiet schedule, the budget's and the
#: threshold's periods are the pool's scaled by 1/100 (0.3 s windows, 20 ms quiet), the budget's bounds and the
#: threshold's floor scaled down with the world's chains (a few MiB): what the ranks will copy crosses 0.9 of the
#: budget now and then, so the threshold rises and falls and some chains are predicted inclusive. The step model's tax
#: is STEP_TAX per GiB/s (0.6 % at the start: the budget must come down). Each gen GPU's egress is 300 MB/s with
#: 12 MiB banked (8 GB/s and 256 MiB in the pool): a next turn reading a few blocks more than that from it waits.
STEPS_S = (0.010, 0.0067)
QUOTA_UNIT = 64 << 10
STEP_TAX = 0.02
STEP_TAX_P99 = 0.06  # its p99 tax is three times its median's
OPTS = dict(
    segment_blocks=SB,
    task_pages=8,
    plan_due_s=0.6,
    check_timeout_s=0.5,
    sig_wait_s=0.8,
    win_timeout_s=1.5,
    lookup_ttl_s=8.0,
    plan_eta_s=0.1,
    gen_eta_s=0.2,
    win_eta_s=0.03,
    plan_wait_s=0.05,
    max_attempts=3,
    record_events=True,
    precopy_gibps=0.3,
    budget_min_gibps=0.02,
    quota_unit=QUOTA_UNIT,
    precopy_step_s=STEPS_S[0],
    quiet_period_s=0.3,
    quiet_s=0.02,
    tax_every_s=0.3,
    theta_every_s=0.05,
    demand_window_s=0.3,
    theta_min=float(1 << 20),
    gen_egress_bps=3e8,
    gen_egress_burst=float(12 << 20),
    hold_valve=False,  # (the hold valve: its own world below -- these worlds' exposure is tuned without it)
    early_demote=True,  # (off by default in the pool: these worlds run it, I53 ablates it, recover / demote /
    #                     lru check it)
    pull_burst_s=0.0025,
    pull_plan_gap_s=0.0001,
    pull_recheck_s=0.05,
)  # (the planner's pacing, scaled 1/100)
#: ... and the lazy world's: its marks (the pool's), a held request's plan every 5 steps, the held series each 10
LAZY_OPTS = dict(lazy_low=0.10, lazy_band=0.10, lazy_recheck_s=0.05, lazy_series_s=0.1)
#: ... and its keep variant (keep_on_gen): the FA low water at the lazy world's low mark, 32 of LAZY_FA
#: pages, and the early band at a ratio of 7.8 / 19 GiB (13 pages); pure LRU (no small-end
#: demotion, no early demotion)
KEEP_LOW_PAGES, KEEP_BAND_PAGES = 32, 13
#: ... its orphans' chains (`World(orphans=...)`: more than a host arena's free room) and their siblings' turns
ORPHAN_BLOCKS, ORPHAN_TURNS = (40, 60), 40
#: (its backstops off -- the age cap, the per-rank cap: the watermark's own rules, I65-I79; KEEP_CAPS turns them on)
KEEP_OPTS = dict(
    keep_on_gen=True,
    keep_low_water_share=KEEP_LOW_PAGES / LAZY_FA,
    keep_early_band_share=KEEP_BAND_PAGES / LAZY_FA,
    demote_small_tokens=0,
    early_demote=False,
    keep_max_age_s=0.0,
    keep_max_share=0.0,
)
KEEP_CAPS = dict(keep_max_age_s=300.0, keep_max_share=0.7)
FAULTS = dict(
    cancel_ctx=0.05,
    cancel_gen=0.06,
    tx_fail=0.06,
    corrupt=0.15,
    copy_fail=0.05,
    copy_slow=0.05,
    check_slow=0.1,
    nan=0.04,
    nan_win=0.03,
    width=0.03,
    h2d=0.15,
    slow_load=0.18,
    fork=0.25,
    dup=0.15,
    idle=0.12,
    abandon=0.05,
    late_sig=0.25,
    sig_dropped=0.04,
    pull_refused=0.04,
    pull_failed=0.04,
    pull_unsafe=0.02,
    pull_slow=0.04,
    pull_corrupt=0.04,
    late_handoff=0.08,
)
#: The prefills (counted in the world's order) whose every save is dropped -- never signed -- whatever the dice, in
#: the coverage run (World(forced_sig_drops=True)): a writer sig that never comes on every seed (refused_sig_timeout
#: covered however the pool's choices move the dice); the other worlds as they were (their ablations' reach)
FORCED_SIG_DROPS = frozenset(range(30, 400, 30))


class Violation(AssertionError):
    def __init__(self, check: str, detail: str):
        super().__init__(f"[{check}] {detail}")
        self.check = check


# ---------------------------------------------------------------------------------------------------------------
# bytes


def _finite(raw: bytes) -> bytes:
    return bytes(x & 0x7E for x in raw)  # bit 0 clear: never an e4m3 NaN (x & 0x7F == 0x7F)


def true_fa(h: bytes) -> bytes:
    return _finite(hashlib.blake2b(h + b"fa", digest_size=FA_W).digest())


def true_win(key: bytes, page: int) -> bytes:
    raw = hashlib.blake2b(key + bytes([page]) + b"win", digest_size=WIN_W).digest()
    bf16 = bytearray(raw[WIN_E4M3:])
    for i in range(1, len(bf16), 2):
        bf16[i] &= 0x3F  # the exponent is never all ones
    return _finite(raw[:WIN_E4M3]) + bytes(bf16)


def block_ranges(blocks) -> list:
    """A set of blocks as `used` ([[first_block, count], ...], sorted, disjoint)."""
    out = []
    for b in sorted(blocks):
        if out and out[-1][0] + out[-1][1] == b:
            out[-1][1] += 1
        else:
            out.append([b, 1])
    return out


def local_fa(h: bytes) -> bytes:
    """A block as a rank's own GPU tree holds it: another writer's compute of the same tokens -- valid, bitwise
    other than the pool's copy (a recompute in another chunking)."""
    return _finite(hashlib.blake2b(h + b"fa-local", digest_size=FA_W).digest())


def sig(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(bytes(b), digest_size=8).digest(), "little")


def nan_fa(b: bytes) -> int:
    return sum(1 for x in b if x & 0x7F == 0x7F)


def nan_win(b: bytes, bf16_as_e4m3: bool = False):
    e = sum(1 for x in b[:WIN_E4M3] if x & 0x7F == 0x7F)
    tail = b[WIN_E4M3:]
    if bf16_as_e4m3:
        return [["e4m3", e], ["e4m3", sum(1 for x in tail if x & 0x7F == 0x7F)]]
    f = sum(1 for i in range(0, len(tail), 2) if (tail[i] | tail[i + 1] << 8) & 0x7F80 == 0x7F80)
    return [["e4m3", e], ["bf16", f]]


# ---------------------------------------------------------------------------------------------------------------
# the world


class Session:
    __slots__ = ("sid", "chain", "turns", "next_at", "busy", "parent", "probe", "after")

    def __init__(self, sid: int, chain: bytes, turns: int, at: float, parent=None, probe: str = ""):
        self.sid, self.chain, self.turns, self.next_at, self.busy, self.parent = (
            sid,
            chain,
            turns,
            at,
            False,
            parent,
        )
        #: the roomy world's paced sessions: "land" -- the next turn once the end the last one registered landed
        #: whole (its successor supersedes it); "fast" -- at once, every writer sig late (the bind waits for it);
        #: "chase" -- at once, on the other generation rank: it reads its last turn's blocks there, before they
        #: landed, and the two ends often land on one landing (I51); "long" -- a prefill of minutes (I52);
        #: "orphan" -- one turn on generation rank 0, a long chain of its own nobody resumes after, and "sibling" --
        #: forked inside the orphan's blocks at its hand-off, turning at once on rank 1: its ends stand on the
        #: orphan's segments held on rank 0, never on its end (I79's case on every seed: an old held chain whose
        #: segments younger ends use)
        self.probe = probe
        self.after = None  # "land": the request whose end the next turn waits for


class Req:
    """One request as the context and the generation rank see it."""

    def __init__(self, rid: str, sess: Session, chain: bytes, ctx_machine: str):
        self.rid, self.sess, self.chain, self.n = rid, sess, chain, len(chain) // H
        self.cm, self.ctx = ctx_machine, CTX_PEERS[ctx_machine]
        self.max_new = 0  # sent at bind and at the hand-off
        self.decode_steps = 0
        self.fa_write = None  # the bind's fa_write: predicted inclusive, this context rank writes the new blocks
        self.ctx_blocks = set()  # blocks this request's context rank was given to write
        self.gen_blocks = set()  # ... and its generation rank
        self.want = 0
        self.fallback = False
        self.wait_until = 0.0
        self.grants = {}  # gid -> {"pages": [(kind, ident, page)], "sigs": [...], "bad": bool, "ok": None}
        self.loads_pending = 0
        self.bound = False
        self.loaded = {}  # block -> bytes / ("win", page) -> bytes: what the loads brought
        self.signed = set()  # blocks its writer gave its mover to sign (not a dropped save's)
        self.fa = {}
        self.local_k = (
            0  # blocks [0, local_k) served from its rank's own tree, not loaded (`local_reuse`)
        )
        self.local_rolled = False
        self.computed = None  # blocks its context rank computed (set at its prefill)
        self.used = set()  # blocks its loads wrote from the pool (the `used` it reports)
        self.write = None
        self.d2h_pending = 0
        self.win_sign_pending = 0
        self.prefilled = False
        self.cancelled = False
        self.handed = False
        self.drain_after = False
        self.done_ctx = False
        # the generation side
        self.gen = None
        self.gen_dead = False
        self.pages = {}
        self.held = set()
        self.ended = False
        self.end_at = 0.0
        self.planning = False  # a precopy_plan of it is out
        self.more = False  # its last plan left blocks for later
        self.need = (
            set()
        )  # held blocks a hold or a task made needed (the other held ones are unknown)
        self.tasks = {}  # its rank's live tasks: tid -> [first, count, planned | issued | copied]
        self.running = set()  # tasks whose write runs
        self.owe = set()  # tasks retired while their write ran: drained once it ran
        self.owe_lost = []  # lost or gone with writes running: every task of it, drained once none runs
        self.gone = False  # answered gone
        self.plans_seen = {}
        self.alloc = (
            None  # pull_lazy: (FA pages, window pages) its rank gave it, until it is released whole
        )
        self.page_ids = {}  # block -> its page in the generation rank's HBM
        self.generation = 0
        self.pages_heard = False  # an answer to a gen_end that named the pages came back
        self.next_done = (
            False  # its session's next turn may start (once: at its decode's end, or when it ended)
        )
        self.resumed = None  # the end unit its bind resumed
        self.done_gen = False


class World:
    def __init__(
        self,
        seed: int,
        ablate=(),
        steps: int = 2000,
        drain: int = 700,
        sessions: int = 12,
        options=None,
        predict: bool = True,
        roomy: bool = False,
        lazy: bool = False,
        pullers: str = "all",
        segments=None,
        every_source: bool = False,
        device: bool = False,
        pull=None,
        numas=None,
        chase: int = 0,
        long_prefill=(),
        local_reuse: float = 0.0,
        local_field: bool = True,
        forced_sig_drops: bool = False,
        orphans: int = 0,
        unreadable=None,
        lazy_fa: int = LAZY_FA,
        lazy_win: int = LAZY_WIN,
    ):
        """`pull`: pull on every seed (True) or none (False), not on odd seeds only; `numas`: NUMA nodes per machine
        (NUMAS by default); `chase`: sessions of their own whose next turn starts at its last one's decode end, on
        the other generation rank (`Session.probe` "chase"); `long_prefill`: per value a session of its own whose
        turns prefill that many steps more -- their windows written that late, their hand-offs too (probe "long":
        no fault of the context side hits them, so each such turn must register its end); `local_reuse`: the share
        of bound turns that serve a prefix of their grant from their rank's own GPU tree -- bytes of another writer
        (`local_fa`) -- and load only the rest from the pool, the `used` they report (I60's case) --,
        and a quarter of that share of the turns the pool would resume serve all of it so, binding nothing;
        `local_field`: hand-offs carry `local`, what their context rank served itself (False: as before the field);
        `forced_sig_drops`: FORCED_SIG_DROPS; `orphans`: that many "orphan" sessions, each forking a "sibling" at its
        hand-off (`Session.probe`); `unreadable`: (rank, first step, last step) -- that generation rank's HBM cannot
        be read in those steps (a dead NIC path): a load reading it recomputes and reports it in its load_done
        (`unreadable`, TRTLLM_KV_POOL_LOAD_LIVENESS's rows), and no bind may name a quarantined source (I84);
        `lazy_fa` / `lazy_win`: each generation rank's full-attention / window pages in the lazy worlds (LAZY_FA,
        LAZY_WIN)."""
        self.unreadable = unreadable
        self.lazy_fa, self.lazy_win = int(lazy_fa), int(lazy_win)
        self.rng = random.Random(seed)
        self.local_reuse = float(local_reuse)
        self.local_rng = random.Random(
            seed * 7 + 1
        )  # (its own dice: the other faults fall as without it)
        self.local_field = local_field
        self.numas = dict(NUMAS, **(numas or {}))
        self.device = device  # device arenas: each context rank lends its GPU's spare HBM (device_fa), gives it back
        self.seed, self.ablate, self.steps, self.drain = seed, frozenset(ablate), steps, drain
        self.t = 0.0
        self.lazy = (
            lazy  # pull_lazy: finished chains held on their ranks until a rank is short of room
        )
        self.pull = lazy or (
            seed % 2 == 1 if pull is None else bool(pull)
        )  # odd seeds: the movers pull
        #                                                                        from gen HBM
        mode = "pull_lazy" if lazy else "pull" if self.pull else "d2h"
        self.d = kd.Directory(
            FP,
            clock=lambda: self.t,
            wall=lambda: self.t,
            ablate=self.ablate,
            **dict(
                OPTS,
                gen_writeback=mode,
                **{
                    **(LAZY_OPTS if lazy else {}),
                    **({"device_fa": True} if device else {}),
                    **(options or {}),
                },
            ),
        )
        if not predict:  # every unique chain a candidate at its bind (the counter check)
            self.d._predict = lambda *args, **kw: "candidate"
        if self.d._keep_on():
            self.d._keep_take = self._keep_order(
                self.d._keep_take
            )  # (lazy_order as it takes a chain)
        self.d.regions = {WIN: ["e4m3", "bf16"], FA: ["e4m3"]}
        self.segments = dict(
            ROOMY_SEGMENTS
            if roomy
            else LAZY_SEGMENTS
            if lazy
            else PULL_SEGMENTS
            if self.pull
            else SEGMENTS,
            **(segments or {}),
        )
        self.per = {
            m: self.segments[m] // self.numas[m] for m in MACHINES
        }  # segments per NUMA node
        # (device arenas: a context machine's device arena -- its rank's GPU -- after its host nodes, a node's size)
        lent = {m: self.per[m] if device and m in CTX_PEERS else 0 for m in MACHINES}
        self.arena = {
            m: np.zeros((self.segments[m] + lent[m]) * GPS * GW, np.uint8) for m in MACHINES
        }
        self.busy = {m: np.zeros((self.segments[m] + lent[m]) * GPS, np.int32) for m in MACHINES}
        self.unmapped = (
            set()
        )  # device arenas: (machine, location) of device arenas their owners unmapped
        self.revoking = {}  # device arenas: ctx peer -> the device arena it gives back once its writes into it ended
        self.stopped = (
            set()
        )  # device arenas: (machine, location) of device arenas their owners write into no more
        self.ops = {}  # (machine, grain) -> {what: count}: the copies and checks in flight on it
        self.corrupt = {m: set() for m in MACHINES}
        self._q = []  # (t, seq, kind, args): messages and timers, in time order
        self._seq = 0
        self._last = {}  # (src, dst) -> last delivery time (in order per link)
        self.reqs = {}
        self.sessions = []
        self.use = {}
        self.quotas = {}  # (instance, epoch) -> quota_bytes; ("bps", instance, epoch) -> quota_bps
        self.epochs = {}  # rank -> the highest epoch it was answered
        self.reports = {}  # rank -> (step_s, t) of its last plan: the instance step, as the world sees it
        self.hbm = {}  # (rank, page) -> (request, block): what each generation rank's HBM pages hold
        self.hbm_gone = {}  # (rank, page) -> "dir" (released as the directory said) | "lost" (its request was lost)
        self.egress = {}  # rank -> [bytes banked, at]: its GPU's egress as the world counts what bind grants
        self.booked = {}  # grant -> [(rank, bytes)]: its gen reads' bookings (given back when it returns unread)
        self.pulling = {}  # (rid, block) -> the pull task that last wrote it
        self.moved = {}  # rid -> blocks of the segments that moved to it at its hand-off (with their signatures)
        self.paced = {}  # rank -> [bytes banked, at]: its pulls at the instance's budget P, as the world counts them
        self._pid = 0
        self._generation = {}
        self.rate = {}  # rank -> the budget it was answered last (bytes/s): what it writes at, its step model's input
        self.gen_busy = {}  # rank -> when its copy engine is through the copies queued so far
        self.windows = {}  # rank -> the last quiet window it reported
        self.quiet = (
            None  # the instance's quiet schedule [period_s, quiet_s, t0], from the plan answers
        )
        self.pinned = {}  # rid -> the segment rows its binds move at its hand-off (rows, not keys: a row given up
        # under a pin -- its unit void -- may come back under its key as another's)
        self.lost_seen = set()
        self.keep_harmed = {}  # keep_on_gen: an end key -> (its end, the drop): a younger end a keep drop voided
        self.keep_tail = None  # ... (the host LRU's oldest place -- or the chain's, none --, the chain) at a drop
        self.handoff_seen = set()
        self.room_verified = (
            set()
        )  # requests whose window or FA write found no room, nothing to evict or give up (I56)
        # pull_lazy: each rank's pages in use, its admissions waiting, its refusals' need, its last room report; the
        # requests whose gen_end the directory handled (in that order) and the chains it selected
        self.fa_used, self.win_used = [0] * len(GEN_PEERS), [0] * len(GEN_PEERS)
        self.waiting = [deque() for _ in GEN_PEERS]
        self.need = [
            {"fa": [0, 0.0, -1e9], "win": [0, 0.0, -1e9]} for _ in GEN_PEERS
        ]  # [live, decayed, at]
        self.room_sent = [None] * len(GEN_PEERS)
        self.dir_ended = {}  # rid -> the order the directory handled its first gen_end in
        self.selected = set()
        self.pulled = set()  # rids a pull order went out for (their chains began landing)
        self.quarantined = (
            set()
        )  # rids a pull of which could still write (unsafe, slow): a reservation's shortfall
        self.resv_short = (
            set()
        )  # rids whose reservation could not take a failed pre-copy's blocks back (counted)
        self.sel_under = {}  # rank -> (the room report the directory last heard from it, chains selected under it)
        self.left_under = {}  # rank -> (... , chains left on it for younger ends under it: keep_on_gen)
        self.ask_seq = 0
        self.stats = {}
        self.done_now = (
            set()
        )  # the ends that completed on the message in hand (I51's `landed_together`)
        self.loss_in_flight = (
            set()
        )  # rids a readable-whole check took as lost on their rank, the `lost` on its way
        self.demoted_keys = (
            set()
        )  # ends demoted (early_demote), as the events say: their LRU order is earlier
        self.fate = {}  # end key -> how it last went (a void's cause, evicted, superseded): `recover`
        self.recover_q = []  # void events of ends that had demoted the one they continued (checked after the message)
        sys_chain = self._chain(b"sys", SYS_BLOCKS)
        self.sys = sys_chain
        for m in MACHINES:
            self._dir(
                f"mv:{m}",
                {
                    "op": "hello",
                    "seq": 0,
                    "role": "mover",
                    "machine": m,
                    "fingerprint": FP,
                    "export": dict(
                        export(m, self.per[m], GPS, numas=self.numas[m]),
                        writeback=pullers == "all" or (m in CTX_PEERS) == (pullers == "ctx"),
                        pull_parts=bool((options or {}).get("pull_parts")),
                    ),
                },
            )
        for m, peer in CTX_PEERS.items():
            lend = {"export": device_export(m, 0, self.per[m], GPS)} if device else {}
            self._dir(
                peer,
                {
                    "op": "hello",
                    "seq": 0,
                    "role": "ctx",
                    "machine": m,
                    "numa": 0,
                    "fingerprint": FP,
                    **lend,
                },
            )
        self.sourced = []  # per rank: whether its hello names a gen source (pulls and gen reads need one)
        for r, peer in enumerate(GEN_PEERS):
            # (odd seeds of a d2h world: rank 1 never read; pull modes read every rank -- what no mover can read is
            # lost there, no rank writes: test_kv_pool_directory_pull.py)
            sourced = every_source or self.pull or not (r == 1 and seed % 2 == 1)
            source = (
                {
                    "kind": "nixl",
                    "name": peer,
                    "desc": "00",
                    "spans": [],
                    "regions": {str(FA): [[0, FA_W, FA_W]]},
                    "page_bytes": FA_W,
                }
                if sourced
                else None
            )
            self.sourced.append(source is not None)
            self._dir(
                peer,
                {
                    "op": "hello",
                    "seq": 0,
                    "role": "gen",
                    "machine": "g0",
                    "instance": GEN_INSTANCE,
                    "rank": r,
                    "numa": GEN_NUMA[r],
                    "fingerprint": FP,
                    "gen_source": source,
                },
            )
        for _ in range(sessions):
            self._new_session(sys_chain, 0.0)
        for i, kind in enumerate(
            PROBES if roomy else SMALL_PROBES
        ):  # chains of their own: nobody else lands
            self._new_session(b"", (50 + 100 * i) * STEP, probe=kind)  # their rows
        for i in range(chase):  # (turning all along)
            self._new_session(b"", (20 + 30 * i) * STEP, probe="chase").turns = 255
        for i in range(
            orphans
        ):  # (one turn, a chain longer than a host arena's free room; its sibling's ORPHAN_TURNS)
            o = self._new_session(b"", (40 + 120 * i) * STEP, probe="orphan")
            o.chain, o.turns = (
                self._chain(f"s{self.seed}-{o.sid}o".encode(), self.rng.randint(*ORPHAN_BLOCKS)),
                1,
            )
        self.orphaned = set()  # the orphan sessions whose sibling was forked

        self.long_extra = {}  # sid -> the steps its turns' prefills take more (`long_prefill`)
        self.prefills = 0  # (FORCED_SIG_DROPS)
        self.forced_sig_drops = FORCED_SIG_DROPS if forced_sig_drops else frozenset()
        for i, extra in enumerate(long_prefill):
            ls = self._new_session(b"", (10 + 20 * i) * STEP, probe="long")
            ls.turns = 2
            self.long_extra[ls.sid] = int(extra)

    # ---- plumbing ----

    def count(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    def fail(self, check: str, detail: str) -> None:
        raise Violation(check, f"seed {self.seed} t={self.t:.2f} {sorted(self.ablate)}: {detail}")

    def _push(self, t: float, kind: str, *args) -> None:
        self._seq += 1
        heapq.heappush(self._q, (t, self._seq, kind, args))

    def later(self, steps: float, fn, *args) -> None:
        self._push(self.t + steps * STEP, "call", fn, args)

    def send(self, src: str, dst: str, msg: dict, payload: bytes = b"", extra: int = 0) -> None:
        delay = (
            self.rng.randint(0, 2)
            + (self.rng.randint(3, 15) if self.rng.random() < 0.1 else 0)
            + extra
        )
        t = max(self.t + delay * STEP, self._last.get((src, dst), 0.0) + 1e-9)
        self._last[(src, dst)] = t
        self._push(t, "msg", src, dst, msg, payload)

    def _chain(self, name: bytes, n: int, base: bytes = b"") -> bytes:
        out = bytearray(base)
        prev = bytes(out[-H:]) if out else name
        while len(out) < n * H:
            prev = hashlib.blake2b(
                prev + name + len(out).to_bytes(4, "little"), digest_size=16
            ).digest()
            out += prev
        return bytes(out[: n * H])

    def _new_session(self, base: bytes, at: float, parent=None, probe: str = "") -> Session:
        sid = len(self.sessions)
        name = f"s{self.seed}-{sid}".encode()
        chain = self._chain(name, len(base) // H + self.rng.randint(2, 10), base)
        s = Session(sid, chain, self.rng.randint(4, 10), at, parent, probe)
        self.sessions.append(s)
        return s

    # ---- the directory ----

    def _dir(self, src: str, msg: dict, payload: bytes = b"") -> None:
        msg = dict(msg, peer=src)
        op, rid = msg["op"], msg.get("rid")
        r = self.reqs.get(rid)
        tomb = rid in self.d.tombs
        before = None
        if op == "gen_end" and rid not in self.dir_ended:
            self.dir_ended[rid] = self.t
        if op == "handoff":
            self.handoff_seen.add(rid)
            if (
                r is not None and r.sess.probe == "long"
            ):  # (I52) its rows, as the hand-off finds them: the resumed
                walk = self.d._walk(
                    r.chain, r.n
                )  # prefix (and its own, written at the bind when predicted inclusive)
                r.rows_gone = (walk[-1][0].start + walk[-1][1] if walk else 0) < (
                    r.n if r.fa_write else r.hit
                )
            if r is not None and not tomb and rid in self.d.reqs:
                before = self._selective_inputs(msg)
        elif op == "precopy_plan" and msg.get("step_s"):
            self.reports[int(msg["gen"][1])] = (float(msg["step_s"]), self.t)
        task = (
            self.d.tasks.get(int(msg.get("task") or (msg.get("meta") or {}).get("task") or 0))
            if op in ("landed", "win_landed")
            else None
        )
        parts = list(task.parts) if task is not None else []
        keep_pull = (
            task is not None
            and task.kind == "pull"
            and self.d._keep_on()
            and self.d.keep_mark(task.rid) is not None
        )  # keep_on_gen: a demote's landing is no use of its ends
        owners = [
            self.d.units[uid].key
            for o, _ in parts
            if isinstance(o, kd._Seg)
            for uid in o.units
            if uid in self.d.units
        ] + [o.unit.key for o, _ in parts if isinstance(o, kd._Win) and o.unit]
        missed = (
            self._missed() if op == "handoff" and r is not None and r.computed is not None else None
        )
        if (
            op == "load_done"
        ):  # a grant returned unread gives its gen reads' bookings back, as the directory does
            for rank, nbytes in (
                self.booked.pop(int(msg.get("grant") or 0), []) if msg.get("used") == [] else ()
            ):
                self._egress(rank, -nbytes, done_s=0.0)
            self.booked.pop(int(msg.get("grant") or 0), None)
        out = self.d.handle(msg, payload)
        if op == "bind" and self.d._src_q:
            self._check_quarantine(rid, out)
        if missed is not None and self._missed() - missed > r.computed:
            self.fail(
                "misses",
                f"{rid}'s hand-off counted {self._missed() - missed} blocks missed, its context rank "
                f"computed {r.computed} (loaded {r.hit}, local_k {r.local_k}, local "
                f"{msg.get('local', '-')})",
            )
        elif missed is not None:
            self.count("misses_checked")
        if op == "load_done" and isinstance(msg.get("used"), list):
            self._pins_after_load(msg)
        if before is not None:
            self._check_exclusive(rid, before)
        now = self.t
        evicted = {e["key"] for k, e in self.d.events if k == "evict"}
        for key in (
            [] if keep_pull else owners
        ):  # landed and evicted in this one message (the room for the next
            if key in evicted:  # pull): touched first
                self.use[key] = now
        for o, h in (
            [] if keep_pull else parts
        ):  # a part that landed: every unit it is part of was touched (its age
            if isinstance(
                o, kd._Win
            ):  # is its last touch) -- but a keep_on_gen demote's: its ends keep their age
                if o.state == kp.OWNED and o.unit is not None and o.unit.live:
                    self.use[o.unit.key] = now
            elif self.d.segs.get(o.key) is o and o.owner == kp.HOST and o.host is h:
                for uid in o.units:
                    if uid in self.d.units:
                        self.use[self.d.units[uid].key] = now
        if r is not None and not tomb:
            if op == "lookup" or (op == "gen_end" and rid in self.handoff_seen):
                for e in range(1, r.n + 1):
                    u = self.d.by_end.get(r.chain[(e - 1) * H : e * H])
                    if u is not None and u.live and u.end == e:
                        self.use[u.key] = now
            elif op == "bind" and msg.get("hit"):  # a read of the end it resumes
                e = int(msg["hit"])
                u = self.d.by_end.get(r.chain[(e - 1) * H : e * H])
                if u is not None and u.live and u.end == e:
                    self.use[u.key] = now
                    r.resumed = u
            elif op == "load_done" and r.resumed is not None and r.resumed.live:
                self.use[r.resumed.key] = now  # its reads ran
            elif op == "handoff":
                u = self.d.by_end.get(r.chain[(r.n - 1) * H : r.n * H])
                if u is not None and u.live and u.rid == rid:
                    self.use[u.key] = now
        if (
            op == "handoff" and r is not None and r.sess.probe == "long" and r.write is not None
        ):  # (I52) a prefill
            #                                          of minutes that was given a window registers its end
            u = self.d.by_end.get(r.chain[(r.n - 1) * H : r.n * H])
            if not tomb and getattr(r, "rows_gone", False) and (u is None or not u.live):
                self.count(
                    "long_rows_gone"
                )  # rows it registers on went meanwhile (the end it resumed, to the LRU; its
                #                               own, to a turn of its chain handed off later): nothing to register
            elif tomb and r.gen_dead:
                self.count(
                    "long_gen_cancelled"
                )  # its generation rank cancelled it -- a gen-side fault, which may
                #                                   come before the context rank's hand-off: nothing to register
            elif rid in self.room_verified and (u is None or not u.live):
                self.count(
                    "long_no_room_verified"
                )  # its window or rows found no room and nothing to evict or give
                #                                      up there (I56, `_ctx_room`): the one loss I52 allows
            elif tomb or u is None or not u.live or u.end != r.n:
                self.fail(
                    "long",
                    f"{rid}'s prefill ({self.long_extra[r.sess.sid]} steps more) registered no end ("
                    + ("expired before its hand-off" if tomb else f"counts {self._long_counts()}")
                    + ")",
                )
            self.count("long_registered")
        if op in ("handoff", "lost"):
            self.pinned.pop(rid, None)
        if op == "lost":
            self.lost_seen.add(rid)
        self._after(out)

    def _check_quarantine(self, rid: str, out) -> None:
        """I84: a bind answer names no source the directory holds quarantined (`_src_q`, its hold not over) -- the
        directory's own table, so the check stands with I84 ablated (which only stops it being used)."""
        now = self.d.clock()
        for _, m, _ in out:
            if m.get("op") != "bind" or m.get("rid") != rid:
                continue
            for row in m.get("gen_reads") or ():
                q = self.d._src_q.get(("gen", f"{row[2]}/{row[3]}"))
                if q is not None and now < q["until"]:
                    self.fail(
                        "quarantine",
                        f"{rid}'s bind reads blocks {row[0]}+{row[1]} on rank {row[2]}/{row[3]}, "
                        f"quarantined until {q['until']:.2f} (now {now:.2f})",
                    )
            self.count("quarantine_checked")

    def _long_counts(self) -> dict:
        return {
            k: v
            for k, v in self.d.counts.items()
            if "timeout" in k or "expired" in k or "win_" in k
        }

    def _selective_inputs(self, msg: dict):
        """What the selective rule must use at this hand-off, from the world's own view: the instance's threshold,
        the expected decode, and where the chain's registered run ends (the delta starts)."""
        st = self.d._inst.get(GEN_INSTANCE) or {"theta": 0.0}
        fresh = [x for x, t in self.reports.values() if self.t - t <= kd.STEP_FRESH_S]
        expect = int(msg.get("max_new") or 0) * (min(fresh) if fresh else OPTS["precopy_step_s"])
        r = self.reqs[msg["rid"]]
        return st["theta"], expect, self._oracle(r.chain, r.n, r.n)[0], len(self.d.events)

    def _check_exclusive(self, rid: str, before) -> None:
        """The hand-off as the selective rule has it (see `exclusive`, `predicted`, `delta`): what the generation rank
        owns now is the moved segments plus the delta (blocks past the registered run) for an exclusive chain --
        which had the score -- exactly the delta for an inclusive one, nothing for a chain the bind predicted
        inclusive."""
        r = self.reqs[rid]
        theta, expect, run_end, mark = before
        if any(
            k == "void" and e["rid"] == rid and e["cause"] == "room"
            for k, e in self.d.events[mark:]
        ):
            return  # its new end went at once for room (a pull planned in the same message, its room valve)
        moved = {e["key"] for k, e in self.d.events if k == "move" and e["rid"] == rid}
        sel = [e for k, e in self.d.events if k == "selective" and e["rid"] == rid]
        owned = {
            b
            for s in self.d.segs.values()
            if s.owner == kp.GEN and s.rid == rid
            for b in range(s.start, s.start + s.n)
        }
        moved_blocks = {
            b
            for k in moved
            if k in self.d.segs
            for b in range(self.d.segs[k].start, self.d.segs[k].start + self.d.segs[k].n)
        }
        if not sel:
            return
        e = sel[-1]
        delta = set(range(run_end, r.n)) if e["delta"] else set()
        if e["delta"] and e["delta"] != len(delta) * PAGE_BYTES:
            self.fail(
                "delta",
                f"{rid}'s delta is {e['delta']} B; past its registered run end {run_end} are "
                f"{len(delta)} blocks",
            )
        if r.fa_write and (owned or e["exclusive"]):
            self.fail(
                "predicted",
                f"{rid} was predicted inclusive at its bind and its generation rank owns "
                f"{sorted(owned)}",
            )
        if not moved:
            if owned != delta:
                self.fail(
                    "delta",
                    f"{rid} is inclusive ({e['reason']}) and its generation rank owns {sorted(owned)}"
                    f", not its delta {sorted(delta)}",
                )
            return
        private = len(owned) * PAGE_BYTES
        if owned != moved_blocks | delta:
            self.fail(
                "exclusive",
                f"{rid} moved {sorted(moved_blocks)}: its generation rank owns {sorted(owned)}",
            )
        if expect <= 0 or private * expect < theta * (1 - 1e-9):
            self.fail(
                "exclusive",
                f"{rid} moved {private} B with decode {expect:.3f} s, threshold {theta:.0f} B x s",
            )
        self.count("exclusive_chains")

    def _lru_age(self, key: bytes) -> float:
        """An end's place in the pool's LRU as the world sees it: its last use, demote_predecessor_s earlier while it
        is an early-demoted predecessor (the demote / restore events)."""
        return self.use.get(key, -1.0) - (
            self.d.demote_predecessor_s if key in self.demoted_keys else 0.0
        )

    def _unreadable(self, snap) -> str:
        """Why an end, as the supersede event found it (`by_rows`), was not readable whole where it was (empty: it
        was): its window landed on the host, each row host-owned and landed, or held by a generation rank on the pages
        its gen_end named -- the world's HBM holds that request's block there -- and signed by its writer."""
        if snap is None:
            return "no rows"
        if snap["win"] != kp.OWNED:
            return f"window {snap['win']}"
        for start, n, owner, state, signed, cp in snap["rows"]:
            if owner == kp.HOST and state == kp.OWNED:
                continue
            if owner != kp.GEN or cp is None or not signed:
                return (
                    f"row at {start}: {owner} {state}, gen copy {cp is not None}, signed {signed}"
                )
            rank, _, first, pages, rid = cp
            for i, page in enumerate(pages):
                held = self.hbm.get((rank, page))
                if held is None and self.hbm_gone.get((rank, page)) == "lost":
                    self.count(
                        "loss_in_flight"
                    )  # its rank lost the request: the `lost` is on its way (the pool's
                    self.loss_in_flight.add(
                        rid
                    )  # view is a readable copy until then); it must come (end of run)
                    continue
                if held is None or held[0].rid != rid or held[1] != first + i:
                    return (
                        f"block {first + i} is not on rank {rank}'s page {page} (held there: "
                        f"{held[0].rid if held else None} {held[1] if held else None}, released: "
                        f"{self.hbm_gone.get((rank, page))})"
                    )
        return ""

    def _after(self, out) -> None:
        for (m, nu), a in self.d.arenas.items():
            base = self._gi(m, nu, 0, 0)
            busy = np.flatnonzero((a.state == 0) & (self.busy[m][base : base + a.total] > 0))
            if busy.size:
                x = base + int(busy[0])
                self.fail(
                    "freed",
                    f"grain {x} of {m} is on the free list while {self.ops.get((m, x))} still read "
                    "or write it",
                )
        self.done_now = set()
        for kind, e in self.d.events:
            self._event(kind, e)
        self.d.events.clear()
        while (
            self.recover_q
        ):  # (I53) its loss left the end it continued an end again, unless that one went itself
            e = self.recover_q.pop()
            x = self.d.by_end.get(e["early_key"])
            if x is not None and x.live:
                self.count("recovered")
            elif self.fate.get(e["early_key"]) in (None, "superseded_early"):
                self.fail(
                    "recover",
                    f"the end at {e['end']} went before it landed whole ({e['cause']}) and the end it "
                    "continued is gone with it: its next turn has nothing to resume at",
                )
        for dest, m, p in out:
            op = m["op"]
            if "re" in m:
                r = self.reqs.get(m.get("rid"))
                if op == "lookup" and r is not None:
                    self._check_answer(r, m)
                elif op == "bind" and r is not None:
                    if m.get("write"):
                        self._check_handout(
                            m["write"]["machine"], m["write"]["runs"], "a window write"
                        )
                        if m["write"]["numa"] >= DEVICE_LOCATION:
                            self.fail(
                                "device", f"the window write of {r.rid} goes to a device arena"
                            )
                        if m["write"]["machine"] != r.cm:
                            self.fail(
                                "local",
                                f"the window write of {r.rid} on {r.cm} goes to {m['write']['machine']}",
                            )
                    for x in m.get("fa_write") or ():
                        self._check_handout(x[4], x[6], "a predicted-inclusive FA write")
                        if x[5] >= DEVICE_LOCATION:
                            self.count("device_fa_writes")
                        if x[4] != r.cm:
                            self.fail("local", f"the FA write of {r.rid} on {r.cm} goes to {x[4]}")
                        self._written(r, "ctx", range(x[2], x[2] + x[3]))
                    rows = [
                        self.d.segs.get(r.chain[x[0] * H : (x[0] + 1) * H])
                        for x in m.get("reads") or ()
                        if x[4]
                    ]
                    if rows:
                        self.pinned.setdefault(r.rid, []).extend(x for x in rows if x is not None)
                    at = m.get("gen_read_at") or []
                    if m.get("gen_reads") and len(at) != len(m["gen_reads"]):
                        self.fail(
                            "egress",
                            f"{r.rid}'s bind answers {len(m['gen_reads'])} gen reads with "
                            f"{len(at)} schedules",
                        )
                    for row, when in zip(
                        m.get("gen_reads") or (), at
                    ):  # every reader together, scheduled
                        self._egress(row[3], row[1] * PAGE_BYTES, done_s=when[1])
                        self.booked.setdefault(int(m.get("grant") or 0), []).append(
                            (row[3], row[1] * PAGE_BYTES)
                        )
                    blocks = [
                        b
                        for row in m.get("gen_reads") or ()
                        for b in range(row[0], row[0] + row[1])
                    ]
                    if (
                        blocks
                    ):  # every gen read comes with its block's writer signature, checked before use
                        got = kp.unpack_u64(p)[-len(blocks) :]
                        for b, x in zip(blocks, got):
                            if x != sig(true_fa(r.chain[b * H : (b + 1) * H])):
                                self.fail(
                                    "gensig",
                                    f"{r.rid}'s gen read of block {b} carries signature {x:#x}, not "
                                    "its writer's",
                                )
                elif op == "precopy_plan" and m["status"] == "ok":
                    if (
                        self.pull and m["tasks"]
                    ):  # pull modes: no generation rank ever writes, failures or not
                        self.fail(
                            "gen_write",
                            f"{m['rid']}'s rank was planned a pre-copy {m['tasks'][0][:4]} in "
                            f"{self.d.gen_writeback} mode",
                        )
                    for t in m["tasks"]:  # never both: no pre-copy of a block a live pull writes
                        live = [
                            x
                            for b in range(t[2], t[2] + t[3])
                            for x in [self.pulling.get((m["rid"], b))]
                            if x is not None and x in self.d.tasks
                        ]
                        if live:
                            self.fail(
                                "pull",
                                f"{m['rid']}'s rank was planned a pre-copy of blocks pull {live[0]} "
                                "writes",
                            )
                    self._check_quota(dest, m)
                    if (
                        self.lazy
                        and m["tasks"]
                        and r is not None
                        and r.rid not in self.selected
                        and self.sourced[GEN_PEERS.index(dest)]
                    ):
                        self.fail(
                            "lazy_eager",
                            f"{r.rid}'s rank was planned a pre-copy {m['tasks'][0][:4]} before "
                            "its chain was selected: pull_lazy holds it there, the one copy",
                        )
                    if m["tasks"] and r is not None and r.fa_write:
                        self.fail(
                            "predicted",
                            f"{r.rid} was predicted inclusive at its bind and its generation "
                            f"rank got a plan: {m['tasks']}",
                        )
                    for t in m["tasks"]:
                        if r is not None:
                            self._written(r, "gen", range(t[2], t[2] + t[3]))
                            never = [
                                b
                                for b in range(t[2], t[2] + t[3])
                                if b not in r.signed and b not in self.moved.get(r.rid, ())
                            ]
                            if never:
                                self.fail(
                                    "unsigned",
                                    f"pre-copy task {t[0]} of {r.rid} holds blocks {never[:4]} its "
                                    "writer never signed and that did not move to it",
                                )
                        self._check_handout(t[4], t[6], f"pre-copy task {t[0]}")
                        if (t[4], t[5]) != ("g0", GEN_NUMA[GEN_PEERS.index(dest)]):
                            self.fail(
                                "local",
                                f"pre-copy task {t[0]} of {dest} (NUMA {GEN_NUMA[GEN_PEERS.index(dest)]}"
                                f") writes into {t[4]} NUMA {t[5]}",
                            )
            elif (
                op == "drop_ok"
            ):  # the context rank drops its chain -- the pool must hold it, registered
                r = self.reqs.get(m["rid"])
                u = self.d.by_end.get(r.chain[(r.n - 1) * H : r.n * H]) if r is not None else None
                if u is None or not u.live or u.rid != m["rid"]:
                    self.fail(
                        "drop",
                        f"drop_ok to {m['rid']}, whose hand-off registered no end: its context rank's "
                        "copy may be the only one",
                    )
                self.count("drop_ok")
                continue  # (checked here, never delivered: this world's context ranks keep their chains)
            elif op == "pull":
                if self.lazy and m["rid"] not in self.selected:
                    self.fail(
                        "lazy_eager",
                        f"a pull of {m['rid']}, a chain never selected: pull_lazy pulls only a "
                        "short rank's held chains",
                    )
                self.pulled.add(m["rid"])
                if any(run[0] >= DEVICE_LOCATION for page in m["pages"] for run in page):
                    self.fail("device", f"a pull of {m['rid']} lands in a device arena")
                rank, nbytes = int(m["source"]["rank"]), len(m["pages"]) * PAGE_BYTES
                self._egress(rank, nbytes, pull=True)
                self._pace(rank, nbytes)
                r = self.reqs.get(m["rid"])
                first = self._pull_block(m)
                twice = [
                    b
                    for b in range(first, first + len(m["pages"]))
                    if self._pull_live(self.pulling.get((m["rid"], b)), m["task"])
                ]
                if twice:
                    self.fail(
                        "pull",
                        f"a pull of {m['rid']} (task {m['task']}) orders blocks {twice} another pull of "
                        "which is still in flight: one segment pulled twice",
                    )
                for i, x in enumerate(
                    kp.unpack_u64(p)
                ):  # checked against its writer's signatures: it has them
                    b = first + i
                    self.pulling[(m["rid"], b)] = m["task"]
                    if r is not None and x != sig(true_fa(r.chain[b * H : (b + 1) * H])):
                        self.fail(
                            "pull",
                            f"the pull of block {b} of {m['rid']} carries signature {x:#x}, not its "
                            "writer's",
                        )
            self.send("dir", dest, m, p)

    def _egress(
        self, rank: int, nbytes: int, pull: bool = False, done_s: Optional[float] = None
    ) -> None:
        """The gen GPU's egress as the world counts it (its own bucket: OPTS' rate -- the ceiling the directory must
        keep, whatever it is set to -- and the directory's burst), all readers together: a bind's gen read is booked
        -- the bucket may go into debt -- and its row's `done_s` may not come before the bucket covers it; a pull is
        taken only from what is there and leaves at least half of the burst (reads first) -- a tick plan's (with
        pull_plan_on_tick) by the next tick: less what refills until then."""
        rate, burst = OPTS["gen_egress_bps"], self.d.egress.burst
        level, at = self.egress.get(rank, (burst, self.t))
        level = min(burst, level + (self.t - at) * rate)
        if nbytes < 0:  # (a booking given back: into the bucket, at most the burst)
            self.egress[rank] = (min(burst, level - nbytes), self.t)
            return
        if pull:  # (a tick plan, pull_plan_on_tick: what refills before the next tick may pay it -- `_pull_ahead`)
            if level - nbytes < burst / 2 - rate * self.d._pull_ahead - 1e-6:
                self.fail(
                    "egress",
                    f"gen rank {rank}'s pulls exceed {rate:.0f} B/s x the window + {burst / 2:.0f} B "
                    f"(level {level - nbytes:.0f} B after, ahead {self.d._pull_ahead} s)",
                )
        elif done_s is None or done_s < (nbytes - level) / rate - 1e-6:
            self.fail(
                "egress",
                f"gen rank {rank}'s reads exceed {rate:.0f} B/s x the window + {burst:.0f} B: "
                f"{nbytes} B covered by {max(0.0, (nbytes - level) / rate):.6f} s, scheduled done "
                f"{done_s} s",
            )
        self.egress[rank] = (level - nbytes, self.t)

    def _pull_live(self, tid, me: int) -> bool:
        """Task `tid` (the last pull of a block) is another pull still in flight."""
        t = self.d.tasks.get(tid) if tid is not None and tid != me else None
        return t is not None and t.kind == "pull" and t.state == "pulling"

    def _pace(self, rank: int, nbytes: int) -> None:
        """The pull write-back as the budget loop runs it: no pull of a gen GPU in its instance's quiet part (the tax's
        baseline), and its pulls within the instance's budget P x the window + its bucket: max(a pull task, P x
        pull_burst_s) + P x quiet_s -- a burst, and what a quiet part held back."""
        st = self.d._inst[GEN_INSTANCE]
        period, quiet, t0 = self.d._quiet(GEN_INSTANCE)
        if (self.t - t0) % period < quiet:
            self.fail(
                "quiet", f"a pull of gen rank {rank}'s HBM was granted in its instance's quiet part"
            )
        burst = (
            max(float(self.d.pull_task_bytes), st["B"] * self.d.pull_burst_s)
            + st["B"] * self.d.quiet_s
        )
        level, at = self.paced.get(rank, (burst, self.t))
        level = min(burst, level + (self.t - at) * st["B"]) - nbytes
        if level < -1e-6:
            self.fail(
                "pace",
                f"gen rank {rank}'s pulls exceed the budget P {st['B']:.0f} B/s x the window + "
                f"{burst:.0f} B",
            )
        self.paced[rank] = (level, self.t)

    def _written(self, r: Req, side: str, blocks) -> None:
        """No block is written by both sides: what the context rank writes through and what its generation rank
        pre-copies are disjoint."""
        mine, other = (
            (r.ctx_blocks, r.gen_blocks) if side == "ctx" else (r.gen_blocks, r.ctx_blocks)
        )
        both = set(blocks) & other
        if both:
            self.fail(
                "both",
                f"blocks {sorted(both)} of {r.rid} are written by its context and its generation rank",
            )
        mine.update(blocks)

    def _check_quota(self, peer: str, m: dict) -> None:
        """I9 as the directory sees it: one quota_bytes per instance epoch, an epoch a rank holds never goes back,
        one quota_bps per instance."""
        key = (GEN_INSTANCE, m["quota_epoch"])
        if self.quotas.setdefault(key, m["quota_bytes"]) != m["quota_bytes"]:
            self.fail(
                "quota",
                f"epoch {m['quota_epoch']} of {GEN_INSTANCE} answered {m['quota_bytes']} B to {peer} "
                f"and {self.quotas[key]} B before",
            )
        if m["quota_epoch"] < self.epochs.get(peer, 0):
            self.fail(
                "quota", f"{peer} was answered epoch {m['quota_epoch']} after {self.epochs[peer]}"
            )
        self.epochs[peer] = m["quota_epoch"]
        if self.quotas.setdefault(("bps",) + key, m["quota_bps"]) != m["quota_bps"]:
            self.fail(
                "quota",
                f"epoch {m['quota_epoch']} of {GEN_INSTANCE} answered quota_bps {m['quota_bps']} and "
                f"{self.quotas[('bps',) + key]}",
            )

    def _ctx_room(self, e: dict) -> None:
        """(I56) A context rank's window or FA write found no room on its machine: no candidate arena had the grains
        free, no whole end unit (window and FA) was left there to evict -- the write evicts older ends before it
        drops its window or rows --, and with the valve no unit still landing there held landed grains it could have
        given up -- a leaf nobody reads, nothing of it moving or held on its rank for pull_lazy, no end of the
        writer's own chain. Verified, the request's lost end is no I52 violation (`room_verified`)."""
        self.count("ctx_no_room")
        if any(free >= e["need"] for free in e["free"]):
            self.fail(
                "ctxroom",
                f"{e['rid']}'s {e['what']} write found no room though an arena had {max(e['free'])} "
                f"free grains of the {e['need']} it needed",
            )
        if e["evictable"]:
            self.fail(
                "ctxroom",
                f"{e['rid']}'s {e['what']} write found no room while {len(e['evictable'])} whole "
                "end units there were evictable (it evicts them before it drops its window)",
            )
        if not self.d.ctx_write_valve:  # (its option off: nothing it could give up -- verified)
            self.room_verified.add(e["rid"])
            return
        req = self.d.reqs.get(e["rid"])
        keys = {tuple(k) for k in e["arenas"]}
        chain = req.chain if req is not None else b""
        for u in self.d.units.values():
            if (
                not u.live
                or u.kids
                or not u.pending
                or (u.win.host is not None and u.win.host.readers)
            ):
                continue
            if chain and u.end * H <= len(chain) and chain[(u.end - 1) * H : u.end * H] == u.key:
                continue
            own = [x for x in u.path if x.units == {u.uid}]
            if any(x.move_by is not None or (x.host is not None and x.host.readers) for x in own):
                continue
            if self.d.gen_writeback == "pull_lazy" and any(
                x.owner == kp.GEN and self.d._pull_only(x, held=True, unsigned=True) for x in own
            ):
                continue
            hosts = [h for h in [u.win.host] + [x.host for x in own] if h is not None]
            if any(h.inflight == 0 and h.arena.key in keys for h in hosts):
                self.fail(
                    "ctxroom",
                    f"{e['rid']}'s {e['what']} write found no room on {sorted(keys)} while the end "
                    f"at {u.end} (still landing, read by nobody) held landed grains there",
                )
        self.room_verified.add(e["rid"])

    def _missed(self) -> int:
        """The recomputed blocks so far, every reason (other_unsigned is part of other)."""
        return sum(self.d.counts.get(f"miss_{why}", 0) for why in kd.MISS_REASONS)

    def _pins_after_load(self, msg: dict) -> None:
        """(I60) After a load_done that says what its loads wrote: nothing of its grant stays marked or pinned to move
        that the loads did not write -- the pin would hold a host copy to the hand-off for a move that never comes."""
        g = self.d.grants.get(int(msg.get("grant") or 0))
        used = [(a, a + n) for a, n in msg["used"]]
        rows = self.pinned.get(msg.get("rid"))
        if (
            rows and self.d.move_used_only and "I60" not in self.ablate
        ):  # (what will not move is no pin: `pin`)
            self.pinned[msg["rid"]] = [x for x in rows if x.move_by == msg["rid"]]
        if g is None or not self.d.move_used_only or "I14" in self.ablate or "I60" in self.ablate:
            return
        for s, _ in g.moves:
            if s.move_by == g.rid and not any(
                lo <= s.start and s.start + s.n <= hi for lo, hi in used
            ):
                self.fail(
                    "pins",
                    f"{g.rid}'s grant {g.gid} still pins [{s.start}, {s.start + s.n}) to move after a "
                    f"load_done that did not write it (used {msg['used'][:3]})",
                )
        self.count("pins_checked")

    def _sigcopy(self, e: dict) -> None:
        """(I61) A copy the directory hands over -- a move makes the request's copy the one copy -- holds the bytes
        its stored signatures describe: block by block, the request's bytes hash to the segment's signature (I60:
        never a block the request served from its own tree)."""
        r = self.reqs.get(e["rid"])
        s = self.d.segs.get(e["key"])
        if r is None or s is None:
            return
        for i in range(e["n"]):
            b = e["start"] + i
            if not (s.known >> i) & 1 or b not in r.fa:
                continue
            if sig(r.fa[b]) != int.from_bytes(
                s.sigs[i * kp.SIG_BYTES : (i + 1) * kp.SIG_BYTES], "little"
            ):
                self.fail(
                    "sigcopy",
                    f"{e['rid']} took block {b} along ({'gen move' if e.get('gen_move') else 'move'}"
                    f"), its copy other bytes than the pool's signature: it served the block from "
                    f"its own tree (local_k {r.local_k}, used {block_ranges(r.used)[:3]})",
                )
        self.count("sigcopy_checked")

    def _event(self, kind: str, e: dict) -> None:
        if kind == "lazy_select":
            return self._lazy_selected(e)
        if (
            kind == "keep_refused"
        ):  # layer 1: a chain ending on a paused rank is not kept -- selected at its end
            self.selected.add(e["rid"])
            return self.count("keep_refused")
        if kind == "keep_take":
            return self._keep_taken(e)
        if (
            kind == "keep_left"
        ):  # its own parts gone, the rest left for younger ends: it counts for no chain
            rank, rep = int(e["gen"].rsplit("/", 1)[1]), self.d._room.get(e["gen"])
            last = self.left_under.get(rank)
            self.left_under[rank] = (rep, last[1] + 1 if last is not None and last[0] is rep else 1)
            return self.count("keep_left")
        if (
            kind == "void"
            and e["cause"] == "tail_keep_drop"
            and self.keep_tail is not None
            and e["rid"] != self.keep_tail[1]
            and self._lru_age(e["key"]) > self.keep_tail[0]
        ):
            self.keep_harmed[e["key"]] = (
                e["end"],
                self.keep_tail[1],
            )  # (I79's harm, if a next turn misses it)
        if (
            kind == "keep_forced"
        ):  # every candidate tried and an admission still short: the room the rank reported
            rep = self.d._room.get(e["gen"]) or {}
            if rep.get("need_pages", 0) <= rep.get("free_pages", 0):
                self.fail(
                    "forced",
                    f"{e['rid']}'s chain was dropped with the younger ends' segments while its "
                    f"rank's admissions were not short: {rep}",
                )
            self.count("keep_forced")
        if (
            kind == "selective" and e["over"] and e["private"]
        ):  # the hold valve: a rank past its hold budget takes
            if e[
                "exclusive"
            ]:  # no exclusive chain (one with nothing private moves nothing either way)
                self.fail(
                    "hold",
                    f"{e['rid']} went exclusive to gen rank {e['rank']}, which holds past its budget "
                    f"({e['private']} B private)",
                )
            self.count("hold_handoffs")
        if (
            kind == "predict" and e["held"]
        ):  # ... and while some rank is past it, every bind's chain is inclusive
            if e["side"] != "inclusive":
                self.fail(
                    "hold",
                    f"{e['rid']} was bound a candidate while a rank held past its hold budget",
                )
            self.count("hold_binds")
        if (
            kind == "pull_resv_short"
        ):  # a failed pre-copy's blocks came back to a chain whose arena had no room
            self.resv_short.add(e["rid"])
        if (
            kind == "pull_no_room"
            and e["rid"] in self.pulled
            and e["rid"] not in self.quarantined
            and e["rid"] not in self.resv_short
            and not e["oversize"]
        ):  # (a chain larger than every destination
            #                                                             arena goes segment by segment)
            self.fail(
                "halfland",
                f"{e['rid']}'s chain began landing and has no room for blocks [{e['start']}, "
                f"{e['start'] + e['n']}): its landed parts and its held rest wait for each other",
            )
        if kind == "pull_place" and not self.d.pull_near and e["rule"] == "evict":
            room = [o for o in e["others"] if o["room"] >= e["need"]]
            if e["dest"] == e["source"] and (
                e["held_back"] or room
            ):  # the old rule (I41): its source rank's own
                why = (
                    f"{room[0]['arena']} could take it ({room[0]['room']} free and evictable grains of the "
                    f"{e['need']} it needs)"
                    if room
                    else "another machine was only busy"
                )  # machine only when no
                self.fail(
                    "source",
                    f"{e['rid']}'s chain from block {e['start']} landed on {e['source']}, its source "
                    f"rank's machine, though {why}",
                )  # other can take the chain, even by evicting
        elif (
            kind == "pull_place" and not self.d.pull_near
        ):  # (I41) its source rank's own machine only when no
            free = [
                o for o in e["others"] if o["free"] >= e["need"]
            ]  # other has free room for the chain, offered
            if e["dest"] == e["source"] and (
                e["held_back"] or free or e["busy_free"] >= e["need"]
            ):  # or busy
                why = (
                    f"{free[0]['arena']} had {free[0]['free']} free grains of the {e['need']} it needs"
                    if free
                    else "a busy machine had free room for it"
                )
                self.fail(
                    "source",
                    f"{e['rid']}'s chain from block {e['start']} landed on {e['source']}, its source "
                    f"rank's machine, though {why}",
                )
            if e["evicted"] and (
                free or (not e["held_back"] and e["src_free"] >= e["need"])
            ):  # ... and nothing is
                why = (
                    f"{free[0]['arena']}" if free else f"its source machine {e['source']}"
                )  # evicted while an
                self.fail(
                    "source",
                    f"{e['rid']}'s pull evicted {e['evicted']} ends though {why} had free room for "
                    f"its chain ({e['need']} grains)",
                )  # offered machine has free room for it
        if kind == "pull_place":
            self.count("pulls_on_source" if e["dest"] == e["source"] else "pulls_off_source")
        if kind == "ctx_no_room":
            self._ctx_room(e)
        if kind == "lazy_drop" and any(x in e["cause"] for x in ("room", "evicted", "lazy_lag")):
            self.fail(
                "lazy_drop",
                f"{e['rid']}'s held finished chain lost blocks [{e['start']}, "
                f"{e['start'] + e['n']}) for {e['cause']}: never dropped while held",
            )
        if kind == "evict":
            mine = self.use.get(e["key"], -1.0)
            if (
                mine > e["last_use"] + 1e-9
            ):  # its age is its last touch: registration, landing, lookup, bind, ...
                self.fail(
                    "lru",
                    f"evicted the end at {e['end']} as last used at {e['last_use']:.2f}; it was used at "
                    f"{mine:.2f}",
                )
            for (
                x
            ) in self.d.units.values():  # a stranded end (evict_stranded): no live end continues it
                if e["stranded"] and x.live and x.source is not None and x.source.uid == e["uid"]:
                    self.fail(
                        "leaf",
                        f"evicted the end at {e['end']} as stranded, which the end at {x.end} "
                        "continues (not landed yet)",
                    )
            for x in (
                () if e["stranded"] or e["demoted"] or e["superseded"] else self.d.units.values()
            ):  # I17: none
                #  registered (a superseded end kept goes as it would have at its supersede: its successor's rows stay)
                if (
                    x.live and x.end > e["end"]
                ):  # descends from it on its chain (but a stranded or demoted end)
                    seg = next((s for s in x.path if s.start < e["end"] <= s.start + s.n), None)
                    i = e["end"] - 1 - seg.start if seg is not None else -1
                    if seg is not None and seg.hashes[i * H : (i + 1) * H] == e["key"]:
                        self.fail(
                            "leaf",
                            f"evicted the end at {e['end']} while the end at {x.end} descends from it",
                        )
            if (
                not e["superseded"] and e["alts_superseded"]
            ):  # (keep_superseded: kept ones before every live end)
                self.fail(
                    "superseded",
                    f"evicted the live end at {e['end']} while {len(e['alts_superseded'])} "
                    f"superseded ends kept were evictable ({e['how']})",
                )
            mine = self._lru_age(e["key"])
            others = (
                [] if e["superseded"] else [self._lru_age(k) for k in e["alts"]]
            )  # (in every arena the
            if (
                others and mine > min(others) + 1e-9
            ):  # allocation could use: the pool's one LRU, I40; a demoted end
                #                                       first by demote_predecessor_s; a superseded end kept first)
                self.fail(
                    "lru",
                    f"evicted an end last used at {mine:.2f} while one last used at {min(others):.2f} "
                    f"was evictable ({e['how']}, {e['among']} candidate arenas)",
                )
            if e["among"] > 1:
                self.count("evictions_among")
            for rid, rows in self.pinned.items():
                if any(x is y for x in rows for y in e["rows"]):
                    self.fail(
                        "pin", f"evicted a segment {rid} moves at its hand-off, before the hand-off"
                    )
            self.count("evictions")
            self.fate[e["key"]] = "evicted"
            self.demoted_keys.discard(e["key"])
        elif kind == "void":
            if (
                e["cause"] != "superseded"
            ):  # (a supersede's own event names its fate: superseded, or _early)
                self.fate[e["key"]] = e["cause"]
            self.demoted_keys.discard(e["key"])
            if (
                e.get("early_key") is not None
            ):  # it demoted the end it continued and went before it landed whole
                self.recover_q.append(e)
        elif (
            kind == "demote"
        ):  # (early_demote) only once the end that demoted it is readable whole where it is
            why = self._unreadable(e["by_rows"])
            if why:
                self.fail(
                    "demote", f"the end at {e['end']} was demoted for one not readable whole: {why}"
                )
            self.demoted_keys.add(e["key"])
            self.count("demotes")
        elif kind == "restore":
            self.demoted_keys.discard(e["key"])
            self.count("restores")
        elif (
            kind == "anchor_kept"
        ):  # (keep_superseded: a first prompt's end its successor's landing left an LRU end)
            self.demoted_keys.discard(e["key"])
            self.count("anchors_kept")
        elif kind == "complete":
            if e["line"] and e["line"][0][0] in self.done_now:
                self.count(
                    "landed_together"
                )  # it and the end it continued completed on this one message
            self.done_now.add(e["uid"])
            for uid, branch in e["line"]:
                if branch:
                    break  # other ends hang from it: it stays, and so does the line above it
                x = self.d.units.get(uid)
                if (
                    x is not None and x.live and x.superseded is None and x.anchor != 2
                ):  # (keep_superseded: kept as
                    #                 the first eviction, or a first prompt's end kept as an LRU end: neither strands)
                    self.fail(
                        "strand",
                        f"the end at {x.end} stays, neither superseded nor a leaf, though the end at "
                        f"{e['end']} that continued its line landed whole",
                    )
        elif (
            kind == "supersede"
        ):  # (by one that landed whole: its line resumes there; or, I53, not yet)
            self.fate[e["key"]] = "superseded_early" if e["by_pending"] else "superseded"
            self.demoted_keys.discard(e["key"])
            if e["by_pending"]:  # (I53 ablated) only for one readable whole where it is
                why = self._unreadable(e["by_rows"])
                if why:
                    self.fail(
                        "supersede",
                        f"the end at {e['end']} was deleted for one with {e['by_pending']} parts "
                        f"still landing, not readable whole: {why}",
                    )
                self.count("supersedes_early")
            self.count("supersedes")
        elif kind == "move":
            if not e["private"]:
                self.fail("move", f"{e['rid']} moved a segment another end uses too")
            self.moved.setdefault(e["rid"], set()).update(range(e["start"], e["start"] + e["n"]))
            self.count("moves")
            self._sigcopy(e)

    def _lazy_selected(self, e: dict) -> None:
        """pull_lazy: a chain is selected only while its rank is short in a pool group, as the room the directory
        heard says (lazy_eager), and no older held finished chain of that rank is left unselected (lazy_order)."""
        rank, rid = int(e["gen"].rsplit("/", 1)[1]), e["rid"]
        rep = self.d._room.get(e["gen"])
        short = rep is not None and (
            any(
                rep[f"{g}total_pages"] > 0
                and rep[f"{g}free_pages"]
                < (
                    self._keep_marks(rep)[1]
                    if self._keep(g)
                    else max(self.d.lazy_low, rep[f"{g}need_pages"] / rep[f"{g}total_pages"])
                    * rep[f"{g}total_pages"]
                )
                for g in ("", "win_")
            )
            or self._keep("")
            and self._keep_over(rep, e["gen"]) > 0
        )
        if not short:
            self.fail(
                "lazy_eager",
                f"{rid} selected on gen rank {rank} while its room was not short: {rep}",
            )
        last = self.sel_under.get(rank)
        n = last[1] + 1 if last is not None and last[0] is rep else 1
        self.sel_under[rank] = (rep, n)
        want = self._lazy_want(rep, e["gen"])
        spared = self.left_under.get(
            rank
        )  # (keep_on_gen: chains left on the rank for younger ends count for none)
        spared = spared[1] if spared is not None and spared[0] is rep else 0
        if want is not None and n > want + spared:
            self.fail(
                "lazy_count",
                f"{rid} is chain {n} selected on gen rank {rank} under one room report, which "
                f"asks for {want}{f' (and {spared} left for younger ends)' if spared else ''}: "
                f"{rep}",
            )
        mine = (
            None if self.d._keep_on() else self.dir_ended.get(rid)
        )  # (keep_on_gen: by the LRU, `_keep_taken`)
        for q in self.reqs.values():
            if (
                q.gen != GEN_PEERS[rank]
                or q.rid == rid
                or q.rid in self.selected
                or q.rid not in self.dir_ended
            ):
                continue
            if (
                mine is not None
                and self.dir_ended[q.rid] < mine - 1e-9
                and any(x.owner == kp.GEN and x.rid == q.rid for x in self.d.segs.values())
            ):
                self.fail(
                    "lazy_order",
                    f"{rid} selected on gen rank {rank} before the older held chain {q.rid}",
                )
        self.selected.add(rid)

    def _keep_taken(self, e: dict) -> None:
        """keep_on_gen: a chain the watermark took is dropped only when older than the host LRU's oldest end and no
        puller's host arena has free room for it (lruage, I68); the ends a drop voids that are younger than that end
        are remembered (`keep_harmed`) -- their next turn must still resume them (sibling, I79)."""
        if e["demote"]:
            self.count("keep_demotes")
            self.keep_tail = None
            return
        self.count("keep_drops")
        if (
            e["tail"] is not None and e["order"] > e["tail"] + 1e-9
        ):  # (no tail: no host end could give way)
            self.fail(
                "lruage",
                f"{e['rid']}'s held chain was dropped at LRU place {e['order']:.3f}, younger than the "
                f"host's oldest end ({e['tail']:.3f}): it is demoted",
            )
        room = sorted(
            k for k, free in e["free"].items() if free >= e["need"]
        )  # (the free grains as it decided)
        if room:
            self.fail(
                "lruage",
                f"{e['rid']}'s held chain ({e['need']} grains) was dropped though {room} had free "
                f"room for it: {e['free']}",
            )
        self.keep_tail = (
            e["tail"] if e["tail"] is not None else e["order"],
            e["rid"],
        )  # (no tail: younger than
        #                                                                                  the chain itself)

    def _keep_order(self, take):
        """keep_on_gen's lazy_order, as the directory takes a chain (its orders then: a drop's voids change them): no
        held chain of the rank older by the pool's one LRU is left unselected -- but one left on it for younger ends
        (out of the candidates for plan_due_s, I79)."""

        def probe(key, rid, held, sel, freed, tail, now, again=False):
            if not again:
                mine = self.d._chain_order(rid, held)
                left = self.d._keep_left.get(key, {})
                older = [
                    x
                    for x in held
                    if x not in sel and x not in left and self.d._chain_order(x, held) < mine - 1e-9
                ]
                if older:
                    self.fail(
                        "lazy_order", f"{rid} taken on {key} before the older held chains {older}"
                    )
            return take(key, rid, held, sel, freed, tail, now, again)

        return probe

    def _keep_resumed(self, r: Req, resume: int) -> None:
        """I79's harm: a lookup that resumes short of an end a keep drop voided while it was younger than the host
        LRU's oldest -- its turn recomputes what the pool held."""
        for key, (end, by) in list(self.keep_harmed.items()):
            if r.n < end or r.chain[(end - 1) * H : end * H] != key:
                continue
            if resume < end:
                self.fail(
                    "sibling",
                    f"{r.rid}'s lookup resumed at {resume}, not at the end {end} that the drop of "
                    f"{by}'s held chain voided -- a younger end than the host LRU's oldest",
                )
            del self.keep_harmed[key]

    def _keep(self, g: str) -> bool:
        """keep_on_gen's marks rule pool group `g` ("": FA; the window keeps pull_lazy's shares)."""
        return not g and self.d._keep_on()

    def _keep_marks(self, rep: dict):
        """keep_on_gen: a report's FA low water and band top in pages -- the options' shares of its total, the low
        water at least the report's need."""
        low = max(self.d.keep_low_water_share * rep["total_pages"], float(rep["need_pages"]))
        return low, low + self.d.keep_early_band_share * rep["total_pages"]

    def _keep_over(self, rep: dict, key: str) -> float:
        """keep_max_share: the FA pages a rank's room says it keeps past keep_max_share of its pool (<=
        0: under it, or no cap)."""
        if self.d.keep_max_share <= 0 or rep["total_pages"] <= 0:
            return 0.0
        return rep["held_finished_pages"] - self.d.keep_max_share * rep["total_pages"]

    def _lazy_want(self, rep: dict, key: str = ""):
        """The chains a room report asks for, from the report alone: per short group, its high mark's pages over the
        rank's pages per held finished request -- keep_on_gen: and as many as bring it under its keep cap; None when
        it names no held pages (every held chain)."""
        want = 0
        for g in ("", "win_"):
            total, free = rep[f"{g}total_pages"], rep[f"{g}free_pages"]
            if self._keep(g):  # keep_on_gen: back above the low water, or the band's top at most
                low, top = self._keep_marks(rep)
                over = self._keep_over(rep, key) if total > 0 else 0.0
                if total <= 0 or free >= top and over <= 0:
                    continue
                if not rep["held_finished"] or not rep[f"{g}held_finished_pages"]:
                    return None
                per = rep[f"{g}held_finished_pages"] / rep["held_finished"]
                if over > 0:
                    want = max(want, math.ceil(over / per))
                if free < top:
                    want = max(want, math.ceil(((low if free < low else top) - free) / per))
                continue
            low = max(self.d.lazy_low, rep[f"{g}need_pages"] / total) if total > 0 else 0.0
            if total <= 0 or free >= low * total:
                continue
            if not rep["held_finished"] or not rep[f"{g}held_finished_pages"]:
                return None
            per = rep[f"{g}held_finished_pages"] / rep["held_finished"]
            want = max(want, math.ceil((min(1.0, low + self.d.lazy_band) * total - free) / per))
        return want

    def _gi(self, m: str, numa: int, seg: int, off: int) -> int:
        """A grain's index in machine `m`'s arrays: its NUMA nodes one after the other, then its device arena (its
        location 65536 + its GPU)."""
        node = (
            int(numa)
            if int(numa) < DEVICE_LOCATION
            else self.numas[m] + int(numa) - DEVICE_LOCATION
        )
        if (m, int(numa)) in self.unmapped:
            self.fail(
                "revoked", f"grains of {m}'s device arena {numa} in use after its owner unmapped it"
            )
        return (node * self.per[m] + int(seg)) * GPS + int(off)

    def _page_grains(self, m: str, runs, pages: int, gpp: int):
        """Per page, the grain indices of its runs ([numa, segment, offset, count]) in `m`'s arrays."""
        return [
            [self._gi(m, nu, s, o) + i for nu, s, o, n in pg for i in range(n)]
            for pg in kp.split_pages(runs, pages, gpp)
        ]

    def _check_handout(self, machine: str, runs, what: str) -> None:
        for nu, s, o, n in runs:
            for g in range(self._gi(machine, nu, s, o), self._gi(machine, nu, s, o) + n):
                if self.busy[machine][g]:
                    self.fail(
                        "handout",
                        f"{what} got grain {g} of {machine} while {self.ops.get((machine, g))} "
                        "still read or write it",
                    )

    def _oracle(self, chain: bytes, n: int, max_end: int, offered: bool = False):
        """(fa, resume) of `chain` in the tables -- with `offered`, as a lookup offers it: not past a segment whose
        source is quarantined (I84)."""
        d = self.d
        b = fa = resume = 0
        while b < n:
            s = d.segs.get(chain[b * H : (b + 1) * H])
            if s is None or s.start != b:
                break
            if offered and d._src_q and d._seg_quarantined(s):
                break  # (its source quarantined: not offered, I84)
            k = 0
            while (
                k < s.n
                and b + k < n
                and s.hashes[k * H : (k + 1) * H] == chain[(b + k) * H : (b + k + 1) * H]
            ):
                k += 1
            fa = b + k
            if k < s.n:
                break
            u = d.by_end.get(chain[(b + k - 1) * H : (b + k) * H])
            if (
                u is not None
                and u.live
                and u.end == b + k
                and u.win.state != kp.LEAVING
                and b + k <= max_end
            ):
                resume = b + k
            b += k
        return fa, resume

    def _check_answer(self, r: Req, m: dict) -> None:
        if m["status"] != "ok":
            return
        fa, resume = self._oracle(r.chain, r.n, r.n - 1, offered=True)
        if (m["fa"], m["resume"]) != (fa, resume):
            self.fail(
                "answer",
                f"lookup of {r.rid} answered fa {m['fa']} resume {m['resume']}, the tables have fa "
                f"{fa} resume {resume}",
            )

    # ---- the context side ----

    def _start(self, s: Session, dup: str = "") -> None:
        """A turn of session `s`; `dup`: the request id of a retry running at once (its turn's id + "d", fixed when
        the retry was made: the turn may have ended and the next begun by the time it starts)."""
        rid = dup or f"s{s.sid}t{s.turns}"
        r = Req(rid, s, s.chain, self.rng.choice(sorted(CTX_PEERS)))
        r.decode_steps = self.rng.randint(
            4, 60
        )  # one token a step; half run to max_new, the rest stop early
        r.max_new = r.decode_steps * (1 if self.rng.random() < 0.5 else self.rng.randint(2, 4))
        if (
            s.probe == "orphan"
        ):  # a long decode: its sibling's first end stands on its blocks before it is held
            r.decode_steps = self.rng.randint(40, 60)
        if (
            s.probe == "chase"
        ):  # a short decode: its next turn binds while its blocks are still on its rank (and
            r.decode_steps = self.rng.randint(
                2, 8
            )  # few blocks of its own: they land before those it reads there)
        if s.probe:  # a long expected decode: a candidate at its bind (its rank's copies, read where they are)
            r.max_new = r.decode_steps * 4
        self.reqs[rid] = r
        self.count("requests")
        self.send(r.ctx, "dir", {"op": "lookup", "seq": self._ask(), "rid": rid}, r.chain)
        if not dup:
            s.busy = True
            if (
                s.probe != "long" and self.rng.random() < FAULTS["dup"]
            ):  # (a long prefill: no duplicate, no fork --
                self.later(
                    self.rng.randint(0, 4), self._start, s, rid + "d"
                )  # its end must register)
            if s.probe != "long" and self.rng.random() < FAULTS["fork"] and len(self.sessions) < 40:
                for _ in range(self.rng.randint(1, 3)):
                    cut = self.rng.randint(SYS_BLOCKS, max(SYS_BLOCKS, r.n - 1))
                    self._new_session(
                        s.chain[: cut * H], self.t + self.rng.randint(0, 30) * STEP, parent=s
                    )
        if self._roll(r) < FAULTS["cancel_ctx"]:
            self.later(self.rng.randint(1, 25), self._ctx_cancel, r)

    def _roll(self, r: Req) -> float:
        """A fault roll of `r`'s context side: never a fault for a long prefill's turn (it must register its end)."""
        return 1.0 if r.sess.probe == "long" else self.rng.random()

    def _ask(self) -> int:
        self.ask_seq += 1
        return self.ask_seq

    def on_ctx(self, peer: str, m: dict, p: bytes) -> None:
        if (
            m["op"] == "copied" and "re" not in m
        ):  # a landing in its device arena, its writer's read-back
            return self.on_mover(peer, m, p)
        if m["op"] == "revoked":
            return self._unmap(peer, m)
        r = self.reqs.get(m.get("rid"))
        if r is None or r.done_ctx:
            if m["op"] == "bind" and m.get(
                "grant"
            ):  # an answer nobody waits for: give the grant back
                self.send(
                    peer,
                    "dir",
                    {"op": "load_done", "rid": m["rid"], "grant": m["grant"], "used": []},
                )
            return
        op = m["op"]
        if op == "lookup":
            if m["status"] == "gone":
                return self._ctx_done(r)
            if m["status"] != "ok":
                self.fail("protocol", f"lookup of {r.rid}: {m}")
            r.want = m["resume"]
            if self.keep_harmed:
                self._keep_resumed(r, m["resume"])
            if (
                self.local_reuse
                and r.want
                and not r.sess.probe
                and self.local_rng.random() < self.local_reuse / 4
            ):
                r.local_rolled, r.local_k, r.want = (
                    True,
                    r.want,
                    0,
                )  # its rank's tree holds all the pool would serve:
                self.count(
                    "local_full_turns"
                )  # it binds for nothing (loaded 0, granted 0, the latest end)
            r.wait_until = self.t + 0.8
            self._bind(r, 0)
        elif op == "bind":
            self._on_bind(r, m, p)
        elif op == "verified":
            self._on_verified(r, m)

    def _return_target(self, r: Req, task: int) -> None:
        self.count("targets_returned")
        self.send(
            r.ctx,
            "dir",
            {"op": "copied", "rid": r.rid, "tasks": [], "failed": [task], "drained": [task]},
        )

    def _bind(self, r: Req, frm: int) -> None:
        self.send(
            r.ctx,
            "dir",
            {
                "op": "bind",
                "seq": self._ask(),
                "rid": r.rid,
                "hit": r.want,
                "from": frm,
                "win_pages": WIN_PAGES,
                "max_new": r.max_new,
            },
        )

    def _on_bind(self, r: Req, m: dict, p: bytes) -> None:
        if m["status"] in ("gone", "refused"):
            if m["status"] == "refused":
                self.fail("protocol", f"bind of {r.rid}: {m}")
            return self._ctx_done(r)
        if m.get("write") and r.write is None:
            r.write = m["write"]
        elif m.get("write") and m["write"]["task"] != r.write["task"]:
            self._return_target(
                r, m["write"]["task"]
            )  # (ctx_side: this rank writes the one it got first)
        if m.get("fa_write") and r.fa_write is None:
            r.fa_write = m["fa_write"]
        elif m.get("fa_write"):
            known = {t[0] for t in r.fa_write}
            for t in m["fa_write"]:
                if (
                    t[0] not in known
                ):  # (... and the full-attention targets it got first: a later bind's new
                    self._return_target(
                        r, t[0]
                    )  # targets go back, failed and drained -- ctx_side's
                    #                               targets_returned)
        sigs = kp.unpack_u64(p)
        if (
            self.local_reuse and not r.local_rolled and m.get("grant")
        ):  # (once, before its first load)
            r.local_rolled = True
            top = int(m.get("hit") or 0) // SB
            if (
                top and self.local_rng.random() < self.local_reuse
            ):  # its rank's tree holds a prefix: served there --
                r.local_k = SB * (
                    top if self.local_rng.random() < 0.5 else self.local_rng.randint(1, top)
                )  # often
                self.count("local_reuse_turns")  # all it resumes
        if m.get("grant"):
            self._load(r, m, sigs)
        if m["hit"] < r.want:
            r.fallback = True  # the load-failure path: recompute from block 0
            self.count("bind_short")
        if m.get("wait") and not r.fallback:
            first, wait_s = m["wait"][:2]
            if self.t + wait_s < r.wait_until:
                self.later(max(1, int(wait_s / STEP) + 1), self._rebind, r, first)
                return
            r.fallback = True
            self.count("wait_gave_up")
        r.bound = True
        self._maybe_prefill(r)

    def _rebind(self, r: Req, first: int) -> None:
        if not r.cancelled and not r.done_ctx:
            self._bind(r, first)

    def _load(self, r: Req, m: dict, sigs) -> None:
        gid = m["grant"]
        pages = []
        for first, count, machine, _, _, runs in m["reads"]:
            for i, gr in enumerate(self._page_grains(machine, runs, count, FA_GPP)):
                pages.append((("fa", first + i), machine, gr))
        if m.get("win"):
            end, machine, _, npages, runs = m["win"]
            for i, gr in enumerate(self._page_grains(machine, runs, npages, WIN_GPP)):
                pages.append((("win", i), machine, gr))
        for first, count, _, rank, generation, gp in m.get("gen_reads") or ():
            for i in range(
                count
            ):  # from that rank's HBM into this machine's landing pad, checked before use
                pages.append((("fa", first + i), ("gen", rank, generation), gp[str(FA)][i]))
        bad = self._roll(r) < FAULTS["h2d"]
        r.grants[gid] = {"pages": pages, "sigs": sigs, "bad": bad, "ok": None, "left": len(pages)}
        r.loads_pending += 1
        for what, machine, gr in pages:
            if not isinstance(machine, tuple):
                self._hold(machine, gr, 1, f"load {r.rid}")
        slow = (
            self.rng.random() < FAULTS["slow_load"]
        )  # a copy engine busy with other work: the copies queue
        self.later(self.rng.randint(30, 120) if slow else self.rng.randint(1, 4), self._h2d, r, gid)

    def _gen_read(self, r: Req, g: dict, what, rank: int, generation: int, page: int) -> bytes:
        """A gen read: the page must still hold that block of that generation (I16) -- unless its request was lost
        meanwhile (then it holds anything, and the check before use catches it)."""
        held = self.hbm.get((rank, page))
        if held is None:
            if self.hbm_gone.get((rank, page)) == "dir":
                self.fail(
                    "genread",
                    f"{r.rid} reads page {page} of rank {rank} ({what}) its generation rank released "
                    "as the directory said",
                )
            g["bad"] = True
            return b"\xee" * FA_W
        src, b = held
        if (
            src.generation != generation
            or src.chain[b * H : (b + 1) * H] != r.chain[what[1] * H : (what[1] + 1) * H]
        ):
            self.fail(
                "genread",
                f"{r.rid}'s gen read of {what} names page {page} of rank {rank}, which holds "
                f"block {b} of {src.rid} (generation {src.generation}, asked {generation})",
            )
        self.count("gen_reads")
        return src.pages[b]

    def _h2d(self, r: Req, gid: int) -> None:
        g = r.grants[gid]
        if (
            self.unreadable is not None
        ):  # a dead NIC path to that rank: its reads never land, the load recomputes
            rank, lo, hi = self.unreadable
            step = int(round(self.t / STEP))
            dead = sorted(
                what[1]
                for what, machine, _ in g["pages"]
                if isinstance(machine, tuple) and machine[1] == rank and lo <= step < hi
            )
            if dead:
                for what, machine, gr in g["pages"]:
                    if not isinstance(machine, tuple):
                        self._hold(machine, gr, -1, f"load {r.rid}")
                r.loads_pending -= 1
                r.fallback = True  # (the load-failure path: from block 0)
                g["ok"] = True  # (nothing of it is used: no read-back)
                self.count("unreadable_loads")
                self.send(
                    r.ctx,
                    "dir",
                    {
                        "op": "load_done",
                        "rid": r.rid,
                        "grant": gid,
                        "used": [],
                        "unreadable": [
                            ["gen", f"{GEN_INSTANCE}/{rank}", "timeout", block_ranges(set(dead))]
                        ],
                    },
                )
                self._maybe_prefill(r)
                return
        for i, (what, machine, gr) in enumerate(g["pages"]):
            if isinstance(machine, tuple):
                data = bytearray(self._gen_read(r, g, what, machine[1], machine[2], gr))
                if g["bad"] and i == 0:
                    data[0] ^= 0x10
                r.loaded[what] = bytes(data)
                continue
            data = bytearray(
                b"".join(bytes(self.arena[machine][x * GW : (x + 1) * GW]) for x in gr)
            )
            if g["bad"] and i == 0:
                data[0] ^= 0x10
            r.loaded[what] = bytes(data)
            self._hold(machine, gr, -1, f"load {r.rid}")
        r.loads_pending -= 1
        used = (
            set()
            if r.fallback
            else {what[1] for what, _, _ in g["pages"] if what[0] == "fa" and what[1] >= r.local_k}
        )  # (what it served itself it did not load)
        r.used |= used
        self.send(
            r.ctx,
            "dir",
            {"op": "load_done", "rid": r.rid, "grant": gid, "used": block_ranges(used)},
        )
        # the read-back: the loaded pages copied back to the check area, checked by this machine's mover
        datas = [r.loaded[what] for what, _, _ in g["pages"]]
        self.later(self.rng.randint(1, 3), self._mover_readback, r, gid, datas)

    def _mover_readback(self, r: Req, gid: int, datas) -> None:
        g = r.grants[gid]
        bad = [i for i, (dat, want) in enumerate(zip(datas, g["sigs"])) if sig(dat) != want]
        fields = {
            "task": 0,
            "rid": r.rid,
            "version": None,
            "group": FA,
            "pages": len(datas),
            "mover": r.cm,
            "meta": {"grant": gid},
            "ok": not bad,
            "nonfinite": 0,
            "bad_pages": 0,
            "mismatch": bad,
            "mismatch_pages": len(bad),
        }
        self.send(f"mv:{r.cm}", "dir", dict(fields, op="verified"))
        self.send(f"mv:{r.cm}", r.ctx, dict(fields, op="verified"))

    def _on_verified(self, r: Req, m: dict) -> None:
        g = r.grants.get(m["meta"]["grant"])
        if g is None:
            return
        g["ok"] = bool(m["ok"])
        if not g["ok"]:
            if not g["bad"]:
                self.fail(
                    "load",
                    f"the read-back of {r.rid} failed with no injected fault (pages {m['mismatch']})",
                )
            self.count("verify_caught")
            return self._ctx_cancel(r)
        for what, _, _ in g["pages"]:
            want = (
                true_fa(r.chain[what[1] * H : (what[1] + 1) * H])
                if what[0] == "fa"
                else true_win(r.chain[(r.want - 1) * H : r.want * H], what[1])
            )
            if r.loaded[what] != want:
                self.fail(
                    "load",
                    f"{r.rid} loaded {what} that passed its read-back but is not the writer's bytes",
                )
        self._maybe_prefill(r)

    def _maybe_prefill(self, r: Req) -> None:
        if r.prefilled or r.cancelled or not r.bound or r.loads_pending:
            return
        if any(g["ok"] is not True for g in r.grants.values()):
            if any(g["ok"] is False for g in r.grants.values()):
                return
            return  # a read-back is still on its way
        r.prefilled = True
        self.prefills += 1
        forced = (
            self.prefills in self.forced_sig_drops and not r.sess.probe
        )  # (a probe's chain: its own checks)
        hit = 0 if r.fallback else r.want
        r.hit = hit
        own = (
            0 if r.fallback else max(hit, min(r.local_k, r.n))
        )  # loaded, or served from its rank's own tree
        r.computed = r.n - own
        nan = self._roll(r) < FAULTS["nan"] and own < r.n
        for b in range(r.n):
            if (
                b < own and b < r.local_k
            ):  # served from its rank's own tree: its bytes, not the pool's
                r.fa[b] = local_fa(r.chain[b * H : (b + 1) * H])
            elif b < own:
                r.fa[b] = r.loaded[("fa", b)]
            else:
                data = bytearray(true_fa(r.chain[b * H : (b + 1) * H]))
                if nan and b == r.n - 1:
                    data[3] = 0x7F
                r.fa[b] = bytes(data)
        if own < r.n:
            cuts = sorted({own, r.n} | ({self.rng.randint(own, r.n)} if r.n - own > 2 else set()))
            for lo, hi in zip(cuts, cuts[1:]):
                if hi > lo:
                    roll = (
                        self._roll(r) if r.sess.probe != "fast" else FAULTS["sig_dropped"]
                    )  # (fast: late)
                    if (
                        roll < FAULTS["sig_dropped"] or forced
                    ):  # its save was dropped for lack of ring grains: never
                        #                                         signed
                        self.count("sig_dropped")
                        continue
                    r.signed.update(range(lo, hi))
                    late = (
                        self.rng.randint(40, 75)
                        if roll < FAULTS["sig_dropped"] + FAULTS["late_sig"]
                        else 0
                    )
                    self.later(
                        self.rng.randint(1, 3) + late,
                        self._mover_sign_fa,
                        r,
                        lo,
                        [r.fa[b] for b in range(lo, hi)],
                    )
        for t in r.fa_write or ():  # predicted inclusive: this context rank's D2H of the new blocks
            if (
                t[4],
                t[5],
            ) in self.stopped:  # its device arena, given back: it writes there no more -- given up
                self.count("device_writes_given_up")
                self.send(
                    r.ctx,
                    "dir",
                    {
                        "op": "copied",
                        "rid": r.rid,
                        "tasks": [],
                        "failed": [t[0]],
                        "drained": [t[0]],
                    },
                )
                continue
            grs = self._page_grains(t[4], t[6], t[3], FA_GPP)
            for gr in grs:
                self._hold(t[4], gr, 1, f"FA D2H {r.rid}")
            r.d2h_pending += 1
            self.later(
                self.rng.randint(1, 3),
                self._d2h_fa,
                r,
                t,
                grs,
                [r.fa[t[2] + i] for i in range(t[3])],
            )
        if r.write is not None:
            w = r.write
            nanw = self._roll(r) < FAULTS["nan_win"]
            datas = []
            for i in range(w["pages"]):
                data = bytearray(true_win(r.chain[(r.n - 1) * H : r.n * H], i))
                if nanw and i == 0:
                    data[WIN_E4M3 + 1], data[WIN_E4M3] = 0x7F, 0xC0
                datas.append(bytes(data))
            grs = self._page_grains(w["machine"], w["runs"], w["pages"], WIN_GPP)
            for gr in grs:
                self._hold(w["machine"], gr, 1, f"window D2H {r.rid}")
            r.d2h_pending += 1
            self.later(
                self.rng.randint(1, 3) + self.long_extra.get(r.sess.sid, 0),
                self._d2h_win,
                r,
                w,
                grs,
                datas,
            )
        self.later(
            self.rng.randint(2, 6) + self.long_extra.get(r.sess.sid, 0), self._ctx_handoff, r
        )

    def _hold(self, machine: str, gr, delta: int, what: str) -> None:
        self.busy[machine][gr] += delta
        for x in gr:
            ops = self.ops.setdefault((machine, x), {})
            ops[what] = ops.get(what, 0) + delta
            if not ops[what]:
                del ops[what]

    def _write(self, machine: str, gr, data: bytes) -> None:
        for j, x in enumerate(gr):
            self.arena[machine][x * GW : (x + 1) * GW] = np.frombuffer(
                data[j * GW : (j + 1) * GW], np.uint8
            )
            self.corrupt[machine].discard(x)

    def _d2h_fa(self, r: Req, t, grs, datas) -> None:
        for gr, data in zip(grs, datas):
            self._write(t[4], gr, data)
            self._hold(t[4], gr, -1, f"FA D2H {r.rid}")
        r.d2h_pending -= 1
        if r.cancelled:
            self._ctx_maybe_drained(r)
        else:
            self.send(r.ctx, "dir", {"op": "copied", "rid": r.rid, "tasks": [t[0]]})

    def _ctx_maybe_drained(self, r: Req) -> None:
        """A cancelled request's context rank: once none of its writes can land any more, it says so."""
        if r.drain_after and not r.d2h_pending and not r.win_sign_pending:
            r.drain_after = False
            tasks = ([r.write["task"]] if r.write else []) + [t[0] for t in r.fa_write or ()]
            self.send(r.ctx, "dir", {"op": "copied", "rid": r.rid, "tasks": [], "drained": tasks})

    def _d2h_win(self, r: Req, w: dict, grs, datas) -> None:
        for gr, data in zip(grs, datas):
            self._write(w["machine"], gr, data)
            self._hold(w["machine"], gr, -1, f"window D2H {r.rid}")
        r.d2h_pending -= 1
        r.win_sign_pending += 1
        for gr in grs:
            self._hold(w["machine"], gr, 1, f"window signing {r.rid}")
        self.later(self.rng.randint(1, 3), self._mover_sign_win, r, w, grs)

    def _mover_sign_fa(self, r: Req, first: int, datas) -> None:
        bad = [i for i, dat in enumerate(datas) if nan_fa(dat)]
        self.send(
            f"mv:{r.cm}",
            "dir",
            {
                "op": "sig",
                "task": 0,
                "rid": r.rid,
                "version": None,
                "group": FA,
                "pages": len(datas),
                "mover": r.cm,
                "meta": {"first": first},
                "ok": not bad,
                "nonfinite": sum(nan_fa(x) for x in datas),
                "bad_pages": len(bad),
                "regions": [["e4m3", sum(nan_fa(x) for x in datas)]],
                "mismatch_pages": 0,
            },
            kp.pack_u64([sig(x) for x in datas]),
        )

    def _mover_sign_win(self, r: Req, w: dict, grs) -> None:
        m = w["machine"]
        datas = [b"".join(bytes(self.arena[m][x * GW : (x + 1) * GW]) for x in gr) for gr in grs]
        for gr in grs:
            self._hold(m, gr, -1, f"window signing {r.rid}")
        r.win_sign_pending -= 1
        width = self._roll(r) < FAULTS["width"]
        regions = [nan_win(x, width) for x in datas]
        per = [[regions[0][k][0], sum(rg[k][1] for rg in regions)] for k in range(2)]
        nonfinite = sum(c for _, c in per)
        self.send(
            f"mv:{r.cm}",
            "dir",
            {
                "op": "win_landed",
                "task": 0,
                "rid": r.rid,
                "version": None,
                "group": WIN,
                "pages": len(datas),
                "mover": r.cm,
                "meta": {"task": w["task"]},
                "ok": not nonfinite,
                "nonfinite": nonfinite,
                "bad_pages": sum(1 for rg in regions if rg[0][1] + rg[1][1]),
                "regions": per,
                "mismatch_pages": 0,
            },
            kp.pack_u64([sig(x) for x in datas]),
        )
        self._ctx_maybe_drained(r)

    def _ctx_cancel(self, r: Req) -> None:
        if r.cancelled or r.handed or r.done_ctx:
            return
        r.cancelled = True
        drained = not r.d2h_pending and not r.win_sign_pending
        r.drain_after = not drained
        self.count("ctx_cancelled")
        self.send(
            r.ctx,
            "dir",
            {"op": "lost", "rid": r.rid, "why": "cancelled", "side": "ctx", "drained": drained},
        )
        self._ctx_done(r)

    def _ctx_done(self, r: Req) -> None:
        if not r.done_ctx:
            r.done_ctx = True
            if not r.handed:
                r.done_gen = True
                self._session_next(r)

    def _ctx_handoff(self, r: Req) -> None:
        if r.cancelled or r.done_ctx:
            return
        r.handed = True
        rank = (
            self.rng.randrange(len(GEN_PEERS))
            if r.sess.probe not in ("fast", "chase", "orphan", "sibling")
            else int(r.sess.probe == "sibling")
        )  # (rank 0: always a gen source)
        if r.sess.probe == "chase":  # -- a chase session alternates
            rank = r.sess.turns % len(GEN_PEERS)
        if (
            r.sess.probe == "orphan" and r.sess.sid not in self.orphaned
        ):  # its sibling: inside its blocks, soon
            self.orphaned.add(r.sess.sid)
            cut = self.rng.randint(1, r.n - 1)
            self._new_session(
                r.chain[: cut * H], self.t + self.rng.randint(2, 10) * STEP, r.sess, "sibling"
            ).turns = ORPHAN_TURNS
        r.gen = GEN_PEERS[rank]
        # its writer signs every block it computed from signed_from on: above what it loaded and its dropped saves
        signed_from = next(
            b for b in range(r.n, -1, -1) if b == 0 or b - 1 < r.hit or b - 1 not in r.signed
        )
        msg = {
            "op": "handoff",
            "rid": r.rid,
            "gen": [GEN_INSTANCE, rank, f"u-{r.rid}"],
            "blocks": r.n,
            "loaded": r.hit,
            "signed_from": max(r.hit, signed_from),
            "max_new": r.max_new,
            "used": block_ranges(set() if r.fallback else r.used),  # (I60: what its loads wrote)
            "want_drop": True,
        }  # (it would drop its chain once the pool registered it -- `drop`)
        if self.local_field:  # what it served from its own tree: neither loaded nor computed
            msg["local"] = block_ranges(set() if r.fallback else set(range(min(r.local_k, r.n))))
        if self._roll(r) < FAULTS["tx_fail"]:
            # the generation rank never got the KV: it says so at once, the context rank's hand-off is late
            r.gen_dead = True
            r.done_gen = True
            self.count("tx_failed")
            self.send(
                r.gen,
                "dir",
                {"op": "lost", "rid": r.rid, "why": "transfer", "side": "gen", "drained": True},
            )
            self.send(r.ctx, "dir", msg, extra=self.rng.randint(20, 50))
            r.done_ctx = True
            self._session_next(r)
            return
        late = self.rng.randint(15, 60) if self._roll(r) < FAULTS["late_handoff"] else 0
        if late:  # the context rank's link to the directory is slow: a short decode may end first
            self.count("late_handoff")
        self.send(r.ctx, "dir", msg, extra=late)
        r.done_ctx = True
        self._gen_start(r)

    # ---- the generation side ----

    def _gen_start(self, r: Req) -> None:
        r.pages = dict(r.fa)
        r.held = set(
            range(r.n)
        )  # its KV is its own from the hand-off (the context rank's until the transfer)
        if self.lazy:  # its pages first: in both pool groups, or it waits (its need is reported)
            rank = GEN_PEERS.index(r.gen)
            if self.waiting[rank] or not self._admit(rank, r):
                self.waiting[rank].append(r)
                self._refused(rank, r)
                self.count("admission_waits")
                return
        self._gen_begin(r)

    def _admit(self, rank: int, r: Req) -> bool:
        fa, win = r.n + 1, LAZY_WIN_REQ
        if self.lazy_fa - self.fa_used[rank] < fa or self.lazy_win - self.win_used[rank] < win:
            return False
        self.fa_used[rank] += fa
        self.win_used[rank] += win
        r.alloc = (fa, win)
        return True

    def _refused(self, rank: int, r: Req) -> None:
        """An admission refused: per group short of its pages, the free pages it needed in all (keep.py's need)."""
        for g, want, free in (
            ("fa", r.n + 1, self.lazy_fa - self.fa_used[rank]),
            ("win", LAZY_WIN_REQ, self.lazy_win - self.win_used[rank]),
        ):
            if free >= want:
                continue
            need = self.need[rank][g]
            need[0] = max(need[0], want)
            if want >= self._decayed(need):
                need[1], need[2] = want, self.t

    def _decayed(self, need) -> float:
        return need[1] * 0.5 ** ((self.t - need[2]) / LAZY_NEED_HALF_LIFE_S) if need[1] else 0.0

    def _admit_waiting(self) -> None:
        for rank, q in enumerate(self.waiting):
            while q:
                r = q[0]
                if r.gen_dead or r.done_gen:
                    q.popleft()
                elif self._admit(rank, r):
                    q.popleft()
                    self._gen_begin(r)
                else:
                    self._refused(rank, r)
                    break

    def _free_pages(self, r: Req) -> None:
        if r.alloc is not None:
            rank = GEN_PEERS.index(r.gen)
            self.fa_used[rank] -= r.alloc[0]
            self.win_used[rank] -= r.alloc[1]
            r.alloc = None

    def _room_tick(self) -> None:
        """Each rank's `room` (protocol.FIELDS room) when a group's free share or need moved by 1 % of its total, its
        shortness flipped or its number of held finished requests changed, at least every 1 s, never two within
        0.1 s. In the drain every admission needs all: every held chain is pulled (the run ends with nothing held)."""
        drain = self.t >= self.steps * STEP
        step = int(round(self.t / STEP))
        for rank, peer in enumerate(GEN_PEERS):
            if any(a <= step < a + LAZY_ROOM_MUTE_STEPS for a in LAZY_ROOM_MUTE[rank]):
                continue  # its reports held back a while (the cadence goes on after)
            held = [
                r for r in self.reqs.values() if r.gen == peer and r.alloc is not None and r.ended
            ]
            need = {}
            for g, total in (("fa", self.lazy_fa), ("win", self.lazy_win)):
                need[g] = (
                    total
                    if drain
                    else int(max(self.need[rank][g][0], self._decayed(self.need[rank][g])))
                )
            rep = {
                "total_pages": self.lazy_fa,
                "free_pages": self.lazy_fa - self.fa_used[rank],
                "need_pages": need["fa"],
                "held_finished_pages": sum(r.alloc[0] for r in held),
                "win_total_pages": self.lazy_win,
                "win_free_pages": self.lazy_win - self.win_used[rank],
                "win_need_pages": need["win"],
                "win_held_finished_pages": sum(r.alloc[1] for r in held),
                "held_finished": len(held),
            }
            last = self.room_sent[rank]
            if last is not None:
                age, was = self.t - last[0], last[1]
                moved = any(
                    abs(rep[k] - was[k]) >= 0.01 * total
                    for k, total in (
                        ("free_pages", self.lazy_fa),
                        ("need_pages", self.lazy_fa),
                        ("win_free_pages", self.lazy_win),
                        ("win_need_pages", self.lazy_win),
                    )
                )
                flipped = any(
                    (rep[f"{g}free_pages"] < rep[f"{g}need_pages"])
                    != (was[f"{g}free_pages"] < was[f"{g}need_pages"])
                    for g in ("", "win_")
                )
                if age < 0.1 - 1e-9 or (
                    age < 1.0 - 1e-9
                    and not moved
                    and not flipped
                    and rep["held_finished"] == was["held_finished"]
                ):
                    continue
            self.room_sent[rank] = (self.t, rep)
            for g in ("fa", "win"):
                self.need[rank][g][0] = 0  # a refusal counts in full once, then decays
            self.send(peer, "dir", dict(op="room", **rep))

    def _gen_begin(self, r: Req) -> None:
        rank = GEN_PEERS.index(r.gen)
        self._generation[rank] = r.generation = self._generation.get(rank, 0) + 1
        for b in sorted(r.held):
            self._pid += 1
            r.page_ids[b] = self._pid
            self.hbm[(rank, self._pid)] = (r, b)
        steps = r.decode_steps
        lead = self.rng.randint(0, steps)
        r.end_at = self.t + steps * STEP
        self.later(steps - lead, self._gen_plan, r)
        self.later(steps, self._gen_end, r)
        if self.rng.random() < FAULTS["cancel_gen"]:
            self.later(self.rng.randint(0, steps + 20), self._gen_cancel, r)

    def _gen_plan(self, r: Req) -> None:
        if r.gen_dead or r.done_gen or r.planning:
            return
        r.planning = True
        regime = (
            STEPS_S[0] if self.t < self.steps * STEP / 2 else STEPS_S[1]
        )  # a regime shift half way
        rank = GEN_PEERS.index(r.gen)
        rows = self._step_windows(rank, regime)
        rate = self.rate.get(rank, OPTS["precopy_gibps"] * GIB) / GIB
        pooled = {
            "active_p99_s": regime * 1.3 * (1 + STEP_TAX_P99 * rate),
            "quiet_p99_s": regime * 1.3,
            "active_n": 280,
            "quiet_n": 20,
            "windows": 10,
        }  # its p99s over its last 10 windows
        self.send(
            r.gen,
            "dir",
            {
                "op": "precopy_plan",
                "seq": self._ask(),
                "rid": r.rid,
                "gen": [GEN_INSTANCE, rank, f"u-{r.rid}"],
                "pages": 8,
                "step_s": regime * self.rng.uniform(0.98, 1.02),
                "tok_per_step": 1.0,
                "step_windows": rows,
                "pooled": pooled,
            },
        )

    def _step_windows(self, rank: int, base: float):
        """The step model: the quiet windows this rank completed since its last report, its active step median base x
        (1 + STEP_TAX x the budget it writes at in GiB/s), its quiet one base, each within +-0.02 %."""
        if self.quiet is None:
            return []
        period, _, t0 = self.quiet
        done = int((self.t - t0) // period) - 1
        rows = []
        for w in range(self.windows.get(rank, -1) + 1, done + 1):
            rate = self.rate.get(rank, OPTS["precopy_gibps"] * GIB) / GIB
            rows.append(
                [
                    w,
                    base * (1 + STEP_TAX * rate) * (1 + self.rng.uniform(-2e-4, 2e-4)),
                    28,
                    base * (1 + self.rng.uniform(-2e-4, 2e-4)),
                    2,
                ]
            )
        self.windows[rank] = max(done, self.windows.get(rank, -1))
        return rows

    def on_gen(self, peer: str, m: dict, p: bytes) -> None:
        """The generation rank as gen_side.py runs it: a held block is unknown until a gen_end's hold or a task makes
        it needed; a plan with nothing left releases every unknown block; a needed block goes only on a `landed` row
        -- a task-0 give-up, or a row about a live task of the rank (the first one about a task that is not ok
        retires it; a retired task that never reported copied is drained, once its write ran); a request whose
        blocks all went is released once no write of it runs, its tasks never retired reported drained."""
        r = self.reqs.get(m.get("rid"))
        op = m["op"]
        if (
            op == "precopy_plan"
        ):  # the instance's schedule and this rank's budget, whatever the request
            if m.get("quiet"):
                self.quiet = m["quiet"]
            if m.get("quota_bps"):
                self.rate[GEN_PEERS.index(peer)] = m["quota_bps"]
        if r is None or r.gen_dead or r.done_gen:
            if op == "precopy_plan" and m.get("tasks"):  # nobody will copy these
                tids = [t[0] for t in m["tasks"]]
                self.send(
                    peer, "dir", {"op": "copied", "rid": m["rid"], "failed": tids, "drained": tids}
                )
            return
        if op == "precopy_plan":
            r.planning = False
            wait = max(1, int(round(float(m.get("wait_s") or 0.05) / STEP)))
            if m["status"] == "wait":
                self.later(wait, self._gen_plan, r)
            elif m["status"] == "gone":
                self._gen_gone(r)
            else:
                for t in m["tasks"]:
                    r.tasks[t[0]] = [t[2], t[3], "planned"]
                    r.need.update(b for b in range(t[2], t[2] + t[3]) if b in r.held)
                    self._gen_copy(r, t)
                if m["left"]:
                    r.more = True
                    if not m["tasks"]:
                        self.later(wait, self._gen_plan, r)
                else:
                    self._gen_release(
                        r, sorted(r.held - r.need)
                    )  # unknown, in no task: not this rank's to keep
                    if r.need - self._in_task(r):
                        self.later(
                            wait, self._gen_plan, r
                        )  # needed, in no task: asked until a plan covers them
                self._gen_maybe_finish(r)
        elif op == "landed":
            replan = False
            for tid, first, count, ok, retry, *_ in m[
                "tasks"
            ]:  # (a task-0 row's cause: pull, moved, lost)
                if (
                    tid == 0
                ):  # blocks outside any task of the rank: given up (an ok or retry one is stale)
                    if ok or retry:
                        self.count("gen_landed_stale")
                    else:
                        self._gen_release(
                            r, [b for b in range(first, first + count) if b in r.held]
                        )
                    continue
                t = r.tasks.get(tid)
                if t is None:  # not a live task of the rank (retired on the first row about it)
                    self.count("gen_landed_stale")
                    continue
                blocks = [
                    b
                    for b in range(max(first, t[0]), min(first + count, t[0] + t[1]))
                    if b in r.held
                ]
                if ok:
                    if t[2] != "copied":
                        self.count("gen_landed_early")
                        continue
                    self._gen_release(r, blocks)
                    if not any(b in r.held for b in range(t[0], t[0] + t[1])):
                        del r.tasks[tid]
                    continue
                if retry:  # refused: planned again
                    r.need.update(blocks)
                    replan = True
                else:  # given up
                    self._gen_release(r, blocks)
                self._gen_retire(r, tid)
            if replan:
                self._gen_plan(r)
            self._gen_maybe_finish(r)
        elif op == "gen_end":
            r.pages_heard = True
            if m["status"] != "ok":
                return self._gen_gone(r)
            want = {b for first, count in m["hold"] for b in range(first, first + count)} & r.held
            tasked = self._in_task(r)
            self._gen_release(r, sorted(r.held - want - tasked - r.need))
            r.need |= want
            if want - tasked and not r.planning and not r.more:
                self._gen_plan(r)
            self._gen_maybe_finish(r)

    @staticmethod
    def _in_task(r: Req) -> set:
        return {b for first, count, _ in r.tasks.values() for b in range(first, first + count)}

    def _gen_retire(self, r: Req, tid: int) -> None:
        t = r.tasks.pop(tid)
        if t[2] != "copied":  # never reported: drained, once its write ran
            if tid in r.running:
                r.owe.add(tid)
            else:
                self.send(
                    r.gen, "dir", {"op": "copied", "rid": r.rid, "tasks": [], "drained": [tid]}
                )

    def _gen_copy(self, r: Req, t) -> None:
        """A planned task waits in the rank's queue (its copies one after the other at its budget) -- or is given up:
        at once with failed + drained, or by never issuing it (drained once a row retires it or its request goes)."""
        tid = t[0]
        if self.rng.random() < FAULTS["abandon"]:
            self.count("abandoned")
            if self.rng.random() < 0.5:
                del r.tasks[tid]
                self.send(
                    r.gen,
                    "dir",
                    {"op": "copied", "rid": r.rid, "tasks": [], "failed": [tid], "drained": [tid]},
                )
                if not r.planning:
                    self.later(1, self._gen_plan, r)  # its blocks are planned again
            return
        rank = GEN_PEERS.index(r.gen)  # queued behind the rank's other copies, issued at its budget
        start = max(self.t + STEP, self.gen_busy.get(rank, 0.0))
        self.gen_busy[rank] = start + t[3] * PAGE_BYTES / self.rate.get(
            rank, OPTS["precopy_gibps"] * GIB
        )
        self._push(start, "call", self._gen_issue, (r, t))

    def _gen_issue(self, r: Req, t) -> None:
        tid, _, first, count, machine, _, runs = t
        if r.done_gen or r.gen_dead or tid not in r.tasks:
            return  # retired before it was issued (drained then), or its request was released: never issued
        attempt = r.plans_seen.get(first, 0)
        r.plans_seen[first] = attempt + 1
        r.tasks[tid][2] = "issued"
        r.running.add(tid)
        grs = self._page_grains(machine, runs, count, FA_GPP)
        for gr in grs:
            self._hold(machine, gr, 1, f"pre-copy {tid} {r.rid}")
        roll = self.rng.random()
        if roll < FAULTS["copy_fail"]:  # failed at once; its write still runs, later
            self.count("copy_failed")
            del r.tasks[tid]
            self.send(r.gen, "dir", {"op": "copied", "rid": r.rid, "tasks": [], "failed": [tid]})
            self.later(
                self.rng.randint(10, 30), self._gen_copy_run, r, tid, first, machine, grs, "late"
            )
            if not r.planning:
                self.later(1, self._gen_plan, r)
        elif roll < FAULTS["copy_fail"] + FAULTS["copy_slow"]:
            self.count("copy_slow")
            self.later(
                self.rng.randint(70, 100), self._gen_copy_run, r, tid, first, machine, grs, "slow"
            )
        else:
            bad = attempt == 0 and self.rng.random() < FAULTS["corrupt"]
            self.later(
                self.rng.randint(0, 2),
                self._gen_copy_run,
                r,
                tid,
                first,
                machine,
                grs,
                "corrupt" if bad else "ok",
            )

    def _gen_copy_run(self, r: Req, tid: int, first: int, machine: str, grs, how: str) -> None:
        for i, gr in enumerate(grs):
            data = bytearray(r.pages.get(first + i, b"\xee" * FA_W))
            if how == "corrupt" and i == 0:
                data[1] ^= 0x04
            self._write(machine, gr, bytes(data))
            if how == "corrupt" and i == 0:
                self.corrupt[machine].update(gr)
            self._hold(machine, gr, -1, f"pre-copy {tid} {r.rid}")
        r.running.discard(tid)
        t = r.tasks.get(tid)
        if (
            r.gen_dead or r.gone
        ):  # lost or gone: every task of it drained at once when its last copy ran
            if not r.running and r.owe_lost:
                self.send(
                    r.gen, "dir", {"op": "copied", "rid": r.rid, "tasks": [], "drained": r.owe_lost}
                )
                r.owe_lost = []
        elif how == "late" or tid in r.owe:  # a failed copy's, a retired task's write ended
            r.owe.discard(tid)
            self.send(r.gen, "dir", {"op": "copied", "rid": r.rid, "tasks": [], "drained": [tid]})
        elif t is not None and t[2] == "issued":
            t[2] = "copied"
            self.send(r.gen, "dir", {"op": "copied", "rid": r.rid, "tasks": [tid]})
            if r.more and not r.planning and not any(x[2] != "copied" for x in r.tasks.values()):
                r.more = False
                self._gen_plan(r)  # `left` > 0: the next part, now
        self._gen_maybe_finish(r)

    def _gen_release(self, r: Req, blocks, check: bool = True, by_dir: bool = True) -> None:
        if not blocks:
            return
        rank = GEN_PEERS.index(r.gen)
        for b in blocks:
            self.hbm.pop((rank, r.page_ids.get(b)), None)
            self.hbm_gone[(rank, r.page_ids.get(b))] = "dir" if by_dir else "lost"
        if check:
            owners = self._owners(r)
            for b in blocks:
                s = owners.get(b)
                if s is not None and s.owner == kp.GEN and s.rid == r.rid:
                    self.fail(
                        "release",
                        f"{r.rid} released block {b} its generation rank still owns in the "
                        "directory",
                    )
        for b in blocks:
            r.held.discard(b)
            r.need.discard(b)
            r.pages[b] = b"\xee" * FA_W  # another request takes the page at once

    def _owners(self, r: Req):
        out = {}
        b = 0
        while b < r.n:
            s = self.d.segs.get(r.chain[b * H : (b + 1) * H])
            if s is None or s.start != b:
                break
            for i in range(s.n):
                if (
                    b + i < r.n
                    and s.hashes[i * H : (i + 1) * H] == r.chain[(b + i) * H : (b + i + 1) * H]
                ):
                    out[b + i] = s
            b += s.n
        return out

    def _gen_end(self, r: Req) -> None:
        if r.gen_dead or r.done_gen:
            return
        if (
            not r.ended
        ):  # the turn's output is out: the next turn may come while this rank still pre-copies
            self.later(0, self._session_next, r)
        r.ended = True
        msg = {
            "op": "gen_end",
            "seq": self._ask(),
            "rid": r.rid,
            "gen": [GEN_INSTANCE, GEN_PEERS.index(r.gen), f"u-{r.rid}"],
        }
        if (
            not r.pages_heard
        ):  # where its blocks are (-1: not held any more): readable there until they land
            msg.update(
                generation=r.generation,
                pages={str(FA): [r.page_ids[b] if b in r.held else -1 for b in range(r.n)]},
            )
        self.send(r.gen, "dir", msg)

    def _gen_maybe_finish(self, r: Req) -> None:
        """Released once its decode ended, no write of it runs and the pool needs none of its blocks."""
        if not (r.gen_dead or r.done_gen or not r.ended or r.running or r.held):
            self._gen_finish(r)

    def _gen_gone(self, r: Req) -> None:
        """`gone` (a plan's or a gen_end's answer): nothing to keep. The rank retires every task it still has, one
        drained for them all -- at once, or once its last copy of the request ran (as gen_side does)."""
        self._gen_release(r, sorted(r.held), check=False)
        r.gone = True
        if r.running:
            r.owe_lost = sorted(set(r.tasks) | r.running)
        elif r.tasks:
            self.send(
                r.gen,
                "dir",
                {"op": "copied", "rid": r.rid, "tasks": [], "drained": sorted(r.tasks)},
            )
        r.tasks = {}
        self._gen_finish(r)

    def _gen_finish(self, r: Req) -> None:
        """Released (gen_side's `_forget`): its tasks never retired are reported drained; its pages free for the next
        admissions a step or two later (pull_lazy: gen_side releases at its step after the rows)."""
        if not r.done_gen:
            r.done_gen = True
            self.later(LAZY_RELEASE_STEPS, self._free_pages, r)
            if (
                r.tasks
            ):  # never retired (never issued, or copied and never landed): nothing writes now
                self.send(
                    r.gen,
                    "dir",
                    {"op": "copied", "rid": r.rid, "tasks": [], "drained": sorted(r.tasks)},
                )
                self.count("drained_at_forget", len(r.tasks))
            r.tasks = {}
            self._session_next(r)

    def _gen_cancel(self, r: Req) -> None:
        if r.gen_dead or r.done_gen:
            return
        r.gen_dead = True
        self.count("gen_cancelled")
        self._free_pages(r)
        self._gen_release(r, sorted(r.held), check=False, by_dir=False)
        self.send(
            r.gen,
            "dir",
            {
                "op": "lost",
                "rid": r.rid,
                "why": "cancelled",
                "side": "gen",
                "drained": not r.running,
            },
        )
        if r.running:  # its tasks, all of them, drained once no copy of it runs
            r.owe_lost = sorted(set(r.tasks) | r.running)
        r.done_gen = True
        self._session_next(r)

    # ---- movers ----

    def on_mover(self, peer: str, m: dict, p: bytes) -> None:
        if m["op"] == "pull":
            return self._mover_pull(peer, m, kp.unpack_u64(p))
        if m["op"] != "copied":
            return
        machine = m["machine"]
        grs = [
            [self._gi(machine, nu, s, o) + i for nu, s, o, n in pg for i in range(n)]
            for pg in m["pages"]
        ]
        for gr in grs:
            self._hold(machine, gr, 1, f"landing check {m['task']}")
        slow = self.rng.random() < FAULTS["check_slow"]
        if slow:
            self.count("check_slow")
        self.later(
            self.rng.randint(60, 90) if slow else self.rng.randint(1, 3),
            self._mover_land,
            peer,
            m,
            kp.unpack_u64(p),
            grs,
        )

    def _mover_pull(self, peer: str, m: dict, want) -> None:
        """A pull order -- read the blocks from their gen rank's HBM (they must still be held there, I16), write
        them into the reserved grains, check them, answer landed (refused / failed: nothing written; unsafe: the
        write may still come, and does, later; slow: past its deadline)."""
        machine = m["machine"]
        if self.d.peers.get(peer, {}).get("machine") != machine:
            self.fail("local", f"a pull for {machine} went to {peer}")
        grs = [
            [self._gi(machine, nu, s, o) + i for nu, s, o, n in pg for i in range(n)]
            for pg in m["pages"]
        ]
        roll = self.rng.random()
        if (
            roll < FAULTS["pull_refused"] + FAULTS["pull_failed"]
        ):  # not attempted / the read ended: nothing written
            how = "refused" if roll < FAULTS["pull_refused"] else "failed"
            self.count(f"pull_{how}")
            return self.send(peer, "dir", self._pull_answer(m, how, False, [], []))
        for gr in grs:
            self._hold(machine, gr, 1, f"pull {m['task']}")
        if roll < FAULTS["pull_refused"] + FAULTS["pull_failed"] + FAULTS["pull_unsafe"]:
            self.count(
                "pull_unsafe"
            )  # it answers at once; its write still comes, later, with anything in it
            self.quarantined.add(m["rid"])
            self.send(peer, "dir", self._pull_answer(m, "unsafe", False, [], []))
            return self.later(
                self.rng.randint(20, 60),
                self._pull_write,
                peer,
                m,
                want,
                grs,
                [b"\xee" * FA_W] * len(grs),
                False,
            )
        src, r = m["source"], self.reqs.get(m["rid"])
        first = self._pull_block(m)
        g = {"bad": r is None}  # set when its request was lost meanwhile: anything may be read then
        datas = [
            self._gen_read(r, g, ("fa", first + i), int(src["rank"]), int(src["generation"]), page)
            if r is not None
            else b"\xee" * FA_W
            for i, page in enumerate(src["pages"])
        ]
        if (
            datas and self.rng.random() < FAULTS["pull_corrupt"]
        ):  # a bit flipped on the wire: the check catches it
            self.count("pull_corrupt")
            datas[0] = bytes([datas[0][0] ^ 0x10]) + datas[0][1:]
            g["bad"] = True
        slow = roll < sum(
            FAULTS[k] for k in ("pull_refused", "pull_failed", "pull_unsafe", "pull_slow")
        )
        if slow:
            self.count("pull_slow")  # read now, written and answered past its deadline
            self.quarantined.add(m["rid"])
        self.later(
            self.rng.randint(70, 100) if slow else self.rng.randint(1, 4),
            self._pull_write,
            peer,
            m,
            want,
            grs,
            datas,
            True,
            g["bad"],
        )

    def _pull_write(
        self, peer: str, m: dict, want, grs, datas, answer: bool, bad: bool = False
    ) -> None:
        for gr, data in zip(grs, datas):
            self._write(m["machine"], gr, data)
            self._hold(m["machine"], gr, -1, f"pull {m['task']}")
        if answer:
            mismatch = [i for i, (x, w) in enumerate(zip(datas, want)) if sig(x) != w]
            if mismatch and not bad:
                self.fail(
                    "load",
                    f"pull {m['task']} ({m['rid']}) read pages {mismatch} that differ from the "
                    "signatures it carries, with no injected fault",
                )
            self.count("pulls")
            self.send(peer, "dir", self._pull_answer(m, "read", not mismatch, mismatch, datas))
        else:  # an unsafe pull's read ended: its last word, nothing more writes those grains
            self.send(peer, "dir", self._pull_answer(m, "failed", False, [], []))

    def _pull_block(self, m: dict) -> int:
        """The first block of a pull order (its task's)."""
        task = self.d.tasks.get(m["task"]) or self.d.retired.get(m["task"])
        return task.first if task is not None else 0

    @staticmethod
    def _pull_answer(m: dict, how: str, ok: bool, mismatch, datas) -> dict:
        out = {
            "op": "landed",
            "task": m["task"],
            "rid": m["rid"],
            "version": m["version"],
            "group": m["group"],
            "pages": len(m["pages"]),
            "ok": ok,
            "pull": how,
            "mismatch": mismatch[:64],
            "mismatch_pages": len(mismatch),
            "bad": [],
            "bad_pages": 0,
            "nonfinite": sum(nan_fa(x) for x in datas),
            "regions": [["e4m3", 0]],
            "read_s": 0.01,
            "mover": m["machine"],
        }
        if m.get("parts"):  # a verdict per part (a mismatching page fails its own part only)
            rows, off = [], 0
            for first, count in m["parts"]:
                bad = sum(1 for i in mismatch if off <= i < off + count)
                rows.append([first, count, how, ok or (how == "read" and not bad), bad])
                off += count
            out["parts"] = rows
        return out

    def _mover_land(self, peer: str, m: dict, want, grs) -> None:
        machine = m["machine"]
        datas = [
            b"".join(bytes(self.arena[machine][x * GW : (x + 1) * GW]) for x in gr) for gr in grs
        ]
        for gr in grs:
            self._hold(machine, gr, -1, f"landing check {m['task']}")
        got = [sig(x) for x in datas]
        mismatch = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
        for i in mismatch:
            if not set(grs[i]) & self.corrupt[machine]:
                r = self.reqs.get(m["rid"])
                if r is not None and not r.gen_dead:
                    self.fail(
                        "load",
                        f"the landing check of task {m['task']} ({m['rid']}) found page {i} wrong "
                        "with no injected fault",
                    )
        bad = [i for i, x in enumerate(datas) if nan_fa(x)]
        nonfinite = sum(nan_fa(x) for x in datas)
        if mismatch:
            self.count("landing_caught")
        self.send(
            peer,
            "dir",
            {
                "op": "landed",
                "task": m["task"],
                "rid": m["rid"],
                "version": m["version"],
                "group": FA,
                "pages": len(datas),
                "mover": machine,
                "ok": not mismatch and not bad,
                "nonfinite": nonfinite,
                "bad": bad,
                "bad_pages": len(bad),
                "regions": [["e4m3", nonfinite]],
                "mismatch": mismatch[:64],
                "mismatch_pages": len(mismatch),
            },
            kp.pack_u64(got),
        )

    # ---- device arenas given back ----

    def _revoke_tick(self, step: int) -> None:
        """A context rank gives its device arena back (its clean shutdown) at its DEVICE_REVOKE step, once its own
        writes into it ended: `arena_revoke`, then -- at `revoked` -- it unmaps the memory (`_unmap`)."""
        for peer, at in DEVICE_REVOKE.items():
            if step == at:  # it stops writing there; once its writes into it ended it gives it back
                self.revoking[peer] = f"{peer.split(':')[1]}/gpu0"
                self.stopped.add((peer.split(":")[1], DEVICE_LOCATION))
        for peer, aid in list(self.revoking.items()):
            m = aid.split("/")[0]
            lo = self._gi(m, DEVICE_LOCATION, 0, 0)
            if self.busy[m][lo : lo + self.per[m] * GPS].any():
                continue  # one of its writes still runs there
            del self.revoking[peer]
            self.count("revokes")
            self.send(peer, "dir", {"op": "arena_revoke", "seq": self._ask(), "arena_id": aid})

    def _unmap(self, peer: str, m: dict) -> None:
        """`revoked`: the owner unmaps its device arena -- its bytes gone; any later use of its grains is a fault."""
        machine = m["arena_id"].split("/")[0]
        lo = self._gi(machine, DEVICE_LOCATION, 0, 0)
        self.arena[machine][lo * GW : (lo + self.per[machine] * GPS) * GW] = 0xEE
        self.unmapped.add((machine, DEVICE_LOCATION))
        self.count("revoked")

    # ---- sessions ----

    def _session_next(self, r: Req) -> None:
        s = r.sess
        if r.rid.endswith("d") or not s.busy or r.next_done:
            return
        r.next_done = True
        s.busy = False
        s.turns -= 1
        if s.turns <= 0:
            return
        grow = (
            self.rng.randint(2, 8)
            if s.probe not in ("chase", "sibling")
            else self.rng.randint(1, 2)
        )  # (chase,
        #                                                                       sibling: few blocks of their own)
        s.chain = self._chain(
            f"s{self.seed}-{s.sid}".encode() + bytes([s.turns]), len(s.chain) // H + grow, s.chain
        )
        if s.probe == "land":  # once its end landed whole (`_probe_poll`)
            s.next_at, s.after = float("inf"), r
            return
        if s.probe in ("fast", "chase", "sibling"):
            idle = 0
        else:
            idle = (
                self.rng.randint(150, 400)
                if self.rng.random() < FAULTS["idle"]
                else self.rng.randint(0, 40)
            )
        s.next_at = self.t + idle * STEP

    def _probe_poll(self) -> None:
        """A "land" session's next turn: once the end its last turn registered landed whole, or went, or a while."""
        for s in self.sessions:
            r = s.after
            if r is None:
                continue
            u = self.d.by_end.get(r.chain[(r.n - 1) * H : r.n * H])
            if (
                u is None
                or not u.live
                or u.end != r.n
                or not u.pending
                or self.t - r.end_at > PROBE_WAIT * STEP
            ):
                s.next_at, s.after = self.t, None

    # ---- checks ----

    def check(self) -> None:
        d = self.d
        held = {}

        def own(h, what):
            for nu, s, o, n in h.wire():
                for x in range(self._gi(h.machine, nu, s, o), self._gi(h.machine, nu, s, o) + n):
                    if (h.machine, x) in held:
                        self.fail(
                            "owner",
                            f"grain {x} of {h.machine} is held by {what} and {held[(h.machine, x)]}",
                        )
                    held[(h.machine, x)] = what

        def read(h):
            m = h.machine
            return [
                b"".join(bytes(self.arena[m][x * GW : (x + 1) * GW]) for x in gr)
                for gr in self._page_grains(m, h.wire(), h.pages, h.gpp)
            ]

        for s in d.segs.values():
            if s.owner == kp.HOST and s.host is not None:
                own(s.host, f"segment at {s.start}")
                for i, data in enumerate(read(s.host)):
                    if nan_fa(data):
                        self.fail(
                            "finite", f"a host-owned FA page holds {nan_fa(data)} non-finite values"
                        )
                    if data != true_fa(s.hashes[i * H : (i + 1) * H]):
                        self.fail(
                            "bytes",
                            f"block {s.start + i} owned by the host is not the writer's bytes",
                        )
            elif s.owner == kp.GEN:
                r = self.reqs.get(s.rid)
                if r is None or r.rid in self.lost_seen:
                    self.fail(
                        "dangling",
                        f"segment at {s.start} is owned by {s.rid}, whose loss the directory "
                        "processed",
                    )
                if r.gen_dead:
                    continue  # its loss is on its way
                missing = [b for b in range(s.start, s.start + s.n) if b not in r.held]
                if missing and r.gen is not None:
                    self.fail(
                        "dangling",
                        f"segment at {s.start} is owned by {s.rid}, which released blocks "
                        f"{missing}",
                    )
        flying = {
            (a[1], a[2].get("rid")) for _, _, kind, a in self._q if kind == "msg" and a[0] == "dir"
        }
        for r in self.reqs.values():
            if r.gen is None or r.gen_dead or r.done_gen or not r.need or (r.gen, r.rid) in flying:
                continue
            q = d.reqs.get(r.rid)
            if q is None or not q.handed:
                continue  # forgotten (its rank hears gone when it asks), or not handed yet (it holds everything)
            listed = {b for first, count in d._hold(q) for b in range(first, first + count)}
            stale = sorted(r.need - listed)
            if stale:
                self.fail(
                    "hold",
                    f"{r.rid}'s generation rank holds blocks {stale[:8]} as needed, the directory does "
                    "not list them in its hold, and nothing about them is on its way",
                )
        if self.lazy and (
            d.early_demote or not d._keep_on()
        ):  # host windows the LRU cannot take -- ends
            #     hanging from them, neither stranded nor early-demoted -- never past the live leaf ends (a keep world
            #     runs the pure LRU recipe: no early demotion, so windows pin -- its drops take what cannot land)
            live = [u for u in d.units.values() if u.live]
            pinned = sum(
                1
                for u in live
                if u.kids
                and u.win.state == kp.OWNED
                and u.win.host is not None
                and not d._stranded(u)
                and not d._demoted(u)
                and u.superseded is None
            )
            leaves = sum(1 for u in live if not u.kids)
            late = (
                [
                    u.uid
                    for u in live
                    if u.pending
                    and u.source is not None
                    and u.early is None
                    and "I53" not in d.ablate
                    and d._readable_whole(u)
                ]
                if d.early_demote
                else []
            )
            if late:
                self.fail(
                    "demote",
                    f"ends {late[:8]} are readable whole and still landing, their predecessors not "
                    "demoted",
                )
            if pinned > leaves:
                self.fail(
                    "pinned",
                    f"{pinned} host windows pinned under ends that hang from them, {leaves} live leaf "
                    "ends",
                )
            self.stats["pinned_max"] = max(self.stats.get("pinned_max", 0), pinned)
        reach = (
            d.reachability()
        )  # the metrics first: unreachable bytes, stranded windows and FA heads
        if any(reach.values()):
            self.fail("stranded", f"an end left behind part of it: {reach}")
        orphans = d.orphan_bytes()
        if orphans:
            self.fail("orphan", f"{orphans} B of allocated grains have no owner")
        wins = [(u.win, u.key) for u in d.units.values()]
        wins += [
            (q.win, q.chain[(q.n - 1) * H : q.n * H])
            for q in d.reqs.values()
            if q.win is not None and q.win.unit is None
        ]
        for u in d.units.values():
            b = 0
            for s in u.path:
                if d.segs.get(s.key) is not s or s.start != b:
                    self.fail(
                        "closed", f"the end at {u.end} lists a segment at {s.start} that is gone"
                    )
                b += s.n
            if b != u.end or u.win.state == kp.LEAVING:
                self.fail(
                    "closed", f"the end at {u.end} has {b} blocks of path, window {u.win.state}"
                )
        for w, key in wins:
            if w.state == kp.OWNED and w.host is not None:
                own(w.host, f"window at {w.end}")
                for i, data in enumerate(read(w.host)):
                    if sum(c for _, c in nan_win(data)):
                        self.fail(
                            "finite", f"a host-owned window page at {w.end} holds non-finite values"
                        )
                    if data != true_win(key, i):
                        self.fail(
                            "bytes",
                            f"window page {i} at {w.end} owned by the host is not the writer's bytes",
                        )
        for (m, nu), a in d.arenas.items():
            base = self._gi(m, nu, 0, 0)
            held_here = np.flatnonzero(
                (a.state == kd.CODE[kp.G_OWNED]) | (a.state == kd.CODE[kp.G_READ])
            )
            for x in (base + held_here).tolist():
                if (m, x) not in held:
                    self.fail("owner", f"grain {x} of {m} is owned by no object")
        if d.counts.get(
            "bad_message"
        ):  # every message here is well formed: an exception in a handler
            self.fail(
                "answer", f"the directory refused {d.counts['bad_message']} well-formed messages"
            )
        try:
            d.check_invariants()
        except AssertionError as exc:
            self.fail("tables", str(exc))

    # ---- the loop ----

    def run(self) -> "World":
        total = self.steps + self.drain
        for step in range(total):
            self.t = step * STEP
            if self.lazy:
                self._admit_waiting()
                self._room_tick()
            if self.device:
                self._revoke_tick(step)
            if step < self.steps:
                self._probe_poll()
                for s in self.sessions:
                    if not s.busy and s.turns > 0 and s.next_at <= self.t:
                        self._start(s)
            while self._q and self._q[0][0] <= self.t + 1e-12:
                t, _, kind, args = heapq.heappop(self._q)
                if kind == "call":
                    fn, fargs = args
                    fn(*fargs)
                    continue
                src, dst, msg, payload = args
                if dst == "dir":
                    self._dir(src, msg, payload)
                elif dst.startswith("ctx:"):
                    self.on_ctx(dst, msg, payload)
                elif dst.startswith("gen:"):
                    self.on_gen(dst, msg, payload)
                else:
                    self.on_mover(dst, msg, payload)
            self._after(self.d.tick())
            if step % 5 == 0:
                self.check()
        self.check()
        for r in self.reqs.values():
            if r.held and not r.gen_dead:
                q = self.d.reqs.get(r.rid)
                listed = {
                    b
                    for first, count in (self.d._hold(q) if q is not None else ())
                    for b in range(first, first + count)
                }
                extra = sorted(r.held - listed)
                if extra:
                    self.fail(
                        "hold",
                        f"{r.rid}'s generation rank holds blocks {extra[:8]} the directory does not "
                        "list in its hold",
                    )
                self.fail(
                    "hold",
                    f"{r.rid}'s generation rank still holds blocks {sorted(r.held)[:8]} after the drain",
                )
        if "I1" not in self.ablate and self.d.counts.get("owner_overwritten"):
            self.fail(
                "pull",
                f"{self.d.counts['owner_overwritten']} landings overwrote a host copy: a segment landed "
                "twice",
            )
        held = {to: len(hs) for to, hs in self.d.quarantine.items() if hs}
        if held:
            self.fail("quarantine", f"grains still quarantined after the drain: {held}")
        never = sorted(self.loss_in_flight - self.lost_seen)
        if (
            never
        ):  # a readable-whole check took these as lost on their rank: their `lost` must have come
            self.fail(
                "demote", f"losses taken as on their way never reached the directory: {never[:4]}"
            )
        if self.d._resv:
            self.fail(
                "stuck", f"pull reservations left after the drain: {sorted(self.d._resv)[:5]}"
            )
        stuck = [r.rid for r in self.reqs.values() if not r.done_gen]
        if stuck:
            self.fail("stuck", f"{len(stuck)} requests never finished: {stuck[:5]}")
        return self


# ---------------------------------------------------------------------------------------------------------------
# the tests

SEEDS = range(8)
#: what a clean run must have exercised, for every ablation to have something to fail on (late deltas: the bind
#: prediction's counter test below; supersedes and binds waiting for a late sig, rare here: the roomy world's)
COVERAGE = (
    "stale_landed",
    "handoff_after_tomb",
    "quarantined_grains",
    "splits",
    "evicted_local",
    "bind_wait",
    "sig_refused",
    "win_refused",
    "verified_bad",
    "moved_segments",
    "quota_epochs",
    "sel_release_chains",
    "sel_predicted_inclusive_chains",
    "theta_up",
    "theta_down",
    "budget_down",
    "gen_copies",
    "gen_read_blocks",
    "release_held",
    "lost_resume_points",
    "miss_pool_eviction",
    "miss_not_landed",
    "miss_other",
    "refused_sig_timeout",
    "unheld_blocks",
    "drop_ok_withheld",
)
#: what the roomy world must exercise on every seed, at least this often
ROOMY_COVERAGE = {"superseded": 3, "gen_read_wait_sig": 3}
#: and in each gen write-back mode (d2h: even seeds, the ranks' own copies failing and checked; pull: odd ones --
#: where reads rarely wait, pulls keep half the bucket for them -- the pulls')
COVERAGE_MODE = {
    False: (
        "gen_egress_queued",
        "refused_mismatch",
        "failed_copy_failed",
        "failed_copy_timeout",
        "failed_check_timeout",
        "unplanned_tasks",
    ),
    True: (
        "pull_tasks",
        "pull_landed",
        "pull_refused",
        "pull_failed",
        "pull_unsafe",
        "pull_timeout",
        "pull_bad",
        "void_tail_pull_bad",
        "pull_quiet_waits",
    ),
}
#: what the lazy world must exercise on every seed: chains selected whole in shortness episodes -- binding by each
#: group, and by both -- and landed, next turns reading held chains, the ranks' room reports, its pulls' faults
LAZY_COVERAGE = (
    "lazy_pull_chains",
    "lazy_chains_landed",
    "lazy_short_episodes",
    "lazy_pull_binding_fa",
    "lazy_pull_binding_win",
    "lazy_pull_binding_both",
    "lazy_read_blocks",
    "room_reports",
    "pull_landed",
    "pull_refused",
    "pull_failed",
    "pull_bad",
)
#: pull_lazy's invariants, each caught in the lazy world by its own check (the d2h / pull world's are the others)
LAZY_CAUGHT_BY = {
    "I23": "lazy_eager",
    "I24": "release",
    "I25": "lazy_drop",
    "I26": "lazy_order",
    "I30": "lazy_count",
}
#: The tight world of the whole-chain reservation (I31): pull_lazy, only the generation machine's mover landing pulls,
#: into arenas of two segments a NUMA node (a few chains each), 24 sessions, every rank read through a gen source and
#: short while under 35 % free. Placed segment by segment, chains half land there on every seed (halfland); reserved
#: whole, every one lands.
TIGHT = dict(
    lazy=True,
    pullers="gen",
    segments={"g0": 4},
    sessions=24,
    every_source=True,
    options={"lazy_low": 0.35},
)
#: The LRU world of the pool's one LRU and its pull destinations: pull on every seed, every rank read through
#: a gen source, the context machines with two NUMA nodes each, three segments in all -- their windows and the pulls of
#: both choose among several arenas, the generation machine the pulls' source (last). Evicted by weight and key (I40
#: ablated), an arena's younger ends go while another's older ones are evictable (lru); destinations by free grains
#: (I41 ablated), chains land on their source machine though another could take them (source).
LRU = dict(
    pull=True,
    every_source=True,
    numas={"c0": 2, "c1": 2},
    segments={"c0": 3, "c1": 3},
    options={"gen_move": False},
)  # (its exposure tuned without gen moves: the random worlds have them)
#: ... and its I40 ablation's: 40 sessions, every option the default (gen moves too). With 12, the I40 ablation shows
#: on 6-7 of 8 seeds only since pulls take the generation machine's free room before any eviction (pull_source_rule
#: room: fewer evictions choose among arenas), also under the old rule and the old pacing; with 32 on all 8 -- 7 since
#: the move bridge (a taken chain read from its old rank: fewer recomputes, fewer evictions to choose), 8 again with
#: 36 or 40. That is no weaker coverage: the `lru` check depends on neither, and the LRU world and the I41 ablation
#: (8 of 8) run with 12.
LRU_I40 = dict(LRU, sessions=40, options={})
#: The chase world (I51): 10 sessions of their own, each turn at once on the other rank, reading its last turn's
#: blocks there; pre-copies slow (d2h): an end and the one it continued often complete on one landing (2-9 times a
#: seed)
CHASE = dict(
    roomy=True,
    every_source=True,
    chase=10,
    pull=False,
    options={"precopy_gibps": 0.1, "early_demote": False},
)  # (I51: ends that land whole first)
#: The long-prefill world (I52): two sessions of their own whose prefills take 6.5 and 10 s here -- 130 and 200 s at
#: the pool's 30 s win_timeout_s and 120 s lookup_ttl_s (this world's 1.5 and 8 s, x20 and x15) --, their windows
#: written that late; roomy (their windows always have room)
LONG = dict(roomy=True, long_prefill=(650, 1000))
#: ... with every chain's first pulls deferred from its hand-off (pull_plan_hand_tasks 0): chains land later, so a
#: context machine's arena fills with units still landing (on seed 5,
#: s18t1's FA write found 0 free, 0 evictable grains there)
LONG_DEFER = dict(LONG, options={"pull_plan_hand_tasks": 0, "ctx_write_valve": True})
#: The context ranks' write valve (I56, `ctx_write_valve`: off in the pool by default, so off in the other worlds --
#: it changes which units go for room, and with it their exposure): its own arms
CTX_VALVE = {"ctx_write_valve": True}


@pytest.mark.parametrize("seed", SEEDS)
def test_randomized_world_keeps_every_invariant(seed):
    w = World(seed, forced_sig_drops=True).run()
    missing = [k for k in COVERAGE + COVERAGE_MODE[w.pull] if not w.d.counts.get(k)]
    assert not missing, f"seed {seed} did not exercise {missing}: {w.d.counts} {w.stats}"
    assert w.stats.get("evictions", 0) and w.stats.get("supersedes", 0) and w.stats.get("moves", 0)
    assert w.stats.get("exclusive_chains", 0) and w.stats.get("drop_ok", 0)
    budget = w.d._inst[GEN_INSTANCE]["B"]  # B (d2h) or P (pull): the step model is the same
    assert STEP_TAX * budget / GIB <= kd.TAX_HIGH + 1e-9, (
        f"seed {seed}: the budget ended at {budget / GIB:.3f} GiB/s"
    )
    assert (
        STEP_TAX_P99 * budget / GIB <= kd.TAX_P99_HIGH + 1e-9
        and w.d._inst[GEN_INSTANCE]["tax_p99"] is not None
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_a_roomy_world_supersedes_ends_and_waits_for_late_sigs(seed):
    """Arenas four times the size, 8 sessions, and four paced ones (two turning once their last end landed whole, two
    turning at once with every writer sig late): most ends register and the next turn resumes them. Every check
    holds, and each seed supersedes ends (a turn's end landed whole replaces the one it continued) and makes binds
    wait for a writer's late sig on a rank's copy a few times each."""
    w = World(seed, roomy=True, sessions=8).run()
    short = {k: w.d.counts.get(k, 0) for k, n in ROOMY_COVERAGE.items() if w.d.counts.get(k, 0) < n}
    assert not short, f"seed {seed} exercised {short} only: {w.d.counts}"


def test_without_the_bind_prediction_a_tight_budget_makes_late_deltas():
    """The counter check (not an invariant): with every unique chain a candidate at its bind and a tight budget, the
    threshold rises between some binds and their hand-offs on every seed, and those chains' deltas become the
    generation ranks' (sel_late_delta)."""
    for seed in SEEDS:
        w = World(seed, options={"precopy_gibps": 0.05}, predict=False).run()
        assert w.d.counts.get("sel_late_delta_chains", 0) > 0, f"seed {seed}: {w.d.counts}"
        assert not w.d.counts.get("sel_predicted_inclusive_chains")


@pytest.mark.parametrize("seed", SEEDS)
def test_a_world_without_the_egress_booking_waits_within_the_egress(seed):
    """egress_book False (TRTLLM_KV_POOL_EGRESS_BOOK=0): a gen read the bucket cannot cover is
    answered wait (egress) -- every check holds (egress: each read granted within rate x window + burst at once, done_s
    0), and d2h seeds wait for the egress."""
    w = World(seed, forced_sig_drops=True, options={"egress_book": False}).run()
    assert not w.d.counts.get("gen_egress_booked_bytes")
    if not w.pull:
        assert w.d.counts.get("gen_egress_waits") and w.d.counts.get("bind_wait_gen_egress"), (
            w.d.counts
        )


def test_without_the_egress_limit_a_gen_gpu_is_read_past_its_rate():
    """The egress check sees the limit: the directory without it (gen_egress_bps 0) lets the readers of a gen GPU pull
    more than rate x window + burst on every seed."""
    for seed in SEEDS:
        with pytest.raises(Violation, match=r"\[egress\]"):
            World(seed, options={"gen_egress_bps": 0}).run()


@pytest.mark.parametrize("kind", ["pull", "lazy_m4"])
def test_a_world_with_the_move_bridge_keeps_every_invariant(kind):
    """move_bridge (TRTLLM_KV_POOL_MOVE_BRIDGE=1; off by default): a chain a load takes along stays readable from its
    old rank until the new copy is -- gen moves (pull) and load-is-move (pull_lazy, M4): every check holds on every
    seed (genread: a bridge's pages hold their blocks until its release; hold, release, dangling, orphan), and
    bridges are made, read and ended."""
    made = reads = 0
    for seed in SEEDS:
        world = dict(pull=True) if kind == "pull" else dict(lazy=True)
        opts = (
            {"move_bridge": True} if kind == "pull" else {"move_bridge": True, "load_is_move": True}
        )
        w = World(seed, options=opts, **world).run()
        made += w.d.counts.get("dup_move_bridges", 0)
        reads += w.d.counts.get("dup_move_bridge_reads", 0)
        assert not w.d._bridges or all(k in w.d.segs for k in w.d._bridges)
    print(f"\n[move bridge] {kind}: {made} bridges, {reads} reads of them on {len(SEEDS)} seeds")
    assert made > 0


#: keep_superseded's worlds: the random one, the roomy one (supersedes on every seed), the chase world (ends landing
#: together, up the line), the lazy world (held chains, the host tail) and the LRU world (evictions among arenas)
SUPERSEDED_WORLDS = {
    "world": dict(forced_sig_drops=True),
    "roomy": dict(roomy=True, sessions=8),
    "chase": CHASE,
    "lazy": dict(lazy=True),
    "lru": LRU,
}


def _superseded_world(kind: str, seed: int) -> "World":
    world = dict(SUPERSEDED_WORLDS[kind])
    world["options"] = dict(world.get("options") or {}, keep_superseded=True)
    return World(seed, **world)


@pytest.mark.parametrize("kind", sorted(SUPERSEDED_WORLDS))
def test_a_world_keeping_superseded_ends_keeps_every_invariant(kind):
    """keep_superseded (TRTLLM_KV_POOL_KEEP_SUPERSEDED=1; off by default): an end a successor that landed whole
    supersedes stays as the pool's lowest-priority unit -- but a first prompt's end (anchor) stays an LRU end. Every
    check holds on every seed -- no live end evicted while a kept one was evictable (superseded), strand and pin as
    they were (a kept end is neither; an anchor kept is stranded, the LRU's at its own age), the kept ends' books
    (tables) --, both kinds are kept, no anchor is ever a tenant, and the roomy and chase worlds resume at kept ends
    (superseded_hits, anchor_kept_hits)."""
    got = {
        k: 0
        for k in (
            "superseded_kept",
            "superseded_evicted",
            "superseded_hits",
            "superseded_forked",
            "anchor_kept",
            "anchor_kept_hits",
            "anchor_hits",
        )
    }
    for seed in SEEDS:
        w = _superseded_world(kind, seed).run()
        for k in got:
            got[k] += w.d.counts.get(k, 0)
        w.d.check_invariants()
        assert not any(u.anchor and u.superseded is not None for u in w.d.units.values())
    print(f"\n[keep superseded] {kind}: {got} on {len(SEEDS)} seeds")
    assert got["superseded_kept"] > 0 and got["anchor_kept"] > 0, got
    if kind in ("roomy", "chase"):
        assert got["superseded_hits"] + got["anchor_kept_hits"] > 0, got


@pytest.mark.parametrize("keep", [False, True])
def test_a_world_names_why_its_lookups_found_no_end(keep):
    """no_end_why (TRTLLM_KV_POOL_NO_END_WHY=1) in the roomy world, every seed: each lookup answer names a cause
    exactly when it found rows owned past its resume point (fa > resume; an end there past the client's max_end aside),
    the causes counted add up to the answers that named one; with keep_superseded off, superseded ends are named, on,
    lookups resume from kept ones instead (superseded_hits, anchor_kept_hits) and fewer name superseded."""
    named = {}
    for seed in SEEDS:
        world = dict(
            SUPERSEDED_WORLDS["roomy"], options={"no_end_why": True, "keep_superseded": keep}
        )
        w = World(seed, **world)
        handle = w.d.handle

        def check(msg, payload=b"", w=w, handle=handle):
            out = handle(msg, payload)
            for _, m, _ in out if msg.get("op") == "lookup" else ():
                if m.get("re") == msg.get("seq") and m.get("status") == "ok":
                    why = m["no_end_why"]
                    assert why in (None, "superseded", "given_up", "outside_tail", "never_end"), m
                    assert why is None or m["fa"] > m["resume"], m
                    named[why] = named.get(why, 0) + 1
            return out

        w.d.handle = check
        w.run()
        for why in ("superseded", "given_up", "outside_tail", "never_end"):
            named[f"count_{why}"] = named.get(f"count_{why}", 0) + w.d.counts.get(
                f"lookup_no_end_{why}", 0
            )
        named["hits"] = (
            named.get("hits", 0)
            + w.d.counts.get("superseded_hits", 0)
            + w.d.counts.get("anchor_kept_hits", 0)
        )
    print(f"\n[no_end_why] keep_superseded {keep}: {named}")
    for why in ("superseded", "given_up", "outside_tail", "never_end"):
        assert named.get(why, 0) == named[f"count_{why}"], named
    assert named.get("superseded", 0) > 0 or keep, named
    assert named["hits"] > 0 if keep else named["hits"] == 0, named


def test_the_superseded_check_catches_a_live_end_evicted_past_a_kept_one(monkeypatch):
    """The reverse: a directory that leaves its kept superseded ends to the LRU at their own age (no first take, not
    its heaps' first) evicts live ends while kept ones were evictable -- the superseded check fails on some seed of the
    LRU world."""
    monkeypatch.setattr(kd.Directory, "_take_superseded", lambda self, a, need, cands=(): False)
    monkeypatch.setattr(kd.Directory, "_superseded_top", lambda self, arena: None)
    seen = {}
    for seed in SEEDS:
        try:
            _superseded_world("lru", seed).run()
        except Violation as exc:
            seen[seed] = exc.check
    assert "superseded" in seen.values(), seen


@pytest.mark.parametrize("seed", SEEDS)
def test_a_lazy_world_holds_finished_chains_until_a_rank_is_short(seed):
    """pull_lazy: every check holds -- a finished chain is pulled only once its rank is short and older ones were
    selected (lazy_eager, lazy_order), never released before its pull landed (release, dangling) nor dropped while
    held (lazy_drop) --, every rule was exercised, and the drain pulls every held chain: nothing is held at the end
    (hold, stuck), every selected chain that landed has its latency."""
    w = World(seed, lazy=True).run()
    missing = [k for k in LAZY_COVERAGE if not w.d.counts.get(k)]
    assert not missing, f"seed {seed} did not exercise {missing}: {w.d.counts} {w.stats}"
    stats = w.d.stats()
    assert stats["lazy_held_bytes"] == {} and stats["lazy_held_series"], stats
    assert stats["lazy_pull_latency_s"]["n"] == w.d.counts["lazy_chains_landed"]
    assert w.stats.get("admission_waits") and w.stats.get("evictions")


def _caught(invariant: str, **world) -> dict:
    seen = {}
    for seed in SEEDS:
        try:
            World(seed, ablate=(invariant,), **world).run()
        except Violation as exc:
            seen[seed] = exc.check
    print(
        f"\n[ablation] {invariant}: failed on {len(seen)} of {len(SEEDS)} seeds; checks {sorted(set(seen.values()))}"
        f" {seen}"
    )
    assert len(seen) == len(SEEDS), (
        f"{invariant} ablated: the world failed only on seeds {sorted(seen)}"
    )
    return seen


#: Not in this generic ablation: I31, I37, I40, I41, I51, I52, I53, I56 and I60 have worlds of their own here;
#: load-is-move's I32 and I33 (M4: the context side's `moved`) are caught by test_kv_pool_world.py's load-is-move
#: arm, the world with the real context side -- this world plays no context rank's read-back or passes; I54 (a writer
#: that checks its own device arena write, cancelled meanwhile) by test_kv_pool_directory_genread.py and the device
#: arm's cancel cases.
CAUGHT_ELSEWHERE = (
    "I31",
    "I37",
    "I32",
    "I33",
    "I40",
    "I41",
    "I43",
    "I51",
    "I52",
    "I53",
    "I54",
    "I56",
    "I60",
)  # (I43: gen moves of keepers, pull_lazy with M4 -- test_kv_pool_world.py's load-is-move
#                             arm)
#: ... and the generation ranks' own pre-copies' (their plans, checks and drains): pull modes have none (no rank
#: writes there), so these worlds are d2h on every seed
D2H_ONLY = ("I2", "I12", "I20", "I21", "I22")


@pytest.mark.parametrize(
    "invariant", [i for i in kd.INVARIANTS if i not in LAZY_CAUGHT_BY and i not in CAUGHT_ELSEWHERE]
)
def test_randomized_world_fails_with_each_invariant_ablated(invariant):
    _caught(invariant, **({"pull": False} if invariant in D2H_ONLY else {}))


@pytest.mark.parametrize("seed", SEEDS)
def test_a_device_world_lends_and_gives_back_device_arenas(seed):
    """Device arenas (device=True, device_fa): each context rank lends its spare HBM; its FA writes land there, its
    loads read them, and at its DEVICE_REVOKE step it gives the arena back -- `revoked` once nothing references the
    grains, then the memory is unmapped: never used again (revoked), no window, pre-copy or pull in it (device)."""
    w = World(seed, device=True).run()
    assert (
        w.stats.get("device_fa_writes")
        and w.stats.get("revokes") == 2
        and w.stats.get("revoked") == 2
    ), w.stats
    assert w.d.counts.get("arena_revoked") == 2 and not w.d._revoking


def test_without_the_revoke_a_device_world_uses_memory_its_owner_unmapped():
    """I37 ablated -- `revoked` at once, the arena as it was --: its rows are read, checked or written after their
    owner unmapped them, on every seed (revoked)."""
    assert set(_caught("I37", device=True).values()) == {"revoked"}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_chase_world_supersedes_ends_that_land_together_in_order(seed):
    """The chase world (CHASE): every check holds, and on every seed a turn's end and the end it continued complete
    on one message (landed_together) -- the older first, so the end before both goes too (strand)."""
    w = World(seed, **CHASE).run()
    assert w.stats.get("landed_together") and w.d.counts.get("superseded"), (w.stats, w.d.counts)


def test_successor_first_strands_ends_in_a_chase_world():
    """I51 ablated -- ends completing together taken successor first, no walk up the line --: the end two turns
    back stays under the newest, neither superseded nor a leaf, on every seed (strand)."""
    assert set(_caught("I51", **CHASE).values()) == {"strand"}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_long_prefill_registers_its_end(seed):
    """The long-prefill world (LONG): every check holds, and every turn of the two long sessions -- 130 s and 200 s
    prefills at the pool's timeouts -- registers its end at its hand-off (long)."""
    w = World(seed, **LONG).run()
    assert w.stats.get("long_registered", 0) >= 2, w.stats
    assert not w.d.counts.get("write_cap_timeouts") and not w.d.counts.get("expired_at_cap"), (
        w.d.counts
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_a_long_prefill_registers_its_end_with_its_pulls_deferred(seed):
    """LONG_DEFER: the context ranks' writes give the oldest still-landing units up for room (I56) -- every turn of
    the long sessions registers its end, but one whose window or FA write found no room with nothing there to evict
    or give up (the room check verified it: long_no_room_verified -- seeds 19, 21, 233 and 240 of a 250-seed sweep,
    s18t1's rows at its bind among in-flight targets alone); I56 ablated, seed 5's s18t1 lost its FA rows at its
    bind (fa_no_room) and registered none (long; the valve's arms below catch I56 on every seed: ctxroom)."""
    w = World(seed, **LONG_DEFER).run()
    assert w.stats.get("long_registered", 0) >= 2, w.stats


@pytest.mark.parametrize("seed", [19, 21, 233, 240])
def test_a_long_prefill_without_room_and_nothing_to_evict_is_the_one_end_i52_lets_go(seed):
    """The four [long] seeds of a 250-seed sweep: s18t1's FA write at its bind found the context
    machine's arena held by in-flight targets alone -- no end unit to evict, nothing landing to give up --, so it
    registered no end. The room check verifies exactly that (ctxroom: no arena with the grains free, no evictable end
    there, the valve's units none) and I52 lets that end go (long_no_room_verified); every other long turn registers
    its end."""
    w = World(seed, **LONG_DEFER).run()
    assert (
        w.stats.get("long_no_room_verified", 0) >= 1 and w.stats.get("long_registered", 0) >= 2
    ), w.stats


def test_the_room_check_catches_a_context_write_dropped_with_ends_left_to_evict(monkeypatch):
    """The reverse: a directory whose context writes take free room alone -- never evicting an older end for it --
    drops windows and rows while whole end units were evictable there: the room check fails (ctxroom) on some seed."""
    alloc_once = kd.Directory._alloc_once

    def no_evict(self, cands, pages, gpp, kind="write"):
        if kind.startswith("ctx_"):
            a = self._fit(cands, pages * gpp)
            return None if a is None else (a, a.alloc(pages, gpp))
        return alloc_once(self, cands, pages, gpp, kind)

    monkeypatch.setattr(kd.Directory, "_alloc_once", no_evict)
    seen = {}
    for seed in SEEDS:
        try:
            World(seed, **LONG_DEFER).run()
        except Violation as exc:
            seen[seed] = exc.check
    assert "ctxroom" in seen.values(), seen


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_world_with_the_ctx_write_valve_keeps_every_invariant(seed, device):
    """CTX_VALVE (and the device world with it): every check holds -- among them ctxroom, no context rank's write
    lost for room while a still-landing unit it could give up held landed grains there --, and the valve gave units
    up for room."""
    w = World(seed, device=device, options=CTX_VALVE).run()
    assert w.d.counts.get("ctx_write_room_voids") and w.stats.get("ctx_no_room"), (
        w.d.counts,
        w.stats,
    )


@pytest.mark.parametrize("world", ["generic", "long_defer"])
def test_without_the_ctx_write_valve_a_context_rank_loses_new_ends_it_had_room_for(world):
    """I56 ablated -- a context rank's writes allocated without the valve --: a window or FA write finds no room while
    a still-landing unit it could have given up held landed grains on its machine, on every seed (ctxroom)."""
    kw = dict(options=CTX_VALVE) if world == "generic" else LONG_DEFER
    assert set(_caught("I56", **kw).values()) == {"ctxroom"}


#: The local-reuse world (I60, I61): most bound turns serve a prefix of their grant -- half of them all of
#: it -- from their rank's own GPU tree (another writer's bytes) and report only the rest as `used`; a fifth of the
#: turns the pool would resume serve all of it so and bind for nothing (the hand-off's `local`: no misses)
LOCAL = dict(local_reuse=0.8)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_local_reuse_world_moves_only_what_the_loads_wrote(seed):
    """LOCAL: every check holds -- among them sigcopy, no copy handed over under signatures of other bytes, and
    misses, no hand-off counting a block its context rank served itself --, turns served prefixes locally, and moves
    left those segments the host's (move_unloaded_kept_blocks); no message without `used` or `local`."""
    w = World(seed, **LOCAL).run()
    c = w.d.counts
    assert (
        w.stats.get("local_reuse_turns")
        and c.get("move_unloaded_kept_blocks")
        and w.stats.get("sigcopy_checked")
    )
    assert c.get("move_marks_released_blocks") and w.stats.get("pins_checked"), (
        c
    )  # (their pins let go early)
    assert (
        w.stats.get("local_full_turns")
        and c.get("miss_local_excluded_blocks")
        and w.stats.get("misses_checked")
    )
    assert not c.get("moved_without_used") and not c.get("handoff_moves_without_used")
    assert not c.get("load_done_without_used") and not c.get("handoff_without_local"), c


def test_without_moves_of_only_what_was_loaded_a_local_reuse_world_hands_over_other_bytes():
    """I60 ablated -- a move takes the whole grant --: a turn's locally served blocks become the one copy under the
    pool's signatures, on every seed (sigcopy)."""
    assert set(_caught("I60", **LOCAL).values()) == {"sigcopy"}


def test_without_the_local_field_a_local_reuse_world_counts_what_its_context_ranks_served_as_misses():
    """Hand-offs without `local` -- as before the field --: a turn that bound for nothing, its rank's tree holding
    all the pool would resume, has those blocks counted as recomputed, more than its context rank computed, on every
    seed (misses)."""
    seen = {}
    for seed in SEEDS:
        try:
            World(seed, local_field=False, **LOCAL).run()
        except Violation as exc:
            seen[seed] = exc.check
    assert len(seen) == len(SEEDS) and set(seen.values()) == {"misses"}, seen


def test_with_the_old_deadlines_a_long_prefill_registers_no_end():
    """I52 ablated -- a window write timed out win_timeout_s after its bind, a request expired at lookup_ttl_s
    whatever it writes, its grains freed at once --: a long prefill registers no end, or its late window write lands
    in grains handed out again, on every seed (long, freed)."""
    assert set(_caught("I52", **LONG).values()) <= {"long", "freed", "handout"}


#: The lazy chase world (early_demote): pull_lazy, chase sessions of their own turning at once on the other
#: rank -- every turn's end continues one held there, not landed
LAZY_CHASE = dict(lazy=True, every_source=True, chase=8)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_lazy_chase_world_pins_no_window_past_its_leaf_ends(seed):
    """Early demotion in the lazy chase world: every check holds -- among them `pinned` (host windows the LRU cannot
    take, never more than the live leaf ends), `demote` (only for a successor readable whole), `recover` and `lru`
    (a demoted end ahead of every normal end within demote_predecessor_s of its age) --, ends are demoted and some of
    them taken by the LRU first."""
    w = World(seed, **LAZY_CHASE).run()
    assert w.stats.get("demotes") and w.d.counts.get("early_demoted"), (w.stats, w.d.counts)


def test_without_early_demotion_the_lazy_chase_world_pins_windows():
    """early_demote off: a predecessor's window stays pinned until its successor landed whole -- past the live leaf
    ends on some seed (pinned)."""
    caught = []
    for seed in SEEDS:
        try:
            World(seed, **dict(LAZY_CHASE, options={"early_demote": False})).run()
        except Violation as exc:
            caught.append((seed, exc.check))
    print(f"\n[pinned] early_demote off: {caught}")
    assert caught and {c for _, c in caught} == {"pinned"}, caught


def test_without_demotion_a_lost_successor_leaves_nothing_to_resume():
    """I53 ablated -- a successor readable whole supersedes the end it continued at once --: one lost before it landed
    whole leaves neither end, on every seed of the roomy world (recover)."""
    assert set(_caught("I53", roomy=True).values()) == {"recover"}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_tight_world_lands_every_chain_whole(seed):
    """The tight world (TIGHT): chains wait whole for room -- the rank's next chains go meanwhile -- and every chain
    that began landing finishes (halfland); nothing is reserved after the drain (stuck)."""
    w = World(seed, **TIGHT).run()
    assert w.d.counts.get("pull_chains_reserved") and w.d.counts.get("pull_chain_waits"), w.d.counts
    assert (
        not w.d._resv and w.d.stats()["pull_landed_by"]["g0"]["tasks"] == w.d.counts["pull_landed"]
    )


def test_without_the_reservation_a_tight_world_half_lands_chains():
    """I31 ablated -- placed segment by segment -- chains half land in the tight world on every seed (halfland).
    Without early demotion (I31 does not depend on it; with it seed 7 never half-lands: the LRU takes the demoted
    predecessors first)."""
    world = dict(TIGHT, options=dict(TIGHT.get("options") or {}, early_demote=False))
    assert set(_caught("I31", **world).values()) == {"halfland"}


@pytest.mark.parametrize("invariant", sorted(LAZY_CAUGHT_BY))
def test_a_lazy_world_fails_with_each_lazy_invariant_ablated(invariant):
    """I23 (pulls at gen_end) by lazy_eager, I24 (released before landing) by release, I25 (dropped when pulls lag)
    by lazy_drop, I26 (newest first) by the ordering check, lazy_order, I30 (a chain forgotten once it left, the
    report in hand older than its release) by lazy_count: on every seed."""
    seen = _caught(invariant, lazy=True)
    assert set(seen.values()) == {LAZY_CAUGHT_BY[invariant]}, seen


@pytest.mark.parametrize("seed", SEEDS)
def test_an_lru_world_evicts_the_pools_oldest_and_lands_pulls_off_their_source(seed):
    """The LRU world (LRU): every check holds -- each eviction takes the oldest evictable end of every arena the
    allocation could use (lru), no chain lands on its source rank's machine while another could take it (source)
    --, evictions chose among arenas, and pulls landed off their source machine."""
    w = World(seed, **LRU).run()
    assert w.stats.get("evictions_among") and w.d.counts.get("evict_lru_choices"), (
        w.stats,
        w.d.counts,
    )
    assert w.stats.get("pulls_off_source") and w.d.counts.get("pull_off_source"), w.stats


def test_without_the_pools_one_lru_an_lru_world_evicts_younger_ends():
    """I40 ablated -- the candidate first by weight and key evicts until it fits --: an end goes while an older one
    is evictable in another candidate arena, on every seed (lru), in the busier LRU world (LRU_I40)."""
    assert set(_caught("I40", **LRU_I40).values()) == {"lru"}


def test_without_source_last_an_lru_world_lands_chains_on_their_source():
    """I41 ablated -- destinations by free grains alone --: chains land on their source rank's machine though
    another machine could take them, on every seed (source)."""
    assert set(_caught("I41", **LRU).values()) == {"source"}


#: The valve's world (pull seeds): budgets of P x 0.2 s, held bytes sampled every 0.02 s
VALVE = {"hold_valve": True, "hold_s": 0.2, "hold_sample_s": 0.02, "hold_committed": True}


@pytest.mark.parametrize("seed", [s for s in SEEDS if s % 2 == 1])
def test_the_committed_trigger_keeps_held_bytes_within_their_budget(seed):
    """hold_committed (TRTLLM_KV_POOL_HOLD_COMMITTED=1; off by default): binds go inclusive by what is committed --
    every rank's pages not landed (held, or still decoding) and the candidates bound, not handed off, this bind's
    own included -- before the sum of the budgets would be crossed, so the ranks' held bytes never pass it: the most
    of every 0.02 s sample within the budget (off: the decodes
    bound before it ended on top of it), and the trigger worked (sel_hold_committed_chains). Off overshoots
    (test_held_alone_lets_held_bytes_overshoot_their_budget)."""
    w = World(seed, options=VALVE).run()
    ht = w.d.stats()["hold_total"]
    most = max(w.d._held_total_series, default=0)
    assert ht["p99"] is not None and most <= ht["budget_bytes"], (most, ht)
    assert w.d.counts.get("sel_hold_committed_chains"), w.d.counts


def test_held_alone_lets_held_bytes_overshoot_their_budget():
    """hold_committed off (the default) -- binds go inclusive only once the ranks hold past the budget
    --: the decodes bound meanwhile end on top of it, past the budget on every pull seed (2.0-4.7 x at the most here)
    and past 1.5 x at p99 on some."""
    over, most = [], []
    for seed in [s for s in SEEDS if s % 2 == 1]:
        w = World(seed, options=dict(VALVE, hold_committed=False)).run()
        ht = w.d.stats()["hold_total"]
        over.append(round((ht["p99"] or 0) / ht["budget_bytes"], 2))
        most.append(round(max(w.d._held_total_series, default=0) / ht["budget_bytes"], 2))
    print(f"\n[valve] held alone: p99 / budget {over}, most / budget {most}")
    assert max(over) > 1.5 and min(most) > 1.0, (over, most)


@pytest.mark.parametrize("seed", [s for s in SEEDS if s % 2 == 1])
def test_a_world_with_the_hold_valve_keeps_every_invariant(seed):
    """The hold valve on, its budget a few pages (pull seeds: P x 0.05 s): every check holds -- among them `hold`, no
    chain exclusive to a rank past its budget and no candidate bound while some rank was past it --, and the valve
    sent chains inclusive at their bind (their context rank wrote them)."""
    w = World(seed, options={"hold_valve": True, "hold_s": 0.05}).run()
    c = w.d.counts
    assert c.get("sel_hold_predicted_chains", 0) > 0 and c.get("sel_release_chains", 0) > 0, c
    assert w.stats.get("hold_binds", 0) > 0, w.stats  # (the `hold` check saw the valve at work)
    assert set(w.d.stats()["hold"]) == {f"{GEN_INSTANCE}/{r}" for r in range(len(GEN_PEERS))}, (
        w.d.stats()["hold"]
    )


#: The dirty-byte budget (keep_budget) at the world's scale: the kernel and the EWMA over
#: 0.45 s, K's decay over 3 s, a hold dropped 0.3 s past its expected landing at the earliest; FA pools of 64 pages
KB = dict(
    keep_budget=True, keep_flow_tau_s=0.45, keep_budget_tau_k_s=3.0, keep_budget_hold_floor_s=0.3
)


def _kb_world(seed: int, fa: int, **world) -> "World":
    w = World(seed, **world)
    for peer in GEN_PEERS:  # (as their hellos would name it)
        w.d.peers[peer]["fa_pool_pages"] = fa
    w.d._hold_budget_key = None
    return w.run()


@pytest.mark.parametrize("seed", [s for s in SEEDS if s % 2 == 1])
def test_a_pull_world_with_the_dirty_byte_budget_keeps_every_invariant(seed):
    """keep_budget in pull mode: every check holds -- `hold` among them: no chain exclusive to a rank its hand-off found
    past its budget -- and the directory's audit holds every book (each rank's live pages, each context rank's dirty
    and clean bytes) to its requests; no bind went inclusive for the budget (it does not guess the rank) and some
    hand-offs did."""
    w = _kb_world(seed, 64, options=KB)
    c = w.d.counts
    assert c.get("kb_handoff_inclusive_chains") and w.stats.get("hold_handoffs"), (c, w.stats)
    assert not w.stats.get("hold_binds") and w.d.stats()["keep_budget"]["on"], w.stats


@pytest.mark.parametrize("seed", SEEDS)
def test_a_keep_world_with_the_dirty_byte_budget_keeps_every_check(seed):
    """keep_budget in pull_lazy with keep_on_gen: every keep check holds, nothing paused a keep, and every room was
    answered with the rank's pulls in flight."""
    w = _kb_world(seed, LAZY_FA, **dict(KEEP, options=dict(KEEP_OPTS, **KB)))
    c = w.d.counts
    assert not c.get("keeps_refused") and c.get("kb_room_etas"), c
    assert w.d.stats()["lazy_held_bytes"] == {}, w.d.stats()["lazy_held_bytes"]


def _plans(counts: "dict | None" = None, stats_every: int = 0, **world) -> list:
    """Every message the directory sent in a world run, in order (its plans, answers and notices); `counts`: a dict
    the directory's counters go into; `stats_every`: a stats line after every that many ticks (and its digest after
    each tick in the list: the line must change nothing)."""
    w = World(**world)
    out = []
    handle, tick, gone = w.d.handle, w.d.tick, w.d.peer_gone
    ticks = [0]

    def keep(got):
        out.extend((dest, repr(msg), bytes(payload)) for dest, msg, payload in got)
        return got

    def tick_then_stats(now=None):
        got = keep(tick(now))
        ticks[0] += 1
        if stats_every:
            out.append(("digest", repr(w.d.digest()), b""))
            if ticks[0] % stats_every == 0:
                w.d.stats_line()
        return got

    w.d.handle = lambda msg, payload=b"": keep(handle(msg, payload))
    w.d.tick = tick_then_stats
    w.d.peer_gone = lambda peer: keep(gone(peer))
    w.run()
    if counts is not None:
        counts.update(w.d.counts)
    return out


#: The planner's caches against full replanning: the generic world (odd seeds pull), every seed
#: pulling with a plan at every landing, hand-off and gen_end (pull_plan_gap_s 0), and the lazy world.
PLAN_WORLDS = {
    "world": {},
    "pull_every_event": {"pull": True, "options": {"pull_plan_gap_s": 0.0}},
    "lazy": {"lazy": True},
}


@pytest.mark.parametrize("kind", ["lazy", "pull_every_event"])
def test_a_stats_line_changes_no_decision(kind):
    """The stats line reads only (a replay of a record with and without its stats lines must decide alike):
    the lazy world (held chains, the host tail its keep readout scans) and a pull world, with a stats line after
    every tick and without any -- the same messages and the same tables' digest after every tick; the line has each
    host arena's longest free run (arena_largest_run)."""
    world = PLAN_WORLDS[kind]
    for seed in (0, 1):
        quiet = _plans(seed=seed, stats_every=10**9, **world)
        loud = _plans(seed=seed, stats_every=1, **world)
        assert len(loud) == len(quiet) and loud == quiet, (kind, seed)
    w = World(0, **world).run()
    line = w.d.stats()
    runs = line["arena_largest_run"]
    assert runs is not None and 0 <= runs["min"] <= runs["p10"] <= runs["p50"]
    assert runs["arenas"] == sum(1 for a in w.d.arenas.values() if a.owner is None)
    assert all(0 <= f["largest_run"] <= f["free"] for f in line["arenas"].values())


@pytest.mark.parametrize("kind", sorted(PLAN_WORLDS))
def test_the_planners_caches_plan_exactly_as_full_replanning(kind):
    """pull_plan_cache (the pulling movers, each machine's arenas, each chain's rest to pull, each machine's pull
    bytes in flight) against pull_plan_cache False (every one recomputed at every use, as before): the directory sends
    the very same messages -- every pull order, plan, answer and notice, in the same order -- on all 8 seeds."""
    world = PLAN_WORLDS[kind]
    for seed in SEEDS:
        cold = dict(world, options=dict(world.get("options", {}), pull_plan_cache=False))
        full, cached = _plans(seed=seed, **cold), _plans(seed=seed, **world)
        n = sum(1 for _, m, _ in full if "'op': 'pull'" in m)
        first = next(
            (i for i, (a, b) in enumerate(zip(full, cached)) if a != b), min(len(full), len(cached))
        )
        assert full == cached, (
            f"{kind} seed {seed}: {len(full)} / {len(cached)} messages, the first differing {first}"
        )
        print(f"\n[plans] {kind} seed {seed}: {len(full)} messages identical, {n} pull orders")


@pytest.mark.parametrize("kind", sorted(PLAN_WORLDS))
def test_the_room_valve_on_its_landing_index_decides_as_over_every_unit(kind):
    """void_index (the room valve looks among the units still landing, `_landing`) against void_index False (over
    every unit, as before): the very same messages on all 8 seeds (and the debug invariants hold: every unit with a
    part landing is in the index). The valve is rare here; test_kv_pool_directory_placement's valve arm is busy."""
    world, scans = PLAN_WORLDS[kind], 0
    if (
        kind != "lazy"
    ):  # (the valve's index does not depend on early demotion; with it the LRU takes demoted
        world = dict(
            world, options=dict(world.get("options", {}), early_demote=False)
        )  # predecessors first and
        #                  these worlds' valve never runs -- pull_lazy has no valve, and its `pinned` needs demotion)
    if (
        kind == "pull_every_event"
    ):  # (a tighter gen machine: at PULL_SEGMENTS the valve looks on one seed at most --
        world = dict(
            world, segments=dict(PULL_SEGMENTS, g0=8)
        )  # none since binds book gen reads, never waiting)
    for seed in SEEDS:
        every = dict(world, options=dict(world.get("options", {}), void_index=False))
        counts = {}
        full, index = _plans(seed=seed, **every), _plans(counts, seed=seed, **world)
        first = next(
            (i for i, (a, b) in enumerate(zip(full, index)) if a != b), min(len(full), len(index))
        )
        assert full == index, (
            f"{kind} seed {seed}: {len(full)} / {len(index)} messages, the first differing {first}"
        )
        scans += counts.get("void_room_scans", 0)
        print(
            f"\n[void index] {kind} seed {seed}: {len(full)} messages identical, {counts.get('void_room_scans', 0)} "
            f"valve looks, {counts.get('voided_room', counts.get('void_room', 0))} given up"
        )
    assert (
        scans > 0 or kind == "lazy"
    )  # (pull_lazy never gives a held chain up: no valve; the placement arm's is busy)


def test_a_landing_index_that_misses_a_landing_unit_changes_seen(monkeypatch):
    """The gate has teeth: an index that never takes a unit split while landing (`_split`'s) decides otherwise on
    some seed of some world -- the debug invariant names the unit, or the messages differ."""
    split = kd.Directory._split

    def forgetful(self, s, k):
        t = split(self, s, k)
        for uid in t.units:
            u = self.units.get(uid)
            if u is not None and u.pending and t.state != kd.OWNED:
                self._landing.pop(uid, None)
        return t

    monkeypatch.setattr(kd.Directory, "_split", forgetful)
    caught = 0
    for world in PLAN_WORLDS.values():
        for seed in SEEDS:
            try:
                every = dict(world, options=dict(world.get("options", {}), void_index=False))
                caught += _plans(seed=seed, **every) != _plans(seed=seed, **world)
            except AssertionError:
                caught += 1
    assert caught


def _decisions(**world):
    """A world run's directory, with every message it sent as (destination, op, rid, task, status): what it decided,
    without where in an arena its grains are."""
    w = World(**world)
    out = []
    handle, tick, gone = w.d.handle, w.d.tick, w.d.peer_gone

    def keep(got):
        out.extend(
            (dest, m.get("op"), m.get("rid"), m.get("task"), m.get("status")) for dest, m, _ in got
        )
        return got

    w.d.handle = lambda msg, payload=b"": keep(handle(msg, payload))
    w.d.tick = lambda now=None: keep(tick(now))
    w.d.peer_gone = lambda peer: keep(gone(peer))
    w.run()
    return out, w.d


@pytest.mark.parametrize("kind", ["world", "pull_every_event"])
def test_alloc_extents_decides_as_page_by_page_its_grains_aside(kind):
    """alloc_extents (a multi-page object that no free extent fits gets its pages carved from whole extents) against
    page by page: on all 8 seeds the very same decisions -- every message's destination, op, request, task and
    status, in order --, counters and tables (the debug invariants hold on both: every grain's code), other grains;
    and it carved (the paged / fragmented shapes ran)."""
    world, carved = PLAN_WORLDS[kind], 0
    for seed in SEEDS:
        base, d0 = _decisions(
            seed=seed, **dict(world, options=dict(world.get("options", {}), alloc_extents=False))
        )
        got, d1 = _decisions(
            seed=seed, **dict(world, options=dict(world.get("options", {}), alloc_extents=True))
        )
        first = next(
            (i for i, (a, b) in enumerate(zip(base, got)) if a != b), min(len(base), len(got))
        )
        assert base == got, (
            f"{kind} seed {seed}: {len(base)} / {len(got)} messages, the first differing {first}"
        )
        assert d0.counts == d1.counts and d0.digest() == d1.digest()
        carved += sum(a.shape["paged"] + a.shape["fragmented"] for a in d1.arenas.values())
    assert carved > 0


def test_a_chain_rest_cache_that_misses_its_rows_changes_seen(monkeypatch):
    """The gate has teeth: with a segment's changes never forgetting its chain's cached rest (no watched field), the
    cached planner's messages differ from full replanning's on some seed of the pulling world."""
    monkeypatch.setattr(kd, "_REST_FIELDS", frozenset())
    world = PLAN_WORLDS["pull_every_event"]
    cold = dict(world, options=dict(world["options"], pull_plan_cache=False))
    assert any(_plans(seed=seed, **cold) != _plans(seed=seed, **world) for seed in SEEDS)


#: The pulling world with multi-part pulls (pull_parts; every mover says so), against a segment a
#: task -- every check holds either way.
@pytest.mark.parametrize("seed", SEEDS)
def test_a_pull_world_with_multi_part_pulls_keeps_every_invariant_with_fewer_tasks(seed):
    """Every seed pulling, multi-part pulls on: every check holds (a part's own verdict: a corrupted page voids its
    part, the task's other parts land; a part a split cut since the order takes the verdict of the part it was in),
    multi-part tasks go out, and each task carries at least 1.4x the blocks of a segment a task (fewer landed
    messages for the same pulled blocks). Both arms with a 48 MiB egress burst: a task leaves half of it to reads."""
    big = {
        "gen_egress_burst": float(48 << 20)
    }  # (a task leaves the bucket half full: 24 MiB, several segments)
    on = World(seed, pull=True, options=dict(big, pull_parts=True)).run()
    off = World(seed, pull=True, options=big).run()
    c, d = on.d.counts, off.d.counts
    assert c.get("pull_parts_tasks", 0) > 0 and not d.get("pull_parts_tasks"), c
    per_on = c["pull_bytes"] / c["pull_tasks"]
    per_off = d["pull_bytes"] / d["pull_tasks"]
    print(
        f"\n[parts] seed {seed}: {c['pull_tasks']} tasks ({per_on / PAGE_BYTES:.2f} blocks each) on, "
        f"{d['pull_tasks']} ({per_off / PAGE_BYTES:.2f}) off; parts {c.get('pull_parts_segments')}"
    )
    assert per_on > 1.4 * per_off


#: keep_on_gen's world: the lazy world, only the generation machine's mover landing pulls into
#: three segments (the host fills: old held chains are dropped, not only demoted), 24 sessions, 6 chase sessions
#: (their next turns read their last on the other rank) and 12 orphans with their siblings (an old held chain whose
#: segments younger ends use, on every seed: I79), every rank a gen source; the KEEP_OPTS watermark, pure LRU
KEEP = dict(
    lazy=True,
    pullers="gen",
    segments={"g0": 3},
    sessions=24,
    every_source=True,
    chase=6,
    orphans=12,
    options=KEEP_OPTS,
)
#: keep_on_gen's invariants (directory.KEEP_INVARIANTS), each by its own check in the keep world
KEEP_CAUGHT_BY = {"I65": "hold", "I68": "lruage", "I77": "release", "I79": "sibling"}


@pytest.mark.parametrize("band", [KEEP_BAND_PAGES, KEEP_LOW_PAGES])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_keep_world_demotes_young_held_chains_and_drops_old_ones(seed, band):
    """keep_on_gen, its band at a 7.8 / 19 GiB ratio and as wide as its low water (19 + 19 GiB):
    every check holds -- lruage (a drop only of a chain older than the host's oldest end, no free room for it),
    sibling, lazy_order by the one LRU, lazy_count by the keep marks, the drain's hold --, and on every seed the
    watermark demoted and dropped chains, under its low water and in its band, and some drop met segments younger
    ends use (pulled, or left on the rank: I79's case)."""
    w = World(
        seed, **dict(KEEP, options=dict(KEEP_OPTS, keep_early_band_share=band / LAZY_FA))
    ).run()
    st = w.d.keep_stats()
    assert all(
        st[k] for k in ("demoted_chains", "dropped_chains", "band_chains", "low_chains", "episodes")
    ), st
    assert st["kept_segments"] + st["left_segments"], st
    assert w.d.stats()["lazy_held_bytes"] == {} and not st["held"] and not st["demoting"], st


@pytest.mark.parametrize("seed", SEEDS)
def test_a_keep_world_with_its_caps_keeps_every_check(seed):
    """The keep world with its caps on (KEEP_CAPS): every check holds -- lazy_eager and lazy_count
    count a rank past its keep cap as short --, the watermark still demotes and drops chains (the world's 4.8 s never
    reach the age cap's 300). Whether a rank is past its cap while above its band -- the cap's own path -- depends on
    the seed here (on 2 and 3 every such check also found it under its low water): KEEP_CAP_ONLY reaches it on
    every seed by construction."""
    w = World(seed, **dict(KEEP, options=dict(KEEP_OPTS, **KEEP_CAPS))).run()
    st = w.d.keep_stats()
    assert st["demoted_chains"] and st["dropped_chains"], st
    assert w.d.stats()["lazy_held_bytes"] == {} and not st["held"] and not st["demoting"], st


#: The keep world built to reach the per-rank cap alone (`_lazy_check`'s cap_only): ranks whose pools no
#: admission ever finds short (2^20 FA and window pages: never under a low water or band, both 0, nor a window mark)
#: and a cap one held finished chain is past (a 2^-20 share: one page) -- every selection before the drain, where
#: every admission needs a whole pool, is the cap's.
KEEP_CAP_ONLY = dict(
    KEEP,
    lazy_fa=1 << 20,
    lazy_win=1 << 20,
    options=dict(
        KEEP_OPTS,
        keep_low_water_share=0.0,
        keep_early_band_share=0.0,
        keep_max_age_s=0.0,
        keep_max_share=1.0 / (1 << 20),
    ),
)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_keep_world_past_its_cap_alone_selects_by_the_cap(seed):
    """KEEP_CAP_ONLY: every check holds, the cap took chains on every seed (keep_cap_chains) and nothing else did
    before the drain -- no low water, band or window selection -- and the drain pulled every held chain."""
    w = World(seed, **KEEP_CAP_ONLY)
    caps = []
    count = w.d._count

    def watch(name, n=1, count=count):
        if name in ("keep_cap_chains", "keep_low_chains", "keep_band_chains"):
            caps.append((name, w.t < w.steps * STEP))
        return count(name, n)

    w.d._count = watch
    w.run()
    st = w.d.keep_stats()
    assert st["cap_chains"] > 0 and st["band_chains"] == 0, st
    assert {name for name, before_drain in caps if before_drain} == {"keep_cap_chains"}, caps
    assert w.d.stats()["lazy_held_bytes"] == {} and not st["held"] and not st["demoting"], st


@pytest.mark.parametrize("kind", ["keep", "lazy", "chase"])
def test_a_world_counts_the_chains_its_ranks_hold_past_their_decodes(kind):
    """dup_gen_held_bytes in the keep, lazy and chase worlds (seed 0): the directory's debug mode holds it to its
    slow walk after every message (check_invariants), it counts chains held past their decodes at some point (pulls
    and moves of rows on them meanwhile: chase's next turns take chains along) and none once the drain is over."""
    world = {"keep": KEEP, "lazy": dict(lazy=True), "chase": CHASE}[kind]
    w = World(0, **world)
    most = [0]
    tick = w.d.tick

    def watch(*a, **kw):
        out = tick(*a, **kw)
        most[0] = max(most[0], sum(w.d.dup_gen_held_bytes().values()))
        return out

    w.d.tick = watch
    w.run()
    assert most[0] > 0 and w.d.dup_gen_held_bytes() == {}, (most, w.d.dup_gen_held_bytes())


@pytest.mark.parametrize("seed", SEEDS)
def test_a_pull_world_planning_at_the_tick_keeps_every_check(seed):
    """pull_plan_on_tick (pulls planned at the tick alone, each plan sized by the budgets): the pull world (pull on
    every seed) keeps every check -- egress (a tick plan takes at most what refills before the next tick), pace (P),
    quiet --, the tick plans issued its pulls and every chain landed."""
    w = World(seed, pull=True, options={"pull_plan_on_tick": True}).run()
    assert w.d.counts.get("pull_tick_tasks") and w.d.counts.get("pull_plans_deferred"), w.d.counts


def test_without_its_cap_the_cap_only_world_selects_nothing_before_the_drain(monkeypatch):
    """The reverse: with no rank ever past its cap (`_keep_over` 0), KEEP_CAP_ONLY selects no chain before its drain
    -- the cap is the only path there."""
    monkeypatch.setattr(kd.Directory, "_keep_over", lambda self, key, r: 0.0)
    w = World(0, **KEEP_CAP_ONLY)
    run_until = w.steps * STEP
    seen = []
    count = w.d._count
    w.d._count = lambda name, n=1: (
        seen.append(name)
        if name.startswith("keep_") and name.endswith("_chains") and w.t < run_until
        else None,
        count(name, n),
    )[1]
    w.run()
    assert not seen and not w.d.keep_stats()["cap_chains"], seen


@pytest.mark.parametrize("invariant", sorted(KEEP_CAUGHT_BY))
def test_a_keep_world_fails_with_each_keep_invariant_ablated(invariant):
    """I65 (a demote's landing never tells its rank) by hold, I68 (old or young, every chain taken is dropped) by
    lruage, I77 (a drop releases the pages, its segments left standing) by release, I79 (a drop takes the segments
    younger ends use too) by sibling: that end's next lookup resumes short of it -- its turn recomputes what the
    pool held, real harm -- on every seed."""
    seen = _caught(invariant, **KEEP)
    assert set(seen.values()) == {KEEP_CAUGHT_BY[invariant]}, seen


#: The unreadable-source world (I84): the chase world -- sessions turning at once on the other rank, reading the last
#: turn's blocks on that rank's HBM -- with rank 1's HBM unreadable from step 400 to 1000 (a dead NIC path): each
#: load reading it recomputes and reports it (load_done `unreadable`), the directory loses the blocks named and holds
#: the rank 1 s (doubled per failed probe); after step 1000 a probe reads it again.
UNREADABLE = dict(
    CHASE, unreadable=(1, 400, 1000), options=dict(CHASE["options"], source_quarantine_s=1.0)
)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_unreadable_world_quarantines_the_source_and_reads_it_again_once_it_is_readable(seed):
    """Every check holds -- no bind names a quarantined source (quarantine) --, and on every seed: loads found the
    rank unreadable, their blocks were lost, the rank was quarantined and binds or lookups left it out, and once it
    was readable again a probe ended the quarantine."""
    w = World(seed, **UNREADABLE).run()
    c = w.d.counts
    assert (
        w.stats.get("unreadable_loads")
        and c.get("quarantined_sources")
        and c.get("source_unreadable_lost_blocks")
    )
    assert c.get("bind_source_quarantined", 0) + c.get("lookup_source_quarantined", 0), c
    assert c.get("sources_unquarantined_read", 0) + c.get("sources_unquarantined_pull", 0), c
    assert w.stats.get("quarantine_checked") and not w.d._src_q


def test_an_unreadable_world_fails_with_the_quarantine_ablated():
    """I84 ablated -- the reports taken, the source still bound --: a bind reads the quarantined rank, on every
    seed (quarantine)."""
    seen = _caught("I84", **UNREADABLE)
    assert set(seen.values()) == {"quarantine"}, seen


def test_the_host_tail_found_once_a_tick_decides_as_found_at_every_rank():
    """`_host_tail` found once a tick for every rank it checks: the keep world -- held chains dropped and
    demoted against the host LRU's oldest end -- sends the very same messages as with the tail found anew at every
    use, on all 8 seeds (no switch: the same decisions)."""
    import hashlib

    def plain(self):
        tops = [
            u
            for u in (
                self._heap_top(a)
                for m in self._pullers()
                for a in self._arenas_of(m)
                if a.owner is None
            )
            if u is not None
        ]
        return min((u.order for u in tops), default=None)

    def digest(seed):
        h = hashlib.sha256()
        msgs = _plans(seed=seed, **KEEP)
        for dest, msg, payload in msgs:
            h.update(dest.encode())
            h.update(msg.encode())
            h.update(payload)
        return len(msgs), h.hexdigest()

    once = kd.Directory._host_tail
    for seed in SEEDS:
        kd.Directory._host_tail = once
        a = digest(seed)
        kd.Directory._host_tail = plain
        try:
            b = digest(seed)
        finally:
            kd.Directory._host_tail = once
        assert a == b, seed
