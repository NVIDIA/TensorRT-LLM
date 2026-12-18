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
"""What every pool process says to every other: identifiers, owners, grains, and the message catalog.

Wire format: one JSON header per message (`{"op": ..., ...}`) plus an optional binary payload (chain hashes, 16 B
each, concatenated). The directory is a single-threaded event loop; every message is asynchronous and small; a chain
travels once, at lookup, and later messages carry a request id and segment ranges only (about 10-12 per request).

Identifiers
- A **block** is `tokens_per_block` tokens; its key is its chain hash (`HASH_BYTES`).
- A **segment** (FA extent) is up to `SEGMENT_BLOCKS` consecutive blocks of one chain, named by its first block's
  chain hash and its block count; the directory splits a segment where chains fork.
- A **window snapshot** belongs to an end block (its chain hash): the window group's pages ending there.
- An **end unit** is a window snapshot plus the segments only it references; eviction takes whole leaf units.
- A **grain** is `GRAIN_BYTES` of one host arena: (machine, numa, segment, offset, count). A full-attention page is
  2 grains, a window page 7 (3,670,016 B), placed contiguously when the free list allows.
- Every object has a **version**, bumped at every owner change; a report naming an older version is void (I1).

Owners (`Owner.kind`): HOST (an arena grain run), GEN (a generation instance + rank + unique request id: its pages),
CTX (a context rank writing the request's new blocks into its own machine's arena -- copy mode, and a chain the bind
predicts inclusive (`fa_write`) -- from the bind until the write lands and HOST takes over; a ctx `lost` voids it).
Copies besides the owner are not registered: a context rank's prefix tree is its own cache, and a generation rank
holding host-owned blocks of a request while it decodes (an inclusive chain, or an exclusive one's shared prefix and
what landed mid-decode) is a duplicate -- the directory reports it (`dup_gen_inclusive_bytes`,
`dup_gen_exclusive_bytes` on its stats line) and `unique_bytes` counts each block once, by its owner.

Conventions of every message (the field catalog is `FIELDS`)
- `rid`: the request id the context and the generation side share (the disaggregated request id), a string.
- A message that wants an answer carries `seq` (the sender's call number). The answer has the same `op`, `re` =
  that `seq`, and `status`: `ok`; `wait` (not yet, come back after `wait_s` -- I5: never "absent" for something on
  its way); `gone` (the directory KNOWS it is not there: lost, released, tombstoned); `refused` (a protocol or
  layout refusal). `unknown` is never sent: it is what a client hands its caller when the directory did not answer
  in time or the link broke, and it must never be read as "absent".
- `peer`: the sender's connection id, set by the directory's server on every message it receives.
- Task-carrying messages (`copied`, `landed`, `win_landed`, the directory's write targets) name a `task` the
  directory assigned and its `version`: the directory's version counter when the task was made. A report applies
  only to objects that did not change owner since (their version is not newer than the task's), else it is void.
- Grain runs on the wire are `[numa, segment, offset, count]` of the machine the message names; an object's runs
  cover its pages back to back (`split_pages` cuts them into per-page runs; a page may straddle two runs).
- Payloads are binary: chains as 16 B hashes, signatures as 8 B little-endian xxh3_64 words (`pack_u64`).

Per-page arrays ("cols v1", `COLS`): a peer that says `cols: 1` at hello (the directory: in its hello answer) takes its
messages with every per-page / per-block integer list out of the JSON header and in the payload as typed little-endian
arrays -- no per-page object on either end (the ctx processes' GC ran 2-3x more; the directory spent 505 us
decoding a gen_end's page lists). Rows stay in the header (a bind has tens); the arrays are named by the header's
`cols` [[name, dtype, count], ...] in payload order, each from an 8-byte-aligned offset (zero padding between), dtype
one of `COL_DTYPES`. A message's signatures are its first array, `sig` u64 (the payload's 8 B words as before, in the
same order). One set of grain-run arrays a frame, `run_seg` / `run_off` / `run_cnt` u32 (one run = cnt grains from
offset off of segment seg of the row's (machine, numa) arena -- as `[numa, seg, off, cnt]` today, the row naming the
numa once), that every row of the frame indexes by `run_lo`, `run_n`; every array's length follows from the rows (a
receiver checks it: ValueError, as for a malformed answer). `pack_cols` / `unpack_cols` (numpy views, no copy).
The messages that carry cols (see FIELDS: "cols"):
- bind answer: reads [first, count, machine, numa, move, run_lo, run_n]; win [end, machine, numa, pages, run_lo,
  run_n]; gen_reads [first, count, instance, rank, generation, page_lo] -- FA page index of block first + k is
  gen_page i32[page_lo + k]; fa_write [task, version, first, count, machine, numa, run_lo, run_n]; write {task,
  version, end, machine, numa, pages, run_lo, run_n}; arrays sig, run_seg, run_off, run_cnt, gen_page.
- gen_end: pages -> fa_page i32[blocks] and win_page i32 (the group's page indices, -1 as before); the header's
  `pages` is {group: count}.
- the directory's pull / copied to a mover and a context rank's sign / readback / pull tasks to its mover: pages
  [first page run, ...] -> page_run_lo u32[pages + 1] (page p is runs [page_run_lo[p], page_run_lo[p + 1])) over
  run_seg / run_off / run_cnt, with the task's numa in the header.
- a mover's ok landings merged (`landed` batch, to a directory that said cols: 1 in its hello answer): the rows of
  one layer group a message, as the columns `LANDED_COLS` -- task u64, ok u8, nonfinite u8, bad_pages u32,
  mismatch_pages u32, pages u32, elapsed_us u32, read_us u32, busy_us u32 --, the header saying ok, mover, group and
  its regions [[element, 0], ...] once; `expand_cols` gives the rows back. A row with `parts` stays in a JSON batch,
  and a failed landing still goes alone, as JSON, with its details. (A mover's ok read-backs are merged per request
  already -- `verified` {rid, tasks, pages} --: no columns.)
A mover says `cols: 1` at its hello to the directory and in its attach answer to its engines (MoverLink.cols); a peer
that did not say it -- a directory or a mover of before cols v1 -- gets and sends everything as JSON, as before.

The directory's stats line (`[kv-pool directory] {json}` every stats_every_s, and a full one at the end): its timing
- `msg_us` {type: {p99, max, max_iv, n, s}}, per message type and the directory's own work: `tick`, `stats` (the
  server making and writing the line before), `encode` (packing an output frame; a push to many links packed once),
  `send` (one write of a link's queued frames).
  - p99 (of the last 4096) and max (since the start): us, as before.
  - max_iv (us), n (a count) and s (seconds, not rounded): this line's interval, since the stats line before it.
    Every stats line -- at once or in parts (stats_sliced), the last full one too -- takes the interval whole when
    it reaches msg_us and starts the next; a look at the stats (`Directory.stats`) resets nothing. A type that had
    nothing in an interval is still listed, with zeros: n 0, s 0.0, max_iv 0.0 (never left out).
  - Exact: over every line so far, n and s add up to the process's own count and seconds per type
    (`Directory.cpu`, us_per_msg's), but for what came after the last line -- s to floating-point rounding only.
- `us_per_msg` (us per message since the start) and `cpu_s` (every type's seconds summed, ms rounding): as before.
"""

import dataclasses
import json
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

HASH_BYTES = 16
SEGMENT_BLOCKS = 32
GRAIN_BYTES = 512 << 10

# owner kinds (VICTIM: blocks the host was about to evict, moved into a rank's lent free KV pages -- victim.py)
HOST, GEN, CTX, VICTIM = "host", "gen", "ctx", "victim"
# object states
LANDING, OWNED, LEAVING = "landing", "owned", "leaving"
# grain states (I3, I11)
G_FREE, G_WRITING, G_OWNED, G_READ, G_RELEASED, G_QUARANTINED = (
    "free",
    "writing",
    "owned",
    "read",
    "released",
    "quarantined",
)
GRAIN_STATES = (G_FREE, G_WRITING, G_OWNED, G_READ, G_RELEASED, G_QUARANTINED)
# answer statuses (see the module doc); UNKNOWN is the client's, never sent
OK, WAIT, GONE, REFUSED, UNKNOWN = "ok", "wait", "gone", "refused", "unknown"
STATUSES = (OK, WAIT, GONE, REFUSED, UNKNOWN)
ROLES = ("ctx", "gen", "mover")
SIG_BYTES = 8

#: Several messages to one peer in one frame (the directory's output of one handling, to a peer that said
#: batch_frames at its hello): {"op": BATCH_OP, "msgs": [header, ...], "lens": [payload bytes, ...]}, the payloads in
#: turn -- taken as the messages they are, in their order.
BATCH_OP = "batch"

#: The message catalog: op -> (sender -> receiver, what it does). Field names are the contract; `directory.py`
#: validates them in debug mode.
MESSAGES: Dict[str, Tuple[str, str]] = {
    "hello": (
        "rank / mover -> directory",
        "layout fingerprint, this machine's arena export handles",
    ),
    "lookup": (
        "ctx lookup-ahead -> directory",
        "the chain's segment hashes + candidate ends; answer: where each "
        "segment is (host grains / on a gen rank, expected landing time) and its version; refreshes ages; "
        "takes no read count",
    ),
    "bind": (
        "ctx admission -> directory",
        "queued by the executor thread, answered to the loader thread: read "
        "counts on the slots to read, move-or-copy per segment (2.2 rule 3), 'wait until t' for landing ones",
    ),
    "load_done": ("ctx loader (copy events complete) -> directory", "read count -1"),
    "fa_more": (
        "ctx (FA write ahead, as it writes) -> directory",
        "plan the next full-attention write targets of a "
        "chain predicted inclusive: fa_ahead segments past what the rank wrote",
    ),
    "verified": (
        "ctx mover -> ctx engine, directory",
        "the read-back verdict; a mismatch fails the request and voids its unit",
    ),
    "pull_ended": (
        "ctx mover -> ctx engine",
        "a pad pull answered unsafe (with `ends`): its read has ended -- nothing "
        "of it writes the landing pad slice any more, the rank gives it back",
    ),
    "sig": (
        "ctx mover -> directory",
        "writer-side signatures of newly computed FA blocks, per request",
    ),
    "win_landed": (
        "ctx mover -> directory",
        "a window snapshot / rewind tail landed in this machine's arena, signed and scanned",
    ),
    "handoff": (
        "ctx (release_transfer succeeded) -> directory",
        "owner becomes the gen rank; moved private "
        "segments release their host slots (I14); copied ones are registered as gen working copies",
    ),
    "drop_ok": ("directory -> ctx", "M3 only: registered, the ctx may drop the chain"),
    "precopy_plan": (
        "directory -> gen",
        "which blocks of a request, into which grains, done by when",
    ),
    "copied": (
        "gen pre-copy (copy events complete) -> directory -> the slot machine's mover",
        "these grains are written: check them",
    ),
    "landed": (
        "slot machine's mover -> directory, gen",
        "every signature matched and the scan is clean: the owner "
        "becomes the host; the gen may release those pages",
    ),
    "gen_end": (
        "gen -> directory",
        "a request ended; which blocks have not landed yet, and where they are in this "
        "rank's HBM: on gen and not landed is a readable location, not a miss",
    ),
    "lost": (
        "anyone -> directory",
        "cancelled, failed, a check that did not match: the whole end unit is void (I13); "
        "a message, or a request -> answered ok once the directory has given the unit up",
    ),
    "pull": (
        "directory -> a writeback mover",
        "M1b (TRTLLM_KV_POOL_GEN_WRITEBACK=pull): read a gen rank's blocks over "
        "the NIC into this machine's grains, check them against the writer signatures, answer landed",
    ),
    "room": (
        "gen -> directory",
        "pull_lazy, and pull with keep_budget (TRTLLM_KV_POOL_GEN_WRITEBACK=pull_lazy: a "
        "finished chain stays on "
        "its gen rank as the one copy until that rank needs the room): the rank's GPU pool groups -- full "
        "attention and window -- their free pages, what refused admissions needed free, what its held finished "
        "requests keep; while a group is below its need the directory pulls the rank's oldest held finished "
        "chains whole",
    ),
    "room_eta": (
        "directory -> gen",
        "keep_budget (TRTLLM_KV_POOL_KEEP_BUDGET=1): the answer to a room -- this "
        "rank's pulls in flight and when each is expected to land (its fit check counts their pages free "
        "by then)",
    ),
    "arena_revoke": (
        "rank -> directory",
        "the owner of a device arena gives it back (its clean shutdown, its "
        "own writes into it stopped); answered at once, then `revoked` once nothing references its "
        "grains",
    ),
    "revoked": (
        "directory -> rank",
        "the device arena given back -- nothing references its grains any more: "
        "its owner may unmap it",
    ),
    "moved": (
        "ctx -> directory",
        "M4 load-is-move (TRTLLM_KV_POOL_LOAD_IS_MOVE): these grants' loads passed their "
        "whole read-back and the request's first prefill pass ran: the host copies of the private segments it "
        "moves may go, its pages are the one copy until its hand-off (I14)",
    ),
    "host_prefix": (
        "ctx -> directory",
        "who else holds each block of these chains now -- the host, a generation "
        "rank, a victim lender's lent pages, something on its way to the host, or no one -- and the "
        "windows at points of them (a context rank's reuse-tree readout: tree_host_dup_bytes, "
        "tree_gen_dup_bytes, tree_victim_dup_bytes, tree_private_only_bytes, tree_inflight_bytes, the "
        "window tree's split); read-only",
    ),
    "lend_source": (
        "lender rank -> directory",
        "victim pages (TRTLLM_KV_POOL_VICTIM): the rank lends free KV pages; "
        "its victim_source, once the readers' NIXL registration is done (the hello's victim_source, "
        "sent later: a context rank's KV pool exists only after its hello)",
    ),
    "lend_offer": (
        "lender rank -> directory",
        "victim pages (TRTLLM_KV_POOL_VICTIM): how many free KV pages per pool "
        "group this rank can lend now, above its admission reserve",
    ),
    "victim_move": (
        "directory -> lender rank",
        "copy these host-owned objects (an end unit's own segments and its "
        "window) from this machine's arena into lent pages of yours; answer victim_landed",
    ),
    "victim_landed": (
        "lender rank -> directory",
        "the objects are in lent pages: slot and generation word per page; "
        "the owner becomes the lender, the host copies are released",
    ),
    "victim_lost": (
        "lender rank -> directory",
        "lent pages taken back by an allocation (or given back): every unit "
        "with a page among them is void",
    ),
    "victim_free": (
        "directory -> lender rank",
        "these lent pages hold nothing the pool needs any more (their rows left "
        "the tables): give them back (release_external_pages)",
    ),
    "ctx_source": (
        "ctx rank -> directory",
        "(TRTLLM_KV_POOL_CTX_COPY): the readers' source of this "
        "rank's hand-off copies, once registered before serving (the victim lender's when it lends)",
    ),
    "copy_done": (
        "directory -> ctx rank",
        "a hand-off's copy is no longer read (the chain landed, the "
        "copy stopped mattering, or ctx_copy_s passed): its pages go back to the tree's priority",
    ),
    BATCH_OP: (
        "directory -> a peer that said batch_frames",
        "several messages to it of one handling, in one frame "
        "(msgs, lens; their payloads in turn): taken as the messages they are, in their order",
    ),
}

#: at most this many chains in one host_prefix
HOST_PREFIX_CHAINS = 64
#: at most this many blocks, all its chains together, in one host_prefix: its walk on the directory's one serving
#: thread stays well under a millisecond (~45k blocks a query took 2.7 ms on average, 5.2 ms p99 on Grace)
HOST_PREFIX_BLOCKS = 16384


@dataclasses.dataclass(frozen=True)
class Grains:
    """A run of host grains: `count` grains from `offset` in arena segment `segment` of (machine, numa)."""

    machine: str
    numa: int
    segment: int
    offset: int
    count: int

    def as_list(self):
        return [self.machine, self.numa, self.segment, self.offset, self.count]

    @classmethod
    def of(cls, v) -> "Grains":
        return cls(str(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]))


@dataclasses.dataclass(frozen=True)
class Owner:
    """Who holds the one copy: HOST grains (one run per block page, by layer group), a GEN request's pages, or a
    CTX rank's pages (M4)."""

    kind: str
    where: Tuple[
        Any, ...
    ] = ()  # HOST: grain runs; GEN: (instance, rank, unique_rid); CTX: (instance, rank, rid)


def encode(op: str, payload: bytes = b"", **fields) -> Tuple[bytes, bytes]:
    """(header, payload) of one message; `op` must be in MESSAGES."""
    if op not in MESSAGES:
        raise ValueError(f"unknown pool message {op!r}")
    return json.dumps({"op": op, **fields}, separators=(",", ":")).encode(), payload


def decode(header: bytes) -> Dict[str, Any]:
    msg = json.loads(header)
    if msg.get("op") not in MESSAGES:
        raise ValueError(f"unknown pool message {msg.get('op')!r}")
    return msg


def stale(version_seen: int, version_now: int) -> bool:
    """I1: a report about an object is void unless it names the object's current version."""
    return int(version_seen) != int(version_now)


def grains_for(page_bytes: int, grain_bytes: int = GRAIN_BYTES) -> int:
    """Grains one page takes (a full-attention page 2, a window page 7)."""
    return -(-int(page_bytes) // int(grain_bytes))


def first_hash(hashes: bytes, i: int) -> bytes:
    return hashes[i * HASH_BYTES : (i + 1) * HASH_BYTES]


def optional_float(v) -> Optional[float]:
    return None if v is None else float(v)


#: The fields of every message, by op and direction ("->dir": what the directory takes; "dir->": what it sends; a
#: reply is marked "answer"). The mover's results (`sig`, `win_landed`, `landed`, `verified`) carry its fixed set
#: `MOVER_RESULT`; what the directory reads of them is listed. `peer`, `seq`, `re` and `status` follow the
#: conventions of the module doc and are not repeated.
MOVER_RESULT = (
    "task",
    "rid",
    "version",
    "group",
    "pages",
    "mover",
    "meta",
    "bytes",
    "ok",
    "nonfinite",
    "bad",
    "bad_pages",
    "regions",
    "busy_s",
    "elapsed_s",
    "mismatch",
    "mismatch_pages",
    "first",
    "error",
)
FIELDS: Dict[str, Dict[str, str]] = {
    "hello": {
        "->dir": "role (ctx|gen|mover), machine, numa (a ctx or gen rank's GPU NUMA node, remote.slot_numa: "
        "required, and a node of its machine's arena export, else the hello is refused -- I21), "
        "instance, rank (ranks), fingerprint (layout.PoolLayout.fingerprint), layout (optional: the "
        "fingerprint document {tpb, groups}), "
        "export (mover: its arena export; free lists = per NUMA len(numa rows) segments of "
        "segment_bytes // grain_bytes grains; optional `reserved` runs are never handed out; "
        "machine_role ctx|gen from the mover's config: a reader caps its reads from a gen machine at "
        "24 GB/s; rank_areas {slot (device index): {ring, check}}: the staging ring and "
        "check area the mover carved for each context rank of this machine, inside `reserved`; "
        "writeback true: this mover takes M1b write-back pulls into its arena), name, batch_frames "
        "(true: this peer takes several messages in one frame, BATCH_OP -- the client always says so), "
        "cols (COLS: this peer takes cols v1, module doc -- a mover its tasks' pages as columns; a "
        "directory that says it in its hello answer takes a mover's landed batches as columns), "
        "gen_source (a generation rank whose KV pool other machines may read, the data-path seam: kind "
        "nixl -- its own NIXL agent over rc, not the cache transceiver's --, name, desc (hex agent "
        "description), spans [[base, bytes, device], ...], regions {fa group: [[base, stride, size], "
        "...]} (page p of region r at base + stride x p), page_bytes, register_s; absent: not readable), "
        "fa_pool_pages (a generation rank: its full-attention pool group's pages, one per block -- the "
        "hold valve's budget, hold_share of it; absent: the rate term alone), "
        "fabric (a rank's NVLink domain, remote.fabric_of from NVML's nvmlDeviceGetGpuFabricInfo: {cluster: "
        "its clusterUuid in hex, clique: its cliqueId}, the GPUs of one NVL72 rack sharing both; absent: "
        "unknown, never guessed -- the directory maps each machine to the domain its ranks name, `domains` "
        "on the stats line, unknown when two of them disagree), "
        "victim_source (a rank that lends free KV pages as victim pages, victim.py: the gen_source fields "
        "for its KV pool, regions for the window group too and page_bytes {group: bytes}, plus gens "
        "{group: [address, slots]} -- the pool groups' generation words in host memory registered with the "
        "same agent, one u64 per slot; absent: lends nothing; a context rank sends it later, in "
        "lend_source)",
        "answer": "status (ok|refused), error, peer, exports {arena_id: export} of every arena so far (a "
        "machine's host arena by its machine name; a rank's device arena by '<machine>/gpu<d>': kind "
        "cumem_device, machine, device, location 65536 + device -- what Grains.numa carries --, owner, "
        "pid, segment_bytes, grain_bytes, align, posix_fd false, numa {location: [{seg, fabric, fd null, "
        "forward device}]}; sent in the owning rank's hello, refused for another machine, its objects "
        "voided when the owner leaves; the mover cannot CPU-check its grains, a landing there is checked "
        "by the writer's read-back), gen_sources {'instance/rank': gen_source} of every readable gen "
        "rank (in a mover's answer only: the NIC pull runs in the reading machine's mover; no context or "
        "generation rank reads them), victim_sources {'instance/rank': victim_source} likewise, fa_group, "
        "win_group, fa_grains, win_grains, segment_blocks, version, gen_writeback (the directory's "
        "TRTLLM_KV_POOL_GEN_WRITEBACK, d2h|pull|pull_lazy: a generation rank whose own differs refuses "
        "to start -- a pull_lazy directory never hears a d2h rank's room, and never pulls from it; an "
        "answer without it is not checked)",
        "dir->": "pushed to every rank and mover when an arena or a gen source joins or leaves later: exports, "
        "gen_sources",
    },
    "lookup": {
        "->dir": "rid, max_end (deepest end to resume at; default blocks - 1), tail (the rank's rewind tail in "
        "blocks: an end's window snapshot holds the window of every point up to this far below it; 0 or "
        "absent: exact ends only), window (with tail: the blocks below a point its window reads, sinks "
        "aside -- only for the rollback_union_needed readout); payload: the chain, 16 B per block",
        "answer": "rid, blocks, fa (leading blocks with a registered owner), host (leading blocks owned by the "
        "host), resume (deepest point to resume at whose prefix and window are registered: an end, or "
        "min(fa, max_end) inside the rewind tail of a deeper end that shares the chain up to fa; 0: "
        "none), ready (the same, loadable now: prefix and window host-owned, or FA on a gen rank whose "
        "decode ended and whose gen_end named its pages), unit / unit_end (only when resume is a point "
        "inside a deeper end's tail: that end's id and end block, whose window the bind reads; ready is "
        "then that point or an end below it), resume_tail / ready_tail (the own rewind tail of the end "
        "whose window a resume at resume / ready reads, when its writer declared one: the snapshot is "
        "that end's unit with that tail), wait_s (until resume's other parts are due; 0 when ready == "
        "resume), no_eta (true: past ready a part of the resume span is not readable and nothing of it "
        "is on its way -- no pre-copy, pull or window write: wait_s a guess; false: wait_s is their ETA, "
        "and false when ready == resume; absent (an older directory): not said), no_end_why (the "
        "directory's no_end_why on: why rows owned past resume have no end to resume them at -- "
        "superseded (its successor landed whole; keep_superseded keeps such an end until its room is "
        "needed), given_up (evicted, lost, its window leaving), outside_tail (a rewind point no deeper "
        "end's own tail holds), never_end; null: nothing owned past resume; absent with it off), "
        "segs [[first, count, kind host|gen|ctx, machine, version, wait_s], ...] up to resume (kind gen "
        "with wait_s 0: readable from that rank's HBM)",
    },
    "fa_more": {
        "->dir": "rid, frontier (the first block the context rank has not written)",
        "answer": "status (ok|gone|refused), rid, fa_write [[task, version, first, count, machine, numa, runs], ...] "
        "(as a bind's, the segments newly planned: up to fa_ahead segments past frontier's), end (the "
        "planned rows' end), done (nothing more will be planned: the chain's end, or a segment found no "
        "room -- the rest is the generation rank's at the hand-off)",
    },
    "bind": {
        "->dir": "rid, hit (the end to resume from), fa_ahead (K > 0, unique mode: a chain predicted inclusive gets "
        "its first K FA write segments now and the rest by `fa_more`), unit (a point "
        "inside a deeper end's rewind tail: that end's "
        "id from the lookup -- the bind grants the chain's blocks up to hit and that end's window, and "
        "nothing moves), from (a re-bind: first block not granted yet; default 0), "
        "win_pages (pages of the new end's window snapshot, rewind tail included; 0: none), win_tail "
        "(that snapshot's own rewind tail in blocks: the blocks the request computed past its resume "
        "point, at most the rank's tail -- lookups hold the end to it; absent: the rank's), mode "
        "(unique|copy), blocks, max_new (the request's maximum new tokens: in unique mode the directory "
        "predicts here whether the chain will be exclusive); payload: the chain (only when the lookup "
        "may have expired). TRTLLM_KV_POOL_WIN_REASK: a write-only bind (hit 0, from 0) after a first "
        "answer that carried no window write target asks for that target again -- no reads",
        "cols": "with cols v1 (module doc): reads [first, count, machine, numa, move, run_lo, run_n], win [end, "
        "machine, numa, pages, run_lo, run_n], gen_reads [first, count, instance, rank, generation, page_lo], "
        "fa_write [task, version, first, count, machine, numa, run_lo, run_n], write {task, version, end, "
        "machine, numa, pages, run_lo, run_n}; payload arrays sig u64 (as the answer's signatures), run_seg / "
        "run_off / run_cnt u32 (Σ run_n of reads, win, fa_write, write), gen_page i32 (Σ count of gen_reads)",
        "answer": "status (ok|wait|gone), rid, grant, version, hit (granted end: smaller than asked = the load-"
        "failure path), reads [[first, count, machine, numa, move 0|1, runs], ...] (from host grains) and "
        "gen_reads [[first, count, instance, rank, generation, pages], ...] (from a gen rank's HBM: pages "
        "per FA block as its gen_end named them; verified before use: the reader's pluggable gen source "
        "-- NIC GPU-direct or a fabric copy engine -- lands them in this machine's host landing pad, the "
        "mover checks them against the writer signatures (payload), only then H2D; no kernel on any "
        "lockstep card; a read count holds the gen's pages until load_done), gen_read_at [[at_s, "
        "done_s], ...] aligned with gen_reads (relative s from this answer: when the reader may start "
        "pulling the row, and by when the row's bytes are covered at its rank's egress rate -- the reader "
        "spreads the row's pulls over that span, never faster), eta_s (relative s: every gen read of this "
        "grant covered, the latest done_s; with a wait: the waited segment's eta plus the gen reads behind "
        "it; absent when unknown or no gen read), eta_bytes (the grant's gen-read bytes), wait [first, "
        "wait_s, reason, no_eta] or null -- reason landing_ctx | landing_gen | landing_host | sig | "
        "window (| egress), what block `first` waits for; no_eta true: no landing or pull of it is on its "
        "way (no task: wait_s a guess -- a signature, a row whose gen_end is not in, a window nobody "
        "writes), the context rank's cost rule may bind again clamped there (a lookup with max_end at "
        "`first`) instead; false: wait_s is its ETA; a two-element wait (an older directory) reads as "
        "reason unknown, a three-element one as no_eta not said (the answer's eta_s decides) -- only for "
        "a segment landing, a signature not in, or a window; never for the gen "
        "egress (reserved instead: a bind books its whole gen-held range on each rank's egress, first come "
        "first served, and a grant returned unread gives its booking back), win [end, machine, numa, "
        "pages, runs] or null (the window read, always a copy), write "
        "{task, version, end, machine, numa, pages, runs} or null (where the new end's window goes), "
        "fa_write [[task, version, first, count, machine, numa, runs], ...] (the new FA blocks, written "
        "by this context rank into its own machine's arena: always in copy mode; in unique mode when "
        "the chain is predicted inclusive -- score = private bytes x expected decode below the gen "
        "instance's threshold -- so the gen's D2H budget goes to exclusive chains only); payload: the "
        "writer's signatures, 8 B per granted FA block in `reads` order, then one per window page, then "
        "one per FA block in `gen_reads` order (every gen-owned block was signed when it was written: "
        "resumed blocks by an earlier writer, the turn's new blocks by this turn's sig); with victim pages "
        "also victim_reads [[first, count, instance, rank, [[slot, generation], ...]], ...] (FA blocks in "
        "a lender's lent pages) and victim_win [end, instance, rank, [[slot, generation], ...]] or null "
        "(the window, when the lender holds it): read over the NIC like gen_reads, the generation word "
        "of every slot read before and after the pages and equal to the value here, else the read is "
        "void (the lender's allocation took the slot back) and the request recomputes; their writer "
        "signatures follow the gen_reads ones in the payload, FA blocks then window pages",
    },
    "load_done": {
        "->dir": "rid, grant: the copies of this grant ran (read counts -1; a moved segment's pin stays "
        "until the hand-off, I14; a gen_reads count -1 lets the gen's release go once landed); "
        "used [[first_block, count], ...]: the FA blocks this pass's loads wrote from the pool "
        "(host, gen and device reads; sorted, disjoint; [] nothing; never what it served from its "
        "own GPU tree or recomputed), the directory takes each grant's own part (I60); "
        "unreadable [[kind, source, why, [[first, count], ...]], ...] (TRTLLM_KV_POOL_LOAD_LIVENESS "
        "on the context rank; one row per source a grant could not read, merged): kind gen | victim "
        '| device, source "instance/rank" (a gen_reads / victim_reads row\'s) or '
        '"machine/location" (a device arena\'s), why timeout | unsafe | failed | refused | '
        "not_ready, the grant's blocks from it that it recomputed (never in used) -- the directory "
        "loses them there and quarantines the source (I84)"
    },
    "verified": {
        "->dir": "the mover's result of a read-back: rid, meta {grant} or {grants} (stage pad: a "
        "gen_reads piece checked in the landing pad before any use -- a failure voids the SOURCE "
        "unit's objects and counts gen_read_bad, never verify_bad on the reader's request), ok, "
        "mismatch, mismatch_pages (page indices in grant order: FA pages, then window pages); a "
        "pad pull's: pull, timed_out (its read ran past its timeout: the rank retires the slice), "
        "meta {slice, gen} as the task named them (the reservation the answer is for)"
    },
    "pull_ended": {
        "->engine": "task (the pad pull's, answered `verified` pull unsafe with `ends`), rid, group, pages, "
        "mover, pull unsafe, ended, ok false, error; the directory never hears it"
    },
    "sig": {
        "->dir": "the mover's result of signing new FA blocks: rid, group, pages, meta {first: block ordinal of "
        "the first page}, ok, nonfinite; payload: 8 B per page (never registered unless ok)"
    },
    "win_landed": {
        "->dir": "the mover's result of signing a window write: rid, group, pages, meta {task: the "
        "bind answer's write.task}, ok, nonfinite, regions; payload: 8 B per page"
    },
    "handoff": {
        "->dir": "rid, fa_end (FA write ahead: the end of the write targets the context rank had; one "
        "planned past it is given up), used (as moved's: the exclusive moves and "
        "gen moves take only segments wholly "
        "inside it, I60), local (the FA blocks it served from its own GPU tree -- never loaded, "
        "never computed -- as [[first_block, count], ...]: never counted as recomputed misses), "
        "gen [instance, rank, unique_rid], blocks (the prompt's full blocks), "
        "loaded (blocks "
        "[0, loaded) loaded and used; default the granted hit), signed_from (required: the block "
        "from which its writer signs every block -- above what it loaded, what its save dedupe left "
        "out and any save that found no ring grains; rows below it never become the request's new "
        "rows: a prefix whose rows went since its lookup gets no new end, counted "
        "handoff_unsigned_prefix; a hand-off without it is refused, I22), want_drop (M3), max_new "
        "(the request's maximum new tokens), short_tail (its new end's window was given up because "
        "the snapshot lacked the bottom of its rewind tail: its new blocks are not registered, "
        "counted short_tail_ends / short_tail_blocks, and a later turn recomputing them "
        "miss_short_tail), copy (TRTLLM_KV_POOL_CTX_COPY: {blocks: n} -- the payload "
        "is n int32 base pages of the FA group for blocks [0, n), -1 where none, then n u64 "
        "generation words as they were at the hand-off: the ctx rank's pages of the chain stay "
        "readable over its ctx_source until copy_done), rebased (TRTLLM_KV_POOL_REBASED_HANDOFF: "
        "[[first, count], ...] full-attention blocks a commit rebased onto another page of the "
        "context rank's own reuse tree after the pool's books named theirs -- another byte version "
        "of the same tokens goes to the gen: out of used, the pool's host copy stays, the gen's copy "
        "is a duplicate, never pulled or attached under the pool's signature), win_abandoned "
        "(TRTLLM_KV_POOL_WIN_REASK: the new end's window is not whole -- no_target, short_tail, "
        "not_whole, save_error, sign_refused, dropped_step, pass_abandoned: no resumable end there). "
        "The directory decides here, selective "
        "exclusivity (the "
        "default: the gen's only push is D2H into its own machine's arena, about "
        "2.5-3 GiB/s per GPU within a +0.5 % step tax): expected decode = max_new / tok_per_step x "
        "step_s of the gen's instance (phase 1); score = the chain's private bytes x expected "
        "decode; exclusive (the host copies go, the gen owns the chain and pre-copies it at the "
        "strict per-step quota, past the decode's end if need be: no deadline, its unlanded blocks "
        "stay readable on the gen) only when score >= the instance's threshold; else inclusive (the "
        "host copies stay, the gen owns only the delta: the turn's new FA blocks, none when the bind "
        "had them written through by the context rank; window pages are always the context rank's "
        "bind write)"
    },
    "drop_ok": {
        "dir->": "rid (M3: registered, the context rank may drop the chain); sent only on want_drop, and only "
        "when the hand-off registered the request's end (its unit live) -- never for one whose "
        "signature was refused or conflicted, whose window is gone, whose prefix is unsigned, or "
        "whose end another request registered first (drop_ok_withheld): its copy may be the only "
        "one"
    },
    "precopy_plan": {
        "->dir": "rid, gen [instance, rank, unique_rid], pages (most pages to plan now; default all), step_s "
        "(the gen's measured decode-step EMA in seconds), tok_per_step (its measured tokens-per-step EMA: "
        "with MTP one step makes more than one token), step_windows [[window, active_median_s, "
        "active_n, quiet_median_s, quiet_n], ...] (the step medians of the quiet windows completed since "
        "its last report) and with them pooled {quiet_p99_s, active_p99_s, quiet_n, active_n, windows} "
        "(p99s over all steps of the last 10 completed windows: one window's ~55 quiet steps alone are "
        "noise; the directory takes the median over ranks); asked by the generation rank when its "
        "pre-copy is due (grains are reserved only from "
        "then), again after its copies ran while `left` > 0, and after a `retry`",
        "answer": "status (ok; wait: the hand-off is not registered yet or there is no room, ask after wait_s; gone), "
        "rid, quota_bps (the instance's pre-copy budget per rank in bytes/s, adaptive on the measured "
        "gen step: from TRTLLM_KV_POOL_PRECOPY_GIBPS, x0.85 while the incremental tax -- active over "
        "quiet step medians of the last 10 windows -- is above 0.4 % or the p99 tax (pooled active over "
        "pooled quiet p99, median over ranks) above 1.5 % (a margin under 0.5 / 2 %; quiet "
        "pauses the pool's write-back only, never hand-offs or change-2 reads), "
        "x1.1 only while both are under half that, within [0.5, 8] GiB/s), "
        "quiet [period_s, quiet_s, t0] (every rank's step quota is 0 while (time.time() - t0) mod "
        "period_s < quiet_s: the tax's baseline), quota_bytes and quota_epoch (what one decode step of "
        "every rank of the instance may pre-copy, I9: computed only here, quota_bps x the shortest "
        "step_s the instance's "
        "ranks reported in the last 10 s, in whole 4 MiB units; a new epoch only when that moves down "
        "by one unit or up by two; a rank keeps the highest epoch it was answered and computes none of "
        "its own; 0 / 0 on wait and gone; a new budget or quiet schedule is a new epoch), due_s, left "
        "(pages not planned yet, blocks being pulled included; when only pulls remain, wait_s = "
        "max(plan_eta_s, time to the expected decode end), or plan_eta_s once the decode ended), tasks "
        "[[task, version, first, count, machine, numa, runs], ...] (first "
        "/ count in prompt blocks; runs cover the task's pages back to back; machine is always the "
        "generation rank's own: no write crosses machines, readers pull); keep_flow [E bytes/s, paused "
        "0 | 1, paused seconds in all] (status ok, keep_on_gen with the directory's keep_flow: the asking "
        "rank's E, whether its keep is paused and for how long, for its stats line)",
    },
    "copied": {
        "->dir": "rid, tasks [task, ...] (their copies ran), failed [task, ...] (their copies failed: grains "
        "quarantined, I11), drained [task, ...] (no write of these can still land: frees their "
        "quarantine; a context rank names its window write task here after a `lost` without drained)",
        "dir->": "to the slot machine's mover: task, rid, version, group, pages [[[numa, segment, offset, count], "
        "...] per page], machine; payload: the writer's signatures, 8 B per page (to a mover that said "
        "cols: numa and the columns sig, page_run_lo, run_seg, run_off, run_cnt instead, module doc)",
    },
    "landed": {
        "->dir": "the mover's result of a landing check: task, rid, version, ok, nonfinite, bad_pages, regions, "
        "mismatch_pages, error; for a pull also pull (read | refused | failed | unsafe): read and ok -> "
        "the host owns the blocks; read and not ok -> the source is void; refused or failed -> the grains "
        "are freed and the pull retried (once: a second failure loses the blocks, no generation rank "
        "writes in pull modes); unsafe or no answer -> the grains stay quarantined to that mover "
        "(an unsafe answer keeps them until that mover's next answer on the same task -- it sends one "
        "more landed, pull failed, once the read really ended -- or until its link closes); or a mover's "
        "ok ones merged: batch [{the fields of one landing but mover}, ...], mover -- each row taken as "
        "the landing it is, in its order (only ok rows, no payload: a failed one goes alone, at once); "
        "to a directory that said cols, the rows of one group as columns (module doc, `expand_cols`)",
        "dir->": "to the generation rank: rid, tasks [[task, first, count, ok, retry(, cause)], ...] (cause, task-0 "
        "rows only, optional: pull -- a pull of them landed --, moved -- a next turn's load took them "
        "along (gen_move) --, lost -- the pool gave them up): ok -> the host owns "
        "these blocks, release their pages (sent only once no reader holds them: a gen_reads read count "
        "delays it); not ok, retry -> refused, keep the pages and ask for a new "
        "plan; not ok, no retry -> the pool gave these blocks up, release their pages (task 0: blocks "
        "given up outside a landing, e.g. their end unit was voided; a give-up row naming a task is "
        "always followed by a task-0 row for the same blocks, I20; a pull's landing releases the gen "
        "with task-0 rows)",
    },
    "gen_end": {
        "->dir": "rid, gen; the first one also generation (this unit's: its pages are immutable from now on) and "
        "pages {group: [page index of block k, ...]} for its gen-owned FA blocks, so readers can read them "
        "where they are (-1: not readable here -- landed before the end, or never this rank's; {} when "
        "everything landed already); sent again until an answer heard them, never after; may be asked "
        "again (each answer is the hold list of that moment)",
        "answer": "status (ok|gone: release everything), rid, hold [[first, count], ...] (keep these pages until "
        "`landed` and until no reader holds them; everything [0, blocks) while the hand-off is not "
        "registered yet)",
    },
    "lost": {
        "->dir": "rid, why, side (ctx|gen), drained (bool: no copy or signing of THIS sender for the request "
        "can still touch the arena; another rank's copies are not covered; drained frees that "
        "sender's quarantine for the request's tasks, also after the tombstone, I20), scope "
        "(optional, ctx: `moved` -- only the segments its `moved` made its own are gone, the request "
        "runs again under the same id, e.g. a failed load's restart; absent: the whole request)",
        "answer": "with a seq only (a request): status ok, rid -- sent after the directory voided the request's "
        "units and tombstoned it (the moved scope: after its moved segments went), on every path: "
        "killed now, already tombstoned, an unknown rid (tombstoned now), the moved scope",
    },
    "moved": {
        "->dir": "a context rank's push in load-is-move only (M4), never answered: rid, used (as load_done's: "
        "the union over this run's loads; only segments wholly inside it and inside their grant's "
        "load_done used move, I60), grants [grant, ...] "
        "(binds of the request whose loads passed a read-back of every page -- every `verified` ok -- "
        "with its first prefill pass run, I14: never at bind, never for a load still waiting to "
        "compute). For each private segment those grants move that is still host-owned and bound to "
        "this request the directory makes the request (CTX) the owner and releases its host copy (I3: "
        "free once no reader holds it); at the hand-off every such segment becomes the generation "
        "rank's, whatever the exclusivity decision; a `lost` from then on loses it (its units are "
        "void, recomputed). Sent once per bind"
    },
    "pull": {
        "dir->": "task, rid, version, group, machine, land true, pages [per-block grain runs], source "
        "{instance, rank, generation, pages}, timeout_s (shorter than the task's due time: the mover "
        "still checks after the read); payload: the writer signatures, 8 B per page (to a mover that "
        "said cols: as copied's, the source's pages the column src_page i32); sent only to a "
        "mover whose hello export says writeback, planned here from free space, paced at the "
        "instance's pull budget P and drawn from the gen rank's egress bucket only while it stays "
        "at least half full (reads first)"
    },
    "room_eta": {
        "dir->": "eta [[rid, first block, pages, seconds until its expected landing with its check, "
        "negative once overdue], "
        "...]: every pull of the rank's HBM in flight, in the order they went out (expected "
        "landing: after the rank's pulls before it, at its P x (1 - quiet share)); sent after "
        "each room of the rank while keep_budget is on"
    },
    "room": {
        "->dir": "a generation rank's push in pull_lazy, and in pull with keep_budget (TRTLLM_KV_POOL_KEEP_BUDGET"
        "=1: answered room_eta); otherwise never answered (instance and rank: its hello). "
        "total_pages, free_pages: its full-attention pool group's pages (one per block: the "
        "directory's page unit) and those an allocation can take now (the KV cache manager's "
        "`available`); need_pages: the free pages a refused admission needed in all -- free at the "
        "refusal plus its shortfall -- the largest since the last report "
        "in full, else the largest one halved every 10 s (refusals: the gen-init headroom gate's, "
        "TRTLLM_SCHED_GEN_GROWTH_RESERVE_TOKENS, and an allocation that failed); held_finished_pages: "
        "the pages its held finished requests keep allocated, prompt blocks not released yet and their "
        "decode's own pages (what releasing all of them frees); win_total_pages, win_free_pages, "
        "win_need_pages, win_held_finished_pages: the same for its window pool group in that group's "
        "pages, all 0 without one (a held finished request keeps its window pages until it is released "
        "whole -- on Muse Spark this group binds first -- unless its rank gave them back at the decode's "
        "end, TRTLLM_KV_POOL_GEN_RELEASE_WINDOW with a release_block_pages that takes window groups: "
        "they are never the pool's, the next turn's window is the context rank's bind write); "
        "held_finished: its finished requests held now. With keep_on_gen and keep_flow "
        "(TRTLLM_KV_POOL_KEEP_FLOW, on unless 0) also admit_bps -- D, the FA bytes this rank's "
        "admissions took a second, its own, an EWMA of TRTLLM_KV_POOL_KEEP_FLOW_TAU_S (45 s) -- and "
        "grow_bps -- its live decodes x tokens a second x FA bytes a token (the directory keeps H "
        "seconds of both free and pauses the rank's keep while D > rho x E). With keep_on_gen and "
        "TRTLLM_KV_POOL_KEEP_PAD_RELEASE (on unless 0) also pad_short: 1 when the rank has no live "
        "request, holds finished chains and some pool group has no room for the attention-DP pad "
        "dummy (its pages are that group's need then): the directory releases its oldest kept chain. "
        "Sent when a group's free share or need moved by >= 1 % of its total, a group's shortness "
        "(free < need) flipped, or held_finished changed, since the last report; at least every 1 s; "
        "never two within 0.1 s"
    },
    "arena_revoke": {
        "->dir": "arena_id: the sender's own device arena ('<machine>/gpu<d>'), its own writes into it "
        "stopped. No write goes there any more; the writes into it fail (the owner's at once, "
        "another writer's grains quarantined until it drains); its rows go, their units void "
        "(a row a load still reads goes at its load_done)",
        "answer": "status ok | refused (not a device arena of the sender), arena_id; later the push "
        "`revoked`. A rank that leaves meanwhile takes the arena with it (as any owner)",
    },
    "revoked": {
        "dir->": "arena_id: nothing references its grains -- no row, write, read or quarantine: the owner may "
        "unmap it (the exports' push names it gone)"
    },
    "host_prefix": {
        "->dir": "lengths [blocks per chain], at most HOST_PREFIX_CHAINS chains and HOST_PREFIX_BLOCKS "
        "blocks together; windows (optional, per chain "
        "a point within it: the deepest one whose window the rank's tree holds; 0: none); tail "
        "(optional: the rank's rewind tail, blocks); payload: the chains' block hashes "
        "(HASH_BYTES each) back to back, sum(lengths) of them. No state changes, no age is "
        "touched",
        "answer": "status ok | refused (malformed, or too many chains), host [per chain: its leading "
        "blocks the pool holds now -- rows owned by the host, in a host or device arena], "
        "owners [per chain: run-length rows [count, kind, where] over its blocks -- host (rows "
        "the host owns, OWNED; where: its machine), gen (rows a generation rank owns, landing "
        "or held; where: instance/rank), victim (rows a victim lender holds in lent pages; "
        "where: the lender's machine), inflight (rows on their way to the host: a context "
        "rank's pages own them -- copy-mode writes, load-is-move -- or the host's grains "
        "still land), none (no one else; where: why -- leaving, or the miss bucket of the "
        "row the chain left the tables at, unregistered if none is remembered)], win (with "
        "windows: "
        "per chain who holds that point's window -- host (an end whose own tail holds the "
        "point, its window owned in a host arena), victim (that window in a victim lender's "
        "lent pages), gen (a generation rank still decodes the request whose "
        "chain ends there: an upper bound), inflight (such an end's window still landing), "
        "none)",
    },
    "lend_source": {
        "->dir": "victim_source (as in hello): the rank becomes a lender (victim_lender.py)"
    },
    "ctx_source": {
        "->dir": "ctx_source, shaped as victim_source: kind nixl, name, desc (hex), spans [[base, bytes, "
        "device]], regions {fa group: [[base, stride, size]]} (page p of region r at base + "
        "stride x p), page_bytes {group: bytes}, register_s, gens {fa group: [host address, "
        "slots]} (a page's word at address + 8 x page, registered as DRAM with the same agent); "
        "no answer. A rank that never sends it has no readable copies"
    },
    "copy_done": {
        "dir->": "rid: lower that hand-off's copy (reprioritize its blocks to the tree's 35); no answer "
        "(the ctx rank lowers it on its own ctx_copy_s after the hand-off too)"
    },
    "lend_offer": {
        "->dir": "pages {group: count} the rank can lend now (free pages above its admission reserve, "
        "minus what it lends already), total {group: pages} and inflight_p99 {group: pages} (the "
        "p99 of its own in-flight pages: the directory never lends more than total - "
        "inflight_p99 of a group at once, I27); the latest offer replaces the last"
    },
    "victim_move": {
        "dir->": "task, version, objects [{kind seg|win, key (hex), version, group, pages, runs [[numa, "
        "segment, offset, count], ...] in this machine's arena}], timeout_s; the directory "
        "pins the host copies until the answer or the timeout"
    },
    "victim_landed": {
        "->dir": "task, ok, objects [{key (hex), version, slots [[slot, generation, tag], ...] per "
        "page}], error; ok false: nothing was lent (the host copies are kept)"
    },
    "victim_lost": {
        "->dir": "tags [...] (revoked or given back since the last report): their objects' units are "
        "void"
    },
    "victim_free": {
        "dir->": "tags [...]: release them; no answer (a tag already revoked is ignored)"
    },
}


def pack_u64(values: Sequence[int]) -> bytes:
    """Signatures on the wire: 8 B little-endian each (mover.pack_sigs)."""
    return struct.pack(f"<{len(values)}Q", *[int(v) & 0xFFFFFFFFFFFFFFFF for v in values])


def unpack_u64(blob: bytes) -> List[int]:
    if len(blob) % SIG_BYTES:
        raise ValueError(f"{len(blob)} B of signatures is not whole 8 B words")
    return list(struct.unpack(f"<{len(blob) // SIG_BYTES}Q", blob))


#: cols v1 (the module doc): the dtypes an array may have, little-endian, by their wire names
COL_DTYPES = {"u64": "<u8", "i64": "<i8", "u32": "<u4", "i32": "<i4", "u16": "<u2", "u8": "u1"}
COLS = 1  # the version a peer names at hello (`cols`)


def pack_cols(
    header: Dict[str, Any], arrays: Sequence[Tuple[str, str, Any]]
) -> Tuple[Dict[str, Any], bytes]:
    """cols v1: (the header with `cols` [[name, dtype, count], ...], the payload) of `arrays` [(name, dtype, values),
    ...] in that order (values: a numpy array or a sequence of ints), each from an 8-byte-aligned offset."""
    import numpy as np

    out, cols, off = [], [], 0
    for name, dtype, values in arrays:
        if dtype not in COL_DTYPES:
            raise ValueError(f"cols: dtype {dtype!r} of {name!r} (one of {sorted(COL_DTYPES)})")
        a = np.ascontiguousarray(values, dtype=COL_DTYPES[dtype])
        pad = -off % 8
        if pad:
            out.append(bytes(pad))
            off += pad
        raw = a.tobytes()
        out.append(raw)
        off += len(raw)
        cols.append([str(name), dtype, int(a.size)])
    return dict(header, cols=cols), b"".join(out)


def unpack_cols(header: Dict[str, Any], payload: bytes) -> Dict[str, Any]:
    """cols v1: {name: a read-only numpy view into `payload`} of the header's `cols`; ValueError if they do not tile
    the payload exactly (8-byte-aligned starts, zero padding)."""
    import numpy as np

    mv = memoryview(payload)
    out, off = {}, 0
    for spec in header.get("cols") or ():
        name, dtype, count = str(spec[0]), str(spec[1]), int(spec[2])
        if dtype not in COL_DTYPES or count < 0 or name in out:
            raise ValueError(f"cols: bad entry {spec!r}")
        off += -off % 8
        dt = np.dtype(COL_DTYPES[dtype])
        end = off + count * dt.itemsize
        if end > len(payload):
            raise ValueError(f"cols: {name} [{off}, {end}) past the payload's {len(payload)} B")
        out[name] = np.frombuffer(mv[off:end], dtype=dt)
        off = end
    if off != len(payload):
        raise ValueError(f"cols: the arrays end at {off} B, the payload has {len(payload)}")
    return out


#: cols v1's landed batch (the module doc): each ok landing a row of these columns, in this order; the *_us columns
#: carry the answer's *_s fields in microseconds
LANDED_COLS = (
    ("task", "u64"),
    ("ok", "u8"),
    ("nonfinite", "u8"),
    ("bad_pages", "u32"),
    ("mismatch_pages", "u32"),
    ("pages", "u32"),
    ("elapsed_us", "u32"),
    ("read_us", "u32"),
    ("busy_us", "u32"),
)


def expand_cols(header: Dict[str, Any], payload: bytes) -> List[Dict[str, Any]]:
    """A landed batch in columns (cols v1, LANDED_COLS) as the rows of its JSON form, each with the fields a directory
    reads of a landing: task, ok, nonfinite, bad_pages, mismatch_pages, pages, elapsed_s / read_s / busy_s (from the
    microsecond columns), and the header's group and regions. ValueError if the columns are not LANDED_COLS or not all
    of one length."""
    cols = unpack_cols(header, payload)
    if [(str(c[0]), str(c[1])) for c in header.get("cols") or ()] != list(LANDED_COLS):
        raise ValueError(
            f"cols: a landed batch's columns are {[n for n, _ in LANDED_COLS]}, not "
            f"{[c[0] for c in header.get('cols') or ()]}"
        )
    n = len(cols["task"])
    if any(len(v) != n for v in cols.values()):
        raise ValueError(
            f"cols: a landed batch's columns of {sorted({len(v) for v in cols.values()})} rows"
        )
    values = {name: cols[name].tolist() for name, _ in LANDED_COLS}
    group, regions = header.get("group"), [list(r) for r in header.get("regions") or ()]
    rows = []
    for i in range(n):
        row = {
            name: values[name][i]
            for name in ("task", "nonfinite", "bad_pages", "mismatch_pages", "pages")
        }
        row.update(
            ok=bool(values["ok"][i]),
            elapsed_s=values["elapsed_us"][i] / 1e6,
            read_s=values["read_us"][i] / 1e6,
            busy_s=values["busy_us"][i] / 1e6,
            group=group,
            regions=[list(r) for r in regions],
        )
        rows.append(row)
    return rows


def split_pages(
    runs: Sequence[Sequence[int]], pages: int, grains_per_page: int
) -> List[List[List[int]]]:
    """Per-page runs of an object whose `runs` ([numa, segment, offset, count]) cover its pages back to back."""
    out: List[List[List[int]]] = []
    page: List[List[int]] = []
    need = grains_per_page
    for numa, seg, off, count in runs:
        numa, seg, off, count = int(numa), int(seg), int(off), int(count)
        if (
            need == grains_per_page and count >= need
        ):  # its whole pages at once (a pull's 64: a run or two)
            k = count // need
            out.extend([[[numa, seg, o, need]] for o in range(off, off + k * need, need)])
            off, count = off + k * need, count - k * need
        while count > 0:
            take = min(count, need)
            page.append([int(numa), int(seg), int(off), int(take)])
            off, count, need = off + take, count - take, need - take
            if need == 0:
                out.append(page)
                page, need = [], grains_per_page
    if page or len(out) != pages:
        raise ValueError(
            f"runs of {sum(r[3] for r in runs)} grains are not {pages} pages of {grains_per_page}"
        )
    return out


#: The TCP frame of the directory (the mover's frame layout): [header length u32][payload length u64][JSON][payload].
FRAME = struct.Struct("<IQ")
MAX_HEADER = 64 << 20
MAX_PAYLOAD = 1 << 30
#: Frames this large are logged on both ends; the client sends them (and every hello) with a deadline of their own.
LARGE_FRAME_BYTES = 1 << 20


def pack_frame(header: Dict[str, Any], payload: bytes = b"") -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode()
    return FRAME.pack(len(raw), len(payload)) + raw + bytes(payload)
