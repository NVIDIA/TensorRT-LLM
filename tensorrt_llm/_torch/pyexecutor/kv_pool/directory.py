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
"""The pool's directory: one process for the whole pool that knows every object's one owner,
its read count, its version, its age and its writer-side signatures -- never its bytes.

`Directory` is a pure state machine: `handle(msg, payload)` returns the messages to send as (destination peer, msg,
payload), `tick(now)` runs the timeouts; no socket, no thread, no clock of its own (`clock=`). `DirectoryServer` is
a single-threaded selector loop over TCP around it (TCP_NODELAY, `protocol.FRAME` frames, an address file written
atomically, one stats line per minute). Field lists of every message: `protocol.FIELDS`.

Tables
- Segment rows (`_Seg`, keyed by the chain hash of their first block): a run of <= `segment_blocks` blocks of one
  chain with every block's hash and signature, the owner (HOST: a grain run of one (machine, NUMA) arena; GEN: a
  generation rank's request; CTX: a context rank writing it, copy mode), state LANDING / OWNED, version, the end units
  that use it, the last real use, and the request that moves it at its hand-off (pinned, I14). A segment is cut in
  two where a chain forks inside it or a unit ends inside it, so every unit's path is whole segments.
- Window rows (`_Win`, keyed by the end block's chain hash): the window snapshot's pages (rewind tail included), their
  signatures and grains (7 per page), state, version.
- End units (`_Unit`): a window plus the path of segments [0, end); parent, children (every end registered below it
  on its chain, whenever it registered), age (its last touch: registration, a part or its window landing, lookup,
  bind, load_done, decode end), `pending` (parts not owned by the host yet). Segments used by one unit only are its
  own. Eviction takes whole leaf units that nobody reads and nothing lands into, oldest first, ties tail-first (I7):
  a unit with an end below it is never a victim and a victim takes only its own rows (I17), its window and its rows
  go together (I18) -- nothing becomes unreachable or stranded (`reachability`).
- Grain arenas (`GrainArena`): per (machine, NUMA) a free list of 0.5 MiB grains: free extents that never cross an
  arena segment, in power-of-two bins; an object gets one contiguous run when one is free, else contiguous pages (2
  grains a FA page, 7 a window page), else single grains. Every grain has a state (free / writing / owned / read /
  released / quarantined).
- Host copies (`_Host`): the grains of one object plus their readers (grants) and in-flight copies (a writer's copy
  or a landing check). A copy that leaves its object is "released" and goes back to the free list only when both
  are 0 (I3); a copy of a failed or timed-out transfer is quarantined until its writer's link closes or the writer
  says it drained (I11).
- Grants (`_Grant`): what one `bind` gave a context rank to read; tasks (`_Task`): writes into host grains -- a
  generation pre-copy, a context window write, a copy-mode FA write -- each with the version it was made at.

Writes and the pre-copy budget. No write crosses machines (I15): a generation
rank's pre-copy lands in its own machine's arena, on the NUMA node of its GPU (the `numa` every rank's hello names:
required, one of its machine's arena nodes, I21); a context rank's window write and
FA writes (copy mode, a chain predicted inclusive) land in its own machine's; readers pull. No room there after
evicting there (oldest first) -> `wait`. Each generation instance has one write-back budget per rank (`quota_bps`,
starting at `precopy_gibps`): B, its ranks' pre-copy rate, in d2h mode; P, the rate the movers pull from each of its
GPUs, in pull mode (M1b; P is also capped by the egress ceiling, and pulls by what reads leave of it). One controller
adapts it every `tax_every_s` on the incremental step tax its ranks measure: active over quiet step medians, and
pooled p99s -- down above 0.4 % / 1.5 %, up only while both are under half (TAX_HIGH). Quiet is `quiet_s` of every
`quiet_period_s` and pauses the pool's write-back only: the ranks' step quota is 0 and no pull of their HBM is
granted; hand-offs and gen reads go on (gen reads in quiet are counted, `gen_reads_in_quiet_bytes`: how much of the
baseline they are). Its per-step quota, `quota_bytes`, is whole `quota_unit`s of B x its step (the shortest `step_s`
its ranks reported in the last `step_fresh_s`, else `precopy_step_s`), with a new `quota_epoch` only one unit down or
two up, or on a new budget (I9: one value per instance epoch). Everything that reads a gen GPU's HBM -- gen reads,
next-turn reads, pulls -- shares one egress bucket per GPU, `gen_egress_bps` (16 GB/s: a hard ceiling, not the
operating point) with `gen_egress_burst` banked.

Selective exclusivity. A chain's private bytes are the segments of its resumed prefix that would move plus its new
blocks; its score, private bytes x the expected decode (max_new / tok_per_step x the instance step). At the bind
(unique mode) a chain scoring under the threshold of the most conservative generation instance is predicted
inclusive: the context rank writes its new blocks (fa_write, as in copy mode), nothing moves, the generation rank owns
nothing of it. Any other chain is a candidate; at the hand-off it is exclusive -- its private segments move, the rank
pre-copies the whole chain at the per-step quota, past its decode's end if need be -- when the score still holds; else
it is inclusive and its delta (the new blocks) is the rank's, late. No deadline: what has not landed is read where it
is. The threshold follows what the ranks will copy (exclusive chains, deltas) against B (`theta_every_s`), which
bounds the long-run D2H. The plan is due at the expected decode end.

Gen-held reads. A request's first gen_end names its generation and its HBM pages; from then on its
gen-owned segments are readable there: lookup answers them ready (kind gen, wait_s 0), bind grants them as gen_reads
with their writer signatures (the reader checks them before use; a segment whose writer `sig` is not in yet is answered
wait). Each such copy has a read count (load_done ends it); the generation rank's release of those pages -- the `landed`
note, ok or given up -- waits until it is 0, and gen_end hold lists keep them meanwhile (I16). Every reader of a gen GPU
together draws on its egress bucket (`GenEgress`, `gen_egress_bps` with `gen_egress_burst` banked): a bind
books its whole gen-held range on each rank's bucket (`reserve`: first come, first served, the bucket in debt for the
ones behind) and grants it at once with the schedule -- gen_read_at [at_s, done_s] per row, eta_s / eta_bytes for the
grant -- the reader pulls no faster; a grant returned unread gives its booking back (once: answered `wait` past what
the bucket held, 256 MiB a round trip, ctx gave up every gen-held tail past ~20 k blocks). `egress_book` False
(TRTLLM_KV_POOL_EGRESS_BOOK=0): that wait again (egress; landed by then, it is read from the host).
The same bucket is the hook for M1b's NIC-pull write-back: `egress.take("instance/rank", bytes)` returns 0.0 (taken) or
the seconds until those bytes may go.

Write-back by pull (M1b, `gen_writeback` pull; shapes settled with the data-plane side). In pull modes no generation
rank ever writes (no pre-copy, no fallback to one: gen-side writes are out of every pull mode);
movers take land pulls (their hello export said `writeback`: their arena is registered with their NIXL agent), and
what none of them can pull is lost -- its next turn recomputes it --, counted by cause (pull_lost_<cause>_blocks): a
pull that failed again (after_retry; pull_lost_after_retry counts the segments), a writer sig that has not come
sig_wait_s after the decode ended (sig_timeout), a rank without a gen source (unreadable; its hand-offs keep their
prefix on the host), a page its gen_end did not name (unheld), no mover that lands pulls (no_puller). Once the first
gen_end named the pages, a `pull` order {task, rid, version, group, machine, land, pages, source {instance, rank,
generation, pages}, timeout_s} goes to such a mover -- of a machine with less than `pull_inflight_bytes` in flight,
by the room rule below, its source rank's own machine last among those with free room for the chain, ahead of any
eviction (NIC loopback costs the gen GPU more than a read from another machine; never while a busy machine has free
room for it; counted pull_source_fallback); when none has room, the pool's one LRU over all of them, the source's too
(otherwise a generation machine's arena can hold a large share of the host pool and stay empty;
`pull_source_rule` evict, the old rule: the source only when no other machine can take the chain, even by evicting,
never while another is only busy; never: not the source at all -- no NIC loopback pull, the chain waits for another
machine (counted pull_source_excluded), as mismatching pages were seen on loopback pulls; with
`pull_near` on, none of these) -- the writer signatures as payload, at most
`pull_task_bytes` a task, round-robin
over the gen ranks, at most the instance's budget P per GPU (a bucket of max(a task, P x `pull_burst_s`), plus what
the last quiet part held back: P on average over the quiet schedule), never in the instance's quiet part, and only
while the gen GPU's egress bucket stays at least half full (reads first). Pulls are planned at every tick and, from a
landing, a hand-off, a gen_end or a room, at most every `pull_plan_gap_s` (a plan at every one of them,
270 a second in a run, each replanning every rank and reservation, was 75 % of the directory's time; with a plan
only every 0.1 s tick the egress bucket's half -- 128 MiB a plan -- would cap a GPU's pulls near 1.3 GB/s). The
planner's caches (`pull_plan_cache`) keep the pulling movers, each machine's arenas, each chain's rest to pull and
each machine's bytes in flight between plans; off, every one is recomputed at each use -- the plans are the same
(the world tests hold them to it). A plan of an ended request whose blocks the movers pull is asked again every
`pull_recheck_s` only: its rank releases on the landings' task-0 rows. The pull holds
the copy's read count (I16); its timeout_s is shorter than its deadline. Its `landed` (`pull`): read and ok -> the
host owns the blocks and the rank releases them on a task-0 row (the task is not the rank's); read and not ok -> the
source is void; refused / failed -> the grains are free at once; unsafe, or no answer by the deadline -> they stay
quarantined to that mover until its last word on the task or its link closes. Pulled again once: a second failure
(`max_attempts`) loses it. A plan counts every block the rank owns in `left`: the rank holds them and asks again, after
the decode's expected end, until they landed. A chain's first pull reserves room for all of the chain still to pull
in one destination arena (`_resv`; after evicting there, the room valve as for any pull): its segments' pulls take
their grains from that reservation, and a failed one gives them back -- so a chain never ends half landed, its landed
parts unevictable (their end is not whole) and its rest with nowhere to go (I31). A chain no arena takes whole waits
(held, or pending), counted (pull_chain_waits); one larger than every destination arena goes segment by segment
(pull_chain_oversize). Verified landings are counted per destination machine (pull_landed_by).

The hold valve (pull mode, `hold_valve`; ranks were measured holding 19.5 % of their FA pool at
p99). What a generation rank holds for the pool alone -- the pages of its ended decodes it still owns, not landed --
is bounded per rank by min(hold_share of its FA pool -- its hello's fa_pool_pages, when named --, P x hold_s). While
the ranks together hold past the sum of their budgets, a bind's chain is predicted inclusive (its context rank writes
the host copy; the generation rank owns nothing of it and frees at decode end): a bind does not know its rank, and one
hot rank alone must not make every chain a duplicate. A candidate handed off to a rank past its own budget is
inclusive: nothing of its prefix moves, its delta is the rank's, late. P can be fixed
(`pull_gibps_fixed`, TRTLLM_KV_POOL_PULL_GIBPS_FIXED; e.g. 4 GiB/s makes the budget min(10 % of the FA pool,
8 GiB)): the tax loop then computes and shows its taxes and counts what it would have done, and P stays.

Gen moves (pull mode, `gen_move`; for superseded chains: the next turn often binds before
the last one landed). A next turn's bind reads the end it continues where it is; the segments of it that only that
end uses, still on the rank that decoded it and not being pulled, are taken along by the load: never pulled from
there (`_pullable`). At the turn's exclusive hand-off they are its rank's -- that rank holds the whole chain now --
and the old rank releases them (once their gen reads are done, I16); they land from the new rank with the rest of
the chain. An inclusive hand-off, or a turn lost before it, leaves them where they are, pulled from there. In
pull_lazy (with load-is-move only: keepers) a keeper is taken along the same way; and with load-is-move
a `moved` that names the grant that read it makes it the context request's at once (its old rank releases it then,
M4's one copy) and the generation rank's at the hand-off. Task-0 rows name why a rank may release blocks: pull (a pull
of them landed), moved, lost.

Lazy write-back (`gen_writeback` pull_lazy). A finished
chain stays on its generation rank as the one copy -- held there, readable through gen_reads -- until the rank needs
the room: no pull at gen_end. Each rank reports its room per GPU pool group (`room`: full attention and window,
free pages, what refused admissions needed free, what its held finished requests keep). While its free share in a
group is under the low mark, max(lazy_low, need / total), the rank is short: its oldest held finished chains (by
gen_end) are selected whole -- a chain frees its window pages only once released whole -- until, with those already
selected, every short group would be back at its high mark (lazy_band above), each chain counted at the rank's own
average per held request; their segments are pulled chain after chain by the pull machinery above (pacing, egress,
quiet, checks; landed -> task-0 releases). Nothing else queues a pull. Never a drop: a held chain goes only by landing
or for its own reasons (lost, superseded, a failed check); the room valve never takes a unit with held parts, and a
pull with no room waits for host eviction. A held request asks for a plan every `lazy_recheck_s` (a safety ask,
counted plan_asks_held -- nothing it is told is new; a 5 s period gave ~660 plans/s in one run). The stats line:
lazy_held_bytes (now and a series), held_finished, lazy_pull_binding (fa / win / both per chain selected), lazy_pulls,
lazy_pull_bytes, lazy_pull_latency_s (shortness began -> the chain landed), lazy_reads.

Keep on gen (`keep_on_gen`, pull_lazy, TRTLLM_KV_POOL_KEEP_ON_GEN=1):
the chains held on the ranks are the pool's like its ends. Each held chain is marked reclaimable / demotable
(`keep_mark`: held -- its rank keeps it, readable there --, demoting -- selected, its pulls on their way), and takes
its place in the pool's one LRU by its end's (`_chain_order`; a chain whose end went: when its decode ended): a short
rank's held chains are taken oldest first by that order, not by when their decodes ended. No output length is used.
The watermark: a rank's FA marks are shares of its own FA pool (its room's total_pages), so they
follow the pool's size whatever the parallel shape -- its low water `keep_low_water_share` (at least what its refused
admissions need) and an early band `keep_early_band_share` above it, in pages as share x total_pages, not rounded (a
free page count is compared with them as is). Their defaults are byte marks (19 GiB and
7.8 GiB) as shares of the FA pool they were set on: a DEP16 generation rank's 183,744 pages of 1 MiB (179.4375 GiB),
where they give the same 19,456 and 7,987.2 pages the bytes gave. Under the low water,
as many whole chains are taken as bring it back above (counted at the rank's pages per held chain, as pull_lazy
does); in the band, one chain a step (the instance's step, since the band last took one) up to the band's top. The
window group keeps pull_lazy's shares. A chain taken is demoted -- pulled, as pull_lazy does -- if it is younger than
the host LRU's oldest end (`_host_tail`) or some puller's host arena has free room for it whole; else it is dropped:
its segments are lost (its end void, I13), its rank told to release them (cause lost), nothing pulled (I68, I77) --
but a segment a younger end other than its own uses is pulled instead, or -- no host end could give way, the
"younger" than the chain itself -- left on the rank, the chain out of the candidates for plan_due_s, the next one
taken (I79: that end's next turn resumes it). Only with every candidate tried and an admission still short is the
oldest chain so left dropped whole (keep_sibling_forced_drop). A demote's landing keeps its ends' age (a pull is no
use of them). The stats line: keep_on_gen (held / demoting chains,
how many are older than the host LRU's oldest end, the oldest held chain's place and the host's; demoted, dropped,
band and low-water chains, segments pulled or left on the rank for younger ends, demotes decided again after
waiting plan_due_s for room (still waiting, or dropped), forced drops (sibling_forced_drop: chains, blocks), shortness
episodes and those that met a refused admission -- the hard floor).

The keep's flow balance (`keep_flow`, on with keep_on_gen -- pool-full --, TRTLLM_KV_POOL_KEEP_FLOW=0: off, the
watermark alone as before; in one measured run, at 6.1 GiB/s of admissions a rank and 3-5 GB/s
of demote egress, admissions queued behind the demotes whatever the band). Per rank, at every room report: D, the
FA bytes its admissions took a second (the rank's own, an EWMA of keep_flow_tau_s, the room's `admit_bps`); E =
min(P x (1 - quiet_s / quiet_period_s), the rank's measured write-back egress) -- the landed pull bytes of its
chains a second (`_lazy_landed`), an EWMA of keep_flow_tau_s over the intervals its pull queue had work waiting
(the egress, P, quiet or host room the bound), relaxing to the first term over the others (a rank that has nothing
to demote shows its demand, not its egress). While D > keep_flow_rho x E its keep is paused until D <=
keep_flow_rho x (1 - keep_flow_hyst) x E: a chain whose decode ends there is not kept -- selected at once, pulled
as pull mode pulls at gen_end, its rank releasing it as it lands (counted keeps_refused; the paused seconds
keep_paused_s); the chains it kept go on as the watermark takes them. Its FA band's top is max(the early band's,
the low water + (D + G) x keep_flow_h_s), G the room's `grow_bps` (live decodes x tokens a second x FA bytes a
token). A rank whose room has no D keeps as before. A paused rank's hand-offs go through the hold valve as pull
mode's do (`_hold_over_now`): inclusive, nothing of the prefix moves onto it; and while every generation rank is
paused a bind's chain is predicted inclusive (`_hold_global_over`; with hold_bind_per_rank a paused rank has no room,
`_hold_no_rank_room`) -- the context rank writes its new blocks into its own machine's host arena (fa_write), the
generation rank owns nothing of it and frees it at decode end: no gen egress, nothing lost. A candidate bound while
some rank still keeps and handed to a paused one is inclusive too, but its delta is the rank's, pulled at its end.
Counted keep_paused_inclusive_binds (and _bytes: their private bytes), keep_paused_inclusive_handoffs (and _bytes:
hand-offs to a paused rank that went inclusive, by the pause valve at their bind or the hold valve at the hand-off),
keep_paused_ctx_write_bytes / _blocks (bytes / blocks, cumulative: the FA writes those binds gave their context
ranks), and per context rank (its hello's name) keep_on_gen.flow.ctx_write_bytes {ctx: bytes, cumulative} -- only
the pause's: the hold valve's, the threshold's and copy mode's inclusive writes are not in them. The stats line:
lazy_room's D / E / keep_paused / keep_paused_s per rank, keep_on_gen's `flow`; the precopy_plan answers carry the
rank's [E, paused, paused seconds] (`keep_flow`).

The pad dummy's backstop (`keep_pad_release`, TRTLLM_KV_POOL_KEEP_PAD_RELEASE=0: off; in one measured run:
25,273 "Cannot allocate ADP pad dummy" while kept chains filled 7 ranks and nothing was demoted for minutes, so the
DEP16 group scheduled empty batches). A keep rank whose room says pad_short -- no live request, held chains, and a
pool group without room for the attention-DP pad dummy -- gets its oldest kept chain by the pool's LRU with nothing
in flight (no pull, no move) released at once: dropped whole, its segments lost, its rank told to release them
(keep_pad_drops, _blocks; as keep_sibling_forced_drop does), one chain a report and none while a chain that left
it is not in a report yet (keep_pad_waits; keep_pad_none: no such chain). It depends on the pulls moving: a chain
whose pull is in flight is never released (I77), so with every kept chain's pulls in flight it can only wait -- and
in that run the pulls were the ones the directory starved (TRTLLM_KV_POOL_DIR_PRIORITY=1: landed / sig frames queued
behind bulk input), so the backstop is fully effective only with a priority that never starves result frames.

The keep's age cap (`keep_max_age_s`, TRTLLM_KV_POOL_KEEP_MAX_AGE_S, off unless set: 0 is no cap; the
oldest holds seen reached 1,264-1,581 s): a chain kept that long after its decode ended is taken as the watermark
takes one, whatever the rank's room -- demoted, or dropped by the same age rule (`_keep_take`) -- counted
keep_age_chains.

The keep's timeout drop (`keep_timeout_drop`, TRTLLM_KV_POOL_KEEP_TIMEOUT_DROP=1, off by default; in one
replayed run: every demote pull of the chains keep had selected timed out at its 30 s deadline, their landed queued 1-6
minutes in the directory, and keep's rule for a selected chain -- younger than the host tail: wait -- never dropped,
so 7-16 ranks stayed demoting for good; the root fix is the directory's (a)(b)(c), this is a backstop). On, a chain
keep selected whose demote pulls time out keep_timeout_drop_n times in a row (3; one of its pulls landing in time
starts the count again) leaves the keep set and is dropped: its segments without a pull or move in flight lost now
(its rank told to release them), the ones still in flight lost when their pulls end other than by landing; the
watermark takes other chains as it needs (counted keep_drop_after_timeouts, _bytes: chains, and the bytes lost so).
POLICY: turning it on is a policy change -- dropping a kept chain younger than the host tail is the "last-resort
drop" -- so it is off by default.

The keep's per-rank cap (`keep_max_share`, 0.7 of the rank's FA pool, TRTLLM_KV_POOL_KEEP_MAX_SHARE, 0:
off; one full rank must not freeze its DEP16 group): a rank keeps at most that share of its room's total_pages --
its kept pages are its room's held_finished_pages (`keep_kept_pages`, FA pages: every page its held finished
requests still hold, a gen move's bridge copy on it included until its release row) -- past it the watermark takes
its oldest chains by the pool's LRU, as many as bring it back under (counted keep_cap_chains), whatever its free
pages and whatever the other ranks keep. Bridge copies go first (`_keep_bridges_first`: a directory's
`_release_bridges(rank, pages)`, where it has one) under the low water and for the pad dummy.

The dirty-byte budget (`keep_budget`, both pull modes, TRTLLM_KV_POOL_KEEP_BUDGET=1, off by default).
A dirty byte is one whose only copy is a GPU's HBM: a context rank's new
blocks till its hand-off, then a generation rank's -- held after the decode until its pull lands (pull), kept after it
(pull_lazy) -- and a prefix moved onto that rank. Each of them leaves its rank over its NIC, so pull's holds and
pull_lazy's keeps are one book per container, kept in O(1) at every event: per generation rank (`_Budget`) dirty =
its pages not landed (decoding, held, kept: its backlog) and clean = its decodes' pages the host has too; per context
rank (`_kb_ctx`) dirty = its bound requests' new blocks, clean = the prefixes they loaded; the host's duplicate is the
two clean counts. A generation rank's budget B = its FA pool (its hello's fa_pool_pages) - K - its clean bytes in
decode, K its reserve: Q, its own hand-offs' bytes drained at E (every hand-off: the admissions the reserve is for),
and K = Q's peak decayed over keep_budget_tau_k_s -- with dirty <= B, free + clean finished pages stay >= K and no
admission waits on a write-back; E = min(P x (1 - quiet share), its landed pull bytes a second while its pulls have
work -- an EWMA of keep_flow_tau_s, the cap while they have none); D, its hand-offs' bytes a second (an exponential
kernel of keep_flow_tau_s), is a readout beside it. No rank pauses (layer 1 at the hand-off waited no less in
replays and kept 1.5-5 % less), and keep_flow's pause is off while this is on. The bind
does not guess the rank (load-is-move handed the rank ~92 % of a chain's bytes before its hand-off, so a rule at the
bind could only guess): its delta is always the rank's, and with load_is_move its `moved` moves nothing -- the host
keeps the prefix till the hand-off (counted kb_moves_deferred), as M1. The hand-off decides with the rank the request
went to: dirty + the prefix and the delta <= B, the prefix moves (its host copy released: the rank's now); else the
host keeps it, the rank's copy clean, its delta alone dirty (copy -> switch -> let go). These replace the hold valve's
bind and hand-off rules
(hold_share / hold_s, hold_committed, hold_bind_per_rank) and keep_flow's pause while it is on; the watermark, its
caps and keep_flow's band stay as set. Pull mode: every hold -- a decode's end with pages not landed -- goes into its
rank's FIFO with its expected landing (the rank's held bytes at its cap, and a check); one still holding 3 x that
later is counted as a leak by what it waits for (kb_hold_leaks_<in_flight | taken | sig | queued | gen_read>), and
max(3 x that, keep_budget_hold_floor_s) later its blocks with nothing in flight are dropped -- their units void, the
rank told to release them -- counted kb_hold_timeout_drops, _bytes, _tokens (layer 3 in pull mode: in-flight blocks
end with their pull, lost after max_attempts). Every room (pull_lazy's, and pull mode's with the budget on) is
answered `room_eta`: the rank's pulls in flight, [rid, first block, pages, seconds to its expected landing, negative
once overdue], for its fit check. Counted kb_handoff_inclusive_chains / _bytes, kb_moves_deferred, kb_room_etas;
the stats line's keep_budget has every container's dirty and clean bytes, each generation rank's budget, K, Q, D
and E. keep_budget_formula 2 (TRTLLM_KV_POOL_KEEP_BUDGET_FORMULA=2; 1, as above, by default; in one measured run,
with B <= 0 in 32 % of its rank-samples, K p50 277 GiB against dirty 7 GiB, the budget's own loop -- over budget,
inclusive, an inclusive hand-off's bytes in Q all the same, K higher -- emptied the keeps in 6 minutes): Q takes a
hand-off's dirty bytes alone, the backlog it gave its rank (the prefix that moved there and its delta; an inclusive
hand-off's prefix stays on the host and adds nothing); K is capped at keep_budget_k_cap_share (0.5) of the rank's FA
pool; and B = FA - min(K, cap): the clean bytes in decode have their home on the host and take no budget. D stays
every hand-off's bytes (a readout).
keep_budget_admit_reserve (TRTLLM_KV_POOL_KEEP_BUDGET_ADMIT_RESERVE=1; off by default; either formula): B is less an
admission reserve, the largest hand-off its rank has taken so far plus its low water (keep_low_water_share of its FA
pool, its hello's fa_pool_pages) -- a rank goes over its budget (its hand-offs inclusive) while its FA still has room
for the next admission (simulated at a measured E of 8.1 GiB/s: formula 2's admissions waited for urgent pulls
in 16 % of the requests).

Load-is-move (M4, `load_is_move`, the env's TRTLLM_KV_POOL_LOAD_IS_MOVE; I14). A request that
continues an end unit moves that unit's private segments at its hand-off; in M1 their host copies stay pinned until
then. With M4 they go as soon as the context rank's pages are the verified one copy: once its loads passed a
read-back of every page and its first prefill pass ran (never at bind -- a bind-time prefetch still waiting keeps the
host copy, X9), the rank says `moved` and every segment of those grants that is still private, host-owned and bound
to it becomes the request's (owner CTX, landing, no task): its host copy is released (I3: once no reader holds it).
At the hand-off each such segment becomes the generation rank's whatever selective exclusivity decided (there is no
host copy to keep), then it is written back as any; one the hand-off's `loaded` does not cover is lost. A `lost`
from the context rank -- its send failed, it was cancelled, it failed, it timed out (2.7) -- loses them with the
request; one with scope `moved` (a failed load's restart, the request runs again) loses only them. Lost ones are
recomputed, counted (load_move_lost_blocks by cause); load_move_extents / _blocks count the segments moved this way,
load_move_bytes the host bytes they freed (now, peak).

Room. Allocation never waits on its own. Among its candidate arenas (a writer's: its own machine's, I15; a pull's:
the pulling machines', its source's last) the one with the most weighted free grains that has room takes it; when
none has room, the pool is one LRU (I40): the oldest evictable unit at the top of any candidate's age heap (one heap
per arena, by last real use) goes, one unit at a time, until a candidate has room -- ties by weight, then key; a pull
with `pull_near` on lets its tier decide among the tops within `lru_near_s` of the oldest. So no arena churns while
another's units go stale: the per-arena eviction ages (stats `arenas`) stay close. When every grain there belongs to
units that are still landing, nothing is evictable and their last parts cannot land; a pre-copy (or a pull) then
gives up the oldest such leaf unit nobody reads (`void_room`, counted; its generation rank is told to release those
pages), else answers `wait`. The world test reaches that state.

Life of a request (unique mode): `lookup` (no read count, refreshes ages) -> `bind` (read counts; per segment move or
copy: only a private segment of the unit the request continues moves, none of a chain predicted
inclusive, whose new blocks the context rank writes; landing segments answered "wait"; grains for the new end's
window) -> `load_done` (copy reads end; a move stays pinned until the hand-off, I14) ->
`sig` / `win_landed` (writer signatures; never registered unless the mover passed them) -> `handoff` (an exclusive
chain's moved segments and the request's new blocks become the generation rank's, an inclusive chain's new blocks
only -- never a row below its writer's `signed_from`, I22; the new end unit is registered) -> `precopy_plan` (asked
by the generation rank when its pre-copy is due: grains of its own machine) -> `copied` -> the slot machine's mover
-> `landed` (the host becomes the owner; the generation rank may release those pages, I2) -> `gen_end` (what it
must hold) -> tombstone (I8). When the new end has landed whole, the end it continued is deleted (I13). Before that,
once the new end is readable whole -- its window landed, each of its rows landed or held by a gen rank whose gen_end
named the pages, every block signed (`early_demote`) -- the end it continued is demoted: kept, window and rows, but
the LRU's at its own age less demote_predecessor_s, first in line under pressure (no window pinned through the pulls
or a lazy hold); the new end's landing deletes it, its loss before that restores it (early_restored: its next turn
resumes there). Until the new end landed whole what it shares with that end does not move at a next turn's bind
(no sooner than before).

The rewind (mainline's TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL; a context rank's lookup carries its connector's
`tail`, ctx_side REWIND_TAIL_ENV): an end's window snapshot holds the windows of every point up to its own tail below
it -- the `win_tail` its writer declared at its bind: the blocks its request computed past its resume point, at most
`tail` (a short turn holds no older window) --, so a lookup whose chain leaves the tables at a point inside the own
tail of a live end that shares the chain up to there resumes at that point (`unit`: that end, an owned window first),
not at an end further back; an answer names the own tails of the ends its resume and ready read (resume_tail,
ready_tail: the snapshot's shape). Its bind names that end: the chain's blocks up to the point and that end's window
are read, nothing moves (M4 included), and the end stays when the request's own end lands (the chain leaves its
path: no supersede). A point whose window only two ends' snapshots would hold together resumes at the exact end below
it, counted (rollback_union_needed).

Victim pages (option `victim`, env TRTLLM_KV_POOL_VICTIM; victim.py). Off:
nothing below happens. On: ranks whose hello carries a `victim_source` lend free KV pages (`lend_offer`); when an
arena runs short, the parts the oldest evictable units have in it (own segments, window) move to a lender of its
machine and NUMA node (`victim_move` -> `victim_landed`: owner VICTIM, host copies released) instead of being
dropped, each unit staying one unit (any part's loss voids all of it); lookups answer them
ready and binds as `victim_reads` / `victim_win` with each slot's generation (the reader checks it before and after
the pages over the NIC, and the writer signatures); a lender's `victim_lost` (its allocation took pages back) voids
their units (a pool eviction); a victim row that leaves the tables otherwise is given back (`victim_free`).

`ablate` (tests only) names invariants whose enforcement is switched off, to prove the tests see each one:
  I1 stale reports (retired tasks, newer versions) applied     I8 no tombstones: a late hand-off finds the request
  I2 the generation rank released at `copied`, before the check    still bound
  I3 released grains freed with readers / copies in flight     I9 per-rank pre-copy quotas (not the same per instance)
  I4 `gen_end` tells the generation rank to hold nothing        I10 non-finite / wrong-width scans registered
  I5 landing objects answered as absent                         I11 failed / timed-out transfers' grains freed at once
  I6 ages never refreshed after creation                        I12 a landing that does not match is re-signed
  I7 per-object LRU eviction (not whole leaf units)            I13 old end deleted at the hand-off; a lost segment
  I14 every granted segment moves; the pin ends at load_done        leaves its unit standing (no whole-unit void)
  I15 writes placed on any machine (global placement by free grains, evictions anywhere)
  I16 a gen copy's release goes out at its landing whatever reads it (and hold lists leave read pages out)
  I17 eviction by age whatever descends from a unit: its whole path goes, shared head included (ties in touch order)
  I18 windows evicted on their own age (the end's FA stays behind, stranded)
  I19 a gen_end before its hand-off ("hold everything") is never corrected: the rank keeps blocks not its own
  I20 a segment dropped from a planned pre-copy is given up in a task-0 row (its task never named, never drained)
  I21 a rank's hello `numa` not required: its GPU's NUMA node taken as 0 (pre-copies land on another node)
  I22 a hand-off registers rows below its `signed_from` as the request's new rows (blocks its writer loaded, its
      save dedupe left out or never signed: their signatures never come, and every end built on them goes when
      they time out)
  I23 pull_lazy writes a finished chain back at once, as pull (pulled at its gen_end, its rank pre-copying a
      segment whose sig is late), whatever its rank's room
  I24 pull_lazy has a held finished chain's pages released at its gen_end, before any pull landed
  I25 pull_lazy drops a rank's oldest held chain when the rank stays short longer than a plan's due time
  I26 pull_lazy selects a short rank's newest held chains first
  I27 a victim move ordered beyond the lender's offer
  I28 a victim read answered with a stale generation (the slot's first landing, not its latest)
  I29 (the reader's) a victim read used without reading the slot's generation word again after the pages
  I30 pull_lazy's selection forgets a chain once it left its rank (landed, voided), though the room report in hand
      predates its release: every tick takes one more chain per landing
  I31 pulls placed segment by segment: a chain's pulls begin without room for all of it, and a full arena leaves it
      half landed (its landed parts and its held rest wait for each other)
  I32 load-is-move releases a moving segment's host copy at its bind, before the context rank's load of it was
      verified and its first prefill pass ran
  I33 load-is-move: a context rank's `lost` (whole or scope moved) leaves the segments its `moved` made the
      request's standing, owned by pages the rank freed
  I37 a revoked device arena is answered `revoked` at once, as it was: its rows still read, its writes running, new
      ones still placed there -- in memory its owner then unmaps
  I40 no room in any candidate: the one first by weight and key evicts until it fits, then the next (as before the
      pool's one LRU) -- that arena churns while the others' older units go stale
  I43 a keeper a next turn's load took along stays held by its old rank (never told to release it)
  I41 a pull's destinations by free grains alone: its source rank's machine (NIC loopback, the costlier gen tax)
      taken like any other, not only once no other machine has free room for the chain
  I51 ends completing on one landing taken successor first, and a superseded end that never completed leaves the
      end it continued: an end, its successor and theirs land together -> the oldest stays, neither superseded nor
      a leaf (stranded_sources), pinned until the newest end goes
  I52 a context rank's window and FA writes timed out win_timeout_s after their bind, its request expired after
      lookup_ttl_s whatever it writes, its grains freed at once: a prefill longer than that registers no end
  I53 (`early_demote`, off by default) an end readable whole supersedes the one it continued at once (no
      demotion): lost before it landed whole, it leaves neither end -- its next turn has nothing to resume at
      (`early_supersede` does this on purpose: there the loss is its counted cost, superseded_early_lost)
  I54 a writer-side release -- `copied` drained, `lost` drained (I20), a stale `copied` -- frees grains quarantined
      to it as the checker of a check still running (a device arena: its writer checks its own write): they go back
      to the free list under the writer's read-back
  I56 (`ctx_write_valve`, off by default) a context rank's window and FA writes are allocated without the room
      valve: when its machine's arenas hold only units still landing (nothing free, nothing evictable), the new
      end's window or rows are not written and the hand-off registers no end
  I60 a move -- M4's at `moved`, an exclusive hand-off's, a gen move -- takes every segment its grant marked, also
      those the context rank served from its own GPU tree (or recomputed) instead of loading them from the pool: the
      host copy goes, and the request's copy -- other bytes -- becomes the one copy under the pool's signatures
      (869 pages were seen that matched no signature)

Keep on gen's (KEEP_INVARIANTS; `keep_on_gen` -- the directory world's keep mode):
  I65 a demoted chain's landing tells its rank to release it (task-0 rows, cause pull): the host is its one home,
      never the rank as well
  I68 a chain the watermark takes is dropped only when it is older than the host LRU's oldest end and no puller's
      host arena has free room for it: younger ones are demoted
  I77 a dropped chain leaves no block with two homes or none: its segments are lost (its end void) as its rank is
      told to release them -- no row, read or pull on its released pages
  I79 a dropped chain's segment a younger end other than its own uses is pulled, or left on its rank, not dropped
      (but by keep_sibling_forced_drop): that end's next turn resumes it
"""

import atexit
import bisect
import gc
import hashlib
import heapq
import itertools
import json
import math
import os
import selectors
import socket
import statistics
import sys
import time
import traceback
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

if __package__ in (
    None,
    "",
):  # run by path (as mover.py): this directory is the package; tensorrt_llm is not imported
    import importlib.util as _importlib_util

    _HERE = os.path.dirname(os.path.abspath(__file__))
    _SPEC = _importlib_util.spec_from_file_location(
        "kv_pool", os.path.join(_HERE, "__init__.py"), submodule_search_locations=[_HERE]
    )
    _PKG = _importlib_util.module_from_spec(_SPEC)
    sys.modules["kv_pool"] = _PKG
    _SPEC.loader.exec_module(_PKG)
    __package__ = "kv_pool"

from .protocol import (
    BATCH_OP,
    CTX,
    FRAME,
    G_FREE,
    G_OWNED,
    G_QUARANTINED,  # noqa: E402
    G_READ,
    G_RELEASED,
    G_WRITING,
    GEN,
    GONE,
    GRAIN_BYTES,
    HASH_BYTES,
    HOST,
    HOST_PREFIX_BLOCKS,
    HOST_PREFIX_CHAINS,
    LANDING,
    LARGE_FRAME_BYTES,
    LEAVING,
    MAX_HEADER,
    MAX_PAYLOAD,
    MESSAGES,
    OK,
    OWNED,
    REFUSED,
    ROLES,
    SEGMENT_BLOCKS,
    SIG_BYTES,
    VICTIM,
    WAIT,
    grains_for,
    pack_frame,
    pack_u64,
    split_pages,
)
from .victim import INVARIANTS as VICTIM_INVARIANTS  # noqa: E402
from .victim import OPTIONS as VICTIM_OPTIONS  # noqa: E402
from .victim import VictimBook  # noqa: E402

__all__ = [
    "DEFAULTS",
    "Directory",
    "DirectoryServer",
    "GenEgress",
    "GrainArena",
    "INVARIANTS",
    "main",
]

#: Pull mismatches' evidence (Directory._pull_bad_cause): the last PULL_BAD_KEEP failed reads on the stats line; a
#: segment that moved off a rank within PULL_BAD_RECENT_S before it is "after_move"; the moves of the last
#: PULL_BAD_MOVES segments kept for that.
PULL_BAD_KEEP = 16
PULL_BAD_RECENT_S = 60.0
PULL_BAD_MOVES = 65536
#: Hand-offs without a new end (Directory._no_end): the ends of the last NO_END_KEEP of them, for the repeats.
NO_END_KEEP = 65536
INVARIANTS = tuple(
    f"I{i}" for i in (*range(1, 27), 30, 31, 32, 33, 37, 40, 41, 43, 51, 52, 53, 54, 56, 60)
)  # (I27-I29: victim pages; I32-I33: M4's; I34-I36: M3's; I37-I39:
#             devices'; I40-I41: the pool's one LRU; I43: gen moves; I51: supersede; I52: long prefills; I53: early
#             demotion; I54: a check's quarantine; I55: C's; I56: ctx writes' valve; I60: moves only of what a load
#             wrote)
KEEP_INVARIANTS = ("I65", "I68", "I77", "I79")  # keep_on_gen's (the directory world's keep mode)
#: An unreadable source's quarantine (load_done `unreadable`, TRTLLM_KV_POOL_LOAD_LIVENESS on the context ranks):
#: I84 -- no lookup or bind names a quarantined source (ablated: the reports are taken, the sources stay bound).
SOURCE_INVARIANTS = ("I84",)
#: The kinds of source a context rank can find unreadable (load_done `unreadable` rows): a generation rank's HBM
#: (gen_reads), a lender's lent pages (victim_reads), a rank's lent device arena (reads at a device location).
SOURCE_KINDS = ("gen", "victim", "device")
#: The units of one segment a lookup looks at for an end whose rewind tail holds its point (`_tail_end`): a segment
#: on the path of more ends than this (a prefix every session shares) answers from the first TAIL_SCAN of them
#: (counted: rollback_scan_capped).
TAIL_SCAN = 1024
#: A generation instance's decode step while none of its ranks reported one in the last STEP_FRESH_S
#: (`precopy_plan.step_s`); the gen side's TRTLLM_KV_POOL_PRECOPY_STEP_MS default.
PRECOPY_STEP_S = 0.05
STEP_FRESH_S = 10.0
#: The per-step pre-copy quota is whole units of this many bytes (protocol.FIELDS precopy_plan: at 2.5 GiB/s and 36 ms,
#: 16 MiB units would lose 13 %).
QUOTA_UNIT_BYTES = 4 << 20
#: The adaptive per-rank write-back budget (measured: D2H into the generation machine's own
#: arena costs its GPU +0.76 % of a step at 4 GiB/s, +2.65 % at 8 GiB/s): B, the pre-copy's, in d2h mode; P, the pull
#: rate's, in pull mode (M1b) -- one controller per instance, one tax estimate. Every TAX_EVERY_S, with at least
#: TAX_MIN_WINDOWS quiet windows in, the incremental tax is the median over the last TAX_WINDOWS windows of (active
#: step median / quiet step median over the instance's ranks) - 1; above TAX_HIGH the budget is x BUDGET_DOWN, below
#: TAX_LOW x BUDGET_UP, within [BUDGET_MIN, BUDGET_MAX] bytes/s. A quiet window is QUIET_S of every QUIET_PERIOD_S:
#: the pool's write-back pauses then -- every rank's step quota is 0, and no pull of its HBM is granted -- the tax's
#: baseline (hand-offs and gen reads go on: they are in the baseline).
QUIET_PERIOD_S, QUIET_S = 30.0, 2.0
TAX_EVERY_S, TAX_MIN_WINDOWS, TAX_WINDOWS = 30.0, 5, 10
TAX_HIGH, TAX_LOW = 0.004, 0.002
#: ... and the p99 tax (a measured gen p99 was +9 % at 2.7 GiB/s per GPU): the median over the ranks of
#: their pooled active p99 / pooled quiet p99 - 1 above TAX_P99_HIGH steps the budget down too; it steps up only
#: while both taxes are under half their limits. 0.4 % / 1.5 %: a margin under the 0.5 % / 2 % gate for the
#: other gen taxes.
TAX_P99_HIGH = 0.015
BUDGET_DOWN, BUDGET_UP = 0.85, 1.1
BUDGET_MIN, BUDGET_MAX = 0.5 * (1 << 30), 8.0 * (1 << 30)
#: Selective exclusivity's threshold per instance, in bytes x seconds: every THETA_EVERY_S, from the pre-copy demand per
#: rank over the last DEMAND_WINDOW_S (exclusive private bytes and every delta assigned), x THETA_UP (at least
#: THETA_MIN) above DEMAND_HIGH of the budget, / THETA_DOWN below DEMAND_LOW (0 once under THETA_MIN).
THETA_EVERY_S, DEMAND_WINDOW_S = 5.0, 30.0
THETA_UP, THETA_DOWN, THETA_MIN = 1.5, 1.25, float(1 << 30)
DEMAND_HIGH, DEMAND_LOW = 0.9, 0.8
#: Why a block the pool had was recomputed: each such block counts under exactly one of these at its hand-off
#: (`miss_<reason>`; `miss_other_unsigned` is the part of `other` whose writer signature never came). short_tail: a
#: turn's new blocks the pool never registered -- its end's snapshot lacked the bottom of its rewind tail (the turn
#: computed fewer blocks than the tail past its resume point; the hand-off's `short_tail`).
#: Owners whose rows are the pool's own copy (the host's arenas, a lender's lent pages): a generation rank's copy of
#: such a row is a duplicate (dup_gen_*)
POOL_OWNED = (HOST, VICTIM)
MISS_REASONS = (
    "not_landed",
    "backlog_drop",
    "pool_eviction",
    "window_loss",
    "failed_load",
    "stale_delete",
    "other",
    "short_tail",
)
#: Why a host segment a bind read stays on the host while its request is in flight (load-is-move: dup_ctx_inflight's
#: `by_reason`, and the bind's `bind_keep_<reason>_blocks`): see Directory._keep_reason
KEEP_REASONS = (
    "moving",
    "copy_mode",
    "inclusive",
    "tail_bind",
    "moving_other",
    "ancestor",
    "shared",
    "private",
)
#: Why a decoding rank of an exclusive chain holds host-owned blocks too (dup_gen_exclusive_by_reason): they landed
#: after its hand-off, or its bind kept them on the host (`_keep_reason`: ancestor, shared, moving_other), else other.
DUP_GEN_EXCLUSIVE_REASONS = ("ancestor", "shared", "moving_other", "landed_during_decode", "other")
#: How a generation rank's segments get to the host: it pre-copies them (d2h, its D2H push), or the movers pull them
#: from its HBM through its gen source (pull, M1b) -- planned here, charged to its GPU's egress, yielding to reads.
GEN_WRITEBACKS = ("d2h", "pull", "pull_lazy")
EVICT_INNER = ("", "age", "value", "latest_only")  # `evict_inner`
DISCARDABLE_FIRST_S = (
    1e9  # evict_inner latest_only: a discardable end's LRU order is its own use less this -- before
)
#                            every normal end (an order offset, not a time: any value above a run's span)
INNER_REF_S = 1.0  # evict_inner value: its A / d_ref recomputed at most this often per arena (an implementation bound)
PULL_MODES = ("pull", "pull_lazy")
#: pull_lazy: a generation rank's `room` (protocol.FIELDS room): its full-attention and window pool groups
ROOM_FIELDS = (
    "total_pages",
    "free_pages",
    "need_pages",
    "held_finished_pages",
    "win_total_pages",
    "win_free_pages",
    "win_need_pages",
    "win_held_finished_pages",
    "held_finished",
)
#: ... and with keep_flow (bytes/s, absent from an older rank): D, its admissions' FA bytes a second; G, its live
#: decodes' growth
ROOM_FLOW_FIELDS = ("admit_bps", "grow_bps")
HB = HASH_BYTES
CODE = {G_FREE: 0, G_WRITING: 1, G_OWNED: 2, G_READ: 3, G_RELEASED: 4, G_QUARANTINED: 5}
RESERVED = 6  # grains an export keeps out of the free lists (rings, check areas)
EVICT_AGE_EDGES = (
    30.0,
    120.0,
    240.0,
    300.0,
    600.0,
)  # the stats line's evict_age_hist_s buckets (s)
_ZERO_SIG = bytes(SIG_BYTES)

DEFAULTS = {
    "fa_group": 1,  # ours: layer group 0 is a window group (layout.py)
    "win_group": 0,
    "fa_grains": 2,  # 1 MiB FA page
    "win_grains": 7,  # 3,670,016 B window page
    "segment_blocks": SEGMENT_BLOCKS,
    "task_pages": 256,  # pages per pre-copy task: one landing check
    "plan_due_s": 30.0,  # a planned copy not reported by then: timed out (quarantined, I11), planned again
    "check_timeout_s": 30.0,  # a landing check not answered by then: the same
    "sig_wait_s": 10.0,  # a landing waits this long for the writer's signatures, then counts as a mismatch
    "win_timeout_s": 30.0,  # a window or FA write not reported this long after its request's hand-off is void
    "lookup_ttl_s": 120.0,  # a looked-up or bound request that never hands off is forgotten after this long -- not
    #                        while its writer lives and it has grants, its window or tasks in flight (a long prefill)
    "write_cap_s": 1800.0,  # ... nor its writes timed out before its hand-off: up to this long (a writer that never
    #                        says; counted write_cap_timeouts, expired_at_cap)
    "ctx_write_valve": False,  # a context rank's window and FA writes (its own machine's arenas, I15) that find no
    #                            room there, even by evicting, give up the oldest still-landing leaf there that nobody
    #                            reads and that is no end of their own chain (I56; counted ctx_write_room_voids,
    #                            _win / _fa) -- else the new end is lost (win_no_room, fa_no_room). Off by default (it
    #                            changes what is given up for room: a run decides); TRTLLM_KV_POOL_CTX_WRITE_VALVE=1 on
    "tomb_ttl_s": 900.0,
    "retired_ttl_s": 900.0,
    "retired_clean_s": 30.0,  # ... but one with nothing pending (every grain free or owned by a row) after this: the
    #                           retired tables held every task's hosts and rows for 15 minutes -- the GC's full
    #                           passes over them were the stalls (on Grace: one `copied` 527 ms)
    "plan_eta_s": 0.2,  # expected landing of a segment whose pre-copy is planned
    "gen_eta_s": 1.0,  # ... not planned yet (decode still running)
    "win_eta_s": 0.05,  # a window being signed
    "sig_eta_s": 0.05,  # a gen-held segment whose writer signatures are not in yet
    "plan_wait_s": 0.05,  # `precopy_plan` before the hand-off arrived / no room: ask again after this long
    "max_attempts": 2,  # landing attempts of a segment before it is given up
    "precopy_gibps": 2.5,  # every generation rank's starting pre-copy budget B (quota_bps, adaptive, I9: per instance)
    "precopy_step_s": PRECOPY_STEP_S,  # an instance's step while none of its ranks reported one recently
    "step_fresh_s": STEP_FRESH_S,  # a rank's step_s / tok_per_step report counts for this long
    "quota_unit": QUOTA_UNIT_BYTES,  # quota_bytes is whole units of this
    "quiet_period_s": QUIET_PERIOD_S,  # an instance's quiet schedule: QUIET_S of every QUIET_PERIOD_S
    "quiet_s": QUIET_S,
    "tax_every_s": TAX_EVERY_S,  # the adaptive budget's period
    "budget_min_gibps": BUDGET_MIN / (1 << 30),  # ... and its bounds
    "budget_max_gibps": BUDGET_MAX / (1 << 30),
    "theta_every_s": THETA_EVERY_S,  # selective exclusivity's threshold period
    "demand_window_s": DEMAND_WINDOW_S,  # ... over the pre-copy demand of this long
    "theta_min": THETA_MIN,  # ... its lowest value above 0, bytes x s
    "gone_keep": 1 << 16,  # lost rows and ends remembered for the miss buckets (each)
    "min_age_s": 30.0,  # an evicted unit touched more recently than this is counted (evicted_young; not a demoted one)
    "demote_small_tokens": 16384,  # small-end demotion (as mainline's evictor's --demote-small-tokens / -s), off
    "demote_small_s": 0.0,  # unless demote_small_s is set: a leaf end shallower than demote_small_tokens tokens is
    #                         ordered in the pool's LRU as if last used demote_small_s earlier. Its real age stays
    #                         its age everywhere else (eviction ages, evicted_young). 0 (either): off
    #                         (TRTLLM_KV_POOL_DEMOTE_SMALL_TOKENS / _S); needs the layout's tokens per block
    "tokens_per_block": 0,  # the pool layout's (its hello's layout doc `tpb`); 0 until one is known: no demotion
    "gen_egress_bps": 16e9,  # the hard ceiling of everything that reads one gen GPU's HBM, bytes/s (0: no limit)
    "gen_egress_burst": float(256 << 20),  # ... banked at most (a few 64 MiB pieces)
    "gen_writeback": "d2h",  # d2h: the gen pre-copies (push); pull: movers pull from gen HBM (M1b); pull_lazy:
    #                          ... only when a rank is short of room (the env's TRTLLM_KV_POOL_GEN_WRITEBACK at the
    #                          start; named in every hello answer)
    "pull_task_bytes": 32
    << 20,  # a pull task's most bytes (at most 64 MiB): a longer segment is cut
    "pull_inflight_bytes": 1
    << 30,  # pull bytes in flight per destination machine at most (its NIC ingress;
    #                                  TRTLLM_KV_POOL_PULL_INFLIGHT_GIB -- at P 7.45 a run sat at 1 GiB at p99)
    "pull_plan_cache": True,  # the pull planner's caches: the pulling movers and each machine's arenas
    #                           (kept until a hello, a departure or an arena changes them), each chain's rest to pull
    #                           (kept until one of its rows or its request changes), each machine's pull bytes in
    #                           flight (counted as tasks come and go). False: recomputed at every use, as before --
    #                           the reference the tests hold the caches to (identical plans)
    "pull_plan_gap_s": 0.01,  # pulls are planned at every tick and, from a landing, a hand-off, a gen_end or a room,
    #                           only once this long after the last plan (0: at every one of those, as before -- 270
    #                           plans a second in one run, each one replanning every rank and reservation)
    "keep_anchor": None,  # (TRTLLM_KV_POOL_KEEP_ANCHOR=1 / 0) a first prompt's end (`anchor`) is never superseded:
    #                      an LRU end of its own, stranded under its successor (anchor_kept) -- keep_superseded's
    #                      anchor half on its own, so a run can keep anchors without keeping superseded tenants
    #                      (99 6.14: tenants 58,853 kept, 8 hits). None: as keep_superseded, as before
    "keep_superseded": False,  # (TRTLLM_KV_POOL_KEEP_SUPERSEDED=1) an end a successor that landed whole supersedes
    #                            stays -- window and the rows only it uses -- as the pool's lowest-priority unit: its
    #                            grains count as free room (`_free_room`), any allocation that needs them evicts it
    #                            first, before any live end or FA a live end needs (`_take_superseded`,
    #                            `_superseded_top`: O(1) a take, nothing written back), and until then a fork at its
    #                            end (a parallel sub-agent, a retry) resumes from its window (superseded_hits); but a
    #                            first-prompt end (`anchor`: its writer continued no end exactly -- it began at the
    #                            root, a fork point or inside a tail) is never superseded: it stays
    #                            an end of the pool's one LRU (stranded once its successor landed: evict_stranded takes
    #                            its window at its own age), anchor_kept. Off: a superseded end goes at once (I13), as
    #                            before. On, I13's retire is that eviction
    "no_end_why": False,  # (TRTLLM_KV_POOL_NO_END_WHY=1) a lookup answer says why rows the pool owns past its resume
    #                       point have no end to resume them at (no_end_why: superseded, given_up, outside_tail,
    #                       never_end; null: none), counted lookup_no_end_<why> -- a diagnosis, it decides nothing;
    #                       off: the answer as before
    "move_bridge": False,  # (TRTLLM_KV_POOL_MOVE_BRIDGE=1) a gen-held readable segment a load takes along keeps its
    #                        old rank's copy readable until the new owner's is (`_bridge`; dup_move_bridge); off: the
    #                        old rank releases it at the move, as before (other lanes then waited on landing_gen)
    "egress_book": True,  # a bind books its whole gen-held range on the ranks' egress and grants it
    #                       at once with its schedule (gen_read_at, eta_s; `GenEgress.reserve`); False
    #                       (TRTLLM_KV_POOL_EGRESS_BOOK=0): a gen read the bucket cannot cover is answered wait for
    #                       that range (egress)
    "landing_cap_share": 0.0,  # (TRTLLM_KV_POOL_LANDING_CAP_SHARE) the host grains that tasks hold before they land
    #                            (allocated at plan, owned by no unit yet), at most this share of the host pool: past
    #                            it no new non-urgent task is planned -- a predicted-inclusive bind's FA write (its new
    #                            blocks go to its generation rank, pulled after its decode), a background pull, a
    #                            pre-copy; windows, copy mode and urgent pulls as ever. 0: off. (a run: ~30k context
    #                            FA writes planned 34 s -- p50 -- to minutes before their rank wrote them, ~1 TiB)
    "pull_urgent_first": False,  # (TRTLLM_KV_POOL_PULL_URGENT_FIRST=1) a rank's pulls in two queues: urgent -- the
    #                              chains its room's shortness took under its low water (an admission needs the room)
    #                              -- planned for every rank before any background one (keep's early band), which
    #                              takes a gen GPU's egress only while its bucket stays 3/4 full (urgent: 1/2), bind
    #                              reads first as ever; the P bucket serves urgent first
    "pull_plan_on_tick": False,  # ... or (TRTLLM_KV_POOL_PULL_PLAN_ON_TICK=1) only at the tick: those inputs just
    #                              ask for one (counted pull_plans_deferred). In one run: 113,726 plans from
    #                              landings, 68 % of its landed handling -- each a scan of every pull candidate. The
    #                              tick's plan is the only one until the next: sized by the budgets, not a task cap
    #                              (in one run, 8 tasks a 0.1 s tick held the whole pool's write-back at 2.4 GiB/s) --
    #                              each rank's pulls up to its P bucket and the egress that refills before the next
    #                              tick (`ahead`: the last tick's interval, at most pull_tick_ahead_s), the reads'
    #                              reserve kept by then; every destination within its in-flight cap; urgent first
    "pull_tick_ahead_s": 0.25,  # ... the most a tick plan looks ahead (a late tick does not open a longer burst)
    "pull_parts": False,  # item 7 (note 81): a pull task covers up to pull_parts_bytes of one chain -- consecutive
    #                       segments of one source rank into its reservation -- for a mover whose hello export says
    #                       pull_parts; it answers one landed with a verdict per part (TRTLLM_KV_POOL_PULL_PARTS=1).
    #                       Off: a segment a task, as before
    "pull_parts_bytes": 256
    << 20,  # ... a task's most bytes (the P and egress buckets and the in-flight cap take it
    #                                 whole)
    "pull_parts_bps": 1e9,  # ... and its timeout and deadline grow by its bytes at this rate
    "pull_plan_max_tasks": 8,  # ... at most this many pull tasks a plan, the rest at the next one -- which a landing
    #                            or room then makes at once (a microbench, x86: a plan that issued 25 tasks
    #                            took 2 ms; Grace runs the planner 2.6x slower: 8 keep a plan near 1.6 ms there);
    #                            0: no cap. Not a tick's plan with pull_plan_on_tick (its budgets size it)
    "pull_plan_hand_tasks": -1,  # ... a plan from a hand-off or a gen_end issues at most this many (-1: the plan's
    #                              cap, pull_plan_max_tasks: 16-task plans were most of the p99s seen, 2.9 /
    #                              4.4 ms on Grace), the rest at the next landing, room or tick; 0: none -- every
    #                              chain's first pulls wait for those (the directory world's long prefill lost its end
    #                              so); 2: the world's coverage counts move (a seed without a supersede, I40 6 of 8)
    "pull_burst_s": 0.25,  # a gen GPU's pull bucket holds max(a pull task, P x this) -- plus what its instance's quiet
    #                        part held back, at most P x quiet_s, so the pulls average P over the quiet schedule (0:
    #                        one pull task, as before: that lost the budget of every gap over 7.8 ms between plans)
    "pull_recheck_s": 5.0,  # pull mode: an ended request whose blocks the movers pull asks for a plan this often (a
    #                         safety ask: its rank releases on the landings' task-0 rows; 0: plan_eta_s, as before)
    "lazy_low": 0.10,  # pull_lazy: a rank's free share in a pool group under max(this, its need) is short ...
    "lazy_band": 0.10,  # ... until this much above that
    "lazy_recheck_s": 5.0,  # pull_lazy: a held finished request asks for a plan this often -- a safety ask: nothing
    #                         in its answer is new (its rank never writes; the movers pull it when the rank's room is
    #                         short; it releases on the landings' task-0 rows). 3,300 held chains at 5 s were
    #                         ~660 plans/s on the directory's thread, ahead of their ranks' room and gen_end -- 60 is
    #                         an alternative (TRTLLM_KV_POOL_LAZY_RECHECK_S)
    "lazy_release_s": 0.25,  # pull_lazy: a chain that left its rank counts as selected until a room this much later
    #                          (its rank releases a landed chain a step or two after the rows, then reports)
    "lazy_series_s": 10.0,  # pull_lazy: the stats line's lazy_held_bytes series, one sample this often
    "keep_on_gen": False,  # pull_lazy: held chains in the pool's one LRU, marked reclaimable / demotable, a short
    #                        rank's taken oldest first by their ends' order (
    #                        TRTLLM_KV_POOL_KEEP_ON_GEN=1)
    # keep_on_gen: a rank's FA low water, a share of its FA pool (its room's total_pages; set
    # as 19 GiB on a DEP16 rank's 179.4375 GiB, 183,744 pages of 1 MiB:
    # 19,456 pages there; TRTLLM_KV_POOL_KEEP_LOW_WATER_SHARE) ...
    "keep_low_water_share": 19.0 / 179.4375,
    # ... and the early band above it, one chain a step (7.8 GiB on that pool: 7,987.2 pages;
    # TRTLLM_KV_POOL_KEEP_EARLY_BAND_SHARE)
    "keep_early_band_share": 7.8 / 179.4375,
    "keep_flow": True,  # keep_on_gen: the keep's flow balance -- a rank keeps only while D <= rho x E, its band's top
    #                     at least low water + (D + G) x H (the module doc; TRTLLM_KV_POOL_KEEP_FLOW=0: off)
    "keep_flow_rho": 0.8,  # ... rho (TRTLLM_KV_POOL_KEEP_FLOW_RHO)
    "keep_flow_hyst": 0.1,  # ... a paused keep resumes at D <= rho x (1 - this) x E (TRTLLM_KV_POOL_KEEP_FLOW_HYST)
    "keep_flow_h_s": 10.0,  # ... H, s (TRTLLM_KV_POOL_KEEP_FLOW_H_S)
    "keep_flow_tau_s": 45.0,  # ... the measured egress's EWMA time constant, s; the gen ranks' D's too
    #                           (TRTLLM_KV_POOL_KEEP_FLOW_TAU_S, read by both)
    "keep_pad_release": True,  # keep_on_gen: a room's pad_short releases the rank's oldest kept chain at once (the
    #                            module doc; TRTLLM_KV_POOL_KEEP_PAD_RELEASE=0: off, read by the gen ranks too)
    "keep_max_age_s": 0.0,  # keep_on_gen: a chain kept this long after its decode ended is demoted or dropped (the
    #                         module doc; TRTLLM_KV_POOL_KEEP_MAX_AGE_S; 0: no cap, off unless set)
    "keep_max_share": 0.7,  # keep_on_gen: a rank keeps at most this share of its FA pool, bridge copies included (the
    #                         module doc; TRTLLM_KV_POOL_KEEP_MAX_SHARE; 0: no cap)
    "keep_timeout_drop": False,  # keep_on_gen: a selected chain whose demote pulls time out keep_timeout_drop_n times
    #                              in a row is dropped (the module doc; a POLICY change: off by default;
    #                              TRTLLM_KV_POOL_KEEP_TIMEOUT_DROP=1 on)
    "keep_timeout_drop_n": 3,  # ... that many (TRTLLM_KV_POOL_KEEP_TIMEOUT_DROP_N)
    "pull_source_rule": "room",  # off pull_near, a pull's source rank's own machine (NIC loopback): "room" -- last
    #                              among the machines with free room for its chain, ahead of any eviction; when none
    #                              has room, the pool's one LRU over all of them, the source's too (otherwise a
    #                              generation machine's arena can hold a large share of the host pool and stay empty);
    #                              "evict" -- the old rule: only when no other machine can take it, even by evicting,
    #                              never while another is only busy; "never" -- not at all: no NIC loopback pull
    #                              (mismatching pages were seen on loopback pulls; correctness first)
    #                              (TRTLLM_KV_POOL_PULL_SOURCE_RULE)
    "pull_near": False,  # own tray first: a pull lands near its source rank -- free grains weighted 4 on its own
    #                      machine (NIC loopback), 2 in its NVLink domain (`domains`; unknown: never), 1 elsewhere
    #                      (TRTLLM_KV_POOL_PULL_NEAR=1); placements counted per tier (pull_near on the stats line).
    #                      Off: the source rank's machine last (`_plan_pulls`)
    "early_demote": False,  # the end an end continued is demoted once that one is readable whole -- window landed,
    #                        every row landed or gen-held with its pages named and signed: kept, but first in the
    #                        LRU (demote_predecessor_s); that end's landing supersedes it, its loss restores it (I53).
    #                        Off by default (it changes eviction choices: a run decides); TRTLLM_KV_POOL_EARLY_DEMOTE=1
    #                        on. Off: kept unevictable until that end landed whole, as before
    "demote_predecessor_s": 600.0,  # ... ordered in the pool's LRU as if last used this much earlier (its real age
    #                                stays its age: eviction ages, evicted_young)
    "early_supersede": False,  # (TRTLLM_KV_POOL_EARLY_SUPERSEDE=1) the end an end continued goes -- superseded, as at
    #                           that end's landing (I13) -- once that end is readable whole where it is (window landed
    #                           on the host, every row landed or gen-held with its pages named by a gen_end and signed),
    #                           not only once it landed whole: no old end's window held through the pulls or a lazy hold
    #                           (192 GiB in one run). No eviction order changes (the pool's LRU), the
    #                           retire comes sooner. Its cost: that end lost before it landed whole (a pull failed, a
    #                           keep dropped its chain, a lender took its pages back) leaves neither end to resume at --
    #                           counted superseded_early_lost(_blocks), the I53 ablation's behavior made a switch. Over
    #                           early_demote when both are on. "handoff" (=handoff): at once, when that end registers at
    #                           its hand-off -- mainline's rule (its store deletes the old end when the new one is
    #                           saved), readable or not (152 GiB more in one run, 0 successors lost
    #                           before landing; a first prompt's end stays under keep_anchor). Both modes count the
    #                           turns that missed an end retired early: a bind whose rows past its resume point an end
    #                           so retired would have served (superseded_early_fork, _blocks). Off: as before
    "evict_stranded": True,  # a stranded end (one end below it, not the end a live one continues: stranded_sources)
    #                       is the LRU's at its own age, as a leaf -- its window goes, its rows stay with the end
    #                       below (TRTLLM_KV_POOL_EVICT_STRANDED=0: only leaves, as before)
    "evict_inner": "",  # (TRTLLM_KV_POOL_EVICT_INNER=age|value) an inner end -- ends hang from it, no live
    #                    end continues it (succ 0), not landing, no tenant: a stranded end or a branch point -- is
    #                    the LRU's alone: its window goes, its rows stay with the ends below (`_inner`). Its age is
    #                    its own use (`hit`: registered, a part landed, a bind resumed at it), never a lookup passing
    #                    through to an end below it. age: in the one LRU at that age; value: that age less
    #                    A x max(0, 1 - d / d_ref) -- d the tokens a resume at it saves (over the nearest live end
    #                    above it whose window is there; 0 when an end below it holds its point in its own tail) a
    #                    GiB of its window, A its arena's eviction age p50 and d_ref the d a GiB of its arena's
    #                    evicted leaves (window and own rows), both measured (`_inner_shift`). latest_only (the
    #                    rule): only a conversation's newest ends -- the leaves, each branch's own
    #                    -- are normal; every end other ends hang from (I13's predecessor, an inner end, a branch
    #                    point) is discardable: kept, but every eviction takes the discardable ones first, oldest own
    #                    use first, and only then the normal LRU. "": off, as before
    "hold_valve": True,  # pull mode: a generation rank holding more than its hold budget -- pages of ended decodes
    #                      not landed -- gets its next hand-offs inclusive (nothing moves), and while the ranks
    #                      together hold past the sum of their budgets every bind is (the context rank writes the
    #                      host copy, the rank frees at decode end) (TRTLLM_KV_POOL_HOLD_VALVE=0: off)
    "hold_committed": False,  # ... and at a bind (pull mode) by what is committed too: every gen rank's pages not
    #                           landed (held, or still decoding) plus the private bytes of candidates bound and not
    #                           handed off yet -- this bind's own included --, against the sum of the budgets: what
    #                           held alone sees only at the decode ends. Off by default (it changes which chains go
    #                           inclusive: a run decides); TRTLLM_KV_POOL_HOLD_COMMITTED=1 on
    "hold_share": 0.10,  # ... the budget: min(this share of the rank's FA pool -- its hello's fa_pool_pages --,
    "hold_s": 2.0,  # ... its pull rate P x this many seconds)
    "source_quarantine_s": 30.0,  # a source a context rank reported unreadable (load_done `unreadable`) is bound by
    #                               nobody for this long, doubled at each report again up to source_quarantine_max_s;
    #                               then the next bind may read it again (a probe): its clean load_done -- or, for a
    #                               generation rank or a lender, a pull of it that landed -- ends the quarantine
    "source_quarantine_max_s": 300.0,
    "hold_bind_per_rank": False,  # ... and a bind's chain is predicted inclusive -- the context rank writes its new
    #                               blocks itself (fa_write), the generation rank will own nothing of it -- when no
    #                               generation rank has room for its private bytes within its own budget (budget -
    #                               held >= private, or holding nothing: one chain larger than a budget may go to an
    #                               empty rank), in place of the ranks' summed holds against the summed budgets (a
    #                               bind does not know its rank yet; the router's held-KV key places it on the least
    #                               held one); with keep_on_gen the budget is the watermark's (free FA pages above the
    #                               early band, `_hold_no_rank_room`). Counted valve_bind_per_rank_*; a valve chain
    #                               whose context write found no room is the pool's loss (dropped_on_hold_cap_*).
    #                               Off by default (it changes which chains go inclusive);
    #                               TRTLLM_KV_POOL_HOLD_BIND_PER_RANK=1 on
    "hold_sample_s": 1.0,  # ... its held bytes sampled this often (the stats line's p50 / p99)
    "keep_budget": False,  # pull modes: one dirty-byte budget per generation rank for pull's holds and pull_lazy's
    #                        keeps (the module doc): in place of the hold valve's and the keep
    #                        flow's bind and hand-off rules. Off by default (it changes which chains go inclusive);
    #                        TRTLLM_KV_POOL_KEEP_BUDGET=1 on
    "keep_budget_tau_k_s": 300.0,  # ... K, a rank's reserve: its fluid backlog's peak, decayed with this time constant
    #                                (TRTLLM_KV_POOL_KEEP_BUDGET_TAU_K_S)
    "keep_budget_hold_floor_s": 30.0,  # ... pull mode: a hold not landed max(3 x its expected landing, this) after its
    #                                    decode ended is dropped (TRTLLM_KV_POOL_KEEP_BUDGET_HOLD_FLOOR_S)
    "keep_budget_check_s": 0.05,  # ... a pull's landing check, in every expected landing (s)
    "keep_budget_formula": 1,  # ... 1: as built (B = FA - K - clean bytes in decode; Q takes every hand-off's bytes);
    #                            2: Q takes a hand-off's dirty bytes
    #                            alone (what it gave its rank to send back over its egress: the prefix that moved to it
    #                            and its delta -- an inclusive hand-off's prefix stays on the host and adds nothing), K
    #                            is capped at keep_budget_k_cap_share of the rank's FA pool, and B = FA - min(K, cap):
    #                            the clean bytes in decode (their host copy is their home) take no budget.
    #                            (TRTLLM_KV_POOL_KEEP_BUDGET_FORMULA, 1 or 2)
    "keep_budget_k_cap_share": 0.5,  # ... formula 2: K's cap, a share of the rank's FA pool
    #                                  (TRTLLM_KV_POOL_KEEP_BUDGET_K_CAP_SHARE, 0 < share <= 1)
    "keep_budget_admit_reserve": False,  # ... B less an admission reserve: the largest hand-off its rank has taken
    #                                      so far plus the low water (keep_low_water_share of its FA pool) -- room
    #                                      kept for the next admission, so a rank goes over its budget (its
    #                                      hand-offs inclusive) before its FA fills (simulated at the
    #                                      measured E: formula 2's admissions waited 16 %).
    #                                      Off by default (TRTLLM_KV_POOL_KEEP_BUDGET_ADMIT_RESERVE=1 on)
    "keep_policy": "budget",  # keep_on_gen (pull_lazy): "budget" -- the layers above as set; "watermark" (with
    #                           home_last_taker only: refused without it)
    #                           (TRTLLM_KV_POOL_KEEP_POLICY=watermark):
    #                           a rank keeps every chain whose decode ended and gives up its oldest (the pool's LRU,
    #                           `_keep_take`: demoted or dropped as ever) only while its free share in a pool group is
    #                           under max(lazy_low, need / total), until it would be back at that + lazy_band; none
    #                           of the other layers decides then -- keep_on_gen's low water and early band, keep_flow's
    #                           pause, keep_budget (B / K / Q: no inclusive hand-off for a budget), the hold valve's
    #                           bind rule, keep_max_age_s, keep_max_share (`_wm_on`)
    "home_last_taker": False,  # keep_policy watermark (TRTLLM_KV_POOL_HOME_LAST_TAKER=1): a chain's
    #                            home is the rank that took it last -- no bind is predicted inclusive (its context
    #                            rank writes no FA to the host), every hand-off is exclusive (its private segments'
    #                            host copies go, as an exclusive hand-off's always did), but copy mode, a rank no
    #                            mover reads (unreadable) and a rank the watermark is taking chains from (short:
    #                            what it took now would leave again at once)
    "pull_old_s": 10.0,  # the stats line counts pull tasks in flight longer than this, per source rank
    "pull_gibps_fixed": 0.0,  # > 0, pull modes: every instance's P fixed at this many GiB/s per gen GPU -- the tax
    #                           loop computes and logs its taxes, never changes P (TRTLLM_KV_POOL_PULL_GIBPS_FIXED)
    "lru_near_s": 10.0,  # the pool's one LRU: with pull_near, a pull's tier decides among the candidates whose oldest
    #                      evictable units are within this many seconds of the oldest one
    "arena_cap_gib": 0.0,  # > 0: each host arena (machine, NUMA node) holds at most this many GiB -- the grains past
    #                        it reserved at its export (TRTLLM_KV_POOL_ARENA_CAP_GIB; for memory pressure tests); 0: all
    "device_fa": False,  # a context rank's FA writes (fa_write) may go to its machine's device arenas, its
    #                      own GPU's first (TRTLLM_KV_POOL_DEVICE_FA=1 at the start); off: no write goes to one
    "load_is_move": False,  # M4: a moving segment's host copy goes once its load is verified and its request's first
    #                         pass ran (`moved`), not at the hand-off (the env's TRTLLM_KV_POOL_LOAD_IS_MOVE=1)
    "move_used_only": True,  # a move (M4's, an exclusive hand-off's, a gen move) takes only segments wholly inside
    #                          the blocks the request's loads wrote from the pool (`used` on load_done / moved /
    #                          handoff; without it [from, hit) of the bind, counted *_without_used); the rest keeps its
    #                          host copy (move_unloaded_kept_blocks). I60; TRTLLM_KV_POOL_MOVE_USED_ONLY=0: an A/B only
    "gen_move": True,  # pull mode: a next turn that reads its resumed end's private segments from the rank still
    #                    holding them (not landed) takes them along -- never pulled from there; at its exclusive
    #                    hand-off they are its rank's, the old rank releases them (TRTLLM_KV_POOL_GEN_MOVE=0: off)
    "debug": False,  # check_invariants() after every message and tick (and the stats line's audit on every line)
    "alloc_extents": False,  # a multi-page object that no one free extent fits gets its pages carved from whole
    #                          extents, smallest first -- a run an extent, not a take a page (GrainArena.alloc): the
    #                          same grains free and taken, the same evictions, other grains (env
    #                          TRTLLM_KV_POOL_ALLOC_EXTENTS=1); False: page by page, as before
    "void_index": True,  # the room valve (`_void_for_room`) looks among the units still landing (`_landing`), not all
    #                      (a replay on Grace: 520k calls, each a pass over every unit); False: over all, as before
    "stats_sliced": False,  # the server's stats line in parts of at most stats_slice_ms between inputs (yielding to a
    #                         waiting one), not at once (in one run: 27.5 ms on average, 99 ms p99, on the serving
    #                         thread); env TRTLLM_KV_POOL_STATS_SLICED=1. The last line is whole, as before.
    "stats_pass_s": 20.0,  # ... a pass starts at most this often (the line, every stats_every_s, shows the last
    #                         whole one: walks_age_s); 0: one after the other, as before (in one run the walks
    #                         were 70 % of the tick's time, a pass every ~0.3 s)
    "stats_slice_ms": 2.0,  # the stats line's table walks (unique_bytes, dup_*_bytes, the ranks' oldest segment not
    #                         landed) run this long a tick, a pass over a few seconds, the line showing the last whole
    #                         pass (walks_age_s); 0, debug, or the last line: all at once, as before
    "stats_audit_every": 0,  # the stats line's full-table audit -- orphan_bytes and reachability (unreachable_bytes,
    #                           stranded_windows, stranded_fa_heads) -- on every this many lines (the first, the last
    #                           at the end, every one with `debug`); the lines between repeat its last values
    #                           (audit_age_s: how old): a full walk of every row on the directory's one thread (11
    #                           nodes: 400 ms on x86), every 30 s, stalled every rank's lookups and binds. 0 (the
    #                           default): the last line's only (and debug's) -- its fields absent until then
    "record_events": False,  # keep evictions / supersedes / voids in `events` (tests)
    "clock_per_input": True,  # one clock reading per message, tick and departure, held while it runs (`_Clock`): a
    #                           replay of a recording makes the live decisions; False: read at every use, as before
    "stats_every_s": 60.0,
}
DEFAULTS.update(VICTIM_OPTIONS)  # victim pages (victim.py), off by default


#: The cyclic collector's pauses in this process (`gc_probe`, installed by the server; the stats line's `gc`).
GC_PAUSES = {"count": 0, "total_ms": 0.0, "max_ms": 0.0, "by_generation": {}}
_GC_START: List[float] = []


def _gc_callback(phase: str, info: dict) -> None:
    if phase == "start":
        _GC_START[:] = [time.perf_counter()]
    elif _GC_START:
        ms = (time.perf_counter() - _GC_START[0]) * 1e3
        GC_PAUSES["count"] += 1
        GC_PAUSES["total_ms"] += ms
        GC_PAUSES["max_ms"] = max(GC_PAUSES["max_ms"], ms)
        g = str(info.get("generation"))
        GC_PAUSES["by_generation"][g] = GC_PAUSES["by_generation"].get(g, 0) + 1


def gc_probe(freeze: bool = True) -> None:
    """The server's collector policy: what exists at the start (imports, the tables' first objects) is frozen out of
    every pass (gc.freeze), the young passes are rare, and every pause is timed (GC_PAUSES). A full pass otherwise
    walks every live object: at an 11-node pool's tables, hundreds of ms on a Grace core."""
    gc.set_threshold(50_000, 50, 100)
    if freeze:
        gc.collect()
        gc.freeze()
    if _gc_callback not in gc.callbacks:
        gc.callbacks.append(_gc_callback)
        atexit.register(
            gc_unprobe
        )  # (out before the module's names go at exit: a last pass would find them None)


def gc_unprobe() -> None:
    """The pause timer out of the collector's callbacks (GC_PAUSES keeps what it counted)."""
    if _gc_callback in gc.callbacks:
        gc.callbacks.remove(_gc_callback)


def _median(values: Sequence[float]) -> float:
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def _doc_fingerprint(doc) -> str:
    """layout.PoolLayout.fingerprint of a fingerprint document."""
    return hashlib.blake2b(json.dumps(doc, sort_keys=True).encode(), digest_size=16).hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# grains


class GrainArena:
    """The free list of one (machine, NUMA node): `segments` arena segments of `gps` grains each. Free extents
    [start, start + length) by start and by end, binned by bit length; an extent never crosses a segment."""

    def __init__(
        self,
        machine: str,
        numa: int,
        segments: int,
        gps: int,
        reserved: Iterable[Sequence[int]] = (),
    ):
        self.machine, self.numa, self.segments, self.gps = (
            str(machine),
            int(numa),
            int(segments),
            int(gps),
        )
        self.key = (self.machine, self.numa)
        self.state = np.zeros(self.segments * self.gps, np.uint8)
        self._len: Dict[int, int] = {}
        self._end: Dict[int, int] = {}
        self._bins: List[set] = [set() for _ in range(self.gps.bit_length() + 1)]
        self.free = 0
        self.shape = {"one_run": 0, "paged": 0, "fragmented": 0}
        self.forward = [
            -1
        ] * self.segments  # each segment's forwarding card (the export's), -1 if none
        self.owner: Optional[str] = None  # a device arena's rank (its objects go when it leaves)
        self.arena_id = (
            self.machine
        )  # the export's key: the machine, or "<machine>/gpu<d>" for a device arena
        self.reserved = (
            0  # grains never on the free lists (the export's rings and check areas, a cap)
        )
        self.extents_first = (
            False  # alloc_extents: a multi-page object's pages carved from whole extents
        )
        for s in range(self.segments):
            self._insert(s * self.gps, self.gps)
        for seg, off, count in reserved:
            self._carve(int(seg) * self.gps + int(off), int(count))

    @property
    def total(self) -> int:
        return self.segments * self.gps

    @property
    def usable(self) -> int:
        """Grains an object may ever get here: all but the reserved ones."""
        return self.total - self.reserved

    def cap(self, grains: int) -> int:
        """Reserve every free grain at or past index `grains` (a cap on what this arena holds); the grains reserved."""
        n = 0
        for s, k in sorted(self._len.items()):
            lo = max(s, int(grains))
            if lo < s + k:
                self._carve(lo, s + k - lo)
                n += s + k - lo
        return n

    def _insert(self, start: int, length: int) -> None:
        self._len[start] = length
        self._end[start + length] = start
        self._bins[length.bit_length() - 1].add(start)
        self.free += length

    def _remove(self, start: int) -> int:
        length = self._len.pop(start)
        del self._end[start + length]
        self._bins[length.bit_length() - 1].discard(start)
        self.free -= length
        return length

    def _carve(self, start: int, count: int) -> None:
        for s, n in list(self._len.items()):
            if s <= start and start + count <= s + n:
                self._remove(s)
                if start > s:
                    self._insert(s, start - s)
                if s + n > start + count:
                    self._insert(start + count, s + n - start - count)
                self.state[start : start + count] = RESERVED
                self.reserved += count
                return
        raise ValueError(f"{self.key}: reserved grains [{start}, {start + count}) are not free")

    def take(self, k: int) -> int:
        """The start of `k` contiguous free grains, -1 if there is no such extent."""
        b = k.bit_length() - 1
        if b >= len(self._bins):
            return -1
        found = -1
        for s in self._bins[b]:
            if self._len[s] >= k:
                found = s
                break
        if found < 0:
            for i in range(b + 1, len(self._bins)):
                if self._bins[i]:
                    found = next(iter(self._bins[i]))
                    break
        if found < 0:
            return -1
        length = self._remove(found)
        if length > k:
            self._insert(found + k, length - k)
        return found

    def give(self, start: int, k: int) -> None:
        if start % self.gps and start in self._end:
            left = self._end[start]
            k += self._remove(left)
            start = left
        end = start + k
        if end % self.gps and end in self._len:
            k += self._remove(end)
        self._insert(start, k)

    def _add(self, runs: List[List[int]], s: int, n: int) -> None:
        if runs and runs[-1][0] + runs[-1][1] == s and s % self.gps:
            runs[-1][1] += n
        else:
            runs.append([s, n])

    def alloc(self, pages: int, gpp: int) -> Optional[List[Tuple[int, int, int]]]:
        """(segment, offset, count) runs covering `pages` pages of `gpp` grains back to back: one run if one is free,
        else contiguous pages, else single grains (the fragmented fallback). None if fewer grains are free."""
        need = pages * gpp
        if need > self.free or need <= 0:
            return None
        runs: List[List[int]] = []
        s = self.take(need) if need <= self.gps else -1
        if s >= 0:
            runs.append([s, need])
            self.shape["one_run"] += 1
        elif self.extents_first:
            left = self._carve_pages(runs, pages, gpp)
            for _ in range(left * gpp):
                self._add(runs, self.take(1), 1)
            self.shape["fragmented" if left else "paged"] += 1
        else:
            split = False
            for _ in range(pages):
                s = self.take(gpp)
                if s >= 0:
                    self._add(runs, s, gpp)
                    continue
                split = True
                for _ in range(gpp):
                    self._add(runs, self.take(1), 1)
            self.shape["fragmented" if split else "paged"] += 1
        return [(st // self.gps, st % self.gps, n) for st, n in runs]

    def set_state(self, runs: Iterable[Tuple[int, int, int]], code: int) -> None:
        for seg, off, n in runs:
            a = seg * self.gps + off
            self.state[a : a + n] = code

    def release(self, runs: Iterable[Tuple[int, int, int]]) -> None:
        for seg, off, n in runs:
            a = seg * self.gps + off
            self.state[a : a + n] = 0
            self.give(a, n)

    def _carve_pages(self, runs: List[List[int]], pages: int, gpp: int) -> int:
        """alloc_extents: whole pages carved from whole free extents, the smallest bin first (as the page-by-page
        takes drain them) -- a run an extent, not a take a page (a whole chain's reservation on a near-full,
        fragmented arena: 1,300 pages in 0.04-0.08 ms, not 0.62, x86; a gen_end tail spent 5.03 ms in
        _alloc on Grace). The pages it could not place whole (no extent of gpp left), returned."""
        left = pages
        for i in range(gpp.bit_length() - 1, len(self._bins)):
            while left and self._bins[i]:
                s = next((x for x in self._bins[i] if self._len[x] >= gpp), -1)
                if s < 0:
                    break
                length = self._remove(s)
                k = min(length // gpp, left)
                if length > k * gpp:
                    self._insert(s + k * gpp, length - k * gpp)
                self._add(runs, s, k * gpp)
                left -= k
            if not left:
                break
        return left

    def extents(self) -> List[Tuple[int, int]]:
        return sorted(self._len.items())


class _Clock:
    """The directory's clock (and its wall clock): `real` read once per input -- `at`, held by handle / tick /
    peer_gone (clock_per_input) -- so every decision of one message or tick sees one time, the time its recording
    carries: a replay (`replay`) then makes the live run's decisions exactly (the token buckets', the deadlines')."""

    __slots__ = ("real", "at")

    def __init__(self, real: Callable[[], float]):
        self.real, self.at = real, None

    def __call__(self) -> float:
        return self.real() if self.at is None else self.at


class GenEgress:
    """The NIC egress of each generation GPU, shared by everything that reads its HBM: gen_reads granted at bind
    (change-2 and next-turn reads) and (M1b) the movers' write-back pulls (`take` is their hook). One token bucket per
    gen rank ("instance/rank"): `rate` bytes/s, at most `burst` banked. The rate is a hard ceiling, not the operating
    point (all 16 GPUs NIC-read at 8 / 12 / 16 GB/s cost +0.37 / +0.70 / +0.70 % of a step, with
    the ~7 GB/s hand-off inbound +0.47-0.49 %: flat from 12 to 16, so 16 GB/s absorbs bursts at no extra cost); the
    budget loop sets the write-back's operating point. A piece larger than `burst` goes when the bucket is full,
    leaving a debt the next pieces wait out."""

    def __init__(self, rate: float, burst: float, clock: Callable[[], float]):
        self.rate, self.burst, self.clock = float(rate), max(1.0, float(burst)), clock
        self._b: Dict[str, List[float]] = {}  # gen -> [tokens, at]
        self.granted: Dict[str, int] = {}
        self.waits: Dict[str, int] = {}

    def level(self, gen: str, now: Optional[float] = None) -> float:
        """The bytes `gen`'s bucket holds now (negative: a debt)."""
        b = self._b.get(gen)
        if b is None:
            return self.burst
        now = self.clock() if now is None else now
        return min(self.burst, b[0] + max(0.0, now - b[1]) * self.rate)

    def take(self, gen: str, nbytes: int, now: Optional[float] = None) -> float:
        """Consume `nbytes` of `gen`'s egress: 0.0 if the bucket holds them (taken), else the seconds until it will
        (nothing taken). A rate of 0 or less: no limit."""
        if self.rate <= 0:
            self.granted[gen] = self.granted.get(gen, 0) + nbytes
            return 0.0
        now = self.clock() if now is None else now
        tokens = self.level(gen, now)
        need = min(float(nbytes), self.burst)
        if tokens >= need:
            self._b[gen] = [tokens - nbytes, now]
            self.granted[gen] = self.granted.get(gen, 0) + nbytes
            return 0.0
        self._b[gen] = [tokens, now]
        self.waits[gen] = self.waits.get(gen, 0) + 1
        return (need - tokens) / self.rate

    def charge(self, gen: str, nbytes: int, now: Optional[float] = None) -> None:
        """Consume `nbytes` of `gen`'s egress now, into a debt if the bucket holds less (a tick plan's pulls: what
        refills before the next tick pays it, `Directory._plan_pulls`)."""
        self.granted[gen] = self.granted.get(gen, 0) + nbytes
        if self.rate > 0:
            now = self.clock() if now is None else now
            self._b[gen] = [self.level(gen, now) - nbytes, now]

    def reserve(self, gen: str, nbytes: int, now: Optional[float] = None) -> Tuple[float, float]:
        """A gen read of `nbytes` booked on `gen`'s egress now, behind every one booked before it (the bucket goes
        into debt: the next booking starts later -- first come, first served): (at_s, done_s), seconds from now --
        when the bucket holds its first min(nbytes, burst) (the reader may start), and when it has covered all of it
        (the reader spreads its pulls up to then, never faster than the rate). A rate of 0 or less: (0, 0)."""
        self.granted[gen] = self.granted.get(gen, 0) + int(nbytes)
        if self.rate <= 0:
            return 0.0, 0.0
        now = self.clock() if now is None else now
        tokens = self.level(gen, now)
        at = max(0.0, (min(float(nbytes), self.burst) - tokens) / self.rate)
        done = max(at, (float(nbytes) - tokens) / self.rate)
        self._b[gen] = [tokens - nbytes, now]
        if at > 0:
            self.waits[gen] = self.waits.get(gen, 0) + 1
        return at, done

    def refund(self, gen: str, nbytes: int, now: Optional[float] = None) -> None:
        """A booking given back unread (its grant returned, or its reader gone): its bytes back in `gen`'s bucket, at
        most the burst -- the bookings behind it move up."""
        if self.rate <= 0 or gen not in self._b:
            return
        now = self.clock() if now is None else now
        self._b[gen] = [min(self.burst, self.level(gen, now) + nbytes), now]

    def forget(self, gen: str) -> None:
        """A generation rank that left: its bucket and counts go (Directory._forget_gen)."""
        self._b.pop(gen, None)
        self.granted.pop(gen, None)
        self.waits.pop(gen, None)

    def stats(self) -> dict:
        now = self.clock()
        return {
            "bps": self.rate,
            "burst": self.burst,
            "ranks": {
                g: {
                    "granted_bytes": self.granted.get(g, 0),
                    "waits": self.waits.get(g, 0),
                    "level_bytes": round(self.level(g, now)),
                }
                for g in sorted(set(self.granted) | set(self.waits))
            },
        }


# ---------------------------------------------------------------------------------------------------------------
# rows


class _Book(dict):
    """A table that counts its changes (`v`: the planner's caches key on it) and, with `on_drop`, says which entry
    was replaced or removed (the chain-rest cache forgets that entry's request)."""

    __slots__ = ("v", "on_drop")

    def __init__(self, on_drop: Optional[Callable] = None):
        super().__init__()
        self.v, self.on_drop = 0, on_drop

    def __setitem__(self, k, val) -> None:
        old = dict.get(self, k)
        dict.__setitem__(self, k, val)
        self.v += 1
        if old is not None and old is not val and self.on_drop is not None:
            self.on_drop(old)

    def __delitem__(self, k) -> None:
        old = dict.pop(self, k)
        self.v += 1
        if self.on_drop is not None:
            self.on_drop(old)

    def pop(self, k, *default):
        if k not in self:
            if default:
                return default[0]
            raise KeyError(k)
        old = dict.pop(self, k)
        self.v += 1
        if self.on_drop is not None:
            self.on_drop(old)
        return old

    def setdefault(self, k, default=None):
        if k not in self:
            self[k] = default
        return dict.__getitem__(self, k)

    def update(self, *args, **kw) -> None:
        for k, val in dict(*args, **kw).items():
            self[k] = val

    def popitem(self):
        k = next(reversed(self.keys()))
        return k, self.pop(k)

    def clear(self) -> None:
        for k in list(self):
            del self[k]


#: The fields of a segment (and of a request) a chain's rest to pull depends on (`_chain_rest`): setting one forgets
#: the request's cached rest (`book`, the directory's cache, when the planner's caches are on).
_REST_FIELDS = frozenset(("owner", "rid", "gen", "task", "attempt", "gencopy"))
_REQ_REST_FIELDS = frozenset(("dead", "gen_pages"))
_INT_TYPES = frozenset((int, bool))  # what JSON gives that isinstance(x, int) takes (`_fa_pages`)


class _Host:
    __slots__ = (
        "arena",
        "runs",
        "pages",
        "gpp",
        "state",
        "readers",
        "inflight",
        "writer",
        "obj",
        "qrid",
        "qcheck",
        "qwhy",
    )

    def __init__(self, arena: GrainArena, runs, pages: int, gpp: int, state: str, writer: str = ""):
        self.arena, self.runs, self.pages, self.gpp = arena, runs, pages, gpp
        self.state, self.readers, self.inflight, self.writer, self.obj = state, 0, 0, writer, None
        self.qrid = ""  # quarantined: the request of the task it was written for
        self.qcheck = (
            False  # ... for a check still running: only its answer, or its checker's link, frees it
        )
        self.qwhy = (
            ""  # ... and why (`_quarantine`: quarantined_grains_<why>, quarantined_now's by_cause)
        )

    @property
    def machine(self) -> str:
        return self.arena.machine

    def wire(self) -> List[List[int]]:
        return [[self.arena.numa, s, o, n] for s, o, n in self.runs]


class _Seg:
    __slots__ = (
        "key",
        "start",
        "n",
        "hashes",
        "sigs",
        "known",
        "owner",
        "rid",
        "gen",
        "state",
        "version",
        "host",
        "units",
        "last_use",
        "task",
        "move_by",
        "attempt",
        "gencopy",
        "since",
        "held",
        "book",
        "bridge",
    )

    def __setattr__(self, name: str, value) -> None:
        if name in _REST_FIELDS:
            book = getattr(self, "book", None)
            if book is not None:
                if name == "rid":
                    book.pop(getattr(self, "rid", None), None)
                    book.pop(value, None)
                elif (
                    self._counts()
                    or (
                        value == GEN
                        if name == "owner"
                        else value is None
                        if name == "task"
                        else False
                    )
                    and self._counts(name, value)
                ):
                    book.pop(
                        getattr(self, "rid", None), None
                    )  # (one that counts neither before nor after: its
        object.__setattr__(
            self, name, value
        )  # chain's rest is as it was -- a landing's fields, a pull's own)

    def _counts(self, name: str = "", value=None) -> bool:
        """Whether this segment may count in its chain's rest (`_chain_rest`: a gen-owned one without a task) -- with
        `name` set to `value`."""
        owner = value if name == "owner" else getattr(self, "owner", None)
        task = value if name == "task" else getattr(self, "task", None)
        return owner == GEN and task is None

    def full(self) -> bool:
        return self.known == (1 << self.n) - 1


class _Win:
    __slots__ = (
        "key",
        "end",
        "pages",
        "sigs",
        "state",
        "version",
        "host",
        "unit",
        "rid",
        "task",
        "last_use",
        "tail",
    )


class _Unit:
    __slots__ = (
        "uid",
        "key",
        "end",
        "path",
        "win",
        "parent",
        "kids",
        "last_use",
        "seq",
        "pending",
        "source",
        "rid",
        "live",
        "order",
        "client",
        "succ",
        "forked",
        "early",
        "early_key",
        "demoted",
        "superseded",
        # order: its place in the pool's LRU (`_order`); client: its last use by a client -- a
        "anchor",
        "hit",
    )


#          lookup, bind, load_done or decode end; superseded: the end that superseded it while it stays
#          (`keep_superseded`), else None; anchor: a first-prompt end (its writer continued no end exactly: 1; 2 once
#          keep_superseded kept it past a successor's landing), else 0;
#          succ: live ends that continue it, not completed; forked: two ends below it once; early / early_key: the end
#          (block, key) it demoted while readable whole, till it landed whole; demoted: the end that demoted it;
#          hit: its own last use -- registered, a part landed, a bind resumed at it (never a lookup passing through)


class _Req:
    __slots__ = (
        "rid",
        "chain",
        "n",
        "peer",
        "at",
        "mode",
        "grants",
        "loads",
        "resume",
        "win",
        "sigs",
        "known",
        "sig_bad",
        "gen",
        "gen_peer",
        "handed",
        "unit",
        "owned",
        "tasks",
        "ended",
        "verify_bad",
        "dead",
        "expected_end",
        "predicted",
        "gen_pages",
        "gencopies",
        "miss",
        "granted",
        "inclusive",
        "ended_at",
        "tail_resume",
        "book",
        "gen_moves",
        "gone_why",
        "handed_at",
        "committed",
        "ctx_dirty",
        "ctx_clean",
        "live_on",
        "live_pages",
        "fa_ahead",
        "fa_end",
        "fa_tail",
    )

    def __setattr__(self, name: str, value) -> None:
        if name in _REQ_REST_FIELDS:
            book = getattr(self, "book", None)
            if book is not None:
                book.pop(getattr(self, "rid", None), None)
        object.__setattr__(self, name, value)


class _Grant:
    __slots__ = (
        "gid",
        "rid",
        "reads",
        "moves",
        "pinned",
        "loaded",
        "handed",
        "dead",
        "peer",
        "gen_reads",
        "ctx",
        "victim_rows",
        "used",
        "span",
        "egress",
    )  # used: [(lo, hi)] its loads wrote (load_done's `used`),


#                       None until then; span: (from, served) of its bind (the fallback); egress: [(gen, bytes)] its gen
#                       reads booked (`GenEgress.reserve`), given back if it is returned unread


class _GenCopy:
    """A generation rank's HBM copy of blocks [first, first + len(pages)) its request owns, readable from that
    request's first gen_end (which names the pages) until they land (on gen and not landed is a
    readable location). `readers`: gen_reads not done (load_done); while there are any, the rank's release of these
    pages -- a `landed` note, ok or given up -- waits in `pending` (I16). `bridge`: the key of the segment it is
    the move bridge of (`Directory._bridge`: the segment a load took along, its new owner's copy not readable yet),
    else None."""

    __slots__ = (
        "rid",
        "gen",
        "generation",
        "first",
        "pages",
        "readers",
        "pending",
        "live",
        "bridge",
    )

    def __init__(self, rid: str, gen: Tuple[str, int], generation, first: int, pages: List[int]):
        self.rid, self.gen, self.generation, self.first, self.pages = (
            rid,
            gen,
            generation,
            first,
            pages,
        )
        self.readers, self.pending, self.live, self.bridge = 0, None, True, None


class _Task:
    __slots__ = (
        "tid",
        "rid",
        "stamp",
        "kind",
        "writer",
        "arena",
        "parts",
        "dropped",
        "state",
        "deadline",
        "first",
        "count",
        "checker",
        "named",
        "at",
    )


class _Budget:
    """`keep_budget`: one generation rank's book, every field as of `at` (`_kb_advance`).
    live: the FA pages of its decodes not ended (every block handed to it, dirty or clean); d: D, the bytes its
    hand-offs bring a second (an exponential kernel of keep_flow_tau_s; a readout); meas, out, busy: its measured
    write-back egress (an EWMA of keep_flow_tau_s of its landed pull bytes over the intervals its pulls had work, else
    its cap), the bytes landed since `at`, and whether it had work at `at`; q, k: its fluid backlog -- its hand-offs
    drained at E -- and K, the backlog's peak decayed over keep_budget_tau_k_s; holds: pull mode's FIFO of its holds
    by their decode end, [ended, rid, leak at, due, leaked]; eta, eta_tail: its pulls in flight, tid -> [rid, first,
    count, expected landing], and the last such landing (its pulls drain one after the other)."""

    __slots__ = (
        "live",
        "d",
        "meas",
        "out",
        "busy",
        "q",
        "k",
        "at",
        "holds",
        "eta",
        "eta_tail",
        "big",
    )

    def __init__(self, at: float, cap: float):
        self.live, self.d, self.meas, self.out, self.busy = 0, 0.0, cap, 0, False
        self.q, self.k, self.at = 0.0, 0.0, at
        self.big = 0  # keep_budget_admit_reserve: the largest hand-off's bytes on this rank so far
        self.holds: deque = deque()
        self.eta: Dict[int, list] = {}
        self.eta_tail = at


# ---------------------------------------------------------------------------------------------------------------
# the state machine


class Directory:
    """The pool's directory as a pure state machine (see the module doc). `layout_fingerprint`: the one every rank and
    mover must report at `hello` (None: the first one reported); `arenas`: {machine: export or describe()} known
    before their movers say hello; `wall`: the ranks' clock (the quiet schedule); `options`: `DEFAULTS`."""

    def __init__(
        self,
        layout_fingerprint: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        ablate: Iterable[str] = frozenset(),
        arenas: Optional[Dict[str, dict]] = None,
        wall: Callable[[], float] = time.time,
        **options,
    ):
        self.ablate = frozenset(ablate)
        bad = sorted(
            self.ablate
            - set(INVARIANTS)
            - set(VICTIM_INVARIANTS)
            - set(KEEP_INVARIANTS)
            - set(SOURCE_INVARIANTS)
        )  # (victim.py's, keep_on_gen's, the source quarantine's)
        if bad:
            raise ValueError(
                f"unknown invariants {bad}: one of "
                f"{INVARIANTS + tuple(VICTIM_INVARIANTS) + KEEP_INVARIANTS + SOURCE_INVARIANTS}"
            )
        unknown = sorted(set(options) - set(DEFAULTS))
        if unknown:
            raise TypeError(f"unknown directory options {unknown}")
        self.cfg = dict(DEFAULTS, **options)
        for k, v in self.cfg.items():
            setattr(self, k, v)
        if self.evict_inner not in EVICT_INNER:
            raise ValueError(f"evict_inner {self.evict_inner!r}: one of {EVICT_INNER}")
        if self.gen_writeback not in GEN_WRITEBACKS:
            raise ValueError(f"gen_writeback {self.gen_writeback!r}: one of {GEN_WRITEBACKS}")
        self.pull_task_bytes = min(int(self.pull_task_bytes), 64 << 20)
        if self.pull_source_rule not in ("room", "evict", "never"):
            raise ValueError(f"pull_source_rule {self.pull_source_rule!r}: room, evict or never")
        if self.pull_source_rule == "never" and self.pull_near:
            raise ValueError(
                "pull_source_rule never with pull_near: pull_near puts pulls on their "
                "source machine first"
            )
        if not (
            self.keep_flow_rho > 0
            and self.keep_flow_tau_s > 0
            and self.keep_flow_h_s >= 0
            and 0 <= self.keep_flow_hyst < 1
        ):
            raise ValueError("keep_flow: rho > 0, tau_s > 0, h_s >= 0, 0 <= hyst < 1")
        if int(self.keep_timeout_drop_n) < 1:
            raise ValueError("keep_timeout_drop_n: at least 1")
        if self.keep_budget_formula not in (1, 2):
            raise ValueError(f"keep_budget_formula {self.keep_budget_formula!r}: 1 or 2")
        if not 0 < float(self.keep_budget_k_cap_share) <= 1:
            raise ValueError(
                f"keep_budget_k_cap_share {self.keep_budget_k_cap_share!r}: 0 < share <= 1"
            )
        if not (
            0 <= float(self.keep_low_water_share) < 1 and 0 <= float(self.keep_early_band_share) < 1
        ):
            raise ValueError(
                f"keep_low_water_share {self.keep_low_water_share!r} / keep_early_band_share "
                f"{self.keep_early_band_share!r}: 0 <= low < 1, 0 <= band < 1"
            )
        if not (
            0 <= float(self.lazy_low) < 1 and 0 <= float(self.lazy_band) < 1
        ):  # (low 0: short by a need alone)
            raise ValueError(
                f"lazy_low {self.lazy_low!r} / lazy_band {self.lazy_band!r}: 0 <= low < 1, 0 <= band < 1"
            )
        if self.early_supersede not in (False, True, "handoff"):
            raise ValueError(
                f"early_supersede {self.early_supersede!r}: False, True (readable whole) or 'handoff'"
            )
        if self.keep_policy not in ("budget", "watermark"):
            raise ValueError(f"keep_policy {self.keep_policy!r}: budget or watermark")
        if self.home_last_taker and self.keep_policy != "watermark":
            raise ValueError("home_last_taker needs keep_policy watermark")
        if self.keep_policy == "watermark" and not self.home_last_taker:
            # (in a simulation with prefixes: the watermark alone had 60 % of the admissions wait, p99 42 s
            # -- a short rank's hand-offs must keep their prefix on the host, which home_last_taker's "short" does)
            raise ValueError(
                "keep_policy watermark needs home_last_taker (TRTLLM_KV_POOL_HOME_LAST_TAKER=1)"
            )
        self.victims: Optional[VictimBook] = (
            None  # created below, once the tables exist (victim pages, option victim)
        )
        self.fingerprint = layout_fingerprint
        self.regions: Dict[int, List[str]] = {}
        self.clock = _Clock(clock)
        self.wall = _Clock(wall)  # the ranks' clock (time.time): the quiet schedule's t0 is in it
        # the planner's caches (pull_plan_cache): what each chain may still pull (`_chain_rest`), forgotten when one
        # of its rows or its request changes (`book`), all of it when a peer, a mover or an arena does
        self._rest: Optional[Dict[str, Tuple[int, int]]] = {} if self.pull_plan_cache else None
        self._rest_key = None
        self._line, self._line_t0 = (
            None,
            0.0,
        )  # a stats line on its way (stats_sliced: `stats_begin`, `stats_step`)
        self._frozen: Optional[int] = (
            None  # the last line's count of frozen objects (`_frozen_count`)
        )
        self._landing: Dict[
            int, _Unit
        ] = {}  # every unit with a part still landing (and some that landed since: the
        #                                       room valve's pass drops them -- `_void_for_room`)
        self._pullers_c: Tuple = (None, {})  # (the tables' versions, `_pullers`)
        self._arenas_c: Tuple = (None, {})  # (the arenas' version, machine -> its arenas by key)
        self._inflight_m: Dict[
            str, int
        ] = {}  # machine -> pull bytes in flight into it (pull_plan_cache)
        self._inflight_t: Dict[int, Tuple[str, int]] = {}  # pull task -> (its machine, its bytes)
        self._plan_at = -math.inf  # the last pull plan (pull_plan_gap_s)
        self._tick_plan_at: Optional[float] = (
            None  # pull_plan_on_tick: the last tick's plan (its interval: `ahead`)
        )
        self._pull_ahead = (
            0.0  # ... the plan running now looks this far ahead (0: an event's plan, as before)
        )
        forget = (lambda old: self._rest.pop(old.rid, None)) if self._rest is not None else None
        self.peers: Dict[str, dict] = _Book()
        self.movers: Dict[str, str] = _Book()
        self.exports: Dict[str, dict] = {}
        self.arenas: Dict[Tuple[str, int], GrainArena] = _Book()
        self.ctx_machines: set = set()
        self.gen_machines: set = set()
        self.gen_peers: Dict[Tuple[str, int], str] = {}
        self.segs: Dict[bytes, _Seg] = _Book(forget)
        self.units: Dict[int, _Unit] = {}
        self.by_end: Dict[bytes, _Unit] = {}
        self.reqs: Dict[str, _Req] = _Book(forget)
        self.grants: Dict[int, _Grant] = {}
        self.tasks: Dict[int, _Task] = _Book(self._task_gone if self.pull_plan_cache else None)
        self.retired: Dict[int, _Task] = {}
        self._retired_q: deque = deque()
        self._clean_q: deque = (
            deque()
        )  # (retired at, tid): a clean retired task goes after retired_clean_s
        self._pushed: Optional[set] = (
            None  # `_evict_oldest`: the arenas whose heaps its eviction pushed into
        )
        self._lat: Dict[
            str, list
        ] = {}  # op -> [the last 4096 times in handle (s), the most since the start]
        self._iv: Dict[
            str, list
        ] = {}  # op -> [n, s, the most] since the last stats line (msg_us n / s / max_iv)
        #: queue_us (priority_inputs): a frame's wait from read to handled, by class (urgent, bulk) -> [the last 4096
        #: waits, the most since the start, the interval's n and most] -- waits, not CPU: never in msg_us or cpu_s
        self._queue: Dict[str, list] = {}
        self._conflict: Optional[Tuple[str, int, int]] = (
            None  # `_sigs_in`'s first disagreement: (writer, lo, hi)
        )
        #: the server's recorder (`_Recorder`, its `stats()` on the stats line as `record`; None: not recording)
        self.recorder = None
        #: where the directory says a fault of its own measurement (the server's log; stderr without one)
        self.say: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True)
        self.tombs: Dict[str, Tuple[float, str]] = {}
        self._tomb_q: deque = deque()
        self.quarantine: Dict[str, List[_Host]] = {}
        self._heaps: Dict[
            Tuple[str, int], List[Tuple[float, int, int]]
        ] = {}  # per arena: (last use, seq, unit)
        self._entries, self._entries_cap = 0, 64
        self._v = 0
        self._ids = itertools.count(1)
        self._hseq = itertools.count(1)
        self._out: List[Tuple[str, dict, bytes]] = []
        self._notes: Dict[str, List[list]] = {}
        self.events: List[Tuple[str, dict]] = []
        self._by: Optional[str] = None  # the request whose loss is being processed (events only)
        self.counts: Dict[str, int] = {}
        self.cpu: Dict[str, List[float]] = {}
        self._reports: Dict[
            str, Dict[int, Tuple[float, float, float]]
        ] = {}  # instance -> rank -> (step, tok, t)
        self._quota: Dict[str, List[int]] = {}  # instance -> [quota units, quota epoch]
        self._inst: Dict[
            str, dict
        ] = {}  # generation instance -> its budget, quiet schedule, windows, threshold
        self._gone: "OrderedDict[bytes, Tuple[str, int]]" = (
            OrderedDict()
        )  # a lost row's key -> (miss reason,
        #                                                                     blocks), oldest first (`_remember`)
        self._gone_end: "OrderedDict[bytes, str]" = OrderedDict()  # a lost end's key -> miss reason
        self._early_gone: "OrderedDict[bytes, int]" = (
            OrderedDict()
        )  # an end retired early (early_supersede)'s key ->
        #                                                               its end, oldest first (superseded_early_fork)
        self._by_early = False  # (set while `_succeed` runs for a retire early: `_supersede` remembers what it voids)
        self._evict_ages: deque = deque(
            maxlen=4096
        )  # seconds since the last real use of evicted units
        self._evict_hist = [0] * (
            len(EVICT_AGE_EDGES) + 1
        )  # ... every one since the start, by EVICT_AGE_EDGES
        self._inner_ref: Dict[
            Tuple[str, int], Tuple[float, float, float]
        ] = {}  # evict_inner value: arena -> (t, A,
        self._leaf_density: Dict[
            Tuple[str, int], deque
        ] = {}  # d_ref); arena -> evicted leaves' d (the last 1024)
        self._evict_age_by: Dict[
            Tuple[str, int], deque
        ] = {}  # arena -> the same, of the units evicted for room there
        self._evict_end_by: Dict[
            Tuple[str, int], deque
        ] = {}  # ... their ages by the client's clock (`_touch` client)
        self._inflow: Dict[
            Tuple[str, int], int
        ] = {}  # arena -> bytes allocated there so far (every object)
        self._pull_in: Dict[str, int] = {}  # machine -> pull bytes ordered into it so far
        self._inflow_at: Tuple[float, Dict, Dict] = (
            self.clock(),
            {},
            {},
        )  # the stats line's last (t, inflow, pull)
        self._read_bytes: Dict[
            str, int
        ] = {}  # "machine" / "machine/card" -> bytes granted to readers so far
        self.egress = GenEgress(
            self.gen_egress_bps, self.gen_egress_burst, self.clock
        )  # per gen GPU, all readers
        self._pull_queue: Dict[
            str, deque
        ] = {}  # gen "instance/rank" -> its segments waiting for a pull (M1b)
        #: pull_urgent_first: the urgent ones' queues (the chains in `_urgent_rids`: taken under a low water)
        self._pull_urgent: Dict[str, deque] = {}
        self._urgent_rids: Set[str] = set()
        self._pull_reads: Dict[int, List[_GenCopy]] = {}  # a pull task -> the gen copies it reads
        self._resv: Dict[
            str, _Host
        ] = {}  # rid -> the room reserved for the rest of its chain's pulls (I31)
        self._resv_grow_q: set = (
            set()
        )  # rids whose chain's rest grew past its reservation (`_resv_grow`)
        self._held: Dict[
            Tuple[str, int], int
        ] = {}  # gen (instance, rank) -> pages held: ended decodes, not landed
        self._over: set = (
            set()
        )  # ... the ranks holding past their budget (the hold valve; kept on every change)
        self._valve_bind: Dict[
            str, float
        ] = {}  # hold_bind_per_rank: rid -> its bind, made inclusive by the valve
        self._valve_tasks: Dict[
            int, Tuple[float, int]
        ] = {}  # ... its context rank's FA writes: tid -> (made, pages)
        self._valve_write_s: deque = deque(
            maxlen=4096
        )  # ... their issue -> landed (the context rank's host write)
        self._landing_g: Dict[
            int, int
        ] = {}  # task -> the host grains its parts were allocated (landing_cap_share)
        self._landing_grains = (
            0  # ... their sum: what tasks hold in the host arenas before they land
        )
        self._src_q: Dict[
            Tuple[str, str], dict
        ] = {}  # (kind, source) -> its quarantine (`_source_unreadable`)
        self._held_total = 0  # ... all of them together (a bind's valve: it does not know its rank)
        self._hold_budget_total = 0.0  # ... against the sum of their budgets (`_hold_budget_sum`)
        self._backlog_pages = (
            0  # every gen rank's pages not landed (held or still decoding): `hold_committed`
        )
        self._bound_private = (
            0  # ... and the predicted private bytes of candidates bound, not handed off
        )
        self._hold_budget_key = None  # ... computed for these ranks and Ps
        self._gen_v = 0  # the generation ranks' hellos and departures so far
        self._held_total_series: deque = deque(maxlen=600)  # ... sampled with theirs (bytes)
        self._held_series: Dict[
            Tuple[str, int], deque
        ] = {}  # ... sampled every hold_sample_s (bytes)
        self._held_at = 0.0
        self._pull_wait_t0: Dict[
            str, float
        ] = {}  # rid -> when its chain's first segment was queued for a pull
        self._pull_waits: deque = deque(maxlen=4096)  # seconds from that to its first pull task
        self._resv_wait_t0: Dict[
            str, float
        ] = {}  # rid -> when its chain first found no room for all of it (I31)
        self._resv_waits: deque = deque(
            maxlen=4096
        )  # seconds from that to its first pull's placement
        self._sig_q: deque = (
            deque()
        )  # pull: (decode end, rid) -- its rank's blocks still unsigned by then + sig_wait_s
        self._gen_move_t0: Dict[
            str, float
        ] = {}  # gen_move: rid -> when its bind first took gen-held blocks along
        self._move_release: deque = deque(
            maxlen=4096
        )  # ... seconds from that to the old rank's release note
        #                               are given up (`_sig_timeouts`): no gen-side write would check them
        self.domains: Dict[
            str, Optional[str]
        ] = {}  # machine -> its NVLink domain "<cluster>/<clique>" (None: two
        #                                              of its ranks named different ones); absent: unknown
        self._by_segment: set = (
            set()
        )  # rids whose chain is larger than every destination arena: segment by segment
        self._revoking: Dict[Tuple[str, int], str] = {}  # device arenas given back -> their owner
        self._pull_landed_by: Dict[
            str, List[int]
        ] = {}  # destination machine -> [verified pull landings, bytes]
        #: measurement (the stats line's pull_cap, pull_by_gen; each line an interval): destination machine ->
        #: [planning passes that left it out at its in-flight cap, the most in flight then, the sum then]; gen rank ->
        #: [pull bytes issued, passes it had pulls queued, passes they waited at the end]; the interval's start
        self._cap_iv: Dict[str, List[int]] = {}
        self._gen_iv: Dict[str, List[int]] = {}
        self._pull_iv_at: Optional[float] = None
        #: pull mismatches: the last few failed reads' evidence (`pull_bad` on the stats line), when each segment last
        #: moved off its rank (a gen move or a load-is-move), by key, the last PULL_BAD_MOVES of them, and when a
        #: segment last moved off each generation rank, by (instance, rank)
        self._pull_bad: Deque[dict] = deque(maxlen=PULL_BAD_KEEP)
        self._moved_at: "OrderedDict[tuple, Tuple[float, str]]" = OrderedDict()  # (`_remember`)
        self._rank_moved_at: Dict[Tuple[str, int], Tuple[float, str]] = {}
        #: hand-offs without a new end: [hand-offs, blocks] by reason (and total, repeat), and the ends of the last
        #: NO_END_KEEP of them -> their reason (a later turn through one of them is a repeat)
        self._no_end_by: Dict[str, List[int]] = {}
        self._no_end_keys: "OrderedDict[bytes, str]" = OrderedDict()
        self._pull_loop: Dict[
            str, int
        ] = {}  # destination machine -> pull bytes ordered from its own gen ranks
        self._pull_rr = 0
        self._pull_b: Dict[
            str, List[float]
        ] = {}  # gen "instance/rank" -> [tokens, at]: its pulls at the budget P
        self._room: Dict[str, dict] = {}  # pull_lazy: gen "instance/rank" -> its last `room`
        #: keep_superseded: per arena, the superseded ends kept with grains there, oldest kept first -- the first an
        #: allocation there evicts (`_superseded_top`); their grains there (free room to every decision,
        #: `_free_room`); per kept end, its grains per arena as it was kept (what its going takes off `_sup_room`)
        self._sup: Dict[Tuple[str, int], "OrderedDict[int, _Unit]"] = {}
        self._sup_room: Dict[Tuple[str, int], int] = {}
        self._sup_of: Dict[int, Dict[Tuple[str, int], int]] = {}
        #: dup_gen_held: the new ends of requests that decoded to their end and whose ranks still hold their chains
        #: for the pool -> [their rank, the blocks of their path the pool owns too]; and per rank, the sum
        self._dup_held: Dict[int, list] = {}
        self._dup_held_rank: Dict[Tuple[str, int], int] = {}
        #: the tick's deadlines judged as of this (monotonic, the clock's base), not now: when the oldest frame still
        #: queued in the server was read (`DirectoryServer._run_tick`, recorded as the tick's j); None: now
        self._judge_at: Optional[float] = None
        #: `_host_tail` found once a tick: (the tail, ) while the tick runs (`_in_tick`), else None
        self._tail_memo: Optional[Tuple[Optional[float]]] = None
        self._in_tick = False
        #: move bridges: a segment's key -> (since, its old rank "instance/rank", its taker's bind time or None): the
        #: old rank's copy of a segment a load took along, readable until the new owner's copy is (`_bridge`)
        self._bridges: Dict[bytes, Tuple[float, str, Optional[float]]] = {}
        self._bridge_s = 0.0  # the ended bridges' seconds (dup_move_bridge.seconds)
        self._lazy_held: Dict[
            str, Dict[str, float]
        ] = {}  # gen -> rid -> gen_end time: its held finished chains
        self._lazy_sel: Dict[
            str, Dict[str, float]
        ] = {}  # gen -> selected rid -> when the shortness taking it began
        self._lazy_short: Dict[str, float] = {}  # gen -> when its current shortness began
        self._lazy_freed: Dict[
            str, Dict[str, float]
        ] = {}  # gen -> rid -> when its held chain left (landed, lost)
        self._keep_band_at: Dict[
            str, float
        ] = {}  # keep_on_gen: gen -> when its band (or low water) last took a chain
        self._keep_ep: Dict[
            str, bool
        ] = {}  # keep_on_gen: gen -> its shortness episode met a refused admission
        self._keep_at: Dict[
            str, float
        ] = {}  # keep_on_gen: a demoted chain -> when it was (last) decided
        self._keep_left: Dict[
            str, Dict[str, float]
        ] = {}  # keep_on_gen: gen -> a dropped chain whose segments a
        #                                                    younger end uses stay on it -> since when (no host tail)
        self._flow: Dict[
            str, dict
        ] = {}  # keep_flow: gen -> its D, E, measured egress and pause (`_keep_flow`)
        self._flow_end: Dict[
            str, set
        ] = {}  # keep_flow: gen -> the chains a paused keep pulls from their decode end
        self._pause_bind: Dict[
            str, float
        ] = {}  # keep_flow: rid -> its bind, predicted inclusive by the pause valve
        self._pause_pred: Dict[
            str, float
        ] = {}  # keep_flow: ... its context rank's writes made, no hand-off yet
        self._pause_ctx: Dict[
            str, int
        ] = {}  # keep_flow: context rank (its hello's name) -> FA bytes it wrote for it
        self._keep_age_q: Dict[
            str, list
        ] = {}  # keep_max_age_s: gen -> heap of (decode end, rid) of its held chains
        self._bridge_freed: Dict[
            str, List[float]
        ] = {}  # gen -> [bridge pages released, when]: not in a room yet
        self._keep_timeouts: Dict[
            str, int
        ] = {}  # keep_timeout_drop: a selected chain -> its pulls' timeouts in a row
        self._keep_timeout_dead: set = (
            set()
        )  # ... a chain dropped so: its pulls in flight end in a loss, no retry
        self._kb: Dict[
            Tuple[str, int], _Budget
        ] = {}  # keep_budget: gen (instance, rank) -> its book
        #: ... context rank (its hello's name) -> [dirty, clean] bytes of its requests bound and not handed off: their
        #: new blocks (only in its HBM) and the prefix it loaded (the host keeps it till the hand-off decides)
        self._kb_ctx: Dict[str, List[int]] = {}
        self._lazy_lat: deque = deque(
            maxlen=4096
        )  # shortness began -> its selected chain's last block landed, s
        self._lazy_series: deque = deque(
            maxlen=60
        )  # (wall time, held bytes): lazy_held_bytes over time
        self._lazy_series_at = -math.inf
        self._move_bytes = (
            0  # load-is-move: host bytes released for segments their context request owns now
        )
        self._move_peak = 0
        self._rates_at: Tuple[float, Dict[str, int]] = (self.clock(), {})
        self.fa_page_bytes = self.fa_grains * GRAIN_BYTES
        self._handlers = {
            op: getattr(self, f"_on_{op}") for op in MESSAGES if hasattr(self, f"_on_{op}")
        }
        if self.victim:
            self.victims = VictimBook(self)
        self._last_stats = clock()
        self._stats_n = 0  # stats lines so far (the audit's period: stats_audit_every)
        self._pass = None  # the stats line's table walks under way (`_stats_step`)
        self._slice_rows, self._slice_reqs = (
            2048,
            64,
        )  # ... a slice: this many rows / requests (each walks its chain)
        self._sliced: Optional[dict] = None  # ... their last whole pass
        self._audit: Tuple[Optional[float], dict] = (
            None,
            {},
        )  # (when, its fields): the last full-table audit
        for machine, doc in (arenas or {}).items():
            self._add_arena(str(machine), doc)

    # ---- plumbing ----

    def _count(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n

    def _event(self, kind: str, **info) -> None:
        if self.record_events:
            info["t"] = self.clock()
            self.events.append((kind, info))

    def _send(self, dest: Optional[str], msg: dict, payload: bytes = b"") -> None:
        if dest is None:
            self._count("undeliverable")
            return
        self._out.append((dest, msg, payload))

    def _reply(self, msg: dict, status: str, payload: bytes = b"", **fields) -> None:
        if "seq" in msg:
            self._send(
                msg.get("peer"),
                {"op": msg["op"], "re": msg["seq"], "status": status, **fields},
                payload,
            )

    def _bump(self, obj) -> None:
        self._v += 1
        obj.version = self._v

    def _hold_clock(self, at: Optional[Sequence[float]]) -> bool:
        """clock_per_input: the clocks read once (or `at`: the server's reading, the one its recording carries) and
        held until the input's end; False if they were held already, or are not `_Clock`s (a test's own)."""
        c, w = self.clock, self.wall
        if not self.clock_per_input or type(c) is not _Clock or c.at is not None:
            return False
        c.at = c.real() if at is None else float(at[0])
        if type(w) is _Clock:
            w.at = w.real() if at is None or len(at) < 2 or at[1] is None else float(at[1])
        return True

    def _let_go_clock(self) -> None:
        self.clock.at = None
        if type(self.wall) is _Clock:
            self.wall.at = None

    def handle(
        self, msg: dict, payload: bytes = b"", at: Optional[Sequence[float]] = None
    ) -> List[Tuple[str, dict, bytes]]:
        """One message in, the messages it causes out: [(destination peer, msg, payload)]. `at`: (monotonic, wall)
        when it came (the server's, recorded with it), else read here."""
        held = self._hold_clock(at)
        try:
            return self._handle(msg, payload)
        finally:
            if held:
                self._let_go_clock()

    def _handle(self, msg: dict, payload: bytes) -> List[Tuple[str, dict, bytes]]:
        op = msg.get("op")
        t0 = time.perf_counter()
        fn = self._handlers.get(op)
        if fn is None:
            self._count("bad_op")
            self._reply(msg, REFUSED, error=f"unknown op {op!r}")
        else:
            self._count(f"in_{op}")
            try:
                fn(msg, bytes(payload))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                if self.debug:
                    raise
                self._count(
                    "bad_message"
                )  # a malformed message is refused; the tables are left as they were
                self._reply(msg, REFUSED, error=f"{type(exc).__name__}: {exc}")
        self._revoke_done()
        self._flush_notes()
        if self.debug:
            self.check_invariants()
        self._took(str(op), time.perf_counter() - t0)
        out, self._out = self._out, []
        return out

    def _took(self, key: str, dt: float) -> None:
        """A message of type `key` (or a tick) took `dt` s: us_per_msg's totals (`cpu`, the process's own count and
        seconds), msg_us's p99 / max, and the interval's n / s / max_iv (`_iv`, handed to the next stats line)."""
        c = self.cpu.setdefault(key, [0, 0.0])
        c[0] += 1
        c[1] += dt
        iv = self._iv.get(key)
        if iv is None:
            iv = self._iv[key] = [0, 0.0, 0.0]
        iv[0] += 1
        iv[1] += dt
        if dt > iv[2]:
            iv[2] = dt
        lat = self._lat.get(key)
        if lat is None:
            lat = self._lat[key] = [deque(maxlen=4096), 0.0]
        lat[0].append(dt)
        if dt > lat[1]:
            lat[1] = dt

    def _pull_iv_stats(self, line: bool) -> dict:
        """Measurement for E's readout -- cap-bound or demand-bound pulls: pull_cap {destination: passes that left it
        out at its in-flight cap (pull_inflight_bytes), the most and the mean in flight then}, pull_by_gen {gen rank:
        bps (pull bytes issued per second of the interval), p_bps (its instance's P), passes with its pulls queued,
        waiting (passes they still waited at the end)} since the last stats line (`line`: a new interval starts)."""
        now = self.clock()
        at = self._pull_iv_at if self._pull_iv_at is not None else now
        dt = max(now - at, 1e-9)
        cap = {
            m: {"passes": c[0], "inflight_max": c[1], "inflight_mean": int(c[2] / max(1, c[0]))}
            for m, c in sorted(self._cap_iv.items())
        }
        gens = {}
        for key, (b, passes, waiting) in sorted(self._gen_iv.items()):
            gens[key] = {
                "bps": round(b / dt) if self._pull_iv_at is not None else None,
                "p_bps": round(self._state(key.rsplit("/", 1)[0])["B"]),
                "passes": passes,
                "waiting": waiting,
            }
        if line:
            self._cap_iv, self._gen_iv, self._pull_iv_at = {}, {}, now
        return {"pull_cap": cap, "pull_by_gen": gens}

    def _waited(self, key: str, dt: float) -> None:
        """A frame of class `key` waited `dt` s in the server's queue before it was handled (queue_us)."""
        q = self._queue.get(key)
        if q is None:
            q = self._queue[key] = [deque(maxlen=4096), 0.0, 0, 0.0]
        q[0].append(dt)
        q[1] = max(q[1], dt)
        q[2] += 1
        q[3] = max(q[3], dt)

    def queue_stats(self, line: bool = False) -> dict:
        """queue_us: per class the p99 (last 4096) and max (since the start) of the frames' waits, us, and the
        interval's n and max_iv (`line`: a stats line -- a new interval starts)."""
        out = {}
        for key, q in sorted(self._queue.items()):
            v = q[0]
            k = len(v) - int(0.99 * (len(v) - 1))
            out[key] = {
                "p99": round(heapq.nlargest(k, v)[-1] * 1e6, 1) if v else None,
                "max": round(q[1] * 1e6, 1),
                "max_iv": round(q[3] * 1e6, 1),
                "n": q[2],
            }
            if line:
                q[2], q[3] = 0, 0.0
        return out

    def _flush_notes(self) -> None:
        """`landed` notices to generation ranks, one message per request per call."""
        if not self._notes:
            return
        notes, self._notes = self._notes, {}
        for (dest, rid), rows in notes.items():
            self._send(dest, {"op": "landed", "rid": rid, "tasks": rows})

    def _gen_dest(self, rid: str) -> Optional[str]:
        req = self.reqs.get(rid)
        if req is None:
            return None
        if req.gen_peer is None and req.gen is not None:
            req.gen_peer = self.gen_peers.get((str(req.gen[0]), int(req.gen[1])))
        return req.gen_peer

    def _note(
        self,
        rid: str,
        tid: int,
        first: int,
        count: int,
        ok: bool,
        retry: bool,
        dest: Optional[str] = "",
        cause: Optional[str] = None,
    ) -> None:
        """Addressed now (or to `dest`, resolved earlier): the request may be tombstoned before the call ends, its rank
        must still hear it. A rank retires a task on the first row about it that is not ok, or on its own when the
        task failed there, and ignores every row naming a task it does not have: a block released after the first
        such row goes in a task-0 row (given up: the row a rank honours whatever its tasks), and a give-up naming a
        task is followed by a task-0 row for the same blocks (the rank may have dropped the task meanwhile)."""
        dest = self._gen_dest(rid) if dest == "" else dest
        if dest is None:
            self._count("note_without_rank")
            return
        rows = self._notes.setdefault((dest, rid), [])
        t = self.tasks.get(tid) or self.retired.get(tid) if tid else None
        if t is not None:
            if t.named and not retry:
                tid, ok = 0, False
            elif not ok:
                t.named = True
        rows.append(
            [tid, first, count, bool(ok), bool(retry)] + ([cause] if cause and not tid else [])
        )
        if tid and not ok and not retry:
            rows.append([0, first, count, False, False] + ([cause] if cause else []))

    def _release(
        self, s: _Seg, tid: int, ok: bool, cause: Optional[str] = None, t0: Optional[float] = None
    ) -> None:
        """The generation rank may release `s`'s pages (`ok`: they landed; else the pool gave them up). Its gen copy
        is readable no more; while gen_reads still hold the copy, the note waits for the last load_done (I16). A
        task-0 row names its `cause` (pull: a pull of it landed; moved: a next turn's load took it along; lost: given
        up); `t0` (a move's): when its taker's bind was, for gen_move_release_s."""
        cp, s.gencopy = s.gencopy, None
        if cp is not None:
            cp.live = False
            if cp.readers and "I16" not in self.ablate:
                cp.pending = (self._gen_dest(s.rid), tid, ok, cause, t0)
                self._count("release_held")
                return
        if t0 is not None:
            self._move_release.append(self.clock() - t0)
        self._note(s.rid, tid, s.start, s.n, ok, False, cause=cause)

    def _bridge(self, s: _Seg, t0: Optional[float] = None) -> None:
        """A load takes gen-held `s` along: its old rank's copy stays readable -- the move bridge -- until the new
        owner's copy is (its gen_end attaches it, or `s` lands: `_end_bridge` "replaced"), the old rank needs the
        room ("pressure", `_release_bridges`), or `s` or the old request goes ("lost"); then that rank releases it
        (I16), as a move's release always did. A duplicate meanwhile, counted dup_move_bridge (`bridge_stats`).
        Without it a readable row a load took was unreadable for that request's whole decode -- the
        conversation's other lanes waited on landing_gen, timed out and recomputed. `t0`: the taker's bind time."""
        cp, s.gencopy = s.gencopy, None
        if cp is None or not cp.live:  # (no readable copy to keep: released now, as before)
            s.gencopy = cp
            self._release(s, 0, False, "moved", t0)
            return
        if (
            s.bridge is not None
        ):  # (moved again before the first move's copy was readable: the older bridge goes)
            self._end_bridge(s, "replaced")
        s.bridge, cp.bridge = cp, s.key
        self._bridges[s.key] = (self.clock(), "/".join(map(str, cp.gen)), t0)
        self._count("dup_move_bridges")
        self._count("dup_move_bridge_bytes_total", s.n * self.fa_page_bytes)

    def _end_bridge(self, s: _Seg, why: str, done: bool = True) -> None:
        """`s`'s move bridge ends (`why`: replaced, pressure, lost): its old rank releases those pages (a task-0 row,
        cause moved, or lost with the segment) once their gen reads are done (I16); its request may be done now
        (`done`; not while it is being killed)."""
        cp, s.bridge = s.bridge, None
        since, _, t0 = self._bridges.pop(s.key, (self.clock(), "", None))
        self._bridge_s += max(0.0, self.clock() - since)
        self._count(f"dup_move_bridge_released_{why}")
        if cp is None:
            return
        cp.live, cp.bridge = False, None
        dest, cause = self._gen_dest(cp.rid), "lost" if why == "lost" else "moved"
        if cp.readers and "I16" not in self.ablate:
            cp.pending = (dest, 0, False, cause, t0)
            self._count("release_held")
            return
        if t0 is not None:
            self._move_release.append(self.clock() - t0)
        self._note(cp.rid, 0, cp.first, len(cp.pages), False, False, dest, cause=cause)
        src = self.reqs.get(cp.rid)
        if src is not None and done:
            src.gencopies = [x for x in src.gencopies if x.live or x.readers or x.pending]
            self._maybe_done(src)

    def bridge_pages(self, key: str) -> int:
        """The FA pages of rank "instance/rank" that are move bridges now (duplicates its keep holds: dup_move_bridge;
        the keep's stats line shows them)."""
        return sum(
            self.segs[k].n for k, (_, r, _) in self._bridges.items() if r == key and k in self.segs
        )

    def _release_bridges(self, key: str, pages: int) -> int:
        """Rank "instance/rank" needs room (the keep's hooks: its FA low water, an admission's pad): its move bridges
        go first, oldest first, until `pages` FA pages are given up (or none is left); the FA pages given up. A
        reader that would have read one waits for the new owner's copy instead -- never the rank's admission held for
        a duplicate."""
        freed = 0
        for k, (_, r, _) in sorted(self._bridges.items(), key=lambda kv: kv[1][0]):
            if freed >= pages:
                break
            seg = self.segs.get(k)
            if r != key or seg is None or seg.bridge is None:
                continue
            freed += seg.n
            self._end_bridge(seg, "pressure")
        if freed:
            self._count("dup_move_bridge_pressure_pages", freed)
        return freed

    def bridge_stats(self) -> dict:
        """dup_move_bridge: the bridges now (segments, bytes), their seconds so far (ended and live), the reads they
        served, and why the ended ones ended."""
        now, c = self.clock(), self.counts
        live = [
            (self.segs[k].n, since) for k, (since, _, _) in self._bridges.items() if k in self.segs
        ]
        return {
            "segments": len(live),
            "bytes": sum(n for n, _ in live) * self.fa_page_bytes,
            "seconds": round(self._bridge_s + sum(now - t for _, t in live), 3),
            "made": c.get("dup_move_bridges", 0),
            "reads": c.get("dup_move_bridge_reads", 0),
            "released": {
                w: c.get(f"dup_move_bridge_released_{w}", 0)
                for w in ("replaced", "pressure", "lost")
            },
        }

    def _refund(self, g: _Grant) -> None:
        """Grant `g`'s gen-read bookings back to their ranks' egress buckets (never read: returned, or its reader
        gone), counted gen_egress_refunded_bytes."""
        now = self.clock()
        for key, nbytes in g.egress:
            self.egress.refund(key, nbytes, now)
            self._count("gen_egress_refunded_bytes", nbytes)
        g.egress = []

    def _gen_unread(self, cp: _GenCopy) -> None:
        """A gen read of `cp` ended (load_done, or its reader's link closed): the last one lets a held release go."""
        cp.readers -= 1
        if cp.readers > 0 or cp.pending is None:
            return
        dest, tid, ok, cause, t0 = cp.pending
        cp.pending = None
        if t0 is not None:
            self._move_release.append(self.clock() - t0)
        self._note(cp.rid, tid, cp.first, len(cp.pages), ok, False, dest, cause=cause)
        src = self.reqs.get(cp.rid)
        if src is not None:
            src.gencopies = [x for x in src.gencopies if x.live or x.readers or x.pending]
            self._maybe_done(src)

    # ---- hosts ----

    def _new_host(self, arena: GrainArena, runs, pages: int, gpp: int, writer: str) -> _Host:
        h = _Host(arena, runs, pages, gpp, G_WRITING, writer)
        h.inflight = 1
        arena.set_state(runs, CODE[G_WRITING])
        return h

    def _code(self, h: _Host) -> None:
        if h.state == G_OWNED:
            h.arena.set_state(h.runs, CODE[G_READ] if h.readers else CODE[G_OWNED])
        elif h.state in CODE:
            h.arena.set_state(h.runs, CODE[h.state])

    def _read(self, h: _Host) -> None:
        h.readers += 1
        if h.readers == 1:
            self._code(h)

    def _unread(self, h: _Host) -> None:
        if h.state == G_FREE:
            return  # freed under its readers (I3 ablated)
        h.readers -= 1
        if h.readers == 0:
            if h.state == G_RELEASED and h.inflight == 0:
                self._free(h)
            else:
                self._code(h)

    def _landed_io(self, h: _Host) -> None:
        """The copy or check in flight on `h` ended."""
        if h.state == G_FREE:
            return
        h.inflight = max(0, h.inflight - 1)
        if h.state == G_RELEASED and h.inflight == 0 and h.readers == 0:
            self._free(h)

    def _free(self, h: _Host) -> None:
        if h.state != G_FREE:
            h.arena.release(h.runs)
            h.state = G_FREE
            h.obj = None

    def _let_go(self, h: Optional[_Host]) -> None:
        """`h` no longer holds its object: back to the free list once nobody reads it and no copy is in flight (I3)."""
        if h is None or h.state in (G_FREE, G_QUARANTINED):
            return
        h.obj = None
        if (h.readers == 0 and h.inflight == 0) or "I3" in self.ablate:
            self._free(h)
        else:
            h.state = G_RELEASED
            self._code(h)

    def _quarantine(
        self, h: _Host, to: str, rid: str = "", check: bool = False, why: str = "other"
    ) -> None:
        """A failed or timed-out transfer's grains: a late write may still land (I11) -- until `to` drains that task,
        or the request `rid` (its `lost` says drained), or its link closes. `check`: quarantined for a check still
        running (to its checker): no drain of `to` frees them -- a check's checker may be its writer (a device arena:
        the writer's own read-back) -- only the check's answer (`landed`) or `to`'s link. `why`: its cause
        (quarantined_grains_<why>: since the start, like quarantined_grains; the stats line's quarantined_now: held
        now)."""
        if h.state == G_FREE:
            return
        h.obj = None
        h.qcheck = check
        h.qrid = rid
        h.qwhy = why
        if "I11" in self.ablate:
            self._free(h)
            return
        h.state = G_QUARANTINED
        h.inflight = 0
        self._code(h)
        self.quarantine.setdefault(to or "", []).append(h)
        grains = sum(n for _, _, n in h.runs)
        self._count("quarantined_grains", grains)
        self._count(f"quarantined_grains_{why}", grains)

    def _quarantined_now(self) -> dict:
        """The grains quarantined now -- neither KV nor free -- and by cause (`_quarantine`'s `why`). The counter
        quarantined_grains is since the start: what was ever quarantined, most of it given back since."""
        by: Dict[str, int] = {}
        for hosts in self.quarantine.values():
            for h in hosts:
                by[h.qwhy] = by.get(h.qwhy, 0) + sum(n for _, _, n in h.runs)
        grains = sum(by.values())
        return {
            "grains": grains,
            "bytes": grains * GRAIN_BYTES,
            "by_cause": dict(sorted(by.items())),
        }

    def _unquarantine(
        self, to: str, hosts: Optional[Iterable[_Host]] = None, check: bool = False
    ) -> None:
        """`to`'s quarantined grains (all of them: its link closed; else `hosts` of them) go back. Grains held for a
        check still running stay, unless `check` (that check's answer) or all go (I54 ablated: a drain frees them)."""
        held = self.quarantine.get(to, [])
        drop = held if hosts is None else [h for h in hosts if h in held]
        if hosts is not None and not check and "I54" not in self.ablate:
            kept = [h for h in drop if h.qcheck]
            if kept:
                self._count("unquarantine_kept_for_check", len(kept))
                drop = [h for h in drop if not h.qcheck]
        for h in list(drop):
            held.remove(h)
            if h.state == G_QUARANTINED:
                h.state = G_RELEASED
                if h.readers == 0:
                    self._free(h)
        if not held:
            self.quarantine.pop(to, None)

    # ---- arenas and placement ----

    def _add_arena(self, machine: str, doc: dict) -> None:
        seg_bytes = int(doc.get("segment_bytes", 16 << 30))
        grain = int(doc.get("grain_bytes", GRAIN_BYTES))
        if grain != GRAIN_BYTES or seg_bytes % grain:
            raise ValueError(f"{machine}: grains of {grain} B in segments of {seg_bytes} B")
        if "numa" in doc:
            shape = {int(n): len(rows) for n, rows in doc["numa"].items()}
        else:
            shape = {int(n): int(c) for n, c in doc.get("segments", {}).items()}
        reserved: Dict[int, List[Sequence[int]]] = {}
        for numa, seg, off, count in doc.get("reserved", ()):
            reserved.setdefault(int(numa), []).append((seg, off, count))
        forward = {
            int(n): [int(r.get("forward", -1)) if isinstance(r, dict) else -1 for r in rows]
            for n, rows in doc.get("numa", {}).items()
        }
        forward.update(
            {int(n): [int(x) for x in row] for n, row in (doc.get("forward") or {}).items()}
        )
        for numa, segments in shape.items():
            if (machine, numa) not in self.arenas and segments > 0:
                a = self.arenas[(machine, numa)] = GrainArena(
                    machine, numa, segments, seg_bytes // grain, reserved.get(numa, ())
                )
                a.extents_first = bool(self.alloc_extents)
                a.forward = (forward.get(numa, []) + [-1] * segments)[:segments]
                if (
                    self.arena_cap_gib > 0
                ):  # memory pressure tests: what is past the cap is never handed out
                    capped = a.cap(int(self.arena_cap_gib * (1 << 30)) // grain)
                    if capped:
                        self._count("arena_capped_grains", capped)

    def _arenas_of(self, machine: str) -> Sequence[GrainArena]:
        """`machine`'s arenas by key (pull_plan_cache: kept until the arenas change)."""
        if not self.pull_plan_cache:
            return [a for (m, _), a in sorted(self.arenas.items()) if m == machine]
        v, by = self._arenas_c
        if v != self.arenas.v:
            by = {}
            for (m, _), a in sorted(self.arenas.items()):
                by.setdefault(m, []).append(a)
            by = {m: tuple(v) for m, v in by.items()}
            self._arenas_c = (self.arenas.v, by)
        return by.get(machine, ())

    def _task_gone(self, t: "_Task") -> None:
        """A task left the tables (pull_plan_cache): a pull's bytes are no longer in flight into its machine."""
        m = self._inflight_t.pop(t.tid, None)
        if m is not None:
            self._inflight_m[m[0]] -= m[1]

    def _alloc(
        self,
        cands: Sequence[Tuple[GrainArena, float]],
        pages: int,
        gpp: int,
        valve: Optional[str] = None,
        last: Sequence[Tuple[GrainArena, float]] = (),
        kind: str = "write",
        keep: bytes = b"",
    ):
        """(arena, runs) for an object of `pages` pages. `cands`: (arena, weight) -- the writer's own arenas (I15), or
        a pull's destinations; `last`: a pull's source machine -- pull_source_rule room: taken when none of `cands`
        has free room, before any eviction, which is the pool's one LRU over both; evict: only when none of `cands`
        can, even by evicting. Each tier by `_alloc_once` (room, else the pool's oldest first). With `valve` (a
        pre-copy, a pull or a context rank's write of that request), when nothing is evictable either, the oldest
        unit still landing in a candidate is given up for room (counted; `keep`: a chain none of whose ends is given
        up -- the writer's own). None: no room."""
        got = self._alloc_tiers(cands, last, pages, gpp, kind)
        while (
            got is None
            and valve is not None
            and self._void_for_room(valve, [a for a, _ in [*cands, *last]], keep)
        ):
            if kind.startswith("ctx_"):
                self._count("ctx_write_room_voids")
                self._count(f"ctx_write_room_voids_{kind[4:]}")
            got = self._alloc_tiers(cands, last, pages, gpp, kind)
        if got is None:
            self._count("alloc_no_room")
        return got

    def _alloc_tiers(self, cands, last, pages: int, gpp: int, kind: str):
        if last and kind == "pull" and self.pull_source_rule == "room":
            # free room first -- the other machines', then the source's --, then the pool's one LRU over all of them
            need = pages * gpp
            a = self._fit(cands, need) if cands else None
            a = a if a is not None else self._fit(last, need)
            if a is not None:
                self._inflow[a.key] = self._inflow.get(a.key, 0) + need * GRAIN_BYTES
                return a, a.alloc(pages, gpp)
            return self._alloc_once([*cands, *last], pages, gpp, kind)
        got = self._alloc_once(cands, pages, gpp, kind) if cands else None
        if got is None and last:
            got = self._alloc_once(last, pages, gpp, kind)
        return got

    def _void_for_room(
        self, rid: str, arenas: Sequence[GrainArena] = (), keep: bytes = b""
    ) -> bool:
        """Every grain is held by units that are still landing, so nothing is evictable and their last parts cannot
        land: give up the oldest such leaf unit nobody reads (another request's first) that has grains in `arenas`
        and is no end of the chain `keep` (a context rank's write: the ends its request resumes and registers on).
        Its landed parts go back to the free list, its generation rank is told to release the rest."""
        best = None
        self._count("void_room_scans")
        if self.void_index:
            pool = []
            for uid, u in list(self._landing.items()):
                if self.units.get(uid) is not u or not u.live or not u.pending:
                    del self._landing[
                        uid
                    ]  # landed, or gone: a unit's next landing part puts it back
                else:
                    pool.append(u)
        else:
            pool = self.units.values()
        for u in pool:
            if (
                not u.live
                or u.kids
                or not u.pending
                or (u.win.host is not None and u.win.host.readers)
            ):
                continue
            if keep and u.end * HB <= len(keep) and keep[(u.end - 1) * HB : u.end * HB] == u.key:
                continue  # an end of the writer's own chain: its rows are the prefix its new end needs
            own = self._own(u)
            if any(x.move_by is not None or (x.host is not None and x.host.readers) for x in own):
                continue
            if self.gen_writeback == "pull_lazy" and any(
                x.owner == GEN and self._pull_only(x, held=True, unsigned=True) for x in own
            ):
                continue  # held on its rank (or to be), the one copy: never given up for room (pulls wait for room)
            if not any(x.host is not None for x in own) and u.win.host is None:
                continue  # nothing of it in the host: giving it up frees nothing
            if arenas and not any(self._touches(u, a) for a in arenas):
                continue
            if keep and not any(
                h is not None and h.inflight == 0 and (not arenas or h.arena in arenas)
                for h in [u.win.host] + [x.host for x in own]
            ):
                continue  # (a context rank's write: only a unit with landed grains there frees room for it now)
            key = (u.rid == rid, u.order, u.uid)
            if best is None or key < best[0]:
                best = (key, u)
        if best is None:
            return False
        self._void(best[1], "room")
        return True

    def _alloc_once(
        self, cands: Sequence[Tuple[GrainArena, float]], pages: int, gpp: int, kind: str = "write"
    ):
        """(arena, runs) among `cands`, or None: the candidate with the most weighted free grains that has room; else
        the pool's oldest first (I40) -- the oldest evictable unit at the top of any candidate's age heap goes, one
        unit at a time, until a candidate has room. Ties by weight, then key; a pull with `pull_near` lets its tier
        decide among the tops within `lru_near_s` of the oldest. I40 ablated (and I7, whose eviction is per object):
        the candidate first by weight and key evicts until it fits, then the next."""
        need = pages * gpp
        a = self._fit(cands, need)
        if a is None:
            if "I40" in self.ablate or "I7" in self.ablate:
                a = self._evict_in_order(cands, need)
            else:
                a = self._evict_oldest(cands, need, kind == "pull" and self.pull_near)
        if a is None:
            return None
        self._inflow[a.key] = self._inflow.get(a.key, 0) + need * GRAIN_BYTES
        return a, a.alloc(pages, gpp)

    def _fit(self, cands: Sequence[Tuple[GrainArena, float]], need: int) -> Optional[GrainArena]:
        """The candidate with the most weighted free room that holds `need` grains, or None. keep_superseded: the
        superseded ends kept there are free room (`_free_room`) -- the arena chosen evicts the ones it needs first
        (`_take_superseded`); one whose kept ends are read now and so cannot free enough is passed over."""
        if not self._sup_room:
            fits = [(a.free * w, a) for a, w in cands if a.free >= need]
            return max(fits, key=lambda x: (x[0], x[1].key))[1] if fits else None
        fits = [(self._free_room(a) * w, a) for a, w in cands if self._free_room(a) >= need]
        for _, a in sorted(fits, key=lambda x: (x[0], x[1].key), reverse=True):
            if a.free >= need or self._take_superseded(a, need, cands):
                return a
        return None

    def _free_room(self, a: GrainArena) -> int:
        """`a`'s free grains, and with keep_superseded the grains of the superseded ends kept there: room nothing
        else needs, which any allocation takes first (`_fit`)."""
        return a.free + self._sup_room.get(a.key, 0) if self._sup_room else a.free

    def _take_superseded(
        self, a: GrainArena, need: int, cands: Sequence[Tuple[GrainArena, float]] = ()
    ) -> bool:
        """keep_superseded: evict the superseded ends kept in `a`, oldest kept first and nobody reading them, until `a`
        has `need` free grains -- only when they free that much (else none goes). True: it has."""
        q = self._sup.get(a.key)
        short, take = need - a.free, []
        for u in q.values() if q else ():
            if self._evictable(u):
                take.append(u)
                short -= self._sup_of[u.uid][a.key]
                if short <= 0:
                    break
        if short > 0:
            return False
        for u in take:
            self._evict(u, "local", a.machine, a, [c for c, _ in cands])
        return a.free >= need

    def _evict_in_order(
        self, cands: Sequence[Tuple[GrainArena, float]], need: int
    ) -> Optional[GrainArena]:
        """I40 / I7 ablated: the candidate first by weight and key evicts until it fits, then the next."""
        for a, _ in sorted(cands, key=lambda x: (-x[1], x[0].key)):
            while a.free < need and self._evict_one(a, cands):
                pass
            if a.free >= need:
                return a
        return None

    def _evict_oldest(
        self, cands: Sequence[Tuple[GrainArena, float]], need: int, near: bool
    ) -> Optional[GrainArena]:
        """The pool's one LRU over `cands` (none of which has room): evict the oldest unit at the top of their heaps,
        one at a time, until one has room; that one. With `near` (pull_near) the heaviest-weighted among the tops
        within `lru_near_s` of the oldest goes first."""
        weight = {a.key: w for a, w in cands}
        top = {
            a.key: (self._heap_top(a), a) for a, _ in cands
        }  # each candidate's oldest evictable unit
        while True:
            tops = [(u.order, -weight[k], k, a, u) for k, (u, a) in top.items() if u is not None]
            if not tops:
                return None
            sup = [t for t in tops if t[4].superseded is not None] if self._sup else ()
            if sup:  # (keep_superseded: a superseded end kept in any candidate goes before every live end)
                pick = min(sup, key=lambda t: t[:3])
            elif near:
                oldest = min(t[0] for t in tops)
                pick = min(
                    (t for t in tops if t[0] <= oldest + self.lru_near_s),
                    key=lambda t: (t[1], t[0], t[2]),
                )
            else:
                pick = min(tops, key=lambda t: t[:3])
            if len(tops) > 1:
                self._count("evict_lru_choices")  # an eviction that chose among candidate arenas
            u = pick[4]
            touched = {
                h.arena.key for h in [u.win.host] + [x.host for x in self._own(u)] if h is not None
            } | {pick[2]}
            self._pushed = (
                set()
            )  # (and those it pushed into: a parent it left a leaf, older perhaps than any top)
            try:
                evicted = self._evict_one(pick[3], cands, u)
            finally:
                touched |= self._pushed
                self._pushed = None
            if not evicted:
                return None
            a = self._fit(cands, need)
            if a is not None:
                return a
            for k in (
                touched & top.keys()
            ):  # (only these changed: the others' tops are as they were)
                top[k] = (self._heap_top(top[k][1]), top[k][1])

    def _writer_arenas(
        self, peer: Optional[str], numa_only: bool = False, device: bool = False
    ) -> List[Tuple[GrainArena, float]]:
        """Where a writer's objects may go (I15: never another machine): its own machine's host arenas, the NUMA node
        of its GPU first; with `numa_only` (a pre-copy) that node's arena alone when it has one. With `device`
        (`device_fa`: a context rank's FA writes) its machine's device arenas too: free grains weighted 3 for its
        own GPU's (D2D), 2 for its node's host arena, 1 for the rest (another GPU's over NVLink, another node's)."""
        info = self.peers.get(peer, {})
        if "I15" in self.ablate:  # global placement by free grains: every machine with an arena
            return [
                (a, 1.0)
                for a in self.arenas.values()
                if (device or a.owner is None) and a.key not in self._revoking
            ]
        mine = [
            a
            for a in self._arenas_of(info.get("machine", ""))
            if (device or a.owner is None) and a.key not in self._revoking
        ]  # (a revoked device arena takes nothing new)
        numa = int(info.get("numa", 0))
        if numa_only and any(a.numa == numa for a in mine):
            return [(a, 1.0) for a in mine if a.numa == numa]
        own = info.get("arena")
        return [
            (a, 3.0 if own is not None and a.arena_id == own else 2.0 if a.numa == numa else 1.0)
            for a in mine
        ]

    # ---- the generation instances: step, quota, budget, quiet schedule, threshold ----

    def _instance(self, peer: Optional[str]) -> str:
        return str(self.peers.get(peer, {}).get("instance", ""))

    def _ranks(self, instance: str) -> int:
        """W: the ranks of a generation instance (those that said hello), at least 1."""
        return max(
            1,
            sum(
                1
                for i in self.peers.values()
                if i["role"] == "gen" and i["instance"] == str(instance)
            ),
        )

    def _state(self, instance: str) -> dict:
        st = self._inst.get(instance)
        if st is None:
            st = self._inst[instance] = {
                "B": self._fixed_bps() or self.precopy_gibps * (1 << 30),
                "t0": self.wall(),
                "windows": {},
                "tax": None,
                "tax_p99": None,
                "p99": {},
                "tax_at": self.clock(),
                "theta": 0.0,
                "theta_at": self.clock(),
                "demand": deque(),
                "backlog": {},
            }
        return st

    def _fresh(self, instance: str) -> List[Tuple[float, float, float]]:
        now = self.clock()
        return [
            r
            for r in self._reports.get(str(instance), {}).values()
            if now - r[2] <= self.step_fresh_s
        ]

    def _inst_step(self, instance: str) -> float:
        """The instance's decode step: the shortest step_s its ranks reported in the last `step_fresh_s`, else the
        nominal `precopy_step_s`. The per-step quota is counted in it."""
        fresh = self._fresh(instance)
        return min(r[0] for r in fresh) if fresh else self.precopy_step_s

    def _inst_tok(self, instance: str) -> float:
        """Tokens per decode step of the instance: the mean of its ranks' fresh reports (1.0 before any)."""
        fresh = [r[1] for r in self._fresh(instance) if r[1] > 0]
        return sum(fresh) / len(fresh) if fresh else 1.0

    def _units(self, budget: float, step: float) -> int:
        return max(1, math.floor(budget * step / self.quota_unit + 1e-9))

    def _quota_now(self, instance: str) -> Tuple[int, int]:
        """(quota_bytes, quota_epoch) of the instance (I9: one value for all its ranks): whole units of its budget B
        times its step, changed -- with a new epoch -- only when that moves down one unit or up two, or B changed."""
        units = self._units(self._state(instance)["B"], self._inst_step(instance))
        cur = self._quota.get(instance)
        if cur is None:
            cur = self._quota[instance] = [units, 1]
        elif units <= cur[0] - 1 or units >= cur[0] + 2:
            cur[0] = units
            cur[1] += 1
            self._count("quota_epochs")
        return cur[0] * self.quota_unit, cur[1]

    def _quiet(self, instance: str) -> Optional[List[float]]:
        """The instance's quiet schedule [period_s, quiet_s, t0]: the pool's write-back pauses while (time.time() -
        t0) mod period_s < quiet_s (every rank's step quota is 0, no pull of their HBM is granted) -- the tax's
        baseline. None with `quiet_s` 0: no quiet windows (and no tax)."""
        if self.quiet_s <= 0:
            return None
        return [self.quiet_period_s, self.quiet_s, self._state(instance)["t0"]]

    def _in_quiet(self, instance: str) -> bool:
        q = self._quiet(instance)
        return q is not None and (self.wall() - q[2]) % q[0] < q[1]

    def _windows_in(self, instance: str, rank: int, rows, pooled=None) -> None:
        """A rank's step medians of the quiet windows it completed: [[window, active median, active n, quiet
        median, quiet n], ...]; and `pooled` {quiet_p99_s, active_p99_s, ...}: its p99s over all steps of its last
        10 completed windows (one window's ~55 quiet steps alone are noise), the latest kept per rank."""
        st = self._state(instance)
        windows = st["windows"]
        for row in rows or ():
            try:
                w, active, an, quiet, qn = (
                    int(row[0]),
                    float(row[1]),
                    int(row[2]),
                    float(row[3]),
                    int(row[4]),
                )
            except (TypeError, ValueError, IndexError):
                self._count("bad_step_window")
                continue
            if an > 0 and qn > 0 and active > 0 and quiet > 0:
                windows.setdefault(w, {})[rank] = (active, quiet)
        for w in sorted(windows)[: -4 * TAX_WINDOWS]:  # keep the recent ones
            del windows[w]
        if isinstance(pooled, dict):
            try:
                a99, q99 = (
                    float(pooled.get("active_p99_s") or 0),
                    float(pooled.get("quiet_p99_s") or 0),
                )
            except (TypeError, ValueError):
                a99 = q99 = 0.0
            if a99 > 0 and q99 > 0:
                st["p99"][rank] = (a99, q99)
            else:
                self._count("bad_pooled_p99")

    def _tax_p99(self, instance: str) -> Optional[float]:
        """The p99 tax: the median over the ranks of (their latest pooled active p99 / pooled quiet p99) - 1."""
        rows = self._state(instance)["p99"].values()
        return _median([a / q - 1.0 for a, q in rows]) if rows else None

    def _tax(self, instance: str) -> Optional[float]:
        """The step tax: the median over the last TAX_WINDOWS windows of (the window's active median over the ranks
        / its quiet median over the ranks) - 1; None before TAX_MIN_WINDOWS windows are in."""
        windows = self._state(instance)["windows"]
        last = sorted(windows)[-TAX_WINDOWS:]
        if len(last) < TAX_MIN_WINDOWS:
            return None
        ratios = []
        for w in last:
            rows = windows[w].values()
            ratios.append(_median([a for a, _ in rows]) / _median([q for _, q in rows]))
        return _median(ratios) - 1.0

    def _fixed_bps(self) -> float:
        """P fixed (`pull_gibps_fixed`, pull modes), bytes/s per gen GPU; 0.0: the tax loop sets it."""
        return self.pull_gibps_fixed * (1 << 30) if self.gen_writeback in PULL_MODES else 0.0

    def _adapt(self, now: float) -> None:
        """Every `tax_every_s`: the write-back budget of each instance (B in d2h mode, P in pull mode) on its step
        taxes (the median's above TAX_HIGH or the p99's above TAX_P99_HIGH: x BUDGET_DOWN; both under half of those: x
        BUDGET_UP; within [budget_min_gibps, budget_max_gibps], P under the egress ceiling too); every change is a
        new quota epoch. P fixed (`pull_gibps_fixed`): the taxes are computed and shown, and what the loop would have
        done is counted (budget_down_frozen / budget_up_frozen), but P stays."""
        for instance, st in self._inst.items():
            if now - st["tax_at"] < self.tax_every_s:
                continue
            st["tax_at"] = now
            tax, p99 = self._tax(instance), self._tax_p99(instance)
            st["tax"], st["tax_p99"] = tax, p99
            if tax is None:
                continue
            b = st["B"]
            if tax > TAX_HIGH or (p99 is not None and p99 > TAX_P99_HIGH):
                b *= BUDGET_DOWN
            elif tax < TAX_LOW and (p99 is None or p99 < TAX_P99_HIGH / 2):
                b *= BUDGET_UP
            if self._fixed_bps():
                if b != st["B"]:
                    self._count("budget_down_frozen" if b < st["B"] else "budget_up_frozen")
                    self._event(
                        "budget_frozen",
                        instance=instance,
                        tax=tax,
                        tax_p99=p99,
                        at=st["B"],
                        would=b,
                    )
                continue
            hi = self.budget_max_gibps * (1 << 30)
            if self.gen_writeback in PULL_MODES and self.egress.rate > 0:
                hi = min(hi, self.egress.rate)  # P: never above the egress ceiling
            b = min(hi, max(self.budget_min_gibps * (1 << 30), b))
            if abs(b - st["B"]) > 1e-6 * st["B"]:
                self._count("budget_down" if b < st["B"] else "budget_up")
                self._event("budget", instance=instance, tax=tax, before=st["B"], after=b)
                st["B"] = b
                for key in [k for k in self._held if k[0] == instance]:
                    self._hold_check(key)  # (P x hold_s moved)
                cur = self._quota.get(instance)
                if cur is not None:  # a new budget is a new epoch, whatever the units
                    cur[0] = self._units(b, self._inst_step(instance))
                    cur[1] += 1
                    self._count("quota_epochs")

    def _theta(self, now: float) -> None:
        """Every `theta_every_s`: selective exclusivity's threshold of each instance on its pre-copy demand per rank
        over the last `demand_window_s` (exclusive private bytes plus every delta assigned) against its budget."""
        for instance, st in self._inst.items():
            if now - st["theta_at"] < self.theta_every_s:
                continue
            st["theta_at"] = now
            log = st["demand"]
            while log and now - log[0][0] > self.demand_window_s:
                log.popleft()
            demand = sum(b for _, b in log) / self.demand_window_s / self._ranks(instance)
            theta = st["theta"]
            if demand > DEMAND_HIGH * st["B"]:
                theta = max(THETA_UP * theta, self.theta_min)
            elif demand < DEMAND_LOW * st["B"]:
                theta /= THETA_DOWN
                if theta < self.theta_min:
                    theta = 0.0
            if theta != st["theta"]:
                self._count("theta_up" if theta > st["theta"] else "theta_down")
                self._event(
                    "theta", instance=instance, demand=demand, before=st["theta"], after=theta
                )
                st["theta"] = theta

    def _backlog_add(self, s: _Seg, pages: int) -> None:
        """A generation rank's pre-copy backlog: pages it owns that have not landed (the stats line) -- and of them
        its held ones, the pages of a request whose decode ended: what the rank keeps for the pool alone (the hold
        valve, `_hold_over`)."""
        if s.gen is None:
            return
        key = (str(s.gen[0]), int(s.gen[1]))
        backlog = self._state(key[0])["backlog"]
        backlog[key[1]] = backlog.get(key[1], 0) + pages
        self._backlog_pages += pages
        if pages > 0:
            req = self.reqs.get(s.rid)
            if (
                req is not None and req.ended and not s.held
            ):  # (owned after its decode ended: a late hand-off)
                s.held = True
                self._hold_add(key, s.n)
                if self.gen_writeback == "pull" and not s.full():
                    self._sig_q.append((self.clock(), s.rid))  # (its sig timeout counts from now)
        elif pages < 0 and s.held:
            s.held = False
            self._hold_add(key, -s.n)

    def _hold_start(self, req: _Req) -> None:
        """`req`'s decode ended: what its generation rank still owns of it, not landed, is held for the pool now (and
        the wait for its first pull starts: the stats line's pull_wait_s)."""
        key = None
        for s in self._gen_owned(req):
            if s.owner == GEN and s.state == LANDING and not s.held and s.gen is not None:
                s.held = True
                key = (str(s.gen[0]), int(s.gen[1]))
                self._hold_add(key, s.n)
                if self.gen_writeback in PULL_MODES:
                    self._pull_wait_t0.setdefault(req.rid, self.clock())
        if key is not None and self.gen_writeback == "pull" and self._kb_on():
            self._kb_hold(key, req.rid)

    def _hold_add(self, key: Tuple[str, int], pages: int) -> None:
        self._held[key] = self._held.get(key, 0) + pages
        self._held_total += pages
        self._hold_check(key)

    def _hold_budget_sum(self) -> float:
        """The sum of the generation ranks' hold budgets, computed again only when a rank came or went or a P moved."""
        key = (self._gen_v, tuple((i, st["B"]) for i, st in self._inst.items()))
        if key != self._hold_budget_key:
            self._hold_budget_total = sum(self._hold_budget(k) for k in self.gen_peers)
            self._hold_budget_key = (
                self._gen_v,
                tuple((i, st["B"]) for i, st in self._inst.items()),
            )
        return self._hold_budget_total

    def _hold_global_over(self) -> bool:
        """A bind's valve (pull mode): the generation ranks together hold past the sum of their budgets -- the bind
        does not know its rank, and one hot rank alone must not make every chain a duplicate. keep_flow (pull_lazy):
        every generation rank's keep is paused (`_keep_pause_over`)."""
        return (
            self.hold_valve
            and self.gen_writeback == "pull"
            and self._held_total > 0
            and self._held_total * self.fa_page_bytes > self._hold_budget_sum()
            or self._keep_pause_over()
        )

    def _keep_paused(self, key: Tuple[str, int]) -> bool:
        """keep_flow: generation rank `key`'s keep is paused (D > rho x E); never with keep_budget (its hand-off decides
        by the rank's budget: in replays the hand-offs waited no less with the pause, and
        kept less)."""
        if self._kb_on():
            return False
        f = self._flow.get(f"{key[0]}/{key[1]}") if self._flow and self._keep_flow_on() else None
        return f is not None and f["paused"]

    def _keep_pause_over(self) -> bool:
        """keep_flow: a bind's pause valve -- every generation rank's keep is paused, so wherever the chain goes it
        would not be kept: its context rank writes it (predicted inclusive)."""
        return (
            bool(self._flow)
            and bool(self.gen_peers)
            and self._keep_flow_on()
            and all(self._keep_paused(k) for k in self.gen_peers)
        )

    def _committed(self) -> int:
        """`hold_committed`: what the generation ranks will hold once the decodes in flight end -- their pages not
        landed, held or still decoding, and the private bytes of the candidates bound, not handed off yet."""
        return self._backlog_pages * self.fa_page_bytes + self._bound_private

    def _hold_committed_over(self, extra: int = 0) -> bool:
        """A bind's valve by what is committed (`hold_committed`, pull mode) -- with `extra`, the bound candidate's
        own private bytes, in flight from its bind on: past the sum of the budgets."""
        return (
            self.hold_valve
            and self.hold_committed
            and self.gen_writeback == "pull"
            and self._committed() + extra > self._hold_budget_sum() > 0
        )

    def _uncommit(self, req: _Req) -> None:
        self._bound_private -= req.committed
        req.committed = 0

    def _hold_budget(self, key: Tuple[str, int]) -> float:
        """A generation rank's hold budget, bytes: min(hold_share of its FA pool -- its hello's fa_pool_pages, when
        it says --, the instance's pull rate P x hold_s)."""
        info = self.peers.get(self.gen_peers.get(key), {})
        st = self._inst.get(
            key[0]
        )  # (never made here: an instance's state starts its quiet schedule)
        rate = (
            st["B"] if st is not None else self._fixed_bps() or self.precopy_gibps * (1 << 30)
        ) * self.hold_s
        pool = int(info.get("fa_pool_pages") or 0) * self.fa_page_bytes
        return min(rate, self.hold_share * pool) if pool > 0 else rate

    def _hold_over_now(self, key: Tuple[str, int]) -> bool:
        """The hold valve (pull mode; pull_lazy holds by design): the rank holds more than its budget -- its next
        hand-offs go inclusive. keep_flow: so do a paused keep's (`_keep_paused`)."""
        if self._keep_paused(key):
            return True
        held = self._held.get(key, 0)
        return (
            self.hold_valve
            and self.gen_writeback == "pull"
            and held > 0
            and held * self.fa_page_bytes > self._hold_budget(key)
        )

    def _hold_no_rank_room(self, private: int) -> bool:
        """`hold_bind_per_rank`: no generation rank has room for `private` bytes within its own budget -- none holds
        nothing, and none has room for it --, so wherever the router's held-KV key places the chain (the least held
        rank) it would push that rank past its budget. A rank's room: in pull mode its hold budget less what it holds
        (`_hold_budget` - `_held`); with keep_on_gen (pull_lazy) its last room report's free FA pages above its early
        band's top (`_keep_marks`: max(its low water, its need) + its early band) -- the pages it may still
        keep before the watermark takes its oldest chains; the pull-mode budget is not used there (no double count),
        a rank without a report yet has room. False without generation ranks, or in another mode."""
        if (
            not (self.hold_valve and self.gen_peers) or self._wm_on()
        ):  # (keep_policy watermark: no bind valve)
            return False
        if self.gen_writeback == "pull":
            for k in self.gen_peers:
                held = self._held.get(k, 0)
                if held == 0 or self._hold_budget(k) - held * self.fa_page_bytes >= private:
                    return False
            return True
        if not self._keep_on():
            return False
        for k in self.gen_peers:
            r = self._room.get(f"{k[0]}/{k[1]}")
            marks = self._keep_marks(r) if r is not None else None
            if not self._keep_paused(k) and (
                marks is None
                or r["held_finished_pages"] == 0
                or (r["free_pages"] - marks[1]) * self.fa_page_bytes >= private
            ):
                return False  # (keep_flow: a paused rank has no room)
        return True

    def _hold_check(self, key: Tuple[str, int]) -> None:
        """`_over` after a change of the rank's held pages or budget (P, its hello's FA pool)."""
        if self._hold_over_now(key):
            self._over.add(key)
        else:
            self._over.discard(key)

    def _hold_over(self, key: Tuple[str, int]) -> bool:
        return key in self._over

    # ---- keep_budget: one dirty-byte budget per generation rank, pull's holds and pull_lazy's keeps alike ----

    def _kb_on(self) -> bool:
        return self.keep_budget and self.gen_writeback in PULL_MODES and not self._wm_on()

    def _wm_on(self) -> bool:
        """keep_policy watermark in effect (keep_on_gen, pull_lazy): the share marks alone decide what a rank keeps."""
        return self.keep_policy == "watermark" and self._keep_on()

    def _kb_get(self, key: Tuple[str, int]) -> _Budget:
        b = self._kb.get(key)
        if b is None:
            b = self._kb[key] = _Budget(self.clock(), self._kb_cap(key))
        return b

    def _kb_cap(self, key: Tuple[str, int]) -> float:
        """P x (1 - quiet share) of rank `key`'s instance, bytes/s: its pulls' rate on average (`_keep_flow_cap`)."""
        return self._keep_flow_cap(f"{key[0]}/{key[1]}")

    def _kb_view(
        self, key: Tuple[str, int], b: _Budget, now: float
    ) -> Tuple[float, float, float, float, bool]:
        """Rank `key`'s book as of `now`, read only: (D, the measured egress, Q, K, whether its pulls have work). Q
        drains at E = min(cap, measured) since `at`; K is the larger of Q and its peak decayed over
        keep_budget_tau_k_s (Q falls faster than K decays between hand-offs, so K's peaks are at hand-offs: reading
        it at any instant changes nothing); D decays over keep_flow_tau_s; the egress takes the bytes landed since
        `at` over that interval when the pulls had work at either end of it, else the cap."""
        dt = now - b.at
        if dt <= 0:
            return b.d, b.meas, b.q, b.k, b.busy
        cap = self._kb_cap(key)
        q = max(0.0, b.q - min(cap, b.meas) * dt)
        k = max(q, b.k * math.exp(-dt / self.keep_budget_tau_k_s))
        decay = math.exp(-dt / self.keep_flow_tau_s)
        skey = f"{key[0]}/{key[1]}"
        busy = bool(b.eta) or bool(self._pull_queue.get(skey)) or bool(self._pull_urgent.get(skey))
        sample = b.out / dt if busy or b.busy else cap
        return b.d * decay, b.meas + (1.0 - decay) * (sample - b.meas), q, k, busy

    def _kb_advance(self, key: Tuple[str, int], b: _Budget, now: float) -> None:
        dt = now - b.at
        if dt <= 0:
            return
        b.d, b.meas, b.q, b.k, b.busy = self._kb_view(key, b, now)
        b.out, b.at = 0, now

    def _kb_backlog(self, key: Tuple[str, int]) -> int:
        st = self._inst.get(key[0])
        return st["backlog"].get(key[1], 0) if st is not None else 0

    def _kb_dirty(self, key: Tuple[str, int]) -> int:
        """Rank `key`'s dirty bytes: the only copy of them is its HBM -- its pages not landed (decoding, held, kept:
        its backlog)."""
        return self._kb_backlog(key) * self.fa_page_bytes

    def _kb_clean_live(self, key: Tuple[str, int], b: _Budget) -> int:
        """Rank `key`'s clean bytes in decode: its decodes' pages the host has too (an inclusive chain's, the prefix
        of one whose delta alone is the rank's). Decode growth is not in it (the directory does not see it)."""
        return (
            max(0, b.live - (self._kb_backlog(key) - self._held.get(key, 0))) * self.fa_page_bytes
        )

    def _kb_budget(self, key: Tuple[str, int], b: _Budget, k: Optional[float] = None) -> float:
        """B = FA - K - clean bytes in decode: with dirty <= B its free and clean finished pages stay >= K, the
        backlog its own hand-offs build before E drains them -- no admission waits on a write-back. Infinite while
        its hello named no FA pool. keep_budget_formula 2: B = FA - min(K, keep_budget_k_cap_share x FA) -- the clean
        bytes in decode have their home on the host and take no budget. keep_budget_admit_reserve: B is less the
        largest hand-off so far and the low water (keep_low_water_share x FA)."""
        fa = (
            int(self.peers.get(self.gen_peers.get(key), {}).get("fa_pool_pages") or 0)
            * self.fa_page_bytes
        )
        if fa <= 0:
            return math.inf
        k = b.k if k is None else k
        reserve = (
            (b.big + self.keep_low_water_share * fa) if self.keep_budget_admit_reserve else 0.0
        )
        if self.keep_budget_formula == 2:
            return fa - min(k, float(self.keep_budget_k_cap_share) * fa) - reserve
        return fa - k - self._kb_clean_live(key, b) - reserve

    def _kb_over(self, key: Tuple[str, int], private: int) -> bool:
        """A hand-off's chain of `private` bytes (the prefix it would move and its delta) to rank `key` is inclusive --
        the host keeps the prefix, the delta alone is the rank's: its dirty bytes with the chain's would pass its
        budget. Counted kb_handoff_inclusive_chains / _bytes."""
        if key not in self.gen_peers:
            return False
        b = self._kb_get(key)
        self._kb_advance(key, b, self.clock())
        if self._kb_dirty(key) + private <= self._kb_budget(key, b):
            return False
        self._count("kb_handoff_inclusive_chains")
        self._count("kb_handoff_inclusive_bytes", private)
        return True

    def _kb_bind_ctx(self, req: _Req, new: int, prefix: int) -> None:
        """A bind's bytes on its context rank's book until its hand-off (or its loss): `new`, the blocks it computes
        -- only in its HBM till then: dirty --, and `prefix`, those it loads from the pool -- the host keeps its copy
        till the hand-off decides: clean (bytes)."""
        req.ctx_dirty, req.ctx_clean = new, prefix
        book = self._kb_ctx.setdefault(req.peer, [0, 0])
        book[0] += new
        book[1] += prefix

    def _kb_unbind(self, req: _Req) -> None:
        if req.ctx_dirty or req.ctx_clean:
            book = self._kb_ctx.get(req.peer)
            if book is not None:
                book[0] -= req.ctx_dirty
                book[1] -= req.ctx_clean
                if not book[0] and not book[1]:
                    del self._kb_ctx[req.peer]
            req.ctx_dirty = req.ctx_clean = 0

    def _kb_handoff(self, req: _Req, n: int, now: float, dirty: Optional[int] = None) -> None:
        """A hand-off of `n` blocks on its rank's book: D and Q take its bytes (every hand-off, inclusive or not: the
        admissions the reserve is for), K its new peak; a decode not ended yet is live there until its gen_end.
        keep_budget_formula 2: Q takes `dirty` pages alone -- the rank's backlog this hand-off added (the prefix that
        moved to it and its delta), what its egress must carry; D still takes every byte (a readout)."""
        key = (str(req.gen[0]), int(req.gen[1]))
        if key not in self.gen_peers:
            return
        b = self._kb_get(key)
        self._kb_advance(key, b, now)
        nbytes = n * self.fa_page_bytes
        b.d += nbytes / self.keep_flow_tau_s
        if nbytes > b.big:
            b.big = nbytes  # (keep_budget_admit_reserve: the next admission may be this large)
        if self.keep_budget_formula == 2 and dirty is not None:
            b.q += min(n, max(0, int(dirty))) * self.fa_page_bytes
        else:
            b.q += nbytes
        b.k = max(b.k, b.q)
        if not req.ended and req.live_on is None:
            b.live += n
            req.live_on, req.live_pages = key, n
        self._kb_advance(key, b, now)

    def _kb_unlive(self, req: _Req) -> None:
        """`req`'s decode ended (or it went): its pages leave its rank's live ones."""
        if req.live_on is not None:
            b = self._kb.get(req.live_on)
            if b is not None:
                b.live -= req.live_pages
            req.live_on, req.live_pages = None, 0

    def _kb_issue(self, t: _Task, gen, pages: int) -> None:
        """A pull task of `pages` from rank `gen`: its expected landing -- after the rank's pulls before it, at the
        rank's cap -- in the rank's in-flight table (the room answers carry it)."""
        key = (str(gen[0]), int(gen[1]))
        if key not in self.gen_peers:
            return
        b = self._kb_get(key)
        now = self.clock()
        self._kb_advance(key, b, now)
        b.eta_tail = max(now, b.eta_tail) + pages * self.fa_page_bytes / max(1.0, self._kb_cap(key))
        b.eta[t.tid] = [t.rid, t.first, pages, b.eta_tail]

    def _kb_pull_ended(self, t: _Task, cps: List[_GenCopy]) -> Optional[Tuple[str, int]]:
        """Pull `t` answered (whatever the verdict): out of its rank's in-flight table; its rank, or None."""
        if not self._kb_on() or not cps:
            return None
        key = (str(cps[0].gen[0]), int(cps[0].gen[1]))
        b = self._kb.get(key)
        if b is None:
            return None
        b.eta.pop(t.tid, None)
        return key

    def _kb_landed(self, key: Tuple[str, int], nbytes: int) -> None:
        b = self._kb.get(key)
        if b is not None:
            b.out += nbytes  # (in the interval that ends now)
            self._kb_advance(key, b, self.clock())

    def _kb_room(self, key: Tuple[str, int], peer: str, now: float) -> None:
        """A room of rank `key`: its layer 1 now, and its pulls in flight answered (`room_eta`): [rid, first block,
        pages, seconds to its expected landing with its check -- negative once it is overdue] each, in the order they
        went out."""
        if key not in self.gen_peers:
            return
        b = self._kb_get(key)
        self._kb_advance(key, b, now)
        for tid in [x for x in b.eta if x not in self.tasks]:
            del b.eta[tid]  # (a task that ended without an answer: its mover left)
        self._send(
            peer,
            {
                "op": "room_eta",
                "eta": [
                    [e[0], e[1], e[2], round(e[3] + self.keep_budget_check_s - now, 4)]
                    for e in b.eta.values()
                ],
            },
        )
        self._count("kb_room_etas")

    def _kb_hold(self, key: Tuple[str, int], rid: str) -> None:
        """Pull mode: `rid`'s decode ended on rank `key`, holding pages not landed -- into the rank's hold FIFO with
        its expected landing (the rank's held bytes, its own and those before it, at the rank's cap, and a check):
        a leak past 3 x that, dropped past max(3 x that, keep_budget_hold_floor_s)."""
        b = self._kb_get(key)
        now = self.clock()
        eta = (
            self._held.get(key, 0) * self.fa_page_bytes / max(1.0, self._kb_cap(key))
            + self.keep_budget_check_s
        )
        b.holds.append(
            [now, rid, now + 3.0 * eta, now + max(3.0 * eta, self.keep_budget_hold_floor_s), False]
        )

    def _kb_holds(self, key: Tuple[str, int], b: _Budget, now: float) -> None:
        """Pull mode, at a tick: rank `key`'s hold FIFO from its head (amortized O(1): a hold is looked at past its
        leak time or once it ended, and only once those before it ended or were dropped). A hold ends by landing, by
        a loss of its own (a pull lost, its request lost, superseded) or here: past its leak time it is counted by
        what it waits for (kb_hold_leaks_<in_flight | taken | sig | queued | gen_read>), past its due time its
        blocks with nothing in flight are dropped -- their units void, the rank told to release them; one in flight
        ends with its pull's answer (a pull is lost after max_attempts) -- counted kb_hold_timeout_drops, _bytes,
        _tokens."""
        q = b.holds
        while q:
            h = q[0]
            req = self.reqs.get(h[1])
            segs = [s for s in self._gen_owned(req) if s.held] if req is not None else []
            reads = req is not None and any(cp.readers or cp.pending for cp in req.gencopies)
            if not segs and not reads:
                q.popleft()
                continue
            if now < h[2]:
                return
            if not h[4]:
                h[4] = True
                cause = (
                    "in_flight"
                    if any(s.task is not None for s in segs)
                    else "taken"
                    if any(s.move_by is not None for s in segs)
                    else "sig"
                    if any(not s.full() for s in segs)
                    else "queued"
                    if segs
                    else "gen_read"
                )
                self._count("kb_hold_leaks")
                self._count(f"kb_hold_leaks_{cause}")
            if now < h[3]:
                return
            idle = [s for s in segs if s.task is None and s.move_by is None]
            if idle:
                blocks = sum(s.n for s in idle)
                self._count("kb_hold_timeout_drops")
                self._count("kb_hold_timeout_drop_bytes", blocks * self.fa_page_bytes)
                self._count("kb_hold_timeout_drop_tokens", blocks * self.tokens_per_block)
                self._event(
                    "kb_hold_drop", gen=key, rid=h[1], blocks=blocks, age_s=round(now - h[0], 3)
                )
                for s in idle:
                    self._lose(s, "hold_timeout")
            q.popleft()

    def _kb_tick(self, now: float) -> None:
        """keep_budget at a tick: every rank's book brought to now and, in pull mode, its hold FIFO."""
        for key in sorted(self.gen_peers):
            b = self._kb_get(key)
            self._kb_advance(key, b, now)
            if b.holds:
                self._kb_holds(key, b, now)

    def kb_stats(self) -> dict:
        """keep_budget's part of the stats line (read only), one entry per container: each generation rank (`ranks`:
        its dirty bytes against its budget, K, Q, D, E, its held dirty bytes, its clean bytes in decode, layer 1 --
        paused, its seconds --, its holds in the FIFO and pulls in flight), each context rank (`ctx`: its requests'
        dirty bytes -- new blocks only in its HBM -- and clean ones -- the prefixes it loaded, the host keeping them
        till the hand-off) and the host (`host_dup_gib`: the bytes it keeps that a GPU holds too -- the contexts'
        clean bytes and the generation ranks' clean bytes in decode); the counters: hand-offs made inclusive by
        reason, moves deferred to the hand-off, pauses, hold leaks by cause and timeout drops."""
        now, gib = self.clock(), float(1 << 30)
        ranks = {}
        for key in sorted(self.gen_peers):
            b = self._kb.get(key)
            if b is None:
                continue
            d, meas, q, k, _ = self._kb_view(key, b, now)
            budget = self._kb_budget(key, b, k)
            ranks[f"{key[0]}/{key[1]}"] = {
                "dirty_gib": round(self._kb_dirty(key) / gib, 3),
                "budget_gib": None if math.isinf(budget) else round(budget / gib, 3),
                "k_gib": round(k / gib, 3),
                "q_gib": round(q / gib, 3),
                "D_gibps": round(d / gib, 3),
                "E_gibps": round(min(self._kb_cap(key), meas) / gib, 3),
                "held_gib": round(self._held.get(key, 0) * self.fa_page_bytes / gib, 3),
                "clean_live_gib": round(self._kb_clean_live(key, b) / gib, 3),
                "holds": len(b.holds),
                "pulls_in_flight": len(b.eta),
                **({"big_gib": round(b.big / gib, 3)} if self.keep_budget_admit_reserve else {}),
            }
        ctx = {
            peer: {"dirty_gib": round(d / gib, 3), "clean_gib": round(c / gib, 3)}
            for peer, (d, c) in sorted(self._kb_ctx.items())
        }
        dup = sum(c for _, c in self._kb_ctx.values()) + sum(
            self._kb_clean_live(k, b) for k, b in self._kb.items()
        )
        c = self.counts
        return {
            "on": self._kb_on(),
            "tau_k_s": self.keep_budget_tau_k_s,
            "formula": self.keep_budget_formula,
            **(
                {"k_cap_share": self.keep_budget_k_cap_share}
                if self.keep_budget_formula == 2
                else {}
            ),
            **({"admit_reserve": True} if self.keep_budget_admit_reserve else {}),
            "hold_floor_s": self.keep_budget_hold_floor_s,
            "host_dup_gib": round(dup / gib, 3),
            **{k[3:]: v for k, v in sorted(c.items()) if k.startswith("kb_")},
            "ranks": ranks,
            "ctx": ctx,
        }

    def _predict(
        self,
        req: _Req,
        unit: Optional[_Unit],
        walk: List[Tuple[_Seg, int]],
        want: int,
        max_new: int,
    ) -> str:
        """Selective exclusivity predicted at the bind (protocol.FIELDS bind): the chain's private bytes -- the
        segments of the resumed prefix that would move plus the blocks after its registered run -- x the expected
        decode, against the threshold of every generation instance (the most conservative decides: inclusive if any
        of them would be). "inclusive": the context rank writes the new blocks (fa_write) and nothing moves; else
        "candidate", for the hand-off's checks. Without max_new the expected decode is 0."""
        moving = 0
        if unit is not None:
            for s, _ in walk:
                if s.start + s.n > want:
                    break
                if (
                    s.owner == HOST
                    and s.state == OWNED
                    and s.host is not None
                    and self._moves(req, unit, s)
                ):
                    moving += s.n
        end = walk[-1][0].start + walk[-1][1] if walk else 0
        private = (moving + max(0, req.n - end)) * self.fa_page_bytes
        worst = None
        for inst in sorted({i for i, _ in self.gen_peers}) or [""]:
            st = self._inst.get(inst)
            theta = st["theta"] if st is not None else 0.0
            expect = max_new / self._inst_tok(inst) * self._inst_step(inst) if max_new > 0 else 0.0
            if worst is None or private * expect - theta < worst[0]:
                worst = (private * expect - theta, inst, expect, theta)
        margin, inst, expect, theta = worst
        # the hold valve: the ranks together holding past their budgets (a bind does not know its rank yet) -- or,
        # with hold_committed, what they will hold once the decodes in flight end; keep_budget: no guess here -- its
        # hand-off decides with the rank it went to (`_kb_over`), the host keeping the prefix till then
        kb = self._kb_on()
        home = (
            self.home_last_taker and self._wm_on()
        )  # (home_last_taker: never inclusive at the bind)
        if kb or home:
            over = False
        elif self.hold_bind_per_rank:  # no rank has room for it within its own budget
            over = private > 0 and self._hold_no_rank_room(private)
        else:
            over = private > 0 and self._hold_global_over()
        committed = (
            private > 0 and not over and not kb and not home and self._hold_committed_over(private)
        )
        held = over or committed
        side = "candidate" if home else "inclusive" if margin < 0 or held else "candidate"
        self._count(f"sel_predicted_{side}_chains")
        self._count(f"sel_predicted_{side}_bytes", private)
        if (
            over and margin >= 0 and not kb and self._keep_pause_over()
        ):  # keep_flow: every rank's keep paused
            self._count("keep_paused_inclusive_binds")
            self._count("keep_paused_inclusive_binds_bytes", private)
            self._pause_bind[req.rid] = self.clock()  # (its context rank's writes: `_fa_writes`)
        if held and margin >= 0:
            self._count("sel_hold_predicted_chains")  # inclusive for the hold budget alone
            if over and self.hold_bind_per_rank:
                self._count("valve_bind_per_rank_chains")
                self._count("valve_bind_per_rank_bytes", private)
                self._valve_bind[req.rid] = (
                    self.clock()
                )  # (its context rank's writes: `_fa_writes`)
            if committed:
                self._count(
                    "sel_hold_committed_chains"
                )  # ... by what is committed, held alone under it
                self._count("sel_hold_committed_bytes", private)
        if side == "candidate":
            req.committed = private
            self._bound_private += private
        if kb:  # its context rank's book: what only it holds (the new blocks), what the host keeps too (the prefix)
            self._kb_bind_ctx(
                req, max(0, req.n - end) * self.fa_page_bytes, end * self.fa_page_bytes
            )
        self._event(
            "predict",
            rid=req.rid,
            instance=inst,
            side=side,
            private=private,
            expect_s=expect,
            theta=theta,
            new=max(0, req.n - end),
            held=held,
        )
        return side

    def _selective(
        self,
        req: _Req,
        moving: List[_Seg],
        delta: int,
        expected: float,
        copy_mode: bool,
        now: float,
    ) -> bool:
        """Selective exclusivity at the hand-off (phase 1's rule; protocol.FIELDS handoff). The chain's private bytes
        are its moving segments' (host copies that would go; with `gen_move`, also what its bind took along from the
        rank that held them) plus `delta`, the turn's new blocks (0 when the bind had the context rank write them).
        Inclusive: a chain predicted so at the bind (the generation rank owns nothing of it), copy mode (the
        bind's `mode: copy`), a hand-off without max_new. Else exclusive -- the host copies of the moving segments
        go, the rank owns the whole private chain and pre-copies it at the per-step quota, past its decode's end if
        need be (no deadline: what has not landed stays readable on the rank) -- when the private bytes x the
        expected decode (`expected` s) still reach the instance's threshold; a candidate whose score fell under it
        since the bind is inclusive and its delta the rank's, late (`sel_late_delta`). The threshold's demand counts
        what the rank will copy: an exclusive chain's private bytes, any other chain's delta."""
        inst, rank = str(req.gen[0]), int(req.gen[1])
        st = self._state(inst)
        private = sum(x.n for x in moving) * self.fa_page_bytes + delta
        score = private * expected
        home = self.home_last_taker and self._wm_on()
        if home:  # home_last_taker: the rank that took it is its home -- but copy mode, an unreadable rank, a short one
            if copy_mode:
                exclusive, reason = False, "copy"
            elif (
                private
                and self.gen_writeback in PULL_MODES
                and not self.peers.get(self.gen_peers.get((inst, rank)), {}).get("gen_source")
            ):
                exclusive, reason = False, "unreadable"
            elif private and f"{inst}/{rank}" in self._lazy_short:
                exclusive, reason = (
                    False,
                    "short",
                )  # the watermark takes chains from it now: kept, it would leave
            else:
                exclusive, reason = True, "exclusive"
        elif req.predicted == "inclusive":
            exclusive, reason = False, "predicted"
        elif copy_mode:
            exclusive, reason = False, "copy"
        elif expected <= 0:
            exclusive, reason = False, "unscored"
        elif score < st["theta"]:
            exclusive, reason = False, "score"
        elif (
            private
            and self.gen_writeback in PULL_MODES
            and not self.peers.get(self.gen_peers.get((inst, rank)), {}).get("gen_source")
        ):
            exclusive, reason = (
                False,
                "unreadable",
            )  # no mover reads that rank: its prefix stays on the host
        elif private and (
            self._kb_over((inst, rank), private) if self._kb_on() else self._hold_over((inst, rank))
        ):
            exclusive, reason = (
                False,
                "hold",
            )  # its rank holds past its budget: nothing moves (its delta, late)
        else:
            exclusive, reason = True, "exclusive"
        if private:
            side = "release" if exclusive else "inclusive"
            self._count(f"sel_{side}_chains")
            self._count(f"sel_{side}_bytes", private)
            self._count(f"sel_{side}_byte_s", int(score))
            if reason in ("score", "hold") and delta:
                self._count("sel_late_delta_chains")
                self._count("sel_late_delta_bytes", delta)
            if reason in ("copy", "unscored", "hold", "unreadable", "short"):
                self._count(f"sel_{reason}_chains")
        if not exclusive and (
            reason == "hold"
            and self._keep_paused((inst, rank))
            or reason == "predicted"
            and req.rid in self._pause_pred
        ):
            self._count("keep_paused_inclusive_handoffs")  # keep_flow: inclusive for the pause
            self._count("keep_paused_inclusive_handoffs_bytes", private)
        self._pause_pred.pop(req.rid, None)
        st["demand"].append((now, private if exclusive else delta))
        self._event(
            "selective",
            rid=req.rid,
            instance=inst,
            rank=rank,
            exclusive=exclusive,
            reason=reason,
            private=private,
            delta=delta,
            expect_s=expected,
            score=score,
            theta=st["theta"],
            budget=st["B"],
            over=self.record_events
            and (reason == "hold" if self._kb_on() else self._hold_over((inst, rank))),
        )
        return exclusive

    def _oldest_walk(self):
        """Per generation rank, when its oldest segment not landed was registered (`precopy_stats`)."""
        now = self.clock()
        oldest: Dict[Tuple[str, int], float] = {}
        for i, x in enumerate(list(self.segs.values())):
            if i % self._slice_rows == self._slice_rows - 1:
                yield
            if self.segs.get(x.key) is x and x.owner == GEN and x.gen is not None:
                k = (str(x.gen[0]), int(x.gen[1]))
                oldest[k] = min(oldest.get(k, now), x.since)
        return oldest

    def _stats_pass(self):
        """One pass of the stats line's table walks (unique_bytes, dup_gen_*_bytes, dup_ctx_inflight_bytes, the
        ranks' oldest segment not landed), a slice at a time: `_stats_step` runs it for stats_slice_ms each tick."""
        t0 = self.clock()
        out = {
            "unique_bytes": (yield from self._unique_walk()),
            "dup_gen": (yield from self._dup_gen_walk()),
            "dup_gen_gen": (yield from self._dup_gen_gen_walk()),
            "dup_ctx": (yield from self._dup_ctx_walk()),
            "oldest": (yield from self._oldest_walk()),
        }
        out["t0"], out["t1"] = t0, self.clock()
        return out

    def _stats_step(self) -> None:
        """At a tick: the stats line's table walks for at most stats_slice_ms (in one run a line
        that walked them all at once took 66 ms on average, 334 ms at most, on the directory's one thread)."""
        if self.stats_slice_ms <= 0 or self.debug:
            return
        if self._pass is None:
            if self._sliced is not None and self.clock() - self._sliced["t1"] < self.stats_pass_s:
                return
            self._pass = self._stats_pass()
        deadline = time.perf_counter() + self.stats_slice_ms / 1e3
        try:
            next(self._pass)  # (a slice at least: a pass always ends)
            while time.perf_counter() < deadline:
                next(self._pass)
        except StopIteration as done:
            self._sliced, self._pass = done.value, None

    def precopy_stats(self, oldest: Optional[Dict[Tuple[str, int], float]] = None) -> dict:
        """Per generation instance: its write-back budget (P: the pull rate per GPU in pull mode, else B: the
        pre-copy's; GiB/s), the egress ceiling (GB/s), both taxes, threshold (GiB x s), step, tokens per step, quota
        and epoch, quiet schedule, and per rank its backlog (pages and bytes not landed) and the age of its oldest
        segment not landed (s): what the stats line shows."""
        now = self.clock()
        if oldest is None:
            oldest = self._drain(self._oldest_walk())
        out = {}
        for inst, st in sorted(self._inst.items()):
            q = self._quota.get(inst)
            out[inst] = {
                "budget": "P" if self.gen_writeback in PULL_MODES else "B",
                "budget_gibps": round(st["B"] / (1 << 30), 4),
                "budget_fixed": bool(self._fixed_bps()),
                "ceiling_gbps": round(self.egress.rate / 1e9, 3),
                "tax": st["tax"],
                "tax_p99": st["tax_p99"],
                "theta_gib_s": round(st["theta"] / (1 << 30), 3),
                "step_s": round(self._inst_step(inst), 6),
                "tok_per_step": round(self._inst_tok(inst), 3),
                "quiet": self._quiet(inst),
                "quota": [q[0] * self.quota_unit, q[1]] if q else None,
                "backlog_pages": {r: n for r, n in sorted(st["backlog"].items()) if n},
                "backlog_bytes": {
                    r: n * self.fa_page_bytes for r, n in sorted(st["backlog"].items()) if n
                },
                "oldest_unlanded_s": {
                    r: round(now - t, 3) for (i, r), t in sorted(oldest.items()) if i == inst
                },
                "windows": len(st["windows"]),
            }
        return out

    def _referenced(self) -> Dict[Tuple[str, int], np.ndarray]:
        """Per arena, the grains some row, task, grant or quarantine entry holds (the owner every allocated grain must
        have)."""
        ref = {key: np.zeros(a.total, bool) for key, a in self.arenas.items()}

        def mark(h: Optional[_Host]) -> None:
            if h is not None and h.state != G_FREE and h.arena.key in ref:
                r = ref[h.arena.key]
                for seg, off, n in h.runs:
                    a0 = seg * h.arena.gps + off
                    r[a0 : a0 + n] = True

        for x in self.segs.values():
            mark(x.host)
        for u in self.units.values():
            mark(u.win.host)
        for q in self.reqs.values():
            if q.win is not None:
                mark(q.win.host)
        for t in itertools.chain(self.tasks.values(), self.retired.values()):
            for _, h in t.parts:
                mark(h)
            for h in t.dropped:
                mark(h)
        for g in self.grants.values():
            for h in g.reads + [h for _, h in g.moves]:
                mark(h)
        for hosts in self.quarantine.values():
            for h in hosts:
                mark(h)
        for h in self._resv.values():
            mark(h)
        return ref

    def orphan_bytes(self) -> int:
        """Allocated grains that no segment, window, task, grant or quarantine entry references (expected: about 0)."""
        ref = self._referenced()
        n = 0
        for key, a in self.arenas.items():
            n += int(((a.state != 0) & (a.state != RESERVED) & ~ref[key]).sum())
        return n * GRAIN_BYTES

    def reachability(self) -> dict:
        """Bytes the host holds that no end can reach (an ancestor row is missing, or no end and no live request
        uses them), windows whose end lacks a path row (stranded windows), and ends without their window or rows no
        end and no live request uses (stranded FA heads). All three are about 0."""
        reach, stranded_w = set(), 0
        for u in self.units.values():
            whole = all(self.segs.get(x.key) is x for x in u.path)
            if whole:
                reach.update(id(x) for x in u.path)
            elif u.win.state == OWNED:
                stranded_w += 1
        heads = sum(
            1
            for u in self.units.values()
            if u.win.state == LEAVING
            or (
                u.win.host is None
                and (self.victims is None or self.victims.held(u.win.key) is None)
            )
        )
        unreachable = 0
        for x in self.segs.values():
            pending = not x.units and x.rid in self.reqs and not self.reqs[x.rid].dead
            if id(x) not in reach and not pending:
                if x.owner == HOST:
                    unreachable += x.n * self.fa_page_bytes
                if not x.units:
                    heads += 1
        return {
            "unreachable_bytes": unreachable,
            "stranded_windows": stranded_w,
            "stranded_fa_heads": heads,
        }

    @staticmethod
    def _drain(walk):
        """A table walk (a generator that yields between slices of rows) run to its end: its result."""
        try:
            while True:
                next(walk)
        except StopIteration as done:
            return done.value

    def unique_bytes(self) -> dict:
        """What the pool holds once, per card: host arenas (machine/numa: owned segments and windows), generation
        ranks (instance/rank: the only copy of what has not landed), context ranks (their writes not landed). A
        decoding rank's copy of host-owned blocks is never in it: `dup_gen_bytes`."""
        return self._drain(self._unique_walk())

    def _unique_walk(self):
        """`unique_bytes`, a slice of rows at a time (the rows as they are when their slice runs: `_stats_step`)."""
        out: Dict[str, Dict[str, int]] = {"host": {}, "gen": {}, "ctx": {}}
        win_bytes = self.win_grains * GRAIN_BYTES

        def add(side: str, key: str, n: int) -> None:
            out[side][key] = out[side].get(key, 0) + n

        for i, x in enumerate(list(self.segs.values())):
            if i % self._slice_rows == self._slice_rows - 1:
                yield
            if self.segs.get(x.key) is not x:
                continue  # (gone since the walk began)
            if x.owner == HOST and x.host is not None:
                add("host", f"{x.host.machine}/{x.host.arena.numa}", x.n * self.fa_page_bytes)
            elif x.owner == GEN and x.gen is not None:
                add("gen", f"{x.gen[0]}/{x.gen[1]}", x.n * self.fa_page_bytes)
            elif x.owner == CTX:
                q = self.reqs.get(x.rid)
                add("ctx", str(q.peer if q is not None else ""), x.n * self.fa_page_bytes)
        for i, u in enumerate(list(self.units.values())):
            if i % self._slice_rows == self._slice_rows - 1:
                yield
            if u.live and u.win.host is not None:
                add(
                    "host", f"{u.win.host.machine}/{u.win.host.arena.numa}", u.win.pages * win_bytes
                )
        if self.victims is not None:
            out["victim"] = self.victims.unique_bytes()
        return {side: dict(sorted(v.items())) for side, v in out.items()}

    def dup_gen_bytes(self) -> Dict[str, Dict[str, int]]:
        """What a generation rank holds that the host owns too, per rank ("instance/rank"): every block of a handed
        request whose decode is running -- from its hand-off to its gen_end, the rank holds its whole chain -- that is
        host-owned now. `inclusive`: of inclusive chains (their resumed prefix stays on the host); `exclusive`: of
        exclusive ones (a prefix other ends share, never moved, and what landed while it decodes). `unique_bytes`
        counts every block once, by its owner: never these."""
        return self._drain(self._dup_gen_walk())

    def _dup_gen_walk(self):
        out: Dict[str, Dict[str, int]] = {"inclusive": {}, "exclusive": {}}
        by = dict.fromkeys(DUP_GEN_EXCLUSIVE_REASONS, 0)
        for i, req in enumerate(list(self.reqs.values())):
            if i % self._slice_reqs == self._slice_reqs - 1:
                yield
            if self.reqs.get(req.rid) is not req:
                continue
            if not req.handed or req.ended or req.gen is None:
                continue
            host = 0
            unit, ancestors = req.resume, None
            for s, k in self._walk(req.chain, req.n):
                if s.owner != HOST:
                    continue
                n = min(k, s.n)
                host += n
                if req.inclusive:
                    continue
                if req.handed_at is not None and s.since > req.handed_at:
                    why = "landed_during_decode"
                elif unit is None:
                    why = "other"
                else:
                    if ancestors is None:
                        ancestors = self._ancestors(unit)
                    why = self._keep_reason(
                        req,
                        unit,
                        s,
                        False,
                        bool(req.tail_resume),
                        ancestors,
                        req.unit.uid if req.unit is not None else None,
                    )
                    why = why if why in DUP_GEN_EXCLUSIVE_REASONS else "other"
                by[why] += n * self.fa_page_bytes
            if host:
                side, key = (
                    out["inclusive" if req.inclusive else "exclusive"],
                    f"{req.gen[0]}/{req.gen[1]}",
                )
                side[key] = side.get(key, 0) + host * self.fa_page_bytes
        res = {k: dict(sorted(v.items())) for k, v in out.items()}
        res["exclusive_by_reason"] = by
        return res

    def hold_stats(self) -> dict:
        """The hold valve's readout: per generation rank ("instance/rank") the bytes it holds now for the pool (ended
        decodes, not landed), its budget, whether it is over, and p50 / p99 of its held bytes over its last 600
        samples; the wait from a decode's end to its chain's first pull (pull_wait_s, last 4096 chains); the wait of
        a chain no destination had room for, whole, to its first pull's placement (pull_resv_wait_s, last 4096 such
        chains, and the ones waiting now); the pull tasks in flight longer than pull_old_s, per source rank
        (pull_old)."""

        def pct(v, q):
            return round(v[min(len(v) - 1, int(q * len(v)))], 3) if v else None

        ranks = {}
        for key in sorted(self.gen_peers):
            v = sorted(self._held_series.get(key) or ())  # (600 samples at most: 10 minutes at 1 s)
            ranks[f"{key[0]}/{key[1]}"] = {
                "held_bytes": self._held.get(key, 0) * self.fa_page_bytes,
                "budget_bytes": int(self._hold_budget(key)),
                "over": self._hold_over(key),
                "p50": pct(v, 0.5),
                "p99": pct(v, 0.99),
            }
        now, old = self.clock(), {}
        for t in self.tasks.values():
            if t.kind == "pull" and t.state == "pulling" and now - t.at > self.pull_old_s:
                cps = self._pull_reads.get(t.tid) or ()
                key = "/".join(map(str, cps[0].gen)) if cps else "?"
                old[key] = old.get(key, 0) + 1
        waits, resv, moved = (
            sorted(self._pull_waits),
            sorted(self._resv_waits),
            sorted(self._move_release),
        )
        waiting = [now - t0 for t0 in self._resv_wait_t0.values()]
        v = sorted(self._held_total_series)
        total = {
            "held_bytes": self._held_total * self.fa_page_bytes,
            "budget_bytes": int(self._hold_budget_sum()),
            "over": self._hold_global_over(),
            "p50": pct(v, 0.5),
            "p99": pct(v, 0.99),
            "committed_bytes": self._committed(),
            "committed_over": self._hold_committed_over(),
        }
        c = self.counts
        inclusive = c.get("sel_predicted_inclusive_chains", 0) + c.get("sel_inclusive_chains", 0)
        chains = inclusive + c.get("sel_release_chains", 0)
        valve = None
        if self.hold_bind_per_rank:
            for k in [k for k, (t0, _) in self._valve_tasks.items() if now - t0 > 600.0]:
                del self._valve_tasks[k]  # (a write that never landed: failed or timed out)
            for k in [k for k, t0 in self._valve_bind.items() if now - t0 > 600.0]:
                del self._valve_bind[k]  # (a bind that wrote nothing)
            w = sorted(self._valve_write_s)
            valve = {
                "chains": c.get("valve_bind_per_rank_chains", 0),
                "bytes": c.get("valve_bind_per_rank_bytes", 0),
                "ctx_write_bytes": c.get("valve_bind_ctx_write_blocks", 0) * self.fa_page_bytes,
                "ctx_write_s": {"p50": pct(w, 0.5), "p99": pct(w, 0.99), "n": len(w)},
                "dropped_on_hold_cap_bytes": c.get("dropped_on_hold_cap_bytes", 0),
            }
        return {
            "hold": ranks,
            "hold_total": total,
            **({"valve_bind_per_rank": valve} if valve is not None else {}),
            **({"keep_budget": self.kb_stats()} if self._kb_on() else {}),
            "sel_inclusive_share": round(inclusive / chains, 4) if chains else None,
            "pull_wait_s": {"p50": pct(waits, 0.5), "p99": pct(waits, 0.99), "n": len(waits)},
            "gen_move_release_s": {
                "p50": pct(moved, 0.5),
                "p99": pct(moved, 0.99),
                "n": len(moved),
            },
            "pull_resv_wait_s": {
                "p50": pct(resv, 0.5),
                "p99": pct(resv, 0.99),
                "max": pct(resv, 1.0),
                "n": len(resv),
                "waiting": len(waiting),
                "oldest_s": round(max(waiting), 3) if waiting else None,
            },
            "pull_old": dict(sorted(old.items())),
        }

    def dup_gen_held_bytes(self) -> Dict[str, int]:
        """What a generation rank holds for the pool past its decode that the pool owns too, per rank
        ("instance/rank"): the pool-owned blocks (host, or a lender's) on the path of each new end whose request
        decoded to its end and is not done -- the rank keeps that whole chain until the pool released it (a pull
        lands, keep_on_gen holds or drops it, the request is done). dup_gen_inclusive / exclusive count a chain only
        while it decodes. Event-maintained (`_dup_held_*`, O(1) an owner change; `_dup_held_walk` is the slow walk
        check_invariants holds it to)."""
        return {
            f"{k[0]}/{k[1]}": n * self.fa_page_bytes
            for k, n in sorted(self._dup_held_rank.items())
            if n
        }

    def _dup_held_track(self, req: _Req) -> None:
        """`req` decoded to its end and handed off with a new end: from now on that end's pool-owned blocks count
        in dup_gen_held_bytes on its rank (once, O(its path))."""
        u = req.unit
        if (
            u is None
            or not u.live
            or u.uid in self._dup_held
            or req.gen is None
            or u.rid != req.rid
        ):
            return
        key = (str(req.gen[0]), int(req.gen[1]))
        n = sum(s.n for s in u.path if s.owner in POOL_OWNED and self.segs.get(s.key) is s)
        self._dup_held[u.uid] = [key, n]
        self._dup_held_add(key, n)

    def _dup_held_untrack(self, uid: int) -> None:
        """The end `uid` is no chain a rank holds past its decode any more (it went, or its request is done)."""
        got = self._dup_held.pop(uid, None)
        if got is not None:
            self._dup_held_add(got[0], -got[1])

    def _dup_held_add(self, key: Tuple[str, int], n: int) -> None:
        left = self._dup_held_rank.get(key, 0) + n
        if left:
            self._dup_held_rank[key] = left
        else:
            self._dup_held_rank.pop(key, None)

    def _dup_held_owner(self, s: _Seg, delta: int) -> None:
        """Row `s` became pool-owned (+1) or stopped being so (-1, or it leaves the tables): every tracked end on it
        holds s.n pool-owned blocks more / fewer. O(the tracked ends on it)."""
        if not self._dup_held:
            return
        for uid in (
            s.units
            if len(s.units) <= len(self._dup_held)
            else [x for x in self._dup_held if x in s.units]
        ):
            got = self._dup_held.get(uid)
            if got is not None:
                got[1] += delta * s.n
                self._dup_held_add(got[0], delta * s.n)

    def _dup_held_walk(self) -> Dict[str, int]:
        """dup_gen_held_bytes the slow way -- every request's new end walked (the tests' check of the events)."""
        out: Dict[Tuple[str, int], int] = {}
        for req in self.reqs.values():
            u = req.unit
            if (
                not req.handed
                or not req.ended
                or req.gen is None
                or u is None
                or not u.live
                or u.rid != req.rid
            ):
                continue
            key = (str(req.gen[0]), int(req.gen[1]))
            out[key] = out.get(key, 0) + sum(
                s.n for s in u.path if s.owner in POOL_OWNED and self.segs.get(s.key) is s
            )
        return {f"{k[0]}/{k[1]}": n * self.fa_page_bytes for k, n in sorted(out.items()) if n}

    def dup_gen_gen_bytes(self) -> Dict[str, int]:
        """Blocks a decoding rank holds (its whole chain, from its hand-off to its gen_end) that another generation
        rank owns -- that rank's own copy, not landed yet --, per holding rank ("instance/rank")."""
        return self._drain(self._dup_gen_gen_walk())

    def _dup_gen_gen_walk(self):
        out: Dict[str, int] = {}
        for i, req in enumerate(list(self.reqs.values())):
            if i % self._slice_reqs == self._slice_reqs - 1:
                yield
            if self.reqs.get(req.rid) is not req or not req.handed or req.ended or req.gen is None:
                continue
            mine = (str(req.gen[0]), int(req.gen[1]))
            n = 0
            for s, k in self._walk(req.chain, req.n):
                owner = (
                    (
                        s.gencopy.gen
                        if s.gencopy is not None
                        else (str(s.gen[0]), int(s.gen[1]))
                        if s.gen
                        else None
                    )
                    if s.owner == GEN
                    else None
                )
                if owner is not None and tuple(owner) != mine:
                    n += min(k, s.n)
            if n:
                key = f"{mine[0]}/{mine[1]}"
                out[key] = out.get(key, 0) + n * self.fa_page_bytes
        return dict(sorted(out.items()))

    def dup_old_end_win_bytes(self) -> Dict[str, int]:
        """The host windows of ends a registered successor continues while that successor still lands (each goes once
        it landed whole, I13): bytes and ends."""
        return self._drain(self._dup_old_end_win_walk())

    def _dup_old_end_win_walk(self):
        olds = set()
        for i, v in enumerate(list(self.units.values())):
            if i % self._slice_rows == self._slice_rows - 1:
                yield
            if v.live and v.pending and v.source is not None and v.source.live:
                olds.add(v.source.uid)
        held = [
            self.units[uid]
            for uid in olds
            if uid in self.units and self.units[uid].win.host is not None
        ]
        return {
            "bytes": sum(u.win.pages for u in held) * self.win_grains * GRAIN_BYTES,
            "ends": len(held),
        }

    def dup_ctx_inflight_bytes(self) -> Dict[str, Any]:
        """Host-owned blocks a request's binds served (its loaded prefix) and the host window of the end it resumed,
        while the request is not handed off: its context rank holds them too. Per context rank, `total` with a
        block or window two requests loaded counted once, and `by_reason` (the same once-counted bytes): why each is
        still on the host -- the window (`win`: load-is-move moves no window), or the segment's KEEP_REASONS
        (`_keep_reason`: `moving` until the request's `moved`, else why it never moves)."""
        return self._drain(self._dup_ctx_walk())

    def _dup_ctx_walk(self):
        out: Dict[str, Any] = {}
        fa: Dict[
            int, Tuple[int, str]
        ] = {}  # id(segment) -> (the most of it any request loaded, why it stays)
        wins: Dict[int, int] = {}  # id(unit) -> its window's bytes
        win_bytes = self.win_grains * GRAIN_BYTES
        for i, req in enumerate(list(self.reqs.values())):
            if i % self._slice_reqs == self._slice_reqs - 1:
                yield
            if self.reqs.get(req.rid) is not req or req.handed or req.dead or not req.granted:
                continue
            n = 0
            unit = req.resume
            for s, k in self._walk(req.chain, min(req.granted, req.n)):
                if s.owner == HOST and s.state == OWNED:
                    n += k * self.fa_page_bytes
                    why = self._keep_reason(
                        req, unit, s, bool(req.inclusive), bool(req.tail_resume)
                    )
                    if k > fa.get(id(s), (0, ""))[0]:
                        fa[id(s)] = (k, why)
            if unit is not None and unit.live and unit.win.host is not None:
                n += unit.win.pages * win_bytes
                wins[unit.uid] = unit.win.pages * win_bytes
            if n:
                out[str(req.peer)] = out.get(str(req.peer), 0) + n
        out = dict(sorted(out.items()))
        out["total"] = sum(k for k, _ in fa.values()) * self.fa_page_bytes + sum(wins.values())
        by = dict.fromkeys(KEEP_REASONS + ("win",), 0)
        for k, why in fa.values():
            by[why] += k * self.fa_page_bytes
        by["win"] = sum(wins.values())
        out["by_reason"] = by
        return out

    @staticmethod
    def _ancestors(unit: Optional[_Unit]) -> set:
        """The uids of `unit`'s predecessors on its chain (its parents up; 4096 at most)."""
        ancestors, p = set(), unit.parent if unit is not None else None
        while p is not None and len(ancestors) < 4096:
            ancestors.add(p.uid)
            p = p.parent
        return ancestors

    def _keep_reason(
        self,
        req: _Req,
        unit: Optional[_Unit],
        s: _Seg,
        inclusive: bool,
        tail_bind: bool,
        ancestors: Optional[set] = None,
        mine: Optional[int] = None,
    ) -> str:
        """Why a host segment a request's bind read is not (yet) moved by load-is-move -- KEEP_REASONS: `moving` (this
        request moves it, at its `moved`: once its verdict is good and its first pass ran), `copy_mode`,
        `inclusive` (selective exclusivity kept the chain on the host), `tail_bind` (a resume inside a deeper end's
        rewind tail never moves), `moving_other` (another request moves it), `ancestor` (its other users are all the
        continued end's own predecessors -- ends its successor supersedes once it landed whole), `shared` (another
        end off this chain uses it too), `private` (none of those: it should have moved)."""
        if s.move_by == req.rid:
            return "moving"
        if req.mode == "copy":
            return "copy_mode"
        if inclusive:
            return "inclusive"
        if tail_bind:
            return "tail_bind"
        if s.move_by is not None:
            return "moving_other"
        others = (
            s.units
            - ({unit.uid} if unit is not None else set())
            - ({mine} if mine is not None else set())
        )
        if not others:  # (`mine`: the request's own new end, once it handed off)
            return "private"
        if ancestors is None:  # (`ancestors`: the caller's, once per request)
            ancestors = self._ancestors(unit)
        return "ancestor" if others <= ancestors else "shared"

    def read_rates(self) -> dict:
        """Bytes per second granted to readers since the last call, per machine and per forwarding card."""
        now = self.clock()
        t0, before = self._rates_at
        dt = max(now - t0, 1e-9)
        out = {k: round((v - before.get(k, 0)) / dt) for k, v in sorted(self._read_bytes.items())}
        self._rates_at = (now, dict(self._read_bytes))
        return out

    # ---- units, ages, eviction ----

    def _touch(
        self, u: _Unit, now: float, force: bool = False, reused: bool = False, client: bool = False
    ) -> None:
        """A real use of `u` (I6) -- its age is its last touch: registration (the hand-off), a part landing, a
        lookup, a bind and its load_done, its decode's end (in one run 39 % of LRU victims had landed < 30 s before).
        `reused` (a bind resumes it): counted if it was demoted (demoted_reused). `client` (a lookup, bind, load_done
        or its decode's end, not a landing): its age by the client's clock (the stats' evict_end_*: e.g. a target of
        every arena's p10 >= 305 s by the decode-end clock), registration's too."""
        if (
            reused
            and getattr(u, "order", None) is not None
            and u.order < u.last_use
            and not self._demoted(u)
        ):
            self._count("demoted_reused")
        if client or force:
            u.client = now
        if "I6" in self.ablate and not force:
            return
        u.last_use = now
        if (
            force or reused or not client
        ):  # (its own use: not a lookup or a gen_end passing through it, `evict_inner`)
            u.hit = now
        u.seq = next(self._hseq)
        self._push(u)

    def _push(self, u: _Unit, arena: Optional[GrainArena] = None) -> None:
        """`u` into the age heap of every arena it has grains in -- of `arena` alone where a part of it just landed --
        under its current use (older entries of it are stale). The heaps are rebuilt without stale entries when
        they hold twice what they did after the last rebuild."""
        if arena is not None:
            keys = {arena.key}
        else:
            keys = {x.host.arena.key for x in u.path if x.host is not None}
            if u.win.host is not None:
                keys.add(u.win.host.arena.key)
        u.order = self._order(u)
        # equal ages (a lookup touches every end of a chain at once; exclusive mode writes one whole): its tail first
        item = (u.order, 0 if "I17" in self.ablate else -u.end, u.seq, u.uid)
        for k in keys:
            heapq.heappush(self._heaps.setdefault(k, []), item)
        self._entries += len(keys)
        if self._pushed is not None:
            self._pushed |= keys
        if self._entries > self._entries_cap:
            n = 0
            for k, heap in self._heaps.items():
                live = [x for x in heap if x[3] in self.units and self.units[x[3]].seq == x[2]]
                heapq.heapify(live)
                self._heaps[k] = live
                n += len(live)
            self._entries, self._entries_cap = n, 2 * n + 64

    def _small(self, u: _Unit) -> bool:
        """Small-end demotion (mainline's evictor): a leaf end shallower than demote_small_tokens -- or a stranded or
        early-demoted one (the LRU's as a leaf: its order as a leaf's, `_order`)."""
        return (
            self.demote_small_tokens > 0
            and self.demote_small_s > 0
            and self.tokens_per_block > 0
            and (not u.kids or self._evict_stranded(u) or self._demoted(u))
            and u.end * self.tokens_per_block < self.demote_small_tokens
        )

    def _own(self, u: _Unit) -> List[_Seg]:
        return [s for s in u.path if len(s.units) == 1 and u.uid in s.units]

    def _evictable(self, u: _Unit) -> bool:
        """A whole leaf unit (I17: nothing registered descends from it on its chain) -- or a stranded one
        (`evict_stranded`: its rows stay with the end below, its window goes) -- nobody reads and nothing lands
        into. With victim pages, a part a lender holds is no obstacle unless a grant reads it: evicting the unit gives
        those pages back."""
        if (
            not u.live
            or (
                u.kids
                and "I17" not in self.ablate
                and not self._evict_stranded(u)
                and not self._demoted(u)
                and u.superseded is None
                and not self._inner(u)
            )
            or (u.pending and not self._inner(u))
        ):
            return False
        if u.win.host is None:
            if (
                self.victims is None
                or self.victims.held(u.win.key) is None
                or self.victims.reading(u.win.key)
            ):
                return False
        elif u.win.host.readers:
            return False
        for s in self._own(u):
            if s.owner == VICTIM and self.victims is not None:
                if self.victims.reading(s.key):
                    return False
                continue
            if s.host is None or s.host.readers or s.move_by is not None or s.state != OWNED:
                return False
        return True

    def _touches(self, u: _Unit, arena: GrainArena) -> bool:
        return (u.win.host is not None and u.win.host.arena is arena) or any(
            s.host is not None and s.host.arena is arena for s in self._own(u)
        )

    def _heap_top(self, arena: GrainArena, superseded: bool = True) -> Optional[_Unit]:
        """The oldest whole leaf unit with grains in `arena` that nobody reads and nothing lands into (I7, I17), or
        None. It stays in the heap (stale entries go: a unit voided, or touched since). keep_superseded: a superseded
        end kept there first (`_superseded_top`) -- but with `superseded` False, the oldest live end."""
        if (
            self._sup and superseded
        ):  # (keep_superseded: a superseded end kept goes before any live end)
            sup = self._superseded_top(arena)
            if sup is not None:
                return sup
        heap = self._heaps.get(arena.key)
        skipped = []
        found = None
        while heap:
            item = heapq.heappop(heap)
            u = self.units.get(item[3])
            if (
                u is None or u.seq != item[2] or u.superseded is not None
            ):  # (a superseded end kept, touched by a
                self._entries -= 1  # lookup since: `_sup` holds it, never the LRU)
                continue
            if (
                u.kids
                and "I17" not in self.ablate
                and not self._evict_stranded(u)
                and not self._demoted(u)
                and not self._inner(u)
            ) or (u.pending and not self._inner(u)):
                self._entries -= (
                    1  # not a leaf, or still landing: its next touch, landing or last kid's going
                )
                continue  # pushes it again (else every scan would pop it and push it back)
            if (u.win.host is not None and u.win.host.arena is arena) or any(
                x.host is not None and x.host.arena is arena for x in u.path
            ):
                skipped.append(item)  # (the one found, or not now: it may be later)
                if self._evictable(u) and self._touches(u, arena):
                    found = u
                    break
            else:
                self._entries -= (
                    1  # nothing of it is here any more (a landing here pushes it again)
                )
        for item in skipped:
            heapq.heappush(heap, item)
        return found

    def _evictable_grains(self, arena: GrainArena) -> int:
        """The grains of `arena` evictions could free now (whole leaf units nobody reads: their window and own rows
        there) -- the measure the tests check I41 by (record_events)."""
        n = 0
        for u in self.units.values():
            if self._evictable(u):
                hosts = [u.win.host] + [s.host for s in self._own(u)]
                n += sum(
                    k for h in hosts if h is not None and h.arena is arena for _, _, k in h.runs
                )
        return n

    def _evict_one(
        self,
        arena: GrainArena,
        cands: Sequence[Tuple[GrainArena, float]] = (),
        unit: Optional[_Unit] = None,
    ) -> bool:
        """`unit`, else the oldest whole leaf unit with grains in `arena` that nobody reads and nothing lands into,
        goes (I7, I17), its window with its FA (I18): nothing of an end is ever stranded. `cands`: the arenas the
        allocation could use (the evict event's alternatives)."""
        if "I7" in self.ablate:
            return self._evict_object(arena)
        found = unit if unit is not None else self._heap_top(arena)
        if found is None:
            return False
        if "I18" in self.ablate:  # the window on its own age: the end's FA stays behind
            self._count("evicted_windows_alone")
            self._drop_win(found.win)
            return True
        self._evict(found, "local", arena.machine, arena, [a for a, _ in cands])
        return True

    def _evict(
        self,
        u: _Unit,
        how: str,
        machine: str,
        arena: Optional[GrainArena] = None,
        among: Sequence[GrainArena] = (),
    ) -> None:
        own = self._own(u)
        grains = sum(n for _, _, n in (u.win.host.runs if u.win.host is not None else ())) + sum(
            n for s in own if s.host is not None for _, _, n in s.host.runs
        )
        if (
            self.record_events
        ):  # the alternatives: what was evictable in any arena the allocation could use
            arenas = list(among) or ([arena] if arena is not None else [])
            alts = [
                x
                for x in self.units.values()
                if x is not u
                and self._evictable(x)
                and (not arenas or any(self._touches(x, a) for a in arenas))
            ]
            self._event(
                "evict",
                key=u.key,
                end=u.end,
                how=how,
                machine=machine,
                last_use=u.last_use,
                uid=u.uid,
                alts=[x.key for x in alts],
                removed=[s.key for s in own],
                rows=own,
                stranded=self._stranded(u),
                demoted=self._demoted(u),
                superseded=u.superseded is not None,
                alts_superseded=[x.key for x in alts if x.superseded is not None],
                arena=list(arena.key) if arena is not None else None,
                among=len(arenas),
            )
        if (
            u.superseded is not None
        ):  # (a superseded end kept: the room it took goes back, never an LRU eviction)
            self._count("superseded_evicted")
            self._count("superseded_evicted_grains", grains)
            self._void(u, "superseded")
            return
        self._count(f"evicted_{how}")
        self._count("evicted_grains", grains)
        if (
            self.evict_inner and u.kids
        ):  # (`evict_inner`: an inner end's window alone; a branch point's too)
            self._count("evicted_inner")
            self._count("evicted_inner_grains", grains)
            if len(u.kids) > 1:
                self._count("evicted_inner_branch")
            if u.succ:  # (latest_only: I13's predecessor, its successor not landed whole)
                self._count("evicted_inner_pred")
        elif (
            self.evict_inner == "value" and arena is not None
        ):  # (a leaf: its d per GiB, d_ref's sample)
            self._leaf_density.setdefault(arena.key, deque(maxlen=1024)).append(
                self._inner_density(u, True)
            )
        demoted = (
            u.order < u.last_use
        )  # (either demotion: its real age below stays its age, never evicted_young)
        if self._demoted(u):
            self._count(
                "evicted_demoted_pred"
            )  # an early-demoted predecessor (its successor has not landed whole)
        elif demoted:
            self._count("evicted_demoted")  # a small end
        if (
            "I17" in self.ablate
        ):  # regardless of what descends from it: its whole path goes, the chain's head too
            for x in u.path:
                if self.segs.get(x.key) is x and x.owner == HOST:
                    self._drop_seg(x, "evicted")
        age = self.clock() - u.last_use
        self._evict_ages.append(age)
        self._evict_hist[bisect.bisect_right(EVICT_AGE_EDGES, age)] += 1
        if (
            arena is not None
        ):  # every arena the eviction frees grains in (its window's, its own rows'): the age of
            end_age = self.clock() - getattr(
                u, "client", u.last_use
            )  # (... and by the client's clock)
            for key in {
                h.arena.key for h in [u.win.host] + [s.host for s in own] if h is not None
            } | {arena.key}:
                self._evict_age_by.setdefault(key, deque(maxlen=4096)).append(
                    age
                )  # what leaves that arena
                self._evict_end_by.setdefault(key, deque(maxlen=4096)).append(end_age)
        if age < self.min_age_s and not demoted:
            self._count("evicted_young")
        self._void(u, "evicted")

    def _evict_object(self, arena: Optional[GrainArena]) -> bool:
        """I7 ablated: the oldest object nobody reads goes alone, like a key-by-key LRU (holes in its units)."""
        best, best_t = None, None
        for s in self.segs.values():
            h = s.host
            if (
                h is not None
                and not h.readers
                and s.move_by is None
                and (arena is None or h.arena is arena)
            ):
                if best is None or s.last_use < best_t:
                    best, best_t = s, s.last_use
        for u in self.units.values():
            h = u.win.host
            if (
                h is not None
                and not h.readers
                and u.win.state == OWNED
                and (arena is None or h.arena is arena)
            ):
                if best is None or u.win.last_use < best_t:
                    best, best_t = u.win, u.win.last_use
        if best is None:
            return False
        self._count("evicted_objects")
        if isinstance(best, _Seg):
            self.segs.pop(best.key, None)
        self._let_go(best.host)  # its unit stays listed, with a hole
        best.host = None
        best.state = LEAVING
        return True

    def _void(self, u: _Unit, cause: str) -> None:
        """The whole unit goes: its window and the segments only it uses (I13). Every end but a superseded one is a
        lost resume point; its blocks' miss reason is the cause's (`MISS_REASONS`)."""
        if not u.live:
            return
        u.live = False
        if self._dup_held:
            self._dup_held_untrack(u.uid)
        kept = u.superseded is not None
        if kept:
            self._unsupersede(u)
        self.units.pop(u.uid, None)
        if (
            u.source is not None
        ):  # it never completed: one end fewer continues its source (the pointer stays: the
            u.source.succ -= (
                1  # walk up the line of an end that continued this one passes through it, I51)
            )
        early_key = u.early_key if u.early is not None and cause != "superseded" else None
        if early_key is not None and (
            "I53" in self.ablate or (self.early_supersede and not self._live_end(early_key))
        ):  # it superseded the end it continued at once (early_supersede: on purpose -- unless
            #                  that end stays, an anchor or a tenant kept), and goes
            self._count(
                "superseded_early_lost"
            )  # before it landed whole: neither end is there to resume at
            self._count("superseded_early_lost_blocks", u.early)
        if self.by_end.get(u.key) is u:
            del self.by_end[u.key]
        self._remember(self._gone_end, u.key, self._bucket(cause), self.gone_keep)
        if cause != "superseded":
            self._count("lost_resume_points")
        self._drop_win(u.win)
        u.win.unit = None  # (no cycle: a dead unit and its window go by reference counting, never by a GC pass)
        for s in u.path:
            s.units.discard(u.uid)
            if not s.units and self.segs.get(s.key) is s:
                self._drop_seg(s, cause)
            elif (
                self._sup_of and len(s.units) == 1 and s.host is not None
            ):  # (keep_superseded: a row only a kept
                self._sup_own(
                    next(iter(s.units)), s.host
                )  # end uses now is its room too, and in its arena's list)
        parent = u.parent if u.parent is not None and u.parent.live else None
        if parent is not None:
            parent.kids.discard(u.uid)
            if (
                parent.superseded is u and not kept and cause != "superseded"
            ):  # (keep_superseded: the end that
                self._unsupersede(
                    parent
                )  # superseded it is lost -- its line ends there again, a live end in the
                self._reorder(parent)  # LRU at its own age)
                self._count("superseded_restored")
            if (
                not parent.kids and not u.kids
            ):  # a leaf again: evictable (`_heap_top` dropped it while it was not)
                (self._reorder if self.evict_inner else self._push)(
                    parent
                )  # (evict_inner: its inner entries stale)
        for kid in list(u.kids):
            k = self.units.get(kid)
            if k is not None:
                k.parent = parent
                if parent is not None:
                    parent.kids.add(kid)
                    parent.forked |= len(parent.kids) > 1
        u.kids = set()
        if early_key is not None:
            self._restore(u)
        if parent is not None:
            self._strand_check(parent)
        if u.source is not None:
            self._strand_check(u.source)
        if cause != "evicted":
            self._event(
                "void",
                key=u.key,
                end=u.end,
                cause=cause,
                rid=u.rid,
                uid=u.uid,
                by=self._by,
                early_key=early_key,
            )
            self._count(f"void_{cause}")

    @staticmethod
    def _bucket(cause: str) -> str:
        """The miss reason of a lost row or end. Void causes: `tail_*` the unit's not-yet-landed part was lost
        (its landing failed, timed out, or its request was lost), `win_*` its window, `evicted` / `room` the pool
        made room, `superseded` its successor landed, `verify` / `tail_verify` / `unverified` a load failed its
        check, `sig` / `sig_conflict` / `unused` its new blocks could not be registered."""
        if cause in ("evicted", "room", "victim_lost", "victim_replaced"):
            return "pool_eviction"
        if cause == "superseded":
            return "stale_delete"
        if "win" in cause:
            return "window_loss"
        if "verify" in cause:
            return "failed_load"
        if cause == "tail_sig_timeout":
            return "other_unsigned"
        if cause.startswith("tail_"):
            return "not_landed"
        return "other"

    @staticmethod
    def _remember(d: "OrderedDict", key, value, keep: int) -> None:
        """`key` -> `value` as `d`'s newest entry, its oldest dropped past `keep` -- in O(1). (A plain dict finds its
        first key by a scan over the deleted slots in front of it, under this churn about half its size: at 65,536
        ~12 us an entry on x86, and a bind whose context write evicts drops ~140 rows (in a simulation) -- most of
        such a bind's time.)"""
        d.pop(key, None)
        d[key] = value
        if len(d) > keep:
            d.popitem(last=False)

    def _drop_win(self, w: Optional[_Win]) -> None:
        if w is None or w.state == LEAVING:
            return
        w.state = LEAVING
        if self.victims is not None:
            self.victims.drop(
                w
            )  # a lent window goes back to its lender (this window: not another of its key)
        if w.task is not None:
            self._drop_part(w.task, w)
        self._let_go(w.host)
        w.host = None

    def _drop_seg(self, s: _Seg, why: str = "", tid: int = 0) -> None:
        """`s` leaves the tables (`why`: its miss reason's cause, remembered for the lookups that will miss it)."""
        if (
            self.gen_writeback == "pull_lazy"
            and s.owner == GEN
            and s.rid is not None
            and self.segs.get(s.key) is s
        ):
            q = self.reqs.get(s.rid)
            if q is not None and q.ended and self._pull_only(s, held=True, unsigned=True):
                self._event(
                    "lazy_drop", rid=s.rid, start=s.start, n=s.n, cause=why
                )  # a held chain's: the world
                #                                                                       checks why
        if s.owner == GEN and s.state != LEAVING:
            self._backlog_add(s, -s.n)
        if s.owner == CTX and s.task is None and s.move_by is not None and s.state != LEAVING:
            self._move_bytes -= (
                s.n * self.fa_page_bytes
            )  # a load-is-move segment's one copy is given up
        if self.segs.get(s.key) is s:
            if s.owner in POOL_OWNED:
                self._dup_held_owner(s, -1)
            del self.segs[s.key]
            if why:
                self._remember(self._gone, s.key, (self._bucket(why), s.n), self.gone_keep)
        s.state = LEAVING
        t = s.task
        if t is not None:
            self._drop_part(t, s)
        if s.bridge is not None:  # its old rank's copy goes with it
            self._end_bridge(s, "lost")
        if s.owner == GEN and s.rid is not None:
            if (
                t is not None
                and t.kind == "pre"
                and t.state == "planned"
                and self.tasks.get(t.tid) is t
                and not tid
            ):
                tid = self._unplan(t)
            self._release(
                s, tid, False, "lost"
            )  # the pool gave these blocks up: release them (once nobody reads)
        if s.owner == VICTIM and self.victims is not None:
            self.victims.drop(s)  # its lent pages go back to the lender
        self._let_go(s.host)
        s.host = None

    def _unplan(self, t: _Task) -> int:
        """I20: a segment left its rank's planned pre-copy `t` before the rank reported it copied. `t` is named to
        the rank, so that it retires `t` and drains it: its other parts leave it too (planned again), their retry
        rows naming `t` first (the rank asks again); the dropped segment's row names `t` itself only when no such row
        does (a rank honours the first row about a task). `t` is retired here at once, its grains quarantined to its
        writer until that drain -- or `copied`, if the rank reported it first. Returns the tid of the dropped
        segment's row."""
        if "I20" in self.ablate:
            return 0
        named = False
        for o, _ in list(t.parts):
            if self._current(t, o):
                self._drop_part(t, o)
                self._note(t.rid, t.tid, o.start, o.n, False, True)
                self._repull(o)
                named = True
        self._retire(
            t
        )  # nothing of it is planned any more: its grains wait for the writer's drain (or copied)
        for _, h in t.parts:
            self._quarantine(h, t.writer, t.rid, why="unplanned")
        for h in t.dropped:
            self._quarantine(h, t.writer, t.rid, why="unplanned")
        self._count("unplanned_tasks")
        return 0 if named else t.tid

    def _drained(self, t: _Task) -> None:
        """I20: its generation rank drained a planned pre-copy it never reported copied (it retired it on a row naming
        it, or forgot it with its request): nothing writes its grains any more -- they are free, its current parts
        planned again."""
        self._count("drained_planned")
        self._retire(t)
        for o, h in t.parts:
            if self._current(t, o):
                o.task = None
                self._repull(o)
            self._landed_io(h)
            self._let_go(h)
        for h in t.dropped:
            self._landed_io(h)

    def _drop_part(self, t: _Task, obj) -> None:
        """`obj` left task `t` before its report: its grains wait for the writer's copy or the check to end."""
        for i, (o, h) in enumerate(t.parts):
            if o is obj:
                del t.parts[i]
                t.dropped.append(h)
                h.obj = None
                if h.state not in (G_FREE, G_QUARANTINED):
                    h.state = G_RELEASED
                    self._code(h)
                break
        obj.task = None

    def _lose(self, s: _Seg, cause: str, tid: int = 0) -> None:
        """`s` has no valid copy any more: every unit that uses it is void (I13). A segment that never landed is its
        units' tail: the cause is `tail_<cause>`."""
        if s.owner != HOST:
            cause = f"tail_{cause}"
        if "I13" in self.ablate:
            self._count(f"lost_{cause}")
            self._drop_seg(s, cause, tid)  # its units keep standing, with a hole
            return
        if self.segs.get(s.key) is s:
            self._drop_seg(
                s, cause, tid
            )  # first: the release note carries the task that gave the blocks up
        for uid in list(s.units):
            u = self.units.get(uid)
            if u is not None:
                self._void(u, cause)

    def _set_owned(self, s: _Seg) -> None:
        if s.bridge is not None:  # landed: readable from the host, the old rank's copy goes
            self._end_bridge(s, "replaced")
        if s.state != OWNED:
            s.state = OWNED
            done, more = [], []
            for uid in s.units:
                u = self.units.get(uid)
                if u is not None:
                    u.pending -= 1
                    (done if u.pending == 0 else more).append(u)
            # ancestors first (I51): an end and its successor completing on this landing, the successor first would
            # delete the end it continued before that one could supersede the end it continued in turn
            done.sort(key=lambda u: (-u.end if "I51" in self.ablate else u.end, u.uid))
            for u in done:  # completing one may delete its predecessor, which uses this segment too
                if u.live:
                    self._complete(u)
            for u in (
                more
            ):  # landed here, the rest gen-held and signed: maybe readable whole now (early_demote)
                if u.live:
                    self._early(u)

    def _set_landing(self, s: _Seg) -> None:
        if s.state == OWNED:
            s.state = LANDING
            for uid in s.units:
                u = self.units.get(uid)
                if u is not None:
                    u.pending += 1
                    self._landing[uid] = u

    def _complete(self, u: _Unit) -> None:
        """Every part of `u` is owned by the host: the end it continued may go now (I13). Evictable from now on: back
        into its arenas' heaps (`_heap_top` dropped it while it was landing), whatever its age."""
        self._push(u)
        u.early = u.early_key = None
        self._succeed(u)

    def _early(self, u: Optional[_Unit]) -> None:
        """`early_demote`: `u`, still landing, is readable whole now -- the ends of its line (the one it continued,
        and on while those never completed: I51's walk, up to a branch point) are demoted: kept, window and rows,
        but the LRU's at their own age less demote_predecessor_s (`_order`), however many ends hang from them. Its
        landing supersedes them (I13); its loss before that restores them (`_void`, early_restored). I53 ablated:
        they go at once (a loss of `u` leaves neither)."""
        if (
            u is None
            or not (self.early_demote or self.early_supersede)
            or not u.live
            or u.source is None
            or not u.pending
            or u.early is not None
            or not self._readable_whole(u)
        ):
            return
        if (
            "I53" in self.ablate or self.early_supersede
        ):  # (early_supersede: the retire now, on purpose -- its
            self._retire_early(
                u
            )  # loss before landing whole counted superseded_early_lost in `_void`)
            return
        u.early, u.early_key = u.source.end, u.source.key
        rows = self._rows_now(u) if self.record_events else None
        src = u.source
        while src is not None:
            if src.live and src is not u:
                if src.kids - {u.uid}:
                    return  # a branch point other ends hang from: as it is
                src.demoted = u
                self._count("early_demoted")
                self._event(
                    "demote",
                    key=src.key,
                    end=src.end,
                    by=u.key,
                    by_end=u.end,
                    by_uid=u.uid,
                    by_rows=rows,
                )
                self._reorder(src)  # (the LRU's now, first in line)
            src = src.source

    def _retire_early(self, u: _Unit) -> None:
        """`u`, still landing, retires the end it continued now (early_supersede: readable whole, or at its hand-off
        in mode "handoff"; I53 ablated): as at its landing (`_succeed`), `u.early` / `early_key` naming that end so
        a loss of `u` before it landed whole counts (superseded_early_lost), and every end the retire voids
        remembered (`_early_gone`: a later bind that misses it counts superseded_early_fork)."""
        u.early, u.early_key = u.source.end, u.source.key
        self._count("superseded_early")
        if self.early_supersede == "handoff":
            self._count("superseded_handoff")
        self._by_early = True
        try:
            self._succeed(u)
        finally:
            self._by_early = False

    def _reorder(self, u: _Unit) -> None:
        """`u`'s order changed with its age unchanged (demoted, restored): its heap entries under the old order are
        stale from now on (a new seq), the new one goes in."""
        u.seq = next(self._hseq)
        self._push(u)

    def _demoted(self, u: _Unit) -> bool:
        """`u` is an early-demoted predecessor (`early_demote`): the end that demoted it lives, not landed whole."""
        return u.demoted is not None and u.demoted.live

    def _order(self, u: _Unit) -> float:
        """`u`'s place in the pool's LRU: its last use, less demote_small_s if a small end (mainline's evictor), less
        demote_predecessor_s if an early-demoted predecessor -- the one order both demotions feed (its real age
        stays its age everywhere else: eviction ages, evicted_young)."""
        if self.evict_inner == "latest_only" and u.kids and u.superseded is None:
            return (
                u.hit - DISCARDABLE_FIRST_S
            )  # (discardable: before every normal end, by its own use)
        if (
            self.evict_inner
            and u.kids
            and u.succ == 0
            and u.superseded is None
            and not self._demoted(u)
        ):
            return u.hit - (
                self._inner_shift(u) if self.evict_inner == "value" else 0.0
            )  # (`evict_inner`)
        return (
            u.last_use
            - (self.demote_small_s if self._small(u) else 0.0)
            - (self.demote_predecessor_s if self._demoted(u) else 0.0)
        )

    def _restore(self, u: _Unit) -> None:
        """`u` goes before it landed whole: the ends it demoted are ends as before (early_restored) -- the next turn
        resumes at the one it continued."""
        x = u.source
        while x is not None:
            if x.live and x.demoted is u:
                x.demoted = None
                self._count("early_restored")
                self._event("restore", key=x.key, end=x.end, uid=x.uid)
                self._reorder(x)  # (its order as before; `_heap_top` drops it if it is no leaf)
            x = x.source

    def demoted_stats(self) -> dict:
        """The early-demoted predecessors now: units, their windows' bytes, the bytes of rows only they hold."""
        units = [u for u in self.units.values() if self._demoted(u)]
        win = sum(
            u.win.pages * self.win_grains * GRAIN_BYTES for u in units if u.win.host is not None
        )
        rows = sum(
            s.n * self.fa_page_bytes
            for u in units
            for s in u.path
            if s.owner == HOST
            and all(
                self.units[x].live and self._demoted(self.units[x])
                for x in s.units
                if x in self.units
            )
        )
        return {
            "demoted_pred_units": len(units),
            "demoted_pred_win_bytes": win,
            "demoted_pred_row_bytes": rows,
        }

    def _readable_now(self, s: _Seg) -> None:
        """`s` became readable (its last sig, its gen pages): the ends on it may be readable whole now."""
        if self.early_demote or self.early_supersede:
            for uid in list(s.units):
                self._early(self.units.get(uid))

    def _rows_now(self, u: _Unit) -> dict:
        """`u` as a reader would find it now (the supersede event's, record_events): its window's state and each row
        (start, n, owner, state, signed, its gen copy (rank, generation, first, pages, rid) while live)."""
        rows = []
        for s in u.path:
            cp = s.gencopy
            rows.append(
                (
                    s.start,
                    s.n,
                    s.owner,
                    s.state,
                    s.full(),
                    (int(cp.gen[1]), cp.generation, cp.first, list(cp.pages), cp.rid)
                    if cp is not None and cp.live
                    else None,
                )
            )
        return {"win": u.win.state, "rows": rows}

    def _readable_whole(self, u: _Unit) -> bool:
        """`u`'s window landed and each of its rows landed or is gen-held, its pages named, every block signed
        (`_gen_readable` ready): a next turn reads all of it where it is."""
        return u.win.state == OWNED and all(
            s.state == OWNED or self._gen_readable(s) == "ready" for s in u.path
        )

    def _succeed(self, u: _Unit) -> None:
        """`u` landed whole (I53 ablated: or readable whole): the end it continued goes (I13, I51)."""
        src, u.source = u.source, None
        if src is not None:
            src.succ -= 1
            if (
                self.record_events
            ):  # the line the world checks I51 by: the ends it continued up to one that completed,
                line, x = (
                    [],
                    src,
                )  # each with whether ends off the line hang from it now (a branch point)
                while x is not None:
                    line.append(x)
                    x = x.source
                on = {u.uid} | {x.uid for x in line}
                self._event(
                    "complete",
                    uid=u.uid,
                    end=u.end,
                    line=[(x.uid, bool(x.kids - on)) for x in line],
                )
            self._supersede(src, u)
            self._strand_check(src)  # (a branch point it stays: maybe stranded now)

    def _supersede(self, src: _Unit, by: _Unit) -> None:
        """`by` landed whole: the end it continued goes (I13). While that end never completed itself (`source` still
        set: it died before, or goes here before its own completion ran), so does the end it continued, up the line
        (I51) -- else that one would stay neither superseded nor a leaf, pinned under `by`. A branch point (other ends
        hang from it) stays and ends the walk. The one hook every supersede goes through: event `supersede` {key, end,
        by, by_end, by_pending}, count `superseded`, then the end is voided (`superseded`)."""
        while src is not None:
            up = src.source
            if (
                src.live and src is not by and src.superseded is None
            ):  # (one kept superseded already: up the line)
                if src.kids - {by.uid}:
                    if (
                        src.demoted is by
                    ):  # (one hangs from it since it was demoted: a branch point, an end again)
                        src.demoted = None
                        self._event("restore", key=src.key, end=src.end, uid=src.uid)
                        self._reorder(src)
                    return  # a branch point other ends hang from
                if (
                    self._keeps_anchors() and src.anchor
                ):  # a first prompt's end: never superseded, an LRU end (stranded
                    src.anchor = 2  # under `by` from now on: evict_stranded takes its window at its own age -- an
                    src.demoted = None  # early demotion by `by` ends with it)
                    self._count("anchor_kept")
                    self._event(
                        "anchor_kept",
                        key=src.key,
                        end=src.end,
                        uid=src.uid,
                        by=by.key,
                        by_end=by.end,
                    )
                    self._reorder(src)
                else:
                    self._event(
                        "supersede",
                        key=src.key,
                        end=src.end,
                        by=by.key,
                        by_end=by.end,
                        by_pending=by.pending,
                        by_uid=by.uid,
                        by_rows=self._rows_now(by) if self.record_events and by.pending else None,
                    )
                    self._count("superseded")
                    if (
                        self.keep_superseded
                        and src.win.host is not None
                        and src.win.state == OWNED
                        and not src.pending
                    ):
                        self._keep_superseded(
                            src, by
                        )  # (the pool's lowest-priority unit from now on)
                    else:  # (off; on, an end not landed whole or whose window a lender holds: no room of its own)
                        self._void(src, "superseded")
                        if (
                            self._by_early
                        ):  # (retired before `by` landed whole: a bind missing it counts)
                            self._remember(self._early_gone, src.key, src.end, self.gone_keep)
            if "I51" in self.ablate:
                return
            src = up

    def _live_end(self, key) -> bool:
        """An end registered under `key` lives (a kept anchor or tenant included)."""
        x = self.by_end.get(key)
        return x is not None and x.live

    def _keeps_anchors(self) -> bool:
        """keep_anchor, None: as keep_superseded -- a first prompt's end stays an LRU end past its successor."""
        return bool(self.keep_superseded if self.keep_anchor is None else self.keep_anchor)

    def _keep_superseded(self, u: _Unit, by: _Unit) -> None:
        """keep_superseded: `u`, superseded by `by`, stays -- its window and the rows only it uses -- as the pool's
        lowest-priority unit in every arena it has grains in (`_sup`, oldest kept first): free room to every decision
        (`_free_room`), evicted first by any allocation that needs it (`_take_superseded`, `_heap_top`), and until
        then a fork at its end resumes from its window."""
        u.superseded = by
        u.seq = next(
            self._hseq
        )  # (its entries in the LRU's heaps go stale: kept, it is no LRU unit -- `_sup` is)
        room: Dict[Tuple[str, int], int] = {}
        for h in [u.win.host] + [s.host for s in self._own(u)]:
            if h is not None:
                room[h.arena.key] = room.get(h.arena.key, 0) + sum(n for _, _, n in h.runs)
        self._sup_of[u.uid] = room
        for key, n in room.items():
            self._sup.setdefault(key, OrderedDict())[u.uid] = u
            self._sup_room[key] = self._sup_room.get(key, 0) + n
        self._count("superseded_kept")

    def _sup_own(self, uid: int, h: _Host) -> None:
        """A row on host copy `h` became the superseded end `uid`'s own (the other end on it went): if `uid` is kept,
        its grains are its room in `h`'s arena too, and it is in that arena's kept list (O(1))."""
        room = self._sup_of.get(uid)
        if room is None:
            return
        key, n = h.arena.key, sum(k for _, _, k in h.runs)
        room[key] = room.get(key, 0) + n
        self._sup_room[key] = self._sup_room.get(key, 0) + n
        self._sup.setdefault(key, OrderedDict())[uid] = self.units[uid]

    def _unsupersede(self, u: _Unit) -> None:
        """`u` is no superseded end kept any more: a fork hangs from it (an end again), the end that superseded it
        went (the end of its line again), or it goes itself. O(its arenas)."""
        u.superseded = None
        for key, n in self._sup_of.pop(u.uid, {}).items():
            q = self._sup[key]
            del q[u.uid]
            if not q:
                del self._sup[key]
            left = self._sup_room[key] - n
            if left:
                self._sup_room[key] = left
            else:
                del self._sup_room[key]

    def _superseded_top(self, arena: GrainArena) -> Optional[_Unit]:
        """The superseded end kept longest with grains in `arena` that nobody reads now, or None (`_heap_top`: every
        eviction there takes it before any live end). O(1) but for the ones being read, passed over."""
        q = self._sup.get(arena.key)
        for u in q.values() if q else ():
            if self._evictable(u):
                return u
        return None

    @staticmethod
    def _stranded(u: _Unit) -> bool:
        """`u` is live with one end below it and no live end that continues it and has not completed (`succ`)."""
        return u.live and len(u.kids) == 1 and u.succ == 0

    def _evict_stranded(self, u: _Unit) -> bool:
        return self.evict_stranded and self._stranded(u)

    def _inner(self, u: _Unit) -> bool:
        """`evict_inner`: `u` is an inner end the LRU takes alone -- ends hang from it, no live end continues it and
        has not completed (succ 0: not I13's predecessor), not landing, not a superseded end kept, not early-demoted.
        Its eviction is its window's: its rows are on the paths of the ends below it, they stay (`_void`)."""
        if (
            self.evict_inner == "latest_only"
        ):  # (every end other ends hang from: discardable, `_order` -- one whose
            #   rows went with its successor's hand-off is landing, but its window is here and its rows are the ends
            #   below's too: its window alone can go)
            return (
                u.live
                and bool(u.kids)
                and u.superseded is None
                and (not u.pending or (u.win.state == OWNED and not self._own(u)))
            )
        return (
            bool(self.evict_inner)
            and u.live
            and bool(u.kids)
            and u.succ == 0
            and not u.pending
            and u.superseded is None
            and not self._demoted(u)
        )

    def _resume_below(self, u: _Unit) -> int:
        """The block a resume at `u`'s end falls back to without `u`'s window (`_on_lookup`: the deepest end on the
        chain whose window is there): `u`'s end if an end hanging from it holds that point in its own rewind tail
        (`_tail_end`; its declared tail, none known: none), else the nearest live end above it whose window is not
        leaving, else 0."""
        for kid in u.kids:
            k = self.units.get(kid)
            if (
                k is not None
                and k.live
                and k.win.state == OWNED
                and k.win.tail is not None
                and self._tail_holds(k.end, u.end, int(k.win.tail))
            ):
                return u.end
        p = u.parent
        while p is not None:
            if p.live and p.win.state != LEAVING:
                return p.end
            p = p.parent
        return 0

    def _inner_density(self, u: _Unit, own_rows: bool) -> float:
        """Tokens a resume at `u` saves (over `_resume_below`) a GiB of what its eviction frees: its window, and with
        `own_rows` the rows only it holds (a leaf's)."""
        nbytes = u.win.pages * self.win_grains * GRAIN_BYTES
        if own_rows:
            nbytes += sum(s.n for s in self._own(u)) * self.fa_page_bytes
        return (
            (u.end - self._resume_below(u))
            * max(1, self.tokens_per_block)
            / max(1.0, nbytes / float(1 << 30))
        )

    def _inner_shift(self, u: _Unit) -> float:
        """`evict_inner` value: how much older than its own use an inner end is ordered -- A x max(0, 1 - d / d_ref),
        A its window's arena's eviction age p50, d_ref the p50 of that arena's evicted leaves' d (`_inner_density`
        with their own rows), both over the last evictions there (refreshed at most once a second); none measured
        yet: 0 (its own use, as `age`)."""
        h = u.win.host
        if h is None:
            return 0.0
        key, now = h.arena.key, self.clock()
        ref = self._inner_ref.get(key)
        if ref is None or now - ref[0] >= INNER_REF_S:
            ages, dens = self._evict_age_by.get(key), self._leaf_density.get(key)
            ref = (
                now,
                statistics.median(ages) if ages else 0.0,
                statistics.median(dens) if dens else 0.0,
            )
            self._inner_ref[key] = ref
        _t, a, d_ref = ref
        if a <= 0.0 or d_ref <= 0.0:
            return 0.0
        return a * max(0.0, 1.0 - self._inner_density(u, False) / d_ref)

    def _strand_check(self, u: Optional[_Unit]) -> None:
        """`u` may have become stranded (its last continuing end completed or went, or a branch left it): the LRU's
        at its own age from now on (`evict_stranded`) -- back into its arenas' heaps (`_heap_top` dropped it while it
        was not a leaf)."""
        if u is not None and self._inner(u):  # (`evict_inner`: its order is its own use from now)
            self._reorder(u)
        elif u is not None and self._evict_stranded(u) and not u.pending:
            self._push(u)

    def stranded_by_reason(self) -> Dict[str, int]:
        """The stranded ends (`_stranded`) by how they came to be: registered_below -- registered after the deeper
        end below it (a late hand-off of an older turn); branch_left -- a branch point once, its other ends went;
        window_landing -- the end below registered under it without continuing it (a next turn that did not resume
        at it: its window was still landing at that bind, it recomputed)."""
        out = {"window_landing": 0, "branch_left": 0, "registered_below": 0}
        for u in self.units.values():
            if self._stranded(u):
                kid = next(iter(u.kids))
                why = (
                    "registered_below"
                    if u.uid > kid
                    else "branch_left"
                    if u.forked
                    else "window_landing"
                )
                out[why] += 1
        return out

    def stranded_sources(self) -> int:
        """Ends live with one end below them (not a leaf, not a branch point) that no live end continues and has not
        completed (`_stranded`): what no completion supersedes. I51 keeps the completion race out of it; what it
        still counts, by reason: `stranded_by_reason`. With `evict_stranded` the LRU takes each at its own age."""
        return sum(1 for u in self.units.values() if self._stranded(u))

    # ---- segments ----

    def _walk(self, chain: bytes, n: int) -> List[Tuple[_Seg, int]]:
        """The registered run of `chain`: (segment, blocks of it the chain matches) from block 0; the last one may be
        partial (the chain forks or ends inside it)."""
        out = []
        b = 0
        get = self.segs.get
        while b < n:
            s = get(chain[b * HB : (b + 1) * HB])
            if s is None or s.start != b:
                break
            m = min(s.n, n - b)
            if s.hashes[: m * HB] == chain[b * HB : (b + m) * HB]:
                k = m
            else:
                k = 1
                while (
                    k < m
                    and s.hashes[k * HB : (k + 1) * HB] == chain[(b + k) * HB : (b + k + 1) * HB]
                ):
                    k += 1
            out.append((s, k))
            b += k
            if k < s.n:
                break
        return out

    def _split(self, s: _Seg, k: int) -> _Seg:
        """Cut `s` after its first `k` blocks; the tail is a row of its own with every reference `s` had. A head the
        cut leaves whole (its blocks' sigs in, the tail's not) is queued for its pull: no sig of it will come."""
        was_full = s.full()
        t = _Seg()
        t.book = self._rest
        t.key = s.hashes[k * HB : (k + 1) * HB]
        t.start, t.n = s.start + k, s.n - k
        t.hashes, s.hashes = s.hashes[k * HB :], s.hashes[: k * HB]
        t.sigs, s.sigs = s.sigs[k * SIG_BYTES :], s.sigs[: k * SIG_BYTES]
        t.known, s.known = s.known >> k, s.known & ((1 << k) - 1)
        s.n = k
        for f in (
            "owner",
            "rid",
            "gen",
            "state",
            "version",
            "last_use",
            "move_by",
            "attempt",
            "since",
            "held",
        ):
            setattr(t, f, getattr(s, f))
        t.units = set(s.units)
        t.host = None
        t.task = None
        t.gencopy = None
        t.bridge = None
        self.segs[t.key] = t
        bc = s.bridge
        if (
            bc is not None
        ):  # the tail's bridged pages: a bridge of their own on the same rank, since the same time
            t.bridge = tb = _GenCopy(bc.rid, bc.gen, bc.generation, t.start, bc.pages[k:])
            bc.pages = bc.pages[:k]
            tb.readers, tb.pending, tb.live, tb.bridge = bc.readers, bc.pending, bc.live, t.key
            self._bridges[t.key] = self._bridges[s.key]
            src = self.reqs.get(bc.rid)
            if src is not None:
                src.gencopies.append(tb)
            for g in self.grants.values():
                if any(x is bc for x in g.gen_reads):
                    g.gen_reads.append(tb)
            for cps in self._pull_reads.values():
                if any(x is bc for x in cps):
                    cps.append(tb)
        cp = s.gencopy
        if cp is not None:  # the tail's pages are a copy of their own, read by the same readers
            t.gencopy = tc = _GenCopy(cp.rid, cp.gen, cp.generation, t.start, cp.pages[k:])
            cp.pages = cp.pages[:k]
            tc.readers, tc.pending, tc.live = cp.readers, cp.pending, cp.live
            src = self.reqs.get(cp.rid)
            if src is not None:
                src.gencopies.append(tc)
            for g in self.grants.values():
                if any(x is cp for x in g.gen_reads):
                    g.gen_reads.append(tc)
            for cps in self._pull_reads.values():
                if any(x is cp for x in cps):
                    cps.append(tc)
            if tc.live and self._pull_wanted(t):
                self._queue_for("/".join(map(str, tc.gen)), t).append(t)
        if s.owner == VICTIM and self.victims is not None:
            self.victims.split(s, t, k)  # the tail's lent pages (and its readers) go with the tail
        for uid in s.units:
            u = self.units[uid]
            u.path.insert(u.path.index(s) + 1, t)
            if t.state != OWNED:
                u.pending += 1
                self._landing[uid] = u
        if s.host is not None:
            h1, h2 = self._split_host(s.host, k)
            s.host, t.host = h1, h2
            h2.obj = t
            if self.victims is not None:
                self.victims.split_host(h1, h2)  # a move pinning the host lets go of both halves
            for g in self.grants.values():
                if any(h is h1 for h in g.reads):
                    g.reads.append(h2)
                for i, (o, h) in enumerate(list(g.moves)):
                    if o is s:
                        g.moves.append((t, h2))
        if s.task is not None:
            task = s.task
            for i, (o, h) in enumerate(task.parts):
                if o is s:
                    h1, h2 = self._split_host(h, k)
                    task.parts[i] = (s, h1)
                    task.parts.insert(i + 1, (t, h2))
                    h2.obj = t
                    break
            t.task = task
        if s.rid is not None:
            req = self.reqs.get(s.rid)
            if req is not None and s in req.owned:
                req.owned.insert(req.owned.index(s) + 1, t)
        mover = self.reqs.get(s.move_by) if s.owner == GEN and s.move_by is not None else None
        if mover is not None and s in mover.gen_moves:  # (its tail goes along with the same load)
            mover.gen_moves.append(t)
        for req in self.reqs.values():
            for gid, pages in req.loads.items():
                for i, (o, n) in enumerate(pages):
                    if o is s:
                        pages[i] = (s, k)
                        pages.insert(i + 1, (t, n - k))
                        break
        if not was_full and s.full():
            self._repull(s)  # its blocks' last sig came before the cut, while the row was not whole
        self._count("splits")
        return t

    def _split_host(self, h: _Host, pages: int) -> Tuple[_Host, _Host]:
        """`h` keeps its first `pages` pages; a new host copy takes the rest, with the same readers and copies."""
        cut = pages * h.gpp
        a, b = [], []
        for seg, off, n in h.runs:
            if cut >= n:
                a.append((seg, off, n))
                cut -= n
            elif cut > 0:
                a.append((seg, off, cut))
                b.append((seg, off + cut, n - cut))
                cut = 0
            else:
                b.append((seg, off, n))
        t = _Host(h.arena, b, h.pages - pages, h.gpp, h.state, h.writer)
        t.readers, t.inflight = h.readers, h.inflight
        t.qrid, t.qcheck, t.qwhy = (
            h.qrid,
            h.qcheck,
            h.qwhy,
        )  # (a quarantined copy's tail stays held as it is)
        h.runs, h.pages = a, pages
        for hosts in self.quarantine.values():
            if h in hosts:
                hosts.append(t)
        return h, t

    def _new_seg(self, chain: bytes, start: int, n: int, owner: str, req: _Req, now: float) -> _Seg:
        s = _Seg()
        s.book = self._rest  # (first: its owner and request forget their chain's cached rest)
        s.key = chain[start * HB : (start + 1) * HB]
        s.start, s.n = start, n
        s.hashes = chain[start * HB : (start + n) * HB]
        s.sigs = bytes(req.sigs[start * SIG_BYTES : (start + n) * SIG_BYTES])
        known = req.known[start : start + n]
        if known == b"\x01" * n:
            s.known = (1 << n) - 1
        else:
            s.known = sum(1 << i for i in range(n) if known[i])
        s.owner, s.rid, s.gen = owner, req.rid, req.gen
        s.state = LANDING
        self._bump(s)
        s.host, s.units, s.last_use, s.task, s.move_by, s.attempt = None, set(), now, None, None, 0
        s.gencopy, s.since, s.held, s.bridge = None, now, False, None
        self.segs[s.key] = s
        self._gone.pop(s.key, None)
        if owner == GEN:
            self._backlog_add(s, n)
        return s

    def _to_gen(self, s: _Seg, req: _Req, load_moved: bool = False) -> None:
        """The moved segment's owner is the generation rank now; its host copy is released (I2: after the new owner
        is registered; I3: back to the free list once its readers left). A load-is-move segment (`load_moved`: the
        request's already, `_to_ctx`, decided while it was private) has none left: a fork may have registered an end
        on it since, which then waits for it to land like any end on a generation rank's blocks."""
        if self.record_events:
            src = req.resume.uid if req.resume is not None else None
            self._event(
                "move",
                key=s.key,
                rid=req.rid,
                private=s.units == {src},
                start=s.start,
                n=s.n,
                load_move=load_moved,
            )
        h = s.host
        pooled = s.owner in POOL_OWNED
        s.owner, s.rid, s.gen, s.host, s.task, s.attempt = GEN, req.rid, req.gen, None, None, 0
        if pooled:
            self._dup_held_owner(s, -1)
        s.gencopy, s.since = None, self.clock()
        self._backlog_add(s, s.n)
        self._bump(s)
        self._set_landing(s)
        self._let_go(h)
        if s not in req.owned:
            req.owned.append(s)
        self._count("moved_segments")
        self._count(
            "prefix_rewrite_bytes", s.n * self.fa_page_bytes
        )  # (off the host now: written there again)

    def _load_moved(self, s: _Seg, req: _Req) -> bool:
        """`s` is one of the request's load-is-move segments: its context pages are the one copy (`_to_ctx`)."""
        return s.owner == CTX and s.rid == req.rid and s.move_by == req.rid and s.task is None

    def _to_ctx(self, s: _Seg, req: _Req, g: _Grant, h: _Host) -> None:
        """Load-is-move (M4): the context request's verified pages are the one copy of the private segment `s` it
        moves, from now to its hand-off. Its host copy `h` is released and the bind's pin of it dropped (I3: free
        once no other reader holds it); the segment lands again only through the generation rank (landing, no
        task, still the request's move)."""
        pooled = s.owner in POOL_OWNED
        s.owner, s.rid, s.host, s.task, s.since = CTX, req.rid, None, None, self.clock()
        if pooled:
            self._dup_held_owner(s, -1)
        self._bump(s)
        self._set_landing(s)
        g.ctx.add(id(h))
        self._let_go(h)
        self._unread(h)  # the move's pin
        if s not in req.owned:
            req.owned.append(s)
        self._move_bytes += s.n * self.fa_page_bytes
        self._move_peak = max(self._move_peak, self._move_bytes)
        self._count("load_move_extents")
        self._count("load_move_blocks", s.n)
        self._event("load_move", key=s.key, rid=req.rid, start=s.start, n=s.n, grant=g.gid)

    def _lose_moved(self, req: _Req, cause: str) -> int:
        """The context request's pages are gone (its `lost`): every segment its `moved` made its own goes with them,
        its units void -- the next turn recomputes them (counted). Returns the blocks lost."""
        lost = [s for s in req.owned if self._load_moved(s, req) and self.segs.get(s.key) is s]
        if "I33" in self.ablate:
            return 0
        n = 0
        for s in lost:
            n += s.n
            self._lose(s, f"load_move_{cause}")
        if n:
            self._count("load_move_lost_extents", len(lost))
            self._count("load_move_lost_blocks", n)
            self._count(f"load_move_lost_blocks_{cause}", n)
        return n

    # ---- requests ----

    def _tombstoned(self, rid: str) -> bool:
        return rid in self.tombs and "I8" not in self.ablate

    def _tombstone(self, rid: str, why: str) -> None:
        now = self.clock()
        req = self.reqs.pop(rid, None)
        if req is not None:
            req.dead = True
            self._uncommit(req)
            self._kb_unbind(req)
            self._kb_unlive(req)
            if req.unit is not None and self._dup_held:
                self._dup_held_untrack(req.unit.uid)
        self._resv_free(rid)  # nothing of it is pulled any more
        self._by_segment.discard(rid)
        self._urgent_rids.discard(rid)
        self._pull_wait_t0.pop(rid, None)
        self._resv_wait_t0.pop(rid, None)
        self._gen_move_t0.pop(rid, None)
        if "I8" in self.ablate:
            return
        self.tombs[rid] = (now, why)
        self._tomb_q.append((now, rid))

    def _new_req(self, rid: str, chain: bytes, peer: str) -> _Req:
        r = _Req()
        r.book = self._rest
        r.rid, r.chain, r.n, r.peer, r.at = rid, chain, len(chain) // HB, peer, self.clock()
        r.mode, r.grants, r.loads, r.resume, r.win = "unique", {}, {}, None, None
        r.sigs, r.known, r.sig_bad = bytearray(r.n * SIG_BYTES), bytearray(r.n), False
        r.gen, r.gen_peer, r.handed, r.unit, r.owned, r.tasks = None, None, False, None, [], {}
        r.ended, r.verify_bad, r.dead, r.expected_end, r.predicted = False, False, False, None, None
        r.gen_pages, r.gencopies, r.miss, r.granted, r.inclusive, r.ended_at = (
            None,
            [],
            None,
            0,
            False,
            None,
        )
        r.tail_resume = (
            False  # its bind resumed inside a deeper end's rewind tail (`resume` is that end)
        )
        r.gen_moves = []  # its bind's gen moves (`gen_move`): segments another rank holds that it takes along
        r.gone_why = ""  # what of its writes went before its hand-off: win_no_room, fa_no_room, win_failed, win_refused
        r.handed_at = None  # when it handed off
        r.committed = 0  # a candidate bound and not handed off: its predicted private bytes (`hold_committed`)
        r.ctx_dirty = r.ctx_clean = (
            0  # keep_budget: its bytes in its context rank's book (`_kb_bind_ctx`)
        )
        r.live_on, r.live_pages = (
            None,
            0,
        )  # keep_budget: the rank it decodes on, its pages there (handed, not ended)
        #: FA write ahead (the bind's `fa_ahead` K > 0, unique mode): its context rank's FA write targets are planned K
        #: segments ahead of what it wrote (`fa_more`), not all at the bind; fa_end: the end of the rows planned so far;
        #: fa_tail: a segment found no room, nothing more is planned -- the blocks from the first row not written are
        #: its generation rank's at the hand-off, pulled after its decode
        r.fa_ahead, r.fa_end, r.fa_tail = 0, 0, False
        self.reqs[rid] = r
        return r

    def _gen_owned(self, req: _Req, kinds: Tuple[str, ...] = (GEN,)) -> List[_Seg]:
        """The request's segments its ranks still own (the generation rank's; with CTX also copy-mode writes)."""
        return [
            s
            for s in req.owned
            if s.owner in kinds and s.rid == req.rid and self.segs.get(s.key) is s
        ]

    def _maybe_done(self, req: _Req) -> None:
        if (
            req.handed
            and req.ended
            and not req.tasks
            and not self._gen_owned(req, (GEN, CTX))
            and not any(
                cp.readers or cp.pending or (cp.live and cp.bridge is not None)
                for cp in req.gencopies
            )
            and not self._owes_drain(req)
        ):
            self._tombstone(req.rid, "done")

    def _owes_drain(self, req: _Req) -> bool:
        """Grains of a task of `req` quarantined to its generation rank wait for that rank's drain. A rank answered
        `gone` past its decode drops the request's tasks without a word: the request is done once the rank drained
        them (I20)."""
        if "I20" in self.ablate:
            return False
        dest = self._gen_dest(req.rid)
        return dest is not None and any(h.qrid == req.rid for h in self.quarantine.get(dest, ()))

    def _kill(self, req: _Req, why: str, drained: bool, writer: str) -> None:
        """The request is gone (cancelled, failed, its generation rank lost its KV): what only it held is lost."""
        self._by = req.rid
        try:
            self._kill_req(req, why, drained, writer)
        finally:
            self._by = None

    def _kill_req(self, req: _Req, why: str, drained: bool, writer: str) -> None:
        self._count(f"lost_req_{why}")
        if "I8" in self.ablate and not req.handed:
            # without a tombstone nothing records that this id was released: it stays bound for a late hand-off
            for g in list(req.grants.values()):
                if g.loaded:
                    self._unpin(g)
            return
        if self.load_is_move and not req.handed:
            self._lose_moved(req, why)  # (before the grants forget whose moves they were)
        for g in list(req.grants.values()):
            g.dead = True
            for s, _ in g.moves:
                if s.move_by == req.rid:
                    s.move_by = None
            if g.loaded:
                self._unpin(g)
        for s in req.gen_moves:  # what it would have taken along is pulled from where it is
            if s.move_by == req.rid:
                s.move_by = None
                self._pull_again(s)
        req.gen_moves = []
        if req.win is not None and req.win.unit is None:
            w, req.win = req.win, None
            t = w.task
            if t is not None and t.tid in self.tasks:
                self._settle(t, drained, writer, why)
                w.task = None
                w.host = None
            self._drop_win(w)
        for t in list(req.tasks.values()):
            self._settle(t, drained, writer, why)
        req.tasks = {}
        for s in self._gen_owned(req, (GEN, CTX)):
            if "I33" in self.ablate and s.owner == CTX and s.task is None:
                continue  # (ablated: the load-is-move segments stay, owned by pages the rank freed)
            self._lose(s, "lost")
        if req.unit is not None and req.unit.live and req.unit.pending:
            self._void(req.unit, "tail_lost")  # its parts still landing went with the request
        for cp in list(
            req.gencopies
        ):  # its move bridges go with it: the new owners' copies are the ones to wait for
            seg = self.segs.get(cp.bridge) if cp.live and cp.bridge is not None else None
            if seg is not None and seg.bridge is cp:
                self._end_bridge(seg, "lost", done=False)
        self._drop_unused(req)
        self._tombstone(req.rid, why)

    # ---- tasks ----

    def _new_task(
        self, kind: str, req: _Req, writer: str, arena: GrainArena, first: int, deadline: float
    ) -> _Task:
        t = _Task()
        t.tid, t.rid, t.kind, t.writer, t.arena = next(self._ids), req.rid, kind, writer, arena
        t.parts, t.dropped, t.state, t.deadline, t.first, t.count, t.checker = (
            [],
            [],
            "planned",
            deadline,
            first,
            0,
            "",
        )
        t.stamp, t.named, t.at = self._v, False, self.clock()
        self.tasks[t.tid] = t
        req.tasks[t.tid] = t
        return t

    def _landing_add(self, t: _Task, h: _Host) -> None:
        """`t` holds `h`'s grains until it is retired: counted while they are a host arena's (landing_cap_share)."""
        if h.arena.owner is None:
            n = sum(int(r[-1]) for r in h.runs)
            self._landing_g[t.tid] = self._landing_g.get(t.tid, 0) + n
            self._landing_grains += n

    def _landing_over(self) -> bool:
        """landing_cap_share: the host grains tasks hold before they land are past that share of the host pool."""
        if self.landing_cap_share <= 0:
            return False
        total = sum(a.total for a in self.arenas.values() if a.owner is None)
        return self._landing_grains > self.landing_cap_share * total

    def _settle(self, t: _Task, drained: bool, sender: str, why: str = "") -> None:
        """`t`'s request is gone: its grains are free once nothing can touch them. A check in flight keeps them
        quarantined to the mover until its answer; a planned copy to its writer until that writer drains (its
        `drained` covers its own copies only, never another rank's)."""
        self._retire(t)
        for o, h in t.parts + [(None, x) for x in t.dropped]:
            if o is not None:
                o.task = None
            gone = (
                "req_expired" if why == "expired" else "req_gone"
            )  # (`why`: its request's end, `_kill_req`)
            if t.state in ("checking", "pulling"):
                self._quarantine(h, t.checker, t.rid, check=True, why=f"{gone}_checking")
            elif t.state == "planned" and not (drained and t.writer == sender):
                self._quarantine(h, t.writer, t.rid, why=f"{gone}_planned")
            else:
                self._landed_io(h)
                self._let_go(h)

    def _retire(self, t: _Task) -> None:
        self._landing_grains -= self._landing_g.pop(t.tid, 0)
        self.tasks.pop(t.tid, None)
        req = self.reqs.get(t.rid)
        if req is not None:
            req.tasks.pop(t.tid, None)
        self.retired[t.tid] = t
        self._retired_q.append((self.clock(), t.tid))
        self._clean_q.append((self.clock(), t.tid))

    def _current(self, t: _Task, o) -> bool:
        """I1: a report applies to an object that is still the one the task was made for, unchanged since."""
        if "I1" in self.ablate:
            return o.state != LEAVING
        if o.task is not t or o.state == LEAVING or o.version > t.stamp:
            return False
        return isinstance(o, _Win) or self.segs.get(o.key) is o

    def _verdict(self, msg: dict, group: int) -> str:
        """accept / refuse / resign (I12 ablated) for a mover's result."""
        if msg.get("error"):
            return "refuse"
        finite = not int(msg.get("nonfinite") or 0) and not int(msg.get("bad_pages") or 0)
        want = self.regions.get(int(group))
        if want is not None and msg.get("regions") is not None:
            finite = finite and [str(r[0]) for r in msg["regions"]] == want
        if "I10" in self.ablate:
            finite = True
        if not finite:
            return "refuse"
        if int(msg.get("mismatch_pages") or 0):
            return "resign" if "I12" in self.ablate else "refuse"
        return "accept"

    def _check(self, t: _Task) -> None:
        """Send a written task to its machine's mover with the writer's signatures, or wait for them."""
        parts = [(o, h) for o, h in t.parts if self._current(t, o)]
        if (
            not t.parts
        ):  # every part left while it was copied: nothing to check, its grains are free now
            for h in t.dropped:
                self._landed_io(h)
            self._retire(t)
            return
        if any(not o.full() for o, _ in parts if isinstance(o, _Seg)):
            if t.state != "sigwait":
                t.state = "sigwait"
                t.deadline = self.clock() + self.sig_wait_s
            return
        mover = (
            self.movers.get(t.arena.machine) if t.arena.owner is None else t.writer
        )  # device grains: read-back
        if mover is None:
            if t.state != "sigwait":  # no mover yet: bounded like a missing signature
                t.state = "sigwait"
                t.deadline = self.clock() + self.check_timeout_s
            return
        pages, sigs = [], []
        for o, h in t.parts:
            pages += split_pages(h.wire(), h.pages, h.gpp)
            sigs.append(o.sigs if len(o.sigs) == h.pages * SIG_BYTES else _ZERO_SIG * h.pages)
        t.state = "checking"
        t.checker = mover
        t.deadline = self.clock() + self.check_timeout_s
        self._send(
            mover,
            {
                "op": "copied",
                "task": t.tid,
                "rid": t.rid,
                "version": t.stamp,
                "group": self.fa_group,
                "pages": pages,
                "machine": t.arena.machine,
            },
            b"".join(sigs),
        )

    def _apply(self, t: _Task, resign: bytes = b"", only: Optional[set] = None) -> None:
        """A passed landing: the host owns every current part now; their units were touched (once each). `only`
        (ids of parts: a multi-part pull's accepted ones): those parts alone, the task left to its caller."""
        now = self.clock()
        off = 0
        touched = set()
        keep_pull = (
            t.kind == "pull" and self._keep_on() and self.keep_mark(t.rid) is not None
        )  # a demote's
        for o, h in t.parts:
            n = h.pages
            if only is not None and id(o) not in only:
                off += n
                continue
            if not self._current(t, o):
                self._landed_io(h)
                self._let_go(h)
                if (
                    t.kind != "pull"
                ):  # (a pull's segment that left it is released, or kept, by what made it leave)
                    self._note(t.rid, t.tid, o.start, o.n, False, False)
                off += n
                continue
            if resign:
                o.sigs = resign[off * SIG_BYTES : (off + n) * SIG_BYTES]
                self._count("resigned_pages", n)
            off += n
            if o.host is not None and o.host is not h:
                self._count("owner_overwritten")  # only an ablated I1 gets here
            if o.owner == GEN and o.state != LEAVING:
                self._backlog_add(o, -o.n)  # landed: off its generation rank's backlog
            pooled = o.owner in POOL_OWNED
            o.owner, o.host, o.task, o.gen, o.attempt, o.last_use, o.since = (
                HOST,
                h,
                None,
                None,
                0,
                now,
                now,
            )
            if not pooled:
                self._dup_held_owner(o, 1)
            for uid in o.units:
                if uid in self.units:
                    if (
                        "I6" in self.ablate
                    ):  # (else its touch below pushes it into every arena it has grains in,
                        self._push(
                            self.units[uid], h.arena
                        )  # this one too: a push here was a stale entry more)
                    touched.add(uid)
            h.obj = o
            h.state = G_OWNED
            h.inflight = 0
            self._code(h)
            self._bump(o)
            if t.kind == "pull" and keep_pull and "I65" in self.ablate:
                o.gencopy = (
                    None  # (ablated: the rank never told -- it keeps its copy, a second home)
                )
            elif t.kind == "pull":  # not the rank's task: a task-0 row lets it release them
                self._release(o, 0, False, "pull")
            else:
                self._release(o, t.tid, True)
            self._set_owned(o)
        if keep_pull:  # keep_on_gen: a demote's landing is no use of its ends -- they keep their age (the one LRU)
            self._count("keep_landed_kept_age", len(touched))
            touched.clear()
        for uid in touched:  # landed: not old
            if uid in self.units:
                self._touch(self.units[uid], now)
        self._count("landed_tasks")
        if only is not None:
            return
        for h in t.dropped:
            self._landed_io(h)
        self._retire(t)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    def _refuse(self, t: _Task, why: str, give_up: bool = False) -> None:
        """A landing that did not pass: its grains are free again (the copy and the check ran); each segment gets
        another attempt (the generation rank still holds its pages, I2) or, after `max_attempts`, is given up -- a
        context rank's write at once (it writes during its prefill only)."""
        self._count(f"refused_{why}")
        self._retire(t)  # first: what its losses void never settles it again
        lost = []
        for o, h in list(t.parts):
            self._landed_io(h)
            self._let_go(h)
            if not self._current(t, o):
                continue
            o.task = None
            o.attempt += 1
            if give_up or o.attempt >= self.max_attempts or o.owner == CTX:
                lost.append(o)
            else:
                self._note(t.rid, t.tid, o.start, o.n, False, True)
                self._repull(o)
        for o in lost:  # after the retries: a rank honours the first row about a task (`_note`)
            self._lose(o, why, t.tid)  # its drop tells the generation rank to release them
        for h in t.dropped:
            self._landed_io(h)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    def _fail(self, t: _Task, why: str, to: str) -> None:
        """A transfer that failed or timed out: its grains are quarantined (I11), its segments planned again (a
        context rank's write is given up)."""
        self._count(f"failed_{why}")
        check = (
            t.state in ("checking", "pulling") and to == t.checker
        )  # (a check timed out: it may still run)
        cause = (
            why if why.startswith(t.kind + "_") else f"{t.kind}_{why}"
        )  # (pre / pull / win / fa)
        self._retire(t)  # first: what its losses void never settles it again
        lost = []
        for o, h in list(t.parts):
            self._quarantine(h, to, t.rid, check, cause)
            if t.kind == "win":
                o.task = None
                o.host = None
                if o.unit is not None:
                    self._void(o.unit, why if why.startswith("win") else f"win_{why}")
                else:
                    req = self.reqs.get(t.rid)
                    if req is not None and req.win is o:
                        req.win = None
                        req.gone_why = req.gone_why or "win_failed"
                    self._drop_win(o)
                continue
            if not self._current(t, o):
                continue
            o.task = None
            o.attempt += 1
            if o.attempt >= self.max_attempts or o.owner == CTX:
                lost.append(o)
            else:
                self._note(t.rid, t.tid, o.start, o.n, False, True)
                self._repull(o)
        for o in lost:  # after the retries (`_note`)
            self._lose(o, why, t.tid)
        for h in t.dropped:
            self._quarantine(h, to, t.rid, check, cause)

    # ---- grants ----

    def _unpin(self, g: _Grant) -> None:
        if g.pinned:
            g.pinned = False
            for s, h in g.moves:
                if id(h) not in g.ctx:  # (a load-is-move's pin went with its host copy)
                    self._unread(h)
        self._close_grant(g)

    def _close_grant(self, g: _Grant) -> None:
        """A grant goes once its copies ran, its pins are released and its moves were decided (hand-off or loss)."""
        if (
            g.loaded
            and not g.pinned
            and (not g.moves or g.handed or g.dead)
            and g.gid in self.grants
        ):
            del self.grants[g.gid]
            req = self.reqs.get(g.rid)
            if req is not None:
                req.grants.pop(g.gid, None)

    def _moves(self, req: _Req, unit: Optional[_Unit], s: _Seg) -> bool:
        """2.2 rule 3: only a private segment of the unit this request continues moves. Not, while that unit has not
        landed whole, one below the end it superseded early (I53 ablated: no sooner than that end's going at its
        landing would have let it)."""
        if req.mode == "copy" or s.move_by is not None:
            return False
        if "I14" in self.ablate:
            return True
        if unit is None:
            return False
        return s.units == {unit.uid} and (unit.early is None or s.start >= unit.early)

    def _gen_moves(self, req: _Req, unit: Optional[_Unit], s: _Seg, inclusive: bool) -> bool:
        """`gen_move` (pull mode; pull_lazy with load-is-move: a keeper): a gen-held segment this bind reads, private
        to the end it continues, the movers' to pull and not being pulled now, goes along with the load instead of
        being pulled from its rank."""
        mode = self.gen_writeback == "pull" or (
            self.gen_writeback == "pull_lazy" and self.load_is_move
        )
        return (
            self.gen_move
            and mode
            and not inclusive
            and s.owner == GEN
            and s.task is None
            and self._moves(req, unit, s)
            and self._pull_only(s, held=True)
        )

    def _gen_move(self, s: _Seg, req: _Req, src: Optional[int]) -> None:
        """At its exclusive hand-off the request owns `s`, which the rank that decoded the end it continues still
        held, not landed: never pulled from the old rank now, it lands from the request's rank like the rest of its
        chain; the old rank releases it (once its gen reads are done, I16) -- with `move_bridge` only once the new
        owner's copy is readable, readable meanwhile (`_bridge`)."""
        old = self.reqs.get(s.rid)
        self._event(
            "move",
            key=s.key,
            rid=req.rid,
            private=s.units == {src},
            start=s.start,
            n=s.n,
            load_move=False,
            gen_move=True,
            src=s.rid,
            gen=[str(s.gen[0]), int(s.gen[1])],
        )
        moved_from = s.gen  # (the rank it moves off)
        self._backlog_add(s, -s.n)  # (off the old rank's backlog, and its held pages)
        if (
            "I43" not in self.ablate
        ):  # not needed from that rank once the new owner's copy is readable (I16)
            if self.move_bridge:
                self._bridge(s, self._gen_move_t0.get(req.rid))
            else:
                self._release(s, 0, False, "moved", self._gen_move_t0.get(req.rid))
        else:
            s.gencopy = None
        s.owner, s.rid, s.gen, s.task, s.attempt, s.since = (
            GEN,
            req.rid,
            req.gen,
            None,
            0,
            self.clock(),
        )
        self._backlog_add(s, s.n)
        self._bump(s)
        if s not in req.owned:
            req.owned.append(s)
        self._count("gen_moved_segments")
        self._count("gen_moved_blocks", s.n)
        self._count("gen_moved_bytes", s.n * self.fa_page_bytes)
        self._note_moved(s, "gen_move", moved_from)
        if old is not None:
            self._maybe_done(old)

    def _note_moved(self, s: _Seg, how: str, rank: Optional[Tuple[str, int]]) -> None:
        """When `s` last moved off its rank `rank` (its gen before the move), and how -- and when a segment last
        moved off that rank: the evidence a later pull mismatch reports."""
        now = self.clock()
        self._remember(self._moved_at, s.key, (now, how), PULL_BAD_MOVES)
        if rank is not None:
            self._rank_moved_at[(str(rank[0]), int(rank[1]))] = (now, how)

    def _pull_bad_cause(self, t: _Task, msg: dict, cps: List[_GenCopy]) -> str:
        """A pull read bytes that are not their signatures: counted by cause -- "changed" (its segment changed since
        the pull was made: a move, a supersede, a void), "released" (the rank's copy it read is no longer live),
        "moved" (the segment's copy is another one now), "after_move" (current, but within PULL_BAD_RECENT_S the
        segment moved off a rank, or a segment moved off the rank it was read from: a gen move or a load-is-move),
        else "unexplained" -- pull_bad_<cause>, pull_bad_<cause>_pages; its evidence kept (`pull_bad` on the stats
        line, the last PULL_BAD_KEEP), both move ages whatever the cause."""
        now = self.clock()
        o = next((x for x, _ in t.parts if x is not None), None)
        cp = cps[0] if cps else None
        moved = self._moved_at.get(o.key) if o is not None else None
        rank_moved = (
            self._rank_moved_at.get((str(cp.gen[0]), int(cp.gen[1]))) if cp is not None else None
        )
        recent = [
            m for m in (moved, rank_moved) if m is not None and now - m[0] <= PULL_BAD_RECENT_S
        ]
        if o is None or not self._current(t, o):
            cause = "changed"
        elif cp is not None and not cp.live:
            cause = "released"
        elif cp is not None and o.gencopy is not cp:
            cause = "moved"
        elif recent:
            cause = "after_move"
        else:
            cause = "unexplained"
        pages = int(msg.get("mismatch_pages") or 0)
        self._count(f"pull_bad_{cause}")
        self._count(f"pull_bad_{cause}_pages", pages)
        self._pull_bad.append(
            {
                "t": round(time.time(), 3),
                "cause": cause,
                "task": t.tid,
                "rid": t.rid,
                "mover": t.checker,
                "into": t.arena.machine,
                "pages": t.count,
                "mismatch_pages": pages,
                "shift": msg.get("mismatch_shift"),
                "first": msg.get("first"),
                "seg": None
                if o is None
                else {
                    "start": o.start,
                    "n": o.n,
                    "rid": o.rid,
                    "owner": o.owner,
                    "version": o.version,
                    "stamp": t.stamp,
                    "attempt": o.attempt,
                    "gen": None if o.gen is None else [str(o.gen[0]), int(o.gen[1])],
                },
                "copy": None
                if cp is None
                else {
                    "gen": [str(cp.gen[0]), int(cp.gen[1])],
                    "generation": cp.generation,
                    "first": cp.first,
                    "pages": len(cp.pages),
                    "live": cp.live,
                    "readers": cp.readers,
                },
                "moved": None
                if moved is None
                else {"ago_s": round(now - moved[0], 3), "how": moved[1]},
                "rank_moved": None
                if rank_moved is None
                else {"ago_s": round(now - rank_moved[0], 3), "how": rank_moved[1]},
            }
        )
        return cause

    def _gen_to_ctx(self, s: _Seg, req: _Req) -> None:
        """Load-is-move (M4) of a gen-held segment the bind took along: the context request's verified pages are its
        copy now, and it lands only through the request's generation rank after the hand-off (`_to_gen`, a
        load-is-move segment); its old rank releases it (once its gen reads are done, I16) -- with `move_bridge`
        only once that rank's copy is readable, readable meanwhile (`_bridge`)."""
        old = self.reqs.get(s.rid)
        moved_from = s.gen  # (the rank it moves off)
        self._backlog_add(s, -s.n)
        if "I43" not in self.ablate:
            if self.move_bridge:
                self._bridge(s, self._gen_move_t0.get(req.rid))
            else:
                self._release(s, 0, False, "moved", self._gen_move_t0.get(req.rid))
        else:
            s.gencopy = None
        s.owner, s.rid, s.gen, s.task, s.attempt, s.since = (
            CTX,
            req.rid,
            None,
            None,
            0,
            self.clock(),
        )
        self._bump(s)
        if s not in req.owned:
            req.owned.append(s)
        self._move_bytes += (
            s.n * self.fa_page_bytes
        )  # (its one copy is the context rank's, as M4's host moves)
        self._move_peak = max(self._move_peak, self._move_bytes)
        self._count("gen_moved_segments")
        self._count("gen_moved_blocks", s.n)
        self._count("gen_moved_bytes", s.n * self.fa_page_bytes)
        self._count("gen_move_m4_blocks", s.n)
        self._note_moved(s, "load_is_move", moved_from)
        if old is not None:
            self._maybe_done(old)

    def _queue_for(self, key: str, s: _Seg) -> deque:
        """Rank `key`'s pull queue for `s`: the urgent one if its chain was taken under a low water
        (`pull_urgent_first`), else the one queue."""
        if self.pull_urgent_first and s.rid in self._urgent_rids:
            return self._pull_urgent.setdefault(key, deque())
        return self._pull_queue.setdefault(key, deque())

    def _pull_again(self, s: _Seg) -> None:
        """A segment a load meant to take along stays where it is (shared since, landed, not loaded, an inclusive
        hand-off, a lost request): back in its rank's pull queue."""
        if self._pullable(s) and self._pull_wanted(s):
            self._queue_for(f"{s.gen[0]}/{int(s.gen[1])}", s).append(s)

    # ---- handlers ----

    def _on_hello(self, msg: dict, payload: bytes) -> None:
        peer, role = msg.get("peer"), msg.get("role")
        if role not in ROLES:
            self._reply(msg, REFUSED, error=f"role {role!r}: one of {ROLES}")
            return
        fp = msg.get("fingerprint")
        doc = msg.get("layout")
        if doc is not None and fp is not None and _doc_fingerprint(doc) != fp:
            self._count("refused_layout")
            self._reply(
                msg, REFUSED, error="the layout document does not have the fingerprint it came with"
            )
            return
        if fp is None and role != "mover":
            self._count("refused_layout")
            self._reply(
                msg,
                REFUSED,
                error="every rank reports its layout fingerprint at hello",
            )
            return
        if fp is not None:
            if self.fingerprint is None:
                self.fingerprint = fp
            elif fp != self.fingerprint:
                self._count("refused_layout")
                self._reply(
                    msg,
                    REFUSED,
                    error=f"layout fingerprint {fp} differs from the pool's {self.fingerprint}",
                )
                return
        if doc is not None and not self.regions:
            self._set_layout(doc)
        machine = str(msg.get("machine", ""))
        numa = 0 if "I21" in self.ablate else msg.get("numa", 0 if role == "mover" else None)
        if (
            role != "mover"
        ):  # its GPU's NUMA node: where its pre-copies land, its windows first (I15, I21)
            nodes = {a.numa for a in self._arenas_of(machine) if a.owner is None}
            if (
                not isinstance(numa, int)
                or isinstance(numa, bool)
                or numa < 0
                or (nodes and numa not in nodes)
            ):
                self._count("refused_numa")
                self._reply(
                    msg,
                    REFUSED,
                    error=f"a {role} rank's hello names its GPU's NUMA node (`numa`), one of "
                    f"{machine}'s arena nodes {sorted(nodes) or '(no export yet)'}: "
                    f"{numa!r}",
                )
                return
        fabric = self._fabric(machine, msg.get("fabric")) if role != "mover" else None
        info = {
            "role": role,
            "machine": machine,
            "numa": int(numa or 0),
            "fabric": fabric,
            "instance": str(msg.get("instance", "")),
            "rank": int(msg.get("rank", -1) or 0),
            "name": msg.get("name"),
            "gen_source": msg.get("gen_source") if role == "gen" else None,
            "fa_pool_pages": int(msg.get("fa_pool_pages") or 0) if role == "gen" else 0,
            "device": int(msg.get("device", -1) if msg.get("device") is not None else -1)
            if role == "gen"
            else -1,
            "writeback": bool((msg.get("export") or {}).get("writeback"))
            if role == "mover"
            else False,
            "pull_parts": bool((msg.get("export") or {}).get("pull_parts"))
            if role == "mover"
            else False,
            "batch_frames": bool(msg.get("batch_frames")),
        }  # (it takes several messages in one frame: BATCH_OP)
        if role == "mover":
            export = msg.get("export")
            if export is not None:
                seen = self.exports.get(machine)
                if seen is not None and seen.get("pid") != export.get("pid"):
                    self._count("refused_second_export")
                    self._reply(
                        msg,
                        REFUSED,
                        error=f"a second arena export of {machine}: its mover restarted",
                    )
                    return
                try:
                    self._add_arena(machine, export)
                except (ValueError, KeyError, TypeError) as exc:
                    self._reply(msg, REFUSED, error=str(exc))
                    return
                self.exports[machine] = export
                nodes = {a.numa for a in self._arenas_of(machine) if a.owner is None}
                for i in self.peers.values():  # ranks that said hello before this export came
                    if i["role"] != "mover" and i["machine"] == machine and i["numa"] not in nodes:
                        self._count("rank_numa_missing")
            elif not self._arenas_of(machine):
                self._count("mover_without_arena")
            self.movers[machine] = peer
            self._announce("exports", {machine: self.exports.get(machine)}, peer)
        else:
            export = msg.get("export")
            if export is not None:  # a device arena this rank lends the pool (CuMemDeviceArena)
                key = self._device_arena(msg, peer, machine, export)
                if key is None:
                    return
                info["arena"] = key
            if self.victims is not None:
                self.victims.hello(peer, info, msg)
            if role == "ctx":
                self.ctx_machines.add(machine)
            else:
                self.gen_machines.add(machine)
                twin = [
                    i
                    for p, i in self.peers.items()
                    if i["role"] == "gen"
                    and i["machine"] == machine
                    and info["device"] >= 0
                    and i.get("device") == info["device"]
                    and i["instance"] != info["instance"]
                ]
                if twin:  # one live instance per GPU: the other's link should have closed first (check_invariants)
                    self._count("gen_device_second_instance")
                self.gen_peers[(info["instance"], info["rank"])] = peer
                if info["gen_source"]:  # the readers' movers pull from its HBM through the source
                    self._announce(
                        "gen_sources",
                        {f"{info['instance']}/{info['rank']}": info["gen_source"]},
                        peer,
                        ("mover",),
                    )
        self.peers[peer] = info
        if role == "gen":
            self._gen_v += 1
            self._hold_check((info["instance"], info["rank"]))  # (its FA pool: its budget)
        # the gen and victim sources: in a mover's answer alone -- it runs the NIC pulls; no context or generation rank
        # reads them (once: 314 MB of hello answers at the start, a generation rank's up to 20.8 MB, read by nobody)
        sources = {}
        if role == "mover":
            sources["gen_sources"] = self._gen_sources()
            if self.victims is not None:
                sources["victim_sources"] = self.victims.sources()
        self._reply(
            msg,
            OK,
            peer=peer,
            exports=self.exports,
            fa_group=self.fa_group,
            win_group=self.win_group,
            fa_grains=self.fa_grains,
            win_grains=self.win_grains,
            segment_blocks=self.segment_blocks,
            version=self._v,
            gen_writeback=self.gen_writeback,
            **sources,
        )

    def _fabric(self, machine: str, fabric) -> Optional[str]:
        """A rank's NVLink domain from its hello's `fabric` (remote.fabric_of: NVML's clusterUuid and cliqueId) as
        "<cluster>/<clique>", and its machine's (`domains`): the first a rank of it names; another rank of it naming
        another is counted (fabric_conflict) and its machine's domain unknown from then on. None: unknown (absent or
        malformed), never guessed."""
        try:
            key = f"{str(fabric['cluster']).lower()}/{int(fabric['clique'])}" if fabric else None
        except (KeyError, TypeError, ValueError):
            self._count("fabric_bad")
            key = None
        if key is None:
            return None
        seen = self.domains.get(machine, key)
        if seen != key:
            self._count("fabric_conflict")
            self.domains[machine] = None
        elif machine not in self.domains:
            self.domains[machine] = key
        return key

    def _announce(
        self, field: str, value: dict, but: str = "", roles: Sequence[str] = ROLES
    ) -> None:
        """Pushed to every rank and mover of `roles` (but `but`): new or gone exports, gen sources (None: gone) -- one
        message object for them all, which the server packs once (DirectoryServer._route: a gen source is 1.27 MB,
        one run pushed each to 11 movers)."""
        msg = {"op": "hello", field: value}
        for p, i in self.peers.items():
            if p != but and i["role"] in roles:
                self._send(p, msg)

    def _device_arena(self, msg: dict, peer: str, machine: str, export: dict) -> Optional[str]:
        """A rank's device arena: its export keyed `<machine>/gpu<device>`, grains under NUMA 65536 + device. Refused
        (answered here) when it names another machine than the rank's. Its objects go when the rank leaves; the
        mover cannot CPU-check its grains, so a landing in it is checked by its writer's read-back, and no window
        (signed by the mover) goes there."""
        if str(export.get("machine", "")) != machine or export.get("kind") != "cumem_device":
            self._count("refused_device_export")
            self._reply(
                msg,
                REFUSED,
                error=f"a device arena of {export.get('machine')!r} ({export.get('kind')!r}) "
                f"in the hello of a rank on {machine!r}",
            )
            return None
        key = f"{machine}/gpu{int(export.get('device', -1))}"
        try:
            before = set(self.arenas)
            self._add_arena(machine, export)
        except (ValueError, KeyError, TypeError) as exc:
            self._reply(msg, REFUSED, error=str(exc))
            return None
        for k in set(self.arenas) - before:
            self.arenas[k].owner, self.arenas[k].arena_id = peer, key
        self.exports[key] = export
        self._announce("exports", {key: export}, peer)
        return key

    def _gen_sources(self) -> Dict[str, dict]:
        """Every generation rank's gen source so far, by "instance/rank": what the movers pull gen_reads through."""
        return {
            f"{i['instance']}/{i['rank']}": i["gen_source"]
            for i in self.peers.values()
            if i["role"] == "gen" and i.get("gen_source")
        }

    def _set_layout(self, doc: dict) -> None:
        fa = [g for g in doc["groups"] if g[1] is None]
        win = [g for g in doc["groups"] if g[1] is not None]
        if len(fa) == 1:
            self.fa_group = int(fa[0][0])
            self.fa_page_bytes = sum(int(r[0]) for r in fa[0][2])
            self.fa_grains = grains_for(self.fa_page_bytes)
        if len(win) == 1:
            self.win_group = int(win[0][0])
            self.win_grains = grains_for(sum(int(r[0]) for r in win[0][2]))
        self.regions = {int(g[0]): [str(r[2]) for r in g[2]] for g in doc["groups"]}
        if doc.get("tpb"):
            self.tokens_per_block = int(doc["tpb"])

    def _eta(self, s: _Seg) -> float:
        if s.task is not None:
            return self.plan_eta_s
        return self.gen_eta_s

    def _on_lookup(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, error="released request id")
            return
        now = self.clock()
        req = self.reqs.get(rid)
        if req is not None and req.handed:
            self._reply(msg, REFUSED, rid=rid, error="this request was handed off")
            return
        if req is None or req.chain != payload:
            if req is not None and (req.grants or req.win is not None or req.tasks):
                self._reply(msg, REFUSED, rid=rid, error="a bound request cannot change its chain")
                return
            req = self._new_req(rid, payload, msg.get("peer"))
        req.peer, req.at = msg.get("peer"), now
        n = req.n
        max_end = min(int(msg.get("max_end", n - 1)), n)
        tail = max(
            0, int(msg.get("tail", 0) or 0)
        )  # the rank's rewind tail, blocks (0: exact ends only)
        walk = self._walk(req.chain, n)
        fa = host = resume = ready = 0
        wait_s = worst = 0.0
        all_host = True
        segs, keep = [], 0
        all_ready = True
        resume_unit = None
        resume_tail = ready_tail = (
            None  # the own tails of the ends whose windows resume / ready read
        )
        noeta: List[
            bool
        ] = []  # per row of segs: not readable and nothing of it on its way (no_eta)
        win_noeta = False  # the resume end's window not landed and nobody writing it
        resume_sup = (
            False  # (the end whose window a resume reads: a superseded one kept, keep_superseded)
        )
        resume_anchor = 0  # (... a first prompt's end: `_Unit.anchor`)
        tail_missed = False  # (a rewind point no deeper end's own tail holds)
        for s, k in walk:
            if self._src_q and self._seg_quarantined(s):
                self._count("lookup_source_quarantined")
                break  # (its source is quarantined: what the pool has there is not offered, I84)
            owned = s.owner == HOST and s.state == OWNED
            vic = self.victims is not None and s.owner == VICTIM and self.victims.readable(s.key)
            gen = None if owned or vic else self._gen_readable(s)
            if "I5" in self.ablate and not owned and not vic and gen != "ready":
                break
            w = (
                0.0
                if owned or vic or gen == "ready"
                else self.sig_eta_s
                if gen == "unsigned"
                else self._eta(s)
            )
            worst = max(worst, w)
            fa = s.start + k
            all_host = all_host and owned
            all_ready = all_ready and (owned or vic or gen == "ready")
            if all_host:
                host = fa
            where = (
                s.host.machine
                if s.host is not None
                else self.victims.where(s.key)
                if vic
                else self.peers.get(self.gen_peers.get(self._readable_copy(s).gen), {}).get(
                    "machine", ""
                )
                if gen
                else ""
            )
            segs.append([s.start, k, s.owner, where, s.version, round(w, 3)])
            noeta.append(
                not (owned or vic or gen == "ready") and (gen == "unsigned" or s.task is None)
            )
            if k < s.n:
                break
            u = self.by_end.get(s.hashes[-HB:])
            if u is None or not u.live or u.end != fa:
                continue
            self._touch(u, now, client=True)  # (a lookup)
            if fa > max_end or u.win.state == LEAVING:
                continue
            win_owned = u.win.state == OWNED
            if "I5" in self.ablate and not win_owned:
                continue
            resume, keep, resume_tail = fa, len(segs), u.win.tail
            wait_s = max(worst, 0.0 if win_owned else self.win_eta_s)
            win_noeta = not win_owned and u.win.task is None
            resume_sup, resume_anchor = u.superseded is not None, u.anchor
            if all_ready and win_owned:
                ready, ready_tail = fa, u.win.tail
        point = min(fa, max_end)
        seg = (
            self._seg_at(walk, point) if tail and point > resume else None
        )  # (an end at the point: that one)
        if seg is not None:
            # The rewind (mainline's WINDOW_REWIND_TAIL): an end at most its own tail (`_own_tail`) deeper than where
            # this chain leaves the tables holds, in its window snapshot, the window of every point of that tail -- so
            # the request resumes at that point (`unit`: the end whose window it reads), not at an end further back.
            u, deeper = self._tail_end(seg, point, tail)
            if u is not None:
                self._touch(u, now, client=True)
                win_owned = u.win.state == OWNED
                resume, keep, resume_unit, resume_tail = point, len(segs), u, u.win.tail
                wait_s = max(worst, 0.0 if win_owned else self.win_eta_s)
                win_noeta = not win_owned and u.win.task is None
                resume_sup, resume_anchor = u.superseded is not None, u.anchor
                self._count("rollback_lookups")
                if all_ready and win_owned:
                    ready, ready_tail = point, u.win.tail
            else:
                tail_missed = True
                self._union_needed(
                    point, resume, deeper, tail, max(0, int(msg.get("window", 0) or 0))
                )
        if ready == resume:
            wait_s = 0.0
        no_eta = resume > ready and (
            any(noeta[:keep]) or win_noeta
        )  # (past `ready`: a guess, no landing or pull)
        if no_eta:
            self._count("lookup_no_eta_waits")
        if resume_sup:
            self._count(
                "superseded_hits"
            )  # (a lookup resumes from a superseded end kept: keep_superseded)
        if resume_anchor:
            self._count(
                "anchor_hits"
            )  # (a lookup resumes from a first prompt's end -- a measurement, every mode)
            if resume_anchor == 2:
                self._count(
                    "anchor_kept_hits"
                )  # (... one keep_superseded kept past its successor's landing)
        self._count("lookup_resume" if resume else "lookup_miss")
        if resume > ready:
            self._count("lookup_wait")
        extra = (
            {} if resume_unit is None else {"unit": resume_unit.uid, "unit_end": resume_unit.end}
        )
        if self.no_end_why:
            extra["no_end_why"] = self._no_end_why(req.chain, fa, resume, max_end, tail_missed)
        if (
            resume and resume_tail is not None
        ):  # an end with its own tail: the snapshot a resume there reads
            extra["resume_tail"] = resume_tail
        if ready and ready_tail is not None:
            extra["ready_tail"] = ready_tail
        self._reply(
            msg,
            OK,
            rid=rid,
            blocks=n,
            fa=fa,
            host=host,
            resume=resume,
            ready=ready,
            wait_s=round(wait_s, 3),
            no_eta=no_eta,
            segs=segs[:keep],
            **extra,
        )

    def _no_end_why(
        self, chain: bytes, fa: int, resume: int, max_end: int, tail_missed: bool
    ) -> Optional[str]:
        """`no_end_why`: why the rows a lookup found owned past its resume point, up to `fa`, have no end to resume at
        -- the end at `fa` was superseded (`_gone_end` stale_delete), went otherwise (given_up: evicted, lost; or its
        window is leaving), a rewind point no deeper end's own tail holds (outside_tail), or there never was an end
        there (never_end); None: nothing owned past it, or an end is there past the client's max_end. Counted
        lookup_no_end_<why>."""
        if fa <= resume:
            return None
        key = chain[(fa - 1) * HB : fa * HB]
        u = self.by_end.get(key)
        if u is not None and u.live and u.end == fa:
            if fa > max_end:
                return None  # (the client held its lookup below it)
            why = "given_up"  # (its window is leaving)
        else:
            gone = self._gone_end.get(key)
            why = (
                ("superseded" if gone == "stale_delete" else "given_up")
                if gone is not None
                else "outside_tail"
                if tail_missed
                else "never_end"
            )
        self._count(f"lookup_no_end_{why}")
        return why

    @staticmethod
    def _walk_to(walk: List[Tuple["_Seg", int]], point: int) -> List[Tuple["_Seg", int]]:
        """A chain's walk cut at `point` blocks: what `_walk(chain, point)` gives (matching is block by block from the
        chain's start, so a longer walk's first `point` blocks are the shorter one's)."""
        out, b = [], 0
        for s, k in walk:
            if b >= point:
                break
            k = min(k, point - b)
            out.append((s, k))
            b += k
        return out

    @staticmethod
    def _seg_at(walk: List[Tuple["_Seg", int]], point: int) -> Optional["_Seg"]:
        """The segment of a chain's walk that holds the chain's block `point - 1` (every end on its path shares the
        chain's blocks up to `point`), or None."""
        for s, k in walk:
            if s.start < point <= s.start + k:
                return s
        return None

    @staticmethod
    def _tail_holds(end: int, point: int, tail: int) -> bool:
        """Whether the window snapshot of an end at `end` -- the end's window and its rewind tail, as the context
        ranks write it (the connector's endpoint unit) -- holds the window of a resume at `point` on its path."""
        return end - tail <= point <= end

    @staticmethod
    def _own_tail(u: "_Unit", tail: int) -> int:
        """How far below its end `u`'s window snapshot holds every point's window: the tail its writer declared
        (`win_tail` at its bind: the blocks it computed past its resume point, at most the rank's), else the rank's
        `tail` (a writer that declares none)."""
        return tail if u.win.tail is None else min(tail, u.win.tail)

    def _tail_end(
        self, seg: "_Seg", point: int, tail: int
    ) -> Tuple[Optional["_Unit"], Optional["_Unit"]]:
        """(a live end on whose path `seg` lies -- the segment holding the chain's block `point - 1` -- and whose own
        rewind tail holds `point`, one whose window is owned first; else the nearest such end that is deeper than its
        tail reaches, for the union readout). At most TAIL_SCAN of the segment's units are looked at (counted past
        that)."""
        best, deeper = None, None
        for i, uid in enumerate(seg.units):
            if i >= TAIL_SCAN:
                self._count("rollback_scan_capped")
                break
            u = self.units.get(uid)
            if u is None or not u.live or u.win.state == LEAVING:
                continue
            if not self._tail_holds(u.end, point, self._own_tail(u, tail)):
                if u.end > point and (deeper is None or u.end < deeper.end):
                    deeper = u
                continue
            if u.win.state == OWNED:
                return u, None
            best = best or u
        return best, (None if best is not None else deeper)

    def _union_needed(
        self, point: int, resume: int, deeper: Optional["_Unit"], tail: int, window: int
    ) -> None:
        """The open item: no single end's snapshot holds the window of `point`, but the exact end
        the lookup falls back to (`resume`) and the nearest deeper end on the path (`deeper`) would together -- the
        window [point - window, point) starts inside the first one's snapshot and the second one's reaches down to
        the first one's end. Counted (rollback_union_needed, and the blocks such a resume would gain), never served.
        `window`: the rank's window below a point in blocks, sinks aside (0: not counted)."""
        if (
            window
            and resume
            and deeper is not None
            and point - window < resume
            and deeper.end - self._own_tail(deeper, tail) - window <= resume
        ):
            self._count("rollback_union_needed")
            self._count("rollback_union_blocks", point - resume)

    def _on_bind(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, error="released request id")
            return
        now = self.clock()
        req = self.reqs.get(rid)
        if (
            req is not None
            and payload
            and req.chain != payload
            and (req.grants or req.win is not None or req.tasks)
        ):
            self._reply(msg, REFUSED, rid=rid, error="a bound request cannot change its chain")
            return
        if req is None or (payload and req.chain != payload):
            if not payload:
                self._reply(msg, GONE, rid=rid, error="no chain: look the request up first")
                return
            req = self._new_req(rid, payload, peer)
        if req.handed:
            self._reply(msg, REFUSED, rid=rid, error="this request was handed off")
            return
        req.peer, req.at = peer, now
        req.mode = str(msg.get("mode", "unique"))
        want = max(0, min(int(msg.get("hit", 0)), req.n))
        frm = int(msg.get("from", 0))
        walk = self._walk(req.chain, req.n)
        unit = None
        tail_uid = msg.get(
            "unit"
        )  # a point in a deeper end's rewind tail: that end's window (the lookup's `unit`)
        if want > 0 and tail_uid is not None:
            u = self.units.get(int(tail_uid))
            seg = self._seg_at(walk, want)
            # still that end, still on this chain's path up to the point (it may have gone since the lookup: a bind
            # short of it then, the load-failure path)
            if (
                u is not None
                and u.live
                and u.win.state != LEAVING
                and seg is not None
                and u.uid in seg.units
            ):
                unit = u
            else:
                self._count("rollback_bind_gone")
        elif want > 0:
            for s, k in walk:
                if k == s.n and s.start + s.n == want:
                    u = self.by_end.get(s.hashes[-HB:])
                    if u is not None and u.live and u.end == want and u.win.state != LEAVING:
                        unit = u
                    break
        tail_bind = (
            unit is not None and unit.end != want
        )  # reads [0, want) of the chain and that end's window
        if tail_bind:
            self._count("rollback_binds")
        if unit is not None:
            req.tail_resume = tail_bind
        if req.mode != "copy" and frm == 0 and req.predicted is None:  # (a tail bind moves nothing)
            req.predicted = self._predict(
                req, None if tail_bind else unit, walk, want, int(msg.get("max_new") or 0)
            )
        inclusive = req.predicted == "inclusive"
        g = _Grant()
        g.gid, g.rid, g.reads, g.moves, g.pinned, g.loaded, g.handed, g.dead, g.peer = (
            next(self._ids),
            rid,
            [],
            [],
            True,
            False,
            False,
            False,
            peer,
        )
        g.gen_reads, g.ctx, g.victim_rows, g.used, g.span, g.egress = (
            [],
            set(),
            [],
            None,
            (frm, frm),
            [],
        )
        gat: List[
            List[float]
        ] = []  # gen_read_at: per gen_reads row [at_s, done_s] (its rank's egress booking)
        reads, sigs, pages = [], [], []
        greads, gsigs, gpages = (
            [],
            [],
            [],
        )  # gen_reads: from a gen rank's HBM, after the host reads and the window
        vreads, vsigs, vpages, vwin = (
            [],
            [],
            [],
            None,
        )  # victim pages: from a lender's lent pages, after the gen reads
        wait = None
        hit = 0
        if unit is not None:
            req.resume = unit
            self._touch(unit, now, reused=True, client=True)
            hit = want
            for s, k in walk:
                if s.start >= want:
                    break
                if s.start + s.n <= frm:
                    continue
                if self._src_q and self._seg_quarantined(s):
                    self._count("bind_source_quarantined")
                    hit = (
                        s.start
                    )  # (its source is quarantined: shorter, the load-failure path, I84)
                    break
                owned = s.owner == HOST and s.state == OWNED and s.host is not None
                if (
                    not owned
                    and self.victims is not None
                    and s.owner == VICTIM
                    and self.victims.readable(s.key)
                ):
                    self.victims.seg_read(
                        s, vreads, g
                    )  # the reader checks the slots' generations; g reads the row
                    vsigs.append(s.sigs)
                    vpages.append((s, s.n))
                    req.sigs[s.start * SIG_BYTES : (s.start + s.n) * SIG_BYTES] = s.sigs
                    req.known[s.start : s.start + s.n] = b"\x01" * s.n
                    s.last_use = now
                    continue
                if not owned:
                    gen = self._gen_readable(s)
                    if (
                        gen == "ready"
                    ):  # on gen, not landed: read where it is, a read count holds the pages
                        # booked on its GPU's egress behind the reads booked before (never a `wait`: a 256 MiB
                        # a round trip timed out every gen-held tail past ~20 k blocks) -- the answer says when
                        cp = self._readable_copy(s)  # (its owner's copy, or its move bridge)
                        key = "/".join(map(str, cp.gen))
                        nbytes = s.n * self.fa_page_bytes
                        if (
                            not self.egress_book
                        ):  # (off: what the bucket holds, a wait past it -- landed by then,
                            wait_s = self.egress.take(key, nbytes, now)  # it is read from the host)
                            if wait_s > 0:
                                self._count("gen_egress_waits")
                                self._count("gen_egress_wait_us", int(wait_s * 1e6))
                                wait, why = (
                                    [s.start, round(wait_s, 6), "egress", False],
                                    "gen_egress",
                                )
                                break
                            at_s = done_s = 0.0
                        else:
                            at_s, done_s = self.egress.reserve(key, nbytes, now)
                            g.egress.append((key, nbytes))
                            self._count("gen_egress_booked_bytes", nbytes)
                        if at_s > 0:
                            self._count("gen_egress_queued")
                            self._count("gen_egress_queued_us", int(at_s * 1e6))
                        rows_before = len(greads)
                        if self._in_quiet(
                            str(cp.gen[0])
                        ):  # reads go on in quiet: part of the baseline
                            self._count("gen_reads_in_quiet_bytes", s.n * self.fa_page_bytes)
                        src = self.reqs.get(s.rid)
                        if self.gen_writeback == "pull_lazy" and src is not None and src.ended:
                            self._count(
                                "lazy_read_blocks", s.n
                            )  # a next turn served from a held finished chain
                            self._count("lazy_read_bytes", s.n * self.fa_page_bytes)
                        self._gen_read(g, s, greads)
                        if len(greads) > rows_before:
                            gat.append([at_s, done_s])
                        else:  # (the row it joined: from its first part's start to its last part's end)
                            gat[-1] = [min(gat[-1][0], at_s), max(gat[-1][1], done_s)]
                        if not tail_bind and self._gen_moves(
                            req, unit, s, inclusive
                        ):  # (a tail bind never moves)
                            s.move_by = (
                                rid  # taken along by this load: never pulled from that rank now
                            )
                            req.gen_moves.append(s)
                            self._gen_move_t0.setdefault(rid, now)
                            self._count("gen_move_bound_blocks", s.n)
                        gsigs.append(s.sigs)
                        gpages.append((s, s.n))
                        use = min(
                            s.n, want - s.start
                        )  # a tail bind's last segment: only up to its point
                        req.sigs[s.start * SIG_BYTES : (s.start + use) * SIG_BYTES] = s.sigs[
                            : use * SIG_BYTES
                        ]
                        req.known[s.start : s.start + use] = b"\x01" * use
                        s.last_use = now
                        continue
                    if (
                        gen == "unsigned"
                    ):  # its writer's sig is not in yet (the mover's own connection): wait
                        self._count("gen_read_wait_sig")
                        wait, why = (
                            [s.start, self.sig_eta_s, "sig", True],
                            "gen_unsigned",
                        )  # (no landing ETA)
                    elif s.state == LANDING and "I5" not in self.ablate:
                        wait = [
                            s.start,
                            round(self._eta(s), 3),
                            f"landing_{s.owner}",
                            s.task is None,
                        ]  # (no ETA:
                        why = f"landing_{s.owner}"  # no pre-copy or pull of it on its way -- gen_eta_s a guess)
                    else:
                        hit = s.start  # gone since the lookup: shorter (the load-failure path)
                    break
                h = s.host
                self._read(h)
                self._count_read(h)
                self._count(
                    "load_host_blocks", s.n
                )  # (beside gen_read_blocks: the share of loads served from gen)
                s.last_use = now
                move = (
                    not inclusive and not tail_bind and self._moves(req, unit, s)
                )  # a tail bind never moves
                if (
                    not move and self.load_is_move
                ):  # why it stays on the host to the hand-off (dup_ctx_inflight)
                    self._count(
                        f"bind_keep_{self._keep_reason(req, unit, s, inclusive, tail_bind)}_blocks",
                        s.n,
                    )
                if move:
                    s.move_by = rid
                    g.moves.append((s, h))
                    if (
                        self.load_is_move and "I32" in self.ablate
                    ):  # released at its bind, before any check
                        self._to_ctx(s, req, g, h)
                else:
                    g.reads.append(h)
                reads.append([s.start, s.n, h.machine, h.arena.numa, int(move), h.wire()])
                sigs.append(s.sigs)
                pages.append((s, s.n))
                if s.full():
                    use = min(
                        s.n, want - s.start
                    )  # a tail bind's last segment: only up to its point
                    req.sigs[s.start * SIG_BYTES : (s.start + use) * SIG_BYTES] = s.sigs[
                        : use * SIG_BYTES
                    ]
                    req.known[s.start : s.start + use] = b"\x01" * use
            win = None
            if frm <= want and wait is None and hit == want:
                w = unit.win
                if w.state == OWNED and w.host is not None:
                    self._read(w.host)
                    self._count_read(w.host)
                    g.reads.append(w.host)
                    win = [want, w.host.machine, w.host.arena.numa, w.pages, w.host.wire()]
                    sigs.append(w.sigs)
                    pages.append((w, w.pages))
                elif (
                    self.victims is not None
                    and w.state == OWNED
                    and self.victims.readable(w.key)
                    and not (
                        self._src_q and self._quarantined_src("victim", self._lender_of(w.key))
                    )
                ):
                    vwin = self.victims.win_read(want, w, g)
                    vpages.append((w, w.pages))
                elif "I5" not in self.ablate:
                    wait, why = (
                        [want, self.win_eta_s, "window", w.task is None],
                        "window",
                    )  # (no ETA: no write of it)
                else:
                    hit = 0
        else:
            win = None
            if want > 0:
                self._count("bind_short")
        served = wait[0] if wait is not None else hit
        req.granted = max(req.granted, served)
        if (
            frm == 0 and req.miss is None
        ):  # counted at the hand-off, past what it loaded -- from the tables as it
            req.miss = self._misses(
                req, served
            )  # found them: its own write rows below are not what the pool missed
        write = None
        fa_write = []
        if frm == 0 and int(msg.get("win_pages", 0) or 0) > 0:
            if req.win is None:
                write = self._win_write(req, int(msg["win_pages"]), peer, now, msg.get("win_tail"))
            elif (
                req.win.unit is None and req.win.task is not None and req.win.task.tid in self.tasks
            ):
                write = self._write_info(
                    req.win
                )  # a bind again (its first answer was lost): the same target
        if frm == 0 and (
            req.mode == "copy" or inclusive
        ):  # the context rank writes the new blocks (I15)
            # A bind again: the rank writes the targets it got first; one whose row left since is not answered (its
            # grains wait for the rank's copied, which finds nothing to check, I3).
            old = [t for t in req.tasks.values() if t.kind == "fa"]
            if old:
                fa_write = [self._fa_info(t) for t in old if t.parts]
            elif (
                req.mode != "copy" and self._landing_over()
            ):  # landing_cap_share: no host write now -- its new
                req.predicted = "capped"  # blocks are its rank's at the hand-off (not "inclusive": its rows are made
                self._count("landing_cap_fa_skipped")  # there, `news`), pulled after its decode
            else:
                if req.mode != "copy" and int(msg.get("fa_ahead") or 0) > 0:
                    req.fa_ahead = int(
                        msg["fa_ahead"]
                    )  # (FA write ahead: the first fa_ahead segments now)
                fa_write = self._fa_writes(req, peer, now)
        g.span = (frm, served)
        if g.reads or g.moves or g.gen_reads or vpages:
            self.grants[g.gid] = g
            req.grants[g.gid] = g
            req.loads[g.gid] = (
                pages + gpages + vpages
            )  # grant order: FA reads, the window, gen reads, victim reads
        else:
            g.gid = 0
        status = (
            WAIT
            if (
                wait is not None
                and not reads
                and not greads
                and win is None
                and not vreads
                and vwin is None
            )
            else OK
        )
        self._count("bind_moves", len(g.moves))
        self._count("bind_copies", len(g.reads))
        if wait is not None:
            self._count("bind_wait")
            self._count(
                f"bind_wait_{why}"
            )  # (bind_wait_by on the stats line: what it waited for, by owner)
            if wait[3]:
                self._count("bind_no_eta_waits")  # (not bind_wait_*: bind_wait_by is by reason)
        vwin_sigs = [unit.win.sigs] if vwin is not None else []
        extra = {"victim_reads": vreads, "victim_win": vwin} if self.victims is not None else {}
        if greads:  # every gen read's booking: when it may start, by when it is covered at its rank's egress rate
            extra["gen_read_at"] = [[round(a, 6), round(d, 6)] for a, d in gat]
        if (
            greads or wait is not None
        ):  # the grant's own end: its gen reads covered (and the waited segment's eta)
            ends = [d for _, d in gat] + ([float(wait[1])] if wait is not None else [])
            extra["eta_s"] = round(max(ends), 6)
            extra["eta_bytes"] = sum(n for _, n in g.egress)
        self._reply(
            msg,
            status,
            b"".join(sigs + gsigs + vsigs + vwin_sigs),
            rid=rid,
            grant=g.gid,
            version=self._v,
            hit=hit,
            reads=reads,
            gen_reads=greads,
            wait=wait,
            win=win,
            write=write,
            fa_write=fa_write,
            **extra,
        )

    def _gen_read(self, g: _Grant, s: _Seg, rows: list) -> None:
        """`s` read from its gen rank's HBM by grant `g` -- its owner's copy, or its move bridge
        (`_readable_copy`): that copy's read count holds those pages until load_done (I16); consecutive segments of
        one copy's generation go in one gen_reads row."""
        cp = self._readable_copy(s)
        if cp is s.bridge:
            self._count("dup_move_bridge_reads")
            self._count("dup_move_bridge_read_blocks", s.n)
        cp.readers += 1
        g.gen_reads.append(cp)
        inst, rank = cp.gen
        row = rows[-1] if rows else None
        if (
            row is not None
            and row[2:5] == [inst, rank, cp.generation]
            and row[0] + row[1] == s.start
        ):
            row[1] += s.n
            row[5][str(self.fa_group)] += cp.pages
        else:
            rows.append(
                [s.start, s.n, inst, rank, cp.generation, {str(self.fa_group): list(cp.pages)}]
            )
        self._count("gen_read_blocks", s.n)
        machine = self.peers.get(self.gen_peers.get(cp.gen), {}).get("machine", "")
        for key in (machine, f"{machine}/gen{rank}"):
            self._read_bytes[key] = self._read_bytes.get(key, 0) + s.n * self.fa_page_bytes

    def _count_read(self, h: _Host) -> None:
        """Bytes granted to readers, per machine and per forwarding card (G1 readout: read rates)."""
        a = h.arena
        for seg, _, n in h.runs:
            for key in (
                a.machine,
                f"{a.machine}/card{a.forward[seg] if seg < len(a.forward) else -1}",
            ):
                self._read_bytes[key] = self._read_bytes.get(key, 0) + n * GRAIN_BYTES

    def _misses(self, req: _Req, served: int) -> List[List]:
        """Why blocks [served, n) of the chain are not served now, as [first, count, reason] (`MISS_REASONS`): rows
        the pool has -- landing (or a gen copy not signed yet: other_unsigned), or owned but past every end that
        could resume them (the lost end's reason, else other: structural) -- then rows it had (their loss), up to the
        first block it never had. A row behind an unservable one has that one's reason."""
        out: List[List] = []
        cause, pending, b, forked = None, [], served, False
        for s, k in self._walk(req.chain, req.n):
            hi = s.start + k
            b = hi
            if hi <= served:
                continue
            row = [max(s.start, served), hi - max(s.start, served), cause]
            out.append(row)
            if cause is None:
                vic = (
                    self.victims is not None and s.owner == VICTIM and self.victims.readable(s.key)
                )
                gen = "ready" if vic else self._gen_readable(s)
                if not (s.owner == HOST and s.state == OWNED) and gen != "ready":
                    cause = row[2] = "other_unsigned" if gen == "unsigned" else "not_landed"
                    for r in pending:
                        r[2] = "other"
                    pending = []
                else:
                    pending.append(row)
                    key = req.chain[(hi - 1) * HB : hi * HB]
                    lost = self._gone_end.get(key)
                    if lost is not None:  # an end that could have resumed these is gone
                        if (
                            self._early_gone and key in self._early_gone
                        ):  # ... retired early (early_supersede): a
                            if not forked:  # turn that would have resumed there (a fork, a retry) -- once a request
                                forked = True
                                self._count("superseded_early_fork")
                            self._count("superseded_early_fork_blocks", sum(r[1] for r in pending))
                        for r in pending:
                            r[2] = lost
                        pending = []
            if k < s.n:
                break
        for r in pending:
            r[2] = "other"  # structural: owned, but no end there to resume at
        while b < req.n:
            rec = self._gone.get(req.chain[b * HB : (b + 1) * HB])
            if rec is None:
                break  # never in the pool from here on: new blocks
            n = min(rec[1], req.n - b)
            out.append([b, n, cause or rec[0]])
            b += n
        return out

    def _ctx_valve(self, req: _Req) -> Optional[str]:
        """The room valve of a context rank's writes for `req` (`ctx_write_valve`, I56), or None."""
        return req.rid if self.ctx_write_valve and "I56" not in self.ablate else None

    def _win_write(self, req: _Req, pages: int, peer: str, now: float, tail=None) -> Optional[dict]:
        """The new end's window snapshot: written by the context rank into its own machine's arena (I15), its NUMA
        node first; no room there after evicting there -- and, with the valve (`ctx_write_valve`), after giving up
        the oldest still-landing leaf there: no write (the request registers no end). `tail`: the bind's
        `win_tail` -- the end's own rewind tail (None: not declared)."""
        cands = [
            (a, w) for a, w in self._writer_arenas(peer) if a.owner is None
        ]  # the mover signs windows
        got = self._alloc(
            cands,
            pages,
            self.win_grains,
            valve=self._ctx_valve(req),
            kind="ctx_win",
            keep=req.chain,
        )
        if got is None:
            self._count("win_no_room")
            self._count(
                "win_no_room_"
                + (
                    "no_arena"
                    if not cands
                    else "valve_off"
                    if self._ctx_valve(req) is None
                    else "nothing_to_give_up"
                )
            )
            req.gone_why = req.gone_why or "win_no_room"
            if (
                self.record_events
            ):  # (the world checks that nothing it could have evicted or given up was there: I56)
                self._event(
                    "ctx_no_room",
                    rid=req.rid,
                    what="win",
                    **self._no_room_evidence(cands, pages * self.win_grains),
                )
            return None
        arena, runs = got
        w = _Win()
        w.key, w.end, w.pages, w.sigs, w.state = (
            req.chain[(req.n - 1) * HB : req.n * HB],
            req.n,
            pages,
            b"",
            LANDING,
        )
        w.unit, w.rid, w.last_use = None, req.rid, now
        w.tail = None if tail is None else max(0, int(tail))
        self._bump(w)
        w.host = self._new_host(arena, runs, pages, self.win_grains, peer)
        w.host.obj = w
        t = self._new_task("win", req, peer, arena, req.n, self._write_deadline(now))
        t.parts.append((w, w.host))
        self._landing_add(t, w.host)
        t.count = pages
        w.task = t
        req.win = w
        return self._write_info(w)

    def _no_room_evidence(self, cands: Sequence[Tuple[GrainArena, float]], need: int) -> dict:
        """record_events: what a context rank's write that found no room found -- its candidate arenas, the grains it
        needed, each one's free grains, and the ends evictable there (the world checks it is none: a write drops its
        window or rows only once no whole older end unit, window and FA, is left to evict -- I56)."""
        arenas = [a for a, _ in cands]
        return {
            "arenas": [a.key for a in arenas],
            "need": need,
            "free": [a.free for a in arenas],
            "evictable": [
                u.key
                for u in self.units.values()
                if self._evictable(u) and any(self._touches(u, a) for a in arenas)
            ],
        }

    def _write_deadline(self, now: float) -> float:
        """A context rank's write of a request that has not handed off: no wall-clock deadline while its writer lives
        (a prefill can run for minutes: in one run 1.7 % over 30 s, the longest 701 s) -- `write_cap_s` at
        most; its hand-off times it (`_writes_due`). I52 ablated: win_timeout_s from now."""
        return now + (self.win_timeout_s if "I52" in self.ablate else self.write_cap_s)

    def _writes_due(self, req: _Req, now: float) -> None:
        """`req` handed off: what its context rank still has to report of its writes is due win_timeout_s from now."""
        for t in req.tasks.values():
            if t.kind in ("win", "fa") and t.state == "planned":
                t.deadline = min(t.deadline, now + self.win_timeout_s)

    def _writing(self, req: _Req) -> bool:
        """`req` has not handed off, its writer lives and it has grants, tasks or a window (in flight, or landed and
        its hand-off on its way): a long prefill, not a forgotten request."""
        return req.peer in self.peers and bool(
            req.grants or req.tasks or (req.win is not None and req.win.state != LEAVING)
        )

    @staticmethod
    def _age_bucket(age: float) -> str:
        return (
            "le30s"
            if age <= 30
            else "le120s"
            if age <= 120
            else "le600s"
            if age <= 600
            else "gt600s"
        )

    @staticmethod
    def _write_info(w: _Win) -> dict:
        t = w.task
        return {
            "task": t.tid,
            "version": t.stamp,
            "end": w.end,
            "machine": w.host.machine,
            "numa": w.host.arena.numa,
            "pages": w.pages,
            "runs": w.host.wire(),
        }

    @staticmethod
    def _fa_info(t: _Task) -> list:
        s, h = t.parts[0]
        return [t.tid, t.stamp, s.start, s.n, h.machine, h.arena.numa, h.wire()]

    def _fa_writes(self, req: _Req, peer: str, now: float) -> List[list]:
        """Copy mode, and a unique chain predicted inclusive: the request's new FA blocks are written by the context
        rank into its own machine's arena now (I15); what does not fit there after evicting there -- and, with the
        valve (`ctx_write_valve`), after giving up the oldest still-landing leaves there -- is not written (those
        blocks register no end: fa_no_room, its blocks)."""
        walk = self._walk(req.chain, req.n)
        if walk and walk[-1][1] < walk[-1][0].n:
            self._split(walk[-1][0], walk[-1][1])
        start = walk[-1][0].start + walk[-1][1] if walk else 0
        if (
            req.fa_ahead > 0
        ):  # FA write ahead: the first fa_ahead segments now, the rest as the rank writes (`fa_more`)
            return self._fa_plan(req, peer, now, start, self._fa_ahead_end(req, start))
        cands = self._writer_arenas(peer, device=self.device_fa)  # device arenas too
        out = []
        fresh = self._new_run(req, start, CTX, now)
        valve = (
            self._valve_bind.pop(req.rid, None) is not None
        )  # (hold_bind_per_rank made it inclusive)
        paused = (
            self._pause_bind.pop(req.rid, None) is not None
        )  # (keep_flow's pause valve made it inclusive)
        if paused:
            self._pause_pred[req.rid] = now
            ctx = str(self.peers.get(peer, {}).get("name") or peer)
        for i, s in enumerate(fresh):
            got = self._alloc(
                cands,
                s.n,
                self.fa_grains,
                valve=self._ctx_valve(req),
                kind="ctx_fa",
                keep=req.chain,
            )
            if got is None:
                if valve:  # the valve's own chain found no room on its context machine: the pool's loss, counted
                    lost = sum(x.n for x in fresh[i:])
                    self._count("dropped_on_hold_cap_blocks", lost)
                    self._count("dropped_on_hold_cap_bytes", lost * self.fa_page_bytes)
                self._count("fa_no_room")
                self._count(
                    "fa_no_room_"
                    + (
                        "no_arena"
                        if not cands
                        else "valve_off"
                        if self._ctx_valve(req) is None
                        else "nothing_to_give_up"
                    )
                )
                self._count("fa_no_room_blocks", sum(x.n for x in fresh[i:]))
                req.gone_why = req.gone_why or "fa_no_room"
                if self.record_events:
                    self._event(
                        "ctx_no_room",
                        rid=req.rid,
                        what="fa",
                        **self._no_room_evidence(cands, s.n * self.fa_grains),
                    )
                for x in fresh[i:]:  # none of the rest is written either: no rows left behind
                    self._drop_seg(x)
                break
            arena, runs = got
            h = self._new_host(arena, runs, s.n, self.fa_grains, peer)
            h.obj = s
            t = self._new_task(
                "fa", req, peer, arena, s.start, self._write_deadline(now)
            )  # written with the window
            t.parts.append((s, h))
            self._landing_add(t, h)
            t.count = s.n
            s.task = t
            req.owned.append(s)
            out.append(self._fa_info(t))
            if valve:
                self._valve_tasks[t.tid] = (now, s.n)
                self._count("valve_bind_ctx_write_blocks", s.n)
            if paused:  # keep_flow: the host copy the pause has this context rank write (per rank: ctx_write_bytes)
                self._count("keep_paused_ctx_write_blocks", s.n)
                self._count("keep_paused_ctx_write_bytes", s.n * self.fa_page_bytes)
                self._pause_ctx[ctx] = self._pause_ctx.get(ctx, 0) + s.n * self.fa_page_bytes
        return out

    def _fa_ahead_end(self, req: _Req, frontier: int) -> int:
        """FA write ahead: the end of the rows to have planned once the rank wrote up to `frontier` -- its segment's
        end plus fa_ahead - 1 more segments, at most the chain's end."""
        sb = self.segment_blocks
        return min(req.n, (frontier // sb + req.fa_ahead) * sb)

    def _fa_plan(
        self, req: _Req, peer: str, now: float, start: int, end: int, more: bool = False
    ) -> List[list]:
        """FA write ahead: rows [start, end) of the request's new blocks written by its context rank, each segment a
        task with its own machine's grains now (as `_fa_writes` does for the whole run); req.fa_end follows. A
        segment that finds no room is not planned, nor anything after it (fa_tail: those blocks are the generation
        rank's at the hand-off, pulled after its decode -- never a prefill held for room). `more` (`fa_more`, after
        the bind): a row another request registered there since is left standing -- planning stops before it (its
        hand-off walks through it). Returns the tasks' rows."""
        if end <= start or req.fa_tail:
            return []
        if (
            more and self._landing_over()
        ):  # landing_cap_share: no more host writes now -- the rest is the rank's
            self._count("fa_ahead_capped")
            req.fa_tail = True
            return []
        if more:
            for b in range(start, end):
                if self.segs.get(req.chain[b * HB : (b + 1) * HB]) is not None:
                    self._count("fa_ahead_rows_there")
                    end = b
                    req.fa_tail = True
                    break
            if end <= start:
                return []
        cands = self._writer_arenas(peer, device=self.device_fa)
        out = []
        fresh = self._new_run(req, start, CTX, now, end=end)
        for i, s in enumerate(fresh):
            got = self._alloc(
                cands,
                s.n,
                self.fa_grains,
                valve=self._ctx_valve(req),
                kind="ctx_fa",
                keep=req.chain,
            )
            if got is None:
                self._count("fa_ahead_no_room")
                self._count("fa_ahead_no_room_blocks", req.n - s.start)
                req.fa_tail = True
                for x in fresh[i:]:  # none of the rest is written either: no rows left behind
                    self._drop_seg(x)
                break
            arena, runs = got
            h = self._new_host(arena, runs, s.n, self.fa_grains, peer)
            h.obj = s
            t = self._new_task("fa", req, peer, arena, s.start, self._write_deadline(now))
            t.parts.append((s, h))
            self._landing_add(t, h)
            t.count = s.n
            s.task = t
            req.owned.append(s)
            req.fa_end = s.start + s.n
            out.append(self._fa_info(t))
            self._count("fa_ahead_planned_blocks", s.n)
        return out

    def _on_fa_more(self, msg: dict, payload: bytes) -> None:
        """FA write ahead (the context rank, as it writes): plan its write targets up to fa_ahead segments past
        `frontier` (the first block it has not written). Answer: fa_write rows (as a bind's), end (the planned end),
        done (nothing more will be planned: the chain's end, or a segment found no room)."""
        rid, peer = str(msg.get("rid")), msg.get("peer")
        req = self.reqs.get(rid)
        if self._tombstoned(rid) or req is None or req.handed:
            self._reply(msg, GONE, rid=rid)
            return
        if req.fa_ahead <= 0 or req.predicted != "inclusive" or req.mode == "copy":
            self._reply(msg, REFUSED, rid=rid, error="no FA write ahead for this request")
            return
        frontier = max(0, min(int(msg.get("frontier") or 0), req.n))
        rows = self._fa_plan(
            req, peer, self.clock(), req.fa_end, self._fa_ahead_end(req, frontier), more=True
        )
        self._count("fa_more")
        self._reply(
            msg, OK, rid=rid, fa_write=rows, end=req.fa_end, done=req.fa_tail or req.fa_end >= req.n
        )

    def _new_run(
        self, req: _Req, start: int, owner: str, now: float, end: Optional[int] = None
    ) -> List[_Seg]:
        """New rows for blocks [start, n) of the request's chain (to `end` if given), cut at `segment_blocks`
        boundaries. A row already registered at one of those blocks is behind a hole (rows before it went: no walk
        reaches it) and gives way -- one row per block."""
        n = req.n if end is None else min(req.n, int(end))
        for b in range(start, n):
            old = self.segs.get(req.chain[b * HB : (b + 1) * HB])
            if old is not None and old.start == b:
                self._count("rows_replaced")
                self._lose(old, "replaced")
        out = []
        b = start
        sb = self.segment_blocks
        while b < n:
            e = min(n, (b // sb + 1) * sb)
            out.append(self._new_seg(req.chain, b, e - b, owner, req, now))
            b = e
        return out

    def _on_load_done(self, msg: dict, payload: bytes) -> None:
        g = self.grants.get(int(msg.get("grant", 0) or 0))
        if g is None or g.loaded:
            self._count("late_load_done")
            return
        g.loaded = True
        unreadable = self._unreadable_rows(msg.get("unreadable"))
        read_from = self._grant_sources(g) if self._src_q else set()  # (before its reads go)
        used = self._ranges(msg.get("used"))
        if (
            used == [] and g.egress
        ):  # returned unread (a load given up, a restart): its egress booking goes back
            self._refund(g)
        if used is None:
            self._count(
                "load_done_without_used"
            )  # (its moves fall back to [from, hit) of its bind)
        else:
            g.used = used
            self._unmark_unloaded(g)
        for h in g.reads:
            self._unread(h)
        g.reads = []
        gens, g.gen_reads = g.gen_reads, []
        for cp in gens:
            self._gen_unread(cp)
        if self.victims is not None:
            self.victims.unread(g)
        req = self.reqs.get(g.rid)
        if req is not None and req.resume is not None and req.resume.live:
            self._touch(req.resume, self.clock(), client=True)  # read: not old
        if g.handed or g.dead or "I14" in self.ablate:
            self._unpin(g)
        self._close_grant(g)
        for kind, source, why, blocks in unreadable:
            self._source_unreadable(kind, source, why, blocks, g.rid)
        for src in read_from - {(k, src) for k, src, _, _ in unreadable}:
            self._source_readable(src, "read")  # a clean read of it: readable again

    # ---- unreadable sources (load_done `unreadable`; the context ranks' TRTLLM_KV_POOL_LOAD_LIVENESS) ----

    def _unreadable_rows(self, rows) -> List[Tuple[str, str, str, List[Tuple[int, int]]]]:
        """load_done's `unreadable` [[kind, source, why, [[first, count], ...]], ...] as (kind, source, why, blocks);
        a malformed row is dropped (counted)."""
        out = []
        for row in rows or ():
            try:
                kind, source, why = str(row[0]), str(row[1]), str(row[2] or "failed")
                blocks = [(int(a), int(n)) for a, n in (row[3] if len(row) > 3 else ()) or ()]
            except (TypeError, ValueError, IndexError):
                self._count("unreadable_rows_bad")
                continue
            if kind not in SOURCE_KINDS or not source:
                self._count("unreadable_rows_bad")
                continue
            out.append((kind, source, why, blocks))
        return out

    def _lender_of(self, key: bytes) -> str:
        """The "instance/rank" of the lender holding victim row `key` ("" if none)."""
        row = self.victims.held(key) if self.victims is not None else None
        x = self.victims.lenders.get(row.peer) if row is not None else None
        return f"{x['instance']}/{x['rank']}" if x is not None else ""

    def _seg_source(self, s: _Seg) -> Optional[Tuple[str, str]]:
        """Where a read of `s` goes, as a source a context rank can report unreadable: ("gen", "instance/rank") for
        a gen-held segment, ("victim", lender) for a lent one, ("device", "machine/location") for one in a device
        arena; None for a host copy (a host arena: the copy engine, never a reported source)."""
        if s.owner == GEN and s.gencopy is not None:
            return "gen", f"{s.gencopy.gen[0]}/{s.gencopy.gen[1]}"
        if s.bridge is not None:  # (read from its move bridge: the old rank's HBM)
            return "gen", f"{s.bridge.gen[0]}/{s.bridge.gen[1]}"
        if s.owner == VICTIM:
            return "victim", self._lender_of(s.key)
        if s.owner == HOST and s.host is not None and s.host.arena.owner is not None:
            return "device", f"{s.host.arena.machine}/{s.host.arena.numa}"
        return None

    def _quarantined_src(self, kind: str, source: str) -> bool:
        """(kind, source) is in its quarantine's hold now (I84 ablated: never)."""
        q = self._src_q.get((kind, source))
        return q is not None and self.clock() < q["until"] and "I84" not in self.ablate

    def _seg_quarantined(self, s: _Seg) -> bool:
        src = self._seg_source(s)
        return src is not None and self._quarantined_src(*src)

    def _grant_sources(self, g: _Grant) -> set:
        """The quarantined sources (held, or probing past their hold) grant `g` read."""
        out = set()
        for cp in g.gen_reads:
            out.add(("gen", f"{cp.gen[0]}/{cp.gen[1]}"))
        for row in g.victim_rows:
            x = self.victims.lenders.get(row.peer) if self.victims is not None else None
            if x is not None:
                out.add(("victim", f"{x['instance']}/{x['rank']}"))
        for h in g.reads:
            if h.arena.owner is not None:
                out.add(("device", f"{h.arena.machine}/{h.arena.numa}"))
        return {x for x in out if x in self._src_q}

    def _source_unreadable(self, kind: str, source: str, why: str, blocks, rid: str) -> None:
        """A context rank could not read `source` (load_done `unreadable`; it recomputed those blocks): the blocks
        of `rid`'s chain it named that are at that source are lost -- unbound, never bound again (their units void,
        the rank told to release them) -- and the source is quarantined: no lookup or bind names it (I84) for
        source_quarantine_s, doubled at each report again (up to source_quarantine_max_s); after that a bind may read
        it again, and a clean read -- or, for a generation rank or a lender, a pull of it that landed -- ends it."""
        now = self.clock()
        self._count("source_unreadable_reports")
        known = why in ("timeout", "unsafe", "failed", "refused", "not_ready")
        self._count(f"source_unreadable_{kind}_{why if known else 'other'}")
        q = self._src_q.get((kind, source))
        if q is None:
            q = self._src_q[(kind, source)] = {
                "since": now,
                "hold": self.source_quarantine_s,
                "reports": 0,
            }
            self._count("quarantined_sources")
        elif now >= q["until"]:  # its probe failed: a longer hold
            q["hold"] = min(self.source_quarantine_max_s, 2.0 * q["hold"])
            self._count("source_quarantine_extended")
        q["until"] = max(q.get("until", now), now + q["hold"])
        q["reports"] += 1
        q["why"] = why
        req = self.reqs.get(rid)
        chain = req.chain if req is not None else b""
        named = {}  # (each segment once: losing one voids its units, which may drop the next ones too)
        for first, count in blocks:
            for s, k in self._walk(chain, min(len(chain) // HB, first + count)):
                if s.start + s.n > first and self._seg_source(s) == (kind, source):
                    named[id(s)] = s
        lost = sum(s.n for s in named.values())
        for s in named.values():
            if self.segs.get(s.key) is s:
                self._lose(s, "source_unreadable")
        if lost:
            self._count("source_unreadable_lost_blocks", lost)
            self._count("source_unreadable_lost_bytes", lost * self.fa_page_bytes)
        self._event(
            "source_unreadable",
            src_kind=kind,
            source=source,
            why=why,
            rid=rid,
            lost=lost,
            until=q["until"],
        )

    def _source_readable(self, src: Tuple[str, str], how: str) -> None:
        """`src` was read cleanly (`how`: a grant's load, a pull that landed): its quarantine ends."""
        if self._src_q.pop(src, None) is not None:
            self._count(f"sources_unquarantined_{how}")
            self._event("source_readable", src_kind=src[0], source=src[1], how=how)

    def source_stats(self) -> dict:
        """The stats line's unreadable sources: the reports (by kind and why), the blocks they lost, the sources
        quarantined now (each: why, reports, its hold, the seconds to its end -- 0 or less: probing) and since."""
        c, now = self.counts, self.clock()
        return {
            "reports": c.get("source_unreadable_reports", 0),
            "quarantined_sources": c.get("quarantined_sources", 0),
            "lost_blocks": c.get("source_unreadable_lost_blocks", 0),
            "lost_bytes": c.get("source_unreadable_lost_bytes", 0),
            "unquarantined": {h: c.get(f"sources_unquarantined_{h}", 0) for h in ("read", "pull")},
            "by_why": {
                k[len("source_unreadable_") :]: v
                for k, v in sorted(c.items())
                if k.startswith("source_unreadable_")
                and k[len("source_unreadable_") :].split("_")[0] in SOURCE_KINDS
            },
            "now": [
                {
                    "kind": k,
                    "source": src,
                    "why": q.get("why"),
                    "reports": q["reports"],
                    "hold_s": q["hold"],
                    "left_s": round(q["until"] - now, 3),
                }
                for (k, src), q in sorted(self._src_q.items())
            ],
        }

    # ---- victim pages (victim.py; off unless the option `victim` is set) ----

    def _on_lend_source(self, msg: dict, payload: bytes) -> None:
        if self.victims is None:
            self._count("victim_off_ignored")
            return
        info = self.peers.get(msg.get("peer"))
        if info is None:
            self._count("victim_source_unknown")
            return
        self.victims.hello(msg.get("peer"), info, msg)

    def _on_lend_offer(self, msg: dict, payload: bytes) -> None:
        if self.victims is None:
            self._count("victim_off_ignored")
            return
        self.victims.on_offer(msg.get("peer"), msg)

    def _on_victim_landed(self, msg: dict, payload: bytes) -> None:
        if self.victims is None:
            self._count("victim_off_ignored")
            return
        self.victims.on_landed(msg.get("peer"), msg)

    def _on_victim_lost(self, msg: dict, payload: bytes) -> None:
        if self.victims is None:
            self._count("victim_off_ignored")
            return
        self.victims.on_lost(msg.get("peer"), msg)

    def _on_verified(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if msg.get("ok") and not msg.get(
            "error"
        ):  # (a mover merges a request's ok checks: `tasks`, their `pages`)
            self._count("verified_ok", max(1, int(msg.get("tasks") or 1)))
            self._count("verified_ok_pages", int(msg.get("pages") or 0))
            return
        self._count("verified_bad")
        req = self.reqs.get(rid)
        if req is None:
            return
        meta = msg.get("meta") or {}
        pad = (
            meta.get("stage") == "pad"
        )  # a gen read checked in the landing pad, never used: the source is bad
        if pad:
            if (
                not msg.get("mismatch")
                and not int(msg.get("mismatch_pages") or 0)
                and not int(msg.get("bad_pages") or 0)
            ):
                self._count(
                    "gen_read_pad_failed"
                )  # it failed without a page that differs: nothing to blame
                return
            self._count("gen_read_bad")
        else:
            req.verify_bad = True
        gids = meta.get("grants") or ([meta["grant"]] if "grant" in meta else list(req.loads))
        pages = [p for gid in gids for p in req.loads.get(int(gid), [])]
        bad = msg.get("mismatch") or []
        if msg.get("error") or not bad or int(msg.get("mismatch_pages") or 0) > len(bad):
            objs = [o for o, _ in pages]
        else:
            objs, cum, j = [], 0, 0
            marks = sorted(int(i) for i in bad)
            for o, n in pages:
                while j < len(marks) and marks[j] < cum + n:
                    if not objs or objs[-1] is not o:
                        objs.append(o)
                    j += 1
                cum += n
        for o in objs:
            if pad:
                if isinstance(o, _Seg) and o.owner in (GEN, VICTIM) and self.segs.get(o.key) is o:
                    self._lose(
                        o, "verify_pad"
                    )  # the source unit's objects; the reader recomputes them
                elif (
                    isinstance(o, _Win)
                    and o.unit is not None
                    and self.victims is not None
                    and self.victims.held(o.key) is not None
                ):
                    self._void(o.unit, "verify_pad")  # a lent window that differs
            elif isinstance(o, _Win):
                if o.unit is not None:
                    self._void(o.unit, "verify")
            elif self.segs.get(o.key) is o:
                self._lose(o, "verify")

    @staticmethod
    def _ranges(v) -> Optional[List[Tuple[int, int]]]:
        """`used` ([[first_block, count], ...]) as sorted [lo, hi) ranges; None if absent or malformed."""
        if not isinstance(v, list):
            return None
        try:
            out = sorted((int(a), int(a) + int(b)) for a, b in v if int(b) > 0)
        except (TypeError, ValueError):
            return None
        return out

    @staticmethod
    def _inside(ranges: Sequence[Tuple[int, int]], s: "_Seg") -> bool:
        return any(lo <= s.start and s.start + s.n <= hi for lo, hi in ranges)

    def _move_ok(
        self, g: Optional["_Grant"], s: "_Seg", used: Optional[List[Tuple[int, int]]]
    ) -> bool:
        """I60: `s` moves only if the request's loads wrote all of it from the pool -- inside its grant's load_done
        `used` (else the grant's [from, hit)) and inside the message's `used` (moved / handoff) when it has one."""
        if not self.move_used_only or "I60" in self.ablate:
            return True
        if g is None:
            return False
        if not self._inside(g.used if g.used is not None else [g.span], s):
            return False
        return used is None or self._inside(used, s)

    def _unmark_unloaded(self, g: "_Grant") -> None:
        """At its load_done: what the grant marked to move that its loads did not write (`used`) will never move
        (I60), so its mark and its pin go now, not at the hand-off -- its host copy is the LRU's again (counted
        move_marks_released_blocks)."""
        if not self.move_used_only or "I60" in self.ablate or "I14" in self.ablate:
            return
        keep = []
        for s, h in g.moves:
            if id(h) in g.ctx or s.move_by != g.rid or self._move_ok(g, s, None):
                keep.append((s, h))
                continue
            s.move_by = None
            if g.pinned:
                self._unread(h)
            self._count("move_marks_released_blocks", s.n)
            self._kept_unloaded(s)
        g.moves = keep
        req = self.reqs.get(g.rid)
        if req is not None:
            loaded = {id(o) for o, _ in req.loads.get(g.gid, [])}
            for s in [x for x in req.gen_moves if id(x) in loaded and x.move_by == g.rid]:
                if self._move_ok(g, s, None):
                    continue
                s.move_by = None
                req.gen_moves.remove(s)
                self._count("move_marks_released_blocks", s.n)
                self._kept_unloaded(s)
                self._pull_again(s)  # (it stays on its rank: pulled from there as any other)

    def _kept_unloaded(self, s: "_Seg") -> None:
        """A segment its request marked to move but did not load from the pool: it stays the host's (I60)."""
        self._count("move_unloaded_kept_blocks", s.n)
        self._count("move_unloaded_kept_segments")

    def _on_moved(self, msg: dict, payload: bytes) -> None:
        """Load-is-move (M4): the context rank's loads of these grants passed their whole read-back and the request's
        first prefill pass ran (protocol.FIELDS moved). Every private segment they move that is still host-owned and
        bound to this request becomes the request's (`_to_ctx`); one that is shared now (a fork registered on it) or
        no longer the bound copy stays the host's until the hand-off, as in M1."""
        rid = str(msg.get("rid"))
        req = self.reqs.get(rid)
        if (
            not self.load_is_move
            or req is None
            or req.handed
            or req.dead
            or req.verify_bad
            or self._tombstoned(rid)
        ):
            self._count("moved_ignored")
            return
        if self._kb_on():  # keep_budget: the host keeps the prefix (and a keeper stays on its rank) till the hand-off
            self._count(
                "kb_moves_deferred"
            )  # decides with the rank it goes to (`_selective`, `_kb_over`), as M1
            return
        src = req.resume.uid if req.resume is not None else None
        used = self._ranges(msg.get("used"))
        if used is None:
            self._count(
                "moved_without_used"
            )  # (each grant's load_done `used`, else its [from, hit), decides)
        for gid in msg.get("grants") or ():
            g = req.grants.get(int(gid))
            if g is None or not g.loaded or g.dead or g.handed or not g.pinned:
                self._count("moved_grant_ignored")
                continue
            for s, h in list(g.moves):
                if id(h) in g.ctx:
                    continue
                if (
                    s.move_by == rid
                    and s.owner == HOST
                    and s.host is h
                    and self.segs.get(s.key) is s
                    and s.units == {src}
                ):
                    if self._move_ok(g, s, used):
                        self._to_ctx(s, req, g, h)
                    else:  # not loaded from the pool: its host copy stays, nothing moves it at the hand-off
                        s.move_by = None
                        self._kept_unloaded(s)
                else:
                    self._count(
                        "moved_kept_host"
                    )  # shared or rebound since its bind: the host keeps it
            loaded = {id(o) for o, _ in req.loads.get(g.gid, [])}
            for s in [
                x for x in req.gen_moves if x.move_by == rid and x.owner == GEN and id(x) in loaded
            ]:
                if (
                    s.task is None
                    and self.segs.get(s.key) is s
                    and (s.units == {src} or "I14" in self.ablate)
                ):
                    if self._move_ok(g, s, used):
                        self._gen_to_ctx(
                            s, req
                        )  # (a keeper this load took along: its old rank lets it go now)
                    else:  # not loaded: it stays on its rank, pulled from there as any other
                        s.move_by = None
                        self._kept_unloaded(s)
                        self._pull_again(s)
                else:
                    self._count("moved_kept_gen")

    def _sigs_in(self, req: _Req, first: int, sigs: List[int]) -> bool:
        """Writer signatures of blocks [first, first + len) of the request; False if one differs from a signature
        another writer registered for the same block (I12: refused, never re-signed)."""
        blob = pack_u64(sigs)
        n = len(sigs)
        if first < 0 or first + n > req.n:
            return False
        req.sigs[first * SIG_BYTES : (first + n) * SIG_BYTES] = blob
        req.known[first : first + n] = b"\x01" * n
        ok = True
        for s, k in self._walk(req.chain, min(req.n, first + n)):
            lo, hi = max(first, s.start), min(first + n, s.start + k)
            if lo >= hi:
                continue
            i0, i1 = lo - s.start, hi - s.start
            mask = ((1 << (i1 - i0)) - 1) << i0
            mine = blob[(lo - first) * SIG_BYTES : (hi - first) * SIG_BYTES]
            have = s.known & mask
            if have == mask:  # another writer signed all of these: they must agree, block by block
                if s.sigs[i0 * SIG_BYTES : i1 * SIG_BYTES] != mine and ok:
                    self._conflict = self._differs(
                        s, i0, i1, mine
                    )  # (the first disagreement: `_on_sig`'s log)
                ok = ok and s.sigs[i0 * SIG_BYTES : i1 * SIG_BYTES] == mine
                continue
            for i in range(i0, i1) if have else ():
                if (
                    s.known >> i & 1
                    and s.sigs[i * SIG_BYTES : (i + 1) * SIG_BYTES]
                    != mine[(i - i0) * SIG_BYTES : (i - i0 + 1) * SIG_BYTES]
                ):
                    if ok:
                        self._conflict = self._differs(s, i0, i1, mine)
                    ok = False
            if s.rid == req.rid:
                keep = bytearray(s.sigs)
                for i in range(i0, i1):
                    if not s.known >> i & 1:
                        keep[i * SIG_BYTES : (i + 1) * SIG_BYTES] = mine[
                            (i - i0) * SIG_BYTES : (i - i0 + 1) * SIG_BYTES
                        ]
                s.sigs = bytes(keep)
                s.known |= mask
                if s.full():
                    self._repull(s)  # signed late (after its gen_end): the movers' to pull now
                    self._readable_now(s)
        return ok

    @staticmethod
    def _differs(s: "_Seg", i0: int, i1: int, mine: bytes) -> Tuple[str, int, int]:
        """(the row's writer, its first and last block + 1 whose registered signature differs from `mine`'s) of the
        overlap [i0, i1) of row `s` -- a conflict's numbers for its log."""
        bad = [
            i
            for i in range(i0, i1)
            if s.known >> i & 1
            and s.sigs[i * SIG_BYTES : (i + 1) * SIG_BYTES]
            != mine[(i - i0) * SIG_BYTES : (i - i0 + 1) * SIG_BYTES]
        ]
        return (
            (s.rid, s.start + bad[0], s.start + bad[-1] + 1)
            if bad
            else (s.rid, s.start + i0, s.start + i1)
        )

    def _on_sig(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._count("sig_after_tomb")
            return
        req = self.reqs.get(rid)
        if req is None:
            self._count("sig_unknown")
            return
        first = int((msg.get("meta") or {}).get("first", 0))
        verdict = self._verdict(msg, int(msg.get("group", self.fa_group)))
        try:
            sigs = [
                int.from_bytes(payload[i : i + SIG_BYTES], "little")
                for i in range(0, len(payload), SIG_BYTES)
            ]
        except ValueError:
            sigs = []
        if verdict != "accept" or len(sigs) != int(msg.get("pages", len(sigs))) or not sigs:
            self._count("sig_refused")
            self._bad_new(req, "sig")
            return
        self._conflict = None
        if not self._sigs_in(req, first, sigs):
            self._count("sig_conflict")
            n = self.counts["sig_conflict"]
            if n <= 20 or n & (n - 1) == 0:  # (said for the first 20, then at every power of two)
                other, lo, hi = self._conflict or ("?", -1, -1)
                self.say(
                    f"[kv-pool directory] sig_conflict {n}: request {rid} (context peer {req.peer}) signed blocks "
                    f"[{first}, {first + len(sigs)}) differently from writer {other} at [{lo}, {hi}): its new "
                    "end is void"
                )
            self._bad_new(req, "sig_conflict")
            return
        for t in list(req.tasks.values()):
            if t.state == "sigwait":
                self._check(t)

    def _bad_new(self, req: _Req, why: str) -> None:
        """The request's new blocks cannot be registered (a refused or conflicting signature): its new end is void."""
        req.sig_bad = True
        if req.unit is not None and req.unit.live:
            self._void(req.unit, why)
        self._drop_unused(req)

    def _drop_unused(self, req: _Req) -> None:
        """Rows made for this request that no end unit uses go (whoever owns them now): nothing could read them, and
        nothing would ever evict them -- eviction takes units."""
        for s in list(req.owned):
            if self.segs.get(s.key) is s and not s.units and s.rid == req.rid:
                self._count("rows_unused")
                self._drop_seg(s, "unused")

    def _on_win_landed(self, msg: dict, payload: bytes) -> None:
        tid = int((msg.get("meta") or {}).get("task", 0) or 0)
        t = self.tasks.get(tid)
        if t is None or t.kind != "win":
            self._count("stale_win_landed")
            rt = self.retired.get(tid)
            if (
                rt is not None
            ):  # its D2H and its signing both ran: nothing more touches those grains
                self._unquarantine(rt.writer, [h for _, h in rt.parts] + rt.dropped)
            return
        w, h = t.parts[0] if t.parts else (None, None)
        verdict = self._verdict(msg, int(msg.get("group", self.win_group)))
        for x in t.dropped:
            self._landed_io(x)
        self._retire(t)
        if w is None or not self._current(t, w):
            if h is not None:
                self._landed_io(h)
                self._let_go(h)
            return
        w.task = None
        if verdict == "accept" and len(payload) == w.pages * SIG_BYTES:
            w.sigs = payload
            w.state = OWNED
            h.state = G_OWNED
            h.inflight = 0
            self._code(h)
            self._bump(w)
            self._count("win_landed")
            if w.unit is not None:
                self._touch(w.unit, self.clock())  # landed: not old
                w.unit.pending -= 1
                if w.unit.pending == 0:
                    self._complete(w.unit)
                else:
                    self._early(w.unit)
            return
        self._count("win_refused")
        self._landed_io(h)
        if w.unit is not None:
            self._void(w.unit, "win_refused")
        else:
            req = self.reqs.get(w.rid)
            if req is not None and req.win is w:
                req.win = None
                req.gone_why = req.gone_why or "win_refused"
            self._drop_win(w)

    def _on_handoff(self, msg: dict, payload: bytes) -> None:
        rid = str(msg.get("rid"))
        if self._tombstoned(rid):
            self._count("handoff_after_tomb")
            tomb = self.tombs.get(rid)
            why = tomb[1] if tomb is not None else ""
            self._no_end(
                "after_tomb_"
                + (why if why in ("expired", "unverified", "handoff_refused") else "other"),
                int(msg.get("blocks") or 0),
            )
            peer = msg.get("peer")
            if (
                tomb is not None and tomb[1] == "expired" and "I52" not in self.ablate
            ):  # its writes ended: what it
                mine = [
                    h for h in self.quarantine.get(peer, ()) if h.qrid == rid
                ]  # wrote is free (it was
                if mine:  # quarantined to it at the expiry)
                    self._count("expired_handoff_unquarantined", len(mine))
                    self._unquarantine(peer, mine)
            return
        req = self.reqs.get(rid)
        if req is None or req.handed:
            self._count("handoff_unknown" if req is None else "handoff_twice")
            if req is None:  # (not a second one: the first hand-off decided)
                self._no_end("unknown", int(msg.get("blocks") or 0))
            return
        if req.verify_bad:
            self._count("handoff_unverified")
            self._no_end("unverified", self._no_end_blocks(req, req.n))
            self._kill(req, "unverified", True, req.peer)
            return
        try:  # from it on its writer signs every block: what it loaded or deduped or never signed is below (I22)
            signed_from = int(msg["signed_from"])
        except (KeyError, TypeError, ValueError):
            self._count("handoff_refused")  # never guessed: a hand-off without it is not taken
            self._no_end("refused", self._no_end_blocks(req, req.n))
            self._kill(req, "handoff_refused", True, req.peer)
            return
        if req.fa_ahead > 0 and msg.get("fa_end") is not None:
            # FA write ahead: targets planned past the last one its context rank had when it handed off (`fa_end`: an
            # answer to its `fa_more` still on its way) are never written -- given up now, so its rows end there and
            # the blocks from there on are its generation rank's (the rank drains their grains when the answer comes)
            known = int(msg["fa_end"])
            for t in [
                t
                for t in req.tasks.values()
                if t.kind == "fa" and t.state == "planned" and t.first >= known
            ]:
                self._count("fa_ahead_unknown_at_handoff")
                hosts = [h for _, h in t.parts] + list(t.dropped)
                self._fail(t, "copy_failed", req.peer)
                self._unquarantine(
                    req.peer, hosts
                )  # (the rank never had it: nothing of it writes those grains)
        now = self.clock()
        self._writes_due(req, now)
        self._uncommit(
            req
        )  # (its private bytes are the rank's backlog now, or nobody's: inclusive)
        self._kb_unbind(req)
        gen = msg.get("gen") or ["", -1, ""]
        req.gen = (str(gen[0]), int(gen[1]), str(gen[2]) if len(gen) > 2 else "")
        req.gen_peer = req.gen_peer or self.gen_peers.get((req.gen[0], req.gen[1]))
        req.handed, req.handed_at = True, now
        kb_pre = (
            self._kb_backlog((req.gen[0], req.gen[1]))
            if self.keep_budget_formula == 2 and self._kb_on()
            else None
        )
        n = min(req.n, int(msg.get("blocks", req.n) or req.n))
        loaded = int(msg.get("loaded", req.resume.end if req.resume is not None else 0) or 0)
        copy_mode = req.mode == "copy"
        src = req.resume.uid if req.resume is not None else None
        max_new = int(msg.get("max_new") or 0)
        expected = 0.0
        if max_new > 0:  # phase 1's estimate: max_new / tokens per step x the instance's step
            expected = max_new / self._inst_tok(req.gen[0]) * self._inst_step(req.gen[0])
            req.expected_end = now + expected
        # what would move (a private segment of the unit the request continues, loaded, still the bound copy) and
        # the delta the generation rank owns either way (the new blocks) -- only what its loads wrote (I60)
        used = self._ranges(msg.get("used"))
        cand = [
            (g, s)
            for g in req.grants.values()
            for s, h in g.moves
            if s.move_by == rid
            and s.owner == HOST
            and s.host is h
            and s.start + s.n <= loaded
            and self.segs.get(s.key) is s
            and (s.units == {src} or "I14" in self.ablate)
        ]
        by_seg = {id(o): g for g in req.grants.values() for o, _ in req.loads.get(g.gid, [])}
        gen_cand = [
            s
            for s in req.gen_moves
            if s.move_by == rid
            and s.owner == GEN
            and s.task is None
            and s.rid != rid
            and s.start + s.n <= loaded
            and self.segs.get(s.key) is s
            and (s.units == {src} or "I14" in self.ablate)
        ]
        if used is None and (cand or gen_cand):
            self._count("handoff_moves_without_used")
        moving = set()
        for g, s in cand:
            if self._move_ok(g, s, used):
                moving.add(s)
            else:
                self._kept_unloaded(s)
        # load-is-move: what the request's `moved` made its own has no host copy left -- the generation rank's now
        moved = [s for s in req.owned if self._load_moved(s, req) and self.segs.get(s.key) is s]
        # gen moves: what its bind took along from the rank that decoded the end it continues, still private there
        gen_moving = []
        for s in gen_cand:
            if self._move_ok(by_seg.get(id(s)), s, used):
                gen_moving.append(s)
            else:
                self._kept_unloaded(s)
        walk = self._walk(req.chain, n) if req.mode != "copy" else []
        start = walk[-1][0].start + walk[-1][1] if walk else 0
        # FA write ahead: an inclusive chain whose context rank's rows end before its end (a segment without room, a
        # target it could not write, one it never asked for) has its new blocks from there on as its rank's, pulled
        # after the decode, as a chain the bind did not predict inclusive (counted fa_ahead_tail_*)
        tail = (
            req.fa_ahead > 0 and req.predicted == "inclusive" and req.mode != "copy" and start < n
        )
        if tail:
            self._count("fa_ahead_tail")
            self._count("fa_ahead_tail_blocks", n - start)
        news = (
            req.mode != "copy"
            and req.win is not None
            and not req.sig_bad
            and (req.predicted != "inclusive" or tail)
        )
        unsigned = news and start < signed_from and "I22" not in self.ablate
        if unsigned:
            # Rows of [start, signed_from) went since its lookup, and its writer does not sign those blocks (it loaded
            # them, its save dedupe left them out as owned then, or a save of them was dropped): as this request's
            # rows they would wait for signatures that never come, and every end built on them meanwhile would go
            # with them. No new end.
            self._count("handoff_unsigned_prefix")
            self._count("handoff_unsigned_prefix_blocks", signed_from - start)
            news = False
        exclusive = self._selective(
            req,
            list(moving) + moved + gen_moving,
            (n - start) * self.fa_page_bytes if news else 0,
            expected,
            copy_mode,
            now,
        )
        req.inclusive = not exclusive
        taken = {id(s) for s in gen_moving} if exclusive else set()
        for s in (
            req.gen_moves
        ):  # exclusive: its rank owns them now; else they are pulled from where they are
            if s.move_by != rid or s.owner == CTX:  # (one its `moved` took: `moved` below)
                continue
            s.move_by = None
            if id(s) in taken:
                self._gen_move(s, req, src)
            else:
                self._count("gen_move_kept_blocks", s.n)
                self._pull_again(s)
        if req.resume is not None and self.gen_move and self.gen_writeback in PULL_MODES:
            # what of the end it continued stays held on another rank: shared there, or not taken along
            left = sum(
                x.n
                for x in req.resume.path
                if x.owner == GEN and x.rid != rid and self.segs.get(x.key) is x
            )
            self._count("gen_move_left_blocks", left)
            self._count("gen_move_left_bytes", left * self.fa_page_bytes)
        req.gen_moves = []
        self._gen_move_t0.pop(rid, None)
        for s in moved:  # whatever the decision: there is no host copy to keep
            if s.start + s.n <= loaded:
                self._move_bytes -= s.n * self.fa_page_bytes
                s.move_by = None
                self._to_gen(s, req, load_moved=True)
                self._count("load_move_handed_blocks", s.n)
            else:  # the context rank did not use (and so may have computed again) what it loaded there
                self._count("load_move_lost_blocks", s.n)
                self._count("load_move_lost_blocks_unloaded", s.n)
                self._lose(s, "load_move_unloaded")
        for g in list(req.grants.values()):
            g.handed = True
            for s, h in g.moves:
                if s.move_by == rid:
                    s.move_by = None
                    if exclusive and s in moving:
                        self._to_gen(s, req)
                    else:
                        self._count("move_kept_as_copy")
            if g.loaded or "I14" in self.ablate:
                self._unpin(g)
        if req.mode != "copy":
            if walk and walk[-1][1] < walk[-1][0].n:
                self._split(walk[-1][0], walk[-1][1])
                walk = self._walk(
                    req.chain, start
                )  # (past the cut: rows another turn of this chain made since)
            fresh = self._new_run(req, start, GEN, now) if news else []
            req.owned.extend(fresh)
            path = [s for s, _ in walk] + fresh
        else:
            path = [s for s, _ in self._walk(req.chain, n)]
        win_ok = req.win is not None and req.win.state != LEAVING
        whole = bool(path) and sum(s.n for s in path) == n
        if win_ok and not req.sig_bad and whole:
            self._new_unit(req, path, now)
        elif req.win is not None:
            w, req.win = req.win, None
            self._drop_win(w)
        if req.unit is None:
            self._drop_unused(
                req
            )  # no new end: its rows (written by the context rank already, or fresh) go
            if msg.get("short_tail"):
                self._short_tail_lost(req, n)
            self._no_end(
                self._no_end_reason(req, win_ok, whole, unsigned, bool(msg.get("short_tail"))),
                self._no_end_blocks(req, n),
                req.chain,
                req.n,
                (signed_from, loaded),
            )
        self._attach_gen(req)  # its gen_end came first
        self._plan_hand(now)
        if req.ended:
            self._unhold(req)
            self._dup_held_track(req)
        local = self._ranges(msg.get("local"))
        if local is None:
            self._count(
                "handoff_without_local"
            )  # (its misses count what its context rank served itself too)
        self._count_misses(req, loaded, local)
        if msg.get(
            "want_drop"
        ):  # M3: the context rank may drop its chain once the pool registered it -- only then
            if req.unit is not None and req.unit.live:
                self._send(req.peer, {"op": "drop_ok", "rid": rid})
            else:  # no end registered (a refused or conflicting signature, its window gone, an unsigned prefix, a
                self._count("drop_ok_withheld")  # duplicate's): its copy may be the only one
        if self._kb_on() and req.gen[1] >= 0:
            self._kb_handoff(
                req,
                n,
                now,
                None if kb_pre is None else self._kb_backlog((req.gen[0], req.gen[1])) - kb_pre,
            )
        self._count("handoffs")
        self._maybe_done(req)

    def _short_tail_lost(self, req: _Req, n: int) -> None:
        """A hand-off whose new end was not registered because its snapshot lacked the bottom of its rewind tail: its
        new blocks -- past the run the tables hold -- go unregistered (short_tail_ends, short_tail_blocks); a later
        turn that recomputes them counts them as miss_short_tail."""
        walk = self._walk(req.chain, n)
        reach = walk[-1][0].start + walk[-1][1] if walk else 0
        self._count("short_tail_ends")
        if n > reach:
            self._count("short_tail_blocks", n - reach)
            self._remember(
                self._gone,
                req.chain[reach * HB : (reach + 1) * HB],
                ("short_tail", n - reach),
                self.gone_keep,
            )

    def _no_end_reason(
        self, req: _Req, win_ok: bool, whole: bool, unsigned: bool, short_tail: bool
    ) -> str:
        """Why a hand-off registered no new end -- the first of: duplicate (the end is registered already), sig_bad (a
        refused or conflicting signature), short_tail (its window snapshot lacked the bottom of its rewind tail), its
        window gone (win_no_room, win_failed, win_refused; no_window: none was written), unsigned_prefix (I22: rows
        below its writer's signed_from went since its lookup), fa_no_room (its context rank's rows were not written
        for room), ctx_rows_gone (they went since: copy mode or predicted inclusive), rows_gone."""
        u = self.by_end.get(req.chain[(req.n - 1) * HB : req.n * HB]) if req.n else None
        if win_ok and not req.sig_bad and whole and u is not None and u.live:
            return "duplicate"
        if req.sig_bad:
            return "sig_bad"
        if short_tail:
            return "short_tail"
        if not win_ok:
            return req.gone_why if req.gone_why.startswith("win_") else "no_window"
        if unsigned:
            return "unsigned_prefix"
        if req.gone_why == "fa_no_room":
            return "fa_no_room"
        return (
            "ctx_rows_gone" if req.mode == "copy" or req.predicted == "inclusive" else "rows_gone"
        )

    @staticmethod
    def _no_end_blocks(req: _Req, n: int) -> int:
        """What a next turn of the chain misses for a hand-off without a new end: its blocks past the end it
        resumed (while that end lives)."""
        base = req.resume.end if req.resume is not None and req.resume.live else 0
        return max(0, n - base)

    def _no_end(
        self, reason: str, blocks: int, chain: bytes = b"", n: int = 0, at: Sequence[int] = ()
    ) -> None:
        """A hand-off that registered no new end (readout): handoff_no_end_<reason> and its blocks, on the stats line
        (`handoff_no_end`). One whose chain passes, at one of the points `at` (its writer's signed_from, its loaded
        point), through the end of an earlier hand-off without one is a repeat (handoff_no_end_repeat_<reason>): a
        conversation that missed the pool once and misses it every turn since."""
        by = self._no_end_by
        for k in ("total", reason):
            got = by.setdefault(k, [0, 0])
            got[0] += 1
            got[1] += blocks
        self._count("handoff_no_end")
        self._count("handoff_no_end_blocks", blocks)
        self._count(f"handoff_no_end_{reason}")
        self._count(f"handoff_no_end_{reason}_blocks", blocks)
        if not chain:
            return
        if any(
            0 < b <= len(chain) // HB and chain[(b - 1) * HB : b * HB] in self._no_end_keys
            for b in at
        ):
            got = by.setdefault("repeat", [0, 0])
            got[0] += 1
            got[1] += blocks
            self._count("handoff_no_end_repeat")
            self._count(f"handoff_no_end_repeat_{reason}")
        if 0 < n <= len(chain) // HB:
            self._remember(self._no_end_keys, chain[(n - 1) * HB : n * HB], reason, NO_END_KEEP)

    def _unhold(self, req: _Req) -> None:
        """I19: a gen_end that came before the hand-off was answered "hold everything" ([0, n)), and the rank lets go
        of a block it was told to hold only on a `landed` row: every block the hand-off did not make its own -- what
        `_hold` does not list (landed, or never this rank's) -- is given up now in task-0 rows, else the rank keeps
        it, and asks for its plan, for good."""
        if "I19" in self.ablate:
            return
        b = 0
        for first, count in self._hold(req) + [[req.n, 0]]:
            if first > b:
                self._note(req.rid, 0, b, first - b, False, False)
                self._count("unheld_blocks", first - b)
            b = max(b, first + count)

    def _count_misses(
        self, req: _Req, loaded: int, local: Optional[List[Tuple[int, int]]] = None
    ) -> None:
        """Once per request at its hand-off: every block the pool had and this turn recomputed counts under one
        reason -- past what it loaded, what its bind could not serve (`_misses`), and what was granted but not used
        (failed_load). `local`: the blocks its context rank served from its own GPU tree (the hand-off's `local`) --
        not recomputed, never a miss (miss_local_excluded_blocks; in one run 2,755,114 of its 2,761,926 stale_delete
        blocks were these)."""
        rows, req.miss = req.miss or [], []
        failed = max(0, min(req.granted, req.n) - loaded)
        if failed:
            self._count("miss_failed_load", failed)
        for first, count, reason in rows:
            lo, hi = max(first, loaded, req.granted), first + count
            n = hi - lo
            if n > 0 and local:
                mine = sum(max(0, min(hi, b) - max(lo, a)) for a, b in local)
                self._count("miss_local_excluded_blocks", mine)
                n -= mine
            if n > 0:
                if reason == "other_unsigned":
                    self._count("miss_other", n)
                self._count(f"miss_{reason}", n)

    def _new_unit(self, req: _Req, path: List[_Seg], now: float) -> None:
        key = req.chain[(req.n - 1) * HB : req.n * HB]
        old = self.by_end.get(key)
        if old is not None and old.live:
            w, req.win = req.win, None
            self._drop_win(w)  # the same end is registered already (a duplicate request)
            self._count("unit_duplicate")
            return
        u = _Unit()
        u.uid, u.key, u.end, u.path, u.win = next(self._ids), key, req.n, path, req.win
        self._gone_end.pop(key, None)
        self._early_gone.pop(key, None)
        u.kids, u.rid, u.live, u.parent, u.source, u.succ, u.forked = (
            set(),
            req.rid,
            True,
            None,
            None,
            0,
            False,
        )
        u.early = u.early_key = u.demoted = u.superseded = None
        u.anchor = 0
        for s in path[:-1]:
            p = self.by_end.get(s.hashes[-HB:])
            if p is not None and p.live and p.end == s.start + s.n:
                u.parent = p
        if u.parent is not None:
            u.parent.kids.add(u.uid)
            u.parent.forked |= len(u.parent.kids) > 1
            if (
                u.parent.superseded is not None
            ):  # a fork at a superseded end it kept: an end again, a branch point
                self._unsupersede(u.parent)  # (in the LRU at its own age once its last kid goes)
                self._reorder(u.parent)
                self._count("superseded_forked")
        for uid in path[
            -1
        ].units:  # ends registered before it on its chain hang from it now (leaf-first eviction)
            x = self.units.get(uid)
            if (
                x is not None
                and x.live
                and x.end > u.end
                and (x.parent is None or x.parent.end < u.end)
            ):
                if x.parent is not None:
                    x.parent.kids.discard(x.uid)
                x.parent = u
                u.kids.add(x.uid)
                u.forked |= len(u.kids) > 1
        for s in path:
            s.units.add(u.uid)
        if self.evict_inner and u.parent is not None and len(u.parent.kids) == 1:
            # (a leaf until now -- its rows on this end's path too: an inner end, by its use)
            self._strand_check(u.parent)
        u.pending = sum(1 for s in path if s.state != OWNED) + (0 if u.win.state == OWNED else 1)
        if u.pending:
            self._landing[u.uid] = u
        req.win.unit = u
        req.unit = u
        self.units[u.uid] = u
        self.by_end[key] = u
        self._touch(u, now, force=True)
        # The end it continues goes once this one landed (I13) -- not one whose tail it resumed in: its chain leaves
        # that end's path before that end's block, so the end stays for whoever continues it (mainline's exact
        # endpoint GC keeps it too).
        src = (
            req.resume
            if req.resume is not None
            and req.resume.live
            and req.resume is not u
            and not req.tail_resume
            else None
        )
        if src is not None and "I13" in self.ablate:
            self._supersede(src, u)  # I13 ablated: the old end goes before the new one landed
        elif src is not None:
            u.source = src
            src.succ += 1
        else:  # (its writer continued no end exactly -- from the root, a fork point, inside a tail: a first prompt's)
            u.anchor = 1
        if u.pending == 0:
            self._complete(u)
        elif self.early_supersede == "handoff" and u.source is not None:
            self._retire_early(
                u
            )  # (mainline's rule: the old end goes as the new one registers, readable or not)
        else:
            self._early(u)  # (its gen_end came first, every row signed: readable whole already)

    def _on_precopy_plan(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        req = self.reqs.get(rid)
        gen = msg.get("gen") or (req.gen if req is not None and req.gen else None) or ("", -1)
        inst = str(gen[0]) if gen and gen[0] != "" else self._instance(peer)
        rank = int(gen[1]) if len(gen) > 1 else -1
        step, tok = float(msg.get("step_s") or 0.0), float(msg.get("tok_per_step") or 0.0)
        if step > 0:  # this rank's measured decode step (and tokens per step): the instance's clock
            self._reports.setdefault(inst, {})[rank] = (step, tok if tok > 0 else 1.0, self.clock())
        if msg.get("step_windows") or msg.get("pooled"):
            self._windows_in(inst, rank, msg.get("step_windows"), msg.get("pooled"))
        st = self._state(inst)
        quiet = self._quiet(inst)
        if self._tombstoned(rid) or req is None or not req.handed:
            status = WAIT if (req is not None and not self._tombstoned(rid)) else GONE
            self._reply(
                msg,
                status,
                rid=rid,
                tasks=[],
                left=0,
                quota_bps=0,
                quota_bytes=0,
                quota_epoch=0,
                quiet=quiet,
                due_s=0,
                wait_s=self.plan_wait_s,
            )
            return
        req.gen_peer = peer
        now = self.clock()
        quota_bytes, epoch = self._quota_now(inst)
        if (
            "I9" in self.ablate
        ):  # the asking rank's own step, no instance minimum, no hysteresis: ranks diverge
            quota_bytes = (
                self._units(st["B"], step if step > 0 else self._inst_step(inst)) * self.quota_unit
            )
        budget = int(msg.get("pages", 1 << 40) or (1 << 40))
        cands = self._writer_arenas(
            peer, numa_only=True
        )  # I15: its own machine, its GPU's NUMA node
        if req.expected_end is None:
            due, deadline = self.plan_due_s, now + self.plan_due_s
        else:  # the copies are due when the decode is expected to end; the timeout counts from then
            due, deadline = (
                max(0.0, req.expected_end - now),
                max(now, req.expected_end) + self.plan_due_s,
            )
        # pull modes: never a gen-side write (gen writes are out of every pull mode) -- what the
        # movers cannot pull is lost instead (`_requeue`, `_attach_gen`, `_sig_timeouts`)
        todo = (
            []
            if self.gen_writeback in PULL_MODES or self._landing_over()
            else [
                s for s in self._gen_owned(req) if s.task is None and not self._pull_only(s, True)
            ]
        )
        made: List[_Task] = []

        def mine(
            x: _Seg,
        ) -> bool:  # the room valve may give up some of these while they are being planned
            return self.segs.get(x.key) is x and x.owner == GEN and x.rid == rid and x.task is None

        cur = None
        for s in todo:
            if budget < s.n and made:
                break
            if not mine(s):
                continue
            budget -= s.n
            need = s.n * self.fa_grains
            if (
                cur is not None
                and cur.arena.free >= need
                and cur.count + s.n <= self.task_pages
                and cur.first + cur.count == s.start
            ):
                arena, runs = (
                    cur.arena,
                    cur.arena.alloc(s.n, self.fa_grains),
                )  # the task's own arena while it fits
            else:  # no room after evicting there: the room valve while nothing is planned yet, else wait
                got = self._alloc(cands, s.n, self.fa_grains, valve=None if made else rid)
                if got is None:
                    break
                arena, runs = got
            if not mine(s):  # the room valve gave it up meanwhile
                arena.release(runs)
                continue
            h = self._new_host(arena, runs, s.n, self.fa_grains, peer)
            h.obj = s
            if (
                cur is None
                or cur.arena is not arena
                or cur.count + s.n > self.task_pages
                or cur.first + cur.count != s.start
            ):
                cur = self._new_task("pre", req, peer, arena, s.start, deadline)
                made.append(cur)
            cur.parts.append((s, h))
            self._landing_add(cur, h)
            cur.count += s.n
            s.task = cur
        # A task of this plan whose parts were given up while it was made (the room valve can give up this request's
        # own unit) is unplanned before it is sent: its grains are free at once, its segments planned again later.
        sent: List[_Task] = []
        for t in made:
            if not t.dropped and all(
                self.segs.get(o.key) is o and o.owner == GEN and o.task is t for o, _ in t.parts
            ):
                sent.append(t)
                continue
            for o, h in t.parts:
                if o.task is t:
                    o.task = None
            for h in [h for _, h in t.parts] + t.dropped:
                h.inflight = 0
                self._free(h)
            self.tasks.pop(t.tid, None)
            self._landing_grains -= self._landing_g.pop(t.tid, 0)
            req.tasks.pop(t.tid, None)
            self._count("plan_unsent")
        made = sent
        left = sum(s.n for s in todo if mine(s))
        # The rank releases, at a plan with nothing left, every block no task of its covers: its blocks the movers
        # pull or will pull (M1b) count too -- it asks again, after the decode's expected end, until they landed.
        if (
            self.gen_writeback in PULL_MODES
        ):  # (all it owns: pulled, waiting for a sig, or about to be given up)
            pulled = sum(s.n for s in self._gen_owned(req))
        else:
            pulled = sum(
                s.n
                for s in self._gen_owned(req)
                if s.task is None
                and self._pull_only(s, True)
                or s.task is not None
                and s.task.kind == "pull"
            )
        wait_s = (
            self.plan_wait_s
            if left or not pulled
            else max(self.plan_eta_s, 0.0 if req.ended else due)
        )
        if pulled and not left and req.ended and self.gen_writeback == "pull_lazy":
            wait_s = self.lazy_recheck_s  # held until its rank needs the room
            self._count("plan_asks_held")
        elif (
            pulled
            and not left
            and req.ended
            and self.gen_writeback == "pull"
            and self.pull_recheck_s > 0
        ):
            wait_s = (
                self.pull_recheck_s
            )  # a safety ask: its rank releases on the landings' task-0 rows
        left += pulled
        tasks = [
            [
                t.tid,
                t.stamp,
                t.first,
                t.count,
                t.arena.machine,
                t.arena.numa,
                [r for _, h in t.parts for r in h.wire()],
            ]
            for t in made
        ]
        status = OK if (made or not todo) else WAIT
        if status == WAIT:
            quota_bytes = epoch = 0
            self._count("precopy_no_room")
        self._count("planned_pages", sum(t.count for t in made))
        f = self._flow.get(f"{inst}/{rank}") if self._keep_flow_on() else None
        self._reply(
            msg,
            status,
            rid=rid,
            tasks=tasks,
            left=left,
            quota_bps=int(st["B"]),
            quota_bytes=quota_bytes,
            quota_epoch=epoch,
            quiet=quiet,
            due_s=round(due, 3),
            wait_s=round(wait_s, 3),
            **(
                {"keep_flow": [int(f["E"]), int(f["paused"]), round(self._paused_s(f, now), 3)]}
                if f is not None
                else {}
            ),
        )

    def _on_copied(self, msg: dict, payload: bytes) -> None:
        peer = msg.get("peer")
        for tid in (
            msg.get("failed") or ()
        ):  # first: a write given up and drained in one message is free at once
            t = self.tasks.get(int(tid))
            if t is not None and t.state == "planned":
                self._fail(t, "copy_failed", peer)
        for tid in msg.get("drained") or ():
            t = self.tasks.get(int(tid)) or self.retired.get(int(tid))
            if t is None:
                continue
            if (
                self.tasks.get(t.tid) is t
                and t.kind == "pre"
                and t.state == "planned"
                and t.writer == peer
                and "I20" not in self.ablate
            ):
                self._drained(t)
            else:
                self._unquarantine(peer, [h for _, h in t.parts] + t.dropped)
            req = self.reqs.get(t.rid)
            if req is not None:
                self._maybe_done(req)
        tids = list(msg.get("tasks") or ())
        if msg.get("task") is not None:
            tids.append(msg["task"])
        for tid in tids:
            t = self.tasks.get(int(tid))
            if t is not None and t.kind not in ("pre", "fa"):
                self._count(
                    "copied_wrong_task"
                )  # (a window's write is signed, `win_landed`; a pull's is a mover's)
                continue
            if t is None:
                rt = self.retired.get(int(tid))
                if rt is not None:  # the late end of a timed-out copy: nothing more of it can land
                    self._count("stale_copied")
                    self._unquarantine(rt.writer, [h for _, h in rt.parts] + rt.dropped)
                    req = self.reqs.get(rt.rid)
                    if req is not None:
                        self._maybe_done(req)
                continue
            if t.state != "planned":
                continue
            t.state = "copied"
            if "I2" in self.ablate:
                for o, _ in t.parts:
                    self._note(t.rid, t.tid, o.start, o.n, True, False)  # released before the check
            self._check(t)

    def _on_landed(self, msg: dict, payload: bytes) -> None:
        """A check's answer, or a mover's ok ones merged (`batch`, mover._OkLandings: each row the landing it is, in
        its order, from that mover -- counted landed_batches, landed_batched)."""
        batch = msg.get("batch")
        if batch is None:
            self._landed_one(msg, payload)
            return
        self._count("landed_batches")
        self._count("landed_batched", len(batch))
        peer, mover = msg.get("peer"), msg.get("mover")
        for row in batch:
            if isinstance(row, dict):
                self._landed_one(dict(row, peer=peer, mover=mover), b"")

    def _landed_one(self, msg: dict, payload: bytes) -> None:
        """A check's answer -- from the task's checker only (its mover, or a device landing's writer, which sends the
        mover's verdict on its read-back): another peer's `landed` naming the task is ignored (landed_wrong_sender),
        whatever its id collided with."""
        tid = int(msg.get("task", 0) or 0)
        t = self.tasks.get(tid)
        owner = t if t is not None else self.retired.get(tid)
        if owner is not None and owner.checker and msg.get("peer") != owner.checker:
            self._count("landed_wrong_sender")
            return
        if t is None:
            rt = self.retired.get(tid)
            self._count("stale_landed")
            if rt is not None:
                if (
                    "I1" in self.ablate
                    and self._verdict(msg, self.fa_group) == "accept"
                    and rt.parts
                ):
                    self._apply(rt)
                    return
                if rt.kind == "pull" and str(msg.get("pull") or "read") == "unsafe":
                    return  # its read may still write them: quarantined until the mover's last word, or its link
                hosts = [h for _, h in rt.parts] + rt.dropped
                if rt.kind == "pull" and len(rt.parts) > 1 and isinstance(msg.get("parts"), list):
                    rows = self._part_rows(
                        msg
                    )  # item 7: an unsafe part's last word frees its grains alone
                    named = [h for o, h in rt.parts if any(a <= o.start < b for a, b, _ in rows)]
                    hosts = named + (rt.dropped if len(named) == len(rt.parts) else [])
                self._unquarantine(rt.checker, hosts, check=True)  # (its answer)
            return
        if t.kind == "pull" and t.state == "pulling":
            self._pull_done(t, msg)
            self._plan_soon(self.clock())
            return
        if t.state != "checking":
            self._count("landed_unexpected")
            return
        if (
            self._valve_tasks
        ):  # hold_bind_per_rank: a valve chain's context write, issue to its landing
            made = self._valve_tasks.pop(tid, None)
            if made is not None:
                self._valve_write_s.append(self.clock() - made[0])
        verdict = self._verdict(msg, int(msg.get("group", self.fa_group)))
        if verdict == "accept":
            self._apply(t)
        elif verdict == "resign":
            self._apply(
                t,
                resign=payload
                if len(payload) == sum(h.pages for _, h in t.parts) * SIG_BYTES
                else b"".join(o.sigs for o, _ in t.parts),
            )
        else:
            self._refuse(t, "mismatch" if int(msg.get("mismatch_pages") or 0) else "check")

    def _on_gen_end(self, msg: dict, payload: bytes) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        if self._tombstoned(rid):
            self._reply(msg, GONE, rid=rid, hold=[])
            return
        req = self.reqs.get(rid)
        if req is None:
            self._reply(msg, GONE, rid=rid, hold=[])
            return
        now = self.clock()
        req.gen_peer = peer
        if not req.ended:
            req.ended = True
            self._kb_unlive(req)
            self._hold_start(req)
            if req.handed:
                self._dup_held_track(req)
            if self.gen_writeback == "pull":
                self._sig_q.append((now, rid))
        if req.ended_at is None:
            req.ended_at = now
        if req.gen_pages is None and msg.get("pages") is not None:
            pages = self._fa_pages(msg["pages"])
            if pages is None:
                self._count("gen_pages_bad")
            else:
                req.gen_pages = (msg.get("generation"), pages)
                self._attach_gen(req)
                self._plan_hand(now)
        if not req.handed:
            hold = [
                [0, req.n]
            ]  # the hand-off is on its way: hold everything until it is registered
        else:
            hold = self._hold(req)
            for s, k in self._walk(req.chain, req.n):
                u = self.by_end.get(s.hashes[-HB:])
                if k == s.n and u is not None and u.live and u.end == s.start + s.n:
                    self._touch(u, now, client=True)
        if "I4" in self.ablate:
            hold = []
        self._reply(msg, OK, rid=rid, hold=hold)
        self._maybe_done(req)

    def _fa_pages(self, pages) -> Optional[List[int]]:
        """gen_end's pages {group: [page index of block k, ...]}: the full-attention group's list (-1: not readable
        there -- landed before the end, or never the rank's; {}: everything landed), None if malformed."""
        if not isinstance(pages, dict):
            return None
        row = pages.get(str(self.fa_group), pages.get(self.fa_group, []))
        if not isinstance(row, list):
            return None
        if (
            set(map(type, row)) <= _INT_TYPES
        ):  # (each page's type at C speed: ~1000 pages a gen_end, a genexpr's
            return (
                row if min(row, default=0) >= -1 else None
            )  # 0.28 of gen_end's 1.1 s in a replay)
        return row if all(isinstance(x, int) and x >= -1 for x in row) else None

    def _attach_gen(self, req: _Req) -> None:
        """Once the request's first gen_end named where its blocks are in the rank's HBM (and the hand-off made them
        the rank's), its gen-owned segments are readable there: on gen and not landed is a location, not a miss."""
        if req.gen_pages is None or req.gen is None:
            return
        gen = (str(req.gen[0]), int(req.gen[1]))
        if not self.peers.get(self.gen_peers.get(gen), {}).get("gen_source"):
            self._count(
                "gen_unreadable_rank"
            )  # its hello named no gen source: what has not landed waits
            if (
                self.gen_writeback in PULL_MODES
            ):  # ... for nothing: no mover can read it, and its rank never writes
                self._lose_unpullable(req, "unreadable")
            return
        if self.gen_writeback in PULL_MODES and not self._pullers():
            self._lose_unpullable(
                req, "no_puller"
            )  # no mover lands pulls: nothing could write it back
            return
        generation, pages = req.gen_pages
        attached = []
        for s in self._gen_owned(req):
            if s.gencopy is not None:
                continue
            mine = pages[s.start : s.start + s.n]
            if len(mine) == s.n and min(mine) >= 0:
                s.gencopy = _GenCopy(req.rid, gen, generation, s.start, list(mine))
                req.gencopies.append(s.gencopy)
                if (
                    s.bridge is not None
                ):  # the new owner's copy is readable: the old rank's goes now
                    self._end_bridge(s, "replaced")
                attached.append(s)
                self._count("gen_copies")
                if self.gen_writeback == "pull" or (
                    self.gen_writeback == "pull_lazy" and "I23" in self.ablate
                ):
                    self._queue_for("/".join(map(str, gen)), s).append(s)
            else:
                self._count("gen_pages_unheld")
                if (
                    self.gen_writeback in PULL_MODES
                ):  # not readable on its rank: nothing could write it back
                    self._count("pull_lost_unheld_blocks", s.n)
                    self._lose(s, "unheld")
        for s in attached:  # readable where they are now: the ends on them may be readable whole
            if self.segs.get(s.key) is s:
                self._readable_now(s)
        if self.gen_writeback == "pull_lazy" and req.ended:
            self._lazy_hold(req, "/".join(map(str, gen)))

    def _lose_unpullable(self, req: _Req, cause: str) -> None:
        """Pull modes: what the request's rank holds of it no mover can pull, and the rank never writes: lost -- its
        next turn recomputes it (pull_lost_<cause>_blocks)."""
        for s in self._gen_owned(req):
            self._count(f"pull_lost_{cause}_blocks", s.n)
            self._lose(s, cause)

    def _pullers(self) -> Dict[str, str]:
        """The movers that land pulls from gen HBM in their arena (their hello export said `writeback`: its segments
        are registered with their NIXL agent; `pulls` alone reads into the landing pads only), by machine, if pulls
        are on."""
        if self.gen_writeback not in PULL_MODES:
            return {}
        key = (self.peers.v, self.movers.v, self.arenas.v) if self.pull_plan_cache else None
        if key is not None and self._pullers_c[0] == key:
            return self._pullers_c[1]
        out = {
            i["machine"]: p
            for p, i in self.peers.items()
            if i["role"] == "mover"
            and i.get("writeback")
            and self.movers.get(i["machine"]) == p
            and self._arenas_of(i["machine"])
        }
        if key is not None:
            self._pullers_c = (key, out)
        return out

    def _pull_only(self, s: _Seg, held: bool = False, unsigned: bool = False) -> bool:
        """In pull mode a gen-owned segment of a rank with a gen source is the movers' to pull while some mover
        pulls -- never the rank's to push as well -- unless its pulls kept failing (then it is pre-copied). `held`
        (pull_lazy's plans): so is one whose writer sig is not in yet while its chain is not selected -- held on its
        rank with the rest of the chain, the one copy; selected and still unsigned, it is pre-copied as in pull.
        `unsigned` (a reservation's size, `_chain_rest`): whatever its sig -- one that comes takes its room there."""
        if self.gen_writeback not in PULL_MODES or s.gen is None or s.attempt >= self.max_attempts:
            return False
        if (
            not s.full()
            and not unsigned
            and not (held and self.gen_writeback == "pull_lazy" and not self._pull_wanted(s))
        ):
            return False  # (unsigned: the pull could not be checked -- the rank's own pre-copy waits for its sig)
        if not self.peers.get(self.gen_peers.get((str(s.gen[0]), int(s.gen[1]))), {}).get(
            "gen_source"
        ):
            return False
        req = self.reqs.get(s.rid)
        if req is not None and req.gen_pages is not None and s.gencopy is None:
            return False  # its gen_end named no page for it: pre-copied
        return bool(self._pullers())

    def _plan_pulls(self, now: float, cap: Optional[int] = None, tick: bool = False) -> None:
        """M1b write-back: pull tasks for the gen-owned segments readable on their ranks, round-robin over the gen
        ranks: into the pulling mover's own machine (I15) with the most free grains and less than
        `pull_inflight_bytes` in flight; each takes its bytes from its gen GPU's egress only if the bucket stays at
        least half full (a gen_reads grant, the next turn's first token, never waits for a pull). Counted
        pull_plans. `tick` with pull_plan_on_tick: the only plan until the next tick -- no task cap; a rank's pulls
        may take the egress that refills until then (`ahead`, the last tick's interval), the reads' reserve left by
        the next plan; bounded by each rank's P bucket and each destination's in-flight cap (pull_tick_tasks)."""
        self._plan_at = now
        self._count("pull_plans")
        self._pull_ahead = 0.0
        if tick and self.pull_plan_on_tick:
            prev, self._tick_plan_at = self._tick_plan_at, now
            self._pull_ahead = (
                min(now - prev, self.pull_tick_ahead_s) if prev is not None and now > prev else 0.0
            )
            cap = 0  # (no task cap: the budgets size the plan)
        self._resv_trim()
        for rid in sorted(self._resv_grow_q):
            self._resv_grow(rid)
        self._resv_grow_q.clear()
        pullers = self._pullers()
        if not pullers or not (self._pull_queue or self._pull_urgent):
            return
        if self.pull_plan_cache:  # (counted as pull tasks come and go)
            inflight = {m: n for m, n in self._inflight_m.items() if n}
        else:
            inflight = {}
            for t in self.tasks.values():
                if t.kind == "pull":
                    inflight[t.arena.machine] = (
                        inflight.get(t.arena.machine, 0) + t.count * self.fa_page_bytes
                    )
        cap = int(self.pull_plan_max_tasks if cap is None or cap < 0 else cap) or math.inf
        issued = 0
        background = not (
            self.pull_urgent_first and self._landing_over()
        )  # (landing_cap_share: urgent alone)
        if not background:
            self._count("landing_cap_pull_plans_held")
        if (
            self.pull_urgent_first and self._pull_urgent
        ):  # every rank's urgent pulls first, then the background
            issued = self._plan_queues("_pull_urgent", 0.5, now, cap, issued, pullers, inflight)
            if background:
                issued = self._plan_queues("_pull_queue", 0.75, now, cap, issued, pullers, inflight)
        elif background:
            issued = self._plan_queues("_pull_queue", 0.5, now, cap, issued, pullers, inflight)
        if self._pull_ahead:
            self._count("pull_tick_tasks", issued)

    def _plan_queues(
        self,
        which: str,
        keep: float,
        now: float,
        cap: float,
        issued: int,
        pullers: Dict[str, str],
        inflight: Dict[str, int],
    ) -> int:
        """One pass of `_plan_pulls` over the queues `which` (`_pull_queue`; `_pull_urgent` first with
        pull_urgent_first): a pull takes its gen GPU's egress only while the bucket keeps `keep` of its burst after
        it (1/2; the background behind urgent ones: 3/4). The tasks issued in all, `issued` before."""
        queues: Dict[str, deque] = getattr(self, which)
        if not queues:
            return issued
        keys = sorted(queues)
        self._pull_rr = (self._pull_rr + 1) % len(keys)
        keys = keys[self._pull_rr :] + keys[: self._pull_rr]
        busy = set()
        capped: set = (
            set()
        )  # (the destinations this pass left out at their in-flight cap: pull_cap)
        waiting: Dict[
            str, set
        ] = {}  # gen -> chains that wait whole now (the ones behind them go first)
        for key in keys:
            self._gen_iv.setdefault(key, [0, 0, 0])[1] += (
                1  # (pull_by_gen: a pass with its pulls queued)
            )
        while len(busy) < len(keys):
            for key in keys:
                if key in busy:
                    continue
                if (
                    issued >= cap
                ):  # (the rest at the next plan: the next landing, hand-off or gen_end plans at once)
                    self._plan_at = -math.inf
                    self._count("pull_plan_capped")
                    busy.update(keys)
                    break
                q = queues.get(key)
                while q and not (self._pullable(q[0]) and self._pull_wanted(q[0])):
                    x = q[0]
                    if self._pullable(
                        x
                    ):  # pull_lazy: its chain is not selected (any more) -- a queued segment
                        self._count(
                            "pull_queue_unwanted"
                        )  # that a gen move gave to another request, say: queued
                    elif (
                        self.segs.get(x.key) is x and x.owner == HOST
                    ):  # (again when its chain is selected)
                        self._count(
                            "pull_dup_landed"
                        )  # a second entry of a segment that landed meanwhile
                        self._count("pull_dup_landed_blocks", x.n)
                    elif x.task is not None and x.task.kind == "pull":
                        self._count(
                            "pull_dup_queued"
                        )  # ... whose pull, from its other entry, is in flight
                        self._count("pull_dup_queued_blocks", x.n)
                    q.popleft()
                if not q:
                    busy.add(key)
                    continue
                s = q[0]
                at = "/".join(map(str, s.gencopy.gen))
                if (
                    at != key
                ):  # a gen move gave it to another rank since it was queued: that rank's queue and P
                    q.popleft()  # bucket (the pull reads that rank's HBM -- charged here, it would overrun the other's)
                    queues.setdefault(at, deque()).append(s)
                    self._count("pull_queue_rank_moved")
                    continue
                k = max(1, self.pull_task_bytes // self.fa_page_bytes)
                if s.n > k:
                    self._split(s, k)  # at most pull_task_bytes a task: the tail is queued behind
                nbytes = s.n * self.fa_page_bytes
                inst = key.rsplit("/", 1)[0]
                if self._in_quiet(inst):
                    self._count("pull_quiet_waits")
                    busy.add(
                        key
                    )  # its instance's quiet part: the write-back pauses (the tax's baseline)
                    continue
                if self._pull_level(key, inst, now) < nbytes:
                    busy.add(key)  # the instance's budget P: this rank's pulls wait
                    continue
                if (
                    self.egress.rate > 0
                    and self.egress.level(key, now) + self._pull_ahead * self.egress.rate - nbytes
                    < self.egress.burst * keep
                ):
                    busy.add(
                        key
                    )  # reads first: this rank's pulls wait for the bucket (a tick plan: as it will be by
                    continue  # the next tick's)
                near = self._pull_near(s) if self.pull_near else None
                src = self._pull_source(s)
                offered = [
                    m
                    for m in sorted(pullers)
                    if inflight.get(m, 0) + nbytes <= self.pull_inflight_bytes
                ]
                for m in pullers if len(offered) < len(pullers) else ():  # (measurement: pull_cap)
                    if m not in offered and m not in capped:
                        capped.add(m)
                        c = self._cap_iv.setdefault(m, [0, 0, 0])
                        c[0], c[1], c[2] = (
                            c[0] + 1,
                            max(c[1], inflight.get(m, 0)),
                            c[2] + inflight.get(m, 0),
                        )
                cands = [
                    (a, near.get(m, 1.0) if near else 1.0)
                    for m in offered
                    for a in self._arenas_of(m)
                    if a.owner is None
                ]
                # its source rank's machine last (I41): room -- after the others' free room, before any eviction;
                # evict -- only when no other can take the chain, even by evicting. Either way not while another is
                # only busy (its pulls in flight at the cap: it may take it next round) -- room: with free room
                if near or "I41" in self.ablate or src is None:
                    dests, own, full = cands, [], []
                else:
                    dests = [c for c in cands if c[0].machine != src]
                    own = [c for c in cands if c[0].machine == src]
                    if (
                        self.pull_source_rule == "never"
                    ):  # no NIC loopback pull: the chain waits for another machine
                        if own:
                            self._count("pull_source_excluded")
                        own = []
                    full = [m for m in pullers if m != src and m not in offered]  # (at their cap)
                resv = self._resv.get(s.rid)
                if resv is not None and (resv.arena.machine not in pullers or resv.pages < s.n):
                    self._resv_free(
                        s.rid
                    )  # its mover left, or an unsafe pull's grains are quarantined: anew
                    resv = None
                if resv is not None:  # its part of the room its chain's first pull reserved
                    if inflight.get(resv.arena.machine, 0) + nbytes > self.pull_inflight_bytes:
                        busy.add(key)
                        continue
                    arena, runs = resv.arena, self._resv_take(s.rid, s.n)
                else:
                    # no room after evicting there: the room valve (ends still landing fill the destinations, and
                    # only these pulls would land them) -- else wait
                    got, held_back = (
                        self._place_chain(s, dests, own, src, cands, full)
                        if dests or own
                        else (None, False)
                    )
                    if got is None:
                        if held_back and not dests:
                            self._count(
                                "pull_source_waits"
                            )  # only its source machine is free to take it now
                        waits = waiting.setdefault(key, set())
                        waits.add(s.rid)
                        behind = [x for x in q if x.rid not in waits]
                        if not (dests or own) or not behind:
                            busy.add(key)
                            continue
                        q.rotate(
                            -q.index(behind[0])
                        )  # no head-of-line block: a chain that fits, or that has
                        continue  # its room reserved, goes while this one waits whole
                    arena, runs = got
                    if not self._pullable(s):  # the valve gave up its own end meanwhile
                        self._resv_free(s.rid)
                        arena.release(runs)
                        continue
                q.popleft()
                more = self._pull_more(
                    key, inst, q, s, arena, pullers[arena.machine], now, nbytes, inflight, keep
                )
                nbytes += sum(x.n for x, _ in more) * self.fa_page_bytes
                self._pull_b[key] = [self._pull_level(key, inst, now) - nbytes, now]
                if self._pull_ahead:
                    self.egress.charge(key, nbytes, now)  # (into what refills before the next tick)
                else:
                    self.egress.take(key, nbytes, now)
                if near:
                    tier = {4.0: "own", 2.0: "domain"}.get(
                        near.get(arena.machine, 1.0), "elsewhere"
                    )
                    self._count(f"pull_near_{tier}")
                if (
                    src is not None
                ):  # every pull task: on its source rank's own machine (NIC loopback), or not
                    self._count("pull_on_source" if arena.machine == src else "pull_off_source")
                    if arena.machine == src:
                        self._pull_loop[src] = self._pull_loop.get(src, 0) + nbytes
                self._pull_in[arena.machine] = self._pull_in.get(arena.machine, 0) + nbytes
                self._gen_iv[key][0] += nbytes
                self._pull_task(s, arena, runs, pullers[arena.machine], now, more)
                inflight[arena.machine] = inflight.get(arena.machine, 0) + nbytes
                issued += 1
        for key in keys:
            if queues.get(key):
                self._gen_iv[key][2] += 1  # (its pulls still queued at the pass's end: waiting)
        setattr(self, which, {k: q for k, q in queues.items() if q})
        return issued

    def _plan_hand(self, now: float) -> None:
        """A hand-off or a gen_end queued a chain's pulls: a plan from it issues at most pull_plan_hand_tasks (its
        chain's first pulls start at once; on Grace: gen_end's p99 4.4 ms, handoff's 2.9 -- a full plan
        inside them), the rest at the next landing, room or tick."""
        if self.pull_plan_hand_tasks != 0:
            self._plan_soon(now, self.pull_plan_hand_tasks)

    def _plan_soon(self, now: float, cap: Optional[int] = None) -> None:
        """A landing, a hand-off, a gen_end or a room may let pulls go: planned now if the last plan is at least
        `pull_plan_gap_s` old, else at the next of these after that or the next tick (0: now, as before);
        `pull_plan_on_tick`: at the next tick, whatever comes meanwhile (pull_plans_deferred)."""
        if self.pull_plan_on_tick:
            self._count("pull_plans_deferred")
            return
        if self.pull_plan_gap_s <= 0 or now - self._plan_at >= self.pull_plan_gap_s:
            self._plan_pulls(now, cap)

    def _pull_level(self, key: str, instance: str, now: float) -> float:
        """The bytes gen `key`'s pulls may take now: a bucket at the instance's budget P holding max(a pull task,
        P x pull_burst_s), plus what the instance's last quiet part held back since the bucket's last take (P x its
        overlap, at most P x quiet_s: the pulls average P over the quiet schedule); never below what it held.
        pull_burst_s 0: a bucket of `pull_task_bytes`."""
        b = self._pull_b.get(key)
        P = self._state(instance)["B"]
        if self.pull_burst_s <= 0:
            if b is None:
                return float(self.pull_task_bytes)
            return min(float(self.pull_task_bytes), b[0] + max(0.0, now - b[1]) * P)
        cap = max(float(self.pull_task_bytes), P * self.pull_burst_s)
        if b is None:
            return cap
        dt = max(0.0, now - b[1])
        q = self._quiet(instance)
        if (
            q is not None and dt > 0
        ):  # the last quiet part's overlap with [b's take, now] (the ranks' wall clock)
            period, quiet, t0 = q
            w = self.wall()
            start = w - (w - t0) % period  # (the last quiet part began then)
            cap += P * max(0.0, min(w, start + quiet) - max(start, w - dt))
        return min(max(cap, b[0]), b[0] + dt * P)

    def _pull_source(self, s: _Seg) -> Optional[str]:
        """The machine of the rank whose HBM a pull of `s` reads (its gen copy's), None if unknown."""
        cp = s.gencopy
        return (
            (self.peers.get(self.gen_peers.get(cp.gen), {}).get("machine") or None)
            if cp is not None
            else None
        )

    def _pull_near(self, s: _Seg) -> Dict[str, float]:
        """`pull_near`: a pull's destination weights by machine -- 4 for its source rank's own (the rank whose HBM it
        reads, its gen copy's: NIC loopback), 2 for one in the same NVLink domain (known for both: `domains`), the
        rest 1 (absent: unknown, never near)."""
        src = self._pull_source(s)
        if not src:
            return {}
        domain = self.domains.get(src)
        out = {m: 2.0 for m, d in self.domains.items() if domain is not None and d == domain}
        out[src] = 4.0
        return out

    def _pullable(self, s: _Seg) -> bool:
        return (
            self.segs.get(s.key) is s
            and s.owner == GEN
            and s.task is None
            and s.gencopy is not None
            and s.gencopy.live
            and s.attempt < self.max_attempts
            and s.full()
            and s.move_by is None
        )

    # ---- a chain's room, reserved whole at its first pull (I31) ----

    def _chain_rest(self, rid: str) -> int:
        """The pages of `rid`'s chain the movers may still pull: its gen-owned segments without a task, whatever
        their sig (one that comes is pulled; one pre-copied instead takes a task and leaves the count)."""
        if self._rest is not None:
            key = (
                self.peers.v,
                self.movers.v,
                self.arenas.v,
            )  # (whose gen sources, pullers and arenas count)
            if key != self._rest_key:
                self._rest.clear()
                self._rest_key = key
            req = self.reqs.get(rid)
            got = self._rest.get(
                rid
            )  # (n, its request's rows then: one appended since is a change too)
            if got is not None and got[1] == (len(req.owned) if req is not None else -1):
                return got[0]
        req = self.reqs.get(rid)
        if req is None or req.dead:
            n = 0
        else:
            n = sum(
                x.n
                for x in self._gen_owned(req)
                if x.task is None and self._pull_only(x, unsigned=True)
            )
        if self._rest is not None:
            self._rest[rid] = (n, len(req.owned) if req is not None else -1)
        return n

    def _place_chain(self, s: _Seg, dests, own=(), src: Optional[str] = None, cands=(), busy=()):
        """((arena, runs), held back) for the pull of `s`, the first of its chain's (or one its reservation no longer
        covers): room for all of the chain still to pull in one destination arena -- the rest reserved for its later
        segments --, in `dests`, else in `own` (its source machine's, I41: pull_source_rule room -- when no
        destination has free room, before any eviction, the pool's one LRU over both; evict -- only when none of
        `dests` can, even by evicting), else None: the chain waits whole (pull_chain_waits) and nothing of it lands
        meanwhile. `own` is held back while one of `busy` (other machines at their in-flight cap) could take the
        chain next round -- room: one with free room for it; evict: any. A chain larger than every destination arena
        goes segment by segment (pull_chain_oversize). I31 ablated: room for `s` alone. `src` and `cands` (every
        destination offered) only feed the event the tests check I41 by."""
        need = max(s.n, self._chain_rest(s.rid))
        if self.pull_source_rule == "evict":
            held_back = bool(busy)
        else:
            whole = (
                "I31" not in self.ablate
                and s.rid not in self._by_segment
                and need * self.fa_grains <= max(a.usable for a, _ in [*dests, *own])
            )
            held_back = any(
                self._free_room(a) >= (need if whole else s.n) * self.fa_grains
                for m in busy
                for a in self._arenas_of(m)
                if a.owner is None
            )
        last = [] if held_back else list(own)
        if not dests and not last:
            return None, held_back
        whole = (
            "I31" not in self.ablate
            and s.rid not in self._by_segment
            and need * self.fa_grains <= max(a.usable for a, _ in [*dests, *last])
        )
        if "I31" not in self.ablate and not whole and s.rid not in self._by_segment:
            self._count("pull_chain_oversize")
            self._by_segment.add(
                s.rid
            )  # (and stays so: its first segments may land before the rest would fit)
        pages = need if whole else s.n
        others = busy_free = None
        if self.record_events and src is not None:
            others = [
                {"arena": list(a.key), "room": a.free + self._evictable_grains(a), "free": a.free}
                for a, _ in cands
                if a.machine != src
            ]
            busy_free = max(
                [a.free for m in busy for a in self._arenas_of(m) if a.owner is None], default=0
            )
        src_free = max([a.free for a, _ in own], default=0)
        evicted0 = self.counts.get("evicted_local", 0)
        got = self._alloc(dests, pages, self.fa_grains, valve=s.rid, last=last, kind="pull")
        if got is None:
            self._count("pull_chain_waits" if whole else "pull_no_room")
            self._event(
                "pull_no_room",
                rid=s.rid,
                start=s.start,
                n=s.n,
                chain=need if whole else 0,
                oversize="I31" not in self.ablate and not whole,
            )
            self._resv_wait_t0.setdefault(
                s.rid, self.clock()
            )  # (the stats line's pull_resv_wait_s)
            return None, held_back
        t0 = self._resv_wait_t0.pop(s.rid, None)
        if t0 is not None:  # it waited for room
            self._resv_waits.append(self.clock() - t0)
        arena, runs = got
        if last and dests and arena.machine == src:
            self._count(
                "pull_source_fallback"
            )  # other machines were offered, none could take it (room: had room)
        if others is not None:
            self._event(
                "pull_place",
                rid=s.rid,
                start=s.start,
                need=pages * self.fa_grains,
                dest=arena.machine,
                source=src,
                held_back=held_back,
                others=others,
                busy_free=busy_free,
                src_free=src_free,
                evicted=self.counts.get("evicted_local", 0) - evicted0,
                rule=self.pull_source_rule,
            )
        if whole and need > s.n:
            mine, rest = self._split_runs(runs, s.n * self.fa_grains)
            self._resv[s.rid] = _Host(
                arena,
                rest,
                need - s.n,
                self.fa_grains,
                G_WRITING,
                self._pullers().get(arena.machine, ""),
            )
            arena.set_state(rest, CODE[G_WRITING])
            self._count("pull_chains_reserved")
            runs = mine
        return (arena, runs), held_back

    @staticmethod
    def _split_runs(runs, grains: int):
        """(the first `grains` grains of `runs`, the rest), runs cut where needed."""
        mine, rest, left = [], [], int(grains)
        for seg, off, n in runs:
            if left >= n:
                mine.append((seg, off, n))
                left -= n
            elif left > 0:
                mine.append((seg, off, left))
                rest.append((seg, off + left, n - left))
                left = 0
            else:
                rest.append((seg, off, n))
        return mine, rest

    def _resv_take(self, rid: str, pages: int):
        """`pages` pages of `rid`'s reservation, for a pull of its chain (the entry goes when empty)."""
        h = self._resv[rid]
        mine, h.runs = self._split_runs(h.runs, pages * h.gpp)
        h.pages -= pages
        if h.pages <= 0:
            del self._resv[rid]
        return mine

    def _resv_free(self, rid: str) -> None:
        h = self._resv.pop(rid, None)
        if h is not None and h.runs:
            h.arena.release(h.runs)

    def _resv_give(self, rid: str, h: _Host) -> bool:
        """A failed pull's grains (nothing writes them: refused or failed) back to its chain's reservation -- its retry
        takes them there --, if it still has one in their arena or none. False: let go as usual."""
        if (
            "I31" in self.ablate
            or h.state != G_WRITING
            or h.readers
            or h.inflight
            or self._chain_rest(rid) <= 0
        ):
            return False
        r = self._resv.get(rid)
        if r is None:
            self._resv[rid] = _Host(h.arena, list(h.runs), h.pages, h.gpp, G_WRITING, h.writer)
        elif r.arena is h.arena:
            r.runs, r.pages = r.runs + list(h.runs), r.pages + h.pages
        else:
            return False
        h.state, h.obj = G_FREE, None  # (its grains stay written-for: the reservation's now)
        return True

    def _resv_trim(self) -> None:
        """Reservations no bigger than what their chains may still pull: the rest back to the free list (a chain that
        landed, gave way, or went for its own reasons keeps nothing)."""
        for rid in list(self._resv):
            h = self._resv[rid]
            extra = h.pages - self._chain_rest(rid)
            if extra >= h.pages:
                self._resv_free(rid)
            elif extra > 0:
                rest, h.runs = self._split_runs(h.runs, extra * h.gpp)
                h.pages -= extra
                h.arena.release(rest)

    def _pull_more(
        self,
        key: str,
        inst: str,
        q: deque,
        s: _Seg,
        arena: GrainArena,
        mover: str,
        now: float,
        nbytes: int,
        inflight: Dict[str, int],
        keep: float = 0.5,
    ) -> List[Tuple[_Seg, list]]:
        """Item 7 (pull_parts, a mover whose hello said pull_parts): the segments after `s` in its rank's queue that
        go in the same task -- the same chain, the next blocks, the same gen copy, the same destination arena's
        reservation --, popped from the queue with their runs, while the task stays within pull_parts_bytes, the
        rank's P bucket, the destination's in-flight cap and its egress bucket's half (reads first: a whole task
        leaves the bucket half full -- with the pool's 256 MiB burst a task is at most 128 MiB, 4 segments)."""
        if not self.pull_parts or not self.peers.get(mover, {}).get("pull_parts"):
            return []
        more: List[Tuple[_Seg, list]] = []
        k = max(1, self.pull_task_bytes // self.fa_page_bytes)
        last, total = s, nbytes
        while q:
            x = q[0]
            r = self._resv.get(s.rid)
            if (
                x.rid != s.rid
                or x.start != last.start + last.n
                or not self._pullable(x)
                or r is None
                or r.arena is not arena
                or x.gencopy.gen != s.gencopy.gen
                or x.gencopy.generation != s.gencopy.generation
            ):
                break
            if x.n > k:
                self._split(x, k)
            n = x.n * self.fa_page_bytes
            if (
                total + n > self.pull_parts_bytes
                or r.pages < x.n
                or self._pull_level(key, inst, now) < total + n
                or inflight.get(arena.machine, 0) + total + n > self.pull_inflight_bytes
                or (
                    self.egress.rate > 0
                    and self.egress.level(key, now)
                    + self._pull_ahead * self.egress.rate
                    - total
                    - n
                    < self.egress.burst * keep
                )
            ):
                break
            q.popleft()
            more.append((x, self._resv_take(s.rid, x.n)))
            last, total = x, total + n
        return more

    def _pull_task(self, s: _Seg, arena: GrainArena, runs, mover: str, now: float, more=()) -> None:
        """A pull order for `s` and, with pull_parts, the `more` segments after it (one task, a part each: `parts`
        [[first_block, count], ...], its timeout and deadline grown by its bytes at pull_parts_bps)."""
        req = self.reqs[s.rid]
        t0 = self._pull_wait_t0.pop(s.rid, None)
        if t0 is not None:  # its chain's first pull since its decode ended
            self._pull_waits.append(now - t0)
        parts = [(s, runs)] + list(more)
        pages = sum(x.n for x, _ in parts)
        grow = pages * self.fa_page_bytes / self.pull_parts_bps if more else 0.0
        t = self._new_task("pull", req, mover, arena, s.start, now + self.plan_due_s + grow)
        wire, src, cps, sigs = [], [], [], []
        for x, rx in parts:
            h = self._new_host(arena, rx, x.n, self.fa_grains, mover)
            h.obj = x
            t.parts.append((x, h))
            self._landing_add(t, h)
            x.task = t
            cp = x.gencopy
            cp.readers += 1  # the pull reads the rank's pages: they stay until its answer (I16)
            cps.append(cp)
            wire += split_pages(h.wire(), h.pages, h.gpp)
            src += list(cp.pages)
            sigs.append(x.sigs)
        t.count, t.state, t.checker = pages, "pulling", mover
        if self.pull_plan_cache:
            self._inflight_t[t.tid] = (arena.machine, t.count * self.fa_page_bytes)
            self._inflight_m[arena.machine] = (
                self._inflight_m.get(arena.machine, 0) + t.count * self.fa_page_bytes
            )
        self._pull_reads[t.tid] = cps
        if self._kb_on():
            self._kb_issue(t, s.gencopy.gen, pages)
        self._count("pull_tasks")
        self._count("pull_bytes", pages * self.fa_page_bytes)
        if more:
            self._count("pull_parts_tasks")
            self._count("pull_parts_segments", len(parts))
        if self.gen_writeback == "pull_lazy":
            self._count("lazy_pulls")
            self._count("lazy_pull_bytes", pages * self.fa_page_bytes)
        cp = s.gencopy
        order = {
            "op": "pull",
            "task": t.tid,
            "rid": t.rid,
            "version": t.stamp,
            "group": self.fa_group,
            "machine": arena.machine,
            "land": True,
            "pages": wire,
            "source": {
                "instance": cp.gen[0],
                "rank": cp.gen[1],
                "generation": cp.generation,
                "pages": src,
            },
            "timeout_s": round(self._pull_timeout_s() + grow, 6),
        }
        if more:
            order["parts"] = [[x.start, x.n] for x, _ in parts]
        self._send(mover, order, b"".join(sigs))

    def _pull_timeout_s(self) -> float:
        """What a pull's NIXL read may take: less than its task's deadline (plan_due_s), which must also cover the
        mover's check and its `landed` -- else a read close to its timeout lands after the deadline and its grains
        go to quarantine though it worked: plan_due_s - 2 s or 0.75 x plan_due_s, whichever is smaller (the latter
        alone when plan_due_s is under 2 s: the test world)."""
        t = min(self.plan_due_s - 2.0, 0.75 * self.plan_due_s)
        return round(t if t > 0 else 0.75 * self.plan_due_s, 6)

    def _pull_done(self, t: _Task, msg: dict, why: Optional[str] = None) -> None:
        """A mover's `landed` for a pull: read and ok -> the host owns the blocks (the gen's release waits for its
        gen_reads, I16); read but not ok -> the source is void (its rank releases), the grains free; refused or
        failed -> the grains free at once, pulled again later; unsafe -> they stay quarantined to that mover until its
        link closes, pulled again later."""
        how = str(msg.get("pull") or "read")
        if why is None and len(t.parts) > 1 and isinstance(msg.get("parts"), list):
            return self._pull_done_parts(t, msg)
        verdict = self._verdict(msg, int(msg.get("group", self.fa_group)))
        cps = self._pull_reads.pop(
            t.tid, []
        )  # its read of the rank's pages is over (or its bytes are not used)
        kb = self._kb_pull_ended(t, cps)
        if how == "read" and verdict == "accept":
            self._count("pull_landed")
            by = self._pull_landed_by.setdefault(t.arena.machine, [0, 0])
            by[0] += 1
            by[1] += t.count * self.fa_page_bytes
            gen = next((o.gen for o, _ in t.parts if o.gen is not None), None)
            if self._src_q and gen is not None:
                self._source_readable(
                    ("gen", f"{gen[0]}/{gen[1]}"), "pull"
                )  # (the mover read that rank's HBM)
            self._apply(t)
            for cp in cps:
                self._gen_unread(cp)
            if self.gen_writeback == "pull_lazy" and gen is not None:
                self._lazy_landed(t.rid, f"{gen[0]}/{gen[1]}", t.count * self.fa_page_bytes)
            if kb is not None:
                self._kb_landed(kb, t.count * self.fa_page_bytes)
            return
        if how == "read":  # its bytes are not their signatures: why, before anything of it changes
            self._pull_bad_cause(t, msg, cps)
        current = [o for o, _ in t.parts if self._current(t, o)]
        self._retire(t)
        for o, h in t.parts + [(None, x) for x in t.dropped]:
            if o is not None and o.task is t:
                o.task = None
            if how == "unsafe":
                self._quarantine(
                    h, t.writer, t.rid, check=True, why="pull_unsafe"
                )  # (its read may still write: the
                #                                                                        mover's word)
            else:
                self._landed_io(h)
                if how == "read" or not self._resv_give(t.rid, h):
                    self._let_go(h)
        for o in current:
            if how == "read":
                self._lose(o, "pull_bad")
            else:
                o.attempt += 1
                self._requeue(o)
        self._count(f"pull_{why or (how if how in ('refused', 'failed', 'unsafe') else 'bad')}")
        for cp in cps:
            self._gen_unread(cp)
        if why == "timeout" and self.keep_timeout_drop and self._keep_on():
            self._keep_timed_out(t)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    @staticmethod
    def _part_rows(msg: dict) -> List[Tuple[int, int, str]]:
        """A multi-part pull's `landed` parts as (first block, end block, verdict: accept / bad / refused / failed /
        unsafe)."""
        out = []
        for row in msg.get("parts") or ():
            try:
                first, count, how = int(row[0]), int(row[1]), str(row[2])
                ok = bool(row[3]) if len(row) > 3 else False
                bad = int(row[4] or 0) if len(row) > 4 else 0
            except (TypeError, ValueError, IndexError):
                continue
            out.append(
                (
                    first,
                    first + count,
                    "accept"
                    if how == "read" and ok and not bad
                    else "bad"
                    if how == "read"
                    else how,
                )
            )
        return out

    def _pull_done_parts(self, t: _Task, msg: dict) -> None:
        """Item 7: a multi-part pull's `landed` with a verdict per part (`parts` [[first_block, count, how, ok,
        mismatch_pages], ...]): each part as a one-part task's answer -- read and ok: the host owns it; read and not
        ok: its source is void; refused / failed: its grains back to the chain's reservation, pulled again; unsafe
        (or a part the mover did not name): quarantined to the mover. The task's other books (in flight, the gen
        copies' read counts) close once."""
        top = str(msg.get("pull") or "read")
        rows = self._part_rows(msg)

        def of(o) -> str:  # (a part a split cut since the order: the verdict of the part it was in)
            got = next((v for a, b, v in rows if a <= o.start < b), None)
            return got if got in ("accept", "bad", "refused", "failed", "unsafe") else "unsafe"

        cps = self._pull_reads.pop(t.tid, [])
        kb = self._kb_pull_ended(t, cps)
        acc = {id(o) for o, _ in t.parts if of(o) == "accept" and self._current(t, o)}
        gen = next((o.gen for o, _ in t.parts if id(o) in acc and o.gen is not None), None)
        if acc:
            self._count("pull_landed")
            by = self._pull_landed_by.setdefault(t.arena.machine, [0, 0])
            by[0] += 1
            by[1] += sum(o.n for o, _ in t.parts if id(o) in acc) * self.fa_page_bytes
            self._apply(t, only=acc)
        if any(of(o) == "bad" for o, _ in t.parts):
            self._pull_bad_cause(t, msg, cps)
        rest = [(o, h) for o, h in t.parts if id(o) not in acc]
        current = [o for o, _ in rest if self._current(t, o)]
        self._retire(t)
        for o, h in rest + [(None, x) for x in t.dropped]:
            how = of(o) if o is not None else top
            if o is not None and o.task is t:
                o.task = None
            if how == "unsafe":
                self._quarantine(
                    h, t.writer, t.rid, check=True, why="pull_unsafe"
                )  # (its read may still write:
                #                                                                        the mover's word)
            else:
                self._landed_io(h)
                if how in ("bad", "accept") or not self._resv_give(t.rid, h):
                    self._let_go(h)
        for o in current:
            how = of(o)
            self._count(f"pull_part_{how}")
            if how == "bad":
                self._lose(o, "pull_bad")
            else:
                o.attempt += 1
                self._requeue(o)
        for cp in cps:
            self._gen_unread(cp)
        if self.gen_writeback == "pull_lazy" and gen is not None:
            self._lazy_landed(
                t.rid,
                f"{gen[0]}/{gen[1]}",
                sum(o.n for o, _ in t.parts if id(o) in acc) * self.fa_page_bytes,
            )
        if kb is not None and acc:
            self._kb_landed(kb, sum(o.n for o, _ in t.parts if id(o) in acc) * self.fa_page_bytes)
        req = self.reqs.get(t.rid)
        if req is not None:
            self._maybe_done(req)

    def _repull(self, s: _Seg) -> None:
        """A pre-copy of `s` ended without landing, or its writer's sig came: in pull mode, signed and without a task,
        it is the movers' (again) -- in pull_lazy only once its chain is selected."""
        if s.task is None and s.gencopy is not None and self._pull_only(s) and self._pull_wanted(s):
            self._queue_for("/".join(map(str, s.gencopy.gen)), s).append(s)
            if (
                s.rid in self._resv
            ):  # its chain's reservation takes its room before the next pulls are placed
                self._resv_grow_q.add(s.rid)

    def _resv_grow(self, rid: str) -> None:
        """Blocks came back to the pulls of a chain whose room is reserved (a pre-copy of them ended without landing):
        their room joins the reservation, in the same arena by the room rule there -- the room valve too, as for any
        pull --, so the chain still lands whole (I31). No room there even so, counted (pull_resv_short): its pulls
        take what is left, then are placed anew. (From `_plan_pulls`, never inside the failure that let them go.)"""
        r = self._resv.get(rid)
        short = self._chain_rest(rid) - r.pages if r is not None and "I31" not in self.ablate else 0
        if short <= 0:  # (a late sig's blocks, say: counted at the reservation already)
            return
        got = self._alloc([(r.arena, 1.0)], short, self.fa_grains, valve=rid, kind="pull")
        if got is None or self._resv.get(rid) is not r:
            if got is not None:
                got[0].release(got[1])  # (the valve gave up its own chain meanwhile)
            self._count("pull_resv_short")
            self._event(
                "pull_resv_short", rid=rid, n=short
            )  # (a known gap, as an unsafe pull's shortfall)
            return
        _, runs = got
        r.arena.set_state(runs, CODE[G_WRITING])
        r.runs = list(r.runs) + list(runs)
        r.pages += short
        self._count("pull_resv_grown")

    def _pull_wanted(self, s: _Seg) -> bool:
        """Whether a pull-only segment goes to the pull queue now: always in pull mode; in pull_lazy only when its
        chain is selected (its rank short of room)."""
        if self.gen_writeback == "pull":
            return True
        if self.gen_writeback != "pull_lazy" or s.gen is None:
            return False
        return "I23" in self.ablate or s.rid in self._lazy_sel.get(f"{s.gen[0]}/{s.gen[1]}", ())

    # ---- pull_lazy: a finished chain stays on its rank, the one copy, until the rank needs the room ----

    def _lazy_hold(self, req: _Req, key: str) -> None:
        """pull_lazy: the request's decode ended, its rank keeps what has not landed -- a held finished chain, the one
        copy, readable there (gen_reads) until its rank is short of room (`_lazy_check`)."""
        owned = self._gen_owned(req)
        if not any(self._pull_only(s, True) for s in owned):
            return  # nothing of it the movers could pull (no gen source, no puller): its rank pre-copies it, as d2h
        held = self._lazy_held.setdefault(key, {})
        if req.rid not in held:
            held[req.rid] = req.ended_at if req.ended_at is not None else self.clock()
            if self.keep_max_age_s > 0 and self._keep_on() and not self._wm_on():
                heapq.heappush(self._keep_age_q.setdefault(key, []), (held[req.rid], req.rid))
        inst, rank = key.rsplit("/", 1)
        if self._keep_paused((inst, int(rank))):
            self._keep_refuse(req, key, owned, self._flow.get(key))
        if "I24" in self.ablate:  # its pages released at once, the rows kept
            for s in owned:
                self._note(req.rid, 0, s.start, s.n, False, False)

    def _lazy_holds(self, rid: str) -> bool:
        """The held request still owns a segment on its rank (its first one found: in one run 1.77 M calls a list
        of all of them each)."""
        req = self.reqs.get(rid)
        return req is not None and any(
            s.owner == GEN and s.rid == rid and self.segs.get(s.key) is s for s in req.owned
        )

    def _on_room(self, msg: dict, payload: bytes) -> None:
        """pull_lazy: a generation rank's room per GPU pool group (protocol.FIELDS room), kept, and the rank checked
        against its marks at once."""
        info = self.peers.get(msg.get("peer"), {})
        if info.get("role") != "gen":
            self._count("room_not_gen")
            return
        try:
            r = {f: max(0, int(msg.get(f) or 0)) for f in ROOM_FIELDS}
        except (TypeError, ValueError):
            self._count("room_bad")
            return
        r["at"] = now = self.clock()
        for f in ROOM_FLOW_FIELDS:  # (None: an older rank's room, or one without keep_flow)
            v = msg.get(f)
            r[f] = float(v) if isinstance(v, (int, float)) and v >= 0 else None
        r["pad_short"] = msg.get("pad_short") is True or msg.get("pad_short") == 1
        key = f"{info['instance']}/{info['rank']}"
        self._room[key] = r
        self._count("room_reports")
        if (
            self._kb_on()
        ):  # keep_budget (both pull modes): its layer 1 now, and its pulls' expected landings back
            self._kb_room((str(info["instance"]), int(info["rank"])), msg.get("peer"), now)
        if self.gen_writeback == "pull_lazy":
            if self._keep_flow_on():
                self._keep_flow(key, r, now)
            self._lazy_check(key, now)
            if r["pad_short"] and self.keep_pad_release and self._keep_on():
                self._keep_pad(key, now)
            self._plan_soon(now)

    def _lazy_check(self, key: str, now: float) -> None:
        """pull_lazy, one rank: while it is short of room in a pool group -- its free share there under its low mark
        max(lazy_low, need / total) -- its oldest held finished chains (by gen_end) are selected, whole, until with
        those selected already every short group would be back at its high mark (lazy_band above), a chain counted
        at the rank's own average pages per held finished request in that group; a held segment whose writer sig has
        not come sig_wait_s after its decode ended is given up (sig_timeout). A chain that left the rank since
        (landed, or voided) counts as selected still until a room report lazy_release_s after it -- the report in
        hand may predate its release: re-checked at every tick, it would take one more chain per landing. Their
        segments go to the pull queue in chain order, chain after chain; nothing else in pull_lazy queues a pull.
        Never a drop: a chain goes only by landing, or for its own reasons (lost, superseded, a failed check)."""
        held = self._lazy_held.get(key, {})
        sel = self._lazy_sel.setdefault(key, {})
        freed = self._lazy_freed.setdefault(key, {})
        for rid in [x for x in held if not self._lazy_holds(x)]:  # landed or voided meanwhile
            held.pop(rid, None)
            self._keep_at.pop(rid, None)
            self._keep_left.get(key, {}).pop(rid, None)
            self._flow_end.get(key, set()).discard(rid)
            self._keep_timeouts.pop(rid, None)
            self._keep_timeout_dead.discard(rid)
            freed.setdefault(rid, now)
        for rid in [x for x in sel if x not in held]:
            sel.pop(rid, None)
        for rid in list(
            held
        ):  # a writer sig still missing sig_wait_s after the decode ended: given up, as the check
            req = self.reqs.get(
                rid
            )  # of a pre-copy would (sig_timeout) -- else every reader of it waits for it
            if (
                req is not None
                and req.ended_at is not None
                and now - req.ended_at > self.sig_wait_s
            ):
                for x in [y for y in self._gen_owned(req) if not y.full() and y.task is None]:
                    self._count("lazy_sig_timeout")
                    self._lose(x, "sig_timeout")
        r = self._room.get(key)
        if r is None:
            return
        for rid in [
            x
            for x, at in freed.items()
            if r["at"] >= at + self.lazy_release_s or "I30" in self.ablate
        ]:
            del freed[
                rid
            ]  # the report came after its rank released it: its pages are in the report's free
        n = r["held_finished"]
        keep = self._keep_on()
        wm = (
            keep and self._wm_on()
        )  # (keep_policy watermark: lazy_low / lazy_band below, no age cap, no keep marks)
        if keep and self.keep_max_age_s > 0 and not wm:
            self._keep_aged(key, held, sel, freed, now)
        marks = self._keep_marks(r) if keep and not wm else None
        short, chains, band, cap_only = [], 0, False, False
        for g, name in (("", "fa"), ("win_", "win")):
            total = r[f"{g}total_pages"]
            if total <= 0:
                continue
            free = r[f"{g}free_pages"]
            per = r[f"{g}held_finished_pages"] / n if n else 0.0
            if (
                marks is not None and not g
            ):  # keep_on_gen's FA marks, in pages: the low water and its band's top
                low_p, top_p = marks
                over = self._keep_over(
                    key, r
                )  # (past the rank's keep cap: as many chains as bring it back under)
                if over > 0:
                    chains = max(chains, math.ceil(over / per) if per > 0 else len(held))
                if free >= top_p:
                    if over > 0:
                        short.append(name)
                        cap_only = True
                    continue
                short.append(name)
                if free < low_p:  # under the low water: as many whole chains as bring it back above
                    bridged = self._keep_bridges_first(
                        key, r, low_p - free
                    )  # (bridge copies first)
                    if free + bridged < low_p:
                        chains = max(
                            chains,
                            math.ceil((low_p - free - bridged) / per) if per > 0 else len(held),
                        )
                else:  # in the band: one chain a step, up to its top
                    band = True
                    chains = max(
                        chains,
                        self._keep_band(
                            key,
                            now,
                            len(sel) + len(freed),
                            math.ceil((top_p - free) / per) if per > 0 else len(held),
                        ),
                    )
                continue
            low = max(self.lazy_low, r[f"{g}need_pages"] / total)
            high = min(1.0, low + self.lazy_band)
            if free >= low * total:
                continue
            short.append(name)
            chains = max(chains, math.ceil((high * total - free) / per) if per > 0 else len(held))
        if not short:
            self._lazy_short.pop(key, None)
            self._keep_band_at.pop(key, None)
            self._keep_ep.pop(key, None)
            freed.clear()
            return
        if key not in self._lazy_short:
            self._lazy_short[key] = now
            self._count("lazy_short_episodes")
            if keep:
                self._keep_ep[key] = False
                self._count("keep_episodes")
        if keep and not self._keep_ep.get(key) and r["need_pages"] > r["free_pages"]:
            self._keep_ep[key] = (
                True  # an admission refused while this shortness lasts: the hard floor
            )
            self._count("keep_episodes_hard_floor")
        start = self._lazy_short[key]
        binding = short[0] if len(short) == 1 else "both"
        if (
            "I25" in self.ablate and held and now - start > self.plan_due_s
        ):  # dropped instead of waiting for pulls
            rid = min(held, key=held.get)
            for x in list(self._gen_owned(self.reqs[rid])):
                self._lose(x, "lazy_lag")
            held.pop(rid, None)
            sel.pop(rid, None)
            self._lazy_short[key] = now
        order = (lambda x: (self._chain_order(x, held), held[x])) if keep else held.get
        tail = self._host_tail() if keep else None
        left = self._keep_left.setdefault(key, {}) if keep else {}
        if keep:
            self._keep_stuck(key, held, sel, freed, left, now)
        cands = deque(
            sorted(held, key=order, reverse="I26" in self.ablate)
        )  # (ties: in the order they ended)
        while cands:
            rid = cands.popleft()
            if len(sel) + len(freed) >= chains:
                break
            if rid in sel or rid not in held or rid in left:
                continue
            sel[rid] = start
            if (
                self.pull_urgent_first and not band
            ):  # (under a low water: an admission needs the room)
                self._urgent_rids.add(rid)
                self._count("pull_urgent_chains")
            self._count("lazy_pull_chains")
            self._count(f"lazy_pull_binding_{binding}")
            self._event("lazy_select", gen=key, rid=rid, ended_at=held[rid], binding=binding)
            if keep:
                self._keep_band_at[key] = now
                self._count(
                    "keep_cap_chains"
                    if cap_only
                    else "keep_band_chains"
                    if band and "fa" in short and len(short) == 1
                    else "keep_low_chains"
                )
                if not self._keep_take(
                    key, rid, held, sel, freed, tail, now
                ):  # dropped (its segments a younger
                    cands = deque(
                        sorted((x for x in cands if x in held), key=order)
                    )  # end uses: queued here, or
                    #                                     left on the rank) -- the ends its drop voided place their
                    continue  # chains anew
            for x in sorted(self._gen_owned(self.reqs[rid]), key=lambda y: y.start):
                if self._pullable(x) and self._pull_only(x):
                    self._queue_for(key, x).append(x)
        if keep and left and len(sel) + len(freed) < chains and r["need_pages"] > r["free_pages"]:
            self._keep_forced(
                key, held, sel, freed, left, now
            )  # every candidate tried, an admission still short

    def _keep_on(self) -> bool:
        return self.keep_on_gen and self.gen_writeback == "pull_lazy"

    def _keep_marks(self, r: dict) -> Optional[Tuple[float, float]]:
        """`keep_on_gen`: a rank's FA low water -- keep_low_water_share of its room's total_pages, at least what its
        refused admissions need -- and its early band's top (keep_early_band_share of them above), in pages, not
        rounded; None before the FA page size is known. With keep_flow the top is at least the low water + (D + G) x
        keep_flow_h_s: H seconds of the rank's admissions and decode growth (its room's admit_bps, grow_bps)."""
        if self.fa_page_bytes <= 0:
            return None
        total = r["total_pages"]
        low = max(self.keep_low_water_share * total, float(r["need_pages"]))
        top = low + self.keep_early_band_share * total
        if self._keep_flow_on():
            flow = (r.get("admit_bps") or 0.0) + (r.get("grow_bps") or 0.0)
            top = max(top, low + flow * self.keep_flow_h_s / self.fa_page_bytes)
        return low, top

    def _keep_flow_on(self) -> bool:
        return self.keep_flow and self._keep_on() and self.keep_policy != "watermark"

    def _keep_flow_cap(self, key: str) -> float:
        """keep_flow: P x (1 - quiet_s / quiet_period_s) of rank `key`'s instance, bytes/s -- what its pulls may
        take on average over the quiet schedule."""
        st = self._inst.get(
            key.rsplit("/", 1)[0]
        )  # (never made here: an instance's state starts its quiet schedule)
        p = st["B"] if st is not None else self._fixed_bps() or self.precopy_gibps * (1 << 30)
        quiet = (
            self.quiet_s / self.quiet_period_s
            if self.quiet_s > 0 and self.quiet_period_s > 0
            else 0.0
        )
        return p * max(0.0, 1.0 - quiet)

    def _keep_flow(self, key: str, r: dict, now: float) -> None:
        """keep_flow, at rank `key`'s room report `r`: its measured egress -- the bytes of its chains' pulls landed
        since the last report over that interval, into an EWMA of keep_flow_tau_s, when its pull queue had work
        waiting at either end of it (the egress, P, quiet or host room bound the pulls), else relaxing to P x (1 -
        quiet share) -- then E = min(that ceiling, the measured), D its room's admit_bps; pause the keep at D > rho x
        E, resume at D <= rho x (1 - hyst) x E. A room without D resumes it (an older rank keeps as before)."""
        cap = self._keep_flow_cap(key)
        f = self._flow.get(key)
        if f is None:
            f = self._flow[key] = {
                "at": now,
                "out": 0,
                "busy": False,
                "meas": cap,
                "paused": False,
                "paused_s": 0.0,
                "refused": 0,
                "D": None,
                "E": cap,
            }
        busy = bool(self._pull_queue.get(key))
        dt = now - f["at"]
        if dt > 0:
            if f["paused"]:
                f["paused_s"] += dt
            sample = f["out"] / dt if busy or f["busy"] else cap
            f["meas"] += (1.0 - math.exp(-dt / self.keep_flow_tau_s)) * (sample - f["meas"])
            f["at"], f["out"] = now, 0
        f["busy"] = busy
        d, e = r.get("admit_bps"), min(cap, f["meas"])
        f["D"], f["E"] = d, e
        was = f["paused"]
        if not f["paused"] and d is not None and d > self.keep_flow_rho * e:
            f["paused"] = True
            self._count("keep_flow_pauses")
            self._event("keep_flow_pause", gen=key, D=d, E=e)
        elif f["paused"] and (
            d is None or d <= self.keep_flow_rho * (1.0 - self.keep_flow_hyst) * e
        ):
            f["paused"] = False
            self._count("keep_flow_resumes")
            self._event("keep_flow_resume", gen=key, D=d, E=e)
        if f["paused"] != was:  # (the hold valve: a paused rank's hand-offs go inclusive)
            inst, rank = key.rsplit("/", 1)
            self._hold_check((inst, int(rank)))

    def _keep_refuse(self, req: _Req, key: str, owned: List[_Seg], f: dict) -> None:
        """keep_flow: rank `key`'s keep is paused (D > rho x E) as `req`'s decode ended: its chain is not kept --
        selected at once, its segments queued for their pulls as pull mode queues them at gen_end; its rank releases
        them as they land (task-0 rows, cause pull). Counted keeps_refused."""
        sel = self._lazy_sel.setdefault(key, {})
        if req.rid in sel:
            return
        sel[req.rid] = self.clock()
        self._flow_end.setdefault(key, set()).add(req.rid)
        f["refused"] += 1
        self._count("keeps_refused")
        self._event("keep_refused", gen=key, rid=req.rid, D=f["D"], E=f["E"])
        q = None
        for x in sorted(owned, key=lambda y: y.start):
            if self._pullable(x) and self._pull_only(x):
                q = q if q is not None else self._pull_queue.setdefault(key, deque())
                q.append(x)

    def keep_flow_stats(self) -> dict:
        """keep_flow's part of keep_on_gen on the stats line: its options, the paused seconds and the refused keeps
        in all and per rank with its D, E (GiB/s) and whether its keep is paused now."""
        now = self.clock()
        gib = float(1 << 30)
        ranks = {
            k: {
                "D_gibps": None if f["D"] is None else round(f["D"] / gib, 3),
                "E_gibps": round(f["E"] / gib, 3),
                "paused": f["paused"],
                "keep_paused_s": round(self._paused_s(f, now), 3),
                "keeps_refused": f["refused"],
            }
            for k, f in sorted(self._flow.items())
        }
        for book in (self._pause_bind, self._pause_pred):
            for rid in [x for x, t0 in book.items() if now - t0 > 600.0]:
                del book[rid]  # (a bind that wrote nothing, a request that never handed off)
        c = self.counts
        return {
            "on": self._keep_flow_on(),
            "rho": self.keep_flow_rho,
            "hyst": self.keep_flow_hyst,
            "h_s": self.keep_flow_h_s,
            "tau_s": self.keep_flow_tau_s,
            "keep_paused_s": round(sum(r["keep_paused_s"] for r in ranks.values()), 3),
            "keeps_refused": self.counts.get("keeps_refused", 0),
            "pauses": self.counts.get("keep_flow_pauses", 0),
            "resumes": self.counts.get("keep_flow_resumes", 0),
            "landed_chains": self.counts.get("keep_flow_landed_chains", 0),
            "inclusive_binds": c.get("keep_paused_inclusive_binds", 0),
            "inclusive_handoffs": c.get("keep_paused_inclusive_handoffs", 0),
            "ctx_write_bytes_total": c.get("keep_paused_ctx_write_bytes", 0),
            "ctx_write_bytes": dict(sorted(self._pause_ctx.items())),
            "ranks": ranks,
        }

    @staticmethod
    def _paused_s(f: dict, now: float) -> float:
        """keep_flow: a rank's paused seconds in all, the pause now running included."""
        return f["paused_s"] + (now - f["at"] if f["paused"] else 0.0)

    def _keep_band(self, key: str, now: float, inflight: int, cap: int) -> int:
        """The chains a rank in its early band may have taken now: those still counted (`inflight`: selected, or
        freed and not yet in a report) and one a step -- its instance's -- since the band last took one (one at
        once when it has not in this shortness), at most `cap` (enough for its top)."""
        at = self._keep_band_at.get(key)
        step = self._inst_step(key.rsplit("/", 1)[0])
        k = 1 if at is None or step <= 0 else int((now - at) / step + 1e-9)
        return min(cap, inflight + k)

    def _keep_stuck(
        self,
        key: str,
        held: Dict[str, float],
        sel: Dict[str, float],
        freed: Dict[str, float],
        left: Dict[str, float],
        now: float,
    ) -> None:
        """`keep_on_gen`: a demoted chain whose pulls wait for room -- none in flight plan_due_s after it was taken
        -- is decided again (`_keep_take`): still younger than the host LRU's oldest end, or room freed, it waits;
        else what is left of it is dropped (no host end can give way to it: its rank would hold it for good). A
        chain left on its rank for younger ends is a candidate again plan_due_s after."""
        tail = None
        for rid in [
            x for x in sel if x in held and now - self._keep_at.get(x, now) >= self.plan_due_s
        ]:
            req = self.reqs.get(rid)
            if req is None or any(x.task is not None for x in self._gen_owned(req)):
                continue
            self._keep_at[rid] = now
            tail = self._host_tail() if tail is None else tail
            if not self._keep_take(key, rid, held, sel, freed, tail, now, again=True):
                self._count("keep_redropped_chains")
        for rid in [x for x, at in left.items() if now - at >= self.plan_due_s]:
            del left[rid]

    def _keep_room(self, rid: str) -> bool:
        """Some puller's host arena has free room (no eviction; a superseded end kept is free room, `_free_room`) for
        what is left of `rid`'s chain, whole."""
        need = self._chain_rest(rid) * self.fa_grains
        return any(
            a.owner is None and self._free_room(a) >= need
            for m in self._pullers()
            for a in self._arenas_of(m)
        )

    def _keep_take(
        self,
        key: str,
        rid: str,
        held: Dict[str, float],
        sel: Dict[str, float],
        freed: Dict[str, float],
        tail: Optional[float],
        now: float,
        again: bool = False,
    ) -> bool:
        """`keep_on_gen`: a chain the watermark took -- demoted (True: pulled, as pull_lazy does) if it is younger
        than the host LRU's oldest end (`tail`; None: no host end could give way) or a puller's host arena has free
        room for it, else dropped (False): its segments lost, its end void, its rank told to release them (cause
        lost; I68, I77) -- but the segments a live end younger than `tail` uses besides its own are queued for a pull,
        and with no tail those of one younger than the chain stay on the rank, the chain out of the candidates (I79:
        that end's next turn resumes them; `_keep_forced`). A chain dropped whole leaves `held` and `sel` for
        `freed` (counted until a report shows its pages). A demote whose pulls have waited plan_due_s for room, none
        in flight, is decided again (`_keep_stuck`)."""
        order = self._chain_order(rid, held)
        demote = "I68" not in self.ablate and (
            tail is not None and order > tail or self._keep_room(rid)
        )
        if (
            self.record_events
        ):  # (with the free grains of the pullers' host arenas it decided on, for the tests)
            free = {
                str(a.key): self._free_room(a)
                for m in self._pullers()
                for a in self._arenas_of(m)
                if a.owner is None
            }
            self._event(
                "keep_take",
                gen=key,
                rid=rid,
                demote=demote,
                order=order,
                tail=tail,
                free=free,
                need=self._chain_rest(rid) * self.fa_grains,
                again=again,
            )
        if demote:
            self._keep_at.setdefault(rid, now)
            self._count("keep_waiting_chains" if again else "keep_demoted_chains")
            return True
        req = self.reqs[rid]
        own = req.unit.uid if req.unit is not None else None
        kept = stay = 0
        for x in sorted(self._gen_owned(req), key=lambda y: y.start):
            if (
                x.task is not None or x.move_by is not None
            ):  # a pull or a next turn's move takes it: left to them
                kept += 1
                self._count("keep_busy_segments")
                continue
            if "I79" not in self.ablate and self._keep_young(
                x, own, order if tail is None else tail
            ):
                if (
                    tail is None
                ):  # a younger end uses it, the host takes nothing: it stays on the rank
                    stay += 1
                    self._count("keep_left_segments")
                    continue
                kept += 1  # a younger end uses it: pulled, not dropped
                self._count("keep_kept_segments")
                if self._pullable(x) and self._pull_only(x):
                    self._queue_for(key, x).append(x)
                continue
            self._count("keep_dropped_blocks", x.n)
            if (
                "I77" in self.ablate
            ):  # its rank told to release it, the segment left standing (its end too)
                self._release(x, 0, False, "lost")
                continue
            self._lose(x, "keep_drop")
        self._count("keep_dropped_chains")
        if kept:
            self._keep_at[rid] = now  # (what it kept for younger ends: decided again if it waits)
        elif stay:
            sel.pop(
                rid, None
            )  # (its own parts gone, the rest is younger ends': the next candidate is taken)
            self._keep_left.setdefault(key, {})[rid] = now
            self._event("keep_left", gen=key, rid=rid, segments=stay)
        else:
            held.pop(rid, None)
            sel.pop(rid, None)
            freed.setdefault(rid, now)
        return False

    def keep_kept_pages(self, key: str, r: Optional[dict] = None) -> int:
        """`keep_max_share`: the FA pages gen rank `key` ("instance/rank") keeps, from its last room: its
        held_finished_pages -- every page its held finished requests still hold, a bridge copy of a gen move on it
        included until its release row -- in FA pages (fa_page_bytes each); 0 before its first room."""
        r = self._room.get(key) if r is None else r
        return int(r["held_finished_pages"]) if r is not None else 0

    def _keep_bridges_first(self, key: str, r: dict, pages: float) -> float:
        """Bridge copies on rank `key` go before any chain (`_release_bridges(key, pages) -> pages
        released`, where this directory has one): up to `pages` FA pages released now; returns those still on their
        way -- released since the rank's last report, or within lazy_release_s before it -- to count as free."""
        got = self._bridge_freed.get(key)
        if got is not None and r["at"] >= got[1] + self.lazy_release_s:
            del self._bridge_freed[
                key
            ]  # (its report came after the rank released them: in its free pages)
            got = None
        pending = float(got[0]) if got is not None else 0.0
        release = getattr(self, "_release_bridges", None)
        if release is not None and pages > pending:
            n = int(release(key, int(math.ceil(pages - pending))) or 0)
            if n > 0:
                self._count("keep_bridge_first_pages", n)
                pending += n
                self._bridge_freed[key] = [pending, self.clock()]
        return pending

    def _keep_over(self, key: str, r: dict) -> float:
        """`keep_max_share`: the FA pages rank `key` keeps past keep_max_share of its pool (<= 0: under it, or no
        cap)."""
        if self.keep_max_share <= 0 or r["total_pages"] <= 0:
            return 0.0
        return self.keep_kept_pages(key, r) - self.keep_max_share * r["total_pages"]

    def _keep_aged(
        self,
        key: str,
        held: Dict[str, float],
        sel: Dict[str, float],
        freed: Dict[str, float],
        now: float,
    ) -> None:
        """`keep_max_age_s`: rank `key`'s chains kept that long since their decodes ended (and not taken yet) are
        taken now, oldest first, as the watermark takes one: demoted -- their pulls queued -- or dropped
        (`_keep_take`'s age rule); counted keep_age_chains."""
        q = self._keep_age_q.get(key)
        tail, left = None, self._keep_left.get(key, {})
        while q and now - q[0][0] >= self.keep_max_age_s:
            at, rid = heapq.heappop(q)
            if held.get(rid) != at or rid in sel or rid in left:
                continue  # (gone, re-held, or taken already)
            tail = self._host_tail() if tail is None else tail
            sel[rid] = now
            self._count("keep_age_chains")
            self._event("keep_age", gen=key, rid=rid, age_s=round(now - at, 3))
            if self._keep_take(key, rid, held, sel, freed, tail, now):
                pq = self._pull_queue.setdefault(key, deque())
                for x in sorted(self._gen_owned(self.reqs[rid]), key=lambda y: y.start):
                    if self._pullable(x) and self._pull_only(x):
                        pq.append(x)

    def _keep_timed_out(self, t: _Task) -> None:
        """`keep_timeout_drop`: pull `t` of a chain keep selected timed out -- keep_timeout_drop_n in a row (no pull
        of it landed between) drop the chain: out of the keep set, its segments with nothing in flight lost now (its
        rank told to release them), those still in flight lost when their pulls end other than by landing
        (`_requeue`). Counted keep_drop_after_timeouts (chains) and _bytes (the bytes lost so)."""
        gen = next((o.gen for o, _ in t.parts if o.gen is not None), None)
        key = f"{gen[0]}/{gen[1]}" if gen is not None else None
        rid = t.rid
        if key is None or rid not in self._lazy_sel.get(key, {}) or rid in self._keep_timeout_dead:
            return
        n = self._keep_timeouts[rid] = self._keep_timeouts.get(rid, 0) + 1
        if n < self.keep_timeout_drop_n:
            return
        req = self.reqs.get(rid)
        segs = self._gen_owned(req) if req is not None else []
        self._count("keep_drop_after_timeouts")
        self._event(
            "keep_timeout_drop", gen=key, rid=rid, timeouts=n, blocks=sum(x.n for x in segs)
        )
        self._keep_timeouts.pop(rid, None)
        self._keep_timeout_dead.add(rid)
        for x in segs:
            if x.task is None and x.move_by is None:
                self._count("keep_drop_after_timeouts_bytes", x.n * self.fa_page_bytes)
                self._lose(x, "keep_timeouts")
        if not self._lazy_holds(rid):
            held = self._lazy_held.get(key, {})
            held.pop(rid, None)
            self._lazy_sel.get(key, {}).pop(rid, None)
            self._keep_at.pop(rid, None)
            self._flow_end.get(key, set()).discard(rid)
            self._keep_timeout_dead.discard(rid)
            self._lazy_freed.setdefault(key, {}).setdefault(rid, self.clock())

    def _keep_pad(self, key: str, now: float) -> None:
        """`keep_pad_release`: rank `key`'s room says the attention-DP pad dummy does not fit (pad_short) -- its
        oldest kept chain by the pool's LRU with nothing in flight (no pull task, no move) is dropped whole now, its
        segments lost, its rank told to release them; none while a chain that left the rank is not in a report yet
        (its pages are on their way). With every kept chain's pulls in flight it can only wait (keep_pad_none): in
        one run the directory starved those pulls' landed / sig frames (TRTLLM_KV_POOL_DIR_PRIORITY=1), so this is
        fully effective only with the directory priority that never starves result frames."""
        self._count("keep_pad_reports")
        held = self._lazy_held.get(key, {})
        freed = self._lazy_freed.setdefault(key, {})
        if freed:
            self._count("keep_pad_waits")
            return
        r = self._room[key]
        if self._keep_bridges_first(key, r, max(1, r["need_pages"] - r["free_pages"])) > 0:
            self._count("keep_pad_bridged")  # (bridge copies first: their pages are on their way)
            return
        for rid in sorted(held, key=lambda x: (self._chain_order(x, held), x)):
            req = self.reqs.get(rid)
            segs = self._gen_owned(req) if req is not None else []
            if not segs or any(x.task is not None or x.move_by is not None for x in segs):
                continue
            self._event("keep_pad", gen=key, rid=rid, blocks=sum(x.n for x in segs))
            self._count("keep_pad_drops")
            for x in list(segs):
                self._count("keep_pad_drop_blocks", x.n)
                self._lose(x, "keep_pad")
            if not self._lazy_holds(rid):
                held.pop(rid, None)
                self._lazy_sel.get(key, {}).pop(rid, None)
                self._keep_left.get(key, {}).pop(rid, None)
                self._keep_at.pop(rid, None)
                self._flow_end.get(key, set()).discard(rid)
                freed.setdefault(rid, now)
            return
        self._count("keep_pad_none")

    def _keep_young(self, x: _Seg, own: Optional[int], than: float) -> bool:
        """A live end other than `own` uses `x` and is younger than `than` (its place in the pool's one LRU)."""
        return any(
            u is not None and u.live and self._order(u) > than
            for u in (self.units.get(uid) for uid in x.units if uid != own)
        )

    def _keep_forced(
        self,
        key: str,
        held: Dict[str, float],
        sel: Dict[str, float],
        freed: Dict[str, float],
        left: Dict[str, float],
        now: float,
    ) -> None:
        """`keep_on_gen`: every candidate tried and the rank's admission still short of pages -- the oldest chain
        left on it for younger ends is dropped whole now, those ends' segments too (keep_sibling_forced_drop)."""
        rid = min(left, key=lambda x: (self._chain_order(x, held), x))
        del left[rid]
        req = self.reqs.get(rid)
        if req is None:
            return
        segs = [x for x in self._gen_owned(req) if x.task is None and x.move_by is None]
        self._event("keep_forced", gen=key, rid=rid, blocks=sum(x.n for x in segs))
        self._count("keep_sibling_forced_drop")
        for x in segs:
            self._count("keep_sibling_forced_drop_blocks", x.n)
            self._lose(x, "keep_forced")
        if not self._lazy_holds(rid):
            held.pop(rid, None)
            sel.pop(rid, None)
            freed.setdefault(rid, now)

    def _chain_order(self, rid: str, held: Dict[str, float]) -> float:
        """A held chain's place in the pool's one LRU (`keep_on_gen`): its end's (`_order`), else -- its end went --
        when its decode ended."""
        req = self.reqs.get(rid)
        u = req.unit if req is not None else None
        return self._order(u) if u is not None and u.live else held[rid]

    def keep_mark(self, rid: str) -> Optional[str]:
        """`keep_on_gen`: a held chain's mark -- held (reclaimable, demotable: its rank keeps it, readable there),
        demoting (selected: its pulls on their way) --, or None (not held on a rank)."""
        for key, held in self._lazy_held.items():
            if rid in held:
                return "demoting" if rid in self._lazy_sel.get(key, {}) else "held"
        return None

    def _host_tail(self) -> Optional[float]:
        """The host LRU's oldest end's place (`_order`) among the host arenas a pull may land in (the pullers'; no
        device arena) -- the next one an eviction there would take --, or None (no end there can give way). A tick
        finds it once, at its first use, for every rank it checks (`_tail_memo`; what that tick's own drops change
        is the next tick's): in one run the ticks were 98 % `_lazy_check`, each rank with a room finding it again --
        171,138 scans, 2.77 M heap pops in 486 ticks, 32 a tick. Counted host_tail_scans."""
        if self._tail_memo is not None:
            return self._tail_memo[0]
        tops = [
            u
            for u in (
                self._heap_top(a, superseded=False)
                for m in self._pullers()
                for a in self._arenas_of(m)
                if a.owner is None
            )
            if u is not None
        ]  # (a superseded end kept: room, not the LRU's tail)
        tail = min((u.order for u in tops), default=None)
        self._count("host_tail_scans")
        if self._in_tick:
            self._tail_memo = (tail,)
        return tail

    def keep_stats(self) -> dict:
        """`keep_on_gen`'s part of the stats line: the held chains marked held / demoting, how many held ones are older
        than the host LRU's oldest end now (what the age rule would drop), the oldest held chain's place and the
        host's, as ages in s."""
        now = self.clock()
        tail = self._host_tail()
        marks = {"held": 0, "demoting": 0}
        older, oldest = 0, None
        for key, held in self._lazy_held.items():
            for rid in held:
                mark = "demoting" if rid in self._lazy_sel.get(key, {}) else "held"
                marks[mark] += 1
                order = self._chain_order(rid, held)
                oldest = order if oldest is None else min(oldest, order)
                older += int(mark == "held" and tail is not None and order < tail)
        c = self.counts
        return {
            "on": self._keep_on(),
            **marks,
            "older_than_host_tail": older,
            "oldest_held_age_s": round(now - oldest, 3) if oldest is not None else None,
            "host_tail_age_s": round(now - tail, 3) if tail is not None else None,
            "low_water_share": self.keep_low_water_share,
            "early_band_share": self.keep_early_band_share,
            **{
                k: c.get(f"keep_{k}", 0)
                for k in (
                    "demoted_chains",
                    "dropped_chains",
                    "dropped_blocks",
                    "kept_segments",
                    "busy_segments",
                    "band_chains",
                    "low_chains",
                    "waiting_chains",
                    "redropped_chains",
                    "landed_kept_age",
                    "left_segments",
                    "sibling_forced_drop",
                    "sibling_forced_drop_blocks",
                    "episodes",
                    "episodes_hard_floor",
                    "pad_reports",
                    "pad_drops",
                    "pad_drop_blocks",
                    "pad_waits",
                    "pad_none",
                    "age_chains",
                    "cap_chains",
                    "pad_bridged",
                    "bridge_first_pages",
                )
            },
            **(
                {
                    "drop_after_timeouts": c.get("keep_drop_after_timeouts", 0),
                    "drop_after_timeouts_bytes": c.get("keep_drop_after_timeouts_bytes", 0),
                    "timeout_drop_n": self.keep_timeout_drop_n,
                }
                if self.keep_timeout_drop
                else {}
            ),
            "max_age_s": self.keep_max_age_s,
            "max_share": self.keep_max_share,
            **(
                {
                    "policy": "watermark",
                    "low": self.lazy_low,
                    "band": self.lazy_band,
                    "home_last_taker": bool(self.home_last_taker),
                }
                if self._wm_on()
                else {}
            ),
            "kept_pages": {k: self.keep_kept_pages(k) for k in sorted(self._room)},
            **(
                {"bridge_pages": {k: self.bridge_pages(k) for k in sorted(self._room)}}
                if hasattr(self, "bridge_pages")
                else {}
            ),
            **({"flow": self.keep_flow_stats()} if self.keep_flow else {}),
        }

    def _lazy_landed(self, rid: str, key: str, nbytes: int = 0) -> None:
        """A pull of `nbytes` of a chain held on rank `key` landed (keep_flow: the rank's measured egress): once
        nothing of it is held any more (its request may be done and gone already), its latency -- shortness began ->
        its last block landed -- is taken (not for a chain a paused keep pulled from its decode end)."""
        f = self._flow.get(key)
        if f is not None:
            f["out"] += nbytes
        if self._keep_timeouts:
            self._keep_timeouts.pop(rid, None)  # (keep_timeout_drop: a pull of it landed in time)
        if self._lazy_holds(rid):
            return
        if self._lazy_held.get(key, {}).pop(rid, None) is not None and self._gen_live(key):
            self._lazy_freed.setdefault(key, {}).setdefault(rid, self.clock())
        start = self._lazy_sel.get(key, {}).pop(rid, None)
        if rid in self._flow_end.get(key, ()):
            self._flow_end[key].discard(rid)
            self._count("keep_flow_landed_chains")
        elif start is not None:
            self._lazy_lat.append(self.clock() - start)
            self._count("lazy_chains_landed")

    def lazy_held_bytes(self) -> Dict[str, int]:
        """pull_lazy: per gen rank, the bytes of its held finished chains (the one copy, on that rank: unique)."""
        out = {}
        for key, held in sorted(self._lazy_held.items()):
            n = sum(
                x.n for rid in held if rid in self.reqs for x in self._gen_owned(self.reqs[rid])
            )
            if n:
                out[key] = n * self.fa_page_bytes
        return out

    def _lazy_sample(self) -> None:
        now = self.wall()
        if now - self._lazy_series_at >= self.lazy_series_s:
            self._lazy_series_at = now
            self._lazy_series.append((round(now, 1), sum(self.lazy_held_bytes().values())))

    def _room_flow(self, key: str) -> dict:
        """keep_flow: a rank's lazy_room fields -- its D and E (GiB/s), whether its keep is paused and its paused
        seconds in all; {} off."""
        f = self._flow.get(key) if self._keep_flow_on() else None
        if f is None:
            return {}
        return {
            "D_gibps": None if f["D"] is None else round(f["D"] / (1 << 30), 3),
            "E_gibps": round(f["E"] / (1 << 30), 3),
            "keep_paused": f["paused"],
            "keep_paused_s": round(self._paused_s(f, self.clock()), 3),
        }

    def lazy_stats(self) -> dict:
        """pull_lazy's part of the stats line: what is held (now, and over time), the ranks' held finished requests
        and each rank's last room (per group free / total / need / held_finished pages, its held requests, the
        report's age; keep_flow: its D, E and pause), the binding group of every chain selected, the pulls and their
        latency, the reads served from held chains."""
        lat = sorted(self._lazy_lat)
        c = self.counts
        now = self.clock()
        fields = ("free", "total", "need", "held_finished")
        room = {
            k: {
                "fa": {f: r[f"{f}_pages"] for f in fields},
                "win": {f: r[f"win_{f}_pages"] for f in fields},
                "held": r["held_finished"],
                "age_s": round(now - r["at"], 3),
                **self._room_flow(k),
            }
            for k, r in sorted(self._room.items())
        }
        return {
            "lazy_held_bytes": self.lazy_held_bytes(),
            "lazy_held_series": list(self._lazy_series),
            "held_finished": {k: r["held_finished"] for k, r in sorted(self._room.items())},
            "lazy_room": room,
            "lazy_pull_binding": {
                g: c.get(f"lazy_pull_binding_{g}", 0) for g in ("fa", "win", "both")
            },
            "lazy_pull_chains": c.get("lazy_pull_chains", 0),
            "lazy_pulls": c.get("lazy_pulls", 0),
            "lazy_pull_bytes": c.get("lazy_pull_bytes", 0),
            "lazy_short_episodes": c.get("lazy_short_episodes", 0),
            "lazy_pull_latency_s": {
                "p50": round(lat[len(lat) // 2], 3),
                "p99": round(lat[min(len(lat) - 1, len(lat) * 99 // 100)], 3),
                "n": len(lat),
            }
            if lat
            else None,
            "lazy_reads": {
                "blocks": c.get("lazy_read_blocks", 0),
                "bytes": c.get("lazy_read_bytes", 0),
            },
            **({"keep_on_gen": self.keep_stats()} if self._keep_on() else {}),
        }

    def _sig_timeouts(self, now: float) -> None:
        """Pull mode: a request's gen-held blocks whose writer sig has not come sig_wait_s after its decode ended are
        given up (pull_sig_timeout): no mover pulls what it cannot check, and the rank never writes (pull_lazy's held
        chains: `_lazy_check`)."""
        while self._sig_q and now - self._sig_q[0][0] > self.sig_wait_s:
            req = self.reqs.get(self._sig_q.popleft()[1])
            if req is None:
                continue
            for x in [y for y in self._gen_owned(req) if not y.full() and y.task is None]:
                self._count("pull_sig_timeout")
                self._count("pull_lost_sig_timeout_blocks", x.n)
                self._lose(x, "sig_timeout")

    def _requeue(self, s: _Seg) -> None:
        """A segment pulled again later -- once: its pulls failing `max_attempts` times (2: a retry), it is lost
        (pull_lost_after_retry; its next turn recomputes it), never written by its rank."""
        if (
            self._keep_timeout_dead and s.rid in self._keep_timeout_dead
        ):  # keep_timeout_drop: its chain was dropped
            self._count("keep_drop_after_timeouts_bytes", s.n * self.fa_page_bytes)
            self._lose(s, "keep_timeouts")
        elif s.attempt >= self.max_attempts:
            self._count("pull_lost_after_retry")
            self._count("pull_lost_after_retry_blocks", s.n)
            self._lose(s, "pull_failed")
        elif s.gencopy is not None and s.gen is not None and self._pull_wanted(s):
            self._queue_for("/".join(map(str, s.gencopy.gen)), s).append(s)

    def _readable_copy(self, s: _Seg) -> Optional[_GenCopy]:
        """The gen copy a reader reads `s` from: its owner's (GEN, live), else its move bridge -- the old rank's copy
        of a segment a load took along, while the new owner's is not readable (`_bridge`); None."""
        if s.owner == GEN and s.gencopy is not None and s.gencopy.live:
            return s.gencopy
        b = s.bridge
        return b if b is not None and b.live and s.owner in (GEN, CTX) else None

    def _gen_readable(self, s: _Seg) -> Optional[str]:
        """'ready': a gen rank holds `s` and its gen_end named the pages (its owner's, or its move bridge's), every
        block signed by its writer (a gen read is checked against those signatures before use); 'unsigned': the
        same, a signature not in yet; None."""
        if self._readable_copy(s) is None:
            return None
        if self._src_q and self._seg_quarantined(s):
            return None  # its rank's HBM was reported unreadable: not offered until it proves readable (I84)
        return "ready" if s.full() else "unsigned"

    def _hold(self, req: _Req) -> List[List[int]]:
        """What the generation rank must keep: its segments that did not land, and the pages of landed or given-up
        ones whose release waits for the gen_reads still reading them (I16)."""
        spans = [[s.start, s.n] for s in self._gen_owned(req)]
        spans += [
            [cp.first, len(cp.pages)] for cp in req.gencopies if cp.live and cp.bridge is not None
        ]  # bridges
        if "I16" not in self.ablate:
            spans += [
                [cp.first, len(cp.pages)]
                for cp in req.gencopies
                if not cp.live and (cp.readers or cp.pending)
            ]
        return sorted(spans)

    def _on_lost(self, msg: dict, payload: bytes) -> None:
        """A request given up by its sender. Sent as a request (with a seq), it is answered ok -- on every path, and
        only once the directory has given the request up (voided its units, tombstoned it; the moved scope: lost its
        moved segments) -- so the sender may hold the request's pages until then (the gen side's lost ack); sent as a
        message, it is not answered, as before."""
        self._lost(msg)
        if "seq" in msg:
            self._flush_notes()  # (its release notes -- `landed` rows the kill queued -- go before the answer)
        self._reply(msg, OK, rid=str(msg.get("rid")))

    def _lost(self, msg: dict) -> None:
        rid, peer = str(msg.get("rid")), msg.get("peer")
        if (
            msg.get("scope") == "moved"
        ):  # the request runs again: only the segments its `moved` made its own go
            req = self.reqs.get(rid)
            if req is not None and not req.handed and self.load_is_move:
                self._lose_moved(req, "restart")
            self._count("lost_moved_scope")
            return
        if msg.get("drained") and "I20" not in self.ablate:
            # nothing of the sender's writes for it runs any more: what it quarantined for the request's tasks that
            # timed out or failed before -- before the tombstone too -- is free (I20)
            held = [h for h in self.quarantine.get(peer, ()) if h.qrid == rid]
            if held:
                self._count("lost_unquarantined", len(held))
                self._unquarantine(peer, held)
        if self._tombstoned(rid):
            self._count("lost_after_tomb")
            return
        req = self.reqs.get(rid)
        if req is None:
            self._tombstone(rid, str(msg.get("why", "lost")))
            return
        self._kill(req, str(msg.get("why", "lost")), bool(msg.get("drained")), peer)

    # ---- time ----

    def tick(
        self, now: Optional[float] = None, at: Optional[Sequence[float]] = None
    ) -> List[Tuple[str, dict, bytes]]:
        """Timeouts: copies and checks that did not report, signatures that did not come, requests that never
        handed off, old tombstones and retired tasks; the instances' budgets (`tax_every_s`) and selective
        exclusivity's thresholds (`theta_every_s`). `at`: as handle's."""
        held = self._hold_clock(at)
        try:
            return self._tick(self.clock() if now is None else now)
        finally:
            if held:
                self._let_go_clock()

    def _tick(self, now: float) -> List[Tuple[str, dict, bytes]]:
        self._in_tick, self._tail_memo = True, None
        try:
            return self._tick_body(now)
        finally:
            self._in_tick, self._tail_memo = False, None

    def _tick_body(self, now: float) -> List[Tuple[str, dict, bytes]]:
        t0 = time.perf_counter()
        judge = (
            now if self._judge_at is None else min(now, float(self._judge_at))
        )  # (answers queued: not late yet)
        if judge < now:
            self._count("ticks_judged_back")
        for t in [t for t in self.tasks.values() if t.deadline <= judge]:
            if t.tid not in self.tasks:
                continue
            if t.state == "planned":
                if t.kind in ("win", "fa"):
                    req = self.reqs.get(t.rid)
                    if req is not None and not req.handed and "I52" not in self.ablate:
                        self._count("write_cap_timeouts")  # its writer said nothing for write_cap_s
                    if t.kind == "win":
                        self._count(f"failed_win_timeout_bind_{self._age_bucket(now - t.at)}")
                self._fail(t, "copy_timeout" if t.kind != "win" else "win_timeout", t.writer)
            elif t.state == "sigwait":
                self._refuse(t, "sig_timeout", give_up=True)
            elif t.state == "checking":
                self._fail(t, "check_timeout", t.checker)
            elif t.state == "pulling":  # no answer: as unsafe -- the pull may still write
                self._pull_done(t, {"pull": "unsafe"}, "timeout")
        stale = [r for r in self.reqs.values() if not r.handed and now - r.at > self.lookup_ttl_s]
        for r in stale:
            if "I52" in self.ablate:
                self._kill(
                    r, "expired", True, r.peer
                )  # (its grains free at once, whatever still writes them)
                continue
            if self._writing(r) and now - r.at <= self.write_cap_s:
                continue  # a long prefill: kept (its writes are due at its hand-off)
            if now - r.at > self.write_cap_s:
                self._count("expired_at_cap")
            self._kill(
                r, "expired", False, r.peer
            )  # its planned writes' grains quarantined to its writer
        while self._tomb_q and now - self._tomb_q[0][0] > self.tomb_ttl_s:
            _, rid = self._tomb_q.popleft()
            t = self.tombs.get(rid)
            if t is not None and now - t[0] > self.tomb_ttl_s:
                del self.tombs[rid]
        while self._retired_q and now - self._retired_q[0][0] > self.retired_ttl_s:
            self.retired.pop(self._retired_q.popleft()[1], None)
        while self._clean_q and now - self._clean_q[0][0] > self.retired_clean_s:
            t = self.retired.get(self._clean_q.popleft()[1])
            if t is None or "I1" in self.ablate:
                continue
            if all(h.state in (G_FREE, G_OWNED) for h in [h for _, h in t.parts] + t.dropped):
                del self.retired[
                    t.tid
                ]  # nothing of it is pending: a late report of it changes nothing
            else:
                self._clean_q.append((now, t.tid))  # (quarantined, or read: looked at again later)
        self._sig_timeouts(now)
        self._adapt(now)
        self._theta(now)
        if self._held and now - self._held_at >= self.hold_sample_s:
            self._held_at = now
            for key in self.gen_peers:
                held = self._held.get(key, 0) * self.fa_page_bytes
                self._held_series.setdefault(key, deque(maxlen=600)).append(held)
            self._held_total_series.append(self._held_total * self.fa_page_bytes)
        if self._kb_on():
            self._kb_tick(now)
        if self.gen_writeback == "pull_lazy":
            for key in list(self._room):
                self._lazy_check(key, now)
            self._lazy_sample()
        self._plan_pulls(now, tick=True)
        self._revoke_done()
        self._stats_step()
        if self.victims is not None:
            self.victims.tick(now)
        self._flush_notes()
        if self.debug:
            self.check_invariants()
        self._took("tick", time.perf_counter() - t0)
        out, self._out = self._out, []
        return out

    def peer_gone(
        self, peer: str, at: Optional[Sequence[float]] = None
    ) -> List[Tuple[str, dict, bytes]]:
        """A connection closed: its quarantined grains are free (nothing of it can still land); a rank's requests are
        lost; a mover's checks are planned again. `at`: as handle's."""
        held = self._hold_clock(at)
        try:
            return self._peer_gone(peer)
        finally:
            if held:
                self._let_go_clock()

    def digest(self) -> List[int]:
        """A few numbers of the tables that any different decision changes soon (the version counter, the task,
        segment and unit counts): the server records them with each tick, a replay compares (`replay`)."""
        return [self._v, len(self.tasks), len(self.segs), len(self.units)]

    def _peer_gone(self, peer: str) -> List[Tuple[str, dict, bytes]]:
        info = self.peers.pop(peer, None)
        self._unquarantine(peer)
        if info is not None:
            role = info["role"]
            if role == "mover" and self.movers.get(info["machine"]) == peer:
                del self.movers[info["machine"]]
                for t in [t for t in self.tasks.values() if t.kind == "pull" and t.writer == peer]:
                    self._pull_done(
                        t, {"pull": "failed"}, "mover_gone"
                    )  # its link is closed: nothing writes
                if (
                    self.gen_writeback in PULL_MODES and not self._pullers()
                ):  # the last one: nothing pulls now
                    for r in [r for r in self.reqs.values() if r.gen_pages is not None]:
                        self._lose_unpullable(r, "no_puller")
                for t in [t for t in self.tasks.values() if t.checker == peer]:
                    self._fail(t, "mover_gone", "")
                    self._unquarantine("")
            for g in [g for g in self.grants.values() if g.peer == peer]:
                if not g.loaded and g.egress:  # its reader is gone: nothing reads what it booked
                    self._refund(g)
                g.loaded = True
                for h in g.reads:
                    self._unread(h)
                g.reads = []
                gens, g.gen_reads = g.gen_reads, []
                for cp in gens:  # nothing of a closed connection reads any more
                    self._gen_unread(cp)
                if self.victims is not None:
                    self.victims.unread(g)
                g.dead = True
                self._unpin(g)
            for r in list(self.reqs.values()):
                if (role == "ctx" and r.peer == peer and not r.handed) or (
                    role == "gen" and r.gen_peer == peer
                ):
                    self._kill(r, "peer_gone", True, peer)
            if role == "gen":
                self.gen_peers = {k: v for k, v in self.gen_peers.items() if v != peer}
                self._gen_v += 1
                self._hold_check(
                    (info["instance"], info["rank"])
                )  # (its FA pool unknown now: the rate term)
                if info.get("gen_source"):
                    self._announce(
                        "gen_sources", {f"{info['instance']}/{info['rank']}": None}, "", ("mover",)
                    )
                self._forget_gen(info["instance"], info["rank"])
            for a in [a for a in self.arenas.values() if a.owner == peer]:
                self._drop_arena(a)
            if self.victims is not None:
                self.victims.peer_gone(peer)  # its lent pages are gone with it
        self._flush_notes()
        out, self._out = self._out, []
        return out

    #: The tables kept per generation rank, by "instance/rank" (`_forget_gen`, check_invariants) ...
    GEN_KEY_TABLES = (
        "_room",
        "_lazy_held",
        "_lazy_sel",
        "_lazy_short",
        "_lazy_freed",
        "_keep_band_at",
        "_keep_ep",
        "_keep_left",
        "_pull_queue",
        "_pull_urgent",
        "_pull_b",
    )
    #: ... and by (instance, rank).
    GEN_PAIR_TABLES = ("_held", "_held_series", "_rank_moved_at", "_kb")

    def _forget_gen(self, instance: str, rank: int) -> None:
        """A generation rank that left: every table kept by rank forgets it -- a sizing round (16 ranks of a
        75.1 GiB pool, gone once TRT-LLM sized the KV cache) kept its last room reports (75 GiB free, need 0) in
        lazy_room for the whole run -- and its held pages leave the total with it (the instance's own state, budget
        and schedule, stays: not kept by rank). A rank that is still there on another link is kept. Counted
        gen_forgotten."""
        key, skey = (str(instance), int(rank)), f"{instance}/{int(rank)}"
        if key in self.gen_peers:
            return
        for name in self.GEN_KEY_TABLES:
            getattr(self, name).pop(skey, None)
        for k in [
            k for k, (_, r, _) in self._bridges.items() if r == skey
        ]:  # its copies are gone with it
            since = self._bridges.pop(k)[0]
            self._bridge_s += max(0.0, self.clock() - since)
            seg = self.segs.get(k)
            if seg is not None and seg.bridge is not None:
                seg.bridge.live, seg.bridge.bridge, seg.bridge = False, None, None
            self._count("dup_move_bridge_released_lost")
        self.egress.forget(skey)
        b = self._kb.pop(key, None)
        if b is not None:  # keep_budget: its book goes; requests still on it are on none
            for r in self.reqs.values():
                if r.live_on == key:
                    r.live_on, r.live_pages = None, 0
        self._held_total -= self._held.pop(key, 0)
        self._over.discard(key)
        self._held_series.pop(key, None)
        self._rank_moved_at.pop(key, None)
        ranks = self._reports.get(key[0])
        if ranks is not None:
            ranks.pop(key[1], None)
            if not ranks:
                del self._reports[key[0]]
        self._count("gen_forgotten")

    def _gen_live(self, skey: str) -> bool:
        """Whether "instance/rank" is a generation rank connected now."""
        inst, _, rank = skey.rpartition("/")
        try:
            return (inst, int(rank)) in self.gen_peers
        except ValueError:
            return False

    def _drop_arena(self, a: GrainArena) -> None:
        """A device arena whose owner left: every object in it goes (its units are void), every write into it fails
        and its grains are free at once (that memory is gone: nothing can land in it), and it takes nothing new."""
        self._count("arena_gone")
        for t in [t for t in self.tasks.values() if t.arena is a]:
            self._fail(t, "arena_gone", "")
        self._unquarantine("")
        for x in [x for x in self.segs.values() if x.host is not None and x.host.arena is a]:
            if self.segs.get(x.key) is x:
                self._lose(x, "arena_gone")
        for u in [
            u for u in self.units.values() if u.win.host is not None and u.win.host.arena is a
        ]:
            self._void(u, "win_arena_gone")
        for q in self.reqs.values():
            if (
                q.win is not None
                and q.win.unit is None
                and q.win.host is not None
                and q.win.host.arena is a
            ):
                w, q.win = q.win, None
                self._drop_win(w)
        self.arenas.pop(a.key, None)
        self._heaps.pop(a.key, None)
        self._revoking.pop(a.key, None)
        self.exports.pop(a.arena_id, None)
        self._announce("exports", {a.arena_id: None})

    def _on_host_prefix(self, msg: dict, payload: bytes) -> None:
        """A context rank's question for its reuse-tree readout (increment 2, the ledger's owner split): per chain, who
        else holds each of its blocks now -- `owners`, run-length rows [count, kind, where] over the chain's blocks:
        host (rows the host owns, OWNED, in a host or device arena; where: its machine), gen (rows a generation rank
        owns, landing or held; where: "instance/rank"), victim (rows a victim lender holds in its lent pages; where:
        its machine), inflight (rows on their way to the host: a context rank's pages own them -- copy-mode writes,
        load-is-move -- or the host's grains still land; where: the owner) or none
        (no one else: not in the tables, or leaving) -- and `host`, the leading host-owned blocks (the first rows of
        kind host). With `windows` (per chain the point whose window the rank's tree holds; 0: none), `win`, who else
        holds that point's window: host (an end whose own rewind tail -- the rank's `tail` at most -- holds the point,
        its window owned), gen (a generation rank still decodes the request whose chain ends at the point: an upper
        bound, its window slides past within a window of decode), inflight (such an end's window still landing) or
        none. Read-only: no state, no age."""
        lengths, windows = msg.get("lengths"), msg.get("windows")
        bad_windows = windows is not None and (
            not isinstance(windows, list)
            or not isinstance(lengths, list)
            or len(windows) != len(lengths)
            or not all(
                isinstance(w, int) and isinstance(n, int) and 0 <= w <= n
                for w, n in zip(windows, lengths)
            )
        )
        if (
            not isinstance(lengths, list)
            or len(lengths) > HOST_PREFIX_CHAINS
            or not all(isinstance(n, int) and n >= 0 for n in lengths)
            or sum(lengths) * HB != len(payload)
            or sum(lengths) > HOST_PREFIX_BLOCKS
            or bad_windows
        ):
            self._count("host_prefix_refused")
            self._reply(
                msg,
                REFUSED,
                error=f"host_prefix: at most {HOST_PREFIX_CHAINS} chains of {HOST_PREFIX_BLOCKS} "
                "blocks together, lengths [blocks] summing to the payload's hashes, "
                "windows a point within each",
            )
            return
        tail = max(0, int(msg.get("tail", 0) or 0))
        decoding = (
            None  # the requests still decoding on a generation rank, by their chain's last block
        )
        if windows is not None and any(windows):
            decoding = {
                r.chain[(r.n - 1) * HB : r.n * HB]: r
                for r in self.reqs.values()
                if r.n and r.handed and r.gen is not None and not r.ended and not r.dead
            }
        host, owners, win, off = [], [], [], 0
        for i, n in enumerate(lengths):
            chain = payload[off : off + n * HB]
            off += n * HB
            walk = self._walk(
                chain, n
            )  # once a chain: its owner rows and its window's holder read it
            rows = self._owner_rows(chain, n, walk)
            owners.append(rows)
            host.append(rows[0][0] if rows and rows[0][1] == HOST else 0)
            if windows is not None:
                win.append(
                    self._window_holder(chain, int(windows[i]), tail, decoding, walk)
                    if windows[i]
                    else "none"
                )
        self._count("host_prefix_queries")
        self._count("host_prefix_chains", len(lengths))
        self._reply(
            msg, OK, host=host, owners=owners, **({"win": win} if windows is not None else {})
        )

    def _owner_rows(
        self, chain: bytes, n: int, walk: Optional[List[Tuple[_Seg, int]]] = None
    ) -> List[list]:
        """Run-length rows [count, kind, where] of who else holds each of the chain's n blocks: host_prefix's
        `owners`. `walk`: the chain's `_walk` to n, if made already."""
        rows: List[list] = []

        def add(count: int, kind: str, where: str = "") -> None:
            if count <= 0:
                return
            if rows and rows[-1][1] == kind and rows[-1][2] == where:
                rows[-1][0] += count
            else:
                rows.append([count, kind, where])

        b = 0
        for s, k in self._walk(chain, n) if walk is None else walk:
            if s.owner == HOST and s.state == OWNED and s.host is not None:
                add(k, HOST, s.host.machine)
            elif s.owner == GEN and s.state != LEAVING:
                gen = s.gencopy.gen if s.gencopy is not None else s.gen
                add(k, GEN, f"{gen[0]}/{gen[1]}" if gen else "")
            elif s.owner == VICTIM and s.state != LEAVING:
                add(k, VICTIM, self.victims.where(s.key) if self.victims is not None else "")
            elif s.owner == CTX and s.state != LEAVING:
                req = self.reqs.get(s.rid) if s.rid is not None else None
                add(k, "inflight", str(req.peer) if req is not None else "")
            elif s.owner == HOST and s.state == LANDING:
                add(k, "inflight", s.host.machine if s.host is not None else "")
            else:
                add(k, "none", "leaving")
            b += k
        if (
            n > b
        ):  # the tables stop holding the chain here: why its next block left them, if remembered
            gone = self._gone.get(chain[b * HB : (b + 1) * HB])
            add(n - b, "none", gone[0] if gone is not None else "unregistered")
        return rows

    def _window_holder(
        self,
        chain: bytes,
        point: int,
        tail: int,
        decoding: Optional[Dict[bytes, _Req]],
        full: Optional[List[Tuple[_Seg, int]]] = None,
    ) -> str:
        """Who else holds the window of a resume at `point` of the chain (host_prefix's `win`): host (an end at the
        point, or one whose own tail holds it, its window owned in a host arena), victim (that window in a victim
        lender's lent pages), gen (a request whose chain ends there still decodes on its generation rank:
        `decoding`, by chain end), inflight (such an end's window still landing), none. `full`: the chain's walk to
        a point at or past `point`, if made already (cut at `point`: the same as the walk to it)."""
        landing = lent = False
        walk = self._walk(chain, point) if full is None else self._walk_to(full, point)
        if (
            walk and walk[-1][0].start + walk[-1][1] == point
        ):  # the tables hold the chain up to the point
            s, k = walk[-1]
            exact = self.by_end.get(chain[(point - 1) * HB : point * HB]) if k == s.n else None
            ends = [exact] if exact is not None and exact.live and exact.end == point else []
            seg = self._seg_at(walk, point) if tail else None
            if seg is not None:
                ends.append(self._tail_end(seg, point, tail)[0])
            for u in ends:
                if u is None:
                    continue
                if u.win.state == OWNED and u.win.host is not None:
                    return HOST
                lent = lent or (
                    u.win.state == OWNED
                    and self.victims is not None
                    and self.victims.held(u.win.key) is not None
                )
                landing = landing or u.win.state == LANDING
        if lent:
            return VICTIM
        req = (decoding or {}).get(chain[(point - 1) * HB : point * HB])
        if req is not None and req.n == point and req.chain[: point * HB] == chain[: point * HB]:
            return GEN
        return "inflight" if landing else "none"

    def _on_arena_revoke(self, msg: dict, payload: bytes) -> None:
        """Device arenas: the owner of one gives it back (its clean shutdown, its own writes into it stopped):
        nothing new goes there; the writes into it go -- one whose copies ran (copied, waiting for its signatures)
        is given up, its grains free at once: nothing of it lands late and its writer will never drain it; one
        still copying fails, the owner's grains free at once, another writer's quarantined until its late copied;
        one whose read-back runs stays quarantined until the answer --; its rows go, their units void (a row a load
        still reads at its load_done). Once nothing references its grains its owner hears `revoked`
        (`_revoke_done`) and may unmap it. I37 ablated: `revoked` at once, the arena as it was."""
        peer, aid = msg.get("peer"), str(msg.get("arena_id", ""))
        a = next(
            (x for x in self.arenas.values() if x.arena_id == aid and x.owner is not None), None
        )
        if a is None or a.owner != peer:
            self._count("refused_revoke")
            self._reply(msg, REFUSED, error=f"{aid!r} is no device arena of {peer}")
            return
        self._reply(msg, OK, arena_id=aid)
        if "I37" in self.ablate:
            self._send(peer, {"op": "revoked", "arena_id": aid})
            return
        if a.key in self._revoking:
            return
        self._revoking[a.key] = peer
        self._count("arena_revokes")
        writes = [t for t in self.tasks.values() if t.arena is a]
        checked = {
            id(h)
            for t in writes
            if t.state == "checking"  # a read-back still runs on them
            for h in [h for _, h in t.parts] + t.dropped
        }
        for t in writes:
            if (
                self.tasks.get(t.tid) is t
            ):  # (not failed meanwhile with a unit another one's void took)
                if t.state in (
                    "copied",
                    "sigwait",
                ):  # copies ran, its writer says nothing more of it: given up and
                    self._refuse(
                        t, "arena_revoked", give_up=True
                    )  # free now (as sig_timeout), never quarantined
                else:
                    self._fail(t, "arena_revoked", t.writer)
        # its own writes stopped before it gave the arena back -- nothing lands in their grains any more; one whose
        # read-back still runs stays quarantined until the answer (stale_landed)
        self._unquarantine(
            peer,
            [h for h in self.quarantine.get(peer, []) if h.arena is a and id(h) not in checked],
        )
        for x in [x for x in self.segs.values() if x.host is not None and x.host.arena is a]:
            if self.segs.get(x.key) is x:
                self._lose(x, "arena_revoked")

    def _revoke_done(self) -> None:
        """Revoked device arenas nothing references any more -- no row, write, read or quarantine: their owners hear
        `revoked`, and they leave the tables (the exports' push names them gone)."""
        for key, owner in list(self._revoking.items()):
            a = self.arenas.get(key)
            if a is None:
                del self._revoking[key]
                continue
            if int(((a.state != 0) & (a.state != RESERVED)).sum()):
                continue
            del self._revoking[key]
            self.arenas.pop(key, None)
            self._heaps.pop(key, None)
            self.exports.pop(a.arena_id, None)
            self._count("arena_revoked")
            self._send(owner, {"op": "revoked", "arena_id": a.arena_id})
            self._announce("exports", {a.arena_id: None})

    # ---- reports ----

    def load_move_stats(self) -> dict:
        """Load-is-move (M4) on the stats line: segments and blocks whose host copy went once their context request's
        pages were the verified one copy, the host bytes that freed (now, the most at once), what was lost after (by
        cause: the request's `lost` reason, restart, unloaded at the hand-off) and handed to generation ranks."""
        c = self.counts
        lost = {
            k[len("load_move_lost_blocks_") :]: v
            for k, v in sorted(c.items())
            if k.startswith("load_move_lost_blocks_")
        }
        return {
            "load_move": {
                "extents": c.get("load_move_extents", 0),
                "blocks": c.get("load_move_blocks", 0),
                "bytes_now": self._move_bytes,
                "bytes_peak": self._move_peak,
                "lost_extents": c.get("load_move_lost_extents", 0),
                "lost_blocks": c.get("load_move_lost_blocks", 0),
                "lost_blocks_by_cause": lost,
                "handed_blocks": c.get("load_move_handed_blocks", 0),
                "kept_host": c.get("moved_kept_host", 0),
            }
        }

    def stats(self, full: bool = False) -> dict:
        """The stats line's dict, all at once (`_stats_gen`) -- a look: msg_us's interval numbers (n, s, max_iv) are
        the running interval's, not reset (only a stats line, `stats_line` or a sliced one, starts a new interval)."""
        return self._drain(self._stats_gen(full))

    def _stats_gen(self, full: bool = False, line: bool = False):
        """The stats line (every `stats_every_s`, and at the end), a generator that yields between its parts (an
        arena, a walk's slice of rows, a message type: `stats_sliced`), its dict the result. Besides the tables'
        sizes and the counters:
        - The full-table audit (orphan_bytes, unreachable_bytes, stranded_windows, stranded_fa_heads,
          stranded_sources): computed on
          every `stats_audit_every`-th line, with `full` (the last line) and on every line with `debug`; the lines
          between repeat its last values, audit_age_s old (0 on a line that computed them).
        - arenas {"<machine>/<numa>" or a device arena's id: {free, total, reserved (grains), fill (used share of what
          is not reserved), evict_p10_s / evict_p50_s (the ages of the last 4096 units evicted for room with grains
          there -- their window or own rows: the pool's one LRU keeps them close across arenas), evict_end_p10_s /
          evict_end_p50_s (the same by the client's clock: since the unit's last lookup, bind, load_done or decode
          end -- landings left out; e.g. a target of every arena's p10 >= 305 s), inflow_Bps (bytes
          allocated there per second since the last line: every object), inflow_bytes (since the start),
          largest_run (its longest free extent, grains)}}; arena_largest_run {p50, p10, min, arenas}: the host
          arenas' longest free extents (fragmentation: free grains no allocation of a page can use);
          pull_inflow_Bps {machine: pull bytes ordered into
          it per second since then}; machines {machine: {fill (its host arenas'), inflow_bytes, pull_bytes (pulls
          ordered into it), loopback_bytes (... from its own gen ranks: NIC loopback), loopback_share}} and
          pull_loopback_share (all machines: the share of pulled bytes whose destination is their source machine);
          counts pull_on_source / pull_off_source (pull tasks on their source rank's own machine, NIC loopback, or
          not), pull_source_fallback (chains no other machine could take), pull_source_waits; pull_queue_rank_moved
          (a queued segment a gen move or a load-is-move gave to another rank: moved to that rank's queue),
          pull_dup_landed / pull_dup_queued (and _blocks: a second queue entry of a segment that landed meanwhile,
          or whose pull from its other entry is in flight -- popped, never a second pull).
        - handoff_no_end {reason: [hand-offs, blocks]}: hand-offs that registered no new end, by why
          (`_no_end_reason`, and the early ones: after_tomb_<why>, unknown, unverified, refused), with total and
          repeat (a chain through an earlier such hand-off's end: a conversation that keeps missing the pool);
          move_used {kept_blocks (segments a move would have taken that the request's loads did not write: their
          host copy stays, I60), marks_released_blocks (... their mark and pin let go at the load_done, not at the
          hand-off), moved_without_used / handoff_moves_without_used / load_done_without_used (messages
          without `used`: their moves fell back to [from, hit) of the bind -- 0 in a gated run), handoff_without_local
          (hand-offs without `local`: their misses count what the context rank served from its own tree) and
          miss_local_excluded_blocks (blocks it did, never a miss)};
          ctx_write_room {voids (still-landing units a context rank's write gave up for room, I56), win_no_room,
          fa_no_room, fa_no_room_blocks}.
        - quarantined_now {grains, bytes, by_cause}: grains quarantined now (neither KV nor free), by why -- the
          failed task's <kind>_<why> (win_timeout, pre_copy_timeout, pull_check_timeout, ...), unplanned (I20),
          req_expired / req_gone _checking / _planned (its request ended with a write or check in flight),
          pull_unsafe; the counters quarantined_grains(_<why>) are since the start (most of it given back since).
        - The hold valve (pull mode, `hold_valve`): hold {"instance/rank": {held_bytes (ended decodes' pages the
          rank still owns, not landed), budget_bytes (min(hold_share x its FA pool, P x hold_s)), over, p50, p99
          (of held_bytes, sampled every hold_sample_s)}}; hold_total {held_bytes, budget_bytes, over, p50, p99} (all
          ranks together: a bind's trigger); sel_inclusive_share (chains inclusive -- predicted at their bind, or at
          their hand-off -- over those and the exclusive ones); pull_wait_s {p50, p99, n} (decode end to its chain's
          first pull); pull_resv_wait_s {p50, p99, max, n, waiting, oldest_s} (a chain no destination had room for,
          whole: from then to its first pull's placement, the last 4096 such chains; waiting now, and the longest of
          those); pull_old {"instance/rank": pull tasks in flight longer than pull_old_s}; counts
          sel_hold_predicted_chains (inclusive at the bind for the budget alone) and sel_hold_chains (at the
          hand-off), beside sel_release_chains (exclusive) and sel_inclusive_chains. P fixed (`pull_gibps_fixed`):
          precopy's budget_fixed true, counts budget_down_frozen / budget_up_frozen (what the tax loop would have
          done).
        - Gen moves (pull mode; pull_lazy keepers with load-is-move; `gen_move`): counts gen_move_bound_blocks (taken
          along by a bind), gen_moved_segments / gen_moved_blocks / gen_moved_bytes (the next turn's at its `moved`,
          gen_move_m4_blocks of them, or at its hand-off: never pulled from the old rank), gen_move_kept_blocks (left
          where they were, pulled from there), gen_move_left_blocks / _bytes (of the end a hand-off continued, still
          held on another rank: shared there, or not taken along); gen_move_release_s {p50, p99, n} (from the taking
          bind to the old rank's release note). load_host_blocks beside gen_read_blocks: the share of loads served
          from gen. prefix_rewrite_bytes: prefix blocks an exclusive hand-off took off the host (a host move): each
          is written to the host again when it lands.
        - stranded_sources: ends with one end below them that no live end continues -- no completion supersedes
          them (I51 keeps the completion race out); stranded_sources_by_reason {window_landing, branch_left,
          registered_below} (`stranded_by_reason`). With `evict_stranded` each is the LRU's at its own age, as a
          leaf: its window goes, its rows stay with the end below.
        - Early demotion (`early_demote`): early_demote {demoted (ends demoted once their successor was readable
          whole), restored (such a successor lost before it landed whole: the end it demoted is an end again),
          evicted (demoted ends the LRU took: evicted_demoted_pred), demoted_pred_units / demoted_pred_win_bytes /
          demoted_pred_row_bytes (now: the demoted ends, their windows, the rows only they hold -- the audit's)}.
        - msg_us {op: {p99 (of its last 4096), max (since the start)}}: the time in `handle` per message type, in
          `tick` ("tick") and, in the server, in making and writing the stats line ("stats": the line before this
          one's and earlier), in packing an output frame ("encode": one a message, a push to many links packed once)
          and in each write of a link's queued frames ("send"), us (the stall bounds: p99 <= 2 ms, max <= 50 ms); gc
          {count, total_ms, max_ms, by_generation}: the cyclic collector's pauses in this process (the server's
          gc_probe; zeros elsewhere);
          retired (the retired-task table: flat once clean tasks go after retired_clean_s) and gc_frozen
          (gc.get_freeze_count(): what the server froze out of the collector's passes -- a walk of them all: counted
          on the last line and with debug, repeated between), beside the table sizes.
        - What the pool holds twice (each a "duplicate": bytes held in two places at once, one of them the pool's):
          - dup_gen_inclusive_bytes / dup_gen_exclusive_bytes {gen rank}: host-owned blocks a decoding rank holds too
            (from its hand-off to its gen_end it holds its whole chain), of inclusive / exclusive chains;
            dup_gen_exclusive_by_reason {DUP_GEN_EXCLUSIVE_REASONS}: the exclusive ones' bytes by why -- landed after
            its hand-off (landed_during_decode), else why its bind kept them on the host (ancestor: only the continued
            end's predecessors use them too, the ancestor-only move rule's lever; shared; moving_other), else other
            (no continued end, or a reason that should not occur: private) -- summing to dup_gen_exclusive_bytes.
          - dup_gen_gen_bytes {gen rank}: blocks a decoding rank holds that another generation rank owns (its copy,
            not landed yet): two gen HBM copies of one block.
          - dup_gen_held_bytes {gen rank}: pool-owned blocks of chains whose decode ended and whose rank still holds
            them for the pool (pull, keep_on_gen) -- the dup_gen_* of a chain past its decode (event-maintained).
          - dup_old_end_win_bytes {bytes, ends}: windows on the host of ends a registered successor continues while it
            still lands -- each goes once its successor landed whole (I13); meanwhile the chain has two windows.
          - dup_ctx_inflight_bytes {context rank, total, by_reason}: host-owned blocks a request's binds served (and
            the window of the end it resumed) while it is not handed off yet -- its context rank's HBM holds them
            too; `total` counts a block two requests loaded once, `by_reason` splits it (KEEP_REASONS and `win`);
            with load-is-move, counts.bind_keep_<reason>_blocks: the host blocks binds read and did not move.
          - (a context rank's own line: tree_host_dup_bytes, its reuse tree's blocks the pool holds too, from
            `host_prefix`.)"""
        # The arenas as they are now: a sliced line yields between them, and arenas join and leave meanwhile (once:
        # a live dict iterator across the yield, "dictionary changed size during iteration" at a rank's pool
        # registration, the directory dead). free / total add what each arena's row reads: the line adds up.
        arenas = list(self.arenas.values())
        free = total = 0
        per_msg = {op: round(c[1] / c[0] * 1e6, 1) for op, c in self.cpu.items() if c[0]}
        ages = sorted(self._evict_ages)
        counts = self.counts
        now = self.clock()
        t0, inflow0, pull0 = self._inflow_at
        dt = max(now - t0, 1e-9)
        self._inflow_at = (now, dict(self._inflow), dict(self._pull_in))
        machines: Dict[str, Dict[str, float]] = {}
        runs: List[
            int
        ] = []  # each host arena's longest free extent (fragmentation: arena_largest_run)
        fill: Dict[
            str, Dict[str, int]
        ] = {}  # grains per arena -- "<machine>/<numa>", or "<machine>/gpu<d>" for a
        for a in arenas:  # device arena: the readout's minimum fill over arenas
            f = fill.setdefault(
                a.arena_id if a.owner is not None else f"{a.machine}/{a.numa}",
                {"free": 0, "total": 0, "reserved": 0, "inflow_Bps": 0, "inflow_bytes": 0},
            )
            a_free, a_total = a.free, a.total
            free, total = free + a_free, total + a_total
            f["free"] += a_free
            f["total"] += a_total
            f["reserved"] += int(np.count_nonzero(a.state == RESERVED))
            f["inflow_Bps"] += round((self._inflow.get(a.key, 0) - inflow0.get(a.key, 0)) / dt)
            f["inflow_bytes"] += self._inflow.get(a.key, 0)
            if (
                a.owner is None
            ):  # per machine (host arenas): fill, inflow, pulls and their loopback share
                mf = machines.setdefault(a.machine, {"free": 0, "usable": 0, "inflow_bytes": 0})
                mf["free"] += a.free
                mf["usable"] += a.total - int(np.count_nonzero(a.state == RESERVED))
                mf["inflow_bytes"] += self._inflow.get(a.key, 0)
            f["fill"] = round(1 - f["free"] / max(1, f["total"] - f["reserved"]), 4)
            evicted = sorted(self._evict_age_by.get(a.key) or ())
            f["evict_p10_s"] = round(evicted[len(evicted) // 10], 3) if evicted else None
            f["evict_p50_s"] = round(evicted[len(evicted) // 2], 3) if evicted else None
            ends = sorted(
                self._evict_end_by.get(a.key) or ()
            )  # (by the client's clock: since its last lookup, bind,
            f["evict_end_p10_s"] = (
                round(ends[len(ends) // 10], 3) if ends else None
            )  # load_done or decode end)
            f["evict_end_p50_s"] = round(ends[len(ends) // 2], 3) if ends else None
            # its longest free extent (grains): the highest non-empty bin's longest -- read only
            run = next((max(a._len[x] for x in b) for b in reversed(a._bins) if b), 0)
            f["largest_run"] = max(f.get("largest_run", 0), run)
            if a.owner is None:
                runs.append(run)
            yield
        pull_in = {m: round((n - pull0.get(m, 0)) / dt) for m, n in sorted(self._pull_in.items())}
        for m, mf in machines.items():
            pulled, loop = self._pull_in.get(m, 0), self._pull_loop.get(m, 0)
            mf.update(
                fill=round(1 - mf.pop("free") / max(1, mf.pop("usable")), 4),
                pull_bytes=pulled,
                loopback_bytes=loop,
                loopback_share=round(loop / pulled, 4) if pulled else None,
            )
        pulled = sum(self._pull_in.values())
        walks = None if (full or self.debug or self.stats_slice_ms <= 0) else self._sliced
        if (
            walks is None
        ):  # (all at once: no pass is whole yet, or the last line, debug, or slicing off)
            walks = {
                "unique_bytes": (yield from self._unique_walk()),
                "dup_gen": (yield from self._dup_gen_walk()),
                "dup_gen_gen": (yield from self._dup_gen_gen_walk()),
                "dup_ctx": (yield from self._dup_ctx_walk()),
                "oldest": (yield from self._oldest_walk()),
                "t0": now,
                "t1": now,
            }
        dup = walks["dup_gen"]
        every = int(self.stats_audit_every)
        if (
            full
            or self.debug
            or (every > 0 and (self._stats_n % every == 0 or self._audit[0] is None))
        ):
            self._audit = (
                now,
                {
                    "orphan_bytes": self.orphan_bytes(),
                    **self.reachability(),
                    "stranded_sources": self.stranded_sources(),
                    "stranded_sources_by_reason": self.stranded_by_reason(),
                    **self.demoted_stats(),
                },
            )
        self._stats_n += 1
        audit = (
            dict(self._audit[1], audit_age_s=round(now - self._audit[0], 3))
            if self._audit[0] is not None
            else {}
        )
        yield
        old_win = yield from self._dup_old_end_win_walk()
        yield
        hold = self.hold_stats()
        yield
        msg_us = yield from self._msg_stats_walk(line)
        yield
        return {
            "t": round(time.time(), 3),
            "segments": len(self.segs),
            "units": len(self.units),
            "requests": len(self.reqs),
            "grants": len(self.grants),
            "tasks": len(self.tasks),
            "tombstones": len(self.tombs),
            "landing_bytes": self._landing_grains * GRAIN_BYTES,
            "retired": len(self.retired),
            "gc_frozen": self._frozen_count(full),
            "quarantined": sum(len(v) for v in self.quarantine.values()),
            "grains_free": free,
            "quarantined_now": self._quarantined_now(),
            "grains_total": total,
            "host_used": round(1 - free / total, 4) if total else 0.0,
            "arenas": fill,
            "arena_largest_run": self._run_summary(runs),
            "unique_bytes": walks["unique_bytes"],
            "walks_age_s": round(now - walks["t0"], 3),
            "dup_gen_inclusive_bytes": dup["inclusive"],
            "dup_gen_exclusive_bytes": dup["exclusive"],
            "dup_gen_exclusive_by_reason": dup["exclusive_by_reason"],
            "dup_gen_gen_bytes": walks["dup_gen_gen"],
            "dup_gen_held_bytes": self.dup_gen_held_bytes(),
            "dup_old_end_win_bytes": old_win,
            "dup_ctx_inflight_bytes": walks["dup_ctx"],
            "pull_inflow_Bps": pull_in,
            "machines": dict(sorted(machines.items())),
            "pull_loopback_share": round(sum(self._pull_loop.values()) / pulled, 4)
            if pulled
            else None,
            **hold,
            **audit,
            "early_demote": {
                "demoted": counts.get("early_demoted", 0),
                "restored": counts.get("early_restored", 0),
                "evicted": counts.get("evicted_demoted_pred", 0),
            },
            **(
                {
                    "early_supersede": {
                        "mode": "handoff" if self.early_supersede == "handoff" else "readable",
                        "superseded": counts.get("superseded_early", 0),
                        "lost": counts.get("superseded_early_lost", 0),
                        "lost_blocks": counts.get("superseded_early_lost_blocks", 0),
                        "fork": counts.get("superseded_early_fork", 0),
                        "fork_blocks": counts.get("superseded_early_fork_blocks", 0),
                    }
                }
                if self.early_supersede
                else {}
            ),
            "miss_blocks": dict(
                {r: counts.get(f"miss_{r}", 0) for r in MISS_REASONS},
                other_unsigned=counts.get("miss_other_unsigned", 0),
            ),
            "lost_resume_points": counts.get("lost_resume_points", 0),
            "handoff_unsigned_prefix": {
                "requests": counts.get("handoff_unsigned_prefix", 0),
                "blocks": counts.get("handoff_unsigned_prefix_blocks", 0),
            },
            "handoff_no_end": {k: list(v) for k, v in sorted(self._no_end_by.items())},
            "move_used": {
                "kept_blocks": counts.get("move_unloaded_kept_blocks", 0),
                "marks_released_blocks": counts.get("move_marks_released_blocks", 0),
                "moved_without_used": counts.get("moved_without_used", 0),
                "handoff_moves_without_used": counts.get("handoff_moves_without_used", 0),
                "load_done_without_used": counts.get("load_done_without_used", 0),
                "handoff_without_local": counts.get("handoff_without_local", 0),
                "miss_local_excluded_blocks": counts.get("miss_local_excluded_blocks", 0),
            },
            "ctx_write_room": {
                "voids": counts.get("ctx_write_room_voids", 0),
                "win_no_room": counts.get("win_no_room", 0),
                "fa_no_room": counts.get("fa_no_room", 0),
                "fa_no_room_blocks": counts.get("fa_no_room_blocks", 0),
            },
            "handoff_refused": counts.get("handoff_refused", 0),
            "bind_wait_by": {
                k[len("bind_wait_") :]: v
                for k, v in sorted(counts.items())
                if k.startswith("bind_wait_") and k != "bind_wait_s"
            },
            "demotion": {
                "evicted_demoted": counts.get("evicted_demoted", 0),
                "demoted_reused": counts.get("demoted_reused", 0),
                "small_tokens": self.demote_small_tokens if self.tokens_per_block else 0,
                "small_s": self.demote_small_s,
            },
            "evict_age_s": {
                "p50": round(ages[len(ages) // 2], 3),
                "p10": round(ages[len(ages) // 10], 3),
            }
            if ages
            else None,
            "evicted_young": counts.get("evicted_young", 0),
            "evicted_young_hist_s": self._young_hist(ages),
            "evict_age_hist_s": self.evict_age_hist(),
            "read_bps": self.read_rates(),
            "sel": {k[4:]: v for k, v in sorted(counts.items()) if k.startswith("sel_")},
            "gen_egress": self.egress.stats(),
            "domains": dict(sorted(self.domains.items())),
            "pull_near": {
                t: counts.get(f"pull_near_{t}", 0) for t in ("own", "domain", "elsewhere")
            }
            if self.pull_near
            else None,
            "pull_landed_by": {
                m: {"tasks": n, "bytes": b} for m, (n, b) in sorted(self._pull_landed_by.items())
            },
            **self._pull_iv_stats(line),
            "pull_bad": {
                "by_cause": {
                    k[len("pull_bad_") :]: v
                    for k, v in sorted(counts.items())
                    if k.startswith("pull_bad_")
                },
                "recent": list(self._pull_bad),
            },
            "pull_reserved_pages": sum(h.pages for h in self._resv.values()),
            **(self.lazy_stats() if self.gen_writeback == "pull_lazy" else {}),
            **(
                {"sources": self.source_stats()}
                if self._src_q or self.counts.get("source_unreadable_reports")
                else {}
            ),
            **(self.load_move_stats() if self.load_is_move else {}),
            **({"superseded": self.superseded_stats()} if self.keep_superseded else {}),
            **({"victims": self.victims.stats()} if self.victims is not None else {}),
            "version": self._v,
            "precopy": self.precopy_stats(walks["oldest"]),
            "us_per_msg": per_msg,
            "cpu_s": round(
                sum(c[1] for c in self.cpu.values()), 3
            ),  # (handle, tick, stats lines, encode, send)
            "cpu_ms_per_handoff": round(
                sum(c[1] for c in self.cpu.values()) * 1e3 / max(1, counts.get("in_handoff", 0)), 3
            ),
            "record": self.recorder.stats() if self.recorder is not None else None,
            "dup_move_bridge": self.bridge_stats(),
            "msg_us": msg_us,
            "queue_us": self.queue_stats(line),
            "gc": dict(
                GC_PAUSES,
                total_ms=round(GC_PAUSES["total_ms"], 1),
                max_ms=round(GC_PAUSES["max_ms"], 3),
            ),
            "counts": dict(sorted(counts.items())),
        }

    def superseded_stats(self) -> dict:
        """keep_superseded on the stats line: the superseded ends kept now and their grains (room nothing else needs),
        and since the start -- kept, resumed from (hits), forked (an end again), restored (the end that superseded it
        was lost), evicted (and their grains); first-prompt ends kept as LRU ends instead (anchor_kept) and resumed
        from since (anchor_kept_hits). anchor_hits, every mode: in the counts."""
        c = self.counts
        return {
            "now": len(self._sup_of),
            "grains_now": sum(self._sup_room.values()),
            **{
                k: c.get(f"superseded_{k}", 0)
                for k in ("kept", "hits", "forked", "restored", "evicted", "evicted_grains")
            },
            "anchor_kept": c.get("anchor_kept", 0),
            "anchor_kept_hits": c.get("anchor_kept_hits", 0),
        }

    def msg_stats(self) -> Dict[str, Dict[str, float]]:
        """Per message type (and "tick"), the time in `handle` (`tick`), us: p99 of its last 4096 and the most since
        the start (the stall bounds: p99 <= 2 ms, max <= 50 ms)."""
        return self._drain(self._msg_stats_walk())

    def _msg_stats_walk(self, line: bool = False):
        """msg_us: per type p99 (last 4096) and max (since the start), us; and the interval's n, s (seconds, not
        rounded: the lines' sum is the process's total, `cpu`) and max_iv (us). `line`: a stats line -- the interval
        is taken whole at once and a new one starts (a type with nothing in an interval: n 0, s 0.0, max_iv 0.0)."""
        iv = self._iv
        if line:
            self._iv = {}
        out = {}
        for op, (v, most) in sorted(self._lat.items()):
            k = len(v) - int(
                0.99 * (len(v) - 1)
            )  # (the p99 is the k-th largest: no sort of all 4096)
            n, sec, top = iv.get(op) or (0, 0.0, 0.0)
            out[op] = {
                "p99": round(heapq.nlargest(k, v)[-1] * 1e6, 1) if v else None,
                "max": round(most * 1e6, 1),
                "max_iv": round(top * 1e6, 1),
                "n": n,
                "s": sec,
            }
            yield
        return out

    @staticmethod
    def _run_summary(runs: List[int]) -> Optional[Dict[str, int]]:
        """arena_largest_run: over the host arenas, their longest free extents (grains) -- p50, p10, min, and how
        many arenas (the fragmentation gate's readout, beside grains_free; None without a host arena)."""
        if not runs:
            return None
        v = sorted(runs)
        return {"p50": v[len(v) // 2], "p10": v[len(v) // 10], "min": v[0], "arenas": len(v)}

    def evict_age_hist(self) -> Dict[str, int]:
        """Every LRU eviction since the start by its age (s since the unit's last real use): 0-30, 30-120, 120-240,
        240-300, 300-600, 600+ (EVICT_AGE_EDGES; a readout only, nothing decides on it)."""
        lo, out = 0.0, {}
        for hi, n in zip(EVICT_AGE_EDGES + (None,), self._evict_hist):
            out[f"{lo:g}-{hi:g}" if hi is not None else f"{lo:g}+"] = n
            lo = hi
        return out

    def _young_hist(self, ages: List[float]) -> Dict[str, int]:
        """Evictions (of the last 4096) younger than `min_age_s`, by age: [0, 1), [1, 5), [5, 30) s (and the rest
        up to min_age_s)."""
        edges = [e for e in (1.0, 5.0, 30.0) if e < self.min_age_s] + [self.min_age_s]
        out, lo = {}, 0.0
        for hi in edges:
            out[f"{lo:g}-{hi:g}"] = sum(1 for a in ages if lo <= a < hi)
            lo = hi
        return out

    def _frozen_count(self, full: bool) -> Optional[int]:
        """gc.get_freeze_count() -- a walk of every frozen object (51 ms of a 61 ms stats line at a synthetic
        shape on x86; on Grace a line took 27.5 ms on average, 99 ms p99) -- on the last line and with debug
        only; the lines between repeat the last count (None before one)."""
        if full or self.debug:
            self._frozen = gc.get_freeze_count()
        return self._frozen

    def stats_line(self, full: bool = False) -> Optional[str]:
        """A stats line: its interval numbers (msg_us n / s / max_iv) end here, the next interval starts. None if
        making it raised (`_stats_failed`: said, counted; the directory serves on)."""
        try:
            st = self._drain(self._stats_gen(full, line=True))
            return "[kv-pool directory] " + json.dumps(st, separators=(",", ":"), default=str)
        except Exception:  # noqa: BLE001 - measurement never takes the directory down
            self._stats_failed("a stats line")
            return None

    def _stats_failed(self, what: str) -> None:
        """A stats line that raised (a sliced line's live dict iterator across a yield once took the directory
        down): its traceback said, counted (counts.stats_errors, on the next line), the line dropped -- the next one
        starts anew (the dropped line's interval numbers, msg_us n / s / max_iv, go with it) -- and the directory
        serves on."""
        self._line = None
        self._count("stats_errors")
        self.say(
            f"[kv-pool directory] ERROR: {what} raised (stats_errors {self.counts.get('stats_errors')}); the line "
            f"dropped, the next starts anew, serving on:\n{traceback.format_exc().rstrip()}"
        )

    def stats_begin(self) -> bool:
        """stats_sliced: a stats line starts -- the server's, every stats_every_s; its parts come with `stats_step`
        (the arenas, the walks' slices, the message types, then its JSON a top-level key at a time). False: one is
        still on its way (counted, stats_line_overlap)."""
        if self._line is not None:
            self._count("stats_line_overlap")
            return False
        self._line, self._line_t0 = self._line_gen(), self.clock()
        return True

    def stats_step(
        self, budget_s: float, ready: Optional[Callable[[], bool]] = None
    ) -> Optional[str]:
        """The line's parts for at most `budget_s` (one at least; no next one whose time, as long as the longest so
        far, would cross it), fewer when `ready()` says an input waits: the line once whole, else None."""
        if self._line is None:
            return None
        t = time.perf_counter()
        deadline, part = t + budget_s, 0.0
        try:
            while True:
                next(self._line)
                now = time.perf_counter()
                part, t = max(part, now - t), now
                if now + part > deadline or (ready is not None and ready()):
                    return None
        except StopIteration as done:
            self._line = None
            return done.value
        except Exception:  # noqa: BLE001 - measurement never takes the directory down
            self._stats_failed("a stats line in parts")
            return None

    def _line_gen(self):
        st = yield from self._stats_gen(False, line=True)
        st["stats_age_s"] = round(self.clock() - self._line_t0, 3)  # (its parts' time on the way)
        parts = []
        for k, v in list(st.items()):  # (json.dumps of the whole dict, a top-level key at a time)
            parts.append(json.dumps(k) + ":" + json.dumps(v, separators=(",", ":"), default=str))
            yield
        return "[kv-pool directory] {" + ",".join(parts) + "}"

    def check_invariants(self) -> None:
        """Debug mode: the tables agree with each other (structure only; policies are what the tests check)."""
        codes = {key: np.zeros(a.total, np.uint8) for key, a in self.arenas.items()}
        for key, a in self.arenas.items():
            codes[key][a.state == RESERVED] = RESERVED
        seen: Dict[int, object] = {}

        def mark(h: _Host, what: str) -> None:
            assert h.state != G_FREE, f"{what}: its host copy is free"
            c = codes[h.arena.key]
            for seg, off, n in h.runs:
                a0 = seg * h.arena.gps + off
                assert not c[a0 : a0 + n].any(), (
                    f"{what}: grains [{a0}, {a0 + n}) of {h.arena.key} held twice"
                )
                c[a0 : a0 + n] = (
                    CODE[G_READ] if (h.state == G_OWNED and h.readers) else CODE[h.state]
                )
            assert sum(n for _, _, n in h.runs) == h.pages * h.gpp, (
                f"{what}: runs do not cover its pages"
            )
            seen[id(h)] = h

        for key, s in self.segs.items():
            assert s.key == key and len(s.hashes) == s.n * HB and len(s.sigs) == s.n * SIG_BYTES, (
                "segment row"
            )
            if not self.ablate:
                assert s.units or (s.rid in self.reqs and not self.reqs[s.rid].dead), (
                    f"segment {key.hex()} at {s.start}: no end unit uses it and its request {s.rid} is gone"
                )
            assert s.state in (LANDING, OWNED), f"segment {key.hex()} state {s.state}"
            if s.owner == HOST:
                assert s.state == OWNED and s.host is not None and s.host.obj is s, (
                    f"host segment {key.hex()}"
                )
                mark(s.host, f"segment {key.hex()}")
            elif s.owner == VICTIM:
                assert (
                    self.victims is not None
                    and s.state == OWNED
                    and s.host is None
                    and self.victims.held(key) is not None
                ), f"victim segment {key.hex()}"
            else:
                assert s.state == LANDING and s.host is None, f"{s.owner} segment {key.hex()}"
            for uid in s.units:
                assert uid in self.units, f"segment {key.hex()} names a gone unit"
        for uid, u in self.units.items():
            assert u.live and self.by_end.get(u.key) is u, f"unit {uid}"
            if "I7" not in self.ablate and "I13" not in self.ablate:
                assert sum(s.n for s in u.path) == u.end, (
                    f"unit {uid}: path of {sum(s.n for s in u.path)} blocks"
                )
                for s in u.path:
                    assert self.segs.get(s.key) is s and uid in s.units, (
                        f"unit {uid}: a path segment is gone"
                    )
                want = sum(1 for s in u.path if s.state != OWNED) + (
                    0 if u.win.state == OWNED else 1
                )
                assert u.pending == want, f"unit {uid}: pending {u.pending}, counted {want}"
                assert not want or self._landing.get(uid) is u, (
                    f"unit {uid}: landing, not in _landing"
                )
            w = u.win
            assert w.state in (LANDING, OWNED), f"unit {uid}: window {w.state}"
            if w.host is not None:
                mark(w.host, f"window of unit {uid}")
            for kid in u.kids:
                assert kid in self.units and self.units[kid].parent is u, f"unit {uid}: child {kid}"
        for req in self.reqs.values():
            if req.win is not None and req.win.unit is None and req.win.host is not None:
                mark(req.win.host, f"window write of {req.rid}")
        for t in self.tasks.values():
            for o, h in t.parts:
                if (
                    id(h) not in seen
                    and h.state != G_FREE
                    and not (
                        isinstance(o, _Win) and o.unit is None and self.reqs.get(o.rid) is not None
                    )
                ):
                    mark(h, f"task {t.tid}")
            for h in t.dropped:
                if id(h) not in seen and h.state != G_FREE:
                    mark(h, f"task {t.tid} (dropped part)")
        for g in self.grants.values():
            for h in g.reads + [h for _, h in g.moves]:
                if id(h) not in seen and h.state not in (G_FREE,) and "I3" not in self.ablate:
                    assert h.state in (G_RELEASED, G_OWNED, G_QUARANTINED), (
                        f"grant {g.gid}: host {h.state}"
                    )
                    if h.state == G_RELEASED:
                        mark(h, f"grant {g.gid} (released, read)")
        for t in self.retired.values():
            for h in [h for _, h in t.parts] + t.dropped:
                if id(h) not in seen and h.state == G_RELEASED:
                    mark(h, f"retired task {t.tid}")
        for to, hosts in self.quarantine.items():
            for h in hosts:
                if id(h) not in seen:
                    assert h.state == G_QUARANTINED, f"quarantine of {to}: host {h.state}"
                    mark(h, f"quarantine of {to}")
        for rid, h in self._resv.items():
            assert h.state == G_WRITING and h.pages > 0 and rid in self.reqs, (
                f"pull reservation of {rid}"
            )
            mark(h, f"pull reservation of {rid}")
        if (
            not self.ablate
        ):  # load-is-move: a context request's own segments are its moves, counted once
            moved = 0
            for x in self.segs.values():
                if x.owner == CTX and x.task is None:
                    q = self.reqs.get(x.rid)
                    assert x.move_by == x.rid and q is not None and not q.handed and not q.dead, (
                        f"segment {x.key.hex()}: a context request's own copy with no live request moving it"
                    )
                    moved += x.n
            assert moved * self.fa_page_bytes == self._move_bytes, (
                f"load-is-move bytes {self._move_bytes}"
            )
        kept = {
            u.uid for u in self.units.values() if u.superseded is not None
        }  # keep_superseded's books
        assert kept == set(self._sup_of), (
            f"superseded ends kept {sorted(kept)} / indexed {sorted(self._sup_of)}"
        )
        room: Dict[Tuple[str, int], int] = {}
        for uid, by in self._sup_of.items():
            for key, grains in by.items():
                room[key] = room.get(key, 0) + grains
                assert self._sup[key].get(uid) is self.units[uid], (
                    f"superseded end {uid} not kept in arena {key}"
                )
        assert room == self._sup_room and sum(map(len, self._sup.values())) == sum(
            map(len, self._sup_of.values())
        ), f"superseded room {self._sup_room} / {room}"
        held = self.dup_gen_held_bytes()
        assert held == self._dup_held_walk(), (
            f"dup_gen_held_bytes {held} / its walk {self._dup_held_walk()}"
        )
        assert set(self._landing_g) <= set(self.tasks) and self._landing_grains == sum(
            self._landing_g.values()
        ), (
            f"landing grains {self._landing_grains}: every task's {sum(self._landing_g.values())}, of tasks gone "
            f"{sorted(set(self._landing_g) - set(self.tasks))[:5]}"
        )
        if (
            not self.ablate
        ):  # the generation ranks' backlog is their registered pages that did not land
            want: Dict[Tuple[str, int], int] = {}
            for x in self.segs.values():
                if x.owner == GEN and x.gen is not None:
                    k = (str(x.gen[0]), int(x.gen[1]))
                    want[k] = want.get(k, 0) + x.n
            have = {
                (i, r): n for i, st in self._inst.items() for r, n in st["backlog"].items() if n
            }
            assert have == want, f"backlog {have} != registered generation pages {want}"
            held: Dict[
                Tuple[str, int], int
            ] = {}  # ... and the held ones, the pages of ended decodes among them
            for x in self.segs.values():
                if x.held:
                    assert x.owner == GEN and x.gen is not None, (
                        f"held segment {x.key.hex()} owned by {x.owner}"
                    )
                    k = (str(x.gen[0]), int(x.gen[1]))
                    held[k] = held.get(k, 0) + x.n
            assert {k: n for k, n in self._held.items() if n} == held, (
                f"held {self._held} != {held}"
            )
            over = {
                k for k in set(self._held) | set(self.gen_peers) if self._hold_over_now(k)
            }  # (keep_flow: paused)
            assert self._over == over, f"ranks over their hold budget {self._over} != {over}"
            for x in (
                self.segs.values()
            ):  # a segment a load takes along (gen_move) is never pulled from its rank
                if x.owner == GEN and x.move_by is not None:
                    q = self.reqs.get(x.move_by)
                    assert (
                        (x.task is None or x.task.kind != "pull")
                        and q is not None
                        and x in q.gen_moves
                    ), (
                        f"segment {x.key.hex()}: taken along by {x.move_by}, pulled or not in its gen moves"
                    )
            assert self._held_total == sum(self._held.values()), (
                f"held in all {self._held_total} != {self._held}"
            )
            budgets = sum(self._hold_budget(k) for k in self.gen_peers)
            assert math.isclose(self._hold_budget_sum(), budgets, rel_tol=1e-9, abs_tol=1.0), (
                f"hold budgets {self._hold_budget_total} != {budgets}"
            )
            backlog = sum(n for st in self._inst.values() for n in st["backlog"].values())
            assert self._backlog_pages == backlog, (
                f"backlog in all {self._backlog_pages} != {backlog}"
            )
            bound = sum(r.committed for r in self.reqs.values())
            assert self._bound_private == bound and all(
                r.committed == 0 for r in self.reqs.values() if r.handed
            ), (
                f"bound private {self._bound_private} != {bound} (or a handed request still committed)"
            )
            kb_live: Dict[
                Tuple[str, int], int
            ] = {}  # keep_budget: every book's live pages from its requests ...
            kb_ctx: Dict[str, List[int]] = {}  # ... and every context rank's dirty and clean bytes
            for r in self.reqs.values():
                if r.ctx_dirty or r.ctx_clean:
                    assert not r.handed, f"{r.rid} handed off, still on its context rank's book"
                    book = kb_ctx.setdefault(r.peer, [0, 0])
                    book[0] += r.ctx_dirty
                    book[1] += r.ctx_clean
                if r.live_on is not None:
                    assert r.handed and not r.ended, (
                        f"{r.rid} live on {r.live_on}, not a live decode"
                    )
                    kb_live[r.live_on] = kb_live.get(r.live_on, 0) + r.live_pages
            for k, b in self._kb.items():
                assert b.live == kb_live.get(k, 0), (
                    f"keep_budget {k}: live {b.live} != {kb_live.get(k, 0)}"
                )
            assert self._kb_ctx == kb_ctx, f"keep_budget's context books {self._kb_ctx} != {kb_ctx}"
        for k, (
            _,
            r,
            _,
        ) in self._bridges.items():  # a bridge: a live copy of a live segment's old rank
            x = self.segs.get(k)
            assert (
                x is not None and x.bridge is not None and x.bridge.live and x.bridge.bridge == k
            ), f"bridge {k.hex()} without its copy"
            assert x.owner in (GEN, CTX) and r == "/".join(map(str, x.bridge.gen)), (
                f"bridge {k.hex()}: {x.owner}, {r}"
            )
        for x in self.segs.values():
            assert x.bridge is None or x.key in self._bridges, (
                f"segment {x.key.hex()}'s bridge not in the table"
            )
        live = {
            f"{i}/{r}" for i, r in self.gen_peers
        }  # every table kept by rank: live ranks only (_forget_gen)
        for name in self.GEN_KEY_TABLES + ("egress",):
            keys = (
                set(self.egress._b) | set(self.egress.granted) | set(self.egress.waits)
                if name == "egress"
                else set(getattr(self, name))
            )
            assert keys <= live, f"{name} keeps generation ranks that left: {sorted(keys - live)}"
        for name in self.GEN_PAIR_TABLES:
            assert set(getattr(self, name)) <= set(self.gen_peers), (
                f"{name} keeps generation ranks that left: {sorted(set(getattr(self, name)) - set(self.gen_peers))}"
            )
        assert self._over <= set(self.gen_peers), (
            f"over-budget ranks that left: {self._over - set(self.gen_peers)}"
        )
        gpus: Dict[
            Tuple[str, int], str
        ] = {}  # one live instance per generation GPU (machine, device)
        for i in self.peers.values():
            if i["role"] == "gen" and i.get("device", -1) >= 0:
                other = gpus.setdefault((i["machine"], i["device"]), i["instance"])
                assert other == i["instance"], (
                    f"two live instances on {i['machine']} GPU {i['device']}: {other}, {i['instance']}"
                )
        if self.victims is not None:
            bad = self.victims.check()
            assert not bad, f"victim pages: {bad}"
        if "I3" in self.ablate or "I1" in self.ablate:
            return
        for key, a in self.arenas.items():
            assert np.array_equal(a.state, codes[key]), (
                f"{key}: grain states differ from the rows "
                f"({int((a.state != codes[key]).sum())} grains)"
            )
            free = sum(n for _, n in a.extents())
            assert free == a.free == int((a.state == 0).sum()), (
                f"{key}: free list {free} / {a.free}"
            )


# ---------------------------------------------------------------------------------------------------------------
# the server


#: _Recorder: a recording is written as consecutive gzip members of about this many seconds each (the writer's clock),
#: each member compressed in memory and appended whole -- a writer killed (SIGKILL, a node going) leaves only complete
#: members, gzip -t passes and `read_recording` reads to the last one; 0: one member, as before
#: (TRTLLM_KV_POOL_DIR_RECORD_MEMBER_S). Without members, recordings of runs that were cut short were unreadable.
RECORD_MEMBER_S = 30.0


class _Recorder:
    """Every input of the directory -- frames (header and payload), ticks, departures -- with the server's clocks, to
    a gzip file from a writer thread of its own (the replay tool, `replay`, drives a recording
    through a fresh directory on any CPU node, timed and profiled). The serving thread only queues: a full queue or a
    file past `max_bytes` drops the input (counted: the stats line's record), never waits.

    With `member_s` > 0 (RECORD_MEMBER_S by default, TRTLLM_KV_POOL_DIR_RECORD_MEMBER_S): the header alone in the first
    gzip member, then a member every `member_s` seconds of the writer's clock (and when idle that long), each compressed
    in memory and appended to the file in one write, records never split across members -- so a writer killed
    between two appends leaves a file of complete members (gzip -t passes; `read_recording` reads all of them and
    says what is missing: no `end` record, the last `member_s` seconds at most). `close` (the server's SIGTERM path)
    writes the `end` record and the last member. `member_s` 0: one member streamed to the file, as before."""

    def __init__(
        self,
        path: str,
        header: dict,
        max_bytes: int = 4 << 30,
        queue_len: int = 1 << 16,
        member_s: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        import gzip
        import io
        import queue
        import threading

        self._gzip, self._io = gzip, io
        self.path, self.max_bytes = path, int(max_bytes)
        if member_s is None:
            member_s = float(
                os.environ.get("TRTLLM_KV_POOL_DIR_RECORD_MEMBER_S", "") or RECORD_MEMBER_S
            )
        self.member_s = max(0.0, float(member_s))
        self._clock = clock
        self.q: "queue.Queue" = queue.Queue(maxsize=queue_len)
        self._empty = queue.Empty
        self.counts = {
            "records": 0,
            "dropped_full": 0,
            "dropped_size": 0,
            "bytes": 0,
            "write_s": 0.0,
            "write_max_s": 0.0,
            "members": 0,
        }
        self._raw = open(path, "wb")
        self._member_records = 0
        self._open_member()
        self._write({"k": "header", **header, "member_s": self.member_s}, b"")
        if self.member_s > 0:
            self._end_member()  # (the header alone in the first member: a writer killed early still left it)
            self._open_member()
        self._t = threading.Thread(target=self._run, name="kv-pool-dir-record", daemon=True)
        self._t.start()

    def _open_member(self) -> None:
        if self.member_s > 0:
            self._buf = self._io.BytesIO()
            self._f = self._gzip.GzipFile(fileobj=self._buf, mode="wb", compresslevel=1, mtime=0)
        else:
            self._f = self._gzip.GzipFile(fileobj=self._raw, mode="wb", compresslevel=1, mtime=0)
        self._member_at = self._clock()
        self._member_records = 0

    def _end_member(self) -> None:
        """The member's trailer, then the whole member appended to the file in one write (multi-member mode)."""
        self._f.close()
        if self.member_s > 0:
            self._raw.write(self._buf.getvalue())
            self._raw.flush()
        self.counts["members"] += 1

    def put_msg(self, at: Sequence[float], raw: bytes, peer: str, payload: bytes = b"") -> None:
        """A frame as it came: its header's JSON bytes and the peer the server set, handled at `at` -- the writer
        splices them into the record line (`_write_raw`): nothing is encoded again, here or there."""
        self.put(("msg", float(at[0]), float(at[1]), raw, str(peer)), payload)

    def stats(self) -> dict:
        """The stats line's `record`: what was written, what was dropped (record_dropped: a full queue or the size
        cap), the queue now, the writer thread's time (compressing and writing: off the serving thread) and the gzip
        members written."""
        c = dict(self.counts)
        return {
            "records": c["records"],
            "bytes": c["bytes"],
            "record_dropped": c["dropped_full"] + c["dropped_size"],
            "dropped_full": c["dropped_full"],
            "dropped_size": c["dropped_size"],
            "queue": self.q.qsize(),
            "write_s": round(c["write_s"], 3),
            "write_max_s": round(c["write_max_s"], 6),
            "members": c["members"],
        }

    def put(self, rec, payload: bytes = b"") -> None:
        if self.counts["bytes"] >= self.max_bytes:
            self.counts["dropped_size"] += 1
            return
        try:
            self.q.put_nowait((rec, payload))
        except Exception:  # queue.Full
            self.counts["dropped_full"] += 1

    def _write_raw(self, t: float, w: float, raw: bytes, peer: str, payload: bytes) -> None:
        """A frame's record line from its header's bytes: {"k":"msg","t":..,"w":..,"msg":{<header>,"peer":..},
        "plen":..} -- what `read_recording` reads, the peer last (the server's, as msg["peer"] = it)."""
        head = raw.rstrip()[:-1].rstrip()
        msg = (
            head
            + (b"" if head.endswith(b"{") else b",")
            + b'"peer":'
            + json.dumps(peer).encode()
            + b"}"
        )
        line = (
            b'{"k":"msg","t":'
            + repr(t).encode()
            + b',"w":'
            + repr(w).encode()
            + b',"msg":'
            + msg
            + b',"plen":'
            + str(len(payload)).encode()
            + b"}\n"
        )
        self._f.write(line)
        if payload:
            self._f.write(payload)
        self.counts["records"] += 1
        self.counts["bytes"] += len(line) + len(payload)
        self._member_records += 1

    def _write(self, rec: dict, payload: bytes) -> None:
        line = json.dumps(dict(rec, plen=len(payload)), separators=(",", ":")).encode() + b"\n"
        self._f.write(line)
        if payload:
            self._f.write(payload)
        self.counts["records"] += 1
        self.counts["bytes"] += len(line) + len(payload)
        self._member_records += 1

    def _run(self) -> None:
        while True:
            try:
                item = self.q.get(timeout=self.member_s if self.member_s > 0 else None)
            except self._empty:
                item = False  # (idle a member's length: the member so far goes out)
            if item is None:
                break
            if item is not False:
                t0 = time.perf_counter()
                rec, payload = item
                if isinstance(rec, tuple):
                    self._write_raw(*rec[1:], payload)
                else:
                    self._write(rec, payload)
                dt = time.perf_counter() - t0
                self.counts["write_s"] += dt
                if dt > self.counts["write_max_s"]:
                    self.counts["write_max_s"] = dt
            if (
                self.member_s > 0
                and self._member_records
                and self._clock() - self._member_at >= self.member_s
            ):
                self._end_member()
                self._open_member()
        self._end_member()
        self._raw.close()

    def close(self) -> None:
        self.q.put(
            ({"k": "end", "counts": dict(self.counts)}, b"")
        )  # (its drops: a replay knows it diverges)
        self.q.put(None)
        self._t.join(30)


def code_digest() -> str:
    """This file's sha1 (12 hex): a recording says the code it ran, a replay whether it runs the same."""
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read(), usedforsecurity=False).hexdigest()[:12]


def read_recording(path: str):
    """The records of a `_Recorder` file: (record dict, payload bytes), header first. A multi-member recording (its
    header names member_s > 0) is read member by member, each member's records yielded once the member is whole: a
    last member cut short (a writer killed while appending it) is not read, and the reading ends in EOFError naming
    it; a recording whose members are all whole but that has no `end` record (its writer was killed between two
    members) ends in EOFError too, saying at most member_s seconds after its last record are missing -- a replay
    reports either as `truncated`, never as the whole run. One-member recordings (member_s 0, or before it) are read as
    a stream, as before (a cut one ends in the gzip module's EOFError)."""
    import zlib

    with open(path, "rb") as raw:
        buf = bytearray()
        pos = 0
        member: List[
            Tuple[dict, bytes]
        ] = []  # (multi-member: the current member's records, held till it is whole)
        multi = None  # (unknown till the header: True when it names member_s > 0)
        member_s = 0.0
        last_t, seen_end, members = None, False, 0
        d = zlib.decompressobj(zlib.MAX_WBITS | 16)
        started = False  # (bytes fed to the current member's decompressor)
        pending = b""

        def parse():
            """The whole records in buf from pos on: (record, payload) each."""
            nonlocal pos
            out = []
            while True:
                nl = buf.find(b"\n", pos)
                if nl < 0:
                    break
                n = 0
                rec = json.loads(bytes(buf[pos:nl]))
                n = int(rec.pop("plen", 0))
                if len(buf) < nl + 1 + n:
                    break
                out.append((rec, bytes(buf[nl + 1 : nl + 1 + n]) if n else b""))
                pos = nl + 1 + n
            if pos > (1 << 20):
                del buf[:pos]
                pos = 0
            return out

        while True:
            if not pending:
                pending = raw.read(1 << 20)
                if not pending:
                    break
            started = True
            buf.extend(d.decompress(pending))
            pending = b""
            got = parse()  # (a list of this read's whole records: a snapshot, nothing live -- the stats race rule)
            for rec, payload in got:
                if multi is None:
                    multi = rec.get("k") == "header" and float(rec.get("member_s") or 0) > 0
                    member_s = float(rec.get("member_s") or 0) if multi else 0.0
                if multi:
                    member.append((rec, payload))
                    continue
                if rec.get("k") == "end":
                    seen_end = True
                yield rec, payload
            if d.eof:
                members += 1
                if multi:
                    if len(buf) > pos:
                        raise ValueError(f"{path}: gzip member {members} ends inside a record")
                    for rec, payload in member:
                        if rec.get("t") is not None:
                            last_t = float(rec["t"])
                        if rec.get("k") == "end":
                            seen_end = True
                        yield rec, payload
                    member = []
                pending = d.unused_data
                d = zlib.decompressobj(zlib.MAX_WBITS | 16)
                started = False
        if started and not d.eof:
            if multi:
                raise EOFError(
                    f"{path}: the last gzip member (after {members} whole ones) is cut short -- the writer "
                    f"was killed while appending it; its {len(member)} records parsed so far are not read: "
                    f"at most {member_s:g} s after t={last_t} are missing"
                )
            raise EOFError("Compressed file ended before the end-of-stream marker was reached")
        if multi and not seen_end:
            raise EOFError(
                f"{path}: {members} whole gzip members and no end record -- the writer was killed between "
                f"two members: at most {member_s:g} s after its last record (t={last_t}) are missing"
            )


def replay(
    path: str,
    profile: Optional[str] = None,
    top: int = 40,
    stats_s: Optional[float] = None,
    ops: Sequence[str] = ("gen_end", "handoff", "tick", "landed", "copied", "stats"),
) -> dict:
    """Drive a recording through a fresh directory, its clocks the recorded ones: per input kind, how many and the
    time in `handle` / `tick` / the stats line (us: mean, p99, max) on this CPU; the stats line every `stats_s` of
    the recording's time (default the header's stats_every_s) as the server ran it.

    Whether it makes the live run's decisions: `_diverged`, the first tick whose recorded digest (`digest`: the
    tables' version and task / segment / unit counts) differs from this directory's then, None if none did (a
    recording of the held clock, clock_per_input; one from before it, without digests: `_checked_ticks` 0); `_errors`,
    the inputs whose handling raised here, by kind (the first few in `_error_first`) -- the replay goes on past
    them; `_recorder`, the live recorder's counts (its drops: a replay that lacks them diverges), `_code_match`, the
    recording's code against this file's, `_truncated`, a file cut short (a copy while it was written).

    With `profile` (a path): cProfile's statistics there (all inputs), the `top` functions by own time printed, and
    for each kind of `ops`: its own statistics (profile + "." + kind) and its top 15 printed."""
    import cProfile
    import pstats

    clock = [0.0, 0.0]
    d = None
    header: dict = {}
    times: Dict[str, List[float]] = {}
    prs: Dict[str, "cProfile.Profile"] = {}
    errors: Dict[str, int] = {}
    first_errors: List[dict] = []
    diverged, checked, mismatched, end, truncated, n = None, 0, 0, None, False, 0
    next_stats = None
    records = read_recording(path)
    while True:
        try:
            rec, payload = next(records)
        except StopIteration:
            break
        except (
            EOFError,
            OSError,
            ValueError,
        ) as exc:  # a copy of a file still being written: its last record cut
            truncated = f"{type(exc).__name__}: {exc}"
            break
        n += 1
        kind = rec.get("k")
        if kind == "header":
            header = rec
            d = Directory(
                rec.get("fingerprint"),
                clock=lambda: clock[0],
                wall=lambda: clock[1],
                arenas=rec.get("arenas"),
                **dict(rec.get("options") or {}),
            )
            if stats_s is None:
                stats_s = d.stats_every_s
            continue
        if kind == "end":
            end = rec.get("counts")
            continue
        clock[0], clock[1] = float(rec["t"]), float(rec.get("w", rec["t"]))
        if next_stats is None:
            next_stats = clock[0] + stats_s
        if kind == "msg":
            msg = rec["msg"]
            key = str(msg.get("op"))
        elif kind == "tick":
            key = "tick"
            if rec.get("d") is not None:
                checked += 1
                mine = d.digest()
                if list(rec["d"]) != mine:
                    mismatched += 1
                    if diverged is None:
                        diverged = {
                            "record": n,
                            "t": clock[0],
                            "live": rec["d"],
                            "replay": mine,
                            "handoffs": d.counts.get("in_handoff", 0),
                        }
        elif kind == "gone":
            key = "peer_gone"
        else:
            continue
        pr = None
        if profile:
            pr = prs.get(key)
            if pr is None:
                pr = prs[key] = cProfile.Profile()
            pr.enable()
        t0 = time.perf_counter()
        try:
            if kind == "msg":
                d.handle(msg, payload)
            elif kind == "tick":
                d._judge_at = rec.get("j")  # (its deadlines judged as the live tick judged them)
                try:
                    d.tick()
                finally:
                    d._judge_at = None
            else:
                d.peer_gone(rec["peer"])
        except (
            Exception
        ) as exc:  # here, not live: the replay diverged (or a bug the live run did not reach)
            what = f"{key}: {type(exc).__name__}"
            errors[what] = errors.get(what, 0) + 1
            if len(first_errors) < 5:
                first_errors.append(
                    {"record": n, "t": clock[0], "input": what, "error": str(exc)[:200]}
                )
            d._out = []
            d._let_go_clock()
        dt = time.perf_counter() - t0
        if pr is not None:
            pr.disable()
        times.setdefault(key, []).append(dt)
        if (
            d.stats_sliced and d._line is not None
        ):  # (its next parts, between inputs, as the server: each timed)
            pr = None
            if profile:
                pr = prs.get("stats")
                if pr is None:
                    pr = prs["stats"] = cProfile.Profile()
                pr.enable()
            t0 = time.perf_counter()
            d.stats_step(d.stats_slice_ms / 1e3)
            dt = time.perf_counter() - t0
            if pr is not None:
                pr.disable()
            times.setdefault("stats", []).append(dt)
        if clock[0] >= next_stats and d.stats_sliced:
            next_stats = clock[0] + stats_s
            d.stats_begin()
        elif clock[0] >= next_stats:  # the stats line, as the server ran it between inputs
            next_stats = clock[0] + stats_s
            pr = None
            if profile:
                pr = prs.get("stats")
                if pr is None:
                    pr = prs["stats"] = cProfile.Profile()
                pr.enable()
            t0 = time.perf_counter()
            d.stats_line()
            dt = time.perf_counter() - t0
            if pr is not None:
                pr.disable()
            times.setdefault("stats", []).append(dt)
    out = {}
    for key, v in sorted(times.items()):
        v.sort()
        out[key] = {
            "n": len(v),
            "mean_us": round(sum(v) / len(v) * 1e6, 1),
            "p99_us": round(v[int(0.99 * (len(v) - 1))] * 1e6, 1),
            "max_us": round(v[-1] * 1e6, 1),
            "total_s": round(sum(v), 3),
        }
    if d is not None:
        out["_handoffs"] = d.counts.get("in_handoff", 0)
        out["_ms_per_handoff"] = round(
            sum(sum(v) for k, v in times.items() if k != "stats") * 1e3 / max(1, out["_handoffs"]),
            3,
        )
    out["_diverged"], out["_checked_ticks"], out["_mismatched_ticks"] = (
        diverged,
        checked,
        mismatched,
    )
    out["_errors"], out["_error_first"] = errors, first_errors
    out["_recorder"], out["_truncated"] = end, truncated
    out["_code_match"] = None if "code" not in header else header["code"] == code_digest()
    if prs:
        total = pstats.Stats(*prs.values())
        total.dump_stats(profile)
        total.sort_stats("tottime").print_stats(top)
        for key in ops:
            if key in prs:
                print(f"---- {key}: {out[key]['n']} inputs, {out[key]['total_s']} s")
                st = pstats.Stats(prs[key])
                st.dump_stats(f"{profile}.{key}")
                st.sort_stats("tottime").print_stats(15)
    return out


class _Conn:
    __slots__ = ("sock", "peer", "inbuf", "out", "closed", "queue", "eof", "queued", "writing")

    def __init__(self, sock: socket.socket, peer: str):
        self.sock, self.peer, self.inbuf, self.out, self.closed = (
            sock,
            peer,
            bytearray(),
            deque(),
            False,
        )
        #: priority_inputs' frames: (arrival, msg, payload, header bytes, when read -- monotonic)
        self.queue: Deque[Tuple[int, dict, bytes, Optional[bytes], float]] = deque()
        self.eof = False  # (its link closed while frames of it wait: closed once they are handled)
        self.queued = False  # (its head is in one of the server's heaps)
        self.writing = (
            False  # (the selector watches it for writing: output it could not take at once)
        )


#: The bulk inputs: the movers' and generation ranks' results -- landings, verdicts, signatures, windows landed, a
#: rank's gen_end and room: what unlocks what waits on it -- and the generation ranks' pre-copy plans. With
#: priority_inputs, a connection whose next frame is not one of these -- a context rank's lookup or bind above all,
#: which its prefill waits on (its own load_done, copied, moved in their order) -- goes first, these after, in
#: arrival order; one that waited bulk_age_s goes before them all (in one run: a plan flood ahead of a rank's room and
#: gen_end, landings ahead of a mover's sigs -- landed past 30 s, sigs past 10 s).
BULK_OPS = frozenset(("landed", "verified", "precopy_plan", "sig", "win_landed", "gen_end", "room"))
#: A link's queued frames one sendmsg takes at most (its iovec; IOV_MAX is 1024).
WRITE_IOV = 64
#: The selector key of DirectoryServer's wake-up socket (`stop`).
_WAKE = object()


class DirectoryServer:
    """`directory` behind one TCP port: one selector loop on one thread, every connection TCP_NODELAY, frames
    `protocol.FRAME`. The address ("host:port") goes to `address_file` atomically (written, then renamed).

    `stop()` from any thread ends `serve_forever` at once (a byte on a socket pair the selector watches), whatever
    tick_s. freeze_s (None: off): every this often, gc.freeze() -- process-wide, so the process owner's policy: main()
    turns it on beside gc_probe; a server inside another process (a test's) never freezes that process's objects."""

    def __init__(
        self,
        directory: Directory,
        host: str = "0.0.0.0",  # nosec B104
        port: int = 0,
        address_file: str = "",
        tick_s: float = 0.1,
        stats_s: Optional[float] = None,
        log: Callable[[str], None] = None,
        freeze_s: Optional[float] = None,
        record: Optional["_Recorder"] = None,
        priority_inputs: bool = False,
        bulk_slice_s: float = 0.002,
        bulk_age_s: float = 0.05,
        dispatch_slice_s: float = 0.005,
        judge_queued: bool = False,
        judge_lag_s: float = 5.0,
        batch_frames: bool = False,
    ):
        self.directory = directory
        self._took = getattr(directory, "_took", None) or (
            lambda key, dt: None
        )  # (a test's stand-in may time nothing)
        self._waited = getattr(directory, "_waited", None) or (lambda key, dt: None)
        self.record = record  # every input to a file (`_Recorder`), off unless given
        self.tick_s = float(tick_s)
        self.stats_s = float(directory.stats_every_s if stats_s is None else stats_s)
        # every freeze_s, what survived is frozen out of the collector's passes (None: never; the class doc)
        self.freeze_s = None if freeze_s is None else float(freeze_s)
        self._line_at = 0.0  # when the stats line on its way began (stats_sliced)
        # priority_inputs (off by default; env TRTLLM_KV_POOL_DIR_PRIORITY=1): the frames read are queued per link,
        # each link's frames in their order. A link whose next frame is not bulk (BULK_OPS: the movers' and ranks'
        # results, precopy_plan) goes first, the bulk after in arrival order, bulk_slice_s of it a dispatch from its
        # first frame (in one run: a ctx rank's lookup p99 8.4 ms round trip, 0.48 ms of it in the directory). A bulk
        # frame that waited bulk_age_s goes before every other one, and a dispatch reads the links again after
        # dispatch_slice_s: counting the slice from the dispatch's start once read nothing until the urgent
        # frames were done -- past 2 ms of binds one bulk frame a round, the gen links' precopy_plan heads ~660/s
        # ahead of their room and gen_end, the movers' landings ahead of their sigs: landed past 30 s, sigs past
        # 10 s. The directory decides as ever: on the inputs in the order handled -- recorded so, a replay is exact.
        # Each frame's wait is timed (queue_us urgent, bulk: read to handled).
        self.priority_inputs, self.bulk_slice_s = bool(priority_inputs), float(bulk_slice_s)
        self.bulk_age_s, self.dispatch_slice_s = float(bulk_age_s), float(dispatch_slice_s)
        # judge_queued (off by default; env TRTLLM_KV_POOL_DIR_JUDGE_QUEUED=1, with priority_inputs): a tick's deadlines
        # judged as of the oldest frame still queued -- never more than judge_lag_s before now (an answer that never
        # comes still times out, at most that late, whatever stays queued)
        self.judge_queued, self.judge_lag_s = bool(judge_queued), float(judge_lag_s)
        # batch_frames (off by default; env TRTLLM_KV_POOL_DIR_BATCH_FRAMES=1): a handling's output a link at a time,
        # one sendmsg, a run of a link's own messages in one BATCH_OP frame to a peer whose hello said batch_frames
        # (`_route_batched`, `_write_batched`); off: a frame a send, as before
        self.batch_frames = bool(batch_frames)
        self._urgent: List[Tuple[int, str]] = []  # heaps of (arrival of a link's head frame, link)
        self._bulk: List[Tuple[int, str]] = []
        self._arrival = itertools.count()
        self._logger = (
            None if log else _LineWriter(sys.stderr)
        )  # (a line is its writer thread's to write)
        if self._logger is not None:
            atexit.register(self._logger.flush, 5.0)  # (a death's last lines too)
        self.log = log or self._logger.put
        if isinstance(directory, Directory):
            directory.say = self.log  # (its measurement's faults in this log)
            directory.recorder = record
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(1024)
        self._sock.setblocking(False)
        self.port = self._sock.getsockname()[1]
        name = socket.gethostname() if host in ("0.0.0.0", "") else host  # nosec B104
        self.address = f"{name}:{self.port}"
        self._sel = selectors.DefaultSelector()
        self._sel.register(self._sock, selectors.EVENT_READ, None)
        self._wake_r, self._wake_w = (
            socket.socketpair()
        )  # stop() writes a byte: the select returns at once
        self._wake_r.setblocking(False)
        self._wake_w.setblocking(False)
        self._sel.register(self._wake_r, selectors.EVENT_READ, _WAKE)
        self._conns: Dict[str, _Conn] = {}
        self._ids = itertools.count(1)
        self._stop = False
        self.counts = {
            "accepted": 0,
            "closed": 0,
            "eof_partial_frames": 0,
            "frames_in": 0,
            "frames_out": 0,
            "frames_shared": 0,
            "undeliverable": 0,
            "bulk_aged": 0,
            "messages_out": 0,
            "batch_frames": 0,
            "send_calls": 0,
        }
        if address_file:
            tmp = f"{address_file}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                f.write(self.address + "\n")
            os.replace(tmp, address_file)

    def stop(self) -> None:
        self._stop = True
        try:
            self._wake_w.send(b"x")
        except OSError:  # (closed: the loop is over; full: a byte before it is unread, the loop awake either way)
            pass

    def serve_forever(self) -> None:
        next_tick = time.monotonic() + self.tick_s
        next_stats = time.monotonic() + self.stats_s
        next_freeze = float("inf") if self.freeze_s is None else time.monotonic() + self.freeze_s
        while not self._stop:
            waiting = bool(self._urgent or self._bulk)
            events = self._sel.select(
                timeout=0.0 if waiting else max(0.0, min(next_tick - time.monotonic(), self.tick_s))
            )
            for key, mask in events:
                if key.data is None:
                    self._accept()
                    continue
                if key.data is _WAKE:  # (stop(): the loop's condition ends it)
                    continue
                c = key.data
                if mask & selectors.EVENT_READ:
                    self._read(c)
                if mask & selectors.EVENT_WRITE and not c.closed:
                    self._write(c)
            if self._urgent or self._bulk:
                self._dispatch()
            busy = bool(events) or bool(self._urgent or self._bulk)
            now = time.monotonic()
            if now >= next_tick:
                next_tick = now + self.tick_s
                self._run_tick()
            if now >= next_stats:
                next_stats = now + self.stats_s
                t0 = time.perf_counter()
                if getattr(self.directory, "stats_sliced", False):
                    if self.directory.stats_begin():
                        self._line_at = now
                else:
                    line = self.directory.stats_line()
                    if line is not None:  # (None: it raised -- said and counted by the directory)
                        self.log(line)
                self.directory._took(
                    "stats", time.perf_counter() - t0
                )  # (on this one thread, as long as a message)
            if getattr(self.directory, "_line", None) is not None:
                self._stats_parts(idle=not busy, now=now)
            # What survived since: out of every pass (the tables hold no cycles -- nothing frozen is garbage the
            # reference counts would not free). Never once stopping: whatever else the process runs by then is not
            # the server's to freeze.
            if now >= next_freeze and not self._stop:
                next_freeze = now + self.freeze_s
                gc.freeze()
        self.close()

    def _oldest_queued(self) -> Optional[float]:
        """When the oldest frame still queued was read (monotonic; priority_inputs), else None."""
        heads = [self._head_at(h[0][1]) for h in (self._urgent, self._bulk) if h]
        oldest = min(heads, default=float("inf"))
        return oldest if oldest != float("inf") else None

    def _run_tick(self) -> None:
        """The directory's tick, its clocks held at now. judge_queued: its deadlines judged as of the oldest frame
        still queued, judge_lag_s before now at the most (`Directory._judge_at`): an answer that came before a deadline
        is never timed out for waiting in this queue (in one run: landed past the 30 s pull deadline while queued, timed
        out as unsafe), one that never comes still is. Recorded with it (j)."""
        at = (time.monotonic(), time.time())
        judge = self._oldest_queued() if self.judge_queued else None
        if judge is not None:
            judge = max(judge, at[0] - self.judge_lag_s)
            if judge >= at[0]:
                judge = None
        if self.record is not None:  # (with the tables' digest before it: a replay's check)
            t0 = time.perf_counter()
            rec = {"k": "tick", "t": at[0], "w": at[1], "d": self.directory.digest()}
            if judge is not None:
                rec["j"] = judge
            self.record.put(rec)
            self._took("record", time.perf_counter() - t0)
        judged = hasattr(self.directory, "_judge_at")
        if judged:
            self.directory._judge_at = judge
        try:
            self._route(self._at(at, self.directory.tick))
        finally:
            if judged:
                self.directory._judge_at = None

    def _stats_parts(self, idle: bool, now: float) -> None:
        """stats_sliced: the stats line's next parts -- for stats_slice_ms at most, and none while inputs keep
        coming, until the line is a quarter of stats_s late (then a part a loop even so); a part stops at an input
        that waits (`_waiting`). Each call timed as the stats line (msg_us stats: a part's time, not a line's)."""
        if not idle and now - self._line_at < self.stats_s / 4:
            return
        t0 = time.perf_counter()
        line = self.directory.stats_step(self.directory.stats_slice_ms / 1e3, self._waiting)
        self.directory._took("stats", time.perf_counter() - t0)
        if line is not None:
            self.log(line)

    def _waiting(self) -> bool:
        """An input waits: a frame queued (priority_inputs) or on a link, a connection, a departure (or output to
        write)."""
        return bool(self._urgent or self._bulk) or bool(self._sel.select(0))

    def _accept(self) -> None:
        try:
            sock, _ = self._sock.accept()
        except (BlockingIOError, InterruptedError):
            return
        sock.setblocking(False)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c = _Conn(sock, f"c{next(self._ids)}")
        self._conns[c.peer] = c
        self._sel.register(sock, selectors.EVENT_READ, c)
        self.counts["accepted"] += 1

    def _read(self, c: _Conn) -> None:
        """What the link has (1 MiB at most a call), timed ("recv"); each whole frame in it parsed ("parse") and
        handled -- or queued (priority_inputs) --, its header's bytes kept for the recorder (`_Recorder.put_msg`)."""
        t0 = time.perf_counter()
        try:
            data = c.sock.recv(1 << 20)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            data = b""
        if not data:
            if c.inbuf:  # a frame cut short: said, never closed silently
                want = (
                    FRAME.size + sum(FRAME.unpack_from(c.inbuf))
                    if len(c.inbuf) >= FRAME.size
                    else None
                )
                self.counts["eof_partial_frames"] += 1
                self.log(
                    f"[kv-pool directory] {c.peer}: EOF on a partial frame, {len(c.inbuf)} of "
                    f"{want if want is not None else '?'} B"
                )
            if c.queue:
                c.eof = True  # (what it sent before goes first)
                try:
                    self._sel.unregister(c.sock)
                except (KeyError, ValueError):
                    pass
                return
            self._close(c)
            return
        c.inbuf += data
        self._took("recv", time.perf_counter() - t0)
        while len(c.inbuf) >= FRAME.size:
            t1 = time.perf_counter()
            hlen, plen = FRAME.unpack_from(c.inbuf)
            if hlen > MAX_HEADER or plen > MAX_PAYLOAD:
                self.log(f"[kv-pool directory] {c.peer}: a frame of {hlen} + {plen} B: closed")
                self._close(c)
                return
            end = FRAME.size + hlen + plen
            if len(c.inbuf) < end:
                break
            raw = bytes(c.inbuf[FRAME.size : FRAME.size + hlen])
            try:
                msg = json.loads(raw)
            except ValueError:
                self._close(c)
                return
            payload = bytes(c.inbuf[FRAME.size + hlen : end])
            del c.inbuf[:end]
            self._took("parse", time.perf_counter() - t1)
            self.counts["frames_in"] += 1
            if end >= LARGE_FRAME_BYTES:
                self.log(f"[kv-pool directory] {c.peer}: a {end} B {msg.get('op')} frame in")
            msg["peer"] = c.peer
            if self.priority_inputs:
                self._enqueue(c, msg, payload, raw)
                continue
            self._handle_frame(c, msg, payload, raw)

    def _enqueue(self, c: _Conn, msg: dict, payload: bytes, raw: Optional[bytes] = None) -> None:
        c.queue.append((next(self._arrival), msg, payload, raw, time.monotonic()))
        if not c.queued:
            self._push_head(c)

    def _push_head(self, c: _Conn) -> None:
        arrival, msg = c.queue[0][:2]
        heapq.heappush(self._bulk if msg.get("op") in BULK_OPS else self._urgent, (arrival, c.peer))
        c.queued = True

    def _head_at(self, peer: str) -> float:
        c = self._conns.get(peer)
        return c.queue[0][4] if c is not None and c.queue else float("inf")

    def _dispatch(self) -> None:
        """priority_inputs: the queued frames -- every frame at a link's head that is not bulk first, the bulk by
        arrival, bulk_slice_s of it from its first frame (one at least); but a bulk head that waited bulk_age_s goes
        before them all, oldest first: a result (or what a link's result waits behind) never waits much past
        bulk_age_s, a bind storm or not. dispatch_slice_s a call at most (one frame at least): then the links are
        read again -- what came meanwhile is queued, its wait counted. Each link's frames in their order."""
        start = time.monotonic()
        deadline = None  # (the young bulk's slice: from its first frame this call -- the urgent ones never eat it)
        while self._urgent or self._bulk:
            now = time.monotonic()
            if now - start >= self.dispatch_slice_s and now > start:
                return  # (the links read again, a tick if due: then on)
            aged = bool(self._bulk) and now - self._head_at(self._bulk[0][1]) >= self.bulk_age_s
            bulk = aged or not self._urgent
            if aged:
                self.counts["bulk_aged"] += 1  # (it waited bulk_age_s: first now)
            elif bulk:
                if deadline is None:
                    deadline = now + self.bulk_slice_s
                elif now >= deadline:
                    return  # (one of the rest at least a call: they always move)
            _, peer = heapq.heappop(self._bulk if bulk else self._urgent)
            c = self._conns.get(peer)
            if c is None or not c.queue:
                continue
            c.queued = False
            _, msg, payload, raw, t_in = c.queue.popleft()
            self._waited("bulk" if bulk else "urgent", now - t_in)
            if not c.closed:
                self._handle_frame(c, msg, payload, raw)
            if c.queue:
                self._push_head(c)
            elif c.eof:
                self._close(c)

    def _handle_frame(
        self, c: _Conn, msg: dict, payload: bytes, raw: Optional[bytes] = None
    ) -> None:
        at = (time.monotonic(), time.time())  # (the time it is handled at, and recorded with)
        if (
            self.record is not None
        ):  # (its header's bytes as they came when the server has them: nothing encoded)
            t0 = time.perf_counter()
            if raw is not None:
                self.record.put_msg(at, raw, c.peer, payload)
            else:
                self.record.put({"k": "msg", "t": at[0], "w": at[1], "msg": msg}, payload)
            self._took("record", time.perf_counter() - t0)
        try:
            out = self._at(at, self.directory.handle, msg, payload)
        except Exception as exc:  # a bug of the directory: stop loudly (its death voids the run)
            self.log(f"[kv-pool directory] {c.peer} {msg.get('op')}: {type(exc).__name__}: {exc}")
            raise
        self._route(out)

    def _at(self, at: Tuple[float, float], fn, *args):
        """`fn(*args)` -- the directory's handle, tick or peer_gone (or a test's wrapper of one) -- with its clocks
        held at `at`, the reading recorded with the input (clock_per_input)."""
        hold = getattr(self.directory, "_hold_clock", None)
        held = hold is not None and hold(at)
        try:
            return fn(*args)
        finally:
            if held:
                self.directory._let_go_clock()

    def _route(self, out: Iterable[Tuple[str, dict, bytes]]) -> None:
        """Each output packed and written to its link, a frame at a time; a message object sent to several links
        (Directory._announce) packed once, its frame shared. batch_frames: `_route_batched`. The packing and the
        writing are timed into the directory's stats ("encode", "send": msg_us, us_per_msg, cpu_s), the directory's
        CPU gate sees them."""
        if self.batch_frames:
            self._route_batched(out)
            return
        packed: Dict[
            int, Tuple[dict, bytes, bytes]
        ] = {}  # id(msg) -> (msg, payload, frame): `out` holds them alive
        for dest, msg, payload in out:
            c = self._conns.get(dest)
            if c is None or c.closed:
                self.counts["undeliverable"] += 1
                continue
            self.counts["messages_out"] += 1
            hit = packed.get(id(msg))
            if hit is not None and hit[0] is msg and hit[1] is payload:
                frame = hit[2]
                self.counts["frames_shared"] += 1
            else:
                t0 = time.perf_counter()
                frame = pack_frame(msg, payload)
                self._took("encode", time.perf_counter() - t0)
                packed[id(msg)] = (msg, payload, frame)
            c.out.append(frame)
            self.counts["frames_out"] += 1
            self._write(c)

    def _route_batched(self, out: Iterable[Tuple[str, dict, bytes]]) -> None:
        """batch_frames (TRTLLM_KV_POOL_DIR_BATCH_FRAMES=1; off by default): every link once a call, what one handling
        sent it in one write (nothing waits for a later one). A message object sent to several links
        (Directory._announce) packed once, its frame shared; a link's other messages of this call in a row, to a peer
        that takes them (`batch_frames` at its hello), go as one frame (BATCH_OP: msgs, lens; the payloads in turn).
        Timed as `_route`; counted frames_out (on the wire), messages_out, batch_frames."""
        out = list(out)
        uses: Dict[int, int] = {}
        for _, msg, _ in out:
            uses[id(msg)] = uses.get(id(msg), 0) + 1
        peers = getattr(self.directory, "peers", None) or {}
        packed: Dict[
            int, Tuple[dict, bytes, bytes]
        ] = {}  # id(msg) -> (msg, payload, frame): `out` holds them alive
        runs: Dict[
            str, list
        ] = {}  # link -> its items in order: a frame, or a list of (msg, payload) to merge
        for dest, msg, payload in out:
            c = self._conns.get(dest)
            if c is None or c.closed:
                self.counts["undeliverable"] += 1
                continue
            items = runs.setdefault(dest, [])
            self.counts["messages_out"] += 1
            if uses[id(msg)] == 1 and peers.get(dest, {}).get("batch_frames"):
                if items and isinstance(items[-1], list):
                    items[-1].append((msg, payload))
                else:
                    items.append([(msg, payload)])
                continue
            hit = packed.get(id(msg))
            if hit is not None and hit[0] is msg and hit[1] is payload:
                items.append(hit[2])
                self.counts["frames_shared"] += 1
                continue
            t0 = time.perf_counter()
            frame = pack_frame(msg, payload)
            self._took("encode", time.perf_counter() - t0)
            packed[id(msg)] = (msg, payload, frame)
            items.append(frame)
        for dest, items in runs.items():
            c = self._conns.get(dest)
            if (
                c is None or c.closed
            ):  # (closed since its items were queued: a write above failed, and that link's
                self.counts["undeliverable"] += sum(
                    len(i) if isinstance(i, list) else 1 for i in items
                )  # peer_gone
                continue  # routed messages that closed this one too -- skipped, never a KeyError)
            for item in items:
                if isinstance(item, list):
                    t0 = time.perf_counter()
                    if len(item) == 1:
                        item = pack_frame(item[0][0], item[0][1])
                    else:
                        item = pack_frame(
                            {
                                "op": BATCH_OP,
                                "msgs": [m for m, _ in item],
                                "lens": [len(p) for _, p in item],
                            },
                            b"".join(bytes(p) for _, p in item),
                        )
                        self.counts["batch_frames"] += 1
                    self._took("encode", time.perf_counter() - t0)
                c.out.append(item)
                self.counts["frames_out"] += 1
            self._write(c)

    def _write(self, c: _Conn) -> None:
        """What the link takes of its queued frames now, a frame a send; a frame cut short stays as a memoryview of
        its rest (no copy of the rest at each partial send: a 20.8 MB answer, 256 KiB a send, copied 78 times
        before). batch_frames: `_write_batched`."""
        if self.batch_frames:
            self._write_batched(c)
            return
        t0 = time.perf_counter()
        while c.out:
            buf = c.out[0]
            try:
                n = c.sock.send(buf)
            except (BlockingIOError, InterruptedError):
                n = 0
            except OSError:
                self._close(c)
                self._took("send", time.perf_counter() - t0)
                return
            self.counts["send_calls"] += 1
            if n < len(buf):
                c.out[0] = (buf if isinstance(buf, memoryview) else memoryview(buf))[n:]
                break
            c.out.popleft()
        self._took("send", time.perf_counter() - t0)
        try:
            self._sel.modify(
                c.sock, selectors.EVENT_READ | (selectors.EVENT_WRITE if c.out else 0), c
            )
        except (KeyError, ValueError, OSError):
            pass

    def _write_batched(self, c: _Conn) -> None:
        """batch_frames: what the link takes of its queued frames now, in one call (sendmsg: up to WRITE_IOV of them);
        a frame cut short stays as a memoryview of its rest. The selector is told only when the link's need to
        write changes."""
        t0 = time.perf_counter()
        while c.out:
            bufs = list(itertools.islice(c.out, WRITE_IOV))
            try:
                n = c.sock.sendmsg(bufs) if len(bufs) > 1 else c.sock.send(bufs[0])
            except (BlockingIOError, InterruptedError):
                n = 0
            except OSError:
                self._close(c)
                self._took("send", time.perf_counter() - t0)
                return
            self.counts["send_calls"] += 1
            sent = n
            while c.out and sent >= len(c.out[0]):
                sent -= len(c.out[0])
                c.out.popleft()
            if sent:
                buf = c.out[0]
                c.out[0] = (buf if isinstance(buf, memoryview) else memoryview(buf))[sent:]
            if n < sum(len(b) for b in bufs):
                break  # (the link takes no more now)
        self._took("send", time.perf_counter() - t0)
        if bool(c.out) != c.writing:
            c.writing = bool(c.out)
            try:
                self._sel.modify(
                    c.sock, selectors.EVENT_READ | (selectors.EVENT_WRITE if c.out else 0), c
                )
            except (KeyError, ValueError, OSError):
                pass

    def _close(self, c: _Conn) -> None:
        if c.closed:
            return
        c.closed = True
        self._conns.pop(c.peer, None)
        try:
            self._sel.unregister(c.sock)
        except (KeyError, ValueError):
            pass
        c.sock.close()
        self.counts["closed"] += 1
        at = (time.monotonic(), time.time())
        if self.record is not None:
            self.record.put({"k": "gone", "t": at[0], "w": at[1], "peer": c.peer})
        self._route(self._at(at, self.directory.peer_gone, c.peer))

    def close(self) -> None:
        for c in list(self._conns.values()):
            self._close(c)
        try:
            self._sel.unregister(self._sock)
        except (KeyError, ValueError):
            pass
        self._sock.close()
        self._wake_r.close()
        self._wake_w.close()
        self._sel.close()

    def flush_log(self) -> None:
        """Every line queued so far written (the job's end: the last stats line, the recorder's)."""
        if self._logger is not None:
            self._logger.flush()


class _LineWriter:
    """The server's log lines -- the stats line above all: ~100 KB of JSON every stats_every_s --, written to `f`
    from a thread of its own. Printed inline, each stats line held the serving thread 127-143 ms live (print and flush
    to directory.log on a network filesystem), 4.3 ms in a replay on Grace that builds the line and writes nothing.
    The serving thread only queues; a full queue (`queue_len` lines) waits for room (counted), the lines
    in order."""

    def __init__(self, f, queue_len: int = 1024):
        import queue
        import threading

        self.f, self.written, self.waited = f, 0, 0
        self.q: "queue.Queue" = queue.Queue(maxsize=queue_len)
        self._t = threading.Thread(target=self._run, name="kv-pool-dir-log", daemon=True)
        self._t.start()

    def put(self, line: str) -> None:
        try:
            self.q.put_nowait(line)
        except Exception:  # queue.Full: wait for room (the writer is that far behind)
            self.waited += 1
            self.q.put(line)

    def _write(self, line: str) -> None:
        try:
            print(line, file=self.f, flush=True)
            self.written += 1
        except (OSError, ValueError):
            pass

    def _run(self) -> None:
        while True:
            line = self.q.get()
            if line is not None:
                self._write(line)
            self.q.task_done()

    def flush(self, timeout_s: float = 30.0) -> None:
        """Wait (at most `timeout_s`) until every line queued so far is written."""
        deadline = time.monotonic() + timeout_s
        while self.q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)


def effective_line(d: "Directory") -> str:
    """The startup line of the modes this directory runs (its options and env merged), once before serving:
    `[kv-pool directory] effective {json}` (sort_keys). The fields every component's effective line has (the mover's,
    the generation and context ranks' too: the gates compare them with each other and the recipe): component,
    writeback (d2h | pull | pull_lazy), keep_on_gen (TRTLLM_KV_POOL_KEEP_ON_GEN=1), pull_gibps_fixed (P per generation
    GPU, GiB/s; null: not fixed), pool (TRTLLM_KV_POOL); then the directory's own: load_is_move, pull_source_rule,
    gen_move, the hold valve (hold_valve, hold_committed, hold_bind_per_rank, hold_share, hold_s), keep_on (keep_on_gen
    in effect: pull_lazy), its marks (keep_low_water_share, keep_early_band_share), its flow balance (keep_flow_on: in
    effect; keep_flow_rho, keep_flow_hyst, keep_flow_h_s, keep_flow_tau_s) and its backstops (keep_pad_release,
    keep_max_age_s, keep_max_share, keep_timeout_drop, keep_timeout_drop_n) and its dirty-byte budget (keep_budget,
    keep_budget_tau_k_s, keep_budget_hold_floor_s, keep_budget_formula, keep_budget_k_cap_share)."""
    eff = {
        "component": "directory",
        "writeback": d.gen_writeback,
        "keep_on_gen": bool(d.keep_on_gen),
        "pull_gibps_fixed": float(d.pull_gibps_fixed) or None,
        "pool": os.environ.get("TRTLLM_KV_POOL", ""),
        "keep_on": d._keep_on(),
        "keep_flow_on": d._keep_flow_on(),
        "watermark_on": d._wm_on(),
        "keep_budget_on": d._kb_on(),
    }
    for k in (
        "load_is_move",
        "pull_source_rule",
        "gen_move",
        "hold_valve",
        "hold_committed",
        "hold_bind_per_rank",
        "hold_share",
        "hold_s",
        "keep_low_water_share",
        "keep_early_band_share",
        "keep_flow_rho",
        "keep_flow_hyst",
        "keep_flow_h_s",
        "keep_flow_tau_s",
        "keep_pad_release",
        "keep_max_age_s",
        "keep_max_share",
        "keep_timeout_drop",
        "keep_timeout_drop_n",
        "keep_budget",
        "keep_budget_tau_k_s",
        "keep_budget_hold_floor_s",
        "keep_budget_formula",
        "keep_budget_k_cap_share",
        "keep_budget_admit_reserve",
        "keep_policy",
        "home_last_taker",
        "lazy_low",
        "lazy_band",
    ):
        eff[k] = getattr(d, k, None)
    return "[kv-pool directory] effective " + json.dumps(eff, sort_keys=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="kv-pool directory: owners, read counts, versions, ages"
    )
    parser.add_argument(
        "--address-file", default="", help="where the directory's host:port is written"
    )
    parser.add_argument("--host", default="0.0.0.0")  # nosec B104
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument(
        "--fingerprint", default=None, help="the pool's layout fingerprint (default: the first)"
    )
    parser.add_argument(
        "--arenas", default=None, help="JSON {machine: export} known before their movers start"
    )
    parser.add_argument("--options", default=None, help="JSON of directory options (DEFAULTS)")
    parser.add_argument("--debug", action="store_true", help="check the tables after every message")
    parser.add_argument(
        "--record",
        default=os.environ.get("TRTLLM_KV_POOL_DIR_RECORD", "auto"),
        help="write every input (frames, ticks, departures) to this gzip file (env "
        "TRTLLM_KV_POOL_DIR_RECORD; default auto: directory_record.gz beside the address file, "
        "none without one; off or 0: no recording) for --replay",
    )
    parser.add_argument(
        "--record-gib",
        type=float,
        default=float(os.environ.get("TRTLLM_KV_POOL_DIR_RECORD_GIB", "4") or 4),
        help="stop recording past this many GiB written (uncompressed)",
    )
    parser.add_argument(
        "--replay",
        default="",
        help="replay a --record file through a fresh directory and print "
        "its time per input kind (no server); --profile PATH adds cProfile",
    )
    parser.add_argument(
        "--profile", default="", help="with --replay: cProfile statistics to this path"
    )
    args = parser.parse_args(argv)
    if args.replay:
        print(json.dumps(replay(args.replay, args.profile or None), indent=1))
        return 0
    if not args.address_file:
        parser.error("--address-file is required (but with --replay)")
    options = json.loads(args.options) if args.options else {}
    if args.debug:
        options["debug"] = True

    def _env_choice(name: str, allowed: Tuple[str, ...] = ("0", "1")) -> str:
        """An on / off (or few-valued) switch's env value, stripped; "" when unset. A value it does not know stops
        the directory at the start (an unknown value must not run silently off)."""
        v = os.environ.get(name, "").strip()
        if v and v not in allowed:
            parser.error(
                f"{name}={v!r}: one of {', '.join(allowed)} -- an unknown value is refused, not ignored"
            )
        return v

    if _env_choice("TRTLLM_KV_POOL_PULL_NEAR") == "1" and "pull_near" not in options:
        options["pull_near"] = True  # read once at the start
    for key in (
        "demote_small_tokens",
        "demote_small_s",
    ):  # small-end demotion (off unless demote_small_s is set)
        v = os.environ.get(f"TRTLLM_KV_POOL_{key.upper()}", "").strip()
        if v and key not in options:
            options[key] = float(v) if key.endswith("_s") else int(v)
    if _env_choice("TRTLLM_KV_POOL_PULL_PARTS") == "1" and "pull_parts" not in options:
        options["pull_parts"] = (
            True  # item 7: multi-part pulls to movers that say pull_parts (off by default)
        )
    rule = os.environ.get("TRTLLM_KV_POOL_PULL_SOURCE_RULE", "").strip()
    if rule and "pull_source_rule" not in options:
        options["pull_source_rule"] = (
            rule  # room (default) | evict (the old rule: an ablation) | never (no
        )
        #                                     NIC loopback pull), read once
    if _env_choice("TRTLLM_KV_POOL_MOVE_USED_ONLY") == "0" and "move_used_only" not in options:
        options["move_used_only"] = False  # A/B only: moves take the whole grant again (I60's hole)
    if _env_choice("TRTLLM_KV_POOL_KEEP_ON_GEN") == "1" and "keep_on_gen" not in options:
        options["keep_on_gen"] = True  # pull_lazy: held chains in the pool's one LRU
    for env in ("TRTLLM_KV_POOL_GEN_LOW_WATER_GIB", "TRTLLM_KV_POOL_GEN_EARLY_BAND_GIB"):
        if os.environ.get(
            env, ""
        ).strip():  # (a recipe still setting a byte mark must not run silently without it)
            parser.error(
                f"{env} is gone: keep_on_gen's marks are shares of a rank's FA pool now "
                "(TRTLLM_KV_POOL_KEEP_LOW_WATER_SHARE, TRTLLM_KV_POOL_KEEP_EARLY_BAND_SHARE)"
            )
    for key in ("keep_low_water_share", "keep_early_band_share"):
        v = os.environ.get(f"TRTLLM_KV_POOL_{key.upper()}", "").strip()
        if v and key not in options:
            options[key] = float(v)  # keep_on_gen's watermark, shares of the rank's FA pool
    if _env_choice("TRTLLM_KV_POOL_KEEP_FLOW") == "0" and "keep_flow" not in options:
        options["keep_flow"] = False  # the keep's flow balance off: the watermark alone, as before
    if _env_choice("TRTLLM_KV_POOL_KEEP_PAD_RELEASE") == "0" and "keep_pad_release" not in options:
        options["keep_pad_release"] = False  # the pad dummy's backstop off
    age = os.environ.get("TRTLLM_KV_POOL_KEEP_MAX_AGE_S", "").strip()
    if age and "keep_max_age_s" not in options:
        options["keep_max_age_s"] = float(age)  # the keep's age cap (item 11c; 0: none)
    if (
        _env_choice("TRTLLM_KV_POOL_KEEP_TIMEOUT_DROP") == "1"
        and "keep_timeout_drop" not in options
    ):
        # a POLICY change (the module doc): off by default
        options["keep_timeout_drop"] = True
    tn = os.environ.get("TRTLLM_KV_POOL_KEEP_TIMEOUT_DROP_N", "").strip()
    if tn and "keep_timeout_drop_n" not in options:
        options["keep_timeout_drop_n"] = int(tn)
    share = os.environ.get("TRTLLM_KV_POOL_KEEP_MAX_SHARE", "").strip()
    if share and "keep_max_share" not in options:
        options["keep_max_share"] = float(
            share
        )  # the keep's per-rank cap (item 11d: 0.7 of the FA pool; 0: none)
    for key in ("keep_flow_rho", "keep_flow_hyst", "keep_flow_h_s", "keep_flow_tau_s"):
        v = os.environ.get(f"TRTLLM_KV_POOL_{key.upper()}", "").strip()
        if v and key not in options:
            options[key] = float(v)  # the keep's flow balance (0.8, 10 s, 45 s)
    if _env_choice("TRTLLM_KV_POOL_CTX_WRITE_VALVE") == "1" and "ctx_write_valve" not in options:
        options["ctx_write_valve"] = (
            True  # a context rank's writes give up still-landing units for room (I56)
        )
    if _env_choice("TRTLLM_KV_POOL_ALLOC_EXTENTS") == "1" and "alloc_extents" not in options:
        options["alloc_extents"] = (
            True  # a multi-page object's pages carved from whole extents (off: page by page)
        )
    if _env_choice("TRTLLM_KV_POOL_STATS_SLICED") == "1" and "stats_sliced" not in options:
        options["stats_sliced"] = (
            True  # the stats line in parts between inputs (off: at once, as before)
        )
    if _env_choice("TRTLLM_KV_POOL_EARLY_DEMOTE") == "1" and "early_demote" not in options:
        options["early_demote"] = True  # an end readable whole demotes the one it continued (I53)
    early = _env_choice("TRTLLM_KV_POOL_EARLY_SUPERSEDE", ("0", "1", "handoff"))
    if (
        early in ("1", "handoff") and "early_supersede" not in options
    ):  # an end readable whole (1) or registered at
        options["early_supersede"] = (
            True if early == "1" else "handoff"
        )  # its hand-off supersedes the one it
        #                                                                    continued (its loss: counted)
    anchor = _env_choice("TRTLLM_KV_POOL_KEEP_ANCHOR")
    if anchor in ("0", "1") and "keep_anchor" not in options:
        options["keep_anchor"] = (
            anchor == "1"
        )  # first prompts' ends kept as LRU ends, apart from keep_superseded
    inner = os.environ.get("TRTLLM_KV_POOL_EVICT_INNER", "").strip()
    if inner and "evict_inner" not in options:
        # an inner end's window evicted alone, by its own use (age) or value
        options["evict_inner"] = inner
    if _env_choice("TRTLLM_KV_POOL_EVICT_STRANDED") == "0" and "evict_stranded" not in options:
        options["evict_stranded"] = (
            False  # only leaves are the LRU's (stranded ends stay until the end below goes)
        )
    if (
        _env_choice("TRTLLM_KV_POOL_PULL_PLAN_ON_TICK") == "1"
        and "pull_plan_on_tick" not in options
    ):
        options["pull_plan_on_tick"] = (
            True  # pulls planned at the tick alone: landings and the rest ask for one
        )
    if _env_choice("TRTLLM_KV_POOL_KEEP_SUPERSEDED") == "1" and "keep_superseded" not in options:
        options["keep_superseded"] = (
            True  # a superseded end stays as the first eviction (forks served)
        )
    if _env_choice("TRTLLM_KV_POOL_NO_END_WHY") == "1" and "no_end_why" not in options:
        options["no_end_why"] = (
            True  # a lookup says why rows past its resume point have no end there
        )
    if _env_choice("TRTLLM_KV_POOL_MOVE_BRIDGE") == "1" and "move_bridge" not in options:
        options["move_bridge"] = (
            True  # a taken chain readable from its old rank until the new copy is
        )
    if _env_choice("TRTLLM_KV_POOL_EGRESS_BOOK") == "0" and "egress_book" not in options:
        options["egress_book"] = False  # off: a gen read past its rank's egress is answered wait
    if (
        os.environ.get("TRTLLM_KV_POOL_LANDING_CAP_SHARE", "").strip()
        and "landing_cap_share" not in options
    ):
        options["landing_cap_share"] = float(
            os.environ["TRTLLM_KV_POOL_LANDING_CAP_SHARE"]
        )  # e.g. 0.03
    if (
        _env_choice("TRTLLM_KV_POOL_PULL_URGENT_FIRST") == "1"
        and "pull_urgent_first" not in options
    ):
        options["pull_urgent_first"] = (
            True  # a low water's pulls before the early band's, which use leftover egress
        )
    if _env_choice("TRTLLM_KV_POOL_KEEP_BUDGET") == "1" and "keep_budget" not in options:
        options["keep_budget"] = True  # one dirty-byte budget per gen rank (off by default)
    formula = os.environ.get("TRTLLM_KV_POOL_KEEP_BUDGET_FORMULA", "").strip()
    if formula and "keep_budget_formula" not in options:
        options["keep_budget_formula"] = int(
            formula
        )  # 2: Q dirty only, K capped, no clean bytes in B (default 1)
    if (
        _env_choice("TRTLLM_KV_POOL_KEEP_BUDGET_ADMIT_RESERVE") == "1"
        and "keep_budget_admit_reserve" not in options
    ):
        options["keep_budget_admit_reserve"] = (
            True  # B less the largest hand-off + the low water (default off)
        )
    for key in (
        "lazy_low",
        "lazy_band",
    ):  # pull_lazy's share marks (0.10 / 0.10)
        v = os.environ.get(f"TRTLLM_KV_POOL_{key.upper()}", "").strip()
        if v and key not in options:
            options[key] = float(v)
    policy = os.environ.get("TRTLLM_KV_POOL_KEEP_POLICY", "").strip()
    if policy and "keep_policy" not in options:
        options["keep_policy"] = (
            policy  # watermark: the share marks alone decide what a gen rank keeps
        )
    if _env_choice("TRTLLM_KV_POOL_HOME_LAST_TAKER") == "1" and "home_last_taker" not in options:
        options["home_last_taker"] = True  # no inclusive bind or hand-off for a budget or a score
    kcap = os.environ.get("TRTLLM_KV_POOL_KEEP_BUDGET_K_CAP_SHARE", "").strip()
    if kcap and "keep_budget_k_cap_share" not in options:
        options["keep_budget_k_cap_share"] = float(
            kcap
        )  # formula 2's cap on K, a share of the FA pool (0.5)
    for key in ("keep_budget_tau_k_s", "keep_budget_hold_floor_s"):
        v = os.environ.get(f"TRTLLM_KV_POOL_{key.upper()}", "").strip()
        if v and key not in options:
            options[key] = float(v)
    if _env_choice("TRTLLM_KV_POOL_HOLD_COMMITTED") == "1" and "hold_committed" not in options:
        options["hold_committed"] = True  # a bind's valve by what is committed too
    if _env_choice("TRTLLM_KV_POOL_HOLD_VALVE") == "0" and "hold_valve" not in options:
        options["hold_valve"] = False  # the hold valve off (pull mode: on by default)
    if (
        _env_choice("TRTLLM_KV_POOL_HOLD_BIND_PER_RANK") == "1"
        and "hold_bind_per_rank" not in options
    ):
        options["hold_bind_per_rank"] = (
            True  # a bind's valve by each rank's own budget (no rank has room)
        )
    if _env_choice("TRTLLM_KV_POOL_GEN_MOVE") == "0" and "gen_move" not in options:
        options["gen_move"] = False  # gen moves off (pull mode: on by default)
    fixed = os.environ.get("TRTLLM_KV_POOL_PULL_GIBPS_FIXED", "").strip()
    if fixed and "pull_gibps_fixed" not in options:
        options["pull_gibps_fixed"] = float(
            fixed
        )  # P fixed, GiB/s per gen GPU (pull modes; e.g. 4)
    inflight = os.environ.get("TRTLLM_KV_POOL_PULL_INFLIGHT_GIB", "").strip()
    if inflight and "pull_inflight_bytes" not in options:
        options["pull_inflight_bytes"] = int(
            float(inflight) * (1 << 30)
        )  # per destination machine (E: 2)
    recheck = os.environ.get("TRTLLM_KV_POOL_LAZY_RECHECK_S", "").strip()
    if recheck and "lazy_recheck_s" not in options:
        options["lazy_recheck_s"] = float(
            recheck
        )  # pull_lazy: a held chain's safety ask this often (E: 60)
    cap = os.environ.get("TRTLLM_KV_POOL_ARENA_CAP_GIB", "").strip()
    if cap and "arena_cap_gib" not in options:
        options["arena_cap_gib"] = float(
            cap
        )  # for memory pressure tests: each host arena at most this many GiB
    if _env_choice("TRTLLM_KV_POOL_DEVICE_FA") == "1" and "device_fa" not in options:
        options["device_fa"] = True  # device arenas, read once at the start
    writeback = os.environ.get(
        "TRTLLM_KV_POOL_GEN_WRITEBACK", ""
    ).strip()  # mover.GEN_WRITEBACK_ENV, the same
    if writeback and "gen_writeback" not in options:  # switch on every machine
        options["gen_writeback"] = writeback  # d2h | pull (M1b) | pull_lazy, read once at the start
    if (
        "load_is_move" not in options
    ):  # M4: kv_pool.LOAD_IS_MOVE_ENV, the same switch on the context ranks
        options["load_is_move"] = _env_choice("TRTLLM_KV_POOL_LOAD_IS_MOVE") == "1"
    if _env_choice("TRTLLM_KV_POOL_VICTIM") == "1" and "victim" not in options:  # victim.VICTIM_ENV
        options["victim"] = True
    arenas = None
    if args.arenas:
        with open(args.arenas) as f:
            arenas = json.load(f)
    directory = Directory(args.fingerprint, arenas=arenas, **options)
    if args.record.strip().lower() in ("off", "0", "none", "no"):
        args.record = ""
    elif (
        args.record.strip().lower() == "auto"
    ):  # every run records, beside its address file (none without one)
        args.record = (
            os.path.join(os.path.dirname(os.path.abspath(args.address_file)), "directory_record.gz")
            if args.address_file
            else ""
        )
    record = (
        _Recorder(
            args.record,
            {
                "fingerprint": args.fingerprint,
                "arenas": arenas,
                "options": options,
                "code": code_digest(),
            },
            int(args.record_gib * (1 << 30)),
        )
        if args.record
        else None
    )
    server = DirectoryServer(
        directory,
        args.host,
        args.port,
        args.address_file,
        record=record,
        freeze_s=2.0,
        priority_inputs=_env_choice("TRTLLM_KV_POOL_DIR_PRIORITY") == "1",
        bulk_age_s=float(os.environ.get("TRTLLM_KV_POOL_DIR_BULK_AGE_S", "") or 0.05),
        judge_queued=_env_choice("TRTLLM_KV_POOL_DIR_JUDGE_QUEUED") == "1",
        batch_frames=_env_choice("TRTLLM_KV_POOL_DIR_BATCH_FRAMES") == "1",
    )
    # The collector's policy: rare young passes (a full pass over the tables cost 4-6 ms at a 130-segment request
    # load, one message in ten), what exists by now frozen out of every pass and what survives every 2 s after it
    # (the server's freeze_s), every pause timed (the stats line's gc).
    gc_probe()

    def _term(
        signum, frame
    ):  # (the job's end: the last line, its full-table audit, still goes out)
        raise KeyboardInterrupt

    import signal

    signal.signal(signal.SIGTERM, _term)
    server.log(effective_line(directory))
    server.log(
        f"[kv-pool directory] serving at {server.address} (address file {args.address_file})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        last = directory.stats_line(full=True)
        if last is not None:  # (None: it raised -- said and counted)
            server.log(last)
        if record is not None:
            record.close()
            server.log(f"[kv-pool directory] recorded {record.counts} to {args.record}")
        server.flush_log()
    return 0


if __name__ == "__main__":
    sys.exit(main())
