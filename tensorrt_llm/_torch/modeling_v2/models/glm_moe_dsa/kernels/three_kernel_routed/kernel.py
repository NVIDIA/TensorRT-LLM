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
"""GLM-5.2 routed experts of one TP rank for up to 8 rows in one CuTe DSL kernel (Blackwell
family, tcgen05 block-scaled NVFP4 x NVFP4): the K2 kernel of the three-kernel MoE block. The
shapes (hidden 6144, 256 intermediate columns a rank, 256 local experts, 8 ids a token) are
constructor arguments.

    routed_out[t, :] = sum over the experts e picked by token t of
                       a2[e] * w[t, e] * (W2_e . nvfp4(u * g * sigmoid(g))),
                       g = a1g[e] * (gate_e . x[t]), u = a1u[e] * (up_e . x[t])

(the staircase's ``output1_scale_gate_scalar``, ``output1_scale_scalar`` and
``output2_scale_scalar``: a1u = a1g * g2 carries the global scale g2 of FC2's input, and
``global_sf`` below is 1 unless the caller keeps a scale of its own out of a1u).

Data path (FP32 unless noted):

* Operands. The weights are MMA operand A (128 rows per tile), the tokens operand B (N = 8, 16 or
  32 columns), a product is 128 x N x 256 in four tcgen05 instructions of K = 64. Both operands are
  packed E2M1 in shared memory (16 KB of weights, N * 128 bytes of tokens per stage) with E4M3
  block scales of 16 elements (2 KB per operand and stage, 128x4 atoms of four scales).
* FC1. ``w3_w1_weight`` [L, 2 I, H / 2] holds, in every 128-row block, four groups of
  [16 gate rows, 16 up rows]: intermediate column j has its gate row at
  (j // 64) * 128 + 32 * ((j % 64) // 16) + j % 16 and its up row 16 rows behind it. An epilogue
  warp reads 32 accumulator rows: lanes 0-15 hold the gate rows and lanes 16-31 the up rows of
  the same 16 intermediate columns, which are one NVFP4 scale block.
  g = a1g[e] * acc[gate], u = a1u[e] * acc[up], h = (g * sigmoid(g)) * u (SwiGLU).
* Requantization. FC2 adds every expert of a hidden tile into one accumulator, so everything
  that depends on the (expert, token) pair is folded into the activation before it is
  quantized: v = c * h with c = (alpha2[e] / a2max) * (w[t, e] / wref[t]) * B. a2max is the
  largest alpha2 of the rank's experts; wref[t] is the largest |w| of token t among its experts
  on this rank (``fold_wref``; 1 without it); B = 2^k is the boost (``boost_log2`` = k). A pair
  the token did not select has w = 0 and gives zeros. Per block of 16:
  amax = max |v|, sf = e4m3((amax * (1 / 6)) * global_sf),
  scale = min(rcp(f32(sf)) * global_sf, FLT_MAX), q = e2m1(v * scale), both conversions rounded
  to nearest and saturating (a scale beyond 448 is stored as 448 and its block's codes clip at
  6), so that q * f32(sf) ~= global_sf * v.
  Where the scales land. A pair's block scales are c times those of its unweighted activations
  global_sf * h. An E4M3 scale is normal from 2^-6 to 448, subnormal (fewer mantissa bits)
  below 2^-6, and 0 below 2^-10: such a block is stored as zeros. c <= B, with c = B for a
  token's heaviest pair on an expert whose alpha2 is a2max. Without ``fold_wref`` every pair
  sits below its unweighted scale by its routing weight.
  SwiGLU has no bound, so no boost is safe whatever the data: k is the caller's
  (``boost_log2``, 0 without one), and the caller's a1u places h inside E4M3's range (the
  staircase's g2 does). The first CTA stores the k of a call in word 1 of its line of call
  counters.
* FC2. ``w2_weight`` [L, H, I / 2] has the hidden channels as rows in their natural order.
  acc2[channel] = sum over the active experts of W2_e . (q * sf). The accumulator's columns are
  tokens, so what was taken out per token is put back exactly: the output row of token t is
  ((a2max / B) * wref[t]) * acc2, rounded once to BF16 (round to nearest even, -0.0 stored as
  +0.0), or FP32.

Scheduling:

* Grid: 2-CTA clusters, one CTA per SM. A cluster owns whole tiles (host table, see
  assign_table): FC1 tiles (expert, 128 rows; KT k-tile units) and one part of an FC2 hidden
  tile (128 hidden rows; units (expert, k-tile)). Each CTA takes half of the cluster's FC1 tiles
  whole; an odd last FC1 tile and the FC2 part are split in halves between the two CTAs, and the
  non-owner's FP32 partial goes to the owner through distributed shared memory (asynchronous
  stores tracked by an mbarrier). CTA 0 owns the split FC1 tile, CTA 1 the FC2 part.
  With few active experts (an FC2 hidden tile of at most 2 * stages units) the last HT clusters
  own one hidden tile each; with more, every cluster takes a part of hidden tile (cluster % HT)
  and the cluster holding the last part gathers the others from global memory
  (generation-tagged words).
* Warps per CTA: four epilogue warps per eight token columns of the bucket up to 16 columns
  (an epilogue warp reads 32 accumulator rows of eight columns; at 16 tokens warps w and w + 4
  share the rows, so that a thread's work per tile is that of the eight-token bucket). The
  32-column bucket keeps those eight warps and runs a tile's epilogue in two passes (columns
  0-15, then 16-31): 16 warps would be 896 threads, which leaves a thread 72 registers, and an
  FC2 unit's poll of the FC1 flags has a lane for four tiles times eight warps. The accumulator
  goes back to its MMA warp, the half to the peer CTA counts as sent or received and the FC1
  flags are stamped behind the second pass; the peer-half buffer has a place per pass. One sync warp
  (readiness, routing, work split); one weight issuer; one activation warp per shared-memory
  stage; NM MMA warps (MMA warp m consumes units m,
  m + NM, ... into its own accumulators, which the epilogue adds in warp order; NM divides the
  stage count so that a stage always has the same consumer).
* Readiness. ids: "launch" (readable when the kernel launches), "wait" (after
  griddepcontrol.wait) or "flag" (a word in global memory equals this call's tag). x: "none" (no
  PDL), "wait" or "flag". Routing and every weight load that fits the stages run as soon as the
  ids are readable; x, x_sf, the workspace and the output are touched only after the activations
  are ready.
  Hand-overs straight from the head kernel (with ``packed_ids``, ``idf`` and
  ``xh``), for a kernel whose CTAs are resident while the head kernel still runs:
  ``ids_packed``: there is no ready word for the routing. The sync warp polls one word per
  [token, k] (id in bits 0-9, the weight's BF16 bits in 10-25, the call's tag in 26-31) until
  every word carries the tag; the first round is requested with the warp's first instructions,
  so that a CTA that starts behind the ids has them when its set-up is done. The first epilogue
  warp takes the routing weights from those words.
  ``w_late`` (with ``ids_packed``): the id words carry no weights, so the routing and every
  weight load start from the ids alone; the words with the weights (id, weight bits, tag) stand
  where the plain ids would (``ids_ptr``), and the first epilogue warp polls them, all in one
  round, where it builds the pairs' factors (FC1's epilogue needs them, nothing before it).
  Nothing polls them where the call has no active expert on this rank.
  ``x_words``: the activations are ready when each of ``x_count`` words (a launch argument, up
  to 32, a lane of the sync warp each) holds the tag: one word per writer, each stored behind
  that writer's data and fence, and nobody collects them.
  ``x_pieces`` = R (with ``ids_packed``; the head's ``xq`` with NVFP4): the activations are
  taken where the R ranks' head kernels store them, as their pieces of the exchange rows
  ([T, H] places of two bytes; ``x_ptr`` points at them). A rank's H / R elements of a token
  are GPR = H / (16 R) groups of 16, and a group is two 8-byte words, 16 bytes a group from
  the start of the rank's place: group G of a row (rank G // GPR, its group G % GPR) stands at
  byte 16 G + (G // GPR) * (H / R) of the row's 2 H. A word holds eight E2M1 codes (bits 0-31,
  the first lowest; the group's first eight in its first word), the group's E4M3 scale (32-39,
  in both words) and the call's tag (40-63), which is the ids' tag. There is no x word, no
  load of x by TMA and no copy of its scales. The activation gate opens with the ids: a call's
  ids are stored by its own head kernel behind that kernel's dependency wait, which is what
  the x word stood for (every earlier user of the workspace and of the output has ended).
  The activation warp of an FC1 unit polls the 32 words per token of its k-tile (16 groups,
  of different ranks), 16 bytes a load, lanes 0-15 the groups of one token and lanes 16-31
  those of the next, until every word of every token below T carries the tag. Then it stores
  the codes into the stage's token operand where the TMA load would put them (8 bytes a group,
  at their swizzled address) and the scales into the stage's scale atoms, the rows of the
  tokens in [T, TE) as zeros, makes them visible to the tensor core and arrives at the stage's
  barrier. A word is stored whole: a poll sees it as this call stored it or as an earlier call
  left it, and the tag tells which; a group or a row seen half stored is polled again.
  What the words guarantee (``xq``): every rank stores every word of the
  call's tokens in every call and nothing empties them, so a CTA that starts late finds them.
  Every FC1 unit polls its words, the CTA's last one too, so the rows stand as stored until
  this kernel has ended: the head kernels of the next call store behind it.
  A word of token t stands until the next call with more than t tokens, and a call's tag
  differs from the tag of every earlier call whose words still stand in its tokens' rows (a
  tag per layer, different for layers that follow each other and for the last and the first).
  16 rows after calls of 8: tokens 8 to 15 carry the tag of the last call with more than 8
  rows, the last layer's. 8 rows after calls of 16: nothing of tokens 8 to 15 is looked at.
  Rows no call has stored hold 0x80000000 words (or zeros), which carry no tag from 1 to 63.
  Nothing of the rows is polled where the CTA has no FC1 unit: a call that routes no token to
  this rank needs no words in the rows and waits for none.
  ``x_hint`` (off by default): before it opens the gate, the sync warp polls a few words of
  the rows until they carry the tag, so that the stagers start behind them and their first
  round of polls mostly succeeds (a stager still checks every word it takes). 1: a lane per
  rank and one word a lane, of the last group of the rank's piece, of the first token and of
  the last. 2: a word of the first and of the last group of every rank's piece of every
  token. A CTA with half an FC1 tile only looks at the ranks of its k-tiles. On a B200, this
  kernel alone behind a kernel that stores the rows' words 0 to 16 us behind the ids, a
  launch of 16 rows is up to 0.9 us (hint 1) or 1.3 us (hint 2) longer than with the stagers'
  own polls from the gate on: the hint's round is in the way when the words are there, and
  the stagers' loads, issued later, wait behind more of the queued weight loads.
* Polls of global memory. Every wait for another kernel's or another CTA's stores is a poll in
  rounds (every load of a round in flight, one check, a warp vote; the L2 serves the loads):
  the id words (sync warp: 128 / 256 loads of 4 bytes a round at 8 / 16 rows), the words with
  the weights (first epilogue warp, as many), the x words of an FC1 unit (its activation warp:
  128 / 256 loads of 16 bytes a round, up to a warp per stage at once), the FC1 flags of an FC2
  unit (its activation warp, 32 loads), the other parts of a hidden tile (every epilogue
  thread of the gathering CTA, 8 loads per other part) and the tag words of the other forms.
  A round that finds a word missing is followed at once by the next. Options that thin the
  polls out, for a GPU where the polls of a die's CTAs land on the L2 through which the
  writers of those words store (none changes a result bit):
  ``poll_gap_ns`` = n: behind a round that found a word missing, the warp issues no memory
  access for at least n ns. It sleeps (``nanosleep`` for what is left, until ``%globaltimer``,
  which steps by 32 ns, says that n ns have passed): a sleeping warp takes no instruction slots
  from its SM's other warps, which a loop on the timer alone does (B200: a working warp beside
  9 / 19 such warps is 1.1 / 1.5 times slower; beside sleeping ones 1.02 / 1.08 times at 500
  ns). A vain round is then n + 0.3 us long instead of 0.16 us. ``poll_gap_at`` (default 63:
  every poll) is the mask of the polls that pause: 1 the id words, 2 the words with the
  weights, 4 the x words (and ``x_hint``'s), 8 the FC1 flags, 16 the other parts, 32 the x
  gate's words.
  ``w_poll`` (with ``w_late``): the first epilogue warp polls the words with the weights only
  when the operands of the CTA's first unit are there. The stage-0 activation warp arrives at
  a barrier of its own, once a launch: when it has that unit's x words (``x_pieces``), has
  passed the x gate (the forms that load x by TMA), or has seen that unit's FC1 flags (a CTA
  whose first unit is an FC2 unit). The factors are first read by the CTA's first epilogue, at
  least half an FC1 tile of products later, and by then the words are usually stored: one
  round. A CTA without a unit neither waits nor polls. The wait cannot hang: the barrier
  completes once and stays complete, the warp waits only in a CTA with a unit, which is where
  the stage-0 warp reaches its first unit, and what that warp waits for in front (the x words
  or the x gate; other CTAs' FC1 results, whose epilogues wait for their own CTAs' first FC1
  units) never waits for this CTA's factors.
  ``ids_one`` (with ``ids_packed``): only the first CTA of a cluster polls the id words. The
  second one issues no load until the first arrives at a barrier in the second's shared
  memory (once a launch, behind the first's poll, which ends when the ids are stored as
  before; both CTAs of a cluster exist from the cluster's start to its end); then it loads the
  words and checks every tag as any poller does, polling on if one were not there.
* Routing (sync warp): a byte per local expert in shared memory, gathered into a bitmap and
  expanded into the sorted list of active experts. The work split is the host table's row of
  (cluster, active-expert count).
* Implicit form: every active expert times every token column of the bucket.
* FC1's epilogue: two tokens a round, one per half-warp (the lower half holds a token's gate
  rows, the upper its up rows, and each takes the other operand from the lane 16 away), with
  the arithmetic per element of one token per round.
* FC1 -> FC2 (through global memory, the consumers are other clusters): an epilogue warp stores
  its 16 columns of each of its tokens as 8 bytes of codes and one scale byte (the scales in
  the 128x4 layout of a [128, I] operand per active expert), fences once after its CTA's last
  FC1 tile and stamps one flag per (tile, epilogue warp) with the call's generation; an FC2
  unit TMA-loads its activation k-tile and its scales when the flags of its four FC1 tiles
  carry the generation. The generation is a per-CTA call counter in the workspace: no per-call
  reset.
  ``act_words``: no fence, no flags and no load of the activations by TMA. An epilogue warp
  stores a block of 16 columns of a token as two 8-byte words in one 16-byte store, into
  ``act_ptr`` as [active expert][token][I / 16 blocks][2 words]: eight codes (bits 0-31, the
  first lowest; the block's first eight in its first word), the block's scale (32-39, in both
  words) and the call's tag (40-63). An FC2 unit's activation warp takes its k-tile's 16 blocks
  of every token of the bucket as the head kernels' words are taken (``x_pieces``): it polls,
  lane l the block l % 16 of token 2 i + l // 16 in round i, until every word carries the tag,
  and stages codes and scales where the TMA loads would put them. While the words are not
  there it polls one pair a lane (of the last token of the bucket's lower and of its upper
  half, which every epilogue warp stores last), as light as the poll of flags; what it stages
  is what the full poll has checked. A tile's results are thus visible to FC2 as soon as its
  stores have landed, whatever else its CTA still has to do. The results are those of the
  flags, bit for bit.
  Why a word cannot be taken for another call's. A word is stored whole, so a poll sees it as
  this call stored it or as an earlier call left it. The words of slot e (the e-th active
  expert) are stored by every call with more than e active experts, all tokens of the bucket,
  and read only by such a call, behind its own stores. The tag is 1 + (c mod 2^23), c the
  count of the calls that store words on this workspace (word 2 of a CTA's counter line, which
  only these calls advance, every CTA of the grid by one a call: the calls with flags on the
  same workspace do not move it). Tag 0 is no call's: zeros (a fresh workspace, an emptied
  slot) are never valid. A stale word of slot e could only be taken by the call that is 2^23
  calls younger, so no word may grow that old: every call empties one slot it does not use,
  slot v = c mod WSLOT (WSLOT the power of two from NACT_MAX on, at most 256) when v is not
  below its active experts (the sync warp of the grid's first CTA, behind the activation gate,
  16 bytes of zeros a store). Slot v is neither written nor read by that call, and its stores
  are complete when the kernel ends, which is before any later call touches the workspace
  (the gate). So within any WSLOT consecutive calls a slot is rewritten or emptied: a word
  that still carries a tag is younger than WSLOT calls, and its tag differs from the call's.
  The host sees which form the last call left (word 3 of the first CTA's counter line holds
  the generation of the last call that stored words): see op.py.
* The work dealt in expert order (``fc_stride``, where every cluster holds a part of a hidden
  tile; see assign_table). With runs of consecutive tiles every FC2 unit needs some cluster's
  last FC1 tile, so no FC2 unit can start before FC1 ends everywhere, and the last part of a
  hidden tile holds late units only. Dealt in rounds, a CTA's first tiles are the first
  experts' and its last tile one of the last experts'. The highest clusters, which start last
  behind a kernel that still holds their SMs, hold the very last experts' tiles: no unit but
  those experts' waits for them. Of a hidden tile's units the gathering part keeps the last
  ones (the last experts'), and the publishing parts' CTAs take the others in expert order:
  when its own FC1 units are done a publishing CTA runs the units whose activations are
  there, and its part is published before the last experts' tiles are done, so that a tile's
  last unit has only the gathering CTA's own epilogue behind it. (Dealing every unit to every
  part puts the hop from a publisher to the gatherer behind the last unit of every tile: on
  a B200 that was 0.5 to 0.9 us more than runs at 8 rows.)
  The deal needs every cluster of the grid resident before any CTA can end: every publishing
  CTA then waits for tiles of every cluster. With runs the first parts' clusters need only
  each other, end and make room, which is how a grid that the device cannot host at once
  still returns (in two waves); with the deal such a launch does not return (B200, 150 CTAs
  on 148 SMs). op.py refuses the option on a grid above what the device hosts at once.
  With flags (no ``act_words``) an epilogue warp then fences and stamps the flags of
  its tiles behind a tile whenever the next tile's accumulators are not all complete (it
  would wait anyway), and behind its last FC1 tile. Another split, so the sums round
  differently: another FC1 tile of a cluster is the one whose halves the two CTAs add (a
  whole tile's sum is the same wherever it stands in a CTA's sequence), and a part of a
  hidden tile sums other units.
* A hidden tile's parts. A cluster's CTA 0 hands its half of the part to CTA 1 through
  distributed shared memory; CTA 1 publishes the part (one tagged word per row and token) or,
  on the gathering cluster, polls the other parts' words and adds them in part order.
  ``pub_wide``: the words stand per publishing CTA and row, a thread's token columns in a
  row: 32 bytes a store and a load instead of 8 (a quarter of the stores a publisher has to
  get out and of the loads a round of the gather's poll takes). ``pub_halves`` (with it):
  both CTAs of a publishing cluster publish their own halves, without the hand-over, and the
  gathering CTA adds a part's two halves as its owner would (the owner's plus its peer's)
  before it adds the parts. Neither changes a result bit.
* FC2 on its own clusters (``fc2_own``, with ``fc_stride`` and ``late_clusters`` >= the hidden
  tiles; see assign_table). The clusters without FC1 tiles hold the hidden tiles' parts (one
  part a tile with as many late clusters as hidden tiles: nothing is published or gathered),
  their two CTAs taking a part's units alternately in expert order; the clusters with FC1
  tiles hold no FC2 unit and end with FC1. FC1 is dealt in expert order, so an FC2 cluster
  runs an expert's units while later experts' tiles are computed. With the tagged words or
  with flags. Another split: the sums round differently.
* The x cache (``x_cache``, with ``x_pieces``). At the start the stagers take every k-tile of x
  once from the exchange rows' words (stager p the k-tiles p, p + S, ...; polled and checked
  as a unit's words are) into shared memory (t_epi * hidden / 2 bytes of codes as a stage
  holds them, t_epi * hidden / 16 scale bytes), each k-tile behind a barrier of its own; an FC1
  unit's stager then copies its k-tile from there. Without it every FC1 unit polls its
  k-tile's words again: 8 KB of thread loads a unit at 32 tokens. The same bits.
  ``x_cache=2``: the cache only where its bytes cost no stage (a 32-column bucket: sm_107).
  ``x_early`` (with the cache): the stagers start on the k-tiles while the CTA still waits for
  its ids (stager p: k-tiles p, p + S, ...). A k-tile is polled on its last token's words
  first, then whole, until every word carries the tag or the ids are there; a k-tile that is
  whole by then is marked, and the fills behind the ids take only the unmarked ones.
* Output: row t goes to out + t * out_stride elements; BF16 is stored 8 bytes (4 hidden rows) at
  a time, every word exactly once per call with its final value (zeros included when the rank
  has no active expert). Bit-reproducible: the summation order is fixed by the stage count, the
  MMA warps and the work split.

Not in this kernel (the K2 kernel has them): the token buckets 1, 2 and 4 with their
hand-staged operands and pushed hand-over, the gathered form, replicated expert groups,
unit-major weights, column shards (intermediate sizes that 256 does not divide), the balanced
strided split and the prefetch of a following kernel's weights.

Options: ``act_sf`` (the activations' scales are copied to shared memory once and staged from
there per FC1 unit, instead of from the MMA warp's registers), ``stages`` / ``n_mma`` (the
shared-memory stages and MMA warps; 0: as many stages as ``smem_bytes`` holds, and three MMA
warps where three divides the stage count, else one), ``w_evict`` (L2 policy of the weight
loads: 1 evict first, 2 evict last, 0 none), ``ceil`` = 1 / 2 / 3 (measurement only, no output:
the weight loads alone / with the activation operands' loads / with the products),
``die_major`` (the four weight tensors hold die-major bytes: [2 L, rows / 2, cols], slot e the
first half of expert e's rows (FC1: its first RT / 2 tiles; FC2: hidden tiles 0 .. HT / 2 - 1),
slot L + e the second half, each half of the tensor homed on one die of a two-die GPU. Only the
tile index of the weight loads changes; the work split does not look at the dies, and the
results are bitwise those of the plain layout), ``fold_wref`` (the per-token reference weight
of the requantization, see above: it costs the first epilogue warp one warp reduction and one
multiplication per token and a division per routing slot while it builds the pairs' factors
and the tokens' output factors, which the output rows read from shared memory),
``epi_warps`` = 4 (four epilogue warps that take every token column of the bucket, at 8 and 16
tokens; default: four per eight columns, eight at 32 tokens), ``epi_pair`` = 0 (FC1's epilogue
one token a round on the lower half-warp), ``gather_last`` = 0 (the cluster holding a hidden
tile's first part gathers the
others), ``xfer_bulk`` = 1 (a half goes to the peer CTA in one bulk copy per epilogue warp out
of the CTA's own exchange buffer instead of asynchronous stores from every thread; B200: no
gain); none of these four changes a result bit. ``late_clusters`` = L (the last L clusters of
the grid take no FC1 tile where every cluster holds a part of a hidden tile: for clusters that
become resident late; another work split, so the sums round differently from L = 0).
``x_hint`` = 1 / 2 (with ``x_pieces``: the sync warp's hint poll of the rows in front of the
stagers; the same bits). ``poll_gap_ns`` / ``poll_gap_at`` / ``w_poll`` / ``ids_one``: fewer
and later polls (see above; the same bits). ``act_words`` (FC1's results as tagged words that
FC2's activation warps poll; the same bits), ``fc_stride`` (the work dealt in expert order;
another split), ``pub_wide`` / ``pub_halves`` (a hidden tile's parts in wide stores, both
halves published; the same bits), ``prof_tail`` (with the stamps: those of the chain behind
FC2). The op (op.py) launches with ``act_sf``, 8 stages
and 2 MMA warps, ``fold_wref`` and the bound as the boost. With ``x_pieces`` the scales come
with the codes and ``act_sf`` only keeps its place in the stage count, so the sums are those
of the setting.

Device dependence. ``smem_bytes`` is the shared memory a CTA may use (the op passes the
launching device's; it bounds the stage count) and ``num_sms`` / ``grid_ctas`` give the grid.
The grid should not exceed the 2-CTA clusters the device hosts at once (one CTA per SM as long
as two CTAs' shared memory does not fit an SM): a cluster that cannot start with the others
starts when CTAs of this kernel leave, and the FC2 units that need its FC1 results and the part
that gathers its part of a hidden tile wait for it, so the kernel takes a second wave (B200,
8 tokens, 30 active experts: 27 us with up to 148 CTAs, 44 us with 150).

Workspace contract (see op.py): persistent, no per-call reset, shared by all layers on one
stream; not safe for two concurrent calls on different streams.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64
from cutlass.experimental import primitives as prims

from . import ptx

LOG2E = 1.4426950408889634
FLT_MAX = 3.4028234663852886e38
SMEM_BYTES = 232448  # shared memory per CTA on sm_100 / sm_103; the default of ``smem_bytes``
PROF_SLOTS = 40
IDS_LAUNCH, IDS_WAIT, IDS_FLAG, IDS_PACK = 0, 1, 2, 3
X_NONE, X_WAIT, X_FLAG = 0, 1, 2
SF_VEC = 16  # elements per NVFP4 scale
SF_ATOM = 512  # bytes of a 128x4 scale atom: 128 rows x 4 scales (64 elements)
# x_early: the pause behind a round on the exchange rows that found a word missing
X_EARLY_GAP_NS = 200
BOOST_LOG2_MAX = 30  # the largest boost exponent the kernel takes


def _sel(c, a, b):
    return Int32(cutlass.select_(c, Int32(a), Int32(b)))


def _pre_st(v, as_byte):
    """A prefix count to store: Int32, or its low byte."""
    return Int32(v).to(cutlass.Uint8) if as_byte else v


def _pre_rd(t, i, as_byte):
    """A prefix count as Int32 (the table holds Int32, or bytes for more than 16 bitmap words)."""
    return (Int32(t[i]) & 0xFF) if as_byte else t[i]


def _ctz(m):
    """Index of the lowest set bit of m (32 when m is zero)."""
    return cute.arch.popc((m & (Int32(0) - m)) - 1)


def _sw128(addr):
    """Shared address of a byte of a 128-byte-swizzled operand, from its unswizzled address: the
    swizzle XORs bits [7, 10) of the absolute address into bits [4, 7) (a row of 128 bytes
    keeps its place, and its 16-byte pieces are permuted by the row's index in the address)."""
    return addr ^ (((addr >> 7) & 7) << 4)


def _dm_tile(e, r, per, n_local):
    """The 128-row tile of die-major weights that holds tile ``r`` (of ``per``) of local expert
    ``e``.

    Die-major bytes are [2 L, rows / 2, cols] (L = ``n_local``): slot e holds the first half of
    expert e's rows, slot L + e the second half. Tile r < per / 2 is tile r of slot e, tile
    r >= per / 2 is tile r - per / 2 of slot L + e; with per / 2 tiles a slot, that is tile
    (e + L * d) * (per / 2) + r - d * (per / 2) of the whole tensor, d = (r >= per / 2)."""
    half = per // 2
    return e * half + r + _sel(r >= half, (n_local - 1) * half, 0)


def _stride_tile(t0, t_mul, t_kx, pos):
    """The FC1 tile of a cluster's round ``pos`` (see assign_table, ``stride``): t0 + t_mul * pos,
    or the cluster's tile of the short round (``t_kx``, -1 without one) as its round 0. Without
    the strided deal (t_mul = 1, t_kx = -1): the tile t0 + pos."""
    return _sel((pos == 0) & (t_kx >= 0), t_kx, t0 + t_mul * pos)


def _gather_round(r_gp, pub2_base, cj, c2, row, tb, gen32, dims, halves, gather_last):
    """One round of the gathering CTA's poll with ``pub_wide``: the words of the other parts of
    its hidden tile, four a load, every load in flight before any word is used. Part kk's sum of
    token column n goes to ``r_gp[kk * TW + n]`` (with ``halves`` the owner CTA's half plus its
    peer's, as the owner adds them; 0 for a part the tile does not have). Returns whether a word
    of this thread did not carry the generation (1) or all did (0)."""
    N, TW, HT, MAXP = dims
    NH = 2 if halves else 1
    # (more than 32 words a thread do not fit its registers beside the rest: the owners' halves
    # of every part first, then their peers')
    steps = [range(NH)] if MAXP * NH * TW <= 32 else [[hh] for hh in range(NH)]
    miss = Int32(0)
    for step in steps:
        words = []
        for kk in range(MAXP):
            # (the kk-th of the other parts: in front of this one, or behind it; this cluster's
            # own line where the tile has no such part: any readable words)
            g_cl = (cj - (c2 - 1 - kk) * HT) if gather_last else (cj + (kk + 1) * HT)
            g_cl = _sel(kk + 1 < c2, g_cl, cj)
            for hh in step:
                pw = pub2_base + Int64(((2 * g_cl + 1 - hh) * 128 + row) * N + tb) * 8
                for n4 in range(TW // 4):
                    words += ptx.ld_relaxed_gpu_x4(pw + Int64(n4 * 32))
        for kk in range(MAXP):
            has = kk + 1 < c2
            for n in range(TW):
                for i, hh in enumerate(step):
                    w = words[(kk * len(step) + i) * TW + n]
                    miss = miss | _sel(has & (Int32(w >> Int64(32)) != gen32), 1, 0)
                    v = Float32(
                        cutlass.select_(
                            has, ptx.i32_as_f32(Int32(w & Int64(0xFFFFFFFF))), Float32(0.0)
                        )
                    )
                    # (a part: its owner's half, plus its peer's)
                    r_gp[kk * TW + n] = v if hh == 0 else r_gp[kk * TW + n] + v
    return miss


def assign_table(nact_max, NC, HT, RT, KT, KT2, S, late=0, stride=0, own=0):
    """The work split, per (active experts, cluster): [FC1 tiles, first FC1 tile, FC2 units,
    first FC2 unit, hidden tile, part index of the hidden tile, parts of the hidden tile, 0].
    Computed on the host, read by every warp with one load.

    FC1 tile t is (expert t // RT, 128-row tile t % RT); a cluster's two CTAs take KT / 2 k-tile
    units each. An FC2 unit r of a hidden tile is (expert r // KT2, k-tile r % KT2).
    * Up to 2 * S units an FC2 hidden tile fits one cluster's stages: the last HT clusters
      ("hosts") own one hidden tile each, and the other clusters get q0 = (a host's FC2 units)
      // KT FC1 tiles before the hosts get any; the rest goes round-robin over all clusters.
    * Beyond that every cluster takes a part of hidden tile (cluster % HT) after an even share
      of the FC1 tiles; the cluster holding one of a tile's parts gathers the others from global
      memory. With ``late`` the last ``late`` clusters take no FC1 tile there: a cluster that
      becomes resident behind the others (on SMs the kernel in front holds longest) then has
      until FC1 is done everywhere, when its part of a hidden tile can start at the earliest.
      ``stride`` (there too): the work is dealt, not cut into runs. The FC1 tiles are rounds
      over the NCF clusters with FC1 tiles, tile ``extra`` + i * NCF + cj being cluster cj's
      tile of full round i; the ``extra`` tiles that make no full round are the FIRST tiles (the
      first experts'), one each for clusters below the highest quarter (which start last behind
      a kernel that still holds their SMs: nothing but the last experts' units should wait for
      them), first those whose hidden tile has the most parts (they hold the smallest parts of
      FC2), lowest index first. A cluster's rounds go to its CTAs in turn
      (round i to CTA i % 2; an odd last round is the split tile). So every cluster's last tile
      is one of the last NCF tiles, the highest clusters hold the very last experts' tiles, and
      no FC2 unit but the last experts' needs them. Of a hidden tile's units the last part (the
      one that gathers) keeps its run, the last units: units ((parts - 1) * units) // parts on,
      split between its CTAs as without ``stride``. The units in front of them are dealt to the
      2 * (parts - 1) CTAs of the publishing parts: unit u goes to CTA slot u % (2 * (parts -
      1)), the slots of a cluster's CTA 0 and CTA 1 being its part index and its part index +
      parts - 1. So a publishing CTA runs its units in expert order and needs none of the last
      experts' tiles, which only the gathering part waits for (nothing a tile's last unit has
      to wait for stands behind a published part). The row holds [FC1 tiles, base (the tile of
      the cluster's round i is base + i * NCF), FC2 units, the cluster's tile of the short round
      as its round 0 (or -1), hidden tile, part index, parts, 0]."""
    import numpy as np

    NN = NC - HT
    tab = np.zeros((nact_max + 1, NC, 8), dtype=np.int32)
    for nact in range(1, nact_max + 1):
        n_t1 = nact * RT
        K2 = nact * KT2
        if K2 > 2 * S and stride:
            n_fc1 = NC - late
            base, extra = divmod(n_t1, n_fc1)
            parts = [(NC - (cj % HT) + HT - 1) // HT for cj in range(NC)]
            if own:
                # ``own`` (the kernel's ``fc2_own``): FC2 on the clusters without FC1 tiles only. The
                # parts of a hidden tile are the late clusters HT apart (one part a tile with
                # late = HT: no part is published or gathered); a cluster with FC1 tiles holds no
                # FC2 unit. FC1 is dealt in expert order, so the late clusters run an expert's
                # units while the others compute the later experts' tiles.
                assert late >= HT
                parts = [
                    len([c for c in range(n_fc1, NC) if c % HT == cj % HT]) if cj >= n_fc1 else 1
                    for cj in range(NC)
                ]
            # (who takes a tile of the short round: not the highest quarter of the clusters, then
            # the clusters with the smaller parts of FC2, then the lowest index)
            short = sorted(
                sorted(range(n_fc1), key=lambda cj: (4 * cj >= 3 * n_fc1, -parts[cj], cj))[:extra]
            )
            first = {cj: k for k, cj in enumerate(short)}
            for cj in range(NC):
                ht, kpart, c2 = cj % HT, cj // HT, parts[cj]
                if own:
                    kpart = (cj - n_fc1) // HT if cj >= n_fc1 else 0
                # (the gathering part's run, or the units of a publishing cluster's two CTAs:
                # slots kpart and kpart + c2 - 1 of the 2 * (c2 - 1) that share the units in
                # front of that run)
                lo = ((c2 - 1) * K2) // c2
                units = K2 - lo
                if kpart < c2 - 1:
                    units = sum(
                        -(-(lo - s) // (2 * (c2 - 1))) for s in (kpart, kpart + c2 - 1) if lo > s
                    )
                if own and cj < n_fc1:
                    units = 0
                if cj >= n_fc1:
                    tab[nact, cj] = (0, n_t1, units, -1, ht, kpart, c2, 0)
                elif cj in first:
                    tab[nact, cj] = (
                        base + 1,
                        extra + cj - n_fc1,
                        units,
                        first[cj],
                        ht,
                        kpart,
                        c2,
                        0,
                    )
                else:
                    tab[nact, cj] = (base, extra + cj, units, -1, ht, kpart, c2, 0)
            continue
        if K2 > 2 * S:
            # (``late``: the last clusters take no FC1 tile, only their part of a hidden tile)
            n_fc1 = NC - late
            base, extra = divmod(n_t1, n_fc1)
            for cj in range(n_fc1, NC):
                ht, kpart = cj % HT, cj // HT
                c2 = (NC - ht + HT - 1) // HT
                lo, hi = (kpart * K2) // c2, ((kpart + 1) * K2) // c2
                tab[nact, cj] = (0, n_t1, hi - lo, lo, ht, kpart, c2, 0)
            for cj in range(n_fc1):
                ht, kpart = cj % HT, cj // HT
                c2 = (NC - ht + HT - 1) // HT
                lo, hi = (kpart * K2) // c2, ((kpart + 1) * K2) // c2
                tab[nact, cj] = (
                    base + (1 if cj < extra else 0),
                    cj * base + min(cj, extra),
                    hi - lo,
                    lo,
                    ht,
                    kpart,
                    c2,
                    0,
                )
            continue
        q0 = K2 // KT
        if n_t1 <= NN * q0:
            base, extra = divmod(n_t1, NN)
            for cj in range(NN):
                tab[nact, cj, :2] = (base + (1 if cj < extra else 0), cj * base + min(cj, extra))
        else:
            rb, re = divmod(n_t1 - NN * q0, NC)
            for cj in range(NC):
                if cj < NN:
                    tab[nact, cj, :2] = (
                        q0 + rb + (1 if cj < re else 0),
                        cj * (q0 + rb) + min(cj, re),
                    )
                else:
                    tab[nact, cj, :2] = (
                        rb + (1 if cj < re else 0),
                        NN * (q0 + rb) + min(NN, re) + (cj - NN) * rb + max(0, min(cj, re) - NN),
                    )
        for cj in range(NN, NC):
            tab[nact, cj, 2:7] = (K2, 0, cj - NN, 0, 1)
    # Cluster-major: a cluster's rows (one per active-expert count) are contiguous.
    return np.ascontiguousarray(tab.transpose(1, 0, 2))


class SmallMoeNvfp4Kernel:
    def __init__(
        self,
        n_local,
        n_tile=8,
        t_epi=8,
        out_fp32=False,
        num_sms=148,
        grid_ctas=0,
        hidden=6144,
        inter=256,
        topk=8,
        pdl=True,
        prof=False,
        bk=256,
        stages=0,
        hoist=True,
        ids_flag=False,
        x_flag=False,
        flag_fence=True,
        n_mma=0,
        prefetch=1,
        xpf=0,
        xpf_ctas=0,
        trig_late=0,
        red_out=0,
        fc2_delay_ns=1600,
        preload_tab=True,
        ceil=0,
        act_sf=False,
        w_evict=0,
        route_by_word=None,
        smem_bytes=0,
        fold_wref=False,
        die_major=False,
        gather_last=None,
        xfer_bulk=False,
        epi_pair=True,
        epi_warps=0,
        ids_packed=False,
        w_late=False,
        x_words=False,
        late_clusters=0,
        x_pieces=0,
        x_hint=0,
        poll_gap_ns=0,
        poll_gap_at=63,
        w_poll=0,
        ids_one=0,
        act_words=0,
        act_t=0,
        act_hint=1,
        fc_stride=0,
        prof_tail=0,
        pub_wide=0,
        pub_halves=0,
        fc2_own=0,
        x_cache=0,
        x_early=0,
    ):
        # (the token buckets 8, 16 and 32: every token column of the bucket is computed)
        assert n_tile in (8, 16, 32) and t_epi == n_tile
        assert hidden % bk == 0 and bk % 128 == 0 and hidden % 128 == 0
        # (FC1 has 2 * inter rows in 128-row tiles; FC2's k-tiles are whole)
        assert (2 * inter) % 128 == 0 and inter % bk == 0
        # (one lane per 32-expert word of the routing bitmap)
        assert n_local <= 1024 and t_epi * topk <= 32 * 16 and topk <= 32
        self.EL = n_local
        self.N = n_tile
        self.TE = t_epi
        self.OUT_F32 = out_fp32
        self.BK = bk
        self.H = hidden
        self.I = inter
        self.TOPK = topk
        self.R1 = 2 * inter
        self.RT = self.R1 // 128  # FC1 tiles per expert
        self.KT = hidden // bk  # FC1 k-tiles
        self.KH = self.KT // 2  # FC1 units of one tile per CTA
        self.HT = hidden // 128  # FC2 hidden tiles
        self.KT2 = inter // bk  # FC2 k-tiles per expert
        # Die-major expert weights: the four weight tensors hold the bytes of [2 L, rows / 2, cols]
        # (see _dm_tile). Only the weight loads' tile index differs; the work split, the sums and
        # the results are those of the plain layout.
        self.die_major = bool(die_major)
        assert not self.die_major or (self.RT % 2 == 0 and self.HT % 2 == 0)
        # The sorted expert list from the routing bitmap. Word by word: one round per bitmap word,
        # lane l taking bit l of the word. By lane: lane w expands its own word, one round per
        # expert of the fullest word; taken when no word holds more than ``route_by_word``
        # experts (the rounds are unrolled), word by word otherwise. Default: 12 from 17 bitmap
        # words on, never below (0).
        self.RW_MAX = (
            (12 if (n_local + 31) // 32 > 16 else 0)
            if route_by_word is None
            else int(route_by_word)
        )
        assert 0 <= self.RW_MAX <= 32
        self.TPK = 2 * bk // 128  # FC1 tiles that produce one FC2 k-tile of activations
        self.CPK = bk // (4 * SF_VEC)  # scale atoms (4 scales = 64 elements) per k-tile
        self.WPT = hidden // (4 * SF_VEC)  # x-scale words (4 scales) per token
        self.NCH = inter // (4 * SF_VEC)  # scale atoms per expert of FC2's activation operand
        self.NACT_MAX = min(n_local, t_epi * topk)
        self.G = (grid_ctas if grid_ctas > 0 else num_sms) & ~1
        self.NC = self.G // 2
        self.NW = (n_local + 31) // 32
        self.BMW = max(16, self.NW)  # words of the routing bitmap and of its prefix counts
        # More than 16 words: the prefix counts are bytes (the count in front of a word that
        # holds an active expert is below 256).
        self.PRE8 = self.NW > 16
        self.BM_EXTRA = (4 * (self.BMW - 16) + self.BMW - 64) if self.PRE8 else 0
        self.NI = max(1, (t_epi * topk + 31) // 32)
        self.NSF = (t_epi * self.WPT + 31) // 32
        assert self.KT % 2 == 0 and self.NC > self.HT
        self.MAXP = max(1, (self.NC + self.HT - 1) // self.HT - 1)  # other parts of a hidden tile
        # Which part of a hidden tile gathers the others: the last one (the clusters start in
        # order and the last experts' FC1 tiles are the last clusters', so it is mostly the part
        # that is done last and finds the others' words), or the first.
        self.gather_last = True if gather_last is None else bool(gather_last)
        # A half handed to the peer CTA: four tokens per asynchronous store from every thread, or
        # one bulk copy per epilogue warp from this CTA's exchange buffer.
        self.xfer_bulk = bool(xfer_bulk)
        # FC1's epilogue computes two tokens per round, one per half-warp (else one, on the
        # lower half-warp).
        self.epi_pair = bool(epi_pair)
        # Epilogue warps: four per eight token columns of the bucket up to 16 columns (warps w
        # and w + 4 read the same 32 accumulator rows, eight columns each), or four that take
        # every column. Never more than eight: 16 warps would be 896 threads a CTA, which leaves
        # a thread 72 registers (the 16-column epilogue needs 92), and an FC2 unit's poll of the
        # FC1 flags has a lane for four tiles times eight warps. The 32-column bucket keeps the
        # eight warps of the 16-column one and runs a tile's epilogue in NPASS = 2 passes: warps
        # w and w + 4 take columns 0-7 and 8-15 in the first pass, 16-23 and 24-31 in the second.
        self.EW = int(epi_warps) if epi_warps else min(8, 4 * (t_epi // 8))
        assert self.EW in (4, 8) and (t_epi <= 16 or self.EW == 8)
        self.NPASS = 2 if t_epi == 32 else 1
        # (options that were not carried over to the two passes: the bulk copy of a half and the
        # wide words of the parts)
        assert self.NPASS == 1 or not (xfer_bulk or pub_wide or pub_halves), (
            "the 32-column bucket has no xfer_bulk / pub_wide / pub_halves"
        )
        # An activation warp's lane takes t_epi / 2 pairs of words of a unit (x_pieces, act_words):
        # all at once up to 16 columns, in PH = 2 rounds of 8 pairs at 32 (16 pairs are more
        # words than a thread has registers for).
        self.PH = 2 if t_epi == 32 else 1
        self.TW = t_epi // (self.EW // 4) // self.NPASS  # token columns of an epilogue warp a pass
        # A part's published words per CTA and row (32 bytes a store and a load), and both CTAs
        # of a publishing cluster publishing their own halves (see the module docstring).
        self.pub_wide = bool(pub_wide) or bool(pub_halves)
        assert not self.pub_wide or self.TW % 4 == 0
        # (the halves of three other parts of 16 token rows are more words than a thread of the
        # 16-row bucket has registers for: the hand-over stays there)
        self.pub_halves = bool(pub_halves) and not (self.MAXP >= 3 and t_epi > 8)
        self.mma_tiler = (128, n_tile, bk)
        self.epi_threads = 32 * self.EW
        self.pdl = pdl
        self.ids_mode = IDS_FLAG if ids_flag else (IDS_WAIT if (pdl and not hoist) else IDS_LAUNCH)
        if ids_packed:
            # The routing arrives as one word per [token, k]: the id (bits 0-9), the weight's BF16
            # bits (10-25) and the call's tag (26-31); the words themselves are polled.
            assert ids_flag and n_local <= 1024
            self.ids_mode = IDS_PACK
        # (with ids_packed) the id words carry no weights: the words with the weights stand where
        # the plain ids would, and the first epilogue warp polls them.
        self.w_late = bool(w_late)
        assert not self.w_late or ids_packed
        self.x_mode = X_FLAG if x_flag else (X_WAIT if pdl else X_NONE)
        # The activations are ready when each of ``x_words`` words (a launch argument) holds the
        # tag, instead of one word.
        self.x_words = bool(x_words)
        assert not self.x_words or x_flag
        # Clusters at the end of the grid without FC1 tiles (see assign_table).
        self.LATE = int(late_clusters)
        assert 0 <= self.LATE < self.NC - self.HT
        # The work dealt to the CTAs in expert order instead of cut into runs, where every
        # cluster holds a part of a hidden tile (see assign_table and the module docstring).
        self.fc_stride = bool(fc_stride)
        # FC2 on the clusters without FC1 tiles only (see assign_table and the module docstring).
        self.fc2_own = bool(fc2_own)
        assert not self.fc2_own or (self.fc_stride and self.LATE >= self.HT)
        self.NCF = self.NC - self.LATE  # clusters with FC1 tiles
        # (the last part of a hidden tile gathers and holds the last units; up to four parts)
        assert not self.fc_stride or (
            (gather_last is None or gather_last) and (self.NC + self.HT - 1) // self.HT <= 4
        )
        self.prof = prof
        # (with prof) stamps of the chain behind FC2's last product: slot 35 the accumulators of
        # the CTA's part of a hidden tile read, 36 its half handed to the peer CTA (CTA 0) or the
        # peer's half received (CTA 1), 37 the part published or the other parts gathered; 20 / 21
        # the last FC1 product / FC2's products done of the MMA warps behind the first (6 / 10
        # are the first's), 22 the first FC1 tile's results stored (7: the last's), 23 the rounds
        # of the gather's poll (a count; with pub_wide). Slots 20-29 then hold no "unit landed".
        self.prof_tail = bool(prof_tail) and bool(prof)
        # Ceiling variants (measurement only, no output): 1 = the weight loads alone, a stage
        # released as soon as its unit has landed and the activations are ready; 2 = the same
        # plus the activation operand's TMA loads of every unit (x for FC1, the workspace rows
        # for FC2, no wait for FC1's results); 3 = 2 plus the products (scale copies, MMAs,
        # accumulators handed to epilogue warps that do not read them).
        self.ceil = ceil
        # The activations as the pieces of ``x_pieces`` ranks in the head kernels' exchange rows
        # (see the module docstring): GPR groups of 16 elements a rank and token, two 8-byte
        # words a group; GPK groups a k-tile, a lane of half a warp each.
        self.x_pieces = int(x_pieces)
        self.GPR = hidden // SF_VEC // self.x_pieces if self.x_pieces else 0
        self.GPK = bk // SF_VEC
        if self.x_pieces:
            assert ids_packed and x_flag and not x_words and ceil == 0
            assert self.x_pieces <= 32 and hidden == SF_VEC * self.GPR * self.x_pieces
            assert self.GPK == 16 and t_epi % 2 == 0
        # (with x_pieces) the sync warp's hint poll of the rows in front of the stagers: 1 = a
        # word per rank of the first and of the last token, 2 = two words per rank of every
        # token, 0 = none
        self.x_hint = int(x_hint) if self.x_pieces else 0
        # ``x_cache`` (with x_pieces): every k-tile of x is taken from the exchange rows' words
        # once per CTA (the stagers, k-tile by k-tile, at the start) into
        # shared memory: its codes as the 8 bytes a (token, group) has in a stage, its scale
        # bytes beside. An FC1 unit's stager then copies its k-tile from there instead of polling
        # the words again for every unit.
        self.x_cache = bool(x_cache) and bool(self.x_pieces)
        # (2: only where the cache's bytes cost no stage, decided with the stage count below)
        x_cache_auto = int(x_cache) == 2
        # ``x_early`` (with the cache): the stagers take the cache's k-tiles while the CTA waits
        # for its ids, as far as the words are there by then (see the module docstring).
        self.x_early = bool(x_early)
        assert self.x_hint in (0, 1, 2)
        # Fewer and later polls of global memory (see the module docstring). A pause of that
        # many nanoseconds between two rounds of a poll that found a word missing (0: none; the
        # sleep instruction takes up to a millisecond).
        self.poll_gap_ns = int(poll_gap_ns)
        assert 0 <= self.poll_gap_ns <= 1000000 and 0 <= int(poll_gap_at) < 64
        # Which polls pause (``poll_gap_at``, a mask): 1 the id words, 2 the words with the
        # weights, 4 the x words, 8 the FC1 flags, 16 the other parts of a hidden tile, 32 the
        # x gate's words.
        gap_at = int(poll_gap_at) if self.poll_gap_ns else 0
        self.gap_ids, self.gap_w, self.gap_x = gap_at & 1, gap_at & 2, gap_at & 4
        self.gap_flags, self.gap_parts, self.gap_gate = gap_at & 8, gap_at & 16, gap_at & 32
        self.GAP_X_NS = self.poll_gap_ns if self.gap_x else 0
        # (with w_late) the words with the weights are polled when the operands of the CTA's
        # first unit are there, not when the routing is done.
        self.w_poll = bool(w_poll) and self.w_late and ceil == 0
        # (with ids_packed) only the first CTA of a cluster polls the id words; it wakes the
        # second one, which then reads them.
        self.ids_one = bool(ids_one) and self.ids_mode == IDS_PACK
        # The ids' barrier and behind it ids_one's, then w_poll's.
        self.IDS_BARS = 1 + int(self.ids_one) + int(self.w_poll)
        # FC1's results as tagged words that FC2's activation warps poll and stage (see the module
        # docstring): no fence, no flags, no load of the activations by TMA. A (slot, token) row
        # is I / 16 groups of two 8-byte words; WSLOT is the power of two of the slot that a call
        # empties when it does not use it.
        self.act_words = bool(act_words)
        # ``act_t`` = B (with ``act_words`` and ``epi_pair``; the op passes B = pow2ceil(T)): only the call's T
        # tokens are computed and stored by FC1's epilogue, and FC2's activation warps poll and stage the first
        # B tokens' words only (a token from T on takes the last token's words), in ceil(B / 2) pair rounds.
        # The other columns of the FC2 operand keep whatever a stage held: columns of an MMA are independent,
        # and no output row from T on is stored.
        self.act_t = int(act_t)
        assert not self.act_t or (self.act_words and self.epi_pair and self.act_t <= t_epi)
        assert not self.act_t or t_epi == 8
        # ``act_hint`` = 0 (with ``act_t``): with one pair a lane (B <= 2) FC2's activation warps start their full
        # poll at once instead of a round behind the light poll of the last tokens (the full poll is as light).
        self.act_hint = int(act_hint)
        self.APR = (
            (t_epi // 2) if not self.act_t else max(1, (self.act_t + 1) // 2)
        )  # FC2's pair rounds
        self.WROW = inter
        self.WSLOT = 1
        while self.WSLOT < self.NACT_MAX:
            self.WSLOT *= 2
        if self.act_words:
            assert self.epi_pair and ceil == 0 and bk // SF_VEC == 16 and t_epi % 2 == 0
        self.flag_fence = flag_fence
        self.prefetch = prefetch
        # ``xpf``: 1 = sync warp prefetches ``xpf_ptr`` by 128-byte lines before polling; 2 = TMA warp 0
        # of the first ``xpf_ctas`` (or all) CTAs issues 16-byte bulk L2 prefetches of ``xpf_ptr`` and
        # ``xpf2_ptr`` right at kernel entry.
        assert int(xpf) in (0, 1, 2)
        self.xpf = int(xpf)
        self.XPF_CTAS = int(xpf_ctas)
        # ``trig_late``: where a CTA releases the kernel behind (PDL): 0 at its start, 3 once its last FC1 product is
        # committed, 1 once its last unit (FC2) is, 2 not at all (when it ends), so that a kernel behind does not hold
        # SMs a kernel beside this one needs.
        assert trig_late in (0, 1, 2, 3)
        self.trig_late = int(trig_late)
        # ``red_out`` (FP32 output only): 1 = every part of an FC2 hidden tile writes its sum, with the
        # token's factor, directly into the output in L2 (plain ``st.global.f32`` when this cluster is
        # the sole owner ``c2 == 1``, ``red.global.add.f32`` otherwise), instead of publishing it to
        # the gathering part. The output must hold zeros before the call.
        assert int(red_out) in (0, 1)
        self.RED_OUT = int(red_out)
        assert not self.RED_OUT or self.OUT_F32, "red_out needs the FP32 output"
        self.fc2_delay_ns = fc2_delay_ns
        # The activations' scales are copied into shared memory once and an FC1 unit's words are
        # staged from there, instead of by the MMA warp from registers in a loop over all
        # tokens' words for every unit it consumes.
        self.act_sf = bool(act_sf)
        # The requantization's per-token reference weight: a pair's factor is its routing weight
        # over the largest of its token on this rank, and FC2's epilogue multiplies it back.
        self.fold_wref = bool(fold_wref)
        # The weight loads' L2 cache policy (the 64-bit policy words of
        # ``createpolicy.fractional.L2`` at 1.0: evict first, evict last), 0 for none.
        self.W_POLICY = {0: 0, 1: 0x12F0000000000000, 2: 0x14F0000000000000}[int(w_evict)]
        self.sf_dtype = cutlass.Float8E4M3FN
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        # A stage: 128 x bk weights and n_tile x bk tokens (packed E2M1), and for each operand
        # the scales of 128 rows (the token side is padded to 128 rows).
        self.A_BYTES = 128 * bk // 2
        self.B_BYTES = n_tile * bk // 2
        self.SF_BYTES = 128 * bk // SF_VEC
        stage_bytes = self.A_BYTES + self.B_BYTES + 2 * self.SF_BYTES
        # Per active expert: its local index, its two FC1 scales and alpha2 / a2max, and its
        # routing weights (the pairs' factors, in whole rounds of 256).
        self.WTAB = (self.NACT_MAX * t_epi + 255) // 256 * 256
        tables = 4 * self.NACT_MAX * 4 + self.WTAB * 4 + t_epi * 4
        if self.act_sf:
            tables += t_epi * self.WPT * 4 + 16
        if self.x_pieces:
            # The stagers take the scales with the codes: no copy of the scales. (The tables keep
            # the copy's bytes: the stage count, which fixes the order of the sums, is the same
            # with and without the pieces.)
            self.act_sf = False
        # This cluster's row of the work-split table for every active-expert count, read into
        # shared memory while the kernel waits for the ids (when it is small enough).
        self.PRELOAD = preload_tab and (self.NACT_MAX + 1) * 32 <= 4352
        self.NTAB = (self.NACT_MAX + 1) if self.PRELOAD else 1
        fixed = (
            1024
            + tables
            + 128 * t_epi * 4
            + 640
            + 128 * self.NI
            + 32
            + 32 * self.NTAB
            + 64
            + 32 * self.NW
            + self.BM_EXTRA
        )
        # The shared memory a CTA may use (0: an sm_100 device's).
        self.SMEM = int(smem_bytes) if smem_bytes > 0 else SMEM_BYTES

        def stages_in(room):
            count = room // stage_bytes
            count = min(stages, count) if stages > 0 else count
            # (a device whose shared memory does not hold the stages asked for: the largest
            # count the MMA warps divide; a 32-column bucket has 6 on sm_100, 8 on sm_107)
            return count - count % n_mma if n_mma > 0 else count

        # (the x cache: codes and scale bytes of every k-tile, a barrier per k-tile; with
        # x_early a mark per k-tile, the stop word and the stagers' barrier)
        cache = (hidden // bk) * t_epi * (bk // 2 + bk // SF_VEC) + 8 * (hidden // bk) + 64
        cache += 4 * (hidden // bk) + 32 if self.x_early else 0
        if self.x_cache and x_cache_auto:
            if stages_in(self.SMEM - fixed - cache) < stages_in(self.SMEM - fixed):
                self.x_cache = False
        self.x_early = self.x_early and self.x_cache
        if self.x_cache:
            fixed += cache
        self.STAGES = stages_in(self.SMEM - fixed)
        assert self.STAGES >= 2
        self.stage_bytes = stage_bytes
        # MMA warp m consumes units m, m + NM, ...; a stage must always be consumed by the same
        # MMA warp (a warp that waits for a stage's next fill before the previous one completed
        # passes the parity wait at once), so NM divides the stage count.
        self.NM = n_mma if n_mma > 0 else (3 if self.STAGES % 3 == 0 else 1)
        assert self.STAGES % self.NM == 0 and self.NM <= self.KH
        # TMEM per MMA warp: two accumulators of n_tile columns, and the two operands' scales of
        # one stage (four 128x4 atoms of four columns each).
        self.SF_COLS = 4 * self.CPK
        cols = self.NM * (2 * n_tile + 2 * self.SF_COLS)
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        assert self.tmem_cols <= 512
        # Warps: the epilogue warps, the sync warp (ready words, routing), the weight issuer, one
        # activation warp per stage, the MMA warps.
        self.sync_warp = self.EW
        self.iss_warp = self.EW + 1
        self.tma_warp0 = self.EW + 2
        self.mma_warp0 = self.EW + 2 + self.STAGES
        self.threads = 32 * (self.EW + 2 + self.STAGES + self.NM)
        assert self.threads <= 1024

    # ----------------------------------------------------------------------------------------
    def _check_host(self, storage_bytes):
        """The layouts give the byte counts the stage size was derived from, and the shared
        storage with the stages (four operand buffers aligned to 128 bytes) fits an SM."""
        assert self.w_bytes == self.A_BYTES + self.SF_BYTES, self.w_bytes
        assert self.b_bytes == self.B_BYTES, self.b_bytes
        assert self.sfb_bytes == self.SF_BYTES, self.sfb_bytes
        self.smem_used = storage_bytes + self.STAGES * self.stage_bytes + 4 * 128
        if self.x_cache:
            # (codes and scale bytes of every k-tile of x, their barriers, alignment)
            self.smem_used += (
                self.KT * self.TE * (self.BK // 2 + self.BK // SF_VEC) + 8 * self.KT + 32
            )
            if self.x_early:
                self.smem_used += 4 * self.KT + 32
        assert self.smem_used <= self.SMEM, (storage_bytes, self.STAGES, self.stage_bytes)

    def _check_tmem(self, acc_cols, sfa_cols, sfb_cols):
        """The TMEM columns of the accumulators and of one MMA warp's scales are what the
        allocation was sized for."""
        self.tmem_layout = (acc_cols, sfa_cols, sfb_cols)
        if all(isinstance(c, int) for c in self.tmem_layout):
            assert acc_cols == 2 * self.NM * self.N, self.tmem_layout
            assert sfa_cols + sfb_cols <= 2 * self.SF_COLS, self.tmem_layout

    def _w_policy(self):
        """The weight loads' L2 cache policy as keyword arguments of ``cute.copy``."""
        return {"cache_policy": Int64(self.W_POLICY)} if self.W_POLICY else {}

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w1sf_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        xsf_ptr: cute.Pointer,
        ids_ptr: cute.Pointer,
        wts_ptr: cute.Pointer,
        a1_ptr: cute.Pointer,
        a2_ptr: cute.Pointer,
        gsf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2sf_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        act_ptr: cute.Pointer,
        actsf_ptr: cute.Pointer,
        flag_ptr: cute.Pointer,
        cnt_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        idsf_ptr: cute.Pointer,
        xf_ptr: cute.Pointer,
        pub2_ptr: cute.Pointer,
        tab_ptr: cute.Pointer,
        T: Int32,
        lo: Int32,
        ids_tag: Int32,
        x_tag: Int32,
        out_stride: Int32,
        a2max: Float32,
        boost_log2: Int32,
        x_count: Int32,
        xpf_ptr: cute.Pointer,
        xpf_lines: Int32,
        xpf2_ptr: cute.Pointer,
        xpf2_lines: Int32,
        stream,
    ):
        # Global operands as (rows, K, batch) tensors of E2M1 elements, K-major.
        M = self.EL * self.R1
        a_t = cute.make_tensor(
            w1_ptr, cute.make_layout((M, self.H, 1), stride=(self.H, 1, M * self.H))
        )
        sfa_t = cute.make_tensor(
            w1sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_t.shape, SF_VEC)
        )
        b_t = cute.make_tensor(
            x_ptr, cute.make_layout((T, self.H, 1), stride=(self.H, 1, self.H * T))
        )
        M2 = self.EL * self.H
        a2_t = cute.make_tensor(
            w2_ptr, cute.make_layout((M2, self.I, 1), stride=(self.I, 1, M2 * self.I))
        )
        sfa2_t = cute.make_tensor(
            w2sf_ptr, blockscaled_utils.tile_atom_to_shape_SF((M2, self.I, 1), SF_VEC)
        )
        # FC2's activation operand: the workspace rows [active expert][token][I] and their scales
        # as the 128x4 atoms of a [128, I] operand per active expert.
        LA = self.NACT_MAX
        b2_t = cute.make_tensor(
            cute.recast_ptr(act_ptr, dtype=self.b_dtype),
            cute.make_layout((self.N, self.I, LA), stride=(self.I, 1, self.N * self.I)),
        )
        sfb2_t = cute.make_tensor(
            cute.recast_ptr(actsf_ptr, dtype=self.sf_dtype),
            blockscaled_utils.tile_atom_to_shape_SF((128, self.I, LA), SF_VEC),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (128, self.N),
        )
        # (the epilogue warps' eight or all token columns of an accumulator)
        tiled_mma_epi = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (128, self.TW),
        )
        # (only for the TMA atom of FC2's activation scales: a scale box of 128 padded rows)
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (128, 128),
        )
        a_sl = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, self.STAGES)
        b_sl = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, self.STAGES)
        sfa_sl = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.STAGES
        )
        sfb_sl = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.STAGES
        )
        cl_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        a_s0 = cute.slice_(a_sl, (None, None, None, 0))
        b_s0 = cute.slice_(b_sl, (None, None, None, 0))
        sfa_s0 = cute.slice_(sfa_sl, (None, None, None, 0))
        sfb_s0 = cute.slice_(sfb_sl, (None, None, None, 0))
        op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a, tma_a_t = cute.nvgpu.make_tiled_tma_atom_A(
            op, a_t, a_s0, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_b, tma_b_t = cute.nvgpu.make_tiled_tma_atom_B(
            op, b_t, b_s0, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_sfa, tma_sfa_t = cute.nvgpu.make_tiled_tma_atom_A(
            op, sfa_t, sfa_s0, self.mma_tiler, tiled_mma, cl_vmnk.shape, internal_type=cutlass.Int16
        )
        tma_a2, tma_a2_t = cute.nvgpu.make_tiled_tma_atom_A(
            op, a2_t, a_s0, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_sfa2, tma_sfa2_t = cute.nvgpu.make_tiled_tma_atom_A(
            op,
            sfa2_t,
            sfa_s0,
            self.mma_tiler,
            tiled_mma,
            cl_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_b2, tma_b2_t = cute.nvgpu.make_tiled_tma_atom_B(
            op, b2_t, b_s0, self.mma_tiler, tiled_mma, cl_vmnk.shape
        )
        tma_sfb2, tma_sfb2_t = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            sfb2_t,
            sfb_s0,
            (128, 128, self.BK),
            tiled_mma_sfb,
            cl_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        # Bytes a stage's barrier expects: the weights with their scales (issuer), the tokens
        # (FC1; their scales are staged by hand) or the tokens with their scales (FC2).
        w_bytes = cute.size_in_bytes(self.a_dtype, a_s0) + cute.size_in_bytes(self.sf_dtype, sfa_s0)
        b_bytes = cute.size_in_bytes(self.b_dtype, b_s0)
        sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_s0)
        self.w_bytes = w_bytes
        self.b_bytes = b_bytes
        self.sfb_bytes = sfb_bytes
        nt = self.NACT_MAX

        @cute.struct
        class SharedStorage:
            f_mbar: cute.struct.MemRange[cutlass.Int64, self.STAGES]
            e_mbar: cute.struct.MemRange[cutlass.Int64, self.STAGES]
            af_mbar: cute.struct.MemRange[cutlass.Int64, self.NM * 2]
            ae_mbar: cute.struct.MemRange[cutlass.Int64, self.NM * 2]
            xf_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            xe_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            ids_mbar: cute.struct.MemRange[cutlass.Int64, self.IDS_BARS]
            x_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            gen_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            done_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            xsf_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            xsf: cute.struct.MemRange[cutlass.Int32, (self.TE * self.WPT) if self.act_sf else 1]
            sgen: cute.struct.MemRange[cutlass.Int64, 2 if self.act_words else 1]
            sids: cute.struct.MemRange[cutlass.Int32, 32 * self.NI]
            srow: cute.struct.MemRange[cutlass.Int32, 8]
            stab: cute.struct.MemRange[cutlass.Int32, 8 * self.NTAB]
            emap: cute.struct.MemRange[cutlass.Int64, 4 * self.NW]
            tmem_hold: cutlass.Int32
            bitmap: cute.struct.MemRange[cutlass.Int32, self.BMW]
            prefix: cute.struct.MemRange[cutlass.Uint8 if self.PRE8 else cutlass.Int32, self.BMW]
            elist: cute.struct.MemRange[cutlass.Int32, nt]
            ea1: cute.struct.MemRange[cutlass.Float32, nt]
            ea1u: cute.struct.MemRange[cutlass.Float32, nt]
            ea2: cute.struct.MemRange[cutlass.Float32, nt]
            wtab: cute.struct.MemRange[cutlass.Float32, self.WTAB]
            wref: cute.struct.MemRange[cutlass.Float32, self.TE if self.fold_wref else 1]
            fac: cute.struct.MemRange[cutlass.Float32, self.TE]
            xbuf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 128 * self.TE], 16]

        self.shared_storage = SharedStorage
        self._check_host(SharedStorage.size_in_bytes())
        # The kernel's pointer to the activations' scales; with x_pieces the exchange rows (as
        # bytes), whose words hold the scales with the codes.
        xs_ptr = xsf_ptr
        if cutlass.const_expr(self.x_pieces):
            xs_ptr = cute.recast_ptr(x_ptr, dtype=cutlass.Uint8)
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tiled_mma_epi,
            tma_a,
            tma_a_t,
            tma_b,
            tma_b_t,
            tma_sfa,
            tma_sfa_t,
            tma_a2,
            tma_a2_t,
            tma_sfa2,
            tma_sfa2_t,
            tma_b2,
            tma_b2_t,
            tma_sfb2,
            tma_sfb2_t,
            a_sl,
            b_sl,
            sfa_sl,
            sfb_sl,
            xs_ptr,
            ids_ptr,
            wts_ptr,
            a1_ptr,
            a2_ptr,
            gsf_ptr,
            out_ptr,
            act_ptr,
            actsf_ptr,
            flag_ptr,
            cnt_ptr,
            dbg_ptr,
            idsf_ptr,
            xf_ptr,
            w1_ptr,
            w1sf_ptr,
            w2_ptr,
            w2sf_ptr,
            pub2_ptr,
            tab_ptr,
            T,
            lo,
            ids_tag,
            x_tag,
            out_stride,
            a2max,
            boost_log2,
            x_count,
            xpf_ptr,
            xpf_lines,
            xpf2_ptr,
            xpf2_lines,
        ).launch(
            grid=(self.G, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    # ----------------------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_sfa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        tma_b2: cute.CopyAtom,
        mB2: cute.Tensor,
        tma_sfb2: cute.CopyAtom,
        mSFB2: cute.Tensor,
        a_sl: cute.ComposedLayout,
        b_sl: cute.ComposedLayout,
        sfa_sl: cute.Layout,
        sfb_sl: cute.Layout,
        xsf_ptr: cute.Pointer,
        ids_ptr: cute.Pointer,
        wts_ptr: cute.Pointer,
        a1_ptr: cute.Pointer,
        a2_ptr: cute.Pointer,
        gsf_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        act_ptr: cute.Pointer,
        actsf_ptr: cute.Pointer,
        flag_ptr: cute.Pointer,
        cnt_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        idsf_ptr: cute.Pointer,
        xf_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        w1sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2sf_ptr: cute.Pointer,
        pub2_ptr: cute.Pointer,
        tab_ptr: cute.Pointer,
        T: Int32,
        lo: Int32,
        ids_tag: Int32,
        x_tag: Int32,
        out_stride: Int32,
        a2max: Float32,
        boost_log2: Int32,
        x_count: Int32,
        xpf_ptr: cute.Pointer,
        xpf_lines: Int32,
        xpf2_ptr: cute.Pointer,
        xpf2_lines: Int32,
    ):
        N = self.N
        TE = self.TE
        KH = self.KH
        KT = self.KT
        RT = self.RT
        KT2 = self.KT2
        HT = self.HT
        G = self.G
        H = self.H
        S = self.STAGES
        NM = self.NM
        NW = self.NW
        NI = self.NI
        TOPK = self.TOPK
        CPK = self.CPK
        WPT = self.WPT
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        prof_t = cute.make_tensor(
            cute.recast_ptr(dbg_ptr, dtype=cutlass.Int64),
            cute.make_layout((G, PROF_SLOTS), stride=(PROF_SLOTS, 1)),
        )
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                prof_t[bidx, 0] = ptx.globaltimer()
                # (the SM the CTA runs on, plus one; on a two-die GPU it tells the CTA's die)
                prof_t[bidx, 39] = Int64(ptx.smid() + 1)
        ids_base = ids_ptr.toint()
        wts_base = wts_ptr.toint()
        n_ids = T * TOPK
        if cutlass.const_expr(self.pdl and self.trig_late == 0):
            cute.arch.griddepcontrol_launch_dependents()

        is_sync = warp_idx == self.sync_warp
        # ``ids_packed``: the sync warp requests the first round of its poll of the id words with
        # its first instructions, so that a CTA that starts behind the ids (on an SM the kernel in
        # front held until then) has them when its set-up is done.
        y_eids = cute.make_rmem_tensor((self.NI,), Int32)
        if cutlass.const_expr(self.ids_mode == IDS_PACK):
            y_early = is_sync
            if cutlass.const_expr(self.ids_one):
                # (the cluster's second CTA polls nothing before the first one has the ids)
                y_early = is_sync & (
                    cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == 0
                )
            if y_early:
                for it in cutlass.range_constexpr(self.NI):
                    y_eids[it] = ptx.ld_relaxed_gpu_u32(
                        idsf_ptr.toint() + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 4
                    )
        is_iss = warp_idx == self.iss_warp
        is_tma = (warp_idx >= self.tma_warp0) & (warp_idx < self.tma_warp0 + S)
        if is_iss:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_sfa)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_sfa2)
        if is_tma:
            cpasync.prefetch_descriptor(tma_b)
            if cutlass.const_expr(not self.act_words):
                cpasync.prefetch_descriptor(tma_b2)
                cpasync.prefetch_descriptor(tma_sfb2)
        if cutlass.const_expr(self.xpf == 2):
            if warp_idx == self.tma_warp0:
                pf_ctas = min(G, self.XPF_CTAS) if self.XPF_CTAS > 0 else G
                if bidx < pf_ctas:
                    pf_i = Int64(bidx * 32 + lane)
                    pf_lanes = Int32(pf_ctas * 32)
                    pf_b1 = xpf_lines * 128
                    pf_c1 = (((pf_b1 + pf_lanes - 1) // pf_lanes + 15) // 16) * 16
                    pf_s1 = pf_i * Int64(pf_c1)
                    if pf_s1 < Int64(pf_b1):
                        pf_n1 = cutlass.min(Int64(pf_c1), Int64(pf_b1) - pf_s1)
                        ptx.prefetch_l2_bulk(xpf_ptr.toint() + pf_s1, Int32(pf_n1))
                    pf_b2 = xpf2_lines * 128
                    pf_c2 = (((pf_b2 + pf_lanes - 1) // pf_lanes + 15) // 16) * 16
                    pf_s2 = pf_i * Int64(pf_c2)
                    if pf_s2 < Int64(pf_b2):
                        pf_n2 = cutlass.min(Int64(pf_c2), Int64(pf_b2) - pf_s2)
                        ptx.prefetch_l2_bulk(xpf2_ptr.toint() + pf_s2, Int32(pf_n2))

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sA = smem.allocate_tensor(
            element_type=self.a_dtype, layout=a_sl.outer, byte_alignment=128, swizzle=a_sl.inner
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype, layout=b_sl.outer, byte_alignment=128, swizzle=b_sl.inner
        )
        sSFA = smem.allocate_tensor(element_type=self.sf_dtype, layout=sfa_sl, byte_alignment=128)
        sSFB = smem.allocate_tensor(element_type=self.sf_dtype, layout=sfb_sl, byte_alignment=128)

        f_bar = storage.f_mbar.data_ptr()  # stage full: its TMA loads landed
        e_bar = storage.e_mbar.data_ptr()  # stage empty: its MMAs are done
        af_bar = storage.af_mbar.data_ptr()  # accumulator [MMA warp][2] full: its MMAs are done
        ae_bar = storage.ae_mbar.data_ptr()  # accumulator read by the four epilogue warps
        xf_bar = storage.xf_mbar.data_ptr()  # the peer CTA's partial is in xbuf
        xe_bar = storage.xe_mbar.data_ptr()  # the peer CTA has read the partial this CTA sent
        # the ids, the routing and the work split are in shared memory
        ids_bar = storage.ids_mbar.data_ptr()
        if cutlass.const_expr(self.ids_one):
            # ids_one: the cluster's first CTA has the id words (it arrives at its peer's)
            io_bar = ids_bar + 1
        if cutlass.const_expr(self.w_poll):
            # w_poll: the operands of the CTA's first unit are there (one arrival a launch)
            wp_bar = ids_bar + (self.IDS_BARS - 1)
        x_bar = storage.x_mbar.data_ptr()  # the activations are ready
        gen_bar = storage.gen_mbar.data_ptr()  # ... and this call's generation is in shared memory
        # ceiling variants: every unit of an MMA warp has landed
        done_bar = storage.done_mbar.data_ptr()
        # act_sf: the activations' scales are in shared memory
        xsf_bar = storage.xsf_mbar.data_ptr()
        if cutlass.const_expr(self.x_cache):
            # (the x cache and a barrier per k-tile of it, behind everything else in shared
            # memory: a kernel without the cache is laid out as before)
            s_xcc = smem.allocate_tensor(
                element_type=cutlass.Int64,
                layout=cute.make_layout(self.KT * self.TE * (self.BK // 16)),
                byte_alignment=16,
            )
            s_xcs = smem.allocate_tensor(
                element_type=cutlass.Uint8,
                layout=cute.make_layout(self.KT * self.TE * (self.BK // SF_VEC)),
                byte_alignment=16,
            )
            xc_bar = smem.allocate_tensor(
                element_type=cutlass.Int64,
                layout=cute.make_layout(self.KT + (1 if self.x_early else 0)),
                byte_alignment=8,
            ).iterator
            # (the cache as its copy to a stage takes it: raw address of the codes, the scale
            # bytes four at a time)
            xcc_addr = Int32(s_xcc.iterator.toint())
            s_xcs_w = cute.make_tensor(
                cute.recast_ptr(s_xcs.iterator, dtype=cutlass.Int32),
                cute.make_layout(self.KT * self.TE * (self.BK // SF_VEC) // 4),
            )
            if cutlass.const_expr(self.x_early):
                # (x_early: a mark per k-tile that is in the cache before the ids, and behind
                # them the word that ends the stagers' rounds; barrier KT: every stager has
                # left its rounds)
                s_xcd = smem.allocate_tensor(
                    element_type=cutlass.Int32,
                    layout=cute.make_layout(self.KT + 4),
                    byte_alignment=8,
                )
        s_xsf = cute.make_tensor(
            storage.xsf.data_ptr(), cute.make_layout((TE * WPT) if self.act_sf else 1)
        )
        s_ids = cute.make_tensor(storage.sids.data_ptr(), cute.make_layout(32 * NI))
        s_row = cute.make_tensor(storage.srow.data_ptr(), cute.make_layout(8))
        s_tab = cute.make_tensor(storage.stab.data_ptr(), cute.make_layout(8 * self.NTAB))
        s_gen = cute.make_tensor(
            storage.sgen.data_ptr(), cute.make_layout(2 if self.act_words else 1)
        )
        # The routing's byte per local expert.
        s_map = cute.make_tensor(storage.emap.data_ptr(), cute.make_layout(4 * NW))
        s_mapb = cute.make_tensor(
            cute.recast_ptr(storage.emap.data_ptr(), dtype=cutlass.Uint8),
            cute.make_layout(32 * NW),
        )
        s_bm = cute.make_tensor(storage.bitmap.data_ptr(), cute.make_layout(self.BMW))
        s_pre = cute.make_tensor(storage.prefix.data_ptr(), cute.make_layout(self.BMW))
        PRE8 = self.PRE8
        nt = self.NACT_MAX
        s_el = cute.make_tensor(storage.elist.data_ptr(), cute.make_layout(nt))
        s_ea1 = cute.make_tensor(storage.ea1.data_ptr(), cute.make_layout(nt))
        s_ea1u = cute.make_tensor(storage.ea1u.data_ptr(), cute.make_layout(nt))
        s_ea2 = cute.make_tensor(storage.ea2.data_ptr(), cute.make_layout(nt))
        s_wtab = cute.make_tensor(storage.wtab.data_ptr(), cute.make_layout(self.WTAB))
        s_wref = cute.make_tensor(
            storage.wref.data_ptr(), cute.make_layout(TE if self.fold_wref else 1)
        )
        s_fac = cute.make_tensor(storage.fac.data_ptr(), cute.make_layout(TE))
        s_xbuf = cute.make_tensor(storage.xbuf.data_ptr(), cute.make_layout(128 * TE))
        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(f_bar + s, 2)
                    cute.arch.mbarrier_init(e_bar + s, 1)
                for s in cutlass.range_constexpr(2 * NM):
                    cute.arch.mbarrier_init(af_bar + s, 1)
                    cute.arch.mbarrier_init(ae_bar + s, self.EW)
                cute.arch.mbarrier_init(
                    xf_bar, self.EW if self.xfer_bulk else self.epi_threads * self.NPASS
                )
                cute.arch.mbarrier_init(xe_bar, self.EW)
                cute.arch.mbarrier_init(ids_bar, 1)
                cute.arch.mbarrier_init(x_bar, 1)
                if cutlass.const_expr(self.x_cache):
                    for s in cutlass.range_constexpr(self.KT):
                        cute.arch.mbarrier_init(xc_bar + s, 1)
                    if cutlass.const_expr(self.x_early):
                        cute.arch.mbarrier_init(xc_bar + self.KT, S)
                cute.arch.mbarrier_init(gen_bar, 1)
                cute.arch.mbarrier_init(done_bar, NM)
                cute.arch.mbarrier_init(xsf_bar, 1)
                if cutlass.const_expr(self.ids_one):
                    cute.arch.mbarrier_init(io_bar, 1)
                if cutlass.const_expr(self.w_poll):
                    cute.arch.mbarrier_init(wp_bar, 1)
            if lane < self.BMW:
                s_bm[lane] = Int32(0)
            if cutlass.const_expr(self.x_early):
                if lane < self.KT + 4:
                    s_xcd[lane] = Int32(0)
        # TMEM is allocated by warp 0 before the start-up barrier, so every warp can read its
        # address after it.
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.epi_threads + 32)
        epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=self.epi_threads)
        tmem = utils.TmemAllocator(
            storage.tmem_hold, barrier_for_retrieve=tmem_bar, allocator_warp_id=0
        )
        tmem.allocate(self.tmem_cols)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                prof_t[bidx, 38] = ptx.globaltimer()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        peer = cta_rank ^ 1
        cj = bidx // 2
        if cutlass.const_expr(self.poll_gap_ns > 0):
            # poll_gap(again): behind a round of a poll that found a word missing, no memory
            # access for that long before the next round.
            poll_gap = ptx.make_poll_gap(self.poll_gap_ns)

        # ------------------------------------------------------------ sync warp: ids gate, routing
        # One warp per CTA polls the ready words, reads the ids once and leaves them, the routing
        # and the cluster's work split in shared memory for the other warps.
        if is_sync:
            if cutlass.const_expr(self.xpf == 1):
                xpf_per = (xpf_lines + Int32(self.G - 1)) // Int32(self.G)
                xpf_first = bidx * xpf_per
                for xpf_i in range(lane, xpf_per, 32):
                    if xpf_first + xpf_i < xpf_lines:
                        ptx.prefetch_l2(xpf_ptr.toint() + Int64(xpf_first + xpf_i) * 128)
            y_row0 = tab_ptr.toint() + Int64(cj * ((self.NACT_MAX + 1) * 32))
            if cutlass.const_expr(self.PRELOAD):
                # (every load in flight before the first store: one round trip, whatever the size)
                y_nw = self.NTAB * 8
                y_tab = cute.make_rmem_tensor(((y_nw + 31) // 32,), Int32)
                for it in cutlass.range_constexpr((y_nw + 31) // 32):
                    y_tab[it] = ptx.ld_global_u32(
                        y_row0 + Int64(cutlass.min(lane + 32 * it, y_nw - 1)) * 4
                    )
                for it in cutlass.range_constexpr((y_nw + 31) // 32):
                    if lane + 32 * it < y_nw:
                        s_tab[lane + 32 * it] = y_tab[it]
            for y_z in cutlass.range_constexpr((4 * NW + 31) // 32):
                if lane + 32 * y_z < 4 * NW:
                    s_map[lane + 32 * y_z] = Int64(0)
            cute.arch.sync_warp()
            if cutlass.const_expr(self.ids_mode == IDS_WAIT):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.ids_mode == IDS_FLAG):
                idsf_addr = idsf_ptr.toint()
                y_fv = ptx.ld_relaxed_gpu_u32(idsf_addr)
                while y_fv != ids_tag:
                    if cutlass.const_expr(self.gap_ids):
                        poll_gap(Int32(1))
                    y_fv = ptx.ld_relaxed_gpu_u32(idsf_addr)
                ptx.fence_acq_rel_gpu()
            if cutlass.const_expr(self.prof and self.ids_mode != IDS_PACK):
                if lane == 0:
                    prof_t[bidx, 19] = ptx.globaltimer()
            y_ids = cute.make_rmem_tensor((NI,), Int32)
            if cutlass.const_expr(self.ids_mode == IDS_PACK):
                # Every word of the call's routing (a lane past the last word reads the last one
                # again): rounds until none of them is another call's.
                idsf_addr = idsf_ptr.toint()
                if cutlass.const_expr(self.ids_one):
                    # The cluster's second CTA: no load before the first CTA has seen the words
                    # (its arrival at this CTA's barrier, once a launch), then the round the
                    # first CTA has made with its first instructions; the loop below checks the
                    # tags of what this CTA reads, as everywhere.
                    if cta_rank != 0:
                        while not prims.mbarrier_try_wait_parity(
                            io_bar,
                            0,
                            scope=prims.MBarrierScope.CLUSTER,
                            order=prims.MemOrder.RELAXED,
                        ):
                            pass
                        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                        for it in cutlass.range_constexpr(NI):
                            y_eids[it] = ptx.ld_relaxed_gpu_u32(
                                idsf_addr + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 4
                            )
                y_tags = Int32(0)
                for it in cutlass.range_constexpr(NI):
                    y_ids[it] = y_eids[it]
                    y_tags = y_tags | (((y_ids[it] >> 26) & 63) ^ ids_tag)
                y_old = cute.arch.vote_ballot_sync(y_tags != 0)
                while y_old != 0:
                    if cutlass.const_expr(self.gap_ids):
                        poll_gap(Int32(1))
                    y_tags = Int32(0)
                    for it in cutlass.range_constexpr(NI):
                        y_ids[it] = ptx.ld_relaxed_gpu_u32(
                            idsf_addr + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 4
                        )
                        y_tags = y_tags | (((y_ids[it] >> 26) & 63) ^ ids_tag)
                    y_old = cute.arch.vote_ballot_sync(y_tags != 0)
                if cutlass.const_expr(self.ids_one):
                    if (cta_rank == 0) & (lane == 0):
                        cute.arch.mbarrier_arrive(io_bar, peer)
                if cutlass.const_expr(self.prof):
                    if lane == 0:
                        prof_t[bidx, 19] = ptx.globaltimer()
            else:
                for it in cutlass.range_constexpr(NI):
                    y_ids[it] = ptx.ld_relaxed_gpu_u32(
                        ids_base + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 4
                    )
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    prof_t[bidx, 31] = ptx.globaltimer() + Int64(y_ids[0] & 0)
            for it in cutlass.range_constexpr(NI):
                # (packed: the word with its weight bits, for the first epilogue warp)
                s_ids[lane + 32 * it] = y_ids[it]
                if cutlass.const_expr(self.ids_mode == IDS_PACK):
                    y_ids[it] = y_ids[it] & 1023
                y_e = y_ids[it] - lo
                # A byte per local expert (plain stores: equal ids store the same byte) ...
                if (lane + 32 * it < n_ids) & (y_e >= 0) & (y_e < self.EL):
                    s_mapb[y_e] = Int32(1).to(cutlass.Uint8)
            cute.arch.sync_warp()
            # ... gathered into a bitmap, lane w holding word w (8 bytes -> 8 bits by a
            # multiplication) ...
            b_word = Int32(0)
            if lane < NW:
                for y_k in cutlass.range_constexpr(4):
                    y_m = s_map[lane * 4 + y_k]
                    b_word = b_word | (
                        Int32(((y_m * Int64(0x0102040810204080)) >> Int64(56)) & Int64(0xFF))
                        << (8 * y_k)
                    )
            # ... expanded into the sorted expert list.
            if lane < NW:
                s_bm[lane] = b_word
            b_cnt = cute.arch.popc(b_word)
            b_incl = b_cnt
            for d in cutlass.range_constexpr(5):
                b_up = cute.arch.shuffle_sync_up(b_incl, 1 << d)
                if lane >= (1 << d):
                    b_incl = b_incl + b_up
            y_nact = Int32(cute.arch.shuffle_sync(b_incl, 31))
            b_pos = b_incl - b_cnt
            if lane < NW:
                s_pre[lane] = _pre_st(b_pos, PRE8)
            if cutlass.const_expr(self.RW_MAX > 0):
                if cute.arch.vote_all_sync(b_cnt <= self.RW_MAX):
                    # By lane: lane w stores its word's lowest expert at the word's first rank,
                    # the next behind it, ... (lanes without a word hold zero).
                    y_rem = b_word + Int32(0)
                    for y_r in cutlass.range_constexpr(self.RW_MAX):
                        if y_rem != 0:
                            s_el[b_pos + y_r] = lane * 32 + _ctz(y_rem)
                        y_rem = y_rem & (y_rem - 1)
                else:
                    for y_w in cutlass.range_constexpr(NW):
                        y_ww = cute.arch.shuffle_sync(b_word, y_w)
                        y_wp = cute.arch.shuffle_sync(b_pos, y_w)
                        if ((y_ww >> lane) & 1) != 0:
                            s_el[y_wp + cute.arch.popc(y_ww & ((Int32(1) << lane) - 1))] = (
                                y_w * 32 + lane
                            )
            else:
                # Word by word: lane l stores expert 32 * w + l at its rank if its bit is set.
                for y_w in cutlass.range_constexpr(NW):
                    y_ww = cute.arch.shuffle_sync(b_word, y_w)
                    y_wp = cute.arch.shuffle_sync(b_pos, y_w)
                    if ((y_ww >> lane) & 1) != 0:
                        s_el[y_wp + cute.arch.popc(y_ww & ((Int32(1) << lane) - 1))] = (
                            y_w * 32 + lane
                        )
            if lane < 7:
                if cutlass.const_expr(self.PRELOAD):
                    s_row[lane] = s_tab[y_nact * 8 + lane]
                else:
                    s_row[lane] = ptx.ld_global_u32(y_row0 + Int64(y_nact * 32 + lane * 4))
            if lane == 7:
                s_row[7] = y_nact
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    prof_t[bidx, 15] = ptx.globaltimer()
            if cutlass.const_expr(self.x_early):
                # (x_early: the stagers leave their rounds on the exchange rows)
                if lane == 0:
                    s_xcd[self.KT] = Int32(1)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ids_bar)
        if cutlass.const_expr(self.x_early):
            # ``x_early``: while the CTA waits for its ids, stager p takes the k-tiles p, p + S,
            # ... of x into the cache (a cluster that can have FC1 tiles). A k-tile: rounds on
            # every pair (as the fills below take them), between two of them rounds on the
            # lane's pair of the last token alone until that carries the tag; a round that
            # finds a word missing ends where the sync warp has set the stop word. A k-tile
            # whose every word carried the tag is
            # marked and its barrier arrived at; the others are left to the fills below, and so
            # are a stager's later k-tiles once the ids are there. One copy of the code: the
            # loops are the kernel's.
            if is_tma:
                if cj < self.NCF:
                    xe_try = ptx.make_try_tag_x2(TE // 2 // self.PH, X_EARLY_GAP_NS)
                    xe_stop = Int32(s_xcd.iterator.toint()) + 4 * self.KT
                    xe_gl = lane & 15
                    for xe_i in cutlass.range(-(-self.KT // S)):
                        xe_kt = warp_idx - self.tma_warp0 + xe_i * S
                        # (its later k-tiles only while the ids are not there: behind them the
                        # stager's first unit comes before its other k-tiles)
                        if (xe_kt < self.KT) & ((xe_i == 0) | (s_xcd[self.KT] == 0)):
                            xe_g = xe_kt * self.GPK + xe_gl
                            xe_pa = xsf_ptr.toint() + Int64(
                                xe_g * 16 + (xe_g // self.GPR) * (H // self.x_pieces)
                            )
                            xe_miss = Int32(0)
                            for xe_h in cutlass.range(self.PH):
                                if (xe_i > 0) & (s_xcd[self.KT] != 0):
                                    # (the ids are there: a later k-tile is not gone on with)
                                    xe_miss = Int32(1)
                                xe_as = []
                                for xe_j in cutlass.range_constexpr(TE // 2 // self.PH):
                                    xe_as.append(
                                        xe_pa
                                        + Int64(
                                            cutlass.min(
                                                2 * (xe_h * (TE // 2 // self.PH) + xe_j)
                                                + (lane >> 4),
                                                T - 1,
                                            )
                                        )
                                        * (2 * H)
                                    )
                                xe_pw = xe_try(
                                    xe_as,
                                    xe_pa + Int64(T - 1) * (2 * H),
                                    ids_tag,
                                    xe_stop,
                                    xe_miss,
                                )
                                xe_miss = xe_miss | xe_pw[2 * (TE // 2 // self.PH)]
                                for xe_k in cutlass.range_constexpr(TE // 2 // self.PH):
                                    xe_n = 2 * (xe_h * (TE // 2 // self.PH) + xe_k) + (lane >> 4)
                                    xe_m = _sel(T > xe_n, -1, 0)
                                    xe_lo = Int32(xe_pw[2 * xe_k] & Int64(0xFFFFFFFF)) & xe_m
                                    xe_hi = Int32(xe_pw[2 * xe_k + 1] & Int64(0xFFFFFFFF)) & xe_m
                                    s_xcc[(xe_kt * N + xe_n) * 16 + xe_gl] = (
                                        Int64(xe_hi) << Int64(32)
                                    ) | (Int64(xe_lo) & Int64(0xFFFFFFFF))
                                    s_xcs[(xe_kt * N + xe_n) * 16 + xe_gl] = (
                                        Int32((xe_pw[2 * xe_k] >> Int64(32)) & Int64(0xFF)) & xe_m
                                    ).to(cutlass.Uint8)
                            cute.arch.sync_warp()
                            if (xe_miss == 0) & (lane == 0):
                                s_xcd[xe_kt] = Int32(1)
                                cute.arch.mbarrier_arrive(xc_bar + xe_kt)
                            if cutlass.const_expr(self.prof):
                                # (slot 24: the first stager is through with its first k-tile,
                                # in the cache or given up)
                                if (lane == 0) & (xe_kt == 0):
                                    prof_t[bidx, 24] = ptx.globaltimer()
                # (barrier KT: every stager has left its rounds. A stager waits for it below where
                # it reads another stager's marks.)
                if lane == 0:
                    cute.arch.mbarrier_arrive(xc_bar + self.KT)
                if cutlass.const_expr(self.prof):
                    # (slot 25: the first stager has left its rounds; slot 26: 100 + the
                    # k-tiles that are in the cache by then)
                    if (lane == 0) & (warp_idx == self.tma_warp0):
                        prof_t[bidx, 25] = ptx.globaltimer()
                        xe_cnt = Int32(0)
                        for xe_c in cutlass.range_constexpr(self.KT):
                            xe_cnt = xe_cnt + s_xcd[xe_c]
                        prof_t[bidx, 26] = Int64(100 + xe_cnt)
        cute.arch.mbarrier_wait(ids_bar, 0)
        r_id = cute.make_rmem_tensor((NI,), Int32)
        for it in cutlass.range_constexpr(NI):
            r_id[it] = s_ids[lane + 32 * it]
            if cutlass.const_expr(self.ids_mode == IDS_PACK):
                r_id[it] = r_id[it] & 1023
        t_ids = ptx.globaltimer()
        nact = s_row[7]

        # ------------------------------------------------- work split of this cluster (host table)
        a1 = s_row[0]  # FC1 tiles of this cluster
        t0 = s_row[1]  # its first FC1 tile
        n2c = s_row[2]  # FC2 units (expert, k-tile) of this cluster
        r_lo = s_row[3]  # its first FC2 unit
        ht2 = s_row[4]  # its hidden tile
        kpart = s_row[5]  # which part of the hidden tile it holds
        c2 = s_row[6]  # parts of that hidden tile
        # A cluster's FC1 tiles: each CTA takes half of them whole (KT units each, no partner);
        # an odd last tile is split between the two CTAs (KH units each, the partial goes
        # through DSMEM).
        hw = a1 // 2  # whole FC1 tiles of this CTA
        odd = a1 & 1
        nw = hw * KT  # their units
        n1 = nw + odd * KH  # this CTA's FC1 units
        # (the cluster's i-th FC1 tile, global tile t0 + i: this CTA's whole tiles are
        # i = cta_rank * hw .. + hw - 1, the split tile is i = 2 * hw)
        nf1 = hw + odd  # FC1 tiles in this CTA's sequence
        n2a = (n2c + 1) // 2
        n2 = _sel(cta_rank == 0, n2a, n2c - n2a)
        n_tot = n1 + n2
        r2_off = _sel(cta_rank == 0, 0, n2a)  # this CTA's first unit within the cluster's part
        n_til = nf1 + _sel(n2c > 0, 1, 0)
        if cutlass.const_expr(self.fc_stride):
            # ``fc_stride`` (rows of the table in which every cluster holds a part of a hidden
            # tile): the CTA's k-th whole FC1 tile is the cluster's round 2 k + CTA, tile
            # t0 + NCF * round, its split tile the round 2 hw; its i-th FC2 unit is unit
            # r_lo + parts * CTA + 2 * parts * i of the hidden tile. Else, as without the option:
            # tile t0 + CTA * hw + k, the split tile t0 + 2 hw, unit r_lo + r2_off + i.
            st_on = nact * KT2 > 2 * S
            t_mul = _sel(st_on, self.NCF, 1)
            t_ka = _sel(st_on, 2, 1)
            t_kb = _sel(st_on, cta_rank, cta_rank * hw)
            # (in those rows the table's fourth word is the cluster's tile of the short round,
            # or -1. A publishing part's units: every 2 (parts - 1)-th from its CTA's slot on;
            # the gathering part's: its run of the last units, as without the option.)
            u_gat = kpart == c2 - 1
            u_lo = _sel(c2 == 4, ((c2 - 1) * nact * KT2) >> 2, ((c2 - 1) * nact * KT2) // 3)
            u_lo = _sel(c2 == 2, (nact * KT2) >> 1, u_lo)
            u_a = _sel(st_on & (c2 > 1) & (kpart < c2 - 1), 2 * (c2 - 1), 1)
            u_b = _sel(
                st_on,
                _sel(u_gat, u_lo + r2_off, kpart + (c2 - 1) * cta_rank),
                r_lo + r2_off,
            )
            if cutlass.const_expr(self.fc2_own):
                # ``fc2_own``: the gathering part's units are dealt to its two CTAs too
                # (CTA 0 the even ones of its run, CTA 1 the odd ones), so that both run units of
                # the early experts while the later experts' FC1 tiles are computed elsewhere.
                u_a = _sel(st_on, _sel(u_gat, 2, 2 * (c2 - 1)), 1)
                u_b = _sel(
                    st_on,
                    _sel(u_gat, u_lo + cta_rank, kpart + (c2 - 1) * cta_rank),
                    r_lo + r2_off,
                )
            t_kx = _sel(st_on, r_lo, -1)

        gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA = cute.local_tile(
            mSFA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gA2 = cute.local_tile(mA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA2 = cute.local_tile(
            mSFA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB2 = cute.local_tile(mB2, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFB2 = cute.local_tile(mSFB2, (128, self.BK), (None, None, None))
        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tA2sA, tA2gA = cpasync.tma_partition(
            tma_a2,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA2), 0, 3),
        )
        tA2sSFA, tA2gSFA = cpasync.tma_partition(
            tma_sfa2,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA2), 0, 3),
        )
        tA2sSFA = cute.filter_zeros(tA2sSFA)
        tA2gSFA = cute.filter_zeros(tA2gSFA)
        tB2sB, tB2gB = cpasync.tma_partition(
            tma_b2,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB2), 0, 3),
        )
        tB2sSFB, tB2gSFB = cpasync.tma_partition(
            tma_sfb2,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(thr_mma_sfb.partition_B(gSFB2), 0, 3),
        )
        tB2sSFB = cute.filter_zeros(tB2sSFB)
        tB2gSFB = cute.filter_zeros(tB2gSFB)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2 * NM))

        out_base = out_ptr.toint()
        flag_base = flag_ptr.toint()
        # The token operand's scales as words: a stage holds CPK 128x4 atoms; the word of token
        # n in atom c of stage s (its four scales of 64 consecutive elements) is word
        # (s * CPK + c) * 128 + 4 * n.
        sSFB_w = cute.make_tensor(
            cute.recast_ptr(sSFB.iterator, dtype=cutlass.Int32),
            cute.make_layout(S * CPK * 128),
        )
        if cutlass.const_expr(self.x_pieces or self.act_words):
            # The stagers' view of a stage's token operand and of its scales, as bytes. Token n's
            # k-tile is the BK / 2 bytes from byte n * (BK / 2) of the stage on (a stage: N such
            # rows), each 16-byte piece of them at the address the 128-byte swizzle gives it
            # (_sw128); the scale of its group g is byte 16 n + g % 4 of the stage's atom g // 4.
            sB_addr = Int32(sB.iterator.toint())
            sSFB_b = cute.make_tensor(
                cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint8),
                cute.make_layout(S * CPK * SF_ATOM),
            )
        cnt_addr = cnt_ptr.toint() + Int64(bidx) * 128
        xf_addr = xf_ptr.toint()
        if cutlass.const_expr(self.act_words):
            # FC1's results as words: [active expert][token][I / 16 groups][2] 8-byte words
            # (``act_ptr`` points at them).
            actw_base = act_ptr.toint()
            WROW = self.WROW

        # ------------------------------------------------------------ sync warp: activations gate
        if is_sync:
            if cutlass.const_expr(self.x_mode == X_WAIT and self.ids_mode != IDS_WAIT):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.x_mode == X_FLAG and self.x_words):
                # ``x_count`` words, a lane each (a lane past the last word reads the last one
                # again): rounds until every word holds the tag.
                y_xa = xf_addr + Int64(cutlass.min(lane, x_count - 1)) * 4
                y_xo = Int32(1)
                while y_xo != 0:
                    y_xo = cute.arch.vote_ballot_sync(ptx.ld_relaxed_gpu_u32(y_xa) != x_tag)
                    if cutlass.const_expr(self.gap_gate):
                        poll_gap(y_xo)
                ptx.fence_acq_rel_gpu()
            if cutlass.const_expr(self.x_mode == X_FLAG and not self.x_words and not self.x_pieces):
                y_xv = ptx.ld_relaxed_gpu_u32(xf_addr)
                while y_xv != x_tag:
                    if cutlass.const_expr(self.gap_gate):
                        poll_gap(Int32(1))
                    y_xv = ptx.ld_relaxed_gpu_u32(xf_addr)
                ptx.fence_acq_rel_gpu()
            if cutlass.const_expr(self.x_hint):
                # ``x_pieces``: the ids have opened the gate. A hint for the stagers, which check
                # every word they take: lane l polls the second word of a group of rank l % R's
                # piece until every lane's words carry the call's tag. Not where the cluster has
                # no FC1 tile (nothing reads the rows there); a CTA with its half of one FC1 tile
                # only looks at the ranks whose groups its k-tiles hold.
                if s_row[0] > 0:
                    XP = self.x_pieces
                    GPR = self.GPR
                    NPOS = 32 // XP  # lanes per rank
                    y_pr = lane % XP
                    y_pos = lane // XP
                    # (the groups of the row this CTA's stagers take: all of them with a whole
                    # FC1 tile, those of its half of the k-tiles with a split tile alone)
                    y_g0 = _sel(s_row[0] > 1, 0, cta_rank * (KH * self.GPK))
                    y_g1 = _sel(s_row[0] > 1, KT * self.GPK, y_g0 + KH * self.GPK)
                    y_use = _sel((y_pr * GPR < y_g1) & (y_pr * GPR + GPR > y_g0), 1, 0)
                    y_pa = xsf_ptr.toint() + Int64(y_pr * (2 * H // XP) + 8)
                    y_as = []
                    if cutlass.const_expr(self.x_hint == 1):
                        # One word a lane: the last group of the rank's piece (a head kernel
                        # finishes the rows of its slice's last groups last), of the first token
                        # on the rank's first lane, of the last token on its last one.
                        y_tk = T - 1
                        if cutlass.const_expr(NPOS > 1):
                            y_tk = cutlass.min((y_pos * (T - 1)) // (NPOS - 1), T - 1)
                        y_as.append(y_pa + Int64((GPR - 1) * 16) + Int64(y_tk) * (2 * H))
                    else:
                        # A word of every token: of the first group of the rank's piece on the
                        # rank's first lane, of the last group on its last one.
                        y_pg = cutlass.min(
                            y_pos * max(1, (GPR - 1) // max(1, NPOS - 1)), Int32(GPR - 1)
                        )
                        for y_n in cutlass.range_constexpr(TE):
                            y_as.append(
                                y_pa
                                + Int64(y_pg * 16)
                                + Int64(cutlass.min(Int32(y_n), T - 1)) * (2 * H)
                            )
                    y_pok = Int32(0)
                    while y_pok == 0:
                        # (every load of a round in flight before the first word is checked: a
                        # check behind each load would make them a chain of round trips)
                        y_pw = []
                        for y_n in cutlass.range_constexpr(len(y_as)):
                            y_pw.append(ptx.ld_relaxed_gpu_u64(y_as[y_n]))
                        y_pb = Int32(0)
                        for y_n in cutlass.range_constexpr(len(y_as)):
                            y_pb = y_pb | (
                                (Int32(y_pw[y_n] >> Int64(32)) & Int32(-256)) ^ (ids_tag << 8)
                            )
                        y_pok = _sel(cute.arch.vote_all_sync((y_pb == 0) | (y_use == 0)), 1, 0)
                        if cutlass.const_expr(self.gap_x):
                            poll_gap(y_pok ^ 1)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(x_bar)
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    prof_t[bidx, 3] = ptx.globaltimer()
            y_sf = []
            if cutlass.const_expr(self.act_sf):
                # The activations' scales (row-major [T, H / 16], 4 scale bytes per word; zero for
                # tokens in [T, TE)): one copy in shared memory, every load in flight before the
                # first store.
                for it in cutlass.range_constexpr(self.NSF):
                    y_sf.append(
                        ptx.ld_relaxed_gpu_u32(
                            xsf_ptr.toint() + Int64(cutlass.min(lane + 32 * it, T * WPT - 1)) * 4
                        )
                    )
            # The generation: this CTA's call counter (the previous user of the workspace is done
            # once the activations are ready).
            y_gen = ptx.ld_relaxed_gpu_u64(cnt_addr) + Int64(1)
            if cutlass.const_expr(self.act_words):
                # ... and the count of the calls that store FC1's results as words (word 2 of the
                # CTA's line), which gives the words' tag.
                y_wg = ptx.ld_relaxed_gpu_u64(cnt_addr + 16) + Int64(1)
                if lane == 0:
                    s_gen[1] = y_wg
            if lane == 0:
                s_gen[0] = y_gen
                cute.arch.mbarrier_arrive(gen_bar)
            if cutlass.const_expr(self.act_words):
                # No word may keep a tag until the counter comes round to it again: every call
                # empties one slot of active experts that it does not use (nobody writes or reads
                # it in this call), slot (count mod WSLOT), so a slot is rewritten or emptied at
                # least every WSLOT calls. The grid's first CTA does it.
                if bidx == 0:
                    y_v = Int32(y_wg & Int64(self.WSLOT - 1))
                    if (y_v >= nact) & (y_v < self.NACT_MAX):
                        for y_i in cutlass.range(lane, N * (WROW // 16), 32):
                            ptx.st_global_x2(
                                actw_base + Int64(y_v) * (N * WROW) + Int64(y_i) * 16,
                                Int64(0),
                                Int64(0),
                            )
            if cutlass.const_expr(self.act_sf):
                for it in cutlass.range_constexpr(self.NSF):
                    if lane + 32 * it < TE * WPT:
                        s_xsf[lane + 32 * it] = _sel(lane + 32 * it < T * WPT, y_sf[it], 0)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(xsf_bar)
            if cutlass.const_expr(self.pdl and self.x_mode == X_FLAG):
                # The ready words released this kernel, so nothing of it waits for the grid
                # before it. The kernel behind this one may read what that grid stores after its
                # ready words, though: this warp, idle from here on, keeps the CTA until that
                # grid has ended.
                cute.arch.griddepcontrol_wait()

        # ------------------------------------------------------------ weight issuer (one warp)
        # Every weight load of the CTA, in the order the units are needed: units issued by one
        # warp land in issue order, so the MMAs run while the rest is in flight and a stage is
        # refilled as soon as its unit is consumed.
        if is_iss:
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    prof_t[bidx, 1] = ptx.globaltimer()
            if cutlass.const_expr(self.fc2_delay_ns > 0):
                # A CTA with FC2 work only holds its loads back while the FC1 weights get
                # through: FC1's results are needed first, and the SMs that are not loading keep
                # the polls of the others short.
                if n1 == 0:
                    while ptx.globaltimer() - t_ids < Int64(self.fc2_delay_ns):
                        pass
            i_j = Int32(0)
            while i_j < n_tot:
                i_st = i_j % S
                if cutlass.const_expr(self.prefetch > 0):
                    # The first fill is on its way: the next units (self.prefetch of them) start
                    # their way from DRAM into the L2 now, a prefetch per line, no stage needed.
                    q_j = n_tot + Int32(0)
                    q_hi = n_tot + Int32(0)
                    if i_j == S:
                        q_j = Int32(S)
                        q_hi = cutlass.min(n_tot, Int32(S + self.prefetch))
                    if q_j < q_hi:
                        while q_j < q_hi:
                            if q_j < n1:
                                q_ti = q_j // KT
                                q_kt = _sel(q_j < nw, q_j - q_ti * KT, q_j - nw + cta_rank * KH)
                                q_tau = t0 + _sel(q_j < nw, cta_rank * hw + q_ti, 2 * hw)
                                if cutlass.const_expr(self.fc_stride):
                                    q_tau = _stride_tile(
                                        t0, t_mul, t_kx, _sel(q_j < nw, q_ti * t_ka + t_kb, 2 * hw)
                                    )
                                q_ei = q_tau // RT
                                q_mt = s_el[q_ei] * RT + (q_tau - q_ei * RT)
                                if cutlass.const_expr(self.die_major):
                                    q_mt = _dm_tile(s_el[q_ei], q_tau - q_ei * RT, RT, self.EL)
                                # (a unit's 128 row pieces of BK / 2 bytes, a matrix row apart,
                                # and its 2 KB of scales, which are consecutive)
                                q_pa = (
                                    w1_ptr.toint()
                                    + Int64(q_mt * 128 + lane) * (H // 2)
                                    + Int64(q_kt * (self.BK // 2))
                                )
                                for it in cutlass.range_constexpr(4):
                                    for q_o in cutlass.range_constexpr(self.BK // 128):
                                        ptx.prefetch_l2(q_pa + Int64(it * 32 * (H // 2) + q_o * 64))
                                if lane < self.SF_BYTES // 64:
                                    ptx.prefetch_l2(
                                        w1sf_ptr.toint()
                                        + Int64(q_mt) * (KT * self.SF_BYTES)
                                        + Int64(q_kt * self.SF_BYTES + lane * 64)
                                    )
                            else:
                                q_rw = r_lo + r2_off + (q_j - n1)
                                if cutlass.const_expr(self.fc_stride):
                                    q_rw = u_b + u_a * (q_j - n1)
                                q_e = q_rw // KT2
                                q_k = q_rw - q_e * KT2
                                q_mt2 = s_el[q_e] * HT + ht2
                                if cutlass.const_expr(self.die_major):
                                    q_mt2 = _dm_tile(s_el[q_e], ht2, HT, self.EL)
                                q_pa2 = (
                                    w2_ptr.toint()
                                    + Int64(q_mt2 * 128 + lane) * (self.I // 2)
                                    + Int64(q_k * (self.BK // 2))
                                )
                                for it in cutlass.range_constexpr(4):
                                    for q_o in cutlass.range_constexpr(self.BK // 128):
                                        ptx.prefetch_l2(
                                            q_pa2 + Int64(it * 32 * (self.I // 2) + q_o * 64)
                                        )
                                if lane < self.SF_BYTES // 64:
                                    ptx.prefetch_l2(
                                        w2sf_ptr.toint()
                                        + Int64(q_mt2) * (KT2 * self.SF_BYTES)
                                        + Int64(q_k * self.SF_BYTES + lane * 64)
                                    )
                            q_j = q_j + 1
                if i_j >= S:
                    cute.arch.mbarrier_wait(e_bar + i_st, ((i_j // S) + 1) & 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(f_bar + i_st, self.w_bytes)
                if i_j < n1:
                    i_ti = i_j // KT
                    i_kt = _sel(i_j < nw, i_j - i_ti * KT, i_j - nw + cta_rank * KH)
                    i_tau = t0 + _sel(i_j < nw, cta_rank * hw + i_ti, 2 * hw)
                    if cutlass.const_expr(self.fc_stride):
                        i_tau = _stride_tile(
                            t0, t_mul, t_kx, _sel(i_j < nw, i_ti * t_ka + t_kb, 2 * hw)
                        )
                    i_ei = i_tau // RT
                    i_mt = s_el[i_ei] * RT + (i_tau - i_ei * RT)
                    if cutlass.const_expr(self.die_major):
                        i_mt = _dm_tile(s_el[i_ei], i_tau - i_ei * RT, RT, self.EL)
                    cute.copy(
                        tma_a,
                        tAgA[(None, i_mt, i_kt, 0)],
                        tAsA[(None, i_st)],
                        tma_bar_ptr=f_bar + i_st,
                        **self._w_policy(),
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, i_mt, i_kt, 0)],
                        tAsSFA[(None, i_st)],
                        tma_bar_ptr=f_bar + i_st,
                        **self._w_policy(),
                    )
                else:
                    i_rw = r_lo + r2_off + (i_j - n1)
                    if cutlass.const_expr(self.fc_stride):
                        i_rw = u_b + u_a * (i_j - n1)
                    i_e2 = i_rw // KT2
                    i_k2 = i_rw - i_e2 * KT2
                    i_mt2 = s_el[i_e2] * HT + ht2
                    if cutlass.const_expr(self.die_major):
                        i_mt2 = _dm_tile(s_el[i_e2], ht2, HT, self.EL)
                    cute.copy(
                        tma_a2,
                        tA2gA[(None, i_mt2, i_k2, 0)],
                        tA2sA[(None, i_st)],
                        tma_bar_ptr=f_bar + i_st,
                        **self._w_policy(),
                    )
                    cute.copy(
                        tma_sfa2,
                        tA2gSFA[(None, i_mt2, i_k2, 0)],
                        tA2sSFA[(None, i_st)],
                        tma_bar_ptr=f_bar + i_st,
                        **self._w_policy(),
                    )
                if cutlass.const_expr(self.prof):
                    if (lane == 0) & (i_j == 0):
                        prof_t[bidx, 2] = ptx.globaltimer()
                i_j = i_j + 1
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    prof_t[bidx, 4] = ptx.globaltimer()

        # ------------------------------------------------------------ activation warps
        # (one per stage)
        if cutlass.const_expr(self.x_pieces):
            x_poll = ptx.make_poll_tag_x2(TE // 2 // self.PH, self.GAP_X_NS)
        if cutlass.const_expr(self.act_words):
            a_poll = ptx.make_poll_tag_x2(
                self.APR if self.act_t else TE // 2 // self.PH,
                self.poll_gap_ns if self.gap_flags else 0,
            )
            a_hint = ptx.make_poll_tag_x2(1, self.poll_gap_ns if self.gap_flags else 0)
        if is_tma:
            p = warp_idx - self.tma_warp0
            fb = f_bar + p
            eb = e_bar + p
            j = p + Int32(0)
            if cutlass.const_expr(self.x_cache):
                # ``x_cache``: this stager's first k-tile of x (k-tile p) from the exchange rows'
                # words into the cache, as ``x_pieces`` takes a unit's words (lane l: group
                # l % 16 of token 2 i + l // 16; polled until every word carries the tag; the
                # tokens from T on as zeros). Then the k-tile's barrier: any stager of the CTA
                # may copy it to a stage from then on. Its later k-tiles (p + S, ...) follow
                # behind its first FC1 unit, while that unit is in its stage (below).
                # The k-tiles count from the one the CTA's first unit takes (c_k0: 0, or this
                # CTA's half of the k-tiles where it has a split tile only), so a stager's first
                # k-tile is the one its own first unit needs and no unit waits for a k-tile that
                # is taken behind another unit. A CTA with a split tile only takes its half.
                c_k0 = _sel(nw > 0, 0, cta_rank * KH)
                if cutlass.const_expr(self.x_early):
                    # (x_early: the k-tiles of a CTA whose count starts at 0 are each stager's own
                    # early ones, and it knows its marks; a CTA with only the second half of a
                    # split tile takes k-tiles that other stagers had: all of them have left
                    # their rounds first)
                    if (n1 > 0) & (c_k0 != 0):
                        cute.arch.mbarrier_wait(xc_bar + self.KT, 0)
                if n1 > 0:
                    cute.arch.mbarrier_wait(x_bar, 0)
                    c_kt = c_k0 + p
                    c_kt = _sel(c_kt >= self.KT, c_kt - self.KT, c_kt)
                    c_take = (p < self.KT) & ((nw > 0) | (p < KH))
                    if cutlass.const_expr(self.x_early):
                        c_take = c_take & (s_xcd[c_kt] == 0)
                    if c_take:
                        c_gl = lane & 15
                        c_g = c_kt * self.GPK + c_gl
                        c_pa = xsf_ptr.toint() + Int64(
                            c_g * 16 + (c_g // self.GPR) * (H // self.x_pieces)
                        )
                        for c_h in cutlass.range_constexpr(self.PH):
                            c_as = []
                            for c_j in cutlass.range_constexpr(
                                c_h * (TE // 2 // self.PH), (c_h + 1) * (TE // 2 // self.PH)
                            ):
                                c_as.append(
                                    c_pa
                                    + Int64(cutlass.min(2 * c_j + (lane >> 4), T - 1)) * (2 * H)
                                )
                            c_pw = x_poll(c_as, ids_tag)
                            for c_k in cutlass.range_constexpr(TE // 2 // self.PH):
                                c_n = 2 * (c_h * (TE // 2 // self.PH) + c_k) + (lane >> 4)
                                c_m = _sel(T > c_n, -1, 0)
                                c_lo = Int32(c_pw[2 * c_k] & Int64(0xFFFFFFFF)) & c_m
                                c_hi = Int32(c_pw[2 * c_k + 1] & Int64(0xFFFFFFFF)) & c_m
                                s_xcc[(c_kt * N + c_n) * 16 + c_gl] = (Int64(c_hi) << Int64(32)) | (
                                    Int64(c_lo) & Int64(0xFFFFFFFF)
                                )
                                s_xcs[(c_kt * N + c_n) * 16 + c_gl] = (
                                    Int32((c_pw[2 * c_k] >> Int64(32)) & Int64(0xFF)) & c_m
                                ).to(cutlass.Uint8)
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(xc_bar + c_kt)
            kt_u = Int32(0)
            e_u = Int32(0)
            while j < n_tot:
                if j >= S:
                    cute.arch.mbarrier_wait(eb, ((j // S) + 1) & 1)
                if cutlass.const_expr(self.ceil == 1):
                    if lane == 0:
                        cute.arch.mbarrier_arrive(fb)
                if cutlass.const_expr(self.ceil >= 2):
                    cute.arch.mbarrier_wait(x_bar, 0)
                    if j < n1:
                        kt_u = _sel(j < nw, j - (j // KT) * KT, j - nw + cta_rank * KH)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(fb, self.b_bytes)
                        cute.copy(tma_b, tBgB[(None, 0, kt_u, 0)], tBsB[(None, p)], tma_bar_ptr=fb)
                    else:
                        p_rw = r_lo + r2_off + (j - n1)
                        if cutlass.const_expr(self.fc_stride):
                            p_rw = u_b + u_a * (j - n1)
                        e_u = p_rw // KT2
                        kt_u = p_rw - e_u * KT2
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                fb, self.b_bytes + self.sfb_bytes
                            )
                        cute.copy(
                            tma_b2, tB2gB[(None, 0, kt_u, e_u)], tB2sB[(None, p)], tma_bar_ptr=fb
                        )
                        cute.copy(
                            tma_sfb2,
                            tB2gSFB[(None, 0, kt_u, e_u)],
                            tB2sSFB[(None, p)],
                            tma_bar_ptr=fb,
                        )
                if cutlass.const_expr(self.ceil == 0):
                    if j < n1:
                        # FC1: every token row of x's k-tile by one TMA load (rows from T on are
                        # outside the tensor and land as zeros), or staged by this warp.
                        kt_u = _sel(j < nw, j - (j // KT) * KT, j - nw + cta_rank * KH)
                        cute.arch.mbarrier_wait(x_bar, 0)
                        if cutlass.const_expr(self.w_poll and not self.x_pieces):
                            # (w_poll: the CTA's first unit's tokens are requested now)
                            if (lane == 0) & (j == 0):
                                cute.arch.mbarrier_arrive(wp_bar)
                        if cutlass.const_expr(self.x_pieces and self.x_cache):
                            # ``x_cache``: the unit's k-tile of x from the cache (its filler's
                            # barrier first), every load before the first store. The codes: lane
                            # l takes the 16-byte piece l % 8 (two groups) of the tokens
                            # l // 8 + 4 i to its place in the stage; the scales: the four bytes
                            # of atom l % 4 of the tokens l // 4 + 8 i to the stage's atom.
                            if cutlass.const_expr(self.prof and self.x_early):
                                # (slot 27: the first stager is at its first unit; 28: its k-tile
                                # is in the cache; 33 below: the copy is done)
                                if (lane == 0) & (j == 0):
                                    prof_t[bidx, 27] = ptx.globaltimer()
                            cute.arch.mbarrier_wait(xc_bar + kt_u, 0)
                            if cutlass.const_expr(self.prof and self.x_early):
                                if (lane == 0) & (j == 0):
                                    prof_t[bidx, 28] = ptx.globaltimer()
                            x_ca = xcc_addr + kt_u * (N * (self.BK // 2)) + (lane & 7) * 16
                            x_sb = sB_addr + p * (N * (self.BK // 2)) + (lane & 7) * 16
                            x_cw = []
                            for x_k in cutlass.range_constexpr(TE // 4):
                                x_cw.append(
                                    ptx.ld_shared_x2(
                                        x_ca + (4 * x_k + (lane >> 3)) * (self.BK // 2)
                                    )
                                )
                            x_cs = []
                            for x_k in cutlass.range_constexpr(TE // 8):
                                x_cs.append(
                                    s_xcs_w[(kt_u * N + 8 * x_k + (lane >> 2)) * 4 + (lane & 3)]
                                )
                            for x_k in cutlass.range_constexpr(TE // 4):
                                ptx.st_shared_x2(
                                    _sw128(x_sb + (4 * x_k + (lane >> 3)) * (self.BK // 2)),
                                    x_cw[x_k][0],
                                    x_cw[x_k][1],
                                )
                            for x_k in cutlass.range_constexpr(TE // 8):
                                sSFB_w[
                                    (p * CPK + (lane & 3)) * 128 + (8 * x_k + (lane >> 2)) * 4
                                ] = x_cs[x_k]
                            if cutlass.const_expr(self.w_poll):
                                if (lane == 0) & (j == 0):
                                    cute.arch.mbarrier_arrive(wp_bar)
                            if cutlass.const_expr(self.prof):
                                if (lane == 0) & (j == 0):
                                    prof_t[bidx, 33] = ptx.globaltimer()
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            if cutlass.const_expr(self.prof):
                                if (lane == 0) & (j == 0):
                                    prof_t[bidx, 34] = ptx.globaltimer()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(fb)
                            # (this stager's later k-tiles, behind its first unit; KT / S of
                            # them at most, unrolled)
                            if j == p:
                                for c_i in cutlass.range_constexpr(1, -(-self.KT // S)):
                                    c_kt = c_k0 + p + c_i * S
                                    c_kt = _sel(c_kt >= self.KT, c_kt - self.KT, c_kt)
                                    c_take = (p + c_i * S < self.KT) & (
                                        (nw > 0) | (p + c_i * S < KH)
                                    )
                                    if cutlass.const_expr(self.x_early):
                                        c_take = c_take & (s_xcd[c_kt] == 0)
                                    if c_take:
                                        c_gl = lane & 15
                                        c_g = c_kt * self.GPK + c_gl
                                        c_pa = xsf_ptr.toint() + Int64(
                                            c_g * 16 + (c_g // self.GPR) * (H // self.x_pieces)
                                        )
                                        for c_h in cutlass.range_constexpr(self.PH):
                                            c_as = []
                                            for c_j in cutlass.range_constexpr(
                                                c_h * (TE // 2 // self.PH),
                                                (c_h + 1) * (TE // 2 // self.PH),
                                            ):
                                                c_as.append(
                                                    c_pa
                                                    + Int64(
                                                        cutlass.min(2 * c_j + (lane >> 4), T - 1)
                                                    )
                                                    * (2 * H)
                                                )
                                            c_pw = x_poll(c_as, ids_tag)
                                            for c_k in cutlass.range_constexpr(TE // 2 // self.PH):
                                                c_n = 2 * (c_h * (TE // 2 // self.PH) + c_k) + (
                                                    lane >> 4
                                                )
                                                c_m = _sel(T > c_n, -1, 0)
                                                c_lo = (
                                                    Int32(c_pw[2 * c_k] & Int64(0xFFFFFFFF)) & c_m
                                                )
                                                c_hi = (
                                                    Int32(c_pw[2 * c_k + 1] & Int64(0xFFFFFFFF))
                                                    & c_m
                                                )
                                                s_xcc[(c_kt * N + c_n) * 16 + c_gl] = (
                                                    Int64(c_hi) << Int64(32)
                                                ) | (Int64(c_lo) & Int64(0xFFFFFFFF))
                                                s_xcs[(c_kt * N + c_n) * 16 + c_gl] = (
                                                    Int32(
                                                        (c_pw[2 * c_k] >> Int64(32)) & Int64(0xFF)
                                                    )
                                                    & c_m
                                                ).to(cutlass.Uint8)
                                        cute.arch.sync_warp()
                                        if lane == 0:
                                            cute.arch.mbarrier_arrive(xc_bar + c_kt)
                        if cutlass.const_expr(self.x_pieces and not self.x_cache):
                            # ``x_pieces``: no load by TMA. The k-tile's words of every token
                            # straight from the head kernels' exchange rows: lane l takes group
                            # l % 16 of the k-tile (two words, one load) of token 2 i + l // 16
                            # in round i. The warp polls until every word of the tokens below T
                            # carries the call's tag (a token from T on: the last token's words
                            # again), then stages codes and scales, those of the tokens in
                            # [T, TE) as zeros.
                            x_gl = lane & 15
                            x_g = kt_u * self.GPK + x_gl
                            x_pa = xsf_ptr.toint() + Int64(
                                x_g * 16 + (x_g // self.GPR) * (H // self.x_pieces)
                            )
                            # (the pairs of a lane in PH rounds: all 16 of a 32-column bucket
                            # at once are more words than a thread has registers for)
                            for x_h in cutlass.range_constexpr(self.PH):
                                x_as = []
                                for x_i in cutlass.range_constexpr(
                                    x_h * (TE // 2 // self.PH), (x_h + 1) * (TE // 2 // self.PH)
                                ):
                                    x_as.append(
                                        x_pa
                                        + Int64(cutlass.min(2 * x_i + (lane >> 4), T - 1)) * (2 * H)
                                    )
                                x_pw = x_poll(x_as, ids_tag)
                                if cutlass.const_expr(x_h == 0):
                                    if cutlass.const_expr(self.w_poll):
                                        # (w_poll: the CTA's first unit has its tokens' words)
                                        if (lane == 0) & (j == 0):
                                            cute.arch.mbarrier_arrive(wp_bar)
                                    if cutlass.const_expr(self.prof):
                                        # (slot 33: the words of the CTA's first FC1 unit have
                                        # been seen; of its first round where there are two)
                                        if (lane == 0) & (j == 0):
                                            prof_t[bidx, 33] = ptx.globaltimer()
                                    x_sb = sB_addr + p * (N * (self.BK // 2)) + x_gl * 8
                                    x_ss = (p * CPK + (x_gl >> 2)) * SF_ATOM + (x_gl & 3)
                                for x_k in cutlass.range_constexpr(TE // 2 // self.PH):
                                    x_n = 2 * (x_h * (TE // 2 // self.PH) + x_k) + (lane >> 4)
                                    x_m = _sel(T > x_n, -1, 0)
                                    x_lo = Int32(x_pw[2 * x_k] & Int64(0xFFFFFFFF)) & x_m
                                    x_hi = Int32(x_pw[2 * x_k + 1] & Int64(0xFFFFFFFF)) & x_m
                                    ptx.st_shared_u64(
                                        _sw128(x_sb + x_n * (self.BK // 2)),
                                        (Int64(x_hi) << Int64(32))
                                        | (Int64(x_lo) & Int64(0xFFFFFFFF)),
                                    )
                                    sSFB_b[x_ss + x_n * 16] = (
                                        Int32((x_pw[2 * x_k] >> Int64(32)) & Int64(0xFF)) & x_m
                                    ).to(cutlass.Uint8)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            if cutlass.const_expr(self.prof):
                                # (slot 34: the first FC1 unit's tokens are staged)
                                if (lane == 0) & (j == 0):
                                    prof_t[bidx, 34] = ptx.globaltimer()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(fb)
                        if cutlass.const_expr(self.act_sf):
                            # The scales (one word per token and scale atom) come from the copy
                            # in shared memory: a stage's first unit gets them from the MMA
                            # warp, which waits for the copy anyway; a later unit from this
                            # warp, behind the load it has issued and before its arrival.
                            if j < S:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(fb, self.b_bytes)
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, 0, kt_u, 0)],
                                    tBsB[(None, p)],
                                    tma_bar_ptr=fb,
                                )
                            else:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_expect_tx(fb, self.b_bytes)
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, 0, kt_u, 0)],
                                    tBsB[(None, p)],
                                    tma_bar_ptr=fb,
                                )
                                for a_r in cutlass.range_constexpr((TE * CPK + 31) // 32):
                                    a_i = lane + 32 * a_r
                                    a_tk = cutlass.min(a_i // CPK, TE - 1)
                                    if a_i < TE * CPK:
                                        sSFB_w[(p * CPK + a_i % CPK) * 128 + a_tk * 4] = s_xsf[
                                            a_tk * WPT + kt_u * CPK + a_i % CPK
                                        ]
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.sync_warp()
                                if lane == 0:
                                    cute.arch.mbarrier_arrive(fb)
                        if cutlass.const_expr(not self.act_sf and not self.x_pieces):
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(fb, self.b_bytes)
                            cute.copy(
                                tma_b,
                                tBgB[(None, 0, kt_u, 0)],
                                tBsB[(None, p)],
                                tma_bar_ptr=fb,
                            )
                    else:
                        p_rw = r_lo + r2_off + (j - n1)
                        if cutlass.const_expr(self.fc_stride):
                            p_rw = u_b + u_a * (j - n1)
                        e_u = p_rw // KT2
                        kt_u = p_rw - e_u * KT2
                        cute.arch.mbarrier_wait(gen_bar, 0)
                        gen = s_gen[0]
                        if cutlass.const_expr(self.act_words):
                            # ``act_words``: the unit's activations as FC1's epilogues stored
                            # them, taken as the words of the head kernels are (``x_pieces``):
                            # lane l takes group l % 16 of the k-tile (two words, one load) of
                            # token 2 i + l // 16 in round i, of every token of the bucket (FC1
                            # stores them all). The warp polls until every word carries this
                            # call's tag, then stages codes and scales.
                            a_gl = lane & 15
                            a_pa = actw_base + Int64(
                                e_u * (N * WROW) + (kt_u * self.GPK + a_gl) * 16
                            )
                            a_as0 = []
                            for a_i in cutlass.range_constexpr(
                                self.APR if self.act_t else TE // 2 // self.PH
                            ):
                                aw_tk = 2 * a_i + (lane >> 4)
                                if cutlass.const_expr(self.act_t):
                                    aw_tk = cutlass.min(aw_tk, T - 1)
                                a_as0.append(a_pa + Int64(aw_tk * WROW))
                            a_tag = Int32(s_gen[1] & Int64(0x7FFFFF)) + 1
                            # While the words are not there the warp polls one pair a lane, of
                            # the tokens an epilogue warp stores last (the last of the bucket's
                            # lower and upper half): as light as a poll of flags. What it stages
                            # is what the full poll behind it has checked, word by word.
                            # (``act_hint`` = 0 with one pair a lane: the full poll is as light, so it
                            # starts at once instead of a round behind the hint)
                            if cutlass.const_expr(
                                not (self.act_t and self.APR == 1 and not self.act_hint)
                            ):
                                aw_htk = N // 2 - 1 + (lane >> 4) * (N // 2)
                                if cutlass.const_expr(self.act_t):
                                    aw_htk = cutlass.min(aw_htk, T - 1)
                                a_hint([a_pa + Int64(aw_htk * WROW)], a_tag)
                            # (the pairs of a lane in PH rounds, as the x words)
                            for a_h in cutlass.range_constexpr(self.PH):
                                a_as = a_as0
                                if cutlass.const_expr(a_h > 0):
                                    a_as = []
                                    for a_i in cutlass.range_constexpr(
                                        a_h * (TE // 2 // self.PH), (a_h + 1) * (TE // 2 // self.PH)
                                    ):
                                        aw_tk = 2 * a_i + (lane >> 4)
                                        if cutlass.const_expr(self.act_t):
                                            aw_tk = cutlass.min(aw_tk, T - 1)
                                        a_as.append(a_pa + Int64(aw_tk * WROW))
                                a_pw = a_poll(a_as, a_tag)
                                if cutlass.const_expr(a_h == 0):
                                    if cutlass.const_expr(self.w_poll):
                                        # (w_poll: the CTA's first unit is an FC2 unit, and its
                                        # activations are there)
                                        if (lane == 0) & (j == 0):
                                            cute.arch.mbarrier_arrive(wp_bar)
                                    if cutlass.const_expr(self.prof):
                                        if (lane == 0) & (j == n1):
                                            prof_t[bidx, 8] = ptx.globaltimer()
                                    a_sb = sB_addr + p * (N * (self.BK // 2)) + a_gl * 8
                                    a_ss = (p * CPK + (a_gl >> 2)) * SF_ATOM + (a_gl & 3)
                                for a_k in cutlass.range_constexpr(
                                    self.APR if self.act_t else TE // 2 // self.PH
                                ):
                                    a_n = 2 * (a_h * (TE // 2 // self.PH) + a_k) + (lane >> 4)
                                    ptx.st_shared_u64(
                                        _sw128(a_sb + a_n * (self.BK // 2)),
                                        (a_pw[2 * a_k + 1] << Int64(32))
                                        | (a_pw[2 * a_k] & Int64(0xFFFFFFFF)),
                                    )
                                    sSFB_b[a_ss + a_n * 16] = Int32(
                                        (a_pw[2 * a_k] >> Int64(32)) & Int64(0xFF)
                                    ).to(cutlass.Uint8)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(fb)
                        else:
                            # FC2 activations: wait for the 4 FC1 tiles x their epilogue warps
                            # that produce this k-tile.
                            p_ft = kt_u * self.TPK + ((lane // self.EW) & 3)
                            p_fa = flag_base + Int64((e_u * RT + p_ft) * 16 + lane % self.EW) * 8
                            p_ok2 = Int32(0)
                            while p_ok2 == 0:
                                p_ok2 = _sel(
                                    cute.arch.vote_all_sync(ptx.ld_relaxed_gpu_u64(p_fa) == gen),
                                    1,
                                    0,
                                )
                                if cutlass.const_expr(self.gap_flags):
                                    poll_gap(p_ok2 ^ 1)
                            if cutlass.const_expr(self.w_poll):
                                # (w_poll: the CTA's first unit is an FC2 unit, and its
                                # activations are there)
                                if (lane == 0) & (j == 0):
                                    cute.arch.mbarrier_arrive(wp_bar)
                            cute.arch.fence_proxy("async.global")
                            if cutlass.const_expr(self.prof):
                                if (lane == 0) & (j == n1):
                                    prof_t[bidx, 8] = ptx.globaltimer()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    fb, self.b_bytes + self.sfb_bytes
                                )
                            cute.copy(
                                tma_b2,
                                tB2gB[(None, 0, kt_u, e_u)],
                                tB2sB[(None, p)],
                                tma_bar_ptr=fb,
                            )
                            cute.copy(
                                tma_sfb2,
                                tB2gSFB[(None, 0, kt_u, e_u)],
                                tB2sSFB[(None, p)],
                                tma_bar_ptr=fb,
                            )
                j = j + S

        # ------------------------------------------------------------ MMA warps
        for mm in cutlass.range_constexpr(NM):
            if warp_idx == self.mma_warp0 + mm:
                acc_tmem_ptr = tmem.retrieve_ptr(Float32)
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                acc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_base)
                sfa_probe = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols, dtype=self.sf_dtype),
                    blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma,
                        self.mma_tiler,
                        SF_VEC,
                        cute.slice_(sfa_sl, (None, None, None, 0)),
                    ),
                )
                sfa_cols = tcgen05.find_tmem_tensor_col_offset(sfa_probe)
                sfb_probe = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + acc_cols + sfa_cols, dtype=self.sf_dtype),
                    blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma,
                        self.mma_tiler,
                        SF_VEC,
                        cute.slice_(sfb_sl, (None, None, None, 0)),
                    ),
                )
                sfb_cols = tcgen05.find_tmem_tensor_col_offset(sfb_probe)
                self._check_tmem(acc_cols, sfa_cols, sfb_cols)
                sf_off = acc_cols + mm * (sfa_cols + sfb_cols)
                tCtSFA = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + sf_off, dtype=self.sf_dtype), sfa_probe.layout
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(acc_tmem_ptr + sf_off + sfa_cols, dtype=self.sf_dtype),
                    sfb_probe.layout,
                )
                copy_atom_s2t = cute.make_copy_atom(
                    tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), self.sf_dtype
                )
                tCsSFA_c = cute.filter_zeros(sSFA)
                tCtSFA_c = cute.filter_zeros(tCtSFA)
                s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_c)
                thr_s2t_sfa = s2t_sfa.get_slice(0)
                tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                    s2t_sfa, thr_s2t_sfa.partition_S(tCsSFA_c)
                )
                tCtSFA_s2t = thr_s2t_sfa.partition_D(tCtSFA_c)
                tCsSFB_c = cute.filter_zeros(sSFB)
                tCtSFB_c = cute.filter_zeros(tCtSFB)
                s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_c)
                thr_s2t_sfb = s2t_sfb.get_slice(0)
                tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                    s2t_sfb, thr_s2t_sfb.partition_S(tCsSFB_c)
                )
                tCtSFB_s2t = thr_s2t_sfb.partition_D(tCtSFB_c)
                num_kblocks = cute.size(tCrA, mode=[2])
                if cutlass.const_expr(not self.act_sf and not self.x_pieces):
                    cute.arch.mbarrier_wait(x_bar, 0)
                if cutlass.const_expr(self.act_sf):
                    # The activation scales of the FC1 units of this warp's first pass over the
                    # stages, before the first of them is consumed (the units behind them get
                    # theirs from the activation warps).
                    cute.arch.mbarrier_wait(xsf_bar, 0)
                    for f_i in cutlass.range_constexpr((S - mm + NM - 1) // NM):
                        u = mm + f_i * NM
                        f_kt = _sel(u < nw, u - (u // KT) * KT, u - nw + cta_rank * KH)
                        for f_r in cutlass.range_constexpr((TE * CPK + 31) // 32):
                            f_w = lane + 32 * f_r
                            f_tk = cutlass.min(f_w // CPK, TE - 1)
                            if (u < n1) & (f_w < TE * CPK):
                                sSFB_w[(u * CPK + f_w % CPK) * 128 + f_tk * 4] = s_xsf[
                                    f_tk * WPT + f_kt * CPK + f_w % CPK
                                ]
                    cute.arch.fence_proxy("async.shared", space="cta")
                # The activation scales, row-major [T, H / 16]: 4 scale bytes per word, kept in
                # registers and written into a stage's 128x4 scale atoms when its FC1 unit is
                # consumed. Tokens in [T, TE) get zero scales. (With act_sf or x_pieces the
                # stage's activation warp writes them.)
                r_sf = cute.make_rmem_tensor((self.NSF,), Int32)
                xsf_base = xsf_ptr.toint()
                n_sfw = T * WPT
                if cutlass.const_expr(not self.act_sf and not self.x_pieces):
                    for it in cutlass.range_constexpr(self.NSF):
                        m_i = lane + 32 * it
                        r_sf[it] = _sel(
                            m_i < n_sfw,
                            ptx.ld_relaxed_gpu_u32(
                                xsf_base + Int64(cutlass.min(m_i, n_sfw - 1)) * 4
                            ),
                            0,
                        )
                m_j = Int32(mm)
                if cutlass.const_expr(self.ceil in (1, 2)):
                    # Ceiling variants: no product. A stage is released when its unit has landed
                    # (never before the activations are ready: a product could not have run
                    # earlier).
                    cute.arch.mbarrier_wait(x_bar, 0)
                    while m_j < n_tot:
                        cute.arch.mbarrier_wait(f_bar + m_j % S, (m_j // S) & 1)
                        if cutlass.const_expr(self.prof):
                            # (the first units' landings: slots 20 on; x_early has slots 24-26)
                            if (lane == 0) & (m_j < (4 if self.x_early else 10)):
                                prof_t[bidx, 20 + m_j] = ptx.globaltimer()
                            if (lane == 0) & (m_j == 0):
                                prof_t[bidx, 5] = ptx.globaltimer()
                            if (lane == 0) & (m_j < n1) & (m_j + NM >= n1):
                                prof_t[bidx, 6] = ptx.globaltimer()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(e_bar + m_j % S)
                        m_j = m_j + NM
                    if cutlass.const_expr(self.prof):
                        if lane == 0:
                            prof_t[bidx, 10] = ptx.globaltimer()
                    if cutlass.const_expr(self.pdl and self.trig_late == 1):
                        cute.arch.griddepcontrol_launch_dependents()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(done_bar)
                while m_j < n_tot:
                    m_is1 = m_j < n1
                    # Tile index in this CTA's sequence: whole FC1 tiles, the split tile, the
                    # FC2 part.
                    m_ti = _sel(m_j < nw, m_j // KT, _sel(m_is1, hw, nf1))
                    m_prev = m_j - NM
                    m_next = m_j + NM
                    m_tp = _sel(m_prev < nw, m_prev // KT, _sel(m_prev < n1, hw, nf1))
                    m_tn = _sel(m_next < nw, m_next // KT, _sel(m_next < n1, hw, nf1))
                    m_first = _sel((m_prev < 0) | (m_tp != m_ti), 1, 0)
                    m_last = _sel((m_next >= n_tot) | (m_tn != m_ti), 1, 0)
                    m_acc = mm * 2 + (m_ti & 1)
                    if m_first != 0:
                        cute.arch.mbarrier_wait(ae_bar + m_acc, ((m_ti >> 1) + 1) & 1)
                    m_st = m_j % S
                    cute.arch.mbarrier_wait(f_bar + m_st, (m_j // S) & 1)
                    if cutlass.const_expr(self.prof and not self.prof_tail):
                        if (lane == 0) & (m_j < (4 if self.x_early else 10)):
                            prof_t[bidx, 20 + m_j] = ptx.globaltimer()
                    if cutlass.const_expr(self.prof and mm == 0):
                        if (lane == 0) & (m_j == 0):
                            prof_t[bidx, 5] = ptx.globaltimer()
                        if (lane == 0) & (m_j >= n1) & (m_prev < n1):
                            prof_t[bidx, 9] = ptx.globaltimer()
                    m_kt = _sel(m_j < nw, m_j - (m_j // KT) * KT, m_j - nw + cta_rank * KH)
                    if cutlass.const_expr(not self.act_sf and not self.x_pieces):
                        for it in cutlass.range_constexpr(self.NSF):
                            m_idx = lane + 32 * it
                            m_tk = m_idx // WPT
                            m_wk = m_idx - m_tk * WPT
                            if m_is1 & (m_idx < TE * WPT) & (m_wk // CPK == m_kt):
                                sSFB_w[(m_st * CPK + m_wk % CPK) * 128 + m_tk * 4] = r_sf[it]
                        cute.arch.fence_proxy("async.shared", space="cta")
                    tCtAcc = tCtAcc_base[(None, None, None, m_acc)]
                    cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, m_st)], tCtSFA_s2t)
                    cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, m_st)], tCtSFB_s2t)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, m_first == 0)
                    for kb in cutlass.range(num_kblocks, unroll_full=True):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kb, m_st)],
                            tCrB[(None, None, kb, m_st)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(e_bar + m_st)
                    if m_last != 0:
                        with cute.arch.elect_one():
                            tcgen05.commit(af_bar + m_acc)
                        if cutlass.const_expr(self.pdl and self.trig_late == 3 and mm == 0):
                            if m_is1 & (m_next >= n1):
                                cute.arch.griddepcontrol_launch_dependents()
                        if cutlass.const_expr(self.pdl and self.trig_late == 1 and mm == 0):
                            if m_next >= n_tot:
                                cute.arch.griddepcontrol_launch_dependents()
                        if cutlass.const_expr(self.prof and mm == 0):
                            if (lane == 0) & m_is1 & (m_next >= n1):
                                prof_t[bidx, 6] = ptx.globaltimer()
                            if (lane == 0) & (m_j >= n1):
                                prof_t[bidx, 10] = ptx.globaltimer()
                        if cutlass.const_expr(self.prof_tail and mm > 0):
                            # (slots 20 / 21: what 6 / 10 are for the first MMA warp)
                            if (lane == 0) & m_is1 & (m_next >= n1):
                                prof_t[bidx, 20] = ptx.globaltimer()
                            if (lane == 0) & (m_j >= n1):
                                prof_t[bidx, 21] = ptx.globaltimer()
                    m_j = m_next
                # An FC2 half with fewer units than MMA warps: this warp has none of them, but
                # the epilogue reads every warp's accumulator, so hand it an untouched one.
                if cutlass.const_expr(self.ceil in (0, 3)):
                    if (n2c > 0) & (n1 + (mm + NM - n1 % NM) % NM >= n_tot):
                        m_acc2 = mm * 2 + (nf1 & 1)
                        cute.arch.mbarrier_wait(ae_bar + m_acc2, ((nf1 >> 1) + 1) & 1)
                        with cute.arch.elect_one():
                            tcgen05.commit(af_bar + m_acc2)

        # ------------------------------------------------------------ epilogue warps
        if warp_idx < self.EW:
            # (the FC1 scales of the gate rows [0, EL) and of the up rows [EL, 2 EL))
            a1_t = cute.make_tensor(a1_ptr, cute.make_layout(2 * self.EL))
            a2_t = cute.make_tensor(a2_ptr, cute.make_layout(self.EL))
            gsf_t = cute.make_tensor(gsf_ptr, cute.make_layout(1))
            norm = gsf_t[0]
            # The boost B = 2^k of the pairs' factors (SwiGLU has no bound: the caller's k, 0
            # without one). out_scale puts back a2max and the boost behind FC2.
            k_boost = cutlass.min(cutlass.max(boost_log2, Int32(0)), Int32(BOOST_LOG2_MAX))
            boost = ptx.i32_as_f32((127 + k_boost) << 23)
            out_scale = a2max * ptx.i32_as_f32((127 - k_boost) << 23)
            if warp_idx == 0:
                # The pairs' factors per (active expert, token), and per active expert alpha1
                # and (alpha2 / a2max) * boost, for the epilogue warps (read after epi_bar).
                # (zeros for the active experts' rows, 256 factors a round)
                for b_c in cutlass.range(0, nact * TE, 256):
                    for it in cutlass.range_constexpr(8):
                        s_wtab[b_c + lane + 32 * it] = Float32(0.0)
                cute.arch.sync_warp()
                b_pk = cute.make_rmem_tensor((NI,), Int32)
                if cutlass.const_expr(self.ids_mode == IDS_PACK):
                    for it in cutlass.range_constexpr(NI):
                        b_pk[it] = s_ids[cutlass.min(lane + 32 * it, n_ids - 1)]
                    if cutlass.const_expr(self.w_late):
                        # The words with the weights (id, weight bits, tag) follow the ids, in the
                        # place of the plain ids: polled here, where the weights are taken, a
                        # round of all of them until none is another call's. Nothing is polled
                        # where the call has no expert on this rank.
                        b_poll = nact > 0
                        if cutlass.const_expr(self.w_poll):
                            # ``w_poll``: not before the operands of the CTA's first unit are
                            # there (the stage-0 activation warp arrives once a launch, when it
                            # has that unit's tokens' words, its x gate or its FC1 flags), and
                            # not at all in a CTA without a unit, which needs no factor.
                            b_poll = n_tot > 0
                            if b_poll:
                                cute.arch.mbarrier_wait(wp_bar, 0)
                        if b_poll:
                            b_old = Int32(1)
                            while b_old != 0:
                                b_tg = Int32(0)
                                for it in cutlass.range_constexpr(NI):
                                    b_pk[it] = ptx.ld_relaxed_gpu_u32(
                                        ids_base + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 4
                                    )
                                    b_tg = b_tg | (((b_pk[it] >> 26) & 63) ^ ids_tag)
                                b_old = cute.arch.vote_ballot_sync(b_tg != 0)
                                if cutlass.const_expr(self.gap_w):
                                    poll_gap(b_old)
                        if cutlass.const_expr(self.prof):
                            if lane == 0:
                                prof_t[bidx, 32] = ptx.globaltimer()
                if cutlass.const_expr(self.fold_wref):
                    # Every routing slot's weight (all loads in flight together); per token the
                    # largest |w| of its slots on this rank (a token's slots are consecutive: one
                    # or two warp reductions); then every local pair's weight over its token's.
                    b_w = []
                    b_ok = []
                    b_pos = []
                    for it in cutlass.range_constexpr(NI):
                        if cutlass.const_expr(self.ids_mode == IDS_PACK):
                            # (the BF16 bits of the word as the FP32 of the same value)
                            b_w.append(ptx.i32_as_f32(((b_pk[it] >> 10) & 0xFFFF) << 16))
                        else:
                            b_w.append(
                                ptx.ld_relaxed_gpu_bf16_as_f32(
                                    wts_base + Int64(cutlass.min(lane + 32 * it, n_ids - 1)) * 2
                                )
                            )
                    for it in cutlass.range_constexpr(NI):
                        b_e2 = r_id[it] - lo
                        b_in = (lane + 32 * it < n_ids) & (b_e2 >= 0) & (b_e2 < self.EL)
                        b_ec = _sel(b_in, b_e2, 0)
                        b_ok.append(b_in)
                        b_pos.append(
                            _pre_rd(s_pre, b_ec >> 5, PRE8)
                            + cute.arch.popc(s_bm[b_ec >> 5] & ((Int32(1) << (b_ec & 31)) - 1))
                        )
                    for n in cutlass.range_constexpr(TE):
                        b_m = Float32(0.0)
                        for it in cutlass.range_constexpr(
                            (n * TOPK) // 32, ((n + 1) * TOPK - 1) // 32 + 1
                        ):
                            b_m = cute.arch.fmax(
                                b_m,
                                cute.arch.warp_redux_sync(
                                    Float32(
                                        cutlass.select_(
                                            b_ok[it] & ((lane + 32 * it) // TOPK == n),
                                            b_w[it],
                                            Float32(0.0),
                                        )
                                    ),
                                    kind="fmax",
                                    abs=True,
                                ),
                            )
                        if lane == 0:
                            s_wref[n] = b_m
                            s_fac[n] = out_scale * b_m
                    cute.arch.sync_warp()
                    for it in cutlass.range_constexpr(NI):
                        b_tk = cutlass.min((lane + 32 * it) // TOPK, TE - 1)
                        b_rf = s_wref[b_tk]
                        if b_ok[it]:
                            # (a token whose weights on this rank are all zero keeps zero factors)
                            s_wtab[b_pos[it] * TE + b_tk] = Float32(
                                cutlass.select_(b_rf > Float32(0.0), b_w[it] / b_rf, Float32(0.0))
                            )
                else:
                    for it in cutlass.range_constexpr(NI):
                        b_e2 = r_id[it] - lo
                        b_i2 = lane + 32 * it
                        b_in = (b_i2 < n_ids) & (b_e2 >= 0) & (b_e2 < self.EL)
                        if b_in:
                            b_wd = b_e2 >> 5
                            b_pe = _pre_rd(s_pre, b_wd, PRE8) + cute.arch.popc(
                                s_bm[b_wd] & ((Int32(1) << (b_e2 & 31)) - 1)
                            )
                            if cutlass.const_expr(self.ids_mode == IDS_PACK):
                                s_wtab[b_pe * TE + b_i2 // TOPK] = ptx.i32_as_f32(
                                    ((b_pk[it] >> 10) & 0xFFFF) << 16
                                )
                            else:
                                s_wtab[b_pe * TE + b_i2 // TOPK] = ptx.ld_relaxed_gpu_bf16_as_f32(
                                    wts_base + Int64(b_i2) * 2
                                )
                if cutlass.const_expr(not self.fold_wref):
                    if lane < TE:
                        s_fac[lane] = out_scale
                for b_k in cutlass.range(lane, nact, 32):
                    s_ea1[b_k] = a1_t[s_el[b_k]]
                    s_ea1u[b_k] = a1_t[self.EL + s_el[b_k]]
                    # (the boost is a power of two: an exact factor)
                    s_ea2[b_k] = (a2_t[s_el[b_k]] / a2max) * boost
            acc_tmem_ptr = tmem.retrieve_ptr(Float32)
            epi_bar.arrive_and_wait()
            cute.arch.mbarrier_wait(gen_bar, 0)
            gen = s_gen[0]
            # No active expert: nobody else writes the output, so zero this CTA's slice of it.
            if nact == 0:
                # (BF16: 8 bytes per store, like the results: a consumer never sees half a word.)
                epw = 1 if self.OUT_F32 else 4  # elements per store
                wpr = H // epw  # stores per row
                ych = (TE * wpr + G - 1) // G
                for i in cutlass.range(tidx, ych, self.epi_threads):
                    yi = bidx * ych + i
                    if yi < T * wpr:
                        y_r = yi // wpr
                        y_a = out_base + (
                            Int64(y_r) * Int64(out_stride) + Int64((yi - y_r * wpr) * epw)
                        ) * (4 if self.OUT_F32 else 2)
                        if cutlass.const_expr(self.OUT_F32):
                            ptx.st_global_u32(y_a, Int32(0))
                        else:
                            ptx.st_global_u64(y_a, Int64(0))

            # An epilogue warp reads 32 rows (warp % 4) of TW token columns from column tb on.
            TW = self.TW
            ew = tidx // 32
            q = ew % 4
            row = tidx % 128
            tb0 = (ew // 4) * TW
            tb = tb0
            if cutlass.const_expr(TW == 8):
                ld_op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x8, tcgen05.Pack.NONE)
            else:
                ld_op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x16, tcgen05.Pack.NONE)
            acc_e = tiled_mma_epi.make_fragment_C(tiled_mma_epi.partition_shape_C((128, TW)))
            tiled_t2r = tcgen05.make_tmem_copy(
                cute.make_copy_atom(ld_op, Float32), cute.make_tensor(acc_tmem_ptr, acc_e.layout)
            )
            thr_t2r = tiled_t2r.get_slice(row)
            cC = cute.make_identity_tensor((128, TW))
            tTR_cC = thr_t2r.partition_D(tiled_mma_epi.get_slice(0).partition_C(cC))
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, Float32)
            r_sum = cute.make_rmem_tensor((TW,), Float32)
            act_base = act_ptr.toint()
            actsf_base = actsf_ptr.toint()
            x_ptr0 = storage.xbuf.data_ptr()
            x_addr = x_ptr0.toint()
            XV = min(TW, 4)  # tokens per store of a half handed to the peer CTA
            XB = 128 * TW  # bytes of an epilogue warp's 32 rows of a half
            gen32 = Int32(gen & Int64(0xFFFFFFFF))
            r_p2 = cute.make_rmem_tensor((self.MAXP * TW,), Int64)
            if cutlass.const_expr(self.pub_wide):
                # (pub_wide: the other parts' sums of a hidden tile, part by part)
                r_gp = cute.make_rmem_tensor((self.MAXP * TW,), Float32)
                g_miss = Int32(0)
            pub2_base = pub2_ptr.toint()
            n_sent = Int32(0)
            n_recv = Int32(0)
            # ---- this cluster's tiles in order: its FC1 tiles, then its part of an FC2 hidden
            # tile.
            t = Int32(0)
            if cutlass.const_expr(self.fc_stride and self.flag_fence and not self.act_words):
                e_flo = Int32(0)  # this warp's first FC1 tile without a flag
            if cutlass.const_expr(self.ceil in (1, 2)):
                # Ceiling variants: nothing to read; this CTA is done when every unit has landed.
                t = n_til + Int32(0)
                cute.arch.mbarrier_wait(done_bar, 0)
            if cutlass.const_expr(self.ceil == 3):
                # ... with the products: every accumulator is released as soon as it is complete.
                while t < n_til:
                    for mm in cutlass.range_constexpr(NM):
                        cute.arch.mbarrier_wait(af_bar + (mm * 2 + (t & 1)), (t >> 1) & 1)
                        if lane == 0:
                            cute.arch.mbarrier_arrive(ae_bar + (mm * 2 + (t & 1)))
                    t = t + 1
            while t < n_til:
                for ps in cutlass.range_constexpr(self.NPASS):
                    # (pass ps of this warp: its TW token columns from tb on, and its threads'
                    # places in the peer-half buffer)
                    tb = tb0 if ps == 0 else tb0 + ps * (self.EW // 4) * TW
                    x_ti = tidx if ps == 0 else tidx + ps * self.epi_threads
                    is2 = t >= nf1
                    # This CTA's half: the MMA warps' accumulators, added in warp order.
                    for mm in cutlass.range_constexpr(NM):
                        cute.arch.mbarrier_wait(af_bar + (mm * 2 + (t & 1)), (t >> 1) & 1)
                        cute.copy(
                            tiled_t2r,
                            thr_t2r.partition_S(
                                cute.make_tensor(
                                    acc_tmem_ptr + ((mm * 2 + (t & 1)) * N + tb), acc_e.layout
                                )
                            ),
                            tTR_rAcc,
                        )
                        cute.arch.fence_view_async_tmem_load()
                        if cutlass.const_expr(ps == self.NPASS - 1):
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(ae_bar + (mm * 2 + (t & 1)))
                        has = (t < nf1) | (n1 + (mm + NM - n1 % NM) % NM < n_tot)
                        for n in cutlass.range_constexpr(TW):
                            if cutlass.const_expr(mm == 0):
                                r_sum[n] = Float32(cutlass.select_(has, tTR_rAcc[n], Float32(0.0)))
                            else:
                                r_sum[n] = r_sum[n] + Float32(
                                    cutlass.select_(has, tTR_rAcc[n], Float32(0.0))
                                )
                    if cutlass.const_expr(self.prof):
                        if (tidx == 0) & (t == 0):
                            prof_t[bidx, 14] = ptx.globaltimer()
                    if cutlass.const_expr(self.prof_tail):
                        if (tidx == 0) & is2:
                            prof_t[bidx, 35] = ptx.globaltimer()
                    # A whole tile is this CTA's alone. A split FC1 tile and the FC2 part are shared
                    # with the peer CTA: CTA 0 owns the FC1 tile, CTA 1 the FC2 part (its half of
                    # the part's units is the later one, so the peer's half is there when it is done).
                    sender = ((t >= hw) & (t < nf1) & (cta_rank != 0)) | (is2 & (cta_rank == 0))
                    if cutlass.const_expr(self.pub_halves):
                        # ``pub_halves``: in a cluster that publishes its part, CTA 0 publishes its
                        # half itself instead of handing it to CTA 1.
                        h_pub = _sel(kpart > 0, 1, 0)
                        if cutlass.const_expr(self.gather_last):
                            h_pub = _sel(kpart < c2 - 1, 1, 0)
                        sender = ((t >= hw) & (t < nf1) & (cta_rank != 0)) | (
                            is2 & (cta_rank == 0) & (h_pub == 0)
                        )
                    if sender:
                        # Not the tile's owner: hand this half to the peer CTA through its shared
                        # memory, tracked by the peer's mbarrier (it completes when every sender has
                        # arrived and every byte has landed).
                        while not prims.mbarrier_try_wait_parity(
                            xe_bar,
                            (n_sent + 1) & 1,
                            scope=prims.MBarrierScope.CLUSTER,
                            order=prims.MemOrder.RELAXED,
                        ):
                            pass
                        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                        if cutlass.const_expr(self.xfer_bulk):
                            # This warp's 32 rows go into this CTA's own exchange buffer (nothing
                            # of the peer's is in flight to it: a CTA receives before it sends, or
                            # after the peer has read what it sent) and from there to the peer's
                            # in one bulk copy.
                            for n in cutlass.range_constexpr(TW):
                                s_xbuf[x_ti * TW + n] = ptx.f32_as_i32(r_sum[n])
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive_and_expect_tx(xf_bar, XB, peer)
                                ptx.cp_bulk_to_peer(
                                    x_addr + ew * XB, x_addr + ew * XB, XB, xf_bar.toint(), peer
                                )
                        else:
                            # (asynchronous stores from every thread, four tokens a store)
                            cute.arch.mbarrier_arrive_and_expect_tx(xf_bar, 4 * TW, peer)
                            for g in cutlass.range_constexpr(TW // XV):
                                x_val = tuple(ptx.f32_as_i32(r_sum[XV * g + i]) for i in range(XV))
                                cute.arch.store_async_dsmem(
                                    cute.make_ptr(
                                        cutlass.Int32,
                                        (x_ptr0 + (x_ti * TW + XV * g)).toint(),
                                        cute.AddressSpace.smem,
                                        assumed_align=4 * XV,
                                    ),
                                    x_val if XV > 1 else x_val[0],
                                    xf_bar,
                                    peer,
                                )
                        if cutlass.const_expr(ps == self.NPASS - 1):
                            n_sent = n_sent + 1
                        if cutlass.const_expr(self.prof_tail):
                            if (tidx == 0) & is2:
                                prof_t[bidx, 36] = ptx.globaltimer()
                    else:
                        # The part of a hidden tile that gathers the others publishes nothing.
                        publishes = kpart > 0
                        if cutlass.const_expr(self.gather_last):
                            publishes = kpart < c2 - 1
                        if cutlass.const_expr(self.pub_wide and not self.RED_OUT):
                            # ``pub_wide``, the gathering CTA: the first round of the other parts'
                            # words is requested before it waits for its peer's half, so that the
                            # two waits overlap (the words are checked where the parts are added).
                            if is2 & (_sel(publishes, 1, 0) == 0) & (c2 > 1):
                                g_miss = _gather_round(
                                    r_gp,
                                    pub2_base,
                                    cj,
                                    c2,
                                    row,
                                    tb,
                                    gen32,
                                    (N, TW, HT, self.MAXP),
                                    self.pub_halves,
                                    self.gather_last,
                                )
                        takes = t >= hw
                        if cutlass.const_expr(self.pub_halves):
                            # (the half of a published part is not handed over)
                            takes = (t >= hw) & (_sel(is2 & publishes, 1, 0) == 0)
                        if takes:
                            while not prims.mbarrier_try_wait_parity(
                                xf_bar,
                                n_recv & 1,
                                scope=prims.MBarrierScope.CLUSTER,
                                order=prims.MemOrder.RELAXED,
                            ):
                                pass
                            prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                            for n in cutlass.range_constexpr(TW):
                                r_sum[n] = r_sum[n] + ptx.i32_as_f32(s_xbuf[x_ti * TW + n])
                            if cutlass.const_expr(ps == self.NPASS - 1):
                                cute.arch.sync_warp()
                                if lane == 0:
                                    cute.arch.mbarrier_arrive(xe_bar, peer)
                                n_recv = n_recv + 1
                        if cutlass.const_expr(self.prof):
                            if (tidx == 0) & (t == 0):
                                prof_t[bidx, 13] = ptx.globaltimer()
                        if cutlass.const_expr(self.prof_tail):
                            if (tidx == 0) & is2:
                                prof_t[bidx, 36] = ptx.globaltimer()
                        if is2:
                            if cutlass.const_expr(self.RED_OUT == 1):
                                # ---- FC2 hidden tile, ``red_out``: the part's sum with the
                                # token's factor into the output (plain store when sole owner).
                                h_red = ht2 * 128 + q * 32 + lane
                                solo = c2 == 1
                                for n in cutlass.range_constexpr(TW):
                                    if tb + n < T:
                                        o_addr = (
                                            out_base
                                            + (Int64(tb + n) * Int64(out_stride) + Int64(h_red)) * 4
                                        )
                                        o_val = r_sum[n] * s_fac[tb + n]
                                        if solo:
                                            ptx.st_global_f32(o_addr, o_val)
                                        else:
                                            ptx.red_global_add_f32(o_addr, o_val)
                                if cutlass.const_expr(self.prof_tail):
                                    if tidx == 0:
                                        prof_t[bidx, 37] = ptx.globaltimer()
                            if cutlass.const_expr(self.RED_OUT == 0):
                                # ---- FC2 hidden tile: the cluster's part of this rank's partial output.
                                if publishes:
                                    if cutlass.const_expr(self.pub_wide):
                                        # ``pub_wide``: a part's words stand per CTA and row, a thread's
                                        # TW words in a row of 8 TW bytes of the publishing CTA's line:
                                        # four words a store. With ``pub_halves`` both CTAs of the
                                        # cluster are here, each with its own half.
                                        pw = pub2_base + Int64((bidx * 128 + row) * N + tb) * 8
                                        for n4 in cutlass.range_constexpr(TW // 4):
                                            ptx.st_global_x4(
                                                pw + Int64(n4 * 32),
                                                *[
                                                    (Int64(gen32) << Int64(32))
                                                    | (
                                                        Int64(ptx.f32_as_i32(r_sum[4 * n4 + i]))
                                                        & Int64(0xFFFFFFFF)
                                                    )
                                                    for i in range(4)
                                                ],
                                            )
                                        if cutlass.const_expr(self.prof_tail):
                                            if tidx == 0:
                                                prof_t[bidx, 37] = ptx.globaltimer()
                                    if cutlass.const_expr(not self.pub_wide):
                                        # Not the part that gathers: publish it, each word tagged with the
                                        # generation (a word validates itself: no flag, no fence, no reset).
                                        sl = pub2_base + Int64((cj * N + tb) * 128 + row) * 8
                                        for n in cutlass.range_constexpr(TW):
                                            ptx.st_relaxed_gpu_u64(
                                                sl + Int64(n * 1024),
                                                (Int64(gen32) << Int64(32))
                                                | (
                                                    Int64(ptx.f32_as_i32(r_sum[n]))
                                                    & Int64(0xFFFFFFFF)
                                                ),
                                            )
                                        if cutlass.const_expr(self.prof_tail):
                                            if tidx == 0:
                                                prof_t[bidx, 37] = ptx.globaltimer()
                                else:
                                    if c2 > 1:
                                        if cutlass.const_expr(self.pub_wide):
                                            # ``pub_wide``: the first round was requested in front of
                                            # the peer's half (above); further rounds while a word of
                                            # another part is missing. Then the parts in part order,
                                            # as without it.
                                            pending = Int32(cute.arch.vote_any_sync(g_miss != 0))
                                            g_rounds = Int32(1)
                                            while pending != 0:
                                                if cutlass.const_expr(self.gap_parts):
                                                    poll_gap(pending)
                                                g_miss = _gather_round(
                                                    r_gp,
                                                    pub2_base,
                                                    cj,
                                                    c2,
                                                    row,
                                                    tb,
                                                    gen32,
                                                    (N, TW, HT, self.MAXP),
                                                    self.pub_halves,
                                                    self.gather_last,
                                                )
                                                pending = Int32(
                                                    cute.arch.vote_any_sync(g_miss != 0)
                                                )
                                                g_rounds = g_rounds + 1
                                            if cutlass.const_expr(self.prof_tail):
                                                if tidx == 0:
                                                    prof_t[bidx, 37] = ptx.globaltimer()
                                                    prof_t[bidx, 23] = Int64(g_rounds)
                                            if cutlass.const_expr(self.gather_last):
                                                for n in cutlass.range_constexpr(TW):
                                                    g_acc = r_gp[n]
                                                    for kk in cutlass.range_constexpr(1, self.MAXP):
                                                        if kk + 1 < c2:
                                                            g_acc = g_acc + r_gp[kk * TW + n]
                                                    r_sum[n] = g_acc + r_sum[n]
                                            else:
                                                for kk in cutlass.range_constexpr(self.MAXP):
                                                    for n in cutlass.range_constexpr(TW):
                                                        r_sum[n] = r_sum[n] + r_gp[kk * TW + n]
                                        if cutlass.const_expr(not self.pub_wide):
                                            # Gather the other parts (every load of a poll in flight before
                                            # any is checked) and add the tile's parts in part order.
                                            pending = Int32(1)
                                            while pending != 0:
                                                for kk in cutlass.range_constexpr(self.MAXP):
                                                    # (the kk-th of the other parts: behind this one, or in
                                                    # front of it)
                                                    g_cl = cj + (kk + 1) * HT
                                                    if cutlass.const_expr(self.gather_last):
                                                        g_cl = cj - (c2 - 1 - kk) * HT
                                                    if kk + 1 < c2:
                                                        sl = (
                                                            pub2_base
                                                            + Int64((g_cl * N + tb) * 128 + row) * 8
                                                        )
                                                        for n in cutlass.range_constexpr(TW):
                                                            r_p2[kk * TW + n] = (
                                                                ptx.ld_relaxed_gpu_u64(
                                                                    sl + Int64(n * 1024)
                                                                )
                                                            )
                                                    else:
                                                        for n in cutlass.range_constexpr(TW):
                                                            r_p2[kk * TW + n] = Int64(
                                                                gen32
                                                            ) << Int64(32)
                                                miss = Int32(0)
                                                for i in cutlass.range_constexpr(self.MAXP * TW):
                                                    if Int32(r_p2[i] >> Int64(32)) != gen32:
                                                        miss = Int32(1)
                                                pending = Int32(cute.arch.vote_any_sync(miss != 0))
                                                if cutlass.const_expr(self.gap_parts):
                                                    poll_gap(pending)
                                            if cutlass.const_expr(self.prof_tail):
                                                if tidx == 0:
                                                    prof_t[bidx, 37] = ptx.globaltimer()
                                            if cutlass.const_expr(self.gather_last):
                                                for n in cutlass.range_constexpr(TW):
                                                    g_acc = ptx.i32_as_f32(
                                                        Int32(r_p2[n] & Int64(0xFFFFFFFF))
                                                    )
                                                    for kk in cutlass.range_constexpr(1, self.MAXP):
                                                        if kk + 1 < c2:
                                                            g_acc = g_acc + ptx.i32_as_f32(
                                                                Int32(
                                                                    r_p2[kk * TW + n]
                                                                    & Int64(0xFFFFFFFF)
                                                                )
                                                            )
                                                    r_sum[n] = g_acc + r_sum[n]
                                            else:
                                                for kk in cutlass.range_constexpr(self.MAXP):
                                                    for n in cutlass.range_constexpr(TW):
                                                        r_sum[n] = r_sum[n] + ptx.i32_as_f32(
                                                            Int32(
                                                                r_p2[kk * TW + n]
                                                                & Int64(0xFFFFFFFF)
                                                            )
                                                        )
                                    # Lane l holds hidden row 32 * q + l of the tile (w2's rows are the
                                    # hidden channels in their natural order): lanes l .. l + 3 hold four
                                    # consecutive rows. The sum of the experts gets the token's factor:
                                    # what was taken out of every expert's activations, a2max over the
                                    # boost and, with fold_wref, the token's reference weight (0 for a
                                    # token without an expert on this rank: its sums are zeros).
                                    h = ht2 * 128 + q * 32 + lane
                                    for n in cutlass.range_constexpr(TW):
                                        o_v = r_sum[n] * s_fac[tb + n]
                                        if cutlass.const_expr(self.OUT_F32):
                                            if tb + n < T:
                                                ptx.st_global_f32(
                                                    out_base
                                                    + (Int64(tb + n) * Int64(out_stride) + Int64(h))
                                                    * 4,
                                                    o_v,
                                                )
                                        else:
                                            # BF16: 8 bytes per store (a consumer may treat an 8-byte
                                            # word whose upper half is 0x80000000 as empty: -0.0 is
                                            # stored as +0.0).
                                            o_b = ptx.f32_to_bf16_bits(o_v)
                                            o_b = _sel(o_b == 0x8000, 0, o_b)
                                            o_lo = o_b | (cute.arch.shuffle_sync_down(o_b, 1) << 16)
                                            o_hi = cute.arch.shuffle_sync_down(o_lo, 2)
                                            if (lane % 4 == 0) & (tb + n < T):
                                                ptx.st_global_u64(
                                                    out_base
                                                    + (Int64(tb + n) * Int64(out_stride) + Int64(h))
                                                    * 2,
                                                    (Int64(o_hi) << Int64(32))
                                                    | (Int64(o_lo) & Int64(0xFFFFFFFF)),
                                                )
                                    if cutlass.const_expr(self.prof):
                                        if tidx == 96:
                                            prof_t[bidx, 30] = ptx.globaltimer()
                        else:
                            # ---- FC1 tile: SwiGLU, the pair's factor, NVFP4 quantization, store (TE
                            # token columns). Lanes 0-15 hold the gate rows and lanes 16-31 the up
                            # rows of this warp's 16 intermediate columns: one scale block.
                            tau = t0 + _sel(t < hw, cta_rank * hw + t, 2 * hw)
                            if cutlass.const_expr(self.fc_stride):
                                tau = _stride_tile(
                                    t0, t_mul, t_kx, _sel(t < hw, t * t_ka + t_kb, 2 * hw)
                                )
                            e_idx = tau // RT
                            pp = tau - e_idx * RT
                            al1 = s_ea1[e_idx]
                            al1u = s_ea1u[e_idx]
                            al2 = s_ea2[e_idx]
                            if cutlass.const_expr(self.epi_pair):
                                # Two tokens a round: lanes 0-15 compute token j, lanes 16-31 token
                                # j + TW / 2 of the warp's tokens. A half-warp holds one operand
                                # of its token (the gate rows on the lower half, the up rows on the
                                # upper) and takes the other from the lane 16 away; the arithmetic
                                # per element is that of one token per round.
                                lo_h = lane < 16
                                t_off = tb + _sel(lo_h, 0, TW // 2)
                                w_idx = e_idx * TE + t_off
                                c_addr = act_base + Int64(
                                    (e_idx * N + t_off) * (self.I // 2) + 8 * (4 * pp + q)
                                )
                                s_addr = actsf_base + Int64(
                                    (e_idx * self.NCH + pp) * SF_ATOM + t_off * 16 + q
                                )
                                if cutlass.const_expr(self.act_words):
                                    # (the block's two words of the token's row: group 4 * pp + q)
                                    w_addr = act_base + Int64(
                                        (e_idx * N + t_off) * WROW + 16 * (4 * pp + q)
                                    )
                                    w_tag = Int32(s_gen[1] & Int64(0x7FFFFF)) + 1
                                # (``act_t``, 8-column bucket: no round for the columns from B on)
                                for j in cutlass.range_constexpr(
                                    TW // 2 if not self.act_t else min(TW // 2, self.act_t)
                                ):
                                    v_x = cute.arch.shuffle_sync_bfly(
                                        Float32(
                                            cutlass.select_(lo_h, r_sum[j + TW // 2], r_sum[j])
                                        ),
                                        16,
                                    )
                                    gt = Float32(cutlass.select_(lo_h, r_sum[j], v_x)) * al1
                                    up = (
                                        Float32(cutlass.select_(lo_h, v_x, r_sum[j + TW // 2]))
                                        * al1u
                                    )
                                    sg = ptx.rcp_approx(
                                        Float32(1.0) + ptx.ex2_approx(gt * Float32(-LOG2E))
                                    )
                                    a = ((gt * sg) * up) * (al2 * s_wtab[w_idx + j])
                                    m_lo = cute.arch.warp_redux_sync(
                                        Float32(cutlass.select_(lo_h, a, Float32(0.0))),
                                        kind="fmax",
                                        abs=True,
                                    )
                                    m_hi = cute.arch.warp_redux_sync(
                                        Float32(cutlass.select_(lo_h, Float32(0.0), a)),
                                        kind="fmax",
                                        abs=True,
                                    )
                                    amax = Float32(cutlass.select_(lo_h, m_lo, m_hi))
                                    sf = ptx.cvt_e4m3((amax * Float32(1.0 / 6.0)) * norm)
                                    # (an all-zero block: scale 0, multiplier FLT_MAX, codes 0)
                                    mult = ptx.fmin(
                                        ptx.rcp_approx(ptx.e4m3_to_f32(sf)) * norm, Float32(FLT_MAX)
                                    )
                                    code = ptx.cvt_e2m1x2(a * mult, Float32(0.0)) & 0xF
                                    # Element i of the block is bits [4 i, 4 i + 4) of its 8 bytes:
                                    # gathered pairwise, a word per eight lanes, then the block's two
                                    # words on its first lane.
                                    w_8 = code | (cute.arch.shuffle_sync_down(code, 1) << 4)
                                    w_16 = w_8 | (cute.arch.shuffle_sync_down(w_8, 2) << 8)
                                    w_lo = w_16 | (cute.arch.shuffle_sync_down(w_16, 4) << 16)
                                    w_hi = cute.arch.shuffle_sync_down(w_lo, 8)
                                    if cutlass.const_expr(self.act_words):
                                        # ``act_words``: the block as two 8-byte words in one store:
                                        # eight codes each (bits 0-31), the block's scale (32-39, in
                                        # both) and this call's tag (40-63). A word is stored whole,
                                        # so whoever polls it sees this call's or an older one.
                                        w_on = (lane & 15) == 0
                                        if cutlass.const_expr(self.act_t):
                                            w_on = w_on & (t_off + j < T)
                                        if w_on:
                                            w_top = (Int64(sf) << Int64(32)) | (
                                                Int64(w_tag) << Int64(40)
                                            )
                                            ptx.st_global_x2(
                                                w_addr + Int64(j * WROW),
                                                w_top | (Int64(w_lo) & Int64(0xFFFFFFFF)),
                                                w_top | (Int64(w_hi) & Int64(0xFFFFFFFF)),
                                            )
                                    if cutlass.const_expr(not self.act_words):
                                        if (lane & 15) == 0:
                                            # Token row tb + j (+ TW / 2) of the active expert: 8
                                            # bytes of codes at its columns 64 * pp + 16 * q .., and
                                            # the block's scale in the 128x4 layout of the expert's
                                            # [128, I] scales (atom pp, row = token).
                                            ptx.st_global_u64(
                                                c_addr + Int64(j * (self.I // 2)),
                                                (Int64(w_hi) << Int64(32))
                                                | (Int64(w_lo) & Int64(0xFFFFFFFF)),
                                            )
                                            ptx.st_global_u8(s_addr + Int64(j * 16), sf)
                            else:
                                k_lo = Int32(0)
                                k_hi = Int32(0)
                                k_sf = Int32(0)
                                for n in cutlass.range_constexpr(TW):
                                    v = r_sum[n]
                                    gt = v * al1
                                    up = cute.arch.shuffle_sync_down(v, 16) * al1u
                                    sg = ptx.rcp_approx(
                                        Float32(1.0) + ptx.ex2_approx(gt * Float32(-LOG2E))
                                    )
                                    a = ((gt * sg) * up) * (al2 * s_wtab[e_idx * TE + tb + n])
                                    a = Float32(cutlass.select_(lane < 16, a, Float32(0.0)))
                                    amax = cute.arch.warp_redux_sync(a, kind="fmax", abs=True)
                                    sf = ptx.cvt_e4m3((amax * Float32(1.0 / 6.0)) * norm)
                                    # (an all-zero block: scale 0, multiplier FLT_MAX, codes 0)
                                    mult = ptx.fmin(
                                        ptx.rcp_approx(ptx.e4m3_to_f32(sf)) * norm, Float32(FLT_MAX)
                                    )
                                    code = ptx.cvt_e2m1x2(a * mult, Float32(0.0)) & 0xF
                                    # Element i of the block is bits [4 i, 4 i + 4) of its 8 bytes.
                                    sh = code << (4 * (lane & 7))
                                    w_lo = Int32(
                                        cute.arch.warp_redux_sync(_sel(lane < 8, sh, 0), kind="or")
                                    )
                                    w_hi = Int32(
                                        cute.arch.warp_redux_sync(
                                            _sel((lane >= 8) & (lane < 16), sh, 0), kind="or"
                                        )
                                    )
                                    # (lane n stores token n's block)
                                    k_lo = _sel(lane == n, w_lo, k_lo)
                                    k_hi = _sel(lane == n, w_hi, k_hi)
                                    k_sf = _sel(lane == n, sf, k_sf)
                                if lane < TW:
                                    # Token row ``lane`` of the active expert: 8 bytes of codes at its
                                    # columns 64 * pp + 16 * q .., and the block's scale in the 128x4
                                    # layout of the expert's [128, I] scales (atom pp, row = token).
                                    ptx.st_global_u64(
                                        act_base
                                        + Int64(
                                            (e_idx * N + tb + lane) * (self.I // 2)
                                            + 8 * (4 * pp + q)
                                        ),
                                        (Int64(k_hi) << Int64(32))
                                        | (Int64(k_lo) & Int64(0xFFFFFFFF)),
                                    )
                                    ptx.st_global_u8(
                                        actsf_base
                                        + Int64(
                                            (e_idx * self.NCH + pp) * SF_ATOM + (tb + lane) * 16 + q
                                        ),
                                        k_sf,
                                    )
                            if cutlass.const_expr(not self.flag_fence):
                                # Unfenced variant (experiments only): a relaxed flag may be seen
                                # before the data it guards.
                                if lane == 0:
                                    ptx.st_relaxed_gpu_u64(
                                        flag_base + Int64(tau * 16 + ew) * 8, gen
                                    )
                            if cutlass.const_expr(self.prof):
                                if tidx == 0:
                                    prof_t[bidx, 7] = ptx.globaltimer()
                            if cutlass.const_expr(self.prof_tail):
                                # (slot 22: the CTA's first FC1 tile's results stored; 7 is the last's)
                                if (tidx == 0) & (t == 0):
                                    prof_t[bidx, 22] = ptx.globaltimer()
                    if cutlass.const_expr(
                        self.flag_fence and not self.act_words and ps == self.NPASS - 1
                    ):
                        # After this CTA's last FC1 tile: make this warp's activation stores visible
                        # GPU-wide (one fence for all its tiles), then stamp the flags of the tiles
                        # this CTA owns (lane = owned tile). A relaxed flag without the fence may be
                        # seen before the data.
                        if cutlass.const_expr(not self.fc_stride):
                            if t == nf1 - 1:
                                ptx.fence_acq_rel_gpu()
                                e_ft = t0 + _sel(lane < hw, cta_rank * hw + lane, 2 * hw)
                                if (lane < hw) | ((lane == hw) & (odd != 0) & (cta_rank == 0)):
                                    ptx.st_relaxed_gpu_u64(
                                        flag_base + Int64(e_ft * 16 + ew) * 8, gen
                                    )
                        else:
                            # ``fc_stride``: FC2 units of the early experts are waiting for this
                            # tile, so its flags do not wait for the CTA's last FC1 tile where a
                            # fence costs the epilogue nothing: behind its last FC1 tile, and behind
                            # any tile whose successor's accumulators are not all complete yet (the
                            # warp would wait for them). The fence then covers every tile of this
                            # warp that has no flag yet (lane = tile of the CTA's sequence).
                            # The 32-column bucket stamps every tile at once: a successor that
                            # is complete may be the cluster's split tile (seven units), whose
                            # epilogue waits for the peer's half, and the first experts' FC2
                            # units would wait behind that.
                            e_go = Int32(1)
                            if cutlass.const_expr(self.NPASS == 1):
                                if t < nf1 - 1:
                                    e_all = Int32(1)
                                    for mm in cutlass.range_constexpr(NM):
                                        e_all = e_all & _sel(
                                            cute.arch.mbarrier_test_wait(
                                                af_bar + (mm * 2 + ((t + 1) & 1)),
                                                ((t + 1) >> 1) & 1,
                                            ),
                                            1,
                                            0,
                                        )
                                    e_go = _sel(cute.arch.vote_all_sync(e_all != 0), 0, 1)
                            if (t < nf1) & (e_go != 0):
                                ptx.fence_acq_rel_gpu()
                                e_ft = _stride_tile(
                                    t0, t_mul, t_kx, _sel(lane < hw, lane * t_ka + t_kb, 2 * hw)
                                )
                                if (
                                    (lane >= e_flo)
                                    & (lane <= t)
                                    & ((lane < hw) | ((lane == hw) & (odd != 0) & (cta_rank == 0)))
                                ):
                                    ptx.st_relaxed_gpu_u64(
                                        flag_base + Int64(e_ft * 16 + ew) * 8, gen
                                    )
                                e_flo = t + 1
                t = t + 1
            # The peer CTA arrives on this CTA's barrier when it has read the last partial sent
            # to it: stay alive until then (a remote arrive on an exited CTA faults).
            while not prims.mbarrier_try_wait_parity(
                xe_bar,
                (n_sent + 1) & 1,
                scope=prims.MBarrierScope.CLUSTER,
                order=prims.MemOrder.RELAXED,
            ):
                pass
            prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    prof_t[bidx, 11] = ptx.globaltimer()

            tmem.relinquish_alloc_permit()
            epi_bar.arrive_and_wait()
            tmem.free(acc_tmem_ptr)
            # This CTA's call counter: every CTA of the grid adds one per call, so all CTAs agree
            # on the generation of a call without communicating.
            if tidx == 0:
                ptx.st_relaxed_gpu_u64(cnt_addr, gen)
                if bidx == 0:
                    ptx.st_relaxed_gpu_u64(cnt_addr + 8, Int64(k_boost))
                if cutlass.const_expr(self.act_words):
                    # (the words' counter, and on the first CTA the generation of the last call
                    # that stored words: the host tells from it which form holds FC1's results)
                    ptx.st_relaxed_gpu_u64(cnt_addr + 16, s_gen[1])
                    if bidx == 0:
                        ptx.st_relaxed_gpu_u64(cnt_addr + 24, gen)
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    prof_t[bidx, 12] = ptx.globaltimer()
                    prof_t[bidx, 16] = Int64(n1)
                    prof_t[bidx, 17] = Int64(n2)
                    prof_t[bidx, 18] = Int64(nact)


SmallMoeNvfp4Kernel.kernel.set_name_prefix(
    SmallMoeNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
