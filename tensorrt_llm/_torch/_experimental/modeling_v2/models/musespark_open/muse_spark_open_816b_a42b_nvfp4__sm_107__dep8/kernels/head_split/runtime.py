# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ctx_head_split`` inside the forward (v1 placement): per global layer, in the layer's
eager attention break (outside every a2a window):

owner (the plan's split chunk is in this rank's FUSE call): after the engine preprocess + query fold
(``BoundFuse.prepare``)
  1. side stream ``pk``: one SM gather of every share's 2 KV heads of the chunk's sub-pages (compact order K0, V0, K1,
     ...) into the local staging, ``sink.gather_ctas`` CTAs (``TLLM_HEAD_SPLIT_GATHER_CTAS``, default 32; same bytes for
     any count);
  2. copy-engine stream ``ce``: per share, wait the helper's "parity free" word, push K / V (one contiguous copy), the
     share's 16 query heads (one 2-D copy) and the call's scale words (bmm1 x 2, bmm2) into the helper's fabric receive
     slot, then the data flag (one-thread write kernel: cuStreamWriteValue32 refuses a peer's MNNVL word);
  3. compute stream: waits for the push (its last data flag written), then FUSE over the call's units minus the moved
     heads of the chunk, then wait every helper's done flag and copy the returned O columns from the fabric O staging
     into the attention output rows. The wait is load-bearing for latency: FUSE is persistent with one CTA per SM
     holding the whole register file, so a flag-write kernel queued behind a running FUSE gets no SM until FUSE's CTAs
     retire -- the helpers' data flags landed only at the end of the owner's FUSE (traces: +5..+9
     ms per helper layer); behind the wait they land after the gather and copies.
  Direct gather (``TLLM_HEAD_SPLIT_DIRECT_GATHER=1``): no staging and no K / V copy. On ``ce`` (after the
  compute stream's preprocess), per share: wait the helper's "parity free" credit, then ONE gather launch
  (``sink.gather_ctas`` CTAs) of that share's 2 heads straight into the helper's receive slot (SM stores to the peer,
  the same bytes at the same offset as the copy-engine push), then the queries, scale words and data flag as above. The
  flag kernel runs after the gather grid on the same stream and starts with ``__threadfence_system``: the gather's peer
  stores precede the flag at system scope (stream order + a cumulative fence = release; the helper's wait on its own
  word is the acquire). The credit is waited BEFORE the first store into the slot, so a helper still reading the
  previous use of that parity is never overwritten.
helper (also in a pad / dummy forward): after the layer's own attention, per received share wait the data flag,
  one FUSE launch (compact pool [2 np, 2, 32, 64], compact queries [n, 16, 64]) into the owner's fabric O staging, done
  flag.
every rank of an accepted plan step: after the layer's work, "parity p free" to every rank (one write kernel per layer).

Several shares of one owner may go to one helper (``TLLM_HEAD_SPLIT_MULTI=1``): the flag words stay one per (owner,
helper, parity) -- the owner writes the data flag once, after the LAST share it pushes to that helper (the copy-engine
stream is FIFO, so every earlier copy has landed), the helper waits for it once before the owner's first share on it,
runs that owner's shares back to back and writes the done flag once after the last; the owner's collect waits once per
distinct helper. With distinct helpers (every share the last and first of its pair) the op sequence is exactly the one
above.

Flag tokens are ``plan.step x 16 + global index + 1`` (identical on all ranks, monotonic; waits are >=), so no flag is
ever reset. Receive / O slots are double-buffered by global-layer parity; a pusher's credit for (step, g) is the
helper's "parity free" token of the previous accepted use of that parity: (step, g - 2), or (last accepted step, 14 /
15). Waits are on this rank's own words: a stream memory op when the device takes one on a fabric word (checked at
install), else a one-thread spin kernel. Nothing here runs without an accepted plan: every other step is today's path,
bitwise."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import torch

from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from . import sink as _sink

#: Global (NoPE) layers of the model (every fourth counted from the last of 62: 1, 5, ..., 61); the install checks it.
NUM_GLOBAL = 16
#: The installed runtime of this process (``BoundFuse.attend`` reads it), or None.
ACTIVE: Optional["HeadSplitRuntime"] = None
#: Seconds between engagement lines.
REPORT_S = 60.0
#: Owner steps whose push-census events may wait for completion (TLLM_HEAD_SPLIT_PUSH_CENSUS); older ones are dropped
#: and counted.
CENSUS_PENDING = 256
#: Flag words per rank (int32): data[src][parity] at 0, done[helper][parity] at 64, free[helper][parity] at 128.
DATA_W, DONE_W, FREE_W, FLAG_WORDS = 0, 64, 128, 1024


class OwnerCall:
    """The split chunk's place in this rank's FUSE call of one global layer (set by ``Dep8Attention._attn_impl``)."""

    __slots__ = ("gidx", "index", "row0", "new_len", "kv_len")

    def __init__(self, gidx: int, index: int, row0: int, new_len: int, kv_len: int) -> None:
        self.gidx, self.index, self.row0, self.new_len, self.kv_len = (
            gidx,
            index,
            row0,
            new_len,
            kv_len,
        )


class HeadSplitRuntime:
    """One per rank (``text_model._d8_head_split``)."""

    def __init__(
        self,
        sink: "_sink.HeadSplitSink",
        mapping: Any,
        fuse_op: Any,
        global_layers: Sequence[int],
        buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """``buffers``: (rx, ox, fl) uint8 ``[world, bytes]`` views in place of the MNNVL fabric (single-GPU loop-back
        tests: two runtimes of ranks 0 / 1 on one device share them); None allocates the fabric (collective)."""
        from ...ops.attention._head_split.library import library

        self.sink, self.rank, self.world = sink, int(mapping.tp_rank), int(mapping.tp_size)
        self.lib = library()
        self.fuse_op = fuse_op
        self.mma_k: Optional[int] = (
            None  # the served FUSE build's MMA K (the owner call's kernel; helpers: mma_k_of)
        )
        self.mma_k_of = lambda: None  # set by install: the global layers' FUSE kernel's MMA K
        #: A+ (ctx lever mi_head_split): (q, pool, n, d, words, out) -> True when MI ran the share, else FUSE runs
        #: it
        self.mi_helper: Optional[Callable] = None
        from torch.utils._python_dispatch import _disable_current_modes

        # the engine constructs the model under MetaInitMode (torch.empty -> meta, a null data_ptr): allocate and zero
        # every buffer the kernels address through raw pointers with the dispatch modes off (as FUSE's warm_up does)
        with _disable_current_modes():
            self._alloc(sink, mapping, buffers)
        for t in (self.rx, self.ox, self.fl, self.staging):
            if t.is_meta or t.data_ptr() == 0:
                raise RuntimeError(
                    f"{TAG} dep8 ctx_head_split: a buffer was allocated as a meta tensor"
                )
        self.wait_mode = self._probe_wait_mode()
        self.gidx = {int(layer): i for i, layer in enumerate(sorted(global_layers))}
        self.last_accepted_step: Optional[int] = None
        self._local = threading.local()
        self._cache: Dict[Tuple, Any] = {}
        self.counters = {
            "split_layers_owner": 0,
            "split_layers_helper": 0,
            "pushed_bytes": 0,
            "steps": 0,
            "degraded": 0,
            "forced_fuse": 0,
        }
        self._report_t = time.monotonic()
        self._digests_logged = 0
        logger.info(
            f"{TAG} dep8 ctx_head_split installed: fabric rx {2 * sink.rx_cap >> 20} MiB + O "
            f"{2 * sink.o_cap >> 20} MiB, "
            f"local staging {sink.stg_cap >> 20} MiB, flag waits "
            f"{'stream memory op' if self.wait_mode == 0 else 'spin kernel'}, "
            f"global layers {sorted(self.gidx)} (allocated at construction, before the KV memory profiling); free HBM "
            f"{torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB"
        )

    def _alloc(self, sink: "_sink.HeadSplitSink", mapping: Any, buffers: Optional[Tuple]) -> None:
        if buffers is None:
            from tensorrt_llm._mnnvl_utils import MnnvlMemory

            MnnvlMemory.initialize()
            self._mems = (
                MnnvlMemory(mapping, 2 * sink.rx_cap),
                MnnvlMemory(mapping, 2 * sink.o_cap),
                MnnvlMemory(mapping, 4 * FLAG_WORDS),
            )
            # [world, 2 x rx_cap], [world, 2 x o_cap], [world, 4 x FLAG_WORDS] (int32 words)
            self.rx, self.ox, self.fl = (m.as_torch_strided_tensor(torch.uint8) for m in self._mems)
        else:
            self.rx, self.ox, self.fl = buffers
        self.fl[self.rank].zero_()
        self.staging = torch.empty(sink.stg_cap, dtype=torch.uint8, device="cuda")
        self.ce = torch.cuda.Stream()
        self.pk = torch.cuda.Stream()
        torch.cuda.synchronize()
        if buffers is None:
            MnnvlMemory.get_comm(mapping).barrier()

    # -- flags ---------------------------------------------------------------------------------------------------
    def _probe_wait_mode(self) -> int:
        """0 if cuStreamWaitValue32 takes this rank's own fabric word (an already-met wait), else 1 (spin kernel)."""
        s = torch.cuda.Stream()
        r = self.lib.lib.dep8_hs_flag_wait(
            self._word(self.rank, FLAG_WORDS - 1), 0, 0, s.cuda_stream
        )
        s.synchronize()
        return 0 if r == 0 else 1

    def _word(self, owner: int, index: int) -> int:
        return self.fl[owner].data_ptr() + 4 * index

    def _wait(self, stream: torch.cuda.Stream, index: int, token: int) -> None:
        self.lib.call(
            "dep8_hs_flag_wait",
            self._word(self.rank, index),
            token,
            self.wait_mode,
            stream.cuda_stream,
        )

    def _write(self, stream: torch.cuda.Stream, owner: int, index: int, token: int) -> None:
        self.lib.call("dep8_hs_flag_write", self._word(owner, index), token, stream.cuda_stream)

    @staticmethod
    def token(step: int, gidx: int) -> int:
        return (int(step) * NUM_GLOBAL + int(gidx) + 1) & 0xFFFFFFFF

    def _credit(self, step: int, gidx: int) -> int:
        """The helper "parity free" token a push of (step, gidx) waits for (0: no earlier use of the parity)."""
        if gidx >= 2:
            return self.token(step, gidx - 2)
        if self.last_accepted_step is None:
            return 0
        return self.token(self.last_accepted_step, NUM_GLOBAL - 2 + gidx)

    # -- step ----------------------------------------------------------------------------------------------------
    def role(self) -> Optional["_sink.Role"]:
        return self.sink.role

    def end_step(self) -> None:
        """After the forward's last global layer: remember the accepted step (parity credits across steps) and consume
        the role (a later forward without set_plan never replays it)."""
        role = self.sink.role
        if role is not None:
            self.last_accepted_step = role.step
            self.counters["steps"] += 1
            self.sink.role = None
        if self.sink.push_census:
            self._census_close(role)
        now = time.monotonic()
        if now - self._report_t >= REPORT_S:
            self._report_t = now
            logger.info(engagement_line(self))

    def _census_close(self, role: Optional["_sink.Role"]) -> None:
        """TLLM_HEAD_SPLIT_PUSH_CENSUS (log-only): queue this step's owner-push events, then log every queued step whose
        events completed (``Event.query``: never a host sync), one INFO line per owner step; at most CENSUS_PENDING
        steps wait."""
        import collections

        layers, self._census_layers = getattr(self, "_census_layers", None) or [], []
        pending = getattr(self, "_census_pending", None)
        if pending is None:
            pending = self._census_pending = collections.deque()
        if layers and role is not None and role.chunk is not None:
            pending.append((role.step, role.chunk, len(role.outgoing), layers))
            if len(pending) > CENSUS_PENDING:
                pending.popleft()
                self.counters["census_dropped"] = self.counters.get("census_dropped", 0) + 1
        while pending and pending[0][3][-1][1].query():
            step, (_, d, n), k, evs = pending.popleft()
            ms = [a.elapsed_time(b) for a, b in evs]
            self.counters["census_steps"] = self.counters.get("census_steps", 0) + 1
            self.counters["census_ms"] = self.counters.get("census_ms", 0.0) + sum(ms)
            logger.info(
                f"{TAG} dep8 ctx_head_split push census: rank {self.rank} step {step} "
                f"prefix {d} new {n} shares {k} path "
                f"{'direct' if self.sink.direct_gather else 'staged'} ctas "
                f"{self.sink.gather_ctas} layers {len(ms)} owner "
                f"push stall {sum(ms):.3f} ms (mean {sum(ms) / len(ms):.3f}, max {max(ms):.3f} ms / layer)"
            )

    def owner_call_for(self, role: "_sink.Role", md: Any, gidx: int) -> OwnerCall:
        """The split chunk's place in this rank's context call (attention-metadata order).

        Raises:
            RuntimeError: the chunk is not in the call, or its lengths differ from the plan's (a plan / batch mismatch:
                a bug, never a load condition).
        """
        rid, d, n = role.chunk
        count = int(md.num_contexts)
        ids = [int(x) & _sink.REQ_ID_MASK for x in (md.request_ids or [])[:count]]
        q_lens = [int(x) for x in md.prompt_lens_cpu_runtime[:count].tolist()]
        kv_lens = [int(x) for x in md.kv_lens_runtime[:count].tolist()]
        if rid not in ids:
            raise RuntimeError(
                f"{TAG} dep8 ctx_head_split: step {role.step}: split request {rid} "
                f"is not in this rank's "
                f"context call {ids}"
            )
        i = ids.index(rid)
        if q_lens[i] != n or kv_lens[i] != d + n:
            raise RuntimeError(
                f"{TAG} dep8 ctx_head_split: step {role.step}: request {rid} has (new {q_lens[i]}, kv "
                f"{kv_lens[i]}) in the call, the plan says (new {n}, kv {d + n})"
            )
        return OwnerCall(gidx, i, sum(q_lens[:i]), n, d + n)

    # -- owner ---------------------------------------------------------------------------------------------------
    def set_owner_call(self, call: Optional[OwnerCall]) -> None:
        self._local.call = call

    def owner_call(self) -> Optional[OwnerCall]:
        return getattr(self._local, "call", None)

    @staticmethod
    def owner_units(
        units_host: torch.Tensor,
        call: OwnerCall,
        kept: int,
        cache: Dict,
        order: Optional[Any] = None,
    ) -> torch.Tensor:
        """The call's units minus the moved KV heads of the split request (device tensor; in ``order``'s order when
        given: ``BoundFuse.order``, the kernel's balanced order for the smaller list), cached in ``cache`` -- the call's
        own ``BoundFuse`` dict, so a filtered list never outlives the unit list it was cut from."""
        key = (call.index, kept)
        dev = cache.get(key)
        if dev is None:
            keep = ~((units_host[:, 0] == call.index) & (units_host[:, 1] >= kept))
            sel = units_host[keep]
            if order is not None:
                sel = order(sel)
            dev = maybe_pin_memory(sel.contiguous()).to("cuda", non_blocking=True)
            cache[key] = dev
        return dev

    def owner_push(
        self,
        role: "_sink.Role",
        call: OwnerCall,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        q: torch.Tensor,
        bmm1: torch.Tensor,
        bmm2: torch.Tensor,
        mma_k: int,
    ) -> None:
        """Gather + push every share of the split chunk for this layer, then the compute stream waits for the push (the
        kept-heads FUSE launched next would otherwise starve the data-flag kernels of SMs; module docstring, step 3)."""
        self.mma_k = int(mma_k)
        self._local.pushed = True
        cur = torch.cuda.current_stream()
        census = self.sink.push_census and not torch.cuda.is_current_stream_capturing()
        if census:  # log-only (TLLM_HEAD_SPLIT_PUSH_CENSUS): the compute stream arrives at the push
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record(cur)
        n, kv = call.new_len, call.kv_len
        pages = -(-kv // _sink.PAGE)
        nsub = 2 * pages
        share_kv = nsub * _sink.SHARE_SUB_BYTES
        k = len(role.outgoing)
        if k * share_kv > self.sink.stg_cap:
            raise RuntimeError(
                f"{TAG} dep8 ctx_head_split: owner staging {k * share_kv} > "
                f"{self.sink.stg_cap} bytes (the sink "
                "checks this)"
            )
        row = block_tables[call.index]  # [2, max_pages] int32: K / V sub-page ids
        sub = row[:, :pages].t().contiguous().view(-1)  # K0, V0, K1, V1, ... (device, no host sync)
        heads = self._heads(tuple(o.first_kv_head for o in role.outgoing))
        tok = self.token(role.step, call.gidx)
        par = call.gidx & 1
        ctas, direct = self.sink.gather_ctas, self.sink.direct_gather
        if not getattr(
            self, "_push_path_logged", False
        ):  # first use: the served log proves the value every rank ran
            self._push_path_logged = True
            how, tail = (
                (
                    f"SM gather straight into the helpers' receive slots "
                    f"({_sink.DIRECT_GATHER_ENV}=1), one launch per "
                    "share,",
                    f"queries and scale words by copy engine, {k} shares",
                )
                if direct
                else ("SM gather into the local staging", f"copy-engine push of {k} shares")
            )
            logger.info(
                f"{TAG} dep8 ctx_head_split owner push path ENGAGED: rank {self.rank} step {role.step} layer "
                f"{call.gidx}: {how} with {ctas} CTAs ({_sink.GATHER_CTAS_ENV}, default {_sink.GATHER_CTAS}), "
                f"{tail}, {nsub} sub-pages each"
            )
        if direct:
            # the chunk's K / V of this layer, q / scales folded, sub-page ids
            self.ce.wait_stream(cur)
        else:
            self.pk.wait_stream(cur)
            self.pk.wait_stream(self.ce)  # the staging's previous push is done
            self.lib.call(
                "dep8_hs_gather",
                self.staging.data_ptr(),
                share_kv,
                kv_pool.data_ptr(),
                sub.data_ptr(),
                heads.data_ptr(),
                nsub,
                k,
                ctas,
                self.pk.cuda_stream,
            )
            sub.record_stream(self.pk)
            self.ce.wait_stream(self.pk)
            # q / scales folded; this owner's O staging of g - 2 consumed
            self.ce.wait_stream(cur)
        credit = self._credit(role.step, call.gidx)
        q_rows = q.view(q.shape[0], -1)[call.row0 : call.row0 + n]  # [n, 128 x 64] e4m3 bytes
        for j, o in enumerate(role.outgoing):
            if credit:  # the helper's slot of this parity is free: BEFORE any byte of this share is stored into it
                self._wait(self.ce, FREE_W + 2 * o.helper + par, credit)
            base = self.rx[o.helper].data_ptr() + par * self.sink.rx_cap + o.rx_offset
            if direct:  # share j's 2 heads (heads[j]) straight into the slot: the staged layout, SM stores to the peer
                self.lib.call(
                    "dep8_hs_gather",
                    base,
                    share_kv,
                    kv_pool.data_ptr(),
                    sub.data_ptr(),
                    heads.data_ptr() + 4 * j,
                    nsub,
                    1,
                    ctas,
                    self.ce.cuda_stream,
                )
            else:
                self.lib.call(
                    "dep8_hs_copy2d",
                    base,
                    share_kv,
                    self.staging.data_ptr() + j * share_kv,
                    share_kv,
                    share_kv,
                    1,
                    self.ce.cuda_stream,
                )
            qdst = base + share_kv
            self.lib.call(
                "dep8_hs_copy2d",
                qdst,
                16 * 64,
                q_rows.data_ptr() + 8 * o.first_kv_head * 64,
                q_rows.stride(0),
                16 * 64,
                n,
                self.ce.cuda_stream,
            )
            sdst = qdst + n * 16 * 64
            self.lib.call("dep8_hs_copy2d", sdst, 8, bmm1.data_ptr(), 8, 8, 1, self.ce.cuda_stream)
            self.lib.call(
                "dep8_hs_copy2d", sdst + 8, 4, bmm2.data_ptr(), 4, 4, 1, self.ce.cuda_stream
            )
            # one data flag per (owner, helper), after the helper's last share: every earlier store of that helper's
            # shares (copy engine or, with the direct gather, SM) precedes it in ce's order; the write kernel's leading
            # __threadfence_system releases them
            if o.last_to_helper:
                self._write(self.ce, o.helper, DATA_W + 2 * self.rank + par, tok)
        if direct:
            sub.record_stream(self.ce)
            heads.record_stream(self.ce)
            self.counters["direct_layers_owner"] = self.counters.get("direct_layers_owner", 0) + 1
        for t in (q, bmm1, bmm2, block_tables, kv_pool):
            t.record_stream(self.ce)
        if (
            census
        ):  # ... and ce has written the last data flag: the owner's synchronous stall of this layer
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record(self.ce)
            census_layers = getattr(self, "_census_layers", None)
            if census_layers is None:
                census_layers = self._census_layers = []
            census_layers.append((ev0, ev1))
        cur.wait_stream(self.ce)  # every data flag written before the kept FUSE takes the SMs
        self.counters["split_layers_owner"] += 1
        self.counters["pushed_bytes"] += k * (share_kv + n * 1024)
        pairs = sum(1 for o in role.outgoing if o.last_to_helper)
        # several shares to one helper: counted, and the first one proves the path ran (served-log engagement)
        if pairs != k:
            self.counters["multi_layers_owner"] = self.counters.get("multi_layers_owner", 0) + 1
            self.counters["multi_shares_owner"] = self.counters.get("multi_shares_owner", 0) + (
                k - pairs
            )
            if not getattr(self, "_multi_logged_owner", False):
                self._multi_logged_owner = True
                logger.info(
                    f"{TAG} dep8 ctx_head_split multi-share ENGAGED in the forward "
                    f"(owner): rank {self.rank} step {role.step} "
                    f"layer {call.gidx}: {k} shares to {pairs} helpers, {pairs} data flags"
                )

    def owner_degrade(self, role: "_sink.Role", gidx: int, why: str) -> None:
        """The owner's call of this layer could not split (no FUSE call, or the chunk not found): its own unsplit call
        already wrote every head, so release the helpers without data -- credits, data flags, then wait their done flags
        (their output lands in the O staging, unread) -- instead of letting 8 ranks hang. Counted, WARNING once."""
        cur = torch.cuda.current_stream()
        tok, par = self.token(role.step, gidx), gidx & 1
        self.ce.wait_stream(cur)
        credit = self._credit(role.step, gidx)
        for o in role.outgoing:
            if credit:
                self._wait(self.ce, FREE_W + 2 * o.helper + par, credit)
            if o.last_to_helper:
                self._write(self.ce, o.helper, DATA_W + 2 * self.rank + par, tok)
        for o in role.outgoing:
            if o.last_to_helper:  # one done flag per helper
                self._wait(cur, DONE_W + 2 * o.helper + par, tok)
        if not self.counters["degraded"]:
            logger.warning(
                f"{TAG} dep8 ctx_head_split: step {role.step} layer {gidx}: the owner's "
                f"call did not split ({why}); "
                "the layer ran unsplit and released its helpers (counted as degraded; one warning)"
            )
        self.counters["degraded"] += 1

    def log_digest(self, role: "_sink.Role") -> None:
        """Contract rule 4 without a collective inside the forward: every rank logs the plan digest of its first 10
        split steps and every 1,000th (the readout compares the 8 ranks' lines)."""
        if self._digests_logged < 10 or role.step % 1000 == 0:
            self._digests_logged += 1
            logger.info(
                f"{TAG} dep8 ctx_head_split: rank {self.rank} step {role.step} plan digest {role.digest:#010x} "
                f"owner {role.chunk is not None} kept {role.kept_heads} shares out {len(role.outgoing)} in "
                f"{len(role.incoming)}"
            )

    def owner_collect(self, role: "_sink.Role", call: OwnerCall, rows: torch.Tensor) -> None:
        """On the compute stream after the kept-heads FUSE: wait every helper's done flag, copy the returned O columns
        in."""
        cur = torch.cuda.current_stream()
        tok, par, n = self.token(role.step, call.gidx), call.gidx & 1, call.new_len
        for o in role.outgoing:
            if o.last_to_helper:  # one done flag per helper, written after its last share
                self._wait(cur, DONE_W + 2 * o.helper + par, tok)
        for o in role.outgoing:
            src = self.ox[
                self.rank,
                par * self.sink.o_cap + o.o_offset : par * self.sink.o_cap + o.o_offset + n * 2048,
            ]
            cols = slice(8 * o.first_kv_head * 64, 8 * (o.first_kv_head + 2) * 64)
            rows[call.row0 : call.row0 + n, cols].copy_(src.view(torch.bfloat16).view(n, 1024))

    # -- helper --------------------------------------------------------------------------------------------------
    def helper_run(self, role: "_sink.Role", gidx: int) -> None:
        """After this layer's own attention, on the compute stream: every received share of this layer."""
        cur = torch.cuda.current_stream()
        tok, par = self.token(role.step, gidx), gidx & 1
        for inc in role.incoming:
            n, d = inc.new_len, inc.prefix_len
            pages = -(-(d + n) // _sink.PAGE)
            share_kv = 2 * pages * _sink.SHARE_SUB_BYTES
            off = par * self.sink.rx_cap + inc.rx_offset
            slot = self.rx[self.rank, off : off + share_kv + n * 1024 + _sink.SCALE_PAD]
            pool = slot[:share_kv].view(torch.float8_e4m3fn).view(2 * pages, 2, _sink.PAGE, 64)
            q = slot[share_kv : share_kv + n * 1024].view(torch.float8_e4m3fn).view(n, 16, 64)
            words = slot[share_kv + n * 1024 : share_kv + n * 1024 + 12].view(torch.float32)
            out = self.ox[
                inc.owner,
                par * self.sink.o_cap + inc.o_offset : par * self.sink.o_cap
                + inc.o_offset
                + n * 2048,
            ]
            # one data flag per (owner, helper): it covers every share of this owner on this rank
            if inc.first_of_owner:
                self._wait(cur, DATA_W + 2 * inc.owner + par, tok)
            rows = out.view(torch.bfloat16).view(n, 1024)
            # A+ (mi_head_split), else FUSE
            if self.mi_helper is None or not self.mi_helper(q, pool, n, d, words, rows):
                bt, reqs, units = self._helper_tables(n, d)
                self.fuse_op(
                    q=q,
                    kv_pool=pool,
                    block_tables=bt,
                    reqs=reqs,
                    units=units,
                    bmm1=words[:2],
                    bmm2=words[2:3],
                    out=rows,
                    mma_k=self.mma_k or self.mma_k_of(),
                )
            if (
                inc.last_of_owner
            ):  # one done flag per (helper, owner), after the owner's last share on this rank
                self._write(cur, inc.owner, DONE_W + 2 * self.rank + par, tok)
            self.counters["split_layers_helper"] += 1
            if inc.first_of_owner and not inc.last_of_owner:
                self.counters["multi_groups_helper"] = (
                    self.counters.get("multi_groups_helper", 0) + 1
                )
                if not getattr(self, "_multi_logged_helper", False):
                    self._multi_logged_helper = True
                    logger.info(
                        f"{TAG} dep8 ctx_head_split multi-share ENGAGED in the forward "
                        f"(helper): rank {self.rank} step "
                        f"{role.step} layer {gidx}: several shares of owner {inc.owner} on "
                        f"this rank behind one data flag"
                    )

    def parity_free(self, role: "_sink.Role", gidx: int) -> None:
        """Every rank of an accepted step, after the layer's work: this rank's receive parity is free again."""
        cur = torch.cuda.current_stream()
        tok, par = self.token(role.step, gidx), gidx & 1
        for r in range(self.world):
            self._write(cur, r, FREE_W + 2 * self.rank + par, tok)

    # -- caches ----------------------------------------------------------------------------------------------------
    def _heads(self, firsts: Tuple[int, ...]) -> torch.Tensor:
        key = ("heads", firsts)
        dev = self._cache.get(key)
        if dev is None:
            dev = maybe_pin_memory(torch.tensor(firsts, dtype=torch.int32)).to(
                "cuda", non_blocking=True
            )
            self._cache_put(key, dev)
        return dev

    def _helper_tables(self, n: int, d: int):
        key = ("helper", n, d)
        got = self._cache.get(key)
        if got is None:
            from ...ops.attention.context_fuse_fmha import tables

            pages = -(-(d + n) // _sink.PAGE)
            reqs, units = tables([n], [d + n])
            units = units[units[:, 1] < 2].contiguous()  # KV heads 0 / 1 of the compact pool
            bt = torch.zeros(1, 2, pages, dtype=torch.int32)
            k = torch.arange(0, 2 * pages, 2, dtype=torch.int32)
            bt[0, 0], bt[0, 1] = k, k + 1
            got = tuple(
                maybe_pin_memory(t).to("cuda", non_blocking=True) for t in (bt, reqs, units)
            )
            self._cache_put(key, got)
        return got

    def _cache_put(self, key: Tuple, value: Any) -> None:
        if len(self._cache) > 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value


def engagement_line(rt: HeadSplitRuntime) -> str:
    c = rt.counters
    return (
        f"{TAG} dep8 ctx_head_split: steps split {c['steps']}, owner layers "
        f"{c['split_layers_owner']}, helper layers "
        f"{c['split_layers_helper']}, pushed {c['pushed_bytes'] / 2**30:.2f} GiB, FUSE forced for split owner "
        f"{c['forced_fuse']} layer calls, degraded {c['degraded']}"
        + (
            f", multi-share owner layers {c.get('multi_layers_owner', 0)} "
            f"({c.get('multi_shares_owner', 0)} repeated shares), "
            f"helper groups {c.get('multi_groups_helper', 0)}"
            if getattr(rt.sink, "multi_share", False)
            else ""
        )
        + (
            f", direct-gather owner layers {c.get('direct_layers_owner', 0)}"
            if getattr(rt.sink, "direct_gather", False)
            else ""
        )
        + (
            f", push census owner steps {c.get('census_steps', 0)} mean "
            f"{c.get('census_ms', 0.0) / max(1, c.get('census_steps', 0)):.2f} ms"
            f" (dropped {c.get('census_dropped', 0)})"
            if getattr(rt.sink, "push_census", False)
            else ""
        )
        + f"; {_sink.counters_line(rt.sink)}"
    )


__all__: Sequence[str] = (
    "HeadSplitRuntime",
    "OwnerCall",
    "NUM_GLOBAL",
    "ACTIVE",
    "engagement_line",
)
