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
"""Prefix streaming, a TensorRT-LLM generation rank's part: the rank lands an admitted request's prefix [0, k) into
the request's own pages, before the engine lets the request go on (the service's
part: service/prefixstream.py). Mixed into ``AtriumRank`` through prefixstream.PrefixStream.

``TRTLLM_ATRIUM_GEN_LANDING=1`` (caps.SWITCHES: a generation server whose engine holds an admitted request for a
lander, seam ``prefix_lander``, with whole KV heads on each rank). The rank declares ``gen_prefix_landing`` and gives
the engine its ``Lander`` (``prefix_stream.set_lander`` at start, or
``TRTLLM_PREFIX_STREAM_LANDER=atrium.adapters.trtllm.genlanding:LANDER``):

- ``start(request_id, req, k, pages, ready_event)`` (executor thread, at admission, once the request's pages exist):
  ``pages`` is {layer group: the slot of each block 0..k-1} of this rank (full-attention groups only; -1: a block this
  rank's own prefix cache holds, never written). The rank sends GEN_ADMIT {req, k}; GEN_PLAN names the sources in rung
  order (1: the staged copy in this node's host, 2: the main copies). It returns the landing's expected seconds
  (``_gl_eta``: the bytes it writes over the rate of the rung it starts on, plus ``ETA_SOURCE_S``), or None when
  unknown (that path unpaced and not measured yet); the engine's deadline for it is max(its floor, 1.5 x that). With
  ``TRTLLM_ATRIUM_GEN_LAND_ETA_Q=q`` the deadline's factor is the rung's online q-quantile of actual / ETA
  (landeta.py), and it returns ETA x that factor / the engine's, so the engine's formula gives the deadline.
- the landing (pool thread): the first rung whose reads are granted is copied into the slots, through the ctx
  landing's paths (copy engines from a host arena or a peer GPU, a copy on its own GPU from its own pool; NIC reads,
  never one to itself), after ``ready_event`` (the admission fence), paced per path (copy engines, NIC) at
  ``TRTLLM_ATRIUM_GEN_LAND_GBPS``: slices of ``TRTLLM_ATRIUM_GEN_LAND_SLICE_MIB`` spaced so the path's rate stays
  below its budget. Owner boots and export epochs are checked as for a ctx landing. A rung whose reads fail falls
  through to the next one, which writes the slots again; LANDED {req, ok, rung} reports the rung that served it, or
  {req, ok: False} when none did.
- ``poll(request_id)`` (executor thread, never blocks): the engine's ``LandingState``: PENDING, DONE_STAGED (rung 1),
  DONE_REMOTE (rung 2) or FAILED; after a cancel, CANCELLED (below).
- ``cancel(request_id)`` (executor thread: the engine's deadline passed, or the request left) returns at once: it
  takes no lock and waits for nothing. Nothing is posted for the landing after it, and ``poll`` answers CANCELLED only
  once every transfer posted for it has ended (its NIC reads completed or failed, the event after its copy-engine
  copies done), a non-terminal PENDING until then; the pages are never written after CANCELLED. A cancel before
  anything was posted is CANCELLED at the next poll, and so is a cancel of an id with nothing in flight: one already
  reported DONE or FAILED (the engine's gate cancels a FAILED landing too), or one this rank never saw. The engine
  keeps the request's pages (no free, no reuse, no receive into them) until that terminal answer: the lander says so
  with ``reports_cancelled = True``. ``LandingState.CANCELLED`` is the engine's member for it, read by name; an
  engine without it gets FAILED instead, at the same point (never earlier).
- ``on_retry(request_id, req)``: the router's retry of a request whose landing failed after its ctx released the
  prefix (``retry_of``): GEN_ADMIT {req, k: 0, retry_of} attaches it to the first attempt's grant, and its arrival
  reports rung 3 for that attempt.

A request whose landing failed after its ctx released [0, k) (the engine's rung 3 path: its receive left those blocks
out) holds no prefix there: its arrival is never claimed (``_gl_received``), so no un-landed page becomes a copy."""

import collections
import os
import time
from typing import Optional

import numpy as np

from ...service import protocol as P

from . import landeta
from . import transport as T

__all__ = ["GenLanding", "LANDER", "Lander", "request_ref"]

#: request id -> outcome, kept for the claim at arrival (bounded)
_KEEP = 4096
#: the fixed seconds of one source in a landing's expected time (``_gl_eta``), counted once, for the rung it starts on:
#: the GEN_ADMIT / GEN_PLAN round trip with the service (about a millisecond), the first post through an arena already
#: mapped or a NIC agent already connected, and the pool thread finding the last completion (it wakes every 2 ms while
#: landings run); a bound of those, not a measurement
ETA_SOURCE_S = 0.005


def request_ref(req) -> str:
    """The id the ctx and the gen side share: the disaggregated request id (both executors use it as their request
    id), else this executor's id."""
    params = getattr(req, "py_disaggregated_params", None)
    rid = getattr(params, "disagg_request_id", None) if params is not None else None
    return str(rid if rid is not None else req.py_request_id)


class Lander:
    """TensorRT-LLM's ``prefix_stream.Lander`` of a generation rank (duck-typed). No rank bound: every landing fails
    at once (the engine publishes the whole prompt), and a cancelled one is CANCELLED at its next poll (nothing is in
    flight)."""

    __slots__ = ("rank", "states", "_gone")

    #: cancel never blocks, and poll answers CANCELLED once nothing posted for the request is in flight (the engine's
    #: gate keeps the request's pages until then)
    reports_cancelled = True

    def __init__(self, rank=None, states=None):
        self.rank, self.states = rank, states
        self._gone = collections.OrderedDict()  # (no rank bound) request ids cancelled, until their poll

    def start(self, request_id, req, k, pages, ready_event) -> Optional[float]:
        """The landing's expected seconds (None: unknown)."""
        if self.rank is not None:
            return self.rank.gl_start(request_id, req, k, pages, ready_event)
        return None

    def poll(self, request_id):
        if self.rank is None:
            S = self._states()
            return getattr(S, "CANCELLED", S.FAILED) if self._gone.pop(request_id, 0) is None else S.FAILED
        return self.rank.gl_poll(request_id)

    def cancel(self, request_id) -> None:
        if self.rank is not None:
            return self.rank.gl_cancel(request_id)
        GenLanding._gl_keep(self._gone, request_id, None)

    def on_retry(self, request_id, req) -> None:
        if self.rank is not None:
            self.rank.gl_retry(request_id, req)

    def _states(self):
        if self.states is None:
            from . import caps as C

            self.states = C.prefix_stream_module().LandingState
        return self.states


#: this process's generation rank's lander (``TRTLLM_PREFIX_STREAM_LANDER=atrium.adapters.trtllm.genlanding:LANDER``);
#: ``ps_attach`` binds it to the rank
LANDER = Lander()


class _Landing:
    """One request's landing on this rank."""

    __slots__ = ("rid", "ref", "k", "slots", "fence", "released", "state", "t0", "sources", "rung", "chunks", "next",
                 "ev", "nic", "boots", "epochs", "ep_keys", "ep_check", "rs", "cancelled", "fenced", "admitted",
                 "planned", "bytes", "posted", "quiet", "t_post", "eta", "t_start", "t_cancel", "erung")

    def __init__(self, rid, ref, k, slots, fence, released):
        self.rid, self.ref, self.k, self.slots, self.fence, self.released = rid, ref, k, slots, fence, released
        self.state = "pending"  # pending | 1 | 2 | failed
        self.t0 = self.t_post = 0.0  # (t_post: the first post of the rung in flight)
        self.sources = []
        self.rung = 0
        self.chunks = []  # [(copy plan key, dst slots, src slots, path, bytes)] of the rung in flight
        self.next = 0  # the first chunk not issued
        self.ev = None  # the copy engines' event after the last chunk issued
        self.nic = []  # NIC reads in flight
        self.boots = self.epochs = self.ep_keys = self.ep_check = self.rs = None
        self.cancelled = self.fenced = self.admitted = self.planned = False
        self.bytes = collections.Counter()
        #: the cancel's handshake, without a lock (each a single assignment): the pool thread sets ``posted`` before it
        #: reads ``cancelled`` ahead of every post, the executor's cancel sets ``cancelled`` before its poll reads
        #: ``posted``; so a poll that finds nothing posted after a cancel is never followed by a post. ``quiet``: the
        #: pool thread saw the cancel and every transfer posted for the landing ended
        self.posted = self.quiet = False
        #: (TRTLLM_ATRIUM_GEN_LAND_ETA_Q) its ETA (None: off, or unknown), when the engine started it and cancelled it,
        #: and the rung its deadline was decided for (``_gl_deadline``)
        self.eta = None
        self.t_start = self.t_cancel = 0.0
        self.erung = 0


class GenLanding:
    """A generation rank's landings, for ``AtriumRank`` (a mixin: its state is the rank's). Off until ``ps_attach``
    engages it (``_gl_attach``)."""

    #: TRTLLM_ATRIUM_GEN_LANDING engaged here
    _gl_on = False
    #: landings the pool thread advances (a list once engaged)
    _gl_live = ()
    #: (server, attention-DP rank) of this generation rank, as the engine's hints name them (caps.gen_place)
    _gl_place = (None, None)
    #: TRTLLM_ATRIUM_GEN_LAND_ETA_Q: {rung: its online quantile of actual / ETA} (None: off, the fixed factor)
    _gl_q = None

    def _gl_attach(self, ps, env) -> bool:
        """Engages the landing (the caller checked the record and the switch): its state, the pacing, the engine's
        lander."""
        self._gl_on = True
        self._gl_states = ps.LandingState
        #: the engine's answer to a poll after a cancel, once its transfers ended (LandingState.CANCELLED; an engine
        #: without that member: FAILED, at the same point)
        self._gl_cancel_state = getattr(ps.LandingState, "CANCELLED", None)
        if self._gl_cancel_state is None:
            self._gl_cancel_state = ps.LandingState.FAILED
        self._gl = {}  # request id -> its landing (executor writes, both read)
        self._gl_quiet_ids = collections.OrderedDict()  # cancelled landings ended, until their poll (bounded)
        #: request ids cancelled with nothing in flight and no landing here (one already reported, or never started
        #: here): CANCELLED at their next poll (bounded)
        self._gl_gone = collections.OrderedDict()
        self._gl_by_ref = {}  # ref -> its landing (pool thread)
        self._gl_live = []
        self._gl_outcome = collections.OrderedDict()  # request id -> (landed, its ctx released the prefix)
        self._gl_retry = collections.OrderedDict()  # request id of a retry -> the first attempt's ref
        rates = [float(x) for x in (env.get("TRTLLM_ATRIUM_GEN_LAND_GBPS", "0") or "0").split(",") if x.strip()]
        rates = (rates + rates[-1:])[:2] if rates else [0.0, 0.0]
        self._gl_rate = {"ce": rates[0] * 1e9, "nic": rates[1] * 1e9}  # bytes/s per path (0: unpaced)
        self._gl_free_at = {"ce": 0.0, "nic": 0.0}  # when the path's budget lets the next slice go
        #: bytes/s a path delivered, measured on this rank's landings of a slice or more (a running mean): an unpaced
        #: path's rate in the expected time (_gl_eta); 0: not measured yet
        self._gl_measured = {"ce": 0.0, "nic": 0.0}
        mib = float(env.get("TRTLLM_ATRIUM_GEN_LAND_SLICE_MIB", "64") or 64)
        self._gl_slice = max(1, int(mib * 2**20) // max(1, self.be.page_bytes(self.fa_lg)))  # blocks per slice
        q = landeta.parse_q(env.get("TRTLLM_ATRIUM_GEN_LAND_ETA_Q"))
        if q:
            self._gl_q = {1: landeta.EtaQuantile(q), 2: landeta.EtaQuantile(q)}
            #: the engine's own factor (its deadline is max(floor, it x the ETA returned)), read by capability
            self._gl_engine_factor = float(getattr(getattr(ps, "GenLandingGate", None), "ETA_FACTOR",
                                                   landeta.ENGINE_FACTOR))
            self._log("info", f"prefix streaming: landing deadline at the q = {q:g} quantile of actual / ETA per rung, "
                              f"clamped to [{landeta.LO:g}, {landeta.HI:g}] x ETA; the engine's x"
                              f"{self._gl_engine_factor:g} until a rung has {landeta.MIN_SAMPLES} samples")
        self._gl_lander = Lander(self, ps.LandingState)
        LANDER.rank, LANDER.states = self, ps.LandingState
        if ps.get_lander() is not LANDER:  # (the engine's own, or none: this rank's)
            ps.set_lander(self._gl_lander)
        self._log("info", f"prefix streaming: generation landing on (pacing GB/s copy engines {rates[0]:g}, NIC "
                          f"{rates[1]:g}; slices of {self._gl_slice} blocks)")
        if not all(rates):
            self._log("warning", "prefix streaming: TRTLLM_ATRIUM_GEN_LAND_GBPS leaves a path unpaced: its rung posts "
                                 "every slice at once beside the decode's traffic (a deployment sets it: the system "
                                 "facet's)")
        return True

    @staticmethod
    def _gl_keep(d, key, value) -> None:
        d[key] = value
        while len(d) > _KEEP:
            d.popitem(last=False)

    # ------------------------------------------------------------------------------ the engine's calls
    def gl_start(self, rid, req, k, pages, ready_event) -> Optional[float]:
        """(executor thread) The engine admitted request ``rid`` with its pages: land blocks [0, k) into this rank's
        slots ``pages``. Returns its expected seconds (``_gl_eta``; None for a landing refused at once)."""
        params = getattr(req, "py_disaggregated_params", None)
        released = bool(getattr(params, "prefix_stream_released", None))
        pages = pages or {}
        slots = pages.get(self.fa_lg)
        rec = _Landing(rid, request_ref(req), int(k), None, ready_event, released)
        self._gl[rid] = rec
        if (not self._gl_on or not self.ready or self.degraded or slots is None or len(slots) != int(k) or k <= 0
                or set(pages) != {self.fa_lg}):
            # (no service, a page map of other groups than this rank's full-attention group, or of another length)
            self.counters["gen_land_refused" if self._gl_on else "gen_land_off"] += 1
            rec.state = "failed"
            self._gl_keep(self._gl_outcome, rid, (False, released))
            return None
        rec.slots = np.asarray(slots, np.int64).copy()
        self.counters["gen_land_starts"] += 1
        self.counters["gen_land_skipped_blocks"] += int((rec.slots < 0).sum())  # (this rank's own cache holds them)
        self._jobs.append(("gl_admit", rec))
        self.ch.wake()
        eta = self._gl_eta(rec, req)
        return eta if self._gl_q is None or eta is None else self._gl_deadline(rec, req, eta)

    def _gl_deadline(self, rec: _Landing, req, eta: float) -> float:
        """(executor thread, TRTLLM_ATRIUM_GEN_LAND_ETA_Q) What ``gl_start`` returns: the ETA x the factor of the rung
        it is expected to start on (1: staged toward this rank; 2: otherwise; landeta.py) over the engine's factor,
        so the engine's deadline is that factor x the ETA. The landing keeps its ETA, rung and start for its sample."""
        rung = 1 if self._gl_hinted(req) else 2
        f = self._gl_q[rung].factor()
        rec.eta, rec.erung, rec.t_start = float(eta), rung, time.monotonic()
        self.lat[f"gen_land_factor_r{rung}"].add(f * 100.0)  # (percent of the ETA)
        return float(eta) * f / self._gl_engine_factor

    def _gl_hinted(self, req) -> bool:
        """The request was staged toward this rank (its ``gen_rank_hint`` names it): its landing starts on rung 1."""
        hint = getattr(getattr(req, "py_disaggregated_params", None), "gen_rank_hint", None)
        rank = self._gl_place[1]
        return hint is not None and rank is not None and int(hint) == int(rank)

    def _gl_eta(self, rec: _Landing, req) -> Optional[float]:
        """(executor thread) A landing's expected seconds: the bytes it writes (its slots of -1 are not written) over
        the rate of the path of the rung it starts on (``_gl_start_path``): that path's pacing
        (TRTLLM_ATRIUM_GEN_LAND_GBPS), or, unpaced, the rate this rank measured on it; plus ETA_SOURCE_S. None when that
        path is unpaced and not measured yet."""
        path = self._gl_start_path(req)
        rate = self._gl_rate[path] or self._gl_measured[path]
        if rate <= 0:
            self.counters["gen_land_eta_unknown"] += 1
            return None
        return int((rec.slots >= 0).sum()) * self.be.page_bytes(self.fa_lg) / rate + ETA_SOURCE_S

    def _gl_start_path(self, req) -> str:
        """The path of the rung a landing starts on, as the rank can tell at its start: the copy engines when the
        request was staged toward this rank (its ``gen_rank_hint`` names this rank; the router drops the hint from a
        request that went to another server) into an arena of this node the copy engines read, a process's: where the
        node has a host daemon's arena the staging lands there, and that arena is read over the NIC (no fabric
        export: transport.py). Otherwise the NIC (rung 2, the main copy, or a copy staged on another node). An
        attention-TP instance's host domain (a gang) is never a staging target."""
        if not self._gl_hinted(req):
            return "nic"
        try:
            here = [i for i, a in list(self.arenas.items())
                    if int(a.get("node", -1)) == self.node and not a.get("gang")]
            ce = bool(here) and all(self._transport(None, i) == T.CE for i in here)
        except (RuntimeError, KeyError):  # (READY replaced the map meanwhile: the slower path)
            return "nic"
        return "ce" if ce else "nic"

    def gl_poll(self, rid):
        """(executor thread) The landing's LandingState (an unknown request: FAILED). A cancelled landing is PENDING
        while a transfer posted for it may still write its pages, then CANCELLED."""
        S = self._gl_states
        rec = self._gl.get(rid)
        if rec is None:
            return self._gl_cancel_state if self._gl_gone.pop(rid, 0) is None else S.FAILED
        if rec.cancelled:
            if rec.posted and not rec.quiet:
                return S.PENDING  # (its reads or copies still run: the pages are not the engine's yet)
            self._gl.pop(rid, None)
            return self._gl_cancel_state
        st = rec.state
        if st == "pending":
            return S.PENDING
        self._gl.pop(rid, None)  # (a terminal state: the engine asks no more)
        return S.DONE_STAGED if st == 1 else S.DONE_REMOTE if st == 2 else S.FAILED

    def gl_cancel(self, rid) -> None:
        """(executor thread) The engine gave the landing up (its deadline, or the request left). Returns at once: no
        lock, no wait. Nothing is posted for it from now on; the pool thread waits for what was posted
        (``_gl_quiet``), and only then does ``gl_poll`` answer CANCELLED. Its arrival, should it come, is not
        claimed where its ctx released the prefix (as a failed landing's)."""
        rec = self._gl.get(rid)
        if rec is None:  # (reported DONE or FAILED already, or never started here: nothing in flight)
            self._gl_keep(self._gl_gone, rid, None)
            return
        if rec.cancelled:
            return
        rec.cancelled = True  # (before the poll reads ``posted``: _Landing)
        if rec.eta is not None:
            rec.t_cancel = time.monotonic()  # (TRTLLM_ATRIUM_GEN_LAND_ETA_Q: its sample, _job_gl_cancelled)
        self._gl_keep(self._gl_outcome, rid, (False, rec.released))
        self.counters["gen_land_cancelled"] += 1
        self._jobs.append(("gl_cancelled", rec))
        self.ch.wake()

    def gl_retry(self, rid, req) -> None:
        """(executor thread, admission) The router's retry of an earlier attempt (``retry_of``): no landing; it attaches
        to that attempt's grant, and its arrival reports rung 3 for it."""
        if not self._gl_on:
            return
        of = getattr(getattr(req, "py_disaggregated_params", None), "retry_of", None)
        if of is None:
            return
        self._gl_keep(self._gl_retry, rid, str(of))
        self._jobs.append(("gl_retry_admit", request_ref(req), str(of)))
        self.ch.wake()
        self.counters["gen_land_retries"] += 1

    def _gl_received(self, rid: int) -> bool:
        """(executor thread, the request's prompt KV arrived: exec_received) True: no claim. A request whose landing
        failed after its ctx released [0, k) received [k, end) only: its pages of [0, k) hold no prefix and are never
        claimed (no un-landed page becomes a copy). A retry's arrival ends its first attempt's landing (rung 3)."""
        if not self._gl_on:
            return False
        of = self._gl_retry.pop(rid, None)
        if of is not None:
            self._jobs.append(("gl_landed", of, True, 3))
            self.ch.wake()
        out = self._gl_outcome.pop(rid, None)
        if out is not None and not out[0] and out[1]:
            self.counters["gen_land_claim_refused"] += 1
            return True
        return False

    # ------------------------------------------------------------------------------ pool thread
    def _job_gl_admit(self, rec: _Landing) -> None:
        if rec.cancelled:
            return
        rec.t0 = time.monotonic()
        rec.admitted = True
        self._gl_by_ref[rec.ref] = rec
        # ("released": the engine's word on the request that its ctx released [0, k) at prefill end, which may reach
        # the service before the ctx's RELEASE does: service/prefixstream.py)
        self.ch.send({"t": P.GEN_ADMIT, "req": rec.ref, "k": int(rec.k),
                      **({"released": True} if rec.released else {})})

    def _job_gl_retry_admit(self, ref: str, of: str) -> None:
        self.ch.send({"t": P.GEN_ADMIT, "req": ref, "k": 0, "retry_of": of})

    def _job_gl_landed(self, ref: str, ok: bool, rung: Optional[int]) -> None:
        self.ch.send({"t": P.LANDED, "req": ref, "ok": bool(ok), **({"rung": int(rung)} if rung else {})})

    def _job_gl_cancelled(self, rec: _Landing) -> None:
        """A landing the engine gave up: one in flight ends in its step once what it posted ended (``_gl_step``, never
        waiting on this thread either); any other has nothing in flight and ends now."""
        if rec.eta is not None and rec.state == "pending":
            self._gl_eta_cut(rec)
        if rec not in self._gl_live:
            return self._gl_quiet(rec)
        if rec.posted:
            self.counters["gen_land_cancel_inflight"] += 1  # (its step waits for what it posted)

    def _gl_quiet(self, rec: _Landing) -> None:
        """(pool thread) A cancelled landing whose posted transfers all ended: the engine's poll may answer CANCELLED.
        One the engine gave up before its end is reported failed now, while its grant still holds the copies it read
        (the service keeps a released request's grant for the router's retry, and settles another's)."""
        if rec.quiet:
            return
        if rec.ev is not None:
            self.be.destroy(rec.ev)
            rec.ev = None
        if rec.ep_check:
            self._epoch_drop(rec.ep_check)
            rec.ep_check = None
        if self._gl_by_ref.get(rec.ref) is rec:
            del self._gl_by_ref[rec.ref]
        pending = rec.state == "pending"
        if pending:
            rec.state = "failed"
        rec.quiet = True  # (after its last transfer's end: the engine's poll reads it)
        q = self._gl_quiet_ids
        q[rec.rid] = None
        while len(q) > _KEEP:  # (an engine that never polls a cancelled landing again: its entry goes in time)
            self._gl.pop(q.popitem(last=False)[0], None)
        if pending and rec.admitted:
            self.counters["gen_land_failed"] += 1
            self._job_gl_landed(rec.ref, False, None)

    def _gl_on_plan(self, m: dict) -> None:
        """GEN_PLAN: the rungs, landed in order. A plan for no pending landing (``gen_plan_orphan``) is one for a
        landing cancelled (the engine's deadline, a request that left) or failed before its plan came: a retry's
        admission is not answered."""
        rec = self._gl_by_ref.get(m.get("req"))
        if rec is None or rec.cancelled or rec.state != "pending":
            self.counters["gen_plan_orphan"] += 1  # (its landing was cancelled or failed before its plan came)
            return
        k = int(m.get("k", 0) or 0)
        rec.sources = list(m.get("sources") or ())
        if k < rec.k or not rec.sources:
            # (nothing to land: the whole prompt comes in the hand-off, or, its ctx released the prefix, the router's
            # retry; the failure is reported for such a request, whose grant the service keeps for that retry)
            self.counters["gen_plan_whole_prompt"] += 1
            rec.planned = k > 0 or rec.released
            return self._gl_end(rec, False)
        rec.planned = True
        if self._gl_next(rec):
            self._gl_live.append(rec)

    def _gl_next(self, rec: _Landing) -> bool:
        """The next rung whose reads are granted, set up to be issued; False (the landing failed) when none is left."""
        while rec.sources:
            src = rec.sources.pop(0)
            if self._gl_rung(rec, src):
                return True
        self._gl_end(rec, False)
        return False

    def _gl_rung(self, rec: _Landing, src: dict) -> bool:
        """Rung ``src`` ({rung, loads}) as a copy plan into the slots, cut into slices (False: not usable)."""
        loads = [ld for ld in src.get("loads") or () if ld.get("kind", "fa") == "fa"]
        plan: dict = {}
        x = 0
        for ld in sorted(loads, key=lambda d: int(d["a"])):
            a, b = int(ld["a"]), min(int(ld["b"]), rec.k)
            if a != x or b <= a:
                self.counters["gen_land_rung_uncovered"] += 1
                return False
            s = np.asarray(P.unpack(ld["slots"]), np.int64)[: b - a]
            d = rec.slots[a:b]
            if s.size != d.size or (s < 0).any():
                self.counters["gen_land_rung_bad_slots"] += 1
                return False
            m = d >= 0  # (-1: this rank's own cache holds the block)
            if m.any():
                self._add_src(plan, int(ld["src"]), self.fa_lg, d[m], s[m])
            x = b
        if x < rec.k:
            self.counters["gen_land_rung_uncovered"] += 1
            return False
        boots = self._grant_boots(loads)
        if self._boot_refused(list(plan), boots):
            return False
        epochs = self._epoch_grants(loads)
        if epochs is False:
            return False
        rec.rung, rec.boots, rec.epochs = int(src.get("rung", 0) or 0), boots, epochs
        rec.ep_keys, rec.ep_check = (list(plan) if epochs else None), None
        rec.chunks, rec.next, rec.ev, rec.nic = [], 0, None, []
        pb = self.be.page_bytes(self.fa_lg)
        for key, groups in plan.items():
            d = np.concatenate(groups[self.fa_lg][0])
            s = np.concatenate(groups[self.fa_lg][1])
            path = "nic" if self._needs_nic(*key) else "ce"
            for i in range(0, d.size, self._gl_slice):
                n = min(self._gl_slice, d.size - i)
                rec.chunks.append((key, d[i: i + n], s[i: i + n], path, n * pb))
        return True

    def _gl_pump(self) -> None:
        """(pool thread, every pump while landings run) Each landing one step on."""
        now = time.monotonic()
        with self._hold_lock:
            for rec in list(self._gl_live):
                try:
                    self._gl_step(rec, now)
                except Exception as exc:  # noqa: BLE001 - one landing's error fails that landing alone
                    self._error("gen_land", exc)
                    self._gl_stop(rec)
                    if rec in self._gl_live:
                        self._gl_live.remove(rec)
                    self._gl_end(rec, False)

    def _gl_fenced(self, ev) -> bool:
        """The admission fence (a torch CUDA event, or this backend's) is done."""
        if ev is None:
            return True
        q = getattr(ev, "query", None)
        return bool(q()) if callable(q) else self.be.done(ev)

    def _gl_step(self, rec: _Landing, now: float) -> None:
        if rec.cancelled:
            return self._gl_drain(rec)
        if not rec.fenced:
            if not self._gl_fenced(rec.fence):
                return
            rec.fenced = True
        issued = False
        while rec.next < len(rec.chunks):
            key, d, s, path, nb = rec.chunks[rec.next]
            rate = self._gl_rate[path]
            if rate and self._gl_free_at[path] > now:
                break  # (the path's budget: the next slice later)
            # (a READY since named another process; on any path: a slice planned over C2C goes over the NIC once the
            # mapping it was planned on is retired)
            if self._boot_refused([key], rec.boots):
                return self._gl_rung_failed(rec)
            rec.posted = True  # (before the cancel's flag is read: _Landing)
            if rec.cancelled:
                break
            if rec.next == 0:
                rec.t_post = now
            try:
                self._copy_into(self.be.gpu_store(), {key: {self.fa_lg: ([d], [s])}}, rec.nic)
            except Exception as exc:  # noqa: BLE001 - this rung's source cannot be read (an import, a post): the next
                n = self.counters["gen_land_read_error"] = self.counters["gen_land_read_error"] + 1
                if n <= 5:
                    self._log("warning", f"prefix landing of {rec.ref}: rung {rec.rung} unreadable ({exc!r})")
                return self._gl_rung_failed(rec)
            if rate:
                self._gl_free_at[path] = max(self._gl_free_at[path], now) + nb / rate
            rec.bytes[path] += nb
            rec.next += 1
            issued |= path == "ce"
        if issued:
            if rec.ev is not None:
                self.be.destroy(rec.ev)
            rec.ev = self.be.record()  # (the backend's stream runs in order: after every copy issued so far)
        if rec.cancelled:
            return self._gl_drain(rec)
        if rec.nic:
            rec.nic, failed = self._nic_poll(rec.nic)
            if failed:
                self.counters["nic_read_failed"] += failed
                return self._gl_rung_failed(rec)
        if rec.next < len(rec.chunks) or rec.nic or not self.be.done(rec.ev):
            return
        if rec.epochs:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: the owners' words, once every transfer is in)
            ok = self._epoch_landing(rec)
            if ok is None:
                return
            if not ok:
                return self._gl_rung_failed(rec)
        if rec in self._gl_live:
            self._gl_live.remove(rec)
        self._gl_end(rec, True)

    def _gl_drain(self, rec: _Landing) -> None:
        """(pool thread) A cancelled landing's step: nothing is posted; it ends (``_gl_quiet``) once its NIC reads
        completed or failed and the event after its copy-engine copies is done, polled, never waited for."""
        if rec.nic:
            rec.nic, failed = self._nic_poll(rec.nic)
            if failed:
                self.counters["nic_read_failed"] += failed
        if rec.nic or not self.be.done(rec.ev):
            return
        if rec in self._gl_live:
            self._gl_live.remove(rec)
        self._gl_quiet(rec)

    def _gl_stop(self, rec: _Landing) -> None:
        """A rung's I/O ends: its NIC reads drained, its copies waited for, its word reads dropped."""
        if rec.nic:
            self._nic_drain(rec.nic)
            rec.nic = []
        if rec.ev is not None:
            self.be.sync(rec.ev)
            self.be.destroy(rec.ev)
            rec.ev = None
        if rec.ep_check:
            self._epoch_drop(rec.ep_check)
            rec.ep_check = None

    def _gl_rung_failed(self, rec: _Landing) -> None:
        self.counters[f"gen_land_rung{rec.rung}_failed"] += 1
        self._gl_stop(rec)
        if rec in self._gl_live:
            self._gl_live.remove(rec)
        if self._gl_next(rec):  # (the next rung writes the slots again)
            self._gl_live.append(rec)

    def _gl_measure(self, rec: _Landing, t: float) -> None:
        """A landing served at ``t``: the rate of its rung's path, from its first post to its last completion, where
        its rung read over one path and wrote a slice or more (an unpaced path's rate in the expected time)."""
        paths = {c[3] for c in rec.chunks}
        nb = sum(c[4] for c in rec.chunks)
        if len(paths) != 1 or not rec.chunks or nb < self._gl_slice * self.be.page_bytes(self.fa_lg):
            return
        path = paths.pop()
        rate = nb / max(t - rec.t_post, 1e-6)
        m = self._gl_measured
        m[path] = rate if not m[path] else 0.75 * m[path] + 0.25 * rate

    def _gl_eta_landed(self, rec: _Landing, t: float) -> None:
        """(pool thread) A landing ended at ``t``: its rung's sample, actual / ETA (lat ``gen_land_over_eta_r<N>``, in
        percent)."""
        ratio = max(0.0, t - rec.t_start) / rec.eta
        self._gl_q[rec.erung].landed(ratio)
        self.counters[f"gen_land_eta_r{rec.erung}_landed"] += 1
        self.lat[f"gen_land_over_eta_r{rec.erung}"].add(ratio * 100.0)

    def _gl_eta_cut(self, rec: _Landing) -> None:
        """(pool thread) A pending landing the engine cancelled: its time exceeds what it ran. Past its rung's quantile
        that is a sample (``gen_land_eta_r<N>_cut``: the engine's deadline, or a request that left that late);
        before it, it says nothing (``_left``)."""
        cut = self._gl_q[rec.erung].cut(max(0.0, rec.t_cancel - rec.t_start) / rec.eta)
        self.counters[f"gen_land_eta_r{rec.erung}_{'cut' if cut else 'left'}"] += 1

    def _gl_end(self, rec: _Landing, ok: bool) -> None:
        """The landing is over: its state for the engine's poll, its outcome for the claim, LANDED (when planned)."""
        if rec.ev is not None:
            self.be.destroy(rec.ev)
            rec.ev = None
        if self._gl_by_ref.get(rec.ref) is rec:
            del self._gl_by_ref[rec.ref]
        if rec.cancelled:
            return self._gl_quiet(rec)  # (every caller ended what the landing posted)
        rung = rec.rung if ok else None
        self._gl_keep(self._gl_outcome, rec.rid, (bool(ok), rec.released))
        rec.state = rung if ok else "failed"
        for path, nb in rec.bytes.items():
            self.counters[f"gen_land_bytes_{path}"] += nb
        if ok:
            self.counters[f"gen_land_rung{rung}"] += 1
            t = time.monotonic()
            self.lat["gen_land_ms"].add((t - rec.t0) * 1e3)
            self._gl_measure(rec, t)
            if rec.eta is not None:
                self._gl_eta_landed(rec, t)
        else:
            self.counters["gen_land_failed"] += 1
        if rec.planned:
            self._job_gl_landed(rec.ref, ok, rung)
