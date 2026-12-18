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
"""Prefix streaming, a TensorRT-LLM context rank's part (the service's part:
service/prefixstream.py). Mixed into ``AtriumRank``.

The engine's seams are TensorRT-LLM's ``prefix_stream`` module (caps.prefix_stream_seams): the generation server lands
a request's prefix [0, k) itself, its receive leaves those blocks out of the hand-off, and the context server releases
them, at receive (when its receivers left them out) or at prefill end (on a ``ReleaseVerdict``'s yes).

``TRTLLM_ATRIUM_PREFIX_RELEASE`` (caps.SWITCHES: a context server whose engine streams prefixes, not an attention-TP
member):

- ``off`` (default): nothing here runs; the rank declares nothing and sends none of these messages.
- ``receive``: at a request's first chunk the rank sets the request's k (``prefix_stream_blocks``: nothing in the
  engine or the router does) and sends STAGE: blocks [0, b) of its prefix (b: its plan's landed whole blocks, at most
  k) are staged toward the generation rank the engine's hints name (``gen_server_id`` and ``gen_rank_hint``: its node,
  in the host-daemon arena on its NUMA node), or, that rank unknown, into the host of the generation server its id
  names, else of its address (``gen_server_hint``). The rank declares ``prefix_release`` (protocol
  CAP_PREFIX_RELEASE).
- ``prefill_end`` (where the engine asks a verdict at prefill end, seam ``release_verdict``; else as ``receive``): also
  the verdict. The engine asks ``release_ok(req, k)`` on its executor thread once per request at prefill end; the
  answer comes from the request's last STAGED alone (yes: every staging move ended, verified, and [0, k) is held in
  the generation node's host), with no message, no lock the pool thread takes and no allocation but the yes's job. A
  yes queues RELEASE {req, k} behind the request's prefill report; the engine releases [0, k) at once.

Which generation server is meant is matched on its opaque id first (``gen_server_id``, what its ranks declare): where
that matches, the address is not read. Else the address's host (an IP literal or a name, as the router writes it) is
matched against what the landing gens declare of their node, their host and its identities (hello platform
``host_addrs``: its names and every interface address; platform.topology ``host_key`` / ``host_index``), never
compared as a string. A rank that streams prefixes declares its own node's identities the same way.

Where the engine tells the pool when it gives a request's prefix back (kv_hooks ``on_prefix_released(req, k)``, at
receive and at prefill end: the record's ``tells_prefix_released``), that is the primary signal: the rank sends
PREFIX_RELEASED {req, released} at once, the slots of [0, k) as CTX_FREE's "released" names them, and the directory's
copies of those blocks here go then, not at the request's end.

The take-over after a release (at prefill end, or at receive) keeps only [r, k), r the released blocks: the engine
gave the pages of [0, r) back, so the hold never keeps nor releases them, and the CTX_FREE names their slots
("released"), where no other holder here keeps the page, so that the directory records no copy of them here: the
fallback for an engine without the hook, and for any block the hook did not report.

``TRTLLM_ATRIUM_PREFIX_CTX_PUSH=1`` (with the release on, where the engine tells each release: caps.SWITCHES): the rank
declares ``stage_ctx_push`` (protocol CAP_STAGE_CTX_PUSH) and its STAGE names the slots of the request's pages of
[0, b) (read at the first chunk, ``ps_slots``). A piece no host main copy can be staged from (it rests on a GPU, or on
a passive host while the target is passive too) comes back as a move out of this GPU (ORDERS "op" "push", the
request named): the rank writes those pages into the target arena by the path a demotion takes there (transport.py:
the NIC for another node's arena), after checking they are still the request's (``_ps_push``). Its DONE waits for the
write as any move's, and is not ok when the engine gave any of the request's pages back while it ran (its release hook,
or its cache freed at its end: ``ps_spoiled``), so a release follows only a completed copy: STAGED waits for it and the
verdict reads STAGED.

The verdict reaches the engine as ``TRTLLM_PREFIX_STREAM_VERDICT=atrium.adapters.trtllm.prefixstream:VERDICT`` or
by ``prefix_stream.set_release_verdict`` at the rank's start (``ps_attach``)."""

import os
import time
from typing import Optional

import numpy as np

from ...platform import topology
from ...platform.topology import host_index, host_key, short_host
from ...service import protocol as P

from . import caps as C
from .genlanding import GenLanding
from .rankstate import CtxReq, _NotHeld

__all__ = ["PrefixStream", "ReleaseVerdict", "VERDICT", "engine_blocks", "gen_host"]


class ReleaseVerdict:
    """TensorRT-LLM's ``prefix_stream.ReleaseVerdict`` of a context rank (duck-typed): whether blocks [0, k) of a
    request may be released at its prefill end. No rank bound: no."""

    __slots__ = ("rank",)

    def __init__(self, rank=None):
        self.rank = rank

    def release_ok(self, req, k: int) -> bool:
        rank = self.rank
        return rank is not None and rank.ps_release_ok(req, k)


#: this process's context rank's verdict (``TRTLLM_PREFIX_STREAM_VERDICT=atrium.adapters.trtllm.prefixstream:VERDICT``);
#: ``ps_attach`` binds it to the rank
VERDICT = ReleaseVerdict()


def engine_blocks(params, prompt_len: int, tpb: int) -> int:
    """The engine's k for a request (its ``prefix_stream.requested_blocks``): the whole leading blocks its
    ``prefix_stream_blocks`` asks for, at most (prompt_len - 1) // tpb (the block of the last prompt token travels);
    0 without them, and for the router's retry of a request (``retry_of``: the whole prompt travels)."""
    k = getattr(params, "prefix_stream_blocks", None) if params is not None else None
    if not k or getattr(params, "retry_of", None) is not None or prompt_len <= 0 or tpb <= 0:
        return 0
    return max(0, min(int(k), (int(prompt_len) - 1) // int(tpb)))


def gen_host(hint) -> Optional[str]:
    """The host a generation server hint names (``DisaggregatedParams.gen_server_hint``: ``[scheme://]host[:port]``):
    an IP literal whole, a name without its DNS suffix (platform.topology.short_host); None without one. It is matched
    against the gens' declared identities (``host_key``), never compared with their host as a string."""
    if not hint:
        return None
    s = str(hint).split("://", 1)[-1].split("/", 1)[0]
    if s.startswith("["):  # an IPv6 literal
        host = s[1:].split("]", 1)[0]
    else:
        host = s.rsplit(":", 1)[0] if s.count(":") == 1 else s
    return short_host(host) if host else None


class PrefixStream(GenLanding):
    """Prefix streaming for ``AtriumRank`` (a mixin: its state is the rank's): the context rank's part here, the
    generation rank's in genlanding.py. Off until ``ps_attach`` engages it."""

    #: TRTLLM_ATRIUM_PREFIX_RELEASE as it engages here: off | receive | prefill_end (a context rank)
    _ps_mode = "off"
    #: the engine calls on_prefix_released (the record's tells_prefix_released), with the switch engaged
    _ps_hook = False
    #: (the READY locations it was read from, the hosts whose generation ranks land prefixes, the servers whose
    #: ranks do, {identity: host} of those ranks' hosts (platform.topology.host_index), the nodes with a generation
    #: rank that does not land): ``_ps_lands``
    _ps_lcache = (None, frozenset(), frozenset(), {}, frozenset())
    #: this node's identities its hello declares while prefix streaming is engaged (platform.topology.host_addrs)
    _ps_addrs = ()
    #: a ``_ps_lands`` that said no was logged (once per rank)
    _ps_warned = False
    #: TRTLLM_ATRIUM_PREFIX_CTX_PUSH engaged here: the STAGE names the request's pages, a piece may be pushed from them
    _ps_push_on = False
    #: pushes in flight: move id -> the request whose pages it reads (pool thread)
    _ps_pushes = None

    def ps_attach(self, ps=False, env=None, executor=None, place=None, addrs=None) -> str:
        """At start (before the pool thread): engages the switches where the record allows them and gives the engine
        this rank's verdict (a context rank) or lander (a generation rank). ``ps``: the engine's prefix-streaming module
        (False: the engine's own, if any; None: none); ``env``: the environment (os.environ); ``executor``: the
        engine's, which a generation rank reads its place from (caps.gen_place), or ``place`` (server, attention-DP
        rank) as it; ``addrs``: the node's identities its hello declares once engaged (None: read from the node,
        platform.topology.host_addrs). Returns the context rank's mode, or "landing" / "off" (a generation rank)."""
        env = os.environ if env is None else env
        ps = C.prefix_stream_module() if ps is False else ps
        caps = self.cfg.caps
        if self.role == "gen":
            if (ps is not None and caps is not None and caps.lands_prefix
                    and (env.get("TRTLLM_ATRIUM_GEN_LANDING", "0") or "0").strip() == "1"):
                self._gl_place = place if place is not None else C.gen_place(executor)
                self._ps_addrs = list(addrs) if addrs is not None else topology.host_addrs()
                self._gl_attach(ps, env)
            return "landing" if self._gl_on else "off"
        if self.role != "ctx" or ps is None or caps is None or not caps.releases_prefix:
            return self._ps_mode
        mode = C.prefix_release_mode(env)
        if mode == "prefill_end" and not caps.releases_at_prefill_end:
            self._log("warning", "TRTLLM_ATRIUM_PREFIX_RELEASE=prefill_end: the engine asks no release verdict at "
                                 "prefill end (TRTLLM_PREFIX_STREAM_PREFILL_END_RELEASE=1): released at receive")
            mode = "receive"
        self._ps_mode = mode
        self._ps_hook = mode != "off" and caps.tells_prefix_released
        # (a push is safe only where every release of its pages is told: the hook)
        self._ps_push_on = self._ps_hook and (env.get("TRTLLM_ATRIUM_PREFIX_CTX_PUSH", "0") or "0").strip() == "1"
        self._ps_pushes = {} if self._ps_push_on else None
        if mode != "off":
            self._ps_addrs = list(addrs) if addrs is not None else topology.host_addrs()
        if mode == "prefill_end":
            self._ps_verdict = ReleaseVerdict(self)
            VERDICT.rank = self
            if ps.get_release_verdict() is not VERDICT:  # (the engine's own, or none: this rank's)
                ps.set_release_verdict(self._ps_verdict)
        if mode != "off":
            self._log("info", f"prefix streaming: {mode} (STAGE at the first chunk"
                              f"{', release verdict at prefill end' if mode == 'prefill_end' else ''}"
                              f"{', ctx push' if self._ps_push_on else ''})")
        return mode

    def _ps_caps(self, msg: Optional[dict] = None) -> dict:
        """The hello's capabilities: the record, ``maps_hostd_shared`` where TRTLLM_ATRIUM_HOSTD_SHARED engages
        (hostdshared.py), and ``prefix_release`` / ``gen_prefix_landing`` where prefix
        streaming is engaged. Such a rank also says in its hello's ``platform`` (``msg``) by what its node may be
        addressed, ``host_addrs`` (its names and every interface address, platform.topology.host_addrs). A generation
        rank that lands prefixes says there where it is, too: ``server`` and ``adp_rank``, the names the engine's hints
        give it (caps.gen_place; each when the engine has it), its ``host`` and its ``numa`` node: the service stages
        a request toward the rank its hints name."""
        caps = dict(self.cfg.caps.record()) if self.cfg.caps is not None else {}
        if self.hshared is not None:
            self.hshared.declare(caps)
        if self._ps_mode != "off":
            caps[P.CAP_PREFIX_RELEASE] = True
        if self._ps_push_on:
            caps[P.CAP_STAGE_CTX_PUSH] = True
        if self._gl_on:
            caps[P.CAP_GEN_PREFIX_LANDING] = True
        if (self._gl_on or self._ps_mode != "off") and msg is not None:
            plat = {**(msg.get("platform") or {}), **({"host_addrs": list(self._ps_addrs)} if self._ps_addrs else {})}
            if self._gl_on:
                server, rank = self._gl_place
                numa = getattr(self.be, "numa", None)
                plat.update({"host": self.cfg.host, **({"server": server} if server else {}),
                             **({"adp_rank": int(rank)} if rank is not None else {}),
                             **({"numa": int(numa)} if numa is not None else {})})
            msg["platform"] = plat
        return caps

    def _ps_line(self, lat) -> str:
        """The status line's part: the release verdict's time (us), a landing's (ms), p50/p99/max (``lat``: a summary
        by name)."""
        if self._gl_on:
            q = "".join(f" factor%_r{n} {lat(f'gen_land_factor_r{n}')} actual/eta%_r{n} {lat(f'gen_land_over_eta_r{n}')}"
                        for n in (1, 2)) if self._gl_q is not None else ""
            return f" | prefix stream landing gen_land_ms {lat('gen_land_ms')} live {len(self._gl_live)}{q}"
        return f" | prefix stream {self._ps_mode} verdict_us {lat('ps_verdict_us')}" if self._ps_mode != "off" else ""

    def _ps_on_msg(self, m: dict) -> bool:
        """STAGED (a context rank's) and GEN_PLAN (a generation rank's): True when handled here."""
        t = m.get("t")
        if t == P.STAGED:
            self._ps_on_staged(m)
            return True
        if t == P.GEN_PLAN and self._gl_on:
            self._gl_on_plan(m)
            return True
        return False

    # ------------------------------------------------------------------------------ ctx: staging
    def _ps_first_chunk(self, st: CtxReq, req, cache=None) -> None:
        """(executor thread, every context chunk, before it is marked started) At a request's first chunk: its k, and
        STAGE of its prefix toward the generation server its engine hints, when it has a k and the plan landed some of
        it. Nothing in the engine or the router sets a request's k (``prefix_stream_blocks``): the rank sets it here
        (``_ps_set_k``). The engine clamps it at prefill end, asks the verdict with it, and returns it in the context
        response, from which the router gives it to the generation request. With ctx push the STAGE names the slots of
        its pages of [0, b) (``cache``, the request's: its landed prefix, committed when it landed)."""
        if self._ps_mode == "off" or st.started or req is None:
            return
        params = getattr(req, "py_disaggregated_params", None)
        host = gen_host(getattr(params, "gen_server_hint", None))
        server, rank = getattr(params, "gen_server_id", None), getattr(params, "gen_rank_hint", None)
        self._ps_set_k(st, params, host, server)
        b = min(int(st.landed), engine_blocks(params, st.prompt_len, self.tpb))
        # (toward the rank the hints name: its server's id and its attention-DP rank; where the service knows no such
        # rank, the node of the server's id, else of the address)
        to = {"gen_server": str(server), **({"gen_rank": int(rank)} if rank is not None else {})} if server else {}
        if b <= 0 or (host is None and not to):
            self.counters["ps_stage_none"] += 1  # (no k, nothing landed, a retry, or no hint)
            return
        if self._ps_push_on and cache is not None:
            sl = self._ps_push_slots(st, cache, b)
            if sl is not None:
                to = {**to, "ctx_slots": P.pack(sl)}
        self._jobs.append(("ps_stage", st, host, b, to))
        self.ch.wake()

    def _ps_set_k(self, st: CtxReq, params, host: Optional[str], server=None) -> None:
        """The request's k: its plan's landed whole blocks (each has a leased copy in the pool the generation side can
        land), at most (prompt length - 1) / tokens per block (the block of the last prompt token travels). Set only
        on a request that has none, is no router's retry (``retry_of``: the whole prompt travels) and whose generation
        server lands prefixes (``_ps_lands``): toward another, k stays unset and the request takes its whole prompt in
        the hand-off, as without prefix streaming."""
        if params is None or getattr(params, "retry_of", None) is not None:
            return
        if getattr(params, "prefix_stream_blocks", None):
            return  # (set already: kept)
        k = min(int(st.landed), max(0, (int(st.prompt_len) - 1) // self.tpb))
        if k <= 0:
            return
        if not self._ps_lands(host, server):
            self.counters["ps_k_no_lander"] += 1
            if not self._ps_warned:  # (once: the inputs and what READY gave to match them against)
                self._ps_warned = True
                _, lands, servers, index, mixed = self._ps_lcache
                self._log("warning", f"prefix streaming: no generation server that lands prefixes matches a "
                                     f"request's hints (address host {host!r}, server id {server!r}): its k stays "
                                     f"unset (ps_k_no_lander). READY's landing gens: server ids {sorted(servers)}, "
                                     f"hosts {sorted(lands)}, their identities {dict(sorted(index.items()))} "
                                     f"(None: two hosts declare it); nodes with a gen that does not land "
                                     f"{sorted(mixed)}")
            return
        params.prefix_stream_blocks = k
        self.counters["ps_k_set"] += 1

    def _ps_lands(self, host: Optional[str], server=None) -> bool:
        """(executor thread) Whether the generation server the hints name lands prefixes, by the generation locations
        of the last READY: to a ctx that declares prefix_release, each one whose gen declares gen_prefix_landing carries
        "lands_prefix", its "host", its node's identities ("host_addrs") and its server's id ("server"), each where it
        declared them (service/prefixstream.py ``_ps_loc``). Yes for a server id (``gen_server_id``) one of them
        declared, whatever the address says. Else the address's ``host`` (an IP literal or a name) is matched against
        those hosts and their identities (platform.topology ``host_index``: an identity two hosts declare matches
        neither): yes when the gens of the node it names all land, as STAGE asks. Read from the READY map in place (a
        new READY replaces it, never changes it); cached per map."""
        locs = self.locs
        if self._ps_lcache[0] is not locs:
            gens = [x for x in locs.values() if x.get("role") == "gen"]
            mixed = frozenset(x.get("node") for x in gens if not x.get("lands_prefix"))
            ids = {}
            for x in gens:
                if x.get("lands_prefix") and x.get("host") is not None:
                    ids.setdefault(x["host"], set()).update(x.get("host_addrs") or ())
            self._ps_lcache = (locs, frozenset(x.get("host") for x in gens
                                               if x.get("lands_prefix") and x.get("node") not in mixed),
                               frozenset(x["server"] for x in gens if x.get("lands_prefix") and x.get("server")),
                               host_index(ids), mixed)
        if server is not None and str(server) in self._ps_lcache[2]:
            return True
        named = self._ps_lcache[3].get(host_key(host)) if host is not None else None
        return named is not None and named in self._ps_lcache[1]

    def _job_ps_stage(self, st: CtxReq, host: Optional[str], b: int, to: dict) -> None:
        if st.freed:
            return
        self.ch.send({"t": P.STAGE, "req": st.ref, "gen_node": host, "a": 0, "b": int(b), **to})
        self.counters["ps_stage_sent"] += 1
        self.counters["ps_stage_to_rank"] += "gen_rank" in to

    def _ps_on_staged(self, m: dict) -> None:
        """STAGED: how far the request's prefix is held in the generation node's host (the verdict reads it)."""
        st = self._ctx_by_ref.get(m.get("req"))
        if st is None:
            self.counters["ps_staged_orphan"] += 1
            return
        st.ps_staged = int(m.get("k", 0) or 0) if m.get("ok") else 0  # (one assignment: the verdict reads it)
        self.counters["ps_staged_ok" if st.ps_staged else "ps_staged_not_ok"] += 1

    # ------------------------------------------------------------------------------ ctx: push (staging from its pages)
    def _ps_push_slots(self, st: CtxReq, cache, b: int) -> Optional[np.ndarray]:
        """(executor thread, the first chunk) The slots of the request's pages of [0, b), kept on it (``ps_slots``);
        None when a block has no page."""
        try:
            sl = np.asarray(self.be.cache_slots(cache, self.fa_lg, b), np.int64)
        except Exception as exc:  # noqa: BLE001 - never into the executor: no push, the staging as before
            self._error("ps_push_slots", exc)
            return None
        if sl.size != b or (sl < 0).any():
            self.counters["ps_push_no_slots"] += 1
            return None
        st.ps_slots = sl
        return sl

    def _ps_push(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list):
        """(pool thread, ORDERS) A push: blocks [a, a + n) of request ``mv["req"]``'s pages (``src``, the slots its STAGE
        named) into the target arena's slots ``dst``, by the path a demotion takes there (``_gpu_write``). Only while
        they are still that request's: refused (``_NotHeld``: the DONE says not ok) once its engine gave any page of it
        back or its request ended. (bytes, what to wait for)."""
        st = self._ctx_by_ref.get(mv.get("req")) if self._ps_push_on else None
        a, n = int(mv.get("a", 0) or 0), int(src.size)
        sl = st.ps_slots if st is not None else None
        if (st is None or st.freed or st.ps_spoiled or sl is None or mv["kind"] != "fa" or a < 0 or a + n > sl.size
                or not np.array_equal(sl[a:a + n], src)):
            self.counters["ps_push_refused"] += 1
            raise _NotHeld(f"move {mv['id']}: a push of {mv.get('req')!r}, whose pages are not its own any more")
        self.reclaim.moving(mv["id"], src)  # (as a demotion's source: never dropped here while it is read)
        out = self._gpu_write(mv, lg, src, dst, nic)
        self._ps_pushes[mv["id"]] = st
        self.counters["ps_push_started"] += 1
        return out

    def _ps_push_end(self, mid: int, ok: bool) -> bool:
        """(pool thread, a staging move ended) Its DONE's ok: a push whose request's pages its engine gave back while it
        ran (``ps_spoiled``, set before the engine could reuse them) failed, whatever its transfers said."""
        st = self._ps_pushes.pop(mid, None) if self._ps_pushes else None
        if st is None:
            return ok  # (a host -> host staging move this process wrote)
        if ok and st.ps_spoiled:
            self.counters["ps_push_spoiled"] += 1
            return False
        self.counters["ps_push_done" if ok else "ps_push_failed"] += 1
        return ok

    # ------------------------------------------------------------------------------ ctx: the verdict
    def ps_release_ok(self, req, k: int) -> bool:
        """(executor thread, at prefill end, once per request) The engine's ``ReleaseVerdict.release_ok``: yes when
        the last STAGED holds [0, k) in the generation node's host and the engine releases at prefill end (its response
        has not left). Reads rank-local state only: no message, no lock; timed (lat ``ps_verdict_us``).

        A yes queues RELEASE, which runs behind the request's prefill report (``_run_job`` defers it), and wakes the pool
        thread only where the engine does not tell its releases. The engine asks after ``exec_prefill_end`` (its
        ``after_prefill`` hook, in the same iteration's context update or the iteration before), which queued that
        report and woke the pool thread: while the report waits for its forward the pool thread polls every 2 ms
        (``_wait_s``) and RELEASE leaves right behind it; and a yes is followed at once by the engine's release and its
        ``on_prefix_released`` hook (``ps_prefix_released``), whose job wakes the pool thread. A wake here only took
        the interpreter lock from the executor thread (a pipe write, then the woken thread's turn)."""
        t0 = time.perf_counter()
        st = self._ctx.get(req.py_request_id)
        ok = (st is not None and self._ps_mode == "prefill_end" and 0 < k <= st.ps_staged and not st.freed
              and not getattr(req, "py_prefix_ctx_responded", False))
        if ok:
            st.ps_k = int(k)
            self._jobs.append(("ps_release", st, int(k)))  # (behind its prefill report: _run_job defers it)
            if not self._ps_hook:
                self.ch.wake()  # (no hook to wake the pool thread after the engine's release)
        self.lat["ps_verdict_us"].add((time.perf_counter() - t0) * 1e6)
        return ok

    def _job_ps_release(self, st: CtxReq, k: int) -> None:
        self.ch.send({"t": P.RELEASE, "req": st.ref, "k": int(k)})
        self.counters["ps_released"] += 1
        self.counters["ps_released_blocks"] += int(k)

    # ------------------------------------------------------------------------------ ctx: take-over after a release
    def _ps_adopt_slots(self, st: CtxReq, cache) -> Optional[np.ndarray]:
        """(executor thread, take_over) The FA slots of blocks [0, k) of a finished request's cache (``_adopt_slots``),
        where prefix streaming is engaged with a leading run [0, r) its engine released (at prefill end, or at
        receive: read as -1): r is kept on the request (``ps_r``) and the rest must name pages."""
        if self._ps_mode == "off":
            return self._adopt_slots(cache, st.k)
        try:
            fa = np.asarray(self.be.cache_slots(cache, self.fa_lg, st.k), np.int64)
        except Exception as exc:  # noqa: BLE001 - never into the executor: the engine frees the cache
            self._error("adopt_slots", exc)
            return None
        neg = fa < 0
        r = int(neg.size if neg.all() else np.argmin(neg))
        if fa.size != st.k or neg[r:].any():
            self.counters["adopt_slots_bad"] += 1
            return None
        st.ps_r = r
        if r:
            self.counters["ps_adopt_released_blocks"] += r
        return fa

    def _ps_hold(self, st: CtxReq, fa: np.ndarray) -> tuple:
        """(pool thread, the hold of a taken-over cache) (slots, released): the released ordinals [0, r) carry the
        slots the prefill report named (the pending map forgets them), and the hold keeps none of them."""
        r = int(st.ps_r)
        if not r or st.fa is None or st.fa.size < r:
            return fa, r
        fa = np.asarray(fa, np.int64).copy()
        fa[:r] = st.fa[:r]
        return fa, r

    def _ps_free(self, st: CtxReq) -> dict:
        """CTX_FREE's "released": the slots of [0, r) whose pages no other holder here keeps (another hold, a running
        request, a lent unit), -1 for the others: the directory drops its copies of those blocks at those slots (a
        shared page stays a copy). Nothing without a release, nor for what the engine's hook reported already."""
        r = int(st.ps_r)
        if not r or st.fa is None or st.ps_rel >= r:
            return {}
        sl = np.asarray(st.fa[:r], np.int64).copy()
        kept = self._slot_holds.held(sl) | self._pending_slots.has(sl) | self._fa_lent.held(sl)
        sl[kept] = -1
        sl[:st.ps_rel] = -1  # (PREFIX_RELEASED named them)
        self.counters["ps_free_released_blocks"] += int((sl >= 0).sum())
        return {"released": P.pack(sl)}

    # ------------------------------------------------------------------------------ ctx: the engine's release hook
    def ps_prefix_released(self, req, k: int) -> None:
        """(the engine's thread; kv_hooks.on_prefix_released) The engine gave the pages of blocks [0, k) of request
        ``req`` back, at receive or at prefill end: they are no copy here from now on. One job, behind the request's
        prefill report (``_job_ps_released``); no lock, no message here, and never an exception into the engine."""
        if not self._ps_hook:
            return
        st = self._ctx.get(getattr(req, "py_request_id", None))
        if st is None or k <= 0:
            self.counters["ps_hook_unknown"] += 1
            return
        st.ps_spoiled = True  # (before the engine can reuse the pages: a push of them still in flight fails)
        self._jobs.append(("ps_released", st, int(k)))
        self.ch.wake()

    def _job_ps_released(self, st: CtxReq, k: int) -> None:
        """PREFIX_RELEASED {req, released}: the slots of [0, k) its prefill report named, -1 where another holder here
        keeps the page (another hold, a running request, a lent unit) or where an earlier report named it; the
        request's own entries there leave the pending map (a drop for such a slot is never the request's). The service
        handles it as CTX_FREE's "released", now. A request with no prefill report has its CTX_FREE do it."""
        if st.fa is None:
            self.counters["ps_hook_unreported"] += 1
            return
        k, lo = min(int(k), int(st.fa.size)), int(st.ps_rel)
        if k <= lo:
            return
        sl = np.asarray(st.fa[:k], np.int64).copy()
        self._pending_slots.forget(st, sl[lo:], done=False)
        kept = self._slot_holds.held(sl) | self._pending_slots.has(sl) | self._fa_lent.held(sl)
        sl[kept] = -1
        sl[:lo] = -1
        st.ps_rel = k
        self.counters["ps_hook_released_blocks"] += int((sl >= 0).sum())
        self.ch.send({"t": P.PREFIX_RELEASED, "req": st.ref, "released": P.pack(sl)})
