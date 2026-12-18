# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix streaming on TensorRT-LLM ranks (prefixstream.py, genlanding.py) against the real service, with the engine's
seams faked (tests/adapters/trtllm/fake_prefix_stream.py); the switches-on replay set runs these scenarios.

The world: ctx ranks on node0, generation ranks on node1 (the generation server the engine hints; node2 with
``gen_nodes=2``). A conversation's first turn decodes on node1 and its prompt rests in node1's host after it; its
second turn lands that prefix on the ctx and goes on, and the generation rank that admits it lands [0, k) itself.

- ctx, ``TRTLLM_ATRIUM_PREFIX_RELEASE=prefill_end``: at the first chunk the rank sets the request's k (nothing else
  does: the plan's landed whole blocks, at most (prompt - 1) / tokens per block, only toward a generation server that
  lands prefixes and never on a retry) and sends STAGE ([0, b), b the plan's landed blocks and at most k), STAGED, the
  verdict at prefill end (yes from STAGED alone), RELEASE, the engine's release;
  the take-over keeps [k, end) and the directory records no copy of the released blocks at the ctx;
- ``receive``: STAGE, no verdict; the engine releases at receive; the take-over the same;
- gen, ``TRTLLM_ATRIUM_GEN_LANDING=1``: GEN_ADMIT, GEN_PLAN, the landing into the rank's own slots after the admission
  fence (rung 1 from node1's host; rung 2, the main copy, on another node), LANDED with its rung; the slots the rank's
  own cache holds are never written; a failed landing (a failed read, the engine's deadline) is FAILED for the engine,
  then cancelled and CANCELLED; when the ctx released the prefix it never arrives (the engine frees it; were it to
  arrive, it would not be claimed), and the router's retry attaches and reports rung 3;
- a generation node whose gens do not land: STAGED not ok, the verdict says no, nothing is released;
- ctx push (``TRTLLM_ATRIUM_PREFIX_CTX_PUSH=1``): test_trtllm_prefix_push.py, in this module's world; here the
  switches-on replay row turns it on in every scenario whose ctx engine tells each release (``hook``);
- ``off`` with the engine's seams: nothing of it happens;
- identity: the router's address and the ranks' hellos name a node differently (an IP literal against a host name, and
  the reverse), and a server id that matches or does not: the server id decides where it matches, else the address is
  matched against each node's declared identities (``ADDRS``), for the k and for the STAGE alike."""
import os
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("msgpack")
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
import fake_prefix_stream as fps  # noqa: E402
from fake_kvcm import FA, TPB  # noqa: E402
from test_trtllm_flow import Deployment, toks  # noqa: E402

#: a DEP context server whose engine streams prefixes and asks a verdict at prefill end
CTX_CAPS = C.Capabilities("ctx", "fetch", "whole", 4, C.DEPLOYED_HOOKS | {"prefix_stream", "release_verdict"})
#: the same whose engine tells the pool when it gives a request's prefix back (kv_hooks on_prefix_released)
CTX_HOOK_CAPS = C.Capabilities("ctx", "fetch", "whole", 4, CTX_CAPS.hooks | {"on_prefix_released"})
#: a DEP generation server whose engine waits for a lander at admission
GEN_CAPS = C.Capabilities("gen", "fetch", "whole", 16, C.DEPLOYED_HOOKS | {"prefix_stream", "prefix_lander"})
S = fps.LandingState
#: each node's identities as its ranks' hellos declare them (platform host_addrs: its name and interface addresses, in
#: platform.topology.host_key form; documentation addresses)
ADDRS = {f"node{n}": sorted([f"192.0.2.{10 + n}", f"2001:db8::{10 + n}", f"node{n}"]) for n in range(3)}


def world(mode="prefill_end", gen_landing=True, copies=False, gen_nodes=1, engine=None, server=None, hook=False,
          addrs=None, hosts=None, push=None, env=None, eta_q=None, **kw):
    """The deployment, each rank attached to its engine's prefix_stream module (``mods`` by rank name): the ctx ranks
    with ``mode``, the gens landing where ``gen_landing``. ``copies``: secondary copies on (a ctx's pages stay a copy
    after the hand-off); ``engine``: the modules' other arguments (fps.Module); ``server``: the gens are the
    attention-DP ranks 0, 1, ... of that generation server (their place: caps.gen_place), each on NUMA node rank % 2,
    or {node: its server}; ``hook``: the ctx engines call on_prefix_released; ``addrs``: {node: the identities its
    ranks declare} (ADDRS); ``hosts``: {node: the host its ranks' hellos say instead of its name} (an IP literal, as
    host_name reports a node whose kernel host name is one); ``push``: TRTLLM_ATRIUM_PREFIX_CTX_PUSH on the ctx ranks
    (None: as the environment says, the switches-on replay row's); ``env``: more of the ranks' variables;
    ``eta_q``: TRTLLM_ATRIUM_GEN_LAND_ETA_Q (None: unset); ``kw``: more Deployment keywords (``gen_pool``)."""
    push = os.environ.get("TRTLLM_ATRIUM_PREFIX_CTX_PUSH", "0") == "1" if push is None else push
    mods = {}
    gens = []
    ranks_of = {}
    addrs = ADDRS if addrs is None else addrs

    def setup(r):
        node = r.cfg.host
        mods[r.cfg.name] = mod = fps.Module(prefill_end=mode == "prefill_end", **(engine or {}))
        place = None
        srv = server.get(node) if isinstance(server, dict) else server
        if srv is not None and r.role == "gen":
            place = (srv, ranks_of.get(srv, 0))
            ranks_of[srv] = place[1] + 1
            r.be.numa = len(gens) % 2
            gens.append(r)
        r.cfg.host = (hosts or {}).get(node, node)
        r.ps_attach(mod, env={"TRTLLM_ATRIUM_PREFIX_RELEASE": mode,
                              "TRTLLM_ATRIUM_GEN_LANDING": "1" if gen_landing else "0",
                              "TRTLLM_ATRIUM_PREFIX_CTX_PUSH": "1" if push else "0", **(env or {}),
                              **({"TRTLLM_ATRIUM_GEN_LAND_ETA_Q": eta_q} if eta_q is not None else {})}, place=place,
                    addrs=addrs.get(node, ()))

    d = Deployment(ctx_nodes=1, gen_nodes=gen_nodes, per_node=2,
                   caps={"ctx": CTX_HOOK_CAPS if hook else CTX_CAPS, "gen": GEN_CAPS},
                   rank_setup=setup, **({"sets": {"copies": True}} if copies else {}), **kw)
    return d, mods


def first_turn(d, conv, gen=0):
    """Turn 1 on ctx 0, handed to gen ``gen``, whose decode end spills the prompt to its node's host."""
    r0, g = d.ctx(0), d.gen(gen)
    rid, ref, c, m = d.ctx_request(r0, conv, expect_gen=True)
    grid, gc = d.handoff(r0, c, g, ref, conv)
    d.ctx_free(r0, rid, c)
    d.gen_end(g, grid, gc)
    d.pump()
    d.check()


def ps_k(req, m, tokens):
    """The k the context rank set on the request at its first chunk: its plan's landed blocks ``m``, at most
    (prompt - 1) / tokens per block."""
    k = req.py_disaggregated_params.prefix_stream_blocks
    assert k == min(m, (len(tokens) - 1) // TPB) and k > 0
    return k


def second_turn(d, mods, k=None, verdict=True, seed=1, ctx=0, first_gen=0):
    """Turn 2 on ctx ``ctx``: the first turn's prompt (decoded on gen ``first_gen``) and more, toward node1; ``k``: a k
    the request comes with (None: the rank sets it). Returns (rid, ref, cache, landed, request, verdict, tokens)."""
    conv = toks(seed, 41)
    first_turn(d, conv, first_gen)
    conv2 = conv + toks(seed + 100, 18)
    r0 = d.ctx(ctx)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, k=k, verdict=verdict)
    return rid, ref, c, m, req, yes, conv2


def land(d, mods, g, ref, tokens, k, released, **kw):
    """The request's admission on generation rank ``g``: (rid, cache, request, state, k its receive leaves out)."""
    return fps.gen_admit(d, g, mods[g.cfg.name], ref, tokens, k=k, released=bool(released), **kw)


def ctx_copies(d, rank, tokens, a, b):
    """{position: slot} of the directory's copies at ``rank``'s location of blocks [a, b) of ``tokens``' chain."""
    svc, core = d.svc, d.svc.core
    keys = P.key_list(P.chain_keys(np.asarray(tokens, np.int64), TPB, b))
    st = core.ls[svc.parts[rank.cfg.name].loc]
    out = {}
    for run, lo, hi in svc._path_segs(keys, b):
        for cp in run.ext:
            if cp.loc is st and cp.slots is not None:
                for i in range(max(cp.a, lo, a), min(cp.b, hi, b)):
                    out[i] = int(cp.slots[i - cp.a])
    return out


def held_slots(rank):
    return {int(s) for h in rank._holds.values() for s, k in zip(h.fa, h.kept) if k}


def writes(rank):
    """The FA slots of ``rank``'s GPU every copy and NIC read writes from now on (a list it appends to)."""
    out = []
    be = rank.be
    copy, nic = be.copy, be.nic_transfer

    def c(dst_store, dst, src_store, src, stream=None):
        if dst_store == be.gpu_store() and FA in dst:
            out.extend(int(x) for x in np.asarray(dst[FA]).tolist())
        return copy(dst_store, dst, src_store, src, stream=stream)

    def n(op, local_store, local_slots, arena, remote_slots, stripe=None):
        if op == "read" and FA in local_slots:
            out.extend(int(x) for x in np.asarray(local_slots[FA]).tolist())
        return nic(op, local_store, local_slots, arena, remote_slots, stripe=stripe)

    be.copy, be.nic_transfer = c, n
    return out


# ------------------------------------------------------------------------------------------------------- ctx
@pytest.mark.parametrize("copies", [False, True])
def test_prefill_end_stages_at_the_first_chunk_releases_on_the_verdict_and_keeps_the_rest(copies):
    d, mods = world(copies=copies)
    r0, g = d.ctx(int(copies)), d.gen(0)  # (with copies: a ctx whose pages are its own)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, ctx=int(copies))
    k = ps_k(req, m, conv2)
    assert m >= k  # (the prefix landed from node1's host)
    assert r0.counters["ps_stage_sent"] == 1 and r0.counters["ps_staged_ok"] == 1
    assert d.svc.counters["staged_ok"] == 1
    st = r0._ctx[rid]
    assert st.ps_staged >= k and yes is True and st.ps_k == k
    assert r0.counters["ps_released"] == 1 and d.svc.counters["release_verdicts_yes"] == 1
    assert r0.lat["ps_verdict_us"].n == 1
    g_ = d.svc.core.grants[ref]
    assert g_.released and g_.deadline is not None
    released = [int(s) for s in st.fa[:k]]
    assert all(s < 0 for s in c.fa[:k])  # (the engine gave them back)
    assert not ctx_copies(d, r0, conv2, 0, k)  # (the directory's working copy of [0, k) at the ctx went)
    d.svc.core.check()
    # the gen lands [0, k), its receive asks for [k, end) only; then the ctx's request ends: its take-over keeps the rest
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, yes)
    assert state == S.DONE_STAGED and kout == k
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    h = [r0._holds[i] for i in r0._holds_by_ref.get(ref, [])]
    assert all(not x.kept[:k].any() for x in h)
    assert r0.counters["ps_adopt_released_blocks"] == k and r0.counters["errors"] == 0
    assert r0.counters["ps_free_released_blocks"] == k  # (no other holder keeps those pages)
    assert not set(released) & held_slots(r0)
    assert all(ctx_copies(d, r0, conv2, 0, k).get(i) != s for i, s in enumerate(released))
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("copies", [False, True])
def test_receive_stages_asks_no_verdict_and_the_take_over_after_a_release_at_receive_keeps_the_rest(copies):
    d, mods = world(mode="receive", copies=copies)
    r0, g = d.ctx(int(copies)), d.gen(0)  # (with copies: a ctx whose pages are its own)
    assert r0._ps_mode == "receive" and isinstance(mods[r0.cfg.name].get_release_verdict(), fps._No)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, ctx=int(copies))
    k = ps_k(req, m, conv2)
    assert yes is False and r0.counters["ps_stage_sent"] == 1 and r0.counters["ps_released"] == 0
    assert r0.lat["ps_verdict_us"].n == 0  # (no verdict of this rank's: the engine's default)
    st = r0._ctx[rid]
    released = [int(s) for s in st.fa[:k]]
    assert ctx_copies(d, r0, conv2, 0, k)  # (its working copy: nothing told the directory yet)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, False)
    assert state == S.DONE_STAGED and kout == k
    # every receiver left [0, k) out: the engine releases them at receive
    fps.release(r0.be.k, c, k)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    assert r0.counters["ps_adopt_released_blocks"] == k and r0.counters["errors"] == 0
    assert r0.counters["ps_free_released_blocks"] == k  # (no other holder keeps those pages)
    assert not set(released) & held_slots(r0)
    assert all(ctx_copies(d, r0, conv2, 0, k).get(i) != s for i, s in enumerate(released))
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_a_generation_node_that_does_not_land_gets_no_release():
    d, mods = world(gen_landing=False)
    r0, g = d.ctx(0), d.gen(0)
    assert mods[g.cfg.name].get_lander() is None and not g._gl_on
    assert not any(x.get("lands_prefix") for x in r0.locs.values())  # (READY: no gen lands prefixes)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = 6
    assert req.py_disaggregated_params.prefix_stream_blocks is None and r0.counters["ps_k_no_lander"] == 1
    assert r0.counters["ps_stage_sent"] == 0 and r0.counters["ps_stage_none"] == 1  # (no k: no STAGE)
    assert yes is None and r0.counters["ps_released"] == 0 and all(s >= 0 for s in c.fa[:k])
    grid, gc = d.handoff(r0, c, g, ref, conv2)
    d.ctx_free(r0, rid, c)
    assert r0.counters["ps_adopt_released_blocks"] == 0
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_the_verdict_says_no_before_staged_and_beyond_the_staged_range():
    d, mods = world()
    r0 = d.ctx(0)
    conv = toks(3, 41)
    first_turn(d, conv)
    conv2 = conv + toks(103, 18)
    mod = mods[r0.cfg.name]
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mod, conv2, k=6, verdict=False)
    st = r0._ctx[rid]
    staged = st.ps_staged
    assert staged >= 6
    v = mod.get_release_verdict()
    assert not v.release_ok(req, staged + 1)  # (beyond what STAGED holds)
    st.ps_staged = 0
    assert not v.release_ok(req, 6)  # (no STAGED yet)
    st.ps_staged = staged
    req.py_prefix_ctx_responded = True
    assert not v.release_ok(req, 6)  # (the response left: the engine would not release)
    assert r0.counters["ps_released"] == 0 and r0.lat["ps_verdict_us"].n == 3
    d.handoff(r0, c, d.gen(0), ref, conv2)
    d.ctx_free(r0, rid, c)
    d.check()


def test_off_with_the_engines_seams_changes_nothing():
    d, mods = world(mode="off", gen_landing=False)
    r0, g = d.ctx(0), d.gen(0)
    assert r0._ps_mode == "off" and isinstance(mods[r0.cfg.name].get_release_verdict(), fps._No)
    assert mods[g.cfg.name].get_lander() is None
    assert P.CAP_PREFIX_RELEASE not in d.svc.parts[r0.cfg.name].capabilities
    assert P.CAP_GEN_PREFIX_LANDING not in d.svc.parts[g.cfg.name].capabilities
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    assert yes is None and req.py_disaggregated_params.prefix_stream_blocks is None  # (off: no k, no verdict)
    assert all(s >= 0 for s in c.fa[:6])
    assert not any(k.startswith(("ps_", "gen_land")) for r in d.ranks.values() for k, v in r.counters.items() if v)
    grid, gc = d.handoff(r0, c, g, ref, conv2)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_the_ctx_sets_k_only_toward_a_gen_that_lands_and_never_on_a_retry():
    """Nothing in the engine or the router sets a request's k: the context rank does at the first chunk (its plan's
    landed whole blocks, at most (prompt - 1) / tokens per block), only where the hinted server's gens land prefixes
    (READY says so to a ctx that declares prefix_release), never on the router's retry, and keeps a k already set."""
    d, mods = world()
    r0, g = d.ctx(0), d.gen(0)
    lands = [x for x in r0.locs.values() if x.get("lands_prefix")]
    assert lands and {x["host"] for x in lands} == {"node1"} and r0._ps_lands("node1")
    assert not any(x.get("lands_prefix") for x in g.locs.values())  # (READY says it to a ctx that streams only)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    assert r0.counters["ps_k_set"] == 1 and r0.counters["ps_stage_sent"] == 1 and yes is True
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, yes)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.gen_end(g, grid, gc)
    # the router's retry: no k, no STAGE
    rid2, ref2, c2, m2, req2, yes2 = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, ref=f"{ref}-r", retry_of=ref)
    assert req2.py_disaggregated_params.prefix_stream_blocks is None and r0.counters["ps_k_set"] == 1
    assert r0.counters["ps_stage_sent"] == 1 and yes2 is None
    d.handoff(r0, c2, g, ref2, conv2)
    d.ctx_free(r0, rid2, c2)
    # a k the request comes with stays
    conv3 = conv2 + toks(77, 9)
    rid3, ref3, c3, m3, req3, yes3 = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv3, k=3, verdict=False)
    assert req3.py_disaggregated_params.prefix_stream_blocks == 3 and r0.counters["ps_k_set"] == 1
    d.handoff(r0, c3, g, ref3, conv3)
    d.ctx_free(r0, rid3, c3)
    d.check()
    # toward a server whose gens do not land (another host): no k
    conv4 = toks(8, 41)
    first_turn(d, conv4)
    conv4 = conv4 + toks(108, 18)
    rid4, ref4, c4, m4, req4, yes4 = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv4, hint="http://node9:8336")
    assert m4 > 0 and req4.py_disaggregated_params.prefix_stream_blocks is None
    assert r0.counters["ps_k_no_lander"] == 1 and yes4 is None and r0.counters["ps_stage_sent"] == 1
    d.handoff(r0, c4, g, ref4, conv4)
    d.ctx_free(r0, rid4, c4)
    d.check()


@pytest.mark.parametrize("hinted", [2, 7])
def test_stage_goes_to_the_node_of_the_rank_the_hints_name(hinted):
    """The hints name the generation server by its id (gen_server_id: what its ranks declare, their KV cache
    transceiver's instance_name) and the rank (gen_rank_hint: its attention-DP rank). Rank 2 is on node2 while the
    server's address names node1: the prefix is staged into node2's host and lands there on rung 1. A rank the service
    does not know: the address's host, as before."""
    d, mods = world(gen_nodes=2, server="srv-a")
    r0 = d.ctx(0)
    gens = sorted((d.gen(i) for i in range(4)), key=lambda x: x._gl_place[1])
    plat = d.svc.parts[gens[2].cfg.name].platform
    assert (plat["server"], plat["adp_rank"], plat["host"], plat["numa"]) == ("srv-a", 2, "node2", 0)
    assert {x.get("server") for x in r0.locs.values() if x.get("lands_prefix")} == {"srv-a"}
    conv = toks(21, 41)
    first_turn(d, conv)  # (its prompt rests in node1's host)
    conv2 = conv + toks(121, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, server_id="srv-a", rank_hint=hinted)
    k = ps_k(req, m, conv2)
    assert yes is True and r0.counters["ps_stage_to_rank"] == 1
    known = hinted == 2
    assert d.svc.counters["stage_to_rank" if known else "stage_rank_unknown"] == 1
    assert d.svc.counters["stage_moves"] == (1 if known else 0)  # (node1's host holds it already)
    g = gens[2] if known else gens[0]
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=k, released=True,
                                                rank_hint=hinted)
    assert state == S.DONE_STAGED and kout == k and d.svc.counters["gen_land_rung1"] == 1
    d.verify_cache(g.be.k, gc, conv2, k)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("mode", ["prefill_end", "receive"])
def test_the_engines_release_hook_drops_the_ctx_copy_at_once_and_ctx_free_names_nothing_more(mode):
    """An engine that calls on_prefix_released (at prefill end, at receive): the rank sends PREFIX_RELEASED at once and
    the directory's copies of [0, k) at the ctx go then, before the hand-off and the request's end (with secondary
    copies on: never kept as one); its CTX_FREE names no released block. Without the hook: CTX_FREE's "released"
    (the scenarios above)."""
    d, mods = world(mode=mode, copies=True, hook=True)
    r0, g = d.ctx(1), d.gen(0)  # (with copies: a ctx whose pages are its own)
    assert r0._ps_hook and r0.cfg.caps.tells_prefix_released
    sent = []
    send = r0.ch.send
    r0.ch.send = lambda msg: (sent.append(msg), send(msg))
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, ctx=1)
    k = ps_k(req, m, conv2)
    st = r0._ctx[rid]
    released = [int(s) for s in st.fa[:k]]
    if mode == "prefill_end":
        assert yes is True and r0.counters["ps_hook_released_blocks"] == k and not ctx_copies(d, r0, conv2, 0, k)
    else:
        assert yes is False and ctx_copies(d, r0, conv2, 0, k)  # (nothing released yet)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, yes)
    assert state == S.DONE_STAGED and kout == k
    if mode == "receive":
        fps.release(r0.be.k, c, k, r0, req)  # (every receiver left [0, k) out; then the hook)
        d.pump()
        assert r0.counters["ps_hook_released_blocks"] == k and not ctx_copies(d, r0, conv2, 0, k)
    assert [x for x in sent if x["t"] == P.PREFIX_RELEASED][0]["req"] == ref
    assert d.svc.counters["prefix_released_msgs"] == 1
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    assert all(ctx_copies(d, r0, conv2, 0, k).get(i) != s for i, s in enumerate(released))  # (the claim kept none)
    d.ctx_free(r0, rid, c)
    (free,) = [x for x in sent if x["t"] == P.CTX_FREE and x["req"] == ref]
    assert "released" not in free and r0.counters["ps_free_released_blocks"] == 0
    assert r0.counters["ps_adopt_released_blocks"] == k and r0.counters["errors"] == 0
    assert not set(released) & held_slots(r0)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("copies", [False, True])
def test_a_ctx_release_that_comes_after_the_gens_claim_leaves_no_ctx_copy_of_the_prefix(copies):
    """The ctx's RELEASE is held back until after the generation side landed [0, k), received the rest and claimed:
    its GEN_ADMIT said the ctx released [0, k) (the engine's flag on its request), so the claim keeps no ctx copy of
    them (with secondary copies on, it would have kept one, stale: its pages are the engine's again) and names none of
    their pages in an order; the late RELEASE opens no second grant."""
    d, mods = world(copies=copies)
    r0, g = d.ctx(int(copies)), d.gen(0)
    held = []
    send = r0.ch.send
    r0.ch.send = lambda msg: held.append(msg) if msg["t"] == P.RELEASE else send(msg)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, ctx=int(copies))
    k = ps_k(req, m, conv2)
    st = r0._ctx[rid]
    released = [int(s) for s in st.fa[:k]]
    assert yes is True and [x["t"] for x in held] == [P.RELEASE] and d.svc.counters["release_verdicts_yes"] == 0
    drops = []
    on_orders = r0._on_orders
    r0._on_orders = lambda msg: (drops.extend(int(x) for dd in msg.get("drops") or () if dd["kind"] == "fa"
                                              for x in P.unpack(dd["slots"]).tolist()), on_orders(msg))
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True)
    assert state == S.DONE_STAGED and d.svc.counters["release_by_gen"] == 1
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    assert not ctx_copies(d, r0, conv2, 0, k) and not set(drops) & set(released)
    r0.ch.send = send
    for msg in held:
        send(msg)
    d.pump()
    assert d.svc.counters["release_after_landing"] == 1 and ref not in d.svc.core.grants
    d.ctx_free(r0, rid, c)
    assert not ctx_copies(d, r0, conv2, 0, k)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


# ------------------------------------------------------------------------------------------------------- gen
def test_rung_1_lands_the_staged_copy_into_the_gens_own_slots_after_the_fence():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)  # (another gen of node1 than the one whose arena holds the copy)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    assert yes is True and g._gl_on and mods[g.cfg.name].get_lander() is g._gl_lander
    assert d.svc.parts[g.cfg.name].declares(P.CAP_GEN_PREFIX_LANDING)
    w = writes(g)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True)
    assert state == S.DONE_STAGED and kout == k
    assert sorted(w) == sorted(gc.fa[:k])  # (its own slots, each once)
    d.verify_cache(g.be.k, gc, conv2, k)  # (the prefix's bytes)
    assert g.counters["gen_land_rung1"] == 1 and g.lat["gen_land_ms"].n == 1
    assert d.svc.counters["gen_land_rung1"] == 1 and ref not in d.svc.core.grants  # (LANDED settled the grant)
    assert d.svc.counters["staged_wasted_bytes"] == 0
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    assert d.svc.counters["claims"] >= 2 and g.counters["gen_land_claim_refused"] == 0
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


@pytest.mark.parametrize("on", ["node2", "node1_unreadable_staged"])
def test_the_main_copy_lands_rung_2_on_another_node_or_when_the_staged_copy_fails(on):
    """The first turn rests in node2's host: turn 2 stages it toward node1 (a staging move); a gen on node2 is answered
    the main copy only, a gen on node1 falls through to it when the staged copy cannot be read."""
    d, mods = world(gen_nodes=2)
    r0 = d.ctx(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, first_gen=2)
    k = ps_k(req, m, conv2)
    assert yes is True and d.svc.counters["stage_moves"] == 1 and d.svc.counters["move_stage_done"] == 1
    if on == "node2":
        g = d.gen(3)
    else:
        g = d.gen(0)
        _unreadable_staged(g)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True)
    assert state == S.DONE_REMOTE and kout == k
    d.verify_cache(g.be.k, gc, conv2, k)
    assert d.svc.counters["gen_land_rung2"] == 1 and ref not in d.svc.core.grants
    if on == "node2":
        assert d.svc.counters["gen_admit_elsewhere"] == 1 and d.svc.counters["gen_plans_rungs_2"] == 1
    else:
        assert d.svc.counters["gen_plans_rungs_12"] == 1 and g.counters["gen_land_rung1_failed"] == 1
        assert g.counters["gen_land_read_error"] == 1 and g.counters["gen_land_bytes_nic"] > 0
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_a_gen_lands_rung_2_from_its_own_pool_by_a_copy_on_its_gpu_never_a_nic_read_of_itself():
    """Generation VRAM pool: the first turn's prompt rests in gen 0's own HBM after its decode, and the second turn
    is admitted on gen 0 again, whose rung 2 is its own pool. It is copied on the rank's own GPU: NIXL refuses a NIC
    transfer to the process's own agent (the fake world refuses it the same way)."""
    d, mods = world(gen_pool=True)
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    w = writes(g)
    peers = []
    nic = g.be.nic_transfer
    g.be.nic_transfer = lambda op, ls, lsl, arena, rs, stripe=None: (peers.append(bytes(arena.get("nic") or b"")),
                                                                     nic(op, ls, lsl, arena, rs, stripe=stripe))[1]
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, yes)
    assert d.svc.counters["gen_plans_rungs_2"] == 1  # (the main copy, in this rank's own pool)
    assert state == S.DONE_REMOTE and kout == k
    assert sorted(w) == sorted(gc.fa[:k])  # (its own slots, each once)
    d.verify_cache(g.be.k, gc, conv2, k)
    assert g.counters["gen_land_rung2"] == 1 and g.counters["gen_land_read_error"] == 0
    assert g.counters["gen_land_bytes_ce"] == k * g.be.page_bytes(FA) and g.counters["gen_land_bytes_nic"] == 0
    assert g.cfg.name.encode() not in peers and d.world.nic_self == 0  # (no NIC transfer to itself)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_a_gen_reads_a_host_daemons_arena_of_its_own_node_over_the_nic():
    """Host daemons on node1, whose gens keep no host arena: the first turn's decode end spills its prompt into the
    daemons' arenas of the gen's own node. The second turn is staged toward node2 (the hints name rank 2) and admitted
    on that node1 gen after all: its rung 2 is the main copy in its own node's daemon arena. That arena has no fabric
    export, so the spill and the landing go over the NIC (the daemon's agent the peer), never the copy engines."""
    d, mods = world(gen_nodes=2, server="srv-a", hostd_hosts=("node1",), hostd_bytes=16384)
    r0, g = d.ctx(0), d.gen(0)
    assert g._gl_place[1] == 0 and g.node in d.svc.hostd_nodes and g.own_arena is None
    conv = toks(21, 41)
    first_turn(d, conv)
    assert g.counters["move_bytes_nic_host_node"] > 0 and g.counters["move_failed"] == 0  # (its spill)
    conv2 = conv + toks(121, 18)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, server_id="srv-a", rank_hint=2)
    k = ps_k(req, m, conv2)
    assert yes is True and d.svc.counters["stage_moves"] == 1  # (into node2's host)
    w = writes(g)
    grid, gc, greq, state, kout = fps.gen_admit(d, g, mods[g.cfg.name], ref, conv2, k=k, released=True, rank_hint=2)
    assert d.svc.counters["gen_plans_rungs_2"] == 1  # (rung 1, node2's staged copy, is not for a node1 gen)
    assert state == S.DONE_REMOTE and kout == k
    assert sorted(w) == sorted(gc.fa[:k])
    d.verify_cache(g.be.k, gc, conv2, k)
    assert g.counters["gen_land_rung2"] == 1 and g.counters["gen_land_read_error"] == 0
    assert g.counters["gen_land_bytes_nic"] == k * g.be.page_bytes(FA) and g.counters["gen_land_bytes_ce"] == 0
    assert g.counters["arena_map_failed"] == 0 and d.world.nic_self == 0
    mine = {i for i, a in g.arenas.items() if a["owner"].startswith("hostd-") and int(a["node"]) == g.node}
    assert mine and all(g._via_nic(i) for i in mine)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def test_slots_its_own_cache_holds_are_never_written():
    d, mods = world()
    r0, g = d.ctx(0), d.gen(1)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    w = writes(g)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True, own=2)
    assert state == S.DONE_STAGED and g.counters["gen_land_skipped_blocks"] == 2
    assert sorted(w) == sorted(gc.fa[2:k]) and not set(gc.fa[:2]) & set(w)
    d.verify_cache(g.be.k, gc, conv2, k)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


def _unreadable_staged(rank):
    """The host arenas of ``rank``'s node (the staged copy's) cannot be mapped there: an import error."""
    staged = {i for i, a in rank.arenas.items() if int(a["node"]) == rank.node}
    store = rank._arena_store

    def unreadable(arena):
        if arena is not None and int(arena) in staged:
            raise OSError("import")
        return store(arena)

    rank._arena_store = unreadable


def _fail_reads(rank):
    """Every NIC read of ``rank`` ends in an error."""
    state = rank.be.nic_state
    rank.be.nic_state = lambda h: "ERR" if state(h) == "DONE" else "PROC"


@pytest.mark.parametrize("how", ["read_error", "deadline"])
def test_a_failed_landing_after_a_release_is_never_claimed_and_the_retry_reports_rung_3(how):
    d, mods = world(gen_nodes=2)
    r0, g = d.ctx(0), d.gen(0)  # (node1: the staged copy, then the main copy in node2's host over the NIC)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods, first_gen=2)
    k = ps_k(req, m, conv2)
    assert yes is True
    if how == "read_error":
        _unreadable_staged(g)
        _fail_reads(g)
        grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True)
        assert state == S.FAILED and g.counters["gen_land_rung1_failed"] == g.counters["gen_land_rung2_failed"] == 1
    else:
        grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, True, fence=False, deadline=3)
        assert state == "deadline" and g.counters["gen_land_starts"] == 1 and not g.lat["gen_land_ms"].n
    assert greq.cancel_state == S.CANCELLED and g.counters["gen_land_cancelled"] == (how == "deadline")
    d.pump()
    assert g.counters["gen_land_failed"] == 1
    assert d.svc.counters["gen_land_failed_kept"] == 1 and ref in d.svc.core.grants  # (kept for the retry)
    assert kout == k  # (released: its receive fails, it never reaches on_kv_received; the engine frees it)
    claims = d.svc.counters["claims"]
    assert g._gl_received(grid) and g.counters["gen_land_claim_refused"] == 1  # (were it to arrive: not claimed)
    assert not g.exec_adopt(grid, gc) and d.svc.counters["claims"] == claims  # (nothing claimed, nothing kept)
    g.be.k.close(gc)
    d.ctx_free(r0, rid, c)
    d.check()
    # the router's retry: a fresh attempt id with retry_of, the whole prompt through a ctx
    r1 = d.ctx(1)  # (another gen takes it: g's patched reads stay g's)
    rid2, ref2, c2, m2, req2, yes2 = fps.ctx_prefill(d, r1, mods[r1.cfg.name], conv2, ref=f"{ref}-2", retry_of=ref)
    assert yes2 is None and r1.counters["ps_stage_none"] >= 1  # (a retry: no k, no STAGE, no verdict)
    assert req2.py_disaggregated_params.prefix_stream_blocks is None
    g2 = d.gen(1)
    grid2, gc2, greq2, st2, kout2 = land(d, mods, g2, ref2, conv2, k, False, retry_of=ref)
    assert st2 is None and kout2 == 0 and d.svc.counters["gen_land_retries_attached"] == 1
    assert g2.counters["gen_plan_orphan"] == 0  # (no plan answers a retry)
    fps.gen_receive(d, r1, c2, g2, ref2, conv2, 0, g=gc2, rid=grid2)
    assert d.svc.counters["gen_land_rung3"] == 1 and ref not in d.svc.core.grants  # (the retry's arrival settles it)
    d.ctx_free(r1, rid2, c2)
    d.check()
    d.gen_end(g2, grid2, gc2)
    d.check()


def test_a_retry_admission_gets_no_plan_and_a_plan_after_an_early_cancel_is_an_orphan():
    """A retry's GEN_ADMIT is not answered: the generation rank counts no orphan for it. A landing the engine cancels
    after its GEN_ADMIT left and before its plan came: that plan is an orphan."""
    d, mods = world()
    r0, g = d.ctx(0), d.gen(0)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    plans = []
    on_plan = g._gl_on_plan
    g._gl_on_plan = lambda msg: (plans.append(msg["req"]), on_plan(msg))
    land(d, mods, g, f"{ref}-r", conv2, k, False, retry_of=ref)
    d.pump()
    assert g.counters["gen_land_retries"] == 1 and d.svc.counters["gen_land_retries_attached"] == 1
    assert plans == [] and g.counters["gen_plan_orphan"] == 0
    lander = mods[g.cfg.name].get_lander()
    gq = fps.Req(9001, ref, len(conv2), k=k, hint=None)
    gc = g.be.k.new_cache(np.asarray(conv2, np.int64), None)
    g.be.k.grow(gc, -(-len(conv2) // TPB), history=len(conv2))
    lander.start(9001, gq, k, {FA: [int(x) for x in gc.fa[:k]]}, g.be.record())
    g.pump(0)  # (its GEN_ADMIT goes; the plan waits in the rank's inbox)
    lander.cancel(9001)  # (the engine's deadline, before the plan came)
    d.pump()
    assert plans == [ref] and g.counters["gen_plan_orphan"] == 1
    assert fps.cancel_wait(d, lander, mods[g.cfg.name], 9001)[0] == S.CANCELLED
    g.be.k.close(gc)


def test_receive_a_failed_landing_takes_the_whole_prompt_and_is_claimed():
    d, mods = world(mode="receive", gen_nodes=2)
    r0, g = d.ctx(0), d.gen(2)
    rid, ref, c, m, req, yes, conv2 = second_turn(d, mods)
    k = ps_k(req, m, conv2)
    _fail_reads(g)
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, False)
    assert state == S.FAILED and kout == 0  # (the engine publishes k = 0: the ctx still holds [0, k))
    d.pump()
    assert ref not in d.svc.core.grants  # (not released: the failed report settles the grant)
    claims = d.svc.counters["claims"]
    fps.gen_receive(d, r0, c, g, ref, conv2, 0, g=gc, rid=grid)
    assert d.svc.counters["claims"] == claims + 1 and g.counters["gen_land_claim_refused"] == 0
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()


# ------------------------------------------------------------------------------------------------------- identity
def streamed(d, mods, hint, gen=0, server_id=None, seed=31):
    """Turn 1 decoded on gen ``gen``, turn 2 on ctx 0 with the router's hints: the server's address as its
    configuration writes it (``hint``) and its id (``server_id``). Its k is set, its prefix staged into the host of gen
    ``gen``'s node (STAGED: the verdict says yes) and that gen lands it on rung 1; then the request ends. Returns the
    host the service staged it into."""
    conv = toks(seed, 41)
    first_turn(d, conv, gen)  # (its prompt rests in that gen's node's host)
    conv2 = conv + toks(seed + 100, 18)
    r0, g = d.ctx(0), d.gen(gen)
    rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, hint=hint, server_id=server_id)
    k = ps_k(req, m, conv2)
    assert yes is True and r0.counters["ps_k_no_lander"] == 0 and r0.counters["ps_stage_sent"] == 1
    host = d.svc._ps[ref]["host"]
    grid, gc, greq, state, kout = land(d, mods, g, ref, conv2, k, yes)
    assert state == S.DONE_STAGED and kout == k and d.svc.counters["gen_land_rung1"] == 1
    d.verify_cache(g.be.k, gc, conv2, k)
    fps.gen_receive(d, r0, c, g, ref, conv2, kout, g=gc, rid=grid)
    d.ctx_free(r0, rid, c)
    d.check()
    d.gen_end(g, grid, gc)
    d.check()
    return host


@pytest.mark.parametrize("hint", ["http://192.0.2.11:8336", "http://[2001:db8::11]:8336", "192.0.2.11:8336"])
def test_a_router_that_names_gens_by_address_while_their_hellos_say_a_host_name(hint):
    """The router's configuration names the generation server by an IP literal (IPv6 in brackets); its ranks' hellos
    say their node's short name and declare its addresses: the address is matched against those, for the k and for
    the STAGE alike."""
    d, mods = world()
    assert streamed(d, mods, hint) == "node1" and d.svc.counters["stage_host_unknown"] == 0
    plat = d.svc.parts[d.gen(0).cfg.name].platform
    assert plat["host"] == "node1" and plat["host_addrs"] == ADDRS["node1"]
    assert d.svc.parts[d.ctx(0).cfg.name].platform["host_addrs"] == ADDRS["node0"]  # (a streaming ctx's too)


def test_a_router_that_names_gens_by_name_while_their_hellos_say_an_address():
    """The reverse: the ranks' hellos say an IP literal (the node's kernel host name is one) and declare the node's
    names; the router names the server by its fully qualified name."""
    d, mods = world(hosts={"node1": "192.0.2.11"})
    assert {x["host"] for x in d.ctx(0).locs.values() if x.get("lands_prefix")} == {"192.0.2.11"}
    assert streamed(d, mods, "http://node1.example.test:8336") == "192.0.2.11"


def test_a_server_id_that_matches_decides_whatever_the_address_says():
    """The id the router sends (gen_server_id) is the server's on node1, while its address names node2, whose gens
    land for another server: k is set by the id, and the prefix is staged into node1's host (the server's ranks'
    node), not node2's, with no rank hint; the gen on node1 lands it from there."""
    d, mods = world(gen_nodes=2, server={"node1": "srv-a", "node2": "srv-b"})
    assert streamed(d, mods, "http://node2:8336", server_id="srv-a") == "node1"
    assert d.svc.counters["stage_host_by_server"] == 1 and d.ctx(0).counters["ps_stage_to_rank"] == 0


def test_a_server_id_that_does_not_match_falls_back_to_the_nodes_identities():
    """An id no landing gen declares (another server's, or none reported): the address decides, matched against the
    nodes' identities (an IP literal while the hellos say host names), for the k and for the STAGE."""
    d, mods = world(server="srv-a")
    assert streamed(d, mods, "http://192.0.2.11:8336", server_id="srv-x") == "node1"
    assert d.svc.counters["stage_host_by_server"] == 0 and d.svc.counters["stage_host_unknown"] == 0


def test_an_address_that_names_no_landing_node_gets_no_k_and_says_why_once():
    """An address no node declares, and one two nodes declare (it names neither): no k, the whole prompt in the
    hand-off; the rank logs its inputs and READY's sets once."""
    shared = {n: sorted(a + ["203.0.113.5"]) for n, a in ADDRS.items()}
    d, mods = world(gen_nodes=2, addrs=shared)
    r0 = d.ctx(0)
    logged = []
    r0.cfg.log = NS(**{lv: (lambda m, lv=lv: logged.append((lv, m))) for lv in ("info", "warning", "error")})
    for i, hint in enumerate(("http://198.51.100.7:8336", "http://203.0.113.5:8336")):
        conv = toks(41 + i, 41)
        first_turn(d, conv)
        conv2 = conv + toks(141 + i, 18)
        rid, ref, c, m, req, yes = fps.ctx_prefill(d, r0, mods[r0.cfg.name], conv2, hint=hint)
        assert m > 0 and req.py_disaggregated_params.prefix_stream_blocks is None and yes is None
        assert r0.counters["ps_k_no_lander"] == i + 1 and r0.counters["ps_stage_sent"] == 0
        d.handoff(r0, c, d.gen(0), ref, conv2)
        d.ctx_free(r0, rid, c)
        d.check()
    warned = [m for lv, m in logged if lv == "warning" and "ps_k_no_lander" in m]
    assert len(warned) == 1 and "'198.51.100.7'" in warned[0] and "'node1'" in warned[0]
    assert "'203.0.113.5': None" in warned[0]

