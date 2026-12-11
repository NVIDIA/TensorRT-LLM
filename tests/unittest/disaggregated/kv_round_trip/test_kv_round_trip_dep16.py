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
"""CPU tests of KV round trip on a pipeline-parallel context with an attention-DP generation side (PP4 CTX x DEP16 GEN).

- Fragment geometry: a head-matched pool pair (every generation rank of an attention-DP group holds every KV
  head) is copied by the forward mapper's layer-run merge (``IntactMapper._merge_contiguous``, read from its
  source so the test follows the package code) as one run per (block, stage) of the stage's whole slot; the
  return is that run reversed and covers the context slot exactly.
- One attention-DP generation rank is the only writer of each context stage's destination, and it returns
  to all four stages.
- The early return of a fixed-length request (``KvRoundTripConfig.early_return_iters``) announces the READY a few
  iterations before the last one, at most once, and only without an end id and stop words.
- The per-process return path transport builds its roles on demand and connects to every context rank once.
"""

import ast
import dataclasses
import importlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402
import test_kv_round_trip_runtime as R  # noqa: E402

pytestmark = pytest.mark.cpu_only

inverse_map = F.round_trip_module("inverse_map")
runtime = importlib.import_module(F.ROUND_TRIP_PKG.__name__ + ".runtime")
Answer = F.records.Answer
CtxState = F.records.CtxState

_PEER_PY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    *[".."] * 4,
    "tensorrt_llm",
    "_torch",
    "disaggregation",
    "native",
    "mixers",
    "attention",
    "peer.py",
)


def _merge_contiguous():
    """``IntactMapper._merge_contiguous`` compiled from the package source (its module needs the full package)."""
    tree = ast.parse(open(_PEER_PY).read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "IntactMapper":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == "_merge_contiguous":
                    fn.decorator_list = []
                    mod = ast.Module(body=[fn], type_ignores=[])
                    ns = {"np": np}
                    exec(compile(mod, _PEER_PY, "exec"), ns)  # noqa: S102 - test-only, repository source
                    return ns["_merge_contiguous"]
    raise AssertionError("IntactMapper._merge_contiguous not found")


# PP4 context stage (TP1, all heads) <-> DEP16 generation rank (attention DP: all heads, all layers).
STAGES = 4
FA_LAYERS_PER_STAGE = 4
BYTES_PER_LAYER = 64 << 10  # K and V of every head for one block, FP8
CTX_SLOT = FA_LAYERS_PER_STAGE * BYTES_PER_LAYER
GEN_SLOT = STAGES * CTX_SLOT


def test_dep16_forward_map_is_one_run_per_block_and_stage():
    merge = _merge_contiguous()
    for stage in range(STAGES):
        layers = np.arange(FA_LAYERS_PER_STAGE, dtype=np.int64)
        ctx_off = layers * BYTES_PER_LAYER  # the stage's own slot
        gen_off = (
            stage * FA_LAYERS_PER_STAGE + layers
        ) * BYTES_PER_LAYER  # the stage's layers in the GEN slot
        runs = merge(ctx_off, gen_off, BYTES_PER_LAYER)
        assert runs == [
            (0, stage * CTX_SLOT, CTX_SLOT)
        ]  # 256 KiB, one descriptor per (block, stage)


def test_tep4_like_offsets_do_not_merge_across_a_gap():
    # A layer whose region is not adjacent on one side starts a new run (the mapper never over-copies).
    merge = _merge_contiguous()
    ctx_off = np.array([0, BYTES_PER_LAYER, 3 * BYTES_PER_LAYER], dtype=np.int64)
    gen_off = np.array([0, BYTES_PER_LAYER, 2 * BYTES_PER_LAYER], dtype=np.int64)
    assert merge(ctx_off, gen_off, BYTES_PER_LAYER) == [
        (0, 0, 2 * BYTES_PER_LAYER),
        (3 * BYTES_PER_LAYER, 2 * BYTES_PER_LAYER, BYTES_PER_LAYER),
    ]


def _dep16_return(n_blocks, stage, ctx_pages, gen_pages, ctx_base=1 << 40, gen_base=1 << 41):
    """The forward pairs of one (stage, DEP rank) flow, reversed as ``Sender.round_trip_build_return_meta`` does."""
    merge = _merge_contiguous()
    layers = np.arange(FA_LAYERS_PER_STAGE, dtype=np.int64)
    runs = merge(
        layers * BYTES_PER_LAYER,
        (stage * FA_LAYERS_PER_STAGE + layers) * BYTES_PER_LAYER,
        BYTES_PER_LAYER,
    )
    ctx_parts, gen_parts, specs = [], [], []
    for c_off, g_off, size in runs:
        pair = SimpleNamespace(
            src=SimpleNamespace(
                memory=SimpleNamespace(
                    ptrs=ctx_base + ctx_pages * CTX_SLOT + c_off, bytes_per_region=size
                )
            ),
            dst=SimpleNamespace(
                memory=SimpleNamespace(
                    ptrs=gen_base + gen_pages * GEN_SLOT + g_off, bytes_per_region=size
                )
            ),
        )
        inverse_map.collect_pairs(pair, ctx_parts, gen_parts, specs)
    counts, values = zip(*specs)
    sizes = np.repeat(np.array(values, dtype=np.int64), counts)
    return np.concatenate(gen_parts), np.concatenate(ctx_parts), sizes


def test_dep16_inverse_covers_the_context_slot_and_reads_the_stage_slice():
    rng = np.random.default_rng(5)
    n = 37
    ctx_pages = rng.permutation(64)[:n].astype(np.int64)
    gen_pages = rng.permutation(64)[:n].astype(np.int64)
    for stage in range(STAGES):
        src, dst, sizes = _dep16_return(n, stage, ctx_pages, gen_pages)
        assert src.size == n and np.all(sizes == CTX_SLOT)
        # Source: the stage's 256 KiB slice of each block's GEN slot; destination: the whole CTX slot.
        assert np.array_equal(src, (1 << 41) + gen_pages * GEN_SLOT + stage * CTX_SLOT)
        assert np.array_equal(dst, (1 << 40) + ctx_pages * CTX_SLOT)
        # Coverage check of block 0 (what the [kv-round-trip-coverage] line computes): every byte, nothing stray.
        one_src, one_dst, one_sizes = _dep16_return(1, stage, ctx_pages[:1] * 0, gen_pages[:1] * 0)
        layout = [(1 << 40, CTX_SLOT, CTX_SLOT, [(0, CTX_SLOT)])]
        ok, pools, stray = inverse_map.return_coverage(layout, one_dst, one_sizes)
        assert ok and stray == 0 and pools[0].missing == 0 and pools[0].covered == CTX_SLOT


# ---- one attention-DP writer returns to four pipeline stages ---------------------------------------------

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6


def test_attention_dp_rank_is_the_only_writer_of_each_stage():
    p = F.make_pair(n_ctx=4, n_gen=1, pp=True)
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    dp_peer = dataclasses.replace(F.gen_peer(0, table), attention_dp=True)
    for c in p.ctx:
        c.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
        c.ctx_snapshot(7, {0: dp_peer})
    gen = p.gen[0]
    gen.gen_track(7, [F.ctx_peer(r) for r in range(4)], N_PROMPT, table)
    gen.gen_mark_verified(7, True)
    for c in p.ctx:
        c.ctx_release(7)
    leader, followers = p.ctx[0], p.ctx[1:]
    decision = leader.pp_decision()
    for f in followers:
        f.pp_apply(decision)
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    assert all(c.ledger.get(7).state is CtxState.AWAY for c in p.ctx)
    views = []
    for c in p.ctx:
        h = p.kv[c.pp_rank].handles[c.ledger.get(7).tag]
        h.on_away = None
        views.append(c.ctx_away_lookup("gen", 7, 0, F.records.table_digest(table)))
    # Before the READY nothing is returning: the lookup is the READY itself (first one makes it RETURNING).
    for v in views:
        assert v.num_writers == 1 and v.expected_gen_ranks == (0,) and v.gen_peer.attention_dp


def test_attention_dp_rank_returns_to_all_stages():
    p = F.make_pair(n_ctx=4, n_gen=1, pp=True)
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    for c in p.ctx:
        c.ctx_plan(7, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
        c.ctx_snapshot(7, {0: dataclasses.replace(F.gen_peer(0, table), attention_dp=True)})
    gen = p.gen[0]
    gen.gen_track(7, [F.ctx_peer(r) for r in range(4)], N_PROMPT, table)
    gen.gen_mark_verified(7, True)
    for c in p.ctx:
        c.ctx_release(7)
    leader, followers = p.ctx[0], p.ctx[1:]
    decision = leader.pp_decision()
    for f in followers:
        f.pp_apply(decision)
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    cache = F.kv_cache(N_BLOCKS)
    assert gen.gen_free(7, cache, "finished") is True
    p.lb.pump()
    assert gen.ledger.get(7).answers == {r: Answer.DONE for r in range(4)}
    for c in p.ctx:
        c.ctx_step()
    for f in followers:
        leader.pp_accept_report(f.pp_rank, f.pp_report())
    leader.ctx_step()
    assert all(c.ledger.get(7) is None for c in p.ctx)
    assert sum(c.stats["returns_landed"] for c in p.ctx) == 4
    assert gen.gen_step() == [7] and cache.closed


# ---- early return of a fixed-length request ---------------------------------------------------------


def _o1_pair(monkeypatch, early_return_iters):
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)
    monkeypatch.setattr(runtime, "_free_reason", lambda req: req.reason)
    cfg = F.cfg(
        return_path="loopback", reserve_mb=1, release_cap=1, early_return_iters=early_return_iters
    )
    net = R._Net()
    lb = F.transport.LoopbackTransport()
    ctx = R._runtime(0, "ctx-ep-0", net, lb, cfg)
    gen = R._runtime(1, "gen-ep-1", net, lb, cfg)
    net.listeners["ctx-ep-0"] = ctx.worker.attached[0]
    net.listeners["gen-ep-1"] = gen.worker.attached[1]
    p = SimpleNamespace(ctx=ctx, gen=gen, net=net, lb=lb, cfg=cfg)
    _, greq, _ = R._start(p)
    p.gen.rt.gen_receive_done(7, True)
    greq.py_end_id = -1
    greq.py_stop_words_list = None
    greq.max_new_tokens = 100
    greq.max_num_generated_tokens = 0
    p.gen.manager.kv_cache_map[greq.py_request_id] = R._Cache(p.gen.kv, N_BLOCKS)
    return p, greq


def test_early_return_fires_within_n_plus_one_fastest_iterations(monkeypatch):
    p, greq = _o1_pair(monkeypatch, 2)
    rt = p.gen.rt
    for generated in (0, 50, 75):  # remaining 100 / 50 / 25 > 3 x 8 tokens
        greq.max_num_generated_tokens = generated
        rt.gen_maybe_early_return(greq, 8)
        assert not rt.gen_holds(greq)
    greq.max_num_generated_tokens = (
        76  # remaining 24 <= 3 x 8: done within 3 iterations at the fastest pace
    )
    rt.gen_maybe_early_return(greq, 8)
    assert rt.gen_holds(greq) and rt.gen.stats["ready_early_return"] == 1
    rt.gen_maybe_early_return(greq, 8)  # at most once
    rt.gen_early_ready(greq)  # the last-iteration announcement is then a no-op
    assert rt.gen.stats["ready_early"] == 1 and rt.gen.stats["ready_early_return"] == 1
    p.lb.pump()
    cache = p.gen.manager.kv_cache_map[greq.py_request_id]
    assert rt.gen_park(greq, cache) is True
    for _ in range(3):
        p.lb.pump()
        p.ctx.rt.ctx_step()
    rt.gen_step()
    assert cache.closed and rt.gen.stats["parked_early"] == 1


def test_early_return_off_or_variable_length_waits_for_the_last_iteration(monkeypatch):
    p, greq = _o1_pair(monkeypatch, 0)
    greq.max_num_generated_tokens = 99
    p.gen.rt.gen_maybe_early_return(greq, 8)
    assert not p.gen.rt.gen_holds(greq)
    p, greq = _o1_pair(monkeypatch, 4)
    greq.max_num_generated_tokens = 99
    for end_id, stops in ((2, None), (None, None), (-1, [[13]])):
        greq.py_end_id, greq.py_stop_words_list = end_id, stops
        p.gen.rt.gen_maybe_early_return(greq, 8)
        assert not p.gen.rt.gen_holds(greq)


def test_generation_iteration_counts_executor_iterations(monkeypatch):
    p, greq = _o1_pair(monkeypatch, 0)
    rt = p.gen.rt
    start = rt.gen.iteration
    for _ in range(3):
        rt.gen_step()
        rt.gen_step()  # a second status check in the same executor iteration
        rt.ctx_step()
    assert rt.gen.iteration - start == 3


# ---- per-process return path transport
# --------------------------------------------------------------------------------


class _Role:
    def __init__(self, role, **kw):
        self.role = role
        self.kw = kw
        self.bound = []
        self.peers = []
        self.submitted = []
        self._pool_ranges = kw.get("pool_ranges", [])
        self.native_ctx = SimpleNamespace(endpoint="tcp://x:1", samples=lambda k: np.zeros(0))
        self.native_gen = SimpleNamespace(samples=lambda k: np.zeros(0))
        self.polled = []
        self.connects = True  # a fetch connects the peer at once
        self.connected = set()

    def bind(self, ctx_core, gen_core):
        self.bound.append((ctx_core, gen_core))

    def setup_peer(self, peer):
        self.peers.append(peer)
        if self.connects:
            self.connected.add((peer.peer_instance, peer.peer_rank))
        return True

    def has_peer(self, ctx_instance, ctx_rank):
        return (ctx_instance, ctx_rank) in self.connected

    def gen_submit(self, req):
        self.submitted.append(req.rid)

    def ctx_poll(self):
        out, self.polled = self.polled, []
        return out

    def ctx_inflight(self, rid):
        return False

    def handle_message(self, msg_type, payload, send_id=None):
        self.kw["reply_fn"](send_id, b"KV_ROUND_TRIP_RETURN_PATH_INFO", b"info")
        return True

    def stats(self):
        return {}

    def shutdown(self):
        self.kw["shut"] = True


def _process_transport(sender=None, **cfg_kw):
    import return_path_fakes as P

    made = []

    def factory(role, **kw):
        r = _Role(role, **kw)
        made.append(r)
        return r

    sender = sender or SimpleNamespace(
        round_trip_pool_ranges=lambda: [(1 << 40, 1 << 30)],
        round_trip_reply=lambda *a: replies.append(a),
    )
    replies = []
    t = P.transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=3,
        device_id=0,
        sender=sender,
        return_path_config=P.cfg(**cfg_kw),
        cuda=False,
        role_factory=factory,
    )
    return t, made, replies


def test_return_path_process_transport_builds_roles_on_demand():
    t, made, replies = _process_transport()
    assert made == [] and t.ctx_poll() == [] and not t.ctx_inflight(7)
    core = object()
    t.bind(core, None)
    t.ctx_activate()
    t.ctx_activate()
    assert [r.role for r in made] == ["ctx"]
    assert made[0].kw["pool_ranges"] == [(1 << 40, 1 << 30)] and made[0].bound == [(core, None)]
    assert t.handle_message(b"KV_ROUND_TRIP_RETURN_PATH_INFO_REQUEST", b"", b"sid") is True
    assert t.handle_message(b"KV_ROUND_TRIP_OTHER", b"", b"sid") is False


def test_return_path_process_transport_context_role_needs_pool_ranges():
    t, made, _ = _process_transport(
        sender=SimpleNamespace(round_trip_pool_ranges=lambda: [], round_trip_reply=None)
    )
    assert not t.ctx_activate() and not t.ctx_available()
    assert made == []


def test_return_path_process_transport_connects_each_context_rank_once():
    t, made, _ = _process_transport()
    peers = [F.records.CtxPeer("ctx", r, f"tcp://ctx:{r}") for r in range(4)]
    t.gen_note_peers(peers)
    t.gen_note_peers(peers[:2])
    assert [r.role for r in made] == ["gen"]
    assert [(s.peer_instance, s.peer_rank, s.endpoint) for s in made[0].peers] == [
        ("ctx", r, f"tcp://ctx:{r}") for r in range(4)
    ]
    t.gen_submit(SimpleNamespace(rid=9, ctx_peers=peers))
    assert made[0].submitted == [9]
    assert t.gen_peers_ready(peers)


def test_return_path_process_transport_fetches_an_unconnected_context_rank_again():
    t, made, _ = _process_transport()
    peers = [F.records.CtxPeer("ctx", r, f"tcp://ctx:{r}") for r in range(4)]
    assert not t.gen_peers_ready(peers)  # no generation role yet
    t.gen_note_peers(peers[:1])
    made[0].connects = False  # every later fetch fails
    t.gen_note_peers(peers)
    assert not t.gen_peers_ready(peers) and t.gen_peers_ready(peers[:1])
    t.gen_note_peers(peers[1:3])
    assert [s.peer_rank for s in made[0].peers] == [0, 1, 2, 3, 1, 2]
    made[0].connects = True
    t.gen_note_peers(peers)
    assert t.gen_peers_ready(peers)
    t.gen_note_peers(peers)
    assert [s.peer_rank for s in made[0].peers] == [0, 1, 2, 3, 1, 2, 1, 2, 3]


def test_return_path_process_transport_without_context_role_hands_destinations_back():
    def boom(role, **kw):
        raise RuntimeError("no engine")

    import return_path_fakes as P

    t = P.transport_return_path.ReturnPathProcessTransport(
        instance_name="i",
        instance_rank=0,
        device_id=0,
        sender=None,
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=boom,
    )
    dest = object()
    t.ctx_destination_ready(5, dest)
    assert t.ctx_poll() == [(5, F.records.CtxStatus.FAILED, dest, "no_context_role")]
    gen_core = SimpleNamespace(
        answers=[], gen_answer=lambda rid, r, a: gen_core.answers.append((rid, r, a))
    )
    t.bind(None, gen_core)
    t.gen_submit(SimpleNamespace(rid=4, ctx_peers=[F.records.CtxPeer("ctx", 1, "e")]))
    assert gen_core.answers == [(4, 1, Answer.DROPPED)]
