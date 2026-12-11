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
"""KV round trip runtime wiring against CPU fakes.

Covers the hook methods KVCacheManagerV2, the transceiver and the executor call, the core wire over (fake)
DEALER sockets, the generation agreement and the transport registry.
"""

import importlib
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

runtime = importlib.import_module(F.ROUND_TRIP_PKG.__name__ + ".runtime")

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6
TABLE = np.arange(N_BLOCKS + 2, dtype=np.int64) + 100  # the receive allocates past the prompt


class _Reserve(F.FakeReserve):
    life_cycle = 0


class _Impl:
    def __init__(self, pool):
        self.pool = pool
        self.reserves = []

    def create_return_slot_reserve(self, target):
        r = _Reserve(target, self.pool)
        self.reserves.append(r)
        return r


class _Manager:
    """The KVCacheManagerV2 surface KvRoundTripKvAdapter reads."""

    tokens_per_block = 32

    def __init__(self, fake_kv):
        self.impl = _Impl(fake_kv.gpu)
        self._kv_round_trip = None
        self.kv_cache_map = {}

    def _stats_life_cycle_metadata(self):
        return {0: (0, None, "attention"), 1: (1, None, "attention")}

    def _get_storage_statistics(self, level):
        return [
            SimpleNamespace(slot_sizes=[128 << 10, 128 << 10]),
            SimpleNamespace(slot_sizes=[4096]),
        ]

    def has_room_for_context_tokens(self, n):
        return True


class _Cache:
    def __init__(self, fake_kv, n_blocks, pages=None):
        self.fake_kv = fake_kv
        self.n_blocks = n_blocks
        self.closed = False
        # Full-attention page indices by ordinal (layer group 0): where the receive put them by default.
        self.pages = TABLE.copy() if pages is None else np.asarray(pages, dtype=np.int64)
        self.page_reads = 0

    def get_aggregated_page_indices(self, layer_group_id, valid_only=False):
        assert layer_group_id == 0 and not valid_only
        self.page_reads += 1
        return iter(self.pages.tolist())

    def plan_committed_chain_away(self, tag):
        return self.fake_kv.plan(self, tag)

    def close(self):
        self.closed = True


class _Worker:
    def __init__(self, receiver_endpoint):
        self.receiver_endpoint = receiver_endpoint
        self.snapshots = {}
        self.attached = None
        self.advertised = []

    def round_trip_attach(self, ctx_listener, gen_listener, on_dispatch):
        self.attached = (ctx_listener, gen_listener, on_dispatch)

    def round_trip_advertise(self, return_path):
        self.advertised.append(return_path)

    def round_trip_peer_snapshot(self, rid):
        return self.snapshots.get(rid, [])


class _Net:
    """Fake DEALER sockets: a send is delivered at once to the listener of the endpoint."""

    def __init__(self):
        self.listeners = {}
        self.sent = []
        self.stopped = 0

    def connect(self, endpoint):
        net = self

        class _Dealer:
            def send(self, frames):
                net.sent.append((endpoint, frames[0]))
                listener = net.listeners.get(endpoint)
                if listener is not None:
                    listener(frames[0], frames[1], b"id")

            def stop(self):
                net.stopped += 1

        return _Dealer()


def _runtime(
    rank,
    endpoint,
    net,
    lb,
    cfg,
    gen_allgather=None,
    tp_size=1,
    log=None,
    pp_size=1,
    pp_stage_agree=False,
    transport=None,
    sender=None,
    log_error=None,
):
    fake_kv = F.FakeKv()
    manager = _Manager(fake_kv)
    worker = _Worker(endpoint)
    if sender is not None:
        worker.round_trip_sender = sender
    adapter = runtime.KvRoundTripKvAdapter(manager, cfg, cache_level=lambda level: level)
    rt = runtime.KvRoundTripRuntime(
        cfg,
        kv_cache_manager=manager,
        transfer_worker=worker,
        instance_name=f"inst{rank}",
        instance_rank=rank,
        pp_rank=0,
        pp_size=pp_size,
        tp_size=tp_size,
        tp_allgather=(lambda local: [local] * tp_size) if tp_size > 1 else None,
        gen_allgather=gen_allgather,
        connect=net.connect,
        transport=transport if transport is not None else lb.view(rank),
        kv_adapter=adapter,
        log=log or (lambda m: None),
        pp_stage_agree=pp_stage_agree,
        log_error=log_error,
    )
    return SimpleNamespace(rt=rt, kv=fake_kv, manager=manager, worker=worker)


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)
    monkeypatch.setattr(runtime, "_free_reason", lambda req: req.reason)
    # A 4-slot reserve below the 6-block chains: the single rank's release is not capped (release_cap 1 caps
    # pipeline followers only), so its returns go through the executor ladder.
    cfg = F.cfg(return_path="loopback", reserve_mb=1, release_cap=1)
    net = _Net()
    lb = F.transport.LoopbackTransport()
    ctx = _runtime(0, "ctx-ep-0", net, lb, cfg)
    gen = _runtime(1, "gen-ep-1", net, lb, cfg)
    net.listeners["ctx-ep-0"] = ctx.worker.attached[0]
    net.listeners["gen-ep-1"] = gen.worker.attached[1]
    return SimpleNamespace(ctx=ctx, gen=gen, net=net, lb=lb, cfg=cfg)


def _ctx_req(rid=7):
    return SimpleNamespace(
        rid=rid, is_context_only_request=True, is_dummy_request=False, prompt_len=N_PROMPT
    )


def _gen_req(rid=7, reason="finished"):
    return SimpleNamespace(rid=rid, py_request_id=rid, prompt_len=N_PROMPT, reason=reason)


def _start(p, rid=7, round_trip_return="loopback"):
    """Context: plan, snapshot, release. Generation: note, dispatch (track)."""
    creq = _ctx_req(rid)
    p.ctx.rt.on_context_done(creq, _Cache(p.ctx.kv, N_BLOCKS))
    greq = _gen_req(rid)
    p.gen.rt.gen_note_prompt(rid, greq)
    receiver_req = SimpleNamespace(unique_rid=rid, block_ids_per_layer_groups=[TABLE, TABLE + 1000])
    peer_infos = SimpleNamespace(
        instance_name="inst0", sender_endpoints={0: "ctx-ep-0"}, round_trip_return=round_trip_return
    )
    got = p.gen.rt.on_dispatch(None, receiver_req, peer_infos, [0])
    info = SimpleNamespace(
        instance_name="inst1",
        instance_rank=1,
        block_ids_per_layer_groups=[TABLE, TABLE + 1000],
        round_trip_return=got,
    )
    p.ctx.worker.snapshots[rid] = [(info, "gen-ep-1")]
    p.ctx.rt.ctx_send_completed(rid)
    p.ctx.rt.on_ctx_closed(creq)
    return creq, greq, got


def test_off_without_env():
    assert F.config.KvRoundTripConfig.from_env({}) is None


def test_attach_sets_the_manager_hook(pair):
    assert (
        pair.ctx.manager._kv_round_trip is pair.ctx.rt
        and pair.gen.manager._kv_round_trip is pair.gen.rt
    )


def test_reserve_only_after_first_plan(pair):
    rt = pair.ctx.rt
    assert rt.kv.reserve is None and rt.deficit_slots(0) == 0
    assert rt.admission([SimpleNamespace(py_request_id=1)]) == frozenset()
    rt.on_context_done(_ctx_req(3), _Cache(pair.ctx.kv, N_BLOCKS))
    # 1 MiB over 256 KiB slots, slot size summed over the pool group's pools.
    assert rt.kv.reserve is not None and rt.kv.reserve.target == 4 and rt.kv.slot_bytes == 256 << 10
    assert rt.deficit_slots(0) == 4 and rt.deficit_slots(1) == 0
    rt.ctx_step()  # refills
    assert rt.deficit_slots(0) == 0


def test_non_context_only_request_is_not_planned(pair):
    req = _ctx_req()
    req.is_context_only_request = False
    pair.ctx.rt.on_context_done(req, _Cache(pair.ctx.kv, N_BLOCKS))
    assert pair.ctx.rt.kv.reserve is None and len(pair.ctx.rt.ctx.ledger) == 0


def test_round_trip_through_the_hooks(pair):
    creq, greq, got = _start(pair)
    assert got == "loopback"
    rec = pair.ctx.rt.ctx.ledger.get(7)
    assert rec.state is F.records.CtxState.AWAY
    assert rec.gen_peers[1].fa_digest == F.records.table_digest(TABLE[:N_BLOCKS])
    pair.gen.rt.gen_receive_done(7, True)
    cache = _Cache(pair.gen.kv, N_BLOCKS)
    assert pair.gen.rt.gen_park(greq, cache) is True
    # The reserve (4 slots) is short of the 6 blocks: the executor ladder allocates, then the copy lands.
    for _ in range(3):
        pair.lb.pump()
        pair.ctx.rt.ctx_step()
    assert pair.ctx.rt.ctx.ledger.get(7) is None and pair.ctx.rt.ctx.stats["returns_landed"] == 1
    pair.gen.rt.gen_step()
    assert cache.closed


def test_untracked_free_closes_as_usual(pair):
    assert pair.gen.rt.gen_park(_gen_req(99), _Cache(pair.gen.kv, 1)) is False


def test_unverified_free_drops_over_the_wire_and_waits_for_the_fence(pair):
    _, greq, _ = _start(pair)
    cache = _Cache(pair.gen.kv, N_BLOCKS)
    assert pair.gen.rt.gen_park(greq, cache) is True  # never verified
    assert ("ctx-ep-0", F.records.MSG_DROP) in pair.net.sent
    pair.gen.rt.gen_step()
    assert not cache.closed
    pair.ctx.rt.ctx_step()
    assert ("gen-ep-1", F.records.MSG_FENCED) in pair.net.sent
    pair.gen.rt.gen_step()
    assert cache.closed


def test_snapshot_without_endpoint_or_opt_in_never_releases(pair):
    rt = pair.ctx.rt
    for rid, endpoint, round_trip_return in ((5, None, "loopback"), (6, "gen-ep-1", None)):
        req = _ctx_req(rid)
        rt.on_context_done(req, _Cache(pair.ctx.kv, N_BLOCKS))
        info = SimpleNamespace(
            instance_name="g",
            instance_rank=1,
            block_ids_per_layer_groups=[TABLE],
            round_trip_return=round_trip_return,
        )
        pair.ctx.worker.snapshots[rid] = [(info, endpoint)]
        rt.ctx_send_completed(rid)
        rt.on_ctx_closed(req)
        assert rt.ctx.ledger.get(rid) is None
    assert rt.ctx.stats["peer_off"] == 2


def test_dispatch_without_noted_prompt_does_not_opt_in(pair):
    receiver_req = SimpleNamespace(unique_rid=11, block_ids_per_layer_groups=[TABLE])
    peer_infos = SimpleNamespace(
        instance_name="inst0", sender_endpoints={0: "ctx-ep-0"}, round_trip_return="loopback"
    )
    assert pair.gen.rt.on_dispatch(None, receiver_req, peer_infos, [0]) is None
    assert not pair.gen.rt.gen.is_tracked(11)


def test_gen_agree_intersects_resolved():
    views = [[1, 2, 3], [2, 3], [3, 2, 4]]
    rt = SimpleNamespace(_gen_allgather=lambda local: views)
    assert runtime.KvRoundTripRuntime._gen_agree(rt, [1, 2, 3]) == {2, 3}
    solo = SimpleNamespace(_gen_allgather=None)
    assert runtime.KvRoundTripRuntime._gen_agree(solo, [1, 2]) == {1, 2}


def test_tensor_parallel_context_role_is_refused(monkeypatch):
    """A tensor-parallel server never plans or releases a chain; its generation role still parks."""
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)
    cfg = F.cfg(return_path="loopback", reserve_mb=1)
    logs, errors = [], []
    tp = _runtime(
        0,
        "tp-ep-0",
        _Net(),
        F.transport.LoopbackTransport(),
        cfg,
        tp_size=4,
        log=logs.append,
        log_error=errors.append,
    )
    assert tp.rt.ctx_refused and tp.rt.ctx.tp_size == 1
    for rid in (3, 4):
        tp.rt.on_context_done(_ctx_req(rid), _Cache(tp.kv, N_BLOCKS))
    assert len(tp.rt.ctx.ledger) == 0 and tp.rt.kv.reserve is None and tp.rt.deficit_slots(0) == 0
    assert tp.rt.ctx.stats["ctx_refused_plans"] == 2
    # The refusal is an ERROR line, logged once.
    assert sum("context role refused" in m for m in errors) == 1
    assert not any("context role refused" in m for m in logs)
    assert "ctx_role_failed=1" in tp.rt.ctx.summary_line()


def test_pipeline_parallel_context_role_without_stage_agreement_is_refused(monkeypatch):
    """A PP server without the stage agreement serves context requests with the round trip off, generation ones on."""
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)
    cfg = F.cfg(return_path="loopback", reserve_mb=1)
    logs = []
    pp = _runtime(
        0, "pp-ep-0", _Net(), F.transport.LoopbackTransport(), cfg, pp_size=4, log=logs.append
    )
    assert pp.rt.ctx_refused == ["TLLM_PP_STAGE_AGREE=1 on a pipeline-parallel context server"]
    assert pp.worker.advertised == [None]
    pp.rt.on_context_done(_ctx_req(3), _Cache(pp.kv, N_BLOCKS))
    assert len(pp.rt.ctx.ledger) == 0 and pp.rt.ctx.stats["ctx_refused_plans"] == 1
    agreed = _runtime(
        0,
        "pp-ep-1",
        _Net(),
        F.transport.LoopbackTransport(),
        cfg,
        pp_size=4,
        pp_stage_agree=True,
    )
    assert agreed.rt.ctx_refused == [] and agreed.worker.advertised == ["loopback"]
    assert "ctx_role_failed=0" in agreed.rt.ctx.summary_line()


def test_deployment_facts_reports_the_stage_agreement(monkeypatch):
    """``pp_stage_agree`` follows whether the executor built a stage agreement."""

    class _Kvm:
        enable_block_reuse = True
        kv_cache_config = None

    stub = SimpleNamespace(KVCacheManagerV2=_Kvm)
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2", stub
    )
    mapping = SimpleNamespace(pp_size=4, tp_size=1, cp_size=1, enable_attention_dp=False)

    def executor(agreement):
        return SimpleNamespace(
            kv_cache_manager=_Kvm(),
            dist=SimpleNamespace(mapping=mapping),
            kv_cache_transceiver=SimpleNamespace(round_trip_attach=lambda config, **kw: None),
            _pp_disagg_lag=object(),
            _pp_stage_agree=agreement,
            max_beam_width=1,
            kv_connector_manager=None,
        )

    assert runtime.deployment_facts(executor(object())).pp_stage_agree is True
    assert runtime.deployment_facts(executor(None)).pp_stage_agree is False
    facts = runtime.deployment_facts(executor(None))
    assert facts.kv_cache_manager_v2 and facts.python_transceiver and facts.pp_lagged_consensus


def test_create_round_trip_runtime_passes_the_stage_agreement_to_the_transceiver(monkeypatch):
    attached = []
    monkeypatch.setattr(runtime.KvRoundTripConfig, "from_env", classmethod(lambda cls: F.cfg()))
    facts = runtime.DeploymentFacts(
        kv_cache_manager_v2=True,
        python_transceiver=True,
        block_reuse=True,
        all_reusable=True,
        pp_size=4,
        tp_size=1,
        cp_size=1,
        attention_dp=False,
        pp_lagged_consensus=True,
        defer_close=False,
        beam_width=1,
        kv_connector=False,
        pool_rebalance=False,
        pp_stage_agree=True,
    )
    monkeypatch.setattr(runtime, "deployment_facts", lambda executor: facts)
    transceiver = SimpleNamespace(
        round_trip_attach=lambda config, **kw: attached.append(kw) or None
    )
    exe = SimpleNamespace(kv_cache_transceiver=transceiver, _pp_disagg_lag=None)
    assert runtime.create_round_trip_runtime(exe) is None
    assert attached == [{"pp_stage_agree": True}]


@pytest.mark.parametrize("estimating", [True, False])
def test_the_kv_cache_estimation_executor_runs_without_kv_round_trip(monkeypatch, estimating):
    """The estimation executor's trial pools need not be exportable: KV round trip attaches only to the serving one."""
    attached, logged = [], []
    monkeypatch.setattr(runtime, "_log", logged.append)
    monkeypatch.setattr(runtime.KvRoundTripConfig, "from_env", classmethod(lambda cls: F.cfg()))
    facts = runtime.DeploymentFacts(
        kv_cache_manager_v2=True,
        python_transceiver=True,
        block_reuse=True,
        all_reusable=True,
        pp_size=1,
        tp_size=4,
        cp_size=1,
        attention_dp=False,
        pp_lagged_consensus=False,
        defer_close=False,
        beam_width=1,
        kv_connector=False,
        pool_rebalance=False,
    )
    monkeypatch.setattr(runtime, "deployment_facts", lambda executor: facts)
    rt = SimpleNamespace(bind_waiting_requests=lambda fn: None)
    transceiver = SimpleNamespace(round_trip_attach=lambda config, **kw: attached.append(kw) or rt)
    exe = SimpleNamespace(
        kv_cache_transceiver=transceiver,
        kv_cache_manager=SimpleNamespace(is_estimating_kv_cache=estimating),
        _pp_disagg_lag=None,
    )
    if estimating:
        assert runtime.create_round_trip_runtime(exe) is None
        assert attached == []
        assert logged and "estimation executor" in logged[0]
    else:
        assert runtime.create_round_trip_runtime(exe) is rt
        assert attached == [{"pp_stage_agree": False}]


def test_shutdown_closes_parked_caches_and_the_wire(pair):
    _, greq, _ = _start(pair)
    pair.gen.rt.gen_receive_done(7, True)
    cache = _Cache(pair.gen.kv, N_BLOCKS)
    pair.gen.rt.gen_park(greq, cache)
    pair.gen.rt.shutdown()
    pair.gen.rt.shutdown()  # idempotent
    assert cache.closed and pair.gen.rt.wire._closed
    assert pair.gen.rt.kv.reserve is None


def test_shutdown_order_is_gen_drain_ctx_transport_caches_wire_pages(pair):
    _start(pair)
    rt = pair.ctx.rt
    assert (
        rt.kv.active
    )  # the context side owns pages: its shutdown must run, before the transport's
    calls = []

    def spy(name, fn):
        def call(*a, **kw):
            calls.append(name)
            return fn(*a, **kw)

        return call

    rt.gen.drain = spy("gen.drain", rt.gen.drain)
    rt.ctx.shutdown = spy("ctx.shutdown", rt.ctx.shutdown)
    rt.transport.shutdown = spy("transport.shutdown", rt.transport.shutdown)
    rt.gen.shutdown = spy("gen.shutdown", rt.gen.shutdown)
    rt.wire.close = spy("wire.close", rt.wire.close)
    rt.kv.release = spy("kv.release", rt.kv.release)
    rt.shutdown()
    assert calls == [
        "gen.drain",
        "ctx.shutdown",
        "transport.shutdown",
        "gen.shutdown",
        "wire.close",
        "kv.release",
    ]


def test_wire_serializes_sends_per_process():
    active = {"n": 0, "max": 0}
    lock = threading.Lock()

    class _Dealer:
        def send(self, frames):
            with lock:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            time.sleep(0.001)
            with lock:
                active["n"] -= 1

        def stop(self):
            pass

    connects = []
    wire = runtime.KvRoundTripWire(lambda ep: connects.append(ep) or _Dealer())
    threads = [
        threading.Thread(target=lambda: [wire.ctx_to_gen("ep", b"T", b"") for _ in range(20)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert connects == ["ep"] and active["max"] == 1
    wire.close()
    wire.ctx_to_gen("ep", b"T", b"")  # dropped after close
    assert connects == ["ep"]


def test_transport_registry():
    with pytest.raises(ValueError):
        F.transport.create_transport("p9-not-built")
    F.transport.register_transport("unit-test-path", lambda **kw: F.transport.LoopbackTransport())
    assert isinstance(
        F.transport.create_transport("unit-test-path", config=None), F.transport.LoopbackTransport
    )


class _Sender:
    """The sender surface the runtime reads for the snapshot and the return meta."""

    def __init__(self, peer_lg=1, attention_dp=False):
        self.peer_lg = peer_lg
        self.attention_dp = attention_dp
        self.calls = []

    def round_trip_peer_layer_group(self, instance, rank, self_lg):
        return self.peer_lg, self.attention_dp

    def round_trip_build_return_meta(self, instance, rank, fa_lg, ctx_pages, gen_pages):
        self.calls.append((instance, rank, fa_lg, list(ctx_pages), list(gen_pages)))
        n = len(ctx_pages)
        z = np.arange(n, dtype=np.int64)
        return z + 1000, z + 2000, np.full(n, 8192, np.int64), 5


def test_snapshot_reads_the_peer_layer_group_and_the_meta_builder_uses_it(pair):
    sender = _Sender(peer_lg=1, attention_dp=True)
    pair.ctx.worker.round_trip_sender = sender
    _start(pair)
    rec = pair.ctx.rt.ctx.ledger.get(7)
    peer = rec.gen_peers[1]
    # the generation side's own group 1 (TABLE + 1000), not this rank's group number 0
    assert list(peer.fa_table) == list(TABLE[:N_BLOCKS] + 1000) and peer.attention_dp
    dest = F.FakeDest([2, 3], slots=[40, 41])
    dest.base_page_indices = [40, 41]
    meta = pair.ctx.rt.ctx.ctx_build_return_meta(7, 1, dest)
    assert sender.calls == [("inst1", 1, 0, [40, 41], [1102, 1103])]
    assert meta.gen_device_id == 5 and list(meta.ordinals) == [2, 3]
    assert list(meta.src_ptrs) == [1000, 1001] and list(meta.dst_ptrs) == [2000, 2001]


def test_meta_builder_refuses_ordinals_outside_the_table(pair):
    pair.ctx.worker.round_trip_sender = _Sender(peer_lg=0)
    _start(pair)
    dest = F.FakeDest([N_BLOCKS + 3], slots=[1])
    dest.base_page_indices = [1]
    with pytest.raises(ValueError):
        pair.ctx.rt.ctx.ctx_build_return_meta(7, 1, dest)


def test_early_ready_and_suspend_guard_through_the_hooks(pair):
    _, greq, _ = _start(pair)
    rt = pair.gen.rt
    rt.gen_receive_done(7, True)
    assert rt.gen_holds(greq) is False
    cache = _Cache(pair.gen.kv, N_BLOCKS)
    pair.gen.manager.kv_cache_map[greq.py_request_id] = cache
    rt.gen_early_ready(greq)
    assert cache.page_reads == 1  # the READY compared the cache's pages with the receive's table
    assert rt.gen_holds(greq) is True and rt.gen.stats["suspend_refused_held"] == 1
    pair.lb.pump()
    assert rt.gen_park(greq, cache) is True
    for _ in range(3):
        pair.lb.pump()
        pair.ctx.rt.ctx_step()
    rt.gen_step()
    assert cache.closed and rt.gen.stats["parked_early"] == 1


def test_dispatch_waits_for_ready_peers_before_opting_in(pair):
    """A transport that connects to context ranks itself: no opt-in while a peer cannot be served a READY."""
    noted, ready = [], [False]
    transport = pair.gen.rt.transport
    transport.gen_note_peers = lambda peers: noted.append([p.instance_rank for p in peers])
    transport.gen_peers_ready = lambda peers: ready[0]
    _, _, got = _start(pair, rid=12)
    assert got is None and not pair.gen.rt.gen.is_tracked(12) and noted == [[0]]
    assert pair.gen.rt.gen.stats["untracked_peers_not_ready"] == 1
    assert pair.ctx.rt.ctx.ledger.get(12) is None  # the context rank kept its copy
    ready[0] = True
    _, _, got = _start(pair, rid=13)
    assert got == "loopback" and pair.gen.rt.gen.is_tracked(13)


def test_failed_context_activation_keeps_every_copy(pair):
    logged = []
    rt = pair.ctx.rt
    rt._log_error = logged.append
    up = [True]
    rt.transport.ctx_activate = lambda: up.__setitem__(0, False) or False
    rt.transport.ctx_available = lambda: up[0]
    _start(pair, rid=14)
    assert any("did not come up" in m for m in logged)
    assert rt.ctx.stats["cancelled_no_return_path"] == 1 and rt.ctx.stats["released_reqs"] == 0
    assert rt.ctx.ledger.get(14) is None
    assert rt.ctx.stats["ctx_role_failed"] == 1 and "ctx_role_failed=1" in rt.ctx.summary_line()


def test_the_first_context_request_logs_the_effective_budgets_once(monkeypatch):
    monkeypatch.setattr(runtime, "_unique_rid", lambda req: req.rid)
    cfg = F.cfg(return_path="loopback", reserve_mb=1)
    logs = []
    ctx = _runtime(0, "ctx-ep-0", _Net(), F.transport.LoopbackTransport(), cfg, log=logs.append)
    for rid in (3, 4):
        ctx.rt.on_context_done(_ctx_req(rid), _Cache(ctx.kv, N_BLOCKS))
    kv = ctx.rt.kv
    reserve, worker, follower = cfg.budget_slots(kv.slot_bytes, kv.pool_slots)
    assert [m for m in logs if m.startswith("[kv-round-trip] budgets:")] == [
        f"[kv-round-trip] budgets: pool_slots={kv.pool_slots} slot_bytes={kv.slot_bytes} reserve={reserve} "
        f"worker={worker} follower={follower} (slots)"
    ]


@pytest.mark.parametrize("verify", [True, False])
def test_return_path_content_layout_reaches_the_lazily_built_generation_role(verify):
    """KvRoundTripRuntime -> ReturnPathProcessTransport -> generation role: the content layout reaches the role.

    With VERIFY the role built at the first READY hashes this rank's own pages (``Sender.round_trip_fa_pool_layout``
    of the full-attention life cycle) into the READY.
    """
    import collections
    import itertools

    import return_path_fakes as P

    return_path_verify = F.round_trip_module("return_path_verify")
    n_blocks, slot = 3, 256
    rng = np.random.default_rng(5)
    pages = rng.integers(0, 256, size=slot * n_blocks, dtype=np.uint8)
    base = int(pages.ctypes.data)
    layout = [(base, slot, slot, [(0, slot)])]
    layout_calls = []
    sent = []
    roles = []

    def factory(role, **kw):
        t = P.transport_return_path.ReturnPathTransport.__new__(
            P.transport_return_path.ReturnPathTransport
        )
        t.role, t.instance_rank, t.device_id, t._cuda = role, kw["instance_rank"], 0, False
        t._verify, t._content_blocks = verify, (-1 if verify else 0)
        t._content_layout_fn, t._content_layout, t._content_errors_logged = None, None, 0
        t._host_hash_noted = False
        t._lock = threading.Lock()
        t.counters = collections.defaultdict(int)
        t._ctx_core = t._gen_core = None
        t._flow_ids = itertools.count(1)
        t._peers = {("ctx", 0): SimpleNamespace(peer_id=3, epoch=11)}
        t.native_gen = SimpleNamespace(
            submit=lambda rid, peer, flow, payload: sent.append(payload), alive=lambda: True
        )
        roles.append(t)
        return t

    proc = P.transport_return_path.ReturnPathProcessTransport(
        instance_name="inst1",
        instance_rank=1,
        device_id=0,
        sender=SimpleNamespace(round_trip_pool_ranges=lambda: []),
        return_path_config=P.cfg(),
        cuda=False,
        role_factory=factory,
    )
    cfg = F.cfg(
        return_path="return_path", reserve_mb=1, release_cap=1, verify="all" if verify else "off"
    )
    sender = SimpleNamespace(
        round_trip_fa_pool_layout=lambda lc: (layout_calls.append(lc), layout)[1]
    )
    gen = _runtime(1, "gen-ep-1", _Net(), None, cfg, transport=proc, sender=sender)
    # The role is built, and the layout read, at the first READY.
    assert roles == [] and layout_calls == []
    req = P.make_request(7, 1, n_blocks)
    proc.gen_submit(req)
    assert [r.role for r in roles] == ["gen"] and len(sent) == 1
    tail = F.records.unpack_ready(sent[0])["tail"][P.transport_return_path._FLOW_TAIL.size :]
    if not verify:
        assert tail == b"" and layout_calls == []
        assert not any(k.startswith("verify_content") for k in roles[0].counters)
        return
    assert layout_calls == [gen.rt.kv.life_cycle()]
    assert roles[0].counters["verify_content_sent"] == 1
    ent = return_path_verify.unpack_tail(tail)
    assert ent["ordinal"].tolist() == list(range(n_blocks))
    assert ent["addr"].tolist() == [base + o * slot for o in range(n_blocks)]
    want = return_path_verify.hash_pieces(
        ent["addr"], ent["addr"], ent["size"], np.arange(n_blocks), n_blocks
    )
    assert ent["hash"].tolist() == want.tolist()
