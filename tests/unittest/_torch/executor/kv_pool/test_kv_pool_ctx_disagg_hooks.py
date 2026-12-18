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
"""The unified KV pool's disaggregation hooks on the context path (TRTLLM_KV_POOL; kv_pool/ctx_side.py), on CPU:
the coordinator's send gate holds a finished context-only request until its load's read-back verdict and fails a bad
one through the rank-synchronized error pass; a successful `release_transfer` hands off with the generation peer that
transfer.py's `_add_req_info` copied and the request's maximum new tokens; a failed or timed-out one notes its reason
for the release of the pages. The context rank runs against the real in-process directory (ctx_fakes.World). The
CPU harness stands in for the disaggregation package, so the tree's coordinator.py is loaded by path and
`_add_req_info` compiled from transfer.py's source. Each hook has its off case."""

__extra_import_path__ = ["."]

import __future__

import ast
import collections
import importlib.util
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import FA, World, chain  # noqa: E402
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState  # noqa: E402

TREE = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(kc.__file__))))
)


def pool_world(monkeypatch, mode="unique", **kw):
    monkeypatch.setenv("TRTLLM_KV_POOL", mode)
    return World(mode=mode, **kw)


def load_coordinator(monkeypatch):
    """The tree's coordinator.py (the CPU harness stands in for the disaggregation package)."""
    path = os.path.join(TREE, "tensorrt_llm/_torch/disaggregation/orchestration/coordinator.py")
    name = "tensorrt_llm._torch.disaggregation.orchestration._coordinator_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.get_unique_rid = lambda req: req.py_disaggregated_params.disagg_request_id
    return module


class Coordinated:
    """A coordinator over recording stand-ins (transceiver, transfer manager, registry, effects)."""

    def __init__(self, module, requests, kv_cache_manager=None):
        self.calls = []
        self.requests = list(requests)
        transceiver = SimpleNamespace(
            pipeline_transfer_enabled=False,
            kv_transfer_timeout_ms=None,
            _fp4_mla_bridge_enabled=False,
            has_retired_send_session=lambda r: False,
            has_inflight_transfer=lambda r: False,
            respond_and_send_async=lambda r: self.calls.append(("respond", r.request_id)),
            check_context_transfer_status=lambda n: SimpleNamespace(
                error_request_ids=[], completed_request_ids=[]
            ),
            prepare_context_requests=lambda reqs: None,
        )
        transfers = SimpleNamespace(
            start_transfer=lambda r: self.calls.append(("start", r.request_id)),
            end_transfer=lambda r: True,
            requests_in_transfer=lambda: {},
            has_any_inflight_requests=lambda: False,
        )
        registry = SimpleNamespace(
            canceled_request_ids=lambda: [],
            contains=lambda r: False,
            active_requests=lambda: self.requests,
            remove=lambda r: None,
        )
        effects = SimpleNamespace(
            terminate_request=lambda r: self.calls.append(("terminate", r.request_id)),
            fail_requests=lambda why, reqs, charge_budget=False: self.calls.append(
                ("fail", [r.request_id for r in reqs])
            ),
            stage_transfer_response=lambda *a: None,
            fail_fatal=lambda why: None,
            restart_for_bad_verdict=lambda r, why: self.calls.append(("restart", r.request_id)),
        )
        self.coordinator = module.DisaggTransferCoordinator(
            transceiver=transceiver,
            transfer_manager=transfers,
            kv_cache_manager=SimpleNamespace() if kv_cache_manager is None else kv_cache_manager,
            dist=SimpleNamespace(world_size=1, rank=0),
            effects=effects,
            registry=registry,
            enable_attention_dp=False,
            force_terminate_ctx_for_partial_reuse=False,
        )


def ctx_request(request_id, urid, max_new=128):
    return SimpleNamespace(
        request_id=request_id,
        py_request_id=request_id,
        is_context_only_request=True,
        is_finished_due_to_cancellation=False,
        is_context_finished=True,
        is_finished_due_to_length=False,
        is_child=False,
        parent_request_id=None,
        state=LlmRequestState.GENERATION_COMPLETE,
        py_kv_transfer_timed_out=False,
        py_max_new_tokens=max_new,
        py_disaggregated_params=SimpleNamespace(disagg_request_id=urid),
    )


def loaded(w, rid, urid, end, blocks=10):
    """A later turn of a stored chain loaded, its read-back held by the mover until the test says: its hashes."""
    hashes = chain(blocks, rid)
    w.store(hashes, end)
    w.mover.holding = True
    w.pool.lookup_ahead(rid, urid, hashes, blocks - 1)
    w.pump()
    w.pool.bind(rid, 0, end, {})
    w.pump()
    assert w.pool.load(rid, [(FA, hashes[b], b) for b in range(end)], w.load_copier).ok
    return hashes


def test_the_coordinator_holds_an_unverified_request_and_hands_off_a_sent_one(monkeypatch):
    w = pool_world(monkeypatch)
    try:
        w.pool.register()
        module = load_coordinator(monkeypatch)
        loaded(w, 1, 501, 6)
        req = ctx_request(1, 501)
        c = Coordinated(module, [req])
        assert c.coordinator._kv_pool_gate is not None
        c.coordinator.send_completed_context([req])
        assert req.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER and c.calls == []
        c.coordinator.poll_progress_when_idle()  # no verdict yet: still held
        assert c.calls == []
        w.mover.run_held()
        c.coordinator.poll_progress_when_idle()  # the verdict came: sent from the idle poll
        assert req.state == LlmRequestState.GENERATION_COMPLETE and c.calls == [
            ("start", 1),
            ("respond", 1),
        ]
        kc.handoff_table().note(
            501, "gen0", 2, 501
        )  # what _add_req_info copied when the peer asked
        c.coordinator.release_transfer(req)
        w.pump()
        (handoff,) = [f for f in w.sent("handoff") if f["rid"] == "501"]
        assert (handoff["gen"], handoff["max_new"], handoff["loaded"]) == (
            ["gen0", 2, "501"],
            128,
            6,
        )
        assert ("terminate", 1) in c.calls and w.d.reqs["501"].handed
    finally:
        w.close()


def test_the_coordinator_fails_a_bad_verdict_through_the_error_pass(monkeypatch):
    import ctypes

    w = pool_world(monkeypatch)
    try:
        w.pool.register()
        module = load_coordinator(monkeypatch)
        hashes = chain(10, 1)
        w.store(hashes, 6)
        arena, runs = w.host_page(hashes, 1)
        address = arena.address(runs[0])
        ctypes.memmove(address, bytes([ctypes.string_at(address, 1)[0] ^ 0x04]), 1)
        w.pool.lookup_ahead(1, 501, hashes, 9)
        w.pump()
        w.pool.bind(1, 0, 6, {})
        w.pump()
        assert w.pool.load(1, [(FA, hashes[b], b) for b in range(6)], w.load_copier).ok
        req = ctx_request(1, 501)
        c = Coordinated(module, [req])
        c.coordinator.send_completed_context([req])
        assert req.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER and c.calls == []
        assert 501 in c.coordinator._pending_ctx_transfer_failures
        c.coordinator.handle_errors_synced()
        assert req.state == LlmRequestState.DISAGG_TRANS_ERROR and c.calls == [("fail", [1])]
        w.pump()
        assert [(f["rid"], f["why"]) for f in w.sent("lost")] == [("501", "readback_mismatch")]
        c.coordinator.release_transfer(
            req
        )  # a failed one: no hand-off; the request is lost already
        w.pool.release(1, "freed")
        w.pump()
        assert not [f for f in w.sent("handoff") if f["rid"] == "501"] and len(w.sent("lost")) == 1
        assert "501" in w.d.tombs and w.unit(hashes, 6) is None and w.reads_held() == 0
    finally:
        w.close()


def test_with_landed_after_h2d_the_coordinator_restarts_a_bad_verdict_through_the_executor(
    monkeypatch,
):
    """TRTLLM_KV_POOL_LANDED_AFTER_H2D=1: the send gate's bad verdict goes to the executor's restart_for_bad_verdict
    (an effect) -- the request recomputes -- instead of the rank-synchronized error pass."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor.kv_pool import LANDED_AFTER_H2D_ENV

    monkeypatch.setenv(LANDED_AFTER_H2D_ENV, "1")
    w = pool_world(monkeypatch)
    try:
        w.pool.register()
        assert w.pool.landed_after_h2d
        module = load_coordinator(monkeypatch)
        hashes = chain(10, 1)
        w.store(hashes, 6)
        arena, runs = w.host_page(hashes, 1)
        address = arena.address(runs[0])
        ctypes.memmove(address, bytes([ctypes.string_at(address, 1)[0] ^ 0x04]), 1)
        w.pool.lookup_ahead(1, 501, hashes, 9)
        w.pump()
        w.pool.bind(1, 0, 6, {})
        w.pump()
        assert w.pool.load(1, [(FA, hashes[b], b) for b in range(6)], w.load_copier).ok
        req = ctx_request(1, 501)
        c = Coordinated(module, [req])
        c.coordinator.send_completed_context([req])
        assert c.calls == [("restart", 1)]
        assert 501 not in c.coordinator._pending_ctx_transfer_failures
        assert w.pool.take_bad_verdicts() == []  # the gate's, not the executor's list
    finally:
        w.close()


def test_with_the_pool_off_the_coordinator_sends_at_once(monkeypatch):
    monkeypatch.delenv("TRTLLM_KV_POOL", raising=False)
    module = load_coordinator(monkeypatch)
    req = ctx_request(1, 501)
    c = Coordinated(module, [req])
    assert c.coordinator._kv_pool_gate is None
    c.coordinator.send_completed_context([req])
    assert c.calls == [("start", 1), ("respond", 1)]
    c.coordinator.release_transfer(req)
    assert ("terminate", 1) in c.calls


def sender_method(name):
    """A method of transfer.py's Sender, compiled from the tree's source (the harness stands in for the module)."""
    path = os.path.join(TREE, "tensorrt_llm/_torch/disaggregation/native/transfer.py")
    tree = ast.parse(open(path).read(), path)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Sender")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"time": time}
    # Postponed annotations, as transfer.py has them: Python 3.12 evaluates a def's annotations as it runs (the
    # extracted def names RecvReqInfo, not in this namespace); 3.14 defers them -- read once here, as 3.12 would.
    exec(
        compile(
            ast.Module([fn], []),
            path,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        namespace,
    )
    getattr(namespace[name], "__annotations__", None)
    return namespace[name], cls


def test_add_req_info_copies_the_peer_for_the_hand_off_and_is_inert_off():
    add, cls = sender_method("_add_req_info")
    defaults = [n for n in cls.body if isinstance(n, ast.AnnAssign) or isinstance(n, ast.Assign)]
    assert any(
        isinstance(n, ast.Assign) and n.targets[0].id == "_kv_pool_peers" and n.value.value is None
        for n in defaults
    )
    info = SimpleNamespace(instance_name="gen0", instance_rank=3, unique_rid=777)
    table = kc.HandoffTable()
    sender = SimpleNamespace(
        _peer_requests_lock=threading.Lock(),
        _peer_requests={},
        _peer_requests_timestamps={},
        _kv_pool_peers=table,
    )
    add(sender, 501, 3, info)
    assert sender._peer_requests[501][3] is info and table.take(501) == [("gen0", 3, 777)]
    off = SimpleNamespace(
        _peer_requests_lock=threading.Lock(),
        _peer_requests={},
        _peer_requests_timestamps={},
        _kv_pool_peers=None,
    )
    add(off, 501, 3, info)
    assert off._peer_requests == {501: {3: info}} and len(table) == 0


def test_a_request_cancelled_while_held_is_not_put_back(monkeypatch):
    w = pool_world(monkeypatch)
    try:
        w.pool.register()
        module = load_coordinator(monkeypatch)
        loaded(w, 1, 501, 4)
        req = ctx_request(1, 501)
        c = Coordinated(module, [req])
        c.coordinator.send_completed_context([req])
        assert req.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
        req.state = LlmRequestState.GENERATION_COMPLETE  # cancelled meanwhile; its free is deferred
        req.is_finished_due_to_cancellation = True
        w.mover.run_held()
        c.coordinator.send_completed_context([])
        assert c.calls == [] and req.state == LlmRequestState.GENERATION_COMPLETE
        assert (
            c.coordinator._kv_pool_gate.holding() == 0
            and c.coordinator._kv_pool_gate.counts["stale"] == 1
        )
    finally:
        w.close()


def test_the_hand_off_carries_the_request_s_chain_key_into_the_tree_sample(monkeypatch):
    """Increment 2's tree sample: a successful send hands off with the request's chain key as the context's KV cache
    manager committed it (ctx_side.chain_key, built at the hand-off while the tokens are still there); a manager
    that commits nothing gives none."""
    scope = collections.namedtuple("ReuseScope", "lora_id salt")
    monkeypatch.setattr(
        sys.modules["tensorrt_llm.runtime.kv_cache_manager_v2"], "ReuseScope", scope, raising=False
    )
    kvm = SimpleNamespace(
        enable_block_reuse=True,
        tokens_per_block=4,
        _reuse_token_source=lambda r: list(r.tokens),
        _augment_tokens_for_block_reuse=lambda t, r, start=0, end=None: t[start:end],
        _derive_reuse_salt=lambda salt: None,
    )
    for manager, want in ((kvm, 1), (SimpleNamespace(), 0)):
        w = pool_world(monkeypatch)
        try:
            w.pool.register()
            module = load_coordinator(monkeypatch)
            hashes = loaded(w, 1, 501, 6)
            req = ctx_request(1, 501)
            req.prompt_len, req.tokens, req.lora_task_id, req.cache_salt = (
                40,
                list(range(41)),
                None,
                None,
            )
            c = Coordinated(module, [req], kv_cache_manager=manager)
            c.coordinator.send_completed_context([req])
            w.mover.run_held()
            c.coordinator.poll_progress_when_idle()
            kc.handoff_table().note(501, "gen0", 2, 501)
            c.coordinator.release_transfer(req)
            ring = list(w.pool._dup_keys)
            assert len(ring) == want
            if want:
                ((key_scope, tokens, blocks, chain_bytes),) = ring
                assert (key_scope, tokens, blocks) == (scope(None, None), list(range(40)), 10)
                assert chain_bytes == b"".join(bytes(h) for h in hashes)
        finally:
            w.close()
