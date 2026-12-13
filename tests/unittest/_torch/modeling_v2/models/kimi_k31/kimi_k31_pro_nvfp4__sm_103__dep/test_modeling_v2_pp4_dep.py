# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline AttnRes packets, local DSA cache sizing, PP4 overlap hooks, and independent MegaMoE EP groups."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from tensorrt_llm.mapping import Mapping

__extra_import_path__ = [".."]
from _k31_utils import pickle_by_value, run_per_rank  # noqa: E402 — needs the path declared above

pickle_by_value(__name__)


@pytest.mark.cpu_only
def test_waiter_snapshot_survives_inflight_pp_schedule_pass(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_midchunk import (
        KdaMidchunkCacheMixin,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaHybridCacheManagerV2,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
        ScheduledRequests,
        SerializableSchedulerOutput,
    )

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.delenv("TRTLLM_K31_PP_AGREE_REUSE", raising=False)
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    owner = SimpleNamespace(
        request_id=13,
        py_request_id=13,
        context_current_position=40960,
        context_chunk_size=4096,
        prompt_len=60000,
        expect_snapshot_points=[49152, 60000],
        is_first_context_chunk=False,
        is_dummy_request=False,
        py_served_prefix_end=0,
        context_remaining_length=8800,
        multimodal_hashes=None,
        get_tokens_view=lambda beam: range(60000),
    )

    class Manager(KdaMidchunkCacheMixin, MambaHybridCacheManagerV2):
        _midchunk_enabled = True

    class Cache:
        capacity = 45056
        num_committed_tokens = 40960

        def commit(self, tokens):
            assert tokens[0] == self.num_committed_tokens
            self.num_committed_tokens += len(tokens)

    cache = Cache()
    manager = object.__new__(Manager)
    manager.tokens_per_block = 64
    manager.vocab_size = None
    manager.kv_cache_map = {13: cache}
    manager.num_extra_kv_tokens = 0
    manager._waiter_snapshot_points = None
    manager._inflight_prefix_points_requested_total = 0
    manager.enable_block_reuse = True
    manager.is_draft = False
    manager.local_num_mamba_layers = 18
    manager._branch_snapshot_points = {}
    manager.kv_cache_config = SimpleNamespace(
        mamba_state_config=SimpleNamespace(
            periodic_snapshot_interval=16384,
            additional_snapshot_offsets_from_start=[],
            additional_snapshot_offsets_from_end=[0, 1024],
        ),
        block_reuse_config=SimpleNamespace(enable_branch_snapshot=False),
    )
    manager.prepare_expect_snapshot_points([owner])
    configured = list(owner.expect_snapshot_points)
    # A waiter may request a future point while an earlier chunk of its owner is in flight.
    assert manager.request_prefix_snapshot(owner, 51200)
    cache.capacity = 51200
    assert not manager.request_prefix_snapshot(owner, 51200)
    owner.context_current_position = 49152
    owner.context_chunk_size = 2048
    owner.py_kda_internal_points = [51200]
    owner.expect_snapshot_points = configured
    scheduled = ScheduledRequests()
    scheduled.context_requests_chunking = [owner]
    wire = SerializableSchedulerOutput.from_scheduler_result(scheduled, [], 1)
    # Default TRTLLM_K31_PP_AGREE_REUSE=0 must NOT tag _k31_reused_ctx (zero blocking gather).
    assert getattr(wire, "_k31_reused_ctx", ()) == ()
    # Only Stage 0's manager has the waiter's point to merge into its next placement.
    # A follower schedules the next microbatch before retiring this one's endpoint.
    follower = SimpleNamespace(**vars(owner))
    from_wire, _, _ = wire.to_scheduler_result([follower])
    manager.prepare_expect_snapshot_points([owner])
    assert 51200 in owner.expect_snapshot_points
    manager._waiter_snapshot_points = None
    follower.context_current_position = 51200
    manager.prepare_expect_snapshot_points([follower])
    assert 51200 not in follower.expect_snapshot_points
    for req, batch in ((owner, scheduled), (follower, from_wire)):
        req.context_current_position = 51200
        cache.num_committed_tokens = 49152
        manager.try_commit_blocks(req, cache)
        assert cache.num_committed_tokens == (51200 if req is owner else 49152)
        pp_runtime._restore_pp_batch_snapshot_points(batch)
        manager.try_commit_blocks(req, cache)
        assert cache.num_committed_tokens == 51200
        assert req.context_current_position in req.expect_snapshot_points
        assert req.expect_snapshot_points == sorted([*configured, 51200])
        assert req.py_kda_internal_points is None


@pytest.mark.cpu_only
def test_missing_pp_first_chunk_is_retried_on_every_stage(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
        ScheduledRequests,
        SerializableSchedulerOutput,
    )

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.delenv("TRTLLM_K31_PP_AGREE_REUSE", raising=False)
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    rid = 29676903630899465

    # Default off: fresh reused first chunk does not trigger pp_allgather.
    first_chunk_req = SimpleNamespace(
        request_id=rid,
        context_current_position=51200,
        context_chunk_size=2816,
        expect_snapshot_points=[51200],
        py_kda_internal_points={51200: 1},
        is_first_context_chunk=True,
        py_served_prefix_end=0,
        is_dummy_request=False,
    )
    default_batch = ScheduledRequests()
    default_batch.context_requests_last_chunk = [first_chunk_req]
    wire_off = SerializableSchedulerOutput.from_scheduler_result(default_batch, [], 1)
    assert getattr(wire_off, "_k31_reused_ctx", ()) == ()
    assert wire_off._k31_ctx_chunks[rid][2] == (51200,)
    gather_called = []
    pp_runtime._agree_pp_context_reuse(
        SimpleNamespace(release_context_admission=lambda _r: None),
        default_batch,
        SimpleNamespace(pp_allgather=lambda x: gather_called.append(x) or [x]),
    )
    assert gather_called == []

    # Opt-in on: Stage 0 tags _k31_reused_ctx and _agree_pp_context_reuse retries all stages.
    monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "1")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    wire_on = SerializableSchedulerOutput.from_scheduler_result(default_batch, [], 1)
    assert wire_on._k31_reused_ctx == (rid,)

    for stage, pos in enumerate((51200, 49152, 49152, 49152)):
        req = SimpleNamespace(request_id=rid, context_current_position=pos)
        other = SimpleNamespace(
            request_id=2, context_current_position=0, is_last_context_chunk=True
        )
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [req, other]
        batch._k31_reused_ctx = (rid,)
        batch._k31_ctx_chunks = {rid: (51200, 2816, ()), 2: (0, 8, ())}
        votes = [[], [rid], [rid], [rid]]

        def gather(local):
            assert local == votes[stage]
            return votes

        released = []
        pp_runtime._agree_pp_context_reuse(
            SimpleNamespace(release_context_admission=released.append),
            batch,
            SimpleNamespace(pp_allgather=gather),
        )
        assert released == [req]
        assert batch.context_requests == [other]
        assert (
            KVCacheManagerV2.context_reuse_claim_limit(SimpleNamespace(_spec_recompute_tail=0), req)
            == 0
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("exact", [False, True])
def test_pool_alignment_uses_a_common_physical_capacity(exact):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common.pp_runtime import (
        _align_pp_pool_level,
    )

    class Cache:
        quota = 256 << 20

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            self.quota = quota
            return True

        def counts(self, level):
            return {"kv": 2 * (self.quota // (4 << 20)), "ssm": 8}

    def gather(value):
        if isinstance(value, dict):
            peer = {"kv": 118 if exact else 119, "ssm": 8}
        elif isinstance(value, tuple):
            peer = ((118 if exact else 119, 8),)
        else:
            peer = True
        return [value, peer]

    cache = Cache()
    if exact:
        _align_pp_pool_level(cache, 0, SimpleNamespace(rank=0, pp_allgather=gather), cache.counts)
        assert cache.counts(0) == {"kv": 118, "ssm": 8}
    else:
        with pytest.raises(RuntimeError, match="common cap-safe"):
            _align_pp_pool_level(
                cache, 0, SimpleNamespace(rank=0, pp_allgather=gather), cache.counts
            )


@pytest.mark.cpu_only
def test_pp_pending_admissions_leave_continuations_runnable():
    import numpy as np

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

    class Vote:
        ready = False

        def Test(self):
            return self.ready

        def Wait(self):
            pytest.fail("pipeline polling blocked")

    vote = Vote()

    def reduce(_, buffer, op):
        from mpi4py import MPI

        assert op == MPI.MIN
        assert buffer.dtype == np.int64
        assert np.array_equal(buffer, [156487, 0, 1, 1, 1])
        buffer[1] = np.iinfo(np.int64).max
        buffer[3] = 0
        return vote

    rows = [
        SimpleNamespace(
            request_id=i,
            context_current_position=p,
            is_last_context_chunk=False,
            is_context_init_state=True,
        )
        for i, p in ((1, 156487), (2, 0), (3, 16384))
    ]
    released = []
    sched = SimpleNamespace(release_context_admission=released.append)
    batch = ScheduledRequests()
    batch.context_requests_chunking = rows
    batch._k31_ctx_chunks = {r.request_id: (r.context_current_position, 1024, ()) for r in rows}
    batch._k31_reused_ctx = (1, 2)
    pp_runtime._queue_pp_admissions(
        sched, batch, SimpleNamespace(pp_comm=SimpleNamespace(Iallreduce=reduce))
    )
    assert batch.context_requests == [rows[2]]
    pp_runtime._finish_pp_admissions(sched)
    assert rows[0]._k31_pp_pending and not released
    vote.ready = True
    pp_runtime._finish_pp_admissions(sched)
    assert rows[0]._k31_pp_reserved_chunk == (156487, 1024, ())
    assert not rows[0]._k31_pp_pending and released == [rows[1]]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "common, refused, cap, recompute, category",
    [
        (156487, False, None, False, "ok"),
        (147456, False, 147456, False, "cap"),
        (147456, True, 147456, False, "cap"),
        (0, False, None, True, "recomp"),
        (-1, True, 150000, False, "refuse"),
    ],
)
def test_pp_collective_claim_depth(monkeypatch, common, refused, cap, recompute, category):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    req = SimpleNamespace(
        request_id=9,
        context_current_position=156487,
        _k31_pp_reuse_cap=150000,
        _k31_pp_recompute_prefix=True,
    )
    released = []
    scheduler = SimpleNamespace(release_context_admission=released.append)
    plan = (156487, 5214, ())
    accepted = not refused and common == plan[0]
    assert pp_runtime._settle_pp_claim(scheduler, req, plan, common, refused=refused) == accepted
    assert released == ([] if accepted else [req])
    assert req._k31_pp_reuse_cap == cap and req._k31_pp_recompute_prefix == recompute
    assert scheduler._k31_pp_admit_counts == {category: 1}
    manager = SimpleNamespace(_spec_recompute_tail=0, _k31_pp_reuse_caps={9: 149000})
    assert KVCacheManagerV2.context_reuse_claim_limit(manager, req) == (
        0 if recompute else min(cap, 149000) if cap is not None else 149000
    )
    int64_max = int(np.iinfo(np.int64).max)
    assert list(pp_runtime._pp_claim_positions([(req, (140000, 1, ()))], ())) == [int64_max, 0]
    # A refusal on one stage must not erase a shallower feasible prefix reported by another stage.
    stage_votes = [
        pp_runtime._pp_claim_positions(
            [(SimpleNamespace(request_id=9, context_current_position=pos), (16384, 1, ()))],
            {9} if pos < 0 else (),
        )
        for pos in (16384, 8192, -1, 16384)
    ]
    reduced = np.minimum.reduce(stage_votes)
    assert reduced.tolist() == [8192, 0]


@pytest.mark.cpu_only
def test_pool_alignment_never_exceeds_ssm_int32_cap():
    """Even when every cap-safe row falls below the 97% KV floor, _align_pp_pool_level must select
    the best cap-safe capacity (never falling back to uncapped initial quota), and raise if no
    cap-safe capacity can be realized."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common.pp_runtime import (
        _align_pp_pool_level,
    )

    class SteepCache:
        quota = 1200 << 20

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            self.quota = quota
            return True

        def counts(self, level):
            # Below 1078 MiB, kv drops sharply below 0.97 * 1200 = 1164; above it, ssm > 1078.
            mb = self.quota >> 20
            return {"kv": 1200 if mb > 1078 else mb, "ssm": mb}

    cache = SteepCache()
    _align_pp_pool_level(
        cache,
        0,
        SimpleNamespace(rank=0, pp_allgather=lambda v: [v, v]),
        cache.counts,
        role_caps={"ssm": 1078},
    )
    assert cache.counts(0)["ssm"] <= 1078

    class UncappableCache:
        quota = 1200 << 20

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            return False

        def counts(self, level):
            return {"kv": 1200, "ssm": 1200}

    bad = UncappableCache()
    with pytest.raises(RuntimeError, match="cap-safe"):
        _align_pp_pool_level(
            bad,
            0,
            SimpleNamespace(rank=0, pp_allgather=lambda v: [v, v]),
            bad.counts,
            role_caps={"ssm": 1078},
        )

    # An unrealizable cold capacity must also fail collectively before serving.
    class DriftingColdCache:
        quota = 1200 << 20
        calls = 0

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            self.calls += 1
            self.quota = quota
            return True

        def counts(self, level):
            # Initial returns 1200; any later resize returns 1198 so rollback drifts from initial.
            return {"kv": 1200 if self.calls == 0 else 1198, "ssm": 8}

    cold = DriftingColdCache()
    with pytest.raises(RuntimeError, match="common cap-safe"):
        _align_pp_pool_level(
            cold,
            2,
            SimpleNamespace(
                rank=0,
                pp_allgather=lambda v: [v, {"kv": 1100, "ssm": 8}]
                if isinstance(v, dict)
                else ([v, ((1100, 8),)] if isinstance(v, tuple) else [v, False]),
            ),
            cold.counts,
        )
    assert cold.counts(2)["kv"] == 1198


@pytest.mark.cpu_only
def test_pp4_local_indexer_layers():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_cache import (
        _count_local_indexer_layers,
    )

    text = SimpleNamespace(
        num_hidden_layers=93,
        linear_attn_config={"full_attn_layers": [*range(4, 93, 4), 93]},
    )
    config = SimpleNamespace(pretrained_config=SimpleNamespace(text_config=text))
    counts = []
    for rank in range(0, 36, 9):
        mapping = Mapping(
            world_size=36,
            rank=rank,
            tp_size=9,
            pp_size=4,
            pp_partition=[24, 24, 23, 22],
            moe_ep_size=9,
            enable_attention_dp=True,
        )
        counts.append(_count_local_indexer_layers(config, mapping))
    assert tuple(counts) == (6, 6, 5, 7)


@pytest.mark.cpu_only
def test_pp_disagg_pipeline_overlap_hooks(monkeypatch):
    """Verify modeling_v2 PP4 overlap hooks: ctx gen-poll skip, pp_size-token ring, async header,
    K31ConversationPrefixADPRouter prefix-match sync, and sync-free one-hot draft_probs write."""
    from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
        DisaggPPTerminationHandler,
    )
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
        K31Nvfp4DepDSparkWorker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common.pp_runtime import (
        install_pp_disagg_pipeline_overlap_hooks,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
    )
    from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    install_pp_disagg_pipeline_overlap_hooks()
    assert getattr(KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False)
    assert getattr(KvCacheTransceiverV2, "_k31_pp_ctx_gen_poll_skip_patched", False)
    assert getattr(DisaggPPTerminationHandler, "_k31_pp_pipelined_ring_patched", False)
    assert getattr(RequestBroadcaster, "_k31_pp_async_header_patched", False)
    assert getattr(K31ConversationPrefixADPRouter, "_k31_pp_prefix_sync_patched", False)

    # 1. Verify check_gen_transfer_status short-circuits on a PP context server with no recv work.
    fake_tx = SimpleNamespace(
        _mapping=SimpleNamespace(pp_size=4, enable_attention_dp=True),
        _ever_had_recv_session=False,
        _recv_sessions={},
        _gen_deferred_receives=0,
        _pending_rank_info_admissions=None,
        _rank_info_start_failures=None,
    )
    status = KvCacheTransceiverV2.check_gen_transfer_status(fake_tx, 0)
    assert status.completed_request_ids == []
    assert status.error_request_ids == []

    # 2. Simulate 4 PP stages running the pp_size-token pipelined DisaggPPTerminationHandler ring
    #    and pipelined RequestBroadcaster._broadcast_header.
    pp_size = 4
    mailboxes: dict[tuple[int, int], list] = {}
    terminated: list[list[int]] = [[] for _ in range(pp_size)]

    class _Handle:
        def __init__(self, key, msg):
            self._key = key
            self._msg = msg
            mailboxes.setdefault(key, []).append(msg)

        def wait(self):
            return None

    class _FakeDist:
        def __init__(self, pp_rank: int):
            self.pp_rank = pp_rank
            self.pp_size = pp_size
            self.world_size = pp_size
            self.has_pp = True
            self.is_first_pp_rank = pp_rank == 0
            self.is_last_pp_rank = pp_rank == pp_size - 1
            self.prev_pp_rank = (pp_rank - 1) % pp_size
            self.next_pp_rank = (pp_rank + 1) % pp_size

        def tp_cp_broadcast_int64(self, vals, root=0):
            return list(vals)

        def isend_object(self, obj, dest, tag):
            return _Handle((dest, tag), obj)

        def recv_object(self, src, tag):
            q = mailboxes[(self.pp_rank, tag)]
            assert q, f"PP rank {self.pp_rank} starved waiting on {src}"
            return q.pop(0)

    handlers = [
        DisaggPPTerminationHandler(
            _FakeDist(r), lambda req, r=r: terminated[r].append(req.py_request_id)
        )
        for r in range(pp_size)
    ]
    # Stage 0 marks req 42 ready at iter 0; stages 1..3 mark it ready at iter 1.
    handlers[0].terminate(SimpleNamespace(py_request_id=42))
    for r in range(pp_size):
        handlers[r].terminate_pending_requests()
    assert all(not t for t in terminated)

    for r in range(1, pp_size):
        handlers[r].terminate(SimpleNamespace(py_request_id=42))
    # Run 9 pipelined ring iterations (ring_depth=8 + 1); req 42 must terminate once on every PP stage.
    for _ in range(9):
        for r in range(pp_size):
            handlers[r].terminate_pending_requests()
    assert terminated == [[42], [42], [42], [42]]

    broadcasters = [SimpleNamespace(dist=_FakeDist(r)) for r in range(pp_size)]
    for step in range(6):
        got = [
            RequestBroadcaster._broadcast_header(b, [step] if r == 0 else [0])
            for r, b in enumerate(broadcasters)
        ]
        assert got == [[step]] * pp_size

    # 3. Verify sync-free write_context_onehot_draft_probs matches fancy-index assignment.
    ref = torch.randn((8, 5, 16), dtype=torch.float32)
    got_buf = ref.clone()
    slots = torch.tensor([1, 4, 6], dtype=torch.int32)
    ref[slots, :5, :16] = 0.0
    ref[slots, :5, 0] = 1.0
    spec_md = SimpleNamespace(
        use_rejection_sampling=True,
        draft_probs=got_buf,
        batch_slot_ids=slots,
        draft_probs_vocab_size=16,
        draft_probs_last_dim=0,
    )
    K31Nvfp4DepDSparkWorker.write_context_onehot_draft_probs(
        SimpleNamespace(), spec_md, num_contexts=3, num_gens=0, draft_len=5, gen_vocab=None
    )
    assert torch.equal(got_buf, ref)
    assert spec_md.draft_probs_last_dim == 16

    # 4. Verify Stage-0 V2 KV schedule follower & reuse-cap hooks propagate chunk positions
    #    and cap downstream reuse depth.
    import pickle

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
        ScheduledRequests,
        SerializableSchedulerOutput,
    )

    assert getattr(PyExecutor, "_k31_pp_v2_schedule_sync_patched", False)
    assert getattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False)
    fake_req = SimpleNamespace(
        request_id=77,
        py_request_id=77,
        context_current_position=128,
        context_chunk_size=64,
        expect_snapshot_points=[256],
    )
    sb = ScheduledRequests()
    sb.context_requests_chunking = [fake_req]
    serialized = SerializableSchedulerOutput.from_scheduler_result(sb, [], 1, False)
    serialized_rt = pickle.loads(pickle.dumps(serialized))
    sb_rt, _, _ = serialized_rt.to_scheduler_result([fake_req])
    assert getattr(sb_rt, "_k31_ctx_chunks", None) == {77: (128, 64, (256,))}

    fake_kvcm = SimpleNamespace(_spec_recompute_tail=0, _k31_pp_reuse_caps={77: 128})
    assert KVCacheManagerV2.context_reuse_claim_limit(fake_kvcm, fake_req) == 128
    fake_kvcm._k31_pp_reuse_caps = {}
    assert KVCacheManagerV2.context_reuse_claim_limit(fake_kvcm, fake_req) is None

    # 5. Verify Stage-0 ADP RankState load pipelining across PP stages.
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ADPRouter

    assert getattr(ADPRouter, "_k31_pp_rank_state_sync_patched", False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_addends", [0, 1, 2])
def test_pp_attn_res_persistent_x_mx_opwrapper_and_misaligned_fallback(num_addends):
    """Verify RubinAttnResAddRmsnormPersistentX OpWrapper with mx=True for 0, 1, and 2 addends
    matches rubin_attn_res_add_rmsnorm_persistent + mxfp8_quantize bit-for-bit on SM103, and
    verify pp_prefill falls back cleanly on non-16B-aligned BF16 views."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_prefill,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.rubin_attn_res_add_rmsnorm_persistent import (
        rubin_attn_res_add_rmsnorm_persistent as today,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.norm.rubin_attn_res_add_rmsnorm_persistent_x import (
        rubin_attn_res_add_rmsnorm_persistent_x as op,
    )

    dev = torch.device("cuda")
    m, k, h = 130, 3, 7168
    gen = torch.Generator(device=dev).manual_seed(900 + num_addends)
    prefix = (torch.randn((m, h), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    add1 = (
        (torch.randn((m, h), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        if num_addends >= 1
        else None
    )
    add2 = (
        (torch.randn((m, h), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        if num_addends >= 2
        else None
    )
    block = (torch.randn((k, m, h), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    weights = [
        (torch.randn((h,), device=dev, generator=gen) * 0.02).to(torch.bfloat16),
        (1.0 + torch.randn((h,), device=dev, generator=gen) * 0.02).to(torch.bfloat16),
        (1.0 + torch.randn((h,), device=dev, generator=gen) * 0.02).to(torch.bfloat16),
    ]
    op.is_valid(prefix, add1, add2, block, *weights, 1e-6, 1e-6, mx=True)
    got = op(prefix, add1, add2, block, *weights, 1e-6, 1e-6, mx=True)

    if add2 is not None:
        moe = (add1.float() + add2.float()).to(torch.bfloat16)
        ref_updated = (prefix.float() + moe.float()).to(torch.bfloat16)
        _, ref_out = today(
            ref_updated.view(m, 1, h), None, block.view(k, m, 1, h), *weights, 1e-6, 1e-6
        )
    else:
        ref_updated, ref_out = today(
            prefix.view(m, 1, h),
            None if add1 is None else add1.view(m, 1, h),
            block.view(k, m, 1, h),
            *weights,
            1e-6,
            1e-6,
        )
        ref_updated = ref_updated.view(m, h)
    ref_out = ref_out.view(m, h)
    ref_codes, ref_scales = mxfp8_quantize(ref_out, True, 32)
    assert torch.equal(got.updated.view(torch.int16), ref_updated.view(torch.int16))
    assert torch.equal(got.output.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(got.codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(got.scales, ref_scales)

    # Contiguous but 2-byte-misaligned CUDA view must return None from pp_prefill helper.
    flat = torch.randn((m * h + 1,), dtype=torch.bfloat16, device=dev, generator=gen)
    misaligned = flat[1:].view(m, h)
    assert misaligned.is_contiguous() and (misaligned.data_ptr() % 16) != 0
    assert (
        pp_prefill.try_pp_post_attn_shared_mx(misaligned, None, block, (*weights, 1e-6, 1e-6))
        is None
    )


@pytest.mark.cpu_only
def test_pp_draft_owner_filter_installed_when_overlap_disabled(monkeypatch):
    """Single-writer draft KV filter must stay active even when TRTLLM_K31_PP_PIPELINE_OVERLAP=0."""
    from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )

    orig_should_send = PeerRegistrar.should_send_pool
    orig_patched = getattr(PeerRegistrar, "_k31_pp_draft_owner_patched", False)
    stub_calls: list[tuple[int, int]] = []
    try:
        monkeypatch.setattr(PeerRegistrar, "_k31_pp_draft_owner_patched", False, raising=False)
        monkeypatch.setattr(
            PeerRegistrar,
            "should_send_pool",
            lambda self, peer_overlap, peer_rank_info, lg_id, pool_idx: (
                stub_calls.append((self._ri.pp_rank, lg_id)) or True
            ),
        )
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "0")
        monkeypatch.setenv("TRTLLM_K31_PP_COMPACT_DRAFT", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        assert getattr(PeerRegistrar, "_k31_pp_draft_owner_patched", False)

        # Target layers 0..92 (PP2: 47 + 46 = 93); draft layers 93..97 in layer_group 1.
        target_lg = SimpleNamespace(local_layers=[SimpleNamespace(global_layer_id=0)])
        draft_lg = SimpleNamespace(
            local_layers=[SimpleNamespace(global_layer_id=93 + i) for i in range(5)]
        )
        ext = SimpleNamespace(page_table=SimpleNamespace(layer_groups=[target_lg, draft_lg]))

        stage0 = SimpleNamespace(
            _ri=SimpleNamespace(
                pp_size=2, pp_rank=0, num_draft_layers=5, layer_num_per_pp=(47, 46)
            ),
            _self_ext_cache=ext,
        )
        stage1 = SimpleNamespace(
            _ri=SimpleNamespace(
                pp_size=2, pp_rank=1, num_draft_layers=5, layer_num_per_pp=(47, 46)
            ),
            _self_ext_cache=ext,
        )
        assert PeerRegistrar.should_send_pool(stage0, None, None, 1, 0) is False
        assert PeerRegistrar.should_send_pool(stage0, None, None, 0, 0) is True
        assert PeerRegistrar.should_send_pool(stage1, None, None, 1, 0) is True
        assert stub_calls == [(0, 0), (1, 1)]
    finally:
        PeerRegistrar.should_send_pool = orig_should_send
        PeerRegistrar._k31_pp_draft_owner_patched = orig_patched


@pytest.mark.cpu_only
def test_pp_continuation_terminal_failure_is_not_dropped(monkeypatch):
    """A page-holding context request that cannot grow its next chunk must reach orig_fail_sched."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

    req = SimpleNamespace(
        request_id=77,
        py_request_id=77,
        is_first_context_chunk=False,
        context_current_position=4096,
        context_chunk_size=4096,
    )
    # Two-stage executor simulation: Stage 0 nominates `req` in failed_requests after chunk 1
    # succeeded and chunk 2 could not allocate with no transfers outstanding.
    agreed_errors: list[tuple[int, str, list[int]]] = []
    mailboxes: list[tuple[list[int], bool]] = []

    class _StageDist:
        def __init__(self, pp_rank: int):
            self.pp_rank = pp_rank
            self.pp_size = 2
            self.tp_size = 1
            self.cp_size = 1
            self.rank = pp_rank
            self.is_first_pp_rank = pp_rank == 0

        def pp_allgather(self, vote):
            mailboxes.append(vote)
            return list(mailboxes)

    def _make_exec(pp_rank: int):
        return SimpleNamespace(
            _is_kv_manager_v2=True,
            dist=_StageDist(pp_rank),
            enable_attention_dp=True,
            scheduler=SimpleNamespace(),
            iter_counter=1,
            active_requests=[req],
            _pending_scheduler_failures=set(),
            _scheduler_failure_sync_tick=63,
            _scheduler_progress_since_vote=False,
            _scheduler_stall_rounds=0,
            _handle_errors=lambda msg, *, requests, charge_budget: agreed_errors.append(
                (pp_rank, msg, [r.py_request_id for r in requests])
            ),
        )

    exec0 = _make_exec(0)
    exec1 = _make_exec(1)

    # Healthy empty-failure passes must skip the 64-tick blocking pp_allgather drain.
    healthy0 = ScheduledRequests()
    healthy0._k31_async_claims = True
    healthy1 = ScheduledRequests()
    healthy1._k31_async_claims = True
    PyExecutor._fail_scheduler_requests(exec0, healthy0)
    PyExecutor._fail_scheduler_requests(exec1, healthy1)
    assert not mailboxes and exec0._scheduler_failure_sync_tick == 63
    assert exec1._scheduler_failure_sync_tick == 63

    # Once Stage 0 nominates a stalled continuation request, SerializableSchedulerOutput
    # delivers that identical failed_requests list to all PP stages so every stage enters
    # orig_fail_sched in lockstep and retires the request via `_handle_errors`.
    batch0 = ScheduledRequests()
    batch0.failed_requests = [req]
    batch0._k31_async_claims = True
    batch1 = ScheduledRequests()
    batch1.failed_requests = [req]
    batch1._k31_async_claims = True

    PyExecutor._fail_scheduler_requests(exec0, batch0)
    PyExecutor._fail_scheduler_requests(exec1, batch1)
    assert [(rank, ids) for rank, _, ids in agreed_errors] == [(0, [77]), (1, [77])]


@pytest.mark.cpu_only
def test_pp_dspark_capture_layers_rejects_out_of_stage_partition():
    """PP>1 partitions whose last stage omits any DSpark capture layer must be rejected upfront."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.routing import _pp_capture_layers_mismatch

    text = SimpleNamespace(num_hidden_layers=93)
    spec = SimpleNamespace(target_layer_ids=[75, 79, 83, 87, 91])

    # [26, 26, 26, 15] puts last stage at layer 78..92 -> capture layer 75 is missing.
    bad = Mapping(
        world_size=32,
        rank=0,
        tp_size=8,
        pp_size=4,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        pp_partition=[26, 26, 26, 15],
    )
    msg = _pp_capture_layers_mismatch(spec, text, bad)
    assert msg is not None and "78" in msg and "75" in msg

    # [24, 24, 24, 21] puts last stage at layer 72..92 -> all 5 capture layers are covered.
    good = Mapping(
        world_size=32,
        rank=0,
        tp_size=8,
        pp_size=4,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        pp_partition=[24, 24, 24, 21],
    )
    assert _pp_capture_layers_mismatch(spec, text, good) is None

    # Default even split of 93 across PP4 is [24, 23, 23, 23] -> last stage starts at 70.
    default_pp4 = Mapping(
        world_size=32,
        rank=0,
        tp_size=8,
        pp_size=4,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
    )
    assert _pp_capture_layers_mismatch(spec, text, default_pp4) is None

    # A PP partition containing an empty stage (0 layers) must be rejected upfront.
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.routing import _mapping_mismatch

    zero_stage = Mapping(
        world_size=32,
        rank=0,
        tp_size=8,
        pp_size=4,
        moe_ep_size=8,
        moe_tp_size=1,
        enable_attention_dp=True,
        pp_partition=[24, 24, 45, 0],
    )
    msg_zero = _mapping_mismatch(zero_stage, allow_nvfp4_pp=True)
    assert msg_zero is not None and "positive number of layers" in msg_zero
    assert _mapping_mismatch(good, allow_nvfp4_pp=True) is None


def _init_pp4_rank() -> Mapping:
    from mpi4py import MPI

    from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed

    world = MPI.COMM_WORLD
    assert world.size == 4, f"expected 4 MPI ranks, got {world.size}"
    torch.cuda.set_device(world.rank)
    ensure_cutedsl_torch_distributed(4)
    return Mapping(
        world_size=4,
        rank=world.rank,
        gpus_per_node=4,
        tp_size=2,
        pp_size=2,
        moe_ep_size=2,
        moe_tp_size=1,
        enable_attention_dp=True,
    )


class _Attention(nn.Module):
    def forward(self, x, attn_metadata):
        return x.roll(1, dims=-1) * 0.25


class _MoE(nn.Module):
    def forward(self, x, counts, *, return_parts):
        assert return_parts
        return x * 0.75, x.roll(-1, dims=-1) * 0.125


@torch.inference_mode()
def _rank_pp2_attn_res(spill: bool) -> dict:
    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph

    pp_mapping = _init_pp4_rank()

    def init_layer(layer, model_config, cfg, layer_idx, aux_stream_dict, *, owns_moe=True):
        nn.Module.__init__(layer)
        layer.layer_idx = layer_idx
        layer.attn_res_block_size = cfg.attn_res_block_size
        layer.is_kda = False
        layer.is_moe = True
        layer.self_attn = _Attention()
        layer.block_sparse_moe = _MoE() if owns_moe else None
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attention_res_norm",
            "mlp_res_norm",
        ):
            setattr(layer, name, modeling.K31RMSNorm(cfg.hidden_size, 1e-6, torch.bfloat16))
        for name in ("self_attention_res_proj", "mlp_res_proj"):
            proj = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=torch.bfloat16)
            proj.weight.fill_((layer_idx + 1) / 128)
            setattr(layer, name, proj)

    with ExitStack() as stack:
        stack.enter_context(patch.object(modeling.K31Nvfp4DecoderLayer, "__init__", init_layer))
        stack.enter_context(patch.object(modeling, "K31Nvfp4MoE", lambda *args: _MoE()))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "TRTLLM_DISAGG_ROLE": "context",
                    "TRTLLM_K31_PP_MOE_SPILL": "2" if spill else "0",
                },
            )
        )
        model_cfg = SimpleNamespace(
            torch_dtype=torch.bfloat16,
            hidden_size=128,
            num_hidden_layers=6,
            attn_res_block_size=12 if spill else 2,
            num_experts=16,
            first_k_dense_replace=1,
            rms_norm_eps=1e-6,
            vocab_size=4,
        )
        single = Mapping(
            world_size=2,
            rank=pp_mapping.tp_rank,
            tp_size=2,
            moe_ep_size=2,
            enable_attention_dp=True,
        )
        with torch.device("cuda"):
            reference, local = [
                modeling.K31Nvfp4TextModel(SimpleNamespace(mapping=m, pretrained_config=model_cfg))
                for m in (single, pp_mapping)
            ]
        reference.output_attn_res_proj.weight.fill_(0.125)
        if pp_mapping.is_last_pp_rank():
            local.output_attn_res_proj.weight.fill_(0.125)
        communicator.init_pp_comm(pp_mapping)
        generator = torch.Generator(device="cuda").manual_seed(911 + pp_mapping.tp_rank)
        held = None
        sent = []
        send = local._pp_send

        def observe_send(packet, buf):
            assert packet.is_contiguous() and packet.shape[0] == 3
            assert packet.data_ptr() == buf.data.data_ptr()
            sent.append(packet.data_ptr())
            send(packet, buf)

        stack.enter_context(patch.object(local, "_pp_send", observe_send))
        correct = []
        for rows in (19, 7, 23, 7, 19):
            x = torch.randn((rows, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
            expected = reference(None, inputs_embeds=x)
            got = local(None, inputs_embeds=x)
            if pp_mapping.is_last_pp_rank():
                correct.append(torch.eq(got.view(torch.int16), expected.view(torch.int16)).all())
            else:
                assert got.data_ptr() == sent[-1]
                if held is None:
                    held = got[1:]
                    saved = held.clone()
            del got
        if sent:
            assert sent[0] != sent[-1] and sent[-3:] == [sent[-1]] * 3
        if held is not None:
            correct.append(torch.eq(held.view(torch.int16), saved.view(torch.int16)).all())
        stack.enter_context(patch.object(local, "_pp_send", send))
        graph_inputs = x.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = local(None, inputs_embeds=graph_inputs)
        for _ in range(2):
            graph_inputs.normal_(generator=generator)
            expected = reference(None, inputs_embeds=graph_inputs)
            graph.replay()
            if pp_mapping.is_last_pp_rank():
                correct.append(
                    torch.eq(captured.view(torch.int16), expected.view(torch.int16)).all()
                )
            local(None, inputs_embeds=x)
        with enable_breakable_cuda_graph():
            at_break = local(None, inputs_embeds=graph_inputs)
        if pp_mapping.is_last_pp_rank():
            correct.append(torch.eq(at_break.view(torch.int16), expected.view(torch.int16)).all())
        flag = torch.stack(correct).all().int()
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        assert flag.item() == 1
        return {"rank": pp_mapping.rank, "ok": True}


@pytest.mark.gpu4
@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four GPUs on one GB300 node")
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
@pytest.mark.parametrize("spill", [False, True])
def test_pp2_attn_res_matches_single_stage(mpi_pool_executor, spill):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    results = run_per_rank(mpi_pool_executor, _rank_pp2_attn_res, spill, world=4)
    assert all(r["ok"] for r in results)


@torch.no_grad()
def _rank_pp2_megamoe_online_subgroups(checkpoint_str: str) -> dict:
    from mpi4py import MPI
    from safetensors import safe_open

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
        dep_nvfp4_megamoe as kernel,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels.moe import (
        dep_nvfp4_stage,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.moe import (
        dep_nvfp4_megamoe as ops,
    )
    from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
        MoeLoadBalancer,
        MoeLoadBalancerIterContext,
    )
    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

    p = _init_pp4_rank()
    checkpoint = Path(checkpoint_str)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
    device = torch.device("cuda", p.rank)
    config = MoeLoadBalancerConfig(num_slots=900, layer_updates_per_iter=1)
    config.setup(p.moe_ep_rank, 2)
    rows = 16
    bias = torch.empty(896, device=device)
    base = "language_model.model.layers.1.block_sparse_moe.experts"
    name = MPI.COMM_WORLD.bcast(os.getpid() if p.rank == 0 else None)
    manager = MoeLoadBalancer(p.moe_ep_rank, 2, 1, shared_memory_base_name=f"k31_pp_{name}")
    with ExitStack() as stack:
        stack.callback(manager.shutdown)
        stack.enter_context(with_multi_stream(True))
        mc = SimpleNamespace(extra_attrs={}, max_num_tokens=rows, moe_load_balancer=config)
        with manager, torch.device(device):
            experts = ops.K31DepNvfp4MegaMoeExperts(
                mc,
                p,
                num_experts=896,
                top_k=16,
                hidden_size=3584,
                intermediate_size=3072,
                gate_cap=cfg["activation_situ_beta"],
                linear_cap=cfg["activation_situ_linear_beta"],
                layer_idx=1,
                e_score_correction_bias=lambda: bias,
                routed_scaling_factor=cfg["routed_scaling_factor"],
            )
        with safe_open(
            str(checkpoint / index[f"{base}.0.w1.weight"]), framework="pt", device="cpu"
        ) as shard:
            for slot, expert in enumerate(experts.initial_local_expert_ids):
                ops.load_mega_nvfp4_expert(experts, base, expert, expert, slot, shard.get_tensor)
            bias.copy_(shard.get_tensor(base.rsplit(".", 1)[0] + ".gate.e_score_correction_bias"))
            experts.share_expert_weights()
        manager.register_weight_slots_after_to_cuda()
        manager.finalize_model()
        experts.cache_derived_state()
        ws = experts._workspace
        assert ws.num_local_experts == 450 and experts._wsf_e4
        assert dist.get_process_group_ranks(ws.group) == p.moe_ep_group
        assert len(ws.buckets[0].symm_handle.buffer_ptrs) == 2

        assert experts.initial_local_expert_ids[:448] == list(
            range(448 * p.moe_ep_rank, 448 * (p.moe_ep_rank + 1))
        )
        ref_group = None
        for ranks in ([0, 1], [2, 3]):
            group = dist.new_group(ranks=ranks, backend="nccl")
            if p.rank in ranks:
                ref_group = group
        stack.callback(dist.destroy_process_group, ref_group)
        ref = kernel.build_nvfp4_megamoe_workspace(
            ref_group,
            p.moe_ep_rank,
            2,
            448,
            3584,
            3072,
            16,
            rows,
            device,
        )
        weights = tuple(param[:448] for param in experts.parameters(recurse=False))
        g = torch.Generator(device=device).manual_seed(3701 + p.rank)
        x = torch.randn((rows, 3584), dtype=torch.bfloat16, device=device, generator=g)
        logits = torch.full((rows, 896), -64.0, device=device)
        hot = 32 + p.pp_rank * 48
        logits[:, hot : hot + 16] = 64
        bucket = ref.buckets[0]
        dep_nvfp4_stage.stage_route_and_nvfp4(
            logits, bias, experts.routed_scaling_factor, x, bucket
        )
        expected = kernel.run_bucket(ref, bucket, *weights, {}, rows).clone()
        assert torch.isfinite(expected).all() and expected.abs().any()

        barrier = dist.barrier
        fenced = []

        def stage_barrier(*, group):
            assert group is ws.group
            fenced.append(group)
            return barrier(group=group)

        with patch.object(dist, "barrier", stage_barrier):
            with MoeLoadBalancerIterContext(manager, True, False):
                got = experts(x, logits, [rows, rows])
        same = bool(fenced) and torch.equal(got.view(torch.int16), expected.view(torch.int16))
        before = ws.buckets[0].topk_idx.clone()
        for update in (True, True, True, False):
            with MoeLoadBalancerIterContext(manager, True, update):
                got = experts(x, logits, [rows, rows])
            same = same and torch.equal(got.view(torch.int16), expected.view(torch.int16))
        same = same and (not torch.equal(ws.buckets[0].topk_idx, before))
        assert MPI.COMM_WORLD.allreduce(bool(same), op=MPI.LAND), (
            "PP2 MegaMoE online subgroup parity failed on at least one rank"
        )
        return {"rank": p.rank, "ok": True}


@pytest.mark.gpu4
@pytest.mark.threadleak(enabled=False)
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four GPUs on one GB300 node")
@pytest.mark.parametrize("mpi_pool_executor", [4], indirect=True)
def test_pp2_megamoe_online_subgroups(mpi_pool_executor):
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    checkpoint = Path(os.environ.get("LLM_MODELS_ROOT", "")) / "Kimi-K3.1-Pro-NVFP4"
    if not (checkpoint / "model.safetensors.index.json").is_file():
        pytest.skip("set LLM_MODELS_ROOT to the directory containing the official NVFP4 export")
    results = run_per_rank(
        mpi_pool_executor, _rank_pp2_megamoe_online_subgroups, str(checkpoint), world=4
    )
    assert all(r["ok"] for r in results)


@pytest.mark.cpu_only
def test_pp_first_chunk_persistent_refusal_recovers_and_nominates_terminal_failure():
    """Fresh-only PP context queues must nominate persistent first-chunk refusals, recover from
    temporary pressure, and let later fitting requests run."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        KVCacheV2Scheduler,
        ScheduleAction,
    )

    class _MockScheduler:
        max_num_tokens = 8192
        max_num_requests = 4
        _ctx_shortest_first = False
        _ctx_starvation_iterations = None
        _prefix_wait_planner = None
        _DEADLOCK_STALL_ITERS = 4
        has_cp_helix = False
        enable_recompute_pause = False
        _async_transfer_manager = None
        _retiring_gen_receives_probe = staticmethod(lambda: False)
        _TRANSFER_HOLDING_STATE_VALUES = KVCacheV2Scheduler._TRANSFER_HOLDING_STATE_VALUES
        _detect_deadlock = KVCacheV2Scheduler._detect_deadlock
        _summarize_stall = KVCacheV2Scheduler._summarize_stall

        def __init__(self, allow_fn):
            self._stalled_schedules = 0
            self._failed_requests = []
            self._allow_fn = allow_fn
            self.kv_cache_manager = SimpleNamespace(
                mapping=SimpleNamespace(pp_size=2),
                has_pending_preemption=lambda: False,
                has_cache_tier_below_gpu=False,
                kv_connector_manager=None,
                index_mapper=None,
            )

        @staticmethod
        def _has_pending_connector_load(req):
            return False

        @staticmethod
        def is_request_in_schedulable_state(req):
            return True

        @staticmethod
        def _starved_ctx_shares(starved, budget):
            return []

        @staticmethod
        def _has_context_chunk_budget(budget):
            return budget.remaining_tokens > 0

        @staticmethod
        def _first_chunk_waits_for_budget(req, budget):
            return False

        def _try_schedule_context(self, req, budget, preempt_fn, cap):
            if self._allow_fn(req):
                return ScheduleAction.SCHEDULED, 64, False
            return ScheduleAction.SKIP, 0, False

    def _base_schedule(sched, current, inflight):
        sched._failed_requests = []
        # Mirror KVCacheV2Scheduler: when `current=[]`, _detect_deadlock sees 0 candidates and
        # resets `_stalled_schedules` to 0.
        sched._detect_deadlock(current, inflight, current, set(), False)
        return SchedulerOutput(
            encoder_requests=[],
            context_requests=[],
            generation_requests=[],
            paused_requests=[],
            recompute_paused_requests=[],
            failed_requests=sched._failed_requests,
            fitting_disagg_gen_init_requests=[],
            num_fitting_requests=0,
        )

    def _fresh_req(rid: int):
        return SimpleNamespace(
            request_id=rid,
            py_request_id=rid,
            is_context_init_state=True,
            is_first_context_chunk=True,
            is_last_context_chunk=False,
            is_generation_in_progress_state=False,
            is_generation_to_complete_state=False,
            is_dummy_request=False,
            py_served_prefix_end=0,
            context_current_position=0,
            state_value=0,
        )

    # 1. Persistent first-chunk refusal nominates the request on pass _DEADLOCK_STALL_ITERS.
    req1 = _fresh_req(101)
    sched = _MockScheduler(lambda r: False)
    nominated = None
    for step in range(1, 5):
        proposals = []
        out = pp_runtime._schedule_pp_context(sched, [req1], set(), _base_schedule, proposals)
        assert proposals == []
        if step < 4:
            assert out.failed_requests == [] and sched._stalled_schedules == step
        else:
            nominated = out.failed_requests
    assert nominated == [req1] and sched._stalled_schedules == 0

    # 2. Temporary pressure recovers without failing when resize succeeds before threshold.
    allow = {"ok": False}
    sched2 = _MockScheduler(lambda r: allow["ok"])
    for _ in range(3):
        out = pp_runtime._schedule_pp_context(sched2, [req1], set(), _base_schedule, [])
        assert out.failed_requests == []
    assert sched2._stalled_schedules == 3
    allow["ok"] = True
    proposals = []
    out = pp_runtime._schedule_pp_context(sched2, [req1], set(), _base_schedule, proposals)
    # Proposal preserves stall count until the downstream PP vote confirms (neither fails early nor clears).
    assert proposals == [req1] and out.failed_requests == [] and sched2._stalled_schedules == 3
    sched2._k31_pp_votes = [
        (
            SimpleNamespace(Test=lambda: True, Wait=lambda: None),
            np.array([0, 1], dtype=np.int64),
            [(req1, (0, 64))],
        )
    ]
    pp_runtime._finish_pp_admissions(sched2)
    assert sched2._stalled_schedules == 0
    req1._k31_pp_reserved_chunk = None

    # 3. A later fresh request that fits runs even when an earlier request is skipped.
    req_big = _fresh_req(201)
    req_fit = _fresh_req(202)
    sched3 = _MockScheduler(lambda r: r.request_id == 202)
    proposals = []
    out = pp_runtime._schedule_pp_context(
        sched3, [req_big, req_fit], set(), _base_schedule, proposals
    )
    assert proposals == [req_fit] and out.failed_requests == [] and sched3._stalled_schedules == 0


@pytest.mark.cpu_only
def test_pp_pool_init_and_resize_exceptions_converge_across_stages(monkeypatch):
    """A rank-local exception during initial pool allocation or resize must still enter the
    PP allgather so all stages exit with an error instead of hanging across mismatched collectives."""
    import tensorrt_llm._torch.distributed as dist_mod
    import tensorrt_llm._utils as utils_mod
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    # 1. Resize exception inside _align_pp_pool_level votes failure on all stages.
    def _gather_resize(val):
        return [val, {"kv": 100, "ssm": 8}]

    class _RaisingCache:
        quota = 256 << 20

        def get_quota(self, level):
            return self.quota

        def resize(self, level, quota):
            raise RuntimeError("cuda oom in resize")

    with pytest.raises(RuntimeError, match="Could not align"):
        pp_runtime._align_pp_pool_level(
            _RaisingCache(),
            0,
            SimpleNamespace(rank=0, pp_allgather=_gather_resize),
            lambda lvl: {"kv": 120, "ssm": 8},
        )

    # 2. Initial allocation failure on one PP rank shuts down the peer's cache and raises on both.
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    # Re-install on a fresh subclass-style wrapper to inject a rank-0 failure and rank-1 success.
    shutdown_calls: list[int] = []
    votes_seen: list[tuple] = []

    class _FakeCache:
        cache_tier_list = [0]

        def shutdown(self):
            shutdown_calls.append(1)

    orig_patch_flag = getattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False)
    orig_method = KVCacheManagerV2._allocate_cache_pools
    try:
        call_idx = {"n": 0}

        def _fake_orig_alloc(self, *args, **kwargs):
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 0:
                raise MemoryError("host tier OOM on stage 0")
            return _FakeCache()

        monkeypatch.setattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False, raising=False)
        monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", _fake_orig_alloc)
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        patched_alloc = KVCacheManagerV2._allocate_cache_pools

        stage_votes = [(False, None, 0), (True, None, 1)]
        monkeypatch.setattr(utils_mod, "mpi_world_size", lambda: 2)
        monkeypatch.setattr(
            dist_mod.Distributed,
            "get",
            staticmethod(
                lambda m: SimpleNamespace(
                    rank=m.rank,
                    is_first_pp_rank=m.pp_rank == 0,
                    pp_allgather=lambda v: (votes_seen.append(v) or stage_votes),
                )
            ),
        )
        m0 = SimpleNamespace(
            mapping=Mapping(world_size=2, rank=0, tp_size=1, pp_size=2),
            is_estimating_kv_cache=False,
            is_draft=False,
        )
        m1 = SimpleNamespace(
            mapping=Mapping(world_size=2, rank=1, tp_size=1, pp_size=2),
            is_estimating_kv_cache=False,
            is_draft=False,
        )
        with pytest.raises(MemoryError, match="host tier OOM on stage 0"):
            patched_alloc(m0, SimpleNamespace(), event_manager=None, cold_page_codec=None)
        with pytest.raises(RuntimeError, match="failed on another PP stage"):
            patched_alloc(m1, SimpleNamespace(), event_manager=None, cold_page_codec=None)
        assert votes_seen == stage_votes
        assert shutdown_calls == [1]
    finally:
        KVCacheManagerV2._allocate_cache_pools = orig_method
        KVCacheManagerV2._k31_pp_pool_align_patched = orig_patch_flag


@pytest.mark.cpu_only
def test_pp_request_broadcaster_hook_does_not_corrupt_non_adp_executors(monkeypatch):
    """After Kimi PP overlap hooks install, a non-Kimi or non-ADP PP2/TP2 executor sharing the
    same MPI worker pool (and cached Distributed.mapping) must keep full prompt broadcasts."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
        K31DeltaRequestBroadcaster,
    )
    from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

    # Simulate Distributed.get(mapping) retaining an earlier ADP mapping on a shared worker pool.
    cached_adp_dist = SimpleNamespace(
        rank=0,
        world_size=4,
        tp_size=2,
        pp_size=2,
        cp_size=1,
        pp_rank=0,
        has_pp=True,
        mapping=SimpleNamespace(enable_attention_dp=True),
    )

    # 1. Plain RequestBroadcaster (non-Kimi executor) must NEVER enable owner-only placeholders.
    plain_rb = RequestBroadcaster(cached_adp_dist, None, sync_clock=False, prompts_to_owners=False)
    assert plain_rb.prompts_to_owners is False
    assert getattr(plain_rb, "_k31_pp_prompts_to_owners", False) is False

    # 2. Sequential executors inside PyExecutor.__init__ context: Kimi ADP enables owner-only
    #    prompts (including with prefix-aware K31ConversationPrefixADPRouter whose
    #    `reads_prompt_tokens=True` is supported by `_install_pp_prefix_sync`), while a
    #    subsequent non-ADP executor sharing the same cached dist keeps full prompts.
    prefix_router = K31ConversationPrefixADPRouter.__new__(K31ConversationPrefixADPRouter)
    prefix_router.reads_prompt_tokens = True
    adp_exec = SimpleNamespace(
        enable_attention_dp=True,
        _disable_mpi=False,
        adp_router=prefix_router,
    )
    non_adp_exec = SimpleNamespace(
        enable_attention_dp=False,
        _disable_mpi=False,
        adp_router=SimpleNamespace(reads_prompt_tokens=False),
    )

    tok = pp_runtime._CURRENT_PY_EXECUTOR.set(adp_exec)
    try:
        kimi_adp_rb = K31DeltaRequestBroadcaster(
            cached_adp_dist, None, sync_clock=False, prompts_to_owners=False
        )
    finally:
        pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
    assert kimi_adp_rb._k31_pp_prompts_to_owners is True
    assert kimi_adp_rb.prompts_to_owners is True

    tok = pp_runtime._CURRENT_PY_EXECUTOR.set(non_adp_exec)
    try:
        kimi_non_adp_rb = K31DeltaRequestBroadcaster(
            cached_adp_dist, None, sync_clock=False, prompts_to_owners=False
        )
    finally:
        pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
    assert kimi_non_adp_rb._k31_pp_prompts_to_owners is False
    assert kimi_non_adp_rb.prompts_to_owners is False

    # 3. Generic KVCacheAwareADPRouter (which sorts unscheduled requests locally by prompt
    #    tokens) must NOT enable owner-only placeholders, even though its prefix-sync is patched.
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KVCacheAwareADPRouter

    generic_kv_router = KVCacheAwareADPRouter.__new__(KVCacheAwareADPRouter)
    generic_kv_router.reads_prompt_tokens = True
    generic_kv_exec = SimpleNamespace(
        enable_attention_dp=True,
        _disable_mpi=False,
        adp_router=generic_kv_router,
    )
    tok = pp_runtime._CURRENT_PY_EXECUTOR.set(generic_kv_exec)
    try:
        generic_kv_rb = K31DeltaRequestBroadcaster(
            cached_adp_dist, None, sync_clock=False, prompts_to_owners=False
        )
    finally:
        pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
    assert generic_kv_rb._k31_pp_prompts_to_owners is False
    assert generic_kv_rb.prompts_to_owners is False


@pytest.mark.cpu_only
def test_dspark_workers_accept_logits_refined_kwarg():
    """All three SM103 Kimi DSparkWorker overrides must accept `logits_refined: bool = False`."""
    import inspect

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling import (
        K31DSparkWorker as K31Mxfp4TepDSparkWorker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
        K31Nvfp4DepDSparkWorker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.ops.spec.dspark_worker import (
        K31DSparkWorker as K31Nvfp4TepDSparkWorker,
    )

    for cls in (K31Nvfp4DepDSparkWorker, K31Mxfp4TepDSparkWorker, K31Nvfp4TepDSparkWorker):
        sig = inspect.signature(cls._sample_block_draft_tokens)
        assert "logits_refined" in sig.parameters, f"{cls.__name__} missing logits_refined"
        assert sig.parameters["logits_refined"].default is False


@pytest.mark.cpu_only
def test_pp_first_chunk_downstream_follower_refusal_nominates_and_recovers(monkeypatch):
    """Persistent downstream PP follower refusal of an async first-chunk proposal must not clear
    `_stalled_schedules` forever: it must nominate a terminal failure within `_DEADLOCK_STALL_ITERS`,
    while transient downstream refusals that later pass the vote recover cleanly."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
        ScheduleAction,
        SchedulerOutput,
    )

    class _FakeReq:
        def __init__(self, rid):
            self.request_id = rid
            self.py_request_id = rid
            self.is_context_init_state = True
            self.is_first_context_chunk = True
            self.is_last_context_chunk = False
            self.py_served_prefix_end = 0
            self.is_dummy_request = False
            self.context_current_position = 0
            self.context_chunk_size = 64
            self.context_remaining_length = 128

    class _FakeVote:
        def Test(self):
            return True

        def Wait(self):
            return None

    class _FakeScheduler:
        _DEADLOCK_STALL_ITERS = 5

        def __init__(self):
            self.max_num_tokens = 256
            self.max_num_requests = 4
            self.kv_cache_manager = SimpleNamespace(
                mapping=SimpleNamespace(pp_size=2),
                index_mapper=None,
                kv_cache_map={},
                count_prefix_waits=lambda n: None,
            )
            self._prefix_wait_planner = None
            self._ctx_shortest_first = False
            self._ctx_starvation_iterations = None
            self._stalled_schedules = 0
            self._failed_requests = []
            self._k31_pp_votes = []
            self.released = []

        def is_request_in_schedulable_state(self, req):
            return True

        def _has_context_chunk_budget(self, budget):
            return budget.remaining_tokens > 0

        def _first_chunk_waits_for_budget(self, req, budget):
            return False

        def _starved_ctx_shares(self, starved, budget):
            return []

        def _try_schedule_context(self, req, budget, preempt_fn, cap):
            # Stage 0 locally reserves the first chunk on every proposal attempt.
            return ScheduleAction.SCHEDULED, 64, None

        def release_context_admission(self, req):
            self.released.append(req.request_id)

        def _detect_deadlock(self, requests, inflight, fresh, skipped, has_gen):
            if not fresh:
                self._stalled_schedules = 0
                return
            self._stalled_schedules += 1
            if self._stalled_schedules >= self._DEADLOCK_STALL_ITERS:
                self._failed_requests.append(fresh[0])
                self._stalled_schedules = 0

    def _inner_schedule(scheduler, current, inflight):
        scheduler._failed_requests = []
        if not current:
            scheduler._stalled_schedules = 0
        reserved = [r for r in current if getattr(r, "_k31_pp_reserved_chunk", None)]
        return SchedulerOutput(
            encoder_requests=[],
            context_requests=reserved,
            generation_requests=[],
            paused_requests=[],
            recompute_paused_requests=[],
            failed_requests=scheduler._failed_requests,
            fitting_disagg_gen_init_requests=[],
            num_fitting_requests=len(reserved),
        )

    # 1. Persistent downstream follower refusal: Stage 0 proposes on every pass, follower always
    #    refuses (flag=0), and Stage 0 must nominate terminal failure after _DEADLOCK_STALL_ITERS
    #    settled refusals (on pass _DEADLOCK_STALL_ITERS + 1).
    sched = _FakeScheduler()
    req = _FakeReq(42)
    nominated_pass = None
    for step in range(1, 20):
        pp_runtime._finish_pp_admissions(sched)
        proposals = []
        out = pp_runtime._schedule_pp_context(sched, [req], set(), _inner_schedule, proposals)
        if out.failed_requests:
            nominated_pass = step
            assert out.failed_requests == [req]
            # Nominated request must be withdrawn from proposals and released on the same pass.
            assert proposals == []
            break
        assert proposals == [req]
        # Follower refuses admission (positions=[0, 0] -> common=0, flag=0 refused).
        sched._k31_pp_votes.append(
            (_FakeVote(), np.array([0, 0], dtype=np.int64), [(req, (0, 64))])
        )
    assert nominated_pass == sched._DEADLOCK_STALL_ITERS + 1

    # 2. Transient follower refusal (2 refusals, 3rd vote passes): recovers and runs forward.
    sched2 = _FakeScheduler()
    req2 = _FakeReq(77)
    ran_forward = False
    for step in range(1, 10):
        pp_runtime._finish_pp_admissions(sched2)
        proposals = []
        out = pp_runtime._schedule_pp_context(sched2, [req2], set(), _inner_schedule, proposals)
        assert not out.failed_requests
        if out.context_requests == [req2]:
            ran_forward = True
            assert sched2._stalled_schedules == 0
            break
        assert proposals == [req2]
        vote_ok = 1 if step == 3 else 0
        sched2._k31_pp_votes.append(
            (_FakeVote(), np.array([0, vote_ok], dtype=np.int64), [(req2, (0, 64))])
        )
    assert ran_forward is True

    # 3. Delayed vote (Test() returns False once before settling as refused): the pending-only
    #    pass must preserve `_stalled_schedules` instead of clearing it, so persistent delayed
    #    refusal still nominates within a bounded number of passes.
    class _DelayedVote:
        def __init__(self, pending_polls=1):
            self.remaining = pending_polls

        def Test(self):
            if self.remaining > 0:
                self.remaining -= 1
                return False
            return True

        def Wait(self):
            self.remaining = 0

    sched3 = _FakeScheduler()
    req3 = _FakeReq(99)
    delayed_nominated = None
    for step in range(1, 30):
        pp_runtime._finish_pp_admissions(sched3)
        visible = [r for r in [req3] if not getattr(r, "_k31_pp_pending", False)]
        proposals = []
        out = pp_runtime._schedule_pp_context(sched3, visible, set(), _inner_schedule, proposals)
        if out.failed_requests:
            delayed_nominated = step
            assert out.failed_requests == [req3]
            assert proposals == []
            break
        if proposals:
            assert proposals == [req3]
            req3._k31_pp_pending = True
            sched3._k31_pp_votes.append(
                (_DelayedVote(1), np.array([0, 0], dtype=np.int64), [(req3, (0, 64))])
            )
    assert delayed_nominated is not None
    assert delayed_nominated <= 2 * sched3._DEADLOCK_STALL_ITERS + 2

    # 4. Two alternating fresh requests with overlapping delayed votes (one-chunk budget per pass):
    #    while Request A's vote settles as refused, Request B's vote is still in flight
    #    (has_held_claims=True). Settled refusals must still nominate within bounded passes,
    #    while allowing a later vote to pass recovers cleanly.
    sched4 = _FakeScheduler()
    sched4.max_num_tokens = 64
    req_a, req_b = _FakeReq(101), _FakeReq(102)
    two_req_nominated = None
    for step in range(1, 30):
        pp_runtime._finish_pp_admissions(sched4)
        visible = [r for r in (req_a, req_b) if not getattr(r, "_k31_pp_pending", False)]
        proposals = []
        out = pp_runtime._schedule_pp_context(sched4, visible, set(), _inner_schedule, proposals)
        if out.failed_requests:
            two_req_nominated = step
            break
        for p in proposals:
            p._k31_pp_pending = True
            sched4._k31_pp_votes.append(
                (_DelayedVote(1), np.array([0, 0], dtype=np.int64), [(p, (0, 64))])
            )
    assert two_req_nominated is not None
    assert two_req_nominated <= 2 * sched4._DEADLOCK_STALL_ITERS + 3

    # 5. Synchronous _agree_pp_context_reuse path: persistent whole-batch refusal nominates
    #    terminal failure on pass _DEADLOCK_STALL_ITERS without stalling forever.
    sched5 = _FakeScheduler()
    req_sync = _FakeReq(205)
    sync_nominated = None
    fake_dist = SimpleNamespace(
        pp_comm=None,
        pp_allgather=lambda x: ([x, [205]] if isinstance(x, list) else [x, False]),
    )
    for step in range(1, 15):
        batch = SimpleNamespace(
            context_requests=[req_sync],
            encoder_requests=[],
            generation_requests=[],
            failed_requests=[],
            _k31_reused_ctx=(205,),
            _k31_ctx_chunks={205: (0, 64, ())},
            _k31_admission_refused=(),
        )
        batch.reset_context_requests = lambda keep, b=batch: setattr(b, "context_requests", keep)
        pp_runtime._agree_pp_context_reuse(sched5, batch, fake_dist)
        if batch.failed_requests:
            sync_nominated = step
            assert batch.failed_requests == [req_sync]
            break
    assert sync_nominated == sched5._DEADLOCK_STALL_ITERS

    # 6. Follower deferred-reclaim hold in async vote: when a follower holds pages for an
    #    in-flight send (`positions[2*n] == 0`), refusals must NOT accumulate stalls or fail a
    #    healthy request; once the follower hold clears and the vote succeeds, the request runs.
    sched6 = _FakeScheduler()
    req_hold = _FakeReq(301)
    ran_after_hold = False
    for step in range(1, 20):
        pp_runtime._finish_pp_admissions(sched6)
        proposals = []
        out = pp_runtime._schedule_pp_context(sched6, [req_hold], set(), _inner_schedule, proposals)
        assert not out.failed_requests, f"prematurely failed during follower hold on pass {step}"
        if out.context_requests == [req_hold]:
            ran_after_hold = True
            break
        assert proposals == [req_hold]
        if step <= sched6._DEADLOCK_STALL_ITERS + 3:
            # Follower refuses with deferred_reclaim=True (trailing flag 0).
            pos_buf = np.array([0, 0, 0], dtype=np.int64)
        else:
            # Hold clears and vote succeeds.
            pos_buf = np.array([0, 1, 1], dtype=np.int64)
        sched6._k31_pp_votes.append((_FakeVote(), pos_buf, [(req_hold, (0, 64))]))
    assert ran_after_hold is True

    # 7. Non-chunked fallback (`_schedule_pp_fallback`): persistent follower refusal nominates
    #    within `_DEADLOCK_STALL_ITERS` passes (withdrawing the nominee from context_requests and
    #    releasing admission), while accepting on pass 3 recovers cleanly.
    def _nonchunked_schedule(scheduler, active, inflight):
        scheduler._failed_requests = []
        scheduler._stalled_schedules = 0
        return SchedulerOutput(
            encoder_requests=[],
            context_requests=list(active),
            generation_requests=[],
            paused_requests=[],
            recompute_paused_requests=[],
            failed_requests=scheduler._failed_requests,
            fitting_disagg_gen_init_requests=[],
            num_fitting_requests=len(active),
        )

    sched7 = _FakeScheduler()
    req_nc = _FakeReq(401)
    nc_nominated = None
    for step in range(1, 20):
        pp_runtime._finish_pp_admissions(sched7)
        out = pp_runtime._schedule_pp_fallback(sched7, [req_nc], set(), _nonchunked_schedule)
        if out.failed_requests:
            nc_nominated = step
            assert out.failed_requests == [req_nc]
            assert out.context_requests == []
            assert req_nc.request_id in sched7.released
            break
        assert out.context_requests == [req_nc]
        sched7._k31_pp_votes.append(
            (_FakeVote(), np.array([0, 0, 1], dtype=np.int64), [(req_nc, (0, 64))])
        )
    assert nc_nominated == sched7._DEADLOCK_STALL_ITERS + 1

    sched8 = _FakeScheduler()
    req_nc_ok = _FakeReq(402)
    nc_recovered = False
    for step in range(1, 10):
        pp_runtime._finish_pp_admissions(sched8)
        out = pp_runtime._schedule_pp_fallback(sched8, [req_nc_ok], set(), _nonchunked_schedule)
        assert not out.failed_requests
        if getattr(req_nc_ok, "_k31_pp_reserved_chunk", None) is not None:
            nc_recovered = True
            assert out.context_requests == [req_nc_ok]
            break
        vote_ok = 1 if step == 3 else 0
        sched8._k31_pp_votes.append(
            (_FakeVote(), np.array([0, vote_ok, 1], dtype=np.int64), [(req_nc_ok, (0, 64))])
        )
    assert nc_recovered is True


@pytest.mark.cpu_only
def test_pp_send_kv_async_excludes_nonfinite_logits_requests(monkeypatch):
    """`_k31_send_kv_async` must preserve #23582's filter excluding `py_nonfinite_logits=True`
    requests from `send_completed_context` while still forwarding all rows to connector saves."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    monkeypatch.setenv("TRTLLM_K31_PP_DEDUP_CTX_REAP", "1")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

    sent, saved = [], []
    fake_exec = SimpleNamespace(
        dist=SimpleNamespace(pp_size=2),
        disagg=SimpleNamespace(send_completed_context=lambda reqs: sent.append(list(reqs))),
        _save_kv_to_connector_async=lambda reqs: saved.append(list(reqs)),
    )
    healthy = SimpleNamespace(request_id=1, py_nonfinite_logits=False)
    failed = SimpleNamespace(request_id=2, py_nonfinite_logits=True)
    PyExecutor._send_kv_async(fake_exec, [healthy, failed])

    assert sent == [[healthy]]
    assert saved == [[healthy, failed]]


@pytest.mark.cpu_only
def test_pp_pre_allocation_remote_tier_error_syncs_before_pp_pool_alloc(monkeypatch):
    """When one PP stage fails remote-tier preparation (`remote_init_error`), `_lay_out_regions`
    must synchronize PP peers before the healthy stage enters `_allocate_cache_pools`'s PP vote."""
    from tensorrt_llm import _utils as utils_mod
    from tensorrt_llm._torch import distributed as dist_mod
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    orig_patch_flag = getattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False)
    orig_alloc = KVCacheManagerV2._allocate_cache_pools
    orig_report = KVCacheManagerV2._report_unstarted_donation
    orig_build = KVCacheManagerV2._build_manager_config
    orig_layout = KVCacheManagerV2._lay_out_regions
    try:
        alloc_calls = []

        def _fake_alloc(self, *args, **kwargs):
            alloc_calls.append(self.mapping.pp_rank)
            return SimpleNamespace(cache_tier_list=[0], shutdown=lambda: None)

        monkeypatch.setattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False, raising=False)
        monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", _fake_alloc)
        monkeypatch.setattr(KVCacheManagerV2, "_report_unstarted_donation", lambda self, err: None)
        monkeypatch.setattr(
            KVCacheManagerV2,
            "_build_manager_config",
            lambda self, kv_cfg, *, tokens_per_block, cache_tiers: SimpleNamespace(
                cache_tiers=cache_tiers
            ),
        )
        monkeypatch.setattr(KVCacheManagerV2, "_lay_out_regions", lambda self, cfg: cfg)
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        pre_votes = []
        stage_votes = [True, False]  # stage 0 failed remote tier, stage 1 healthy
        monkeypatch.setattr(utils_mod, "mpi_world_size", lambda: 2)
        monkeypatch.setattr(
            dist_mod.Distributed,
            "get",
            staticmethod(
                lambda m: SimpleNamespace(
                    rank=m.rank,
                    is_first_pp_rank=m.pp_rank == 0,
                    pp_allgather=lambda v: (pre_votes.append((m.pp_rank, v)) or stage_votes),
                )
            ),
        )
        m0 = SimpleNamespace(
            mapping=Mapping(world_size=2, rank=0, tp_size=1, pp_size=2),
            is_estimating_kv_cache=False,
            is_draft=False,
        )
        m1 = SimpleNamespace(
            mapping=Mapping(world_size=2, rank=1, tp_size=1, pp_size=2),
            is_estimating_kv_cache=False,
            is_draft=False,
        )

        # Stage 0 records remote_init_error via _report_unstarted_donation; both stages then
        # run _build_manager_config (donor-only or level remote_cache_config) and _lay_out_regions.
        remote_kv_cfg = SimpleNamespace(remote_cache_config=SimpleNamespace(donor=object()))
        KVCacheManagerV2._report_unstarted_donation(m0, RuntimeError("remote donor failed"))
        cfg0 = KVCacheManagerV2._build_manager_config(
            m0, remote_kv_cfg, tokens_per_block=64, cache_tiers=[]
        )
        cfg1 = KVCacheManagerV2._build_manager_config(
            m1, remote_kv_cfg, tokens_per_block=64, cache_tiers=[]
        )
        KVCacheManagerV2._lay_out_regions(m0, cfg0)
        KVCacheManagerV2._lay_out_regions(m1, cfg1)
        assert pre_votes == [(0, True), (1, False)]

        # Stage 0 skips _allocate_cache_pools (remote_init_error != None). Stage 1 enters
        # _allocate_cache_pools and must immediately abort WITHOUT calling another pp_allgather.
        with pytest.raises(RuntimeError, match="remote cache tier initialization failed"):
            KVCacheManagerV2._allocate_cache_pools(
                m1, SimpleNamespace(), event_manager=None, cold_page_codec=None
            )
        assert alloc_calls == []
        assert len(pre_votes) == 2
    finally:
        KVCacheManagerV2._allocate_cache_pools = orig_alloc
        KVCacheManagerV2._report_unstarted_donation = orig_report
        KVCacheManagerV2._build_manager_config = orig_build
        KVCacheManagerV2._lay_out_regions = orig_layout
        KVCacheManagerV2._k31_pp_pool_align_patched = orig_patch_flag


@pytest.mark.cpu_only
def test_pp_overlap_opt_out_honored_on_worker_reuse(monkeypatch):
    """After an overlap-enabled executor installs hooks, a subsequent executor on the same
    shared worker pool with `TRTLLM_K31_PP_PIPELINE_OVERLAP=0` must preserve `_ctx_need_pp_sync`."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )

    observed_sync_flags = []
    orig_patch_flag = getattr(KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False)
    orig_check = KvCacheTransceiverV2.check_context_transfer_status
    try:

        def _recording_check(self, at_least_request_num, mark_complete=False):
            observed_sync_flags.append(bool(self._ctx_need_pp_sync))
            return []

        monkeypatch.setattr(
            KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False, raising=False
        )
        monkeypatch.setattr(KvCacheTransceiverV2, "check_context_transfer_status", _recording_check)

        transceiver = SimpleNamespace(
            _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True),
            _ctx_need_pp_sync=True,
        )

        # Sequence 1: fresh disabled instance sees _ctx_need_pp_sync == True.
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        KvCacheTransceiverV2.check_context_transfer_status(transceiver, 0)

        # Sequence 2: enabled instance clears _ctx_need_pp_sync to False during poll.
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        KvCacheTransceiverV2.check_context_transfer_status(transceiver, 0)

        # Sequence 3: disabled instance reusing same worker pool sees _ctx_need_pp_sync == True.
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        KvCacheTransceiverV2.check_context_transfer_status(transceiver, 0)

        assert observed_sync_flags == [True, False, True]
    finally:
        KvCacheTransceiverV2.check_context_transfer_status = orig_check
        KvCacheTransceiverV2._k31_pp_async_reap_patched = orig_patch_flag
        pp_runtime._PP_RUNTIME_CFG["pipeline_overlap"] = True


@pytest.mark.cpu_only
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_sm103_nvfp4_dflash2_draft_config_preserves_trust_remote_code(
    monkeypatch, trust_remote_code
):
    """Both SM103 NVFP4 DEP and TEP `dflash2_draft_config` helpers must forward the operator's
    `trust_remote_code` setting (explicit False and True) to `ModelConfig.from_pretrained`."""
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling import (
        dflash2_draft_config as mxfp4_dep_draft_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__tep.modeling import (
        dflash2_draft_config as mxfp4_tep_draft_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
        dflash2_draft_config as dep_draft_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__tep.modeling import (
        dflash2_draft_config as tep_draft_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec import dflash2_draft_pages
    from tensorrt_llm.mapping import Mapping

    recorded = []

    def _fake_from_pretrained(checkpoint_dir, *, trust_remote_code=False, **kwargs):
        recorded.append((checkpoint_dir, trust_remote_code))
        return SimpleNamespace(
            pretrained_config=SimpleNamespace(
                dflash_config={"attention_mode": "mla"},
                layer_types=["sliding_attention"] * 5,
                sliding_window=2048,
                is_causal=True,
            ),
            quant_config=SimpleNamespace(kv_cache_quant_algo=None),
            extra_attrs={},
        )

    monkeypatch.setattr(
        ModelConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _fake_from_pretrained(*a, **kw)),
    )
    dflash2_draft_pages.dflash2_drafter_config.cache_clear()
    parent_cfg = SimpleNamespace(
        attn_backend="TRTLLM",
        moe_backend="MEGAMOE_CUTEDSL",
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        max_num_tokens=1024,
        moe_max_num_tokens=1024,
        max_seq_len=4096,
        quant_config=SimpleNamespace(kv_cache_quant_algo="FP8"),
        extra_attrs={"trust_remote_code": trust_remote_code},
    )
    spec_cfg = SimpleNamespace(
        speculative_model="/fake/drafter",
        moe_backend=None,
        spec_dec_mode=SimpleNamespace(is_dflash=lambda: True),
        _k31_trust_remote_code=trust_remote_code,
    )

    dep_draft_config(parent_cfg, spec_cfg)
    tep_draft_config(parent_cfg, spec_cfg)
    mxfp4_dep_draft_config(parent_cfg, spec_cfg)
    mxfp4_tep_draft_config(parent_cfg, spec_cfg)
    assert dflash2_draft_pages.dflash2_draft_window(spec_cfg) == 2048
    assert recorded == [("/fake/drafter", trust_remote_code)] * 5


@pytest.mark.cpu_only
def test_pp_follower_continuation_reaps_delayed_send_and_respects_sync_guard(monkeypatch):
    """Cover committed PP follower continuation chunks while a previous KV send completes:
    (1) immediate send completion on poll 1 (control), (2) completion on a later poll (poll 2),
    (3) completion on the final allowed poll (`pp_scheduler_max_retry_count`), (4) live send at
    budget exhaustion raising cleanly, (5) drained sends with persistent allocation failure, and
    (6) zero follower-only collectives when block reuse is disabled (native PP sync retained)."""
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    overlap_env_keys = (
        "TRTLLM_PP_MULTI_STREAM_SAMPLE",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
        "TLLM_PP_MPI_PROGRESS_INTERVAL_US",
        "TLLM_PP_MPI_PROGRESS_POLL_MS",
        "TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN",
    )
    saved_env = {k: os.environ.get(k) for k in overlap_env_keys}
    saved_cfg = dict(pp_runtime._PP_RUNTIME_CFG)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    try:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        def _run_continuation_case(
            *,
            complete_on_poll: int | None,
            max_retry: int = 4,
            num_sends: int = 1,
            fail_alloc_after_drain: bool = False,
            block_reuse_disabled_tx: bool = False,
        ):
            inflight = {
                99 + i: SimpleNamespace(is_context_only_request=True) for i in range(num_sends)
            }
            poll_count = 0
            timeout_checks = 0
            collective_calls = 0

            def _reap(at_least):
                nonlocal poll_count, collective_calls
                poll_count += 1
                if block_reuse_disabled_tx:
                    collective_calls += 1
                    raise AssertionError("follower must not invoke PP-synced reap_context_sends")
                if complete_on_poll is not None:
                    if num_sends > 1:
                        if inflight:
                            inflight.pop(next(iter(inflight)))
                    elif poll_count >= complete_on_poll:
                        inflight.clear()

            def _check_timeouts():
                nonlocal timeout_checks
                timeout_checks += 1

            tx = None
            if block_reuse_disabled_tx:
                tx = SimpleNamespace(
                    _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1),
                    _ctx_need_pp_sync=True,
                    _ctx_need_tp_sync=False,
                    _kv_cache_manager=SimpleNamespace(enable_block_reuse=False),
                    _agent_recovery=False,
                )

            pp_exec = SimpleNamespace(
                pp_scheduler_max_retry_count=max_retry,
                kv_cache_transceiver=tx,
                async_transfer_manager=SimpleNamespace(
                    has_any_inflight_requests=lambda: bool(inflight),
                    requests_in_transfer=lambda: dict(inflight),
                ),
                disagg=SimpleNamespace(
                    reap_context_sends=_reap,
                    check_transfer_timeouts=_check_timeouts,
                ),
            )

            req = SimpleNamespace(
                request_id=7,
                py_request_id=7,
                is_context_init_state=True,
                context_current_position=128,
                context_remaining_length=128,
                context_chunk_size=64,
                is_last_context_chunk=False,
                expect_snapshot_points=[],
            )
            sb = ScheduledRequests()
            sb.context_requests_chunking = [req]
            sb._k31_ctx_chunks = {7: (128, 64, (192,))}
            sb._k31_ctx_lookup_points = {}
            sb._k31_reused_ctx = ()  # continuation: absent from admissions

            alloc_calls = 0

            class _FollowerSched:
                def __init__(self):
                    self._sched_iter = 0
                    self._reuse_probes = {}
                    self._failed_requests = []
                    self.kv_cache_manager = SimpleNamespace(tokens_per_block=64)
                    self._k31_pp_forced_batch = (sb, [])
                    self._k31_pp_executor = pp_exec

                def _prepare_context_pair(self, r):
                    return True

                def _try_allocate_context(self, r, resize_tokens):
                    nonlocal alloc_calls
                    alloc_calls += 1
                    if inflight or fail_alloc_after_drain:
                        return False
                    return resize_tokens == 64

                def _free_kv_caches(self, r):
                    return None

                def _suspend_request(self, r):
                    return None

            sched = _FollowerSched()
            out = KVCacheV2Scheduler.schedule_request(sched, [req], set())
            return out, req, poll_count, timeout_checks, alloc_calls, collective_calls

        # 1. Control: send completes on poll 1.
        out1, req1, polls1, tc1, _, _ = _run_continuation_case(complete_on_poll=1)
        assert out1.context_requests == [req1]
        assert req1.context_current_position == 128
        assert req1.context_chunk_size == 64
        assert req1.expect_snapshot_points == [192]
        assert polls1 == 1 and tc1 == 1

        # 2. Delayed send completing on poll 2 succeeds cleanly.
        out2, req2, polls2, tc2, _, _ = _run_continuation_case(complete_on_poll=2)
        assert out2.context_requests == [req2]
        assert req2.context_current_position == 128
        assert req2.context_chunk_size == 64
        assert req2.expect_snapshot_points == [192]
        assert polls2 == 2 and tc2 == 2

        # 3. Delayed send completing on the final allowed poll (poll 4 of max_retry=4) succeeds.
        out3, req3, polls3, _, _, _ = _run_continuation_case(complete_on_poll=4, max_retry=4)
        assert out3.context_requests == [req3]
        assert req3.context_chunk_size == 64
        assert polls3 == 4

        # 4. 16th reclaim boundary: releasing 16 sends one per attempt retries allocation after
        #    the 16th reclaim and succeeds instead of raising early.
        out16, req16, polls16, _, _, _ = _run_continuation_case(
            complete_on_poll=1, max_retry=16, num_sends=16
        )
        assert out16.context_requests == [req16]
        assert polls16 == 16

        # 5. Configured max_retry=0 must perform zero polls (must not default to 10).
        zero_polls = []

        def _run_zero():
            inflight_z = {99: SimpleNamespace(is_context_only_request=True)}
            pp_exec_z = SimpleNamespace(
                pp_scheduler_max_retry_count=0,
                kv_cache_transceiver=None,
                async_transfer_manager=SimpleNamespace(
                    has_any_inflight_requests=lambda: True,
                    requests_in_transfer=lambda: dict(inflight_z),
                ),
                disagg=SimpleNamespace(
                    reap_context_sends=lambda n: zero_polls.append(n),
                    check_transfer_timeouts=lambda: None,
                ),
            )
            req_z = SimpleNamespace(
                request_id=8,
                py_request_id=8,
                is_context_init_state=True,
                context_current_position=64,
                context_remaining_length=64,
                context_chunk_size=64,
                is_last_context_chunk=False,
                expect_snapshot_points=[],
            )
            sb_z = ScheduledRequests()
            sb_z.context_requests_chunking = [req_z]
            sb_z._k31_ctx_chunks = {8: (64, 64, ())}
            sb_z._k31_ctx_lookup_points = {}
            sb_z._k31_reused_ctx = ()
            sched_z = SimpleNamespace(
                _sched_iter=0,
                _reuse_probes={},
                _failed_requests=[],
                kv_cache_manager=SimpleNamespace(tokens_per_block=64),
                _k31_pp_forced_batch=(sb_z, []),
                _k31_pp_executor=pp_exec_z,
                _prepare_context_pair=lambda r: True,
                _try_allocate_context=lambda r, t: False,
                _free_kv_caches=lambda r: None,
                _suspend_request=lambda r: None,
            )
            KVCacheV2Scheduler.schedule_request(sched_z, [req_z], set())

        with pytest.raises(RuntimeError, match="failed to allocate"):
            _run_zero()
        assert zero_polls == []

        # 6. Live send still in flight after retry budget exhaustion raises cleanly.
        with pytest.raises(RuntimeError, match="failed to allocate"):
            _run_continuation_case(complete_on_poll=None, max_retry=3)

        # 7. Send drains on poll 1, but allocation still fails: raises without endless spin.
        with pytest.raises(RuntimeError, match="failed to allocate"):
            _run_continuation_case(complete_on_poll=1, max_retry=3, fail_alloc_after_drain=True)

        # 8. With block reuse disabled, `_k31_ctx_reap_bypasses_pp_sync` retains native PP sync
        #    and follower reclaim never enters a unilateral PP-synced `reap_context_sends(1)`.
        #    With `DisaggPPTerminationHandler` installed, follower-local reaping is also suppressed
        #    because releasing a transfer defers page free to the cross-PP termination ring.
        tx_no_reuse = SimpleNamespace(
            _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1),
            _ctx_need_pp_sync=True,
            _kv_cache_manager=SimpleNamespace(enable_block_reuse=False),
            _agent_recovery=False,
        )
        assert pp_runtime._k31_ctx_reap_bypasses_pp_sync(tx_no_reuse) is False
        tx_with_reuse = SimpleNamespace(
            _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1),
            _ctx_need_pp_sync=True,
            _kv_cache_manager=SimpleNamespace(enable_block_reuse=True),
            _agent_recovery=False,
        )
        assert pp_runtime._k31_ctx_reap_bypasses_pp_sync(tx_with_reuse) is True
        assert (
            pp_runtime._can_reap_context_sends_locally(
                SimpleNamespace(
                    kv_cache_transceiver=tx_with_reuse,
                    _disagg_pp_termination_handler=object(),
                )
            )
            is False
        )
        with pytest.raises(RuntimeError, match="failed to allocate"):
            _run_continuation_case(complete_on_poll=1, block_reuse_disabled_tx=True)
        assert getattr(KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False)
    finally:
        pp_runtime._PP_RUNTIME_CFG.clear()
        pp_runtime._PP_RUNTIME_CFG.update(saved_cfg)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.cpu_only
def test_pp_agent_recovery_preserves_group_agreement_and_reopens_admission(monkeypatch):
    """Verify PP direct-UCX agent recovery preserves group-wide `can_admit_ctx_requests`
    agreement across both:
    (1) native PP-sync fallback (when no isolated health comm is installed): immediate poll-1
        group agreement across `_ctx_consensus_outcome` and `prepare_context_schedulable`, then
        clean transition back to admitting requests on all stages once recovered; and
    (2) pipelined non-blocking `Iallreduce(MIN)` health ring (production PP4 path with isolated
        `_k31_pp_health_comm`): zero blocking `pp_allgather` on healthy polls, strictly unanimous
        readiness on every poll during outage and recovery, and clean promotion + re-admission."""
    import datetime
    import threading

    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        DisaggTransferCoordinator,
    )
    from tensorrt_llm._torch.disaggregation.transceiver import (
        DisaggScheduleStyle,
        KvCacheTransceiverV2,
        SessionStatus,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    overlap_env_keys = (
        "TRTLLM_PP_MULTI_STREAM_SAMPLE",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
        "TLLM_PP_MPI_PROGRESS_INTERVAL_US",
        "TLLM_PP_MPI_PROGRESS_POLL_MS",
        "TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN",
    )
    saved_env = {k: os.environ.get(k) for k in overlap_env_keys}
    saved_cfg = dict(pp_runtime._PP_RUNTIME_CFG)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    try:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        class _BarrierAllgather:
            def __init__(self, n_ranks: int):
                self._n = n_ranks
                self._barrier = threading.Barrier(n_ranks, timeout=10.0)
                self._slots = [None] * n_ranks
                self.participation = [0] * n_ranks

            def gather(self, rank: int, val):
                self.participation[rank] += 1
                self._slots[rank] = val
                self._barrier.wait()
                out = list(self._slots)
                self._barrier.wait()
                return out

        def _make_stage(
            rank: int,
            ag: _BarrierAllgather,
            agent_ready_box: list[bool],
            health_comm=None,
            *,
            ever_had_send: bool = True,
        ):
            tx = object.__new__(KvCacheTransceiverV2)
            sweeps: list[int] = []
            dist = SimpleNamespace(
                rank=rank,
                world_size=2,
                pp_rank=rank,
                pp_size=2,
                tp_size=1,
                cp_size=1,
                tp_allgather=lambda x: [x],
                pp_allgather=lambda x, r=rank: ag.gather(r, x),
            )
            tx.__dict__.update(
                _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1, tp_size=1),
                _dist=dist,
                _kv_cache_manager=SimpleNamespace(enable_block_reuse=True),
                _transfer_worker=SimpleNamespace(
                    agent_available=True,
                    sweep_stale_req_infos=lambda: sweeps.append(1),
                    has_all_peer_req_infos_for_send=lambda rid: True,
                ),
                _agent_recovery=True,
                _ctx_need_tp_sync=False,
                _ctx_need_pp_sync=True,
                _gen_need_sync=True,
                _gen_allgather=lambda x, r=rank: ag.gather(r, x),
                _gen_idle_poll_skip=False,
                _gen_idle_agreed=False,
                _gen_idle_probe=False,
                _ever_had_send_session=ever_had_send,
                _ever_had_recv_session=False,
                _send_sessions={},
                _send_reqs={},
                _recv_sessions={},
                _recv_reqs={},
                _gen_deferred_receives=0,
                _pending_rank_info_admissions=None,
                _rank_info_start_failures=None,
                _cancelled_gen_receives=set(),
                _wait_reqs={},
                _sender_future_timeout_ms=10,
                kv_transfer_timeout_ms=10_000,
                _ctx_agent_ready=True,
                _gen_agent_ready=True,
                _k31_pp_health_comm=health_comm,
                _k31_pp_health_ring=([None] * 4 if health_comm is not None else None),
                _k31_pp_health_iter=0,
                _k31_pp_teardown_local=False,
                _k31_pp_local_failed_rids={},
                _local_agent_ready=lambda box=agent_ready_box: box[0],
                _validate_bridge_req=lambda req: True,
                _test_sweeps=sweeps,
            )
            coord = object.__new__(DisaggTransferCoordinator)
            coord.__dict__.update(_transceiver=tx)
            return tx, coord

        def _make_ctx_first_req(rid: int):
            return SimpleNamespace(
                py_request_id=rid,
                request_id=rid,
                is_context_only_request=True,
                py_disaggregated_params=SimpleNamespace(
                    disagg_request_id=rid,
                    schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                ),
                state=LlmRequestState.CONTEXT_INIT,
            )

        def _run_both(fn0, fn1):
            errors = []
            results = [None, None]

            def _wrap(idx, fn):
                try:
                    results[idx] = fn()
                except BaseException as exc:
                    errors.append((idx, exc))

            t0 = threading.Thread(target=_wrap, args=(0, fn0))
            t1 = threading.Thread(target=_wrap, args=(1, fn1))
            t0.start()
            t1.start()
            t0.join(timeout=12.0)
            t1.join(timeout=12.0)
            assert not t0.is_alive() and not t1.is_alive(), "PP collective deadlocked"
            assert not errors, f"Stage errors: {errors}"
            return results

        # Part 1: Native PP-sync recovery fallback (no isolated health comm).
        ag1 = _BarrierAllgather(2)
        ready0, ready1 = [True], [False]
        tx0, c0 = _make_stage(0, ag1, ready0, health_comm=None)
        tx1, c1 = _make_stage(1, ag1, ready1, health_comm=None)

        _run_both(
            lambda: tx0.check_context_transfer_status(0),
            lambda: tx1.check_context_transfer_status(0),
        )
        assert tx0.can_admit_ctx_requests is False
        assert tx1.can_admit_ctx_requests is False
        _run_both(
            lambda: tx0.check_gen_transfer_status(0),
            lambda: tx1.check_gen_transfer_status(0),
        )
        assert tx0.can_admit_gen_requests is False
        assert tx1.can_admit_gen_requests is False

        pre_part = list(ag1.participation)
        r0_a, r1_a = _make_ctx_first_req(501), _make_ctx_first_req(501)
        _run_both(
            lambda: c0.prepare_context_schedulable([r0_a]),
            lambda: c1.prepare_context_schedulable([r1_a]),
        )
        assert [ag1.participation[i] - pre_part[i] for i in range(2)] == [1, 1]
        assert r0_a.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
        assert r1_a.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER

        ready1[0] = True
        _run_both(
            lambda: tx0.check_context_transfer_status(0),
            lambda: tx1.check_context_transfer_status(0),
        )
        assert tx0.can_admit_ctx_requests is True
        assert tx1.can_admit_ctx_requests is True

        r0_b, r1_b = _make_ctx_first_req(502), _make_ctx_first_req(502)
        _run_both(
            lambda: c0.prepare_context_schedulable([r0_b]),
            lambda: c1.prepare_context_schedulable([r1_b]),
        )
        assert r0_a.state == LlmRequestState.CONTEXT_INIT
        assert r1_a.state == LlmRequestState.CONTEXT_INIT
        assert r0_b.state == LlmRequestState.CONTEXT_INIT
        assert r1_b.state == LlmRequestState.CONTEXT_INIT
        assert tx0._wait_reqs == {} and tx1._wait_reqs == {}

        # Part 2: Production pipelined 2-bit health-ring path (isolated `_k31_pp_health_comm`).
        class _FakeIallreduceComm:
            def __init__(self, n_ranks: int):
                self._n = n_ranks
                self._lock = threading.Lock()
                self._pending: dict[int, list] = {}
                self._rank_seq = [0] * n_ranks
                self.waited_seqs: list[list[int]] = [[] for _ in range(n_ranks)]
                self.freed = [False] * n_ranks

            def make_rank_view(self, rank: int):
                comm = self

                class _Req:
                    def __init__(self, seq: int, ev: threading.Event):
                        self._seq = seq
                        self._ev = ev

                    def Wait(self):
                        assert self._ev.wait(timeout=10.0), "health Iallreduce timed out"
                        comm.waited_seqs[rank].append(self._seq)

                class _View:
                    def Iallreduce(self, sendbuf, recvbuf, op=None):
                        with comm._lock:
                            seq = comm._rank_seq[rank]
                            comm._rank_seq[rank] = seq + 1
                            entry = comm._pending.setdefault(seq, [[], threading.Event()])
                            entry[0].append(recvbuf)
                            if len(entry[0]) == comm._n:
                                agreed = np.minimum.reduce(entry[0])
                                for b in entry[0]:
                                    b[:] = agreed
                                entry[1].set()
                            return _Req(seq, entry[1])

                    def Free(self):
                        comm.freed[rank] = True

                return _View()

        ag2 = _BarrierAllgather(2)
        hcomm = _FakeIallreduceComm(2)
        p_ready0, p_ready1 = [True], [True]
        ptx0, pc0 = _make_stage(
            0, ag2, p_ready0, health_comm=hcomm.make_rank_view(0), ever_had_send=False
        )
        ptx1, pc1 = _make_stage(
            1, ag2, p_ready1, health_comm=hcomm.make_rank_view(1), ever_had_send=False
        )

        # Never-sent poll preserves stale-peer-info sweep with zero blocking pp_allgather calls.
        _run_both(
            lambda: ptx0.check_context_transfer_status(0),
            lambda: ptx1.check_context_transfer_status(0),
        )
        assert len(ptx0._test_sweeps) == 1 and len(ptx1._test_sweeps) == 1
        assert ag2.participation == [0, 0]

        ptx0._ever_had_send_session = True
        ptx1._ever_had_send_session = True
        for _ in range(5):
            _run_both(
                lambda: ptx0.check_context_transfer_status(0),
                lambda: ptx1.check_context_transfer_status(0),
            )
            _run_both(
                lambda: ptx0.check_gen_transfer_status(0),
                lambda: ptx1.check_gen_transfer_status(0),
            )
            assert ptx0.can_admit_ctx_requests is True and ptx1.can_admit_ctx_requests is True
            assert ptx0.can_admit_gen_requests is True and ptx1.can_admit_gen_requests is True
        assert ag2.participation == [0, 0]

        # Open send 777 on BOTH stages while Stage 1's agent fails: Stage 1 records 777 via
        # `_failure_intents`, the 4-slot health ring delivers the fault unanimously, Stage 0
        # cancels 777 too (no stranded session), and both stages agree on `can_admit_ctx_requests == False`.
        # A brand-new healthy request 888 opened after Stage 1 recovers must NOT be cancelled by
        # a delayed readiness bit.
        cancelled_on_s0: list[set[int]] = []
        ptx0._send_sessions[777] = SimpleNamespace(
            status=SessionStatus.TRANSFERRING,
            is_completed=lambda: False,
            has_failed=lambda: False,
            has_transferring_tasks=lambda: True,
            wait_complete=lambda blocking=False: None,
            close=lambda: True,
        )
        ptx1._send_sessions[777] = SimpleNamespace(
            status=SessionStatus.TRANSFERRING,
            is_completed=lambda: False,
            has_failed=lambda: False,
            has_transferring_tasks=lambda: True,
            wait_complete=lambda blocking=False: None,
            close=lambda: True,
        )
        ptx0._cancel_failed_transfers = lambda sessions, rids: cancelled_on_s0.append(set(rids))
        ptx1._cancel_failed_transfers = lambda sessions, rids: None
        p_ready1[0] = False
        for _ in range(5):
            _run_both(
                lambda: ptx0.check_context_transfer_status(0),
                lambda: ptx1.check_context_transfer_status(0),
            )
            assert ptx0.can_admit_ctx_requests == ptx1.can_admit_ctx_requests
            assert ptx0.can_admit_gen_requests == ptx1.can_admit_gen_requests
        assert ptx0.can_admit_ctx_requests is False and ptx1.can_admit_ctx_requests is False
        assert ptx0.can_admit_gen_requests is False and ptx1.can_admit_gen_requests is False
        assert any(777 in rids for rids in cancelled_on_s0)
        ptx0._send_sessions.clear()
        ptx1._send_sessions.clear()

        pre_part2 = list(ag2.participation)
        pr0, pr1 = _make_ctx_first_req(601), _make_ctx_first_req(601)
        _run_both(
            lambda: pc0.prepare_context_schedulable([pr0]),
            lambda: pc1.prepare_context_schedulable([pr1]),
        )
        assert [ag2.participation[i] - pre_part2[i] for i in range(2)] == [1, 1]
        assert pr0.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
        assert pr1.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER

        # Stage 1 recovers -> ring unanimously transitions both stages back to True and admits.
        p_ready1[0] = True
        for _ in range(5):
            _run_both(
                lambda: ptx0.check_context_transfer_status(0),
                lambda: ptx1.check_context_transfer_status(0),
            )
            assert ptx0.can_admit_ctx_requests == ptx1.can_admit_ctx_requests
        assert ptx0.can_admit_ctx_requests is True and ptx1.can_admit_ctx_requests is True
        assert ptx0.can_admit_gen_requests is True and ptx1.can_admit_gen_requests is True

        # A 1-poll outage with zero open sends followed by a healthy send 888 opened after recovery
        # must NOT cancel 888 when the delayed outage bit arrives.
        cancelled_on_s0.clear()
        p_ready1[0] = False
        _run_both(
            lambda: ptx0.check_context_transfer_status(0),
            lambda: ptx1.check_context_transfer_status(0),
        )
        p_ready1[0] = True
        ptx0._send_sessions[888] = SimpleNamespace(
            status=SessionStatus.TRANSFERRING,
            is_completed=lambda: False,
            has_failed=lambda: False,
            has_transferring_tasks=lambda: True,
            wait_complete=lambda blocking=False: None,
            close=lambda: True,
        )
        for _ in range(5):
            _run_both(
                lambda: ptx0.check_context_transfer_status(0),
                lambda: ptx1.check_context_transfer_status(0),
            )
        assert not any(888 in rids for rids in cancelled_on_s0)
        ptx0._send_sessions.clear()
        # Drain ring back to healthy True before admission check.
        for _ in range(4):
            _run_both(
                lambda: ptx0.check_context_transfer_status(0),
                lambda: ptx1.check_context_transfer_status(0),
            )
        assert ptx0.can_admit_ctx_requests is True and ptx1.can_admit_ctx_requests is True

        pr0_new, pr1_new = _make_ctx_first_req(602), _make_ctx_first_req(602)
        _run_both(
            lambda: pc0.prepare_context_schedulable([pr0_new]),
            lambda: pc1.prepare_context_schedulable([pr1_new]),
        )
        assert pr0.state == LlmRequestState.CONTEXT_INIT
        assert pr1.state == LlmRequestState.CONTEXT_INIT
        assert pr0_new.state == LlmRequestState.CONTEXT_INIT
        assert pr1_new.state == LlmRequestState.CONTEXT_INIT
        assert ptx0._wait_reqs == {} and ptx1._wait_reqs == {}

        # Blocking drain (`at_least_request_num=None`) still drains a session that remains open
        # on Stage 1 after Stage 0 already retired it locally.
        from tensorrt_llm._torch.disaggregation.transceiver import WaitResult

        drained_s1 = []

        class _DoneSession:
            status = SessionStatus.TRANSFERRED
            disagg_request_id = 909
            _enforce_physical_ownership = False

            def is_completed(self):
                return True

            def has_failed(self):
                return False

            def has_transferring_tasks(self):
                return False

            def wait_complete(self, blocking=False):
                return WaitResult.COMPLETED

            def close(self):
                drained_s1.append(909)
                return True

        ptx1._send_sessions[909] = _DoneSession()
        ptx1._send_reqs[909] = SimpleNamespace(py_request_id=909)
        drain_out = _run_both(
            lambda: ptx0.check_context_transfer_status(None),
            lambda: ptx1.check_context_transfer_status(None),
        )
        assert drain_out[1].completed_request_ids == [909]
        assert 909 not in ptx1._send_sessions and drained_s1 == [909]

        # Stage-5 teardown boundary & serialized FIFO drain + communicator Free().
        ptx0._k31_pp_teardown_local = True
        ptx1._k31_pp_teardown_local = True
        pre_iter = (ptx0._k31_pp_health_iter, ptx1._k31_pp_health_iter)
        ptx1.check_context_transfer_status(0)
        assert (ptx0._k31_pp_health_iter, ptx1._k31_pp_health_iter) == pre_iter
        _run_both(
            lambda: pp_runtime._drain_and_free_pp_health_ring(ptx0),
            lambda: pp_runtime._drain_and_free_pp_health_ring(ptx1),
        )
        assert hcomm.freed == [True, True]
        assert ptx0._k31_pp_health_comm is None and ptx1._k31_pp_health_comm is None
        assert hcomm.waited_seqs[0] == list(range(hcomm._rank_seq[0]))
        assert hcomm.waited_seqs[1] == list(range(hcomm._rank_seq[1]))

        # Part 3: Startup `Dup()` failure on one stage falls back unanimously on ALL stages
        # without calling collective `Free()` unilaterally on the surviving rank.
        ag3 = _BarrierAllgather(2)
        dup_freed: list[int] = []

        class _GoodDupComm:
            def Free(self):
                dup_freed.append(1)

        orig_init = KvCacheTransceiverV2.__init__
        saved_tx_prep = KvCacheTransceiverV2.prepare_shutdown
        saved_tx_shut = KvCacheTransceiverV2._shutdown_once
        try:

            def _stub_base_init(self, dist, pp_comm_obj):
                self._mapping = SimpleNamespace(
                    pp_size=2, enable_attention_dp=True, cp_size=1, tp_size=1
                )
                self._dist = dist
                self._kv_cache_manager = SimpleNamespace(enable_block_reuse=True)
                self._agent_recovery = True
                self._ctx_need_pp_sync = True

            KvCacheTransceiverV2._k31_pp_health_comm_patched = False
            KvCacheTransceiverV2.__init__ = _stub_base_init
            pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
            d0 = SimpleNamespace(
                pp_comm=SimpleNamespace(Dup=lambda: _GoodDupComm()),
                pp_allgather=lambda x: ag3.gather(0, x),
            )
            d1 = SimpleNamespace(
                pp_comm=SimpleNamespace(
                    Dup=lambda: (_ for _ in ()).throw(RuntimeError("dup failed"))
                ),
                pp_allgather=lambda x: ag3.gather(1, x),
            )
            insts = _run_both(
                lambda: KvCacheTransceiverV2(d0, None),
                lambda: KvCacheTransceiverV2(d1, None),
            )
            assert insts[0]._k31_pp_health_comm is None
            assert insts[1]._k31_pp_health_comm is None
            assert dup_freed == []
        finally:
            KvCacheTransceiverV2.__init__ = orig_init
            KvCacheTransceiverV2.prepare_shutdown = saved_tx_prep
            KvCacheTransceiverV2._shutdown_once = saved_tx_shut
            KvCacheTransceiverV2._k31_pp_health_comm_patched = True

        # Part 4: Real idle wakeup method `_idle_kv_transfer_poll_timeout` wakes while
        # `_disagg_pp_termination_handler._pending_termination` is non-empty.
        assert getattr(PyExecutor, "_k31_pp_idle_wait_patched", False)
        fake_exec = SimpleNamespace(
            kv_cache_transceiver=SimpleNamespace(
                has_pending_agent_recovery=False, kv_transfer_poll_interval_ms=250
            ),
            async_transfer_manager=SimpleNamespace(has_any_inflight_requests=lambda: False),
            _disagg_pp_termination_handler=SimpleNamespace(_pending_termination={42: object()}),
            dist=SimpleNamespace(pp_size=4, tp_size=1),
            enable_attention_dp=True,
        )
        assert PyExecutor._idle_kv_transfer_poll_timeout(fake_exec) == datetime.timedelta(
            milliseconds=250
        )
        fake_exec._disagg_pp_termination_handler._pending_termination.clear()
        assert PyExecutor._idle_kv_transfer_poll_timeout(fake_exec) is None
        fake_exec.kv_cache_transceiver = None
        fake_exec._disagg_pp_termination_handler._pending_termination[42] = object()
        assert PyExecutor._idle_kv_transfer_poll_timeout(fake_exec) is None
    finally:
        pp_runtime._PP_RUNTIME_CFG.clear()
        pp_runtime._PP_RUNTIME_CFG.update(saved_cfg)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.cpu_only
def test_pp_follower_continuation_reclaims_pending_rejected_claim_both_orders(monkeypatch):
    """Cover both local completion orders when Stage 0 settles a rejected first-chunk claim A,
    releases its page, and schedules continuation B on that page while A is absent from
    ``forced_chunks``, plus Stage-0-only rejected-ID tracking and an accepted-A control."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
        ScheduledRequests,
        SerializableSchedulerOutput,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    saved_cfg = dict(pp_runtime._PP_RUNTIME_CFG)
    env_keys = (
        "TRTLLM_DISAGG_ROLE",
        "TRTLLM_K31_PP_PIPELINE_OVERLAP",
        "TRTLLM_K31_PP_AGREE_REUSE",
        "TRTLLM_PP_MULTI_STREAM_SAMPLE",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
        "TLLM_PP_MPI_PROGRESS_INTERVAL_US",
        "TLLM_PP_MPI_PROGRESS_POLL_MS",
        "TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")
    try:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        class _Vote:
            def __init__(self, ready: bool):
                self.ready = ready
                self.waited = 0

            def Test(self):
                return self.ready

            def Wait(self):
                self.waited += 1
                self.ready = True

        def _run_case(*, local_test_ready: bool, claim_rejected: bool, piggyback_settled: bool):
            free_pages = [0]
            released: list[int] = []
            alloc_attempts = [0]
            req_a = SimpleNamespace(
                request_id=10,
                py_request_id=10,
                context_current_position=0,
                context_chunk_size=64,
                context_remaining_length=128,
                is_context_init_state=True,
                is_first_context_chunk=True,
                is_last_context_chunk=False,
                _k31_pp_pending=True,
            )
            req_b = SimpleNamespace(
                request_id=20,
                py_request_id=20,
                context_current_position=64,
                context_chunk_size=64,
                context_remaining_length=128,
                is_context_init_state=True,
                is_first_context_chunk=False,
                is_last_context_chunk=False,
                draft_tokens=[],
                py_draft_tokens=None,
            )

            def _release_admission(req):
                released.append(req.request_id)
                free_pages[0] += 1

            def _alloc_ctx(_req, _tokens):
                alloc_attempts[0] += 1
                if free_pages[0] > 0:
                    free_pages[0] -= 1
                    return True
                return False

            pos_buf = np.array([0, 0 if claim_rejected else 1, 1], dtype=np.int64)
            vote = _Vote(ready=local_test_ready)
            batch = SimpleNamespace(
                context_requests=[req_b],
                generation_requests=[],
                encoder_requests=[],
                _k31_ctx_chunks={20: (64, 64, ())},
                _k31_ctx_lookup_points={},
                _k31_pp_proposals=(),
                _k31_reused_ctx=(),
            )
            if piggyback_settled and claim_rejected:
                batch._k31_pp_settled_rejected_ids = (10,)

            sched = SimpleNamespace(
                _k31_pp_forced_batch=(batch, []),
                _k31_pp_votes=[(vote, pos_buf, [(req_a, (0, 64, ()))])],
                _k31_pp_executor=None,
                _sched_iter=0,
                _reuse_probes={},
                _failed_requests=[],
                kv_cache_manager=SimpleNamespace(is_request_active=lambda _rid: False),
                release_context_admission=_release_admission,
                _prepare_context_pair=lambda _req: True,
                _try_allocate_context=_alloc_ctx,
                _suspend_request=lambda _req: None,
            )
            return (
                KVCacheV2Scheduler.schedule_request(sched, [req_a, req_b], set()),
                vote,
                released,
                req_a,
                sched,
                alloc_attempts[0],
            )

        # 1. Local vote already completed before schedule_request: A releases immediately, B runs
        #    on the first allocation attempt, and follower does NOT accumulate rejected IDs.
        out1, vote1, rel1, req_a1, sched1, tries1 = _run_case(
            local_test_ready=True, claim_rejected=True, piggyback_settled=False
        )
        assert [r.request_id for r in out1.context_requests] == [20]
        assert (
            rel1 == [10] and vote1.waited == 0 and tries1 == 1 and req_a1._k31_pp_pending is False
        )
        assert not getattr(sched1, "_k31_pp_recently_rejected_ids", None)

        # 2. Local vote still pending (`Test() == False`), Stage 0 piggybacked rejected ID 10:
        #    follower waits for claim A up front before B allocates (strictly 1 alloc attempt).
        out2, vote2, rel2, req_a2, sched2, tries2 = _run_case(
            local_test_ready=False, claim_rejected=True, piggyback_settled=True
        )
        assert [r.request_id for r in out2.context_requests] == [20]
        assert (
            rel2 == [10] and vote2.waited == 1 and tries2 == 1 and req_a2._k31_pp_pending is False
        )
        assert not getattr(sched2, "_k31_pp_recently_rejected_ids", None)

        # 3. Local vote still pending (`Test() == False`) without piggybacked ID:
        #    OOM fallback `_try_reclaim_for_follower` settles pending votes and B succeeds on retry.
        out3, vote3, rel3, req_a3, sched3, tries3 = _run_case(
            local_test_ready=False, claim_rejected=True, piggyback_settled=False
        )
        assert [r.request_id for r in out3.context_requests] == [20]
        assert (
            rel3 == [10] and vote3.waited == 1 and tries3 == 2 and req_a3._k31_pp_pending is False
        )
        assert not getattr(sched3, "_k31_pp_recently_rejected_ids", None)

        # 4. Accepted-A control: settling pending accepted A preserves A's reservation (0 pages
        #    released) and B still raises OOM rather than spinning infinitely.
        with pytest.raises(RuntimeError, match="PP downstream follower failed to allocate"):
            _run_case(local_test_ready=False, claim_rejected=False, piggyback_settled=False)

        # 5. Stage 0 records rejected IDs when `record_rejected=True`, serializes them onto
        #    `SerializableSchedulerOutput` (even on an empty schedule), clears the set, and
        #    `to_scheduler_result` restores `_k31_pp_settled_rejected_ids` on the follower.
        req_s0 = SimpleNamespace(
            request_id=30,
            context_current_position=0,
            is_context_init_state=True,
            _k31_pp_pending=True,
        )
        s0_sched = SimpleNamespace(
            _k31_pp_votes=[
                (_Vote(True), np.array([0, 0, 1], dtype=np.int64), [(req_s0, (0, 64, ()))])
            ],
            release_context_admission=lambda _r: None,
        )
        assert pp_runtime._finish_pp_admissions(s0_sched, record_rejected=True) == 1
        assert s0_sched._k31_pp_recently_rejected_ids == {30}
        tok_sched = pp_runtime._PP_ADMISSION_SCHEDULER.set(s0_sched)
        try:
            empty_sched = ScheduledRequests()
            serialized = SerializableSchedulerOutput.from_scheduler_result(empty_sched, [], 0)
        finally:
            pp_runtime._PP_ADMISSION_SCHEDULER.reset(tok_sched)
        assert serialized._k31_pp_settled_rejected_ids == (30,)
        assert s0_sched._k31_pp_recently_rejected_ids == set()
        rebuilt, _, _ = serialized.to_scheduler_result([])
        assert rebuilt._k31_pp_settled_rejected_ids == (30,)
    finally:
        pp_runtime._PP_RUNTIME_CFG.clear()
        pp_runtime._PP_RUNTIME_CFG.update(saved_cfg)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.cpu_only
def test_pp_post_poll_ctx_first_arrival_defers_across_8slot_outage_and_recovers(monkeypatch):
    """With the production 8-slot health ring pre-warmed healthy, a new context-first request
    arriving right after a single poll observes a fenced follower agent (while the ring still
    publishes ``can_admit_ctx_requests=True``) must be deferred before any forward/send without
    charging stalls or mutating reuse caps, held quietly once the ring delivers ``False``, and
    admitted cleanly for service once recovery completes (both async and sync admission paths)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from mpi4py import MPI

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    saved_cfg = dict(pp_runtime._PP_RUNTIME_CFG)
    env_keys = (
        "TRTLLM_DISAGG_ROLE",
        "TRTLLM_K31_PP_PIPELINE_OVERLAP",
        "TRTLLM_K31_PP_AGREE_REUSE",
        "TRTLLM_PP_MULTI_STREAM_SAMPLE",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
        "TLLM_PP_MPI_PROGRESS_INTERVAL_US",
        "TLLM_PP_MPI_PROGRESS_POLL_MS",
        "TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")
    try:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        class _AsyncMinComm:
            def __init__(self, n_ranks: int):
                self._n = n_ranks
                self._lock = threading.Lock()
                self._slots: dict[int, list] = {}
                self._seq = [0] * n_ranks

            def make_view(self, rank: int):
                parent = self

                class _View:
                    def Iallreduce(self, _in, buf, op):
                        assert op == MPI.MIN
                        done = threading.Event()
                        with parent._lock:
                            seq = parent._seq[rank]
                            parent._seq[rank] += 1
                            entry = parent._slots.setdefault(seq, [])
                            entry.append((buf, done))
                            if len(entry) == parent._n:
                                reduced = entry[0][0].copy()
                                for b, _ in entry[1:]:
                                    np.minimum(reduced, b, out=reduced)
                                for b, ev in entry:
                                    b[:] = reduced
                                    ev.set()
                                del parent._slots[seq]

                        class _Req:
                            def Test(self):
                                return done.is_set()

                            def Wait(self):
                                assert done.wait(timeout=5.0)

                        return _Req()

                return _View()

        class _SyncMaxComm:
            def __init__(self, n_ranks: int):
                self._barrier = threading.Barrier(n_ranks, timeout=5.0)
                self._bufs: list[np.ndarray | None] = [None] * n_ranks

            def make_view(self, rank: int):
                parent = self

                class _View:
                    def Allreduce(self, _in, buf, op):
                        assert op == MPI.MAX
                        parent._bufs[rank] = buf
                        parent._barrier.wait()
                        reduced = parent._bufs[0].copy()
                        for b in parent._bufs[1:]:
                            np.maximum(reduced, b, out=reduced)
                        parent._barrier.wait()
                        buf[:] = reduced
                        parent._barrier.wait()

                return _View()

        def _run_both(fn0, fn1):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f0, f1 = pool.submit(fn0), pool.submit(fn1)
                return f0.result(timeout=10.0), f1.result(timeout=10.0)

        hcomm = _AsyncMinComm(2)
        acomm = _AsyncMinComm(2)
        ready = [True, True]
        txs = []
        for r in (0, 1):
            tx = SimpleNamespace(
                _agent_recovery=True,
                _local_agent_ready=(lambda idx=r: ready[idx]),
                _k31_pp_health_comm=hcomm.make_view(r),
                _k31_pp_health_ring=[None] * 8,
                _k31_pp_health_iter=0,
                _k31_pp_local_failed_rids={},
                _ctx_agent_ready=True,
                _dist=SimpleNamespace(pp_allgather=lambda x: [x, x]),
                _send_sessions={},
            )
            txs.append(tx)

        # Pre-warm all 8 health-ring slots healthy (matching production steady state).
        for _ in range(8):
            (r0, _), (r1, _) = _run_both(
                lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
                lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
            )
            assert r0 is True and r1 is True

        # Stage 1 fences its NIXL agent and runs ONE normal send-status poll.
        # Because the 8-slot ring is pre-warmed healthy, published readiness stays True.
        ready[1] = False
        (r0, _), (r1, _) = _run_both(
            lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
            lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
        )
        txs[0]._ctx_agent_ready = r0
        txs[1]._ctx_agent_ready = r1
        assert txs[0]._ctx_agent_ready is True and txs[1]._ctx_agent_ready is True

        # A new context-first request arrives immediately after that poll.
        released = [[], []]
        reqs = []
        scheds = []
        for r in (0, 1):
            req = SimpleNamespace(
                request_id=701,
                context_current_position=0,
                is_context_init_state=True,
                is_first_context_chunk=True,
                py_served_prefix_end=0,
                is_dummy_request=False,
                _k31_pp_reuse_cap=512,
                _k31_pp_recompute_prefix=False,
            )
            reqs.append(req)
            scheds.append(
                SimpleNamespace(
                    _k31_pp_executor=SimpleNamespace(kv_cache_transceiver=txs[r]),
                    _stalled_schedules=0,
                    _k31_pp_refusal_stalls=0,
                    release_context_admission=lambda q, idx=r: released[idx].append(q.request_id),
                )
            )

        dists = [SimpleNamespace(pp_comm=acomm.make_view(r)) for r in (0, 1)]
        # Across the remaining 7 stale ring polls, the admission vote defers req 701 cleanly
        # with zero forwards, zero sends, zero stalls, and untouched reuse metadata.
        for _ in range(7):
            (r0, _), (r1, _) = _run_both(
                lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
                lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
            )
            txs[0]._ctx_agent_ready = r0
            txs[1]._ctx_agent_ready = r1
            assert txs[0]._ctx_agent_ready is True and txs[1]._ctx_agent_ready is True
            batches = [
                SimpleNamespace(
                    context_requests=[reqs[r]],
                    _k31_reused_ctx=(701,),
                    _k31_ctx_chunks={701: (0, 64, ())},
                    _k31_pp_proposals=(),
                    _k31_admission_refused=(),
                    reset_context_requests=lambda _keep: None,
                )
                for r in (0, 1)
            ]
            _run_both(
                lambda: pp_runtime._queue_pp_admissions(scheds[0], batches[0], dists[0]),
                lambda: pp_runtime._queue_pp_admissions(scheds[1], batches[1], dists[1]),
            )
            assert pp_runtime._finish_pp_admissions(scheds[0], record_rejected=True) == 1
            assert pp_runtime._finish_pp_admissions(scheds[1]) == 1
            assert scheds[0]._k31_pp_recently_rejected_ids == {701}
            assert not getattr(scheds[1], "_k31_pp_recently_rejected_ids", None)
            for r in (0, 1):
                assert getattr(reqs[r], "_k31_pp_reserved_chunk", None) is None
                assert scheds[r]._stalled_schedules == 0
                assert scheds[r]._k31_pp_refusal_stalls == 0
                assert reqs[r]._k31_pp_reuse_cap == 512
                assert reqs[r]._k31_pp_recompute_prefix is False
            assert released[0][-1] == 701 and released[1][-1] == 701

        # On the 9th poll (after 8 stale slots), the health ring delivers `False` unanimously,
        # and Stage 0 holds fresh first-claim 701 quietly without allocation or voting.
        (r0, _), (r1, _) = _run_both(
            lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
            lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
        )
        txs[0]._ctx_agent_ready = r0
        txs[1]._ctx_agent_ready = r1
        assert txs[0]._ctx_agent_ready is False and txs[1]._ctx_agent_ready is False

        seen_inner: list[list[int]] = []

        def _fake_schedule_pp_context(sched, active, _inflight, _orig, _proposals):
            seen_inner.append([q.request_id for q in active])
            sched._stalled_schedules += 1
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=[],
                generation_requests=[],
                paused_requests=[],
                recompute_paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=[],
                num_fitting_requests=0,
            )

        monkeypatch.setattr(pp_runtime, "_schedule_pp_context", _fake_schedule_pp_context)
        s0_hold_tx = SimpleNamespace(can_admit_ctx_requests=False)
        s0_hold_sched = SimpleNamespace(
            _k31_pp_forced_batch=None,
            _k31_pp_votes=[],
            _k31_pp_executor=SimpleNamespace(kv_cache_transceiver=s0_hold_tx),
            chunking_enabled=True,
            max_num_tokens=8192,
            peft_cache_manager=None,
            cross_kv_cache_manager=None,
            _stalled_schedules=0,
            _k31_pp_refusal_stalls=0,
        )
        tok_lookahead = pp_runtime._PP_LOOKAHEAD.set([])
        try:
            # (a) Only fresh claim 701 is active: filtered out quietly, stall counter stays 0.
            out_held = KVCacheV2Scheduler.schedule_request(s0_hold_sched, [reqs[0]], set())
            assert seen_inner[-1] == []
            assert out_held.context_requests == []
            assert s0_hold_sched._stalled_schedules == 0
            assert s0_hold_sched._k31_pp_refusal_stalls == 0

            # (b) Fresh claim 701 alongside a continuation 702: 701 is held, 702 reaches inner
            #     scheduling, and a genuine stall on 702 is NOT masked (`_stalled_schedules == 1`).
            req_cont = SimpleNamespace(
                request_id=702,
                is_first_context_chunk=False,
                py_served_prefix_end=0,
                is_dummy_request=False,
            )
            KVCacheV2Scheduler.schedule_request(s0_hold_sched, [reqs[0], req_cont], set())
            assert seen_inner[-1] == [702]
            assert s0_hold_sched._stalled_schedules == 1

            # Stage 1 recovers -> draining the 8-slot health ring reopens `can_admit_ctx_requests`,
            # after which Stage-0 scheduling admits req 701 and its async vote succeeds unanimously.
            ready[1] = True
            for _ in range(9):
                (r0, _), (r1, _) = _run_both(
                    lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
                    lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
                )
                txs[0]._ctx_agent_ready = r0
                txs[1]._ctx_agent_ready = r1
            assert txs[0]._ctx_agent_ready is True and txs[1]._ctx_agent_ready is True
            s0_hold_tx.can_admit_ctx_requests = True
            KVCacheV2Scheduler.schedule_request(s0_hold_sched, [reqs[0]], set())
            assert seen_inner[-1] == [701]
        finally:
            pp_runtime._PP_LOOKAHEAD.reset(tok_lookahead)

        batches = [
            SimpleNamespace(
                context_requests=[reqs[r]],
                _k31_reused_ctx=(701,),
                _k31_ctx_chunks={701: (0, 64, ())},
                _k31_pp_proposals=(),
                _k31_admission_refused=(),
                reset_context_requests=lambda _keep: None,
            )
            for r in (0, 1)
        ]
        _run_both(
            lambda: pp_runtime._queue_pp_admissions(scheds[0], batches[0], dists[0]),
            lambda: pp_runtime._queue_pp_admissions(scheds[1], batches[1], dists[1]),
        )
        assert pp_runtime._finish_pp_admissions(scheds[0], record_rejected=True) == 0
        assert pp_runtime._finish_pp_admissions(scheds[1]) == 0
        assert reqs[0]._k31_pp_reserved_chunk == (0, 64, ())
        assert reqs[1]._k31_pp_reserved_chunk == (0, 64, ())

        # Sync `_agree_pp_context_reuse` (`pp_comm` path) also defers on local unavailability
        # without incrementing `_k31_pp_sync_refusals` or marking `_k31_pp_recompute_prefix`.
        ready[1] = False
        scomm = _SyncMaxComm(2)
        sdists = [SimpleNamespace(pp_comm=scomm.make_view(r)) for r in (0, 1)]
        sreqs = [
            SimpleNamespace(
                request_id=702,
                context_current_position=64,
                is_context_init_state=True,
                _k31_pp_recompute_prefix=False,
            )
            for _ in (0, 1)
        ]
        sbatches = []
        for r in (0, 1):
            b = SimpleNamespace(
                context_requests=[sreqs[r]],
                encoder_requests=[],
                generation_requests=[],
                failed_requests=[],
                _k31_reused_ctx=(702,),
                _k31_ctx_chunks={702: (64, 64, ())},
                _k31_admission_refused=(),
            )
            b.reset_context_requests = lambda keep, bb=b: setattr(bb, "context_requests", keep)
            sbatches.append(b)
        _run_both(
            lambda: pp_runtime._agree_pp_context_reuse(scheds[0], sbatches[0], sdists[0]),
            lambda: pp_runtime._agree_pp_context_reuse(scheds[1], sbatches[1], sdists[1]),
        )
        for r in (0, 1):
            assert sbatches[r].context_requests == []
            assert sbatches[r].failed_requests == []
            assert getattr(scheds[r], "_k31_pp_sync_refusals", 0) == 0
            assert sreqs[r]._k31_pp_recompute_prefix is False

        # Standalone HTTP worker without `TRTLLM_DISAGG_ROLE=context` does not enable the
        # context-role first-chunk admission vote, so under `_agent_recovery=True`
        # `_k31_ctx_reap_bypasses_pp_sync` must retain native PP send-poll consensus instead of
        # bypassing via the 8-slot health ring.
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        tx_standalone = SimpleNamespace(
            _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1),
            _ctx_need_pp_sync=True,
            _kv_cache_manager=SimpleNamespace(enable_block_reuse=True),
            _agent_recovery=True,
            _k31_pp_health_comm=object(),
        )
        assert pp_runtime._PP_RUNTIME_CFG["context_role"] is False
        assert pp_runtime._k31_ctx_reap_bypasses_pp_sync(tx_standalone) is False
    finally:
        pp_runtime._PP_RUNTIME_CFG.clear()
        pp_runtime._PP_RUNTIME_CFG.update(saved_cfg)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.cpu_only
def test_pp_broadcaster_dup_consensus_and_shutdown_cleanup(monkeypatch):
    """`_k31_rb_init` must unanimously fall back if any rank's `Dup()` fails (preventing mixed
    comm deadlock) and `_k31_pp_close_comms` must drain pending sends and free duplicated comms."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
        K31DeltaRequestBroadcaster,
    )

    saved_cfg = dict(pp_runtime._PP_RUNTIME_CFG)
    env_keys = (
        "TRTLLM_DISAGG_ROLE",
        "TRTLLM_K31_PP_PIPELINE_OVERLAP",
        "TRTLLM_PP_MULTI_STREAM_SAMPLE",
        "TLLM_PP_ASYNC_BROADCAST_SAMPLE_STATE",
        "TLLM_PP_MPI_PROGRESS_INTERVAL_US",
        "TLLM_PP_MPI_PROGRESS_POLL_MS",
        "TRTLLM_MLA_Q_QUANT_GRID_USE_Q_LEN",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    try:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        prefix_router = K31ConversationPrefixADPRouter.__new__(K31ConversationPrefixADPRouter)
        prefix_router.reads_prompt_tokens = True
        adp_exec = SimpleNamespace(
            enable_attention_dp=True,
            _disable_mpi=False,
            adp_router=prefix_router,
        )

        # 1. Partial Dup() failure across ranks -> unanimous fallback (`_k31_pp_comms is None`)
        #    and surviving rank does NOT call collective `Free()` unilaterally.
        freed_partial: list[int] = []
        ag_calls_partial = [0]

        class _DupComm:
            def __init__(self, log: list[int]):
                self._log = log

            def Free(self):
                self._log.append(1)

        monkeypatch.setattr(
            "tensorrt_llm._utils.mpi_comm",
            lambda: SimpleNamespace(Dup=lambda: _DupComm(freed_partial)),
        )

        def _ag_partial(local_val):
            ag_calls_partial[0] += 1
            # 1st allgather agrees (local_splice_ok=True, local_dup_ok=True);
            # 2nd allgather reports peer failure on comm_even.
            if ag_calls_partial[0] == 1:
                return [local_val, (True, True)]
            return [local_val, False]

        dist_partial = SimpleNamespace(
            rank=0,
            world_size=4,
            tp_size=2,
            pp_size=2,
            cp_size=1,
            pp_rank=0,
            has_pp=True,
            mapping=SimpleNamespace(enable_attention_dp=True),
            allgather=_ag_partial,
        )
        tok = pp_runtime._CURRENT_PY_EXECUTOR.set(adp_exec)
        try:
            rb_partial = K31DeltaRequestBroadcaster(
                dist_partial, None, sync_clock=False, prompts_to_owners=False
            )
        finally:
            pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
        assert rb_partial._k31_pp_comms is None
        assert rb_partial._k31_pp_recv_comm is None and rb_partial._k31_pp_send_comm is None
        assert freed_partial == []

        # 2. All ranks succeed -> `_k31_pp_close_comms()` drains pending sends and frees both comms,
        #    and `_k31_release_execution_resources` skips closing on hang-detector early return
        #    (`released=False`) while closing cleanly when `released=True`.
        freed_ok: list[int] = []
        waited: list[int] = []
        monkeypatch.setattr(
            "tensorrt_llm._utils.mpi_comm",
            lambda: SimpleNamespace(Dup=lambda: _DupComm(freed_ok)),
        )
        dist_ok = SimpleNamespace(
            rank=0,
            world_size=4,
            tp_size=2,
            pp_size=2,
            cp_size=1,
            pp_rank=0,
            has_pp=True,
            mapping=SimpleNamespace(enable_attention_dp=True),
            allgather=lambda local_val: [
                local_val,
                (True, True) if isinstance(local_val, tuple) else True,
            ],
        )
        tok = pp_runtime._CURRENT_PY_EXECUTOR.set(adp_exec)
        try:
            rb_ok = K31DeltaRequestBroadcaster(
                dist_ok, None, sync_clock=False, prompts_to_owners=False
            )
        finally:
            pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
        assert rb_ok._k31_pp_comms is not None
        rb_ok._k31_pp_pending_sends.append(
            (SimpleNamespace(Wait=lambda: waited.append(1)), b"payload")
        )
        # Simulate hang-detector early return (`released=False`): comms must NOT be closed/waited.
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        release_fn = PyExecutor._release_execution_resources
        orig_cells = [c.cell_contents for c in (release_fn.__closure__ or ())]
        assert any(callable(c) for c in orig_cells)
        hung_exec = SimpleNamespace(
            _shutdown_runtime_complete=False,
            _openengine_node_server=None,
            worker_started=False,
            enable_attention_dp=False,
            kv_connector_manager=None,
            _kv_connector_failed=False,
            _profile_manager=SimpleNamespace(cleanup=lambda: None),
            hang_detector=SimpleNamespace(detected=lambda: True),
            _pp_mpi_progress_stop=SimpleNamespace(set=lambda: None),
            _stop_mpi_progress_thread=lambda: None,
            _release_memory_monitor=lambda: None,
            request_broadcaster=rb_ok,
        )
        assert PyExecutor._release_execution_resources(hung_exec) is False
        assert waited == [] and freed_ok == [] and rb_ok._k31_pp_comms is not None

        # Clean teardown drains pending sends and frees both comms.
        rb_ok._k31_pp_close_comms()
        assert waited == [1]
        assert len(freed_ok) == 2
        assert rb_ok._k31_pp_comms is None and rb_ok._k31_pp_pending_sends == []
    finally:
        pp_runtime._PP_RUNTIME_CFG.clear()
        pp_runtime._PP_RUNTIME_CFG.update(saved_cfg)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
