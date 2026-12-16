# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline AttnRes packets, local DSA cache sizing, PP4 overlap hooks, and independent MegaMoE EP groups."""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
    pp_runtime,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import (
    ScheduledRequests,
    SchedulerOutput,
    SerializableSchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler, ScheduleAction
from tensorrt_llm.mapping import Mapping

from .._k31_utils import isolate_pp_hooks, pickle_by_value, run_per_rank  # noqa: F401

pickle_by_value(__name__)


@pytest.mark.cpu_only
def test_waiter_snapshot_survives_inflight_pp_schedule_pass(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_midchunk import (
        KdaMidchunkCacheMixin,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaHybridCacheManagerV2,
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
    """A rank may miss the KV capacity target, but it may never exceed the SSM index limit."""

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
    pp_runtime._align_pp_pool_level(
        cache,
        0,
        SimpleNamespace(rank=0, pp_allgather=lambda v: [v, v]),
        cache.counts,
        role_caps={"ssm": 1078},
    )
    assert cache.counts(0) == {"kv": 1078, "ssm": 1078}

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
        pp_runtime._align_pp_pool_level(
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
        pp_runtime._align_pp_pool_level(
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
def test_pp_disagg_pipeline_overlap_hooks(monkeypatch):
    from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
        DisaggPPTerminationHandler,
    )
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.modeling import (
        K31Nvfp4DepDSparkWorker,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
    )
    from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    assert getattr(KvCacheTransceiverV2, "_k31_pp_async_reap_patched", False)
    assert getattr(KvCacheTransceiverV2, "_k31_pp_ctx_gen_poll_skip_patched", False)
    assert getattr(DisaggPPTerminationHandler, "_k31_pp_pipelined_ring_patched", False)
    assert getattr(RequestBroadcaster, "_k31_pp_async_header_patched", False)
    assert getattr(K31ConversationPrefixADPRouter, "_k31_pp_prefix_sync_patched", False)

    # check_gen_transfer_status short-circuits on a PP context server with no recv work.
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

    # Route PP termination and async headers over the same four fake stages.
    pp_size = 4
    mailboxes: dict[tuple[int, int, int], list] = {}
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
            return _Handle((self.pp_rank, dest, tag), obj)

        def recv_object(self, src, tag):
            q = mailboxes[(src, self.pp_rank, tag)]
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

    # sync-free write_context_onehot_draft_probs matches fancy-index assignment.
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

    # Round-trip the reserved chunk and cap downstream reuse.
    import pickle

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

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

    # Stage-0 ADP RankState load pipelining across PP stages.
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import ADPRouter

    assert getattr(ADPRouter, "_k31_pp_rank_state_sync_patched", False)
    from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState

    for stage in range(pp_size):
        dist = _FakeDist(stage)
        dist.tp_allgather_int64 = lambda data: [np.asarray(data)]
        state = RankState(
            rank=0,
            num_active_requests=3 + stage,
            num_active_tokens=8192 - stage,
            num_retiring_requests=stage,
        )
        router = SimpleNamespace(
            dist=dist, _build_local_rank_state=lambda *args, local=state: local
        )
        (received,) = ADPRouter.gather_all_rank_states(router, [])
        assert (
            received.num_active_requests,
            received.num_active_tokens,
            received.num_retiring_requests,
        ) == (3, 8192, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_addends", [0, 1, 2])
def test_pp_attn_res_persistent_x_mx_opwrapper_and_misaligned_fallback(num_addends):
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
def test_pp_draft_owner_filter_installed_when_overlap_disabled():
    """Single-writer draft KV filter must stay active even when TRTLLM_K31_PP_PIPELINE_OVERLAP=0."""
    from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar

    stub_calls: list[tuple[int, int]] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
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


@pytest.mark.cpu_only
def test_pp_continuation_terminal_failure_is_not_dropped(monkeypatch):
    """A page-holding context request that cannot grow its next chunk must reach orig_fail_sched."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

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


@pytest.mark.cpu_only
def test_pp2_packet_counts_only_executed_snapshot_layers(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_prefill,
    )

    monkeypatch.setenv("TRTLLM_K31_PP_MOE_SPILL", "0")
    cfg = SimpleNamespace(num_hidden_layers=6, attn_res_block_size=2)
    first, second = [
        pp_prefill.build_pp_stage_plan(
            Mapping(world_size=2, rank=rank, pp_size=2), cfg, skipped_layers=frozenset({0})
        )
        for rank in range(2)
    ]
    assert first.packet_rows == 1 + second.in_snapshots == 2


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

        valid_packets = []

        def observe_send(packet, buf):
            valid_packets.append(
                packet.is_contiguous()
                and packet.shape[0] == 3
                and packet.data_ptr() == buf.data.data_ptr()
            )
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
                valid_packets.append(bool(sent) and got.data_ptr() == sent[-1])
                if held is None:
                    held = got[1:]
                    saved = held.clone()
            del got
        if sent:
            valid_packets.append(sent[0] != sent[-1] and sent[-3:] == [sent[-1]] * 3)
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
        flag = torch.stack(correct).all().int() * int(all(valid_packets))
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
    class _MockScheduler:
        max_num_tokens = 8192
        max_num_requests = 4
        _ctx_shortest_first = False
        _ctx_starvation_iterations = None
        _prefix_wait_planner = None
        _DEADLOCK_STALL_ITERS = 4
        has_cp_helix = False
        enable_recompute_pause = False
        _lost_kv_requests = ()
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

    # Persistent first-chunk refusal nominates the request on pass _DEADLOCK_STALL_ITERS.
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

    # Temporary pressure recovers without failing when resize succeeds before threshold.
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

    # A later fresh request that fits runs even when an earlier request is skipped.
    req_big = _fresh_req(201)
    req_fit = _fresh_req(202)
    sched3 = _MockScheduler(lambda r: r.request_id == 202)
    proposals = []
    out = pp_runtime._schedule_pp_context(
        sched3, [req_big, req_fit], set(), _base_schedule, proposals
    )
    assert proposals == [req_fit] and out.failed_requests == [] and sched3._stalled_schedules == 0


@pytest.mark.cpu_only
def test_pp_pool_init_and_resize_exceptions_converge_across_stages():
    import tensorrt_llm._torch.distributed as dist_mod
    import tensorrt_llm._utils as utils_mod

    # Resize exception inside _align_pp_pool_level votes failure on all stages.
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

    # Initial allocation failure on one PP rank shuts down the peer's cache and raises on both.
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    # Re-install on a fresh subclass-style wrapper to inject a rank-0 failure and rank-1 success.
    shutdown_calls: list[int] = []
    votes_seen: list[tuple] = []

    class _FakeCache:
        cache_tier_list = [0]

        def shutdown(self):
            shutdown_calls.append(1)

    with pytest.MonkeyPatch.context() as monkeypatch:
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


@pytest.mark.cpu_only
def test_pp_request_broadcaster_hook_does_not_corrupt_non_adp_executors(monkeypatch):
    from unittest.mock import Mock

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
    comm = Mock()
    comm.Is_inter.return_value = False
    comm.Get_rank.return_value = 0
    comm.Get_size.side_effect = lambda: cached_adp_dist.world_size
    comm.allgather.side_effect = lambda proposal: [proposal] * cached_adp_dist.world_size
    monkeypatch.setattr("tensorrt_llm._utils.mpi_comm", lambda: comm)

    # Plain RequestBroadcaster (non-Kimi executor) must NEVER enable owner-only placeholders.
    plain_rb = RequestBroadcaster(cached_adp_dist, None, sync_clock=False, prompts_to_owners=False)
    comm.allgather.assert_not_called()
    comm.Dup.assert_not_called()
    assert plain_rb.prompts_to_owners is False
    assert getattr(plain_rb, "_k31_pp_prompts_to_owners", False) is False

    # Sequential executors inside PyExecutor.__init__ context: Kimi ADP enables owner-only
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

    monkeypatch.setenv("TRTLLM_K31_PP_PREFIX_OWNER_PROMPTS", "0")
    tok = pp_runtime._CURRENT_PY_EXECUTOR.set(adp_exec)
    try:
        opt_out_rb = K31DeltaRequestBroadcaster(
            cached_adp_dist, None, sync_clock=False, prompts_to_owners=False
        )
    finally:
        pp_runtime._CURRENT_PY_EXECUTOR.reset(tok)
    assert opt_out_rb._k31_pp_prompts_to_owners is False
    assert opt_out_rb.prompts_to_owners is False


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("case", "expected_delta"),
    [
        ("same", False),
        ("prefix", True),
        ("relay", True),
        ("explicit", True),
        ("delta", False),
        ("no_hook", True),
        ("larger_parent", False),
        ("intercomm", False),
        ("context_parallel", False),
        ("torch_dist", False),
        ("hook_mismatch", None),
        ("overlap_mismatch", None),
        ("prefix_router_mismatch", None),
        ("clock_mismatch", None),
        ("rank_mismatch", None),
    ],
)
def test_pp_prompt_transport_agrees_before_comm_dup(monkeypatch, case, expected_delta):
    from unittest.mock import Mock

    from tensorrt_llm._torch.distributed.communicator import MPIDist, TorchDist
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import K31DeltaRequestBroadcaster

    monkeypatch.setenv("TRTLLM_BROADCAST_PROMPT_DELTA_CACHE", "1")
    policy = (
        None
        if case == "no_hook"
        else staticmethod(
            lambda dist: (True, False, None, (True, ("K31ConversationPrefixADPRouter", True)))
        )
    )
    monkeypatch.setattr(K31DeltaRequestBroadcaster, "_pp_prompt_policy", policy)
    dist = Mock(
        spec=TorchDist if case == "torch_dist" else MPIDist,
        pp_size=4,
        tp_size=2,
        cp_size=2 if case == "context_parallel" else 1,
        pp_rank=0,
        world_size=8,
        rank=0,
    )
    comm = Mock()
    comm.Is_inter.return_value = case == "intercomm"
    comm.Get_size.return_value = 16 if case == "larger_parent" else 8
    comm.Get_rank.return_value = 0
    monkeypatch.setattr("tensorrt_llm._utils.mpi_comm", lambda: comm)

    def vote(local):
        if not isinstance(local, tuple):
            return [local] * 8
        protocol, wire, delta, dup_ok = local
        hook, runtime_mode, clock, rank_order = protocol
        overlap_enabled, router_mode = runtime_mode
        explicit, relay, prefix = wire
        if case == "prefix":
            prefix = True
        elif case in ("relay", "delta"):
            relay = False
            delta = case != "delta"
        elif case == "explicit":
            explicit = True
        elif case == "hook_mismatch":
            hook = False
        elif case == "overlap_mismatch":
            overlap_enabled = not overlap_enabled
        elif case == "prefix_router_mismatch":
            router_mode = (router_mode[0], not router_mode[1])
        elif case == "clock_mismatch":
            clock = True
        elif case == "rank_mismatch":
            rank_order = False
        return [local] * 7 + [
            (
                (hook, (overlap_enabled, router_mode), clock, rank_order),
                (explicit, relay, prefix),
                delta,
                dup_ok,
            )
        ]

    comm.allgather.side_effect = vote
    if expected_delta is None:
        with pytest.raises(RuntimeError, match="Kimi PP workers disagree"):
            K31DeltaRequestBroadcaster(dist, None)
        comm.Dup.assert_not_called()
        return
    rb = K31DeltaRequestBroadcaster(dist, None)
    assert (rb._prompt_delta_cache is not None) == expected_delta
    assert rb.prompts_to_owners == (case == "same")
    assert rb._k31_pp_prompts_to_owners == rb.prompts_to_owners
    assert comm.Dup.call_count == (2 if case == "same" else 0)
    if case in ("larger_parent", "intercomm", "context_parallel", "torch_dist"):
        assert comm.allgather.call_count == 0
    else:
        assert comm.allgather.call_count == (3 if case == "same" else 1)


@pytest.mark.cpu_only
def test_pp_owner_prompt_probes_follow_original_length_hint() -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
    )

    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    wire = []
    prompt = np.arange(2048, dtype=np.int32)

    def item(rid, length, ids):
        req = SimpleNamespace(
            py_conversation_params=None, get_input_token_ids_array=lambda: ids, cache_salt=None
        )
        return SimpleNamespace(id=rid, num_input_tokens=length, request=req)

    def probe(tokens, lora, *, cache_salt):
        np.testing.assert_array_equal(tokens, prompt[:-1])
        return len(tokens)

    routers = []
    for rank in (0, 1):
        dist = SimpleNamespace(
            rank=rank,
            pp_size=4,
            is_first_pp_rank=True,
            is_last_pp_rank=False,
            next_pp_rank=rank + 2,
            tp_allgather=lambda matches: [matches, matches],
            isend_object=lambda *args: None,
        )
        if rank == 0:
            dist.tp_cp_broadcast = lambda values, root: wire.append(values) or values
        else:
            dist.tp_cp_broadcast = lambda values, root: wire.pop(0)
        router = K31ConversationPrefixADPRouter(
            dist,
            kv_cache_manager=SimpleNamespace(probe_prefix_match_length=probe),
            prefix_aware_new_conv=True,
        )
        routers.append(router)

    for include_known_length in (True, False):
        original = [item(1, None, prompt)]
        stripped = [item(1, len(prompt), prompt[:1])]
        expected = []
        if include_known_length:
            original.append(item(2, len(prompt), prompt))
            stripped.append(item(2, len(prompt), prompt[:1]))
            expected = [{2: len(prompt) - 1}] * 2
        for router, requests in zip(routers, (original, stripped)):
            router.gather_prefix_matches(requests)
            assert router._all_ranks_prefix_matches == expected
        assert not wire


@pytest.mark.cpu_only
def test_pp_generic_kv_cache_aware_adp_router_probes_without_needs_prefix_matches() -> None:
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import KVCacheAwareADPRouter

    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    prompt = np.arange(16, dtype=np.int32)
    sent = []
    dist = SimpleNamespace(
        rank=0,
        pp_size=4,
        is_first_pp_rank=True,
        is_last_pp_rank=False,
        next_pp_rank=2,
        tp_allgather=lambda matches: [matches, matches],
        isend_object=lambda obj, dst, tag: sent.append((obj, dst, tag)),
    )
    router = KVCacheAwareADPRouter.__new__(KVCacheAwareADPRouter)
    router.dist = dist
    router.kv_cache_manager = SimpleNamespace(
        probe_prefix_match_length=lambda tokens, lora, *, cache_salt: len(tokens)
    )
    router._all_ranks_prefix_matches = []
    assert not hasattr(router, "needs_prefix_matches")
    assert router.reads_prompt_tokens is True
    req = SimpleNamespace(get_input_token_ids_array=lambda: prompt, cache_salt=None)
    item = SimpleNamespace(id=7, num_input_tokens=len(prompt), request=req)
    router.gather_prefix_matches([item])
    assert router._all_ranks_prefix_matches == [{7: len(prompt) - 1}] * 2
    assert len(sent) == 1 and sent[0][0] == [{7: len(prompt) - 1}] * 2


@pytest.mark.cpu_only
def test_pp_first_chunk_downstream_follower_refusal_nominates_and_recovers(monkeypatch):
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

    for count in (1, 2):
        sched = _FakeScheduler()
        sched.max_num_tokens = 64
        requests = [_FakeReq(101 + i) for i in range(count)]
        for step in range(1, 2 * sched._DEADLOCK_STALL_ITERS + 4):
            pp_runtime._finish_pp_admissions(sched)
            visible = [r for r in requests if not getattr(r, "_k31_pp_pending", False)]
            proposals = []
            out = pp_runtime._schedule_pp_context(sched, visible, set(), _inner_schedule, proposals)
            if out.failed_requests:
                assert out.failed_requests[0] in requests
                break
            for req in proposals:
                req._k31_pp_pending = True
                sched._k31_pp_votes.append(
                    (_DelayedVote(), np.zeros(2, dtype=np.int64), [(req, (0, 64))])
                )
        else:
            pytest.fail("pending-only passes hid persistent refusal")

    # Synchronous refusals count on the same pass.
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

    for fallback, deferred, recover_at in (
        (False, False, None),
        (False, False, 3),
        (False, True, 9),
        (True, False, None),
        (True, False, 3),
    ):
        sched = _FakeScheduler()
        req = _FakeReq(42)
        for step in range(1, 20):
            pp_runtime._finish_pp_admissions(sched)
            released = len(sched.released)
            proposals = []
            if fallback:
                out = pp_runtime._schedule_pp_fallback(sched, [req], set(), _nonchunked_schedule)
                proposals = out.context_requests
            else:
                out = pp_runtime._schedule_pp_context(
                    sched, [req], set(), _inner_schedule, proposals
                )
            if out.failed_requests:
                assert recover_at is None and step == sched._DEADLOCK_STALL_ITERS + 1
                assert out.failed_requests == [req] and not proposals
                assert sched.released[released:] == [req.request_id]
                break
            if recover_at is not None and step == recover_at + 1:
                assert out.context_requests == [req] and not sched._stalled_schedules
                break
            assert proposals == [req]
            ok = step == recover_at
            flags = np.array([0, ok, ok or not deferred], dtype=np.int64)
            sched._k31_pp_votes.append((_FakeVote(), flags, [(req, (0, 64))]))
        else:
            pytest.fail("claim never settled")


@pytest.mark.cpu_only
def test_pp_send_kv_async_excludes_nonfinite_logits_requests(monkeypatch):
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
def test_pp_pre_allocation_remote_tier_error_syncs_before_pp_pool_alloc():
    from tensorrt_llm import _utils as utils_mod
    from tensorrt_llm._torch import distributed as dist_mod

    with pytest.MonkeyPatch.context() as monkeypatch:
        alloc_calls = []

        def _fake_alloc(self, *args, **kwargs):
            alloc_calls.append(self.mapping.pp_rank)
            return SimpleNamespace(cache_tier_list=[0], shutdown=lambda: None)

        monkeypatch.setattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False, raising=False)
        monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", _fake_alloc)

        def failed_report(manager, error) -> None:
            raise ValueError("unresolved donor directory")

        monkeypatch.setattr(KVCacheManagerV2, "_report_unstarted_donation", failed_report)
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

        # The failed stage still participates in the pre-allocation vote.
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

        with pytest.raises(RuntimeError, match="remote cache tier initialization failed"):
            KVCacheManagerV2._allocate_cache_pools(
                m1, SimpleNamespace(), event_manager=None, cold_page_codec=None
            )
        assert alloc_calls == []
        assert len(pre_votes) == 2


@pytest.mark.cpu_only
def test_pp_overlap_opt_out_honored_on_worker_reuse():
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    observed_sync_flags = []
    with pytest.MonkeyPatch.context() as monkeypatch:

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


@pytest.mark.cpu_only
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_sm103_nvfp4_dflash2_draft_config_preserves_trust_remote_code(
    monkeypatch, trust_remote_code
):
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
@pytest.mark.parametrize(
    "completion, retries, sends, allocation_fails, reuse, polls",
    [
        (1, 4, 1, False, True, 1),
        (2, 4, 1, False, True, 2),
        (4, 4, 1, False, True, 4),
        (1, 16, 16, False, True, 16),
        (None, 0, 1, False, True, 0),
        (None, 3, 1, False, True, 3),
        (1, 3, 1, True, True, 1),
        (1, 4, 1, False, False, 0),
    ],
)
def test_pp_follower_continuation_reaps_delayed_send_and_respects_sync_guard(
    monkeypatch, completion, retries, sends, allocation_fails, reuse, polls
):
    from unittest.mock import Mock

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    inflight = {i: SimpleNamespace(is_context_only_request=True) for i in range(sends)}
    tx = SimpleNamespace(
        _mapping=SimpleNamespace(pp_size=2, enable_attention_dp=True, cp_size=1),
        _ctx_need_pp_sync=True,
        _ctx_need_tp_sync=False,
        _kv_cache_manager=SimpleNamespace(enable_block_reuse=reuse),
        _agent_recovery=False,
    )
    assert pp_runtime._k31_ctx_reap_bypasses_pp_sync(tx) is reuse
    assert not pp_runtime._can_reap_context_sends_locally(
        SimpleNamespace(kv_cache_transceiver=tx, _disagg_pp_termination_handler=object())
    )
    disagg = Mock()

    def reap(at_least):
        assert reuse
        if completion is not None and disagg.reap_context_sends.call_count >= completion:
            inflight.popitem()

    disagg.reap_context_sends.side_effect = reap
    executor = SimpleNamespace(
        pp_scheduler_max_retry_count=retries,
        kv_cache_transceiver=None if reuse else tx,
        async_transfer_manager=SimpleNamespace(
            has_any_inflight_requests=lambda: bool(inflight),
            requests_in_transfer=lambda: dict(inflight),
        ),
        disagg=disagg,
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
    sched = SimpleNamespace(
        _sched_iter=0,
        _reuse_probes={},
        _failed_requests=[],
        kv_cache_manager=SimpleNamespace(tokens_per_block=64),
        _k31_pp_forced_batch=(sb, []),
        _k31_pp_executor=executor,
        _prepare_context_pair=lambda r: True,
        _try_allocate_context=lambda r, resize_tokens: not (inflight or allocation_fails)
        and resize_tokens == 64,
        _free_kv_caches=lambda r: None,
        _suspend_request=lambda r: None,
    )
    if completion is None or allocation_fails or not reuse:
        with pytest.raises(RuntimeError, match="failed to allocate"):
            KVCacheV2Scheduler.schedule_request(sched, [req], set())
    else:
        out = KVCacheV2Scheduler.schedule_request(sched, [req], set())
        assert out.context_requests == [req]
        assert (req.context_current_position, req.context_chunk_size) == (128, 64)
        assert req.expect_snapshot_points == [192]
    assert disagg.reap_context_sends.call_count == polls
    assert disagg.check_transfer_timeouts.call_count == polls


def _run_both(fn0, fn1):
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0, f1 = pool.submit(fn0), pool.submit(fn1)
        return f0.result(timeout=10.0), f1.result(timeout=10.0)


class _FakeIallreduceComm:
    def __init__(self, n_ranks: int):
        self._n = n_ranks
        self._lock = threading.Lock()
        self._pending: dict[int, list] = {}
        self._rank_seq = [0] * n_ranks
        self.waited_seqs: list[list[int]] = [[] for _ in range(n_ranks)]
        self.freed = [False] * n_ranks

    def make_rank_view(self, rank: int):
        from mpi4py import MPI

        comm = self

        class _Req:
            def __init__(self, seq: int, ev: threading.Event):
                self._seq = seq
                self._ev = ev

            def Test(self):
                return self._ev.is_set()

            def Wait(self):
                assert self._ev.wait(timeout=10.0), "health Iallreduce timed out"
                comm.waited_seqs[rank].append(self._seq)

        class _View:
            def Iallreduce(self, sendbuf, recvbuf, op=None):
                assert op == MPI.MIN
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


@pytest.mark.cpu_only
def test_pp_agent_recovery_preserves_group_agreement_and_reopens_admission():
    """Compare native PP consensus with a nonblocking health ring during outage and recovery."""
    import datetime

    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        DisaggTransferCoordinator,
    )
    from tensorrt_llm._torch.disaggregation.transceiver import (
        DisaggScheduleStyle,
        KvCacheTransceiverV2,
        SessionStatus,
    )
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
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
                    drain_rank_info_replies=lambda: None,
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

        # A delayed fault cancels send 777 on both stages.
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

        # A delayed outage with no open sends must spare a later healthy request.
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

        # A blocking drain must wait for the peer that still owns the session.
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

        # Never free a communicator unilaterally after a partial Dup failure.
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


@pytest.mark.cpu_only
def test_pp_follower_continuation_reclaims_pending_rejected_claim_both_orders():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")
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

        # Pending votes with a piggybacked refusal free the slot before allocation.
        for ready, piggyback, waits, attempts in (
            (True, False, 0, 1),
            (False, True, 1, 1),
            (False, False, 1, 2),
        ):
            out, vote, released, req, sched, tries = _run_case(
                local_test_ready=ready, claim_rejected=True, piggyback_settled=piggyback
            )
            assert [r.request_id for r in out.context_requests] == [20]
            assert released == [10] and not req._k31_pp_pending
            assert (vote.waited, tries) == (waits, attempts)
            assert not getattr(sched, "_k31_pp_recently_rejected_ids", None)

        # An accepted reservation cannot be reclaimed to satisfy another request.
        with pytest.raises(RuntimeError, match="PP downstream follower failed to allocate"):
            _run_case(local_test_ready=False, claim_rejected=False, piggyback_settled=False)

        # The owner publishes a rejection once, even in an empty batch.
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

        # A follower never unilaterally suspends an unrelated active request when a continuation
        # chunk runs short of KV pages; instead the continuation refuses via the admission vote
        # and rolls back only its unexecuted chunk on Stage 0 without losing history.
        active_victim = SimpleNamespace(
            request_id=41,
            py_request_id=41,
            context_current_position=64,
            context_chunk_size=64,
            context_remaining_length=128,
            is_context_init_state=True,
            is_first_context_chunk=False,
            is_last_context_chunk=False,
            is_dummy_request=False,
            py_served_prefix_end=0,
        )
        growing = SimpleNamespace(
            request_id=42,
            py_request_id=42,
            context_current_position=64,
            context_chunk_size=64,
            context_remaining_length=128,
            is_context_init_state=True,
            is_first_context_chunk=False,
            is_last_context_chunk=False,
            is_dummy_request=False,
            py_served_prefix_end=0,
            draft_tokens=[],
            py_draft_tokens=None,
        )
        follower_suspended: list[int] = []
        s0_reverted: list[int] = []
        s0_released: list[int] = []
        follower_free = [0]

        cont_batch = ScheduledRequests()
        cont_batch._k31_pp_proposals = (growing,)
        cont_batch._k31_ctx_chunks = {42: (64, 64, ())}
        cont_batch._k31_ctx_lookup_points = {}
        cont_batch._k31_reused_ctx = (42,)
        cont_batch._k31_async_claims = True

        follower_reverted: list[int] = []
        follower_sched = SimpleNamespace(
            _k31_pp_forced_batch=(cont_batch, []),
            _k31_pp_votes=[],
            _k31_pp_executor=None,
            _sched_iter=0,
            _reuse_probes={},
            _failed_requests=[],
            kv_cache_manager=SimpleNamespace(
                is_request_active=lambda rid: rid == 41,
                revert_unexecuted_context_chunk=lambda r: follower_reverted.append(r.request_id),
            ),
            draft_kv_cache_manager=None,
            release_context_admission=lambda _r: pytest.fail(
                "continuation refusal must not free committed prefix"
            ),
            _prepare_context_pair=lambda _req: True,
            _try_allocate_context=lambda _req, _tokens: follower_free[0] > 0,
            _suspend_request=lambda req: follower_suspended.append(req.request_id),
        )
        # Seed a stale pre-resize cap from an earlier executed chunk on the follower; refusal must
        # NOT revert it when the follower failed to allocate this continuation chunk.
        growing.py_ctx_pre_resize_cap = 64
        follower_out = KVCacheV2Scheduler.schedule_request(
            follower_sched, [active_victim, growing], set()
        )
        assert follower_out.paused_requests == []
        assert follower_suspended == []
        assert cont_batch._k31_admission_refused == {42}
        assert growing.py_ctx_pre_resize_cap is None

        # Settling the continuation refusal reverts only the unexecuted chunk resize on Stage 0
        # (which actually grew the cache), and never touches the refusing follower.
        s0_growing = SimpleNamespace(**vars(growing))
        s0_growing.py_ctx_pre_resize_cap = 64
        s0_growing._k31_pp_grew_managers = ("kv_cache_manager",)
        comm = _FakeIallreduceComm(2)
        s0_cont_batch = ScheduledRequests()
        s0_cont_batch._k31_pp_proposals = (s0_growing,)
        s0_cont_batch._k31_ctx_chunks = {42: (64, 64, ())}
        s0_cont_batch._k31_reused_ctx = (42,)
        s0_cont_sched = SimpleNamespace(
            _k31_pp_votes=[],
            kv_cache_manager=SimpleNamespace(
                revert_unexecuted_context_chunk=lambda r: s0_reverted.append(r.request_id)
            ),
            draft_kv_cache_manager=None,
            release_context_admission=lambda r: s0_released.append(r.request_id),
        )
        _run_both(
            lambda: pp_runtime._queue_pp_admissions(
                s0_cont_sched, s0_cont_batch, SimpleNamespace(pp_comm=comm.make_rank_view(0))
            ),
            lambda: pp_runtime._queue_pp_admissions(
                follower_sched, cont_batch, SimpleNamespace(pp_comm=comm.make_rank_view(1))
            ),
        )
        assert (
            pp_runtime._finish_pp_admissions(s0_cont_sched, wait_all=True, record_rejected=True)
            == 1
        )
        assert pp_runtime._finish_pp_admissions(follower_sched, wait_all=True) == 1
        assert s0_reverted == [42] and s0_released == [] and follower_reverted == []
        assert s0_growing.context_current_position == 64 and growing.context_current_position == 64
        assert getattr(s0_growing, "_k31_pp_reserved_chunk", None) is None
        assert getattr(growing, "_k31_pp_reserved_chunk", None) is None

        # When Stage 0 explicitly suspends a request (e.g. separate draft KV pool), that exact
        # suspension list is serialized and applied on followers before context allocation.
        s0_susp_sched = SimpleNamespace(_k31_pp_suspended_ids={41})
        tok_susp = pp_runtime._PP_ADMISSION_SCHEDULER.set(s0_susp_sched)
        try:
            susp_batch = ScheduledRequests()
            susp_wire = SerializableSchedulerOutput.from_scheduler_result(susp_batch, [], 0)
        finally:
            pp_runtime._PP_ADMISSION_SCHEDULER.reset(tok_susp)
        assert susp_wire._k31_pp_suspended_ids == (41,)
        assert s0_susp_sched._k31_pp_suspended_ids is None
        susp_rebuilt, _, _ = susp_wire.to_scheduler_result([active_victim])
        assert susp_rebuilt._k31_pp_suspended_ids == (41,)

        follower_sched._k31_pp_forced_batch = (susp_rebuilt, [])
        susp_out = KVCacheV2Scheduler.schedule_request(
            follower_sched, [active_victim, growing], set()
        )
        assert [r.request_id for r in susp_out.paused_requests] == [41]
        assert follower_suspended == [41]

        # Once pages free on the follower, retrying the continuation vote agrees on all stages.
        follower_free[0] = 1
        cont_batch._k31_admission_refused = set()
        follower_sched._k31_pp_forced_batch = (cont_batch, [])
        KVCacheV2Scheduler.schedule_request(follower_sched, [active_victim, growing], set())
        assert cont_batch._k31_admission_refused == set()
        _run_both(
            lambda: pp_runtime._queue_pp_admissions(
                s0_cont_sched, s0_cont_batch, SimpleNamespace(pp_comm=comm.make_rank_view(0))
            ),
            lambda: pp_runtime._queue_pp_admissions(
                follower_sched, cont_batch, SimpleNamespace(pp_comm=comm.make_rank_view(1))
            ),
        )
        assert pp_runtime._finish_pp_admissions(s0_cont_sched, wait_all=True) == 0
        assert pp_runtime._finish_pp_admissions(follower_sched, wait_all=True) == 0
        assert growing._k31_pp_reserved_chunk == (64, 64, ())


@pytest.mark.cpu_only
def test_pp_lone_continuation_avoids_empty_bubble_while_overlapped_uses_lookahead():
    """Lone continuations schedule immediately with sync agreement; overlapped ones stay async."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ScheduleAction

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

        def _make_req(rid: int, *, first: bool, reserved=None, pos: int = 64):
            return SimpleNamespace(
                request_id=rid,
                py_request_id=rid,
                context_current_position=pos,
                context_chunk_size=64,
                context_remaining_length=128,
                is_context_init_state=True,
                is_first_context_chunk=first,
                is_last_context_chunk=False,
                is_dummy_request=False,
                py_served_prefix_end=0,
                py_ctx_pre_resize_cap=None,
                py_draft_ctx_pre_resize_cap=None,
                draft_tokens=[],
                py_draft_tokens=None,
                _k31_pp_reserved_chunk=reserved,
            )

        reverted_s0: list[int] = []
        reverted_f: list[int] = []
        sched = SimpleNamespace(
            max_num_tokens=128,
            max_num_requests=8,
            _prefix_wait_planner=None,
            _ctx_shortest_first=False,
            _ctx_starvation_iterations=None,
            _stalled_schedules=0,
            _k31_pp_votes=[],
            _k31_pp_seq_slots=None,
            _starved_ctx_shares=lambda starved, _b: [0] * len(starved),
            _has_context_chunk_budget=lambda budget: budget.remaining_tokens > 0,
            _first_chunk_waits_for_budget=lambda _r, _b: False,
            is_request_in_schedulable_state=lambda _r: False,
            kv_cache_manager=SimpleNamespace(
                mapping=SimpleNamespace(pp_size=2),
                index_mapper=None,
                revert_unexecuted_context_chunk=lambda r: reverted_s0.append(r.request_id),
            ),
            draft_kv_cache_manager=None,
            _try_schedule_context=lambda req, _b, _p, _cap: (
                setattr(req, "py_ctx_pre_resize_cap", req.context_current_position)
                or (ScheduleAction.SCHEDULED, req.context_chunk_size, 0)
            ),
        )

        def _inner_sched(_s, reqs, inflight):
            chosen = [r for r in reqs if r.request_id not in inflight and r.is_context_init_state]
            for r in chosen:
                if not r.is_first_context_chunk:
                    r.py_ctx_pre_resize_cap = r.context_current_position
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=chosen,
                generation_requests=[],
                paused_requests=[],
                recompute_paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=[],
                num_fitting_requests=len(chosen),
            )

        # Case 1: Lone unreserved continuation executes immediately (zero empty-forward bubble)
        # and is tagged as a sync continuation claim on SerializableSchedulerOutput.
        lone_cont = _make_req(71, first=False, reserved=None, pos=64)
        proposals: list = []
        out_lone = pp_runtime._schedule_pp_context(
            sched, [lone_cont], set(), _inner_sched, proposals
        )
        assert [r.request_id for r in out_lone.context_requests] == [71]
        assert proposals == []
        assert lone_cont._k31_pp_grew_managers == ("kv_cache_manager",)

        s0_batch = ScheduledRequests()
        s0_batch.reset_context_requests([lone_cont])
        tok_s = pp_runtime._PP_ADMISSION_SCHEDULER.set(sched)
        tok_p = pp_runtime._PP_LOOKAHEAD.set(proposals)
        try:
            wire = SerializableSchedulerOutput.from_scheduler_result(s0_batch, [], 1)
        finally:
            pp_runtime._PP_LOOKAHEAD.reset(tok_p)
            pp_runtime._PP_ADMISSION_SCHEDULER.reset(tok_s)
        assert wire._k31_sync_ctx_claims == (71,)
        assert wire._k31_reused_ctx == ()

        # Follower refusal on the sync continuation rolls back Stage 0 cleanly without crashing
        # and without reverting a stale pre-resize cap on the refusing follower.
        f_cont = _make_req(71, first=False, reserved=None, pos=64)
        f_cont.py_ctx_pre_resize_cap = 32
        f_batch, _, _ = wire.to_scheduler_result([f_cont])
        assert f_batch._k31_sync_ctx_claims == (71,)
        f_sched = SimpleNamespace(
            _k31_pp_forced_batch=(f_batch, []),
            _k31_pp_votes=[],
            _k31_pp_executor=None,
            _sched_iter=0,
            _reuse_probes={},
            _failed_requests=[],
            kv_cache_manager=SimpleNamespace(
                is_request_active=lambda _rid: False,
                revert_unexecuted_context_chunk=lambda r: reverted_f.append(r.request_id),
            ),
            draft_kv_cache_manager=None,
            _prepare_context_pair=lambda _r: True,
            _try_allocate_context=lambda _r, _t: False,
            _suspend_request=lambda _r: None,
        )
        KVCacheV2Scheduler.schedule_request(f_sched, [f_cont], set())
        assert f_batch._k31_admission_refused == {71}
        assert f_cont.py_ctx_pre_resize_cap is None

        ag_barrier = threading.Barrier(2, timeout=5.0)
        ag_slots: list = [None, None]

        def _ag(rank, val):
            ag_slots[rank] = val
            ag_barrier.wait()
            res = list(ag_slots)
            ag_barrier.wait()
            return res

        _run_both(
            lambda: pp_runtime._agree_pp_context_reuse(
                sched,
                s0_batch,
                SimpleNamespace(pp_comm=None, pp_allgather=lambda v: _ag(0, v)),
                reuse_ids=s0_batch._k31_sync_ctx_claims,
            ),
            lambda: pp_runtime._agree_pp_context_reuse(
                f_sched,
                f_batch,
                SimpleNamespace(pp_comm=None, pp_allgather=lambda v: _ag(1, v)),
                reuse_ids=f_batch._k31_sync_ctx_claims,
            ),
        )
        assert s0_batch.context_requests == [] and f_batch.context_requests == []
        assert reverted_s0 == [71] and reverted_f == []

        # Case 2: When resident forward work exists, an unreserved continuation stays in async
        # lookahead proposals so steady-state multi-request PP4 pays zero blocking collective.
        resident = _make_req(72, first=True, reserved=(0, 64, ()), pos=0)
        overlapped_cont = _make_req(73, first=False, reserved=None, pos=64)
        proposals2: list = []
        out_overlap = pp_runtime._schedule_pp_context(
            sched, [resident, overlapped_cont], set(), _inner_sched, proposals2
        )
        assert [r.request_id for r in out_overlap.context_requests] == [72]
        assert [r.request_id for r in proposals2] == [73]
        assert overlapped_cont._k31_pp_grew_managers == ("kv_cache_manager",)

        # Case 3: Asymmetric vote completion in mixed-batch follower replay under a constrained
        # token budget. Stage 0 sees req A (id=81) still pending and schedules req B (id=82) +
        # generation req G (id=83). Follower observes A's vote complete before replay; Stage-0
        # pending/selected filtering prevents A from stealing B's budget, and missing B raises.
        req_a_s0 = _make_req(81, first=True, reserved=None, pos=0)
        req_a_s0._k31_pp_pending = True
        req_b_s0 = _make_req(82, first=False, reserved=None, pos=64)
        req_g_s0 = SimpleNamespace(
            request_id=83,
            py_request_id=83,
            is_context_init_state=False,
            is_dummy_request=False,
        )
        s0_mixed_sched = SimpleNamespace(_k31_pp_s0_pending_ids={81}, _k31_pp_suspended_ids=set())
        s0_mixed_batch = ScheduledRequests()
        s0_mixed_batch.reset_context_requests([req_b_s0])
        s0_mixed_batch.generation_requests = [req_g_s0]
        tok_ms = pp_runtime._PP_ADMISSION_SCHEDULER.set(s0_mixed_sched)
        try:
            mixed_wire = SerializableSchedulerOutput.from_scheduler_result(s0_mixed_batch, [], 2)
        finally:
            pp_runtime._PP_ADMISSION_SCHEDULER.reset(tok_ms)
        assert mixed_wire._k31_pp_s0_pending_ids == (81,)

        req_a_f = _make_req(81, first=True, reserved=None, pos=0)
        req_a_f._k31_pp_pending = True
        req_b_f = _make_req(82, first=False, reserved=None, pos=64)
        req_g_f = SimpleNamespace(
            request_id=83,
            py_request_id=83,
            is_context_init_state=False,
            is_dummy_request=False,
        )
        mixed_rebuilt, _, _ = mixed_wire.to_scheduler_result([req_a_f, req_b_f, req_g_f])
        assert mixed_rebuilt._k31_pp_s0_pending_ids == (81,)

        class _ReadyVote:
            def Test(self):
                return True

            def Wait(self):
                pass

        # Constrained token budget (64 tokens = fits only ONE context request): if A were not
        # excluded by _k31_pp_s0_pending_ids + s0_ctx_ids, A would consume the 64-token budget
        # before B and B would be dropped.
        def _budgeted_orig_sched(_self, reqs, _inflight):
            chosen_ctx = []
            rem = 64
            for r in reqs:
                if getattr(r, "is_context_init_state", False) and rem >= r.context_chunk_size:
                    chosen_ctx.append(r)
                    rem -= r.context_chunk_size
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=chosen_ctx,
                generation_requests=[
                    r for r in reqs if not getattr(r, "is_context_init_state", False)
                ],
                paused_requests=[],
                recompute_paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=[],
                num_fitting_requests=len(chosen_ctx) + 1,
            )

        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
        from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager

        saved_attrs = [
            (SerializableSchedulerOutput, "from_scheduler_result"),
            (SerializableSchedulerOutput, "to_scheduler_result"),
            (PyExecutor, "_pp_schedule_and_propagate"),
            (PyExecutor, "_update_v2_context_resources"),
            (SeqSlotManager, "prepare_resources"),
            (PyExecutor, "_revert_context_chunks"),
            (PyExecutor, "_revert_unexecuted_alloc"),
            (PyExecutor, "_fail_scheduler_requests"),
            (KVCacheV2Scheduler, "_try_schedule_context"),
            (KVCacheV2Scheduler, "_advance_ctx_srpt_clock"),
            (KVCacheV2Scheduler, "schedule_request"),
            (KVCacheV2Scheduler, "_suspend_request"),
            (KVCacheV2Scheduler, "_uncached_tokens"),
            (KVCacheV2Scheduler, "_split_starved_ctx"),
        ]
        saved_vals = [(cls, name, getattr(cls, name)) for cls, name in saved_attrs]
        try:
            KVCacheV2Scheduler.schedule_request = _budgeted_orig_sched
            monkeypatch.setattr(
                PyExecutor, "_k31_pp_v2_schedule_sync_patched", False, raising=False
            )
            pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
            f_mixed_sched = SimpleNamespace(
                _k31_pp_forced_batch=(mixed_rebuilt, []),
                _k31_pp_votes=[
                    (_ReadyVote(), np.array([0, 1, 1], dtype=np.int64), [(req_a_f, (0, 64, ()))])
                ],
                _k31_pp_executor=None,
                kv_cache_manager=SimpleNamespace(is_request_active=lambda _rid: False),
            )
            out_m = KVCacheV2Scheduler.schedule_request(
                f_mixed_sched, [req_a_f, req_b_f, req_g_f], set()
            )
            # A's vote settled cleanly to reserved, yet B got the constrained 64-token budget.
            assert req_a_f._k31_pp_reserved_chunk == (0, 64, ())
            assert [r.request_id for r in out_m.context_requests] == [82]
            assert [r.request_id for r in out_m.generation_requests] == [83]

            # If B cannot be allocated on the follower, mixed-batch replay raises instead of
            # silently running B without KV allocation.
            req_b_f.context_chunk_size = 128
            f_mixed_sched._k31_pp_forced_batch = (mixed_rebuilt, [])
            with pytest.raises(RuntimeError, match="mixed-batch context mismatch"):
                KVCacheV2Scheduler.schedule_request(
                    f_mixed_sched, [req_a_f, req_b_f, req_g_f], set()
                )
        finally:
            for cls, name, val in saved_vals:
                setattr(cls, name, val)
            monkeypatch.setattr(PyExecutor, "_k31_pp_v2_schedule_sync_patched", True, raising=False)

        # Case 4: Mixed-batch _k31_try_context enforces Stage 0's exact chunk size, reuse cap,
        # and snapshot boundaries even when filtering waiting requests would change native sizing.
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import BudgetTracker

        req_c = _make_req(84, first=False, reserved=None, pos=64)
        req_c.context_remaining_length = 8192
        req_c.context_chunk_size = 8192
        req_c.expect_snapshot_points = []
        alloc_sizes: list[int] = []
        mixed_ctx_sched = SimpleNamespace(
            _k31_pp_forced_mixed_chunks={84: (64, 4096, (4160,))},
            _k31_pp_forced_mixed_lookup={},
            kv_cache_manager=SimpleNamespace(
                tokens_per_block=64,
                _k31_pp_reuse_caps={84: 64},
                context_replay_tokens=lambda _r: 0,
            ),
            cross_kv_cache_manager=None,
            _prepare_context_pair=lambda _r: True,
            _try_allocate_context=lambda _r, n: (alloc_sizes.append(n) or True),
        )
        action, cost, chunking = KVCacheV2Scheduler._try_schedule_context(
            mixed_ctx_sched, req_c, BudgetTracker(8192, 4), lambda _r: False
        )
        assert action is ScheduleAction.SCHEDULED
        assert (cost, chunking) == (4096, True)
        assert req_c.context_chunk_size == 4096
        assert req_c.expect_snapshot_points == [4160]
        assert alloc_sizes == [4096]
        # Forced mixed replay also bypasses local starvation budget reservations.
        others, starved = KVCacheV2Scheduler._split_starved_ctx(mixed_ctx_sched, [req_c])
        assert others == [req_c] and starved == []

        # Case 5: Mixed-batch replay under recompute pressure replays Stage 0's recompute victims
        # before generation allocation, excludes surplus generations / unselected disagg transfers,
        # and validates exact set equality for Stage-0 generation membership.
        recomp_victim = _make_req(85, first=False, reserved=None, pos=64)
        gen_req_s0 = SimpleNamespace(
            request_id=86,
            py_request_id=86,
            is_context_init_state=False,
            is_dummy_request=False,
            is_disagg_generation_init_state=False,
        )
        surplus_gen_h = SimpleNamespace(
            request_id=87,
            py_request_id=87,
            is_context_init_state=False,
            is_dummy_request=False,
            is_disagg_generation_init_state=False,
        )
        unselected_disagg_d = SimpleNamespace(
            request_id=88,
            py_request_id=88,
            is_context_init_state=False,
            is_dummy_request=False,
            is_disagg_generation_init_state=True,
        )
        recomp_batch = ScheduledRequests()
        recomp_batch.generation_requests = [gen_req_s0]
        recomp_batch.recompute_paused_requests = [recomp_victim]
        recomp_free_pages = [0]
        recomp_calls: list[int] = []

        def _cap_sched(_self, reqs, _inflight):
            chosen_gen = []
            chosen_disagg = []
            for r in reqs:
                if getattr(r, "is_disagg_generation_init_state", False):
                    chosen_disagg.append(r)
                elif not getattr(r, "is_context_init_state", False) and recomp_free_pages[0] > 0:
                    recomp_free_pages[0] -= 1
                    chosen_gen.append(r)
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=[],
                generation_requests=chosen_gen,
                paused_requests=[],
                recompute_paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=chosen_disagg,
                num_fitting_requests=len(chosen_gen),
            )

        saved_vals5 = [(cls, name, getattr(cls, name)) for cls, name in saved_attrs]
        try:
            KVCacheV2Scheduler.schedule_request = _cap_sched
            monkeypatch.setattr(
                PyExecutor, "_k31_pp_v2_schedule_sync_patched", False, raising=False
            )
            pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
            f_recomp_sched = SimpleNamespace(
                _k31_pp_forced_batch=(recomp_batch, []),
                _k31_pp_votes=[],
                _k31_pp_executor=None,
                kv_cache_manager=SimpleNamespace(is_request_active=lambda _rid: False),
                _preempt_or_defer=lambda r, out_list: (
                    recomp_calls.append(r.request_id)
                    or out_list.append(r)
                    or recomp_free_pages.__setitem__(0, recomp_free_pages[0] + 2)
                    or True
                ),
            )
            # Even with 2 pages freed, surplus_gen_h (87) and unselected_disagg_d (88) must be
            # excluded so only Stage 0's exact generation set {86} is scheduled.
            out_r = KVCacheV2Scheduler.schedule_request(
                f_recomp_sched,
                [recomp_victim, gen_req_s0, surplus_gen_h, unselected_disagg_d],
                set(),
            )
            assert recomp_calls == [85]
            assert [r.request_id for r in out_r.generation_requests] == [86]
            assert out_r.fitting_disagg_gen_init_requests == []
            assert [r.request_id for r in out_r.recompute_paused_requests] == [85]
            assert recomp_free_pages[0] == 1

            # Missing generation allocation on follower raises instead of executing unallocated G.
            recomp_free_pages[0] = 0
            recomp_batch.recompute_paused_requests = []
            f_recomp_sched._k31_pp_forced_batch = (recomp_batch, [])
            with pytest.raises(RuntimeError, match="mixed-batch generation mismatch"):
                KVCacheV2Scheduler.schedule_request(f_recomp_sched, [gen_req_s0], set())
        finally:
            for cls, name, val in saved_vals5:
                setattr(cls, name, val)
            monkeypatch.setattr(PyExecutor, "_k31_pp_v2_schedule_sync_patched", True, raising=False)

        # Case 6: Direct-continuation retry restores per-pass counters so waiting requests do not
        # double-age across the two native schedule() calls within one executor iteration.
        retry_resident = _make_req(89, first=True, reserved=(0, 64, ()), pos=0)
        retry_cont = _make_req(90, first=False, reserved=None, pos=64)
        held_marker = SimpleNamespace(request_id=999)
        orig_demote_map = {90: 2}
        retry_sched = SimpleNamespace(
            max_num_tokens=128,
            max_num_requests=8,
            _prefix_wait_planner=None,
            _ctx_shortest_first=False,
            _ctx_starvation_iterations=None,
            _sched_iter=10,
            _oop_gate_iter=20,
            _ctx_srpt_pass=30,
            _ctx_demote_skips=orig_demote_map,
            _ctx_demote_released={90},
            _transfer_held_requests=[held_marker],
            _stalled_schedules=4,
            _k31_pp_votes=[],
            _k31_pp_seq_slots=None,
            _starved_ctx_shares=lambda starved, _b: [0] * len(starved),
            _has_context_chunk_budget=lambda budget: budget.remaining_tokens > 0,
            _first_chunk_waits_for_budget=lambda _r, _b: False,
            is_request_in_schedulable_state=lambda _r: False,
            kv_cache_manager=SimpleNamespace(
                mapping=SimpleNamespace(pp_size=2),
                index_mapper=None,
            ),
            draft_kv_cache_manager=None,
        )
        seen_on_calls: list[dict] = []

        def _retry_inner_sched(s, reqs, inflight):
            seen_on_calls.append(
                {
                    "rids": [r.request_id for r in reqs],
                    "sched_iter": s._sched_iter,
                    "oop_gate_iter": s._oop_gate_iter,
                    "srpt_pass": s._ctx_srpt_pass,
                    "demote_skips": s._ctx_demote_skips,
                    "demote_released": set(s._ctx_demote_released),
                    "held": list(s._transfer_held_requests),
                    "stalled": s._stalled_schedules,
                }
            )
            s._sched_iter += 1
            s._oop_gate_iter += 1
            s._ctx_srpt_pass += 1
            s._ctx_demote_skips = {k: v + 1 for k, v in s._ctx_demote_skips.items()}
            s._ctx_demote_released.intersection_update(r.py_request_id for r in reqs)
            s._transfer_held_requests = []
            if len(seen_on_calls) == 1:
                s._stalled_schedules += 1
                chosen = []
            else:
                s._stalled_schedules = 0
                chosen = [r for r in reqs if r.request_id == 90]
                for r in chosen:
                    r.py_ctx_pre_resize_cap = r.context_current_position
            return SchedulerOutput(
                encoder_requests=[],
                context_requests=chosen,
                generation_requests=[],
                paused_requests=[],
                recompute_paused_requests=[],
                failed_requests=[],
                fitting_disagg_gen_init_requests=[],
                num_fitting_requests=len(chosen),
            )

        proposals_retry: list = []
        out_retry = pp_runtime._schedule_pp_context(
            retry_sched, [retry_resident, retry_cont], set(), _retry_inner_sched, proposals_retry
        )
        assert [r.request_id for r in out_retry.context_requests] == [90]
        assert len(seen_on_calls) == 2
        # Second call observed the exact pre-first-call snapshot for every per-pass field.
        assert seen_on_calls[1]["sched_iter"] == 10
        assert seen_on_calls[1]["oop_gate_iter"] == 20
        assert seen_on_calls[1]["srpt_pass"] == 30
        assert seen_on_calls[1]["demote_skips"] is orig_demote_map
        assert seen_on_calls[1]["demote_released"] == {90}
        assert seen_on_calls[1]["held"] == [held_marker]
        assert seen_on_calls[1]["stalled"] == 4
        # Net effect after the single scheduling pass: each counter advanced exactly once.
        assert retry_sched._sched_iter == 11
        assert retry_sched._oop_gate_iter == 21
        assert retry_sched._ctx_srpt_pass == 31
        assert retry_sched._ctx_demote_skips == {90: 3}
        assert retry_sched._ctx_demote_released == {90}
        assert retry_sched._stalled_schedules == 0


@pytest.mark.cpu_only
def test_pp_aggregated_role_propagates_stage0_context_suspensions_end_to_end():
    """Aggregated PP (TRTLLM_DISAGG_ROLE unset) propagates Stage-0 self-suspensions to followers."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput
    from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
        monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
        monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")

        saved_attrs = [
            (SerializableSchedulerOutput, "from_scheduler_result"),
            (SerializableSchedulerOutput, "to_scheduler_result"),
            (PyExecutor, "_pp_schedule_and_propagate"),
            (PyExecutor, "_update_v2_context_resources"),
            (SeqSlotManager, "prepare_resources"),
            (PyExecutor, "_revert_context_chunks"),
            (PyExecutor, "_revert_unexecuted_alloc"),
            (PyExecutor, "_fail_scheduler_requests"),
            (KVCacheV2Scheduler, "_try_schedule_context"),
            (KVCacheV2Scheduler, "_advance_ctx_srpt_clock"),
            (KVCacheV2Scheduler, "schedule_request"),
            (KVCacheV2Scheduler, "_suspend_request"),
            (KVCacheV2Scheduler, "_uncached_tokens"),
            (KVCacheV2Scheduler, "_split_starved_ctx"),
        ]
        saved_vals = [(cls, name, getattr(cls, name)) for cls, name in saved_attrs]
        try:
            s0_suspended_calls: list[int] = []
            follower_suspended_calls: list[int] = []
            follower_free_pages = [0]

            def _stub_suspend(self, req):
                if getattr(self, "_is_stage0_stub", False):
                    s0_suspended_calls.append(int(req.request_id))
                else:
                    follower_suspended_calls.append(int(req.request_id))
                    follower_free_pages[0] += 1

            def _stub_schedule_request(self, active_reqs, inflight):
                if getattr(self, "_is_stage0_stub", False):
                    # Stage 0 self-suspends continuation 91 (not added to paused_requests, matching
                    # scheduler_v2.py context self-suspensions) and schedules generation 92.
                    for r in active_reqs:
                        if r.request_id == 91:
                            self._suspend_request(r)
                    gens = [r for r in active_reqs if r.request_id == 92]
                    return SchedulerOutput(
                        encoder_requests=[],
                        context_requests=[],
                        generation_requests=gens,
                        paused_requests=[],
                        recompute_paused_requests=[],
                        failed_requests=[],
                        fitting_disagg_gen_init_requests=[],
                        num_fitting_requests=len(gens),
                    )
                # Follower native schedule only fits generation 92 if suspension freed a page.
                gens = []
                for r in active_reqs:
                    if r.request_id == 92 and follower_free_pages[0] > 0:
                        follower_free_pages[0] -= 1
                        gens.append(r)
                return SchedulerOutput(
                    encoder_requests=[],
                    context_requests=[],
                    generation_requests=gens,
                    paused_requests=[],
                    recompute_paused_requests=[],
                    failed_requests=[],
                    fitting_disagg_gen_init_requests=[],
                    num_fitting_requests=len(gens),
                )

            wire_box: list = []

            def _stub_orig_pp_sched_prop(self, _microbatch_id: int):
                if self._pp_rank_schedules():
                    out = KVCacheV2Scheduler.schedule_request(
                        self.scheduler, self.active_requests, set()
                    )
                    sb = ScheduledRequests()
                    sb.generation_requests = list(out.generation_requests)
                    sb.paused_requests = list(out.paused_requests)
                    wire = SerializableSchedulerOutput.from_scheduler_result(
                        sb, [], len(sb.generation_requests)
                    )
                    wire_box.append(wire)
                    return sb, [], len(sb.generation_requests), False
                rebuilt, fitting, num_fit = wire_box[0].to_scheduler_result(self.active_requests)
                return rebuilt, fitting, num_fit, False

            KVCacheV2Scheduler._suspend_request = _stub_suspend
            KVCacheV2Scheduler.schedule_request = _stub_schedule_request
            PyExecutor._pp_schedule_and_propagate = _stub_orig_pp_sched_prop
            monkeypatch.setattr(
                PyExecutor, "_k31_pp_v2_schedule_sync_patched", False, raising=False
            )
            pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

            cont_s0 = SimpleNamespace(
                request_id=91,
                py_request_id=91,
                context_current_position=64,
                context_chunk_size=64,
                context_remaining_length=128,
                is_context_init_state=True,
                is_first_context_chunk=False,
                is_last_context_chunk=False,
                is_dummy_request=False,
                py_served_prefix_end=0,
            )
            gen_s0 = SimpleNamespace(
                request_id=92,
                py_request_id=92,
                is_context_init_state=False,
                is_dummy_request=False,
            )
            s0_sched = SimpleNamespace(_is_stage0_stub=True)
            s0_sched._suspend_request = lambda req: KVCacheV2Scheduler._suspend_request(
                s0_sched, req
            )
            s0_exec = SimpleNamespace(
                _is_kv_manager_v2=True,
                enable_attention_dp=True,
                dist=SimpleNamespace(has_pp=True, pp_size=2, cp_size=1, is_first_pp_rank=True),
                scheduler=s0_sched,
                active_requests=[cont_s0, gen_s0],
                _wait_for_model_engine_input_copy=lambda: None,
                _pp_rank_schedules=lambda: True,
            )
            # Run Stage 0 through the patched PyExecutor._pp_schedule_and_propagate without
            # setting any ContextVar by hand.
            PyExecutor._pp_schedule_and_propagate(s0_exec, 0)
            assert s0_suspended_calls == [91]
            assert wire_box[0]._k31_pp_suspended_ids == (91,)

            cont_f = SimpleNamespace(**vars(cont_s0))
            gen_f = SimpleNamespace(**vars(gen_s0))
            f_sched = SimpleNamespace(
                _is_stage0_stub=False,
                _k31_pp_votes=[],
                kv_cache_manager=SimpleNamespace(is_request_active=lambda rid: rid == 91),
            )
            f_sched._suspend_request = lambda req: KVCacheV2Scheduler._suspend_request(f_sched, req)
            f_exec = SimpleNamespace(
                _is_kv_manager_v2=True,
                enable_attention_dp=True,
                dist=SimpleNamespace(has_pp=True, pp_size=2, cp_size=1, is_first_pp_rank=False),
                scheduler=f_sched,
                active_requests=[cont_f, gen_f],
                _wait_for_model_engine_input_copy=lambda: None,
                _pp_rank_schedules=lambda: False,
            )
            PyExecutor._pp_schedule_and_propagate(f_exec, 0)
            f_out = KVCacheV2Scheduler.schedule_request(f_sched, [cont_f, gen_f], set())
            assert follower_suspended_calls == [91]
            assert [r.request_id for r in f_out.generation_requests] == [92]
            assert [r.request_id for r in f_out.paused_requests] == [91]
        finally:
            for cls, name, val in saved_vals:
                setattr(cls, name, val)
            monkeypatch.setattr(PyExecutor, "_k31_pp_v2_schedule_sync_patched", True, raising=False)


@pytest.mark.cpu_only
def test_pp_pool_alignment_uses_real_is_local_recurrent_layer_predicate():
    """Patched _allocate_cache_pools classifies MLA vs KDA pools and caps SSM via real MRO predicate."""
    from tensorrt_llm import _utils as utils_mod
    from tensorrt_llm._torch import distributed as dist_mod
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        KimiK3DSAHybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaRole,
    )

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("TRTLLM_K31_PP_STAGE0_CACHE_MARGIN", raising=False)
        captured: list[dict] = []

        class _FakeCache:
            cache_tier_list = [0]
            num_locality_domains = 1
            buffer_grouping = [
                [SimpleNamespace(layer_id=0)],  # local 0 -> global 0 (KDA/SSM)
                [SimpleNamespace(layer_id=1)],  # local 1 -> global 1 (MLA/KV)
            ]

            def get_storage_statistics(self, _lvl):
                return [SimpleNamespace(total=64), SimpleNamespace(total=128)]

            def get_life_cycle_pool_group_indices(self, _lvl):
                return [0, 1]

            def shutdown(self):
                pass

        fake_cache = _FakeCache()
        orig_alloc = KVCacheManagerV2._allocate_cache_pools
        try:
            monkeypatch.setattr(
                KVCacheManagerV2, "_k31_pp_pool_align_patched", False, raising=False
            )
            monkeypatch.setattr(
                KVCacheManagerV2,
                "_allocate_cache_pools",
                lambda self, *a, **kw: fake_cache,
            )
            monkeypatch.setattr(utils_mod, "mpi_world_size", lambda: 2)
            monkeypatch.setattr(
                dist_mod.Distributed,
                "get",
                staticmethod(
                    lambda m: SimpleNamespace(
                        rank=m.rank,
                        is_first_pp_rank=m.pp_rank == 0,
                        pp_allgather=lambda v: [v, v],
                    )
                ),
            )
            monkeypatch.setattr(
                pp_runtime,
                "_align_pp_pool_level",
                lambda cache, lvl, dist, get_totals, *, role_caps=None, read_hot_layout=None: (
                    captured.append({"totals": get_totals(lvl), "role_caps": role_caps})
                ),
            )
            monkeypatch.setattr(pp_runtime, "_prewarm_pp_kv_stream_pool", lambda *_a, **_kw: None)
            pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

            mgr = object.__new__(KimiK3DSAHybridCacheManager)
            mgr.mapping = Mapping(world_size=2, rank=0, tp_size=1, pp_size=2)
            mgr.is_estimating_kv_cache = False
            mgr.is_draft = False
            mgr.pp_layers = [0, 1]
            mgr._mamba_layer_mask = [True, False]
            mgr._unified_draft_layer_specs = {}
            mgr.conv_state_dtype = torch.bfloat16

            conv_bytes = 256
            cfg = SimpleNamespace(
                cache_tiers=[],
                layers=[
                    SimpleNamespace(
                        layer_id=0,
                        buffers=[
                            SimpleNamespace(role=MambaRole.SSM_STATE, size=4096),
                            SimpleNamespace(role=MambaRole.CONV_STATE, size=conv_bytes),
                        ],
                    ),
                    SimpleNamespace(
                        layer_id=1,
                        buffers=[SimpleNamespace(role=None, size=2048)],
                    ),
                ],
            )
            out_cache = KVCacheManagerV2._allocate_cache_pools(
                mgr, cfg, event_manager=None, cold_page_codec=None
            )
            assert out_cache is fake_cache
            assert len(captured) == 1
            assert captured[0]["totals"] == {"ssm": 64, "kv": 128}
            conv_elems = conv_bytes // 2
            expected_cap = (2**31 - conv_elems - 1) // conv_elems
            assert captured[0]["role_caps"] == {"ssm": expected_cap}
        finally:
            KVCacheManagerV2._allocate_cache_pools = orig_alloc
            KVCacheManagerV2._k31_pp_pool_align_patched = True


@pytest.mark.cpu_only
def test_pp_post_poll_ctx_first_arrival_defers_across_8slot_outage_and_recovers():
    """A first claim must wait for recovery even if a stale ring vote still allows admission."""

    from mpi4py import MPI

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
        monkeypatch.setenv("TRTLLM_K31_PP_AGREE_REUSE", "0")
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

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

        hcomm = _FakeIallreduceComm(2)
        acomm = _FakeIallreduceComm(2)
        ready = [True, True]
        txs = []
        for r in (0, 1):
            tx = SimpleNamespace(
                _agent_recovery=True,
                _local_agent_ready=(lambda idx=r: ready[idx]),
                _k31_pp_health_comm=hcomm.make_rank_view(r),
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

        # A newly fenced peer is still reported as healthy for eight polls.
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

        dists = [SimpleNamespace(pp_comm=acomm.make_rank_view(r)) for r in (0, 1)]

        def vote():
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

        # Vote down new claims during stale polls without charging a refusal.
        for _ in range(7):
            (r0, _), (r1, _) = _run_both(
                lambda: pp_runtime._advance_pp_health_ring(txs[0], set()),
                lambda: pp_runtime._advance_pp_health_ring(txs[1], set()),
            )
            txs[0]._ctx_agent_ready = r0
            txs[1]._ctx_agent_ready = r1
            assert txs[0]._ctx_agent_ready is True and txs[1]._ctx_agent_ready is True
            vote()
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

            # Only the continuation incurs a genuine stall.
            req_cont = SimpleNamespace(
                request_id=702,
                is_first_context_chunk=False,
                py_served_prefix_end=0,
                is_dummy_request=False,
            )
            KVCacheV2Scheduler.schedule_request(s0_hold_sched, [reqs[0], req_cont], set())
            assert seen_inner[-1] == [702]
            assert s0_hold_sched._stalled_schedules == 1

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

        vote()
        assert pp_runtime._finish_pp_admissions(scheds[0], record_rejected=True) == 0
        assert pp_runtime._finish_pp_admissions(scheds[1]) == 0
        assert reqs[0]._k31_pp_reserved_chunk == (0, 64, ())
        assert reqs[1]._k31_pp_reserved_chunk == (0, 64, ())

        # Synchronous admission must defer without advancing refusal counters.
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

        # Outside the context role, recovery keeps the native PP consensus.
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


@pytest.mark.cpu_only
def test_pp_broadcaster_dup_consensus_and_shutdown_cleanup():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
        K31ConversationPrefixADPRouter,
        K31DeltaRequestBroadcaster,
    )

    with pytest.MonkeyPatch.context() as monkeypatch:
        pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
        prefix_router = K31ConversationPrefixADPRouter.__new__(K31ConversationPrefixADPRouter)
        prefix_router.reads_prompt_tokens = True
        adp_exec = SimpleNamespace(
            enable_attention_dp=True,
            _disable_mpi=False,
            adp_router=prefix_router,
        )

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
            if ag_calls_partial[0] == 1:
                return [local_val, local_val]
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
                local_val if isinstance(local_val, tuple) else True,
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("shortest,aging", [(False, None), (True, None), (True, 128)])
def test_pp_reserves_next_budget_without_trimming_forward(monkeypatch, shortest, aging):
    from tensorrt_llm._torch.pyexecutor.resource_manager import SlotManager

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()

    def request(rid, size, first):
        return SimpleNamespace(
            request_id=rid,
            py_request_id=rid,
            context_chunk_size=size,
            context_current_position=1024,
            is_context_init_state=True,
            is_first_context_chunk=first,
            is_last_context_chunk=False,
            py_served_prefix_end=0,
            is_dummy_request=False,
            expect_snapshot_points=[32768],
        )

    executing = [request(1, 4096, False), request(2, 4096, True)]
    executing[0]._k31_pp_reserved_chunk = (1024, 4096, (32768,))
    executing[1]._k31_pp_reserved_chunk = (1024, 4096, (32768,))
    fresh = [request(3, 2048, True), request(4, 6144, True), request(5, 2048, True)]

    def schedule(scheduler, rows, inflight):
        assert rows == executing
        return SchedulerOutput(
            encoder_requests=[],
            context_requests=rows,
            generation_requests=[],
            paused_requests=[],
            fitting_disagg_gen_init_requests=[],
            num_fitting_requests=len(rows),
        )

    def reserve(req, budget, preempt, cap):
        assert not preempt(req)
        assert budget.can_fit_tokens(req.context_chunk_size)
        return ScheduleAction.SCHEDULED, req.context_chunk_size, True

    sched = SimpleNamespace(
        max_num_tokens=8192,
        max_num_requests=4,
        _ctx_shortest_first=shortest,
        _ctx_starvation_iterations=aging,
        _order_ctx_shortest_first=lambda rows: rows,
        _prefix_wait_planner=None,
        kv_cache_manager=SimpleNamespace(mapping=SimpleNamespace(pp_size=4)),
        _split_starved_ctx=lambda rows: (rows, [])
        if aging is not None
        else pytest.fail("aging disabled"),
        _starved_ctx_shares=lambda rows, budget: [],
        _has_context_chunk_budget=lambda b: b.remaining_tokens > 0,
        _first_chunk_waits_for_budget=lambda r, b: False,
        _try_schedule_context=reserve,
    )
    proposals = []
    actual = pp_runtime._schedule_pp_context(
        sched, [*executing, *fresh], set(), schedule, proposals
    )
    assert actual.context_requests == executing and proposals == fresh[:2]
    batch = ScheduledRequests()
    batch.context_requests_chunking = executing.copy()
    slots = SlotManager(8)
    slots.add_slot(90)
    slots.remove_slot(90)
    sched._k31_pp_seq_slots = slots
    check = pp_runtime._PP_ADMISSION_SCHEDULER.set(sched)
    ahead = pp_runtime._PP_LOOKAHEAD.set(proposals)
    try:
        wire = SerializableSchedulerOutput.from_scheduler_result(batch, [], len(executing))
    finally:
        pp_runtime._PP_LOOKAHEAD.reset(ahead)
        pp_runtime._PP_ADMISSION_SCHEDULER.reset(check)
    follower, _, _ = wire.to_scheduler_result([*executing, *fresh])
    assert follower.context_requests == executing and follower._k31_pp_proposals == tuple(proposals)
    assert follower._k31_reused_ctx == (3, 4)
    follower_slots = SlotManager(8)
    assert follower._k31_pp_claim_slots == {
        r.request_id: slots.get_slot(r.request_id) for r in proposals
    }
    pp_runtime._queue_pp_admissions(
        SimpleNamespace(_k31_pp_seq_slots=follower_slots),
        follower,
        SimpleNamespace(pp_comm=SimpleNamespace(Iallreduce=lambda *args, **kwargs: object())),
    )
    assert sum(r.context_chunk_size for r in follower.context_requests) == 8192
    assert all(r._k31_pp_pending for r in proposals)
    assert all(
        follower_slots.get_slot(r.request_id) == slots.get_slot(r.request_id) for r in proposals
    )


@pytest.mark.cpu_only
def test_pp_confirmed_chunk_survives_an_empty_attention_dp_peer(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    plan = (156487, 5214, (163840,))
    first = SimpleNamespace(request_id=1, context_chunk_size=5214, is_last_context_chunk=False)
    running = SimpleNamespace(request_id=2, context_chunk_size=1024, is_last_context_chunk=False)
    batch = ScheduledRequests()
    batch.context_requests_chunking = [first, running]
    batch._k31_dispatched_claims = [(first, plan)]
    reverted = []
    executor = SimpleNamespace(
        _is_kv_manager_v2=True,
        _kv_connector_moves_kv=False,
        enable_joint_kv_cache_reuse=False,
        _num_skipped_forward_ctx_chunks=0,
        _num_reverted_ctx_tokens=0,
        kv_cache_manager=SimpleNamespace(revert_unexecuted_context_chunk=reverted.append),
    )
    PyExecutor._revert_unexecuted_alloc(executor, batch)
    assert reverted == [running]
    assert first._k31_pp_reserved_chunk == plan
    assert batch.context_requests == [first, running]
    assert executor._num_skipped_forward_ctx_chunks == 2
    assert executor._num_reverted_ctx_tokens == 1024


@pytest.mark.cpu_only
@pytest.mark.parametrize("observer", ["scope", "hook", "override"])
def test_pp_prefill_options_through_eager_window_scopes(monkeypatch, observer):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep import (
        modeling,
    )
    from tensorrt_llm._torch.nccl_window_tensor_scope import install_eager_nccl_window_tensor_scopes

    layers = torch.nn.ModuleList()
    for idx in range(3):
        layer = modeling.K31Nvfp4DecoderLayer.__new__(modeling.K31Nvfp4DecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.layer_idx = idx
        layer.is_kda = True
        layers.append(layer)
    calls = []
    observed = []
    if observer == "hook":
        layers[1].register_forward_pre_hook(lambda _, args: observed.append(type(args[0])))
    elif observer == "override":
        original_forward = layers[1].forward

        def custom_forward(hidden, bank, count, metadata, *, capture=None, output=None):
            observed.append(type(hidden))
            return original_forward(hidden, bank, count, metadata, capture=capture, output=output)

        layers[1].forward = custom_forward
    install_eager_nccl_window_tensor_scopes(layers)

    def body(
        layer,
        hidden,
        bank,
        count,
        metadata,
        capture,
        *,
        output,
        defer_prefill_moe,
        fuse_shared_mx=False,
    ):
        pending = isinstance(hidden, modeling._K31PendingMoEParts)
        calls.append((pending, defer_prefill_moe, fuse_shared_mx))
        x = hidden.prefix if pending else hidden
        if defer_prefill_moe:
            return modeling._K31PendingMoEParts(x, x, x), count
        if output is not None:
            output.copy_(x)
        return x, count

    monkeypatch.setattr(modeling, "_run_dep_layer", body)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.ones((8192, 1))
    model = SimpleNamespace(
        layers=layers,
        _mapping=SimpleNamespace(is_first_pp_rank=lambda: True, is_last_pp_rank=lambda: False),
        _pp_packet=lambda _: (torch.empty(2, *x.shape), None),
        _pp_send=lambda *_: None,
        _pp_in_snapshots=0,
        _pp_layer_indices=[0, 1, 2],
        _pp_prefill_mix=True,
        _pp_shared_mx=True,
        _pp_spill_in=False,
        _pp_spill_out=False,
    )
    modeling.pp_prefill.run_pp_backbone(
        model,
        SimpleNamespace(num_ctx_tokens=8192, num_tokens=8192),
        inputs_embeds=x,
        is_skipped_layer=lambda _: False,
        needs_module_call=modeling._needs_module_call,
        run_layer=body,
        pending_moe_cls=modeling._K31PendingMoEParts,
        settle_moe_parts=lambda parts: parts.prefix,
        apply_attn_res=None,
        apply_attn_res_and_rmsnorm=None,
        native_layer_forward=modeling._NATIVE_DECODER_LAYER_FORWARD,
    )
    native = observer == "scope"
    assert calls == [(False, True, False), (native, native, False), (native, False, False)]
    assert observed == ([] if native else [torch.Tensor])


@pytest.mark.cpu_only
def test_pp_lookahead_side_stream_onboard_and_adoption():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        _PP_ONBOARD_SIDE_STREAM,
        KimiK3DSAHybridCacheManager,
    )

    mgr = object.__new__(KimiK3DSAHybridCacheManager)
    main_stream = SimpleNamespace(cuda_stream=101, device=torch.device("cpu"))
    pool = [SimpleNamespace(cuda_stream=200 + i, device=torch.device("cpu")) for i in range(4)]
    mgr._stream = main_stream
    mgr._pp_onboard_streams = pool
    mgr._pp_request_streams = {}
    mgr._pp_pass_streams = {}
    mgr._on_allocation_stream = set()
    kv_1 = SimpleNamespace(is_active=False, cuda_stream=200)
    kv_2 = SimpleNamespace(is_active=False, cuda_stream=201)
    mgr.kv_cache_map = {7: kv_1, 8: kv_2}

    # Consecutive passes must give independent batches different streams.
    req_1 = SimpleNamespace(py_request_id=7, is_dummy_request=False)
    req_2 = SimpleNamespace(py_request_id=8, is_dummy_request=False)
    tok1 = _PP_ONBOARD_SIDE_STREAM.set(1)
    try:
        mgr._place_on_allocation_stream(req_1, None)
    finally:
        _PP_ONBOARD_SIDE_STREAM.reset(tok1)
    tok2 = _PP_ONBOARD_SIDE_STREAM.set(2)
    try:
        mgr._place_on_allocation_stream(req_2, None)
    finally:
        _PP_ONBOARD_SIDE_STREAM.reset(tok2)
    assert mgr._cache_stream(7) == 200
    assert mgr._cache_stream(8) == 201
    assert mgr._cache_stream(7) != mgr._cache_stream(8)

    # Adopting req 7 moves only req 7 onto main_stream while req 8 stays on pool[1].
    mgr._adopt_pp_onboard_stream(SimpleNamespace(context_requests=[req_1]))
    assert 7 not in mgr._pp_request_streams
    assert kv_1.cuda_stream == 101
    assert mgr._cache_stream(8) == 201

    # Freeing a still-pending proposal clears tracking cleanly.
    with patch.object(KimiK3DSAHybridCacheManager.__mro__[1], "free_resources") as super_free:
        mgr.free_resources(req_2)
    assert 8 not in mgr._pp_request_streams
    super_free.assert_called_once()

    # Exception during super().prepare_context_cache must discard side-stream tracking.
    mgr._pp_request_streams[9] = pool[2]
    with patch.object(
        KimiK3DSAHybridCacheManager.__mro__[1],
        "prepare_context_cache",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            mgr.prepare_context_cache(SimpleNamespace(py_request_id=9))
    assert 9 not in mgr._pp_request_streams
