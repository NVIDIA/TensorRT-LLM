# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare indexed BT16 checkpoints with independently stopped context forwards."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_midchunk import KdaCheckpointPlan
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_prefill import kda_prefill
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_prefill_conv import (
    kda_prefill_conv,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 KDA prefill",
)
@pytest.mark.parametrize(
    "length,points,heads",
    [(20480, (16384, 19456), 96), (227, (1, 129), 4), (12281, (4096, 11257), 12)],
)
def test_midchunk_matches_stopped_prefill_bitwise(length, points, heads):
    torch.manual_seed(12017)
    device = torch.device("cuda")
    d = heads * 128

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    packed, weight = rand(length, 4 * d), rand(3 * d, 4)
    g, beta = rand(1, length, heads, 128), rand(1, length, heads)
    a, bias = torch.randn(heads, device=device), torch.randn(d, device=device)
    conv = rand(4, 3 * d, 3)
    # Interleaved physical rows as in a hybrid manager holding several KDA layers.
    backing = torch.randn(8, heads, 128, 128, device=device)
    ssm = backing[::2]
    untouched = backing[1::2].clone()
    ref_conv, ref_ssm = conv.clone(), ssm.clone()
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    initial = torch.tensor([True], device=device)
    plan = KdaCheckpointPlan.build([(0, j, p) for j, p in enumerate(points, 1)], [length], device)

    def run(lo, hi, pool, windows, plan=None):
        starts = torch.tensor([0, hi - lo], dtype=torch.int32, device=device)
        x = packed[lo:hi]
        if plan is not None:
            plan.store_conv(x, windows, slots, initial)
        q, k, v = kda_prefill_conv(x, weight, windows, starts, slots, initial, hi - lo)
        prefill = kda_prefill if plan is None else plan.prefill
        return prefill(
            q,
            k,
            v,
            g[:, lo:hi],
            beta[:, lo:hi],
            pool,
            slots,
            starts.long(),
            a,
            bias,
            128**-0.5,
            -5.0,
            "bt16",
            hi - lo,
            None,
            None,
        )

    if heads == 12:
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops import (
            _compile_prefill as compile_tail,
        )
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rubin_kda_prefill_ops import (
            _compile_prefill,
        )

        KdaCheckpointPlan.prewarm(ssm.device, -5.0)
        misses = _compile_prefill.cache_info().misses, compile_tail.cache_info().misses
    result = run(0, length, ssm, conv, plan)
    if heads == 12:
        assert misses == (_compile_prefill.cache_info().misses, compile_tail.cache_info().misses)
    for dest, point in enumerate((*points, length), 1):
        stopped_ssm, stopped_conv = ref_ssm.clone(), ref_conv.clone()
        ref = run(0, point, stopped_ssm, stopped_conv)
        slot = dest if point < length else 0
        assert torch.equal(conv[slot].view(torch.int16), stopped_conv[0].view(torch.int16))
        assert torch.equal(ssm[slot].view(torch.int32), stopped_ssm[0].view(torch.int32))
        assert torch.equal(result[:, :point].view(torch.int16), ref.view(torch.int16))
    assert torch.equal(backing[1::2], untouched)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 KDA prefill",
)
def test_ragged_checkpoints_sharing_partial_tiles():
    torch.manual_seed(1230)
    device = torch.device("cuda")
    lengths, heads = [97, 145], 4
    total = sum(lengths)
    q, k, v, g = torch.randn(4, 1, total, heads, 128, device=device, dtype=torch.bfloat16).unbind(0)
    beta = torch.randn(1, total, heads, device=device, dtype=torch.bfloat16)
    # Eight FP32 words of slot padding force the compact checkpoint staging path.
    storage = torch.randn(9, heads * 128 * 128 + 8, device=device)
    pool = storage[:, :-8].view(9, heads, 128, 128)
    before = storage.clone()
    live = torch.tensor([3, 8], device=device, dtype=torch.int32)
    cu = torch.tensor([0, lengths[0], total], device=device, dtype=torch.int64)
    a, b = torch.randn(heads, device=device), torch.randn(heads * 128, device=device)
    spec = [(0, 0, 1), (0, 1, 64), (0, 2, 65), (1, 4, 18), (1, 5, 21), (1, 6, 128)]
    plan = KdaCheckpointPlan.build(spec, lengths, device)
    args = (a, b, 128**-0.5, -5, "bt16")
    result = plan.prefill(q, k, v, g, beta, pool, live, cu, *args, max(lengths), None, None)
    raw = before[:, :-8].view_as(pool)
    for seq, dest, point in [*spec, (0, 3, lengths[0]), (1, 8, lengths[1])]:
        start = 0 if seq == 0 else lengths[0]
        part = slice(start, start + point)
        source = 3 if seq == 0 else 8
        state = raw[source : source + 1].clone()
        expected = kda_prefill(
            q[:, part],
            k[:, part],
            v[:, part],
            g[:, part],
            beta[:, part],
            state,
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.tensor([0, point], device=device, dtype=torch.int64),
            *args,
        )
        assert torch.equal(pool[dest].view(torch.int32), state[0].view(torch.int32))
        assert torch.equal(result[:, part].view(torch.int16), expected.view(torch.int16))
    assert torch.equal(storage[:, -8:], before[:, -8:])
    assert torch.equal(pool[7], raw[7])


@pytest.mark.cpu_only
def test_periodic_conversation_snapshot_gate_and_priority():
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__dep.modeling import (
        ModelingV2KimiK31ProMxfp4Sm103Dep,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_midchunk import (
        KdaMidchunkCacheMixin,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import PAGE_PRIORITY_DEFAULT
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig, MambaStateConfig

    cfg = KvCacheConfig(
        enable_block_reuse=True,
        block_reuse_config=BlockReuseConfig(policy="per_conversation", drop_extended_turns=True),
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=16384,
            additional_snapshot_offsets_from_start=[8192],
            additional_snapshot_offsets_from_end=[0, 1024],
        ),
    )
    assert cfg.mamba_state_config.periodic_snapshot_interval == 16384
    assert ModelingV2KimiK31ProMxfp4Sm103Dep.supports_periodic_conversation_snapshots is True

    mgr = object.__new__(KdaMidchunkCacheMixin)
    mgr._midchunk_enabled = True
    mgr.mapping = SimpleNamespace(pp_size=4)
    mgr.tokens_per_block = 64
    mgr.kv_cache_config = cfg
    req = SimpleNamespace(
        is_dummy=False,
        prompt_len=20480,
        expect_snapshot_points=[8192, 12288, 16384, 19456, 20480],
    )
    cb = mgr._context_priority_callback(req)
    ssm_lc = object()
    assert cb(8192 // 64 - 1, ssm_lc) == PAGE_PRIORITY_DEFAULT
    assert cb(16384 // 64 - 1, ssm_lc) == PAGE_PRIORITY_DEFAULT
    assert cb(20480 // 64 - 1, ssm_lc) == PAGE_PRIORITY_DEFAULT
    assert cb(19456 // 64 - 1, ssm_lc) < PAGE_PRIORITY_DEFAULT
    assert cb(12288 // 64 - 1, ssm_lc) < PAGE_PRIORITY_DEFAULT

    mgr._priority_stride = 2
    req.prompt_len = 36865
    req.expect_snapshot_points = [8192, 12288, 16384, 32768, 35841, 36865]
    cb = mgr._context_priority_callback(req)
    # With priority_stride=2 and prompt >= 32768: endpoint=55 > branch(12288)=45 >
    # from_start(8192)/stride(32768)=35 > odd_16k(16384)/from_end(35841)=29 (< offload floor 30).
    assert [cb((p - 1) // 64, ssm_lc) for p in req.expect_snapshot_points] == [
        35,
        45,
        29,
        35,
        29,
        55,
    ]
    # Short subagent prompts (< 32768) preserve their sole periodic anchor at 16384 (priority 35),
    # and sliding-window draft blocks inherit the exact priority of their covering SSM checkpoint.
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle

    sub_req = SimpleNamespace(
        is_dummy=False,
        prompt_len=24576,
        expect_snapshot_points=[8192, 16384, 23552, 24576],
    )
    sub_cb = mgr._context_priority_callback(sub_req)
    assert sub_cb(16384 // 64 - 1, ssm_lc) == 35
    assert sub_cb(24576 // 64 - 1, ssm_lc) == 55
    draft_lc = AttnLifeCycle(2048, 0)
    full_lc = AttnLifeCycle(None, 0)
    assert cb(35841 // 64, full_lc) == PAGE_PRIORITY_DEFAULT
    assert sub_cb(24576 // 64 - 1, draft_lc) == 55
    assert sub_cb(16384 // 64 - 1, draft_lc) == 35
    assert sub_cb(16384 // 64 - 1, full_lc) == 35
    # Higher odd periodic snapshots (e.g. 49152 = 3 * 16384) stay L0-only (< offload floor 30).
    assert cb(49152 // 64 - 1, ssm_lc) == 29

    # With BT16 prefill reuse alignment enabled on context-only requests, an unaligned
    # terminal SSM page with no shared interior checkpoint cannot be reused as a BT16
    # restart point; drop it below cold-tier offload priority while keeping the preceding
    # full-block fallback snapshot at endpoint priority (above periodic checkpoints).
    mgr._kda_prefill_reuse_alignment = 16
    req.is_context_only_request = True
    req.prompt_len = 36865
    req.expect_snapshot_points = [8192, 16384, 32768, 35840, 36864, 36865]
    cb = mgr._context_priority_callback(req)
    assert cb((36864 - 1) // 64, ssm_lc) == 55
    assert cb((36865 - 1) // 64, ssm_lc) == 0
    assert cb((35840 - 1) // 64, ssm_lc) == 29
    # Interior checkpoint sharing end_block preserves endpoint priority.
    req.prompt_len = 36895
    req.expect_snapshot_points = [8192, 16384, 32768, 35840, 36864, 36880, 36895]
    cb = mgr._context_priority_callback(req)
    assert cb((36895 - 1) // 64, ssm_lc) == 55
    # Aligned terminals retain endpoint priority.
    req.prompt_len = 36864
    req.expect_snapshot_points = [8192, 16384, 32768, 35840, 36864]
    cb = mgr._context_priority_callback(req)
    assert cb((36864 - 1) // 64, ssm_lc) == 55

    # Regression (P1): after prepare_context_cache moves interior points into
    # py_kda_internal_points before resize_context freezes AttnLifeCycle (draft)
    # priorities, the callback must union expect_snapshot_points | py_kda_internal_points.
    stripped = SimpleNamespace(
        is_dummy=False,
        is_context_only_request=True,
        prompt_len=36865,
        expect_snapshot_points=[8192, 12288, 16384, 32768, 35840, 36864, 36865],
        py_kda_internal_points=None,
    )
    cb_stripped = mgr._context_priority_callback(stripped)
    stripped.py_kda_internal_points = [8192, 12288, 16384, 32768, 35840, 36864]
    stripped.expect_snapshot_points = [36865]
    assert cb_stripped((36864 - 1) // 64, draft_lc) == 55
    assert cb_stripped((12288 - 1) // 64, draft_lc) == 45
    assert cb_stripped((12288 - 1) // 64, ssm_lc) == 45
    assert cb_stripped((32768 - 1) // 64, draft_lc) == 35
    assert cb_stripped((36865 - 1) // 64, draft_lc) == 29


@pytest.mark.cpu_only
def test_try_commit_blocks_preserves_fixed_periodic_and_from_start_anchors():
    """Skipping unaligned terminal commits must NOT fire when fallback lands on a fixed
    periodic (16384/32768) or from_start (8192) anchor, lest save_drop_plan drop it."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_midchunk import (
        KdaMidchunkCacheMixin,
    )
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig, MambaStateConfig

    class _SuperBase:
        def __init__(self):
            self.super_calls = []

        def try_commit_blocks(self, request, kv_cache=None):
            self.super_calls.append(request.prompt_len)

        def _mark_context_position_as_history(self, request, kv_cache):
            kv_cache.history_length = request.prompt_len

    class _Mgr(KdaMidchunkCacheMixin, _SuperBase):
        pass

    mgr = _Mgr()
    mgr._midchunk_enabled = True
    mgr.is_draft = False
    mgr.enable_block_reuse = True
    mgr.mapping = SimpleNamespace(pp_size=4)
    mgr.tokens_per_block = 64
    mgr._kda_prefill_reuse_alignment = 16
    mgr._kda_short_prefill_rows = 0
    mgr.conversation_manager = object()
    mgr.kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        block_reuse_config=BlockReuseConfig(policy="per_conversation", drop_extended_turns=True),
        mamba_state_config=MambaStateConfig(
            periodic_snapshot_interval=16384,
            additional_snapshot_offsets_from_start=[8192],
            additional_snapshot_offsets_from_end=[0, 1024],
        ),
    )

    def run_case(prompt_len):
        fallback = prompt_len - prompt_len % 64
        stopped = []
        kv = SimpleNamespace(
            num_committed_tokens=fallback,
            history_length=fallback,
            stop_committing=lambda: stopped.append(prompt_len),
        )
        req = SimpleNamespace(
            py_request_id=prompt_len,
            is_dummy_request=False,
            is_context_only_request=True,
            context_remaining_length=0,
            prompt_len=prompt_len,
            expect_snapshot_points=[fallback, prompt_len],
            py_kda_internal_points=None,
        )
        mgr.kv_cache_map = {prompt_len: kv}
        mgr.try_commit_blocks(req, kv)
        return bool(stopped)

    # Fixed periodic (16384) and from_start (8192) fallbacks MUST delegate to super().
    assert run_case(16401) is False
    assert run_case(8200) is False
    assert mgr.super_calls == [16401, 8200]
    # Non-fixed fallback (16960) skips unreusable terminal commit cleanly.
    assert run_case(17001) is True
    assert mgr.super_calls == [16401, 8200]
