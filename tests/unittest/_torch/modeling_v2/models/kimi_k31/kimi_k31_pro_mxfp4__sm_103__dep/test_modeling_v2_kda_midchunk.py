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
@pytest.mark.parametrize("length,points,heads", [(20480, (16384, 19456), 96), (227, (1, 129), 4)])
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

    result = run(0, length, ssm, conv, plan)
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
    assert [cb((p - 1) // 64, ssm_lc) for p in req.expect_snapshot_points] == [
        35,
        34,
        34,
        35,
        34,
        35,
    ]
