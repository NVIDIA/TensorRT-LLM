# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM103 TP PrefillTarget Q-split, small-context routing, and workspace sizing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp import (  # noqa: E501
    modeling as M,
)

pytestmark = pytest.mark.cpu_only


def _make_md(
    *,
    max_seq_len: int,
    max_num_tokens: int,
    max_num_requests: int = 20,
    chunked_prefill: bool = True,
    cache_reuse: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_seq_len=max_seq_len,
        max_num_tokens=max_num_tokens,
        max_num_requests=max_num_requests,
        runtime_features=SimpleNamespace(
            chunked_prefill=chunked_prefill,
            cache_reuse=cache_reuse,
        ),
    )


def _make_target(
    *,
    tp_rank: int = 0,
    tp_size: int = 4,
    ctx_workspace_rows: int = 1 << 20,
    prefill_logits_budget: int = 1 << 28,
    has_mla_decode: bool = True,
) -> M.PrefillTarget:
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        tp_rank=tp_rank,
        tp_size=tp_size,
        ctx_workspace_rows=ctx_workspace_rows,
        lat_dim=576,
        heads=64 // tp_size,
        v_dim=128,
        kv_lora=512,
        prefill_logits_budget=prefill_logits_budget,
        _mla_decode=object() if has_mla_decode else None,
    )
    target._ws_buf = None
    return target


def test_ctx_workspace_rows_scaling() -> None:
    """1M serving gets 2**20 rows (caches layer 35 up to 512K KV); <=256 max tokens skips alloc."""
    assert M._ctx_workspace_rows(_make_md(max_seq_len=1 << 20, max_num_tokens=8192)) == 1 << 20
    assert M._ctx_workspace_rows(_make_md(max_seq_len=131072, max_num_tokens=8192)) == 1 << 19
    assert (
        M._ctx_workspace_rows(
            _make_md(
                max_seq_len=32768,
                max_num_tokens=4096,
                chunked_prefill=False,
                cache_reuse=False,
            )
        )
        == 8192
    )
    assert M._ctx_workspace_rows(_make_md(max_seq_len=1 << 20, max_num_tokens=256)) == 0


def test_ctx_small_decode_routing_and_layer35_keep() -> None:
    """Small context steps route to direct decode; larger steps up to 512K KV keep layer 35."""
    dev = torch.device("cpu")
    target = _make_target(ctx_workspace_rows=1024, has_mla_decode=True)

    # Small context (tc=64 <= threshold(500)=256) routes to direct decode without kv_req/sched.
    small_step = dict(
        num_contexts=1,
        ctx_cached_tokens=436,
        num_ctx_tokens=64,
        cu_ctx_kv=torch.tensor([0, 500], dtype=torch.int64),
    )
    ctx_small = target._ctx_workspace(small_step, 64, dev)
    assert ctx_small.ws_buf is None
    assert ctx_small.sub_batches == [(0, 64)]
    assert ctx_small.sched == {}
    # Unpadded scratch omits 64-head zero padding on direct decode steps.
    s_small = target._scratch(64, torch.bfloat16, dev, pad_heads=False)
    assert tuple(s_small.fused_q.shape) == (64, 16, 576)

    # Medium context (tc=300 > threshold(500)=256, 2*500 <= 1024) uses workspace + keeps layer 35.
    med_step = dict(
        num_contexts=1,
        ctx_cached_tokens=200,
        num_ctx_tokens=300,
        cu_ctx_kv=torch.tensor([0, 500], dtype=torch.int64),
    )
    ctx_med = target._ctx_workspace(med_step, 300, dev)
    assert ctx_med.ws_buf is not None and ctx_med.ws_buf.shape == (500, 576)
    assert ctx_med.kept is not None and ctx_med.kept.shape == (500, 576)
    s_med = target._scratch(300, torch.bfloat16, dev, pad_heads=True)
    assert tuple(s_med.fused_q.shape) == (300, 64, 576)
    assert float(s_med.fused_q[:, 16:32].abs().max()) == 0.0

    # Overflow (n_kv=1200 > held=1024) routes to direct decode.
    ovf_step = dict(
        num_contexts=1,
        ctx_cached_tokens=800,
        num_ctx_tokens=400,
        cu_ctx_kv=torch.tensor([0, 1200], dtype=torch.int64),
    )
    ctx_ovf = target._ctx_workspace(ovf_step, 400, dev)
    assert ctx_ovf.ws_buf is None
    assert ctx_ovf.sub_batches == [(0, 400)]

    # Verify threshold scales monotonically with n_kv up to 1024.
    assert M._ctx_small_decode_threshold(32_768) == 288
    assert M._ctx_small_decode_threshold(330_000) == 578
    assert M._ctx_small_decode_threshold(1_048_576) == 1024


@pytest.mark.parametrize(
    "tp_size,tc,blocks_spec,expect_split",
    [
        # Below work threshold -> no split.
        (4, 128, [(0, 128, 0, 330_000)], False),
        (4, 512, [(0, 512, 0, 100_000)], False),
        # Above work threshold, uniform division.
        (4, 256, [(0, 256, 0, 330_000)], True),
        # Non-divisible long-context turn across two blocks.
        (4, 5755, [(0, 3000, 0, 330_000), (3000, 5755, 330_000, 660_000)], True),
        # TP16 where trailing rank has 0 local rows (tc=193, per=13, 15*13=195 > 193).
        (16, 193, [(0, 193, 0, 400_000)], True),
    ],
)
def test_ctx_q_split_and_ix_plan_partition(
    tp_size: int, tc: int, blocks_spec: list[tuple[int, int, int, int]], expect_split: bool
) -> None:
    """Every rank's local Q-split plan partitions [0, tc) cleanly and reconstructs [0, tc)."""
    blocks = []
    for t0, t1, k0, k1 in blocks_spec:
        blocks.append(
            SimpleNamespace(
                token_start=t0,
                token_end=t1,
                k_token_start=k0,
                k_token_end=k1,
                cu_seqlen_ks=torch.arange(t0, t1, dtype=torch.int32),
                cu_seqlen_ke=torch.arange(t0, t1, dtype=torch.int32) + 10,
            )
        )
    if not expect_split:
        target = _make_target(tp_rank=0, tp_size=tp_size)
        step = dict(indexer_prefill_q_split=None, indexer_blocks=blocks)
        assert target._ctx_q_split(step, tc) is None
        return

    per = (tc + tp_size - 1) // tp_size
    gathered_chunks = []
    covered_rows = []
    for rank in range(tp_size):
        target = _make_target(tp_rank=rank, tp_size=tp_size, prefill_logits_budget=1 << 28)
        step = dict(indexer_prefill_q_split=None, indexer_blocks=blocks)
        q_split = target._ctx_q_split(step, tc)
        assert q_split is not None and q_split.local_split is True
        assert q_split.per == per
        assert q_split.q_sizes is None
        plan = target._ix_plan(step, q_split)
        local_buf = torch.full((per,), -999, dtype=torch.int32)
        for pb in plan:
            for lo, hi, ks, ke in pb.tiles:
                assert q_split.q_begin <= lo < hi <= q_split.q_end
                assert torch.equal(ks, torch.arange(lo, hi, dtype=torch.int32))
                assert torch.equal(ke, torch.arange(lo, hi, dtype=torch.int32) + 10)
                local_buf[lo - q_split.q_begin : hi - q_split.q_begin] = ks
                covered_rows.extend(range(lo, hi))
        gathered_chunks.append(local_buf)

    assert covered_rows == list(range(tc))
    reconstructed = torch.cat(gathered_chunks, dim=0)[:tc]
    assert torch.equal(reconstructed, torch.arange(tc, dtype=torch.int32))


def test_engine_q_split_uniform_vs_ragged() -> None:
    """Engine-provided q_split switches uniform per-rank counts to sizes=None and keeps ragged."""
    target = _make_target(tp_rank=1, tp_size=4)
    step_u = dict(indexer_prefill_q_split=(2048, 4096, [2048, 2048, 2048, 2048]), indexer_blocks=[])
    qs_u = target._ctx_q_split(step_u, 8192)
    assert qs_u is not None and not qs_u.local_split and qs_u.q_sizes is None

    step_r = dict(indexer_prefill_q_split=(2049, 4097, [2049, 2048, 2048, 2048]), indexer_blocks=[])
    qs_r = target._ctx_q_split(step_r, 8193)
    assert qs_r is not None and not qs_r.local_split and qs_r.q_sizes == [2049, 2048, 2048, 2048]


def test_wave3_midm_routing_and_kcache_triton_guards() -> None:
    """Verify mid-M VUp splits, 80-row C>=8 verify/gather bounds, and K-cache gather guards."""
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._indexer_k_cache_gather_kernel import (  # noqa: E501
        TRITON_MIN_TOKENS,
        can_use_triton_kcache_gather,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
        CompiledDsMlaSparseDecode,
        _pick_low_row_direct_splits,
        supports_fused_vup,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
        DEFAULT_VERIFY_CLUSTERS,
        select_cluster_size,
    )

    assert M._TOPK_VERIFY_ROWS == tuple(range(4, 81, 4))
    assert M._LOGITS_GATHER_ROWS == 80
    assert DEFAULT_VERIFY_CLUSTERS == (4, 8, 16, 32)
    assert select_cluster_size(16, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 8
    assert select_cluster_size(20, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4
    assert select_cluster_size(80, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4
    assert select_cluster_size(256, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4

    compiled = CompiledDsMlaSparseDecode(
        device_index=0,
        num_heads=16,
        num_sms=152,
        fns={},
        global_direct_fns={4: (None, None), 8: (None, None), 16: (None, None), 32: (None, None)},
        combine_vup_fns={(4, 2): None, (8, 2): None, (16, 4): None, (32, 8): None},
    )
    assert _pick_low_row_direct_splits(4, compiled, allow_ns8=True) == 32
    assert _pick_low_row_direct_splits(5, compiled, allow_ns8=True) == 16
    assert _pick_low_row_direct_splits(9, compiled, allow_ns8=True) == 16
    assert _pick_low_row_direct_splits(16, compiled, allow_ns8=True) == 8
    assert _pick_low_row_direct_splits(19, compiled, allow_ns8=True) == 8
    assert _pick_low_row_direct_splits(20, compiled, allow_ns8=True) == 4
    assert _pick_low_row_direct_splits(38, compiled, allow_ns8=True) == 4
    assert _pick_low_row_direct_splits(39, compiled, allow_ns8=True) is None
    assert _pick_low_row_direct_splits(16, compiled, allow_ns8=False) is None
    assert supports_fused_vup(8, compiled, direct=True)
    assert supports_fused_vup(12, compiled, direct=True)
    assert supports_fused_vup(14, compiled, direct=True)
    assert not supports_fused_vup(16, compiled, direct=True)
    assert not supports_fused_vup(20, compiled, direct=True)
    assert not supports_fused_vup(16, compiled, direct=False)
    compiled_tp8 = CompiledDsMlaSparseDecode(
        device_index=0,
        num_heads=8,
        num_sms=152,
        fns={},
        global_direct_fns={4: (None, None), 8: (None, None), 16: (None, None), 32: (None, None)},
        combine_vup_fns={(4, 2): None, (8, 2): None, (8, 4): None, (16, 4): None, (32, 8): None},
    )
    assert supports_fused_vup(16, compiled_tp8, direct=True)
    assert supports_fused_vup(28, compiled_tp8, direct=True)
    assert not supports_fused_vup(32, compiled_tp8, direct=True)

    # CPU tensor and below-threshold calls cleanly reject the Triton gather path.
    kc = torch.zeros((4, 32, 1, 132), dtype=torch.uint8)
    sm = torch.zeros((TRITON_MIN_TOKENS,), dtype=torch.int64)
    assert not can_use_triton_kcache_gather(kc, sm, sm, 0, TRITON_MIN_TOKENS, 128)
    assert not can_use_triton_kcache_gather(kc, sm, sm, 0, TRITON_MIN_TOKENS - 1, 128)

    # Prefill scratch skips attn_out when fused V-up+FP8 quant runs.
    target = _make_target()
    s_fused = target._scratch(
        256, torch.bfloat16, torch.device("cpu"), pad_heads=False, alloc_attn_out=False
    )
    assert s_fused.attn_out is None and s_fused.lat_out.shape == (256, 16, 512)
