# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Mistral 5 Flash 8-head FP8 DSA lightning indexer."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention import (
    fp8_dsa_indexer as _idx_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_dsa_indexer import (
    DEFAULT_K_AMAX_FLOOR,
    DEFAULT_Q_AMAX_FLOOR,
    INDEXER_CACHE_BYTES_PER_TOKEN,
    MAX_CONTEXT_LEN_1M,
    DecodeLogitsWorkspace,
    M5IndexerWeights,
    align_decode_context_len,
    pack_fused_index_cache_pages,
    pad_indexer_heads,
    padded_indexer_num_heads,
    quantize_fp8_ue8m0,
    run_fp8_dsa_indexer,
    select_decode_context_len,
    warmup_radix_topk_decode,
)


def _has_blackwell_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 10


def _make_weights(
    hidden_size: int = 256,
    n_heads: int = 8,
    head_dim: int = 128,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> M5IndexerWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)
    return M5IndexerWeights(
        q_input_norm_weight=(1.0 + 0.1 * torch.randn(hidden_size, generator=gen)).to(dev, dtype),
        q_input_norm_bias=(0.05 * torch.randn(hidden_size, generator=gen)).to(dev, dtype),
        wq_b=(0.05 * torch.randn(n_heads * head_dim, hidden_size, generator=gen)).to(dev, dtype),
        wk=(0.05 * torch.randn(head_dim, hidden_size, generator=gen)).to(dev, dtype),
        k_norm_weight=(1.0 + 0.1 * torch.randn(head_dim, generator=gen)).to(dev, dtype),
        k_norm_bias=(0.05 * torch.randn(head_dim, generator=gen)).to(dev, dtype),
        weights_proj=(0.1 * torch.randn(n_heads, hidden_size, generator=gen)).to(dev, dtype),
    )


def _independent_vllm_indexer_ref(
    hidden_states: torch.Tensor,
    weights: M5IndexerWeights,
    *,
    topk: int,
    n_heads: int = 8,
    head_dim: int = 128,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Standalone single-sequence causal reference matching vLLM's Mistral5FlashIndexer."""
    seq_len, hidden_size = hidden_states.shape
    q_in = F.layer_norm(
        hidden_states,
        (hidden_size,),
        weights.q_input_norm_weight,
        weights.q_input_norm_bias,
        eps=norm_eps,
    )
    q = F.linear(q_in, weights.wq_b).view(seq_len, n_heads, head_dim)
    k = F.layer_norm(
        F.linear(hidden_states, weights.wk),
        (head_dim,),
        weights.k_norm_weight,
        weights.k_norm_bias,
        eps=norm_eps,
    )
    w = F.linear(hidden_states, weights.weights_proj).float()
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

    def _quant_ue8m0(x: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x.float()
        amax = xf.abs().amax(dim=-1).clamp(min=floor)
        raw = amax / 448.0
        # Exact power-of-two ceiling: 2 ** ceil(log2(raw))
        exp = torch.ceil(torch.log2(raw))
        scale = torch.pow(2.0, exp)
        q_fp8 = (xf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_fp8, scale

    q_fp8, q_scale = _quant_ue8m0(q, DEFAULT_Q_AMAX_FLOOR)
    k_fp8, k_scale = _quant_ue8m0(k, DEFAULT_K_AMAX_FLOOR)
    w_scaled = w * q_scale * weights_scale

    # Exact score: k_scale[j] * sum_h w_scaled[i, h] * ReLU(q_fp8[i, h] . k_fp8[j])
    qd = q_fp8.float()
    kd = k_fp8.float()
    scores = torch.zeros((seq_len, seq_len), dtype=torch.float32, device=hidden_states.device)
    for h in range(n_heads):
        scores += F.relu(qd[:, h] @ kd.t()) * w_scaled[:, h : h + 1]
    scores *= k_scale.unsqueeze(0)

    out = torch.full((seq_len, topk), -1, dtype=torch.int32, device=hidden_states.device)
    for i in range(seq_len):
        causal_len = i + 1
        if causal_len <= topk:
            out[i, :causal_len] = torch.arange(causal_len, dtype=torch.int32, device=out.device)
        else:
            row = scores[i, :causal_len]
            order = torch.argsort(row, descending=True, stable=True)
            out[i] = order[:topk].to(torch.int32)
    return out


@pytest.mark.cpu_only
def test_quantize_fp8_ue8m0_bit_exact_vllm_spec() -> None:
    # Exact power-of-two raw_scale stays exact; just-above rounds up to next power of two.
    x = torch.zeros((4, 128), dtype=torch.float32)
    x[0, 0] = 448.0  # raw_scale = 1.0 -> scale = 1.0
    x[1, 0] = 448.0 * 1.0001  # raw_scale > 1.0 -> scale = 2.0
    x[2, 0] = -224.0  # raw_scale = 0.5 -> scale = 0.5
    # row 3 is all zero -> amax_floor = 1e-10
    q_fp8, scale = quantize_fp8_ue8m0(x, amax_floor=DEFAULT_Q_AMAX_FLOOR)

    assert scale[0].item() == 1.0
    assert scale[1].item() == 2.0
    assert scale[2].item() == 0.5
    expected_zero_scale = 2.0 ** math.ceil(math.log2(DEFAULT_Q_AMAX_FLOOR / 448.0))
    assert scale[3].item() == expected_zero_scale
    assert q_fp8[0, 0].float().item() == 448.0
    assert q_fp8[2, 0].float().item() == -448.0
    assert torch.equal(q_fp8[3].float(), torch.zeros(128))


@pytest.mark.cpu_only
def test_pad_indexer_heads_8_to_32_zero_invariant() -> None:
    assert padded_indexer_num_heads(8) == 32
    assert padded_indexer_num_heads(32) == 32
    assert padded_indexer_num_heads(64) == 64

    gen = torch.Generator().manual_seed(17)
    q = torch.randn((5, 8, 128), generator=gen)
    k = torch.randn((19, 128), generator=gen)
    w = torch.randn((5, 8), generator=gen)
    q_fp8, q_s = quantize_fp8_ue8m0(q)
    k_fp8, k_s = quantize_fp8_ue8m0(k)
    w_scaled = w * q_s * ((128**-0.5) * (8**-0.5))

    q_pad, w_pad = pad_indexer_heads(q_fp8, w_scaled, target_heads=32)
    assert q_pad.shape == (5, 32, 128)
    assert w_pad.shape == (5, 32)
    assert torch.equal(w_pad[:, 8:], torch.zeros((5, 24)))
    assert torch.equal(
        q_pad[:, 8:, :].view(torch.uint8), torch.zeros((5, 24, 128), dtype=torch.uint8)
    )

    score_8 = k_s.unsqueeze(0) * (
        F.relu(torch.einsum("thd,kd->thk", q_fp8.float(), k_fp8.float())) * w_scaled.unsqueeze(-1)
    ).sum(dim=1)
    score_32 = k_s.unsqueeze(0) * (
        F.relu(torch.einsum("thd,kd->thk", q_pad.float(), k_fp8.float())) * w_pad.unsqueeze(-1)
    ).sum(dim=1)
    assert torch.equal(score_8, score_32)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("seq_len", "topk"), [(12, 16), (16, 16), (17, 16), (48, 16)])
def test_ref_indexer_parity_against_independent_vllm_reference(seq_len: int, topk: int) -> None:
    hidden = 256
    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=100 + seq_len)
    gen = torch.Generator().manual_seed(200 + seq_len)
    x = torch.randn((seq_len, hidden), generator=gen).to(torch.bfloat16)

    k_cache_fp8 = torch.empty((seq_len, 128), dtype=torch.float8_e4m3fn)
    k_cache_scales = torch.empty((seq_len,), dtype=torch.float32)

    got = run_fp8_dsa_indexer(
        x,
        weights,
        k_cache_fp8,
        k_cache_scales,
        attn_metadata=None,
        topk=topk,
        n_heads=8,
        head_dim=128,
        norm_eps=1e-6,
        backend="ref",
    )
    expected = _independent_vllm_indexer_ref(x, weights, topk=topk, n_heads=8, head_dim=128)
    assert got.dtype == torch.int32
    assert got.shape == (seq_len, topk)
    assert torch.equal(got, expected)

    # Verify strict causal bound on every valid index.
    for row in range(seq_len):
        valid = got[row][got[row] >= 0]
        assert valid.numel() == min(row + 1, topk)
        assert int(valid.max().item()) <= row


@pytest.mark.cpu_only
def test_long_sequence_topk_2048_causal_and_cache_continuity() -> None:
    """Short prefill (2040 <= 2048) must still populate cache for decode steps past 2048."""
    hidden, page_size, topk = 64, 64, 2048
    prefill_len = 2040
    decode_steps = 12  # crosses 2048 boundary up to kv_len = 2052
    total_len = prefill_len + decode_steps
    num_pages = (total_len + page_size - 1) // page_size + 2

    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=303)
    gen = torch.Generator().manual_seed(304)
    x_all = torch.randn((total_len, hidden), generator=gen).to(torch.bfloat16)

    # Reverse physical page order to verify block_table indirection.
    block_table = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    k_cache_fp8 = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn)
    k_cache_scales = torch.zeros((num_pages, page_size), dtype=torch.float32)

    # Step 1: Prefill 2040 tokens (all rows have causal_len <= 2048).
    prefill_meta = SimpleNamespace(
        seq_lens=[prefill_len],
        kv_lens=[prefill_len],
        num_contexts=1,
        block_table=block_table,
        tokens_per_block=page_size,
    )
    prefill_idx = run_fp8_dsa_indexer(
        x_all[:prefill_len],
        weights,
        k_cache_fp8,
        k_cache_scales,
        prefill_meta,
        topk=topk,
        backend="ref",
    )
    assert prefill_idx.shape == (prefill_len, topk)
    assert int((prefill_idx[-1] >= 0).sum().item()) == prefill_len
    assert int(prefill_idx[-1, prefill_len].item()) == -1

    # Step 2: Decode 12 tokens in one MTP-style multi-token step (next_n=12), crossing 2048!
    decode_meta = SimpleNamespace(
        seq_lens=[decode_steps],
        kv_lens=[total_len],
        num_contexts=0,
        block_table=block_table,
        tokens_per_block=page_size,
    )
    decode_idx = run_fp8_dsa_indexer(
        x_all[prefill_len:],
        weights,
        k_cache_fp8,
        k_cache_scales,
        decode_meta,
        topk=topk,
        backend="ref",
    )
    assert decode_idx.shape == (decode_steps, topk)

    # Compare final decode row (pos = 2051, causal_len = 2052 > 2048) against full-sequence ref.
    full_ref = _independent_vllm_indexer_ref(x_all, weights, topk=topk, n_heads=8, head_dim=128)
    assert torch.equal(decode_idx, full_ref[prefill_len:])
    # Final row has 2052 keys > 2048, so all 2048 slots are valid and strictly <= 2051.
    assert bool((decode_idx[-1] >= 0).all())
    assert int(decode_idx[-1].max().item()) <= total_len - 1


@pytest.mark.cpu_only
def test_mixed_prefill_and_decode_paged_batch_and_fused_132b_cache() -> None:
    """Mixed batch with 1 prefill + 2 decodes (next_n=1 and next_n=3) matches fused 132B pool."""
    hidden, page_size, topk = 64, 16, 16
    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=405)
    gen = torch.Generator().manual_seed(406)

    # Three independent sequences:
    # req 0: fresh prefill of 24 tokens
    # req 1: cached 20 tokens + 1 decode token (kv_len=21)
    # req 2: cached 18 tokens + 3 MTP decode tokens (kv_len=21)
    x0 = torch.randn((24, hidden), generator=gen).to(torch.bfloat16)
    x1 = torch.randn((21, hidden), generator=gen).to(torch.bfloat16)
    x2 = torch.randn((21, hidden), generator=gen).to(torch.bfloat16)

    num_pages = 12
    # Assign disjoint physical pages per request.
    bt = torch.tensor(
        [
            [5, 2, 0],
            [9, 1, 0],
            [7, 4, 0],
        ],
        dtype=torch.int32,
    )
    k_fp8 = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn)
    k_sf = torch.zeros((num_pages, page_size), dtype=torch.float32)

    # Prime caches for req 1 (first 20 tokens) and req 2 (first 18 tokens).
    prime_meta = SimpleNamespace(
        seq_lens=[20, 18],
        kv_lens=[20, 18],
        num_contexts=2,
        block_table=bt[1:],
        tokens_per_block=page_size,
    )
    run_fp8_dsa_indexer(
        torch.cat([x1[:20], x2[:18]], dim=0),
        weights,
        k_fp8,
        k_sf,
        prime_meta,
        topk=topk,
        backend="ref",
    )

    # Mirror primed separate cache into fused 132 B/token paged layout.
    fused_cache = pack_fused_index_cache_pages(k_fp8, k_sf)
    assert fused_cache.shape == (num_pages, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN)

    step_x = torch.cat([x0, x1[20:], x2[18:]], dim=0)
    step_meta = SimpleNamespace(
        seq_lens=[24, 1, 3],
        kv_lens=[24, 21, 21],
        num_contexts=1,
        block_table=bt,
        tokens_per_block=page_size,
    )
    idx_sep = run_fp8_dsa_indexer(step_x, weights, k_fp8, k_sf, step_meta, topk=topk, backend="ref")
    idx_fused = run_fp8_dsa_indexer(
        step_x, weights, fused_cache, None, step_meta, topk=topk, backend="ref"
    )
    assert torch.equal(idx_sep, idx_fused)

    # Compare every request slice against independent single-sequence reference.
    ref0 = _independent_vllm_indexer_ref(x0, weights, topk=topk)
    ref1 = _independent_vllm_indexer_ref(x1, weights, topk=topk)[20:]
    ref2 = _independent_vllm_indexer_ref(x2, weights, topk=topk)[18:]
    assert torch.equal(idx_sep[:24], ref0)
    assert torch.equal(idx_sep[24:25], ref1)
    assert torch.equal(idx_sep[25:28], ref2)


@pytest.mark.cpu_only
def test_strided_coalesced_v2_pool_and_skip_select() -> None:
    """Verify V2 coalesced strided fused pool writes in-place via 4D block offsets and skip_select."""
    hidden, page_size, topk = 64, 8, 12
    num_slots, coalesced_layers, layer_slot = 6, 4, 2
    slot_scale = 2 * coalesced_layers

    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=555)
    gen = torch.Generator(device="cpu").manual_seed(556)
    x = torch.randn((20, hidden), generator=gen, dtype=torch.bfloat16)

    # Simulate KVCacheManagerV2.get_index_k_buffer: [num_slots, scale, tpb, 1, 132][:, layer_slot].
    backing = torch.zeros(
        (num_slots, coalesced_layers, page_size, 1, INDEXER_CACHE_BYTES_PER_TOKEN),
        dtype=torch.uint8,
    )
    layer_view = backing[:, layer_slot]
    assert not layer_view.is_contiguous()

    # Simulate 4D kv_cache_block_offsets [pool=1, B=1, kv=2, max_blocks=4] scaled by slot_scale.
    slot_ids = torch.tensor([5, 1, 3, 0], dtype=torch.int32)
    offsets = torch.zeros((1, 1, 2, 4), dtype=torch.int32)
    offsets[0, 0, 0] = slot_ids * slot_scale
    offsets[0, 0, 1] = slot_ids * slot_scale + 1
    kv_mgr = SimpleNamespace(
        layer_offsets={7: 3}, index_scales=[slot_scale], tokens_per_block=page_size
    )
    pool_map = torch.zeros((4, 2), dtype=torch.int32)
    pool_map[3] = torch.tensor([0, layer_slot], dtype=torch.int32)

    # Step 1: dense short prefill (10 <= topk) with skip_select=True still writes cache in-place.
    meta_prefill = SimpleNamespace(
        num_seqs=1,
        num_contexts=1,
        seq_lens=torch.tensor([10], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([10], dtype=torch.int32),
        kv_lens_runtime=torch.tensor([10], dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor([10], dtype=torch.int32),
        kv_cache_block_offsets=offsets,
        host_kv_cache_pool_mapping=pool_map,
        tokens_per_block=page_size,
    )
    out_prefill = run_fp8_dsa_indexer(
        x[:10],
        weights,
        layer_view,
        None,
        meta_prefill,
        topk=topk,
        layer_idx=7,
        kv_cache_manager=kv_mgr,
        backend="ref",
        skip_select=True,
    )
    assert out_prefill is None
    # Neighboring coalesced layers must remain untouched; active layer must be populated.
    assert int(backing[:, 0].sum()) == 0
    assert int(backing[:, 1].sum()) == 0
    assert int(backing[:, 3].sum()) == 0
    assert int(backing[5, layer_slot].abs().sum()) > 0
    assert int(backing[1, layer_slot].abs().sum()) > 0

    # Step 2: continuation chunk crossing topk (kv_len=20 > 12) reads cached prefix + new tokens.
    meta_cont = SimpleNamespace(
        num_seqs=1,
        num_contexts=1,
        seq_lens=torch.tensor([10], dtype=torch.int32),
        seq_lens_cuda=torch.tensor([10], dtype=torch.int32),
        kv_lens_runtime=torch.tensor([20], dtype=torch.int32),
        kv_lens_cuda_runtime=torch.tensor([20], dtype=torch.int32),
        kv_cache_block_offsets=offsets,
        host_kv_cache_pool_mapping=pool_map,
        tokens_per_block=page_size,
    )
    got = run_fp8_dsa_indexer(
        x[10:],
        weights,
        layer_view,
        None,
        meta_cont,
        topk=topk,
        layer_idx=7,
        kv_cache_manager=kv_mgr,
        backend="ref",
    )
    ref = _independent_vllm_indexer_ref(x, weights, topk=topk)[10:]
    assert torch.equal(got, ref)
    assert int(backing[:, 0].sum()) == 0
    assert int(backing[:, 3].sum()) == 0


@pytest.mark.skipif(not _has_blackwell_gpu(), reason="Requires Blackwell GPU (SM >= 100)")
def test_blackwell_gpu_8_to_32_padded_vs_ref() -> None:
    """Verify Blackwell 8->32 padded FP8 MQA logits + top-k matches ref on >2048 context."""
    device = torch.device("cuda")
    hidden, page_size, topk = 512, 64, 2048
    prefill_len = 2304
    num_pages = (prefill_len + 64) // page_size + 2

    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=601, device=device)
    gen = torch.Generator(device="cpu").manual_seed(602)
    x = torch.randn((prefill_len + 1, hidden), generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    bt = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)

    k_ref = torch.zeros((num_pages, page_size, 128), dtype=torch.float8_e4m3fn, device=device)
    s_ref = torch.zeros((num_pages, page_size), dtype=torch.float32, device=device)
    k_fast = torch.zeros_like(k_ref)
    s_fast = torch.zeros_like(s_ref)

    prefill_meta = SimpleNamespace(
        seq_lens=[prefill_len],
        kv_lens=[prefill_len],
        num_contexts=1,
        block_table=bt,
        tokens_per_block=page_size,
    )
    ref_prefill = run_fp8_dsa_indexer(
        x[:prefill_len], weights, k_ref, s_ref, prefill_meta, topk=topk, backend="ref"
    )
    fast_prefill = run_fp8_dsa_indexer(
        x[:prefill_len], weights, k_fast, s_fast, prefill_meta, topk=topk, backend="blackwell"
    )
    assert fast_prefill.shape == (prefill_len, topk)
    assert fast_prefill.dtype == torch.int32

    # Check high top-k set overlap on the last 16 rows (all have causal_len > 2048).
    for row in range(prefill_len - 16, prefill_len):
        ref_set = set(ref_prefill[row].cpu().tolist())
        fast_set = set(fast_prefill[row].cpu().tolist())
        assert min(fast_set) >= 0 and max(fast_set) <= row
        overlap = len(ref_set & fast_set) / topk
        assert overlap >= 0.99, f"Row {row} overlap {overlap:.4f} < 0.99"

    # Also verify decode step at kv_len = 2305 > 2048.
    decode_meta = SimpleNamespace(
        seq_lens=[1],
        kv_lens=[prefill_len + 1],
        num_contexts=0,
        block_table=bt,
        tokens_per_block=page_size,
    )
    ref_decode = run_fp8_dsa_indexer(
        x[prefill_len:], weights, k_ref, s_ref, decode_meta, topk=topk, backend="ref"
    )
    fast_decode = run_fp8_dsa_indexer(
        x[prefill_len:], weights, k_fast, s_fast, decode_meta, topk=topk, backend="blackwell"
    )
    decode_overlap = (
        len(set(ref_decode[0].cpu().tolist()) & set(fast_decode[0].cpu().tolist())) / topk
    )
    assert decode_overlap >= 0.99


@pytest.mark.cpu_only
def test_decode_logits_workspace_reuse_and_lazy_growth() -> None:
    """Shared DecodeLogitsWorkspace reuses backing buffers across layers and grows lazily."""
    ws = DecodeLogitsWorkspace(use_memory_buffer_arena=False)
    dev = torch.device("cpu")

    # Simulate 13 attention layers requesting <= (4, 4096) FP32 decode logits.
    first = ws.get_logits(4, 4000, device=dev)
    assert first.shape == (4, 4096)
    assert first.dtype == torch.float32
    base_ptr = first.data_ptr()
    for _ in range(12):
        sub = ws.get_logits(2, 2048, device=dev)
        assert sub.shape == (2, 2048)
        assert sub.data_ptr() == base_ptr
        full = ws.get_logits(4, 4096, device=dev)
        assert full.data_ptr() == base_ptr

    # Larger shape grows lazily once and is then reused across layers.
    grown = ws.get_logits(8, 8192, device=dev)
    assert grown.shape == (8, 8192)
    grown_ptr = grown.data_ptr()
    assert ws.get_logits(6, 4096, device=dev).data_ptr() == grown_ptr

    # Auxiliary split-radix buffers reuse the same allocations across layers.
    aux_i0, aux_l0 = ws.get_aux(4, 10, 2048, device=dev)
    assert aux_i0.shape == (4, 10, 2048) and aux_i0.dtype == torch.int32
    assert aux_l0.shape == (4, 10, 2048) and aux_l0.dtype == torch.float32
    aux_i1, aux_l1 = ws.get_aux(2, 10, 2048, device=dev)
    assert aux_i1.data_ptr() == aux_i0.data_ptr()
    assert aux_l1.data_ptr() == aux_l0.data_ptr()

    # GVR workspace factory is invoked only once per device.
    gvr_allocs = 0

    def _fake_gvr_ws(device: torch.device) -> torch.Tensor:
        nonlocal gvr_allocs
        gvr_allocs += 1
        return torch.zeros(128, dtype=torch.int32, device=device)

    ws0 = ws.get_gvr_workspace(dev, _fake_gvr_ws)
    for _ in range(12):
        assert ws.get_gvr_workspace(dev, _fake_gvr_ws) is ws0
    assert gvr_allocs == 1

    # Raw caller-supplied FP32 tensor is reused in place when large enough.
    ext = torch.empty((4, 4096), dtype=torch.float32)
    ext_ws = _idx_mod._normalize_decode_workspace(ext)
    assert ext_ws is not None
    assert ext_ws.get_logits(2, 2048, device=dev).data_ptr() == ext.data_ptr()
    with pytest.raises(ValueError, match="float32"):
        DecodeLogitsWorkspace(initial_logits=torch.empty((2, 256), dtype=torch.bfloat16))


@pytest.mark.cpu_only
def test_1m_alignment_blocks_per_row_and_decode_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 256-col alignment, 1M blocks_per_row, and 3-tier decode top-k dispatch on CPU."""
    assert align_decode_context_len(0) == 256
    assert align_decode_context_len(1) == 256
    assert align_decode_context_len(256) == 256
    assert align_decode_context_len(257) == 512
    assert align_decode_context_len(32768) == 32768
    assert align_decode_context_len(MAX_CONTEXT_LEN_1M - 1) == MAX_CONTEXT_LEN_1M
    assert align_decode_context_len(MAX_CONTEXT_LEN_1M) == MAX_CONTEXT_LEN_1M
    assert MAX_CONTEXT_LEN_1M % 256 == 0 and MAX_CONTEXT_LEN_1M % 8 == 0

    # Captured graphs freeze width to max_seq_len; eager decode uses tight max_gen_kv width.
    assert select_decode_context_len(MAX_CONTEXT_LEN_1M, 128, capturing=True) == MAX_CONTEXT_LEN_1M
    assert select_decode_context_len(MAX_CONTEXT_LEN_1M, 5000, capturing=False) == 5120
    assert select_decode_context_len(MAX_CONTEXT_LEN_1M, 0, capturing=False) == MAX_CONTEXT_LEN_1M

    # Verify blocks_per_row formula matches native 10-partition split at 1M across batch sizes.
    def _ref_bpr(num_rows: int, num_columns: int, sm_count: int) -> int:
        if num_rows <= 0:
            return 1
        if num_columns >= 200_000:
            return 10
        max_bp = min(max(1, num_columns // 2048), 10)
        if num_rows < sm_count // 2:
            best_bp, best_waves = 1, 1
            for bp in range(2, max_bp + 1):
                waves = (num_rows * bp + sm_count - 1) // sm_count
                if waves * best_bp < best_waves * bp:
                    best_bp, best_waves = bp, waves
            return max(1, best_bp)
        return max(1, min(2, max_bp))

    for rows in (1, 4, 16, 64, 128, 256):
        assert _ref_bpr(rows, MAX_CONTEXT_LEN_1M, 148) == 10

    # Verify _score_and_select_blackwell routes <=64K -> radix, 1M (<=64 rows) -> split_radix,
    # and 1M (>64 rows) -> native fallback, reusing shared DecodeLogitsWorkspace aux buffers.
    calls: list[tuple[str, int, int, int | None, int | None]] = []

    class _FakeRadixMod:
        _COMPILED = {(0, 1): SimpleNamespace(sm_count=148), (0, 4): SimpleNamespace(sm_count=148)}
        _SPLIT_COMPILED = {
            (0, 1, 10, False): SimpleNamespace(sm_count=148),
            (0, 4, 10, False): SimpleNamespace(sm_count=148),
        }

        @staticmethod
        def blocks_per_row(rows: int, cols: int, sm_count: int) -> int:
            return _ref_bpr(rows, cols, sm_count)

        @staticmethod
        def build(device_id: int, *, next_n: int = 1):
            return _FakeRadixMod._COMPILED[(device_id, next_n)]

        @staticmethod
        def build_split(
            device_id: int, *, next_n: int = 4, partitions: int = 10, use_pdl: bool = False
        ):
            return _FakeRadixMod._SPLIT_COMPILED[(device_id, next_n, partitions, use_pdl)]

        @staticmethod
        def cute_dsl_radix_topk_decode(logits, kv_lens, out, *, next_n, compiled):
            del kv_lens, compiled
            calls.append(("radix", int(logits.shape[0]), int(logits.shape[1]), None, None))
            out.fill_(1)
            return out

        @staticmethod
        def split_radix_topk_decode(logits, kv_lens, out, aux_idx, aux_val, *, compiled):
            del kv_lens, compiled
            calls.append(
                (
                    "split_radix",
                    int(logits.shape[0]),
                    int(logits.shape[1]),
                    aux_idx.data_ptr(),
                    aux_val.data_ptr(),
                )
            )
            out.fill_(2)
            return out

    def _fake_fallback(logits, kv_lens, out, next_n, topk, stride, aux_idx, aux_val):
        del kv_lens, next_n, topk, stride
        calls.append(
            (
                "fallback",
                int(logits.shape[0]),
                int(logits.shape[1]),
                aux_idx.data_ptr() if aux_idx is not None else None,
                aux_val.data_ptr() if aux_val is not None else None,
            )
        )
        out.fill_(3)
        return out

    class _FakeLogitsTensor:
        """Lightweight stand-in for huge (rows, 1M) logits without allocating 512 MiB on CPU."""

        def __init__(self, rows: int, cols: int) -> None:
            self.shape = (rows, cols)

        def stride(self, dim: int) -> int:
            return self.shape[1] if dim == 0 else 1

        def data_ptr(self) -> int:
            return 64

    def _fake_paged_scorer(q_gen, k_cache, w_gen, kv_lens, bt, sched, max_ctx):
        del k_cache, w_gen, kv_lens, bt, sched
        return _FakeLogitsTensor(int(q_gen.shape[0] * q_gen.shape[1]), int(max_ctx))

    monkeypatch.setattr(
        _idx_mod, "_load_blackwell_prefill_scorer", lambda _dev: (lambda *a, **kw: None, None)
    )
    monkeypatch.setattr(_idx_mod, "_load_blackwell_prefill_topk", lambda: (None, None))
    monkeypatch.setattr(
        _idx_mod,
        "_load_blackwell_decode_ops",
        lambda: (_fake_paged_scorer, (_FakeRadixMod, _fake_fallback)),
    )
    monkeypatch.setattr(_idx_mod, "_use_split_radix_pdl", lambda _dev: False)
    monkeypatch.setattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits", object(), raising=False)

    shared_ws = DecodeLogitsWorkspace(use_memory_buffer_arena=False)
    # Stub get_logits so the CPU unit test never materializes a 1M-wide float32 tensor.
    reserved_shapes: list[tuple[int, int]] = []
    monkeypatch.setattr(
        shared_ws,
        "get_logits",
        lambda rows, cols, *, device, dtype=torch.float32: reserved_shapes.append(
            (int(rows), align_decode_context_len(cols))
        ),
    )

    k_cache = torch.zeros((2, 64, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8)

    def _run_case(num_gens: int, next_n: int, kv_len: int, max_seq_len: int) -> torch.Tensor:
        total = num_gens * next_n
        q_fp8 = torch.zeros((total, 8, 128), dtype=torch.float8_e4m3fn)
        w_scaled = torch.zeros((total, 8), dtype=torch.float32)
        batch = _idx_mod._ParsedBatch(
            seq_lens=[next_n] * num_gens,
            kv_lens=[kv_len] * num_gens,
            num_contexts=0,
            block_table=torch.zeros((num_gens, 1), dtype=torch.int32),
            tokens_per_block=64,
            max_seq_len=max_seq_len,
            scheduler_metadata=torch.zeros(1, dtype=torch.int32),
            kv_lens_cuda=None,
        )
        return _idx_mod._score_and_select_blackwell(
            q_fp8,
            w_scaled,
            k_cache,
            None,
            batch,
            topk=2048,
            head_dim=128,
            decode_logits_workspace=shared_ws,
        )

    # Case 1: 32K width -> single-launch CuTe-DSL radix top-k.
    out_32k = _run_case(num_gens=4, next_n=1, kv_len=32768, max_seq_len=32768)
    assert int(out_32k[0, 0]) == 1
    assert calls[-1][:3] == ("radix", 4, 32768)

    # Case 2: 1M width with 4x4=16 rows across two layers -> split_radix reusing exact aux ptrs!
    out_1m_l0 = _run_case(
        num_gens=4, next_n=4, kv_len=MAX_CONTEXT_LEN_1M, max_seq_len=MAX_CONTEXT_LEN_1M
    )
    out_1m_l1 = _run_case(
        num_gens=4, next_n=4, kv_len=MAX_CONTEXT_LEN_1M, max_seq_len=MAX_CONTEXT_LEN_1M
    )
    assert int(out_1m_l0[0, 0]) == 2 and int(out_1m_l1[0, 0]) == 2
    assert calls[-2][:3] == ("split_radix", 16, MAX_CONTEXT_LEN_1M)
    assert calls[-1][:3] == ("split_radix", 16, MAX_CONTEXT_LEN_1M)
    assert calls[-1][3] == calls[-2][3] and calls[-1][4] == calls[-2][4]

    # Case 3: 1M width with 80 rows (> 64 split cap) -> native fallback reusing workspace aux!
    out_1m_big = _run_case(
        num_gens=80, next_n=1, kv_len=MAX_CONTEXT_LEN_1M, max_seq_len=MAX_CONTEXT_LEN_1M
    )
    assert int(out_1m_big[0, 0]) == 3
    assert calls[-1][:3] == ("fallback", 80, MAX_CONTEXT_LEN_1M)
    assert calls[-1][3] is not None and calls[-1][4] is not None
    assert reserved_shapes == [
        (4, 32768),
        (16, MAX_CONTEXT_LEN_1M),
        (16, MAX_CONTEXT_LEN_1M),
        (80, MAX_CONTEXT_LEN_1M),
    ]


@pytest.mark.cpu_only
def test_warmup_radix_topk_decode_precompiles_before_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warmup_radix_topk_decode pre-compiles next_n=1 and mtp_depth+1 ahead of capture."""
    import sys

    built_radix: list[tuple[int, int]] = []
    built_split: list[tuple[int, int, int, bool]] = []

    fake_mod = SimpleNamespace(
        build=lambda dev_id, *, next_n=1: built_radix.append((dev_id, next_n)),
        build_split=lambda dev_id, *, next_n=4, partitions=10, use_pdl=True: built_split.append(
            (dev_id, next_n, partitions, use_pdl)
        ),
    )
    import tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention as _attn_pkg

    mod_name = (
        "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention."
        "cute_dsl_radix_topk_decode"
    )
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    monkeypatch.setattr(_attn_pkg, "cute_dsl_radix_topk_decode", fake_mod, raising=False)
    monkeypatch.setattr(_idx_mod, "_use_split_radix_pdl", lambda _dev: True)

    # 32K context with MTP depth 3: warms radix for next_n in [1, 4], no split radix needed.
    res_32k = warmup_radix_topk_decode(torch.device("cpu"), max_seq_len=32768, mtp_depth=3)
    assert res_32k == {"radix": [1, 4], "split_radix": []}
    assert built_radix == [(0, 1), (0, 4)]
    assert built_split == []

    # 1M context with MTP depth 3: warms BOTH radix and split_radix for next_n in [1, 4].
    built_radix.clear()
    built_split.clear()
    res_1m = warmup_radix_topk_decode(
        torch.device("cpu"), max_seq_len=MAX_CONTEXT_LEN_1M, mtp_depth=3
    )
    assert res_1m == {"radix": [1, 4], "split_radix": [1, 4]}
    assert built_radix == [(0, 1), (0, 4)]
    assert built_split == [(0, 1, 10, True), (0, 4, 10, True)]

    # 1M context with MTP depth 2 (next_n=3): split_radix only compiles supported next_n in (1, 4).
    built_radix.clear()
    built_split.clear()
    res_mtp2 = warmup_radix_topk_decode(
        torch.device("cpu"), max_seq_len=MAX_CONTEXT_LEN_1M, mtp_depth=2
    )
    assert res_mtp2 == {"radix": [1, 3], "split_radix": [1]}

    # Never attempts JIT compilation if called during CUDA graph capture.
    built_radix.clear()
    built_split.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    res_cap = warmup_radix_topk_decode(0, max_seq_len=MAX_CONTEXT_LEN_1M, mtp_depth=3)
    assert res_cap == {"radix": [], "split_radix": []}
    assert built_radix == [] and built_split == []


@pytest.mark.cpu_only
def test_parse_attn_metadata_uses_per_layer_page_index_scale() -> None:
    """Per-layer page tables (mixed FP8 main + BF16 MTP) must resolve scale by layer_idx."""
    raw_offsets = torch.zeros((6, 2, 2, 4), dtype=torch.int32)
    raw_offsets[3, 0, 0] = torch.tensor([0, 2, 4, 6], dtype=torch.int32)
    raw_offsets[3, 1, 0] = torch.tensor([8, 10, 12, 14], dtype=torch.int32)
    raw_offsets[5, 0, 0] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    raw_offsets[5, 1, 0] = torch.tensor([4, 5, 6, 7], dtype=torch.int32)

    pool_mapping = torch.tensor(
        [[i, 0] for i in range(6)],
        dtype=torch.int32,
    )
    scales_by_layer = {3: 2, 56: 1}
    kv_mgr = SimpleNamespace(
        layer_offsets={3: 3, 56: 5},
        # Only two physical pools exist even though host_kv_cache_pool_mapping uses per-layer ids.
        index_scales=torch.tensor([2, 1], dtype=torch.int32),
        tokens_per_block=64,
        get_layer_page_index_scale=lambda lid: scales_by_layer[lid],
    )
    attn_md = SimpleNamespace(
        seq_lens=[1, 1],
        kv_lens=[128, 192],
        num_contexts=0,
        kv_cache_block_offsets=raw_offsets,
        host_kv_cache_pool_mapping=pool_mapping,
        tokens_per_block=64,
        max_seq_len=256,
    )
    k_cache = torch.zeros((16, 64, 1, INDEXER_CACHE_BYTES_PER_TOKEN), dtype=torch.uint8)

    batch_main = _idx_mod._parse_attn_metadata(
        attn_md, 2, k_cache, 128, layer_idx=3, kv_cache_manager=kv_mgr
    )
    assert torch.equal(
        batch_main.block_table,
        torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32),
    )

    batch_mtp = _idx_mod._parse_attn_metadata(
        attn_md, 2, k_cache, 128, layer_idx=56, kv_cache_manager=kv_mgr
    )
    assert torch.equal(
        batch_mtp.block_table,
        torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32),
    )


@pytest.mark.skipif(not _has_blackwell_gpu(), reason="Requires Blackwell GPU (SM >= 100)")
def test_blackwell_gpu_1m_decode_shared_workspace_and_radix_warmup() -> None:
    """Blackwell 1M-context decode test (Wave 4B GB300): pre-capture warmup + shared workspace."""
    device = torch.device("cuda", 0)
    hidden, page_size, topk = 512, 64, 2048
    kv_len = MAX_CONTEXT_LEN_1M
    num_logical_pages = kv_len // page_size
    # Compact physical page pool aliased across logical pages so 1M decode fits in < 32 MiB KV.
    physical_pages = 64

    warmed = warmup_radix_topk_decode(device, max_seq_len=kv_len, mtp_depth=3)
    assert 1 in warmed["radix"] and 4 in warmed["radix"]
    assert 1 in warmed["split_radix"] and 4 in warmed["split_radix"]

    workspace = DecodeLogitsWorkspace()
    weights = _make_weights(hidden_size=hidden, n_heads=8, head_dim=128, seed=701, device=device)
    gen = torch.Generator(device="cpu").manual_seed(702)
    x = torch.randn((1, hidden), generator=gen).to(device=device, dtype=torch.bfloat16)

    k_fp8 = torch.randn((physical_pages, page_size, 128), device=device).to(torch.float8_e4m3fn)
    k_sf = torch.ones((physical_pages, page_size), dtype=torch.float32, device=device)
    fused_cache = pack_fused_index_cache_pages(k_fp8, k_sf)
    bt = (
        torch.arange(num_logical_pages, dtype=torch.int32, device=device) % physical_pages
    ).unsqueeze(0)

    decode_meta = SimpleNamespace(
        seq_lens=[1],
        kv_lens=[kv_len],
        kv_lens_cuda=torch.tensor([kv_len], dtype=torch.int32, device=device),
        num_contexts=0,
        block_table=bt,
        tokens_per_block=page_size,
        max_seq_len=kv_len,
    )

    out_l0 = run_fp8_dsa_indexer(
        x,
        weights,
        fused_cache,
        None,
        decode_meta,
        topk=topk,
        backend="blackwell",
        decode_logits_workspace=workspace,
    )
    ptr_l0 = workspace.logits_buffer.data_ptr() if workspace.logits_buffer is not None else None
    out_l1 = run_fp8_dsa_indexer(
        x,
        weights,
        fused_cache,
        None,
        decode_meta,
        topk=topk,
        backend="blackwell",
        decode_logits_workspace=workspace,
    )
    ptr_l1 = workspace.logits_buffer.data_ptr() if workspace.logits_buffer is not None else None

    assert out_l0.shape == (1, topk) and out_l0.dtype == torch.int32
    assert out_l1.shape == (1, topk) and out_l1.dtype == torch.int32
    assert ptr_l0 is not None and ptr_l0 == ptr_l1
    idx_list = out_l0[0].cpu().tolist()
    assert min(idx_list) >= 0 and max(idx_list) < kv_len
    assert len(set(idx_list)) == topk


@pytest.mark.cpu_only
def test_load_blackwell_prefill_scorer_dispatch_by_sm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM100 and SM103 select DeepGEMM, and SM107 selects Triton prefill scorer."""
    import sys

    import tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention as _attn_pkg

    dg_scorer = object()
    dg_sched = object()
    triton_scorer = object()
    fake_dg = SimpleNamespace(fp8_mqa_logits=dg_scorer, mqa_logits_schedule=dg_sched)
    fake_triton = SimpleNamespace(triton_fp8_mqa_logits=triton_scorer)

    pkg = "tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention"
    monkeypatch.setitem(sys.modules, f"{pkg}.fp8_mqa_logits", fake_dg)
    monkeypatch.setitem(sys.modules, f"{pkg}.triton_fp8_mqa_logits", fake_triton)
    monkeypatch.setattr(_attn_pkg, "fp8_mqa_logits", fake_dg, raising=False)
    monkeypatch.setattr(_attn_pkg, "triton_fp8_mqa_logits", fake_triton, raising=False)

    for cap in ((10, 0), (10, 3)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        assert _idx_mod._load_blackwell_prefill_scorer(torch.device("cuda", 0)) == (
            dg_scorer,
            dg_sched,
        )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 7))
    assert _idx_mod._load_blackwell_prefill_scorer(torch.device("cuda", 0)) == (
        triton_scorer,
        None,
    )


@pytest.mark.skipif(
    not _has_blackwell_gpu() or torch.cuda.get_device_capability(0) != (10, 7),
    reason="Requires SM107 GPU",
)
def test_sm107_triton_fp8_mqa_logits_parity_and_gvr_topk() -> None:
    """Verify SM107 Triton FP8 MQA prefill scorer parity and GVR top-k handoff."""
    from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, true_fp32_matmul
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.cute_dsl_fp8_paged_mqa_logits import (  # noqa: E501
        cute_dsl_fp8_paged_mqa_logits,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
        cute_dsl_gvr_topk_prefill,
        gvr_workspace,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
        cute_dsl_radix_topk_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.fp8_mqa_logits import (
        fp8_mqa_logits,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.indexer_topk_decode import (  # noqa: E501
        indexer_topk_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.ops.attention.triton_fp8_mqa_logits import (  # noqa: E501
        triton_fp8_mqa_logits,
    )

    device = torch.device("cuda", 0)
    assert _idx_mod._load_blackwell_prefill_scorer(device) == (triton_fp8_mqa_logits, None)
    assert cute_dsl_fp8_paged_mqa_logits.ARCHS == SERVED_ARCHS
    assert cute_dsl_gvr_topk_prefill.ARCHS == SERVED_ARCHS
    assert cute_dsl_radix_topk_decode.ARCHS == SERVED_ARCHS
    assert indexer_topk_decode.ARCHS == SERVED_ARCHS
    assert fp8_mqa_logits.ARCHS == frozenset({Arch.SM_100, Arch.SM_103})
    assert triton_fp8_mqa_logits.ARCHS == frozenset({Arch.SM_107})

    for m, n, strided in ((1, 33, False), (17, 2051, True), (129, 4096, False)):
        gen = torch.Generator(device="cuda").manual_seed(m * 1009 + n)
        q = torch.randn(m, 32, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
        k = torch.randn(n, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
        scale = torch.rand(n, device=device, generator=gen) + 0.01
        weight = torch.randn(m, 64, device=device, generator=gen)[:, ::2]
        start = torch.arange(m, device=device, dtype=torch.int32) % max(n // 2, 1)
        end = (start + torch.arange(m, device=device, dtype=torch.int32) * 71 + 1).clamp(max=n + 17)
        if m > 1:
            end[0] = start[0]
        if strided:

            def _strided_view(tensor: torch.Tensor) -> torch.Tensor:
                storage = torch.zeros(tensor.numel() * 2, dtype=tensor.dtype, device=tensor.device)
                storage[::2].copy_(tensor)
                return storage[::2]

            scale, start, end = (_strided_view(t) for t in (scale, start, end))

        actual = triton_fp8_mqa_logits(q, (k, scale), weight, start, end)
        assert actual.stride(0) % 4 == 0
        reference = triton_fp8_mqa_logits.reference(q, (k, scale), weight, start, end)
        torch.testing.assert_close(torch.isneginf(actual), torch.isneginf(reference))
        live = torch.isfinite(reference)
        assert bool(torch.isfinite(actual[live]).all())
        magnitude = torch.zeros_like(reference)
        with true_fp32_matmul():
            for head in range(32):
                magnitude += (q[:, head].float().abs() @ k.float().abs().t()) * weight[
                    :, head : head + 1
                ].abs()
        magnitude *= scale[None, :]
        error = (actual[live].double() - reference[live].double()).abs()
        assert float((error / magnitude[live].double().clamp_min(1e-30)).max()) <= 8 * 2**-23
        rel_rms = error.square().sum().sqrt() / reference[
            live
        ].double().square().sum().sqrt().clamp_min(1e-30)
        assert float(rel_rms) <= 8 * 2**-23

    m, top_k = 17, 2048
    ws = gvr_workspace(device)
    for n in (2051, 2533):
        gen = torch.Generator(device="cuda").manual_seed(n)
        q = torch.randn(m, 32, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
        k = torch.randn(n, 128, device=device, generator=gen).to(torch.float8_e4m3fn)
        scale = torch.rand(n, device=device, generator=gen) + 0.01
        weight = torch.randn(m, 32, device=device, generator=gen)
        start = torch.zeros(m, device=device, dtype=torch.int32)
        end = torch.full_like(start, n)
        end[:3] = torch.tensor([0, 31, top_k], device=device, dtype=torch.int32)
        start[-1] = 32
        logits = triton_fp8_mqa_logits(q, (k, scale), weight, start, end)
        out = torch.full((m, top_k), -7, device=device, dtype=torch.int32)
        cute_dsl_gvr_topk_prefill(logits, start, end, out, top_k, ws)
        for row in range(m):
            lo, hi = int(start[row]), int(end[row])
            if hi - lo <= top_k:
                expected = torch.full_like(out[row], -1)
                expected[: hi - lo] = torch.arange(hi - lo, device=device, dtype=torch.int32)
                torch.testing.assert_close(out[row], expected, rtol=0, atol=0)
            else:
                expected = torch.argsort(logits[row, lo:hi], descending=True, stable=True)[:top_k]
                torch.testing.assert_close(
                    out[row].long().sort().values, expected.sort().values, rtol=0, atol=0
                )


@pytest.mark.cpu_only
def test_use_split_radix_pdl_uses_cached_env_and_explicit_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_use_split_radix_pdl avoids per-step os.environ lookups and honors explicit overrides."""
    import os

    def _forbid_env_read(*args, **kwargs):
        raise AssertionError("per-step os.environ.get must not run in _use_split_radix_pdl")

    monkeypatch.setattr(os.environ, "get", _forbid_env_read)
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda", 0)

    monkeypatch.setattr(_idx_mod, "_ENV_ENABLE_PDL", False)
    assert _idx_mod._use_split_radix_pdl(cuda_dev) is False
    assert _idx_mod._use_split_radix_pdl(cuda_dev, enable_pdl=True) is True

    monkeypatch.setattr(_idx_mod, "_ENV_ENABLE_PDL", True)
    assert _idx_mod._use_split_radix_pdl(cuda_dev) is True
    assert _idx_mod._use_split_radix_pdl(cuda_dev, enable_pdl=False) is False

    monkeypatch.setattr(_idx_mod, "_ENV_ENABLE_PDL", None)
    assert _idx_mod._use_split_radix_pdl(cpu_dev) is False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 0))
    assert _idx_mod._use_split_radix_pdl(cuda_dev) is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    assert _idx_mod._use_split_radix_pdl(cuda_dev) is False
