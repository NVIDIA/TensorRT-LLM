# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity and CUDA graph replay for DSpark attention, context scatter and draft projections."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
    k31_dspark_gqa_ops as gqa_ops,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
    k31_dspark_swa_attn as swa_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.k31_dspark_gqa_ops import (
    k31_dspark_linear_ar_add_rmsnorm,
)
from tensorrt_llm._torch.speculative.dflash_attention import get_dflash_trtllm_gen_ops


def _require_sm100() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    major, _ = torch.cuda.get_device_capability(0)
    if major < 10:
        pytest.skip(f"requires SM100+, got SM{major}x")
    return torch.device("cuda:0")


def _make_cos_sin_cache(max_pos: int, head_dim: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (
        10_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    angles = torch.outer(pos, inv_freq)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


@pytest.mark.parametrize(
    "b,n,hq,hkv,hd,ctx_lens",
    [
        (1, 7, 6, 1, 64, [3000]),
        (2, 8, 6, 1, 64, [0, 3500]),
        (1, 8, 3, 1, 64, [2048]),
        (8, 6, 12, 2, 64, [0, 17, 512, 2047, 2048, 2500, 3200, 4096]),
        (1, 8, 4, 1, 128, [3000]),
    ],
)
def test_k31_dspark_swa_attn_gpu_parity_and_cg(b, n, hq, hkv, hd, ctx_lens) -> None:
    dev = _require_sm100()
    ops = get_dflash_trtllm_gen_ops()
    gen = torch.Generator(device=dev).manual_seed(101 + b * 17 + hq * 7 + hd)
    page_size, window_left = 64, 2047
    max_seq = max(max(ctx_lens) + n, page_size)
    pages_per_slot = (max_seq + page_size - 1) // page_size
    num_pages = b * pages_per_slot + 4
    num_tokens = b * n
    qkv_cols = (hq + 2 * hkv) * hd

    qkv = (torch.randn((num_tokens, qkv_cols), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    qw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    kw = (torch.randn((hd,), generator=gen, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    cos_sin = _make_cos_sin_cache(max(max_seq + 64, 8192), hd, dev)
    block_tables = (
        torch.randperm(num_pages, generator=gen, device=dev, dtype=torch.int32)[
            : b * pages_per_slot
        ]
        .reshape(b, pages_per_slot)
        .contiguous()
    )
    base_kv = (torch.randn((num_pages, 2, hkv, page_size, hd), generator=gen, device=dev) * 0.4).to(
        torch.bfloat16
    )

    ctx_t = torch.tensor(ctx_lens, dtype=torch.int32, device=dev)
    seq_lens = (ctx_t + n).contiguous()
    append_pos = ctx_t.view(-1, 1) + torch.arange(n, dtype=torch.int32, device=dev).view(1, -1)
    block_pages = (
        block_tables.gather(1, (append_pos // page_size).long())
        .reshape(-1)
        .to(torch.int32)
        .contiguous()
    )
    block_offsets = (append_pos % page_size).reshape(-1).to(torch.int32).contiguous()
    positions = append_pos.reshape(-1).to(torch.int32).contiguous()

    kv_ref = base_kv.clone()
    kv_tgen = base_kv.clone()
    kv_fused = base_kv.clone()

    inputs = (qkv, qw, kw, cos_sin, positions)
    pages = (block_tables, seq_lens, block_pages, block_offsets)
    attention = dict(
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        block_size=n,
        window_left=window_left,
        eps=1e-5,
    )
    out_ref = swa_mod.reference_dspark_swa_attn(*inputs, kv_ref, *pages, **attention)

    q_flat = gqa_ops.k31_gqa_qk_norm_rope_append(
        qkv,
        qw,
        kw,
        cos_sin,
        positions,
        block_pages,
        block_offsets,
        kv_tgen,
        num_heads=hq,
        num_kv_heads=hkv,
        head_dim=hd,
        eps=1e-5,
        folded_layout=False,
    )
    out_tgen = torch.empty_like(out_ref)
    ops.batch_decode_with_kv_cache(
        query=q_flat,
        kv_cache=(kv_tgen[:, 0], kv_tgen[:, 1]),
        workspace_buffer=torch.zeros(64 << 20, dtype=torch.uint8, device=dev),
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=pages_per_slot * page_size,
        bmm1_scale=hd**-0.5,
        bmm2_scale=1.0,
        window_left=window_left,
        out=out_tgen,
        sinks=None,
        enable_pdl=True,
        kv_layout="HND",
        backend="trtllm-gen",
        q_len_per_req=n,
        max_q_len=None,
        cum_seq_lens_q=None,
        kv_cache_sf=None,
        uses_shared_paged_kv_idx=True,
        bmm1_scale_log2=None,
        return_lse=False,
        multi_ctas_kv_counter_buffer=torch.zeros(1 << 20, dtype=torch.uint8, device=dev),
    )

    scratch = swa_mod.K31DSparkSwaScratch(b, hq, hd, 32, dev)
    out_fused = torch.empty_like(out_ref)

    def run_swa(out: torch.Tensor) -> None:
        swa_mod.k31_dspark_swa_attn(
            *inputs,
            kv_fused,
            *pages,
            **attention,
            out=out,
            scratch=scratch,
            use_pdl=True,
        )

    run_swa(out_fused)
    torch.cuda.synchronize()

    assert not torch.isnan(out_fused).any()
    assert int((scratch.cnt != 0).sum().item()) == 0
    assert float((kv_fused.float() - kv_tgen.float()).abs().max().item()) <= 1e-2
    assert float((out_fused.float() - out_ref.float()).abs().max().item()) <= 1e-2
    assert float((out_fused.float() - out_tgen.float()).abs().max().item()) <= 1e-2

    # CUDA-graph capture & 5x replay stability
    expected = out_fused.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_swa(out_fused)
    qkv.neg_()
    run_swa(expected)
    for _ in range(5):
        out_fused.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_fused, expected)
        assert int((scratch.cnt != 0).sum().item()) == 0


@pytest.mark.parametrize("batch", [21, 36])
def test_k31_dep_draft_qk_append_and_context_scatter(batch: int) -> None:
    dev = _require_sm100()
    if torch.cuda.get_device_capability(dev) != (10, 3):
        pytest.skip("requires SM103 DEP draft geometry")
    gen = torch.Generator(device=dev).manual_seed(324)
    draft_width, layers, nq, nkv, hd = 5, 5, 96, 16, 64
    page_size = 64
    pages = (batch * (draft_width + 1) + page_size - 1) // page_size
    draft_rows = batch * draft_width
    verify_rows = batch * (draft_width + 1)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=dev, dtype=torch.bfloat16, generator=gen)

    cs = _make_cos_sin_cache(4096, hd, dev)
    positions = torch.randint(4096, (verify_rows,), device=dev, dtype=torch.int32, generator=gen)
    addresses = torch.randperm(pages * page_size, device=dev, generator=gen)[:verify_rows]
    page_ids = (addresses // page_size).int()
    offsets = (addresses % page_size).int()
    shape = (layers, pages, 2, nkv, page_size, hd)
    cache = torch.full(shape, 19.0, device=dev, dtype=torch.bfloat16)
    expected = cache.clone()
    single_head_cache = cache.clone()

    kv = randn(verify_rows, layers, 2, nkv + 1, hd)[:, :, :, :nkv]
    weights = randn(layers, hd)
    store_mask = (addresses % 3 != 1).to(torch.uint8)
    ctx = (kv, weights, cs, positions, page_ids, offsets, store_mask)
    gqa_ops.reference_ctx_kv_norm_rope_scatter(*ctx, expected)
    gqa_ops.k31_gqa_ctx_kv_norm_rope_scatter(*ctx, cache, group_wide_k5_heads=True)
    torch.testing.assert_close(cache, expected, rtol=1e-2, atol=1e-2)
    # Two smaller calls use the single-head reduction on identical inputs and destinations.
    for rows in (slice(0, verify_rows // 2), slice(verify_rows // 2, None)):
        gqa_ops.k31_gqa_ctx_kv_norm_rope_scatter(
            kv[rows],
            weights,
            cs,
            positions[rows],
            page_ids[rows],
            offsets[rows],
            store_mask[rows],
            single_head_cache,
        )
    assert torch.equal(cache, single_head_cache)

    cols = (nq + 2 * nkv) * hd
    qkv = randn(draft_rows, cols + hd)[:, :cols]
    destination = page_ids[:draft_rows].clone()
    destination[::7] = -1
    qw, kw = randn(hd), randn(hd)
    append = (
        qkv,
        qw,
        kw,
        cs,
        positions[:draft_rows],
        destination,
        offsets[:draft_rows],
    )
    expected_q = gqa_ops.reference_qk_norm_rope_append(*append, expected[0])
    actual_q = gqa_ops.k31_gqa_qk_norm_rope_append(*append, cache[0], group_wide_k5_heads=True)
    torch.testing.assert_close(actual_q, expected_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(cache[0], expected[0], rtol=1e-2, atol=1e-2)
    q_parts = []
    for rows in (slice(0, draft_rows // 2), slice(draft_rows // 2, draft_rows)):
        q_parts.append(
            gqa_ops.k31_gqa_qk_norm_rope_append(
                qkv[rows],
                qw,
                kw,
                cs,
                positions[rows],
                destination[rows],
                offsets[rows],
                single_head_cache[0],
            )
        )
    assert torch.equal(actual_q, torch.cat(q_parts))
    assert torch.equal(cache[0], single_head_cache[0])

    # Wider destinations must preserve the activation rounding of the RoPE result.
    wide_cache = cache[0].float()
    wide_q = torch.empty_like(actual_q, dtype=torch.float32)
    gqa_ops.k31_gqa_qk_norm_rope_append(*append, wide_cache, q_out=wide_q, group_wide_k5_heads=True)
    assert torch.equal(wide_q, actual_q.float())
    assert torch.equal(wide_cache, cache[0].float())


@pytest.mark.parametrize("rows", [105, 160])
def test_k31_dep_draft_down_residual_norm(rows: int) -> None:
    dev = _require_sm100()
    if torch.cuda.get_device_capability(dev) != (10, 3):
        pytest.skip("requires SM103 DEP draft geometry")
    gen = torch.Generator(device=dev).manual_seed(5687)
    intermediate, hidden = 14336, 7168
    x = torch.randn((rows, intermediate), dtype=torch.bfloat16, device=dev, generator=gen)
    weight = torch.randn((hidden, intermediate), dtype=torch.bfloat16, device=dev, generator=gen)
    residual = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev, generator=gen)
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=dev, generator=gen)
    # Grad-enabled ordinary linear and grouped inference receive identical frozen weights.
    with torch.enable_grad():
        expected, expected_residual = k31_dspark_linear_ar_add_rmsnorm(
            x, weight, residual.clone(), norm, 1e-5
        )
    with torch.inference_mode():
        result, result_residual = k31_dspark_linear_ar_add_rmsnorm(
            x, weight, residual.clone(), norm, 1e-5, group_output=True
        )
    assert torch.equal(result_residual, expected_residual)
    assert torch.equal(result, expected)
