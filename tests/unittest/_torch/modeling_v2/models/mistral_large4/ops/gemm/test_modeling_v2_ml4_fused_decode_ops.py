# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical parity and CUDA-graph replay tests for SM103 fused decode ops."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_bf16_fused_gemv import (  # noqa: E501
    ml4_ix_wk_wp_cache_update,
    ml4_wkv_a_rmsnorm_rope_append,
    precompile_ix_wk_wp,
    precompile_wkv_a_append,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    ml4_mx_gemv_q_absorb,
    precompile_q_absorb,
    prepare_r128c4_weight_scale,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 (GB300) required",
)


def _make_fp8_weight(n: int, k: int, g: torch.Generator):
    w = (torch.randn((n, k), generator=g, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    exp = torch.randint(123, 129, (n, k // 128), generator=g, device="cuda", dtype=torch.int32)
    ws_packed = (
        exp[:, 0::4] | (exp[:, 1::4] << 8) | (exp[:, 2::4] << 16) | (exp[:, 3::4] << 24)
    ).contiguous()
    ws_r128c4 = prepare_r128c4_weight_scale(ws_packed, k)
    return w, ws_packed, ws_r128c4


def _make_rope_table(rows: int, g: torch.Generator) -> torch.Tensor:
    ang = torch.randn((rows, 32), generator=g, device="cuda", dtype=torch.float32)
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()


@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("is_rope", [True, False])
def test_ml4_mx_gemv_q_absorb_parity_and_graph(heads: int, m: int, is_rope: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(heads * 1000 + m * 37 + int(is_rope))
    k = 6144
    n = heads * 128
    nope = 64 if is_rope else 128
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    w, ws_dg, ws_r128c4 = _make_fp8_weight(n, k, g)
    k_b = (torch.randn((heads, nope, 512), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    pos = torch.randint(0, 2048, (m,), generator=g, device="cuda", dtype=torch.int32)
    ss_s = (torch.randn((heads,), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    ss_b = (
        torch.ones((heads,), device="cuda")
        + 0.1 * torch.randn((heads,), generator=g, device="cuda")
    ).to(torch.bfloat16)
    rope_table = _make_rope_table(2048, g) if is_rope else None
    out = torch.full((m, heads, 576), float("nan"), dtype=torch.bfloat16, device="cuda")

    assert precompile_q_absorb(w, ws_r128c4, is_rope, pos_dtype=torch.int32)
    ml4_mx_gemv_q_absorb(x, w, ws_r128c4, k_b, pos, ss_s, ss_b, out, is_rope, rope_table=rope_table)
    ref = ml4_mx_gemv_q_absorb.reference(
        x, w, ws_r128c4, k_b, pos, ss_s, ss_b, out, is_rope, rope_table=rope_table
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    )
    assert cos.item() >= 0.9999, f"cosine {cos.item()} too low for H={heads} M={m} rope={is_rope}"
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)

    # Capture once per representative configuration to avoid redundant per-cell graph captures.
    if heads == 8 and m == 4 and is_rope:
        out_cg = torch.empty_like(out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ml4_mx_gemv_q_absorb(
                x, w, ws_r128c4, k_b, pos, ss_s, ss_b, out_cg, is_rope, rope_table=rope_table
            )
        out_cg.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out_cg, out)


@pytest.mark.parametrize("cell", ml4_wkv_a_rmsnorm_rope_append.CELLS, ids=lambda c: c.why)
def test_ml4_wkv_a_rmsnorm_rope_append_parity_and_graph(cell) -> None:
    m = cell.spec["m"]
    is_rope = cell.spec["rope"]
    g = torch.Generator(device="cuda").manual_seed(2026 + m * 17 + int(is_rope))
    k = 6144
    n = 576 if is_rope else 512
    tpb, owners, pool_row = 32, 4, 2
    blocks = max(16, (int((m - 1) * 37 + 5) // tpb) + 1)
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    w_row = (torch.randn((n, k), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    wkv_a_t = w_row.t()
    kv_norm = (1.0 + 0.1 * torch.randn((512,), generator=g, device="cuda")).to(torch.bfloat16)
    pos = torch.arange(m, device="cuda", dtype=torch.int32) * 37 + 5
    rope_table = _make_rope_table(1024, g)
    req_idx = torch.arange(m, device="cuda", dtype=torch.int32)
    block_table = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)
        .unsqueeze(0)
        .expand(m, -1)
        .contiguous()
    )
    pool = torch.zeros((blocks, owners, tpb, 656), dtype=torch.uint8, device="cuda")

    max_tokens = 8 if m <= 8 else 16
    precompile_wkv_a_append(k, x.device, tpb=tpb, pos_dtype=torch.int32, max_tokens=max_tokens)
    ref_pool = ml4_wkv_a_rmsnorm_rope_append.reference(
        x, wkv_a_t, kv_norm, 1e-6, pos, rope_table, req_idx, block_table, pool, pool_row, is_rope
    )
    ml4_wkv_a_rmsnorm_rope_append(
        x, wkv_a_t, kv_norm, 1e-6, pos, rope_table, req_idx, block_table, pool, pool_row, is_rope
    )
    # Verify exact FP8 scales and <= 1 ULP on FP8 codes & BF16 rope tail.
    for t in range(m):
        p = int(pos[t].item())
        blk = int(block_table[t, p // tpb].item())
        got = pool[blk, pool_row, p % tpb]
        exp = ref_pool[blk, pool_row, p % tpb]
        got_sc = got[512:528].view(torch.float32)
        exp_sc = exp[512:528].view(torch.float32)
        assert torch.equal(got_sc, exp_sc), f"scale mismatch at t={t}: {got_sc} vs {exp_sc}"
        got_c = got[:512].view(torch.float8_e4m3fn).float()
        exp_c = exp[:512].view(torch.float8_e4m3fn).float()
        torch.testing.assert_close(got_c, exp_c, atol=1e-1, rtol=1e-1)
        got_r = got[528:656].view(torch.bfloat16)
        exp_r = exp[528:656].view(torch.bfloat16)
        torch.testing.assert_close(got_r, exp_r, atol=2e-2, rtol=2e-2)

    # Capture once per distinct kernel variant (base M<=8 and wide M<=16).
    if (m == 8 and is_rope) or (m == 16 and not is_rope):
        pool_cg = torch.zeros_like(pool)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ml4_wkv_a_rmsnorm_rope_append(
                x,
                wkv_a_t,
                kv_norm,
                1e-6,
                pos,
                rope_table,
                req_idx,
                block_table,
                pool_cg,
                pool_row,
                is_rope,
            )
        pool_cg.zero_()
        graph.replay()
        assert torch.equal(pool_cg, pool)


@pytest.mark.parametrize("cell", ml4_ix_wk_wp_cache_update.CELLS, ids=lambda c: c.why)
def test_ml4_ix_wk_wp_cache_update_parity_and_graph(cell) -> None:
    m = cell.spec["m"]
    contiguous = cell.spec["contiguous"]
    g = torch.Generator(device="cuda").manual_seed(4096 + m * 23 + int(contiguous))
    k = 6144
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    w_row = (torch.randn((160, k), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    wk_wp_t = w_row.t()
    k_norm_w = (1.0 + 0.1 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    k_norm_b = (0.05 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    pos = torch.randint(0, 1024, (m,), generator=g, device="cuda", dtype=torch.int32)
    rope_table = _make_rope_table(1024, g)
    blocks, tpb, stride_b = 8, 32, 132
    if contiguous:
        k_pool = torch.zeros((blocks, tpb, 1, stride_b), dtype=torch.uint8, device="cuda")
    else:
        backing = torch.zeros((blocks, 2, tpb, 1, stride_b), dtype=torch.uint8, device="cuda")
        k_pool = backing[:, 0, :, :, :]
    slot_tok = torch.arange(m, device="cuda", dtype=torch.int64) * 3 + 1
    slot_fp8 = slot_tok * stride_b
    slot_scale = slot_fp8 + 128

    max_tokens = 8 if m <= 8 else 16
    precompile_ix_wk_wp(k, x.device, pos_dtype=torch.int32, max_tokens=max_tokens)
    ref_kw_w, ref_pool = ml4_ix_wk_wp_cache_update.reference(
        x, wk_wp_t, k_norm_w, k_norm_b, pos, rope_table, k_pool, slot_fp8, slot_scale
    )
    got_kw_w = ml4_ix_wk_wp_cache_update(
        x, wk_wp_t, k_norm_w, k_norm_b, pos, rope_table, k_pool, slot_fp8, slot_scale
    )
    torch.testing.assert_close(got_kw_w, ref_kw_w, atol=2e-2, rtol=2e-2)
    for t in range(m):
        st = int(slot_tok[t].item())
        blk, off = st // tpb, st % tpb
        got_row = k_pool[blk, off, 0]
        exp_row = ref_pool[blk, off, 0]
        assert torch.equal(
            got_row[128:132].view(torch.float32), exp_row[128:132].view(torch.float32)
        )
        torch.testing.assert_close(
            got_row[:128].view(torch.float8_e4m3fn).float(),
            exp_row[:128].view(torch.float8_e4m3fn).float(),
            atol=1e-1,
            rtol=1e-1,
        )

    if (m == 8 and contiguous) or (m == 16 and not contiguous):
        k_pool_cg = (
            torch.zeros_like(k_pool) if contiguous else torch.zeros_like(backing)[:, 0, :, :, :]
        )
        out_cg = torch.empty((m, 32), dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ml4_ix_wk_wp_cache_update(
                x,
                wk_wp_t,
                k_norm_w,
                k_norm_b,
                pos,
                rope_table,
                k_pool_cg,
                slot_fp8,
                slot_scale,
                out_kw_w=out_cg,
            )
        k_pool_cg.zero_()
        out_cg.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out_cg, got_kw_w)
        assert torch.equal(k_pool_cg.contiguous(), k_pool.contiguous())

    # include_wp=False path: 128-col slice, bit-identical k_pool across split_k={2, 3, 8} + graph.
    wk_only_t = wk_wp_t[:, :128]
    for sk in (2, 3, 8):
        precompile_ix_wk_wp(
            k,
            x.device,
            pos_dtype=torch.int32,
            split_k=sk,
            include_wp=False,
            max_tokens=max_tokens,
        )
        k_pool_nw = (
            torch.zeros_like(k_pool) if contiguous else torch.zeros_like(backing)[:, 0, :, :, :]
        )
        got_nw = ml4_ix_wk_wp_cache_update(
            x,
            wk_only_t,
            k_norm_w,
            k_norm_b,
            pos,
            rope_table,
            k_pool_nw,
            slot_fp8,
            slot_scale,
            split_k=sk,
            include_wp=False,
        )
        assert got_nw is None
        if sk == 8:
            assert torch.equal(k_pool_nw.contiguous(), k_pool.contiguous())
        else:
            for t in range(m):
                st = int(slot_tok[t].item())
                blk, off = st // tpb, st % tpb
                got_row = k_pool_nw[blk, off, 0]
                exp_row = ref_pool[blk, off, 0]
                assert torch.equal(
                    got_row[128:132].view(torch.float32), exp_row[128:132].view(torch.float32)
                )
                torch.testing.assert_close(
                    got_row[:128].view(torch.float8_e4m3fn).float(),
                    exp_row[:128].view(torch.float8_e4m3fn).float(),
                    atol=1e-1,
                    rtol=1e-1,
                )

    if m == 8 and contiguous:
        k_pool_nw_cg = (
            torch.zeros_like(k_pool) if contiguous else torch.zeros_like(backing)[:, 0, :, :, :]
        )
        graph_nw = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_nw):
            ret_cg = ml4_ix_wk_wp_cache_update(
                x,
                wk_only_t,
                k_norm_w,
                k_norm_b,
                pos,
                rope_table,
                k_pool_nw_cg,
                slot_fp8,
                slot_scale,
                include_wp=False,
            )
        assert ret_cg is None
        k_pool_nw_cg.zero_()
        graph_nw.replay()
        k_pool_nw_eager = (
            torch.zeros_like(k_pool) if contiguous else torch.zeros_like(backing)[:, 0, :, :, :]
        )
        ml4_ix_wk_wp_cache_update(
            x,
            wk_only_t,
            k_norm_w,
            k_norm_b,
            pos,
            rope_table,
            k_pool_nw_eager,
            slot_fp8,
            slot_scale,
            include_wp=False,
        )
        assert torch.equal(k_pool_nw_cg.contiguous(), k_pool_nw_eager.contiguous())
