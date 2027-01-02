# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical parity and CUDA-graph replay tests for SM103 fused decode ops."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
    build as build_ix_k_cache,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_indexer_k_cache_update import (  # noqa: E501
    cute_dsl_indexer_k_cache_update,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_rope_append import (
    ds_mla_rope_append,
)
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

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402,F401 — needs the path declared above

_SM103 = pytest.mark.skipif(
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


def _make_rope_table(rows: int, g: torch.Generator, *, device: str = "cuda") -> torch.Tensor:
    ang = torch.randn((rows, 32), generator=g, device=device, dtype=torch.float32)
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_rope", [True, False])
def test_wkv_a_reference_is_plain_pytorch_cpu(is_rope: bool) -> None:
    """``ml4_wkv_a_rmsnorm_rope_append.reference`` runs in plain PyTorch without kernel launches."""
    g = torch.Generator().manual_seed(1100 + int(is_rope))
    m, k = 4, 256
    n = 576 if is_rope else 512
    tpb, owners, blocks, pool_row = 32, 4, 4, 1
    x = (torch.randn((m, k), generator=g) * 0.1).to(torch.bfloat16)
    wkv_a_t = (torch.randn((n, k), generator=g) * 0.05).to(torch.bfloat16).t()
    kv_norm = (1.0 + 0.1 * torch.randn((512,), generator=g)).to(torch.bfloat16)
    pos = torch.tensor([0, 3, 33, 64], dtype=torch.int32)
    rope_table = _make_rope_table(128, g, device="cpu")
    req_idx = torch.arange(m, dtype=torch.int32)
    block_table = torch.arange(blocks, dtype=torch.int32).unsqueeze(0).expand(m, -1).contiguous()
    pool = torch.zeros((blocks, owners, tpb, 656), dtype=torch.uint8)

    ref_pool = ml4_wkv_a_rmsnorm_rope_append.reference(
        x, wkv_a_t, kv_norm, 1e-6, pos, rope_table, req_idx, block_table, pool, pool_row, is_rope
    )
    assert torch.equal(pool, torch.zeros_like(pool))
    for t in range(m):
        p = int(pos[t].item())
        blk = int(block_table[t, p // tpb].item())
        row = ref_pool[blk, pool_row, p % tpb]
        scales = row[512:528].view(torch.float32)
        assert torch.all(scales > 0)
        if not is_rope:
            assert torch.equal(row[528:656], torch.zeros(128, dtype=torch.uint8))


@pytest.mark.cpu_only
@pytest.mark.parametrize("include_wp", [True, False])
def test_ix_wk_wp_reference_is_plain_pytorch_cpu(include_wp: bool) -> None:
    """``ml4_ix_wk_wp_cache_update.reference`` runs in plain PyTorch without kernel launches."""
    g = torch.Generator().manual_seed(1200 + int(include_wp))
    m, k = 4, 256
    n = 160 if include_wp else 128
    x = (torch.randn((m, k), generator=g) * 0.1).to(torch.bfloat16)
    wk_wp_t = (torch.randn((n, k), generator=g) * 0.05).to(torch.bfloat16).t()
    k_norm_w = (1.0 + 0.1 * torch.randn((128,), generator=g)).to(torch.float32)
    k_norm_b = (0.05 * torch.randn((128,), generator=g)).to(torch.float32)
    pos = torch.tensor([1, 7, 19, 41], dtype=torch.int32)
    rope_table = _make_rope_table(128, g, device="cpu")
    blocks, tpb, stride_b = 4, 32, 132
    k_pool = torch.zeros((blocks, tpb, 1, stride_b), dtype=torch.uint8)
    slot_tok = torch.arange(m, dtype=torch.int64) * 3 + 1
    slot_fp8 = slot_tok * stride_b
    slot_scale = slot_fp8 + 128

    ref_kw_w, ref_pool = ml4_ix_wk_wp_cache_update.reference(
        x,
        wk_wp_t,
        k_norm_w,
        k_norm_b,
        pos,
        rope_table,
        k_pool,
        slot_fp8,
        slot_scale,
        include_wp=include_wp,
    )
    assert torch.equal(k_pool, torch.zeros_like(k_pool))
    if include_wp:
        assert ref_kw_w is not None and ref_kw_w.shape == (m, 32)
    else:
        assert ref_kw_w is None
    for t in range(m):
        st = int(slot_tok[t].item())
        scale = ref_pool[st // tpb, st % tpb, 0, 128:132].view(torch.float32)
        assert float(scale.item()) > 0.0


@_SM103
@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("is_rope", [True, False])
def test_ml4_mx_gemv_q_absorb_parity(heads: int, m: int, is_rope: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(heads * 1000 + m * 37 + int(is_rope))
    k = 6144
    n = heads * 128
    nope = 64 if is_rope else 128
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    w, _, ws_r128c4 = _make_fp8_weight(n, k, g)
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


@_SM103
@pytest.mark.parametrize("cell", ml4_wkv_a_rmsnorm_rope_append.CELLS, ids=lambda c: c.why)
def test_ml4_wkv_a_rmsnorm_rope_append_parity(cell) -> None:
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
    with validating(ml4_wkv_a_rmsnorm_rope_append):
        ml4_wkv_a_rmsnorm_rope_append(
            x,
            wkv_a_t,
            kv_norm,
            1e-6,
            pos,
            rope_table,
            req_idx,
            block_table,
            pool,
            pool_row,
            is_rope,
        )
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


@_SM103
@pytest.mark.parametrize("cell", ml4_ix_wk_wp_cache_update.CELLS, ids=lambda c: c.why)
def test_ml4_ix_wk_wp_cache_update_parity(cell) -> None:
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
    with validating(ml4_ix_wk_wp_cache_update):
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
        with validating(ml4_ix_wk_wp_cache_update):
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


@_SM103
def test_ml4_bf16_fused_gemv_unfused_kernel_parity() -> None:
    """Supplementary check against the unfused production kernel chains."""
    g = torch.Generator(device="cuda").manual_seed(6060)
    m, k = 8, 6144
    tpb, owners, blocks, pool_row, stride_b = 32, 4, 16, 2, 132
    x = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    rope_table = _make_rope_table(1024, g)
    pos = torch.arange(m, device="cuda", dtype=torch.int32) * 29 + 3

    wkv_a_t = (torch.randn((576, k), generator=g, device="cuda") * 0.05).to(torch.bfloat16).t()
    kv_norm = (1.0 + 0.1 * torch.randn((512,), generator=g, device="cuda")).to(torch.bfloat16)
    req_idx = torch.arange(m, device="cuda", dtype=torch.int32)
    block_table = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)
        .unsqueeze(0)
        .expand(m, -1)
        .contiguous()
    )
    pool_fused = torch.zeros((blocks, owners, tpb, 656), dtype=torch.uint8, device="cuda")
    pool_unfused = torch.zeros_like(pool_fused)
    precompile_wkv_a_append(k, x.device, tpb=tpb, pos_dtype=torch.int32, max_tokens=8)
    ml4_wkv_a_rmsnorm_rope_append(
        x, wkv_a_t, kv_norm, 1e-6, pos, rope_table, req_idx, block_table, pool_fused, pool_row, True
    )
    kv = torch.matmul(x, wkv_a_t)
    c_kv = kv[:, :512].contiguous()
    flashinfer_rmsnorm(c_kv, kv_norm, 1e-6, out=c_kv)
    ds_mla_rope_append(
        torch.cat([c_kv, kv[:, 512:]], dim=-1),
        None,
        pos,
        rope_table,
        req_idx,
        block_table,
        pool_unfused,
        pool_row,
        True,
    )
    for t in range(m):
        p = int(pos[t].item())
        blk = int(block_table[t, p // tpb].item())
        got = pool_fused[blk, pool_row, p % tpb]
        exp = pool_unfused[blk, pool_row, p % tpb]
        assert torch.equal(got[512:528].view(torch.float32), exp[512:528].view(torch.float32))
        torch.testing.assert_close(
            got[:512].view(torch.float8_e4m3fn).float(),
            exp[:512].view(torch.float8_e4m3fn).float(),
            atol=1e-1,
            rtol=1e-1,
        )

    wk_wp_t = (torch.randn((160, k), generator=g, device="cuda") * 0.05).to(torch.bfloat16).t()
    k_norm_w = (1.0 + 0.1 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    k_norm_b = (0.05 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    k_pool_fused = torch.zeros((blocks, tpb, 1, stride_b), dtype=torch.uint8, device="cuda")
    k_pool_unfused = torch.zeros_like(k_pool_fused)
    slot_tok = torch.arange(m, device="cuda", dtype=torch.int64) * 3 + 1
    slot_fp8 = slot_tok * stride_b
    slot_scale = slot_fp8 + 128
    precompile_ix_wk_wp(k, x.device, pos_dtype=torch.int32, max_tokens=8)
    got_kw_w = ml4_ix_wk_wp_cache_update(
        x, wk_wp_t, k_norm_w, k_norm_b, pos, rope_table, k_pool_fused, slot_fp8, slot_scale
    )
    kw = torch.matmul(x, wk_wp_t)
    compiled = build_ix_k_cache(x.device.index, is_neox=False, cache_contiguous=True)
    cute_dsl_indexer_k_cache_update(
        kw[:, :128],
        k_norm_w,
        k_norm_b,
        pos,
        rope_table.view(-1, 2, 32),
        k_pool_unfused,
        slot_fp8,
        slot_scale,
        m,
        is_neox=False,
        compiled=compiled,
        validate=False,
    )
    torch.testing.assert_close(got_kw_w, kw[:, 128:], atol=2e-2, rtol=2e-2)
    for t in range(m):
        st = int(slot_tok[t].item())
        got_row = k_pool_fused[st // tpb, st % tpb, 0]
        exp_row = k_pool_unfused[st // tpb, st % tpb, 0]
        assert torch.equal(
            got_row[128:132].view(torch.float32), exp_row[128:132].view(torch.float32)
        )
        torch.testing.assert_close(
            got_row[:128].view(torch.float8_e4m3fn).float(),
            exp_row[:128].view(torch.float8_e4m3fn).float(),
            atol=1e-1,
            rtol=1e-1,
        )


@_SM103
@pytest.mark.parametrize("variant", ["tp_lowm_rope", "dep_wide_nope_strided"])
def test_ml4_fused_decode_attention_frontend_cuda_graph_replay(variant: str) -> None:
    """Capture each independently captured decode attention front-end once, then replay on
    changed inputs and compare bit-exact against eager execution."""
    g = torch.Generator(device="cuda").manual_seed(9001 if variant == "tp_lowm_rope" else 9002)
    k = 6144
    tpb, owners, blocks, pool_row, stride_b = 32, 4, 24, 2, 132
    rope_table = _make_rope_table(1024, g)

    if variant == "tp_lowm_rope":
        m, heads, is_rope, contiguous, include_wp = 4, 8, True, True, True
    else:
        m, heads, is_rope, contiguous, include_wp = 16, 0, False, False, False

    x_buf = (torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    pos_buf = torch.randint(0, 512, (m,), generator=g, device="cuda", dtype=torch.int32)
    req_idx = torch.arange(m, device="cuda", dtype=torch.int32)
    block_table = (
        torch.arange(blocks, device="cuda", dtype=torch.int32)
        .unsqueeze(0)
        .expand(m, -1)
        .contiguous()
    )
    wkv_a_t = (
        (torch.randn((576 if is_rope else 512, k), generator=g, device="cuda") * 0.05)
        .to(torch.bfloat16)
        .t()
    )
    kv_norm = (1.0 + 0.1 * torch.randn((512,), generator=g, device="cuda")).to(torch.bfloat16)
    wk_wp_t = (
        (torch.randn((160 if include_wp else 128, k), generator=g, device="cuda") * 0.05)
        .to(torch.bfloat16)
        .t()
    )
    k_norm_w = (1.0 + 0.1 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    k_norm_b = (0.05 * torch.randn((128,), generator=g, device="cuda")).to(torch.float32)
    slot_fp8_buf = (torch.arange(m, device="cuda", dtype=torch.int64) * 3 + 1) * stride_b
    slot_scale_buf = slot_fp8_buf + 128

    pool_cg = torch.zeros((blocks, owners, tpb, 656), dtype=torch.uint8, device="cuda")
    if contiguous:
        k_pool_cg = torch.zeros((blocks, tpb, 1, stride_b), dtype=torch.uint8, device="cuda")
    else:
        backing_cg = torch.zeros((blocks, 2, tpb, 1, stride_b), dtype=torch.uint8, device="cuda")
        k_pool_cg = backing_cg[:, 0, :, :, :]

    out_kw_cg = torch.empty((m, 32), dtype=torch.bfloat16, device="cuda") if include_wp else None
    if heads > 0:
        w_q, _, ws_r128c4 = _make_fp8_weight(heads * 128, k, g)
        k_b = (torch.randn((heads, 64, 512), generator=g, device="cuda") * 0.05).to(torch.bfloat16)
        ss_s = (torch.randn((heads,), generator=g, device="cuda") * 0.1).to(torch.bfloat16)
        ss_b = (
            torch.ones((heads,), device="cuda")
            + 0.1 * torch.randn((heads,), generator=g, device="cuda")
        ).to(torch.bfloat16)
        out_q_cg = torch.empty((m, heads, 576), dtype=torch.bfloat16, device="cuda")
        assert precompile_q_absorb(w_q, ws_r128c4, True, pos_dtype=torch.int32)
    else:
        out_q_cg = None

    max_tokens = 8 if m <= 8 else 16
    precompile_wkv_a_append(k, x_buf.device, tpb=tpb, pos_dtype=torch.int32, max_tokens=max_tokens)
    precompile_ix_wk_wp(
        k, x_buf.device, pos_dtype=torch.int32, include_wp=include_wp, max_tokens=max_tokens
    )

    def _run_frontend(pool_dst, k_pool_dst, out_q_dst, out_kw_dst):
        if out_q_dst is not None:
            ml4_mx_gemv_q_absorb(
                x_buf,
                w_q,
                ws_r128c4,
                k_b,
                pos_buf,
                ss_s,
                ss_b,
                out_q_dst,
                True,
                rope_table=rope_table,
            )
        ml4_wkv_a_rmsnorm_rope_append(
            x_buf,
            wkv_a_t,
            kv_norm,
            1e-6,
            pos_buf,
            rope_table,
            req_idx,
            block_table,
            pool_dst,
            pool_row,
            is_rope,
        )
        ml4_ix_wk_wp_cache_update(
            x_buf,
            wk_wp_t,
            k_norm_w,
            k_norm_b,
            pos_buf,
            rope_table,
            k_pool_dst,
            slot_fp8_buf,
            slot_scale_buf,
            out_kw_w=out_kw_dst,
            include_wp=include_wp,
        )

    # Warmup and capture once.
    _run_frontend(pool_cg, k_pool_cg, out_q_cg, out_kw_cg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_frontend(pool_cg, k_pool_cg, out_q_cg, out_kw_cg)

    # Replay across multiple steps with changed inputs and compare against eager execution.
    for step in range(1, 4):
        x_buf.copy_((torch.randn((m, k), generator=g, device="cuda") * 0.1).to(torch.bfloat16))
        pos_buf.copy_(torch.arange(m, device="cuda", dtype=torch.int32) * 31 + (step * 7) % 19)
        new_slot_tok = torch.arange(m, device="cuda", dtype=torch.int64) * 5 + step
        slot_fp8_buf.copy_(new_slot_tok * stride_b)
        slot_scale_buf.copy_(slot_fp8_buf + 128)

        pool_cg.zero_()
        k_pool_cg.zero_()
        if out_q_cg is not None:
            out_q_cg.fill_(float("nan"))
        if out_kw_cg is not None:
            out_kw_cg.fill_(float("nan"))
        graph.replay()

        pool_eager = torch.zeros_like(pool_cg)
        if contiguous:
            k_pool_eager = torch.zeros_like(k_pool_cg)
        else:
            k_pool_eager = torch.zeros_like(backing_cg)[:, 0, :, :, :]
        out_q_eager = torch.empty_like(out_q_cg) if out_q_cg is not None else None
        out_kw_eager = torch.empty_like(out_kw_cg) if out_kw_cg is not None else None
        _run_frontend(pool_eager, k_pool_eager, out_q_eager, out_kw_eager)

        assert torch.equal(pool_cg, pool_eager)
        assert torch.equal(k_pool_cg.contiguous(), k_pool_eager.contiguous())
        if out_q_cg is not None:
            assert torch.equal(out_q_cg, out_q_eager)
        if out_kw_cg is not None:
            assert torch.equal(out_kw_cg, out_kw_eager)
