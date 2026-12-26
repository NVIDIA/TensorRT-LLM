# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity and edge-case tests for `qsa_index_topk_hybrid_cute`."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_scores_fp8 import (
    qsa_index_scores_fp8_launch,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_index_topk_hybrid_cute import (
    qsa_index_topk_hybrid_cute,
    qsa_index_topk_hybrid_cute_supports,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_expand_decode import (
    qsa_topk_expand_decode,
)

TPB = 32
CR = 4
TOKEN_TOPK = 2048
K = TOKEN_TOPK // CR
OUT_COLS = TOKEN_TOPK + CR - 1


def _requires_sm10x():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM10x (Blackwell) GPU required for tcgen05 CuTe DSL kernel")


def _make_inputs(
    rows_per_req,
    cached_per_req,
    *,
    seed=0,
    pos_dtype=torch.int32,
    req_dtype=torch.int32,
    extra_bt_cols=0,
):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    n_req = len(rows_per_req)
    total_rows = sum(rows_per_req)
    max_seq = max(c + r for c, r in zip(cached_per_req, rows_per_req))
    n_pages_req = [(c + r + TPB - 1) // TPB for c, r in zip(cached_per_req, rows_per_req)]
    bt_cols = max(n_pages_req) + extra_bt_cols
    total_pages = sum(n_pages_req) + 4

    # Real engine layout: bf16 [pages, 32, 1, 128] storing e4m3 anchors in first 128 bytes per token slot
    raw = torch.randint(
        0, 256, (total_pages, TPB, 1, 256), generator=g, device=dev, dtype=torch.uint8
    )
    raw = torch.where((raw & 0x7F) == 0x7F, raw - 1, raw)
    index_cache = raw.view(torch.bfloat16)

    bt = torch.full((n_req, bt_cols), -1, dtype=torch.int32, device=dev)
    cur = 0
    pos_list, req_list, seq_list = [], [], []
    for r_id, (nr, nc, npg) in enumerate(zip(rows_per_req, cached_per_req, n_pages_req)):
        bt[r_id, :npg] = torch.arange(cur, cur + npg, dtype=torch.int32, device=dev)
        cur += npg
        pos_list.append(torch.arange(nc, nc + nr, dtype=pos_dtype, device=dev))
        req_list.append(torch.full((nr,), r_id, dtype=req_dtype, device=dev))
        seq_list.append(torch.full((nr,), nc + nr, dtype=pos_dtype, device=dev))

    pos = torch.cat(pos_list)
    req = torch.cat(req_list)
    seqlen = torch.cat(seq_list)
    vis = ((pos + 1) // CR).to(torch.int32)
    q = torch.randn((total_rows, 4, 128), generator=g, device=dev, dtype=torch.bfloat16)
    return q, index_cache, bt, pos, req, vis, seqlen, max_seq


def _run_ref(q, index_cache, bt, pos, req, vis, seqlen):
    tk = torch.full((q.shape[0], K), -7, dtype=torch.int32, device=q.device)
    sel = torch.full((q.shape[0], OUT_COLS), -7, dtype=torch.int32, device=q.device)
    s = qsa_index_scores_fp8_launch(q, index_cache, bt, pos, req, TPB, CR, True, True)
    qsa_topk_expand_decode(s, vis, pos, seqlen, tk, CR, TOKEN_TOPK, out=sel, context=True)
    return tk, sel


def test_bitwise_parity_standard_and_ragged():
    _requires_sm10x()
    for rows_per_req, cached_per_req, pdt, rdt in [
        ([2048], [60000], torch.int32, torch.int32),
        ([300, 1200, 700], [500, 40000, 90000], torch.int64, torch.int64),
        ([512, 512], [120, 8200], torch.int32, torch.int64),
    ]:
        q, cache, bt, pos, req, vis, seqlen, max_seq = _make_inputs(
            rows_per_req,
            cached_per_req,
            seed=len(rows_per_req),
            pos_dtype=pdt,
            req_dtype=rdt,
            extra_bt_cols=128,
        )
        tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
        tk = torch.full_like(tk_ref, -7)
        sel = torch.full_like(sel_ref, -7)
        assert qsa_index_topk_hybrid_cute_supports(q, cache, bt, TPB, CR, TOKEN_TOPK, sel)
        live_cols = (max_seq + 4) // CR + 1
        qsa_index_topk_hybrid_cute(
            q,
            cache,
            bt,
            pos,
            req,
            vis,
            seqlen,
            tk,
            sel,
            TPB,
            CR,
            live_cols=live_cols,
            sort_topk=True,
        )
        torch.cuda.synchronize()
        assert torch.equal(tk, tk_ref), f"topk mismatch on {rows_per_req}"
        assert torch.equal(sel, sel_ref), f"sel mismatch on {rows_per_req}"
        # Default sort_topk=False produces the exact same top-512 block set and causal tail
        tk_u, sel_u = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
        qsa_index_topk_hybrid_cute(
            q, cache, bt, pos, req, vis, seqlen, tk_u, sel_u, TPB, CR, live_cols=live_cols
        )
        torch.cuda.synchronize()
        assert torch.equal(torch.sort(tk_u, dim=1).values, torch.sort(tk_ref, dim=1).values)
        assert torch.equal(
            torch.sort(sel_u[:, :TOKEN_TOPK], dim=1).values,
            torch.sort(sel_ref[:, :TOKEN_TOPK], dim=1).values,
        )
        assert torch.equal(sel_u[:, TOKEN_TOPK:], sel_ref[:, TOKEN_TOPK:])


def test_edge_cases_zero_const_and_forced_overflow():
    _requires_sm10x()
    # 1. All-zero keys
    q, cache, bt, pos, req, vis, seqlen, _ = _make_inputs([512], [20000], seed=11)
    cache.zero_()
    tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
    tk, sel = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
    qsa_index_topk_hybrid_cute(
        q, cache, bt, pos, req, vis, seqlen, tk, sel, TPB, CR, sort_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(tk, tk_ref) and torch.equal(sel, sel_ref)

    # 2. All-constant positive scores (every block ties at the same positive value)
    q, cache, bt, pos, req, vis, seqlen, _ = _make_inputs([512], [20000], seed=12)
    cache.view(torch.float8_e4m3fn).fill_(1.0)
    q.fill_(1.0)
    tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
    tk, sel = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
    qsa_index_topk_hybrid_cute(
        q, cache, bt, pos, req, vis, seqlen, tk, sel, TPB, CR, sort_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(tk, tk_ref) and torch.equal(sel, sel_ref)

    # 3. Forced CTA-local overflow fallback (cand_cap=64 forces raw_ac > cand_cap on 100% of rows!)
    q, cache, bt, pos, req, vis, seqlen, _ = _make_inputs([512], [40000], seed=13)
    tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
    tk, sel = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
    qsa_index_topk_hybrid_cute(
        q, cache, bt, pos, req, vis, seqlen, tk, sel, TPB, CR, cand_cap=64, sort_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(tk, tk_ref), "forced overflow fallback topk mismatch"
    assert torch.equal(sel, sel_ref), "forced overflow fallback sel mismatch"

    # 4. Short visible length <= 512 + causal tail
    q, cache, bt, pos, req, vis, seqlen, _ = _make_inputs([300], [50], seed=14)
    tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
    tk, sel = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
    qsa_index_topk_hybrid_cute(
        q, cache, bt, pos, req, vis, seqlen, tk, sel, TPB, CR, sort_topk=True
    )
    torch.cuda.synchronize()
    assert torch.equal(tk, tk_ref) and torch.equal(sel, sel_ref)


def test_edge_cases_default_mode_and_large_tie():
    _requires_sm10x()
    # Cover default unsorted mode on zero, constant-positive, 8192-block tie, overflow, and short rows
    cases = [
        ("zero", [512], [20000], 11, None),
        ("const_pos_8192", [256], [32768], 12, None),
        ("overflow", [512], [40000], 13, 64),
        ("short", [300], [50], 14, None),
    ]
    for name, rpr, cached, seed, cap in cases:
        q, cache, bt, pos, req, vis, seqlen, _ = _make_inputs(rpr, cached, seed=seed)
        if name == "zero":
            cache.zero_()
        elif name == "const_pos_8192":
            cache.view(torch.float8_e4m3fn).fill_(1.0)
            q.fill_(1.0)
        tk_ref, sel_ref = _run_ref(q, cache, bt, pos, req, vis, seqlen)
        kw = {"cand_cap": cap} if cap is not None else {}
        tk_s, sel_s = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
        qsa_index_topk_hybrid_cute(
            q, cache, bt, pos, req, vis, seqlen, tk_s, sel_s, TPB, CR, sort_topk=True, **kw
        )
        tk_u, sel_u = torch.full_like(tk_ref, -7), torch.full_like(sel_ref, -7)
        qsa_index_topk_hybrid_cute(q, cache, bt, pos, req, vis, seqlen, tk_u, sel_u, TPB, CR, **kw)
        torch.cuda.synchronize()
        assert torch.equal(tk_s, tk_ref), f"sorted topk mismatch on {name}"
        assert torch.equal(sel_s, sel_ref), f"sorted sel mismatch on {name}"
        assert torch.equal(torch.sort(tk_u, dim=1).values, torch.sort(tk_ref, dim=1).values), (
            f"default topk mismatch on {name}"
        )
        assert torch.equal(
            torch.sort(sel_u[:, :TOKEN_TOPK], dim=1).values,
            torch.sort(sel_ref[:, :TOKEN_TOPK], dim=1).values,
        ), f"default sel prefix mismatch on {name}"
        assert torch.equal(sel_u[:, TOKEN_TOPK:], sel_ref[:, TOKEN_TOPK:]), name
