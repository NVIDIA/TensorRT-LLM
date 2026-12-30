# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused regression tests for the Step-5 SM103 integrated kernels, CopyPlan, and RuntimeHooks."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified import (
    kernels as K,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified import (
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops import (
    attention as A,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, copy_plan_of
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import check_one_copy_path
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks, runtime_hooks_of


def _require_sm10x():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM10x (Blackwell) GPU required")


# ------------------------------------------------------------------ CPU-only contracts --


@pytest.mark.cpu_only
def test_copy_plan_and_runtime_hooks_contract():
    """Both the decoder shell and VLM wrapper expose a valid CopyPlan + RuntimeHooks with
    no conflict against legacy step-input packing."""
    plan = copy_plan_of(M.ModelingV2Step5PreviewNvfp4Sm103Unified)
    hooks = runtime_hooks_of(M.ModelingV2Step5PreviewNvfp4Sm103Unified)
    assert isinstance(plan, CopyPlan) and bool(plan)
    assert isinstance(hooks, RuntimeHooks)
    assert not hooks.pack_step_inputs
    assert hooks.loop_on_execution_stream
    assert hooks.merge_tuned_tactics_across_ranks
    check_one_copy_path(M.ModelingV2Step5PreviewNvfp4Sm103Unified, plan, hooks)
    # VLM wrapper delegates copy_plan to its inner llm shell.
    assert isinstance(M.Step5PreviewNvfp4Sm103UnifiedForConditionalGenerationV2.copy_plan, property)


@pytest.mark.cpu_only
def test_sparse_prefill_limits_to_live_pages() -> None:
    """Keep cached pages and the final partial page for each context in a mixed step."""
    bound = SimpleNamespace(
        tokens_per_block=32,
        regions_per_block=4,
        slot_pool=0,
        slot_scale=1,
        kz_pool=1,
        kz_scale=1,
        swa_pool=None,
    )
    target = SimpleNamespace(core=SimpleNamespace(region=8, _bound=bound))
    lengths = torch.tensor([32, 65, 128], dtype=torch.int32)
    offsets = torch.arange(2 * 3 * 2 * 8, dtype=torch.int32).view(2, 3, 2, 8)
    md = SimpleNamespace(
        num_seqs=3,
        num_contexts=2,
        seq_lens=torch.tensor([1, 2, 1]),
        kv_lens_runtime=lengths,
        kv_lens_cuda_runtime=lengths,
        kv_cache_block_offsets=offsets,
    )
    plan = M.PrefillTarget._plan(target, md, torch.tensor([31, 63, 64, 127]))
    assert plan.table.shape == (3, 8)
    assert len(plan.ctx_tables) == 2
    for row, pages in enumerate((1, 3)):
        table = plan.ctx_tables[row]
        assert table.data_ptr() == plan.table[row].data_ptr()
        assert table.stride() == (pages, 1)
        torch.testing.assert_close(table, offsets[0, row : row + 1, 0, :pages])
    assert plan.kz_slot.tolist() == [48, 65, 66, 83]


@pytest.mark.cpu_only
def test_step5_piecewise_prefill_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise row and capture guards without initializing CUDA."""
    stream = SimpleNamespace(cuda_stream=1)
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target._piecewise = False
    target._pieces = {}
    assert target._piece(1024, stream) is None
    target._piecewise = True
    assert target._piece(512, stream) is None
    assert target._piece(2049, stream) is None
    assert target._piece(1024, None) is None
    assert target._piece(1024, SimpleNamespace(cuda_stream=0)) is None
    with torch.enable_grad():
        assert target._piece(1024, stream) is None
    with torch.no_grad():
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert target._piece(1024, stream) is None
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(M, "is_in_breakable_cuda_graph", lambda: True)
        assert target._piece(1024, stream) is None
        monkeypatch.setattr(M, "is_in_breakable_cuda_graph", lambda: False)
        monkeypatch.setattr(
            M, "AutoTuner", SimpleNamespace(get=lambda: SimpleNamespace(is_tuning_mode=True))
        )
        assert target._piece(1024, stream) is None
    assert not target._pieces


@torch.inference_mode()
def test_step5_piecewise_prefill_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check two graphs in one pool with new inputs and shrinking or growing row counts."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA graph replay requires one GPU")

    captured = False

    def run(piece: M._PrefillPiece, core: object, layer: SimpleNamespace) -> None:
        nonlocal captured
        captured |= torch.cuda.is_current_stream_capturing()
        update = piece.attention.float() * layer.index
        piece.residual.add_(update)
        piece.output.copy_(piece.residual)

    monkeypatch.setattr(M._PrefillPiece, "_run", run)
    target = M.PrefillTarget.__new__(M.PrefillTarget)
    target.core = SimpleNamespace(
        dims=SimpleNamespace(hidden=4, heads=1, head_dim=4, dtype=torch.bfloat16)
    )
    target._pieces = {}
    target._piecewise = True
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        piece = target._piece(513, stream)
        assert piece is not None and piece.residual.shape == (1024, 4)
        assert target._piece(1024, torch.cuda.Stream()) is None
        for rows, bucket in ((1025, 1536), (2048, 2048)):
            other = target._piece(rows, stream)
            assert other is not None and other.attention.shape == (bucket, 4)
        for step, rows in enumerate((1024, 513, 1024, 777)):
            piece.residual.fill_(torch.nan)
            piece.attention.fill_(torch.nan)
            h = torch.full((rows, 4), step, dtype=torch.bfloat16, device="cuda")
            residual = piece.begin(h)
            assert residual.shape == h.shape and residual.dtype == torch.float32
            expected = h.float()
            for index in (3, 4):
                attn = torch.full_like(h, step + index)
                output = piece.apply(target.core, SimpleNamespace(index=index), attn)
                expected.add_(attn.float(), alpha=index)
                torch.testing.assert_close(residual, expected, rtol=0, atol=0)
                torch.testing.assert_close(output, expected.bfloat16(), rtol=0, atol=0)
            assert not torch.count_nonzero(piece.residual[rows:])
        assert captured


# ------------------------------------------------------------------ SM10x kernel parity --


@pytest.mark.parametrize("rotary_dim", [192, 64])
def test_qkv_direct_paged_store(rotary_dim: int) -> None:
    """Direct writes preserve BF16 values, padding and untouched pages of the KV pool."""
    _require_sm10x()
    ew = import_module(f"{K.__name__}.step5_elementwise_fusions")
    triton_qkv_qk_norm_rope_pad = ew.triton_qkv_qk_norm_rope_pad

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(42 + rotary_dim)
    rows, h, hkv, hd, pad = 9, 16, 1, 192, 256
    n_qkvg = (h + 2 * hkv) * hd + h
    n_idx = 4 * 256 + 2 * 256 + 4
    # Simulate non-contiguous slices from a fused [qkvg | idx] projection.
    fused = torch.randn((rows, n_qkvg + n_idx), generator=gen, device=dev, dtype=torch.bfloat16)
    proj_qkvg = fused[:, :n_qkvg]

    q_norm = torch.randn((hd,), generator=gen, device=dev, dtype=torch.float32) * 0.1
    k_norm = torch.randn((hd,), generator=gen, device=dev, dtype=torch.float32) * 0.1
    cos_sin = M._rope_table(1e4, rotary_dim, None, 64, dev)
    positions = torch.arange(rows, device=dev, dtype=torch.int32) * 3

    qkv = torch.full((rows, (h + 2 * hkv) * pad), 7.0, dtype=torch.bfloat16, device=dev)
    triton_qkv_qk_norm_rope_pad(
        proj_qkvg, q_norm, k_norm, cos_sin, positions, qkv, h, hkv, 1e-5, write_pad_zero=True
    )
    qkv_3d = qkv.view(rows, h + 2 * hkv, pad)
    assert torch.all(qkv_3d[:, :, hd:] == 0)
    # Verify V passthrough is bit-exact.
    v_ref = proj_qkvg[:, (h + hkv) * hd : (h + 2 * hkv) * hd].view(rows, hkv, hd)
    assert torch.equal(qkv_3d[:, h + hkv :, :hd], v_ref)

    # Compare direct writes against the two-step QKV projection and paged store.
    packed = proj_qkvg.contiguous()
    args = (packed, q_norm, k_norm, cos_sin, positions)
    ref = torch.empty_like(qkv)
    triton_qkv_qk_norm_rope_pad(*args, ref, h, hkv, write_pad_zero=True)
    ref_heads = ref.view(rows, h + 2 * hkv, pad)
    width = pad if rotary_dim == 192 else hd
    table = torch.tensor([[3, -1], [2, 1], [0, 4]], device=dev, dtype=torch.int32)
    pages = M._decode_pages(table, (positions.long() // 16).view(3, 3))
    pool = qkv.new_full((4, 4, 1, 16, width), -7)
    expected = pool.clone()
    req = torch.arange(3, dtype=torch.int32, device=dev).repeat_interleave(3)
    M.qsa_paged_kv_store(
        ref_heads[:, h : h + 1, :width],
        ref_heads[:, h + 1 :, :width],
        expected[:, 0],
        expected[:, 1],
        req,
        positions,
        table,
        16,
    )
    direct = torch.empty_like(qkv)
    assert triton_qkv_qk_norm_rope_pad(
        *args, direct, h, hkv, write_pad_zero=True, paged_kv=(pool[:, 0], pool[:, 1], pages)
    )
    assert torch.equal(direct[:, : h * pad], ref[:, : h * pad])
    assert torch.equal(pool.view(torch.int16), expected.view(torch.int16))


def test_csa_kz_compress_and_cute_topk_expand():
    _require_sm10x()
    kz_mod = import_module(f"{K.__name__}.csa_kz_compress_fused")
    tk_mod = import_module(f"{K.__name__}.step5_topk_expand_cute")
    triton_csa_decode_kz_store_and_compress = kz_mod.triton_csa_decode_kz_store_and_compress
    step5_csa_score_topk_expand_decode = tk_mod.step5_csa_score_topk_expand_decode
    step5_csa_score_topk_expand_prefill = tk_mod.step5_csa_score_topk_expand_prefill
    csa_index_scores = import_module(f"{A.__name__}.csa_index_scores").csa_index_scores
    csa_region_compress = import_module(f"{A.__name__}.csa_region_compress").csa_region_compress

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(123)
    tpb, region, dim = 32, 8, 256
    rpb = tpb // region
    pages = 160
    kz = torch.randn((pages, tpb, 2, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    summary = torch.zeros((pages, rpb, dim), device=dev, dtype=torch.bfloat16)
    table = torch.arange(pages, dtype=torch.int32, device=dev).view(1, pages)
    req = torch.zeros((2,), dtype=torch.int32, device=dev)
    # Row 0: pos=14 (not region-end, must NOT overwrite summary); Row 1: pos=15 (region 1 complete!).
    pos = torch.tensor([14, 15], dtype=torch.int32, device=dev)
    k = torch.randn((2, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    z = torch.randn((2, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    sentinel = torch.full((dim,), 1.5, device=dev, dtype=torch.bfloat16)
    summary[0, 1] = sentinel
    # Only row 0 first (pos=14 -> incomplete): summary must stay sentinel.
    triton_csa_decode_kz_store_and_compress(
        k[:1], z[:1], kz, summary, table, req[:1], pos[:1], tpb, region, only_completed=True
    )
    assert torch.equal(summary[0, 1], sentinel)
    # Row 1 (pos=15 -> completes region 1): summary must match csa_region_compress.
    triton_csa_decode_kz_store_and_compress(
        k[1:], z[1:], kz, summary, table, req[1:], pos[1:], tpb, region, only_completed=True
    )
    ref_sum = csa_region_compress(kz[0:1, 8:16, 0], kz[0:1, 8:16, 1])[0]
    assert torch.equal(summary[0, 1], ref_sum)

    # CuTe score + Top-512 + expand + tail (both decode and prefill, with negative weights -> exact 0 ties).
    summary.copy_(torch.randn((pages, rpb, dim), generator=gen, device=dev, dtype=torch.bfloat16))
    rows, groups, heads = 4, 2, 8
    cols = pages * rpb  # 640 > 512
    q = torch.randn((rows, heads, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.randn((rows, heads), generator=gen, device=dev, dtype=torch.float32) * 0.5
    w[:, :4] = -w[:, :4].abs()  # force exact-zero ties on group 0
    d_pos = torch.tensor([10, 511 * 8 + 3, 600 * 8 + 5, 639 * 8 + 7], dtype=torch.int32, device=dev)
    d_req = torch.zeros((rows,), dtype=torch.int32, device=dev)

    scores = csa_index_scores(q, w, summary, table, d_req, d_pos, groups, region, cols)
    assert not bool(((scores == 0) & torch.signbit(scores)).any())

    scores_buf = torch.empty((groups * rows, cols), dtype=torch.float32, device=dev)
    sel_dec = torch.empty((groups, rows, 4104), dtype=torch.int32, device=dev)
    sel_pre = torch.empty((groups, rows, 4104), dtype=torch.int32, device=dev)
    step5_csa_score_topk_expand_decode(
        q,
        w,
        summary,
        table,
        d_req,
        d_pos,
        groups,
        cols,
        scores_buf=scores_buf,
        out_sel=sel_dec,
        deterministic=True,
        write_tail=True,
    )
    step5_csa_score_topk_expand_prefill(
        q,
        w,
        summary,
        table,
        d_req,
        d_pos,
        groups,
        cols,
        out_sel=sel_pre,
        deterministic=True,
        write_tail=True,
    )
    assert torch.equal(sel_dec, sel_pre)
    # Check current-region tail columns 0..7 match expected logical positions.
    for r in range(rows):
        p = int(d_pos[r])
        base = (p // region) * region
        expected_tail = [base + o if base + o <= p else -1 for o in range(region)]
        assert sel_dec[0, r, :region].tolist() == expected_tail

    # Tier-2 overflow plateau (>2048 tied zero elements, odd column stride): must select
    # regions 0..511 in ascending order (TopKTieBreak.SMALL) with no inter-warp SMEM race.
    t2_rows, t2_cols = 512, 3071
    t2_scores = torch.zeros((t2_rows, t2_cols), dtype=torch.float32, device=dev)
    t2_pos = torch.arange(16384, 16384 + t2_rows, dtype=torch.int32, device=dev)
    t2_sel = torch.empty((1, t2_rows, 4104), dtype=torch.int32, device=dev)
    tk_mod.step5_topk_expand_cute(
        t2_scores, t2_pos, t2_sel, num_groups=1, deterministic=True, write_tail=True
    )
    expected_toks = torch.arange(4096, dtype=torch.int32, device=dev)
    assert torch.equal(t2_sel[0, :, region:], expected_toks.unsqueeze(0).expand(t2_rows, -1))


def test_compact_prefill_regions() -> None:
    """A rowtile must see identical slots and token masks across the Top-512 cutoff."""
    _require_sm10x()
    topk = import_module(f"{K.__name__}.step5_topk_expand_cute")
    rowtile = import_module(f"{K.__name__}.step5_rowtile_cute")
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(17)
    rows, pages = 65, 130
    table = torch.randperm(pages, generator=gen, device=dev, dtype=torch.int32)[None, :]
    table[0, 2] = -1
    req = torch.zeros(rows, device=dev, dtype=torch.int32)
    pos = torch.arange(4079, 4079 + rows, dtype=torch.int32, device=dev)
    summary = torch.randn(pages, 4, 256, generator=gen, device=dev, dtype=torch.bfloat16)
    q = torch.randn(rows, 4, 256, generator=gen, device=dev, dtype=torch.bfloat16)
    w = torch.randn(rows, 4, generator=gen, device=dev)
    w[::3].zero_()
    full = torch.empty(1, rows, 4104, device=dev, dtype=torch.int32)
    compact = torch.empty(1, rows, 520, device=dev, dtype=torch.int32)
    for columns in (512, 517):
        for sel, region_ids in ((full, False), (compact, True)):
            topk.step5_csa_score_topk_expand_prefill(
                q, w, summary, table, req, pos, 1, columns, out_sel=sel, region_ids=region_ids
            )
        assert torch.equal(full[..., :8], compact[..., :8])
        expected = (full[..., 8::8] // 8).sort(-1).values
        assert torch.equal(expected, compact[..., 8:].sort(-1).values)
    slots, bits, plan, _, _ = rowtile.plan_step5_regions(table, full, req, 32, 8, pages)
    ids_slots, ids_bits, ids_plan, _, _ = rowtile.plan_step5_regions(
        table, compact, req, 32, 8, pages, region_ids=True
    )
    assert torch.equal(plan, ids_plan)
    slot_mask = torch.arange(slots.shape[1], device=dev) < plan[:, 1, None]
    assert torch.equal(slots[slot_mask], ids_slots[slot_mask])
    word_mask = (
        torch.arange(bits.shape[1], device=dev) < plan[:, 0].repeat_interleave(8)[:rows, None]
    )
    assert torch.equal(bits[word_mask], ids_bits[word_mask])


def test_cute_decode_and_prefill_rowtile_sparse_gqa():
    _require_sm10x()
    step5_decode_sparse_gqa_cute = import_module(
        f"{K.__name__}.step5_decode_cute"
    ).step5_decode_sparse_gqa_cute
    step5_prefill_rowtile_sparse_gqa = import_module(
        f"{K.__name__}.step5_rowtile_cute"
    ).step5_prefill_rowtile_sparse_gqa

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(77)
    tpb, hd, pad = 32, 192, 256
    hkv = 2  # Exercise non-contiguous selection strides across KV groups.
    h = hkv * 16
    rows = 72  # > 64 so rowtile prefill path executes!
    seq_len = 256
    num_pages = seq_len // tpb
    table = torch.arange(num_pages, dtype=torch.int32, device=dev).view(1, num_pages)
    req = torch.zeros((rows,), dtype=torch.int32, device=dev)

    # Non-contiguous Q slice from packed [Q | K | V] buffer (as in modeling.py).
    qkv = torch.randn((rows, h + 2 * hkv, pad), generator=gen, device=dev, dtype=torch.bfloat16)
    qkv[:, :, hd:] = 0
    q = qkv[:, :h]
    gate = torch.randn((rows, h), generator=gen, device=dev, dtype=torch.bfloat16)

    kc = torch.randn((num_pages, hkv, tpb, pad), generator=gen, device=dev, dtype=torch.bfloat16)
    vc = torch.randn((num_pages, hkv, tpb, pad), generator=gen, device=dev, dtype=torch.bfloat16)
    kc[..., hd:] = 0
    vc[..., hd:] = 0

    # Tail-first selection: 16 selected tokens (8 tail + 8 region) per row, padded with -1.
    # The context starts at a nonzero offset in a larger batch.
    sel = torch.full((hkv, rows + 2, 4104), -1, dtype=torch.int32, device=dev)[:, 1:-1]
    groups = torch.arange(hkv, dtype=torch.int32, device=dev)[:, None, None]
    row = torch.arange(rows, dtype=torch.int32, device=dev)[None, :, None]
    sel[:, :, :16] = groups * 32 + (row // 8) * 8 + torch.arange(16, device=dev)
    dst = torch.full((2, rows + 2, h * hd), -100, dtype=q.dtype, device=dev)

    out_dec = step5_decode_sparse_gqa_cute(
        q=q,
        k_cache=kc,
        v_cache=vc,
        block_table=table,
        selected_tokens=sel,
        request_indices=req,
        gate=gate,
        tokens_per_block=tpb,
        softmax_scale=hd**-0.5,
        return_flat=True,
        out=dst[0, 1:-1],
    )
    out_pre = step5_prefill_rowtile_sparse_gqa(
        q=q,
        k_cache=kc,
        v_cache=vc,
        block_table=table,
        selected_tokens=sel,
        request_indices=req,
        gate=gate,
        tokens_per_block=tpb,
        softmax_scale=hd**-0.5,
        tail_first=True,
        return_flat=True,
        out=dst[1, 1:-1],
    )
    assert out_dec.data_ptr() == dst[0, 1].data_ptr()
    assert out_pre.data_ptr() == dst[1, 1].data_ptr()
    assert (dst[:, [0, -1]] == -100).all()
    assert (dst[:, 1:-1] != -100).all()
    assert out_dec.shape == (rows, h * hd)
    assert out_pre.shape == (rows, h * hd)
    # Decode CuTe and Prefill Row-Tile CuTe must agree closely on the exact same KV pool!
    tol = 3e-2
    torch.testing.assert_close(out_pre, out_dec, atol=tol, rtol=tol)

    # Regression check: reusing the compiled decode kernel with a DIFFERENT num_pages / bt_width / num_requests!
    kc2 = torch.cat([kc, kc], dim=0).contiguous()
    vc2 = torch.cat([vc, vc], dim=0).contiguous()
    table2 = torch.stack(
        [
            torch.cat([table[0], torch.full((4,), -1, dtype=torch.int32, device=dev)]),
            torch.cat([table[0] + num_pages, torch.full((4,), -1, dtype=torch.int32, device=dev)]),
        ],
        dim=0,
    )
    req2 = torch.ones((rows,), dtype=torch.int32, device=dev)
    out_dec2 = step5_decode_sparse_gqa_cute(
        q=q,
        k_cache=kc2,
        v_cache=vc2,
        block_table=table2,
        selected_tokens=sel,
        request_indices=req2,
        gate=gate,
        tokens_per_block=tpb,
        softmax_scale=hd**-0.5,
        return_flat=True,
    )
    assert torch.equal(out_dec2, out_dec)

    # Two splits have 33 and 32 tiles. Exercise lane 31 in the first split and
    # the last partial tile, with an absent page and a partially populated tail.
    runs = torch.full((1, 4, 4104), -1, dtype=torch.int32, device=dev)
    runs[..., :3] = torch.arange(3, device=dev)
    for start, token in ((64, 32), (2048, 128), (2112, 256), (4096, 192)):
        runs[..., start : start + 8] = torch.arange(token, token + 8, device=dev)
    args = (q[:4, :16], kc2[:, :1], vc2[:, :1], table2, runs, req2[:4])
    ref = step5_decode_sparse_gqa_cute(*args, splits_override=2)
    grouped = step5_decode_sparse_gqa_cute(*args, splits_override=2, region_runs=True)
    assert torch.equal(grouped.view(torch.int16), ref.view(torch.int16))


def test_swa512_prefill_cute_contiguous_paged_bf16():
    """Check fused sigmoid gating over contiguous and paged BF16 KV windows."""
    _require_sm10x()
    swa = import_module(f"{K.__name__}.step5_swa512_prefill_cute").step5_swa512_prefill_cute

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(303)
    h, hkv, hd, pad, tpb, win = 16, 1, 192, 256, 32, 512
    sm_scale = hd**-0.5

    def _ref_swa(q, k, v, past_len, gate):
        sq = q.shape[0]
        skv = k.shape[0]
        q_f = q.float().transpose(0, 1)  # [H, S_q, D]
        k_f = k.float().repeat_interleave(h // hkv, dim=1).transpose(0, 1)  # [H, S_kv, D]
        v_f = v.float().repeat_interleave(h // hkv, dim=1).transpose(0, 1)
        scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * sm_scale
        q_pos = torch.arange(past_len, past_len + sq, device=q.device)[:, None]
        k_pos = torch.arange(skv, device=q.device)[None, :]
        mask = (k_pos <= q_pos) & (k_pos > q_pos - win)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_f).transpose(0, 1)  # [S_q, H, D]
        out = out * torch.sigmoid(gate.float()).unsqueeze(-1)
        return out.to(torch.bfloat16).reshape(sq, h * hd)

    # 1) Contiguous BF16, past_len=0, S_q=300 (exercises non-multiple of BLOCK_M=128).
    sq = 300
    q = torch.randn((sq, h, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((sq, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((sq, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    gate = torch.randn((sq, h), generator=gen, device=dev, dtype=torch.bfloat16)
    got = swa(q, k, v, past_len=0, window_size=win, gate=gate, sm_scale=sm_scale)
    ref = _ref_swa(q, k, v, 0, gate)
    torch.testing.assert_close(got, ref, atol=2.5e-2, rtol=2e-2)

    # 2) Paged BF16 with D=256 padded KV pool and past_len=550 (> window_size=512).
    past = 550
    sq_p = 128
    tot = past + sq_p
    n_blk = (tot + tpb - 1) // tpb
    k_cache = torch.zeros((n_blk + 2, hkv, tpb, pad), dtype=torch.bfloat16, device=dev)
    v_cache = torch.zeros((n_blk + 2, hkv, tpb, pad), dtype=torch.bfloat16, device=dev)
    bt = torch.randperm(n_blk + 2, generator=gen, device=dev, dtype=torch.int32)[:n_blk]
    k_lin = torch.randn((tot, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    v_lin = torch.randn((tot, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    positions = torch.arange(tot, device=dev)
    blocks = bt[positions // tpb].long()
    k_cache[blocks, :, positions % tpb, :hd] = k_lin
    v_cache[blocks, :, positions % tpb, :hd] = v_lin
    q_p = torch.randn((sq_p, h, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    g_p = torch.randn((sq_p, h), generator=gen, device=dev, dtype=torch.bfloat16)
    got_p = swa(
        q_p,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=bt,
        past_len=past,
        window_size=win,
        gate=g_p,
        sm_scale=sm_scale,
    )
    ref_p = _ref_swa(q_p, k_lin, v_lin, past, g_p)
    torch.testing.assert_close(got_p, ref_p, atol=2.5e-2, rtol=2e-2)


def test_csa_index_scores_cute_parity() -> None:
    """Compare BF16 CSA scores to Triton on decode, MTP verification and prefill."""
    _require_sm10x()
    csa_mod = import_module(f"{A.__name__}.csa_index_scores")
    triton_mod = import_module(f"{K.__name__}.csa_index_scores_fused")
    cute_mod = import_module(f"{K.__name__}.step5_csa_index_scores_cute")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(404)
    tpb, region, dim = 32, 8, 256
    rpb = tpb // region
    pages = 384
    cols = pages * rpb  # 1536 (exercises both decode and prefill CuTe paths)
    summary = torch.randn((pages, rpb, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    table = torch.stack(
        [
            torch.arange(pages, dtype=torch.int32, device=dev),
            torch.flip(torch.arange(pages, dtype=torch.int32, device=dev), [0]),
        ],
        dim=0,
    )

    for groups in (1, 4):
        heads = groups * 4
        for rows in (4, 64):
            q = torch.randn((rows, heads, dim), generator=gen, device=dev, dtype=torch.bfloat16)
            w = torch.randn((rows, heads), generator=gen, device=dev, dtype=torch.float32) * 0.5
            w[:, :4] = -w[:, :4].abs()  # force exact-zero ties on group 0
            req = torch.arange(rows, dtype=torch.int32, device=dev) % 2
            pos = torch.randint(
                0, cols * region, (rows,), generator=gen, device=dev, dtype=torch.int32
            )
            got = cute_mod.cute_csa_index_scores(
                q, w, summary, table, req, pos, groups, region, cols
            )
            ref = triton_mod.triton_csa_index_scores(
                q, w, summary, table, req, pos, groups, region, cols
            )
            assert not bool(((got == 0) & torch.signbit(got)).any())
            valid = torch.isfinite(ref)
            assert torch.equal(torch.isfinite(got), valid)
            torch.testing.assert_close(got[valid], ref[valid], atol=2e-4, rtol=1e-4)

    # Four MTP queries per request can straddle region boundaries. Extra scores
    # written through the maximum position must not affect the visible columns.
    q_v = torch.randn((8, 4, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    w_v = torch.randn((8, 4), generator=gen, device=dev)
    req_v = torch.arange(2, dtype=torch.int32, device=dev).repeat_interleave(4)
    pos_v = torch.tensor([63, 64, 65, 66, 4104, 4103, 4102, 4101], dtype=torch.int32, device=dev)
    args = (q_v, w_v, summary, table, req_v, pos_v, 1, region, cols)
    expected = cute_mod.cute_csa_index_scores(*args, fill_oob=False)
    grouped = cute_mod.cute_csa_index_scores(*args, fill_oob=False, group_verify=True)
    mask = torch.arange(cols, device=dev)[None, :] < pos_v[:, None] // region
    assert torch.equal(grouped.view(torch.int32)[mask], expected.view(torch.int32)[mask])

    # Shared block table for all prefill rows.
    p_rows, p_groups, p_heads = 1024, 1, 4
    q_p = torch.randn((p_rows, p_heads, dim), generator=gen, device=dev, dtype=torch.bfloat16)
    w_p = torch.randn((p_rows, p_heads), generator=gen, device=dev, dtype=torch.float32) * 0.5
    req_p = torch.zeros((p_rows,), dtype=torch.int32, device=dev)
    pos_p = torch.arange(1024, 1024 + p_rows, dtype=torch.int32, device=dev)
    t_shared = table[:1].contiguous()
    got_p = csa_mod.csa_index_scores(
        q_p, w_p, summary, t_shared, req_p, pos_p, p_groups, region, cols
    )
    ref_p = triton_mod.triton_csa_index_scores(
        q_p, w_p, summary, t_shared, req_p, pos_p, p_groups, region, cols
    )
    valid_p = torch.isfinite(ref_p)
    assert torch.equal(torch.isfinite(got_p), valid_p)
    torch.testing.assert_close(got_p[valid_p], ref_p[valid_p], atol=2e-4, rtol=1e-4)

    # The public dispatcher must respect different visible lengths in a decode batch.
    q_g = torch.empty((4, 16, dim), device=dev, dtype=torch.bfloat16)
    w_g = torch.randn((4, 16), generator=gen, device=dev, dtype=torch.float32) * 0.5
    req_g = torch.zeros((4,), dtype=torch.int32, device=dev)
    pos_g = torch.tensor([16, 512, 4096, 12000], dtype=torch.int32, device=dev)
    for _ in range(2):
        q_g.normal_(generator=gen)
        out_g = csa_mod.csa_index_scores(q_g, w_g, summary, table, req_g, pos_g, 4, region, cols)
        ref_g = triton_mod.triton_csa_index_scores(
            q_g, w_g, summary, table, req_g, pos_g, 4, region, cols
        )
        valid_g = torch.isfinite(ref_g)
        assert torch.equal(torch.isfinite(out_g), valid_g)
        torch.testing.assert_close(out_g[valid_g], ref_g[valid_g], atol=2e-4, rtol=1e-4)


def test_comm_fp4_cute_bit_exact_nvfp4_and_slot_rotation():
    """Verify Step5Tp4LamportArRmsNormFp4Cute BF16-wire AR + FP32 residual + RMSNorm + bit-exact
    NVFP4 quantize (both linear and swizzled SF layouts), per-row slot rotation across variable
    row counts and slot rotation on a single GPU with simulated peers."""
    _require_sm10x()
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

    comm = import_module(f"{K.__name__}.step5_comm_fp4_cute")
    Kernel = comm.Step5Tp4LamportArRmsNormFp4Cute

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(505)
    hidden, world, slots, max_rows = 4096, 4, 3, 128
    rank_bytes = max_rows * hidden * 2
    slot_bytes = world * rank_bytes
    st = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    sample = (*(Int64(0),) * 13, Int32(1), Int32(1), Int64(0), Int64(0), Float32(1e-5), st)
    fn_lin = cute.compile(
        Kernel(
            rank=0,
            wire_bf16=True,
            with_shared=False,
            write_bf16=True,
            write_fp4=True,
            is_swizzled=False,
        ),
        *sample,
    )
    fn_swz = cute.compile(
        Kernel(
            rank=0,
            wire_bf16=True,
            with_shared=False,
            write_bf16=True,
            write_fp4=True,
            is_swizzled=True,
        ),
        *sample,
    )

    # Local buffer (rank 0) + 3 dummy remote peer write targets so rank 0's writes don't clobber local peer slots.
    buf_local = torch.full((slots, world, max_rows, hidden), -0.0, dtype=torch.bfloat16, device=dev)
    buf_local.view(torch.uint16).fill_(0x8000)
    buf_peers = [torch.zeros_like(buf_local) for _ in range(3)]
    row_state = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
    row_slot_track = [0] * max_rows

    norm_w = torch.randn((hidden,), generator=gen, device=dev, dtype=torch.float32) * 0.1
    gs = torch.tensor([1.75], dtype=torch.float32, device=dev)

    # Exercise variable batch sizes across consecutive calls to test per-row rotating slot state!
    for step_idx, (rows, swizzled) in enumerate([(4, False), (64, True), (16, False), (128, True)]):
        partials = [
            torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
            for _ in range(world)
        ]
        # Replace exact -0.0 with +0.0 on simulated remote peer inputs (as wire writes do).
        for p in range(1, world):
            u = partials[p].view(torch.uint16)
            partials[p] = torch.where(u == 0x8000, torch.zeros_like(u), u).view(torch.bfloat16)
            for r in range(rows):
                s = row_slot_track[r]
                buf_local[s, p, r].copy_(partials[p][r])
        for r in range(rows):
            row_slot_track[r] = (row_slot_track[r] + 1) % slots

        res = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.float32)
        res_ref = res + sum(p.float() for p in partials)
        ref_bf16 = (
            res_ref
            * torch.rsqrt((res_ref * res_ref).mean(-1, keepdim=True) + 1e-5)
            * (1.0 + norm_w)
        ).to(torch.bfloat16)
        ref_fp4, ref_sf = fp4_quantize(ref_bf16, gs, 16, False, swizzled)

        out_bf16 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        out_fp4 = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=dev)
        sf_rows = ((rows + 127) // 128) * 128 if swizzled else rows
        out_sf = torch.zeros((sf_rows * 256,), dtype=torch.uint8, device=dev)

        fn = fn_swz if swizzled else fn_lin
        fn(
            Int64(partials[0].data_ptr()),
            Int64(partials[0].data_ptr()),
            Int64(res.data_ptr()),
            Int64(norm_w.data_ptr()),
            Int64(gs.data_ptr()),
            Int64(out_bf16.data_ptr()),
            Int64(out_fp4.data_ptr()),
            Int64(out_sf.data_ptr()),
            Int64(buf_local.data_ptr()),
            Int64(buf_peers[0].data_ptr()),
            Int64(buf_peers[1].data_ptr()),
            Int64(buf_peers[2].data_ptr()),
            Int64(row_state.data_ptr()),
            Int32(rows),
            Int32(min(rows, 148)),
            Int64(slot_bytes),
            Int64(rank_bytes),
            Float32(1e-5),
            cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        torch.testing.assert_close(res, res_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_bf16, ref_bf16, atol=2e-2, rtol=1e-2)
        # Re-quantize the exact kernel out_bf16 to verify BIT-EXACT NVFP4 quantization parity!
        exact_fp4, exact_sf = fp4_quantize(out_bf16, gs, 16, False, swizzled)
        assert torch.equal(out_fp4, exact_fp4), f"step {step_idx} swizzled={swizzled} FP4 mismatch"
        assert torch.equal(out_sf, exact_sf), f"step {step_idx} swizzled={swizzled} SF mismatch"


def test_tp4_lamport_moe_ar_rmsnorm_cute_parity_and_slot_rearm():
    """Verify Step5Tp4LamportMoeArRmsNormCute exact rank-ordered FP32 sum, residual update,
    RMSNorm parity, and immediate slot re-arming to -0.0f across variable batch sizes."""
    _require_sm10x()
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    comm = import_module(f"{K.__name__}.step5_comm_fp4_cute")
    Kernel = comm.Step5Tp4LamportMoeArRmsNormCute

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(707)
    hidden, world, slots, max_rows = 4096, 4, 3, 128
    rank_bytes = max_rows * hidden * 4
    slot_bytes = world * rank_bytes
    st = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    sample = (*(Int64(0),) * 10, Int32(1), Int32(1), Int64(0), Int64(0), Float32(1e-5), st)
    fn_sh = cute.compile(Kernel(rank=0, with_shared=True), *sample)
    fn_no = cute.compile(Kernel(rank=0, with_shared=False), *sample)

    buf_local = torch.empty((slots, world, max_rows, hidden), dtype=torch.int32, device=dev)
    buf_local.fill_(comm._NEG_ZERO_F32)
    buf_peers = [torch.zeros_like(buf_local) for _ in range(3)]
    row_state = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
    row_slot_track = [0] * max_rows
    norm_w = torch.randn((hidden,), generator=gen, device=dev, dtype=torch.float32) * 0.1

    for rows, with_shared in [(4, True), (64, False), (16, True), (128, True)]:
        partials = [
            torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.4
            for _ in range(world)
        ]
        shareds = [
            torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
            for _ in range(world)
        ]
        peer_sums = []
        for p in range(world):
            s_p = partials[p].float() + (shareds[p].float() if with_shared else 0.0)
            s_p = torch.where(s_p == 0.0, torch.zeros_like(s_p), s_p)
            peer_sums.append(s_p)
            if p > 0:
                s_i32 = s_p.view(torch.int32)
                for r in range(rows):
                    buf_local[row_slot_track[r], p, r].copy_(s_i32[r])
        for r in range(rows):
            row_slot_track[r] = (row_slot_track[r] + 1) % slots

        res = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.float32)
        res_ref = res + (((peer_sums[0] + peer_sums[1]) + peer_sums[2]) + peer_sums[3])
        ref_bf16 = (
            res_ref
            * torch.rsqrt((res_ref * res_ref).mean(-1, keepdim=True) + 1e-5)
            * (1.0 + norm_w)
        ).to(torch.bfloat16)
        out_bf16 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        fn = fn_sh if with_shared else fn_no
        fn(
            Int64(partials[0].data_ptr()),
            Int64(shareds[0].data_ptr()),
            Int64(res.data_ptr()),
            Int64(norm_w.data_ptr()),
            Int64(out_bf16.data_ptr()),
            Int64(buf_local.data_ptr()),
            Int64(buf_peers[0].data_ptr()),
            Int64(buf_peers[1].data_ptr()),
            Int64(buf_peers[2].data_ptr()),
            Int64(row_state.data_ptr()),
            Int32(rows),
            Int32(min(rows, 128)),
            Int64(slot_bytes),
            Int64(rank_bytes),
            Float32(1e-5),
            cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        torch.testing.assert_close(res, res_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_bf16, ref_bf16, atol=2e-2, rtol=1e-2)
        # All 3 local slots must be immediately re-armed to -0.0f so ipc_tp4 stays 100% clean.
        assert bool((buf_local[:, 1:] == comm._NEG_ZERO_F32).all())


def test_prefill_ipc_lamport_cute_single_gpu_parity():
    """Verify Step5PrefillDep4RsLamportCute (including valid_rows < local_rows and valid_rows=0)
    and Step5PrefillTp4Ar2StageLamportCute (with_shared pre-AR and without shared) on 1 GPU."""
    _require_sm10x()
    import cuda.bindings.driver as cuda_drv
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    prefill = import_module(f"{K.__name__}.step5_prefill_ipc_cute")
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(808)
    hidden, world = prefill.HIDDEN, prefill.WORLD
    buf_bytes = prefill.LAMPORT_SLOTS * prefill.LAMPORT_SLOT_BYTES
    st = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    def _sanitize_bf16(t: torch.Tensor) -> torch.Tensor:
        u = t.view(torch.uint16)
        return torch.where(u == 0x8000, torch.zeros_like(u), u).view(torch.bfloat16)

    sym_in_self = torch.empty((buf_bytes // 2,), dtype=torch.uint16, device=dev)
    sym_in_self.fill_(0x8000)
    sym_in_peers = [torch.empty_like(sym_in_self) for _ in range(3)]
    ep = torch.zeros((prefill.LAMPORT_MAX_CTAS,), dtype=torch.int32, device=dev)
    norm_w = torch.randn((hidden,), generator=gen, device=dev, dtype=torch.float32) * 0.1

    # 1) DEP4 RS with valid_rows < local_rows AND valid_rows == 0 (idle DP rank).
    fn_dep = cute.compile(
        prefill.Step5PrefillDep4RsLamportCute(
            rank=0, num_ctas=64, with_shared=True, pipelined=True, res_fp32=True
        ),
        *(Int64(0),) * 11,
        Int32(1),
        Int32(1),
        Float32(1e-5),
        st,
    )
    for slot_idx, (local_rows, valid_rows) in enumerate([(256, 180), (256, 0)]):
        inps = [
            _sanitize_bf16(
                torch.randn(
                    (world * local_rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16
                )
                * 0.3
            )
            for _ in range(world)
        ]
        slot_u16 = sym_in_self.view(prefill.LAMPORT_SLOTS, world, prefill.LAMPORT_CHUNK_RPR, hidden)
        for p in range(1, world):
            slot_u16[slot_idx % prefill.LAMPORT_SLOTS, p, :local_rows].copy_(
                inps[p][:local_rows].view(torch.uint16)
            )
        shared = (
            torch.randn((valid_rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.2
        )
        res = torch.randn((valid_rows, hidden), generator=gen, device=dev, dtype=torch.float32)
        res_ref = res + sum(inps[p][:valid_rows].float() for p in range(world)) + shared.float()
        ref_norm = (
            res_ref
            * torch.rsqrt((res_ref * res_ref).mean(-1, keepdim=True) + 1e-5)
            * (1.0 + norm_w)
        ).to(torch.bfloat16)
        out_norm = torch.empty((valid_rows, hidden), dtype=torch.bfloat16, device=dev)
        fn_dep(
            Int64(inps[0].data_ptr()),
            Int64(shared.data_ptr()),
            Int64(res.data_ptr()),
            Int64(res.data_ptr()),
            Int64(norm_w.data_ptr()),
            Int64(out_norm.data_ptr()),
            Int64(sym_in_self.data_ptr()),
            Int64(sym_in_peers[0].data_ptr()),
            Int64(sym_in_peers[1].data_ptr()),
            Int64(sym_in_peers[2].data_ptr()),
            Int64(ep.data_ptr()),
            Int32(local_rows),
            Int32(valid_rows),
            Float32(1e-5),
            cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )
        if valid_rows > 0:
            torch.testing.assert_close(res, res_ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(out_norm, ref_norm, atol=2e-2, rtol=1e-2)
        # Verify immediate self-clean back to 0x8000 on polled quarters.
        assert bool((slot_u16[slot_idx % prefill.LAMPORT_SLOTS, 1:, :local_rows] == 0x8000).all())

    # 2) TP4 2-Stage Lamport with pre-AR shared fusion on 1 GPU (simulated sym_in & sym_ar).
    sym_ar_self = torch.empty_like(sym_in_self)
    sym_ar_self.fill_(0x8000)
    sym_ar_peers = [torch.empty_like(sym_in_self) for _ in range(3)]
    ep_tp = torch.zeros((prefill.LAMPORT_MAX_CTAS,), dtype=torch.int32, device=dev)
    fn_tp4 = cute.compile(
        prefill.Step5PrefillTp4Ar2StageLamportCute(
            rank=0,
            num_ctas=64,
            use_mcst=False,
            with_shared=True,
            shared_is_partial=True,
            pipelined=True,
            res_fp32=True,
        ),
        *(Int64(0),) * 16,
        Int32(1),
        Float32(1e-5),
        st,
    )
    rpr = 64
    t_total = world * rpr
    routed_all = [
        torch.randn((t_total, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.25
        for _ in range(world)
    ]
    shared_all = [
        torch.randn((t_total, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.15
        for _ in range(world)
    ]
    comb = [
        _sanitize_bf16((routed_all[p].float() + shared_all[p].float()).to(torch.bfloat16))
        for p in range(world)
    ]
    in_view = sym_in_self.view(prefill.LAMPORT_SLOTS, world, prefill.LAMPORT_CHUNK_RPR, hidden)
    ar_view = sym_ar_self.view(prefill.LAMPORT_SLOTS, world, prefill.LAMPORT_CHUNK_RPR, hidden)
    for p in range(1, world):
        in_view[0, p, :rpr].copy_(comb[p][:rpr].view(torch.uint16))
        q_sum = sum(comb[r][p * rpr : (p + 1) * rpr].float() for r in range(world))
        ar_view[0, p, :rpr].copy_(_sanitize_bf16(q_sum.to(torch.bfloat16)).view(torch.uint16))
    res_tp = torch.randn((t_total, hidden), generator=gen, device=dev, dtype=torch.float32)
    full_sum = sum(comb[p].float() for p in range(world)).to(torch.bfloat16).float()
    res_tp_ref = res_tp + full_sum
    ref_tp_norm = (
        res_tp_ref
        * torch.rsqrt((res_tp_ref * res_tp_ref).mean(-1, keepdim=True) + 1e-5)
        * (1.0 + norm_w)
    ).to(torch.bfloat16)
    out_tp_norm = torch.empty((t_total, hidden), dtype=torch.bfloat16, device=dev)
    fn_tp4(
        Int64(routed_all[0].data_ptr()),
        Int64(shared_all[0].data_ptr()),
        Int64(res_tp.data_ptr()),
        Int64(res_tp.data_ptr()),
        Int64(norm_w.data_ptr()),
        Int64(out_tp_norm.data_ptr()),
        Int64(sym_in_self.data_ptr()),
        Int64(sym_in_peers[0].data_ptr()),
        Int64(sym_in_peers[1].data_ptr()),
        Int64(sym_in_peers[2].data_ptr()),
        Int64(sym_ar_self.data_ptr()),
        Int64(sym_ar_peers[0].data_ptr()),
        Int64(sym_ar_peers[1].data_ptr()),
        Int64(sym_ar_peers[2].data_ptr()),
        Int64(0),
        Int64(ep_tp.data_ptr()),
        Int32(rpr),
        Float32(1e-5),
        cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    torch.testing.assert_close(res_tp, res_tp_ref, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_tp_norm, ref_tp_norm, atol=2e-2, rtol=1e-2)
    assert bool((in_view[0, 1:, :rpr] == 0x8000).all())
    assert bool((ar_view[0, 1:, :rpr] == 0x8000).all())


def test_swa512_prepare_kv_and_decode_cute_parity() -> None:
    """Verify incremental BF16 SWA prefill and causal MTP decode."""
    _require_sm10x()
    qsa_paged_kv_store = import_module(f"{A.__name__}.qsa_paged_kv_store").qsa_paged_kv_store

    swa_prep = import_module(f"{K.__name__}.step5_swa512_prefill_cute").step5_swa512_prepare_kv_cute
    swa_pre = import_module(f"{K.__name__}.step5_swa512_prefill_cute").step5_swa512_prefill_cute
    swa_dec = import_module(f"{K.__name__}.step5_swa512_decode_cute").step5_swa512_decode_cute

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(909)
    h, hkv, hd, pad, tpb, win = 16, 1, 192, 256, 32, 512
    sm_scale = hd**-0.5
    past = 640
    n_new = 32
    total_len = past + n_new
    num_blocks = (total_len + tpb - 1) // tpb + 4

    k_full = (
        torch.randn((total_len, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.4
    )
    v_full = (
        torch.randn((total_len, hkv, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.4
    )
    k_pad = torch.zeros((total_len, hkv, pad), device=dev, dtype=torch.bfloat16)
    v_pad = torch.zeros((total_len, hkv, pad), device=dev, dtype=torch.bfloat16)
    k_pad[:, :, :hd] = k_full
    v_pad[:, :, :hd] = v_full

    bt = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    req_all = torch.zeros((total_len,), dtype=torch.int32, device=dev)
    pos_all = torch.arange(total_len, dtype=torch.int32, device=dev)

    kc = torch.zeros((num_blocks, hkv, tpb, pad), dtype=torch.bfloat16, device=dev)
    vc = torch.zeros((num_blocks, hkv, tpb, pad), dtype=torch.bfloat16, device=dev)
    qsa_paged_kv_store(k_pad, v_pad, kc, vc, req_all, pos_all, bt, tpb)

    # 1) Incremental SWA-512 prepare + prefill parity (with past > window).
    q_inc = torch.randn((n_new, h, hd), generator=gen, device=dev, dtype=torch.bfloat16) * 0.4
    gate_inc = torch.randn((n_new, h), generator=gen, device=dev, dtype=torch.bfloat16)
    k_buf, v_buf, win_past = swa_prep(
        kc,
        vc,
        bt[0],
        k_full[past:],
        v_full[past:],
        past_len=past,
        window_size=win,
    )
    assert win_past == win - 1
    assert torch.equal(k_buf, k_full[past - win_past :])
    assert torch.equal(v_buf, v_full[past - win_past :])
    out_inc = swa_pre(
        q_inc, k_buf, v_buf, past_len=win_past, window_size=win, gate=gate_inc, sm_scale=sm_scale
    )

    # Reference SWA-512 on exact window.
    q_f = q_inc.float().transpose(0, 1)
    k_f = k_full.float().repeat_interleave(h // hkv, dim=1).transpose(0, 1)
    v_f = v_full.float().repeat_interleave(h // hkv, dim=1).transpose(0, 1)
    sc = torch.matmul(q_f, k_f.transpose(-1, -2)) * sm_scale
    qp = torch.arange(past, past + n_new, device=dev)[:, None]
    kp = torch.arange(total_len, device=dev)[None, :]
    sc = sc.masked_fill(~((kp <= qp) & (kp > qp - win)).unsqueeze(0), float("-inf"))
    ref_inc = (
        (
            torch.matmul(torch.softmax(sc, dim=-1), v_f).transpose(0, 1)
            * torch.sigmoid(gate_inc.float()).unsqueeze(-1)
        )
        .to(torch.bfloat16)
        .reshape(n_new, h * hd)
    )
    tol = 2e-2
    torch.testing.assert_close(out_inc, ref_inc, atol=tol, rtol=tol)

    # Native D=192 SWA-512 decode with four causal verification tokens.
    gen_p = 4
    q_dec = torch.zeros((gen_p, h, pad), dtype=torch.bfloat16, device=dev)
    q_dec[:, :, :hd] = q_inc[:gen_p]
    req_d = torch.zeros((gen_p,), dtype=torch.int32, device=dev)
    pos_d = torch.arange(past, past + gen_p, dtype=torch.int32, device=dev)
    out_dec = swa_dec(
        q=q_dec,
        k_cache=kc,
        v_cache=vc,
        block_table=bt,
        request_indices=req_d,
        positions=pos_d,
        gate=gate_inc[:gen_p],
        softmax_scale=sm_scale,
        window=win,
    )
    torch.testing.assert_close(out_dec, ref_inc[:gen_p], atol=tol, rtol=tol)

    # Check the same attention window with a larger batch.
    big_rows = 72
    q_big = q_dec[:1].expand(big_rows, h, pad).contiguous()
    gate_big = gate_inc[:1].expand(big_rows, h).contiguous()
    req_big = torch.zeros((big_rows,), dtype=torch.int32, device=dev)
    pos_big = torch.full((big_rows,), past, dtype=torch.int32, device=dev)
    out_big = swa_dec(
        q=q_big,
        k_cache=kc,
        v_cache=vc,
        block_table=bt,
        request_indices=req_big,
        positions=pos_big,
        gate=gate_big,
        softmax_scale=sm_scale,
        window=win,
    )
    torch.testing.assert_close(out_big, ref_inc[:1].expand(big_rows, -1), atol=tol, rtol=tol)

    # Keep only the current token visible after a full sequence of empty tiles.
    assert past % tpb == 0
    bt[:, : past // tpb] = -1
    req_big[-1] = -1
    tail = swa_dec(q_big, kc, vc, bt, req_big, pos_big, gate=gate_big, softmax_scale=sm_scale)
    expected = (
        torch.sigmoid(gate_big[:-1].float()).unsqueeze(-1) * v_full[past].float()
    ).bfloat16()
    torch.testing.assert_close(tail[:-1], expected.flatten(1), atol=0.004, rtol=0.004)
    assert torch.equal(tail[-1], torch.zeros_like(tail[-1]))


@pytest.mark.parametrize(("world", "rank"), [(4, 2), (8, 0)])
def test_mnnvl_slot_ar_rmsnorm_fp4_cute_single_gpu_parity(world: int, rank: int) -> None:
    """Exercise the local contribution at different positions in the rank-ordered reduction."""
    _require_sm10x()
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

    mnnvl_mod = import_module(f"{K.__name__}.step5_mnnvl_ar_cute")
    elem_mod = import_module(f"{K.__name__}.step5_elementwise_cute")
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1111)

    hidden, max_rows = 4096, 128
    region_bytes = world * max_rows * hidden * 2
    anchor = elem_mod._dev_anchor(dev)

    def _compile(with_shared: bool, has_norm: bool, write_fp4: bool):
        kern = mnnvl_mod.Step5MnnvlSlotArRmsNormCute(
            world=world,
            rank=rank,
            region_bytes=region_bytes,
            with_shared=with_shared,
            has_norm=has_norm,
            write_fp4=write_fp4,
            is_swizzled=False,
            use_pdl=False,
            use_multicast=False,
        )
        return cute.compile(
            kern,
            from_dlpack(anchor, assumed_align=4),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Float32(1e-5),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )

    fn_fp4 = _compile(False, True, True)
    fn_shared = _compile(True, True, False)
    fn_res = _compile(False, False, False)

    # Both addresses point at local memory. Only multicast mappings support multimem.st.
    buf = torch.empty((3, max_rows, world, hidden), dtype=torch.bfloat16, device=dev)
    buf.view(torch.int32).fill_(mnnvl_mod.NEG_ZERO)
    ctl = torch.zeros((max_rows * mnnvl_mod.STATE_STRIDE_I32,), dtype=torch.int32, device=dev)
    row_slot = [0] * max_rows

    norm_w = torch.randn((hidden,), generator=gen, device=dev, dtype=torch.float32) * 0.1
    gs = torch.tensor([1.5], dtype=torch.float32, device=dev)

    for step_idx, (rows, mode) in enumerate(
        [(1, "fp4"), (20, "shared"), (64, "fp4"), (8, "res"), (32, "shared"), (4, "fp4")]
    ):
        partials = [
            torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.25
            for _ in range(world)
        ]
        for p in range(world):
            if p == rank:
                partials[p][:, 0] = 0.0
                partials[p][:, 1] = -0.0
                continue
            partials[p].masked_fill_(partials[p] == 0, 0.0)
            for r in range(rows):
                buf[row_slot[r], r, p].copy_(partials[p][r])
        for r in range(rows):
            row_slot[r] = (row_slot[r] + 1) % 3

        shared = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.bfloat16) * 0.25
        res = torch.randn((rows, hidden), generator=gen, device=dev, dtype=torch.float32)
        shared[:, :2] = -0.0
        total = torch.zeros_like(res)
        for p, part in enumerate(partials):
            if p == rank and mode == "shared":
                part = (part.float() + shared.float()).bfloat16()
            total.add_(part.float())
        res_ref = total + res

        out_bf16 = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        out_fp4 = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=dev)
        out_sf = torch.empty((rows * 256,), dtype=torch.uint8, device=dev)

        fn = fn_fp4 if mode == "fp4" else (fn_shared if mode == "shared" else fn_res)
        fn(
            anchor,
            partials[rank].data_ptr(),
            shared.data_ptr(),
            res.data_ptr(),
            norm_w.data_ptr(),
            gs.data_ptr(),
            out_bf16.data_ptr(),
            out_fp4.data_ptr(),
            out_sf.data_ptr(),
            buf.data_ptr(),
            buf.data_ptr(),
            ctl.data_ptr(),
            rows,
            min(rows, mnnvl_mod.MAX_SLOT_CTAS),
            1e-5,
        )
        assert torch.equal(res, res_ref)
        if mode == "res":
            assert torch.equal(out_bf16, res_ref.bfloat16())
        else:
            ref_bf16 = (
                res_ref
                * torch.rsqrt((res_ref * res_ref).mean(-1, keepdim=True) + 1e-5)
                * (1.0 + norm_w)
            ).to(torch.bfloat16)
            torch.testing.assert_close(out_bf16, ref_bf16, atol=2e-2, rtol=2e-2)
            if mode == "fp4":
                exact_fp4, exact_sf = fp4_quantize(out_bf16, gs, 16, False, False)
                assert torch.equal(out_fp4, exact_fp4), f"step {step_idx} FP4 mismatch"
                assert torch.equal(out_sf, exact_sf), f"step {step_idx} SF mismatch"


@pytest.mark.cpu_only
def test_mtp_draft_vocab_order(monkeypatch):
    """Draft logits retain request and token order across TP shards and trim padding."""
    mapping = SimpleNamespace(tp_size=4, tp_group=list(range(4)))
    core = SimpleNamespace(
        model_config=SimpleNamespace(mapping=mapping),
        dims=SimpleNamespace(attention_dp=False, dtype=torch.bfloat16, hidden=4096, vocab=7),
        w={"l92_head_norm": torch.ones(2), "l92_head_out": torch.eye(2)},
        eps=1e-5,
    )
    head = M.Step5MTPSharedHead(core, 92)
    monkeypatch.setattr(M, "mpi_disabled", lambda: False)
    monkeypatch.setattr(M, "mtp_init_res_norm", lambda x, w, *, out_bf16, eps: out_bf16.copy_(x))
    monkeypatch.setattr(M, "mtp_bf16_projection", lambda x, w, w_t: x)
    for rows in (1, 3):
        shards = torch.arange(4 * rows * 2, dtype=torch.bfloat16).view(4, rows, 2)
        shards[0, 0, 0] = -0.0
        shards[1, 0, 1] = float("nan")
        monkeypatch.setattr(M, "allgather", lambda *args, data=shards: data.flatten(0, 1))
        actual = head(shards[0], None, None)
        expected = shards.transpose(0, 1).reshape(rows, 8)[:, :7].contiguous()
        assert actual.is_contiguous()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.cpu_only
def test_mtp_draft_argmax_route(monkeypatch):
    """Rebuilding a Step-5 shell must keep the head and the draft sampler in sync."""
    mapping = SimpleNamespace(tp_size=4, enable_attention_dp=False)
    core = SimpleNamespace(
        model_config=SimpleNamespace(mapping=mapping, max_num_tokens=8),
        dims=SimpleNamespace(attention_dp=False, dtype=torch.bfloat16, lm_head_rows=2, vocab=8),
        w={"l92_head_norm": torch.ones(2)},
    )
    head = M.Step5MTPSharedHead(core, 92)
    spec = SimpleNamespace(use_rejection_sampling=False, needs_separate_draft_weights=False)
    worker = SimpleNamespace(guided_decoder=None, key_exchange=None)
    shell = SimpleNamespace(
        model=core,
        spec_config=spec,
        spec_worker=worker,
        draft_model=SimpleNamespace(mtp_layers=[SimpleNamespace(shared_head=head)]),
    )
    prepare = M.ModelingV2Step5PreviewNvfp4Sm103Unified._prepare_draft_argmax
    exchange = SimpleNamespace(MAX_ROWS=8)
    monkeypatch.setenv("TLLM_SPEC_VOCAB_PARALLEL_ARGMAX", "1")
    monkeypatch.setattr(M, "create_tp_key_exchange", lambda mapping, rows: exchange)

    prepare(shell)
    prepare(shell)
    assert worker.key_exchange is exchange
    assert head.shard_max_rows == exchange.MAX_ROWS
    assert head(torch.empty(0, 2), None, None).shape == (0, 8)

    spec.use_rejection_sampling = True
    prepare(shell)
    assert worker.key_exchange is None and head.shard_max_rows == 0

    spec.use_rejection_sampling = False
    monkeypatch.setattr(M, "create_tp_key_exchange", lambda mapping, rows: None)
    prepare(shell)
    assert worker.key_exchange is None and head.shard_max_rows == 0


@pytest.mark.cpu_only
def test_step5_store_fold_guards() -> None:
    """Only accept matching slot maps with optional padding. Always let the decoder stage inputs."""
    fold = M.Step5StoreFold()
    meta = SimpleNamespace(dummy_slot_row=4, _sampling_scan_cache=(None, None, [3, 0]))
    outputs = {"_step5_stored": id(meta)}
    assert not fold.sampler_rows_stored(outputs, 0, [3, 0])
    fold._graphs[id(meta)] = meta, 2
    assert not fold.sampler_rows_stored(outputs, 0, [])
    assert not fold.sampler_rows_stored(outputs, 1, [3])
    assert not fold.sampler_rows_stored(outputs, 0, [0, 3])
    assert not fold.sampler_rows_stored(outputs, 0, [3])
    assert fold.sampler_rows_stored(outputs, 0, [3, 0])
    assert not fold.sampler_rows_stored({}, 0, [3, 0])
    meta._sampling_scan_cache = (None, None, [3, 4])
    assert fold.sampler_rows_stored(outputs, 0, [3])
    meta._sampling_scan_cache = None
    assert not fold.sampler_rows_stored(outputs, 0, [3])


def test_step5_store_fold_replay() -> None:
    """A single captured MTP3 tail handles padding, changed slots and strided outputs."""
    _require_sm10x()
    from tensorrt_llm._torch.speculative.spec_sampler_base import SpecSampler
    from tensorrt_llm._torch.speculative.spec_store_scatter import spec_store_scatter
    from tensorrt_llm._torch.utils import make_weak_ref

    fold = M.Step5StoreFold()
    store = SpecSampler.Store.allocate(num_slots=3, accepted_len=4, draft_len=3, beam_width=1)
    store.host_read.fill_(-1)
    store.next_new_tokens.fill_(-1)
    i32 = dict(dtype=torch.int32, device="cuda")
    ids, drafts, pos, kv = (torch.full((2 * w,), -1, **i32) for w in (4, 3, 4, 1))
    fold.bind_engine_buffers(ids, drafts, pos, kv, 2)
    fold.bind_sampler_store(store)
    attn = SimpleNamespace(is_cuda_graph=True, num_contexts=0, num_seqs=2, num_tokens=8)
    meta = SimpleNamespace(
        use_rejection_sampling=True,
        runtime_draft_len=3,
        is_spec_dec_tree=False,
        is_spec_dec_dynamic_tree=False,
        is_ragged_verify=False,
        dummy_slot_row=3,
        batch_slot_ids=torch.tensor([1, 3], device="cuda"),
        _sampling_scan_cache=(None, None, [1, 3]),
    )
    tokens = torch.arange(8, **i32).view(4, 2).t()
    outputs = dict(
        new_tokens=tokens + 1,
        next_new_tokens=tokens,
        next_draft_tokens=tokens[:, 1:],
        new_tokens_lens=torch.tensor([2, 3], **i32),
    )
    assert fold.graph_tail(outputs, attn, meta) is outputs
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        marked = fold.graph_tail(outputs, attn, meta)
    marked = make_weak_ref(marked)
    eager = SpecSampler.Store.allocate(num_slots=3, accepted_len=4, draft_len=3, beam_width=1)
    eager.host_read.fill_(-1)
    eager.next_new_tokens.fill_(-1)

    def replay_and_compare(active_rows: int) -> None:
        graph.replay()
        # The eager sampler sees only live slots. The graph also clears rejected tokens.
        lengths = outputs["new_tokens_lens"][:active_rows]
        rejected = torch.arange(4, device="cuda") >= lengths[:, None]
        spec_store_scatter(
            meta.batch_slot_ids[:active_rows],
            outputs["new_tokens"][:active_rows].masked_fill(rejected, 0),
            outputs["next_new_tokens"][:active_rows],
            lengths,
            outputs["next_draft_tokens"][:active_rows],
            eager.new_tokens.squeeze(-1),
            eager.next_new_tokens.squeeze(-1),
            eager.new_tokens_lens,
            eager.next_draft_tokens,
        )
        assert torch.equal(store.host_read, eager.host_read)
        assert torch.equal(store.next_new_tokens, eager.next_new_tokens)

    replay_and_compare(1)
    assert fold.sampler_rows_stored(marked, 0, [1])
    assert not fold.begin_step([1], 1)
    assert store.new_tokens[:, 1, 0].tolist() == [1, 3, 0, 0]
    assert store.new_tokens_lens.tolist() == [-1, 2, -1]
    for buffer in (ids, drafts, pos, kv):
        assert bool(torch.all(buffer == -1))

    meta.batch_slot_ids.copy_(torch.tensor([2, 0], device="cuda"))
    meta._sampling_scan_cache = (None, None, [2, 0])
    replay_and_compare(2)
    assert fold.sampler_rows_stored(marked, 0, [2, 0])
    assert not fold.begin_step([2, 0], 2)
    assert store.new_tokens[:, 0, 0].tolist() == [2, 4, 6, 0]
    assert store.new_tokens_lens.tolist() == [3, 2, 2]
    assert torch.equal(store.next_new_tokens[:, 0, 0], tokens[1])
    assert torch.equal(store.next_draft_tokens[2], tokens[0, 1:])
    for buffer in (ids, drafts, pos, kv):
        assert bool(torch.all(buffer == -1))
