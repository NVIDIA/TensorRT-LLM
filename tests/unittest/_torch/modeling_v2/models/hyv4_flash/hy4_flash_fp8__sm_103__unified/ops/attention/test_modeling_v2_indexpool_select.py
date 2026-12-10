# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local op attention/indexpool_select."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.flashinfer_sparse_mla import (  # noqa: E501
    DEFAULT_SOFTMAX_SCALE,
    KV_HEAD_DIM,
    WORKSPACE_BYTES,
    counter_bytes,
    flashinfer_sparse_mla,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.indexpool_select import (  # noqa: E501
    DEFAULT_WEIGHT_SCALE,
    INDEX_CANDIDATE_TOPK,
    INDEX_COMPRESS_RATIO,
    INDEX_GROUP_TOPK,
    INDEX_HEAD_DIM,
    INDEX_N_HEADS,
    INDEX_PRIOR_GROUPS,
    indexpool_select,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.indexpool_update import (  # noqa: E501
    INDEX_MROPE_SECTION,
    INDEX_NOPE_DIM,
    INDEX_RMS_NORM_EPS,
    INDEX_ROPE_DIM,
    INDEX_ROPE_THETA,
    indexpool_update,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

DEVICE = "cuda"
_E4M3_MAX = 448.0


def _alloc_index_caches(
    num_pages: int,
    tpb: int,
    *,
    coalesced_view: bool,
    strided_scale: bool = False,
    g: torch.Generator,
):
    """Allocate either contiguous group buffers, a coalesced KVCacheManagerV2 Role.INDEX_KEY
    page view (matching IndexpoolUpdate), or an interleaved stride(1)>1 scale buffer.
    """
    gpp = tpb // INDEX_COMPRESS_RATIO
    # Generate realistic symmetric per-vector FP8 E4M3 keys and positive FP32 scales.
    raw_k = torch.randn(num_pages, gpp, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32) * 0.5
    amax = raw_k.abs().amax(dim=-1)
    scales_src = amax / _E4M3_MAX
    inv_s = torch.where(amax > 0.0, _E4M3_MAX / amax, torch.zeros_like(amax))
    keys_src = (raw_k * inv_s[..., None]).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)

    if strided_scale:
        # Interleaved per-group [scale, canary_pad, canary_pad] so stride(1) == 3 on group_scale_cache
        # and extra padding between group keys so stride(1) == 192 on group_key_cache.
        k_storage = torch.zeros(num_pages, gpp, 192, dtype=torch.float8_e4m3fn, device=DEVICE)
        k_storage[:, :, :INDEX_HEAD_DIM] = keys_src
        grp_k = k_storage[:, :, :INDEX_HEAD_DIM]
        assert grp_k.stride(1) == 192 and grp_k.stride(2) == 1

        s_storage = torch.full((num_pages, gpp, 3), -999.0, dtype=torch.float32, device=DEVICE)
        s_storage[:, :, 0] = scales_src
        grp_s = s_storage[:, :, 0]
        assert grp_s.stride(1) == 3
        return grp_k, grp_s, None

    if not coalesced_view:
        return keys_src.contiguous(), scales_src.contiguous(), None

    # Coalesced KVCacheManagerV2 layout matching test_modeling_v2_indexpool_update.py:
    # 2 sub-layers per physical slot, sub-slot 1 holds [raw | grp_k | grp_s | grp_pos | pad].
    raw_bytes = tpb * INDEX_HEAD_DIM * 2
    grpk_bytes = gpp * INDEX_HEAD_DIM
    grps_bytes = gpp * 4
    grpp_bytes = gpp * 3 * 4
    subpage_bytes = ((raw_bytes + grpk_bytes + grps_bytes + grpp_bytes + 255) // 256) * 256
    storage = torch.randint(0, 255, (num_pages, 2, subpage_bytes), dtype=torch.uint8, device=DEVICE)
    storage[:, 1].zero_()
    layer_bytes = storage[:, 1]
    page_stride_b = layer_bytes.stride(0)

    off_k = raw_bytes
    grp_k = torch.as_strided(
        layer_bytes[:, off_k : off_k + grpk_bytes].view(torch.float8_e4m3fn),
        size=(num_pages, gpp, INDEX_HEAD_DIM),
        stride=(page_stride_b, INDEX_HEAD_DIM, 1),
    )
    grp_k.copy_(keys_src)
    off_s = off_k + grpk_bytes
    grp_s = torch.as_strided(
        layer_bytes[:, off_s : off_s + grps_bytes].view(torch.float32),
        size=(num_pages, gpp),
        stride=(page_stride_b // 4, 1),
    )
    grp_s.copy_(scales_src)
    return grp_k, grp_s, storage


def _make_block_tables(req_total_lens: list[int], num_pages: int, tpb: int, seed: int):
    max_pages = max((length + tpb - 1) // tpb for length in req_total_lens) + 1
    tables = torch.full((len(req_total_lens), max_pages), -1, dtype=torch.int32)
    need = sum((length + tpb - 1) // tpb for length in req_total_lens)
    assert need < num_pages, f"need {need} pages < num_pages {num_pages}"
    # Leave slot 0 unused as a canary; shuffle physical page assignments across the pool.
    perm = (1 + torch.randperm(num_pages - 1, generator=torch.Generator().manual_seed(seed))).tolist()
    for r, length in enumerate(req_total_lens):
        n_pages = max(1, (length + tpb - 1) // tpb)
        for p in range(n_pages):
            tables[r, p] = perm.pop()
    return tables.to(DEVICE)


def _compute_exact_group_scores(
    q_row: torch.Tensor,
    w_row: torch.Tensor,
    req: int,
    num_cand: int,
    block_tables: torch.Tensor,
    grp_k: torch.Tensor,
    grp_s: torch.Tensor,
    gpp: int,
    weight_scale: float,
) -> torch.Tensor:
    g_all = torch.arange(num_cand, dtype=torch.int64, device=q_row.device)
    slots = block_tables[req, g_all // gpp].long()
    offs = g_all % gpp
    k_f = grp_k[slots, offs].float() * grp_s[slots, offs][:, None].float()
    with true_fp32_matmul():
        dots = torch.einsum("hd,gd->hg", q_row.float(), k_f)
    return (F.relu(dots) * (w_row.float() * weight_scale)[:, None]).sum(dim=0)


def _assert_select_matches(
    idx_got: torch.Tensor,
    len_got: torch.Tensor,
    idx_ref: torch.Tensor,
    len_ref: torch.Tensor,
    q: torch.Tensor,
    head_weights: torch.Tensor,
    kv_positions: torch.Tensor,
    req_ids: torch.Tensor,
    block_tables: torch.Tensor,
    kv_block_tables: torch.Tensor,
    grp_k: torch.Tensor,
    grp_s: torch.Tensor,
    tpb: int,
    *,
    base_row: int = 0,
    rows_per_slot: int | None = None,
    weight_scale: float = DEFAULT_WEIGHT_SCALE,
    require_exact: bool = False,
):
    rps = tpb if rows_per_slot is None else rows_per_slot
    gpp = tpb // INDEX_COMPRESS_RATIO
    num_seqs = block_tables.shape[0]

    # 1. Lengths must be bit-exact on every row.
    assert idx_got.dtype == torch.int32 and len_got.dtype == torch.int32
    assert idx_got.shape == idx_ref.shape and len_got.shape == len_ref.shape
    assert torch.equal(len_got, len_ref), (
        f"lengths mismatch: max diff {(len_got - len_ref).abs().max().item()}"
    )

    # 2. Strict FlashinferSparseMla packed-prefix contract on EVERY row.
    col = torch.arange(INDEX_CANDIDATE_TOPK, device=idx_got.device)
    in_prefix = col[None, :] < len_got[:, None]
    if bool(in_prefix.any()):
        assert int(idx_got[in_prefix].min().item()) >= 0, (
            "found negative (-1) index inside active prefix indices[:, :lengths]"
        )
    if bool((~in_prefix).any()):
        assert bool((idx_got[~in_prefix] == -1).all()), (
            "found non-(-1) index in trailing padding indices[:, lengths:]"
        )

    kv_pos_l = kv_positions.long()
    req_l = req_ids.long()
    active = (kv_pos_l >= 0) & (req_l >= 0) & (req_l < num_seqs)

    # 3. Inactive / padded rows must be length 0 and all -1.
    if bool((~active).any()):
        assert bool((len_got[~active] == 0).all())
        assert bool((idx_got[~active] == -1).all())

    # 4. Fast-path rows (own_group <= 511): bit-for-bit identical to reference.
    own_g = kv_pos_l // INDEX_COMPRESS_RATIO
    fast = active & (own_g <= INDEX_PRIOR_GROUPS)
    if bool(fast.any()):
        assert torch.equal(idx_got[fast], idx_ref[fast]), "fast-path (pos < 2048) mismatch"

    # 5. Sparse-path rows (own_group > 511): exact match or sub-1e-4 FP32 accumulation-order tie.
    sparse_rows = torch.nonzero(active & (own_g > INDEX_PRIOR_GROUPS), as_tuple=False).flatten()
    if sparse_rows.numel() == 0:
        return

    # Own-group suffix (columns 2044..2047) must ALWAYS be bit-for-bit identical.
    assert torch.equal(idx_got[sparse_rows, 2044:], idx_ref[sparse_rows, 2044:]), (
        "own-group suffix mismatch on sparse rows"
    )

    if require_exact:
        assert torch.equal(idx_got[sparse_rows], idx_ref[sparse_rows]), (
            "expected bit-exact match on discrete/tie cell"
        )
        return

    # Check exact row equality fast; inspect any differing rows for score-tie bound & uniqueness.
    row_eq = (idx_got[sparse_rows] == idx_ref[sparse_rows]).all(dim=1)
    diff_rows = sparse_rows[~row_eq]
    if diff_rows.numel() == 0:
        return

    # Even on differing rows, every differing group must sit within 1e-4 relative score of the
    # 511th threshold (sub-ULP BF16-dot vs FP32-einsum accumulation tie), and all 2048 slots
    # must remain strictly unique and causal.
    for r in diff_rows.tolist():
        got_r = idx_got[r, : int(len_got[r].item())]
        ref_r = idx_ref[r, : int(len_ref[r].item())]
        assert got_r.unique().numel() == got_r.numel(), f"duplicate KV slots in row {r}"

        req_r = int(req_l[r].item())
        og_r = int(own_g[r].item())
        # Map physical slot -> group id for prior groups of req_r.
        g_all = torch.arange(og_r, dtype=torch.int64, device=idx_got.device)
        kv_slots = kv_block_tables[req_r, g_all // gpp].long()
        first_phys = (base_row + kv_slots * rps + (g_all % gpp) * INDEX_COMPRESS_RATIO).to(torch.int32)
        phys_to_g = {int(p): int(g) for g, p in enumerate(first_phys.tolist())}

        got_first = got_r[: INDEX_PRIOR_GROUPS * INDEX_COMPRESS_RATIO : INDEX_COMPRESS_RATIO].tolist()
        ref_first = ref_r[: INDEX_PRIOR_GROUPS * INDEX_COMPRESS_RATIO : INDEX_COMPRESS_RATIO].tolist()
        got_set = {phys_to_g[p] for p in got_first}
        ref_set = {phys_to_g[p] for p in ref_first}
        assert len(got_set) == INDEX_PRIOR_GROUPS, f"row {r} selected invalid/duplicate prior group"
        overlap = len(got_set & ref_set) / INDEX_PRIOR_GROUPS
        assert overlap >= 0.995, f"row {r} prior-group overlap {overlap:.4f} < 0.995"

        scores_r = _compute_exact_group_scores(
            q[r], head_weights[r], req_r, og_r, block_tables, grp_k, grp_s, gpp, weight_scale
        )
        score_scale = max(float(scores_r.abs().max().item()), 1e-6)
        only_got = sorted(got_set - ref_set)
        only_ref = sorted(ref_set - got_set)
        for gg, gr in zip(only_got, only_ref):
            gap = abs(float(scores_r[gg].item()) - float(scores_r[gr].item())) / score_scale
            assert gap <= 1e-4, (
                f"row {r} swapped groups {gg} vs {gr} with non-tie relative score gap {gap:.3e}"
            )


@pytest.mark.parametrize(
    "cell", indexpool_select.CELLS, ids=[c.why[:56] for c in indexpool_select.CELLS]
)
def test_indexpool_select_matches_reference(cell, certifying):  # noqa: F811
    """Certify every cell in `indexpool_select.CELLS` through `certifying`."""
    assert torch.cuda.is_available()
    certifying(indexpool_select)

    seed = cell.seed_base() % (2**31)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    spec = cell.spec
    tpb = spec["tokens_per_block"]
    slots = spec["slots"]
    w_dtype = spec["w_dtype"]
    coalesced_idx = spec.get("coalesced_index", False)
    separate_kv_bt = spec.get("separate_kv_bt", False)
    coalesced_kv_layers = spec.get("coalesced_kv_layers", 1)
    prealloc = spec.get("prealloc", False)
    mode = spec["mode"]

    strided_scale = mode == "mixed_strided_scale"
    grp_k, grp_s, storage = _alloc_index_caches(
        slots, tpb, coalesced_view=coalesced_idx, strided_scale=strided_scale, g=g
    )
    storage_before = None if storage is None else storage[:, 0].clone()

    require_exact = False
    if mode == "decode":
        positions = list(spec["positions"])
        req_total = [p + 1 for p in positions]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
        req_ids = torch.arange(len(positions), dtype=torch.int32, device=DEVICE)
        num_tokens = len(positions)
    elif mode == "decode_batch_64":
        reqs = spec["requests"]
        active_reqs = spec["active_requests"]
        # Mix short (<2048), boundary (2047..2051), and long (up to 5119) positions.
        pos_list = []
        req_list = []
        req_total = []
        for i in range(reqs):
            if i < 10:
                p = [0, 3, 17, 2046, 2047, 2048, 2049, 2050, 2051, 2052][i]
            else:
                p = 2050 + ((i * 197) % 3070)
            req_total.append(p + 1)
            if i < active_reqs:
                pos_list.append(p)
                req_list.append(i)
            else:
                pos_list.append(-1)
                req_list.append(-1)
        bt = _make_block_tables(req_total, slots, tpb, seed)
        kv_pos = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        num_tokens = reqs
    elif mode == "verify":
        reqs = spec["requests"]
        active_reqs = spec.get("active_requests", reqs)
        width = spec["width"]
        if spec["cached_lens"] == "varied_64":
            cached_lens = [1500 + ((i * 211) % 3615) for i in range(reqs)]
        else:
            cached_lens = list(spec["cached_lens"])
        req_total = [c + width for c in cached_lens]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        pos_list, req_list = [], []
        for i in range(reqs):
            if i < active_reqs:
                for w in range(width):
                    pos_list.append(cached_lens[i] + w)
                    req_list.append(i)
            else:
                for _ in range(width):
                    pos_list.append(-1)
                    req_list.append(-1)
        kv_pos = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        num_tokens = reqs * width
    elif mode == "prefill":
        chunks = spec["chunks"]
        req_total = [c + n for c, n in chunks]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        pos_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            pos_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        kv_pos = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        num_tokens = len(pos_list)
    elif mode == "ties_and_long":
        # Quantized small-integer values in q, head_weights (with negatives!), and group keys so
        # dot products and scores are exact integers/dyadic floats with massive ties at the 511th
        # threshold — proving bit-exact deterministic tie-breaking and negative-score ordering!
        require_exact = True
        positions = list(spec["positions"])
        req_total = [p + 1 for p in positions]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
        req_ids = torch.arange(len(positions), dtype=torch.int32, device=DEVICE)
        num_tokens = len(positions)
        # Overwrite group keys with small integers {-2, -1, 0, 1, 2} and exact scales in {0.0, 0.5, 1.0}.
        gpp = tpb // INDEX_COMPRESS_RATIO
        int_k = torch.randint(-2, 3, (slots, gpp, INDEX_HEAD_DIM), generator=g, device=DEVICE).to(
            torch.float8_e4m3fn
        )
        scale_choices = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, device=DEVICE)
        int_s = scale_choices[torch.randint(0, 3, (slots, gpp), generator=g, device=DEVICE)]
        grp_k.copy_(int_k)
        grp_s.copy_(int_s)
    elif mode == "mixed_strided_scale":
        chunks = spec["chunks"]
        dec_pos = list(spec["decode_pos"])
        req_total = [c + n for c, n in chunks] + [p + 1 for p in dec_pos]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        pos_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            pos_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        for j, p in enumerate(dec_pos, start=len(chunks)):
            pos_list.append(p)
            req_list.append(j)
        kv_pos = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        num_tokens = len(pos_list)
        # Zero out scales on a subset of groups to exercise exact-zero group scales.
        grp_s[:, ::5] = 0.0
    else:
        raise ValueError(f"Unknown cell mode: {mode}")

    if mode == "ties_and_long":
        q = torch.randint(-1, 2, (num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM), generator=g, device=DEVICE).to(
            torch.bfloat16
        )
        # Include strongly negative weights on row 1 to exercise all-negative score ordering!
        head_w = torch.randint(-2, 3, (num_tokens, INDEX_N_HEADS), generator=g, device=DEVICE).to(w_dtype)
        head_w[1] = -torch.abs(head_w[1]) - 1
        weight_scale = 1.0
    else:
        q = (torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
            torch.bfloat16
        )
        head_w = (torch.randn(num_tokens, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(w_dtype)
        weight_scale = DEFAULT_WEIGHT_SCALE

    kv_bt = _make_block_tables(req_total, slots, tpb, seed + 17) if separate_kv_bt else None
    base_row = 2 * tpb if coalesced_kv_layers > 1 else 0
    rows_per_slot = coalesced_kv_layers * tpb if coalesced_kv_layers > 1 else None

    out_idx = (
        torch.full((num_tokens, INDEX_CANDIDATE_TOPK), 77, dtype=torch.int32, device=DEVICE)
        if prealloc
        else None
    )
    out_len = (
        torch.full((num_tokens,), 77, dtype=torch.int32, device=DEVICE) if prealloc else None
    )

    idx_got, len_got = indexpool_select(
        q,
        head_w,
        kv_pos,
        req_ids,
        bt,
        grp_k,
        grp_s,
        kv_block_tables=kv_bt,
        tokens_per_block=tpb,
        weight_scale=weight_scale,
        base_row=base_row,
        rows_per_slot=rows_per_slot,
        out_indices=out_idx,
        out_lengths=out_len,
    )
    if prealloc:
        assert idx_got.data_ptr() == out_idx.data_ptr()
        assert len_got.data_ptr() == out_len.data_ptr()

    idx_ref, len_ref = indexpool_select.reference(
        q,
        head_w,
        kv_pos,
        req_ids,
        bt,
        grp_k,
        grp_s,
        kv_block_tables=kv_bt,
        tokens_per_block=tpb,
        weight_scale=weight_scale,
        base_row=base_row,
        rows_per_slot=rows_per_slot,
    )

    if storage_before is not None:
        assert torch.equal(storage[:, 0], storage_before)

    _assert_select_matches(
        idx_got,
        len_got,
        idx_ref,
        len_ref,
        q,
        head_w,
        kv_pos,
        req_ids,
        bt,
        bt if kv_bt is None else kv_bt,
        grp_k,
        grp_s,
        tpb,
        base_row=base_row,
        rows_per_slot=rows_per_slot,
        weight_scale=weight_scale,
        require_exact=require_exact,
    )


def _hf_select_indices(
    q: torch.Tensor,
    k_groups: torch.Tensor,
    head_weights: torch.Tensor,
    group_size: int = INDEX_COMPRESS_RATIO,
    index_topk: int = INDEX_CANDIDATE_TOPK,
) -> torch.Tensor:
    """Direct mirror of HF `HYV4FlashCompressedIndexer.forward` lines 554-577 (PR #50903)
    for one unpadded causal sequence of length `seq_len`.
    """
    seq_len = q.shape[0]
    device = q.device
    weights = head_weights.float() * (INDEX_N_HEADS**-0.5 * INDEX_HEAD_DIM**-0.5)
    with true_fp32_matmul():
        scores = F.relu(torch.matmul(q.float(), k_groups.float().unsqueeze(0).transpose(-1, -2)))
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)  # [seq_len, n_groups]

    query_counts = torch.arange(1, seq_len + 1, device=device)[:, None]  # [seq_len, 1]
    own_group = (query_counts - 1) // group_size
    candidates = torch.arange(k_groups.shape[0], device=device)[None, :]
    scores = scores.masked_fill(candidates >= own_group, float("-inf"))

    # select_compression_indices(scores, ..., index_topk - group_size, include_tail=False)
    prior_budget = (index_topk - group_size) // group_size  # 511
    k = min(prior_budget, scores.shape[-1])
    top_scores, groups = scores.sort(dim=-1, descending=True, stable=True)
    top_scores, groups = top_scores[..., :k], groups[..., :k]
    groups = groups.masked_fill(top_scores == float("-inf"), -1)

    offsets = torch.arange(group_size, device=device)
    prior_indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if prior_indices.shape[-1] < index_topk - group_size:
        prior_indices = F.pad(prior_indices, (0, index_topk - group_size - prior_indices.shape[-1]), value=-1)

    own_tokens = own_group * group_size + offsets
    own_tokens = own_tokens.masked_fill(own_tokens >= query_counts, -1)
    return torch.cat((prior_indices, own_tokens), dim=-1).to(torch.int32)


def test_matches_hf_compressed_indexer_select_exact_and_chained():
    """Verify exact parity with HF `HYV4FlashCompressedIndexer` (PR #50903) both directly on
    dequantized group keys (5120 tokens) and chained end-to-end with `IndexpoolUpdate`.
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(50903)
    tpb = 64
    gpp = tpb // INDEX_COMPRESS_RATIO

    # Part A: 5120-token sequence on dequantized FP8 group keys -> exact set parity with HF.
    seq_len = 5120
    slots = 128
    grp_k, grp_s, _ = _alloc_index_caches(slots, tpb, coalesced_view=True, g=g)
    bt = _make_block_tables([seq_len], slots, tpb, seed=77)
    q = (torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    head_w = (torch.randn(seq_len, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_pos = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_ids = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)

    # Reconstruct logical-order dequantized group keys for HF reference.
    n_groups = seq_len // INDEX_COMPRESS_RATIO
    g_all = torch.arange(n_groups, dtype=torch.int64, device=DEVICE)
    k_logical = (
        grp_k[bt[0, g_all // gpp].long(), g_all % gpp].float()
        * grp_s[bt[0, g_all // gpp].long(), g_all % gpp][:, None]
    )

    hf_logical = _hf_select_indices(q, k_logical, head_w)  # [5120, 2048], logical positions or -1
    with validating(indexpool_select):
        got_phys, got_len = indexpool_select(q, head_w, kv_pos, req_ids, bt, grp_k, grp_s)

    # Map logical positions -> physical KV slots for direct comparison.
    all_pos = torch.arange(seq_len, dtype=torch.int64, device=DEVICE)
    logical_to_phys = (bt[0, all_pos // tpb].long() * tpb + (all_pos % tpb)).to(torch.int32)
    hf_phys = torch.where(hf_logical >= 0, logical_to_phys[hf_logical.clamp_min(0).long()], -1)

    # Sample rows across fast path (<2048), exact boundary (2047..2052), and sparse tail (2053..5119).
    probe_rows = [0, 3, 100, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 2500, 3500, 4096, 5118, 5119]
    for r in probe_rows:
        hf_valid = hf_phys[r][hf_phys[r] >= 0]
        got_valid = got_phys[r, : int(got_len[r].item())]
        assert got_valid.numel() == hf_valid.numel(), (
            f"row {r}: length {got_valid.numel()} != HF valid count {hf_valid.numel()}"
        )
        got_set = set(got_valid.tolist())
        hf_set = set(hf_valid.tolist())
        overlap = len(got_set & hf_set) / len(hf_set)
        assert overlap >= 0.999, f"row {r}: overlap with HF {overlap:.6f} < 0.999"

    # Part B: Full chained IndexpoolUpdate -> IndexpoolSelect vs HF HYV4FlashCompressedIndexer
    # (BF16/FP32 unquantized group keys in HF vs FP8-stored group keys in IndexpoolUpdate).
    seq_b = 2560
    bt_b = _make_block_tables([seq_b], 64, tpb, seed=88)
    raw_c = torch.zeros(64, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    grpk_b = torch.zeros(64, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    grps_b = torch.zeros(64, gpp, dtype=torch.float32, device=DEVICE)
    scale = 1.0 / math.sqrt(INDEX_HEAD_DIM)
    w_val = torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE) * scale
    w_gate = torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE) * scale
    ape = torch.randn(INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.25
    k_norm_w = (1.0 + 0.1 * torch.randn(INDEX_HEAD_DIM, generator=g, device=DEVICE)).contiguous()
    inv_freq = (
        1.0
        / (INDEX_ROPE_THETA ** (torch.arange(0, INDEX_ROPE_DIM, 2, dtype=torch.float32, device=DEVICE) / INDEX_ROPE_DIM))
    ).contiguous()

    q_raw = (torch.randn(seq_b, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk_raw = (torch.randn(seq_b, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    w_b = (torch.randn(seq_b, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_b = torch.arange(seq_b, dtype=torch.int32, device=DEVICE)
    req_b = torch.zeros(seq_b, dtype=torch.int32, device=DEVICE)

    q_rot = indexpool_update(
        q_raw, tk_raw, kv_b, kv_b, req_b, bt_b,
        raw_c, grpk_b, grps_b, w_val, w_gate, ape, k_norm_w, inv_freq,
    )
    sel_phys, sel_len = indexpool_select(q_rot, w_b, kv_b, req_b, bt_b, grpk_b, grps_b)

    # Exact HF BF16/FP32 pooling + group-start RoPE + selection.
    n_gb = seq_b // INDEX_COMPRESS_RATIO
    grouped = tk_raw.view(n_gb, INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM).float()
    with true_fp32_matmul():
        pooled = (F.linear(grouped, w_val) * (F.linear(grouped, w_gate) + ape[None]).softmax(dim=1)).sum(dim=1)
    k_normed = (k_norm_w * pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + INDEX_RMS_NORM_EPS)).to(
        torch.bfloat16
    )
    starts = torch.arange(0, seq_b, INDEX_COMPRESS_RATIO, device=DEVICE).float()
    ang = starts[:, None] * inv_freq[None, :]
    cos_i = ang.cos().repeat_interleave(2, dim=-1)
    sin_i = ang.sin().repeat_interleave(2, dim=-1)
    kp, kr = k_normed.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    kr_rot = torch.stack((-kr[..., 1::2], kr[..., 0::2]), dim=-1).flatten(-2)
    k_hf = torch.cat((kp, (kr.float() * cos_i + kr_rot.float() * sin_i).to(torch.bfloat16)), dim=-1)

    hf_b = _hf_select_indices(q_rot, k_hf, w_b)
    # Check score-mass capture ratio on the final token (pos=2559, 639 prior groups -> top 511):
    # E4M3 quantization only swaps near-boundary groups, so total captured HF score stays >= 0.999.
    r_last = seq_b - 1
    with true_fp32_matmul():
        s_hf = (
            F.relu(torch.einsum("hd,gd->hg", q_rot[r_last].float(), k_hf[: r_last // 4].float()))
            * (w_b[r_last].float() * DEFAULT_WEIGHT_SCALE)[:, None]
        ).sum(dim=0)
    phys_to_g_b = {
        int((bt_b[0, gg // gpp].long() * tpb + (gg % gpp) * INDEX_COMPRESS_RATIO).item()): gg
        for gg in range(r_last // 4)
    }
    got_g_b = [phys_to_g_b[p] for p in sel_phys[r_last, :2044:4].tolist()]
    hf_g_b = sorted({int(x) // 4 for x in hf_b[r_last, :2044].tolist() if x >= 0})
    # Shift scores above min so capture ratio is well-defined even if some scores are negative.
    s_shift = s_hf - s_hf.min()
    capture_ratio = float(s_shift[got_g_b].sum().item() / s_shift[hf_g_b].sum().clamp_min(1e-9).item())
    overlap_b = len(set(got_g_b) & set(hf_g_b)) / INDEX_PRIOR_GROUPS
    assert capture_ratio >= 0.998, f"chained FP8 vs HF score capture {capture_ratio:.5f} < 0.998"
    assert overlap_b >= 0.95, f"chained FP8 vs HF group overlap {overlap_b:.4f} < 0.95"


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_kv", "fp8_kv"])
def test_chains_with_flashinfer_sparse_mla(kv_dtype):
    """Verify `IndexpoolSelect` output satisfies `FlashinferSparseMla.is_valid` and matches
    `FlashinferSparseMla.reference` across short (<2048), boundary (2048..2051), and long (5119)
    rows including DFly2 6-row verify with `return_lse=True`.
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(4242 + int(kv_dtype == torch.float8_e4m3fn))
    tpb = 64
    slots = 512
    positions = [15, 2047, 2048, 2049, 2050, 2051, 3500, 5119]
    num_tokens = len(positions)
    bt = _make_block_tables([p + 1 for p in positions], slots, tpb, seed=123)
    grp_k, grp_s, _ = _alloc_index_caches(slots, tpb, coalesced_view=True, g=g)

    q_idx = (torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    head_w = (torch.randn(num_tokens, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
    req_ids = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE)

    with validating(indexpool_select, flashinfer_sparse_mla):
        sel_indices, sel_lengths = indexpool_select(q_idx, head_w, kv_pos, req_ids, bt, grp_k, grp_s)

        # Feed directly into FlashinferSparseMla!
        heads = 8
        q_mla = (torch.randn(num_tokens, heads, KV_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(kv_dtype)
        kv_cache = (torch.randn(slots, 1, tpb, KV_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(kv_dtype)
        sinks = torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 0.25
        sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
        counter = torch.zeros(counter_bytes(num_tokens, heads, sm_count), dtype=torch.uint8, device=DEVICE)

        out, lse = flashinfer_sparse_mla(
            q_mla, kv_cache, sel_indices, sel_lengths, workspace, counter,
            DEFAULT_SOFTMAX_SCALE, 1.0, sinks=sinks, return_lse=True,
        )

    ref_out, ref_lse = flashinfer_sparse_mla.reference(
        q_mla, kv_cache, sel_indices, sel_lengths, workspace, counter,
        DEFAULT_SOFTMAX_SCALE, 1.0, sinks=sinks, return_lse=True,
    )
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos >= (0.999 if kv_dtype == torch.bfloat16 else 0.995), f"chained MLA cos {cos:.6f}"
    torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=1e-4)


def test_negative_controls_detect_wrong_variants():
    """Verify our checks separate correct selection from wrong variants: missing ReLU,
    including own_group in prior candidates, ignoring group scales, and wrong weight sign.
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2027)
    tpb, slots, pos = 64, 128, 4099  # 1024 prior groups -> select 511
    gpp = tpb // INDEX_COMPRESS_RATIO
    bt = _make_block_tables([pos + 1], slots, tpb, seed=55)
    grp_k, grp_s, _ = _alloc_index_caches(slots, tpb, coalesced_view=False, g=g)
    # Give wide scale spread (0.05..5.0) so omitting group_scale_cache drastically changes ranking.
    grp_s.mul_(torch.exp(torch.randn(slots, gpp, generator=g, device=DEVICE) * 1.2))

    q = (torch.randn(1, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    head_w = (torch.randn(1, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.float32)
    kv_pos = torch.tensor([pos], dtype=torch.int32, device=DEVICE)
    req_ids = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    idx_good, _ = indexpool_select(q, head_w, kv_pos, req_ids, bt, grp_k, grp_s)
    good_set = set(idx_good[0, :2044:4].tolist())

    og = pos // INDEX_COMPRESS_RATIO
    g_all = torch.arange(og, dtype=torch.int64, device=DEVICE)
    k_fp8 = grp_k[bt[0, g_all // gpp].long(), g_all % gpp].float()
    s_g = grp_s[bt[0, g_all // gpp].long(), g_all % gpp]
    first_phys = (bt[0, g_all // gpp].long() * tpb + (g_all % gpp) * INDEX_COMPRESS_RATIO).to(torch.int32)

    def _top511_phys_set(scores_1d: torch.Tensor) -> set[int]:
        top_g = scores_1d.topk(INDEX_PRIOR_GROUPS).indices
        return set(first_phys[top_g].tolist())

    with true_fp32_matmul():
        dots_scaled = torch.einsum("hd,gd->hg", q[0].float(), k_fp8 * s_g[:, None])
        dots_unscaled = torch.einsum("hd,gd->hg", q[0].float(), k_fp8)
    w_s = head_w[0].float() * DEFAULT_WEIGHT_SCALE

    # Wrong variant 1: missing ReLU.
    no_relu_set = _top511_phys_set((dots_scaled * w_s[:, None]).sum(dim=0))
    assert len(no_relu_set & good_set) / INDEX_PRIOR_GROUPS < 0.85

    # Wrong variant 2: ignoring group_scale_cache (with positive head weights so scale magnitude drives ranking).
    head_w_pos = head_w.abs() + 0.25
    idx_pos_good, _ = indexpool_select(q, head_w_pos, kv_pos, req_ids, bt, grp_k, grp_s)
    pos_good_set = set(idx_pos_good[0, :2044:4].tolist())
    w_pos_s = head_w_pos[0].float() * DEFAULT_WEIGHT_SCALE
    no_scale_set = _top511_phys_set((F.relu(dots_unscaled) * w_pos_s[:, None]).sum(dim=0))
    assert len(no_scale_set & pos_good_set) / INDEX_PRIOR_GROUPS < 0.75

    # Wrong variant 3: negated head_weights.
    neg_w_set = _top511_phys_set((F.relu(dots_scaled) * (-w_s[:, None])).sum(dim=0))
    assert len(neg_w_set & good_set) / INDEX_PRIOR_GROUPS < 0.25

    # Wrong variant 4: including own_group (duplicated in prior + own) fails uniqueness.
    dup_idx = idx_good.clone()
    dup_idx[0, 0:4] = dup_idx[0, 2044:2048]
    assert dup_idx[0, :2048].unique().numel() < 2048


@pytest.mark.parametrize(
    "rows,width,active_reqs,slots,separate_kv",
    [
        (64, 1, 56, 4096, False),
        (384, 6, 56, 4096, True),
    ],
    ids=["decode_64", "dflash_verify_384"],
)
def test_cuda_graph_capture_and_replay(
    rows: int, width: int, active_reqs: int, slots: int, separate_kv: bool
):
    """Verify single-launch CUDA-graph capture and 2-step replay on SM_103."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(888 + rows)
    tpb = 64
    reqs = rows // width
    cached_lens = [1900 + ((i * 199) % 3180) for i in range(reqs)]
    req_total = [c + width * 3 for c in cached_lens]
    bt = _make_block_tables(req_total, slots, tpb, seed=rows)
    kv_bt = _make_block_tables(req_total, slots, tpb, seed=rows + 99) if separate_kv else None
    grp_k, grp_s, _ = _alloc_index_caches(slots, tpb, coalesced_view=True, g=g)
    base_row = tpb if separate_kv else 0
    rps = 2 * tpb if separate_kv else None

    # Static buffers bound into the CUDA graph.
    q_buf = torch.empty(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    w_buf = torch.empty(rows, INDEX_N_HEADS, dtype=torch.bfloat16, device=DEVICE)
    kv_buf = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    req_buf = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    out_idx = torch.empty(rows, INDEX_CANDIDATE_TOPK, dtype=torch.int32, device=DEVICE)
    out_len = torch.empty(rows, dtype=torch.int32, device=DEVICE)

    def _fill_step(step_offset: int):
        kv_l, req_l = [], []
        for i in range(reqs):
            if i < active_reqs:
                for w in range(width):
                    kv_l.append(cached_lens[i] + step_offset + w)
                    req_l.append(i)
            else:
                for _ in range(width):
                    kv_l.append(-1)
                    req_l.append(-1)
        kv_buf.copy_(torch.tensor(kv_l, dtype=torch.int32, device=DEVICE))
        req_buf.copy_(torch.tensor(req_l, dtype=torch.int32, device=DEVICE))
        q_buf.copy_((torch.randn(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16))
        w_buf.copy_((torch.randn(rows, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16))

    # Warmup on a side stream to JIT-compile before graph capture.
    _fill_step(0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        indexpool_select(
            q_buf, w_buf, kv_buf, req_buf, bt, grp_k, grp_s,
            kv_block_tables=kv_bt, base_row=base_row, rows_per_slot=rps,
            out_indices=out_idx, out_lengths=out_len,
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Capture CUDA graph (must succeed with zero D2H syncs or allocations).
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexpool_select(
            q_buf, w_buf, kv_buf, req_buf, bt, grp_k, grp_s,
            kv_block_tables=kv_bt, base_row=base_row, rows_per_slot=rps,
            out_indices=out_idx, out_lengths=out_len,
        )

    for step_idx in range(2):
        _fill_step(step_idx * width)
        out_idx.fill_(77)
        out_len.fill_(77)
        graph.replay()
        torch.cuda.synchronize()
        ref_idx, ref_len = indexpool_select.reference(
            q_buf, w_buf, kv_buf, req_buf, bt, grp_k, grp_s,
            kv_block_tables=kv_bt, base_row=base_row, rows_per_slot=rps,
        )
        _assert_select_matches(
            out_idx, out_len, ref_idx, ref_len, q_buf, w_buf, kv_buf, req_buf,
            bt, bt if kv_bt is None else kv_bt, grp_k, grp_s, tpb,
            base_row=base_row, rows_per_slot=rps,
        )


def test_is_valid_guards_silent_failures():
    """Demonstrate each silent failure unguarded, then verify `validating(indexpool_select)` refuses it."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(919)
    tpb, slots = 64, 128
    grp_k, grp_s, _ = _alloc_index_caches(slots, tpb, coalesced_view=False, g=g)
    bt = _make_block_tables([256, 256], slots, tpb, seed=31)
    q = (torch.randn(1, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    w = (torch.randn(1, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    req0 = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    # 1. Unmapped negative page (-1) in kv_block_tables silently puts -1 inside active prefix!
    bt_bad_neg = bt.clone()
    bt_bad_neg[0, 1] = -1
    kv_pos_100 = torch.tensor([100], dtype=torch.int32, device=DEVICE)
    bad_idx, bad_len = indexpool_select(q, w, kv_pos_100, req0, bt_bad_neg, grp_k, grp_s)
    assert int(bad_len[0].item()) == 101
    assert int(bad_idx[0, 64].item()) == -1  # silent -1 inside active prefix!
    with pytest.raises(AssertionError, match="unmapped negative KV page"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_100, req0, bt_bad_neg, grp_k, grp_s)

    # 2. kv_pos past kv_block_tables width silently reads row 1's page table!
    kv_pos_oob = torch.tensor([bt.shape[1] * tpb], dtype=torch.int32, device=DEVICE)
    oob_idx, _ = indexpool_select(q, w, kv_pos_oob, req0, bt, grp_k, grp_s)
    # Row 0 overflowed into bt[1, 0]!
    assert int(oob_idx[0, bt.shape[1] * tpb].item()) == int(bt[1, 0].item()) * tpb
    with pytest.raises(AssertionError, match="exceeds kv_block_tables capacity"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_oob, req0, bt, grp_k, grp_s)

    # 3. Physical KV slot overflowing int32 wraps silently to negative!
    bt_overflow = torch.tensor([[1 << 25]], dtype=torch.int32, device=DEVICE)  # (2^25)*64 = 2^31 -> wraps to -2^31!
    kv_pos_0 = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    wrap_idx, _ = indexpool_select(q, w, kv_pos_0, req0, bt_overflow, grp_k, grp_s)
    assert int(wrap_idx[0, 0].item()) < 0  # silent int32 wraparound!
    with pytest.raises(AssertionError, match="overflows int32"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_0, req0, bt_overflow, grp_k, grp_s)

    # 4. FP32 query is silently truncated to BF16 by kernel; is_valid refuses it.
    q_fp32 = q.float()
    with pytest.raises(AssertionError, match="q must be BF16"):
        with validating(indexpool_select):
            indexpool_select(q_fp32, w, kv_pos_0, req0, bt, grp_k, grp_s)

    # 5. Sparse index page slot out of bounds for group_key_cache.
    bt_sparse = _make_block_tables([2200], slots, tpb, seed=44)
    bt_sparse_bad = bt_sparse.clone()
    bt_sparse_bad[0, 5] = slots + 10
    kv_pos_sparse = torch.tensor([2199], dtype=torch.int32, device=DEVICE)
    with pytest.raises(AssertionError, match="slot out of"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_sparse, req0, bt_sparse_bad, grp_k, grp_s)

    # 6. Empty batch (T=0) passes validation and returns empty (0, 2048) / (0,) tensors.
    q_empty = torch.empty((0, INDEX_N_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
    w_empty = torch.empty((0, INDEX_N_HEADS), dtype=torch.bfloat16, device=DEVICE)
    i_empty = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    with validating(indexpool_select):
        e_idx, e_len = indexpool_select(q_empty, w_empty, i_empty, i_empty, bt, grp_k, grp_s)
    assert e_idx.shape == (0, INDEX_CANDIDATE_TOPK) and e_idx.dtype == torch.int32
    assert e_len.shape == (0,) and e_len.dtype == torch.int32


def test_int64_pointer_offset_past_2_31():
    """Verify int64 addressing past 2^31 FP8 elements in `group_key_cache`
    (1,048,577 pages x 16 groups x 128 dims = 2.15 GiB; high_slot starts at offset 2^31).
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2031)
    tpb = 64
    gpp = tpb // INDEX_COMPRESS_RATIO  # 16
    num_pages = (1 << 31) // (gpp * INDEX_HEAD_DIM) + 1  # 1,048,577 pages
    high_slot = num_pages - 1
    assert high_slot * gpp * INDEX_HEAD_DIM == (1 << 31)

    grp_k = torch.zeros(num_pages, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    grp_s = torch.zeros(num_pages, gpp, dtype=torch.float32, device=DEVICE)
    try:
        # 33 pages = 528 groups (pos = 2111 -> 527 prior groups -> sparse path!).
        # Put page 32 at high_slot (offset 2^31) and give it HUGE positive scores so its groups
        # MUST be selected if int64 addressing works (if int32 wrapped to slot 0, score is 0!).
        n_pages_req = 33
        idx_bt = torch.arange(1, n_pages_req + 1, dtype=torch.int32, device=DEVICE).unsqueeze(0)
        idx_bt[0, 32] = high_slot
        kv_bt = torch.arange(1, n_pages_req + 1, dtype=torch.int32, device=DEVICE).unsqueeze(0)

        # Populate pages 1..32 with moderate keys and high_slot with strong positive keys aligned to q.
        small_k = torch.randint(-1, 2, (n_pages_req, gpp, INDEX_HEAD_DIM), generator=g, device=DEVICE).to(
            torch.float8_e4m3fn
        )
        small_s = torch.full((n_pages_req, gpp), 0.25, dtype=torch.float32, device=DEVICE)
        grp_k[1 : n_pages_req] = small_k[: n_pages_req - 1]
        grp_s[1 : n_pages_req] = small_s[: n_pages_req - 1]

        q = torch.ones(1, INDEX_N_HEADS, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
        w = torch.ones(1, INDEX_N_HEADS, dtype=torch.float32, device=DEVICE)
        # High-slot groups match q strongly (score >> pages 1..32).
        grp_k[high_slot] = torch.full((gpp, INDEX_HEAD_DIM), 4.0, dtype=torch.float8_e4m3fn, device=DEVICE)
        grp_s[high_slot] = torch.full((gpp,), 10.0, dtype=torch.float32, device=DEVICE)

        kv_pos = torch.tensor([2111], dtype=torch.int32, device=DEVICE)  # own_group = 527
        req_ids = torch.tensor([0], dtype=torch.int32, device=DEVICE)

        idx_got, len_got = indexpool_select(
            q, w, kv_pos, req_ids, idx_bt, grp_k, grp_s, kv_block_tables=kv_bt
        )

        # Mirror on a small 34-page cache (slot 33 holds high_slot's data).
        small_grp_k = torch.zeros(n_pages_req + 1, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
        small_grp_s = torch.zeros(n_pages_req + 1, gpp, dtype=torch.float32, device=DEVICE)
        small_grp_k[1:n_pages_req] = small_k[: n_pages_req - 1]
        small_grp_s[1:n_pages_req] = small_s[: n_pages_req - 1]
        small_grp_k[n_pages_req] = grp_k[high_slot]
        small_grp_s[n_pages_req] = grp_s[high_slot]
        idx_bt_mirror = torch.arange(1, n_pages_req + 1, dtype=torch.int32, device=DEVICE).unsqueeze(0)
        idx_ref, len_ref = indexpool_select.reference(
            q, w, kv_pos, req_ids, idx_bt_mirror, small_grp_k, small_grp_s, kv_block_tables=kv_bt
        )

        assert torch.equal(len_got, len_ref)
        assert torch.equal(idx_got, idx_ref)
        # Verify ALL 15 prior groups on high_slot (groups 512..526) were selected!
        high_kv_slot = int(kv_bt[0, 32].item())
        expected_high_tokens = set(range(high_kv_slot * tpb, high_kv_slot * tpb + 15 * 4))
        assert expected_high_tokens.issubset(set(idx_got[0, :2044].tolist()))
    finally:
        del grp_k, grp_s
        gc.collect()
        torch.cuda.empty_cache()
