# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local op attention/indexpool_update."""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.indexpool_update import (  # noqa: E501
    INDEX_COMPRESS_RATIO,
    INDEX_HEAD_DIM,
    INDEX_MROPE_SECTION,
    INDEX_N_HEADS,
    INDEX_NOPE_DIM,
    INDEX_RMS_NORM_EPS,
    INDEX_ROPE_DIM,
    INDEX_ROPE_THETA,
    indexpool_update,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

DEVICE = "cuda"


def _make_inv_freq(device: str = DEVICE) -> torch.Tensor:
    return (
        1.0
        / (
            INDEX_ROPE_THETA
            ** (torch.arange(0, INDEX_ROPE_DIM, 2, dtype=torch.float32, device=device) / INDEX_ROPE_DIM)
        )
    ).contiguous()


def _make_weights(g: torch.Generator):
    scale = 1.0 / math.sqrt(INDEX_HEAD_DIM)
    w_val = torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32) * scale
    w_gate = torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32) * scale
    ape = torch.randn(INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32) * 0.25
    k_norm_w = (1.0 + 0.1 * torch.randn(INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32)).contiguous()
    inv_freq = _make_inv_freq(DEVICE)
    return w_val, w_gate, ape, k_norm_w, inv_freq


def _alloc_caches(
    num_pages: int,
    tpb: int,
    *,
    use_group_pos_cache: bool,
    coalesced_view: bool,
    g: torch.Generator,
):
    """Allocate either contiguous buffers or zero-copy strided views inside one coalesced
    KVCacheManagerV2 Role.INDEX_KEY-like uint8 pool (with scale=2 multi-layer coalescing).
    """
    gpp = tpb // INDEX_COMPRESS_RATIO
    if not coalesced_view:
        raw_cache = (
            torch.randn(num_pages, tpb, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
        ).to(torch.bfloat16)
        grp_k_cache = torch.zeros(num_pages, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
        grp_s_cache = torch.zeros(num_pages, gpp, dtype=torch.float32, device=DEVICE)
        grp_p_cache = (
            torch.full((num_pages, gpp, 3), -7, dtype=torch.int32, device=DEVICE)
            if use_group_pos_cache
            else None
        )
        return raw_cache, grp_k_cache, grp_s_cache, grp_p_cache, None

    # Coalesced KVCacheManagerV2 layout: 2 sub-layers per physical slot, each sub-page holds
    # [raw_keys (tpb*128*2 B) | grp_keys (gpp*128 B) | grp_scales (gpp*4 B) | grp_pos (gpp*12 B) | pad]
    raw_bytes = tpb * INDEX_HEAD_DIM * 2
    grpk_bytes = gpp * INDEX_HEAD_DIM
    grps_bytes = gpp * 4
    grpp_bytes = gpp * 3 * 4
    subpage_bytes = ((raw_bytes + grpk_bytes + grps_bytes + grpp_bytes + 255) // 256) * 256
    # Use a coalescing scale of 2 and place our layer in sub-slot 1 to exercise non-trivial stride(0).
    storage = torch.randint(0, 255, (num_pages, 2, subpage_bytes), dtype=torch.uint8, device=DEVICE)
    # Zero our layer's sub-slot initially except raw keys which we initialize with valid bf16.
    storage[:, 1].zero_()
    layer_bytes = storage[:, 1]  # [num_pages, subpage_bytes], stride=(2*subpage_bytes, 1)
    page_stride_b = layer_bytes.stride(0)

    raw_cache = torch.as_strided(
        layer_bytes[:, :raw_bytes].view(torch.bfloat16),
        size=(num_pages, tpb, INDEX_HEAD_DIM),
        stride=(page_stride_b // 2, INDEX_HEAD_DIM, 1),
    )
    raw_cache.copy_((torch.randn(num_pages, tpb, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16))

    off_k = raw_bytes
    grp_k_cache = torch.as_strided(
        layer_bytes[:, off_k : off_k + grpk_bytes].view(torch.float8_e4m3fn),
        size=(num_pages, gpp, INDEX_HEAD_DIM),
        stride=(page_stride_b, INDEX_HEAD_DIM, 1),
    )
    off_s = off_k + grpk_bytes
    grp_s_cache = torch.as_strided(
        layer_bytes[:, off_s : off_s + grps_bytes].view(torch.float32),
        size=(num_pages, gpp),
        stride=(page_stride_b // 4, 1),
    )
    off_p = off_s + grps_bytes
    grp_p_cache = (
        torch.as_strided(
            layer_bytes[:, off_p : off_p + grpp_bytes].view(torch.int32),
            size=(num_pages, gpp, 3),
            stride=(page_stride_b // 4, 3, 1),
        )
        if use_group_pos_cache
        else None
    )
    if grp_p_cache is not None:
        grp_p_cache.fill_(-7)
    return raw_cache, grp_k_cache, grp_s_cache, grp_p_cache, storage


def _make_block_tables(req_total_lens: list[int], num_pages: int, tpb: int, seed: int):
    max_pages = max((length + tpb - 1) // tpb for length in req_total_lens) + 1
    tables = torch.zeros(len(req_total_lens), max_pages, dtype=torch.int32)
    need = sum((length + tpb - 1) // tpb for length in req_total_lens)
    assert need < num_pages, f"need {need} pages < num_pages {num_pages}"
    # Leave slot 0 unused as a canary slot; shuffle assigned pages across the pool.
    perm = (1 + torch.randperm(num_pages - 1, generator=torch.Generator().manual_seed(seed))).tolist()
    for r, length in enumerate(req_total_lens):
        n_pages = (length + tpb - 1) // tpb
        for p in range(n_pages):
            tables[r, p] = perm.pop()
    return tables.to(DEVICE)


def _seed_prior_group_positions(
    block_tables: torch.Tensor,
    cached_lens: list[int],
    tpb: int,
    grp_p_cache: torch.Tensor | None,
    *,
    is_3d: bool,
    rope_deltas: list[int] | None = None,
):
    """Populate group_pos_cache for prior cached tokens so cross-step group completions
    read realistic prior 1D/3D group-start coordinates."""
    if grp_p_cache is None:
        return
    for req_idx, c_len in enumerate(cached_lens):
        delta = 0 if rope_deltas is None else rope_deltas[req_idx]
        for kv_p in range(0, c_len, INDEX_COMPRESS_RATIO):
            page = kv_p // tpb
            g_in_page = (kv_p % tpb) // INDEX_COMPRESS_RATIO
            slot = int(block_tables[req_idx, page].item())
            if is_3d:
                t_val = kv_p // 8 + req_idx * 3
                h_val = (kv_p % 13) + 1
                w_val = ((kv_p * 5) % 17) + 2
                grp_p_cache[slot, g_in_page, 0] = t_val
                grp_p_cache[slot, g_in_page, 1] = h_val
                grp_p_cache[slot, g_in_page, 2] = w_val
            else:
                v = kv_p + delta
                grp_p_cache[slot, g_in_page, 0] = v
                grp_p_cache[slot, g_in_page, 1] = v
                grp_p_cache[slot, g_in_page, 2] = v


def _make_3d_rope_positions(kv_pos: torch.Tensor, req_ids: torch.Tensor) -> torch.Tensor:
    """Synthetic 3D MRoPE [3, T] with distinct (T, H, W) values mimicking image+text sequences."""
    kv = kv_pos.clamp_min(0).to(torch.int32)
    req = req_ids.clamp_min(0).to(torch.int32)
    t_pos = kv // 4 + req * 7
    h_pos = (kv % 11) + (req % 5)
    w_pos = ((kv * 3) % 19) + (req % 7)
    return torch.stack((t_pos, h_pos, w_pos), dim=0).contiguous()


def _clone_caches(raw_c, grpk_c, grps_c, grpp_c, storage):
    if storage is None:
        return (
            raw_c.clone(),
            grpk_c.clone(),
            grps_c.clone(),
            None if grpp_c is None else grpp_c.clone(),
            None,
        )
    s_copy = storage.clone()
    layer_bytes = s_copy[:, 1]
    num_pages, tpb, _ = raw_c.shape
    gpp = grpk_c.shape[1]
    page_stride_b = layer_bytes.stride(0)
    raw_bytes = tpb * INDEX_HEAD_DIM * 2
    grpk_bytes = gpp * INDEX_HEAD_DIM
    grps_bytes = gpp * 4
    grpp_bytes = gpp * 3 * 4
    raw_v = torch.as_strided(
        layer_bytes[:, :raw_bytes].view(torch.bfloat16),
        size=(num_pages, tpb, INDEX_HEAD_DIM),
        stride=(page_stride_b // 2, INDEX_HEAD_DIM, 1),
    )
    grpk_v = torch.as_strided(
        layer_bytes[:, raw_bytes : raw_bytes + grpk_bytes].view(torch.float8_e4m3fn),
        size=(num_pages, gpp, INDEX_HEAD_DIM),
        stride=(page_stride_b, INDEX_HEAD_DIM, 1),
    )
    off_s = raw_bytes + grpk_bytes
    grps_v = torch.as_strided(
        layer_bytes[:, off_s : off_s + grps_bytes].view(torch.float32),
        size=(num_pages, gpp),
        stride=(page_stride_b // 4, 1),
    )
    off_p = off_s + grps_bytes
    grpp_v = (
        torch.as_strided(
            layer_bytes[:, off_p : off_p + grpp_bytes].view(torch.int32),
            size=(num_pages, gpp, 3),
            stride=(page_stride_b // 4, 3, 1),
        )
        if grpp_c is not None
        else None
    )
    return raw_v, grpk_v, grps_v, grpp_v, s_copy


def _assert_update_matches(
    q_got: torch.Tensor,
    q_ref: torch.Tensor,
    caches_got,
    caches_ref,
    before_got,
    kv_positions: torch.Tensor,
    req_ids: torch.Tensor,
    block_tables: torch.Tensor,
    tpb: int,
    before_ref=None,
):
    if before_ref is None:
        before_ref = before_got
    raw_g, grpk_g, grps_g, grpp_g, stor_g = caches_got
    raw_r, grpk_r, grps_r, grpp_r, stor_r = caches_ref
    raw_bg, grpk_bg, grps_bg, grpp_bg, stor_bg = before_got
    raw_br, grpk_br, grps_br, grpp_br, stor_br = before_ref

    # 1. Neighboring coalesced sub-layer (slot 0) must be completely untouched.
    if stor_g is not None:
        assert torch.equal(stor_g[:, 0], stor_bg[:, 0])
        assert torch.equal(stor_r[:, 0], stor_br[:, 0])

    # 2. Padded rows must have exact zeros in q_out; active rows within 2 ULP BF16.
    active = (kv_positions >= 0) & (req_ids >= 0)
    if bool((~active).any()):
        assert bool((q_got[~active] == 0).all())
        assert bool((q_ref[~active] == 0).all())
    if bool(active.any()):
        assert_within_ulp(q_got[active], q_ref[active], element_ulp=2.0, rms_ulp=1.0)

    # 3. Raw token keys and group-start 3D positions are bit-exact everywhere.
    assert torch.equal(raw_g, raw_r)
    if grpp_g is not None:
        assert torch.equal(grpp_g, grpp_r)

    # 4. Untouched group slots must remain identical to before on each side independently.
    act_kv = kv_positions[active].long()
    act_req = req_ids[active].long()
    is_comp = (act_kv % INDEX_COMPRESS_RATIO) == (INDEX_COMPRESS_RATIO - 1)
    gpp = tpb // INDEX_COMPRESS_RATIO
    touched = torch.zeros((grps_g.shape[0], gpp), dtype=torch.bool, device=DEVICE)
    if bool(is_comp.any()):
        c_kv = act_kv[is_comp]
        c_req = act_req[is_comp]
        c_slot = block_tables[c_req, c_kv // tpb].long()
        c_g = (c_kv % tpb) // INDEX_COMPRESS_RATIO
        touched[c_slot, c_g] = True

    assert torch.equal(grpk_g[~touched].view(torch.uint8), grpk_bg[~touched].view(torch.uint8))
    assert torch.equal(grpk_r[~touched].view(torch.uint8), grpk_br[~touched].view(torch.uint8))
    assert torch.equal(grps_g[~touched], grps_bg[~touched])
    assert torch.equal(grps_r[~touched], grps_br[~touched])

    # 5. Completed group keys & scales: compare scale directly and dequantized group keys.
    if bool(touched.any()):
        s_g = grps_g[touched]
        s_r = grps_r[touched]
        torch.testing.assert_close(s_g, s_r, rtol=1e-4, atol=1e-6)

        k_g = grpk_g[touched].float() * s_g[:, None]
        k_r = grpk_r[touched].float() * s_r[:, None]
        # Both sides compute the same FP32 value to ~1e-6 before rounding to E4M3 (1 ULP = 6.25%..12.5%).
        # On rare midpoint ties an element can move by 1 E4M3 ULP; check both aggregate distribution
        # and worst-case 1-ULP E4M3 bound.
        nonzero = s_r > 0
        if bool((~nonzero).any()):
            assert bool((k_g[~nonzero] == 0).all())
            assert bool((s_g[~nonzero] == 0).all())
        if bool(nonzero.any()):
            kg_nz, kr_nz = k_g[nonzero], k_r[nonzero]
            rel_l2 = (
                (kg_nz - kr_nz).pow(2).sum().sqrt() / kr_nz.pow(2).sum().sqrt().clamp_min(1e-9)
            ).item()
            cos_sim = F.cosine_similarity(kg_nz.flatten(), kr_nz.flatten(), dim=0).item()
            assert rel_l2 <= 5e-3, f"FP8 dequant group key rel_l2 {rel_l2:.3e} > 5e-3"
            assert cos_sim >= 0.9999, f"FP8 dequant group key cos_sim {cos_sim:.6f} < 0.9999"


@pytest.mark.parametrize("cell", indexpool_update.CELLS, ids=[c.why[:56] for c in indexpool_update.CELLS])
def test_indexpool_update_matches_reference(cell, certifying):  # noqa: F811
    """Certify every cell in `indexpool_update.CELLS` through `certifying`."""
    assert torch.cuda.is_available()
    certifying(indexpool_update)

    seed = cell.seed_base() % (2**31)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    spec = cell.spec
    tpb = spec["tokens_per_block"]
    slots = spec["slots"]
    is_3d = spec["is_3d"]
    use_grp_pos = spec["use_group_pos_cache"]
    coalesced = spec.get("coalesced_view", False)
    inplace_q = spec.get("inplace_q", False)
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)

    mode = spec["mode"]
    if mode == "decode":
        reqs = spec["requests"]
        if spec["cached_lens"] == "varied_64":
            cached_lens = [3 + (i * 19) % 260 for i in range(reqs)]
        else:
            cached_lens = list(spec["cached_lens"])
        req_total = [c + 1 for c in cached_lens]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_caches(slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g)
        _seed_prior_group_positions(bt, cached_lens, tpb, caches[3], is_3d=is_3d)
        kv_pos = torch.tensor(cached_lens, dtype=torch.int32, device=DEVICE)
        req_ids = torch.arange(reqs, dtype=torch.int32, device=DEVICE)
        rope_pos = _make_3d_rope_positions(kv_pos, req_ids) if is_3d else kv_pos.clone()
        num_tokens = reqs
    elif mode == "verify":
        reqs = spec["requests"]
        active_reqs = spec.get("active_requests", reqs)
        width = spec["width"]
        if spec["cached_lens"] == "varied_64":
            cached_lens = [6 + (i * 23) % 300 for i in range(reqs)]
        else:
            cached_lens = list(spec["cached_lens"])
        req_total = [c + width for c in cached_lens]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_caches(slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g)
        _seed_prior_group_positions(bt, cached_lens, tpb, caches[3], is_3d=is_3d)
        kv_list, req_list = [], []
        for i in range(reqs):
            if i < active_reqs:
                for w in range(width):
                    kv_list.append(cached_lens[i] + w)
                    req_list.append(i)
            else:
                for _ in range(width):
                    kv_list.append(-1)
                    req_list.append(-1)
        kv_pos = torch.tensor(kv_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        rope_pos = _make_3d_rope_positions(kv_pos, req_ids) if is_3d else kv_pos.clone()
        num_tokens = reqs * width
    elif mode == "prefill":
        chunks = spec["chunks"]
        cached_lens = [c for c, _ in chunks]
        req_total = [c + n for c, n in chunks]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_caches(slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g)
        _seed_prior_group_positions(bt, cached_lens, tpb, caches[3], is_3d=is_3d)
        kv_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            kv_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        kv_pos = torch.tensor(kv_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        rope_pos = _make_3d_rope_positions(kv_pos, req_ids) if is_3d else kv_pos.clone()
        num_tokens = len(kv_list)
    elif mode == "multimodal_two_step":
        # Step 1: 3D multimodal prefill leaving partial tails (255 % 4 = 3, 257 % 4 = 1).
        # Step 2..5: 1D-offset decode steps completing groups whose start token had 3D (t, h, w)!
        chunks = spec["prefill_chunks"]
        dec_steps = spec["decode_steps"]
        req_total = [c + n + dec_steps for c, n in chunks]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches_got = _alloc_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=coalesced, g=g)
        caches_ref = _clone_caches(*caches_got)

        kv_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            kv_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        kv_p1 = torch.tensor(kv_list, dtype=torch.int32, device=DEVICE)
        req_p1 = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        rope_p1 = _make_3d_rope_positions(kv_p1, req_p1)
        q1 = (torch.randn(len(kv_list), INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        tk1 = (torch.randn(len(kv_list), INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)

        before1 = _clone_caches(*caches_got)
        q1_got = indexpool_update(
            q1, tk1, kv_p1, rope_p1, req_p1, bt,
            caches_got[0], caches_got[1], caches_got[2],
            w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=caches_got[3],
        )
        q1_ref = indexpool_update.reference(
            q1, tk1, kv_p1, rope_p1, req_p1, bt,
            caches_ref[0], caches_ref[1], caches_ref[2],
            w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=caches_ref[3],
        )
        _assert_update_matches(q1_got, q1_ref, caches_got, caches_ref, before1, kv_p1, req_p1, bt, tpb)

        # Now run 4 sequential 1D-offset decode steps (non-zero mrope_position_delta) completing
        # both the 3D-started tail groups AND starting + completing a new 1D-offset group!
        cur_lens = [c + n for c, n in chunks]
        deltas = [13, 29]
        for step in range(dec_steps):
            kv_d = torch.tensor([l + step for l in cur_lens], dtype=torch.int32, device=DEVICE)
            req_d = torch.arange(len(chunks), dtype=torch.int32, device=DEVICE)
            rope_d = torch.tensor([l + step + deltas[i] for i, l in enumerate(cur_lens)], dtype=torch.int32, device=DEVICE)
            qd = (torch.randn(len(chunks), INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
            tkd = (torch.randn(len(chunks), INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
            before_dg = _clone_caches(*caches_got)
            before_dr = _clone_caches(*caches_ref)
            qd_got = indexpool_update(
                qd, tkd, kv_d, rope_d, req_d, bt,
                caches_got[0], caches_got[1], caches_got[2],
                w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=caches_got[3],
            )
            qd_ref = indexpool_update.reference(
                qd, tkd, kv_d, rope_d, req_d, bt,
                caches_ref[0], caches_ref[1], caches_ref[2],
                w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=caches_ref[3],
            )
            _assert_update_matches(
                qd_got, qd_ref, caches_got, caches_ref, before_dg, kv_d, req_d, bt, tpb,
                before_ref=before_dr,
            )
        return
    elif mode == "mixed_and_zero":
        chunks = spec["chunks"]
        dec_cached = list(spec["decode_cached"])
        cached_lens = [c for c, _ in chunks] + dec_cached
        req_total = [c + n for c, n in chunks] + [c + 1 for c in dec_cached]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_caches(slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g)
        _seed_prior_group_positions(bt, cached_lens, tpb, caches[3], is_3d=is_3d)
        kv_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            kv_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        for j, c in enumerate(dec_cached, start=len(chunks)):
            kv_list.append(c)
            req_list.append(j)
        kv_pos = torch.tensor(kv_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        rope_pos = _make_3d_rope_positions(kv_pos, req_ids)
        num_tokens = len(kv_list)
    else:
        raise ValueError(f"Unknown cell mode: {mode}")

    q = (torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk = (torch.randn(num_tokens, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    if mode == "mixed_and_zero":
        # Zero out one complete 4-token group (tokens 0..3 of request 1) to exercise amax == 0.
        r1_start = spec["chunks"][0][1]
        tk[r1_start : r1_start + 4].zero_()

    caches_before = _clone_caches(*caches)
    caches_ref = _clone_caches(*caches)
    q_in_got = q.clone()
    q_in_ref = q.clone()

    q_got = indexpool_update(
        q_in_got, tk, kv_pos, rope_pos, req_ids, bt,
        caches[0], caches[1], caches[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=caches[3],
        q_out=q_in_got if inplace_q else None,
    )
    q_ref = indexpool_update.reference(
        q_in_ref, tk, kv_pos, rope_pos, req_ids, bt,
        caches_ref[0], caches_ref[1], caches_ref[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=caches_ref[3],
        q_out=q_in_ref if inplace_q else None,
    )
    if inplace_q:
        assert q_got.data_ptr() == q_in_got.data_ptr()
    _assert_update_matches(q_got, q_ref, caches, caches_ref, caches_before, kv_pos, req_ids, bt, tpb)


def _hf_mrope_cos_sin(position_ids_3d: torch.Tensor, inv_freq: torch.Tensor):
    """Exact HuggingFace HYV4FlashRotaryEmbedding.forward (PR #50903)."""
    freqs = position_ids_3d[..., None].float() * inv_freq.float()  # [3, seq, 32]
    cos = freqs.cos()
    sin = freqs.sin()
    for arr in (cos, sin):
        for dim, offset in ((1, 1), (2, 2)):
            length = INDEX_MROPE_SECTION[dim] * 3
            arr[0, ..., offset:length:3] = arr[dim, ..., offset:length:3]
    cos_full = torch.cat((cos[0], cos[0]), dim=-1)  # [seq, 64]
    sin_full = torch.cat((sin[0], sin[0]), dim=-1)  # [seq, 64]
    return cos_full, sin_full


def _hf_apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Exact HuggingFace apply_rotary_pos_emb (PR #50903, GPT-J interleaved, FP32)."""
    orig_dtype = x.dtype
    cos_i = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim=-1)
    sin_i = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim=-1)
    if x.ndim == 3:
        cos_i = cos_i.unsqueeze(1)
        sin_i = sin_i.unsqueeze(1)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot_half = torch.stack((-x2, x1), dim=-1).flatten(-2)
    out = x.float() * cos_i + rot_half.float() * sin_i
    return out.to(orig_dtype)


def _hf_compressed_indexer_update(
    q: torch.Tensor,
    token_keys: torch.Tensor,
    position_ids_3d: torch.Tensor,
    w_val: torch.Tensor,
    w_gate: torch.Tensor,
    ape: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_freq: torch.Tensor,
):
    """Direct mirror of HF HYV4FlashCompressedIndexer (PR #50903) on one sequence."""
    seq_len = q.shape[0]
    cos, sin = _hf_mrope_cos_sin(position_ids_3d, inv_freq)

    # Trailing-64 MRoPE on Q
    q_pass, q_rot = q.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    q_rot = _hf_apply_rotary_pos_emb(q_rot, cos, sin)
    q_out = torch.cat((q_pass, q_rot), dim=-1)

    # Complete 4-token groups
    n_groups = seq_len // INDEX_COMPRESS_RATIO
    grouped = token_keys[: n_groups * INDEX_COMPRESS_RATIO].view(n_groups, INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM).float()
    values = F.linear(grouped, w_val)
    gates = F.linear(grouped, w_gate) + ape[None]
    pooled = (values * gates.softmax(dim=1)).sum(dim=1)
    var = pooled.pow(2).mean(dim=-1, keepdim=True)
    k = (k_norm_w * (pooled * torch.rsqrt(var + INDEX_RMS_NORM_EPS))).to(token_keys.dtype)

    # Group-start trailing-64 MRoPE
    group_starts = torch.arange(0, n_groups * INDEX_COMPRESS_RATIO, INDEX_COMPRESS_RATIO, device=q.device)
    k_pass, k_rot = k.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    k_rot = _hf_apply_rotary_pos_emb(k_rot, cos[group_starts], sin[group_starts])
    k_out = torch.cat((k_pass, k_rot), dim=-1)
    return q_out, k_out


@pytest.mark.parametrize("is_3d", [False, True], ids=["1d_text", "3d_mrope"])
def test_matches_hf_compressed_indexer_reference(is_3d: bool):
    """Verify multi-step chunked prefill + decode matches HF HYV4FlashCompressedIndexer."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(1337 + int(is_3d))
    tpb = 64
    seq_len = 263  # 65 complete groups + 3 tail tokens across 5 pages
    slots = 32
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)

    q_all = (torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk_all = (torch.randn(seq_len, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_all = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_all = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)
    pos_3d = _make_3d_rope_positions(kv_all, req_all) if is_3d else kv_all.unsqueeze(0).expand(3, -1).contiguous()

    q_hf, k_hf = _hf_compressed_indexer_update(
        q_all, tk_all, pos_3d, w_val, w_gate, ape, k_norm_w, inv_freq
    )

    bt = _make_block_tables([seq_len], slots, tpb, seed=42)
    raw_c, grpk_c, grps_c, grpp_c, _ = _alloc_caches(
        slots, tpb, use_group_pos_cache=True, coalesced_view=True, g=g
    )

    # Stream the sequence in uneven chunks + single-token decodes crossing 4-token & 64-token boundaries.
    boundaries = [0, 61, 130, 255, 256, 257, 258, 259, 260, 261, 262, seq_len]
    q_chunks = []
    with validating(indexpool_update):
        for s, e in zip(boundaries[:-1], boundaries[1:]):
            rope_slice = pos_3d[:, s:e].contiguous() if is_3d else kv_all[s:e].contiguous()
            q_chunk = indexpool_update(
                q_all[s:e],
                tk_all[s:e],
                kv_all[s:e],
                rope_slice,
                req_all[s:e],
                bt,
                raw_c,
                grpk_c,
                grps_c,
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=grpp_c,
            )
            q_chunks.append(q_chunk)
    q_got = torch.cat(q_chunks, dim=0)

    # 1. Indexer query trailing-64 MRoPE matches HF within 2 BF16 ULP.
    assert_within_ulp(q_got, q_hf, element_ulp=2.0, rms_ulp=1.0)

    # 2. Dequantized FP8 group keys match HF group keys (bounded solely by E4M3 3-bit mantissa).
    n_groups = seq_len // INDEX_COMPRESS_RATIO
    k_got_list = []
    for grp in range(n_groups):
        p_idx = (grp * INDEX_COMPRESS_RATIO) // tpb
        g_in_page = ((grp * INDEX_COMPRESS_RATIO) % tpb) // INDEX_COMPRESS_RATIO
        slot = int(bt[0, p_idx].item())
        k_got_list.append(grpk_c[slot, g_in_page].float() * grps_c[slot, g_in_page])
    k_got = torch.stack(k_got_list, dim=0)  # [n_groups, 128]
    k_hf_f = k_hf.float()

    cos_sim = F.cosine_similarity(k_got.flatten(), k_hf_f.flatten(), dim=0).item()
    rel_l2 = ((k_got - k_hf_f).pow(2).sum().sqrt() / k_hf_f.pow(2).sum().sqrt()).item()
    assert cos_sim >= 0.998, f"HF group key cos_sim {cos_sim:.6f} < 0.998"
    assert rel_l2 <= 0.035, f"HF group key rel_l2 {rel_l2:.4f} > 0.035"

    # 3. Verify downstream MQA group-score correlation against HF.
    head_w = torch.randn(seq_len, INDEX_N_HEADS, generator=g, device=DEVICE, dtype=torch.float32)
    scores_hf = torch.einsum("th,thg->tg", head_w, F.relu(torch.einsum("thd,gd->thg", q_hf.float(), k_hf_f)))
    scores_got = torch.einsum("th,thg->tg", head_w, F.relu(torch.einsum("thd,gd->thg", q_got.float(), k_got)))
    score_cos = F.cosine_similarity(scores_got.flatten(), scores_hf.flatten(), dim=0).item()
    assert score_cos >= 0.998, f"HF MQA score cos_sim {score_cos:.6f} < 0.998"


def test_negative_controls_detect_wrong_variants():
    """Verify our comparison bands reject wrong RoPE pairing, wrong MRoPE section,
    missing intra_group_ape, and group-end vs group-start RoPE by large margins."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2026)
    tpb, slots, seq_len = 64, 16, 64
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)

    q = (torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk = (torch.randn(seq_len, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_pos = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_ids = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)
    rope_3d = _make_3d_rope_positions(kv_pos, req_ids)
    bt = _make_block_tables([seq_len], slots, tpb, seed=99)

    c_good = _alloc_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    q_good = indexpool_update(
        q, tk, kv_pos, rope_3d, req_ids, bt,
        c_good[0], c_good[1], c_good[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_good[3],
    )
    slot0 = int(bt[0, 0].item())
    k_good = c_good[1][slot0].float() * c_good[2][slot0, :, None]

    # Wrong variant 1a: wrong MRoPE section (32, 0, 0) (dropping H/W) vs (12, 10, 10).
    c_bad_sec = _clone_caches(*c_good)
    q_bad_sec = indexpool_update(
        q, tk, kv_pos, rope_3d, req_ids, bt,
        c_bad_sec[0], c_bad_sec[1], c_bad_sec[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_bad_sec[3],
        mrope_section=(32, 0, 0),
    )
    bad_sec_rel = ((q_bad_sec.float() - q_good.float()).pow(2).sum().sqrt() / q_good.float().pow(2).sum().sqrt()).item()
    assert bad_sec_rel > 0.2, f"expected wrong mrope_section (32,0,0) separation > 0.2, got {bad_sec_rel:.4f}"

    # Wrong variant 1b: off-by-one MRoPE section (12, 11, 9) at high position (500k, where j=29,31 rotate).
    rope_3d_far = rope_3d + torch.tensor([[0], [500_000], [900_000]], dtype=torch.int32, device=DEVICE)
    c_far_good = _clone_caches(*c_good)
    q_far_good = indexpool_update(
        q, tk, kv_pos, rope_3d_far, req_ids, bt,
        c_far_good[0], c_far_good[1], c_far_good[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_far_good[3],
        mrope_section=(12, 10, 10),
    )
    c_far_bad = _clone_caches(*c_good)
    q_far_bad = indexpool_update(
        q, tk, kv_pos, rope_3d_far, req_ids, bt,
        c_far_bad[0], c_far_bad[1], c_far_bad[2],
        w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_far_bad[3],
        mrope_section=(12, 11, 9),
    )
    far_sec_rel = ((q_far_bad.float() - q_far_good.float()).pow(2).sum().sqrt() / q_far_good.float().pow(2).sum().sqrt()).item()
    assert far_sec_rel > 0.02, f"expected (12,11,9) vs (12,10,10) separation > 0.02, got {far_sec_rel:.4f}"

    # Wrong variant 2: NeoX split-half rotation instead of GPT-J interleaved rotation on Q.
    cos_hf, sin_hf = _hf_mrope_cos_sin(rope_3d, inv_freq)
    q_pass, q_rot = q.float().split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    q_neox_half = torch.cat((-q_rot[..., INDEX_ROPE_DIM // 2 :], q_rot[..., : INDEX_ROPE_DIM // 2]), dim=-1)
    q_neox = torch.cat((q_pass, q_rot * cos_hf[:, None, :] + q_neox_half * sin_hf[:, None, :]), dim=-1)
    neox_rel = ((q_neox - q_good.float()).pow(2).sum().sqrt() / q_good.float().pow(2).sum().sqrt()).item()
    assert neox_rel > 0.2, f"expected NeoX vs GPT-J separation > 0.2, got {neox_rel:.4f}"

    # Wrong variant 3: zeroed intra_group_ape.
    c_no_ape = _clone_caches(*c_good)
    indexpool_update(
        q, tk, kv_pos, rope_3d, req_ids, bt,
        c_no_ape[0], c_no_ape[1], c_no_ape[2],
        w_val, w_gate, torch.zeros_like(ape), k_norm_w, inv_freq,
        group_pos_cache=c_no_ape[3],
    )
    k_no_ape = c_no_ape[1][slot0].float() * c_no_ape[2][slot0, :, None]
    ape_rel = ((k_no_ape - k_good).pow(2).sum().sqrt() / k_good.pow(2).sum().sqrt()).item()
    assert ape_rel > 0.05, f"expected missing APE separation > 0.05, got {ape_rel:.4f}"

    # Wrong variant 4: group-end position (kv_pos = 4g+3) instead of group-start (4g) on group keys.
    _, k_hf_start = _hf_compressed_indexer_update(q, tk, rope_3d, w_val, w_gate, ape, k_norm_w, inv_freq)
    group_ends = torch.arange(3, seq_len, INDEX_COMPRESS_RATIO, device=DEVICE)
    # Apply RoPE at group_ends instead of group_starts
    grouped = tk.view(seq_len // 4, 4, INDEX_HEAD_DIM).float()
    pooled = (F.linear(grouped, w_val) * (F.linear(grouped, w_gate) + ape[None]).softmax(dim=1)).sum(dim=1)
    k_normed = (k_norm_w * pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + INDEX_RMS_NORM_EPS)).to(torch.bfloat16)
    kp, kr = k_normed.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    k_end = torch.cat((kp, _hf_apply_rotary_pos_emb(kr, cos_hf[group_ends], sin_hf[group_ends])), dim=-1).float()
    end_rel = ((k_end - k_hf_start.float()).pow(2).sum().sqrt() / k_hf_start.float().pow(2).sum().sqrt()).item()
    assert end_rel > 0.3, f"expected group-end vs group-start separation > 0.3, got {end_rel:.4f}"


@pytest.mark.parametrize(
    "rows,width,active_reqs,slots",
    [
        (64, 1, 64, 512),
        (384, 6, 56, 1024),
    ],
    ids=["decode_64", "dflash_verify_384"],
)
def test_cuda_graph_capture_and_replay(rows: int, width: int, active_reqs: int, slots: int):
    """Verify single-launch CUDA-graph capture and replay across mutated step inputs on SM_103."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(777 + rows)
    tpb = 64
    reqs = rows // width
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)

    cached_lens = [10 + (i * 17) % 240 for i in range(reqs)]
    req_total = [c + width * 3 for c in cached_lens]
    bt = _make_block_tables(req_total, slots, tpb, seed=rows)

    caches_graph = _alloc_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=True, g=g)
    _seed_prior_group_positions(bt, cached_lens, tpb, caches_graph[3], is_3d=False)

    # Static buffers bound into the CUDA graph.
    q_buf = torch.empty(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    q_out_buf = torch.empty_like(q_buf)
    tk_buf = torch.empty(rows, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    kv_buf = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    rope_buf = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    req_buf = torch.empty(rows, dtype=torch.int32, device=DEVICE)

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
        rope_buf.copy_(kv_buf)
        req_buf.copy_(torch.tensor(req_l, dtype=torch.int32, device=DEVICE))
        q_buf.copy_((torch.randn(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16))
        tk_buf.copy_((torch.randn(rows, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16))

    # Warmup on a side stream to compile the Triton kernel before graph capture.
    _fill_step(0)
    warmup_caches = _clone_caches(*caches_graph)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        indexpool_update(
            q_buf, tk_buf, kv_buf, rope_buf, req_buf, bt,
            warmup_caches[0], warmup_caches[1], warmup_caches[2],
            w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=warmup_caches[3],
            q_out=q_out_buf,
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    del warmup_caches

    # Capture CUDA graph (must succeed with zero D2H syncs or host allocations).
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexpool_update(
            q_buf, tk_buf, kv_buf, rope_buf, req_buf, bt,
            caches_graph[0], caches_graph[1], caches_graph[2],
            w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=caches_graph[3],
            q_out=q_out_buf,
        )

    # Replay across two consecutive steps and check each replay against reference.
    caches_ref = _clone_caches(*caches_graph)
    for step_idx in range(2):
        _fill_step(step_idx * width)
        before_g = _clone_caches(*caches_graph)
        before_r = _clone_caches(*caches_ref)
        graph.replay()
        torch.cuda.synchronize()
        q_ref = indexpool_update.reference(
            q_buf, tk_buf, kv_buf, rope_buf, req_buf, bt,
            caches_ref[0], caches_ref[1], caches_ref[2],
            w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=caches_ref[3],
        )
        _assert_update_matches(
            q_out_buf, q_ref, caches_graph, caches_ref, before_g, kv_buf, req_buf, bt, tpb,
            before_ref=before_r,
        )


def test_is_valid_guards_silent_failures():
    """Demonstrate each silent failure unguarded, then verify `validating(indexpool_update)` refuses it."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(909)
    tpb, slots = 64, 16
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)
    bt = _make_block_tables([16], slots, tpb, seed=11)

    # 1. Missing group_pos_cache with 3D MRoPE across steps:
    # Step 1 writes tokens 0,1,2 with 3D pos; Step 2 completes token 3 with 3D pos.
    # Without group_pos_cache, Step 2 silently falls back to 1D pos=0 instead of token 0's (t, h, w).
    q_all = (torch.randn(4, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk_all = (torch.randn(4, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_all = torch.arange(4, dtype=torch.int32, device=DEVICE)
    req_all = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    rope_3d = torch.tensor([[10, 10, 10, 10], [5, 6, 7, 8], [13, 14, 15, 16]], dtype=torch.int32, device=DEVICE)

    c_with = _alloc_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    c_without = _clone_caches(c_with[0], c_with[1], c_with[2], None, None)
    # Run step 1 (tokens 0..2) and step 2 (token 3) with and without group_pos_cache:
    for s, e in ((0, 3), (3, 4)):
        indexpool_update(
            q_all[s:e], tk_all[s:e], kv_all[s:e], rope_3d[:, s:e], req_all[s:e], bt,
            c_with[0], c_with[1], c_with[2], w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=c_with[3],
        )
        indexpool_update(
            q_all[s:e], tk_all[s:e], kv_all[s:e], rope_3d[:, s:e], req_all[s:e], bt,
            c_without[0], c_without[1], c_without[2], w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=None,
        )
    slot0 = int(bt[0, 0].item())
    k_with = c_with[1][slot0, 0].float() * c_with[2][slot0, 0]
    k_without = c_without[1][slot0, 0].float() * c_without[2][slot0, 0]
    assert ((k_with - k_without).pow(2).sum().sqrt() / k_with.pow(2).sum().sqrt()).item() > 0.2
    with pytest.raises(AssertionError, match="group_pos_cache is required for 3D MRoPE"):
        with validating(indexpool_update):
            indexpool_update(
                q_all[:3], tk_all[:3], kv_all[:3], rope_3d[:, :3], req_all[:3], bt,
                c_without[0], c_without[1], c_without[2], w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=None,
            )

    # 2. Missing group_pos_cache when 1D rope_positions has non-zero offset vs kv_positions.
    rope_offset = kv_all + 25
    with pytest.raises(AssertionError, match="group_pos_cache is required when rope_positions differs"):
        with validating(indexpool_update):
            indexpool_update(
                q_all, tk_all, kv_all, rope_offset, req_all, bt,
                c_without[0], c_without[1], c_without[2], w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=None,
            )

    # 3. Out-of-order in-batch members of a completing 4-token group:
    # Place kv=3 at row 0 and kv=0,1,2 at the tail of a 4096-row launch so wave-0 CTA 0
    # runs before wave-N tail CTAs and deterministically reads the stale 5.0 sentinel from
    # raw_key_cache instead of the in-batch token_keys.
    n_race = 4096
    bt_race = _make_block_tables([n_race], 128, tpb, seed=21)
    q_race = (torch.randn(n_race, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    tk_race = (torch.randn(n_race, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_ord = torch.arange(n_race, dtype=torch.int32, device=DEVICE)
    req_race = torch.zeros(n_race, dtype=torch.int32, device=DEVICE)
    # Move kv=3 to index 0 and kv=0,1,2 to indices 4093, 4094, 4095.
    perm_race = torch.cat(
        (
            torch.tensor([3], device=DEVICE),
            torch.arange(4, n_race, device=DEVICE),
            torch.tensor([0, 1, 2], device=DEVICE),
        )
    )
    c_ooo = _alloc_caches(128, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    c_ooo[0].fill_(5.0)
    c_ord = _clone_caches(*c_ooo)
    indexpool_update(
        q_race[perm_race], tk_race[perm_race], kv_ord[perm_race], kv_ord[perm_race], req_race, bt_race,
        c_ooo[0], c_ooo[1], c_ooo[2], w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_ooo[3],
    )
    indexpool_update.reference(
        q_race, tk_race, kv_ord, kv_ord, req_race, bt_race,
        c_ord[0], c_ord[1], c_ord[2], w_val, w_gate, ape, k_norm_w, inv_freq,
        group_pos_cache=c_ord[3],
    )
    slot_r0 = int(bt_race[0, 0].item())
    k_ooo = c_ooo[1][slot_r0, 0].float() * c_ooo[2][slot_r0, 0]
    k_ord = c_ord[1][slot_r0, 0].float() * c_ord[2][slot_r0, 0]
    assert ((k_ooo - k_ord).pow(2).sum().sqrt() / k_ord.pow(2).sum().sqrt()).item() > 0.1
    with pytest.raises(AssertionError, match="consecutive preceding rows"):
        with validating(indexpool_update):
            indexpool_update(
                q_race[perm_race], tk_race[perm_race], kv_ord[perm_race], kv_ord[perm_race], req_race, bt_race,
                c_ooo[0], c_ooo[1], c_ooo[2], w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=c_ooo[3],
            )

    # 4. Duplicate physical slot write in the same call.
    kv_dup = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=DEVICE)
    with pytest.raises(AssertionError, match="same physical raw_key_cache slot"):
        with validating(indexpool_update):
            indexpool_update(
                q_all, tk_all, kv_dup, kv_dup, req_all, bt,
                c_with[0], c_with[1], c_with[2], w_val, w_gate, ape, k_norm_w, inv_freq,
                group_pos_cache=c_with[3],
            )


def test_int64_pointer_offset_past_2_31():
    """Verify int64 page/element addressing past 2^31 bf16 elements (262,145 pages x 8,192 elems)."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2031)
    tpb = 64
    num_pages = (1 << 31) // (tpb * INDEX_HEAD_DIM) + 1  # 262,145 pages -> slot 262,144 at offset 2^31
    high_slot = num_pages - 1
    assert high_slot * tpb * INDEX_HEAD_DIM == (1 << 31)

    w_val, w_gate, ape, k_norm_w, inv_freq = _make_weights(g)
    raw_c = torch.zeros(num_pages, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    grpk_c = torch.zeros(num_pages, tpb // 4, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    grps_c = torch.zeros(num_pages, tpb // 4, dtype=torch.float32, device=DEVICE)
    grpp_c = torch.zeros(num_pages, tpb // 4, 3, dtype=torch.int32, device=DEVICE)
    try:
        bt = torch.tensor([[high_slot]], dtype=torch.int32, device=DEVICE)
        q = (torch.randn(4, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        tk = (torch.randn(4, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        kv_pos = torch.arange(4, dtype=torch.int32, device=DEVICE)
        req_ids = torch.zeros(4, dtype=torch.int32, device=DEVICE)
        rope_3d = _make_3d_rope_positions(kv_pos, req_ids)

        q_got = indexpool_update(
            q, tk, kv_pos, rope_3d, req_ids, bt,
            raw_c, grpk_c, grps_c, w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=grpp_c,
        )

        # Reference on a 1-page mirror at slot 0 to avoid allocating a second 4.3 GiB buffer.
        raw_r = torch.zeros(1, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
        grpk_r = torch.zeros(1, tpb // 4, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
        grps_r = torch.zeros(1, tpb // 4, dtype=torch.float32, device=DEVICE)
        grpp_r = torch.zeros(1, tpb // 4, 3, dtype=torch.int32, device=DEVICE)
        bt_r = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
        q_ref = indexpool_update.reference(
            q, tk, kv_pos, rope_3d, req_ids, bt_r,
            raw_r, grpk_r, grps_r, w_val, w_gate, ape, k_norm_w, inv_freq,
            group_pos_cache=grpp_r,
        )

        # Canary: slot 0 must remain untouched (no int32 wraparound to slot 0).
        assert bool((raw_c[0] == 0).all())
        assert bool((grps_c[0] == 0).all())
        # High slot past 2^31 elements matches reference.
        assert torch.equal(raw_c[high_slot, :4], raw_r[0, :4])
        assert torch.equal(grpp_c[high_slot, 0], grpp_r[0, 0])
        torch.testing.assert_close(grps_c[high_slot, 0], grps_r[0, 0], rtol=1e-4, atol=1e-6)
        k_g = grpk_c[high_slot, 0].float() * grps_c[high_slot, 0]
        k_r = grpk_r[0, 0].float() * grps_r[0, 0]
        assert F.cosine_similarity(k_g, k_r, dim=0).item() >= 0.9999
        assert_within_ulp(q_got, q_ref, element_ulp=2.0, rms_ulp=1.0)
    finally:
        del raw_c, grpk_c, grps_c, grpp_c
        gc.collect()
        torch.cuda.empty_cache()
