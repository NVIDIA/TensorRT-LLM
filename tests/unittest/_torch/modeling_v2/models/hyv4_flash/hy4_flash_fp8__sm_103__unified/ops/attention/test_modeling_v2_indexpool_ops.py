# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local IndexPool ops
(``ops/attention/indexpool_update`` and ``ops/attention/indexpool_select``).
"""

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
    INDEX_PRIOR_GROUPS,
    indexpool_select,
)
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
_E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# Shared IndexPool helpers
# ---------------------------------------------------------------------------


def _make_inv_freq(device: str = DEVICE) -> torch.Tensor:
    return (
        1.0
        / (
            INDEX_ROPE_THETA
            ** (
                torch.arange(0, INDEX_ROPE_DIM, 2, dtype=torch.float32, device=device)
                / INDEX_ROPE_DIM
            )
        )
    ).contiguous()


def _make_update_weights(g: torch.Generator):
    scale = 1.0 / math.sqrt(INDEX_HEAD_DIM)
    w_val = (
        torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32)
        * scale
    )
    w_gate = (
        torch.randn(INDEX_HEAD_DIM, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32)
        * scale
    )
    ape = (
        torch.randn(
            INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32
        )
        * 0.25
    )
    k_norm_w = (
        1.0 + 0.1 * torch.randn(INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32)
    ).contiguous()
    inv_freq = _make_inv_freq(DEVICE)
    return w_val, w_gate, ape, k_norm_w, inv_freq


def _make_block_tables(
    req_total_lens: list[int],
    num_pages: int,
    tpb: int,
    seed: int,
    *,
    fill_value: int = 0,
    min_pages: int = 0,
):
    max_pages = max((length + tpb - 1) // tpb for length in req_total_lens) + 1
    tables = torch.full((len(req_total_lens), max_pages), fill_value, dtype=torch.int32)
    need = sum((length + tpb - 1) // tpb for length in req_total_lens)
    assert need < num_pages, f"need {need} pages < num_pages {num_pages}"
    # Leave slot 0 unused as a canary slot; shuffle assigned pages across the pool.
    perm = (
        1 + torch.randperm(num_pages - 1, generator=torch.Generator().manual_seed(seed))
    ).tolist()
    for r, length in enumerate(req_total_lens):
        n_pages = max(min_pages, (length + tpb - 1) // tpb)
        for p in range(n_pages):
            tables[r, p] = perm.pop()
    return tables.to(DEVICE)


def _alloc_update_caches(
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
        grp_k_cache = torch.zeros(
            num_pages, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
        )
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
    storage[:, 1].zero_()
    layer_bytes = storage[:, 1]  # [num_pages, subpage_bytes], stride=(2*subpage_bytes, 1)
    page_stride_b = layer_bytes.stride(0)

    raw_cache = torch.as_strided(
        layer_bytes[:, :raw_bytes].view(torch.bfloat16),
        size=(num_pages, tpb, INDEX_HEAD_DIM),
        stride=(page_stride_b // 2, INDEX_HEAD_DIM, 1),
    )
    raw_cache.copy_(
        (torch.randn(num_pages, tpb, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
            torch.bfloat16
        )
    )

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
    grouped = (
        token_keys[: n_groups * INDEX_COMPRESS_RATIO]
        .view(n_groups, INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM)
        .float()
    )
    values = F.linear(grouped, w_val)
    gates = F.linear(grouped, w_gate) + ape[None]
    pooled = (values * gates.softmax(dim=1)).sum(dim=1)
    var = pooled.pow(2).mean(dim=-1, keepdim=True)
    k = (k_norm_w * (pooled * torch.rsqrt(var + INDEX_RMS_NORM_EPS))).to(token_keys.dtype)

    # Group-start trailing-64 MRoPE
    group_starts = torch.arange(
        0, n_groups * INDEX_COMPRESS_RATIO, INDEX_COMPRESS_RATIO, device=q.device
    )
    k_pass, k_rot = k.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    k_rot = _hf_apply_rotary_pos_emb(k_rot, cos[group_starts], sin[group_starts])
    k_out = torch.cat((k_pass, k_rot), dim=-1)
    return q_out, k_out


# ---------------------------------------------------------------------------
# 1. indexpool_update tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cell", indexpool_update.CELLS, ids=[c.why[:56] for c in indexpool_update.CELLS]
)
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
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)

    mode = spec["mode"]
    if mode == "decode":
        reqs = spec["requests"]
        if spec["cached_lens"] == "varied_64":
            cached_lens = [3 + (i * 19) % 260 for i in range(reqs)]
        else:
            cached_lens = list(spec["cached_lens"])
        req_total = [c + 1 for c in cached_lens]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_update_caches(
            slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g
        )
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
        caches = _alloc_update_caches(
            slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g
        )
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
        caches = _alloc_update_caches(
            slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g
        )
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
        chunks = spec["prefill_chunks"]
        dec_steps = spec["decode_steps"]
        req_total = [c + n + dec_steps for c, n in chunks]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches_got = _alloc_update_caches(
            slots, tpb, use_group_pos_cache=True, coalesced_view=coalesced, g=g
        )
        caches_ref = _clone_caches(*caches_got)

        kv_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            kv_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        kv_p1 = torch.tensor(kv_list, dtype=torch.int32, device=DEVICE)
        req_p1 = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        rope_p1 = _make_3d_rope_positions(kv_p1, req_p1)
        q1 = (
            torch.randn(len(kv_list), INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE)
            * 0.5
        ).to(torch.bfloat16)
        tk1 = (torch.randn(len(kv_list), INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
            torch.bfloat16
        )

        before1 = _clone_caches(*caches_got)
        q1_got = indexpool_update(
            q1,
            tk1,
            kv_p1,
            rope_p1,
            req_p1,
            bt,
            caches_got[0],
            caches_got[1],
            caches_got[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=caches_got[3],
        )
        q1_ref = indexpool_update.reference(
            q1,
            tk1,
            kv_p1,
            rope_p1,
            req_p1,
            bt,
            caches_ref[0],
            caches_ref[1],
            caches_ref[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=caches_ref[3],
        )
        _assert_update_matches(
            q1_got, q1_ref, caches_got, caches_ref, before1, kv_p1, req_p1, bt, tpb
        )

        cur_lens = [c + n for c, n in chunks]
        deltas = [13, 29]
        for step in range(dec_steps):
            kv_d = torch.tensor(
                [cur_len + step for cur_len in cur_lens], dtype=torch.int32, device=DEVICE
            )
            req_d = torch.arange(len(chunks), dtype=torch.int32, device=DEVICE)
            rope_d = torch.tensor(
                [cur_len + step + deltas[i] for i, cur_len in enumerate(cur_lens)],
                dtype=torch.int32,
                device=DEVICE,
            )
            qd = (
                torch.randn(len(chunks), INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE)
                * 0.5
            ).to(torch.bfloat16)
            tkd = (
                torch.randn(len(chunks), INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
            ).to(torch.bfloat16)
            before_dg = _clone_caches(*caches_got)
            before_dr = _clone_caches(*caches_ref)
            qd_got = indexpool_update(
                qd,
                tkd,
                kv_d,
                rope_d,
                req_d,
                bt,
                caches_got[0],
                caches_got[1],
                caches_got[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=caches_got[3],
            )
            qd_ref = indexpool_update.reference(
                qd,
                tkd,
                kv_d,
                rope_d,
                req_d,
                bt,
                caches_ref[0],
                caches_ref[1],
                caches_ref[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=caches_ref[3],
            )
            _assert_update_matches(
                qd_got,
                qd_ref,
                caches_got,
                caches_ref,
                before_dg,
                kv_d,
                req_d,
                bt,
                tpb,
                before_ref=before_dr,
            )
        return
    elif mode == "mixed_and_zero":
        chunks = spec["chunks"]
        dec_cached = list(spec["decode_cached"])
        cached_lens = [c for c, _ in chunks] + dec_cached
        req_total = [c + n for c, n in chunks] + [c + 1 for c in dec_cached]
        bt = _make_block_tables(req_total, slots, tpb, seed)
        caches = _alloc_update_caches(
            slots, tpb, use_group_pos_cache=use_grp_pos, coalesced_view=coalesced, g=g
        )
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

    q = (
        torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    tk = (torch.randn(num_tokens, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    if mode == "mixed_and_zero":
        r1_start = spec["chunks"][0][1]
        tk[r1_start : r1_start + 4].zero_()

    caches_before = _clone_caches(*caches)
    caches_ref = _clone_caches(*caches)
    q_in_got = q.clone()
    q_in_ref = q.clone()

    q_got = indexpool_update(
        q_in_got,
        tk,
        kv_pos,
        rope_pos,
        req_ids,
        bt,
        caches[0],
        caches[1],
        caches[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=caches[3],
        q_out=q_in_got if inplace_q else None,
    )
    q_ref = indexpool_update.reference(
        q_in_ref,
        tk,
        kv_pos,
        rope_pos,
        req_ids,
        bt,
        caches_ref[0],
        caches_ref[1],
        caches_ref[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=caches_ref[3],
        q_out=q_in_ref if inplace_q else None,
    )
    if inplace_q:
        assert q_got.data_ptr() == q_in_got.data_ptr()
    _assert_update_matches(q_got, q_ref, caches, caches_ref, caches_before, kv_pos, req_ids, bt, tpb)


@pytest.mark.parametrize("is_3d", [False, True], ids=["1d_text", "3d_mrope"])
def test_indexpool_update_matches_hf_compressed_indexer_reference(is_3d: bool):
    """Verify multi-step chunked prefill + decode matches HF HYV4FlashCompressedIndexer."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(1337 + int(is_3d))
    tpb = 64
    seq_len = 263  # 65 complete groups + 3 tail tokens across 5 pages
    slots = 32
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)

    q_all = (
        torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    tk_all = (torch.randn(seq_len, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    kv_all = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_all = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)
    pos_3d = (
        _make_3d_rope_positions(kv_all, req_all)
        if is_3d
        else kv_all.unsqueeze(0).expand(3, -1).contiguous()
    )

    q_hf, k_hf = _hf_compressed_indexer_update(
        q_all, tk_all, pos_3d, w_val, w_gate, ape, k_norm_w, inv_freq
    )

    bt = _make_block_tables([seq_len], slots, tpb, seed=42)
    raw_c, grpk_c, grps_c, grpp_c, _ = _alloc_update_caches(
        slots, tpb, use_group_pos_cache=True, coalesced_view=True, g=g
    )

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

    assert_within_ulp(q_got, q_hf, element_ulp=2.0, rms_ulp=1.0)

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

    head_w = torch.randn(seq_len, INDEX_N_HEADS, generator=g, device=DEVICE, dtype=torch.float32)
    scores_hf = torch.einsum(
        "th,thg->tg", head_w, F.relu(torch.einsum("thd,gd->thg", q_hf.float(), k_hf_f))
    )
    scores_got = torch.einsum(
        "th,thg->tg", head_w, F.relu(torch.einsum("thd,gd->thg", q_got.float(), k_got))
    )
    score_cos = F.cosine_similarity(scores_got.flatten(), scores_hf.flatten(), dim=0).item()
    assert score_cos >= 0.998, f"HF MQA score cos_sim {score_cos:.6f} < 0.998"


def test_indexpool_update_negative_controls_detect_wrong_variants():
    """Verify our comparison bands reject wrong RoPE pairing, wrong MRoPE section,
    missing intra_group_ape, and group-end vs group-start RoPE by large margins."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2026)
    tpb, slots, seq_len = 64, 16, 64
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)

    q = (torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    tk = (torch.randn(seq_len, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_pos = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_ids = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)
    rope_3d = _make_3d_rope_positions(kv_pos, req_ids)
    bt = _make_block_tables([seq_len], slots, tpb, seed=99)

    c_good = _alloc_update_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    q_good = indexpool_update(
        q,
        tk,
        kv_pos,
        rope_3d,
        req_ids,
        bt,
        c_good[0],
        c_good[1],
        c_good[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_good[3],
    )
    slot0 = int(bt[0, 0].item())
    k_good = c_good[1][slot0].float() * c_good[2][slot0, :, None]

    # Wrong variant 1a: wrong MRoPE section (32, 0, 0) (dropping H/W) vs (12, 10, 10).
    c_bad_sec = _clone_caches(*c_good)
    q_bad_sec = indexpool_update(
        q,
        tk,
        kv_pos,
        rope_3d,
        req_ids,
        bt,
        c_bad_sec[0],
        c_bad_sec[1],
        c_bad_sec[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_bad_sec[3],
        mrope_section=(32, 0, 0),
    )
    bad_sec_rel = (
        (q_bad_sec.float() - q_good.float()).pow(2).sum().sqrt()
        / q_good.float().pow(2).sum().sqrt()
    ).item()
    assert bad_sec_rel > 0.2, (
        f"expected wrong mrope_section (32,0,0) separation > 0.2, got {bad_sec_rel:.4f}"
    )

    # Wrong variant 1b: off-by-one MRoPE section (12, 11, 9) at high position.
    rope_3d_far = rope_3d + torch.tensor(
        [[0], [500_000], [900_000]], dtype=torch.int32, device=DEVICE
    )
    c_far_good = _clone_caches(*c_good)
    q_far_good = indexpool_update(
        q,
        tk,
        kv_pos,
        rope_3d_far,
        req_ids,
        bt,
        c_far_good[0],
        c_far_good[1],
        c_far_good[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_far_good[3],
        mrope_section=(12, 10, 10),
    )
    c_far_bad = _clone_caches(*c_good)
    q_far_bad = indexpool_update(
        q,
        tk,
        kv_pos,
        rope_3d_far,
        req_ids,
        bt,
        c_far_bad[0],
        c_far_bad[1],
        c_far_bad[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_far_bad[3],
        mrope_section=(12, 11, 9),
    )
    far_sec_rel = (
        (q_far_bad.float() - q_far_good.float()).pow(2).sum().sqrt()
        / q_far_good.float().pow(2).sum().sqrt()
    ).item()
    assert far_sec_rel > 0.02, (
        f"expected (12,11,9) vs (12,10,10) separation > 0.02, got {far_sec_rel:.4f}"
    )

    # Wrong variant 2: NeoX split-half rotation instead of GPT-J interleaved rotation on Q.
    cos_hf, sin_hf = _hf_mrope_cos_sin(rope_3d, inv_freq)
    q_pass, q_rot = q.float().split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    q_neox_half = torch.cat(
        (-q_rot[..., INDEX_ROPE_DIM // 2 :], q_rot[..., : INDEX_ROPE_DIM // 2]), dim=-1
    )
    q_neox = torch.cat(
        (q_pass, q_rot * cos_hf[:, None, :] + q_neox_half * sin_hf[:, None, :]), dim=-1
    )
    neox_rel = (
        (q_neox - q_good.float()).pow(2).sum().sqrt() / q_good.float().pow(2).sum().sqrt()
    ).item()
    assert neox_rel > 0.2, f"expected NeoX vs GPT-J separation > 0.2, got {neox_rel:.4f}"

    # Wrong variant 3: zeroed intra_group_ape.
    c_no_ape = _clone_caches(*c_good)
    indexpool_update(
        q,
        tk,
        kv_pos,
        rope_3d,
        req_ids,
        bt,
        c_no_ape[0],
        c_no_ape[1],
        c_no_ape[2],
        w_val,
        w_gate,
        torch.zeros_like(ape),
        k_norm_w,
        inv_freq,
        group_pos_cache=c_no_ape[3],
    )
    k_no_ape = c_no_ape[1][slot0].float() * c_no_ape[2][slot0, :, None]
    ape_rel = ((k_no_ape - k_good).pow(2).sum().sqrt() / k_good.pow(2).sum().sqrt()).item()
    assert ape_rel > 0.05, f"expected missing APE separation > 0.05, got {ape_rel:.4f}"

    # Wrong variant 4: group-end position (kv_pos = 4g+3) instead of group-start (4g) on group keys.
    _, k_hf_start = _hf_compressed_indexer_update(
        q, tk, rope_3d, w_val, w_gate, ape, k_norm_w, inv_freq
    )
    group_ends = torch.arange(3, seq_len, INDEX_COMPRESS_RATIO, device=DEVICE)
    grouped = tk.view(seq_len // 4, 4, INDEX_HEAD_DIM).float()
    pooled = (
        F.linear(grouped, w_val) * (F.linear(grouped, w_gate) + ape[None]).softmax(dim=1)
    ).sum(dim=1)
    k_normed = (
        k_norm_w * pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + INDEX_RMS_NORM_EPS)
    ).to(torch.bfloat16)
    kp, kr = k_normed.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    k_end = torch.cat(
        (kp, _hf_apply_rotary_pos_emb(kr, cos_hf[group_ends], sin_hf[group_ends])), dim=-1
    ).float()
    end_rel = (
        (k_end - k_hf_start.float()).pow(2).sum().sqrt() / k_hf_start.float().pow(2).sum().sqrt()
    ).item()
    assert end_rel > 0.3, f"expected group-end vs group-start separation > 0.3, got {end_rel:.4f}"


@pytest.mark.parametrize(
    "rows,width,active_reqs,slots",
    [
        (64, 1, 64, 512),
        (384, 6, 56, 1024),
    ],
    ids=["decode_64", "dflash_verify_384"],
)
def test_indexpool_update_cuda_graph_capture_and_replay(
    rows: int, width: int, active_reqs: int, slots: int
):
    """Verify single-launch CUDA-graph capture and replay across mutated step inputs on SM_103."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(777 + rows)
    tpb = 64
    reqs = rows // width
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)

    cached_lens = [10 + (i * 17) % 240 for i in range(reqs)]
    req_total = [c + width * 3 for c in cached_lens]
    bt = _make_block_tables(req_total, slots, tpb, seed=rows)

    caches_graph = _alloc_update_caches(
        slots, tpb, use_group_pos_cache=True, coalesced_view=True, g=g
    )
    _seed_prior_group_positions(bt, cached_lens, tpb, caches_graph[3], is_3d=False)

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
        q_buf.copy_(
            (
                torch.randn(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
            ).to(torch.bfloat16)
        )
        tk_buf.copy_(
            (torch.randn(rows, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        )

    _fill_step(0)
    warmup_caches = _clone_caches(*caches_graph)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        indexpool_update(
            q_buf,
            tk_buf,
            kv_buf,
            rope_buf,
            req_buf,
            bt,
            warmup_caches[0],
            warmup_caches[1],
            warmup_caches[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=warmup_caches[3],
            q_out=q_out_buf,
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    del warmup_caches

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexpool_update(
            q_buf,
            tk_buf,
            kv_buf,
            rope_buf,
            req_buf,
            bt,
            caches_graph[0],
            caches_graph[1],
            caches_graph[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=caches_graph[3],
            q_out=q_out_buf,
        )

    caches_ref = _clone_caches(*caches_graph)
    for step_idx in range(2):
        _fill_step(step_idx * width)
        before_g = _clone_caches(*caches_graph)
        before_r = _clone_caches(*caches_ref)
        graph.replay()
        torch.cuda.synchronize()
        q_ref = indexpool_update.reference(
            q_buf,
            tk_buf,
            kv_buf,
            rope_buf,
            req_buf,
            bt,
            caches_ref[0],
            caches_ref[1],
            caches_ref[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=caches_ref[3],
        )
        _assert_update_matches(
            q_out_buf,
            q_ref,
            caches_graph,
            caches_ref,
            before_g,
            kv_buf,
            req_buf,
            bt,
            tpb,
            before_ref=before_r,
        )


def test_indexpool_update_is_valid_guards_silent_failures():
    """Demonstrate each silent failure unguarded, then verify `validating(indexpool_update)` refuses it."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(909)
    tpb, slots = 64, 16
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)
    bt = _make_block_tables([16], slots, tpb, seed=11)

    q_all = (torch.randn(4, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    tk_all = (torch.randn(4, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_all = torch.arange(4, dtype=torch.int32, device=DEVICE)
    req_all = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    rope_3d = torch.tensor(
        [[10, 10, 10, 10], [5, 6, 7, 8], [13, 14, 15, 16]], dtype=torch.int32, device=DEVICE
    )

    c_with = _alloc_update_caches(slots, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    c_without = _clone_caches(c_with[0], c_with[1], c_with[2], None, None)
    for s, e in ((0, 3), (3, 4)):
        indexpool_update(
            q_all[s:e],
            tk_all[s:e],
            kv_all[s:e],
            rope_3d[:, s:e],
            req_all[s:e],
            bt,
            c_with[0],
            c_with[1],
            c_with[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=c_with[3],
        )
        indexpool_update(
            q_all[s:e],
            tk_all[s:e],
            kv_all[s:e],
            rope_3d[:, s:e],
            req_all[s:e],
            bt,
            c_without[0],
            c_without[1],
            c_without[2],
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=None,
        )
    slot0 = int(bt[0, 0].item())
    k_with = c_with[1][slot0, 0].float() * c_with[2][slot0, 0]
    k_without = c_without[1][slot0, 0].float() * c_without[2][slot0, 0]
    assert ((k_with - k_without).pow(2).sum().sqrt() / k_with.pow(2).sum().sqrt()).item() > 0.2
    with pytest.raises(AssertionError, match="group_pos_cache is required for 3D MRoPE"):
        with validating(indexpool_update):
            indexpool_update(
                q_all[:3],
                tk_all[:3],
                kv_all[:3],
                rope_3d[:, :3],
                req_all[:3],
                bt,
                c_without[0],
                c_without[1],
                c_without[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=None,
            )

    rope_offset = kv_all + 25
    with pytest.raises(
        AssertionError, match="group_pos_cache is required when rope_positions differs"
    ):
        with validating(indexpool_update):
            indexpool_update(
                q_all,
                tk_all,
                kv_all,
                rope_offset,
                req_all,
                bt,
                c_without[0],
                c_without[1],
                c_without[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=None,
            )

    n_race = 4096
    bt_race = _make_block_tables([n_race], 128, tpb, seed=21)
    q_race = (
        torch.randn(n_race, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    tk_race = (torch.randn(n_race, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    kv_ord = torch.arange(n_race, dtype=torch.int32, device=DEVICE)
    req_race = torch.zeros(n_race, dtype=torch.int32, device=DEVICE)
    perm_race = torch.cat(
        (
            torch.tensor([3], device=DEVICE),
            torch.arange(4, n_race, device=DEVICE),
            torch.tensor([0, 1, 2], device=DEVICE),
        )
    )
    c_ooo = _alloc_update_caches(128, tpb, use_group_pos_cache=True, coalesced_view=False, g=g)
    c_ooo[0].fill_(5.0)
    c_ord = _clone_caches(*c_ooo)
    indexpool_update(
        q_race[perm_race],
        tk_race[perm_race],
        kv_ord[perm_race],
        kv_ord[perm_race],
        req_race,
        bt_race,
        c_ooo[0],
        c_ooo[1],
        c_ooo[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_ooo[3],
    )
    indexpool_update.reference(
        q_race,
        tk_race,
        kv_ord,
        kv_ord,
        req_race,
        bt_race,
        c_ord[0],
        c_ord[1],
        c_ord[2],
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
        group_pos_cache=c_ord[3],
    )
    slot_r0 = int(bt_race[0, 0].item())
    k_ooo = c_ooo[1][slot_r0, 0].float() * c_ooo[2][slot_r0, 0]
    k_ord = c_ord[1][slot_r0, 0].float() * c_ord[2][slot_r0, 0]
    assert ((k_ooo - k_ord).pow(2).sum().sqrt() / k_ord.pow(2).sum().sqrt()).item() > 0.1
    with pytest.raises(AssertionError, match="consecutive preceding rows"):
        with validating(indexpool_update):
            indexpool_update(
                q_race[perm_race],
                tk_race[perm_race],
                kv_ord[perm_race],
                kv_ord[perm_race],
                req_race,
                bt_race,
                c_ooo[0],
                c_ooo[1],
                c_ooo[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=c_ooo[3],
            )

    kv_dup = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=DEVICE)
    with pytest.raises(AssertionError, match="same physical raw_key_cache slot"):
        with validating(indexpool_update):
            indexpool_update(
                q_all,
                tk_all,
                kv_dup,
                kv_dup,
                req_all,
                bt,
                c_with[0],
                c_with[1],
                c_with[2],
                w_val,
                w_gate,
                ape,
                k_norm_w,
                inv_freq,
                group_pos_cache=c_with[3],
            )


def test_indexpool_update_int64_pointer_offset_past_2_31():
    """Verify int64 page/element addressing past 2^31 bf16 elements (262,145 pages x 8,192 elems)."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2031)
    tpb = 64
    num_pages = (1 << 31) // (tpb * INDEX_HEAD_DIM) + 1
    high_slot = num_pages - 1
    assert high_slot * tpb * INDEX_HEAD_DIM == (1 << 31)

    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)
    raw_c = torch.zeros(num_pages, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    grpk_c = torch.zeros(
        num_pages, tpb // 4, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
    )
    grps_c = torch.zeros(num_pages, tpb // 4, dtype=torch.float32, device=DEVICE)
    grpp_c = torch.zeros(num_pages, tpb // 4, 3, dtype=torch.int32, device=DEVICE)
    try:
        bt = torch.tensor([[high_slot]], dtype=torch.int32, device=DEVICE)
        q = (torch.randn(4, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
            torch.bfloat16
        )
        tk = (torch.randn(4, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        kv_pos = torch.arange(4, dtype=torch.int32, device=DEVICE)
        req_ids = torch.zeros(4, dtype=torch.int32, device=DEVICE)
        rope_3d = _make_3d_rope_positions(kv_pos, req_ids)

        q_got = indexpool_update(
            q,
            tk,
            kv_pos,
            rope_3d,
            req_ids,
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

        raw_r = torch.zeros(1, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
        grpk_r = torch.zeros(1, tpb // 4, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
        grps_r = torch.zeros(1, tpb // 4, dtype=torch.float32, device=DEVICE)
        grpp_r = torch.zeros(1, tpb // 4, 3, dtype=torch.int32, device=DEVICE)
        bt_r = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
        q_ref = indexpool_update.reference(
            q,
            tk,
            kv_pos,
            rope_3d,
            req_ids,
            bt_r,
            raw_r,
            grpk_r,
            grps_r,
            w_val,
            w_gate,
            ape,
            k_norm_w,
            inv_freq,
            group_pos_cache=grpp_r,
        )

        assert bool((raw_c[0] == 0).all())
        assert bool((grps_c[0] == 0).all())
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


# ---------------------------------------------------------------------------
# 2. indexpool_select helpers & tests
# ---------------------------------------------------------------------------


def _alloc_select_caches(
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
    raw_k = (
        torch.randn(num_pages, gpp, INDEX_HEAD_DIM, generator=g, device=DEVICE, dtype=torch.float32)
        * 0.5
    )
    amax = raw_k.abs().amax(dim=-1)
    scales_src = amax / _E4M3_MAX
    inv_s = torch.where(amax > 0.0, _E4M3_MAX / amax, torch.zeros_like(amax))
    keys_src = (raw_k * inv_s[..., None]).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)

    if strided_scale:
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

    assert idx_got.dtype == torch.int32 and len_got.dtype == torch.int32
    assert idx_got.shape == idx_ref.shape and len_got.shape == len_ref.shape
    assert torch.equal(len_got, len_ref), (
        f"lengths mismatch: max diff {(len_got - len_ref).abs().max().item()}"
    )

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

    if bool((~active).any()):
        assert bool((len_got[~active] == 0).all())
        assert bool((idx_got[~active] == -1).all())

    own_g = kv_pos_l // INDEX_COMPRESS_RATIO
    fast = active & (own_g <= INDEX_PRIOR_GROUPS)
    if bool(fast.any()):
        assert torch.equal(idx_got[fast], idx_ref[fast]), "fast-path (pos < 2048) mismatch"

    sparse_rows = torch.nonzero(active & (own_g > INDEX_PRIOR_GROUPS), as_tuple=False).flatten()
    if sparse_rows.numel() == 0:
        return

    assert torch.equal(idx_got[sparse_rows, 2044:], idx_ref[sparse_rows, 2044:]), (
        "own-group suffix mismatch on sparse rows"
    )

    if require_exact:
        assert torch.equal(idx_got[sparse_rows], idx_ref[sparse_rows]), (
            "expected bit-exact match on discrete/tie cell"
        )
        return

    row_eq = (idx_got[sparse_rows] == idx_ref[sparse_rows]).all(dim=1)
    diff_rows = sparse_rows[~row_eq]
    if diff_rows.numel() == 0:
        return

    for r in diff_rows.tolist():
        got_r = idx_got[r, : int(len_got[r].item())]
        ref_r = idx_ref[r, : int(len_ref[r].item())]
        assert got_r.unique().numel() == got_r.numel(), f"duplicate KV slots in row {r}"

        req_r = int(req_l[r].item())
        og_r = int(own_g[r].item())
        g_all = torch.arange(og_r, dtype=torch.int64, device=idx_got.device)
        kv_slots = kv_block_tables[req_r, g_all // gpp].long()
        first_phys = (base_row + kv_slots * rps + (g_all % gpp) * INDEX_COMPRESS_RATIO).to(
            torch.int32
        )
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


def _hf_select_indices(
    q: torch.Tensor,
    k_groups: torch.Tensor,
    head_weights: torch.Tensor,
    group_size: int = INDEX_COMPRESS_RATIO,
    index_topk: int = INDEX_CANDIDATE_TOPK,
) -> torch.Tensor:
    """Direct mirror of HF `HYV4FlashCompressedIndexer.forward` (PR #50903)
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

    prior_budget = (index_topk - group_size) // group_size  # 511
    k = min(prior_budget, scores.shape[-1])
    top_scores, groups = scores.sort(dim=-1, descending=True, stable=True)
    top_scores, groups = top_scores[..., :k], groups[..., :k]
    groups = groups.masked_fill(top_scores == float("-inf"), -1)

    offsets = torch.arange(group_size, device=device)
    prior_indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if prior_indices.shape[-1] < index_topk - group_size:
        prior_indices = F.pad(
            prior_indices, (0, index_topk - group_size - prior_indices.shape[-1]), value=-1
        )

    own_tokens = own_group * group_size + offsets
    own_tokens = own_tokens.masked_fill(own_tokens >= query_counts, -1)
    return torch.cat((prior_indices, own_tokens), dim=-1).to(torch.int32)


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
    grp_k, grp_s, storage = _alloc_select_caches(
        slots, tpb, coalesced_view=coalesced_idx, strided_scale=strided_scale, g=g
    )
    storage_before = None if storage is None else storage[:, 0].clone()

    require_exact = False
    if mode == "decode":
        positions = list(spec["positions"])
        req_total = [p + 1 for p in positions]
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
        kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
        req_ids = torch.arange(len(positions), dtype=torch.int32, device=DEVICE)
        num_tokens = len(positions)
    elif mode == "decode_batch_64":
        reqs = spec["requests"]
        active_reqs = spec["active_requests"]
        pos_list, req_list, req_total = [], [], []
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
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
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
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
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
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
        pos_list, req_list = [], []
        for i, (c, n) in enumerate(chunks):
            pos_list.extend(range(c, c + n))
            req_list.extend([i] * n)
        kv_pos = torch.tensor(pos_list, dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor(req_list, dtype=torch.int32, device=DEVICE)
        num_tokens = len(pos_list)
    elif mode == "ties_and_long":
        require_exact = True
        positions = list(spec["positions"])
        req_total = [p + 1 for p in positions]
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
        kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
        req_ids = torch.arange(len(positions), dtype=torch.int32, device=DEVICE)
        num_tokens = len(positions)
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
        bt = _make_block_tables(req_total, slots, tpb, seed, fill_value=-1, min_pages=1)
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
        grp_s[:, ::5] = 0.0
    else:
        raise ValueError(f"Unknown cell mode: {mode}")

    if mode == "ties_and_long":
        q = torch.randint(
            -1, 2, (num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM), generator=g, device=DEVICE
        ).to(torch.bfloat16)
        head_w = torch.randint(
            -2, 3, (num_tokens, INDEX_N_HEADS), generator=g, device=DEVICE
        ).to(w_dtype)
        head_w[1] = -torch.abs(head_w[1]) - 1
        weight_scale = 1.0
    else:
        q = (
            torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
        ).to(torch.bfloat16)
        head_w = (torch.randn(num_tokens, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(
            w_dtype
        )
        weight_scale = DEFAULT_WEIGHT_SCALE

    kv_bt = (
        _make_block_tables(req_total, slots, tpb, seed + 17, fill_value=-1, min_pages=1)
        if separate_kv_bt
        else None
    )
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


def test_indexpool_select_matches_hf_compressed_indexer_exact_and_chained():
    """Verify exact parity with HF `HYV4FlashCompressedIndexer` (PR #50903) both directly on
    dequantized group keys (5120 tokens) and chained end-to-end with `IndexpoolUpdate`.
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(50903)
    tpb = 64
    gpp = tpb // INDEX_COMPRESS_RATIO

    seq_len = 5120
    slots = 128
    grp_k, grp_s, _ = _alloc_select_caches(slots, tpb, coalesced_view=True, g=g)
    bt = _make_block_tables([seq_len], slots, tpb, seed=77, fill_value=-1, min_pages=1)
    q = (
        torch.randn(seq_len, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    head_w = (torch.randn(seq_len, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    kv_pos = torch.arange(seq_len, dtype=torch.int32, device=DEVICE)
    req_ids = torch.zeros(seq_len, dtype=torch.int32, device=DEVICE)

    n_groups = seq_len // INDEX_COMPRESS_RATIO
    g_all = torch.arange(n_groups, dtype=torch.int64, device=DEVICE)
    k_logical = (
        grp_k[bt[0, g_all // gpp].long(), g_all % gpp].float()
        * grp_s[bt[0, g_all // gpp].long(), g_all % gpp][:, None]
    )

    hf_logical = _hf_select_indices(q, k_logical, head_w)
    with validating(indexpool_select):
        got_phys, got_len = indexpool_select(q, head_w, kv_pos, req_ids, bt, grp_k, grp_s)

    all_pos = torch.arange(seq_len, dtype=torch.int64, device=DEVICE)
    logical_to_phys = (bt[0, all_pos // tpb].long() * tpb + (all_pos % tpb)).to(torch.int32)
    hf_phys = torch.where(hf_logical >= 0, logical_to_phys[hf_logical.clamp_min(0).long()], -1)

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

    # Part B: Full chained IndexpoolUpdate -> IndexpoolSelect vs HF HYV4FlashCompressedIndexer.
    seq_b = 2560
    bt_b = _make_block_tables([seq_b], 64, tpb, seed=88, fill_value=-1, min_pages=1)
    raw_c = torch.zeros(64, tpb, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    grpk_b = torch.zeros(64, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    grps_b = torch.zeros(64, gpp, dtype=torch.float32, device=DEVICE)
    w_val, w_gate, ape, k_norm_w, inv_freq = _make_update_weights(g)

    q_raw = (
        torch.randn(seq_b, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    tk_raw = (torch.randn(seq_b, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    w_b = (torch.randn(seq_b, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    kv_b = torch.arange(seq_b, dtype=torch.int32, device=DEVICE)
    req_b = torch.zeros(seq_b, dtype=torch.int32, device=DEVICE)

    q_rot = indexpool_update(
        q_raw,
        tk_raw,
        kv_b,
        kv_b,
        req_b,
        bt_b,
        raw_c,
        grpk_b,
        grps_b,
        w_val,
        w_gate,
        ape,
        k_norm_w,
        inv_freq,
    )
    sel_phys, _ = indexpool_select(q_rot, w_b, kv_b, req_b, bt_b, grpk_b, grps_b)

    n_gb = seq_b // INDEX_COMPRESS_RATIO
    grouped = tk_raw.view(n_gb, INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM).float()
    with true_fp32_matmul():
        pooled = (
            F.linear(grouped, w_val) * (F.linear(grouped, w_gate) + ape[None]).softmax(dim=1)
        ).sum(dim=1)
    k_normed = (
        k_norm_w * pooled * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + INDEX_RMS_NORM_EPS)
    ).to(torch.bfloat16)
    starts = torch.arange(0, seq_b, INDEX_COMPRESS_RATIO, device=DEVICE).float()
    ang = starts[:, None] * inv_freq[None, :]
    cos_i = ang.cos().repeat_interleave(2, dim=-1)
    sin_i = ang.sin().repeat_interleave(2, dim=-1)
    kp, kr = k_normed.split([INDEX_NOPE_DIM, INDEX_ROPE_DIM], dim=-1)
    kr_rot = torch.stack((-kr[..., 1::2], kr[..., 0::2]), dim=-1).flatten(-2)
    k_hf = torch.cat((kp, (kr.float() * cos_i + kr_rot.float() * sin_i).to(torch.bfloat16)), dim=-1)

    hf_b = _hf_select_indices(q_rot, k_hf, w_b)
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
    s_shift = s_hf - s_hf.min()
    capture_ratio = float(
        s_shift[got_g_b].sum().item() / s_shift[hf_g_b].sum().clamp_min(1e-9).item()
    )
    overlap_b = len(set(got_g_b) & set(hf_g_b)) / INDEX_PRIOR_GROUPS
    assert capture_ratio >= 0.998, f"chained FP8 vs HF score capture {capture_ratio:.5f} < 0.998"
    assert overlap_b >= 0.95, f"chained FP8 vs HF group overlap {overlap_b:.4f} < 0.95"


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_kv", "fp8_kv"])
def test_indexpool_select_chains_with_flashinfer_sparse_mla(kv_dtype):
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
    bt = _make_block_tables(
        [p + 1 for p in positions], slots, tpb, seed=123, fill_value=-1, min_pages=1
    )
    grp_k, grp_s, _ = _alloc_select_caches(slots, tpb, coalesced_view=True, g=g)

    q_idx = (
        torch.randn(num_tokens, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
    ).to(torch.bfloat16)
    head_w = (torch.randn(num_tokens, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    kv_pos = torch.tensor(positions, dtype=torch.int32, device=DEVICE)
    req_ids = torch.arange(num_tokens, dtype=torch.int32, device=DEVICE)

    with validating(indexpool_select, flashinfer_sparse_mla):
        sel_indices, sel_lengths = indexpool_select(q_idx, head_w, kv_pos, req_ids, bt, grp_k, grp_s)

        heads = 8
        q_mla = (
            torch.randn(num_tokens, heads, KV_HEAD_DIM, generator=g, device=DEVICE) * 0.5
        ).to(kv_dtype)
        kv_cache = (
            torch.randn(slots, 1, tpb, KV_HEAD_DIM, generator=g, device=DEVICE) * 0.5
        ).to(kv_dtype)
        sinks = torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 0.25
        sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
        counter = torch.zeros(
            counter_bytes(num_tokens, heads, sm_count), dtype=torch.uint8, device=DEVICE
        )

        out, lse = flashinfer_sparse_mla(
            q_mla,
            kv_cache,
            sel_indices,
            sel_lengths,
            workspace,
            counter,
            DEFAULT_SOFTMAX_SCALE,
            1.0,
            sinks=sinks,
            return_lse=True,
        )

    ref_out, ref_lse = flashinfer_sparse_mla.reference(
        q_mla,
        kv_cache,
        sel_indices,
        sel_lengths,
        workspace,
        counter,
        DEFAULT_SOFTMAX_SCALE,
        1.0,
        sinks=sinks,
        return_lse=True,
    )
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos >= (0.999 if kv_dtype == torch.bfloat16 else 0.995), f"chained MLA cos {cos:.6f}"
    torch.testing.assert_close(lse, ref_lse, rtol=1e-4, atol=1e-4)


def test_indexpool_select_negative_controls_detect_wrong_variants():
    """Verify our checks separate correct selection from wrong variants: missing ReLU,
    including own_group in prior candidates, ignoring group scales, and wrong weight sign.
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2027)
    tpb, slots, pos = 64, 128, 4099  # 1024 prior groups -> select 511
    gpp = tpb // INDEX_COMPRESS_RATIO
    bt = _make_block_tables([pos + 1], slots, tpb, seed=55, fill_value=-1, min_pages=1)
    grp_k, grp_s, _ = _alloc_select_caches(slots, tpb, coalesced_view=False, g=g)
    grp_s.mul_(torch.exp(torch.randn(slots, gpp, generator=g, device=DEVICE) * 1.2))

    q = (torch.randn(1, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    head_w = (torch.randn(1, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.float32)
    kv_pos = torch.tensor([pos], dtype=torch.int32, device=DEVICE)
    req_ids = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    idx_good, _ = indexpool_select(q, head_w, kv_pos, req_ids, bt, grp_k, grp_s)
    good_set = set(idx_good[0, :2044:4].tolist())

    og = pos // INDEX_COMPRESS_RATIO
    g_all = torch.arange(og, dtype=torch.int64, device=DEVICE)
    k_fp8 = grp_k[bt[0, g_all // gpp].long(), g_all % gpp].float()
    s_g = grp_s[bt[0, g_all // gpp].long(), g_all % gpp]
    first_phys = (bt[0, g_all // gpp].long() * tpb + (g_all % gpp) * INDEX_COMPRESS_RATIO).to(
        torch.int32
    )

    def _top511_phys_set(scores_1d: torch.Tensor) -> set[int]:
        top_g = scores_1d.topk(INDEX_PRIOR_GROUPS).indices
        return set(first_phys[top_g].tolist())

    with true_fp32_matmul():
        dots_scaled = torch.einsum("hd,gd->hg", q[0].float(), k_fp8 * s_g[:, None])
        dots_unscaled = torch.einsum("hd,gd->hg", q[0].float(), k_fp8)
    w_s = head_w[0].float() * DEFAULT_WEIGHT_SCALE

    no_relu_set = _top511_phys_set((dots_scaled * w_s[:, None]).sum(dim=0))
    assert len(no_relu_set & good_set) / INDEX_PRIOR_GROUPS < 0.85

    head_w_pos = head_w.abs() + 0.25
    idx_pos_good, _ = indexpool_select(q, head_w_pos, kv_pos, req_ids, bt, grp_k, grp_s)
    pos_good_set = set(idx_pos_good[0, :2044:4].tolist())
    w_pos_s = head_w_pos[0].float() * DEFAULT_WEIGHT_SCALE
    no_scale_set = _top511_phys_set((F.relu(dots_unscaled) * w_pos_s[:, None]).sum(dim=0))
    assert len(no_scale_set & pos_good_set) / INDEX_PRIOR_GROUPS < 0.75

    neg_w_set = _top511_phys_set((F.relu(dots_scaled) * (-w_s[:, None])).sum(dim=0))
    assert len(neg_w_set & good_set) / INDEX_PRIOR_GROUPS < 0.25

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
def test_indexpool_select_cuda_graph_capture_and_replay(
    rows: int, width: int, active_reqs: int, slots: int, separate_kv: bool
):
    """Verify single-launch CUDA-graph capture and 2-step replay on SM_103."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(888 + rows)
    tpb = 64
    reqs = rows // width
    cached_lens = [1900 + ((i * 199) % 3180) for i in range(reqs)]
    req_total = [c + width * 3 for c in cached_lens]
    bt = _make_block_tables(req_total, slots, tpb, seed=rows, fill_value=-1, min_pages=1)
    kv_bt = (
        _make_block_tables(req_total, slots, tpb, seed=rows + 99, fill_value=-1, min_pages=1)
        if separate_kv
        else None
    )
    grp_k, grp_s, _ = _alloc_select_caches(slots, tpb, coalesced_view=True, g=g)
    base_row = tpb if separate_kv else 0
    rps = 2 * tpb if separate_kv else None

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
        q_buf.copy_(
            (
                torch.randn(rows, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5
            ).to(torch.bfloat16)
        )
        w_buf.copy_(
            (torch.randn(rows, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
        )

    _fill_step(0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        indexpool_select(
            q_buf,
            w_buf,
            kv_buf,
            req_buf,
            bt,
            grp_k,
            grp_s,
            kv_block_tables=kv_bt,
            base_row=base_row,
            rows_per_slot=rps,
            out_indices=out_idx,
            out_lengths=out_len,
        )
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indexpool_select(
            q_buf,
            w_buf,
            kv_buf,
            req_buf,
            bt,
            grp_k,
            grp_s,
            kv_block_tables=kv_bt,
            base_row=base_row,
            rows_per_slot=rps,
            out_indices=out_idx,
            out_lengths=out_len,
        )

    for step_idx in range(2):
        _fill_step(step_idx * width)
        out_idx.fill_(77)
        out_len.fill_(77)
        graph.replay()
        torch.cuda.synchronize()
        ref_idx, ref_len = indexpool_select.reference(
            q_buf,
            w_buf,
            kv_buf,
            req_buf,
            bt,
            grp_k,
            grp_s,
            kv_block_tables=kv_bt,
            base_row=base_row,
            rows_per_slot=rps,
        )
        _assert_select_matches(
            out_idx,
            out_len,
            ref_idx,
            ref_len,
            q_buf,
            w_buf,
            kv_buf,
            req_buf,
            bt,
            bt if kv_bt is None else kv_bt,
            grp_k,
            grp_s,
            tpb,
            base_row=base_row,
            rows_per_slot=rps,
        )


def test_indexpool_select_is_valid_guards_silent_failures():
    """Demonstrate each silent failure unguarded, then verify `validating(indexpool_select)` refuses it."""
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(919)
    tpb, slots = 64, 128
    grp_k, grp_s, _ = _alloc_select_caches(slots, tpb, coalesced_view=False, g=g)
    bt = _make_block_tables([256, 256], slots, tpb, seed=31, fill_value=-1, min_pages=1)
    q = (torch.randn(1, INDEX_N_HEADS, INDEX_HEAD_DIM, generator=g, device=DEVICE) * 0.5).to(
        torch.bfloat16
    )
    w = (torch.randn(1, INDEX_N_HEADS, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    req0 = torch.tensor([0], dtype=torch.int32, device=DEVICE)

    bt_bad_neg = bt.clone()
    bt_bad_neg[0, 1] = -1
    kv_pos_100 = torch.tensor([100], dtype=torch.int32, device=DEVICE)
    bad_idx, bad_len = indexpool_select(q, w, kv_pos_100, req0, bt_bad_neg, grp_k, grp_s)
    assert int(bad_len[0].item()) == 101
    assert int(bad_idx[0, 64].item()) == -1
    with pytest.raises(AssertionError, match="unmapped negative KV page"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_100, req0, bt_bad_neg, grp_k, grp_s)

    kv_pos_oob = torch.tensor([bt.shape[1] * tpb], dtype=torch.int32, device=DEVICE)
    oob_idx, _ = indexpool_select(q, w, kv_pos_oob, req0, bt, grp_k, grp_s)
    assert int(oob_idx[0, bt.shape[1] * tpb].item()) == int(bt[1, 0].item()) * tpb
    with pytest.raises(AssertionError, match="exceeds kv_block_tables capacity"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_oob, req0, bt, grp_k, grp_s)

    bt_overflow = torch.tensor([[1 << 25]], dtype=torch.int32, device=DEVICE)
    kv_pos_0 = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    wrap_idx, _ = indexpool_select(q, w, kv_pos_0, req0, bt_overflow, grp_k, grp_s)
    assert int(wrap_idx[0, 0].item()) < 0
    with pytest.raises(AssertionError, match="overflows int32"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_0, req0, bt_overflow, grp_k, grp_s)

    q_fp32 = q.float()
    with pytest.raises(AssertionError, match="q must be BF16"):
        with validating(indexpool_select):
            indexpool_select(q_fp32, w, kv_pos_0, req0, bt, grp_k, grp_s)

    bt_sparse = _make_block_tables([2200], slots, tpb, seed=44, fill_value=-1, min_pages=1)
    bt_sparse_bad = bt_sparse.clone()
    bt_sparse_bad[0, 5] = slots + 10
    kv_pos_sparse = torch.tensor([2199], dtype=torch.int32, device=DEVICE)
    with pytest.raises(AssertionError, match="slot out of"):
        with validating(indexpool_select):
            indexpool_select(q, w, kv_pos_sparse, req0, bt_sparse_bad, grp_k, grp_s)

    q_empty = torch.empty((0, INDEX_N_HEADS, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
    w_empty = torch.empty((0, INDEX_N_HEADS), dtype=torch.bfloat16, device=DEVICE)
    i_empty = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    with validating(indexpool_select):
        e_idx, e_len = indexpool_select(q_empty, w_empty, i_empty, i_empty, bt, grp_k, grp_s)
    assert e_idx.shape == (0, INDEX_CANDIDATE_TOPK) and e_idx.dtype == torch.int32
    assert e_len.shape == (0,) and e_len.dtype == torch.int32


def test_indexpool_select_int64_pointer_offset_past_2_31():
    """Verify int64 addressing past 2^31 FP8 elements in `group_key_cache`
    (1,048,577 pages x 16 groups x 128 dims = 2.15 GiB; high_slot starts at offset 2^31).
    """
    assert torch.cuda.is_available()
    g = torch.Generator(device=DEVICE).manual_seed(2031)
    tpb = 64
    gpp = tpb // INDEX_COMPRESS_RATIO  # 16
    num_pages = (1 << 31) // (gpp * INDEX_HEAD_DIM) + 1
    high_slot = num_pages - 1
    assert high_slot * gpp * INDEX_HEAD_DIM == (1 << 31)

    grp_k = torch.zeros(num_pages, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE)
    grp_s = torch.zeros(num_pages, gpp, dtype=torch.float32, device=DEVICE)
    try:
        n_pages_req = 33
        idx_bt = torch.arange(1, n_pages_req + 1, dtype=torch.int32, device=DEVICE).unsqueeze(0)
        idx_bt[0, 32] = high_slot
        kv_bt = torch.arange(1, n_pages_req + 1, dtype=torch.int32, device=DEVICE).unsqueeze(0)

        small_k = torch.randint(
            -1, 2, (n_pages_req, gpp, INDEX_HEAD_DIM), generator=g, device=DEVICE
        ).to(torch.float8_e4m3fn)
        small_s = torch.full((n_pages_req, gpp), 0.25, dtype=torch.float32, device=DEVICE)
        grp_k[1:n_pages_req] = small_k[: n_pages_req - 1]
        grp_s[1:n_pages_req] = small_s[: n_pages_req - 1]

        q = torch.ones(1, INDEX_N_HEADS, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
        w = torch.ones(1, INDEX_N_HEADS, dtype=torch.float32, device=DEVICE)
        grp_k[high_slot] = torch.full(
            (gpp, INDEX_HEAD_DIM), 4.0, dtype=torch.float8_e4m3fn, device=DEVICE
        )
        grp_s[high_slot] = torch.full((gpp,), 10.0, dtype=torch.float32, device=DEVICE)

        kv_pos = torch.tensor([2111], dtype=torch.int32, device=DEVICE)
        req_ids = torch.tensor([0], dtype=torch.int32, device=DEVICE)

        idx_got, len_got = indexpool_select(
            q, w, kv_pos, req_ids, idx_bt, grp_k, grp_s, kv_block_tables=kv_bt
        )

        small_grp_k = torch.zeros(
            n_pages_req + 1, gpp, INDEX_HEAD_DIM, dtype=torch.float8_e4m3fn, device=DEVICE
        )
        small_grp_s = torch.zeros(n_pages_req + 1, gpp, dtype=torch.float32, device=DEVICE)
        small_grp_k[1:n_pages_req] = small_k[: n_pages_req - 1]
        small_grp_s[1:n_pages_req] = small_s[: n_pages_req - 1]
        small_grp_k[n_pages_req] = grp_k[high_slot]
        small_grp_s[n_pages_req] = grp_s[high_slot]
        idx_bt_mirror = torch.arange(
            1, n_pages_req + 1, dtype=torch.int32, device=DEVICE
        ).unsqueeze(0)
        idx_ref, len_ref = indexpool_select.reference(
            q, w, kv_pos, req_ids, idx_bt_mirror, small_grp_k, small_grp_s, kv_block_tables=kv_bt
        )

        assert torch.equal(len_got, len_ref)
        assert torch.equal(idx_got, idx_ref)
        high_kv_slot = int(kv_bt[0, 32].item())
        expected_high_tokens = set(range(high_kv_slot * tpb, high_kv_slot * tpb + 15 * 4))
        assert expected_high_tokens.issubset(set(idx_got[0, :2044].tolist()))
    finally:
        del grp_k, grp_s
        gc.collect()
        torch.cuda.empty_cache()
