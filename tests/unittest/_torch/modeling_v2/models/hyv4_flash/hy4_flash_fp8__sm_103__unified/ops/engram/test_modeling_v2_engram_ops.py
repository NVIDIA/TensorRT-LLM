# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local Engram ops:
- ``ops/engram/engram_hash_lookback`` (``engram_hash_lookback``, ``engram_history_commit``)
- ``ops/engram/engram_uva_gather_norm``
- ``ops/engram/engram_gated_combine``
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from cuda.bindings import runtime as cudart

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_gated_combine import (  # noqa: E501
    DEFAULT_EPS as COMBINE_DEFAULT_EPS,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_gated_combine import (  # noqa: E501
    HC_MULT,
    HIDDEN_SIZE,
    MAX_HIDDEN_SIZE,
    engram_gated_combine,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_hash_lookback import (  # noqa: E501
    ENGRAM_LAYER_HEAD_VOCAB_SIZES,
    ENGRAM_LAYER_IDS,
    ENGRAM_SEED,
    IMAGE_TOKEN_ID,
    LOOKUP_TABLE_SIZE,
    MAX_NGRAM_SIZE,
    PAD_ID,
    VIDEO_TOKEN_ID,
    VOCAB_SIZE,
    compute_head_offsets,
    draw_hash_multipliers,
    engram_hash_lookback,
    engram_history_commit,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_uva_gather_norm import (  # noqa: E501
    DEFAULT_EPS as GATHER_DEFAULT_EPS,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_uva_gather_norm import (  # noqa: E501
    HEAD_DIM,
    LOCAL_HEADS_CHOICES,
    engram_uva_gather_norm,
    quantize_engram_rows_fp8,
)
from tensorrt_llm._utils import CUASSERT

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

# Checkpoint compressed vocabulary cardinality (max(lookup_table) + 1 = 92620).
_COMPRESSED_VOCAB = 92620


def _device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA device required for ModelingV2 op certification"
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# 1. engram_hash_lookback & engram_history_commit helpers & tests
# ---------------------------------------------------------------------------


def _make_lookup_and_params(device: torch.device, seed: int = 12345):
    """Build checkpoint-shaped lookup_table (120818 int32), exact multipliers, primes, offsets."""
    gen = torch.Generator(device=device).manual_seed(seed)
    lookup_table = torch.randint(
        0, _COMPRESSED_VOCAB, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    lookup_table[-1] = _COMPRESSED_VOCAB - 1
    lookup_table[PAD_ID] = 91804
    lookup_table[IMAGE_TOKEN_ID] = 91922
    lookup_table[VIDEO_TOKEN_ID] = 91926
    mults = draw_hash_multipliers(
        _COMPRESSED_VOCAB, ENGRAM_LAYER_IDS, MAX_NGRAM_SIZE, ENGRAM_SEED
    ).to(device)
    primes = torch.tensor(ENGRAM_LAYER_HEAD_VOCAB_SIZES, dtype=torch.int64, device=device)
    offsets = compute_head_offsets(primes)
    return lookup_table, mults, primes, offsets


def _hf_hash_ground_truth(
    seq_ids: torch.Tensor,
    lookup_table: torch.Tensor,
    mults: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of HF `HYV4FlashModel.build_ple_inputs` + `HYV4FlashEngramLayer.hash_ngrams`."""
    t = seq_ids.shape[0]
    ids_2d = seq_ids.to(torch.int64).unsqueeze(0)
    doc_pos = torch.arange(t, device=seq_ids.device, dtype=torch.int64).unsqueeze(0)

    shifted = [ids_2d]
    for offset in range(1, MAX_NGRAM_SIZE):
        previous = F.pad(ids_2d, (offset, 0), value=PAD_ID)[:, :t]
        shifted.append(torch.where(doc_pos < offset, PAD_ID, previous))
    ple_input_ids = torch.stack(shifted, dim=-1)

    ple_mask = (
        (ids_2d != IMAGE_TOKEN_ID) & (ids_2d != VIDEO_TOKEN_ID) & (ids_2d != PAD_ID)
    ).squeeze(0)

    table_size = lookup_table.shape[0]
    safe = ple_input_ids.clamp(0, table_size - 1)
    compressed = lookup_table[safe]
    compressed = torch.where(
        (ple_input_ids >= 0) & (ple_input_ids < table_size), compressed, lookup_table[PAD_ID]
    )
    per_layer = []
    for layer_idx in range(mults.shape[0]):
        mixed = compressed.to(torch.int64) * mults[layer_idx]
        order_hashes = []
        for order in range(2, MAX_NGRAM_SIZE + 1):
            mix = mixed[..., 0]
            for off in range(1, order):
                mix = torch.bitwise_xor(mix, mixed[..., off])
            moduli = primes[layer_idx, order - 2]
            order_hashes.append(mix.unsqueeze(-1) % moduli)
        layer_h = torch.cat(order_hashes, dim=-1).squeeze(0)
        if offsets is not None:
            layer_h = layer_h + offsets[layer_idx]
        per_layer.append(layer_h)
    hash_ids = torch.stack(per_layer, dim=1)
    hash_ids = hash_ids.masked_fill(~ple_mask[:, None, None], -1)
    return hash_ids, ple_mask


def _build_hash_cell_inputs(spec: dict, seed_base: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed_base)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=seed_base + 1)
    pool_slots = spec["pool_slots"]
    ring = spec["ring"]
    dummy_count = spec.get("dummy", 0)

    if "lengths" in spec:
        lengths = spec["lengths"]
        starts = spec["starts"]
        reqs = len(lengths)
    else:
        reqs = spec["reqs"]
        per = spec["per"]
        lengths = (per,) * reqs
        start0 = spec["start"]
        starts = tuple(start0 + (0 if start0 == 0 else 7 * i) for i in range(reqs))

    n = sum(lengths)
    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32
    )
    if spec.get("include_specials") and n >= 12:
        input_ids[0::11] = PAD_ID
        input_ids[1::11] = IMAGE_TOKEN_ID
        input_ids[2::11] = VIDEO_TOKEN_ID
    if spec.get("include_oob") and n >= 16:
        input_ids[3::13] = LOOKUP_TABLE_SIZE
        input_ids[4::13] = VOCAB_SIZE - 1
        input_ids[5::13] = -1
    if spec.get("multimodal_spans") and n >= 64:
        input_ids[10:90] = IMAGE_TOKEN_ID
        input_ids[120:180] = VIDEO_TOKEN_ID
        input_ids[n // 2 + 5 : n // 2 + 100] = IMAGE_TOKEN_ID
        input_ids[n // 2 + 100] = PAD_ID

    pos_parts = [
        torch.arange(length, device=device, dtype=torch.int32) + start
        for start, length in zip(starts, lengths)
    ]
    positions = torch.cat(pos_parts, dim=0)
    tok_req = torch.repeat_interleave(
        torch.arange(reqs, device=device, dtype=torch.int32),
        torch.tensor(lengths, device=device, dtype=torch.int64),
    )

    req_capacity = max(reqs, 64)
    req_slot = torch.full((req_capacity,), pool_slots, dtype=torch.int32, device=device)
    live = reqs - dummy_count
    perm = torch.randperm(pool_slots, generator=gen, device=device)[:live].to(torch.int32)
    req_slot[:live] = perm

    hist = torch.randint(
        0, _COMPRESSED_VOCAB, (pool_slots + 1, ring), generator=gen, device=device, dtype=torch.int32
    )

    commit_end_pos = None
    if spec.get("commit_accept_lens"):
        commit_end_pos = torch.zeros((req_capacity,), dtype=torch.int32, device=device)
        for i in range(reqs):
            acc = i % 8 if i % 8 <= 6 else 1000
            commit_end_pos[i] = starts[i] + acc

    head_offsets = offsets if spec.get("use_offsets", False) else None
    update_history = spec.get("update_history", True)
    return (
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        PAD_ID,
        IMAGE_TOKEN_ID,
        VIDEO_TOKEN_ID,
        head_offsets,
        update_history,
        commit_end_pos,
        pool_slots,
    )


@pytest.mark.parametrize("layer_major", [False, True], ids=["token-major", "layer-major"])
@pytest.mark.parametrize(
    "cell", engram_hash_lookback.CELLS, ids=[c.why[:56] for c in engram_hash_lookback.CELLS]
)
def test_engram_hash_lookback_cells(cell, layer_major, certifying):  # noqa: F811
    device = _device()
    certifying(engram_hash_lookback)
    (
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        pad_id,
        image_token_id,
        video_token_id,
        head_offsets,
        update_history,
        commit_end_pos,
        pool_slots,
    ) = _build_hash_cell_inputs(cell.spec, cell.seed_base(), device)

    hist_before = hist.clone()
    hist_ref = hist.clone()

    ref_hash, ref_mask = engram_hash_lookback.reference(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist_ref,
        mults,
        primes,
        pad_id=pad_id,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        head_offsets=head_offsets,
        layer_major=layer_major,
        update_history=update_history,
        commit_end_pos=commit_end_pos,
    )
    got_hash, got_mask = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        pad_id=pad_id,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        head_offsets=head_offsets,
        layer_major=layer_major,
        update_history=update_history,
        commit_end_pos=commit_end_pos,
    )

    assert got_hash.dtype == torch.int64 and torch.equal(got_hash, ref_hash)
    assert got_mask.dtype == torch.bool and torch.equal(got_mask, ref_mask)
    if layer_major:
        assert all(got_hash[:, layer].is_contiguous() for layer in range(got_hash.shape[1]))
    else:
        assert got_hash.is_contiguous()

    if not update_history:
        assert torch.equal(hist, hist_before)
    else:
        assert torch.equal(hist[:pool_slots], hist_ref[:pool_slots])


@pytest.mark.parametrize(
    "cell", engram_history_commit.CELLS, ids=[c.why[:56] for c in engram_history_commit.CELLS]
)
def test_engram_history_commit_cells(cell, certifying):  # noqa: F811
    device = _device()
    certifying(engram_history_commit)
    spec = cell.spec
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())
    lookup_table, _, _, _ = _make_lookup_and_params(device, seed=cell.seed_base() + 7)
    pool_slots = spec["pool_slots"]
    ring = spec["ring"]
    reqs, per, start0 = spec["reqs"], spec["per"], spec["start"]
    dummy_count = spec.get("dummy", 0)
    n = reqs * per

    input_ids = torch.randint(0, VOCAB_SIZE, (n,), generator=gen, device=device, dtype=torch.int32)
    starts = [start0 + 11 * i for i in range(reqs)]
    positions = torch.cat(
        [torch.arange(per, device=device, dtype=torch.int32) + s for s in starts], dim=0
    )
    tok_req = torch.arange(n, device=device, dtype=torch.int32) // per
    req_slot = torch.full((max(reqs, 64),), pool_slots, dtype=torch.int32, device=device)
    live = reqs - dummy_count
    req_slot[:live] = torch.randperm(pool_slots, generator=gen, device=device)[:live].to(
        torch.int32
    )
    hist = torch.randint(
        0, _COMPRESSED_VOCAB, (pool_slots + 1, ring), generator=gen, device=device, dtype=torch.int32
    )

    commit_end_pos = None
    if not spec.get("full_commit", False):
        commit_end_pos = torch.zeros_like(req_slot)
        if "accept_lens" in spec:
            for i, acc in enumerate(spec["accept_lens"]):
                commit_end_pos[i] = starts[i] + acc
        else:
            for i in range(reqs):
                commit_end_pos[i] = starts[i] + (i % (per + 1))

    hist_ref = hist.clone()
    ref_out = engram_history_commit.reference(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist_ref,
        pad_id=PAD_ID,
        commit_end_pos=commit_end_pos,
    )
    got_out = engram_history_commit(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        pad_id=PAD_ID,
        commit_end_pos=commit_end_pos,
    )
    assert got_out is hist
    assert torch.equal(hist[:pool_slots], ref_out[:pool_slots])


def test_engram_hash_chunked_prefill_and_decode_match_hf_ground_truth():
    """Chunked prefill (1, 2, 3, 512, ...) + decode matches one-shot HF math bit-for-bit."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(2026)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=777)

    total_len = 2055
    seq = torch.randint(
        0, LOOKUP_TABLE_SIZE, (total_len,), generator=gen, device=device, dtype=torch.int32
    )
    seq[0] = PAD_ID
    seq[5] = IMAGE_TOKEN_ID
    seq[6] = IMAGE_TOKEN_ID
    seq[511] = IMAGE_TOKEN_ID
    seq[512] = VIDEO_TOKEN_ID
    seq[513] = 42
    seq[1024] = LOOKUP_TABLE_SIZE + 5
    seq[1025] = VOCAB_SIZE - 1

    hf_hash_local, hf_mask = _hf_hash_ground_truth(seq, lookup_table, mults, primes, offsets=None)
    hf_hash_flat, _ = _hf_hash_ground_truth(seq, lookup_table, mults, primes, offsets=offsets)

    pool_slots = 64
    slot_id = 37
    hist_local = torch.full((pool_slots + 1, 2), -999, dtype=torch.int32, device=device)
    hist_flat = hist_local.clone()
    req_slot = torch.full((8,), pool_slots, dtype=torch.int32, device=device)
    req_slot[0] = slot_id

    chunk_sizes = [1, 1, 2, 3, 505, 512, 512, 512, 1, 1, 1, 1, 1, 1, 1]
    assert sum(chunk_sizes) == total_len

    out_local, out_flat, out_mask = [], [], []
    cursor = 0
    for csz in chunk_sizes:
        ids = seq[cursor : cursor + csz].contiguous()
        pos = torch.arange(cursor, cursor + csz, device=device, dtype=torch.int32)
        tok_req = torch.zeros((csz,), device=device, dtype=torch.int32)
        h_loc, m_loc = engram_hash_lookback(
            ids,
            pos,
            tok_req,
            req_slot,
            lookup_table,
            hist_local,
            mults,
            primes,
            pad_id=PAD_ID,
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
            head_offsets=None,
            layer_major=False,
            update_history=True,
        )
        h_flt, m_flt = engram_hash_lookback(
            ids,
            pos,
            tok_req,
            req_slot,
            lookup_table,
            hist_flat,
            mults,
            primes,
            pad_id=PAD_ID,
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
            head_offsets=offsets,
            layer_major=True,
            update_history=True,
        )
        assert torch.equal(m_loc, m_flt)
        out_local.append(h_loc)
        out_flat.append(h_flt.contiguous())
        out_mask.append(m_loc)
        cursor += csz

    assert torch.equal(torch.cat(out_local, dim=0), hf_hash_local)
    assert torch.equal(torch.cat(out_flat, dim=0), hf_hash_flat)
    assert torch.equal(torch.cat(out_mask, dim=0), hf_mask)


@pytest.mark.parametrize("accept_len", [0, 1, 2, 3, 4, 5, 6])
def test_engram_hash_dflash_verify_read_only_and_partial_accept_matches_hf(accept_len):
    """DFlash 6-row verify leaves committed history untouched; post-accept commit preserves
    exact lookback for every accept_len in 0..6."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(9000 + accept_len)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=555 + accept_len)

    prompt_len = 23
    prompt = torch.randint(
        0, LOOKUP_TABLE_SIZE, (prompt_len,), generator=gen, device=device, dtype=torch.int32
    )
    verify_block = torch.randint(
        0, LOOKUP_TABLE_SIZE, (6,), generator=gen, device=device, dtype=torch.int32
    )
    next_block = torch.randint(
        0, LOOKUP_TABLE_SIZE, (6,), generator=gen, device=device, dtype=torch.int32
    )

    pool_slots = 32
    slot_id = 19
    hist = torch.zeros((pool_slots + 1, 2), dtype=torch.int32, device=device)
    req_slot = torch.full((4,), pool_slots, dtype=torch.int32, device=device)
    req_slot[0] = slot_id

    engram_hash_lookback(
        prompt,
        torch.arange(prompt_len, device=device, dtype=torch.int32),
        torch.zeros((prompt_len,), device=device, dtype=torch.int32),
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        update_history=True,
    )
    hist_after_prompt = hist.clone()

    verify_pos = torch.arange(prompt_len, prompt_len + 6, device=device, dtype=torch.int32)
    verify_req = torch.zeros((6,), device=device, dtype=torch.int32)
    got_verify, got_verify_mask = engram_hash_lookback(
        verify_block,
        verify_pos,
        verify_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=False,
    )
    assert torch.equal(hist, hist_after_prompt)

    hf_verify_all, hf_verify_mask_all = _hf_hash_ground_truth(
        torch.cat([prompt, verify_block]), lookup_table, mults, primes, offsets=offsets
    )
    assert torch.equal(got_verify, hf_verify_all[prompt_len:])
    assert torch.equal(got_verify_mask, hf_verify_mask_all[prompt_len:])

    commit_end = torch.full((4,), prompt_len + accept_len, dtype=torch.int32, device=device)
    engram_history_commit(
        verify_block,
        verify_pos,
        verify_req,
        req_slot,
        lookup_table,
        hist,
        pad_id=PAD_ID,
        commit_end_pos=commit_end,
    )

    accepted_seq = torch.cat([prompt, verify_block[:accept_len]])
    next_start = prompt_len + accept_len
    next_pos = torch.arange(next_start, next_start + 6, device=device, dtype=torch.int32)
    got_next, got_next_mask = engram_hash_lookback(
        next_block,
        next_pos,
        verify_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=False,
    )
    hf_next_all, hf_next_mask_all = _hf_hash_ground_truth(
        torch.cat([accepted_seq, next_block]), lookup_table, mults, primes, offsets=offsets
    )
    assert torch.equal(got_next, hf_next_all[next_start:])
    assert torch.equal(got_next_mask, hf_next_mask_all[next_start:])


def test_engram_hash_cuda_graph_capture_and_replay():
    """Verify CUDA-graph capture & replay of verify lookback + selective commit on fresh inputs."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(4242)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=4242)
    pool_slots, reqs, per = 512, 64, 6
    n = reqs * per

    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32
    )
    positions = torch.cat(
        [torch.arange(per, device=device, dtype=torch.int32) + 200 + 7 * i for i in range(reqs)]
    )
    tok_req = torch.arange(n, device=device, dtype=torch.int32) // per
    req_slot = torch.full((reqs,), pool_slots, dtype=torch.int32, device=device)
    req_slot[:60] = torch.randperm(pool_slots, generator=gen, device=device)[:60].to(torch.int32)
    hist = torch.randint(
        0, _COMPRESSED_VOCAB, (pool_slots + 1, 2), generator=gen, device=device, dtype=torch.int32
    )
    commit_end_pos = torch.tensor(
        [200 + 7 * i + (i % 7) for i in range(reqs)], dtype=torch.int32, device=device
    )

    engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=False,
    )
    engram_history_commit(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist.clone(),
        pad_id=PAD_ID,
        commit_end_pos=commit_end_pos,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_hash, out_mask = engram_hash_lookback(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist,
            mults,
            primes,
            head_offsets=offsets,
            layer_major=True,
            update_history=False,
        )
        engram_history_commit(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist,
            pad_id=PAD_ID,
            commit_end_pos=commit_end_pos,
        )

    new_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32
    )
    new_ids[::17] = IMAGE_TOKEN_ID
    new_ids[1::17] = VIDEO_TOKEN_ID
    new_ids[2::17] = PAD_ID
    new_pos = positions + 13
    new_hist_init = torch.randint(
        0, _COMPRESSED_VOCAB, (pool_slots + 1, 2), generator=gen, device=device, dtype=torch.int32
    )
    new_commit = torch.tensor(
        [213 + 7 * i + ((i + 3) % 7) for i in range(reqs)], dtype=torch.int32, device=device
    )

    input_ids.copy_(new_ids)
    positions.copy_(new_pos)
    hist.copy_(new_hist_init)
    commit_end_pos.copy_(new_commit)
    graph.replay()
    torch.cuda.synchronize()

    ref_hist = new_hist_init.clone()
    ref_hash, ref_mask = engram_hash_lookback.reference(
        new_ids,
        new_pos,
        tok_req,
        req_slot,
        lookup_table,
        ref_hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=False,
    )
    engram_history_commit.reference(
        new_ids,
        new_pos,
        tok_req,
        req_slot,
        lookup_table,
        ref_hist,
        pad_id=PAD_ID,
        commit_end_pos=new_commit,
    )

    assert torch.equal(out_hash, ref_hash)
    assert torch.equal(out_mask, ref_mask)
    assert torch.equal(hist[:pool_slots], ref_hist[:pool_slots])


def test_engram_hash_int64_overflow_and_large_positions():
    """Signed int64 wraparound in `c * mult` and large positions (1M+) match PyTorch `%` bit-for-bit."""
    device = _device()
    lookup_table, _, primes, offsets = _make_lookup_and_params(device, seed=888)
    huge_mults = torch.full((4, 3), (1 << 62) + 1, dtype=torch.int64, device=device)
    huge_mults[:, 1] = (1 << 61) + 3
    huge_mults[:, 2] = (1 << 62) + 7

    n = 32
    input_ids = torch.arange(n, device=device, dtype=torch.int32)
    positions = torch.arange(n, device=device, dtype=torch.int32) + 1_000_000
    tok_req = torch.zeros((n,), device=device, dtype=torch.int32)
    req_slot = torch.tensor([5], device=device, dtype=torch.int32)
    hist = torch.full((16, 2), 92619, dtype=torch.int32, device=device)
    hist_ref = hist.clone()

    ref_h, ref_m = engram_hash_lookback.reference(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist_ref,
        huge_mults,
        primes,
        head_offsets=offsets,
    )
    got_h, got_m = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        huge_mults,
        primes,
        head_offsets=offsets,
    )
    assert torch.equal(got_h, ref_h)
    assert torch.equal(got_m, ref_m)
    assert (got_h >= 0).all()


def test_engram_hash_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers, then prove `is_valid` refuses each."""
    device = _device()
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=314)
    n = 6
    input_ids = torch.arange(10, 10 + n, device=device, dtype=torch.int32)
    positions = torch.arange(100, 100 + n, device=device, dtype=torch.int32)
    tok_req = torch.zeros((n,), device=device, dtype=torch.int32)
    req_slot = torch.tensor([0, 1], device=device, dtype=torch.int32)
    hist = torch.tensor([[11, 22], [33, 44], [0, 0]], dtype=torch.int32, device=device)

    hist_ring1 = torch.tensor([[11], [33], [0]], dtype=torch.int32, device=device)
    wrong_h, _ = engram_hash_lookback(
        input_ids[:1],
        positions[:1],
        tok_req[:1],
        req_slot,
        lookup_table,
        hist_ring1,
        mults,
        primes,
        update_history=False,
    )
    right_h, _ = engram_hash_lookback(
        input_ids[:1],
        positions[:1],
        tok_req[:1],
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        update_history=False,
    )
    assert not torch.equal(wrong_h[:, :, 8:], right_h[:, :, 8:])

    hist_strided = torch.zeros((3, 4), dtype=torch.int32, device=device)
    hist_strided[:, ::2] = hist
    hist_bad = hist_strided[:, ::2]
    assert hist_bad.shape == hist.shape and not hist_bad.is_contiguous()
    wrong_nc, _ = engram_hash_lookback(
        input_ids[:1],
        positions[:1],
        tok_req[:1],
        req_slot,
        lookup_table,
        hist_bad,
        mults,
        primes,
        update_history=False,
    )
    assert not torch.equal(wrong_nc, right_h)

    with validating(engram_hash_lookback):
        engram_hash_lookback(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist.clone(),
            mults,
            primes,
            head_offsets=offsets,
            update_history=False,
        )
        with pytest.raises(AssertionError, match="ring width"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist_ring1,
                mults,
                primes,
                update_history=False,
            )
        with pytest.raises(AssertionError, match="contiguous"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist_bad,
                mults,
                primes,
                update_history=False,
            )
        with pytest.raises(AssertionError, match="head_offsets shape"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                mults,
                primes,
                head_offsets=offsets[:, :8].contiguous(),
                update_history=False,
            )
        with pytest.raises(AssertionError, match="pad_id"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                mults,
                primes,
                pad_id=LOOKUP_TABLE_SIZE,
                update_history=False,
            )
        with pytest.raises(AssertionError, match="positions shape"):
            engram_hash_lookback(
                input_ids,
                positions[:-1],
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                mults,
                primes,
                update_history=False,
            )
        with pytest.raises(AssertionError, match="int64"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                mults.to(torch.int32),
                primes,
                update_history=False,
            )
        with pytest.raises(AssertionError, match="commit_end_pos shape"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                mults,
                primes,
                commit_end_pos=torch.zeros((1,), dtype=torch.int32, device=device),
            )
        with pytest.raises(AssertionError, match="dummy slot"):
            engram_hash_lookback(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist[:1].contiguous(),
                mults,
                primes,
                update_history=False,
            )

    with validating(engram_history_commit):
        engram_history_commit(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist.clone(),
            pad_id=PAD_ID,
            commit_end_pos=torch.full((2,), 103, dtype=torch.int32, device=device),
        )
        with pytest.raises(AssertionError, match="contiguous"):
            engram_history_commit(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist_bad,
                pad_id=PAD_ID,
            )
        with pytest.raises(AssertionError, match="commit_end_pos shape"):
            engram_history_commit(
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist.clone(),
                pad_id=PAD_ID,
                commit_end_pos=torch.zeros((1,), dtype=torch.int32, device=device),
            )


def test_engram_hash_empty_step_noop():
    """Zero-token step returns empty tensors without mutating hist."""
    device = _device()
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=101)
    empty = torch.empty((0,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([0], dtype=torch.int32, device=device)
    hist = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
    hist_before = hist.clone()

    got_h, got_m = engram_hash_lookback(
        empty,
        empty,
        empty,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=True,
    )
    assert got_h.shape == (0, 4, 16) and got_h.dtype == torch.int64
    assert got_m.shape == (0,) and got_m.dtype == torch.bool
    assert torch.equal(hist, hist_before)

    out_hist = engram_history_commit(empty, empty, empty, req_slot, lookup_table, hist)
    assert out_hist is hist and torch.equal(hist, hist_before)

    one_id = torch.tensor([42], dtype=torch.int32, device=device)
    one_pos = torch.tensor([5], dtype=torch.int32, device=device)
    one_req = torch.tensor([0], dtype=torch.int32, device=device)
    hist_ref = hist.clone()
    ref_h, ref_m = engram_hash_lookback.reference(
        one_id,
        one_pos,
        one_req,
        req_slot,
        lookup_table,
        hist_ref,
        mults,
        primes,
        head_offsets=offsets,
        update_history=True,
    )
    got_h, got_m = engram_hash_lookback(
        one_id,
        one_pos,
        one_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        update_history=True,
    )
    assert torch.equal(got_h, ref_h) and torch.equal(got_m, ref_m)
    assert torch.equal(hist[:1], hist_ref[:1])


# ---------------------------------------------------------------------------
# 2. engram_uva_gather_norm helpers & tests
# ---------------------------------------------------------------------------


def _pin_uva_view(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `src` into real page-locked host memory and return `(uva_cuda_view, host_owner)`."""
    nbytes = src.numel() * src.element_size()
    host = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
    host.copy_(src.contiguous().view(torch.uint8).reshape(-1))
    (ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host.data_ptr(), 0))
    iface = SimpleNamespace(
        __cuda_array_interface__={
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }
    )
    view = torch.as_tensor(iface, device="cuda").view(src.dtype).view(src.shape)
    assert view.data_ptr() == int(ptr), "torch.as_tensor copied the pinned host buffer"
    (attrs,) = CUASSERT(cudart.cudaPointerGetAttributes(view.data_ptr()))
    assert attrs.type == cudart.cudaMemoryType.cudaMemoryTypeHost, (
        f"expected cudaMemoryTypeHost, got {attrs.type}"
    )
    assert view.shape == src.shape and view.dtype == src.dtype
    return view, host


def _pin_large_sparse_uva_table(
    num_rows: int, head_dim: int, touched_rows: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Allocate a `num_rows x head_dim` FP8 table + `num_rows` FP32 scales in pinned host UVA
    memory, populating only `touched_rows` so >2^31-byte tables stay fast."""
    table_bytes = num_rows * head_dim
    scale_bytes = num_rows * 4
    host_tbl = torch.empty((table_bytes,), dtype=torch.uint8, pin_memory=True)
    host_scl = torch.empty((scale_bytes,), dtype=torch.uint8, pin_memory=True)

    host_tbl_2d = host_tbl.view(torch.float8_e4m3fn).view(num_rows, head_dim)
    host_scl_1d = host_scl.view(torch.float32)

    unique_rows = torch.unique(touched_rows[touched_rows >= 0].cpu())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bf16_rows = (torch.randn((unique_rows.numel(), head_dim), generator=gen) * 0.85).to(
        torch.bfloat16
    )
    q_fp8, scales = quantize_engram_rows_fp8(bf16_rows)
    host_tbl_2d[unique_rows] = q_fp8
    host_scl_1d[unique_rows] = scales
    host_tbl_2d[0] = q_fp8[0]
    host_scl_1d[0] = scales[0]

    (tbl_ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host_tbl.data_ptr(), 0))
    (scl_ptr,) = CUASSERT(cudart.cudaHostGetDevicePointer(host_scl.data_ptr(), 0))
    tbl_view = (
        torch.as_tensor(
            SimpleNamespace(
                __cuda_array_interface__={
                    "shape": (table_bytes,),
                    "typestr": "|u1",
                    "data": (int(tbl_ptr), False),
                    "version": 3,
                    "strides": None,
                }
            ),
            device="cuda",
        )
        .view(torch.float8_e4m3fn)
        .view(num_rows, head_dim)
    )
    scl_view = torch.as_tensor(
        SimpleNamespace(
            __cuda_array_interface__={
                "shape": (scale_bytes,),
                "typestr": "|u1",
                "data": (int(scl_ptr), False),
                "version": 3,
                "strides": None,
            }
        ),
        device="cuda",
    ).view(torch.float32)
    for v, expected_ptr in ((tbl_view, int(tbl_ptr)), (scl_view, int(scl_ptr))):
        assert v.data_ptr() == expected_ptr
        (attrs,) = CUASSERT(cudart.cudaPointerGetAttributes(v.data_ptr()))
        assert attrs.type == cudart.cudaMemoryType.cudaMemoryTypeHost
    return tbl_view, scl_view, [host_tbl, host_scl]


def _hf_fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Direct transcription of HuggingFace `modeling_hy_v4_flash._fp8_round_trip`."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (quantized - x).detach()


def _hf_engram_gather_norm(
    bf16_table: torch.Tensor,
    indices: torch.Tensor,
    norm_weights: torch.Tensor,
    row_offset: int = 0,
) -> torch.Tensor:
    """Direct transcription of HF `HYV4FlashEngramEmbedding` + `_fp8_round_trip` + `nn.RMSNorm`."""
    _, local_heads = indices.shape
    head_dim = bf16_table.shape[1]
    safe = (indices.to(torch.int64) - row_offset).clamp_min(0)
    emb = bf16_table[safe]
    emb = emb.masked_fill(indices.unsqueeze(-1) < 0, 0.0)
    emb = _hf_fp8_round_trip(emb)
    normed = []
    for h in range(local_heads):
        layer = nn.RMSNorm(head_dim, eps=None).to(device=emb.device, dtype=emb.dtype)
        with torch.no_grad():
            layer.weight.copy_(norm_weights[h])
        normed.append(layer(emb[:, h]))
    return torch.stack(normed, dim=1).flatten(start_dim=1).contiguous()


def _build_gather_cell_inputs(spec: dict, seed_base: int, device: torch.device):
    tokens = spec["tokens"]
    local_heads = spec["local_heads"]
    table_rows = spec["table_rows"]
    mask_frac = spec.get("mask_frac", 0.0)
    row_offset = spec.get("row_offset", 0)
    sliced_indices = spec.get("sliced_indices", False)
    high_rows = spec.get("high_rows", False)

    gen_gpu = torch.Generator(device=device).manual_seed(seed_base)
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed_base + 1)

    if high_rows:
        lo_hi = 22_369_622
        raw_idx = torch.randint(
            lo_hi, table_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=torch.int64
        )
        raw_idx[0, 0] = 0
        raw_idx[-1, -1] = table_rows - 1
    else:
        raw_idx = torch.randint(
            0, table_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=torch.int64
        )

    if mask_frac > 0.0:
        mask = torch.rand((tokens,), generator=gen_gpu, device=device) < mask_frac
        if tokens > 1:
            mask[tokens // 2] = True
        raw_idx = torch.where(mask[:, None], torch.full_like(raw_idx, -1), raw_idx + row_offset)
    else:
        raw_idx = raw_idx + row_offset

    if sliced_indices:
        full_idx = torch.full((tokens, 16), -1, dtype=torch.int64, device=device)
        head_start = (seed_base % (16 // local_heads)) * local_heads
        full_idx[:, head_start : head_start + local_heads] = raw_idx
        indices = full_idx[:, head_start : head_start + local_heads]
        assert not indices.is_contiguous() and indices.stride() == (16, 1)
    else:
        indices = raw_idx.contiguous()

    norm_weights = (
        (0.6 + 0.15 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device))
        .to(torch.bfloat16)
        .contiguous()
    )

    if high_rows:
        phys_touched = torch.where(indices >= 0, indices - row_offset, torch.zeros_like(indices))
        table_uva, scales_uva, owners = _pin_large_sparse_uva_table(
            table_rows, HEAD_DIM, phys_touched, seed=seed_base + 2
        )
    else:
        bf16_table = (torch.randn((table_rows, HEAD_DIM), generator=gen_cpu) * 0.85).to(
            torch.bfloat16
        )
        bf16_table[0].zero_()
        bf16_table[1].fill_(1e-4)
        q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
        table_uva, h_tbl = _pin_uva_view(q_fp8)
        scales_uva, h_scl = _pin_uva_view(row_scales)
        owners = [h_tbl, h_scl]

    return table_uva, scales_uva, indices, norm_weights, row_offset, owners


@pytest.mark.parametrize(
    "cell", engram_uva_gather_norm.CELLS, ids=[c.why[:56] for c in engram_uva_gather_norm.CELLS]
)
def test_engram_uva_gather_norm_cells(cell, certifying):  # noqa: F811
    device = _device()
    certifying(engram_uva_gather_norm)
    table_uva, scales_uva, indices, norm_weights, row_offset, owners = _build_gather_cell_inputs(
        cell.spec, cell.seed_base(), device
    )
    try:
        ref = engram_uva_gather_norm.reference(
            table_uva,
            scales_uva,
            indices,
            norm_weights,
            eps=GATHER_DEFAULT_EPS,
            row_offset=row_offset,
        )
        got = engram_uva_gather_norm(
            table_uva,
            scales_uva,
            indices,
            norm_weights,
            eps=GATHER_DEFAULT_EPS,
            row_offset=row_offset,
        )

        tokens, local_heads = indices.shape
        assert got.shape == (tokens, local_heads * HEAD_DIM)
        assert got.dtype == torch.bfloat16 and got.is_contiguous()
        assert not got.isnan().any() and not got.isinf().any()

        masked_mask = (indices < 0).unsqueeze(-1).expand(tokens, local_heads, HEAD_DIM)
        if masked_mask.any():
            assert (got.view(tokens, local_heads, HEAD_DIM)[masked_mask] == 0.0).all()

        assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.1)

        if cell.spec.get("capture", False):
            static_indices = indices.clone()
            engram_uva_gather_norm(
                table_uva,
                scales_uva,
                static_indices,
                norm_weights,
                eps=GATHER_DEFAULT_EPS,
                row_offset=row_offset,
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_out = engram_uva_gather_norm(
                    table_uva,
                    scales_uva,
                    static_indices,
                    norm_weights,
                    eps=GATHER_DEFAULT_EPS,
                    row_offset=row_offset,
                )

            gen = torch.Generator(device=device).manual_seed(cell.seed_base() + 999)
            fresh = (
                torch.randint(
                    0,
                    table_uva.shape[0],
                    static_indices.shape,
                    generator=gen,
                    device=device,
                    dtype=torch.int64,
                )
                + row_offset
            )
            fresh[::5, :] = -1
            static_indices.copy_(fresh)
            graph.replay()
            torch.cuda.synchronize()

            ref_cg = engram_uva_gather_norm.reference(
                table_uva,
                scales_uva,
                fresh,
                norm_weights,
                eps=GATHER_DEFAULT_EPS,
                row_offset=row_offset,
            )
            assert_within_ulp(cg_out, ref_cg, element_ulp=2.0, rms_ulp=0.1)
    finally:
        del table_uva, scales_uva, owners
        gc.collect()


@pytest.mark.parametrize(
    "local_heads", LOCAL_HEADS_CHOICES, ids=[f"H{h}" for h in LOCAL_HEADS_CHOICES]
)
def test_engram_uva_hf_fp8_round_trip_and_rmsnorm_parity(local_heads):
    """Direct parity against HF `HYV4FlashEngramEmbedding` + `_fp8_round_trip` + `nn.RMSNorm(96, eps=None)`."""
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(2026 + local_heads)
    num_rows = 2048
    bf16_table_cpu = (torch.randn((num_rows, HEAD_DIM), generator=gen) * 0.85).to(torch.bfloat16)
    bf16_table_cpu[0].zero_()
    bf16_table_cpu[1].fill_(1e-4)
    bf16_table_cpu[2].fill_(1e-8)
    bf16_table_cpu[3].fill_(50.0)
    bf16_table_cpu[3, 1::2] = -50.0

    q_cpu, s_cpu = quantize_engram_rows_fp8(bf16_table_cpu)
    q_gpu, s_gpu = quantize_engram_rows_fp8(bf16_table_cpu.to(device))
    assert torch.equal(q_cpu.view(torch.uint8), q_gpu.cpu().view(torch.uint8))
    assert torch.equal(s_cpu, s_gpu.cpu())

    table_uva, _h1 = _pin_uva_view(q_cpu)
    scales_uva, _h2 = _pin_uva_view(s_cpu)

    tokens = 128
    gen_gpu = torch.Generator(device=device).manual_seed(7000 + local_heads)
    indices = torch.randint(0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device)
    indices[0, :] = 0
    indices[1, :] = 1
    indices[2, :] = 2
    indices[3, :] = 3
    indices[4, :] = -1
    indices[5, 0] = -7
    norm_weights = (
        0.6 + 0.1 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device)
    ).to(torch.bfloat16)

    got = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_weights)
    hf = _hf_engram_gather_norm(bf16_table_cpu.to(device), indices, norm_weights)

    assert_within_ulp(got, hf, element_ulp=2.0, rms_ulp=0.1)
    assert (got[4] == 0.0).all()
    assert (got[5, :HEAD_DIM] == 0.0).all()

    wrong_eps = float(torch.finfo(torch.bfloat16).eps)
    got_wrong_eps = engram_uva_gather_norm(
        table_uva, scales_uva, indices, norm_weights, eps=wrong_eps
    )
    rel_good = (
        (got.float() - hf.float()).square().mean().sqrt() / hf.float().square().mean().sqrt()
    ).item()
    rel_wrong = (
        (got_wrong_eps.float() - hf.float()).square().mean().sqrt()
        / hf.float().square().mean().sqrt()
    ).item()
    assert rel_wrong > max(1e-2, 100.0 * rel_good), (
        f"negative control failed: rel_wrong={rel_wrong:.3e} vs rel_good={rel_good:.3e}"
    )


def test_engram_uva_pipeline_with_engram_hash_lookback_and_tp_head_sharding():
    """Zero-copy head slices from `engram_hash_lookback(..., layer_major=True)` across TP=4 ranks
    concatenate bit-identically to single-rank `local_heads=16` and match HF ground truth."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(314159)
    primes_l0 = [251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347]
    primes = torch.tensor(primes_l0, dtype=torch.int64, device=device).view(1, 2, 8).repeat(4, 1, 1)
    offsets = compute_head_offsets(primes)
    total_rows = int(sum(primes_l0))

    lookup_table = torch.randint(
        0, 92620, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    mults = draw_hash_multipliers(92620).to(device)

    tokens = 96
    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (tokens,), generator=gen, device=device, dtype=torch.int32
    )
    input_ids[0] = PAD_ID
    input_ids[10:22] = IMAGE_TOKEN_ID
    input_ids[50:55] = VIDEO_TOKEN_ID
    positions = torch.arange(tokens, dtype=torch.int32, device=device)
    tok_req = torch.zeros((tokens,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([3, 8], dtype=torch.int32, device=device)
    hist = torch.zeros((9, 2), dtype=torch.int32, device=device)

    hash_ids, engram_mask = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=True,
    )
    layer0_idx = hash_ids[:, 0]
    assert layer0_idx.is_contiguous() and layer0_idx.shape == (tokens, 16)

    bf16_table = (
        torch.randn((total_rows, HEAD_DIM), generator=torch.Generator().manual_seed(11)) * 0.85
    ).to(torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    norm_w_all = (0.6 + 0.1 * torch.randn((16, HEAD_DIM), generator=gen, device=device)).to(
        torch.bfloat16
    )

    out_full = engram_uva_gather_norm(table_uva, scales_uva, layer0_idx, norm_w_all)

    parts_shared = []
    parts_sharded = []
    for r in range(4):
        h0, h1 = r * 4, (r + 1) * 4
        idx_slice = layer0_idx[:, h0:h1]
        assert not idx_slice.is_contiguous()
        w_slice = norm_w_all[h0:h1].contiguous()
        parts_shared.append(engram_uva_gather_norm(table_uva, scales_uva, idx_slice, w_slice))

        v0 = int(offsets[0, h0].item())
        v1 = total_rows if h1 == 16 else int(offsets[0, h1].item())
        sub_tbl_uva, _ = _pin_uva_view(q_fp8[v0:v1])
        sub_scl_uva, _ = _pin_uva_view(row_scales[v0:v1])
        parts_sharded.append(
            engram_uva_gather_norm(sub_tbl_uva, sub_scl_uva, idx_slice, w_slice, row_offset=v0)
        )

    out_tp4_shared = torch.cat(parts_shared, dim=-1)
    out_tp4_sharded = torch.cat(parts_sharded, dim=-1)
    assert torch.equal(out_tp4_shared, out_full)
    assert torch.equal(out_tp4_sharded, out_full)

    assert (out_full[~engram_mask] == 0.0).all()

    hf = _hf_engram_gather_norm(bf16_table.to(device), layer0_idx, norm_w_all)
    assert_within_ulp(out_full, hf, element_ulp=2.0, rms_ulp=0.1)


@pytest.mark.parametrize(
    "local_heads", LOCAL_HEADS_CHOICES, ids=[f"H{h}" for h in LOCAL_HEADS_CHOICES]
)
@pytest.mark.parametrize("tokens", [1, 6, 64, 384], ids=["T1", "T6", "T64", "T384"])
def test_engram_uva_cuda_graph_capture_and_replay_on_pinned_host_uva(tokens, local_heads):
    """CUDA-graph capture and 2-step replay on pinned host UVA across decode & DFlash verify shapes."""
    device = _device()
    gen_cpu = torch.Generator(device="cpu").manual_seed(1000 + tokens * 17 + local_heads)
    gen_gpu = torch.Generator(device=device).manual_seed(2000 + tokens * 17 + local_heads)
    num_rows = 4096
    bf16_table = (torch.randn((num_rows, HEAD_DIM), generator=gen_cpu) * 0.85).to(torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    norm_w = (0.6 + 0.1 * torch.randn((local_heads, HEAD_DIM), generator=gen_gpu, device=device)).to(
        torch.bfloat16
    )

    idx_dtype = torch.int32 if (tokens == 6 and local_heads == 4) else torch.int64
    static_indices = torch.randint(
        0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=idx_dtype
    )

    engram_uva_gather_norm(table_uva, scales_uva, static_indices, norm_w)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engram_uva_gather_norm(table_uva, scales_uva, static_indices, norm_w)

    for step in range(2):
        fresh = torch.randint(
            0, num_rows, (tokens, local_heads), generator=gen_gpu, device=device, dtype=idx_dtype
        )
        if step == 0:
            fresh[::3, :] = -1
        else:
            fresh.fill_(-1)
            if tokens > 1:
                fresh[0, 0] = 7
        static_indices.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        ref = engram_uva_gather_norm.reference(table_uva, scales_uva, fresh, norm_w)
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)


def test_engram_uva_empty_step_noop():
    """Zero-token step returns empty BF16 tensor of shape (0, local_heads * HEAD_DIM)."""
    device = _device()
    bf16_table = torch.randn((16, HEAD_DIM), dtype=torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    indices = torch.empty((0, 4), dtype=torch.int64, device=device)
    norm_w = torch.ones((4, HEAD_DIM), dtype=torch.bfloat16, device=device)

    got = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)
    ref = engram_uva_gather_norm.reference(table_uva, scales_uva, indices, norm_w)
    assert got.shape == (0, 4 * HEAD_DIM) and got.dtype == torch.bfloat16
    assert torch.equal(got, ref)


def test_engram_uva_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers / NaNs, then prove `is_valid` refuses each."""
    device = _device()
    gen = torch.Generator(device="cpu").manual_seed(555)
    num_rows = 64
    bf16_table = (torch.randn((num_rows, HEAD_DIM), generator=gen) * 0.85).to(torch.bfloat16)
    bf16_table[0].zero_()
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_uva, _h1 = _pin_uva_view(q_fp8)
    scales_uva, _h2 = _pin_uva_view(row_scales)
    indices = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64, device=device)
    norm_w = torch.linspace(0.5, 1.5, 4 * HEAD_DIM, dtype=torch.bfloat16, device=device).view(
        4, HEAD_DIM
    )
    right = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)

    idx_wide = torch.zeros((2, 8), dtype=torch.int64, device=device)
    idx_wide[:, ::2] = indices
    idx_strided = idx_wide[:, ::2]
    assert idx_strided.shape == indices.shape and idx_strided.stride(1) == 2
    wrong_idx = engram_uva_gather_norm(table_uva, scales_uva, idx_strided, norm_w)
    assert not torch.equal(wrong_idx, right)

    scales_wide = torch.zeros((num_rows * 2,), dtype=torch.float32, device=device)
    scales_wide[::2] = scales_uva
    scales_strided = scales_wide[::2]
    assert scales_strided.shape == scales_uva.shape and not scales_strided.is_contiguous()
    wrong_scl = engram_uva_gather_norm(table_uva, scales_strided, indices, norm_w)
    assert not torch.equal(wrong_scl, right)

    table_u8 = table_uva.view(torch.uint8)
    wrong_u8 = engram_uva_gather_norm(table_u8, scales_uva, indices, norm_w)
    assert not torch.equal(wrong_u8, right)

    zero_row_idx = torch.zeros((1, 4), dtype=torch.int64, device=device)
    nan_out = engram_uva_gather_norm(table_uva, scales_uva, zero_row_idx, norm_w, eps=0.0)
    assert nan_out.isnan().all()

    norm_w_16 = torch.ones((16, HEAD_DIM), dtype=torch.bfloat16, device=device)
    wrong_w = engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w_16)
    assert not torch.equal(wrong_w, right)

    with validating(engram_uva_gather_norm):
        engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w)

        with pytest.raises(AssertionError, match="indices must have unit last stride"):
            engram_uva_gather_norm(table_uva, scales_uva, idx_strided, norm_w)
        with pytest.raises(AssertionError, match="row_scales must be contiguous"):
            engram_uva_gather_norm(table_uva, scales_strided, indices, norm_w)
        with pytest.raises(AssertionError, match="float8_e4m3fn"):
            engram_uva_gather_norm(table_u8, scales_uva, indices, norm_w)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_uva_gather_norm(table_uva, scales_uva, zero_row_idx, norm_w, eps=0.0)
        with pytest.raises(AssertionError, match="norm_weights shape"):
            engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w_16)
        with pytest.raises(AssertionError, match="row_scales must be float32"):
            engram_uva_gather_norm(table_uva, scales_uva.to(torch.bfloat16), indices, norm_w)
        with pytest.raises(AssertionError, match="row_scales length"):
            engram_uva_gather_norm(table_uva, scales_uva[:-1].contiguous(), indices, norm_w)
        with pytest.raises(AssertionError, match="table must have unit last stride"):
            tbl_wide = torch.zeros((num_rows, HEAD_DIM * 2), dtype=torch.uint8, device=device)
            tbl_bad = tbl_wide[:, ::2].view(torch.float8_e4m3fn)
            engram_uva_gather_norm(tbl_bad, scales_uva, indices, norm_w)
        with pytest.raises(AssertionError, match="norm_weights must have unit last stride"):
            nw_wide = torch.zeros((4, HEAD_DIM * 2), dtype=torch.bfloat16, device=device)
            engram_uva_gather_norm(table_uva, scales_uva, indices, nw_wide[:, ::2])
        with pytest.raises(AssertionError, match="row_offset must be >= 0"):
            engram_uva_gather_norm(table_uva, scales_uva, indices, norm_w, row_offset=-1)
        with pytest.raises(AssertionError, match="indices must be int32 or int64"):
            engram_uva_gather_norm(table_uva, scales_uva, indices.to(torch.int16), norm_w)


# ---------------------------------------------------------------------------
# 3. engram_gated_combine helpers & tests
# ---------------------------------------------------------------------------


def _hf_engram_combine_and_add(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    norm_key_weight: torch.Tensor,
    norm_query_weight: torch.Tensor,
    unified_pre_gamma: torch.Tensor,
    unified_per_hc_scales: torch.Tensor,
    token_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Direct transcription of HF `HYV4FlashEngramLayer.forward` combine + residual add."""
    num_tokens, hc_mult, hidden_size = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype
    kv_split = kv.reshape(num_tokens, hc_mult + 1, hidden_size)

    gates = []
    for c in range(hc_mult):
        nk = nn.RMSNorm(hidden_size, eps=None).to(device=device, dtype=dtype)
        nq = nn.RMSNorm(hidden_size, eps=None).to(device=device, dtype=dtype)
        with torch.no_grad():
            nk.weight.copy_(norm_key_weight[c])
            nq.weight.copy_(norm_query_weight[c])
        key = nk(kv_split[:, c])
        query = nq(hidden_states[:, c])
        gate = (key * query).sum(dim=-1) * (hidden_size**-0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gates.append(gate.sigmoid())
    gates_t = torch.stack(gates, dim=1).unsqueeze(-1)

    unorm = nn.RMSNorm(hidden_size, eps=None, elementwise_affine=False).to(device=device)
    main_signal = unified_pre_gamma * unorm(kv_split[:, hc_mult])
    branch = torch.stack([unified_per_hc_scales[c] * main_signal for c in range(hc_mult)], dim=1)
    engram_output = gates_t * main_signal.unsqueeze(1) + branch
    if token_mask is not None:
        engram_output = engram_output.masked_fill(~token_mask[:, None, None], 0.0)
    return hidden_states + engram_output


def _make_combine_weights(
    hc_mult: int, hidden_size: int, gen: torch.Generator, device: torch.device
):
    """Draw realistic Hy4-Flash checkpoint-like BF16 weights for all combine parameters."""
    wk = (0.7 + 0.3 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    wq = (0.7 + 0.3 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    gamma = (1.0 + 0.4 * torch.randn((hidden_size,), generator=gen, device=device)).to(
        torch.bfloat16
    )
    scales = (0.25 * torch.randn((hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    return wk, wq, gamma, scales


def _build_combine_cell_inputs(spec: dict, seed_base: int, device: torch.device):
    tokens = spec["tokens"]
    hc_mult = spec["hc_mult"]
    hidden_size = spec["hidden_size"]
    masked = spec["masked"]
    mask_mode = spec.get("mask_mode", "mixed")
    non_contig_rows = spec.get("non_contig_rows", False)

    gen = torch.Generator(device=device).manual_seed(seed_base)
    wk, wq, gamma, scales = _make_combine_weights(hc_mult, hidden_size, gen, device)

    h = (0.6 * torch.randn((tokens, hc_mult, hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (0.6 * torch.randn((tokens, (hc_mult + 1) * hidden_size), generator=gen, device=device)).to(
        torch.bfloat16
    )

    if not masked:
        token_mask = None
    elif mask_mode == "all_false":
        token_mask = torch.zeros((tokens,), dtype=torch.bool, device=device)
        kv.fill_(float("nan"))
    elif mask_mode == "mixed":
        token_mask = torch.rand((tokens,), generator=gen, device=device) > 0.2
        if tokens > 1:
            token_mask[0] = False
            token_mask[-1] = True
            kv[~token_mask] = float("nan")
    elif mask_mode == "edge_values":
        token_mask = torch.ones((tokens,), dtype=torch.bool, device=device)
        h[0].zero_()
        kv[0, : hc_mult * hidden_size].zero_()
        kv[1, hc_mult * hidden_size :].zero_()
        half = hidden_size // 2
        h[2, :, :half] = 1.0
        h[2, :, half:] = 0.0
        for c in range(hc_mult):
            kv[2, c * hidden_size : c * hidden_size + half] = 0.0
            kv[2, c * hidden_size + half : (c + 1) * hidden_size] = 1.0
        h[3] *= 1e-3
        kv[3] *= 1e-3
        for c in range(hc_mult):
            kv[4, c * hidden_size : (c + 1) * hidden_size] = h[4, c] * torch.sign(wk[c] * wq[c])
        for c in range(hc_mult):
            kv[5, c * hidden_size : (c + 1) * hidden_size] = -h[5, c] * torch.sign(wk[c] * wq[c])
        token_mask[6] = False
        token_mask[7] = False
        kv[6].fill_(float("nan"))
        kv[7].fill_(float("inf"))
    else:
        raise ValueError(f"unknown mask_mode {mask_mode!r}")

    if non_contig_rows:
        h_pad = torch.empty((tokens, hc_mult + 1, hidden_size), dtype=torch.bfloat16, device=device)
        h_pad[:, :hc_mult, :] = h
        h = h_pad[:, :hc_mult, :]
        kv_pad = torch.empty(
            (tokens, (hc_mult + 1) * hidden_size + 128), dtype=torch.bfloat16, device=device
        )
        kv_pad[:, : (hc_mult + 1) * hidden_size] = kv
        kv = kv_pad[:, : (hc_mult + 1) * hidden_size]
        assert not h.is_contiguous() and h.stride(2) == 1
        assert not kv.is_contiguous() and kv.stride(1) == 1

    return h, kv, wk, wq, gamma, scales, token_mask


@pytest.mark.parametrize("cell", engram_gated_combine.CELLS, ids=lambda c: c.why)
def test_engram_gated_combine_cell(cell, certifying):  # noqa: F811
    """Drive every certified cell through `engram_gated_combine` and its FP64 `reference`."""
    device = _device()
    certifying(engram_gated_combine)
    h, kv, wk, wq, gamma, scales, token_mask = _build_combine_cell_inputs(
        cell.spec, cell.seed_base(), device
    )

    out = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=token_mask)
    ref = engram_gated_combine.reference(h, kv, wk, wq, gamma, scales, token_mask=token_mask)

    assert out.is_contiguous()
    assert torch.isfinite(out).all()
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)

    if token_mask is not None and (~token_mask).any():
        assert torch.equal(out[~token_mask], h[~token_mask]), (
            "masked rows must pass hidden_states through bit-identically"
        )

    if cell.spec.get("capture", False):
        h_buf = h.contiguous().clone()
        kv_buf = kv.contiguous().clone()
        mask_buf = token_mask.clone() if token_mask is not None else None
        engram_gated_combine(h_buf, kv_buf, wk, wq, gamma, scales, token_mask=mask_buf)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cap_out = engram_gated_combine(
                h_buf, kv_buf, wk, wq, gamma, scales, token_mask=mask_buf
            )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_out, out)


def test_engram_gated_combine_hf_engram_layer_parity_and_negative_controls():
    """Verify exact HF `HYV4FlashEngramLayer` parity and strong separation against wrong variants."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(20261210)
    tokens = 64
    wk, wq, gamma, scales = _make_combine_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    mask = torch.rand((tokens,), generator=gen, device=device) > 0.2
    mask[0] = False
    mask[1] = True
    kv[1, : HC_MULT * HIDDEN_SIZE].zero_()

    got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)
    hf = _hf_engram_combine_and_add(h, kv, wk, wq, gamma, scales, token_mask=mask)

    diff = (got.float() - hf.float()).abs()
    rel_l2 = (diff.pow(2).sum().sqrt() / hf.float().pow(2).sum().sqrt()).item()
    cos = F.cosine_similarity(got.float().flatten(), hf.float().flatten(), dim=0).item()
    assert rel_l2 < 6e-3, f"normal-scale rel_l2 vs HF too large: {rel_l2:.3e}"
    assert cos > 0.99998, f"normal-scale cosine vs HF too low: {cos:.8f}"
    assert torch.equal(got[~mask], h[~mask])

    h_sm = (0.01 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv_sm = (
        0.01 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    hf_sm = _hf_engram_combine_and_add(h_sm, kv_sm, wk, wq, gamma, scales, token_mask=mask)
    got_sm = engram_gated_combine(h_sm, kv_sm, wk, wq, gamma, scales, token_mask=mask)
    got_bf16_eps = engram_gated_combine(
        h_sm,
        kv_sm,
        wk,
        wq,
        gamma,
        scales,
        token_mask=mask,
        eps=float(torch.finfo(torch.bfloat16).eps),
    )
    rel_ok_sm = ((got_sm.float() - hf_sm.float()).norm() / hf_sm.float().norm()).item()
    rel_bad_bf16_eps = ((got_bf16_eps.float() - hf_sm.float()).norm() / hf_sm.float().norm()).item()
    assert rel_ok_sm < 8e-3, f"small-scale rel_l2 vs HF too large: {rel_ok_sm:.3e}"
    assert rel_bad_bf16_eps > max(0.5, 50.0 * rel_ok_sm), (
        f"bf16_eps negative control failed: {rel_bad_bf16_eps:.3e} vs {rel_ok_sm:.3e}"
    )

    h_tiny = (1e-3 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv_tiny = (
        1e-3 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    hf_tiny = _hf_engram_combine_and_add(h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask)
    got_tiny = engram_gated_combine(h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask)
    got_1e5 = engram_gated_combine(
        h_tiny, kv_tiny, wk, wq, gamma, scales, token_mask=mask, eps=1e-5
    )
    rel_ok_tiny = ((got_tiny.float() - hf_tiny.float()).norm() / hf_tiny.float().norm()).item()
    rel_bad_1e5 = ((got_1e5.float() - hf_tiny.float()).norm() / hf_tiny.float().norm()).item()
    assert rel_ok_tiny < 8e-3, f"tiny-scale rel_l2 vs HF too large: {rel_ok_tiny:.3e}"
    assert rel_bad_1e5 > max(0.3, 30.0 * rel_ok_tiny), (
        f"1e-5 eps negative control failed: {rel_bad_1e5:.3e} vs {rel_ok_tiny:.3e}"
    )

    got_no_branch = engram_gated_combine(
        h, kv, wk, wq, gamma, torch.zeros_like(scales), token_mask=mask
    )
    rel_no_branch = ((got_no_branch.float() - hf.float()).norm() / hf.float().norm()).item()
    assert rel_no_branch > max(0.05, 10.0 * rel_l2), (
        f"no-branch negative control failed: {rel_no_branch:.3e} vs {rel_l2:.3e}"
    )


def test_engram_gated_combine_end_to_end_engram_pipeline_matches_hf():
    """Verify the full 3-op Hy4-Flash Engram pipeline against standalone HF `HYV4FlashEngramLayer`."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(7777)

    primes_l0 = [251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347]
    primes = torch.tensor(primes_l0, dtype=torch.int64, device=device).view(1, 2, 8).repeat(4, 1, 1)
    offsets = compute_head_offsets(primes)
    total_rows = int(sum(primes_l0))
    engram_dim = 16 * HEAD_DIM

    lookup_table = torch.randint(
        0, 92620, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    mults = draw_hash_multipliers(92620).to(device)

    tokens = 48
    input_ids = torch.randint(
        0, LOOKUP_TABLE_SIZE, (tokens,), generator=gen, device=device, dtype=torch.int32
    )
    input_ids[0] = PAD_ID
    input_ids[8:14] = IMAGE_TOKEN_ID
    input_ids[28:32] = VIDEO_TOKEN_ID
    positions = torch.arange(tokens, dtype=torch.int32, device=device)
    tok_req = torch.zeros((tokens,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([2, 5], dtype=torch.int32, device=device)
    hist = torch.zeros((6, 2), dtype=torch.int32, device=device)

    hash_ids, engram_mask = engram_hash_lookback(
        input_ids,
        positions,
        tok_req,
        req_slot,
        lookup_table,
        hist,
        mults,
        primes,
        head_offsets=offsets,
        layer_major=True,
        update_history=True,
    )
    layer0_idx = hash_ids[:, 0]

    bf16_table = (
        torch.randn((total_rows, HEAD_DIM), generator=torch.Generator().manual_seed(99)) * 0.85
    ).to(torch.bfloat16)
    q_fp8, row_scales = quantize_engram_rows_fp8(bf16_table)
    table_cuda = q_fp8.to(device)
    scales_cuda = row_scales.to(device)
    lookup_norm_w = (0.7 + 0.1 * torch.randn((16, HEAD_DIM), generator=gen, device=device)).to(
        torch.bfloat16
    )

    emb = engram_uva_gather_norm(table_cuda, scales_cuda, layer0_idx, lookup_norm_w)

    kv_w = (
        0.05 * torch.randn(((HC_MULT + 1) * HIDDEN_SIZE, engram_dim), generator=gen, device=device)
    ).to(torch.bfloat16)
    kv_b = (0.02 * torch.randn(((HC_MULT + 1) * HIDDEN_SIZE,), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = F.linear(emb, kv_w, kv_b)

    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    wk, wq, gamma, scales = _make_combine_weights(HC_MULT, HIDDEN_SIZE, gen, device)

    got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=engram_mask)
    hf = _hf_engram_combine_and_add(h, kv, wk, wq, gamma, scales, token_mask=engram_mask)

    rel_l2 = ((got.float() - hf.float()).norm() / hf.float().norm()).item()
    cos = F.cosine_similarity(got.float().flatten(), hf.float().flatten(), dim=0).item()
    assert rel_l2 < 6e-3, f"end-to-end Engram pipeline rel_l2 vs HF: {rel_l2:.3e}"
    assert cos > 0.99998, f"end-to-end Engram pipeline cosine vs HF: {cos:.8f}"
    assert torch.equal(got[~engram_mask], h[~engram_mask])


@pytest.mark.parametrize("use_mask", [True, False], ids=["masked", "unmasked"])
@pytest.mark.parametrize("tokens", [1, 6, 64, 384], ids=["T1", "T6", "T64", "T384"])
def test_engram_gated_combine_cuda_graph_capture_and_replay(tokens, use_mask):
    """CUDA-graph capture and 3-step replay across decode & DFlash verify shapes."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(3000 + tokens * 13 + int(use_mask))
    wk, wq, gamma, scales = _make_combine_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    static_h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    static_kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    static_mask = torch.ones((tokens,), dtype=torch.bool, device=device) if use_mask else None

    engram_gated_combine(static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = engram_gated_combine(
            static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask
        )

    for step in range(3):
        fresh_h = (
            0.6 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)
        ).to(torch.bfloat16)
        fresh_kv = (
            0.6 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
        ).to(torch.bfloat16)
        static_h.copy_(fresh_h)
        static_kv.copy_(fresh_kv)
        if use_mask:
            if step == 0:
                fresh_mask = torch.rand((tokens,), generator=gen, device=device) > 0.3
            elif step == 1:
                fresh_mask = torch.zeros((tokens,), dtype=torch.bool, device=device)
            else:
                fresh_mask = torch.ones((tokens,), dtype=torch.bool, device=device)
            static_mask.copy_(fresh_mask)
        graph.replay()
        torch.cuda.synchronize()

        ref = engram_gated_combine.reference(
            static_h, static_kv, wk, wq, gamma, scales, token_mask=static_mask
        )
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.1)
        if use_mask and (~static_mask).any():
            assert torch.equal(out[~static_mask], static_h[~static_mask])


def test_engram_gated_combine_empty_step_noop():
    """Zero-token step returns empty BF16 tensor of shape (0, hc_mult, hidden_size)."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(123)
    wk, wq, gamma, scales = _make_combine_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = torch.empty((0, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    kv = torch.empty((0, (HC_MULT + 1) * HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    mask = torch.empty((0,), dtype=torch.bool, device=device)

    for m in (None, mask):
        got = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=m)
        ref = engram_gated_combine.reference(h, kv, wk, wq, gamma, scales, token_mask=m)
        assert got.shape == (0, HC_MULT, HIDDEN_SIZE) and got.dtype == torch.bfloat16
        assert torch.equal(got, ref)


def test_engram_gated_combine_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers / NaNs, then prove `is_valid` refuses each."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(9876)
    tokens = 8
    wk, wq, gamma, scales = _make_combine_weights(HC_MULT, HIDDEN_SIZE, gen, device)
    h = (0.5 * torch.randn((tokens, HC_MULT, HIDDEN_SIZE), generator=gen, device=device)).to(
        torch.bfloat16
    )
    kv = (
        0.5 * torch.randn((tokens, (HC_MULT + 1) * HIDDEN_SIZE), generator=gen, device=device)
    ).to(torch.bfloat16)
    mask = torch.tensor([True, False, True, True, False, True, False, True], device=device)
    right = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)

    h_wide = torch.zeros((tokens, HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    h_wide[:, :, ::2] = h
    h_strided = h_wide[:, :, ::2]
    assert h_strided.shape == h.shape and h_strided.stride(2) == 2
    wrong_h = engram_gated_combine(h_strided, kv, wk, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_h, right)

    kv_wide = torch.zeros(
        (tokens, (HC_MULT + 1) * HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device
    )
    kv_wide[:, ::2] = kv
    kv_strided = kv_wide[:, ::2]
    assert kv_strided.shape == kv.shape and kv_strided.stride(1) == 2
    wrong_kv = engram_gated_combine(h, kv_strided, wk, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_kv, right)

    gamma_wide = torch.zeros((HIDDEN_SIZE * 2,), dtype=torch.bfloat16, device=device)
    gamma_wide[::2] = gamma
    gamma_strided = gamma_wide[::2]
    wrong_gamma = engram_gated_combine(h, kv, wk, wq, gamma_strided, scales, token_mask=mask)
    assert not torch.equal(wrong_gamma, right)

    sc_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    sc_wide[:, ::2] = scales
    sc_strided = sc_wide[:, ::2]
    wrong_sc = engram_gated_combine(h, kv, wk, wq, gamma, sc_strided, token_mask=mask)
    assert not torch.equal(wrong_sc, right)

    mask_wide = torch.zeros((tokens * 2,), dtype=torch.bool, device=device)
    mask_wide[::2] = mask
    mask_strided = mask_wide[::2]
    wrong_mask_stride = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_strided)
    assert not torch.equal(wrong_mask_stride, right)

    wk_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    wk_wide[:, ::2] = wk
    wk_strided = wk_wide[:, ::2]
    wrong_wk = engram_gated_combine(h, kv, wk_strided, wq, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_wk, right)

    wq_wide = torch.zeros((HC_MULT, HIDDEN_SIZE * 2), dtype=torch.bfloat16, device=device)
    wq_wide[:, ::2] = wq
    wq_strided = wq_wide[:, ::2]
    wrong_wq = engram_gated_combine(h, kv, wk, wq_strided, gamma, scales, token_mask=mask)
    assert not torch.equal(wrong_wq, right)

    kv_zero = kv.clone()
    kv_zero[0].zero_()
    nan_out = engram_gated_combine(h, kv_zero, wk, wq, gamma, scales, token_mask=mask, eps=0.0)
    assert torch.isnan(nan_out[0]).any()

    mask_int = mask.to(torch.int32)

    with validating(engram_gated_combine):
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h_strided, kv, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv_strided, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk_strided, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk, wq_strided, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="contiguous"):
            engram_gated_combine(h, kv, wk, wq, gamma_strided, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unit last stride"):
            engram_gated_combine(h, kv, wk, wq, gamma, sc_strided, token_mask=mask)
        with pytest.raises(AssertionError, match="contiguous"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_strided)
        with pytest.raises(AssertionError, match="bool"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask_int)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_gated_combine(h, kv_zero, wk, wq, gamma, scales, token_mask=mask, eps=0.0)
        with pytest.raises(AssertionError, match="eps must be > 0"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask, eps=-1e-6)
        with pytest.raises(AssertionError, match="kv must have shape"):
            engram_gated_combine(
                h, kv[:, :-64].contiguous(), wk, wq, gamma, scales, token_mask=mask
            )
        with pytest.raises(AssertionError, match="norm_key_weight must have shape"):
            engram_gated_combine(h, kv, wk[:2].contiguous(), wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="norm_query_weight must have shape"):
            engram_gated_combine(h, kv, wk, wq[:, :-1].contiguous(), gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match="unified_pre_gamma must have shape"):
            engram_gated_combine(h, kv, wk, wq, gamma[:-1].contiguous(), scales, token_mask=mask)
        with pytest.raises(AssertionError, match="token_mask must have shape"):
            engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask[:-1].contiguous())
        with pytest.raises(AssertionError, match="bfloat16"):
            engram_gated_combine(h.float(), kv, wk, wq, gamma, scales, token_mask=mask)
        with pytest.raises(AssertionError, match=f"\\[1, {MAX_HIDDEN_SIZE}\\]"):
            h_big = torch.empty((1, 1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device)
            kv_big = torch.empty(
                (1, 2 * (MAX_HIDDEN_SIZE + 64)), dtype=torch.bfloat16, device=device
            )
            engram_gated_combine(
                h_big,
                kv_big,
                torch.ones((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
                torch.ones((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
                torch.ones((MAX_HIDDEN_SIZE + 64,), dtype=torch.bfloat16, device=device),
                torch.zeros((1, MAX_HIDDEN_SIZE + 64), dtype=torch.bfloat16, device=device),
            )
        out_ok = engram_gated_combine(h, kv, wk, wq, gamma, scales, token_mask=mask)
        assert torch.equal(out_ok, right)
        assert COMBINE_DEFAULT_EPS == float(torch.finfo(torch.float32).eps)
