# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash `engram_hash_lookback` and `engram_history_commit`.

Verifies exact bit-for-bit integer agreement against `OpWrapper.reference` and against
standalone HuggingFace `HYV4FlashEngramLayer.hash_ngrams` + `HYV4FlashModel.build_ple_inputs`
math across:
- All certified `CELLS` (rows 1..8192, scattered pool slots != batch size, both token-major
  and layer-major layouts, bucket-local and flat `head_offsets`).
- Multi-step chunked prefill parity against one-shot HF hashing (including `pad_id=120002`,
  visual tokens `120120` / `120124`, and vocab padding `[120818, 120832)`).
- DFlash 6-row read-only verify (`update_history=False`) + post-accept selective commit
  (`engram_history_commit` for every `accept_len` in `0..6`) + subsequent step parity.
- CUDA-graph capture and replay on fresh inputs and fresh `commit_end_pos`.
- `is_valid` guard refusals on measured silent failure modes (via `validating()`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

__extra_import_path__ = ["../../../../.."]  # _validating
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.engram.engram_hash_lookback import (  # noqa: E402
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

# Checkpoint compressed vocabulary cardinality (max(lookup_table) + 1 = 92620).
_COMPRESSED_VOCAB = 92620


def _device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA device required for ModelingV2 op certification"
    return torch.device("cuda")


def _make_lookup_and_params(device: torch.device, seed: int = 12345):
    """Build checkpoint-shaped lookup_table (120818 int32), exact multipliers, primes, offsets."""
    gen = torch.Generator(device=device).manual_seed(seed)
    lookup_table = torch.randint(
        0, _COMPRESSED_VOCAB, (LOOKUP_TABLE_SIZE,), generator=gen, device=device, dtype=torch.int32
    )
    # Guarantee max == _COMPRESSED_VOCAB - 1 so draw_hash_multipliers matches checkpoint bound.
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


def _hf_ground_truth(
    seq_ids: torch.Tensor,
    lookup_table: torch.Tensor,
    mults: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of HF `HYV4FlashModel.build_ple_inputs` + `HYV4FlashEngramLayer.hash_ngrams`.

    `seq_ids`: 1D `[T]` raw token ids for a single sequence starting at position 0.
    Returns `(hash_ids [T, L, 16], ple_mask [T])` with `-1` on masked rows.
    """
    t = seq_ids.shape[0]
    ids_2d = seq_ids.to(torch.int64).unsqueeze(0)  # [1, T]
    doc_pos = torch.arange(t, device=seq_ids.device, dtype=torch.int64).unsqueeze(0)

    # HYV4FlashTextModel.build_ngram_tokens
    shifted = [ids_2d]
    for offset in range(1, MAX_NGRAM_SIZE):
        previous = F.pad(ids_2d, (offset, 0), value=PAD_ID)[:, :t]
        shifted.append(torch.where(doc_pos < offset, PAD_ID, previous))
    ple_input_ids = torch.stack(shifted, dim=-1)  # [1, T, 3]

    # HYV4FlashModel.build_ple_inputs
    ple_mask = (
        (ids_2d != IMAGE_TOKEN_ID) & (ids_2d != VIDEO_TOKEN_ID) & (ids_2d != PAD_ID)
    ).squeeze(0)

    # HYV4FlashEngramLayer.hash_ngrams per layer
    table_size = lookup_table.shape[0]
    safe = ple_input_ids.clamp(0, table_size - 1)
    compressed = lookup_table[safe]
    compressed = torch.where(
        (ple_input_ids >= 0) & (ple_input_ids < table_size), compressed, lookup_table[PAD_ID]
    )
    per_layer = []
    for layer_idx in range(mults.shape[0]):
        mixed = compressed.to(torch.int64) * mults[layer_idx]  # [1, T, 3]
        order_hashes = []
        for order in range(2, MAX_NGRAM_SIZE + 1):
            mix = mixed[..., 0]
            for off in range(1, order):
                mix = torch.bitwise_xor(mix, mixed[..., off])
            moduli = primes[layer_idx, order - 2]  # [8]
            order_hashes.append(mix.unsqueeze(-1) % moduli)
        layer_h = torch.cat(order_hashes, dim=-1).squeeze(0)  # [T, 16]
        if offsets is not None:
            layer_h = layer_h + offsets[layer_idx]
        per_layer.append(layer_h)
    hash_ids = torch.stack(per_layer, dim=1)  # [T, L, 16]
    hash_ids = hash_ids.masked_fill(~ple_mask[:, None, None], -1)
    return hash_ids, ple_mask


def _build_cell_inputs(spec: dict, seed_base: int, device: torch.device):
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
    input_ids = torch.randint(0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32)
    if spec.get("include_specials") and n >= 12:
        input_ids[0::11] = PAD_ID
        input_ids[1::11] = IMAGE_TOKEN_ID
        input_ids[2::11] = VIDEO_TOKEN_ID
    if spec.get("include_oob") and n >= 16:
        input_ids[3::13] = LOOKUP_TABLE_SIZE  # 120818
        input_ids[4::13] = VOCAB_SIZE - 1  # 120831
        input_ids[5::13] = -1
    if spec.get("multimodal_spans") and n >= 64:
        # Dense contiguous image and video placeholder spans followed by text transitions.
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
            # Cover every accept_len in 0..6 plus sentinel > last_pos.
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
    ) = _build_cell_inputs(cell.spec, cell.seed_base(), device)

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
        # Read-only verify must not mutate any slot in hist (including dummy).
        assert torch.equal(hist, hist_before)
    else:
        # Dummy row write order is unspecified; every live slot must match bit-for-bit.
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


def test_chunked_prefill_and_decode_match_hf_ground_truth():
    """Chunked prefill (1, 2, 3, 512, ...) + decode matches one-shot HF math bit-for-bit."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(2026)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=777)

    total_len = 2055
    seq = torch.randint(0, LOOKUP_TABLE_SIZE, (total_len,), generator=gen, device=device, dtype=torch.int32)
    # Inject specials across chunk boundaries (positions 0, 1, 2, 5, 6, 511, 512, 513, etc.).
    seq[0] = PAD_ID
    seq[5] = IMAGE_TOKEN_ID
    seq[6] = IMAGE_TOKEN_ID
    seq[511] = IMAGE_TOKEN_ID
    seq[512] = VIDEO_TOKEN_ID
    seq[513] = 42
    seq[1024] = LOOKUP_TABLE_SIZE + 5  # out-of-table vocab id -> maps to lookup_table[PAD_ID]
    seq[1025] = VOCAB_SIZE - 1

    hf_hash_local, hf_mask = _hf_ground_truth(seq, lookup_table, mults, primes, offsets=None)
    hf_hash_flat, _ = _hf_ground_truth(seq, lookup_table, mults, primes, offsets=offsets)

    pool_slots = 64
    slot_id = 37
    hist_local = torch.full((pool_slots + 1, 2), -999, dtype=torch.int32, device=device)
    hist_flat = hist_local.clone()
    req_slot = torch.full((8,), pool_slots, dtype=torch.int32, device=device)
    req_slot[0] = slot_id

    # Exercise 1-tok, 2-tok, 3-tok, 512-tok chunks, then 1-tok decode tail.
    chunk_sizes = [1, 1, 2, 3, 505, 512, 512, 512, 1, 1, 1, 1, 1, 1, 1]
    assert sum(chunk_sizes) == total_len

    out_local, out_flat, out_mask = [], [], []
    cursor = 0
    for csz in chunk_sizes:
        ids = seq[cursor : cursor + csz].contiguous()
        pos = torch.arange(cursor, cursor + csz, device=device, dtype=torch.int32)
        tok_req = torch.zeros((csz,), device=device, dtype=torch.int32)
        h_loc, m_loc = engram_hash_lookback(
            ids, pos, tok_req, req_slot, lookup_table, hist_local, mults, primes,
            pad_id=PAD_ID, image_token_id=IMAGE_TOKEN_ID, video_token_id=VIDEO_TOKEN_ID,
            head_offsets=None, layer_major=False, update_history=True,
        )
        h_flt, m_flt = engram_hash_lookback(
            ids, pos, tok_req, req_slot, lookup_table, hist_flat, mults, primes,
            pad_id=PAD_ID, image_token_id=IMAGE_TOKEN_ID, video_token_id=VIDEO_TOKEN_ID,
            head_offsets=offsets, layer_major=True, update_history=True,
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
def test_dflash_verify_read_only_and_partial_accept_matches_hf(accept_len):
    """DFlash 6-row verify leaves committed history untouched; post-accept commit preserves
    exact lookback for every accept_len in 0..6 (including accept_len=1 preserving pos-1)."""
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

    # Step 1: prefill prompt.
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

    # Step 2: 6-row DFlash verify (read-only: update_history=False).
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
    # Committed history must be strictly unchanged before accept!
    assert torch.equal(hist, hist_after_prompt)

    hf_verify_all, hf_verify_mask_all = _hf_ground_truth(
        torch.cat([prompt, verify_block]), lookup_table, mults, primes, offsets=offsets
    )
    assert torch.equal(got_verify, hf_verify_all[prompt_len:])
    assert torch.equal(got_verify_mask, hf_verify_mask_all[prompt_len:])

    # Step 3: post-accept selective commit of `accept_len` tokens.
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

    # Step 4: next 6-row verify starting right after the accepted prefix.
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
    hf_next_all, hf_next_mask_all = _hf_ground_truth(
        torch.cat([accepted_seq, next_block]), lookup_table, mults, primes, offsets=offsets
    )
    assert torch.equal(got_next, hf_next_all[next_start:])
    assert torch.equal(got_next_mask, hf_next_mask_all[next_start:])


def test_cuda_graph_capture_and_replay():
    """Verify CUDA-graph capture & replay of verify lookback + selective commit on fresh inputs."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(4242)
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=4242)
    pool_slots, reqs, per = 512, 64, 6
    n = reqs * per

    input_ids = torch.randint(0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32)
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

    # Warmup JIT before capture.
    engram_hash_lookback(
        input_ids, positions, tok_req, req_slot, lookup_table, hist, mults, primes,
        head_offsets=offsets, layer_major=True, update_history=False,
    )
    engram_history_commit(
        input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
        pad_id=PAD_ID, commit_end_pos=commit_end_pos,
    )
    torch.cuda.synchronize()

    # Capture both verify hash (read-only) and selective commit in one CUDA graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_hash, out_mask = engram_hash_lookback(
            input_ids, positions, tok_req, req_slot, lookup_table, hist, mults, primes,
            head_offsets=offsets, layer_major=True, update_history=False,
        )
        engram_history_commit(
            input_ids, positions, tok_req, req_slot, lookup_table, hist,
            pad_id=PAD_ID, commit_end_pos=commit_end_pos,
        )

    # Replay on brand-new inputs and commit_end_pos.
    new_ids = torch.randint(0, LOOKUP_TABLE_SIZE, (n,), generator=gen, device=device, dtype=torch.int32)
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
        new_ids, new_pos, tok_req, req_slot, lookup_table, ref_hist, mults, primes,
        head_offsets=offsets, layer_major=True, update_history=False,
    )
    engram_history_commit.reference(
        new_ids, new_pos, tok_req, req_slot, lookup_table, ref_hist,
        pad_id=PAD_ID, commit_end_pos=new_commit,
    )

    assert torch.equal(out_hash, ref_hash)
    assert torch.equal(out_mask, ref_mask)
    assert torch.equal(hist[:pool_slots], ref_hist[:pool_slots])


def test_int64_overflow_and_large_positions():
    """Signed int64 wraparound in `c * mult` and large positions (1M+) match PyTorch `%` bit-for-bit."""
    device = _device()
    lookup_table, _, primes, offsets = _make_lookup_and_params(device, seed=888)
    # Deliberately choose huge odd int64 multipliers that overflow int64 when multiplied by 92619.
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
        input_ids, positions, tok_req, req_slot, lookup_table, hist_ref, huge_mults, primes,
        head_offsets=offsets,
    )
    got_h, got_m = engram_hash_lookback(
        input_ids, positions, tok_req, req_slot, lookup_table, hist, huge_mults, primes,
        head_offsets=offsets,
    )
    assert torch.equal(got_h, ref_h)
    assert torch.equal(got_m, ref_m)
    assert (got_h >= 0).all()


def test_is_valid_refuses_silent_failures():
    """Demonstrate unguarded silent wrong answers, then prove `is_valid` refuses each."""
    device = _device()
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=314)
    n = 6
    input_ids = torch.arange(10, 10 + n, device=device, dtype=torch.int32)
    positions = torch.arange(100, 100 + n, device=device, dtype=torch.int32)
    tok_req = torch.zeros((n,), device=device, dtype=torch.int32)
    req_slot = torch.tensor([0, 1], device=device, dtype=torch.int32)
    hist = torch.tensor([[11, 22], [33, 44], [0, 0]], dtype=torch.int32, device=device)

    # 1. Unguarded ring=1 silently aliases (pos-2)%1 == (pos-1)%1 and gives wrong trigram hashes.
    hist_ring1 = torch.tensor([[11], [33], [0]], dtype=torch.int32, device=device)
    wrong_h, _ = engram_hash_lookback(
        input_ids[:1], positions[:1], tok_req[:1], req_slot, lookup_table, hist_ring1,
        mults, primes, update_history=False,
    )
    right_h, _ = engram_hash_lookback(
        input_ids[:1], positions[:1], tok_req[:1], req_slot, lookup_table, hist,
        mults, primes, update_history=False,
    )
    assert not torch.equal(wrong_h[:, :, 8:], right_h[:, :, 8:])

    # 2. Unguarded non-contiguous hist silently reads transposed elements.
    hist_nc = hist.t()
    assert not hist_nc.is_contiguous()
    # Build a valid shape [3, 2] non-contiguous view by slicing strided buffer.
    hist_strided = torch.zeros((3, 4), dtype=torch.int32, device=device)
    hist_strided[:, ::2] = hist
    hist_bad = hist_strided[:, ::2]
    assert hist_bad.shape == hist.shape and not hist_bad.is_contiguous()
    wrong_nc, _ = engram_hash_lookback(
        input_ids[:1], positions[:1], tok_req[:1], req_slot, lookup_table, hist_bad,
        mults, primes, update_history=False,
    )
    assert not torch.equal(wrong_nc, right_h)

    # Guard checks via validating().
    with validating(engram_hash_lookback):
        # Valid call succeeds.
        engram_hash_lookback(
            input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
            mults, primes, head_offsets=offsets, update_history=False,
        )
        # Ring narrower than max_n - 1.
        with pytest.raises(AssertionError, match="ring width"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist_ring1,
                mults, primes, update_history=False,
            )
        # Non-contiguous hist.
        with pytest.raises(AssertionError, match="contiguous"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist_bad,
                mults, primes, update_history=False,
            )
        # Wrong head_offsets shape.
        with pytest.raises(AssertionError, match="head_offsets shape"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
                mults, primes, head_offsets=offsets[:, :8].contiguous(), update_history=False,
            )
        # Out-of-range pad_id.
        with pytest.raises(AssertionError, match="pad_id"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
                mults, primes, pad_id=LOOKUP_TABLE_SIZE, update_history=False,
            )
        # Mismatched positions length.
        with pytest.raises(AssertionError, match="positions shape"):
            engram_hash_lookback(
                input_ids, positions[:-1], tok_req, req_slot, lookup_table, hist.clone(),
                mults, primes, update_history=False,
            )
        # Wrong mults dtype (int32 instead of int64).
        with pytest.raises(AssertionError, match="int64"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
                mults.to(torch.int32), primes, update_history=False,
            )
        # Mismatched commit_end_pos shape.
        with pytest.raises(AssertionError, match="commit_end_pos shape"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
                mults, primes, commit_end_pos=torch.zeros((1,), dtype=torch.int32, device=device),
            )
        # Hist with fewer than 2 rows (no dummy row separate from live slot 0).
        with pytest.raises(AssertionError, match="dummy slot"):
            engram_hash_lookback(
                input_ids, positions, tok_req, req_slot, lookup_table, hist[:1].contiguous(),
                mults, primes, update_history=False,
            )

    with validating(engram_history_commit):
        engram_history_commit(
            input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
            pad_id=PAD_ID, commit_end_pos=torch.full((2,), 103, dtype=torch.int32, device=device),
        )
        with pytest.raises(AssertionError, match="contiguous"):
            engram_history_commit(
                input_ids, positions, tok_req, req_slot, lookup_table, hist_bad,
                pad_id=PAD_ID,
            )
        with pytest.raises(AssertionError, match="commit_end_pos shape"):
            engram_history_commit(
                input_ids, positions, tok_req, req_slot, lookup_table, hist.clone(),
                pad_id=PAD_ID, commit_end_pos=torch.zeros((1,), dtype=torch.int32, device=device),
            )


def test_empty_step_noop():
    """Zero-token step returns empty tensors without mutating hist."""
    device = _device()
    lookup_table, mults, primes, offsets = _make_lookup_and_params(device, seed=101)
    empty = torch.empty((0,), dtype=torch.int32, device=device)
    req_slot = torch.tensor([0], dtype=torch.int32, device=device)
    hist = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32, device=device)
    hist_before = hist.clone()

    got_h, got_m = engram_hash_lookback(
        empty, empty, empty, req_slot, lookup_table, hist, mults, primes,
        head_offsets=offsets, layer_major=True, update_history=True,
    )
    assert got_h.shape == (0, 4, 16) and got_h.dtype == torch.int64
    assert got_m.shape == (0,) and got_m.dtype == torch.bool
    assert torch.equal(hist, hist_before)

    out_hist = engram_history_commit(empty, empty, empty, req_slot, lookup_table, hist)
    assert out_hist is hist and torch.equal(hist, hist_before)

    # Also exercise n=1 and dummy=1 (hist.shape[0]==2) Triton scalar specializations.
    one_id = torch.tensor([42], dtype=torch.int32, device=device)
    one_pos = torch.tensor([5], dtype=torch.int32, device=device)
    one_req = torch.tensor([0], dtype=torch.int32, device=device)
    hist_ref = hist.clone()
    ref_h, ref_m = engram_hash_lookback.reference(
        one_id, one_pos, one_req, req_slot, lookup_table, hist_ref, mults, primes,
        head_offsets=offsets, update_history=True,
    )
    got_h, got_m = engram_hash_lookback(
        one_id, one_pos, one_req, req_slot, lookup_table, hist, mults, primes,
        head_offsets=offsets, update_history=True,
    )
    assert torch.equal(got_h, ref_h) and torch.equal(got_m, ref_m)
    assert torch.equal(hist[:1], hist_ref[:1])
