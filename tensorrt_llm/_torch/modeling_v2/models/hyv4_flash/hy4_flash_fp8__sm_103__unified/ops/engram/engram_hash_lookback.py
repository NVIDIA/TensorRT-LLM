# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash Engram bigram+trigram lookback XOR hashing and per-request history ring.

Adapted from `deepseek_v41/ops/engram/engram_lookback_hash.py` (Apache-2.0, NVIDIA),
matching HuggingFace `HYV4FlashEngramLayer` / `HYV4FlashModel.build_ple_inputs` and
SGLang `FlashEngramHasher` (PR #51159) for `HYV4FlashForConditionalGeneration`:

- Checkpoint normalized-vocabulary `lookup_table` (120,818 int32 entries; token ids
  outside `[0, len(lookup_table))` — including vocab padding `[120818, 120832)` — map
  to `lookup_table[pad_id]` where `pad_id = 120002`).
- Per-layer odd int64 multipliers drawn from `np.random.default_rng(seed + 10007 * layer_id)`
  for 1-based Engram layer ids `(2, 12, 22, 32)` (0-based backbone layers `(1, 11, 21, 31)`).
- Per-layer, per-head prime moduli (16 heads = 8 bigram + 8 trigram) and optional
  per-head table offsets for direct flat indexing into the pinned-host UVA table.
- Visual token (`image_token_id = 120120`, `video_token_id = 120124`) and pad token
  (`pad_id = 120002`) masking: masked rows produce `engram_mask = False` and
  `hash_ids = -1` while still participating in lookback and history for subsequent
  text tokens, matching HF `build_ple_inputs`.
- Tiled Triton kernels supporting arbitrary row counts (`1..8192` and beyond) with
  a CUDA-graph-safe per-request `RING`-token history ring (`RING >= 2`, default `2`),
  read-only verify lookback (`update_history=False`), and selective post-accept
  commit (`commit_end_pos` / `engram_history_commit`) for DFlash 6-row verification.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Hy4-Flash checkpoint Engram constants (verified against config.json & safetensors).
ENGRAM_LAYER_IDS: tuple[int, ...] = (2, 12, 22, 32)
MAX_NGRAM_SIZE: int = 3
HEADS_PER_NGRAM: int = 8
TOTAL_HASH_HEADS: int = (MAX_NGRAM_SIZE - 1) * HEADS_PER_NGRAM
LOOKUP_TABLE_SIZE: int = 120818
VOCAB_SIZE: int = 120832
PAD_ID: int = 120002
IMAGE_TOKEN_ID: int = 120120
VIDEO_TOKEN_ID: int = 120124
VISUAL_TOKEN_IDS: tuple[int, int] = (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID)
ENGRAM_SEED: int = 0
DEFAULT_RING_SIZE: int = 2

#: Exact per-layer prime moduli `[4, 2, 8]` from checkpoint `config.json`.
ENGRAM_LAYER_HEAD_VOCAB_SIZES: tuple[tuple[tuple[int, ...], ...], ...] = (
    # Layer 2 (0-based layer 1)
    (
        (10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147),
        (10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259),
    ),
    # Layer 12 (0-based layer 11)
    (
        (10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453),
        (10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571),
    ),
    # Layer 22 (0-based layer 21)
    (
        (10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747),
        (10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903),
    ),
    # Layer 32 (0-based layer 31)
    (
        (10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057),
        (10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201),
    ),
)


def draw_hash_multipliers(
    compressed_vocab_size: int,
    layer_ids: Sequence[int] = ENGRAM_LAYER_IDS,
    ngram_size: int = MAX_NGRAM_SIZE,
    seed: int = ENGRAM_SEED,
) -> torch.Tensor:
    """Draw odd int64 multipliers matching HF `HYV4FlashEngramLayer.draw_hash_multipliers`."""
    half_bound = max(1, np.iinfo(np.int64).max // int(compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(int(seed) + 10007 * int(layer_id))
        drawn = generator.integers(0, half_bound, size=ngram_size, dtype=np.int64)
        rows.append(drawn * 2 + 1)
    return torch.tensor(np.stack(rows), dtype=torch.int64)


def compute_head_offsets(primes: torch.Tensor) -> torch.Tensor:
    """Compute per-layer flat table head offsets `[L, (MAX_N - 1) * H]` matching HF `head_offsets`."""
    flat = primes.reshape(primes.shape[0], -1).to(torch.int64)
    zeros = torch.zeros((flat.shape[0], 1), dtype=torch.int64, device=flat.device)
    return torch.cat([zeros, flat[:, :-1]], dim=1).cumsum(dim=1).contiguous()


def _choose_block_n(n: int) -> int:
    if n <= 16:
        return 16
    if n <= 64:
        return 64
    if n <= 512:
        return 128
    return 256


@triton.jit
def _floor_mod(x, p):
    r = x % p
    return tl.where(r < 0, r + p, r)


@triton.jit
def _compressed(ids_ptr, lookup_ptr, j, ok, table_size, pad_id):
    t = tl.load(ids_ptr + j, mask=ok, other=pad_id).to(tl.int64)
    in_range = (t >= 0) & (t < table_size)
    safe_t = tl.where(in_range, t, pad_id)
    return tl.load(lookup_ptr + safe_t, mask=ok, other=0).to(tl.int64)


@triton.jit
def _slot(tok_req_ptr, req_slot_ptr, j, ok):
    req = tl.load(tok_req_ptr + j, mask=ok, other=0).to(tl.int64)
    return tl.load(req_slot_ptr + req, mask=ok, other=0).to(tl.int64)


@triton.jit
def _engram_hash_kernel(
    ids_ptr,  # [n] int32/int64 raw token ids
    pos_ptr,  # [n] int32/int64 1D sequential positions per request
    tok_req_ptr,  # [n] int32/int64 request index per token
    req_slot_ptr,  # [R] int32/int64 history ring slot per request
    lookup_ptr,  # [V_tbl] int32/int64 normalized vocabulary table
    hist_ptr,  # [S + 1, RING] int32 compressed-token lookback ring (read-only here)
    mults_ptr,  # [L, MAX_N] int64 per-layer odd multipliers
    primes_ptr,  # [L, MAX_N - 1, H] int64 per-head prime moduli
    offsets_ptr,  # [L, (MAX_N - 1) * H] int64 per-head table offsets (unused when !HAS_OFFSETS)
    out_ptr,  # [n, L, COLS] or [L, n, COLS] int64 hash ids (-1 where masked)
    mask_ptr,  # [n] bool engram_mask (True where token owns an n-gram)
    n,
    table_size,
    pad_id,
    image_token_id,
    video_token_id,
    RING: tl.constexpr,
    MAX_N: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LAYER_MAJOR: tl.constexpr,
    HAS_OFFSETS: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n
    r = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    ok = r < n_i64

    raw_id = tl.load(ids_ptr + r, mask=ok, other=pad_id).to(tl.int64)
    is_masked = (
        (raw_id == pad_id)
        | ((image_token_id >= 0) & (raw_id == image_token_id))
        | ((video_token_id >= 0) & (raw_id == video_token_id))
    )
    if layer == 0:
        tl.store(mask_ptr + r, ~is_masked, mask=ok)

    in_range0 = (raw_id >= 0) & (raw_id < table_size)
    c0 = tl.load(lookup_ptr + tl.where(in_range0, raw_id, pad_id), mask=ok, other=0).to(tl.int64)
    pad_comp = tl.load(lookup_ptr + pad_id).to(tl.int64)

    pos = tl.load(pos_ptr + r, mask=ok, other=0).to(tl.int64)
    slot = _slot(tok_req_ptr, req_slot_ptr, r, ok)

    rolling = c0 * tl.load(mults_ptr + layer * MAX_N)

    h = tl.arange(0, H_PAD).to(tl.int64)
    h_ok = h < H
    mask_2d = ok[:, None] & h_ok[None, :]
    COLS: tl.constexpr = (MAX_N - 1) * H
    if LAYER_MAJOR:
        row_base = (layer * n_i64 + r) * COLS
    else:
        row_base = r * (L * COLS) + layer * COLS

    for order in tl.static_range(1, MAX_N):
        pb = pos - order
        j = tl.maximum(r - order, 0)
        inside = (
            (r >= order)
            & (_slot(tok_req_ptr, req_slot_ptr, j, ok) == slot)
            & (tl.load(pos_ptr + j, mask=ok, other=-1).to(tl.int64) == pb)
        )
        cj = _compressed(ids_ptr, lookup_ptr, j, ok & inside, table_size, pad_id)
        ring_val = tl.load(
            hist_ptr + slot * RING + _floor_mod(pb, RING),
            mask=ok & (pb >= 0) & ~inside,
            other=0,
        ).to(tl.int64)
        v = tl.where(pb < 0, pad_comp, tl.where(inside, cj, ring_val))
        rolling = rolling ^ (v * tl.load(mults_ptr + layer * MAX_N + order))

        col_off = (order - 1) * H
        p = tl.load(primes_ptr + layer * COLS + col_off + h, mask=h_ok, other=1)
        hashed = _floor_mod(rolling[:, None], p[None, :])
        if HAS_OFFSETS:
            off = tl.load(offsets_ptr + layer * COLS + col_off + h, mask=h_ok, other=0)
            hashed = hashed + off[None, :]
        hashed = tl.where(is_masked[:, None], -1, hashed)
        tl.store(out_ptr + row_base[:, None] + col_off + h[None, :], hashed, mask=mask_2d)


@triton.jit
def _engram_ring_write_kernel(
    ids_ptr,
    pos_ptr,
    tok_req_ptr,
    req_slot_ptr,
    lookup_ptr,
    hist_ptr,
    commit_end_pos_ptr,  # [R] int32/int64 exclusive end position per request (unused when !HAS_COMMIT_END)
    n,
    table_size,
    pad_id,
    dummy,
    RING: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_COMMIT_END: tl.constexpr,
):
    """Write each request's last `RING` committed tokens into `hist`; all others write `dummy`."""
    pid_n = tl.program_id(0).to(tl.int64)
    n_i64 = tl.zeros((), dtype=tl.int64) + n
    dummy_i64 = tl.zeros((), dtype=tl.int64) + dummy
    r = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    ok = r < n_i64

    comp = _compressed(ids_ptr, lookup_ptr, r, ok, table_size, pad_id)
    pos = tl.load(pos_ptr + r, mask=ok, other=0).to(tl.int64)
    slot = _slot(tok_req_ptr, req_slot_ptr, r, ok)

    later = tl.minimum(r + RING, tl.maximum(n_i64 - 1, 0))
    s_l = _slot(tok_req_ptr, req_slot_ptr, later, ok)
    p_l = tl.load(pos_ptr + later, mask=ok, other=-1).to(tl.int64)

    if HAS_COMMIT_END:
        req = tl.load(tok_req_ptr + r, mask=ok, other=0).to(tl.int64)
        end_pos = tl.load(commit_end_pos_ptr + req, mask=ok, other=0).to(tl.int64)
        accepted = pos < end_pos
        last = accepted & (
            (r + RING >= n_i64) | (s_l != slot) | (p_l != pos + RING) | (p_l >= end_pos)
        )
    else:
        last = (r + RING >= n_i64) | (s_l != slot) | (p_l != pos + RING)

    dst = tl.where(last, slot, dummy_i64)
    tl.store(hist_ptr + dst * RING + _floor_mod(pos, RING), comp.to(tl.int32), mask=ok)


def _validate_ring_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    tok_req: torch.Tensor,
    req_slot: torch.Tensor,
    lookup_table: torch.Tensor,
    hist: torch.Tensor,
    pad_id: int,
    commit_end_pos: torch.Tensor | None,
    min_ring: int,
) -> None:
    assert input_ids.ndim == 1, f"input_ids must be 1D, got {tuple(input_ids.shape)}"
    n = input_ids.shape[0]
    assert positions.shape == (n,), f"positions shape {tuple(positions.shape)} != ({n},)"
    assert tok_req.shape == (n,), f"tok_req shape {tuple(tok_req.shape)} != ({n},)"
    assert req_slot.ndim == 1, f"req_slot must be 1D, got {tuple(req_slot.shape)}"
    assert lookup_table.ndim == 1, f"lookup_table must be 1D, got {tuple(lookup_table.shape)}"
    assert hist.ndim == 2, f"hist must be 2D [slots+1, ring], got {tuple(hist.shape)}"
    assert hist.shape[0] >= 2, (
        f"hist needs at least 1 live slot + 1 dummy slot, got {hist.shape[0]}"
    )
    assert hist.shape[1] >= min_ring, f"hist ring width {hist.shape[1]} < required {min_ring}"
    assert 0 <= pad_id < lookup_table.shape[0], (
        f"pad_id={pad_id} out of lookup_table range [0, {lookup_table.shape[0]})"
    )
    assert input_ids.dtype in (torch.int32, torch.int64), f"input_ids dtype {input_ids.dtype}"
    assert positions.dtype in (torch.int32, torch.int64), f"positions dtype {positions.dtype}"
    assert tok_req.dtype in (torch.int32, torch.int64), f"tok_req dtype {tok_req.dtype}"
    assert req_slot.dtype in (torch.int32, torch.int64), f"req_slot dtype {req_slot.dtype}"
    assert lookup_table.dtype in (torch.int32, torch.int64), (
        f"lookup_table dtype {lookup_table.dtype}"
    )
    assert hist.dtype == torch.int32, f"hist must be int32, got {hist.dtype}"
    assert all(
        t.is_contiguous() for t in (input_ids, positions, tok_req, req_slot, lookup_table, hist)
    ), "all tensor arguments must be contiguous"
    if commit_end_pos is not None:
        assert commit_end_pos.shape == req_slot.shape, (
            f"commit_end_pos shape {tuple(commit_end_pos.shape)} != req_slot {tuple(req_slot.shape)}"
        )
        assert commit_end_pos.dtype in (torch.int32, torch.int64), (
            f"commit_end_pos dtype {commit_end_pos.dtype}"
        )
        assert commit_end_pos.is_contiguous(), "commit_end_pos must be contiguous"


class EngramHashLookback(OpWrapper):
    """Hy4-Flash bigram+trigram lookback XOR hashing with per-request history ring.

    Returns ``(hash_ids, engram_mask)``:
    - ``hash_ids``: ``[n, L, (max_n - 1) * H]`` int64 hash ids (`-1` on pad/visual
      masked tokens; bucket-local ``[0, prime)`` when ``head_offsets is None``, or
      flat table indices ``bucket + head_offsets[l, col]`` when provided). With
      ``layer_major=True``, backed by a contiguous ``[L, n, cols]`` buffer returned
      transposed as ``[n, L, cols]`` so each Engram layer's ``hash_ids[:, l]`` is
      contiguous without copying.
    - ``engram_mask``: ``[n]`` contiguous bool mask (``False`` where ``input_ids``
      equals ``pad_id``, ``image_token_id``, or ``video_token_id``).

    When ``update_history=True``, also updates ``hist`` in place after all reads finish
    (writing only the last ``RING`` tokens per request, or the last ``RING`` tokens
    with ``pos < commit_end_pos[req]`` when ``commit_end_pos`` is given; earlier rows
    write the dummy row ``hist.shape[0] - 1``). Set ``update_history=False`` during
    DFlash 6-row verify forward so committed history is untouched until acceptance.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="decode single request (n=1), deep history lookback, pool_slots=512, ring=2",
            spec=dict(reqs=1, per=1, start=1024, pool_slots=512, ring=2),
        ),
        Cell(
            why="decode CUDA-graph batch (64 x 1 = 64 rows) with 8 dummy rows, pool_slots=512, ring=2",
            spec=dict(reqs=64, per=1, start=500, pool_slots=512, ring=2, dummy=8),
        ),
        Cell(
            why="dflash 6-row verify single request (1 x 6), read-only ring (update_history=False), pool_slots=512",
            spec=dict(reqs=1, per=6, start=300, pool_slots=512, ring=2, update_history=False),
        ),
        Cell(
            why=(
                "dflash 6-row verify max CUDA-graph batch (64 x 6 = 384) with dummy slots, "
                "read-only ring, pool_slots=512"
            ),
            spec=dict(
                reqs=64,
                per=6,
                start=900,
                pool_slots=512,
                ring=2,
                dummy=6,
                update_history=False,
                use_offsets=True,
            ),
        ),
        Cell(
            why="request start (pos=0,1,2) pad lookback + pad/visual [120002,120120,120124] + vocab>=120818 + neg ids",
            spec=dict(
                reqs=4,
                per=16,
                start=0,
                pool_slots=512,
                ring=2,
                include_specials=True,
                include_oob=True,
                use_offsets=True,
            ),
        ),
        Cell(
            why="chunked prefill 512-token chunk across chunk boundary (start=512), pool_slots=512, ring=2",
            spec=dict(reqs=1, per=512, start=512, pool_slots=512, ring=2, use_offsets=True),
        ),
        Cell(
            why="mixed batch: 257-tok prefill + 512-tok chunk + 16 decodes + 4 dummy (789 rows), pool_slots=1024",
            spec=dict(
                lengths=(257, 512) + (1,) * 20,
                starts=(0, 512) + tuple(100 + 17 * i for i in range(20)),
                pool_slots=1024,
                ring=2,
                dummy=4,
                include_specials=True,
                use_offsets=True,
            ),
        ),
        Cell(
            why="multimodal prefill (1024 rows) with dense image/video placeholder spans and head_offsets",
            spec=dict(
                reqs=2,
                per=512,
                start=0,
                pool_slots=512,
                ring=2,
                multimodal_spans=True,
                use_offsets=True,
            ),
        ),
        Cell(
            why="dflash selective commit_end_pos across mixed accept_lens (0..6) on 16 x 6 = 96 rows",
            spec=dict(
                reqs=16,
                per=6,
                start=400,
                pool_slots=512,
                ring=2,
                dummy=2,
                commit_accept_lens=True,
                use_offsets=True,
            ),
        ),
        Cell(
            why="envelope max: 8192-row prefill across 8 requests, scattered slots in 1024-slot pool, ring=2",
            spec=dict(
                reqs=8,
                per=1024,
                start=0,
                pool_slots=1024,
                ring=2,
                include_specials=True,
                include_oob=True,
                use_offsets=True,
            ),
        ),
    )

    note = """
    JIT-compiled Triton kernels (`_engram_hash_kernel` and companion `_engram_ring_write_kernel`)
    compiled for sm_103. Exact integer arithmetic: gated bit-for-bit against `reference` (which
    matches HF `HYV4FlashEngramLayer.hash_ngrams` + `HYV4FlashModel.build_ple_inputs`) across
    rows 1..8192, both `layer_major=False/True`, bucket-local and flat `head_offsets`, chunk
    boundaries, multimodal visual spans (`120120`, `120124`), `pad_id=120002`, out-of-table
    vocab ids `[120818, 120832)`, and DFlash 6-row read-only verify + selective post-accept commit.

    Preconditions:
    - Live requests in a single step own distinct slots in `[0, hist.shape[0] - 1)`; padded
      CUDA-graph rows share the dummy slot `hist.shape[0] - 1`.
    - Each request's tokens within a step are contiguous rows with consecutive 1D positions.
    - All tensor inputs are contiguous; `hist` is `int32` `[slots + 1, ring]` with `ring >= max_n - 1`;
      `mults`, `primes`, and optional `head_offsets` are `int64`; `0 <= pad_id < lookup_table.shape[0]`.
      Violations silently produce wrong hashes or OOB reads and are guarded by `is_valid`.
    - `tok_req` values must lie in `[0, req_slot.shape[0])` and `req_slot` values in `[0, hist.shape[0])`
      (data values, not checked by `is_valid`).

    Index boundaries: all row, slot, and pointer index math in both Triton kernels runs in `int64`;
    `n=8192` (`8192 * 4 * 16 = 524,288` output elements) is far below 2^31. Signed `int64`
    overflow from arbitrary multipliers uses `_floor_mod` to match PyTorch `%` bit-for-bit.
    CUDA-graph capture verified for both read-only verify (`update_history=False`) + selective
    commit and normal `update_history=True` paths (no host sync, static shapes).

    Uncertified: architectures other than `sm_103`, `max_ngram_size != 3`, `heads_per_ngram != 8`,
    `ring > 2`, and `n > 8192` rows per step.
    """

    def __call__(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        mults: torch.Tensor,
        primes: torch.Tensor,
        pad_id: int = PAD_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        video_token_id: int = VIDEO_TOKEN_ID,
        head_offsets: torch.Tensor | None = None,
        layer_major: bool = False,
        update_history: bool = True,
        commit_end_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = input_ids.shape[0]
        layers, max_n = mults.shape
        heads = primes.shape[-1]
        cols = (max_n - 1) * heads
        shape = (layers, n, cols) if layer_major else (n, layers, cols)
        out = torch.empty(shape, dtype=torch.int64, device=input_ids.device)
        mask = torch.empty((n,), dtype=torch.bool, device=input_ids.device)
        if n:
            block_n = _choose_block_n(n)
            h_pad = triton.next_power_of_2(heads)
            grid_n = triton.cdiv(n, block_n)
            has_offsets = head_offsets is not None
            offsets_arg = head_offsets if has_offsets else primes
            _engram_hash_kernel[(grid_n, layers)](
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist,
                mults,
                primes,
                offsets_arg,
                out,
                mask,
                n,
                lookup_table.shape[0],
                pad_id,
                image_token_id,
                video_token_id,
                RING=hist.shape[1],
                MAX_N=max_n,
                L=layers,
                H=heads,
                H_PAD=h_pad,
                BLOCK_N=block_n,
                LAYER_MAJOR=layer_major,
                HAS_OFFSETS=has_offsets,
                num_warps=4,
            )
            if update_history:
                has_commit_end = commit_end_pos is not None
                commit_arg = commit_end_pos if has_commit_end else req_slot
                # MV2-EXCEPTION(op): ring write is the hash's companion history update
                # (separate launch on same stream guarantees all hist reads finish first).
                _engram_ring_write_kernel[(grid_n,)](
                    input_ids,
                    positions,
                    tok_req,
                    req_slot,
                    lookup_table,
                    hist,
                    commit_arg,
                    n,
                    lookup_table.shape[0],
                    pad_id,
                    hist.shape[0] - 1,
                    RING=hist.shape[1],
                    BLOCK_N=block_n,
                    HAS_COMMIT_END=has_commit_end,
                    num_warps=4,
                )
        return (out.transpose(0, 1) if layer_major else out), mask

    def reference(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        mults: torch.Tensor,
        primes: torch.Tensor,
        pad_id: int = PAD_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        video_token_id: int = VIDEO_TOKEN_ID,
        head_offsets: torch.Tensor | None = None,
        layer_major: bool = False,
        update_history: bool = True,
        commit_end_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plain PyTorch reference matching HF `HYV4FlashEngramLayer.hash_ngrams` + `build_ple_inputs`.

        `layer_major` controls storage layout of `__call__` only; values are identical.
        """
        del layer_major
        ring = hist.shape[1]
        layers, max_n = mults.shape
        heads = primes.shape[-1]
        n = input_ids.shape[0]
        device = input_ids.device
        if n == 0:
            return (
                torch.empty((0, layers, (max_n - 1) * heads), dtype=torch.int64, device=device),
                torch.empty((0,), dtype=torch.bool, device=device),
            )

        raw = input_ids.to(torch.int64)
        table_size = lookup_table.shape[0]
        pad_comp = lookup_table[pad_id].to(torch.int64)
        in_range = (raw >= 0) & (raw < table_size)
        comp = lookup_table[torch.where(in_range, raw, pad_id)].to(torch.int64)

        is_masked = raw == pad_id
        if image_token_id >= 0:
            is_masked = is_masked | (raw == image_token_id)
        if video_token_id >= 0:
            is_masked = is_masked | (raw == video_token_id)
        engram_mask = ~is_masked

        req = tok_req.to(torch.int64)
        slot = req_slot[req].to(torch.int64)
        pos = positions.to(torch.int64)
        rows = torch.arange(n, device=device, dtype=torch.int64)

        cols = [comp]
        for back in range(1, max_n):
            pb = pos - back
            j = (rows - back).clamp_min(0)
            inside = (rows >= back) & (slot[j] == slot) & (pos[j] == pb)
            from_ring = hist[slot, pb % ring].to(torch.int64)
            v = torch.where(inside, comp[j], from_ring)
            cols.append(torch.where(pb < 0, pad_comp, v))

        if update_history:
            later = (rows + ring).clamp_max(max(n - 1, 0))
            if commit_end_pos is not None:
                end_pos = commit_end_pos[req].to(torch.int64)
                accepted = pos < end_pos
                last = accepted & (
                    (rows + ring >= n)
                    | (slot[later] != slot)
                    | (pos[later] != pos + ring)
                    | (pos[later] >= end_pos)
                )
            else:
                last = (rows + ring >= n) | (slot[later] != slot) | (pos[later] != pos + ring)
            dst = torch.where(last, slot, hist.shape[0] - 1)
            hist[dst, pos % ring] = comp.to(hist.dtype)

        toks = torch.stack(cols, dim=-1)  # [n, max_n]
        prods = toks.unsqueeze(1) * mults.unsqueeze(0)  # [n, L, max_n]
        rolling = prods[..., 0]
        hashes = []
        for i in range(1, max_n):
            rolling = torch.bitwise_xor(rolling, prods[..., i])
            hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1].unsqueeze(0))
        hash_ids = torch.cat(hashes, dim=-1)  # [n, L, (max_n - 1) * H]
        if head_offsets is not None:
            hash_ids = hash_ids + head_offsets.unsqueeze(0)
        hash_ids = hash_ids.masked_fill(is_masked[:, None, None], -1)
        return hash_ids, engram_mask

    def is_valid(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        mults: torch.Tensor,
        primes: torch.Tensor,
        pad_id: int = PAD_ID,
        image_token_id: int = IMAGE_TOKEN_ID,
        video_token_id: int = VIDEO_TOKEN_ID,
        head_offsets: torch.Tensor | None = None,
        layer_major: bool = False,
        update_history: bool = True,
        commit_end_pos: torch.Tensor | None = None,
    ) -> None:
        del image_token_id, video_token_id, layer_major, update_history
        assert mults.ndim == 2 and mults.shape[1] >= 2, (
            f"mults must be [L, max_n] with max_n >= 2, got {tuple(mults.shape)}"
        )
        layers, max_n = mults.shape
        _validate_ring_inputs(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist,
            pad_id,
            commit_end_pos,
            min_ring=max_n - 1,
        )
        assert primes.ndim == 3 and primes.shape[:2] == (layers, max_n - 1), (
            f"primes shape {tuple(primes.shape)} incompatible with mults {tuple(mults.shape)}"
        )
        assert primes.shape[2] >= 1, "primes must have at least 1 head"
        assert mults.dtype == torch.int64 and primes.dtype == torch.int64, (
            f"mults ({mults.dtype}) and primes ({primes.dtype}) must be int64"
        )
        assert mults.is_contiguous() and primes.is_contiguous(), (
            "mults and primes must be contiguous"
        )
        if head_offsets is not None:
            expected = (layers, (max_n - 1) * primes.shape[2])
            assert head_offsets.shape == expected, (
                f"head_offsets shape {tuple(head_offsets.shape)} != {expected}"
            )
            assert head_offsets.dtype == torch.int64, (
                f"head_offsets must be int64, got {head_offsets.dtype}"
            )
            assert head_offsets.is_contiguous(), "head_offsets must be contiguous"


class EngramHistoryCommit(OpWrapper):
    """Companion CUDA-graph-safe history ring commit after DFlash verify acceptance.

    Writes each request's last ``RING`` accepted tokens (those with ``pos < commit_end_pos[req]``
    when ``commit_end_pos`` is provided, or all tokens of the step otherwise) into ``hist`` in
    place without recomputing n-gram hashes, and returns ``hist``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="dflash verify post-accept commit: 1 req x 6 rows, accept_len=1 preserves pos-1 in 2-token ring",
            spec=dict(reqs=1, per=6, start=300, pool_slots=512, ring=2, accept_lens=(1,)),
        ),
        Cell(
            why="dflash verify post-accept commit: 64 reqs x 6 rows (384), mixed accept_lens 0..6 + dummy rows",
            spec=dict(
                reqs=64, per=6, start=900, pool_slots=512, ring=2, dummy=6, mixed_accept=True
            ),
        ),
        Cell(
            why="prefill 8192-row full commit across 8 requests, scattered slots in 1024-slot pool, ring=2",
            spec=dict(reqs=8, per=1024, start=0, pool_slots=1024, ring=2, full_commit=True),
        ),
    )

    note = """
    Single-launch Triton kernel (`_engram_ring_write_kernel`) compiled for sm_103.
    Exact integer ring update: gated bit-for-bit against `reference` across accept lengths
    0..6 (including partial acceptance preserving prior ring entries) and full 8192-row commits.
    CUDA-graph capture safe (no host sync, static shapes).
    """

    def __call__(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        pad_id: int = PAD_ID,
        commit_end_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = input_ids.shape[0]
        if n:
            block_n = _choose_block_n(n)
            grid_n = triton.cdiv(n, block_n)
            has_commit_end = commit_end_pos is not None
            commit_arg = commit_end_pos if has_commit_end else req_slot
            _engram_ring_write_kernel[(grid_n,)](
                input_ids,
                positions,
                tok_req,
                req_slot,
                lookup_table,
                hist,
                commit_arg,
                n,
                lookup_table.shape[0],
                pad_id,
                hist.shape[0] - 1,
                RING=hist.shape[1],
                BLOCK_N=block_n,
                HAS_COMMIT_END=has_commit_end,
                num_warps=4,
            )
        return hist

    def reference(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        pad_id: int = PAD_ID,
        commit_end_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Plain PyTorch reference for in-place history ring commit."""
        n = input_ids.shape[0]
        if n == 0:
            return hist
        ring = hist.shape[1]
        raw = input_ids.to(torch.int64)
        table_size = lookup_table.shape[0]
        in_range = (raw >= 0) & (raw < table_size)
        comp = lookup_table[torch.where(in_range, raw, pad_id)].to(torch.int64)
        req = tok_req.to(torch.int64)
        slot = req_slot[req].to(torch.int64)
        pos = positions.to(torch.int64)
        rows = torch.arange(n, device=input_ids.device, dtype=torch.int64)
        later = (rows + ring).clamp_max(max(n - 1, 0))
        if commit_end_pos is not None:
            end_pos = commit_end_pos[req].to(torch.int64)
            accepted = pos < end_pos
            last = accepted & (
                (rows + ring >= n)
                | (slot[later] != slot)
                | (pos[later] != pos + ring)
                | (pos[later] >= end_pos)
            )
        else:
            last = (rows + ring >= n) | (slot[later] != slot) | (pos[later] != pos + ring)
        dst = torch.where(last, slot, hist.shape[0] - 1)
        hist[dst, pos % ring] = comp.to(hist.dtype)
        return hist

    def is_valid(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        tok_req: torch.Tensor,
        req_slot: torch.Tensor,
        lookup_table: torch.Tensor,
        hist: torch.Tensor,
        pad_id: int = PAD_ID,
        commit_end_pos: torch.Tensor | None = None,
    ) -> None:
        _validate_ring_inputs(
            input_ids,
            positions,
            tok_req,
            req_slot,
            lookup_table,
            hist,
            pad_id,
            commit_end_pos,
            min_ring=1,
        )


engram_hash_lookback = EngramHashLookback()
engram_history_commit = EngramHistoryCommit()
