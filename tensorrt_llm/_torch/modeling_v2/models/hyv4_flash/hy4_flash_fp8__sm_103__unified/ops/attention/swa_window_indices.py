# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Materialize ``[T, W]`` causal sliding-window physical KV slot indices in one Triton launch.

For Hy4-Flash's 30 sliding-window Gated MLA layers (``window_size = 512``, ``tokens_per_block = 64``,
``max_seq_len = 5120``), attention runs via FlashInfer's sparse MLA decode kernel over the paged
latent KV pool allocated by ``KVCacheManagerV2``. Each query row ``t`` at logical position
``pos = positions[t]`` attends to the causal sliding window ``[max(0, pos - (window_size - 1)), pos]``.

This op translates each window position into its flat physical KV token slot index
``page * tokens_per_block + offset`` (int32), left-aligned in columns ``0 .. count - 1`` with
``count = min(pos + 1, window_size)`` and ``-1`` padding in columns ``count .. window_size - 1``
(and ``-1`` for any unmapped ``BAD_PAGE_INDEX < 0`` page entry or padded query row with
``positions[t] < 0`` or out-of-range ``request_ids[t]``).

Supports both:
- **Linear SWA page indexing** (``cyclic_window_size = 0``, the ``KVCacheManagerV2`` convention):
  ``blk = logical_pos // tokens_per_block``, ``off = logical_pos % tokens_per_block``.
- **Circular (cyclic) SWA page indexing** (``cyclic_window_size > 0``, matching ``KVBlockArray``
  cyclic window wrapping): ``mapped = logical_pos % cyclic_window_size``,
  ``blk = mapped // tokens_per_block``, ``off = mapped % tokens_per_block``.

Adapted from the paged-table Triton index-materialization patterns in
``models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/ops/attention/kpool_expand.py`` and
``models/deepseek_v41/ops/attention/csa2_chunk_window.py``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Hy4-Flash sliding-window attention constants.
DEFAULT_WINDOW_SIZE = 512
DEFAULT_TOKENS_PER_BLOCK = 64
MAX_SEQ_LEN = 5120


@triton.jit
def _swa_window_indices_kernel(
    POS,
    BT,
    REQ,
    OUT,
    pos_stride,
    bt_stride,
    req_stride,
    out_stride,
    num_seqs,
    max_blocks_per_seq,
    tokens_per_block,
    cyclic_window_size,
    WINDOW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HAS_REQ: tl.constexpr,
    IS_CYCLIC: tl.constexpr,
):
    """Build one row of causal sliding-window physical KV slot indices."""
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(POS + row * pos_stride).to(tl.int64)
    if HAS_REQ:
        req = tl.load(REQ + row * req_stride).to(tl.int64)
    else:
        req = row

    row_valid = (pos >= 0) & (req >= 0) & (req < num_seqs)
    start = tl.maximum(pos - (WINDOW - 1), 0)
    count = tl.where(row_valid, tl.minimum(pos + 1, WINDOW), 0)

    bt_row_ptr = BT + tl.where(row_valid, req, 0) * bt_stride
    out_row_ptr = OUT + row * out_stride

    for col_start in range(0, WINDOW, BLOCK_W):
        j = col_start + tl.arange(0, BLOCK_W)
        in_cols = j < WINDOW
        j64 = j.to(tl.int64)
        in_win = j64 < count
        logical_pos = start + j64

        if IS_CYCLIC:
            mapped_pos = logical_pos % cyclic_window_size
        else:
            mapped_pos = logical_pos

        blk = mapped_pos // tokens_per_block
        off = mapped_pos - blk * tokens_per_block
        blk_valid = in_win & (blk >= 0) & (blk < max_blocks_per_seq)

        page = tl.load(
            bt_row_ptr + tl.where(blk_valid, blk, 0),
            mask=blk_valid,
            other=-1,
        ).to(tl.int64)
        valid = blk_valid & (page >= 0)
        slot = page * tokens_per_block + off
        res = tl.where(valid, slot, -1).to(tl.int32)
        tl.store(out_row_ptr + j64, res, mask=in_cols)


class SwaWindowIndices(OpWrapper):
    """``(positions [T], block_tables [num_seqs, max_blocks])`` -> int32 ``[T, window_size]``.

    ``positions`` int32/int64 ``[T]`` holds each query row's 0-based logical token position
    (``< 0`` marks a padded/dummy row, producing all ``-1``). ``block_tables`` int32/int64
    ``[num_seqs, max_blocks_per_seq]`` has unit inner stride (so
    ``attn_metadata.kv_cache_block_offsets[swa_pool_idx, :, 0, :]`` can be passed zero-copy);
    negative entries (``BAD_PAGE_INDEX = -1``) produce ``-1`` slots. ``request_ids`` (optional
    int32/int64 ``[T]``) maps query row ``t`` to its ``block_tables`` row (default: row ``t`` for
    1:1 decode; out-of-range entries produce all ``-1``).

    Output row ``t`` holds the left-aligned physical token slot indices for logical positions
    ``max(0, pos - (window_size - 1)) .. pos`` in columns ``0 .. min(pos + 1, window_size) - 1``
    and ``-1`` in trailing columns. Passing ``cyclic_window_size > 0`` wraps logical positions
    modulo ``cyclic_window_size`` before dividing by ``tokens_per_block``.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=1 short history (pos=17 < 512), linear KVCacheManagerV2, slots!=batch",
            spec=dict(
                mode="decode",
                requests=1,
                positions=(17,),
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=16,
            ),
        ),
        Cell(
            why="decode max CUDA-graph batch B=64, linear KVCacheManagerV2, edges 0..5119 + pad",
            spec=dict(
                mode="decode",
                requests=64,
                positions="mixed_up_to_5119_with_pad",
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=96,
            ),
        ),
        Cell(
            why="dflash 6-row verify B=1 (T=6), straddling window edge 511|512 and page edge 7|8",
            spec=dict(
                mode="dflash_verify",
                requests=1,
                draft_block=6,
                anchor_positions=(509,),
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=8,
            ),
        ),
        Cell(
            why="dflash 6-row verify max CUDA-graph batch B=64 (T=384), linear KVCacheManagerV2",
            spec=dict(
                mode="dflash_verify",
                requests=64,
                draft_block=6,
                anchor_positions="mixed_up_to_5114",
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=96,
            ),
        ),
        Cell(
            why="prefill full max_seq_len prompt (T=5120), linear KVCacheManagerV2",
            spec=dict(
                mode="prefill",
                prompts=(5120,),
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=8,
            ),
        ),
        Cell(
            why="chunked prefill (T=512) with evicted out-of-window blocks in linear KVCacheManagerV2",
            spec=dict(
                mode="chunked_prefill",
                chunks=((0, 128), (512, 128), (1024, 128), (4608, 128)),
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=16,
            ),
        ),
        Cell(
            why="circular SWA 8-page ring (cyclic_window_size=512), dflash 6-row verify (T=96)",
            spec=dict(
                mode="dflash_verify",
                requests=16,
                draft_block=6,
                anchor_positions="mixed_up_to_5114",
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=512,
                kvcm2=False,
                pool_slots=32,
            ),
        ),
        Cell(
            why="circular SWA 9-page ring (cyclic_window_size=576), chunked prefill (T=512)",
            spec=dict(
                mode="chunked_prefill",
                chunks=((500, 128), (1100, 256), (4600, 128)),
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=576,
                kvcm2=False,
                pool_slots=16,
            ),
        ),
        Cell(
            why="envelope max rows T=8192 mixed prefill+decode with pre-allocated out, linear KVCM2",
            spec=dict(
                mode="mixed_envelope",
                prompts=(4096, 3072, 960),
                decode_requests=64,
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=0,
                kvcm2=True,
                pool_slots=96,
                use_out=True,
            ),
        ),
        Cell(
            why="envelope max rows T=8192 mixed prefill+decode, circular 8-page SWA ring",
            spec=dict(
                mode="mixed_envelope",
                prompts=(5120, 3008),
                decode_requests=64,
                tokens_per_block=64,
                window_size=512,
                cyclic_window_size=512,
                kvcm2=False,
                pool_slots=96,
                use_out=False,
            ),
        ),
    )

    note = """
    Pure integer index arithmetic compiled via Triton JIT for SM_103 (one CTA per query row,
    BLOCK_W = min(512, next_power_of_2(window_size)), num_warps = 4). Every cell is checked
    bit-for-bit against the plain-PyTorch reference.

    Hard limits and index boundaries:
    - Output slot indices are int32: ``page * tokens_per_block + (tokens_per_block - 1)`` must
      stay strictly below 2^31 (for ``tokens_per_block = 64``, ``page < 33,554,432``, ~2.47 TB of
      BF16 576-dim MLA KV cache per layer); larger pages wrap silently and are refused by
      ``is_valid``.
    - Internal pointer math (``row * out_stride``, ``req * bt_stride``, ``page * tpb``) runs in
      int64, so element counts past 2^31 in ``block_tables`` or ``out`` do not overflow.
    - ``block_tables`` and ``out`` require unit inner stride (``stride(1) == 1``) while allowing
      arbitrary row stride ``stride(0)`` (zero-copy ``kv_cache_block_offsets[pool, :, 0, :]``).
    - ``cyclic_window_size`` must be 0 (linear) or >= ``window_size`` (circular without
      intra-window slot aliasing).
    - Uncertified: ``window_size != 512``, ``tokens_per_block != 64``, and rows > 8192 (the
      kernel supports them generically, but only Hy4-Flash's 512 / 64 / 1..8192 envelope is
      certified here).
    """

    def __call__(
        self,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        request_ids: Optional[torch.Tensor] = None,
        *,
        tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
        window_size: int = DEFAULT_WINDOW_SIZE,
        cyclic_window_size: int = 0,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_rows = positions.shape[0]
        if out is None:
            result = torch.empty(
                (num_rows, window_size), dtype=torch.int32, device=positions.device
            )
        else:
            result = out
        if num_rows == 0:
            return result

        block_w = min(512, triton.next_power_of_2(window_size))
        with torch.cuda.device(positions.device):
            _swa_window_indices_kernel[(num_rows,)](
                positions,
                block_tables,
                positions if request_ids is None else request_ids,
                result,
                positions.stride(0),
                block_tables.stride(0),
                0 if request_ids is None else request_ids.stride(0),
                result.stride(0),
                block_tables.shape[0],
                block_tables.shape[1],
                tokens_per_block,
                cyclic_window_size,
                WINDOW=window_size,
                BLOCK_W=block_w,
                HAS_REQ=request_ids is not None,
                IS_CYCLIC=cyclic_window_size > 0,
                num_warps=4,
            )
        return result

    def reference(
        self,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        request_ids: Optional[torch.Tensor] = None,
        *,
        tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
        window_size: int = DEFAULT_WINDOW_SIZE,
        cyclic_window_size: int = 0,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact int64 plain-PyTorch index calculation, rounded/cast once to int32."""
        device = positions.device
        num_rows = positions.shape[0]
        num_seqs, max_blocks_per_seq = block_tables.shape
        if out is None:
            result = torch.full((num_rows, window_size), -1, dtype=torch.int32, device=device)
        else:
            out.fill_(-1)
            result = out
        if num_rows == 0:
            return result

        pos = positions.to(torch.int64)
        req = (
            torch.arange(num_rows, dtype=torch.int64, device=device)
            if request_ids is None
            else request_ids.to(torch.int64)
        )
        row_valid = (pos >= 0) & (req >= 0) & (req < num_seqs)
        start = (pos - (window_size - 1)).clamp(min=0)
        count = torch.where(row_valid, (pos + 1).clamp(max=window_size), torch.zeros_like(pos))

        cols = torch.arange(window_size, dtype=torch.int64, device=device)
        in_win = cols[None, :] < count[:, None]
        logical_pos = start[:, None] + cols[None, :]
        if cyclic_window_size > 0:
            mapped_pos = torch.remainder(logical_pos, cyclic_window_size)
        else:
            mapped_pos = logical_pos

        blk = torch.div(mapped_pos, tokens_per_block, rounding_mode="floor")
        off = mapped_pos - blk * tokens_per_block
        blk_valid = in_win & (blk >= 0) & (blk < max_blocks_per_seq)

        if max_blocks_per_seq > 0 and num_seqs > 0:
            safe_req = req.clamp(0, num_seqs - 1)[:, None]
            safe_blk = blk.clamp(0, max_blocks_per_seq - 1)
            page = block_tables[safe_req, safe_blk].to(torch.int64)
            valid = blk_valid & (page >= 0)
            slot = page * tokens_per_block + off
            vals = torch.where(valid, slot, torch.full_like(slot, -1)).to(torch.int32)
            result.copy_(vals)
        return result

    def is_valid(
        self,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        request_ids: Optional[torch.Tensor] = None,
        *,
        tokens_per_block: int = DEFAULT_TOKENS_PER_BLOCK,
        window_size: int = DEFAULT_WINDOW_SIZE,
        cyclic_window_size: int = 0,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert positions.is_cuda, "positions must be a CUDA tensor"
        assert positions.dim() == 1, f"positions must be 1D [T], got shape {tuple(positions.shape)}"
        assert positions.dtype in (torch.int32, torch.int64), (
            f"positions must be int32 or int64, got {positions.dtype}"
        )

        assert block_tables.is_cuda and block_tables.device == positions.device, (
            "block_tables must live on the same CUDA device as positions"
        )
        assert block_tables.dim() == 2, (
            f"block_tables must be 2D [num_seqs, max_blocks], got shape {tuple(block_tables.shape)}"
        )
        assert block_tables.dtype in (torch.int32, torch.int64), (
            f"block_tables must be int32 or int64, got {block_tables.dtype}"
        )
        assert block_tables.stride(1) == 1, (
            f"block_tables must have unit inner stride (stride(1) == 1), got {block_tables.stride()}"
        )

        num_rows = positions.shape[0]
        num_seqs, max_blocks_per_seq = block_tables.shape

        if request_ids is not None:
            assert request_ids.is_cuda and request_ids.device == positions.device, (
                "request_ids must live on the same CUDA device as positions"
            )
            assert request_ids.dim() == 1 and request_ids.shape == (num_rows,), (
                f"request_ids must have shape ({num_rows},), got {tuple(request_ids.shape)}"
            )
            assert request_ids.dtype in (torch.int32, torch.int64), (
                f"request_ids must be int32 or int64, got {request_ids.dtype}"
            )
        else:
            assert num_rows <= num_seqs, (
                f"implicit 1:1 decode needs block_tables.shape[0] ({num_seqs}) >= T ({num_rows})"
            )

        assert tokens_per_block > 0, f"tokens_per_block must be positive, got {tokens_per_block}"
        assert window_size > 0, f"window_size must be positive, got {window_size}"
        assert cyclic_window_size >= 0, (
            f"cyclic_window_size must be non-negative, got {cyclic_window_size}"
        )
        if cyclic_window_size > 0:
            assert cyclic_window_size >= window_size, (
                f"cyclic_window_size ({cyclic_window_size}) < window_size ({window_size}) "
                "aliases distinct positions within one sliding window"
            )
            needed_blocks = (cyclic_window_size + tokens_per_block - 1) // tokens_per_block
            assert needed_blocks <= max_blocks_per_seq, (
                f"circular table width {max_blocks_per_seq} < needed {needed_blocks} blocks "
                f"for cyclic_window_size={cyclic_window_size}, tokens_per_block={tokens_per_block}"
            )

        if out is not None:
            assert out.is_cuda and out.device == positions.device, (
                "out must live on the same CUDA device as positions"
            )
            assert out.dtype == torch.int32, f"out must be int32, got {out.dtype}"
            assert out.shape == (num_rows, window_size), (
                f"out must have shape ({num_rows}, {window_size}), got {tuple(out.shape)}"
            )
            assert out.stride(1) == 1, (
                f"out must have unit inner stride (stride(1) == 1), got {out.stride()}"
            )

        if num_rows == 0:
            return

        if cyclic_window_size == 0:
            pos64 = positions.to(torch.int64)
            if request_ids is None:
                active = pos64 >= 0
            else:
                req64 = request_ids.to(torch.int64)
                active = (pos64 >= 0) & (req64 >= 0) & (req64 < num_seqs)
            if bool(active.any()):
                max_pos = int(pos64[active].max())
                table_capacity = max_blocks_per_seq * tokens_per_block
                assert max_pos < table_capacity, (
                    f"active position {max_pos} exceeds linear block_tables capacity "
                    f"{table_capacity} ({max_blocks_per_seq} * {tokens_per_block})"
                )

        if block_tables.numel() > 0:
            max_page = int(block_tables.max())
            if max_page >= 0:
                max_slot = max_page * tokens_per_block + (tokens_per_block - 1)
                assert max_slot < 2**31, (
                    f"physical slot id {max_slot} (page {max_page} * {tokens_per_block} + "
                    f"{tokens_per_block - 1}) overflows int32"
                )


swa_window_indices = SwaWindowIndices()
