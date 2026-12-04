# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the sparse read path over two GPU cache levels, one for GLM-5.2's DSA family and DeepSeek-V4.

After top-k, every selected row gets an FP8 scratch row read from the level its block is in: the bytes of a level-0
row, or the decode of a gpu.lo record. The unchanged sparse MLA kernel reads the scratch rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.mixed_precision_rows import copy_rows
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
    NO_PAGE,
    CacheLevelsRead,
    check_step_tables,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    DSV4_RECORD_BYTES,
    DSV4_ROW_DIM,
    DSV4_SCALE_OFFSET,
    INDEXER_ROLE,
    RECORD_RESIDUAL_DIM,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.runtime.kv_cache_manager_v2 import NDEBUG

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.metadata import (
        DeepseekV4TrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

_COPY_BLOCK_ROWS = 32
_COPY_BLOCK_WIDTH = 128
_DECODE_BLOCK_ROWS = 4
#: Rows DeepSeek-V4's prefill scratch keeps behind its last numbered row, beyond the tail of one KV tile.
_FMHA_SELECTION_PAD_ROWS = 4


def cache_levels_of(metadata: object) -> Optional["CacheLevelsBatch"]:
    """The two-level read state of an attention metadata; None when the forward reads one GPU level."""
    state = getattr(metadata, "cache_levels", None)
    if not isinstance(state, CacheLevelsBatch):
        return None
    return state if getattr(metadata, "kv_cache_manager", None) is state.manager else None


@triton.jit
def _copy_rows_by_index_kernel(
    src_rows_ptr,
    pool_ptr,
    pool_rows,
    out_ptr,
    num_rows,
    ROW_WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """One program per BLOCK_R output rows: ``out[row] = pool[src_rows[row]]`` where ``src_rows[row] >= 0``."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_range = rows < num_rows
    src = tl.load(src_rows_ptr + rows, mask=in_range, other=-1)
    valid = in_range & (src >= 0) & (src < pool_rows)
    copy_rows(pool_ptr, src.to(tl.int64), out_ptr, rows, valid, pool_ptr, False, ROW_WIDTH, BLOCK_W)


def copy_level0_rows(src_rows: torch.Tensor, pool: torch.Tensor, out: torch.Tensor) -> None:
    """Copy level-0 rows into scratch rows, byte for byte (-1: the row is not copied)."""
    num_rows = src_rows.shape[0]
    if num_rows == 0:
        return
    row_width = pool.shape[-1]
    assert src_rows.dim() == 1 and src_rows.is_contiguous() and src_rows.dtype == torch.int32
    assert out.shape[-1] == row_width and out.numel() // row_width >= num_rows
    _copy_rows_by_index_kernel[(triton.cdiv(num_rows, _COPY_BLOCK_ROWS),)](
        src_rows,
        pool.view(torch.uint8),
        pool.numel() // row_width,
        out.view(torch.uint8),
        num_rows,
        ROW_WIDTH=row_width,
        BLOCK_R=_COPY_BLOCK_ROWS,
        BLOCK_W=_COPY_BLOCK_WIDTH,
    )


@triton.jit
def _decode_dsv4_records_kernel(
    src_ptr,
    pool_ptr,
    pool_rows,
    table_ptr,
    out_ptr,
    num_rows,
    ROW_WIDTH: tl.constexpr,
    RECORD: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """One program per BLOCK_R output rows: ``out[row]`` = the FP8 row of record ``src[row]`` where ``src[row] >= 0``
    (the record's E2M1 nibble times its block's E4M3 scale, from the decode table)."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_range = rows < num_rows
    src = tl.load(src_ptr + rows, mask=in_range, other=-1)
    valid = in_range & (src >= 0) & (src < pool_rows)
    cols = tl.arange(0, ROW_WIDTH)
    mask = valid[:, None] & (cols < ROW_WIDTH)[None, :]
    record = src.to(tl.int64) * RECORD
    packed = tl.load(pool_ptr + record[:, None] + (cols // 2)[None, :], mask=mask, other=0)
    nibble = (packed.to(tl.int32) >> ((cols % 2) * 4)[None, :]) & 0xF
    scale = tl.load(
        pool_ptr + record[:, None] + SCALE_OFFSET + (cols // 16)[None, :], mask=mask, other=0
    )
    value = tl.load(table_ptr + nibble * 256 + scale.to(tl.int32), mask=mask, other=0)
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * ROW_WIDTH + cols[None, :], value, mask=mask)


def decode_dsv4_rows(
    src_rows: torch.Tensor, pool: torch.Tensor, table: torch.Tensor, out: torch.Tensor
) -> None:
    """Decode the 288-byte records ``src_rows`` (counted from the pool base, -1 to skip) into FP8 rows of ``out``."""
    num_rows = src_rows.numel()
    if num_rows == 0:
        return
    assert src_rows.dtype == torch.int32 and src_rows.is_contiguous()
    out = out.view(torch.uint8).view(-1, DSV4_ROW_DIM)
    assert out.shape[0] >= num_rows and pool.dtype == table.dtype == torch.uint8
    _decode_dsv4_records_kernel[(triton.cdiv(num_rows, _DECODE_BLOCK_ROWS),)](
        src_rows,
        pool,
        pool.numel() // DSV4_RECORD_BYTES,
        table,
        out,
        num_rows,
        ROW_WIDTH=DSV4_ROW_DIM,
        RECORD=DSV4_RECORD_BYTES,
        SCALE_OFFSET=DSV4_SCALE_OFFSET,
        BLOCK_R=_DECODE_BLOCK_ROWS,
    )


def _alloc_dsv4_scratch(num_rows: int, device: torch.device) -> torch.Tensor:
    """FP8 scratch of ``num_rows`` rows plus the zeroed tail of one FMHA KV tile (see the NVFP4 scratch)."""
    from tensorrt_llm._torch.attention.backends.sparse.offload import NVFP4_SCRATCH_TAIL_ROWS

    scratch = torch.empty(
        (num_rows + NVFP4_SCRATCH_TAIL_ROWS, DSV4_ROW_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    scratch[num_rows:].zero_()
    return scratch


class CacheLevelsBatch:
    """The two-level read state of one sparse attention metadata (the DSA family; DeepSeek-V4 in
    :class:`Dsv4CacheLevelsBatch`): the gpu.lo page table of the batch, and the gather after top-k."""

    _cache_name = "cache_levels_block_table"

    def __init__(self, metadata: "DSAtrtllmAttentionMetadata", reader: CacheLevelsRead) -> None:
        self.reader = reader
        manager = metadata.kv_cache_manager
        #: The KV cache manager whose two levels are read.
        self.manager = manager
        #: ``[max sequences, max blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            [metadata.max_num_sequences, manager.max_blocks_per_seq],
            cache_name=self._cache_name,
            dtype=torch.int32,
            capture_graph=metadata.is_cuda_graph,
        )
        self.block_table.fill_(NO_PAGE)
        self.host_block_table = torch.full_like(
            self.block_table, NO_PAGE, device="cpu", pin_memory=prefer_pinned()
        )
        #: Scratch row of each (query row, selected row) of a generation step, by shape.
        self.pair_ids: dict[tuple[int, int], torch.Tensor] = {}
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=self.block_table.device)
        # Whether a context / generation request of the batch has a block in the read-in-place level.
        self.ctx_has_level1 = False
        self.gen_has_level1 = False
        # Prefill indexer, one pass per level: flat key positions in the read-in-place view of every context KV
        # token, -1 where the token is in level 0; None while no context token is read from that level.
        self.ctx_key_mapping_fp8: Optional[torch.Tensor] = None
        self.ctx_key_mapping_scale: Optional[torch.Tensor] = None
        self.ctx_keys_in_level1: Optional[torch.Tensor] = None
        # Indexer, one pass per level: per KV position of every request, whether its block is in the
        # read-in-place level (filled once per step by prepare; the merge of each layer reads it).
        self.level1_columns: Optional[torch.Tensor] = None

    # ---- per batch ----------------------------------------------------------------------------------------------

    def prepare(
        self, metadata: object, kv_lens: torch.Tensor, table0: Optional[torch.Tensor] = None
    ) -> None:
        """Read the batch's gpu.lo page table from the manager and copy it to the device. A block in gpu.lo leaves
        the host level-0 table ``table0`` (-1 there) when one is given: the native manager publishes a page at its
        level only."""
        num_seqs = metadata.num_seqs if table0 is None else table0.shape[0]
        width = self.host_block_table.shape[1] if table0 is None else table0.shape[1]
        request_ids = list(metadata.request_ids[:num_seqs])
        level1 = self.reader.level1_table(request_ids, width)
        if not NDEBUG:
            # The KV length may be an upper bound: the blocks used are those the request's cache holds.
            tokens_per_block = self.reader.layout.tokens_per_block
            blocks = (kv_lens[:num_seqs].to(torch.int64) + tokens_per_block - 1) // tokens_per_block
            level0, _ = self.reader.page_tables(request_ids, width)
            held = [self.reader.num_blocks(request_id) for request_id in request_ids]
            check_step_tables(
                request_ids,
                level0,
                level1,
                np.minimum(blocks.numpy(), np.array(held, dtype=np.int64)),
                self.reader.layout.layer_group_id,
            )
        in_level1 = level1 >= 0
        if table0 is not None:
            table0.numpy()[in_level1] = NO_PAGE
        host = self.host_block_table[:num_seqs]
        host.fill_(NO_PAGE)
        host[:, :width] = torch.from_numpy(level1)
        self.block_table[:num_seqs].copy_(host, non_blocking=True)
        num_contexts = metadata.num_contexts
        self.ctx_has_level1 = bool(in_level1[:num_contexts].any())
        self.gen_has_level1 = bool(in_level1[num_contexts:].any())
        self.ctx_key_mapping_fp8 = None
        self.ctx_key_mapping_scale = None
        self.ctx_keys_in_level1 = None
        self._prepare_level1_columns(metadata, num_seqs)

    def _reads_level1(self, has_level1: bool) -> bool:
        # A captured graph replays the same kernels for every later batch: always read both levels there.
        return has_level1 or torch.cuda.is_current_stream_capturing()

    # ---- attention: the selected rows ---------------------------------------------------------------------------

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
        is_generation: bool,
    ) -> torch.Tensor:
        """The row index attention reads for every selected token, each from the level its block is in: every
        selected token gets an FP8 scratch row."""
        manager = metadata.kv_cache_manager
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view  # [rows, 1, head_dim] FP8
        local_layer = attention.get_local_layer_idx(metadata)
        tokens_per_block = metadata._cached_tokens_per_block
        page_scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        num_rows, topk = topk_indices.shape
        num_contexts = metadata.num_contexts
        if is_generation:
            requests, table0 = metadata._cached_req_idx_gen, metadata._cached_block_table_gen
            table1, has_level1 = (
                self.block_table[num_contexts : metadata.num_seqs],
                self.gen_has_level1,
            )
        else:
            requests, table0 = metadata._cached_req_idx_ctx, metadata._cached_block_table_ctx
            table1, has_level1 = self.block_table[:num_contexts], self.ctx_has_level1
        rows0, rows1 = self._source_rows(
            requests,
            topk_indices,
            tokens_per_block,
            (table0, page_scale * tokens_per_block, layer_offset),
            (table1, self.reader.layout.row_offsets[local_layer]),
            has_level1,
        )
        if is_generation:
            scratch = metadata.nvfp4_mla_fp8_scratch
            compact = metadata.nvfp4_mla_compact_indices
            if scratch is None or compact is None:
                raise RuntimeError(
                    "Cache levels read: the generation scratch rows were not allocated"
                )
            if num_rows > scratch.shape[0] or topk != scratch.shape[1]:
                raise RuntimeError(
                    f"Cache levels read: {num_rows} generation rows of {topk} entries exceed the allocated "
                    f"scratch {tuple(scratch.shape)}"
                )
            # Pair numbers sized to the scratch, which the metadata resizes with the draft length (eagerly).
            pairs = self._pair_ids(scratch.shape[0], topk, scratch.device)[:num_rows]
            compact = compact[:num_rows]
            compact.copy_(self._fill_pairs(rows0, rows1, pool, scratch[:num_rows], pairs))
        else:
            # Drop the layer before's scratch first, so the allocator can reuse it (see the NVFP4 context path).
            metadata.nvfp4_mla_context_fp8_scratch = None
            compact, scratch = self._fill_selected(
                rows0,
                rows1,
                pool,
                topk_indices,
                requests,
                metadata.ctx_kv_indptr[: num_contexts + 1],
                metadata.num_ctx_mla_kv_tokens,
                lambda rows: torch.empty(
                    (rows, 1, pool.shape[-1]), dtype=pool.dtype, device=pool.device
                ),
            )
            metadata.nvfp4_mla_context_fp8_scratch = scratch
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return compact

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        """Dequantize the records ``rows1`` (``[n, k]``, -1 to skip) into ``scratch`` rows ``[n, k, head_dim]`` with
        main's NVFP4 MLA gather."""
        pointers, mapping = self.reader.key_pool_pointers()
        torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
            pointers,
            mapping,
            rows1,
            scratch,
            torch.empty_like(rows1),
            self.unit_scale,
            0,
            RECORD_RESIDUAL_DIM,
            self.reader.layout.num_pool_rows,
        )

    # ---- the gather after top-k, shared by both record formats --------------------------------------------------

    def _source_rows(
        self,
        requests: torch.Tensor,
        indices: torch.Tensor,
        rows_per_block: int,
        level0: tuple,
        level1: tuple,
        has_level1: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The level-0 row and the gpu.lo record of every selected row (``indices`` ``[n, k]``, positions in the
        rows of request ``requests[i]``), -1 where its block is not in that level. ``level0`` is (page table, page
        stride in rows, layer offset in blocks); ``level1`` is (page table, the layer's first record in a page)."""
        convert = torch.ops.trtllm.convert_req_index_to_global
        width = indices.shape[1]
        table0, stride0, offset0 = level0
        # A block that is not in a level has -1 in that level's table, which gives row -1.
        rows0 = convert(requests, table0, indices, rows_per_block, width, stride0, offset0)
        if not self._reads_level1(has_level1):
            return rows0, None
        table1, row_offset = level1
        rows1 = convert(
            requests,
            table1,
            indices,
            rows_per_block,
            width,
            self.reader.layout.rows_per_page,
            row_offset // rows_per_block,
        )
        return rows0, rows1

    def _pair_ids(self, rows: int, width: int, device: torch.device) -> torch.Tensor:
        """``[rows, width]`` int32: the number of every (query row, selected row) pair."""
        ids = self.pair_ids.get((rows, width))
        if ids is None:
            ids = torch.arange(rows * width, dtype=torch.int32, device=device).view(rows, width)
            if not torch.cuda.is_current_stream_capturing():
                self.pair_ids[rows, width] = ids
        return ids

    def _fill_pairs(
        self,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        level0: torch.Tensor,
        scratch: torch.Tensor,
        pairs: torch.Tensor,
    ) -> torch.Tensor:
        """Generation: the scratch row of pair (query row, selected row) is the pair's own number; returns it, -1
        where the row is in neither level."""
        selected = rows0 >= 0
        if rows1 is not None:
            self._decode_level1(rows1, scratch)
            selected = selected | (rows1 >= 0)
        # Rows are copied as bytes.
        copy_level0_rows(rows0.view(-1), level0.view(torch.uint8), scratch.view(torch.uint8))
        return torch.where(selected, pairs, -1)

    def _fill_selected(
        self,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        level0: torch.Tensor,
        indices: torch.Tensor,
        requests: torch.Tensor,
        starts: torch.Tensor,
        total: int,
        alloc: Callable[[int], torch.Tensor],
        pad_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill: one scratch row per selected (request, row), shared by the query rows that selected it, in
        (request, row) order. ``starts`` ``[requests + 1]`` are the first row of every request in that order, and
        ``total`` bounds them. Returns the scratch row of every pair (-1 where it reads nothing) and the scratch."""
        device = indices.device
        width = indices.shape[1]
        capacity = max(width, min(total, indices.numel()) + pad_rows)
        scratch = alloc(capacity)
        if total <= 0:
            return torch.full(indices.shape, -1, dtype=torch.int32, device=device), scratch
        num_requests = starts.shape[0] - 1
        starts = starts.to(torch.int64)
        request = requests.long().clamp(0, num_requests - 1)
        position = indices.long()
        lengths = starts[1:] - starts[:-1]
        valid = (position >= 0) & (position < lengths[request].unsqueeze(1))
        valid &= ((requests >= 0) & (requests < num_requests)).unsqueeze(1)
        # Number the selected rows in (request, row) order; entry `total` collects the rest.
        packed = torch.where(valid, starts[request].unsqueeze(1) + position, total).view(-1)
        flags = torch.zeros(total + 1, dtype=torch.int32, device=device)
        flags.scatter_(0, packed, 1)
        flags[total] = 0
        offsets = torch.cumsum(flags, 0, dtype=torch.int32) - flags
        compact = torch.where(valid, offsets[packed].view_as(valid), -1)
        # Source row of each scratch row; pairs that share a row carry the same source.
        scratch_row = torch.where(valid, compact, capacity).view(-1).long()
        src0 = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
        src0.scatter_(0, scratch_row, rows0.view(-1))
        found = src0 >= 0
        if rows1 is not None:
            src1 = torch.full_like(src0, -1)
            src1.scatter_(0, scratch_row, rows1.view(-1))
            self._decode_level1(src1[:capacity].view(capacity, 1), scratch)
            found |= src1 >= 0
        copy_level0_rows(src0[:capacity], level0.view(torch.uint8), scratch.view(torch.uint8))
        # A pair whose row is in neither level reads nothing.
        return torch.where(found[scratch_row].view_as(valid), compact, -1), scratch

    # ---- indexer: the keys --------------------------------------------------------------------------------------

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DSAtrtllmAttentionMetadata"
    ) -> torch.Tensor:
        """The layer's indexer keys in the read-in-place level, ``[slots, tokens_per_block, 1, bytes per token]``."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

        manager = metadata.kv_cache_manager
        local_layer = manager.layer_offsets[indexer.layer_idx]
        return self.reader.buffer_view(
            local_layer,
            str(Role.INDEX_KEY),
            manager.get_layer_bytes_per_token(local_layer, Role.INDEX_KEY),
        )

    def _key_rows_per_block(self, metadata: object) -> int:
        """Key rows the indexer counts per block (the tokens of a block; DeepSeek-V4: its compressed rows)."""
        return self.reader.layout.tokens_per_block

    def _prepare_level1_columns(self, metadata: object, num_seqs: int) -> None:
        """Per KV position of the batch, whether its block is in the read-in-place level (one pass per level)."""
        rows_per_block = self._key_rows_per_block(metadata)
        if self.level1_columns is None:
            self.level1_columns = metadata.get_empty(
                metadata.cuda_graph_buffers,
                [metadata.max_num_sequences, self.block_table.shape[1] * rows_per_block],
                cache_name="cache_levels_level1_columns",
                dtype=torch.bool,
                capture_graph=metadata.is_cuda_graph,
            )
            self.level1_columns.zero_()
        self.level1_columns[:num_seqs] = (self.block_table[:num_seqs] >= 0).repeat_interleave(
            rows_per_block, dim=1
        )

    def decode_logits(
        self,
        indexer: "Indexer",
        metadata: "DSAtrtllmAttentionMetadata",
        run_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        k_cache: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Score the generation rows against the keys of both levels."""
        num_generations = metadata.num_generations
        if not self._reads_level1(self.gen_has_level1):
            return run_logits(k_cache, block_table)
        rows_per_block = self._key_rows_per_block(metadata)
        table1 = self.block_table[metadata.num_contexts : metadata.num_seqs]
        kernel_rows = block_table.shape[0]
        # Ragged verification: one kernel row per query token, a different number per request.
        row_requests = self._ragged_row_requests(metadata, kernel_rows)
        kernel_table1 = table1.clamp(min=0)
        if row_requests is not None:
            kernel_table1 = kernel_table1.index_select(0, row_requests)
        else:
            assert kernel_rows % num_generations == 0, (kernel_rows, num_generations)
            if kernel_rows != num_generations:
                kernel_table1 = kernel_table1.repeat_interleave(
                    kernel_rows // num_generations, dim=0
                )
        # The kernel may return the same buffer from both passes: keep a copy of the first.
        level1_logits = run_logits(self.indexer_key_view(indexer, metadata), kernel_table1).clone()
        logits = run_logits(k_cache, block_table)
        rows, columns = logits.shape
        # Per KV position: whether its block is in the read-in-place level.
        if self.level1_columns is not None and columns <= self.level1_columns.shape[1]:
            in_level1 = self.level1_columns[metadata.num_contexts : metadata.num_seqs, :columns]
        else:
            block = torch.arange(columns, device=logits.device) // rows_per_block
            in_table = block < table1.shape[1]
            in_level1 = (table1[:, block.clamp(max=table1.shape[1] - 1)] >= 0) & in_table
        if row_requests is not None:
            assert rows == kernel_rows, (rows, kernel_rows)
            in_level1 = in_level1.index_select(0, row_requests)
        else:
            assert rows % num_generations == 0, (rows, num_generations)
            if rows != num_generations:
                in_level1 = in_level1.repeat_interleave(rows // num_generations, dim=0)
        return torch.where(in_level1, level1_logits, logits, out=logits)

    def _ragged_row_requests(
        self, metadata: "DSAtrtllmAttentionMetadata", kernel_rows: int
    ) -> Optional[torch.Tensor]:
        """The generation request of every kernel row of a ragged verification step; None for a uniform step."""
        if not metadata.is_ragged_verify:
            return None
        return metadata.row_req_idx_cuda[:kernel_rows]

    def split_context_key_mappings(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        kv_positions: torch.Tensor,
        req_indices: torch.Tensor,
        fp8_indices: torch.Tensor,
        scale_indices: torch.Tensor,
        compute_mappings: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill indexer: the flat key positions of the context KV tokens, by level (host tensors)."""
        rows_per_block = self._key_rows_per_block(metadata)
        table1 = self.host_block_table
        in_level1 = table1[req_indices, kv_positions // rows_per_block] >= 0
        device = self.block_table.device

        def to_device(mapping: torch.Tensor) -> torch.Tensor:
            host = torch.empty(mapping.shape, dtype=torch.int64, pin_memory=prefer_pinned())
            host.copy_(mapping)
            return host.to(device, non_blocking=True)

        if not bool(in_level1.any()):
            return fp8_indices, scale_indices
        minus_one = torch.full_like(fp8_indices, -1)
        level1_fp8, level1_scale = compute_mappings(table1)
        self.ctx_key_mapping_fp8 = to_device(torch.where(in_level1, level1_fp8, minus_one))
        self.ctx_key_mapping_scale = to_device(torch.where(in_level1, level1_scale, minus_one))
        self.ctx_keys_in_level1 = in_level1.to(device)
        return (
            torch.where(in_level1, minus_one, fp8_indices),
            torch.where(in_level1, minus_one, scale_indices),
        )

    def merge_context_keys(
        self,
        indexer: "Indexer",
        metadata: "DSAtrtllmAttentionMetadata",
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        k_token_start: int,
        num_k_tokens: int,
        gather_head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill indexer, one pass per level: fill in the keys of the tokens in the read-in-place level."""
        if self.ctx_keys_in_level1 is None:
            return k_fp8, k_scale
        level1_fp8, level1_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
            self.indexer_key_view(indexer, metadata),
            self.ctx_key_mapping_fp8,
            self.ctx_key_mapping_scale,
            k_token_start,
            num_k_tokens,
            gather_head_dim,
        )
        in_level1 = self.ctx_keys_in_level1[k_token_start : k_token_start + num_k_tokens].unsqueeze(
            1
        )
        merged = torch.where(in_level1, level1_fp8.view(torch.uint8), k_fp8.view(torch.uint8))
        return merged.view(k_fp8.dtype), torch.where(in_level1, level1_scale, k_scale)


class Dsv4CacheLevelsBatch(CacheLevelsBatch):
    """The two-level read state of one DeepSeek-V4 metadata: the compressed rows of a layer, by compression ratio."""

    _cache_name = "dsv4_cache_levels_block_table"

    def __init__(
        self, metadata: "DeepseekV4TrtllmAttentionMetadata", reader: CacheLevelsRead
    ) -> None:
        super().__init__(metadata, reader)
        # Made here, before any graph capture: making it copies host values to the device.
        self._decode_table = reader.decode_table(self.block_table.device)

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        global_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
    ) -> torch.Tensor:
        """Give every selected compressed row an FP8 scratch row read from the level its block is in."""
        from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        layer_idx, ratio = attention.layer_idx, attention.compress_ratio
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        assert rows_per_block == manager.compressed_block_sizes[layer_idx], (
            rows_per_block,
            layer_idx,
        )
        num_rows, width = local_indices.shape
        assert global_indices.shape[0] == num_rows and global_indices.shape[1] >= width
        local_indices = local_indices.contiguous()
        requests = requests.contiguous()
        level0 = self._level0_rows(manager, layer_idx)
        input_type = forward_args.attention_input_type
        is_generation = input_type == AttentionInputType.generation_only
        has_level1 = (self.gen_has_level1 and input_type != AttentionInputType.context_only) or (
            self.ctx_has_level1 and not is_generation
        )
        rows0, rows1 = self._source_rows(
            requests,
            local_indices,
            rows_per_block,
            (metadata.compress_block_tables[ratio], rows_per_block, 0),
            (self.block_table, layout.row_offsets[layer_id]),
            has_level1,
        )
        # Drop the layer before's scratch first, so the allocator can reuse it (see the NVFP4 path).
        metadata.nvfp4_compress_fp8_scratch = None
        if is_generation:
            scratch = self._generation_scratch(ratio, num_rows * width, local_indices.device)
            pairs = self._pair_ids(num_rows, width, local_indices.device)
            compact = self._fill_pairs(rows0, rows1, level0, scratch, pairs)
        else:
            request_count = (
                metadata.num_contexts
                if input_type == AttentionInputType.context_only
                else metadata.num_seqs
            )
            total_raw_kv_tokens = int(metadata.host_total_kv_lens[0].item())
            if request_count != metadata.num_contexts:
                total_raw_kv_tokens += int(metadata.host_total_kv_lens[1].item())
            lengths = metadata.compressed_kv_lens_cuda[ratio][:request_count].to(torch.int64)
            starts = torch.zeros(request_count + 1, dtype=torch.int64, device=lengths.device)
            starts[1:] = torch.cumsum(lengths, 0)
            # Sum(floor(kv_len / ratio)) <= floor(sum(kv_len) / ratio): a host-known bound of the rows to number.
            compact, scratch = self._fill_selected(
                rows0,
                rows1,
                level0,
                local_indices,
                requests,
                starts,
                total_raw_kv_tokens // ratio,
                lambda rows: _alloc_dsv4_scratch(rows, local_indices.device),
                _FMHA_SELECTION_PAD_ROWS,
            )
        metadata.nvfp4_compress_fp8_scratch = scratch
        global_indices[:, -width:] = compact
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return global_indices

    def _decode_level1(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        decode_dsv4_rows(rows1.reshape(-1), self.reader.pool_bytes(), self._decode_table, scratch)

    def _level0_rows(self, manager: object, layer_idx: int) -> torch.Tensor:
        """The layer's level-0 compressed rows as ``[rows, 512]`` uint8, rooted at the layer's own buffer."""
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        key = ("level0", int(layer_idx))
        view = self.reader.views.get(key)
        if view is None:
            buffer = manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
            if buffer.shape[-1] != DSV4_ROW_DIM or buffer.element_size() != 1:
                raise NotImplementedError(
                    f"Cache levels read needs FP8 compressed rows of {DSV4_ROW_DIM} bytes in level 0, got "
                    f"{tuple(buffer.shape)} {buffer.dtype}"
                )
            view = self.reader.views[key] = buffer.view(torch.uint8).view(-1, DSV4_ROW_DIM)
        return view

    def _generation_scratch(self, ratio: int, rows: int, device: torch.device) -> torch.Tensor:
        """The generation scratch of a compression ratio: kept across steps, so that a step allocates nothing."""
        from tensorrt_llm._torch.attention.backends.sparse.offload import NVFP4_SCRATCH_TAIL_ROWS

        scratches = self.__dict__.setdefault("_generation_scratches", {})
        scratch = scratches.get(ratio)
        if scratch is None or scratch.shape[0] < rows + NVFP4_SCRATCH_TAIL_ROWS:
            scratch = _alloc_dsv4_scratch(rows, device)
            if torch.cuda.is_current_stream_capturing():
                return scratch
            scratches[ratio] = scratch
        return scratch

    # ---- indexer: the keys (hooks of the shared DSA indexer) ----------------------------------------------------

    def indexer_key_view(
        self, indexer: "Indexer", metadata: "DeepseekV4TrtllmAttentionMetadata"
    ) -> torch.Tensor:
        """The layer's indexer keys in the read-in-place level, ``[slots, rows per block, 1, bytes per row]``."""
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType,
        )

        manager = metadata.kv_cache_manager
        layer_id = int(
            manager._layer_attn_to_layer_id[
                indexer.layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS
            ]
        )
        return self.reader.buffer_view(
            layer_id, INDEXER_ROLE, manager._indexer_data_size + manager._indexer_scale_size
        )

    def _key_rows_per_block(self, metadata: "DeepseekV4TrtllmAttentionMetadata") -> int:
        # The indexer counts in compressed rows: its block holds tokens_per_block // ratio of them.
        return int(metadata._tokens_per_block)
