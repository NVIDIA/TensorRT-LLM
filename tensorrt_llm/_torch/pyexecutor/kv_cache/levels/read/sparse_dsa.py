# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the DSA read path over two GPU cache levels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch
import triton
import triton.language as tl

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import READ_CONVERT, check_step_tables
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import RECORD_RESIDUAL_DIM
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import CacheLevelsRead

_COPY_BLOCK_ROWS = 32
_COPY_BLOCK_WIDTH = 128
_logged_once: set[str] = set()


def _log_once(message: str) -> None:
    if message not in _logged_once:
        _logged_once.add(message)
        logger.info(message)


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
    src_base = pool_ptr + src.to(tl.int64)[:, None] * ROW_WIDTH
    dst_base = out_ptr + rows.to(tl.int64)[:, None] * ROW_WIDTH
    for start in range(0, ROW_WIDTH, BLOCK_W):
        cols = start + tl.arange(0, BLOCK_W)
        mask = valid[:, None] & (cols < ROW_WIDTH)[None, :]
        tl.store(dst_base + cols[None, :], tl.load(src_base + cols[None, :], mask=mask), mask=mask)


def copy_level0_rows(src_rows: torch.Tensor, pool: torch.Tensor, out: torch.Tensor) -> None:
    """Copy level-0 rows into scratch rows, byte for byte."""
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


class CacheLevelsBatch:
    """The two-level read state of one DSA metadata: the level-1 page table of the batch and the readers."""

    def __init__(self, metadata: "DSAtrtllmAttentionMetadata", reader: "CacheLevelsRead") -> None:
        self.reader = reader
        manager = metadata.kv_cache_manager
        #: The KV cache manager whose two levels are read.
        self.manager = manager
        if manager.dtype == tensorrt_llm.bindings.DataType.NVFP4:
            raise NotImplementedError("Cache levels read: the KV cache of level 0 is already NVFP4")
        if manager.dtype != tensorrt_llm.bindings.DataType.FP8:
            raise NotImplementedError(
                f"Cache levels read needs an FP8 level 0, the KV cache is {manager.dtype}"
            )
        if metadata._indexer_compress_ratio > 1 or metadata.use_fp8_ds_mla:
            raise NotImplementedError(
                "Cache levels read supports the plain DSA latent cache only (no KV compression ratio, no "
                "inline-scale layout)"
            )
        if metadata.sparse_metadata_params.enable_kv_cache_offload:
            raise NotImplementedError("Cache levels read does not support DSA KV cache offload")
        capture_graph = metadata.is_cuda_graph
        #: ``[max sequences, max blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            [metadata.max_num_sequences, manager.max_blocks_per_seq],
            cache_name="cache_levels_block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.block_table.fill_(-1)
        self.host_block_table = torch.full_like(
            self.block_table, -1, device="cpu", pin_memory=prefer_pinned()
        )
        #: Scratch row of each (query row, top-k entry) of a generation step; sized with the scratch.
        self.pair_ids: Optional[torch.Tensor] = None
        self.unit_scale = torch.ones(1, dtype=torch.float32, device=self.block_table.device)
        self._init_read_state(metadata)

    def _init_read_state(self, metadata: "DSAtrtllmAttentionMetadata") -> None:
        """What every cache-levels read state has (the DeepSeek-V4 one too); needs ``self.reader``, ``block_table``."""
        device = self.block_table.device
        #: The connection the manager's reader reads gpu.lo through (``CacheLevelsReader.read_mode``: ``convert``).
        self.mode = self.reader.read_mode
        self._decode = self.reader.decode_table(device)
        # Rows read so far: generation from level 0, generation from the read-in-place level, context from
        # level 0, context from the read-in-place level. Summed on the device, read by read_counts().
        self._row_counts = torch.zeros(4, dtype=torch.int64, device=device)
        # Every CUDA graph has a metadata, and so a state, of its own: the reader sums them per manager.
        self.reader.batches.add(self)
        # Steps prepared on this metadata, and those of them in which the Python of the read path ran (an eager step; on
        # the metadata of a CUDA graph: its warm-up and capture forwards).
        self._on_graph_metadata = bool(metadata.is_cuda_graph)
        self._steps_prepared = 0
        self._steps_in_python = 0
        self._steps_in_python_generation_only = 0  # those of them without a context request
        self._step_open = False
        self._step_generation_only = False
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
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        host_block_table: torch.Tensor,
        num_blocks_per_seq: torch.Tensor,
    ) -> None:
        """Split the batch's page table by level, on the host, before it is copied to the device."""
        self._check_manager(metadata)
        if metadata.beam_width != 1:
            raise NotImplementedError("Cache levels read supports beam width 1 only")
        self._begin_step(metadata.num_contexts == 0)
        num_seqs, width = host_block_table.shape
        request_ids = list(metadata.request_ids[:num_seqs])
        level0, level1 = self.reader.page_tables(request_ids, width)
        table0 = host_block_table.numpy()
        # Checked and split: the blocks of the step's KV that the request's cache holds.
        blocks = num_blocks_per_seq[:num_seqs].numpy().astype(np.int64)
        held = self._held_blocks(request_ids)
        used_blocks = blocks if held is None else np.minimum(blocks, held)
        # The one host check of a step, the same call in every reader's step hook: a used block in no level
        # ("Cache levels read: ..."), a block this step writes that is in the read-in-place level ("Cache levels
        # write: ...": the kernels append the step's new tokens at level 0 through main's level-0 table).
        in_level1 = check_step_tables(
            request_ids,
            level0,
            level1,
            used_blocks=used_blocks,
            first_written_block=self._first_written_blocks(metadata, num_seqs, width),
            layer_group_id=next(iter(self.reader.layer_group_ids), None),
        )
        used = np.arange(width)[None, :] < used_blocks[:, None]
        differs = used & (level0 >= 0) & (level0 != table0)
        if differs.any():
            row, block = _first(differs)
            raise RuntimeError(
                f"Cache levels read: block {block} of request {metadata.request_ids[row]} is in level-0 slot "
                f"{int(level0[row, block])}, the metadata's page table says {int(table0[row, block])}"
            )
        table0[in_level1] = -1
        host = self.host_block_table[:num_seqs]
        host.fill_(-1)
        host[:, :width][torch.from_numpy(in_level1)] = torch.from_numpy(level1[in_level1])
        self.block_table[:num_seqs].copy_(host, non_blocking=True)
        num_contexts = metadata.num_contexts
        self.ctx_has_level1 = bool(in_level1[:num_contexts].any())
        self.gen_has_level1 = bool(in_level1[num_contexts:].any())
        self.ctx_key_mapping_fp8 = None
        self.ctx_key_mapping_scale = None
        self.ctx_keys_in_level1 = None
        self._prepare_level1_columns(metadata, num_seqs)

    def _first_written_blocks(
        self, metadata: "DSAtrtllmAttentionMetadata", num_seqs: int, width: int
    ) -> Optional[list]:
        """Per request of the batch, the first block the kernels write in this step: cached tokens // tokens per
        block (``check_step_tables(first_written_block=...)``)."""
        params = getattr(metadata, "kv_cache_params", None)
        cached = getattr(params, "num_cached_tokens_per_seq", None)
        if cached is None:
            return None
        tokens_per_block = int(self.reader.layout.tokens_per_block)
        first = [int(tokens) // tokens_per_block for tokens in cached[:num_seqs]]
        return first + [int(width)] * (num_seqs - len(first))

    def _held_blocks(self, request_ids) -> Optional[np.ndarray]:
        """Blocks the KV cache of each request holds (allocated, in whatever level), ``[len(request_ids)]``."""
        num_blocks = getattr(self.reader, "num_blocks", None)
        if num_blocks is not None:  # the DeepSeek-V4 reader
            return np.array([num_blocks(request_id) for request_id in request_ids], dtype=np.int64)
        kv_caches = getattr(self.manager, "kv_cache_map", None)
        if kv_caches is None:
            return None
        return np.array(
            [int(kv_caches[request_id].num_blocks) for request_id in request_ids], dtype=np.int64
        )

    def _check_manager(self, metadata: "DSAtrtllmAttentionMetadata") -> None:
        """Refuse a call for a metadata that is bound to another manager (the hooks never make one: they find this
        state through ``cache_levels_of``, which returns None then)."""
        if metadata.kv_cache_manager is not self.manager:
            raise NotImplementedError(
                "Cache levels read: this two-level read state belongs to another KV cache manager than the one "
                "the metadata is bound to (a forward on a separate draft manager reads one GPU level; ask "
                "cache_levels_of(metadata) for the state)"
            )

    def _reads_level1(self, has_level1: bool) -> bool:
        # A captured graph replays the same kernels for every later batch: always read both levels there.
        return has_level1 or torch.cuda.is_current_stream_capturing()

    def _begin_step(self, generation_only: bool) -> None:
        """A step was prepared on this metadata (``prepare``: on the host, also before a graph replay)."""
        self._steps_prepared += 1
        self._step_open = True
        self._step_generation_only = generation_only

    def _python_forward(self) -> None:
        """The Python of the read path runs in the prepared step: it is not a replay of a captured graph."""
        if self._step_open:
            self._step_open = False
            self._steps_in_python += 1
            self._steps_in_python_generation_only += int(self._step_generation_only)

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
        self._check_manager(metadata)
        self._python_forward()
        self.reader.note_read(READ_CONVERT)
        return self._gather_rows_convert(
            attention, metadata, topk_indices, forward_args, is_generation
        )

    def _gather_rows_convert(
        self,
        attention: "TrtllmAttention",
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
        is_generation: bool,
    ) -> torch.Tensor:
        """Give every selected token an FP8 scratch row read from the level its block is in."""
        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view  # [rows, 1, head_dim] FP8
        local_layer = attention.get_local_layer_idx(metadata)
        tokens_per_block = metadata._cached_tokens_per_block
        page_scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        num_rows, topk = topk_indices.shape
        num_contexts = metadata.num_contexts
        if is_generation:
            requests = metadata._cached_req_idx_gen
            table0 = metadata._cached_block_table_gen
            table1 = self.block_table[num_contexts : metadata.num_seqs]
            read_level1 = self._reads_level1(self.gen_has_level1)
        else:
            requests = metadata._cached_req_idx_ctx
            table0 = metadata._cached_block_table_ctx
            table1 = self.block_table[:num_contexts]
            read_level1 = self._reads_level1(self.ctx_has_level1)
        # A block that is not in a level has -1 in that level's table, which gives row -1.
        rows0 = torch.ops.trtllm.convert_req_index_to_global(
            requests,
            table0,
            topk_indices,
            tokens_per_block,
            topk,
            page_scale * tokens_per_block,
            layer_offset,
        )
        rows1 = None
        if read_level1:
            rows1 = torch.ops.trtllm.convert_req_index_to_global(
                requests,
                table1,
                topk_indices,
                tokens_per_block,
                topk,
                layout.rows_per_page,
                layout.key_row_offsets[local_layer] // tokens_per_block,
            )
        if is_generation:
            compact = self._gather_generation_rows(metadata, rows0, rows1, pool)
            scratch = metadata.nvfp4_mla_fp8_scratch
        else:
            compact, scratch, _ = self._gather_context_rows(
                metadata, topk_indices, requests, rows0, rows1, pool
            )
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return compact

    def read_counts(self) -> dict[str, int]:
        """Rows attention read so far, by the GPU cache level they were read from."""
        generation0, generation1, context0, context1 = self._row_counts.tolist()
        # Steps, by how they ran.
        without_python = self._steps_prepared - self._steps_in_python
        on_graph = self._on_graph_metadata
        return {
            "level0_rows": generation0 + context0,
            "level1_rows": generation1 + context1,
            "generation_level0_rows": generation0,
            "generation_level1_rows": generation1,
            "context_level0_rows": context0,
            "context_level1_rows": context1,
            "steps_replayed_from_graph": without_python if on_graph else 0,
            "steps_captured": self._steps_in_python if on_graph else 0,
            "steps_eager": 0 if on_graph else self._steps_in_python,
            "steps_eager_generation_only": 0 if on_graph else self._steps_in_python_generation_only,
            "steps_prepared_not_run": 0 if on_graph else without_python,
        }

    def _decode_level1_rows(self, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
        """Dequantize the records ``rows1`` (``[n, k]``, -1 to skip) into ``scratch`` rows ``[n, k, head_dim]``."""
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

    def _gather_generation_rows(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        pool: torch.Tensor,
    ) -> torch.Tensor:
        """Scratch row of pair (query row, top-k entry) is the pair's own number."""
        num_rows, topk = rows0.shape
        scratch = metadata.nvfp4_mla_fp8_scratch
        compact = metadata.nvfp4_mla_compact_indices
        if scratch is None or compact is None:
            raise RuntimeError("Cache levels read: the generation scratch rows were not allocated")
        if num_rows > scratch.shape[0] or topk != scratch.shape[1]:
            raise RuntimeError(
                f"Cache levels read: {num_rows} generation rows of {topk} entries exceed the allocated "
                f"scratch {tuple(scratch.shape)}"
            )
        if self.pair_ids is None or self.pair_ids.shape != scratch.shape[:2]:
            # The metadata resizes the scratch with the draft length (eagerly, before any capture).
            self.pair_ids = torch.arange(
                scratch.shape[0] * topk, dtype=torch.int32, device=scratch.device
            ).view(scratch.shape[0], topk)
        scratch = scratch[:num_rows]
        compact = compact[:num_rows]
        selected = rows0 >= 0
        self._row_counts[0] += selected.sum()
        if rows1 is not None:
            self._decode_level1_rows(rows1, scratch)
            in_level1 = rows1 >= 0
            self._row_counts[1] += in_level1.sum()
            selected = selected | in_level1
        # Rows are copied as bytes.
        copy_level0_rows(rows0.view(-1), pool.view(torch.uint8), scratch.view(torch.uint8))
        compact.copy_(torch.where(selected, self.pair_ids[:num_rows], -1))
        return compact

    def _gather_context_rows(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        requests: torch.Tensor,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
        pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One scratch row per selected (request, token): query rows that selected the same token share it."""
        total_kv_tokens = metadata.num_ctx_mla_kv_tokens
        if total_kv_tokens <= 0:
            raise RuntimeError("Cache levels read: the DSA context has no KV tokens")
        device = topk_indices.device
        head_dim = pool.shape[-1]
        topk = topk_indices.shape[1]
        capacity = max(min(total_kv_tokens, topk_indices.numel()), topk)
        # Drop the layer before's scratch first, so the allocator can reuse it (see the NVFP4 context path).
        metadata.nvfp4_mla_context_fp8_scratch = None
        scratch = torch.empty((capacity, 1, head_dim), dtype=pool.dtype, device=device)
        cu_kv_lengths = metadata.ctx_kv_indptr[: metadata.num_contexts + 1]
        request = requests.long()
        start = cu_kv_lengths[request].unsqueeze(1)
        length = (cu_kv_lengths[request + 1] - cu_kv_lengths[request]).unsqueeze(1)
        token = topk_indices.long()
        valid = (token >= 0) & (token < length)
        # Number the selected tokens in (request, token) order; entry `total_kv_tokens` collects the rest.
        packed = torch.where(valid, start + token, total_kv_tokens).view(-1)
        flags = torch.zeros(total_kv_tokens + 1, dtype=torch.int32, device=device)
        flags.scatter_(0, packed, 1)
        flags[total_kv_tokens] = 0
        offsets = torch.cumsum(flags, 0, dtype=torch.int32) - flags
        compact = torch.where(valid, offsets[packed].view_as(valid), -1)
        # Source row of each scratch row; pairs that share a token carry the same source.
        scratch_row = torch.where(valid, compact, capacity).view(-1).long()
        src0 = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
        src0.scatter_(0, scratch_row, rows0.view(-1))
        if rows1 is not None:
            src1 = torch.full((capacity + 1,), -1, dtype=torch.int32, device=device)
            src1.scatter_(0, scratch_row, rows1.view(-1))
            self._decode_level1_rows(src1[:capacity].view(capacity, 1), scratch)
            self._row_counts[3] += (src1[:capacity] >= 0).sum()
        copy_level0_rows(src0[:capacity], pool.view(torch.uint8), scratch.view(torch.uint8))
        self._row_counts[2] += (src0[:capacity] >= 0).sum()
        metadata.nvfp4_mla_context_fp8_scratch = scratch
        return compact, scratch, valid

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

    def _key_rows_per_block(self, metadata: "DSAtrtllmAttentionMetadata") -> int:
        """Key rows the indexer counts per block (the tokens of a block; DeepSeek-V4: its compressed rows)."""
        return self.reader.layout.tokens_per_block

    def _prepare_level1_columns(
        self, metadata: "DSAtrtllmAttentionMetadata", num_seqs: int
    ) -> None:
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
        self._check_manager(metadata)
        self._python_forward()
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


def _first(mask) -> tuple[int, int]:
    """Row and column of the first True of a 2-D numpy mask."""
    rows, columns = mask.nonzero()
    return int(rows[0]), int(columns[0])
