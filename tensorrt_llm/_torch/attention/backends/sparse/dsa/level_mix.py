# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the DSA read path over two GPU cache levels.

A block of a request lives in level 0 (FP8 rows, the indexer keys in their own pool) or in the read-in-place level
(one page per block: 352-byte ``fp8rope`` records of the latent KV, then the indexer keys unchanged). Nothing is
moved in order to be read. Two connections (``TRTLLM_KV_LEVEL_MIX_READ``, ``level_mix_read.py``; the reader of the
manager decides once, when it is attached, which one its metadata take: ``LevelMixRead.read_mode``):

``convert`` (THE DEFAULT, and the fallback: the kernels are unchanged)
  - attention: every selected token is copied (level 0) or dequantized (read-in-place level) into an FP8 scratch
    row after top-k; attention reads the scratch, as it does for an NVFP4 cache.
  - indexer: the keys are scored (generation) or gathered (prefill) once per level, each pass through that
    level's page table and view, and the two results are merged by the level each block is in.

``direct`` (on request: what this family's own kernels offer)
  - attention: ONE kernel per layer (``read_two_levels``) turns the indexer's top-k into the row indices the
    attention kernel takes. A token whose block is in level 0 gets the index of its FP8 row in the level-0 pool:
    it is read in place, nothing is copied. A token whose block is in the read-in-place level is dequantized from
    its record into a scratch row (the attention kernel reads FP8 rows of 576 bytes and cannot read a record).
    Both kinds of row are reached from one base pointer: the scratch is placed a whole number of rows away from
    the level-0 pool (``AddressLattice``).
  - indexer: ONE pass. The keys of both levels are seen through one strided view (``UnifiedPages``) and one page
    table per batch, so the logits kernel, its in-kernel top-k emission and the prefill key gather run exactly
    as with one level.
  A step takes ``convert`` by itself, and says why once, when its addressing does not fit; a prefill over
  read-in-place blocks always does.

The low GPU level holds 352-byte ``fp8rope`` records (an FP8 level 0), or, when the lossless ``raw`` format is
named, the level-0 bytes of the block (``level_mix_raw.LevelMixRawRead``; any level-0 row layout of the family:
FP8, BF16, the inline-scale ``fp8_ds_mla`` row). The ``raw`` pages are read through ``convert`` only: the gather
copies a row instead of dequantizing a record, everything else is the same.

Who reads what the gather prepared: the TRTLLM sparse kernels (the scratch as ``aux_kv_cache_pool_ptr``), and the
kernels that take a tensor of rows instead of a pointer (FlashMLA below SM100, ``module.py``; FlashInfer for
``fp8_ds_mla``, ``dsa_flashinfer.py``), which take ``LevelMixBatch.gathered_rows``. The Python backend
(``vanilla_backend.py``) reads a request's rows of both levels itself (``level_mix_raw.request_rows``).

Everything hangs off ``DSAtrtllmAttentionMetadata.level_mix``, which is None unless the KV cache manager carries a
``LevelMixRead`` (``pyexecutor/kv_cache/level_mix_read.py``: the manager's ``level_mix_reader``), that is unless
the manager was built with a low GPU level. What the state decides (the connection, the debug check, where the
scratch may be) it takes from that reader; nothing here reads a process-wide variable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import torch
import triton
import triton.language as tl

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import (
    LATENT_DIM,
    NOPE_DIM,
    RECORD_BYTES,
    RECORD_RESIDUAL_DIM,
    RECORD_ROPE_OFFSET,
    RECORD_SCALE_OFFSET,
    ROPE_DIM,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
    LEVEL_MIX_CHECK_ENV,
    MAX_INDEX,
    READ_CONVERT,
    check_step_tables,
)
from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.logger import logger

from ...mixed_precision_rows import copy_rows
from .level_mix_raw import copy_level1_rows, reads_raw_rows

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import LevelMixRead

    from ...trtllm import TrtllmAttention
    from .indexer import Indexer
    from .metadata import DSAtrtllmAttentionMetadata

# LEVEL_MIX_CHECK_ENV (the debug check) and POOL_SCRATCH_ENV (a family-private choice inside ``direct``: "0" never
# takes the scratch of the read-in-place rows from slots of the level-0 pool, see _direct_scratch) are read by the
# reader when it is attached (``LevelMixRead.decide_from_environment``); the names stay importable from here.
_READER_VARIABLES = (LEVEL_MIX_CHECK_ENV,)

_COPY_BLOCK_ROWS = 32
_COPY_BLOCK_WIDTH = 128
_READ_BLOCK_ITEMS = 4
#: The sparse MLA FMHA can read up to one KV tile past the last row its indices name (``sparse/offload.py``,
#: ``NVFP4_SCRATCH_TAIL_ROWS``): a scratch it reads carries a zeroed tail of that many rows.
_SCRATCH_TAIL_ROWS = 128
_logged_once: set[str] = set()


def _log_once(message: str) -> None:
    if message not in _logged_once:
        _logged_once.add(message)
        logger.info(message)


def level_mix_of(metadata: object) -> Optional["LevelMixBatch"]:
    """The two-level read state of an attention metadata; None when the forward reads one GPU level.

    None with level mix off, and while the metadata is bound to another KV cache manager than the one the state
    was built for. One-model speculative decoding without attention DP gives the draft layers a separate draft
    KV cache manager and runs them with the target's metadata (``prepare_for_draft_forward`` rebinds
    ``metadata.kv_cache_manager`` and the page tables). That manager has one GPU level, so every hook of the
    read path (they all ask this function) takes main's path for the draft forward and the target's two-level
    state is left as the target's ``prepare`` filled it.
    """
    state = getattr(metadata, "level_mix", None)
    if not isinstance(state, LevelMixBatch):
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
    copy_rows(
        pool_ptr, src.to(tl.int64), out_ptr, rows, valid, pool_ptr, False, ROW_WIDTH, BLOCK_W
    )


def copy_level0_rows(src_rows: torch.Tensor, pool: torch.Tensor, out: torch.Tensor) -> None:
    """Copy level-0 rows into scratch rows, byte for byte.

    Args:
        src_rows: ``[n]`` int32: the level-0 pool row of each scratch row, -1 to leave the scratch row alone.
        pool: The level-0 latent pool as rows of ``row_width`` one-byte elements.
        out: The scratch, at least ``n`` rows of ``row_width`` one-byte elements.
    """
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


class LevelMixBatch:
    """The two-level read state of one DSA metadata: the level-1 page table of the batch and the readers."""

    def __init__(self, metadata: "DSAtrtllmAttentionMetadata", reader: "LevelMixRead") -> None:
        self.reader = reader
        #: The device checks of the read path, as the reader decided when it was attached.
        self.check = bool(reader.check)
        manager = metadata.kv_cache_manager
        #: The KV cache manager whose two levels are read. While the metadata is bound to another one (a
        #: separate draft manager) ``level_mix_of`` hides this state.
        self.manager = manager
        #: Whether the low GPU level holds the level-0 bytes of a block (the lossless ``raw`` pages): the
        #: gather then copies a row, whatever the level-0 row layout is. Else it holds ``fp8rope`` records.
        self.raw_rows = reads_raw_rows(reader)
        #: The rows the last convert gather prepared, ``[rows, 1, head_dim]`` in the level-0 dtype: what a
        #: kernel that takes a tensor of rows (FlashMLA, FlashInfer) reads with the indices ``gather_rows``
        #: returned. None until a gather ran.
        self.gathered_rows: Optional[torch.Tensor] = None
        self._gather_layer = 0
        #: Whether attention runs on a kernel that takes a tensor of rows (FlashMLA below SM100, the
        #: FlashInfer FMHA of the inline-scale cache): such a step reads what the default connection gathers.
        self._tensor_kernel = bool(metadata.use_fp8_ds_mla) or get_sm_version() < 100
        if manager.dtype == tensorrt_llm.bindings.DataType.NVFP4:
            raise NotImplementedError("Level-mix read: the KV cache of level 0 is already NVFP4")
        if manager.dtype != tensorrt_llm.bindings.DataType.FP8 and not self.raw_rows:
            raise NotImplementedError(
                f"Level-mix read needs an FP8 level 0, the KV cache is {manager.dtype}"
            )
        if metadata._indexer_compress_ratio > 1 or (metadata.use_fp8_ds_mla and not self.raw_rows):
            raise NotImplementedError(
                "Level-mix read supports the plain DSA latent cache only (no KV compression ratio, no "
                "inline-scale layout)"
            )
        if metadata.sparse_metadata_params.enable_kv_cache_offload:
            raise NotImplementedError("Level-mix read does not support DSA KV cache offload")
        capture_graph = metadata.is_cuda_graph
        #: ``[max sequences, max blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            [metadata.max_num_sequences, manager.max_blocks_per_seq],
            cache_name="level_mix_block_table",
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
        # Generation scratch for a level 0 whose rows are not ``head_dim`` bytes (BF16): the metadata's own is
        # FP8 rows of ``head_dim`` bytes. Allocated here, like every buffer a captured graph reads.
        self._row_scratch: Optional[torch.Tensor] = None
        if self.raw_rows and manager.dtype != tensorrt_llm.bindings.DataType.FP8:
            pool = manager.get_unique_primary_pool()
            self._row_scratch = metadata.get_empty(
                metadata.cuda_graph_buffers,
                (
                    metadata.max_num_sequences * (1 + metadata.max_draft_tokens),
                    metadata.num_sparse_topk,
                    manager.head_dim,
                ),
                cache_name="level_mix_row_scratch",
                dtype=pool.dtype,
                capture_graph=capture_graph,
            )

    def _init_read_state(self, metadata: "DSAtrtllmAttentionMetadata") -> None:
        """What every level-mix read state has (the DeepSeek-V4 one too); needs ``self.reader``, ``block_table``."""
        device = self.block_table.device
        #: ``convert`` or ``direct``: the connection the manager's reader decided when it was attached
        #: (``LevelMixReader.read_mode``), fixed for the life of the metadata.
        self.mode = self.reader.read_mode
        self._decode = self.reader.decode_table(device)
        # Rows read so far: generation from level 0, generation from the read-in-place level, context from
        # level 0, context from the read-in-place level. Summed on the device, read by read_counts().
        self._row_counts = torch.zeros(4, dtype=torch.int64, device=device)
        # Every CUDA graph has a metadata, and so a state, of its own: the reader sums them per manager.
        self.reader.batches.add(self)
        # Steps prepared on this metadata, and those of them in which the Python of the read path ran (an eager
        # step; on the metadata of a CUDA graph: its warm-up and capture forwards). No Python runs in a replay,
        # so on a graph's metadata the difference is the steps replayed from the graph (read_counts()).
        self._on_graph_metadata = bool(metadata.is_cuda_graph)
        self._steps_prepared = 0
        self._steps_in_python = 0
        self._steps_in_python_generation_only = 0  # those of them without a context request
        self._step_open = False
        self._step_generation_only = False
        #: ``[max sequences, max blocks]`` int32, or None: how often the generation rows of batch row ``r``
        #: (counted among the generation requests) selected a token of block ``b`` since the counters were
        #: last read. Kept only when a level policy asked the reader for the selection
        #: (``reader.selection_source``, ``level_policy/dsa_selection.py``). Allocated here, with the read
        #: state and before any graph is captured: a tensor created inside a capture would be zeroed again by
        #: every replay.
        self._selection_counts: Optional[torch.Tensor] = None
        if getattr(self.reader, "selection_source", None) is not None:
            self._selection_counts = torch.zeros_like(self.block_table)
        # Whether a context / generation request of the batch has a block in the read-in-place level.
        self.ctx_has_level1 = False
        self.gen_has_level1 = False
        # Prefill indexer, one pass per level: flat key positions in the read-in-place view of every context KV
        # token, -1 where the token is in level 0; None while no context token is read from that level.
        self.ctx_key_mapping_fp8: Optional[torch.Tensor] = None
        self.ctx_key_mapping_scale: Optional[torch.Tensor] = None
        self.ctx_keys_in_level1: Optional[torch.Tensor] = None
        # Prefill indexer, one pass: flat key positions in the unified view (fp8, scale) of every context KV token.
        self.ctx_unified_mapping: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        # Indexer, one pass per level: per KV position of every request, whether its block is in the
        # read-in-place level (filled once per step by prepare; the merge of each layer reads it).
        self.level1_columns: Optional[torch.Tensor] = None
        self._key_groups: list[tuple[int, int, int, int]] = []
        self._key_group: dict[int, int] = {}

    # ---- per batch ----------------------------------------------------------------------------------------------

    def prepare(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        host_block_table: torch.Tensor,
        num_blocks_per_seq: torch.Tensor,
    ) -> None:
        """Split the batch's page table by level, on the host, before it is copied to the device.

        Args:
            metadata: The metadata being prepared.
            host_block_table: ``[num_seqs, blocks]`` int32, the level-0 page table the metadata built; rewritten in
                place: a block that is in the read-in-place level gets -1.
            num_blocks_per_seq: ``[num_seqs]``: the blocks each request's KV spans in this step.

        Raises:
            RuntimeError: A block the step reads has no page in either level, a block the step writes is in
                the read-in-place level (``level_mix_read.check_step_tables``), or the manager's level-0 slot
                of a block differs from the metadata's.
        """
        self._check_manager(metadata)
        if metadata.beam_width != 1:
            raise NotImplementedError("Level-mix read supports beam width 1 only")
        self._begin_step(metadata.num_contexts == 0)
        num_seqs, width = host_block_table.shape
        request_ids = list(metadata.request_ids[:num_seqs])
        level0, level1 = self.reader.page_tables(request_ids, width)
        table0 = host_block_table.numpy()
        # Checked and split: the blocks of the step's KV that the request's cache holds. The metadata's count
        # (it padded the blocks past each request's KV with -1) is an upper bound: for a row that verifies
        # draft tokens it is history + 2 x (1 + draft tokens) (the engine stages the step's tokens in the
        # cached count and in the sequence length), one step more than the manager allocated, and across a
        # block boundary that is one block more than the request has (run cap-glm-mtpdp-fln1). Such a block
        # has no page anywhere and no token: its entry stays what main makes of it.
        blocks = num_blocks_per_seq[:num_seqs].numpy().astype(np.int64)
        held = self._held_blocks(request_ids)
        used_blocks = blocks if held is None else np.minimum(blocks, held)
        # The one host check of a step, the same call in every reader's step hook: a used block in no level
        # ("Level-mix read: ..."), a block this step writes that is in the read-in-place level ("Level-mix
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
                f"Level-mix read: block {block} of request {metadata.request_ids[row]} is in level-0 slot "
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
        self.ctx_unified_mapping = None
        self._prepare_level1_columns(metadata, num_seqs)

    def _first_written_blocks(
        self, metadata: "DSAtrtllmAttentionMetadata", num_seqs: int, width: int
    ) -> Optional[list]:
        """Per request of the batch, the first block the kernels write in this step: cached tokens //
        tokens per block (``check_step_tables(first_written_block=...)``).

        None when the metadata does not say how many tokens are cached (the write is then not checked); a
        request it says nothing about gets ``width``: no block of the table is written.
        """
        params = getattr(metadata, "kv_cache_params", None)
        cached = getattr(params, "num_cached_tokens_per_seq", None)
        if cached is None:
            return None
        tokens_per_block = int(self.reader.layout.tokens_per_block)
        first = [int(tokens) // tokens_per_block for tokens in cached[:num_seqs]]
        return first + [int(width)] * (num_seqs - len(first))

    def _held_blocks(self, request_ids) -> Optional[np.ndarray]:
        """Blocks the KV cache of each request holds (allocated, in whatever level), ``[len(request_ids)]``.

        None when the manager does not keep the requests' native KV caches (nothing is bounded then).
        """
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
        """Refuse a call for a metadata that is bound to another manager (the hooks never make one: they find
        this state through ``level_mix_of``, which returns None then)."""
        if metadata.kv_cache_manager is not self.manager:
            raise NotImplementedError(
                "Level-mix read: this two-level read state belongs to another KV cache manager than the one "
                "the metadata is bound to (a forward on a separate draft manager reads one GPU level; ask "
                "level_mix_of(metadata) for the state)"
            )

    def _reads_level1(self, has_level1: bool) -> bool:
        # A captured graph replays the same kernels for every later batch: always read both levels there.
        return has_level1 or torch.cuda.is_current_stream_capturing()

    def _begin_step(self, generation_only: bool) -> None:
        """A step was prepared on this metadata (``prepare``: on the host, also before a graph replay).

        Args:
            generation_only: The step has no context request (the steps a CUDA graph can replay).
        """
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
        """The row index attention reads for every selected token, each from the level its block is in.

        ``direct``: a level-0 token is read in place (its row in the level-0 pool), a read-in-place token from
        a scratch row its record was dequantized into. ``convert`` (and whenever the scratch cannot be put on
        the pool's row lattice): every selected token gets an FP8 scratch row.

        Args:
            attention: The attention layer.
            metadata: The metadata of the step.
            topk_indices: ``[query rows, topk]`` int32: the KV positions each query row selected, -1 for none.
            forward_args: Receives the base pointer of the indices as ``aux_kv_cache_pool_ptr``.
            is_generation: Whether these are the generation rows of the batch.

        Returns:
            ``[query rows, topk]`` int32: the row of each selected position counted from that pointer, -1 for none.
        """
        self._check_manager(metadata)
        self._python_forward()
        if self._selection_counts is not None and is_generation:
            metadata._ensure_pool_view_cached()
            self.count_selection(
                metadata._cached_req_idx_gen, topk_indices, metadata._cached_tokens_per_block
            )
        why = ""
        self.gathered_rows = None
        self.reader.note_read(READ_CONVERT, why)
        return self._gather_rows_convert(
            attention, metadata, topk_indices, forward_args, is_generation
        )

    def count_selection(
        self, generation_rows: torch.Tensor, positions: torch.Tensor, positions_per_block: int
    ) -> None:
        """Note the blocks a generation step selected, for the level policy that asked for the selection.

        Two fixed-shape tensor operations on a buffer that exists before any capture, so a captured CUDA graph
        replays the counting with the selection of every replay.

        Args:
            generation_rows: ``[query rows]`` int: the batch row of each query row's request, counted among the
                generation requests of the step.
            positions: ``[query rows, k]`` int: the positions each query row selected (KV tokens; DeepSeek-V4:
                compressed rows), -1 for none.
            positions_per_block: Positions of one block.
        """
        counts = self._selection_counts
        num_rows, num_blocks = counts.shape
        rows = generation_rows.to(torch.int64).unsqueeze(1)
        blocks = torch.div(positions.clamp(min=0), positions_per_block, rounding_mode="floor").to(torch.int64)
        selected = (positions >= 0) & (blocks < num_blocks) & (rows >= 0) & (rows < num_rows)
        # An entry that names nothing adds 0 to entry (0, 0).
        flat = torch.where(selected, rows * num_blocks + blocks, 0)
        counts.view(-1).index_put_(
            (flat.reshape(-1),), selected.reshape(-1).to(counts.dtype), accumulate=True
        )


    def _gather_rows_convert(
        self,
        attention: "TrtllmAttention",
        metadata: "DSAtrtllmAttentionMetadata",
        topk_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
        is_generation: bool,
    ) -> torch.Tensor:
        """Give every selected token an FP8 scratch row read from the level its block is in (the prototype path).

        Returns:
            ``[query rows, topk]`` int32: the scratch row of each selected position, -1 for none.
        """
        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        metadata._ensure_pool_view_cached()
        pool = metadata._cached_pool_view  # [rows, 1, head_dim] FP8
        local_layer = attention.get_local_layer_idx(metadata)
        tokens_per_block = metadata._cached_tokens_per_block
        page_scale, layer_offset = manager.get_primary_pool_page_index_params(local_layer)
        num_rows, topk = topk_indices.shape
        num_contexts = metadata.num_contexts
        self._gather_layer = local_layer  # for the row copy of the raw pages (_decode_level1_rows)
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
        # The check reads the device back, which a graph capture cannot do.
        check = self.check and not torch.cuda.is_current_stream_capturing()
        if is_generation:
            compact = self._gather_generation_rows(metadata, rows0, rows1, pool)
            scratch = self._latent_generation_scratch(metadata)
            if check:
                lengths = metadata.kv_lens_cuda_runtime[num_contexts : metadata.num_seqs]
                valid = (topk_indices >= 0) & (
                    topk_indices < lengths[requests.long()].unsqueeze(1)
                )
                self._check_sources(metadata, attention, topk_indices, requests, valid, rows0, rows1)
        else:
            compact, scratch, valid = self._gather_context_rows(
                metadata, topk_indices, requests, rows0, rows1, pool
            )
            if check:
                self._check_sources(metadata, attention, topk_indices, requests, valid, rows0, rows1)
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        # A kernel that takes a tensor of rows reads the same rows through this view.
        self.gathered_rows = scratch.reshape(-1, 1, scratch.shape[-1])
        return compact

    def _latent_generation_scratch(self, metadata: "DSAtrtllmAttentionMetadata") -> Optional[torch.Tensor]:
        """The scratch rows of a generation step: the metadata's FP8 rows, or this state's own rows for a
        level 0 whose rows are not ``head_dim`` bytes."""
        return self._row_scratch if self._row_scratch is not None else metadata.nvfp4_mla_fp8_scratch

    def read_counts(self) -> dict[str, int]:
        """Rows attention read so far, by the GPU cache level they were read from.

        A generation row is one (query row, top-k entry) pair. A context row is one (query row, top-k entry)
        pair with the direct read, and one selected token of a request with ``convert`` (query rows of a prefill
        chunk that select the same token share its scratch row there). Synchronizes the device.
        """
        generation0, generation1, context0, context1 = self._row_counts.tolist()
        # Steps, by how they ran. On the metadata of a CUDA graph: replayed from the graph (prepared, and no
        # Python of the read path ran), or captured (the warm-up and capture forwards of the graph). On the
        # eager metadata: run eagerly, or prepared and not run through this read path.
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
        """Dequantize the records ``rows1`` (``[n, k]``, -1 to skip) into ``scratch`` rows ``[n, k, head_dim]``.
        The ``raw`` pages hold level-0 bytes: their rows are copied (``rows1`` then counts rows of the layer:
        ``slot * tokens_per_block + token``)."""
        if self.raw_rows:
            copy_level1_rows(self.reader, self._gather_layer, rows1, scratch)
            return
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
        scratch = self._latent_generation_scratch(metadata)
        compact = metadata.nvfp4_mla_compact_indices
        if scratch is None or compact is None:
            raise RuntimeError("Level-mix read: the generation scratch rows were not allocated")
        if num_rows > scratch.shape[0] or topk != scratch.shape[1]:
            raise RuntimeError(
                f"Level-mix read: {num_rows} generation rows of {topk} entries exceed the allocated "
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
        # Rows are copied as bytes (a BF16 row is 2 x head_dim of them).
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
            raise RuntimeError("Level-mix read: the DSA context has no KV tokens")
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

    def _check_sources(
        self,
        metadata: "DSAtrtllmAttentionMetadata",
        attention: "TrtllmAttention",
        topk_indices: torch.Tensor,
        requests: torch.Tensor,
        valid: torch.Tensor,
        rows0: torch.Tensor,
        rows1: Optional[torch.Tensor],
    ) -> None:
        """Fail if a selected token has no source row, or one in both levels (synchronizes the device)."""
        in_level0 = rows0 >= 0
        in_level1 = rows1 >= 0 if rows1 is not None else torch.zeros_like(in_level0)
        bad = valid & (in_level0 == in_level1)
        if not bool(bad.any()):
            return
        row, column = (int(index) for index in bad.nonzero()[0])
        token = int(topk_indices[row, column])
        raise RuntimeError(
            f"Level-mix read: layer {attention.layer_idx}, query row {row} selected KV position {token} of "
            f"batch request {int(requests[row])} (block {token // metadata._cached_tokens_per_block}), which "
            f"has level-0 row {int(rows0[row, column])} and read-in-place row "
            f"{int(rows1[row, column]) if rows1 is not None else 'not looked up'}: expected exactly one"
        )

    # ---- indexer: the keys --------------------------------------------------------------------------------------

    def indexer_key_view(self, indexer: "Indexer", metadata: "DSAtrtllmAttentionMetadata") -> torch.Tensor:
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


    def _prepare_level1_columns(self, metadata: "DSAtrtllmAttentionMetadata", num_seqs: int) -> None:
        """Per KV position of the batch, whether its block is in the read-in-place level (one pass per level).

        Computed here, once per step and outside any captured graph, so that the merge of every indexer layer
        is one kernel.
        """
        rows_per_block = self._key_rows_per_block(metadata)
        if self.level1_columns is None:
            self.level1_columns = metadata.get_empty(
                metadata.cuda_graph_buffers,
                [metadata.max_num_sequences, self.block_table.shape[1] * rows_per_block],
                cache_name="level_mix_level1_columns",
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
        """Score the generation rows against the keys of both levels.

        One pass (direct): the kernel runs once, on the unified view and the unified page table of the batch;
        every KV position is scored from the level its block is in.

        One pass per level (convert): the kernel scores every KV position through one key view and one page
        table, so it runs once per level; in each pass the blocks of the other level point at page 0 of this
        pass's view and their logits are dropped by the merge.

        Args:
            indexer: The layer's indexer.
            metadata: The metadata of the step.
            run_logits: ``(key view, page table) -> logits [rows, KV positions]``: the paged MQA logits kernel
                with every other argument bound.
            k_cache: The level-0 key view.
            block_table: The level-0 page table the kernel takes (the blocks of the other level are 0 in it).

        Returns:
            The logits of every (query row, KV position).
        """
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
                kernel_table1 = kernel_table1.repeat_interleave(kernel_rows // num_generations, dim=0)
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
        """The generation request of every kernel row of a ragged verification step; None for a uniform step.

        Ragged verification (DSpark confidence scheduling) gives each request its own number of query rows and
        scores them one kernel row per query token. The metadata keeps the request of every row (counted among
        the generation requests) in ``row_req_idx_cuda``, a buffer of stable address: ``prepare`` writes the
        host's windows into it, and inside a captured graph ``apply_device_ragged_layout`` writes the windows
        the device selected before the first layer runs. Main's own expanded page table
        (``block_table_expanded``) follows the same row -> request map.
        """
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
        """Prefill indexer: the flat key positions of the context KV tokens, by level (host tensors).

        One pass (direct, when every indexer layer shares one unified page table): the positions in the unified
        view are kept for :meth:`gather_context_keys`. Otherwise the positions in the read-in-place view are
        kept for :meth:`merge_context_keys`.

        Args:
            metadata: The metadata being prepared.
            kv_positions: ``[total KV]`` position of each context KV token in its request.
            req_indices: ``[total KV]`` batch row of each token.
            fp8_indices: ``[total KV]`` flat position of each token's key in the level-0 view.
            scale_indices: ``[total KV]`` flat position of each token's key scale in the level-0 view.
            compute_mappings: Page table -> the same two mappings for a view with that page table.

        Returns:
            The level-0 mappings with -1 (the gather skips it) for tokens in the read-in-place level.
        """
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
        """Prefill indexer, one pass per level: fill in the keys of the tokens in the read-in-place level.

        Args:
            indexer: The layer's indexer.
            metadata: The metadata of the step.
            k_fp8: ``[num_k_tokens, gather_head_dim]`` keys gathered from level 0 (rows of read-in-place tokens
                were skipped and hold nothing).
            k_scale: ``[num_k_tokens, 1]`` their scales.
            k_token_start: First context KV token of the chunk.
            num_k_tokens: KV tokens of the chunk.
            gather_head_dim: Key bytes per token.

        Returns:
            The keys and scales of the chunk, each read from the level its block is in.
        """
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
        in_level1 = self.ctx_keys_in_level1[k_token_start : k_token_start + num_k_tokens].unsqueeze(1)
        merged = torch.where(in_level1, level1_fp8.view(torch.uint8), k_fp8.view(torch.uint8))
        return merged.view(k_fp8.dtype), torch.where(in_level1, level1_scale, k_scale)


def _first(mask) -> tuple[int, int]:
    """Row and column of the first True of a 2-D numpy mask."""
    rows, columns = mask.nonzero()
    return int(rows[0]), int(columns[0])
