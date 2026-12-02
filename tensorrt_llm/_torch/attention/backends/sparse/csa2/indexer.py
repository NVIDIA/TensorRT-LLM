# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 candidate adaptation of the shared DSA/DeepSeek-V4 indexer workflow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.distributed.ops import allgather
from tensorrt_llm._torch.modules.top_k import TopK, TopKImplementation
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

try:
    from tensorrt_llm.deep_gemm import (
        fp8_fp4_paged_sparse_mqa_logits,
        fp8_fp4_sparse_mqa_logits,
        get_paged_sparse_mqa_logits_metadata,
        get_sparse_mqa_logits_metadata,
    )

    _HAS_SPARSE_MQA_LOGITS = True
except ImportError:  # The bundled DeepGEMM predates the sparse indexer kernels
    _HAS_SPARSE_MQA_LOGITS = False

try:
    from tensorrt_llm.deep_gemm import fp8_fp4_mqa_logits as _fp8_fp4_mqa_logits
except ImportError:
    _fp8_fp4_mqa_logits = None

# Elements per row chunk of the short-sequence select-all path (rows x candidates): bounds each
# int64 temporary of the slot mapping and the selection to 32 MiB.
_SHORT_SELECT_MAX_ELEMS = 1 << 22

# Query rows per CTA of DeepGEMM's sm120_fp4_mqa_logits (BLOCK_Q): a CTA scans the
# union of its rows' key ranges, so each key split gets a whole query block.
_SPLIT_DECODE_BLOCK_Q = 4
# Target CTAs (rows x splits) for one split-key decode launch; more blocks than
# this stopped helping at 1-8 rows of 16K-37K keys on SM120 (188 SMs).
_SPLIT_DECODE_TARGET_BLOCKS = 128
_SPLIT_DECODE_CHOICES = (64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
# Eagerly built constant rows (Top-K row bounds) retained per indexer: rows of at
# most this many queries (decode/graph batches), and at most this many entries.
_CONSTANT_ROW_CACHE_COUNT = 256
_CONSTANT_ROW_CACHE_ENTRIES = 1024


def _split_decode_count(rows: int, width: int) -> int:
    """Number of disjoint key sub-ranges per decode row (fixed per geometry)."""
    for splits in _SPLIT_DECODE_CHOICES:
        if (
            rows * splits <= _SPLIT_DECODE_TARGET_BLOCKS
            and width % splits == 0
            and (width // splits) % 64 == 0
        ):
            return splits
    return 1

from ..dsa.indexer import _INDEXER_MQA_LOGITS_ELEM_BUDGET, Indexer, _split_prefill_queries
from ..dsa.params import DSAParams
from ..params import use_self_sampling_gvr
from .kernel import (
    dsl_available,
    finalize_selection_,
    gather_candidate_scores,
    gather_owner_index_keys,
    index_key_gather_supported,
    mask_logits_,
    mask_positions_,
    mask_split_positions,
    publish_candidates_,
)
from .metadata import CSA2TrtllmMetadata
from .split_decode_replicate import replicate_split_queries
from .split_decode_replicate import warm as replicate_split_queries_warm
from .params import CSA2ForwardState, CSA2Layout, CSA2Mode, CSA2Params
from .quantization import (
    INDEX_DATA_BYTES,
    INDEX_PAGE_ROWS,
    INDEX_SCALE_BYTES,
    pack_index_queries_split,
)


# Query rows per dense candidate-consumer tile: bounds the dense prefix logits
# plus the gathered candidate scores and masks below the owner layer's own
# prefill logits tile.
_DENSE_CANDIDATE_TILE_ROWS = 512


@dataclass
class _ChunkInputs:
    """Packed owner keys and logical bounds for one CSA2 query tile."""

    k_data: torch.Tensor
    k_scale: torch.Tensor
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    logical_positions: Optional[torch.Tensor] = None
    visible_lengths: Optional[torch.Tensor] = None
    # DeepGEMM sparse MQA logits: per-row sorted sparse block ids, the logical
    # position of every sparse-logits column and the number of valid leading columns
    sparse_indices: Optional[torch.Tensor] = None
    sparse_positions: Optional[torch.Tensor] = None
    sparse_counts: Optional[torch.Tensor] = None
    # Every row's domain is column ``[0, width)`` of the logits (one shared K
    # prefix), so selection reads the logits in place without a column gather.
    shared_columns: bool = False
    # Candidate consumers on the dense kernels: each row's candidate logical
    # positions ``[queries, candidates]`` into the shared K prefix. The prefix
    # is scored densely once and each row gathers its candidate columns.
    candidate_columns: Optional[torch.Tensor] = None


@dataclass
class _QueryChunk:
    """Lazy K preparation, after request-level TP splitting for candidate K."""

    token_start: int
    token_end: int
    k_token_count: int
    load: Optional[Callable[[], _ChunkInputs]] = None
    load_tile: Optional[Callable[[int, int], _ChunkInputs]] = None
    keys_per_query: int = 0
    max_query_tokens: Optional[int] = None
    is_prefill: bool = True


class CSA2Indexer(Indexer):
    """Prepare owner-cache candidates and publish CSA2 logical selections.

    This subclass owns chunk loading, candidate workspace limits and routing
    publication. It reuses the base indexer's MQA dispatch, TP query partition
    calculation and TopK module. Cache writes and layer ordering belong to the
    backend.
    """

    def __init__(
        self,
        layout: CSA2Layout,
        layer_idx: int,
        heads: int,
        head_dim: int,
        options: CSA2Params | None = None,
    ) -> None:
        layer = layout.layer(layer_idx)
        if layer.mode not in (CSA2Mode.FULL, CSA2Mode.REINDEX):
            raise ValueError("Only CSA2 Full/Reindex layers construct an indexer")
        super().__init__(
            quant_config=None,
            pos_embd_params=None,
            mla_params=None,
            skip_create_weights_in_init=True,
            sparse_params=DSAParams(
                index_n_heads=heads,
                index_head_dim=head_dim,
                index_topk=layout.index_topk,
                indexer_k_dtype="fp4",
            ),
            dtype=torch.bfloat16,
            layer_idx=layer_idx,
            projection_free=True,
        )
        self.layout = layout
        self.options = options or CSA2Params(layout=layout)
        sm = get_sm_version() if torch.cuda.is_available() else 0
        compatible = IS_CUTLASS_DSL_AVAILABLE and 100 <= sm < 110
        exact = (
            TopKImplementation.CUTE_DSL_RADIX
            if compatible and self.options.use_cute_dsl_topk
            else TopKImplementation.CUDA_RADIX
        )
        # SM120 decode also runs the exact CuTe-DSL radix-filter Top-K (one
        # cluster launch per call instead of CUDA radix split + merge); its
        # prefill and the heuristic/GVR engines keep the SM100-only gate.
        decode_exact = exact
        if (
            IS_CUTLASS_DSL_AVAILABLE
            and 120 <= sm < 130
            and self.options.use_cute_dsl_topk
        ):
            decode_exact = TopKImplementation.CUTE_DSL_RADIX
        if not torch.cuda.is_available():
            exact = decode_exact = TopKImplementation.TORCH
        prefill, decode = exact, decode_exact
        if compatible and self.options.enable_heuristic_topk:
            if self.options.use_self_sampling_topk and use_self_sampling_gvr(
                enable_heuristic_topk=True,
                use_self_sampling_topk=True,
                index_topk=self.index_topk,
                compress_ratio=1,
                is_cute_dsl_available=True,
                sm_version=sm,
            ):
                prefill = decode = TopKImplementation.CUTE_DSL_GVR
            elif (
                not self.options.use_self_sampling_topk
                and layer.mode == CSA2Mode.FULL
                and head_dim == 128
                and self.index_topk in (512, 1024, 2048)
            ):
                decode = TopKImplementation.CUTE_DSL_GVR
        self.top_k.prefill_implementation = prefill
        self.top_k.decode_implementation = decode
        self.top_k.gvr_self_sampling = self.options.use_self_sampling_topk
        self.candidate_top_k: TopK | None = None
        # DeepGEMM's sparse MQA logits score only the published candidate blocks
        # in candidate consumers. They need SM100, 32 heads of 128D MXFP4 rows
        # and candidate blocks that are multiples of 16 or 8 positions; other
        # geometries gather each query's candidate rows for the dense kernels.
        self.sparse_block = next(
            (block for block in (16, 8) if layout.candidate_block_size % block == 0), 0
        )
        self.use_sparse_candidates = bool(
            self.options.use_sparse_candidate_logits
            and _HAS_SPARSE_MQA_LOGITS
            and layer.mode == CSA2Mode.REINDEX
            and layer.candidate_source not in (None, layer_idx)
            and 100 <= sm < 110
            and heads == 32
            and head_dim == 128
            and self.sparse_block > 0
        )

    def _configure_candidate_topk(self, max_positions: int) -> None:
        if max_positions < 0:
            raise ValueError("CSA2 candidate position bound must be nonnegative")
        # Warmup and draft metadata may use different admitted KV bounds on
        # the same layer. Keep the selector at the immutable model budget;
        # only its caller-owned publication tensor follows the current bound.
        count = self.layout.candidate_topk_blocks
        if self.candidate_top_k is None:
            self.candidate_top_k = TopK(
                count,
                prefill_implementation=(
                    TopKImplementation.TORCH
                    if self.top_k.prefill_implementation == TopKImplementation.TORCH
                    else TopKImplementation.CUDA_RADIX
                ),
            )
        elif self.candidate_top_k.top_k != count:
            raise ValueError("CSA2 candidate block budget must remain fixed for an indexer")

    def _constant_rows(self, count: int, value: int, device: torch.device) -> torch.Tensor:
        """Int32 ``[count]`` tensor filled with ``value``; contents never change.

        Same pattern as ``_split_decode_bounds``: an eager call fills its row
        now and retains it (small counts only, never evicted, so a graph that
        captured it can keep reading it). A capture reuses a retained eager row
        and records no fill; without one, the graph gets its own uncached row,
        kept by the graph pool and refilled on every replay. Eager calls never
        see a capture-time row, whose fill only runs when its graph replays.
        """
        cache = self.__dict__.setdefault("_constant_row_cache", {})
        key = (str(device), count, value)
        rows = cache.get(key)
        if rows is not None:
            return rows
        rows = torch.full((count,), value, dtype=torch.int32, device=device)
        if (
            count <= _CONSTANT_ROW_CACHE_COUNT
            and len(cache) < _CONSTANT_ROW_CACHE_ENTRIES
            and not (rows.is_cuda and torch.cuda.is_current_stream_capturing())
        ):
            cache[key] = rows
        return rows

    def _split_decode_supported(self, q_data: torch.Tensor, q_scale: Optional[torch.Tensor]) -> bool:
        """One split-key DeepGEMM launch can score every decode row (SM120 FP4)."""
        return (
            _fp8_fp4_mqa_logits is not None
            and q_scale is not None
            and q_data.is_cuda
            and self.use_fp4
            and self.head_dim == 128
            and self.n_heads in (16, 32, 64)
            and dsl_available()
            and 120 <= get_sm_version() < 130
        )

    def _split_decode_bounds(
        self, rows: int, width: int, splits: int, device: torch.device
    ) -> torch.Tensor:
        """Int32 ``[2, rows * splits * BLOCK_Q]`` key starts/ends of the replicated rows.

        Replica ``p`` of split ``s`` of row ``r`` starts at ``r * width + s * chunk``;
        only ``p == 0`` scores (``chunk`` keys), the block's other rows are empty so
        the block scans exactly its sub-range. Contents never change: built
        eagerly once per geometry and retained; while capturing without an eager
        entry the graph builds its own copy on every replay.
        """
        cache = self.__dict__.setdefault("_split_decode_cache", {})
        key = (str(device), rows, width, splits)
        bounds = cache.get(key)
        if bounds is not None:
            return bounds
        block = _SPLIT_DECODE_BLOCK_Q
        chunk = width // splits
        index = torch.arange(rows * splits * block, dtype=torch.int64, device=device)
        lane = index % block
        split = (index // block) % splits
        row = index // (block * splits)
        starts = row * width + split * chunk
        ends = torch.where(lane == 0, starts + chunk, starts)
        bounds = torch.stack((starts, ends)).to(torch.int32)
        if not (bounds.is_cuda and torch.cuda.is_current_stream_capturing()):
            cache[key] = bounds
        return bounds

    def _split_key_decode_raw(
        self,
        q_data: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        k_data: torch.Tensor,
        k_scale: torch.Tensor,
        width: int,
    ) -> tuple[torch.Tensor, int, int, int, int]:
        """Split-key DeepGEMM output and its layout ``(out, splits, chunk, row_stride, split_stride)``.

        Logit ``k`` of sub-range ``s`` of row ``r`` (column ``s * chunk + k``) is
        ``out.view(-1)[r * row_stride + s * split_stride + k]``.
        """
        rows, heads = q_data.shape[0], q_data.shape[1]
        splits = _split_decode_count(rows, width)
        block = _SPLIT_DECODE_BLOCK_Q
        chunk = width // splits
        reps = splits * block
        bounds = self._split_decode_bounds(rows, width, splits, q_data.device)
        # Materialized replicas: with one row, reshape of the expand is a stride-0 view.
        scale = q_scale.contiguous().view(torch.int32).reshape(rows, heads)
        # CUDA-graph decode: one Triton launch writes the three replica buffers
        # (raw-bit copies, the same bytes). Eager calls keep the ATen copies and
        # only compile the kernel once per head count.
        replicas = replicate_split_queries(q_data, scale, weights, reps)
        if replicas is not None:
            q, scale, w = replicas
        else:
            replicate_split_queries_warm(q_data, scale, weights, reps)
            q = q_data.view(torch.int8)
            q = q[:, None].expand(rows, reps, heads, q.shape[2]).contiguous()
            q = q.view(rows * reps, heads, q.shape[3])
            scale = scale[:, None].expand(rows, reps, heads).contiguous().view(rows * reps, heads)
            w = weights[:, None].expand(rows, reps, heads).contiguous().view(rows * reps, heads)
        out = _fp8_fp4_mqa_logits(
            (q, scale),
            (k_data.view(torch.int8), k_scale.contiguous().view(torch.int32).reshape(-1)),
            w,
            bounds[0],
            bounds[1],
            clean_logits=False,
            max_seqlen_k=chunk,
        )
        stride = out.stride(0)
        return out, splits, chunk, reps * stride, block * stride

    def _split_key_decode_logits(
        self,
        q_data: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        k_data: torch.Tensor,
        k_scale: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """FP32 ``[rows, width]`` logits of row ``r`` over keys ``[r * width, (r + 1) * width)``.

        One DeepGEMM launch replaces one launch per row: each row is replicated
        into ``splits`` query blocks that each scan a disjoint key sub-range, and
        compressed logits put sub-range ``s`` of row ``r`` in replica row
        ``(r * splits + s) * BLOCK_Q``. Every logit is the same per-(query, key)
        computation as the per-row call, so the values are bitwise identical.
        """
        rows = q_data.shape[0]
        out, splits, chunk, row_stride, split_stride = self._split_key_decode_raw(
            q_data, q_scale, weights, k_data, k_scale, width
        )
        return (
            out.as_strided((rows, splits, chunk), (row_stride, split_stride, 1))
            .contiguous()
            .view(rows, width)
        )

    def select_split_decode(
        self,
        q_data: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        k_data: torch.Tensor,
        k_scale: torch.Tensor,
        logical_positions: torch.Tensor,
        visible_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        score_hook: Optional[Callable[[torch.Tensor], None]] = None,
        radix_aux_indices: Optional[torch.Tensor] = None,
        radix_aux_logits: Optional[torch.Tensor] = None,
        gvr_prior_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode selection for all rows at once over per-row gathered keys.

        Row ``r`` owns keys ``[r * width, (r + 1) * width)`` whose columns map to
        ``logical_positions[r]`` (``[rows, width]``). Equivalent, row by row, to
        ``forward_prepared`` on each row's own keys with full-width bounds: the
        logits come from one split-key launch, then one mask, one Top-K and one
        finalize run over every row.
        """
        width = logical_positions.shape[1]
        rows = q_data.shape[0]
        masked_valid = None
        if not (q_data.is_cuda and dsl_available() and rows > 0 and width > 0):
            logits = self._split_key_decode_logits(
                q_data, q_scale, weights, k_data, k_scale, width
            )
        else:
            out, splits, chunk, row_stride, split_stride = self._split_key_decode_raw(
                q_data, q_scale, weights, k_data, k_scale, width
            )
            fused = None
            if torch.cuda.is_current_stream_capturing():
                # CUDA-graph decode only: assemble the split-key output into
                # row-major logits and mask them in one launch (the same bytes as
                # the assembly copy + mask_positions_).
                fused = mask_split_positions(
                    out, splits, chunk, row_stride, split_stride, logical_positions,
                    visible_lengths,
                )
            else:
                # Eager (mixed) steps keep the assembly copy + mask launches; only
                # compile the graph kernel here, once per signature (no launch).
                warm = self.__dict__.setdefault("_split_mask_warm", set())
                signature = (
                    q_data.device.index,
                    logical_positions.dtype,
                    visible_lengths.dtype,
                    logical_positions.stride(0) == 0,
                )
                if signature not in warm:
                    mask_split_positions(
                        out, splits, chunk, row_stride, split_stride, logical_positions,
                        visible_lengths, compile_only=True,
                    )
                    warm.add(signature)
            if fused is not None:
                logits, masked_valid = fused
            else:
                logits = (
                    out.as_strided((rows, splits, chunk), (row_stride, split_stride, 1))
                    .contiguous()
                    .view(rows, width)
                )
        return self._select_mapped_logits(
            logits,
            None,
            None,
            logical_positions,
            visible_lengths,
            output_indices,
            score_hook,
            False,
            radix_aux_indices,
            radix_aux_logits,
            gvr_prior_indices,
            masked_valid=masked_valid,
        )

    def select_prepared_scores(
        self,
        scores: torch.Tensor,
        output_indices: torch.Tensor,
        row_starts: Optional[torch.Tensor],
        row_ends: Optional[torch.Tensor],
        *,
        is_prefill: bool = True,
        radix_aux_indices: Optional[torch.Tensor] = None,
        radix_aux_logits: Optional[torch.Tensor] = None,
        candidate: bool = False,
        gvr_prior_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Invoke the configured main TopK or the candidate-source block TopK.

        ``row_starts``/``row_ends`` default to the full score width; decode TopK
        only consumes the row ends. Constant bounds come from a small cache so
        graph-captured layers do not refill them.
        """
        if scores.shape[0] == 0 or scores.shape[1] == 0:
            return output_indices.fill_(-1)
        count, width = scores.shape
        if row_ends is None:
            row_ends = self._constant_rows(count, width, scores.device)
        if row_starts is None and is_prefill:
            row_starts = self._constant_rows(count, 0, scores.device)
        selector = self.candidate_top_k if candidate else self.top_k
        if selector is None or output_indices.shape[1] != selector.top_k:
            raise ValueError("CSA2 TopK output must match its configured selection domain")
        implementation = (
            selector.prefill_implementation if is_prefill else selector.decode_implementation
        )
        if implementation in (TopKImplementation.CUTE_DSL_RADIX, TopKImplementation.CUTE_DSL_GVR):
            # Exact DSL uses wide vector copies; pad storage without extending
            # row bounds. Self-sampling also benefits from this native layout.
            if (
                scores.stride(1) != 1
                or scores.stride(0) % 8
                or scores.data_ptr() % 32
                or scores.shape[1] % 8
            ):
                scores = F.pad(scores.contiguous(), (0, -scores.shape[1] % 8), value=-torch.inf)
        if not is_prefill:
            return selector(
                scores,
                output_indices,
                is_prefill=False,
                sequence_lengths=(
                    row_ends if selector.compress_ratio == 1 else row_ends * selector.compress_ratio
                ),
                scan_lengths=row_ends,
                next_n=1,
                max_seq_len=scores.shape[1],
                radix_aux_indices=radix_aux_indices,
                radix_aux_logits=radix_aux_logits,
                gvr_ext_kwargs={"gvr_prior_indices": gvr_prior_indices}
                if selector.needs_gvr_prior
                else None,
            )
        return selector(
            scores, output_indices, is_prefill=True, row_starts=row_starts, row_ends=row_ends
        )

    def _select_all_visible(
        self,
        positions: torch.Tensor,
        visible: torch.Tensor,
        row_limits: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Select every valid logical candidate once its cardinality is bounded by K."""
        offsets = torch.arange(positions.shape[1], device=positions.device)[None, :]
        valid = (positions >= 0) & (positions < visible[:, None])
        valid &= offsets < row_limits[:, None]
        sentinel = torch.iinfo(torch.int64).max
        selected = torch.where(valid, positions.long(), sentinel).sort(-1).values
        selected = torch.where(selected == sentinel, -1, selected).to(torch.int32)
        selected = selected[:, : self.index_topk]
        output.copy_(F.pad(selected, (0, self.index_topk - selected.shape[1]), value=-1))
        return output

    def _select_short_rows(self, metadata, positions: torch.Tensor, visible: torch.Tensor,
                           output: torch.Tensor) -> torch.Tensor:
        """Short-sequence path: every visible, mapped candidate of each query row, in row chunks.

        The slot mapping and the selection build several [rows, width] int64 temporaries. A prefill step
        of many short requests (rows up to max_num_tokens) made them GiB-sized, a peak the memory profile
        (one long request) never sees. Rows are independent, so row chunks give the same output with each
        temporary bounded by _SHORT_SELECT_MAX_ELEMS elements.
        """
        count = positions.shape[0]
        step = max(1, _SHORT_SELECT_MAX_ELEMS // max(int(positions.shape[1]), 1))
        for r0 in range(0, count, step):
            r1 = min(count, r0 + step)
            tile = positions[r0:r1]
            slots = metadata.global_slot_tile(self.layer_idx, r0, r1, tile)
            tile = torch.where(slots >= 0, tile, -1)
            self._select_all_visible(
                tile,
                visible[r0:r1],
                torch.full((r1 - r0,), tile.shape[1], dtype=torch.int32, device=tile.device),
                output[r0:r1],
            )
        return output

    def forward_prepared(
        self,
        q_data: torch.Tensor,
        k_data: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
        q_scale: Optional[torch.Tensor] = None,
        *,
        logical_positions: Optional[torch.Tensor] = None,
        visible_lengths: Optional[torch.Tensor] = None,
        score_hook: Optional[Callable[[torch.Tensor], None]] = None,
        is_prefill: bool = True,
        radix_aux_indices: Optional[torch.Tensor] = None,
        radix_aux_logits: Optional[torch.Tensor] = None,
        gvr_prior_indices: Optional[torch.Tensor] = None,
        sparse_indices: Optional[torch.Tensor] = None,
        sparse_positions: Optional[torch.Tensor] = None,
        sparse_counts: Optional[torch.Tensor] = None,
        shared_columns: bool = False,
        candidate_columns: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CSA2 logical selection over the shared quantized MQA kernels.

        Q is [queries, heads, data_dim], K is [keys, data_dim]. FP4 data
        contains packed E2M1 bytes; Q/K scales contain one int32 word of
        four UE8M0 bytes per 128D vector. FP8 retains the ordinary DSA
        scale contract. Row bounds are int32 [queries] in the shared K axis.
        Output is caller-owned int32 [queries, top_k].

        Without a logical map the output preserves DSA's row-local, unsorted
        offsets and its no-clean logits fast path. With a [queries, candidates]
        logical map, each map starts at its row's K start. Invalid/future
        candidates are masked before the optional hook. The output contains
        sorted logical positions followed by -1 padding. The hook can publish
        hierarchical candidate information, but cannot change request/cache
        ownership or bypass this instance's QK/TopK dispatch.
        """
        count = q_data.shape[0]
        if not is_prefill and logical_positions is None:
            logical_positions = torch.arange(k_data.shape[0], device=q_data.device).expand(
                count, -1
            )
            visible_lengths = row_ends - row_starts
        if output_indices.shape != (count, self.index_topk):
            raise ValueError("Prepared indexer output must match query rows and configured Top-K")
        if score_hook is not None and logical_positions is None:
            raise ValueError("A score hook requires explicit logical candidate positions")
        if logical_positions is not None:
            if logical_positions.ndim != 2 or logical_positions.shape[0] != count:
                raise ValueError("Logical candidates must have one row per query")
            if visible_lengths is None or visible_lengths.shape != (count,):
                raise ValueError("Logical candidates require per-query visibility lengths")
        if count == 0 or k_data.shape[0] == 0:
            if score_hook is not None:
                score_hook(
                    torch.full(
                        logical_positions.shape,
                        -torch.inf,
                        dtype=torch.float32,
                        device=q_data.device,
                    )
                )
            return output_indices.fill_(-1)
        override = getattr(self.options, "indexer_override", None)
        if (
            override is not None
            and is_prefill
            and shared_columns
            and sparse_indices is None
            and logical_positions is not None
            and q_scale is not None
            and gvr_prior_indices is None
            and not (
                self.options.skip_indexer_for_short_seqs
                and candidate_columns is None
                and score_hook is None
                and logical_positions.shape[1] <= self.index_topk
            )
        ):
            done = override.prefill(
                q_data,
                q_scale,
                weights,
                k_data=k_data,
                k_scale=k_scale,
                logical_positions=logical_positions,
                visible=visible_lengths,
                out=output_indices,
                score_hook=score_hook,
                candidate_columns=candidate_columns,
            )
            if done is not None:
                return output_indices
        if candidate_columns is not None and score_hook is None and sparse_indices is None:
            return self._select_candidate_columns(
                q_data,
                k_data,
                k_scale,
                weights,
                row_starts,
                row_ends,
                q_scale,
                logical_positions,
                candidate_columns,
                visible_lengths,
                output_indices,
                is_prefill,
            )
        if (
            self.options.skip_indexer_for_short_seqs
            and sparse_indices is None
            and logical_positions is not None
            and logical_positions.shape[1] <= self.index_topk
            and score_hook is None
        ):
            return self._select_all_visible(
                logical_positions,
                visible_lengths,
                row_ends - row_starts,
                output_indices,
            )
        if sparse_indices is not None:
            # Score only the candidate blocks; the columns follow the published
            # candidate order, whose valid entries form a per-row prefix.
            logits = self._sparse_candidate_logits(
                q_data,
                q_scale,
                weights,
                sparse_indices,
                keys=(k_data, k_scale),
                valid_counts=sparse_counts.reshape(-1),
            )
            return self._select_mapped_logits(
                logits,
                None,
                None,
                sparse_positions,
                visible_lengths,
                output_indices,
                None,
                is_prefill,
                radix_aux_indices,
                radix_aux_logits,
                gvr_prior_indices,
                valid_counts=sparse_counts,
            )
        logits = self._call_mqa_logits(
            q_data,
            k_data,
            k_scale,
            weights,
            row_starts,
            row_ends,
            q_scale,
            clean_logits=logical_positions is not None,
        )
        if logical_positions is None:
            return self.select_prepared_scores(logits, output_indices, row_starts, row_ends)
        if shared_columns:
            row_starts = row_ends = None
        return self._select_mapped_logits(
            logits,
            row_starts,
            row_ends,
            logical_positions,
            visible_lengths,
            output_indices,
            score_hook,
            is_prefill,
            radix_aux_indices,
            radix_aux_logits,
            gvr_prior_indices,
        )

    def _select_candidate_columns(
        self,
        q_data: torch.Tensor,
        k_data: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        shared_positions: torch.Tensor,
        candidates: torch.Tensor,
        visible_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Candidate selection over densely scored shared-prefix logits.

        ``k_data`` is one request's shared prefix (logical positions
        ``[0, width)``, unbacked ones ``-1`` in ``shared_positions``), every row
        bounded by ``[0, width)``. A (query, key) logit does not depend on the
        key's column, so gathering column ``candidates[r, c]`` of the dense
        logits gives the bits the per-row candidate key gather scores. The
        validity of each candidate is the per-row gather's: in-range and
        backed; ``visible_lengths <= width`` masks the rest.
        """
        width = k_data.shape[0]
        logits = self._call_mqa_logits(
            q_data,
            k_data,
            k_scale,
            weights,
            row_starts,
            row_ends,
            q_scale,
            clean_logits=False,
        )
        columns = candidates.clamp(0, width - 1).long()
        scores = logits.gather(1, columns)
        del logits
        valid = (candidates >= 0) & (candidates < width)
        valid &= shared_positions[0][columns] >= 0
        del columns
        logical = torch.where(valid, candidates, -1)
        del valid
        return self._select_mapped_logits(
            scores,
            None,
            None,
            logical,
            visible_lengths,
            output_indices,
            None,
            is_prefill,
        )

    def _invalidate_emission_holes(self, bad_rows: torch.Tensor) -> None:
        """Force stock masked-score GVR for rows whose raw emission saw page holes.

        The native emitter runs before logical masking. Invalidating just its
        prior or seeds is insufficient: candidate lists have independent
        admission controls. All side channels are reset on the device so a
        captured graph can change page validity without a host-side branch.
        """
        state = self.top_k._gvr_emission_state
        if state is None:
            return
        count = bad_rows.shape[0]
        mask = bad_rows[:, None]
        state.seed_row[:count, :3].masked_fill_(mask, torch.inf)
        state.seed_row[:count, 3:].masked_fill_(mask, 0)
        state.seed_rungs[:count].masked_fill_(mask, torch.inf)
        state.xstate[:count].masked_fill_(mask, 0)
        if state.cand_ctl is not None:
            rows = min(count, state.cand_ctl.shape[0])
            state.cand_ctl[:rows].masked_fill_(bad_rows[:rows, None], 0)
            state.cand_ctl[:rows, 1].masked_fill_(bad_rows[:rows], 1)
        if state.block_max is not None:
            state.block_max[:count].masked_fill_(mask, torch.inf)

    def _select_mapped_logits(
        self,
        logits: torch.Tensor,
        row_starts: Optional[torch.Tensor],
        row_ends: Optional[torch.Tensor],
        logical_positions: torch.Tensor,
        visible_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        score_hook: Optional[Callable[[torch.Tensor], None]],
        is_prefill: bool = True,
        radix_aux_indices: Optional[torch.Tensor] = None,
        radix_aux_logits: Optional[torch.Tensor] = None,
        gvr_prior_indices: Optional[torch.Tensor] = None,
        valid_counts: Optional[torch.Tensor] = None,
        masked_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Select over logits whose columns map to ``logical_positions``.

        ``row_starts``/``row_ends`` bound each row inside ``logits``; ``None``
        means every column of ``logits`` is that row's domain (candidate-ordered
        scores), which skips the column gather entirely. With ``valid_counts``
        the candidate source already made each row's valid columns its leading
        ones (sparse candidate logits), so the Top-K is bounded by the counts
        instead of masking. With ``masked_valid`` the caller already masked
        ``logits`` in place with ``-inf`` and ``masked_valid`` is its boolean
        validity (``mask_positions_`` semantics).
        """
        width = logical_positions.shape[1]
        if valid_counts is not None:
            scores, local_ends = logits, valid_counts
            if gvr_prior_indices is not None:
                prior = gvr_prior_indices.long()
                gvr_prior_indices = torch.where(
                    (prior >= 0) & (prior < valid_counts[:, None]), gvr_prior_indices, -1
                )
        else:
            fused_mask = False
            if masked_valid is not None:
                # The caller already assembled and masked ``logits`` (one launch).
                scores, valid, fused_mask = logits, masked_valid, True
            elif row_starts is None and row_ends is None and logits.shape[1] == width:
                scores = logits
                if scores.is_cuda and dsl_available() and scores.stride(1) == 1:
                    # One launch for the validity mask and the in-place -inf fill.
                    valid = mask_positions_(scores, logical_positions, visible_lengths)
                    fused_mask = True
                else:
                    valid = logical_positions >= 0
            else:
                if row_starts is None:
                    row_starts = self._constant_rows(logits.shape[0], 0, logits.device)
                if row_ends is None:
                    row_ends = self._constant_rows(logits.shape[0], logits.shape[1], logits.device)
                columns = row_starts.long()[:, None] + torch.arange(width, device=logits.device)
                in_bounds = (columns >= 0) & (columns < row_ends[:, None])
                in_bounds &= columns < logits.shape[1]
                scores = logits.gather(1, columns.clamp(0, logits.shape[1] - 1))
                valid = in_bounds & (logical_positions >= 0)
            if not fused_mask:
                valid &= logical_positions < visible_lengths[:, None]
                # The logits are this call's own transient: mask them in place so
                # the boolean mask is the only full-width temporary.
                scores.masked_fill_(~valid, -torch.inf)
            if gvr_prior_indices is not None:
                if width:
                    prior = gvr_prior_indices.long()
                    prior_valid = (prior >= 0) & (prior < width)
                    prior_valid &= valid.gather(1, prior.clamp(0, width - 1))
                    gvr_prior_indices = torch.where(prior_valid, gvr_prior_indices, -1)
                else:
                    gvr_prior_indices = torch.full_like(gvr_prior_indices, -1)
            if not is_prefill and self.options.use_gvr_emission and self.top_k._gvr_emission_armed:
                offsets = torch.arange(width, device=logits.device)
                bad_rows = (
                    (offsets[None, :] < visible_lengths[:, None]) & (logical_positions < 0)
                ).any(dim=1)
                self._invalidate_emission_holes(bad_rows)
            if score_hook is not None:
                score_hook(scores)
            local_ends = None
            if row_starts is not None and row_ends is not None:
                local_ends = (row_ends - row_starts).clamp(min=0, max=width)
        self.select_prepared_scores(
            scores,
            output_indices,
            None,
            local_ends,
            is_prefill=is_prefill,
            radix_aux_indices=radix_aux_indices,
            radix_aux_logits=radix_aux_logits,
            gvr_prior_indices=gvr_prior_indices,
        )
        if width == 0:
            return output_indices
        if valid_counts is None and scores.is_cuda and dsl_available():
            return finalize_selection_(
                output_indices, width, scores=scores, positions=logical_positions
            )
        selected_offsets = output_indices.long()
        safe_offsets = selected_offsets.clamp(0, width - 1)
        selected_valid = (selected_offsets >= 0) & (selected_offsets < width)
        if valid_counts is None:
            selected_valid &= scores.gather(1, safe_offsets) > -torch.inf
        selected = logical_positions.gather(1, safe_offsets).long()
        sentinel = torch.iinfo(torch.int64).max
        selected = torch.where(selected_valid, selected, sentinel).sort(-1).values
        output_indices.copy_(torch.where(selected == sentinel, -1, selected).to(torch.int32))
        return output_indices

    def _select_paged_logits(
        self,
        metadata: CSA2TrtllmMetadata,
        logits: torch.Tensor,
        candidates: Optional[torch.Tensor],
        output_indices: torch.Tensor,
        score_hook: Optional[Callable[[torch.Tensor], None]],
        gvr_prior_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Decode selection over in-place paged logits, as the DSA decode indexer does.

        Column ``p`` of the paged logits is logical compressed position ``p``.
        Positions that are not visible or whose page is unallocated are masked
        by one CuTe launch; with ``candidates`` the same launch gathers the
        candidate columns instead. TopK runs over the masked scores, then one
        CuTe launch validates, sorts and pads the selection with ``-1``.
        """
        valid = metadata.csa2_indexer_valid_positions
        visible = metadata.csa2_indexer_visible_lengths
        width = logits.shape[1]
        if width == 0 or (candidates is not None and candidates.shape[1] == 0):
            return output_indices.fill_(-1)
        if candidates is None:
            mask_logits_(logits, valid)
            scores, positions, row_ends = logits, None, visible
            if gvr_prior_indices is not None:
                # A prior on a masked column would seed the GVR threshold with -inf.
                prior = gvr_prior_indices.long().clamp(0, width - 1)
                backed = valid.gather(1, prior) & (gvr_prior_indices >= 0) & (prior < width)
                gvr_prior_indices = torch.where(backed, gvr_prior_indices, -1)
        else:
            scores = torch.empty(candidates.shape, dtype=torch.float32, device=logits.device)
            positions = torch.empty(candidates.shape, dtype=torch.int32, device=logits.device)
            gather_candidate_scores(logits, valid, candidates, visible, scores, positions)
            row_ends = None
        if self.top_k._gvr_emission_armed:
            # Raw emission ran over every visible column, including the ones
            # backed by unallocated pages that were masked above.
            offsets = torch.arange(width, device=logits.device)
            holes = (offsets[None, :] < visible[:, None]) & ~valid[:, :width]
            self._invalidate_emission_holes(holes.any(dim=1))
        if score_hook is not None:
            score_hook(scores)
        self.select_prepared_scores(
            scores,
            output_indices,
            None,
            row_ends,
            is_prefill=False,
            radix_aux_indices=metadata.csa2_indexer_radix_aux_indices,
            radix_aux_logits=metadata.csa2_indexer_radix_aux_logits,
            gvr_prior_indices=gvr_prior_indices,
        )
        if positions is None:
            return finalize_selection_(output_indices, width, valid=valid)
        return finalize_selection_(
            output_indices, positions.shape[1], scores=scores, positions=positions
        )

    def _run_csa2_chunks(
        self,
        chunks: list[_QueryChunk],
        q_data: torch.Tensor,
        weights: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        output: torch.Tensor,
        mapping: Optional[Mapping],
        q_split_threshold: int,
        score_hook: Optional[Callable[[torch.Tensor, int, int], None]] = None,
        auxiliary_outputs: tuple[torch.Tensor, ...] = (),
        radix_aux_indices: Optional[torch.Tensor] = None,
        radix_aux_logits: Optional[torch.Tensor] = None,
        gvr_prior_indices: Optional[torch.Tensor] = None,
        prior_query_start: int = 0,
        sharded_outputs: tuple[torch.Tensor, ...] = (),
    ) -> None:
        """Execute CSA2 owner-prefix or candidate chunks and publish all routing outputs.

        ``sharded_outputs`` are per-query rows filled by the score hook; they are
        gathered across TP ranks together with ``output`` and ``auxiliary_outputs``.
        """
        for chunk in chunks:
            count = chunk.token_end - chunk.token_start
            if count < 0 or chunk.token_start < 0 or chunk.token_end > q_data.shape[0]:
                raise ValueError("Indexer chunk query bounds are outside the projected batch")
            if count == 0 or chunk.k_token_count <= 0:
                output[chunk.token_start : chunk.token_end].fill_(-1)
                for auxiliary in auxiliary_outputs:
                    auxiliary[chunk.token_start : chunk.token_end].fill_(-1)
                continue
            if (chunk.load is None) == (chunk.load_tile is None):
                raise ValueError("Indexer chunks require exactly one shared or tiled K loader")
            local_start, local_end, sizes = _split_prefill_queries(
                count, mapping, q_split_threshold if chunk.is_prefill else -1
            )
            shared = chunk.load() if chunk.load is not None else None
            budget = _INDEXER_MQA_LOGITS_ELEM_BUDGET
            if self.use_fp4 and (
                self.head_dim != 128 or not q_data.is_cuda or get_sm_version() < 100
            ):
                # The decoded fallback also materializes per-head dot products.
                budget = max(1, budget // self.n_heads)
            if chunk.load_tile is not None:
                if chunk.keys_per_query <= 0:
                    raise ValueError("Tiled candidate K loaders require a per-query key bound")
                tile_size = max(1, math.isqrt(budget // chunk.keys_per_query))
            elif chunk.keys_per_query > 0:
                # Shared keys, but each query scores only its candidate columns
                tile_size = max(1, budget // chunk.keys_per_query)
            else:
                tile_size = max(1, budget // max(1, chunk.k_token_count))
            if chunk.max_query_tokens is not None:
                if chunk.max_query_tokens <= 0:
                    raise ValueError("Indexer query tile capacity must be positive")
                tile_size = min(tile_size, chunk.max_query_tokens)
            for offset in range(local_start, local_end, tile_size):
                stop = min(offset + tile_size, local_end)
                first, last = chunk.token_start + offset, chunk.token_start + stop
                if shared is None:
                    inputs = chunk.load_tile(first, last)
                    row_slice = slice(None)
                else:
                    inputs = shared
                    row_slice = slice(offset, stop)
                logical = (
                    inputs.logical_positions[row_slice]
                    if inputs.logical_positions is not None
                    else None
                )
                visible = (
                    inputs.visible_lengths[row_slice]
                    if inputs.visible_lengths is not None
                    else None
                )
                hook = None
                if score_hook is not None:

                    def hook(scores, first=first, last=last):
                        score_hook(scores, first, last)

                self.forward_prepared(
                    q_data[first:last],
                    inputs.k_data,
                    inputs.k_scale,
                    weights[first:last],
                    inputs.row_starts[row_slice],
                    inputs.row_ends[row_slice],
                    output[first:last],
                    q_scale[first:last] if q_scale is not None else None,
                    logical_positions=logical,
                    visible_lengths=visible,
                    sparse_indices=(
                        inputs.sparse_indices[row_slice]
                        if inputs.sparse_indices is not None
                        else None
                    ),
                    sparse_positions=(
                        inputs.sparse_positions[row_slice]
                        if inputs.sparse_positions is not None
                        else None
                    ),
                    sparse_counts=(
                        inputs.sparse_counts[row_slice]
                        if inputs.sparse_counts is not None
                        else None
                    ),
                    is_prefill=chunk.is_prefill,
                    shared_columns=inputs.shared_columns and inputs.sparse_indices is None,
                    candidate_columns=(
                        inputs.candidate_columns[row_slice]
                        if inputs.candidate_columns is not None
                        else None
                    ),
                    score_hook=hook,
                    radix_aux_indices=radix_aux_indices[first:last]
                    if radix_aux_indices is not None
                    else None,
                    radix_aux_logits=radix_aux_logits[first:last]
                    if radix_aux_logits is not None
                    else None,
                    gvr_prior_indices=(
                        gvr_prior_indices[first - prior_query_start : last - prior_query_start]
                        if gvr_prior_indices is not None and not chunk.is_prefill
                        else None
                    ),
                )
            if sizes is not None:
                first, last = chunk.token_start + local_start, chunk.token_start + local_end
                tensors = (output, *auxiliary_outputs, *sharded_outputs)
                gathered = allgather(
                    [tensor[first:last] for tensor in tensors], mapping, dim=0, sizes=sizes
                )
                for tensor, value in zip(tensors, gathered):
                    tensor[chunk.token_start : chunk.token_end] = value

    def _publish_target(
        self, results: dict[int, torch.Tensor], width: int, start: int, total_queries: int, device
    ) -> torch.Tensor:
        """The layer's full-query int32 publication buffer, allocated by the first tile."""
        if start == 0 and self.layer_idx not in results:
            results[self.layer_idx] = torch.empty(
                (total_queries, width), dtype=torch.int32, device=device
            )
        target = results.get(self.layer_idx)
        if target is None or target.shape != (total_queries, width):
            raise ValueError("CSA2 selection tiles must retain their full-query shape and order")
        return target

    def _publish_tile(
        self,
        results: dict[int, torch.Tensor],
        value: torch.Tensor,
        start: int,
        total_queries: int,
    ) -> None:
        if start == 0 and self.layer_idx not in results:
            results[self.layer_idx] = torch.empty(
                (total_queries, value.shape[1]), dtype=value.dtype, device=value.device
            )
        target = results.get(self.layer_idx)
        if target is None or target.shape != (total_queries, value.shape[1]):
            raise ValueError("CSA2 selection tiles must retain their full-query shape and order")
        target[start : start + value.shape[0]].copy_(value)

    def _publish_candidates(
        self,
        scores: torch.Tensor,
        visible: torch.Tensor,
        results: dict[int, torch.Tensor],
        start: int,
        total_queries: int,
        candidate_width: int | None = None,
        sparse_blocks: dict[int, torch.Tensor] | None = None,
        sparse_counts: dict[int, torch.Tensor] | None = None,
    ) -> None:
        """CSA2-only block hierarchy; native selection stays in the base class.

        Candidates are published in ascending block order, so every row's valid
        positions form a prefix of its columns: the newest block is always
        selected and is the only one that can extend past the visible length.
        With ``sparse_blocks``/``sparse_counts`` the same selection is also
        published as the DeepGEMM sparse-logits inputs: sorted, unique sparse
        block ids padded by repeating the last valid one, and the number of valid
        leading columns per row.
        """
        count, width = scores.shape
        block_size = self.layout.candidate_block_size
        device = scores.device
        if self.candidate_top_k is None:
            raise RuntimeError("Configure CSA2 candidate TopK from admitted geometry first")
        # CUDA radix and TORCH prefill put min(K, N) selections before the -1
        # tail; the published row covers those blocks plus caller padding.
        selected_blocks = min(self.candidate_top_k.top_k, -(-width // block_size))
        if scores.is_cuda and dsl_available():
            # One CuTe launch publishes the candidate positions in ascending
            # block order and, when requested, the sparse-logits block ids and
            # valid-column counts of the same selection.
            selected_width = selected_blocks * block_size
            published_width = selected_width if candidate_width is None else candidate_width
            if published_width < selected_width:
                raise ValueError(
                    "CSA2 candidate publication cannot truncate its scored block domain"
                )
            rows = slice(start, start + count)
            target = self._publish_target(results, published_width, start, total_queries, device)
            sparse_block = (
                self.sparse_block if sparse_blocks is not None and sparse_counts is not None else 0
            )
            ids = counts = None
            if sparse_block:
                ids = self._publish_target(
                    sparse_blocks, published_width // sparse_block, start, total_queries, device
                )[rows]
                counts = self._publish_target(sparse_counts, 1, start, total_queries, device)[
                    rows
                ].reshape(-1)
            if publish_candidates_(
                scores.float(),
                visible,
                target[rows],
                self.candidate_top_k.top_k,
                block_size,
                ids,
                counts,
                sparse_block,
            ):
                return
        padded = F.pad(scores, (0, -width % block_size), value=-torch.inf)
        blocks = padded.reshape(count, padded.shape[1] // block_size, block_size).amax(-1)
        latest = (visible - 1) // block_size
        block_ids = torch.arange(blocks.shape[1], device=device)
        blocks = blocks.masked_fill(block_ids[None, :] == latest[:, None], torch.inf)
        if selected_blocks == blocks.shape[1]:
            # Every block is selected: publish in position order without a TopK.
            selected = block_ids[None, :].expand(count, -1).int()
        else:
            selected = torch.empty(
                (count, self.candidate_top_k.top_k), dtype=torch.int32, device=device
            )
            self.select_prepared_scores(blocks, selected, None, None, candidate=True)
            selected = selected[:, :selected_blocks]
        sentinel = torch.iinfo(torch.int32).max
        reachable = selected >= 0
        if blocks.shape[1]:
            safe = selected.long().clamp(0, blocks.shape[1] - 1)
            reachable &= blocks.gather(1, safe) > -torch.inf
        ordered = torch.where(reachable, selected, sentinel).sort(dim=1).values
        # Positions fit int32; the published buffer lives for the whole forward
        # and is read by every consuming layer, so keep it half the size of int64.
        candidates = ordered[..., None] * block_size + torch.arange(
            block_size, dtype=torch.int32, device=device
        )
        valid = (ordered != sentinel)[..., None] & (candidates < visible[:, None, None])
        valid &= candidates < width
        candidates = torch.where(valid, candidates, -1).flatten(1)
        selected_width = selected_blocks * block_size
        published_width = selected_width if candidate_width is None else candidate_width
        if published_width < selected_width:
            raise ValueError("CSA2 candidate publication cannot truncate its scored block domain")
        candidates = F.pad(candidates, (0, published_width - selected_width), value=-1)
        self._publish_tile(results, candidates, start, total_queries)
        if sparse_blocks is None or sparse_counts is None:
            return
        sparse_block = self.sparse_block
        ratio = block_size // sparse_block
        num_valid = (ordered != sentinel).sum(dim=1, keepdim=True)
        last = ordered.gather(1, (num_valid - 1).clamp_min(0))
        last = torch.where(num_valid > 0, last, 0) * ratio + (ratio - 1)
        sparse_ids = torch.where(ordered == sentinel, last, ordered * ratio + (ratio - 1))
        if ratio > 1:
            sparse_ids = (
                sparse_ids[..., None]
                - torch.arange(ratio - 1, -1, -1, dtype=torch.int32, device=device)
            ).flatten(1)
        tail = published_width // sparse_block - sparse_ids.shape[1]
        if tail > 0:
            sparse_ids = torch.cat((sparse_ids, last.expand(-1, tail)), dim=1)
        self._publish_tile(sparse_blocks, sparse_ids, start, total_queries)
        self._publish_tile(
            sparse_counts, (candidates >= 0).sum(dim=1, keepdim=True).int(), start, total_queries
        )

    def forward(self, state: CSA2ForwardState, query_start: int, count: int) -> torch.Tensor:
        """Predict the complete model batch through the shared phase dispatcher.

        Attention tiles consume metadata.csa2_indices after this call. The
        request ranges describe the real context/decode batch, independently of
        the synthetic one-query decode requests used by the attention kernel.
        """
        metadata = state.metadata
        manager = metadata.kv_cache_manager
        if manager is None or state.index_q is None or state.index_weights is None:
            raise ValueError("CSA2 indexer requires an owner cache, queries and head weights")
        total_queries = state.swa_kv.shape[0]
        if query_start != 0 or count != total_queries:
            raise ValueError("CSA2 indexer must run once for the complete model query batch")
        if state.index_weights.shape != (count, self.n_heads):
            raise ValueError("CSA2 index weights must match the layer's query rows and heads")
        if state.index_q_scale is None:
            if state.index_q.shape != (count, self.n_heads, self.head_dim):
                raise ValueError("CSA2 index queries must match the layer's full-query geometry")
            q_data, q_scale = pack_index_queries_split(state.index_q)
        else:
            if (
                self.head_dim != 128
                or state.index_q.dtype not in (torch.int8, torch.uint8)
                or state.index_q.shape != (count, self.n_heads, 64)
            ):
                raise ValueError("Packed CSA2 index queries require 128D E2M1 data")
            if (
                state.index_q_scale.dtype not in (torch.int32, torch.uint8)
                or state.index_q_scale.numel() * state.index_q_scale.element_size()
                != count * self.n_heads * 4
            ):
                raise ValueError(
                    "Packed CSA2 index queries require four UE8M0 scale bytes per head"
                )
            q_data = state.index_q.contiguous().view(torch.int8)
            q_scale = state.index_q_scale.contiguous()
        return self.sparse_attn_indexer(
            metadata,
            state.swa_kv,
            q_data,
            None,
            None,
            state.index_weights.float(),
            q_scale=q_scale,
        )

    def _paged_mqa_logits(
        self,
        metadata: CSA2TrtllmMetadata,
        q_data: torch.Tensor,
        weights: torch.Tensor,
        q_scale: torch.Tensor,
        emission_kwargs: dict[str, torch.Tensor | int] | None = None,
    ) -> torch.Tensor:
        # Existing native paged specializations support 32/64 heads. Zero
        # weighted padding extends smaller CSA2 index geometries exactly.
        use_dsl = self.options.use_cute_dsl_paged_mqa_logits and IS_CUTLASS_DSL_AVAILABLE
        padded_heads = 64 if use_dsl or self.n_heads > 32 else 32
        if padded_heads != self.n_heads:
            q_data = F.pad(q_data, (0, 0, 0, padded_heads - self.n_heads))
            weights = F.pad(weights, (0, padded_heads - self.n_heads))
            q_scale = F.pad(q_scale, (0, padded_heads - self.n_heads))
        if use_dsl:
            return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
                q_data.view(torch.uint8),
                q_scale,
                metadata.csa2_indexer_k_cache,
                weights,
                metadata.csa2_indexer_context_lengths.flatten(),
                metadata.csa2_indexer_block_table,
                metadata.csa2_indexer_scheduler_metadata,
                metadata.csa2_indexer_max_seq_len,
                **(emission_kwargs or {}),
            )
        return self._call_paged_mqa_logits(
            q_data,
            metadata.csa2_indexer_k_cache,
            weights,
            metadata.csa2_indexer_context_lengths,
            metadata.csa2_indexer_block_table,
            metadata.csa2_indexer_scheduler_metadata,
            metadata.csa2_indexer_max_seq_len,
            q_scale,
        )

    def _consumes_candidates(self) -> bool:
        """This layer restricts its selection to another layer's published candidates.

        The layout guarantees that candidate consumers read the candidate
        source's uncompressed keys, so candidate positions index this layer's
        own key rows.
        """
        layer = self.layout.layer(self.layer_idx)
        return (
            layer.mode == CSA2Mode.REINDEX
            and layer.candidate_source is not None
            and layer.candidate_source != self.layer_idx
        )

    def _plain_exact_decode_topk(self) -> bool:
        """Decode TopK selects over plain scores without position-space priors.

        Heuristic TopK, GVR emission and temporal priors address columns as
        key positions; candidate-ordered columns would misapply them.
        """
        return (
            self.top_k.decode_implementation
            in (TopKImplementation.CUDA_RADIX, TopKImplementation.CUTE_DSL_RADIX)
            and not self.options.enable_heuristic_topk
            and not self.options.use_gvr_emission
            and not self.options.use_cute_dsl_paged_mqa_logits
            and not self.top_k.needs_gvr_prior
            and not self.top_k._gvr_emission_armed
        )

    def _candidate_prefill_tile_size(self, candidate_width: int) -> int:
        """Query tile for sparse candidate scoring over a request's shared prefix.

        The sparse logits are candidate-wide, not prefix-wide, so the tile is
        bounded by the DSA logits budget over the candidate width and by the
        per-query transients (bf16 logits, their fp32 copy and int64 column
        positions), independently of the prefix length.
        """
        return max(
            1,
            min(
                512,
                _INDEXER_MQA_LOGITS_ELEM_BUDGET // max(1, candidate_width),
                (512 << 20) // max(1, 14 * candidate_width),
            ),
        )

    def _sparse_candidate_logits(
        self,
        q_data: torch.Tensor,
        q_scale: Optional[torch.Tensor],
        weights: torch.Tensor,
        sparse_indices: torch.Tensor,
        *,
        keys: tuple[torch.Tensor, torch.Tensor] | None = None,
        valid_counts: Optional[torch.Tensor] = None,
        paged: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Score only each query's published candidate blocks with DeepGEMM.

        Prefill passes the request's packed prefix as ``keys`` (data, scales)
        with the rows' valid candidate-column counts. The scheduler must not
        merge duplicate padding blocks; visible KV lengths can include holes.
        Published block ids remain in packed-workspace coordinates.
        Decode passes the ``paged`` descriptors from ``prepare_sparse_indexer``
        (pages, block table, candidate counts, row -> request map, and the per-forward
        schedule shared by every consumer layer, or None to build one).
        Returns fp32 ``[rows, blocks * sparse_block]`` logits in candidate order.
        """
        count = q_data.shape[0]
        num_blocks = sparse_indices.shape[1]
        q_scale = q_scale.contiguous().view(torch.int32)
        weights = weights.to(torch.bfloat16)
        if paged is None:
            k_data, k_scale = keys
            schedule = get_sparse_mqa_logits_metadata(
                self._constant_rows(count, 0, q_data.device),
                valid_counts.to(torch.int32).contiguous(),
                k_data.shape[0],
                sparse_indices,
                q_data.dtype,
                self.sparse_block,
                False,
            )
            logits = fp8_fp4_sparse_mqa_logits(
                (q_data.view(torch.int8).contiguous(), q_scale.reshape(count, self.n_heads)),
                (
                    k_data.view(torch.int8).contiguous(),
                    k_scale.contiguous().view(torch.int32).reshape(-1),
                ),
                weights,
                schedule,
                num_blocks,
                self.sparse_block,
                False,
            )
        else:
            pages, block_table, valid_counts, row_requests, schedule = paged
            if schedule is None:
                schedule = get_paged_sparse_mqa_logits_metadata(
                    valid_counts,
                    block_table,
                    row_requests,
                    pages.shape[1],
                    sparse_indices,
                    q_data.dtype,
                    self.sparse_block,
                )
            logits = fp8_fp4_paged_sparse_mqa_logits(
                (q_data.unsqueeze(1).contiguous(), q_scale.reshape(count, 1, self.n_heads)),
                pages,
                weights,
                schedule,
                num_blocks,
                self.sparse_block,
            )
        return logits.float()

    def sparse_attn_indexer(
        self,
        metadata: CSA2TrtllmMetadata,
        hidden_states: torch.Tensor,
        q_fp8: torch.Tensor,
        k_fp8: torch.Tensor | None,
        k_scale: torch.Tensor | None,
        weights: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        is_generation: bool | None = None,
    ) -> torch.Tensor:
        """Schedule CSA2 phases using inherited native kernels and shared TP partitioning.

        Inputs span the complete model batch. K is read from the owner cache;
        the base signature is retained for the backend's indexer contract.
        """
        if is_generation is not None:
            raise ValueError("CSA2 prediction requires the complete model query batch")
        manager = metadata.kv_cache_manager
        count = hidden_states.shape[0]
        layer = self.layout.layer(self.layer_idx)
        visible = metadata.csa2_visible_lengths[self.layer_idx]
        max_positions = metadata.csa2_global_max_positions[layer.kv_source]
        logical = torch.empty((count, self.index_topk), dtype=torch.int32, device=q_fp8.device)
        metadata.csa2_indices[self.layer_idx] = logical
        prior = None
        if q_fp8.is_cuda and self.top_k.needs_gvr_prior:
            metadata.register_indexer_reset(
                self.layer_idx, lambda: self.top_k.reset_gvr_emission_rows(slice(None))
            )
            prior = metadata.prepare_indexer_prior(self.layer_idx, self.index_topk)
        candidates = None
        sparse_blocks = sparse_counts = None
        auxiliary = sharded = ()
        score_hook = None
        sparse_logits = self.use_sparse_candidates and q_fp8.is_cuda
        if layer.candidate_source is not None and layer.candidate_source != self.layer_idx:
            candidates = metadata.csa2_candidates.get(layer.candidate_source)
            if candidates is None or candidates.ndim != 2 or candidates.shape[0] != count:
                raise ValueError(
                    "CSA2 candidate source must publish matching full-query rows first"
                )
            sparse_blocks = metadata.csa2_candidate_blocks.get(layer.candidate_source)
            sparse_counts = metadata.csa2_candidate_counts.get(layer.candidate_source)
            sparse_logits = (
                sparse_logits
                and sparse_blocks is not None
                and sparse_counts is not None
                and 0 < sparse_blocks.shape[1] <= 4096
                and sparse_blocks.shape[1] % 4 == 0
                and sparse_blocks.shape[1] * self.sparse_block == candidates.shape[1]
            )
            if sparse_logits:
                sparse_counts = sparse_counts.reshape(-1)
        elif layer.candidate_source == self.layer_idx:
            self._configure_candidate_topk(max_positions)
            block_size = self.layout.candidate_block_size
            candidate_width = (
                min(self.layout.candidate_topk_blocks, -(-max_positions // block_size)) * block_size
            )
            published = torch.full(
                (count, candidate_width), -1, dtype=torch.int32, device=q_fp8.device
            )
            metadata.csa2_candidates[self.layer_idx] = published
            auxiliary = (published,)
            sparse_block = self.sparse_block
            if sparse_block:
                # Rows no chunk scores keep block 0 and zero valid columns; gathered
                # across TP ranks with the candidates.
                metadata.csa2_candidate_blocks[self.layer_idx] = torch.zeros(
                    (count, candidate_width // sparse_block), dtype=torch.int32, device=q_fp8.device
                )
                metadata.csa2_candidate_counts[self.layer_idx] = torch.zeros(
                    (count, 1), dtype=torch.int32, device=q_fp8.device
                )
                sharded = (
                    metadata.csa2_candidate_blocks[self.layer_idx],
                    metadata.csa2_candidate_counts[self.layer_idx],
                )

            def score_hook(scores: torch.Tensor, start: int, end: int) -> None:
                self._publish_candidates(
                    scores,
                    visible[start:end],
                    metadata.csa2_candidates,
                    start,
                    count,
                    candidate_width,
                    metadata.csa2_candidate_blocks if sparse_block else None,
                    metadata.csa2_candidate_counts if sparse_block else None,
                )

        # Host prefix bounds are valid for eager execution only. A graph must
        # admit every future replay's visibility, so use its configured bound.
        graph_mode = metadata.is_cuda_graph or (
            q_fp8.is_cuda and torch.cuda.is_current_stream_capturing()
        )
        short_bound = (
            max_positions
            if graph_mode
            else min(
                max_positions,
                max(
                    (prefix + end - begin) // layer.compress_ratio
                    for prefix, (begin, end) in zip(
                        metadata.csa2_request_start_positions, metadata.csa2_request_query_ranges
                    )
                )
                if metadata.csa2_request_query_ranges
                else 0,
            )
        )
        override = getattr(self.options, "indexer_override", None)
        # A model-owned row-parallel decode publishes candidates only for this rank's decode rows; its
        # consumers must take the same route, never a path that reads every row's candidates.
        row_sharded = (
            override is not None and candidates is not None and override.is_row_sharded(candidates)
        )
        if (
            self.options.skip_indexer_for_short_seqs
            and score_hook is None
            and short_bound <= self.index_topk
            and not row_sharded
        ):
            positions = (
                candidates
                if candidates is not None
                else torch.arange(short_bound, device=q_fp8.device).expand(count, -1)
            )
            self._select_short_rows(metadata, positions, visible, logical)
            if prior is not None:
                metadata.publish_indexer_prior(self.layer_idx, logical)
            return logical

        fused_geometry = []

        def fused_keys():
            # One CuTe launch maps owner slots, gathers the FP4 key rows and
            # writes logical positions and row bounds (bitwise the ATen chain).
            if not fused_geometry:
                geometry = None
                owner = metadata.csa2_kv_sources[self.layer_idx]
                if q_fp8.is_cuda and dsl_available() and owner is not None:
                    pages = manager.get_index_pages(layer.kv_source)
                    table = metadata.csa2_global_page_tables[owner]
                    if index_key_gather_supported(pages, table):
                        geometry = (
                            pages,
                            table,
                            metadata.csa2_global_page_sizes[owner],
                            metadata.csa2_global_max_positions[owner],
                        )
                fused_geometry.append(geometry)
            return fused_geometry[0]

        def candidate_tile(start: int, end: int) -> _ChunkInputs:
            positions = candidates[start:end]
            geometry = fused_keys() if positions.dtype in (torch.int32, torch.int64) else None
            if geometry is not None:
                pages, table, page_size, owner_positions = geometry
                width = positions.shape[1]
                keys, scales, mapped, starts, ends = gather_owner_index_keys(
                    pages,
                    table,
                    metadata.csa2_token_requests[start:end],
                    page_size,
                    owner_positions,
                    width,
                    end - start,
                    positions=positions,
                    start_step=width,
                )
                return _ChunkInputs(keys, scales, starts, ends, mapped, visible[start:end])
            slots = metadata.global_slot_tile(self.layer_idx, start, end, positions)
            keys, scales = manager.gather_indexer_keys(layer.kv_source, slots.flatten())
            width = positions.shape[1]
            starts = torch.arange(end - start, dtype=torch.int32, device=q_fp8.device) * width
            return _ChunkInputs(
                keys,
                scales,
                starts,
                starts + width,
                torch.where(slots >= 0, positions, -1),
                visible[start:end],
            )

        def shared_keys(start: int, end: int, width: int) -> _ChunkInputs:
            # A request's compressed prefix is gathered once and shared by all
            # query tiles. Cached and newly published keys have the same owner.
            geometry = fused_keys()
            if geometry is not None:
                pages, table, page_size, owner_positions = geometry
                keys, scales, mapped, starts, ends = gather_owner_index_keys(
                    pages,
                    table,
                    metadata.csa2_token_requests[start : start + 1],
                    page_size,
                    owner_positions,
                    width,
                    end - start,
                )
                return _ChunkInputs(
                    keys,
                    scales,
                    starts,
                    ends,
                    mapped.expand(end - start, -1),
                    visible[start:end],
                    shared_columns=True,
                )
            positions = torch.arange(width, device=q_fp8.device)
            slots = metadata.global_slot_tile(self.layer_idx, start, start + 1, positions[None, :])[
                0
            ]
            keys, scales = manager.gather_indexer_keys(layer.kv_source, slots)
            starts = torch.zeros(end - start, dtype=torch.int32, device=q_fp8.device)
            logical_positions = torch.where(slots >= 0, positions, -1).expand(end - start, -1)
            return _ChunkInputs(
                keys,
                scales,
                starts,
                torch.full_like(starts, width),
                logical_positions,
                visible[start:end],
                shared_columns=True,
            )

        ranges = metadata.csa2_request_query_ranges
        num_contexts = metadata.csa2_num_context_requests
        decode_start = ranges[num_contexts][0] if num_contexts < len(ranges) else count
        # Heuristic and GVR TopK address columns as key positions, so only
        # exact TopK may select over candidate-ordered columns.
        candidate_decode = (
            candidates is not None
            and candidates.shape[1] > 0
            and all(begin < end for begin, end in ranges[num_contexts:])
            and sparse_logits
            and self._plain_exact_decode_topk()
        )
        native_decode = (
            (candidates is None or candidate_decode)
            and decode_start < count
            and q_fp8.is_cuda
            and dsl_available()
            and 100 <= get_sm_version() < 110
            and 1 <= self.n_heads <= 64
            and self.head_dim == 128
        )
        paged = metadata.prepare_indexer(self.layer_idx) if native_decode else None
        sparse_descriptors = None
        if paged is not None and candidates is not None:
            # Sparse paged logits read the native index pages in place
            sparse_descriptors = metadata.prepare_sparse_indexer(self.layer_idx, self.sparse_block)
            if sparse_descriptors is None:
                paged = None
        # SM120 has no paged decode indexer: score every decode row in one
        # split-key launch, then mask, select and finalize once for all rows.
        split_width = 0
        if paged is None and decode_start < count:
            split_width = candidates.shape[1] if candidates is not None else max_positions
        rowpar_decode = False
        if (
            override is not None
            and split_width > 0
            and prior is None
            and q_scale is not None
            and self._plain_exact_decode_topk()
            and fused_keys() is not None
        ):
            pages, table, page_size, owner_positions = fused_keys()
            rowpar_decode = (
                override.decode(
                    q_fp8,
                    q_scale,
                    weights,
                    pages=pages,
                    table=table,
                    requests=metadata.csa2_token_requests,
                    visible=visible,
                    page_size=page_size,
                    max_positions=owner_positions,
                    top_k=self.index_topk,
                    row_start=decode_start,
                    row_end=count,
                    mapping=metadata.mapping,
                    candidates=candidates,
                    score_hook=score_hook,
                    out=logical,
                )
                is not None
            )
            if rowpar_decode and score_hook is not None:
                override.mark_row_sharded(metadata.csa2_candidates[self.layer_idx])
        if row_sharded and split_width > 0 and not rowpar_decode:
            raise RuntimeError(
                "CSA2 candidates were published for this rank's decode rows only, "
                "but this consumer layer did not take the same row-parallel route"
            )
        split_decode = (
            not rowpar_decode
            and split_width > 0
            and (candidates is None or candidates.dtype in (torch.int32, torch.int64))
            and (split_width > self.index_topk or not self.options.skip_indexer_for_short_seqs)
            and self._split_decode_supported(q_fp8, q_scale)
            and fused_keys() is not None
        )
        chunks = []
        for request, (begin, end) in enumerate(ranges):
            is_prefill = request < num_contexts
            if candidates is not None:
                if is_prefill and sparse_logits:
                    # Gather the request's prefix once and score only each
                    # query's candidate blocks in it.
                    width = min(
                        max_positions, metadata.csa2_request_start_positions[request] + end - begin
                    )

                    def load_shared(begin=begin, end=end, width=width):
                        inputs = shared_keys(begin, end, width)
                        inputs.sparse_indices = sparse_blocks[begin:end]
                        inputs.sparse_positions = candidates[begin:end]
                        inputs.sparse_counts = sparse_counts[begin:end]
                        return inputs

                    chunks.append(
                        _QueryChunk(
                            begin,
                            end,
                            width,
                            load=load_shared,
                            keys_per_query=candidates.shape[1],
                            max_query_tokens=self._candidate_prefill_tile_size(candidates.shape[1]),
                        )
                    )
                    continue
                if not is_prefill and (paged is not None or split_decode or rowpar_decode):
                    continue
                if (
                    is_prefill
                    and not graph_mode
                    and score_hook is None
                    and candidates.dtype in (torch.int32, torch.int64)
                    and candidates.shape[1] > self.index_topk
                ):
                    # Score the request's shared prefix densely once and gather
                    # each query's candidate columns: about one prefix of key
                    # dots per query instead of the candidate key gather.
                    width = min(
                        max_positions, metadata.csa2_request_start_positions[request] + end - begin
                    )

                    def load_dense(begin=begin, end=end, width=width):
                        inputs = shared_keys(begin, end, width)
                        inputs.candidate_columns = candidates[begin:end]
                        return inputs

                    chunks.append(
                        _QueryChunk(
                            begin,
                            end,
                            width,
                            load=load_dense,
                            max_query_tokens=min(
                                metadata.indexer_max_chunk_size, _DENSE_CANDIDATE_TILE_ROWS
                            ),
                        )
                    )
                    continue
                # Without the sparse kernels, gather each query's candidate rows
                # and score them densely. Split across ranks before gathering;
                # the CSA2 runner bounds the Q-by-(Q*candidates) transient.
                chunks.append(
                    _QueryChunk(
                        begin,
                        end,
                        candidates.shape[1],
                        load_tile=candidate_tile,
                        keys_per_query=candidates.shape[1],
                        max_query_tokens=16,
                        is_prefill=is_prefill,
                    )
                )
                continue
            if not is_prefill and (paged is not None or split_decode or rowpar_decode):
                continue
            chunk_size = metadata.indexer_max_chunk_size
            for start in range(begin, end, chunk_size):
                stop = min(start + chunk_size, end)
                # Decode graphs must continue seeing newly published keys as
                # visibility grows. Warmup uses this same admitted bound.
                width = (
                    max_positions
                    if not is_prefill or metadata.is_cuda_graph
                    else min(
                        max_positions,
                        (metadata.csa2_request_start_positions[request] + stop - begin)
                        // layer.compress_ratio,
                    )
                )
                chunks.append(
                    _QueryChunk(
                        start,
                        stop,
                        width,
                        load=lambda start=start, stop=stop, width=width: shared_keys(
                            start, stop, width
                        ),
                        is_prefill=is_prefill,
                    )
                )
        # Exact radix decode scratch is also needed by non-native candidate
        # paths. Its rows correspond to model queries, not FMHA staging tiles.
        radix_indices = radix_logits = None
        if split_decode or any(not chunk.is_prefill for chunk in chunks):
            radix_indices = torch.empty(
                (count, 10, self.index_topk), dtype=torch.int32, device=q_fp8.device
            )
            radix_logits = torch.empty_like(radix_indices, dtype=torch.float32)
        self._run_csa2_chunks(
            chunks,
            q_fp8,
            weights,
            q_scale,
            logical,
            metadata.mapping,
            metadata.indexer_q_split_threshold,
            score_hook,
            auxiliary,
            radix_indices,
            radix_logits,
            prior,
            decode_start,
            sharded_outputs=sharded,
        )
        if split_decode:
            pages, table, page_size, owner_positions = fused_keys()
            keys, scales, mapped, _, _ = gather_owner_index_keys(
                pages,
                table,
                metadata.csa2_token_requests[decode_start:count],
                page_size,
                owner_positions,
                split_width,
                0,
                positions=candidates[decode_start:count] if candidates is not None else None,
            )
            hook = None
            if score_hook is not None:

                def hook(scores: torch.Tensor) -> None:
                    score_hook(scores, decode_start, count)

            self.select_split_decode(
                q_fp8[decode_start:count],
                q_scale[decode_start:count],
                weights[decode_start:count],
                keys,
                scales,
                mapped,
                visible[decode_start:count],
                logical[decode_start:count],
                hook,
                radix_indices[decode_start:count],
                radix_logits[decode_start:count],
                prior[: count - decode_start] if prior is not None else None,
            )
        if paged is not None:
            decode_count = count - decode_start
            hook = None
            if score_hook is not None:

                def hook(scores: torch.Tensor) -> None:
                    score_hook(scores, decode_start, count)

            decode_visible = metadata.csa2_indexer_visible_lengths
            if candidates is not None:
                # Score only the published candidate blocks straight from the index pages
                scores = self._sparse_candidate_logits(
                    q_fp8[decode_start:],
                    q_scale[decode_start:],
                    weights[decode_start:],
                    sparse_blocks[decode_start:],
                    paged=sparse_descriptors,
                )
                self._select_mapped_logits(
                    scores,
                    None,
                    None,
                    candidates[decode_start:],
                    decode_visible,
                    logical[decode_start:],
                    None,
                    is_prefill=False,
                    radix_aux_indices=metadata.csa2_indexer_radix_aux_indices,
                    radix_aux_logits=metadata.csa2_indexer_radix_aux_logits,
                    gvr_prior_indices=prior,
                    valid_counts=sparse_counts[decode_start:],
                )
                if prior is not None:
                    metadata.publish_indexer_prior(self.layer_idx, logical)
                return logical
            decode_scale = (
                q_scale[decode_start:]
                .contiguous()
                .view(torch.int32)
                .reshape(decode_count, 1, self.n_heads)
            )
            emission_kwargs = {}
            if (
                self.options.use_gvr_emission
                and prior is not None
                and metadata.csa2_indexer_max_seq_len % 8 == 0
            ):
                emission_kwargs = self.top_k.prepare_gvr_emission(
                    decode_count,
                    metadata.csa2_indexer_max_seq_len,
                    torch.cuda.get_device_properties(q_fp8.device).multi_processor_count,
                    metadata.csa2_indexer_prior_capacity[self.layer_idx],
                )
            logits = self._paged_mqa_logits(
                metadata,
                q_fp8[decode_start:].unsqueeze(1),
                weights[decode_start:],
                decode_scale,
                emission_kwargs=emission_kwargs,
            )
            self._select_paged_logits(
                metadata,
                logits,
                None,
                logical[decode_start:],
                hook,
                prior,
            )
        if prior is not None:
            metadata.publish_indexer_prior(self.layer_idx, logical)
        return logical


def prewarm_sparse_candidate_kernels(
    layout: CSA2Layout, heads: int, head_dim: int, device: torch.device
) -> bool:
    """JIT-compile DeepGEMM's sparse MQA-logits kernels for the candidate consumers.

    Both the packed-prefix (prefill) and paged (decode) kernels and their
    schedule builders are specialized on the candidate geometry only, so one
    call with the model's block budget covers every consumer layer. Run it
    before the first collective-bearing forward so the JIT cost is not charged
    to the warm-up forward (and to the MoE all-to-all completion deadline);
    this also creates DeepGEMM's per-stream workspace on the launching stream.
    Returns False when the model has no sparse candidate consumer.
    """
    consumer = next(
        (
            index
            for index in layout.index_source_layer_ids
            if layout.layer(index).mode == CSA2Mode.REINDEX
            and layout.layer(index).candidate_source not in (None, index)
        ),
        None,
    )
    if consumer is None:
        return False
    indexer = CSA2Indexer(layout, consumer, heads, head_dim)
    if not indexer.use_sparse_candidates:
        return False
    rows, blocks = 2, layout.candidate_topk_blocks
    q = torch.zeros((rows, heads, head_dim // 2), dtype=torch.int8, device=device)
    q_scale = torch.zeros((rows, heads), dtype=torch.int32, device=device)
    weights = torch.zeros((rows, heads), dtype=torch.float32, device=device)
    indices = torch.zeros((rows, blocks), dtype=torch.int32, device=device)
    keys = torch.zeros((indexer.sparse_block, head_dim // 2), dtype=torch.int8, device=device)
    indexer._sparse_candidate_logits(
        q,
        q_scale,
        weights,
        indices,
        keys=(keys, torch.zeros(indexer.sparse_block, dtype=torch.int32, device=device)),
        valid_counts=torch.zeros(rows, dtype=torch.int32, device=device),
    )
    pages = torch.zeros(
        (1, INDEX_PAGE_ROWS, 1, INDEX_DATA_BYTES + INDEX_SCALE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    indexer._sparse_candidate_logits(
        q,
        q_scale,
        weights,
        indices,
        paged=(
            pages,
            torch.zeros((rows, 1), dtype=torch.int32, device=device),
            torch.ones(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            None,
        ),
    )
    return True
