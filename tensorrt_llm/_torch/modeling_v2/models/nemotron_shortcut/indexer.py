# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan causal dot-product selection over the one-head, paged index-key cache."""

from __future__ import annotations

import itertools
import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.logger import logger

from .attention_metadata import generation_width
from .ops.attention import sparse_context_attention as _context_kernel
from .ops.attention.index_key_store import index_key_store
from .ops.attention.index_nvfp4 import index_key_store_nvfp4, index_scores_nvfp4
from .ops.attention.index_pool_rows import index_pool_rows
from .ops.attention.index_scores import index_scores
from .ops.attention.index_split_lamport import (
    SelectionLamport,
    build_selection_lamport,
    selection_lamport_allgather,
)
from .ops.attention.index_topk_rows import index_topk_rows
from .ops.attention.index_topk_rows_fp16 import index_topk_rows_fp16
from .ops.attention.index_topk_rows_unsorted import index_topk_rows_unsorted
from .ops.attention.index_union import index_union, mtp_union_smem
from .ops.attention.qsa_paged_kv_store_nvfp4 import qsa_paged_kv_store_nvfp4
from .ops.attention.qsa_paged_sparse_gqa_nvfp4 import qsa_paged_sparse_gqa_nvfp4
from .ops.attention.union_sparse_attention import (
    decode_kv_nvfp4,
    rows_per_tile,
    union_sparse_attention_nvfp4,
)

_PREFILL_ROWS = 16
_DECODE_ROWS = 16
_SCORE_COLS = 64
_PREFILL_SCORE_BYTES = 1 << 30
_UNION_BLOCK_N = 64
_CONTEXT_BLOCK_N = 128

# Skips per-row sorting before sparse decode attention because softmax reduction is order-invariant.
# Default is on ("1"); set TLLM_SHORTCUT_UNSORTED_DECODE_ATTN=0 to sort decode indices ascending.
_UNSORTED_DECODE_ATTN = os.environ.get("TLLM_SHORTCUT_UNSORTED_DECODE_ATTN", "1") == "1"

# Caps the persistent decode index-score workspace in bytes per rank so long contexts fit in VRAM.
# Default is 1400 MiB; lower TLLM_SHORTCUT_DECODE_SCORE_BYTES if KV cache headroom is tight.
_DECODE_SCORE_BYTES = int(os.environ.get("TLLM_SHORTCUT_DECODE_SCORE_BYTES", str(1400 * (1 << 20))))

# Enables union-tiled sparse attention and per-row SMEM sorting for NVFP4 K/V caches.
# Default is on ("1"); set TLLM_SHORTCUT_UNION_ATTENTION=0 to keep the baseline per-row path.
_UNION_ATTENTION = os.environ.get("TLLM_SHORTCUT_UNION_ATTENTION", "1") == "1"

# Attends generation rows of one request over the union of their top-k indices instead of per-row.
# Default is off ("0"); set TLLM_SHORTCUT_UNION_DECODE=1 to test union decoding on NVFP4 K/V.
_UNION_DECODE = os.environ.get("TLLM_SHORTCUT_UNION_DECODE", "0") == "1"

# Enables O(1)-in-seqlen SMEM union of MTP verification rows with a compact membership mask.
# Default is off ("0"); set TLLM_SHORTCUT_MTP_UNION_DECODE=1 for large-batch MTP decode tuning.
_MTP_UNION_DECODE = os.environ.get("TLLM_SHORTCUT_MTP_UNION_DECODE", "0") == "1"

# Sets the minimum request count that activates the SMEM MTP decode union path.
# Default is 64; adjust TLLM_SHORTCUT_MTP_UNION_MIN_REQS when tuning MTP union crossovers.
_MTP_UNION_MIN_REQS = int(os.environ.get("TLLM_SHORTCUT_MTP_UNION_MIN_REQS", "64"))

# Overrides the row height of Triton union prefill attention tiles when set to a positive integer.
# Default is 0 (auto via rows_per_tile); set TLLM_SHORTCUT_UNION_PREFILL_ROWS for tile tuning.
_UNION_PREFILL_ROWS = int(os.environ.get("TLLM_SHORTCUT_UNION_PREFILL_ROWS", "0"))

# Enables the 2-CTA Blackwell CuTe DSL sparse context attention kernel over decoded FP16 K/V.
# Default is on ("1"); set TLLM_SHORTCUT_CONTEXT_KERNEL=0 to use the Triton union kernel instead.
_CONTEXT_KERNEL = os.environ.get("TLLM_SHORTCUT_CONTEXT_KERNEL", "1") == "1"

# Splits decode index scoring and top-k across TP ranks and gathers selections via Lamport IPC.
# Default is on ("1"); set TLLM_SHORTCUT_INDEX_SPLIT=0 to duplicate decode scoring on every TP rank.
_INDEX_SPLIT = os.environ.get("TLLM_SHORTCUT_INDEX_SPLIT", "1") == "1"

# Sets the minimum context length that activates TP decode index splitting past its gather latency.
# Default is 32768; raise or lower TLLM_SHORTCUT_INDEX_SPLIT_MIN_SEQ to retune the crossover.
_INDEX_SPLIT_MIN_SEQ = int(os.environ.get("TLLM_SHORTCUT_INDEX_SPLIT_MIN_SEQ", "32768"))

# Uses FP16 index score buffers and FP16 self-sampling top-k on DEP/TP1 to halve score bandwidth.
# Default is on ("1"); set TLLM_SHORTCUT_FP16_INDEX_LOGITS=0 to keep FP32 index scores everywhere.
_FP16_INDEX_LOGITS = os.environ.get("TLLM_SHORTCUT_FP16_INDEX_LOGITS", "1") == "1"

# Sets the minimum sequence length for FP16 index scores so short contexts keep FP32 precision.
# Default is 4096; raise TLLM_SHORTCUT_FP16_INDEX_MIN_SEQ to restrict FP16 scores to longer prompts.
_FP16_INDEX_MIN_SEQ = int(os.environ.get("TLLM_SHORTCUT_FP16_INDEX_MIN_SEQ", "4096"))

# Caps total KV tokens*heads decoded into contiguous FP16 for unified mixed context+decode steps.
# Default is 524288; lower TLLM_SHORTCUT_DENSE_KV_ALL_TOKENS if decoded K/V scratch is too large.
_DENSE_KV_ALL_TOKENS = int(os.environ.get("TLLM_SHORTCUT_DENSE_KV_ALL_TOKENS", str(1 << 19)))

# Caps context-only KV tokens*heads decoded into contiguous FP16 when mixed decode rows are long.
# Default is 2097152; set TLLM_SHORTCUT_DENSE_KV_TOKENS=0 to disable dense FP16 K/V decoding.
_DENSE_KV_TOKENS = int(os.environ.get("TLLM_SHORTCUT_DENSE_KV_TOKENS", str(1 << 21)))


class _Layout:
    """The physical index-key views and K/V page addressing for one cache manager."""

    def __init__(
        self, manager: Any, md: Any, layers: list[int], index_dim: int, nvfp4_kv: bool
    ) -> None:
        self.manager = weakref.ref(manager)
        self.nvfp4_index = bool(getattr(manager, "nvfp4_index_key", False))
        self.views = {}
        self.nvfp4_planes = {}
        self.layer_in_pool = {}
        pools = set()
        for layer in layers:
            if layer not in manager.layer_offsets:
                continue
            if self.nvfp4_index:
                view = manager.get_index_k_buffer(
                    layer, head_dim=index_dim // 2 + index_dim // 16, dtype=torch.uint8
                )
            else:
                view = manager.get_index_k_buffer(layer, head_dim=index_dim)
            if view is None:
                raise ValueError(f"Attention layer {layer} has no registered index-key buffer")
            self.views[layer] = view
            if nvfp4_kv:
                data, scales = manager.get_nvfp4_kv_buffers(layer)
                self.nvfp4_planes[layer] = (data[:, 0], data[:, 1], scales[:, 0], scales[:, 1])
            row = manager.layer_offsets[layer]
            pool, offset = md.host_kv_cache_pool_mapping[row].tolist()
            pools.add(pool)
            self.layer_in_pool[layer] = offset
        if len(pools) != 1:
            raise ValueError(f"Expected one attention K/V pool, found {sorted(pools)}")
        self.pool = pools.pop()
        self.slot_scale = int(manager.index_scales[self.pool])


@dataclass
class _Tiles:
    """Attention row tiles of a pass: pass-local first row, row count, and request."""

    row0: torch.Tensor
    rows: torch.Tensor
    request: torch.Tensor | None
    max_rows: int
    splits: int = 1
    sorted_rows: bool = False
    kv_base: torch.Tensor | None = None
    block_n: int = _UNION_BLOCK_N
    items: bool = False
    mtp_union: bool = False


@dataclass
class _DenseKv:
    """Requests, K/V lengths, first decoded rows, and total decoded row count for a step."""

    requests: torch.Tensor
    lengths: torch.Tensor
    bases: torch.Tensor
    total: int
    max_length: int


@dataclass
class _Pass:
    start: int
    end: int
    tile_starts: torch.Tensor
    tile_sizes: torch.Tensor
    splits: int
    width: int
    block_m: int
    attn: _Tiles | None = None
    is_decode: bool = False


@dataclass
class _DecodeSplit:
    """Request-split decode selection metadata for one TP rank."""

    lam: SelectionLamport
    own_rows: torch.Tensor
    dst_rows: torch.Tensor
    requests: torch.Tensor
    lengths: torch.Tensor
    tile_starts: torch.Tensor
    tile_sizes: torch.Tensor
    attn_row0: torch.Tensor
    attn_rows: torch.Tensor
    splits: int
    gathered: torch.Tensor


@dataclass
class _DecodeBuffers:
    indices: torch.Tensor
    pool_rows: torch.Tensor | None
    logits: torch.Tensor
    bits: torch.Tensor | None = None
    scratch: torch.Tensor | None = None
    union: torch.Tensor | None = None
    union_count: torch.Tensor | None = None
    row_starts: torch.Tensor | None = None
    gathered: torch.Tensor | None = None
    mtp_scratch: torch.Tensor | None = None
    mtp_union: torch.Tensor | None = None
    mtp_mask: torch.Tensor | None = None
    mtp_count: torch.Tensor | None = None


_WARMED: dict[tuple[Any, ...], bool] = {}


def _union_kernels_run(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    page_size: int,
    topk: int,
    height: int,
    decode: bool,
) -> bool:
    """Check once per eager shape whether union sparse attention kernels compile and launch."""
    key = (tuple(q.shape[1:]), q.stride(0), page_size, topk, height, decode, q.device.index)
    ok = _WARMED.get(key)
    if ok is not None:
        return ok
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        _warm_union_kernels(q, planes, page_size, topk, height, decode)
        ok = True
    except (RuntimeError, ValueError, ImportError, triton.OutOfResources) as error:
        ok = False
        steps = "generation" if decode else "context"
        logger.warning(
            "Nemotron Shortcut union sparse attention: the per-row sparse attention serves the "
            f"{steps} steps of this shape from now on, after {type(error).__name__}: {error}"
        )
    _WARMED[key] = ok
    return ok


def _warm_union_kernels(
    q: torch.Tensor,
    planes: tuple[torch.Tensor, ...],
    page_size: int,
    topk: int,
    height: int,
    decode: bool,
) -> None:
    """Compile the union selection and sparse attention kernel variants before steady serving."""
    k_data, v_data, k_scales, v_scales, _kv_scales, block_table = planes
    n = min(q.shape[0], page_size)
    i32 = dict(dtype=torch.int32, device=q.device)
    lengths = torch.arange(1, n + 1, **i32)
    zero = torch.zeros(1, **i32)
    tile_rows = torch.full((1,), n, **i32)
    positions = torch.arange(topk, **i32)
    indices = torch.where(positions < lengths[:, None], positions, -1).contiguous()
    bits = torch.empty(n, 1, **i32)
    scratch = torch.empty(n, 2, **i32)
    union = torch.empty(n, topk, **i32)
    count = torch.empty(n, **i32)
    rows = torch.arange(n, **i32)
    ones = torch.ones(n, **i32)
    index_union(indices, lengths, rows, ones, bits, scratch, union, count, pad=True)
    for expand in (False, True):
        index_union(indices, lengths, zero, tile_rows, bits, scratch, union, count, expand=expand)
        if not decode:
            index_union(
                indices,
                lengths,
                zero,
                tile_rows,
                bits,
                scratch,
                union,
                count,
                expand=expand,
                row_programs=n,
            )
    sources: list[Any] = [None]
    if not decode:
        decoded = decode_kv_nvfp4(
            k_data, v_data, k_scales, v_scales, block_table, zero, tile_rows, zero, n, n
        )
        sources.append((*decoded, zero))
        decode_kv_nvfp4(
            k_data, v_data, k_scales, v_scales, block_table, zero, tile_rows, zero, n, n, True
        )
    for causal in (True, False):
        block_n = _UNION_BLOCK_N if decode and not causal else _CONTEXT_BLOCK_N
        for dense in sources:
            for splits in (1, 2):
                union_sparse_attention_nvfp4(
                    q[:n],
                    *planes,
                    zero,
                    tile_rows,
                    zero,
                    lengths,
                    None if causal else union,
                    None if causal else count,
                    None if causal else bits,
                    page_size,
                    1.0,
                    height,
                    causal=causal,
                    splits=splits,
                    block_n=block_n,
                    dense_kv=dense,
                )
    if decode and _MTP_UNION_DECODE:
        cmask = torch.ones(1, topk, dtype=torch.uint8, device=q.device)
        for splits in (1, 2):
            union_sparse_attention_nvfp4(
                q[:n],
                *planes,
                zero,
                tile_rows,
                zero,
                lengths,
                union,
                count,
                cmask,
                page_size,
                1.0,
                height,
                causal=False,
                splits=splits,
                block_n=_CONTEXT_BLOCK_N,
                num_warps=8,
                compact_mask=True,
            )


def _union_splits(num_tiles: int, num_sms: int, max_splits: int) -> int:
    """Choose split-K ways so union attention tiles fill roughly two waves of SMs."""
    if num_tiles >= num_sms:
        return 1
    return max(1, min(max_splits, triton.next_power_of_2(triton.cdiv(2 * num_sms, num_tiles))))


def _run_unsorted_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    row_starts: torch.Tensor,
) -> torch.Tensor:
    """Dispatch unsorted causal top-k to the single-format FP16 or FP32 OpWrapper."""
    if logits.dtype == torch.float16:
        return index_topk_rows_fp16(logits, lengths, indices, row_starts=row_starts, sorting=None)
    return index_topk_rows_unsorted(logits, lengths, indices, row_starts=row_starts)


def _run_sorted_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Dispatch ascending causal top-k to the single-format FP16 or FP32 OpWrapper."""
    if logits.dtype == torch.float16:
        return index_topk_rows_fp16(logits, lengths, indices, sorting="ascending")
    return index_topk_rows(logits, lengths, indices)


class IndexPlan:
    """One step shared by the attention layers. Each row names a request and an absolute position."""

    def __init__(
        self,
        layout: _Layout,
        offsets: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        num_ctx_tokens: int,
        topk: int,
        passes: list[_Pass],
        buffers: _DecodeBuffers | None = None,
        *,
        verify_width: int = 1,
        batch_invariant: bool = False,
        causal_tiles: _Tiles | None = None,
        dense_kv: _DenseKv | None = None,
        context_rows: int = 1,
        decode_split: _DecodeSplit | None = None,
        fp16_logits: bool = False,
    ) -> None:
        self.layout = layout
        self.offsets = offsets
        self.requests = requests
        self.positions = positions
        self.lengths = positions + 1
        self.num_ctx_tokens = num_ctx_tokens
        self.topk = topk
        self.passes = passes
        self.buffers = buffers
        self.batch_invariant = batch_invariant
        self.verify_width = verify_width
        self.context_rows = context_rows
        self.decode_split = decode_split
        self.fp16_logits = fp16_logits
        self.causal_indices = None
        self.block_table = offsets[:, 0] // layout.slot_scale if layout.nvfp4_planes else None
        self.union = self.block_table is not None and (
            causal_tiles is not None if not passes else all(p.attn is not None for p in passes)
        )
        self.causal_tiles = causal_tiles if self.union and not passes else None
        self.dense_kv = dense_kv if self.union else None
        if (verify_width > 1 or self.block_table is not None) and not passes and not self.union:
            self.causal_indices = self._causal_selection()
        self.sparse = bool(passes) or self.causal_indices is not None or self.union

    def _causal_selection(self) -> torch.Tensor:
        """Select every causal key when the sequence fits within top-k."""
        cols = torch.arange(self.topk, dtype=torch.int32, device=self.positions.device)
        return torch.where(cols < self.lengths[:, None], cols, -1)

    def _union_ready(
        self, q: torch.Tensor, planes: tuple[torch.Tensor, ...], page_size: int
    ) -> bool:
        """Return whether the union sparse attention kernels are ready for this step."""
        if self.num_ctx_tokens:
            return _union_kernels_run(q, planes, page_size, self.topk, self.context_rows, False)
        if _UNION_DECODE or (
            _MTP_UNION_DECODE
            and self.verify_width >= 2
            and self.buffers is not None
            and self.buffers.mtp_union is not None
        ):
            return _union_kernels_run(q, planes, page_size, self.topk, self.verify_width, True)
        return True

    def store(self, layer: int, keys: torch.Tensor) -> None:
        """Store this layer's [tokens, index_dim] keys, including those from dense steps."""
        store_fn = index_key_store_nvfp4 if self.layout.nvfp4_index else index_key_store
        store_fn(
            keys,
            self.layout.views[layer],
            self.offsets[:, 0],
            self.layout.slot_scale,
            self.requests,
            self.positions,
        )

    def _score_pass(
        self,
        layer: int,
        q: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        tile_starts: torch.Tensor,
        tile_sizes: torch.Tensor,
        logits: torch.Tensor,
        splits: int,
        block_m: int,
        *,
        is_decode: bool,
    ) -> None:
        """Score one pass using the active index-key cache format."""
        if self.layout.nvfp4_index:
            index_scores_nvfp4(
                q,
                self.layout.views[layer],
                self.offsets[:, 0],
                self.layout.slot_scale,
                requests,
                lengths,
                tile_starts,
                tile_sizes,
                logits,
                splits,
                block_m,
                is_decode=is_decode,
            )
            return
        index_scores(
            q,
            self.layout.views[layer],
            self.offsets[:, 0],
            self.layout.slot_scale,
            requests,
            lengths,
            tile_starts,
            tile_sizes,
            logits,
            splits,
            block_m,
        )

    def select(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        """Return causal logical token indices or their physical K and V pool rows."""
        logical = self.block_table is not None
        if self.causal_indices is not None:
            if logical:
                return self.causal_indices
            return index_pool_rows(
                self.causal_indices,
                self.requests,
                self.offsets,
                self.layout.layer_in_pool[layer],
                self.layout.views[layer].shape[1],
            )
        n = q.shape[0]
        out = None
        if self.buffers is None:
            if not logical:
                out = torch.empty(1, n, 2, self.topk, dtype=torch.int32, device=q.device)
            indices = torch.empty(n, self.topk, dtype=torch.int32, device=q.device)
        else:
            if not logical:
                out = self.buffers.pool_rows[:, :n]
            indices = self.buffers.indices[:n]
        for work in self.passes:
            rows = slice(work.start, work.end)
            if self.buffers is None:
                l_dtype = torch.float16 if self.fp16_logits else torch.float32
                l_align = 8 if self.fp16_logits else 4
                logits = torch.empty(
                    work.end - work.start,
                    triton.cdiv(work.width, l_align) * l_align,
                    dtype=l_dtype,
                    device=q.device,
                )[:, : work.width]
            else:
                logits = self.buffers.logits[: work.end - work.start]
            self._score_pass(
                layer,
                q[rows],
                self.requests[rows],
                self.lengths[rows],
                work.tile_starts,
                work.tile_sizes,
                logits,
                work.splits,
                work.block_m,
                is_decode=work.is_decode,
            )
            _run_sorted_topk(logits, self.lengths[rows], indices[rows])
            if out is not None:
                index_pool_rows(
                    indices[rows],
                    self.requests[rows],
                    self.offsets,
                    self.layout.layer_in_pool[layer],
                    self.layout.views[layer].shape[1],
                    out[:, rows],
                )
        return indices[:n] if out is None else out

    def attend_nvfp4(
        self,
        layer: int,
        qkv: torch.Tensor,
        index_q: torch.Tensor,
        kv_scales: torch.Tensor,
        inv_kv_scales: torch.Tensor,
        *,
        plan_o: Any = None,
        return_quantized: bool = False,
    ) -> Any:
        """Append K/V to their packed pages and attend to the selected tokens in those pages."""
        k_data, v_data, k_scales, v_scales = self.layout.nvfp4_planes[layer]
        _, kv_heads, page_size, packed_dim = k_data.shape
        head_dim = packed_dim * 2
        heads = qkv.view(qkv.shape[0], -1, head_dim)
        q, k, v = heads.split((heads.shape[1] - 2 * kv_heads, kv_heads, kv_heads), dim=1)
        qsa_paged_kv_store_nvfp4(
            k,
            v,
            k_data,
            v_data,
            k_scales,
            v_scales,
            self.requests,
            self.positions,
            self.block_table,
            page_size,
            inv_kv_scales,
        )
        planes = (k_data, v_data, k_scales, v_scales, kv_scales, self.block_table)
        if self.union and self._union_ready(q, planes, page_size):
            flat_out, fp8_out = self._attend_union(
                layer, q, index_q, planes, page_size, head_dim, plan_o=plan_o
            )
            return (flat_out, fp8_out) if return_quantized else flat_out
        if self.union and not self.passes and self.causal_indices is None:
            self.causal_indices = self._causal_selection()
        selected = self.select(layer, index_q)
        flat_out = qsa_paged_sparse_gqa_nvfp4(
            q,
            k_data,
            v_data,
            k_scales,
            v_scales,
            kv_scales,
            self.block_table,
            selected,
            self.requests,
            page_size,
            head_dim**-0.5,
            batch_invariant=self.batch_invariant,
        ).flatten(1)
        return (flat_out, None) if return_quantized else flat_out

    def _attend_union(
        self,
        layer: int,
        q: torch.Tensor,
        index_q: torch.Tensor,
        planes: tuple[torch.Tensor, ...],
        page_size: int,
        head_dim: int,
        *,
        plan_o: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Select per pass, then attend per row tile over the union of each tile's keys."""
        k_data, v_data, k_scales, v_scales = planes[:4]
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        scale = head_dim**-0.5
        decoded = q_items = None
        if self.dense_kv is not None and (
            self.causal_tiles is not None
            or any(work.attn is not None and work.attn.items for work in self.passes)
        ):
            dense = self.dense_kv
            max_item_end = max(
                (work.end for work in self.passes if work.attn is not None and work.attn.items),
                default=0,
            )
            natural = max_item_end > 0
            if natural:
                q_items = q[:max_item_end].to(torch.float16, memory_format=torch.contiguous_format)
            decoded = decode_kv_nvfp4(
                k_data,
                v_data,
                k_scales,
                v_scales,
                self.block_table,
                dense.requests,
                dense.lengths,
                dense.bases,
                dense.total,
                dense.max_length,
                natural,
            )
        tiles = self.causal_tiles
        if tiles is not None:
            union_sparse_attention_nvfp4(
                q,
                *planes,
                tiles.row0,
                tiles.rows,
                tiles.request,
                self.lengths,
                None,
                None,
                None,
                page_size,
                scale,
                tiles.max_rows,
                causal=True,
                splits=tiles.splits,
                block_n=tiles.block_n,
                output=out,
                dense_kv=None if decoded is None else (*decoded, tiles.kv_base),
            )
            return out.flatten(1), None

        if self.buffers is None and self.passes:
            step_scratch = getattr(self, "_step_scratch", None)
            if step_scratch is None:
                use_f16 = self.fp16_logits
                l_dtype = torch.float16 if use_f16 else torch.float32
                l_align = 8 if use_f16 else 4
                max_n = max(w.end - w.start for w in self.passes)
                max_logits_elems = max(
                    (w.end - w.start) * (triton.cdiv(w.width, l_align) * l_align)
                    for w in self.passes
                )
                max_bits_elems = 0
                max_scratch_elems = 0
                max_union_elems = 0
                max_union_tiles = 0
                for w in self.passes:
                    wt = w.attn
                    if wt.sorted_rows and _UNSORTED_DECODE_ATTN and not self.batch_invariant:
                        continue
                    wn = w.end - w.start
                    w_tiles = wt.row0.numel()
                    max_union_tiles = max(max_union_tiles, w_tiles)
                    if wt.sorted_rows:
                        max_union_elems = max(max_union_elems, w_tiles * self.topk)
                    else:
                        ww = triton.cdiv(w.width, 32)
                        max_bits_elems = max(max_bits_elems, wn * ww)
                        max_scratch_elems = max(max_scratch_elems, w_tiles * 2 * ww)
                        max_union_elems = max(
                            max_union_elems, w_tiles * min(ww * 32, wt.max_rows * self.topk)
                        )
                step_scratch = (
                    torch.zeros(max_n, dtype=torch.int32, device=q.device),
                    torch.empty(1, 1, dtype=torch.int32, device=q.device),
                    torch.empty(max_logits_elems, dtype=l_dtype, device=q.device),
                    torch.empty(max_n, self.topk, dtype=torch.int32, device=q.device),
                    torch.empty(max_bits_elems, dtype=torch.int32, device=q.device)
                    if max_bits_elems
                    else None,
                    torch.empty(max_scratch_elems, dtype=torch.int32, device=q.device)
                    if max_scratch_elems
                    else None,
                    torch.empty(max_union_elems, dtype=torch.int32, device=q.device)
                    if max_union_elems
                    else None,
                    torch.empty(max_union_tiles, dtype=torch.int32, device=q.device)
                    if max_union_tiles
                    else None,
                    l_align,
                )
                self._step_scratch = step_scratch
            (
                zero_rs,
                dummy_1x1,
                step_logits,
                step_indices,
                step_bits,
                step_scr,
                step_union,
                step_ucnt,
                l_align,
            ) = step_scratch

        for work in self.passes:
            rows = slice(work.start, work.end)
            n = work.end - work.start
            lengths = self.lengths[rows]
            tiles = work.attn
            buffers = self.buffers
            if buffers is None:
                words = triton.cdiv(work.width, 32)
                num_tiles = tiles.row0.numel()
                aligned_w = triton.cdiv(work.width, l_align) * l_align
                logits = step_logits[: n * aligned_w].view(n, aligned_w)[:, : work.width]
                indices = step_indices[:n]
                if tiles.sorted_rows:
                    bits = dummy_1x1
                    scratch = dummy_1x1
                    if _UNSORTED_DECODE_ATTN and not self.batch_invariant:
                        union = dummy_1x1
                        union_count = dummy_1x1.view(-1)
                    else:
                        union = step_union[: num_tiles * self.topk].view(num_tiles, self.topk)
                        union_count = step_ucnt[:num_tiles]
                else:
                    bits = step_bits[: n * words].view(n, words)
                    scratch = step_scr[: num_tiles * 2 * words].view(num_tiles, 2 * words)
                    cap = min(words * 32, tiles.max_rows * self.topk)
                    union = step_union[: num_tiles * cap].view(num_tiles, cap)
                    union_count = step_ucnt[:num_tiles]
                row_starts = zero_rs[:n]
            else:
                logits, indices = buffers.logits, buffers.indices[:n]
                bits, scratch = buffers.bits, buffers.scratch
                union, union_count = buffers.union, buffers.union_count
                row_starts = buffers.row_starts[:n]

            if self.decode_split is not None:
                sp = self.decode_split
                n_local = sp.own_rows.numel()
                iq_local = index_q.index_select(0, sp.own_rows)
                self._score_pass(
                    layer,
                    iq_local,
                    sp.requests,
                    sp.lengths,
                    sp.tile_starts,
                    sp.tile_sizes,
                    logits[:n_local],
                    sp.splits,
                    work.block_m,
                    is_decode=True,
                )
                _run_unsorted_topk(
                    logits[:n_local], sp.lengths, indices[:n_local], row_starts[:n_local]
                )
                if _UNSORTED_DECODE_ATTN and not self.batch_invariant:
                    selected = selection_lamport_allgather(
                        indices[:n_local, : self.topk],
                        sp.lam,
                        dst_rows=sp.dst_rows,
                        out=sp.gathered,
                    )
                else:
                    index_union(
                        indices[:n_local],
                        sp.lengths,
                        sp.attn_row0,
                        sp.attn_rows,
                        bits,
                        scratch,
                        union,
                        union_count,
                        pad=True,
                        expand=False,
                        row_programs=0,
                        single_row=True,
                    )
                    selected = selection_lamport_allgather(
                        union[:n_local, : self.topk],
                        sp.lam,
                        dst_rows=sp.dst_rows,
                        out=sp.gathered,
                    )
                result = qsa_paged_sparse_gqa_nvfp4(
                    q[rows],
                    *planes,
                    selected,
                    self.requests[rows],
                    page_size,
                    scale,
                )
                return result.flatten(1), None

            self._score_pass(
                layer,
                index_q[rows],
                self.requests[rows],
                lengths,
                work.tile_starts,
                work.tile_sizes,
                logits[:n],
                work.splits,
                work.block_m,
                is_decode=work.is_decode,
            )
            _run_unsorted_topk(logits[:n], lengths, indices, row_starts)

            if tiles.mtp_union and buffers is not None and buffers.mtp_union is not None:
                n_req = tiles.row0.numel()
                w = tiles.max_rows
                mtp_union_smem(
                    indices,
                    buffers.mtp_scratch[:n_req],
                    buffers.mtp_union[:n_req],
                    buffers.mtp_mask[:n_req],
                    buffers.mtp_count[:n_req],
                    w,
                )
                union_sparse_attention_nvfp4(
                    q[rows],
                    *planes,
                    tiles.row0,
                    tiles.rows,
                    tiles.request,
                    lengths,
                    buffers.mtp_union[:n_req],
                    buffers.mtp_count[:n_req],
                    buffers.mtp_mask[:n_req],
                    page_size,
                    scale,
                    w,
                    causal=False,
                    splits=tiles.splits,
                    block_n=tiles.block_n,
                    num_warps=8,
                    output=out[rows],
                    compact_mask=True,
                )
                continue

            if tiles.sorted_rows and _UNSORTED_DECODE_ATTN and not self.batch_invariant:
                q_slice = q[rows]
                use_fp8_o = (
                    plan_o is not None
                    and plan_o.kind == "fp8"
                    and plan_o.wants(n)
                    and len(self.passes) == 1
                    and self.topk >= 64
                    and q_slice.dtype == torch.bfloat16
                )
                fp8_out = (
                    torch.empty(
                        (n, q_slice.shape[1] * head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=q.device,
                    )
                    if use_fp8_o
                    else None
                )
                result = qsa_paged_sparse_gqa_nvfp4(
                    q_slice,
                    *planes,
                    indices[:n, : self.topk],
                    self.requests[rows],
                    page_size,
                    scale,
                    fp8_out=fp8_out,
                    fp8_scale=plan_o.scale if fp8_out is not None else None,
                )
                if len(self.passes) == 1:
                    return result.flatten(1), fp8_out
                out[rows] = result
                continue

            index_union(
                indices,
                lengths,
                tiles.row0,
                tiles.rows,
                bits,
                scratch,
                union,
                union_count,
                pad=tiles.sorted_rows,
                expand=not tiles.sorted_rows and work.width <= tiles.max_rows * self.topk,
                row_programs=tiles.max_rows
                if (self.num_ctx_tokens and not tiles.sorted_rows)
                else 0,
                single_row=tiles.sorted_rows,
            )
            if tiles.sorted_rows:
                result = qsa_paged_sparse_gqa_nvfp4(
                    q[rows],
                    *planes,
                    union[:n, : self.topk],
                    self.requests[rows],
                    page_size,
                    scale,
                )
                if len(self.passes) == 1:
                    return result.flatten(1), None
                out[rows] = result
                continue
            if tiles.items:
                _context_kernel.sparse_context_attention(
                    q_items[rows],
                    decoded,
                    planes[4],
                    tiles.row0,
                    tiles.rows,
                    tiles.kv_base,
                    union,
                    union_count,
                    bits,
                    scale,
                    out[rows],
                )
                continue
            union_sparse_attention_nvfp4(
                q[rows],
                *planes,
                tiles.row0,
                tiles.rows,
                tiles.request,
                lengths,
                union,
                union_count,
                bits,
                page_size,
                scale,
                tiles.max_rows,
                causal=False,
                splits=tiles.splits,
                block_n=tiles.block_n,
                output=out[rows],
                dense_kv=None
                if decoded is None or tiles.kv_base is None
                else (*decoded, tiles.kv_base),
            )
        return out.flatten(1), None

    def attend(self, qkv: torch.Tensor, out: torch.Tensor, rows: torch.Tensor, args: dict) -> None:
        """Run the context and generation portions using their own token-sparse dispatcher."""
        n_ctx = self.num_ctx_tokens
        qkv = qkv.contiguous()
        sparse = dict(
            args,
            use_paged_context_fmha=True,
            sparse_attn_indices_block_size=1,
            num_sparse_topk=self.topk,
        )
        if n_ctx:
            thop_attention(
                q=qkv[:n_ctx],
                output=out[:n_ctx],
                **dict(sparse, attention_input_type=1, sparse_attn_indices=rows[:, :n_ctx]),
            )
        if n_ctx < qkv.shape[0]:
            thop_attention(
                q=qkv[n_ctx:],
                output=out[n_ctx:],
                **dict(sparse, attention_input_type=2, sparse_attn_indices=rows[:, n_ctx:]),
            )


class IndexState:
    """Index-key cache binding and persistent selection buffers for generation."""

    def __init__(
        self,
        topk: int,
        layers: list[int],
        num_sms: int,
        *,
        index_dim: int,
        batch_invariant: bool = False,
        nvfp4_kv: bool = False,
        heads_per_kv: int = 1,
        kv_heads: int = 1,
        head_dim: int = 0,
        mapping: Any = None,
    ) -> None:
        if topk <= 0 or topk % 4:
            raise ValueError("Token-sparse attention requires a positive top-k divisible by four")
        self.topk = topk
        self.layers = layers
        self.index_dim = index_dim
        self.num_sms = num_sms
        self.batch_invariant = batch_invariant
        self.nvfp4_kv = nvfp4_kv
        self.union = _UNION_ATTENTION and nvfp4_kv and not batch_invariant
        self.context_rows = _UNION_PREFILL_ROWS or rows_per_tile(heads_per_kv)
        self.heads_per_kv = heads_per_kv
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.item_rows = 0
        if (
            self.union
            and _CONTEXT_KERNEL
            and _context_kernel.supports(heads_per_kv, head_dim)
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        ):
            self.item_rows = _context_kernel.rows_per_item(heads_per_kv)
        self._layouts: weakref.WeakKeyDictionary[object, _Layout] = weakref.WeakKeyDictionary()
        self._rows: torch.Tensor | None = None
        self._requests: torch.Tensor | None = None
        self._decode_tiles: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._width = 0
        self._buffers: _DecodeBuffers | None = None
        self._mapping = mapping
        self._split_enabled = (
            _INDEX_SPLIT
            and self.union
            and not _UNION_DECODE
            and mapping is not None
            and not mapping.enable_attention_dp
            and mapping.tp_size in (2, 4)
        )
        self._lam: SelectionLamport | None = None
        self._split_maps: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _use_fp16_logits(self, width: int) -> bool:
        return (
            _FP16_INDEX_LOGITS
            and width >= _FP16_INDEX_MIN_SEQ
            and self.union
            and not self.batch_invariant
            and self._mapping is not None
            and (self._mapping.enable_attention_dp or self._mapping.tp_size == 1)
        )

    def bind(self, md: Any, device: torch.device) -> None:
        """Allocate decode buffers during profiling so KV-cache sizing accounts for the memory."""
        max_width = 1 + (md.max_total_draft_tokens or 0)
        rows = md.max_num_sequences * max_width
        width = getattr(md.kv_cache_manager, "mixed_precision_max_seq_len", md.max_seq_len)
        self._rows = torch.arange(rows, dtype=torch.int32, device=device)
        self._requests = torch.arange(md.max_num_sequences, dtype=torch.int32, device=device)
        self._decode_tiles = {
            w: (
                torch.arange(0, rows // w * w, w, dtype=torch.int32, device=device),
                torch.full((rows // w,), w, dtype=torch.int32, device=device),
            )
            for w in range(1, max_width + 1)
        }
        self._width = width
        if width <= self.topk:
            self._buffers = None
            return
        use_fp16_logits = self._use_fp16_logits(width)
        logits_dtype = torch.float16 if use_fp16_logits else torch.float32
        logits_elem = 2 if use_fp16_logits else 4
        logits_align = 8 if use_fp16_logits else 4
        score_rows = max(1, min(rows, _DECODE_SCORE_BYTES // (logits_elem * width)))
        from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
            warmup_prefill,
        )

        # Decode uses the same per-row selection rule as prefill. Compile the selected
        # engine before a decode step can enter CUDA graph capture.
        warmup_prefill(
            self.topk,
            width,
            deterministic=(logits_dtype == torch.float32),
            dtype=logits_dtype,
        )
        self._buffers = _DecodeBuffers(
            torch.empty(rows, self.topk, dtype=torch.int32, device=device),
            None
            if self.nvfp4_kv
            else torch.empty(1, rows, 2, self.topk, dtype=torch.int32, device=device),
            torch.empty(
                score_rows,
                triton.cdiv(width, logits_align) * logits_align,
                dtype=logits_dtype,
                device=device,
            )[:, :width],
        )
        if self.union:
            words = triton.cdiv(width, 32)
            tiles = md.max_num_sequences if _UNION_DECODE else rows
            cap = min(words * 32, max_width * self.topk) if _UNION_DECODE else self.topk
            buffers = self._buffers
            if _UNION_DECODE:
                buffers.bits = torch.empty(rows, words, dtype=torch.int32, device=device)
                buffers.scratch = torch.empty(tiles, 2 * words, dtype=torch.int32, device=device)
            else:
                buffers.bits = torch.empty(1, 1, dtype=torch.int32, device=device)
                buffers.scratch = torch.empty(1, 1, dtype=torch.int32, device=device)
            buffers.union = torch.empty(tiles, cap, dtype=torch.int32, device=device)
            buffers.union_count = torch.empty(tiles, dtype=torch.int32, device=device)
            buffers.row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
            if (
                _MTP_UNION_DECODE
                and not _UNION_DECODE
                and self.nvfp4_kv
                and not self.batch_invariant
                and self._mapping is not None
                and (self._mapping.enable_attention_dp or self._mapping.tp_size == 1)
                and 2 <= max_width <= 4
                and self.topk > 0
                and (self.topk & (self.topk - 1)) == 0
            ):
                cap_m = triton.next_power_of_2(max_width * self.topk)
                buffers.mtp_scratch = torch.empty(
                    md.max_num_sequences, cap_m, dtype=torch.int32, device=device
                )
                buffers.mtp_union = torch.empty(
                    md.max_num_sequences, max_width * self.topk, dtype=torch.int32, device=device
                )
                buffers.mtp_mask = torch.empty(
                    md.max_num_sequences, max_width * self.topk, dtype=torch.uint8, device=device
                )
                buffers.mtp_count = torch.empty(
                    md.max_num_sequences, dtype=torch.int32, device=device
                )
                warm_idx = torch.zeros((max_width, self.topk), dtype=torch.int32, device=device)
                mtp_union_smem(
                    warm_idx,
                    buffers.mtp_scratch[:1],
                    buffers.mtp_union[:1],
                    buffers.mtp_mask[:1],
                    buffers.mtp_count[:1],
                    max_width,
                )
                torch.cuda.synchronize()
                logger.info(
                    "Nemotron Shortcut O(1) SMEM MTP decode union active: "
                    f"w={max_width}, min_reqs={_MTP_UNION_MIN_REQS}, kv_heads={self.kv_heads}"
                )
            if self._split_enabled and width >= _INDEX_SPLIT_MIN_SEQ:
                tp_sz = self._mapping.tp_size
                self._lam = build_selection_lamport(self._mapping, max(rows, tp_sz) * self.topk)
                if self._lam is not None:
                    buffers.gathered = torch.empty(
                        rows, self.topk, dtype=torch.int32, device=device
                    )
                    tp = self._lam.world
                    rank = self._lam.rank
                    for b in range(tp, md.max_num_sequences + 1, tp):
                        for w in range(1, max_width + 1):
                            own = [req * w + t for req in range(rank, b, tp) for t in range(w)]
                            dst = [
                                req * w + t
                                for r in range(tp)
                                for req in range(r, b, tp)
                                for t in range(w)
                            ]
                            self._split_maps[(b, w)] = (
                                torch.tensor(own, dtype=torch.int64, device=device),
                                torch.tensor(dst, dtype=torch.int32, device=device),
                            )
                    warm_src = torch.zeros((1, self.topk), dtype=torch.int32, device=device)
                    warm_dst = torch.arange(tp, dtype=torch.int32, device=device)
                    selection_lamport_allgather(warm_src, self._lam, dst_rows=warm_dst)
                    torch.cuda.synchronize()
                    logger.info(
                        "Nemotron Shortcut decode index split active: "
                        f"TP{tp} rank {rank}, capacity {rows} rows"
                    )

    def _union_tiles(
        self,
        row0: torch.Tensor,
        rows: torch.Tensor,
        request: torch.Tensor,
        max_rows: int,
        block_n: int = _UNION_BLOCK_N,
    ) -> _Tiles:
        splits = _union_splits(row0.numel(), self.num_sms, max(1, self.topk // _UNION_BLOCK_N))
        return _Tiles(row0, rows, request, max_rows, splits, block_n=block_n)

    def _decode_attention_tiles(self, w: int, start: int, end: int) -> _Tiles:
        """Build attention tiles for generation rows `[start, end)` at `w` rows per request."""
        if _UNION_DECODE:
            row0, sizes = self._decode_tiles[w]
            n = (end - start) // w
            return self._union_tiles(row0[:n], sizes[:n], self._requests[start // w : end // w], w)
        if self._buffers is not None and self._buffers.mtp_union is not None and 2 <= w <= 4:
            n_req = (end - start) // w
            if n_req >= _MTP_UNION_MIN_REQS:
                row0, sizes = self._decode_tiles[w]
                splits = 1 if n_req >= 64 else 2
                return _Tiles(
                    row0[:n_req],
                    sizes[:n_req],
                    self._requests[start // w : end // w],
                    w,
                    splits,
                    block_n=_CONTEXT_BLOCK_N,
                    mtp_union=True,
                )
        row0, sizes = self._decode_tiles[1]
        return _Tiles(row0[: end - start], sizes[: end - start], None, 1, sorted_rows=True)

    def _host_tiles(
        self, seq_lens: list[int], device: torch.device, kv_bases: list[int] | None
    ) -> _Tiles:
        """Build causal attention tiles over every row of an eager step."""
        row0, sizes, request = [], [], []
        offset = 0
        for b, length in enumerate(seq_lens):
            for row in range(0, length, self.context_rows):
                row0.append(offset + row)
                sizes.append(min(self.context_rows, length - row))
                request.append(b)
            offset += length
        columns = [row0, sizes, request]
        if kv_bases is not None:
            columns.append([kv_bases[b] for b in request])
        grid = maybe_pin_memory(torch.tensor(columns, dtype=torch.int32))
        grid = grid.to(device, non_blocking=True)
        tiles = self._union_tiles(
            grid[0], grid[1], grid[2], self.context_rows, block_n=_CONTEXT_BLOCK_N
        )
        if kv_bases is not None:
            tiles.kv_base = grid[3]
        return tiles

    def _cache_layout(self, md: Any) -> _Layout:
        manager = md.kv_cache_manager
        layout = self._layouts.get(manager)
        if layout is None:
            layout = _Layout(manager, md, self.layers, self.index_dim, self.nvfp4_kv)
            self._layouts[manager] = layout
        return layout

    def _context_kernel_ready(self, device: torch.device) -> bool:
        """Check once per eager geometry whether the CuTe DSL context attention kernel runs."""
        if not self.item_rows:
            return False
        key = ("items", self.heads_per_kv, self.kv_heads, self.head_dim, device.index)
        ok = _WARMED.get(key)
        if ok is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            try:
                _context_kernel.warm(self.heads_per_kv, self.kv_heads, self.head_dim, device)
                ok = True
            except (RuntimeError, ValueError, ImportError, triton.OutOfResources) as error:
                ok = False
                logger.warning(
                    "Nemotron Shortcut context attention: the Triton union kernel serves context "
                    f"steps from now on, after {type(error).__name__}: {error}"
                )
            _WARMED[key] = ok
        return ok

    def _prefill_passes(
        self,
        seq_lens: list[int],
        width: int,
        device: torch.device,
        kv_bases: list[int] | None = None,
        kv_lens: list[int] | None = None,
        row_offset: int = 0,
        req_offset: int = 0,
        force_per_row: bool = False,
        tile_m: int = _PREFILL_ROWS,
        is_decode: bool = False,
    ) -> list[_Pass]:
        """Partition contiguous rows of each request without exceeding the score-buffer budget."""
        tiles = []
        offset = row_offset
        starts = []
        for idx, length in enumerate(seq_lens):
            b = req_offset + idx
            starts.append(offset)
            for row in range(0, length, tile_m):
                tiles.append((offset + row, min(tile_m, length - row), b, idx))
            offset += length
        items = (
            not force_per_row
            and kv_bases is not None
            and kv_lens is not None
            and self._context_kernel_ready(device)
        )
        per_row = self.union and (force_per_row or not items)
        height = 1 if per_row else (self.item_rows if items else self.context_rows)
        prefix = [kv - n for kv, n in zip(kv_lens, seq_lens)] if items else []
        prefill_elem = 2 if self._use_fp16_logits(width) else 4
        budget = max(tile_m, _PREFILL_SCORE_BYTES // (prefill_elem * width))
        passes = []
        first = 0
        while first < len(tiles):
            start = tiles[first][0]
            end = first + 1
            while end < len(tiles) and tiles[end][0] + tiles[end][1] - start <= budget:
                end += 1
            group = tiles[first:end]
            columns = [[row - start for row, _, _, _ in group], [size for _, size, _, _ in group]]
            attn = []
            if self.union and not per_row:
                attn = [
                    (row - start + sub, min(height, size - sub), b, idx)
                    for row, size, b, idx in group
                    for sub in range(0, size, height)
                ]
                if items:
                    attn.sort(key=lambda a: -(prefix[a[3]] + start + a[0] - starts[a[3]] + a[1]))
                columns += [[a[0] for a in attn], [a[1] for a in attn], [a[2] for a in attn]]
                if kv_bases is not None:
                    columns.append([kv_bases[a[3]] for a in attn])
            grid = maybe_pin_memory(torch.tensor(sum(columns, []), dtype=torch.int32))
            grid = grid.to(device, non_blocking=True)
            n = len(group)
            target_mult = 26 if width >= 65536 else 8
            splits = min(
                triton.cdiv(target_mult * self.num_sms, n), triton.cdiv(width, _SCORE_COLS)
            )
            last_start, last_size, _, _ = group[-1]
            pass_end = last_start + last_size
            work = _Pass(
                start,
                pass_end,
                grid[:n],
                grid[n : 2 * n],
                splits,
                width,
                tile_m,
                is_decode=is_decode,
            )
            if self.union:
                if per_row:
                    pass_rows = pass_end - start
                    r0 = torch.arange(pass_rows, dtype=torch.int32, device=device)
                    rs = torch.ones(pass_rows, dtype=torch.int32, device=device)
                    work.attn = _Tiles(r0, rs, None, 1, sorted_rows=True)
                else:
                    m = len(attn)
                    tiles_at = grid[2 * n :].view(-1, m)
                    work.attn = self._union_tiles(
                        tiles_at[0],
                        tiles_at[1],
                        tiles_at[2],
                        height,
                        block_n=_CONTEXT_BLOCK_N,
                    )
                    work.attn.items = items
                    if kv_bases is not None:
                        work.attn.kv_base = tiles_at[3]
            passes.append(work)
            first = end
        return passes

    def prefill_plan(self, md: Any, n_rows: int) -> IndexPlan:
        """Build an eager plan including cached prefixes, chunks, and mixed generation rows."""
        layout = self._cache_layout(md)
        seq = md.seq_lens_cuda[: md.num_seqs]
        kv = md.kv_lens_cuda_runtime[: md.num_seqs]
        requests = torch.repeat_interleave(
            torch.arange(md.num_seqs, dtype=torch.int32, device=seq.device), seq, output_size=n_rows
        )
        starts = torch.cumsum(seq, 0, dtype=torch.int32) - seq
        rows = torch.arange(n_rows, dtype=torch.int32, device=seq.device)
        positions = (kv - seq)[requests] + rows - starts[requests]
        width = int(md.kv_lens_runtime[: md.num_seqs].max()) if n_rows else 0
        passes: list[_Pass] = []
        causal_tiles = None
        seq_lens = md.seq_lens[: md.num_seqs].tolist()
        kv_lens_all = md.kv_lens_runtime[: md.num_seqs].tolist() if n_rows else []
        num_ctx = min(int(md.num_contexts), len(seq_lens))
        dense_kv = None
        kv_bases = ctx_kv_lens = None
        # A pure decode graph uses token-sparse attention whenever its maximum sequence length
        # exceeds top-k; deterministic mode keeps the same arithmetic on mixed prefill steps.
        sparse_step = width > self.topk or (self.batch_invariant and self._buffers is not None)
        all_dense = False
        if self.union and _DENSE_KV_TOKENS and n_rows:
            if kv_lens_all and sum(kv_lens_all) * self.kv_heads <= _DENSE_KV_ALL_TOKENS:
                all_dense = True
                cand_kv = kv_lens_all
                dense_count = len(kv_lens_all)
            else:
                dense_count = num_ctx if (sparse_step and num_ctx > 0) else len(kv_lens_all)
                cand_kv = kv_lens_all[:dense_count]
            if cand_kv and sum(cand_kv) * self.kv_heads <= _DENSE_KV_TOKENS:
                kv_bases = [0, *itertools.accumulate(cand_kv)][:-1]
                ctx_kv_lens = cand_kv
                table = maybe_pin_memory(
                    torch.tensor([list(range(dense_count)), cand_kv, kv_bases], dtype=torch.int32)
                ).to(seq.device, non_blocking=True)
                dense_kv = _DenseKv(table[0], table[1], table[2], sum(cand_kv), max(cand_kv))
        prefill_tile_m = _DECODE_ROWS if self.batch_invariant else _PREFILL_ROWS
        if sparse_step:
            if all_dense or num_ctx == len(seq_lens):
                passes = self._prefill_passes(
                    seq_lens,
                    max(width, self.topk),
                    seq.device,
                    kv_bases,
                    ctx_kv_lens,
                    row_offset=0,
                    req_offset=0,
                    force_per_row=False,
                    tile_m=prefill_tile_m,
                    is_decode=False,
                )
            else:
                if num_ctx > 0:
                    ctx_w = max(max(kv_lens_all[:num_ctx]), self.topk)
                    passes.extend(
                        self._prefill_passes(
                            seq_lens[:num_ctx],
                            ctx_w,
                            seq.device,
                            kv_bases,
                            ctx_kv_lens,
                            row_offset=0,
                            req_offset=0,
                            force_per_row=False,
                            tile_m=prefill_tile_m,
                            is_decode=False,
                        )
                    )
                if num_ctx < len(seq_lens):
                    dec_w = max(max(kv_lens_all[num_ctx:]), self.topk)
                    dec_row0 = sum(seq_lens[:num_ctx])
                    passes.extend(
                        self._prefill_passes(
                            seq_lens[num_ctx:],
                            dec_w,
                            seq.device,
                            None,
                            None,
                            row_offset=dec_row0,
                            req_offset=num_ctx,
                            force_per_row=True,
                            tile_m=_DECODE_ROWS,
                            is_decode=True,
                        )
                    )
        elif self.union and n_rows:
            causal_tiles = self._host_tiles(seq_lens, seq.device, kv_bases)
        return IndexPlan(
            layout,
            md.kv_cache_block_offsets[layout.pool],
            requests,
            positions.to(torch.int32),
            md.num_ctx_tokens,
            self.topk,
            passes,
            verify_width=generation_width(
                n_rows - md.num_ctx_tokens, md.num_seqs - md.num_contexts
            ),
            batch_invariant=self.batch_invariant,
            causal_tiles=causal_tiles,
            dense_kv=dense_kv,
            context_rows=self.context_rows,
            fp16_logits=self._use_fp16_logits(width),
        )

    def plan(self, md: Any, n_rows: int) -> IndexPlan:
        if md.num_contexts:
            return self.prefill_plan(md, n_rows)
        return self.decode_plan(md, n_rows)

    def decode_plan(self, md: Any, n_rows: int) -> IndexPlan:
        """Build a graph-capturable generation plan using device-resident runtime lengths."""
        if self._rows is None:
            raise RuntimeError("IndexState.bind must run before decoding")
        if n_rows > self._rows.numel():
            raise ValueError(f"{n_rows} generation rows exceed the reserved index buffers")
        # A cache manager clamps its sequence limit to its pool, so two managers can differ.
        if md.max_seq_len > self._width:
            raise ValueError(
                f"The cache manager admits {md.max_seq_len} tokens per sequence, but the "
                f"index buffers were bound for {self._width}"
            )
        width_per_request = generation_width(n_rows, md.num_seqs)
        layout = self._cache_layout(md)
        rows = self._rows[:n_rows]
        if width_per_request == 1:
            requests = rows
            positions = (md.kv_lens_cuda_runtime[:n_rows] - 1).to(torch.int32)
        else:
            requests = rows // width_per_request
            positions = (
                md.kv_lens_cuda_runtime[requests] - width_per_request + rows % width_per_request
            )
        buffers = self._buffers
        passes: list[_Pass] = []
        w = width_per_request
        tile_row0, tile_rows = self._decode_tiles[w]
        causal_tiles = None
        decode_split = None
        if buffers is not None:
            group_size, width = buffers.logits.shape
            group_size = max(w, group_size // w * w)
            for start in range(0, n_rows, group_size):
                end = min(n_rows, start + group_size)
                size = end - start
                n = size // w
                splits = min(triton.cdiv(32 * self.num_sms, n), triton.cdiv(width, _SCORE_COLS))
                work = _Pass(
                    start,
                    end,
                    tile_row0[:n],
                    tile_rows[:n],
                    splits,
                    width,
                    _DECODE_ROWS,
                    is_decode=True,
                )
                if self.union:
                    work.attn = self._decode_attention_tiles(w, start, end)
                passes.append(work)
            if (
                self._lam is not None
                and len(passes) == 1
                and buffers.gathered is not None
                and (n_rows // w, w) in self._split_maps
            ):
                b_total = n_rows // w
                tp = self._lam.world
                b_local = b_total // tp
                n_local = b_local * w
                own_rows, dst_rows = self._split_maps[(b_total, w)]
                local_reqs = requests.index_select(0, own_rows)
                local_lens = positions.index_select(0, own_rows) + 1
                attn_r0, attn_rs = self._decode_tiles[1]
                local_splits = min(
                    triton.cdiv(32 * self.num_sms, b_local), triton.cdiv(width, _SCORE_COLS)
                )
                decode_split = _DecodeSplit(
                    lam=self._lam,
                    own_rows=own_rows,
                    dst_rows=dst_rows,
                    requests=local_reqs,
                    lengths=local_lens,
                    tile_starts=tile_row0[:b_local],
                    tile_sizes=tile_rows[:b_local],
                    attn_row0=attn_r0[:n_local],
                    attn_rows=attn_rs[:n_local],
                    splits=local_splits,
                    gathered=buffers.gathered[:n_rows],
                )
        elif self.union and _UNION_DECODE:
            n = n_rows // w
            causal_tiles = self._union_tiles(
                tile_row0[:n], tile_rows[:n], self._requests[:n], w, block_n=_CONTEXT_BLOCK_N
            )
        return IndexPlan(
            layout,
            md.kv_cache_block_offsets[layout.pool],
            requests,
            positions,
            0,
            self.topk,
            passes,
            buffers,
            verify_width=width_per_request,
            batch_invariant=self.batch_invariant,
            causal_tiles=causal_tiles,
            decode_split=decode_split,
        )
