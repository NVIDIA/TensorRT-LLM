# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense Sparse Attention (DSA) backend for TRT-LLM with indexer-based TopK selection."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import sys
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, ClassVar, FrozenSet, List, Optional, Protocol, Tuple

import numpy as np
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.memory.monitor.claims import claim_buffer_pool
from tensorrt_llm._torch.memory_buffer_utils import Buffers, get_memory_buffers
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, SharedStorageCopyCache
from tensorrt_llm._torch.utils import maybe_compile
from tensorrt_llm._utils import cudart as _cuda_runtime
from tensorrt_llm._utils import get_sm_version, prefer_pinned
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata
from tensorrt_llm.logger import logger

from ..offload import (
    SparseOffloadState,
    get_sparse_offload_metadata_layers,
    validate_sparse_offload_batch,
)
from ..params import use_self_sampling_gvr
from .cache_manager import DSACacheManager, DSACacheManagerV2, is_dsa_cache_manager
from .indexer import (
    _DG_SCHEDULE_BLOCK_KV,
    DSACopySite,
    Indexer,
    IndexerPrefillChunkMetadata,
    _atom_ctx_offsets,
    _compute_slot_mappings,
    _effective_compress_ratio_divisor,
    _pick_dsl_split,
    _select_indexer_compress_ratio,
    use_cute_dsl_paged_mqa_logits,
)
from .kernels import fused_dsa_decode_metadata
from .params import DSAMetadataParams

ModelConfig = tensorrt_llm.bindings.ModelConfig

# Indexer MQA-logits are currently always fp32. The dtype is part of the
# CuTe DSL Top-K compile key, so warmup must use the runtime dtype.
_INDEXER_LOGITS_DTYPE = torch.float32
_MAX_RADIX_BLOCKS_PER_ROW = 10

try:
    _LIBC_MEMCMP = ctypes.CDLL(None).memcmp
    _LIBC_MEMCMP.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    _LIBC_MEMCMP.restype = ctypes.c_int
except (OSError, AttributeError):
    _LIBC_MEMCMP = None

_ORIG_DEVICE_COPY = device_copy.copy


def _cuda_memcpy_2d_h2d_async(
    dst: torch.Tensor,
    src: torch.Tensor,
    stream_handle: Optional[int] = None,
) -> bool:
    """Queue one asynchronous 2D host-to-device copy with ``cudaMemcpy2DAsync``.

    Returns True when the runtime accepts the transfer. Returns False when the
    runtime binding or library is unavailable. Raises RuntimeError on non-success
    CUDA error statuses.
    """
    rt = _cuda_runtime
    if rt is None or not hasattr(rt, "cudaMemcpy2DAsync"):
        return False
    elem_bytes = src.element_size()
    height = int(src.shape[0])
    width_bytes = int(src.shape[1]) * elem_bytes
    dst_pitch = int(dst.stride(0)) * elem_bytes
    src_pitch = int(src.stride(0)) * elem_bytes
    ctx = torch.cuda.device(dst.device) if dst.is_cuda else contextlib.nullcontext()
    with ctx:
        if stream_handle is None:
            stream_handle = int(torch.cuda.current_stream(dst.device).cuda_stream)
        try:
            result = rt.cudaMemcpy2DAsync(
                int(dst.data_ptr()),
                dst_pitch,
                int(src.data_ptr()),
                src_pitch,
                width_bytes,
                height,
                rt.cudaMemcpyKind.cudaMemcpyHostToDevice,
                stream_handle,
            )
        except (ImportError, OSError):
            return False
    err = result[0] if isinstance(result, tuple) else result
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaMemcpy2DAsync of ({height}, {width_bytes} B) failed with {err}")
    return True


def _async_h2d_copy(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    site: Optional[object] = None,
    use_runtime_2d: Optional[bool] = None,
) -> None:
    """Copy a contiguous host tensor to a destination tensor through its named site.

    Uses one contiguous async copy when ``dst`` is contiguous (1D, single row,
    or full width). Uses ``cudaMemcpy2DAsync`` for strided 2D CUDA destinations
    when ``device_copy.copy`` is unpatched, and falls back to per-row contiguous
    1D site copies otherwise.
    """
    if dst.numel() == 0:
        return

    def _emit(d: torch.Tensor, s: torch.Tensor) -> None:
        if site is not None:
            device_copy.copy(site, d, s)
        else:
            d.copy_(s, non_blocking=True)

    if dst.is_contiguous() and src.is_contiguous():
        _emit(dst, src)
        return
    if (
        dst.ndim == 2
        and src.ndim == 2
        and dst.shape == src.shape
        and dst.dtype == src.dtype
        and src.is_contiguous()
        and dst.stride(1) == 1
        and dst.stride(0) >= dst.shape[1]
    ):
        if use_runtime_2d is not None:
            try_rt = bool(use_runtime_2d)
        else:
            copier = device_copy.current()
            unwrapped = site is None or (
                device_copy.copy is _ORIG_DEVICE_COPY
                and (copier is None or type(copier).copy is device_copy.DeviceCopier.copy)
            )
            try_rt = bool(dst.is_cuda and unwrapped)
        if try_rt:
            if device_copy.is_open():
                device_copy.barrier()
            if _cuda_memcpy_2d_h2d_async(dst, src):
                return
        for row in range(int(dst.shape[0])):
            _emit(dst[row], src[row])
        return
    _emit(dst, src)


def _has_active_or_registered_sleep_pools() -> bool:
    """Return True when virtual-memory sleep pools are active or registered."""
    try:
        from tensorrt_llm._torch import virtual_memory
        from tensorrt_llm._torch.memory.monitor import pools as monitor_pools
    except ImportError:
        return False
    return bool(getattr(virtual_memory, "_pool_stack", None)) or bool(
        getattr(monitor_pools, "_sleep_tags", None)
    )


def _tensor_byte_range(buf: torch.Tensor) -> tuple[int, int, int]:
    """Return ``(storage_ptr, start_byte, end_byte)`` spanning ``buf``."""
    storage_ptr = int(buf.untyped_storage().data_ptr())
    elem_bytes = buf.element_size()
    lo_off = int(buf.storage_offset())
    if buf.numel() == 0:
        pos = storage_ptr + lo_off * elem_bytes
        return (storage_ptr, pos, pos)
    hi_off = lo_off
    for dim, stride in zip(buf.shape, buf.stride()):
        if dim > 1:
            delta = (int(dim) - 1) * int(stride)
            if delta >= 0:
                hi_off += delta
            else:
                lo_off += delta
    return (
        storage_ptr,
        storage_ptr + lo_off * elem_bytes,
        storage_ptr + (hi_off + 1) * elem_bytes,
    )


def _tensors_overlap_bytes(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> bool:
    """Return True when ``a`` and ``b`` overlap in the same storage."""
    if a is None or b is None or a.device != b.device:
        return False
    a_sptr, a_lo, a_hi = _tensor_byte_range(a)
    b_sptr, b_lo, b_hi = _tensor_byte_range(b)
    return a_sptr == b_sptr and a_lo < b_hi and b_lo < a_hi


class _DSAStagingSlot:
    """One event-guarded staging slot with independent per-operand 1D buffers."""

    __slots__ = ("bt", "ix", "event", "used", "in_use", "bt_dtype", "ix_dtype", "is_cuda", "pin")

    def __init__(
        self,
        *,
        is_cuda: bool,
        pin: bool,
        bt_dtype: torch.dtype,
        ix_dtype: torch.dtype,
    ) -> None:
        self.bt: Optional[torch.Tensor] = None
        self.ix: Optional[torch.Tensor] = None
        self.event: Optional[torch.cuda.Event] = torch.cuda.Event() if is_cuda else None
        self.used: bool = False
        self.in_use: bool = False
        self.bt_dtype = bt_dtype
        self.ix_dtype = ix_dtype
        self.is_cuda = is_cuda
        self.pin = pin

    def wait_if_used(self) -> None:
        if self.used and self.event is not None:
            if not self.event.query():
                self.event.synchronize()
            self.used = False

    def ensure_bt(self, elems: int) -> torch.Tensor:
        if self.bt is None or self.bt.numel() < elems:
            with torch.inference_mode(False):
                self.bt = torch.empty(
                    (elems,), dtype=self.bt_dtype, device="cpu", pin_memory=self.pin
                )
        return self.bt

    def ensure_ix(self, elems: int) -> torch.Tensor:
        if self.ix is None or self.ix.numel() < elems:
            with torch.inference_mode(False):
                self.ix = torch.empty(
                    (elems,), dtype=self.ix_dtype, device="cpu", pin_memory=self.pin
                )
        return self.ix


class _DSAStagingCheckout:
    """Active per-step checkout handle into one ``_DSAStagingSlot``."""

    __slots__ = ("slot", "bt_buf", "ix_buf", "bt_cursor", "ix_cursor", "submitted")

    def __init__(self, slot: _DSAStagingSlot) -> None:
        self.slot = slot
        self.bt_buf: Optional[torch.Tensor] = None
        self.ix_buf: Optional[torch.Tensor] = None
        self.bt_cursor: int = 0
        self.ix_cursor: int = 0
        self.submitted: bool = False

    def reserve(self, bt_elems: int, ix_elems: int) -> None:
        if bt_elems > 0:
            self.bt_buf = self.slot.ensure_bt(bt_elems)
        if ix_elems > 0:
            self.ix_buf = self.slot.ensure_ix(ix_elems)

    def alloc_bt_1d(self, count: int) -> torch.Tensor:
        assert self.bt_buf is not None
        view = self.bt_buf[self.bt_cursor : self.bt_cursor + count]
        self.bt_cursor += count
        return view

    def alloc_bt_2d(self, rows: int, width: int) -> torch.Tensor:
        assert self.bt_buf is not None
        count = rows * width
        view = self.bt_buf[self.bt_cursor : self.bt_cursor + count].view(rows, width)
        self.bt_cursor += count
        return view

    def alloc_ix_1d(self, count: int) -> torch.Tensor:
        assert self.ix_buf is not None
        view = self.ix_buf[self.ix_cursor : self.ix_cursor + count]
        self.ix_cursor += count
        return view

    def alloc_ix_2d(self, rows: int, width: int) -> torch.Tensor:
        assert self.ix_buf is not None
        count = rows * width
        view = self.ix_buf[self.ix_cursor : self.ix_cursor + count].view(rows, width)
        self.ix_cursor += count
        return view


class _DSAStagingRing:
    """Owner-scoped, thread-safe, event-guarded 1D contiguous staging ring."""

    def __init__(
        self,
        *,
        num_slots: int,
        is_cuda: bool,
        pin: bool,
        bt_dtype: torch.dtype,
        ix_dtype: torch.dtype,
    ) -> None:
        self._lock = threading.Lock()
        self._num_slots = num_slots
        self._is_cuda = is_cuda
        self._pin = pin
        self._bt_dtype = bt_dtype
        self._ix_dtype = ix_dtype
        self.slots: list[_DSAStagingSlot] = [
            _DSAStagingSlot(is_cuda=is_cuda, pin=pin, bt_dtype=bt_dtype, ix_dtype=ix_dtype)
            for _ in range(num_slots)
        ]
        self.next_idx: int = 0
        self._orphaned_buffers: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        self._retired_oneshot_slots: list[_DSAStagingSlot] = []

    def _new_slot(self) -> _DSAStagingSlot:
        return _DSAStagingSlot(
            is_cuda=self._is_cuda,
            pin=self._pin,
            bt_dtype=self._bt_dtype,
            ix_dtype=self._ix_dtype,
        )

    def _prune_retired_oneshot_slots_locked(self) -> None:
        if not self._retired_oneshot_slots:
            return
        still_busy: list[_DSAStagingSlot] = []
        for s in self._retired_oneshot_slots:
            ev = s.event
            if ev is None:
                continue
            try:
                if not ev.query():
                    still_busy.append(s)
            except RuntimeError:
                pass
        self._retired_oneshot_slots = still_busy

    @contextmanager
    def checkout(self, device: torch.device):
        slot: Optional[_DSAStagingSlot] = None
        slot_idx = -1
        with self._lock:
            self._prune_retired_oneshot_slots_locked()
            for off in range(self._num_slots):
                cand_idx = (self.next_idx + off) % self._num_slots
                cand = self.slots[cand_idx]
                if not cand.in_use:
                    cand.in_use = True
                    self.next_idx = (cand_idx + 1) % self._num_slots
                    slot = cand
                    slot_idx = cand_idx
                    break
        if slot is None:
            # All pooled slots are held by concurrent producers; isolate with a one-shot slot.
            slot = self._new_slot()
            slot.in_use = True
        handle = _DSAStagingCheckout(slot)
        body_exc: Optional[BaseException] = None
        try:
            slot.wait_if_used()
            yield handle
        except BaseException as exc:
            body_exc = exc
            raise
        finally:
            orphan = False
            fence_exc: Optional[BaseException] = None
            if handle.submitted:
                if slot.event is not None:
                    try:
                        slot.event.record(torch.cuda.current_stream(device))
                        slot.used = True
                    except BaseException as exc:
                        # DMA completion is unknown; do not recycle or drop these buffers.
                        orphan = True
                        fence_exc = exc
                elif body_exc is not None:
                    orphan = True
            with self._lock:
                if orphan:
                    self._orphaned_buffers.append((slot.bt, slot.ix))
                if slot_idx >= 0:
                    if orphan and self.slots[slot_idx] is slot:
                        self.slots[slot_idx] = self._new_slot()
                    else:
                        slot.in_use = False
                elif handle.submitted and not orphan and slot.event is not None:
                    # Keep one-shot pinned buffers alive until their DMA event completes.
                    slot.in_use = False
                    self._retired_oneshot_slots.append(slot)
            if fence_exc is not None and body_exc is None:
                raise fence_exc

    def allocated_bytes(self) -> int:
        total = 0
        with self._lock:
            self._prune_retired_oneshot_slots_locked()
            for s in (*self.slots, *self._retired_oneshot_slots):
                if s.bt is not None:
                    total += s.bt.numel() * s.bt.element_size()
                if s.ix is not None:
                    total += s.ix.numel() * s.ix.element_size()
        return total

    def pinned_bytes(self) -> int:
        total = 0
        with self._lock:
            self._prune_retired_oneshot_slots_locked()
            for s in (*self.slots, *self._retired_oneshot_slots):
                if s.bt is not None and s.bt.is_pinned():
                    total += s.bt.numel() * s.bt.element_size()
                if s.ix is not None and s.ix.is_pinned():
                    total += s.ix.numel() * s.ix.element_size()
        return total

    def clear(self) -> None:
        with self._lock:
            for idx, s in enumerate(self.slots):
                if s.in_use:
                    self.slots[idx] = self._new_slot()
                    continue
                if s.used and s.event is not None and not sys.is_finalizing():
                    try:
                        if not s.event.query():
                            s.event.synchronize()
                    except RuntimeError:
                        pass
                s.bt = None
                s.ix = None
                s.used = False
            for s in self._retired_oneshot_slots:
                if s.used and s.event is not None and not sys.is_finalizing():
                    try:
                        if not s.event.query():
                            s.event.synchronize()
                    except RuntimeError:
                        pass
                s.bt = None
                s.ix = None
                s.used = False
            self._retired_oneshot_slots.clear()
            self.next_idx = 0


class _DSACopyState:
    """Owner-bound copy cache and clamp watermark state for DSA staged uploads.

    Attached lazily to ``cuda_graph_buffers`` (when pooled) or to ``DSAtrtllmAttentionMetadata``
    (when unpooled) only on steps where a DSA ``CopySite`` merges into an open pack.
    """

    def __init__(self) -> None:
        self.copies = SharedStorageCopyCache()
        # (storage_ptr, dtype) -> clamped prefix byte length starting at storage offset 0.
        self._clamped_prefixes: dict[tuple[int, torch.dtype], int] = {}

    @staticmethod
    def _dense_prefix_key(buf: torch.Tensor) -> Optional[tuple[tuple[int, torch.dtype], int]]:
        if not buf.is_contiguous() or buf.storage_offset() != 0:
            return None
        return (
            (buf.untyped_storage().data_ptr(), buf.dtype),
            buf.numel() * buf.element_size(),
        )

    def clamp_once(self, buf: torch.Tensor) -> None:
        """Clamp ``buf`` non-negative, skipping already-clamped dense storage prefixes."""
        prefix = self._dense_prefix_key(buf)
        if prefix is None:
            buf.clamp_(min=0)
            return
        key, end_bytes = prefix
        if self._clamped_prefixes.get(key, 0) < end_bytes:
            buf.clamp_(min=0)
            self._clamped_prefixes[key] = end_bytes

    def record_clamped(self, buf: torch.Tensor) -> None:
        """Record that ``buf`` was just clamped non-negative."""
        prefix = self._dense_prefix_key(buf)
        if prefix is None:
            return
        key, end_bytes = prefix
        if self._clamped_prefixes.get(key, 0) < end_bytes:
            self._clamped_prefixes[key] = end_bytes

    def clear_clamped(self, buf: torch.Tensor) -> None:
        """Clear clamp marks for ``buf``'s backing storage."""
        storage_ptr = buf.untyped_storage().data_ptr()
        for key in [k for k in self._clamped_prefixes if k[0] == storage_ptr]:
            self._clamped_prefixes.pop(key, None)

    def unclamp_callback(self, buf: torch.Tensor) -> Callable[[], None]:
        """Return a zero-tensor callback clearing clamp marks for ``buf``'s backing storage."""
        clamped_prefixes = self._clamped_prefixes
        storage_ptr = buf.untyped_storage().data_ptr()

        def _clear() -> None:
            for key in [k for k in clamped_prefixes if k[0] == storage_ptr]:
                clamped_prefixes.pop(key, None)

        return _clear

    def forget_storages(self, storage_ptrs: Optional[set[int]]) -> None:
        """Release cached copy records and clamp marks for freed pool storages."""
        self.copies.forget_storages(storage_ptrs)
        if storage_ptrs is None:
            self._clamped_prefixes.clear()
            return
        for key in [k for k in self._clamped_prefixes if k[0] in storage_ptrs]:
            self._clamped_prefixes.pop(key, None)

    def clear(self) -> None:
        self.copies.clear()
        self._clamped_prefixes.clear()


if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm._torch.speculative.spec_tree_manager import SpecTreeManager

    from ..offload import SparseOffloadCacheMixin
    from .backend import _PageIndexProvider

    class _IndexerFormat(Protocol):
        index_head_dim: int
        use_fp4: bool

    class _IndexerPages(Protocol):
        indexer_k_cache_page_scale: int

        def get_pool_block_indices(
            self,
            num_seqs: int,
            *,
            request_ids: Optional[List[int]],
            num_contexts: int,
            beam_width: int,
            max_blocks: Optional[int] = None,
        ) -> torch.Tensor: ...


@functools.lru_cache(maxsize=1)
def _fused_dsa_meta_enabled() -> bool:
    """Read the fused-DSA-metadata env gate (once, process-constant).

    Enabled by default. Set ``TRTLLM_DISABLE_FUSED_DSA_METADATA`` to any value
    other than "0" to keep the eager slot-mapping + gen-indptr chain instead of
    the fused Triton launch in kernels.py.

    Cached so the gate is fixed for the whole process: a mid-run flip would
    otherwise let the first fused launch happen inside CUDA-graph capture,
    voiding the "pre-compiled at warmup" capture-safety guarantee.
    """
    return os.environ.get("TRTLLM_DISABLE_FUSED_DSA_METADATA", "0") == "0"


def build_req_idx_per_token(seq_lens: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Map each flattened-batch token to its request index."""
    cu_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
    token_idx = torch.arange(num_tokens, device=seq_lens.device, dtype=torch.int32)
    return torch.searchsorted(cu_seq_lens, token_idx, right=True)


@dataclass(init=False)
class DSAtrtllmAttentionMetadata(TrtllmAttentionMetadata):
    """Attention metadata for DSA (Dense Sparse Attention) with indexer state."""

    if TYPE_CHECKING:
        _inline_scale_pool: tuple[int, torch.Tensor]
        _dsa_tables_byte_preserving: Optional[bool]
        _dsa_staging_rings: Optional[dict[tuple[int, torch.dtype, torch.dtype], _DSAStagingRing]]
        _dsa_preserving_storages: Optional[set[tuple[int, int]]]
        _dsa_private_storages: Optional[set[tuple[int, int]]]
        _dsa_copy_state: Optional[_DSACopyState]
        _dsa_table_pool: Optional[Buffers]
        _dsa_state_owner_id: Optional[int]
        _dsa_host_ix_ref: Optional[weakref.ref[torch.Tensor]]
        _dsa_host_ix_populated_rows: Optional[int]
        _dsa_writer_state: Optional[list]

    # Sparse attention redirects the selected rows of the mixed-precision high pool itself.
    mixed_precision_block_offsets_redirect: ClassVar[bool] = False
    # The ragged rows are sized with the expanded indexer buffers, built from
    # the device-window KV bound and refreshed between the indexer updates.
    uses_base_ragged_row_hooks: ClassVar[bool] = False
    # The DSA target validated for ragged verification is DeepSeek-V4, whose KV
    # compressor metadata helpers the engine compiles at warmup and requires.
    needs_ragged_compressor_warmup: ClassVar[bool] = True
    sparse_metadata_params: Optional[DSAMetadataParams] = None
    use_fp8_ds_mla: bool = field(default=False, init=False)
    # Store reference to indexer for preparation stage
    indexer: Optional["Indexer"] = None
    # Chunked prefill metadata for indexer (prefill-only, no CUDA graph needed)
    indexer_prefill_chunks: Optional[List[IndexerPrefillChunkMetadata]] = None
    # (local q_begin, local q_end, per-rank sizes) when indexer_prefill_chunks
    # cover only this TP rank's share of the context query tokens; the top-k
    # results are then all-gathered once after the chunks.
    indexer_prefill_q_split: Optional[Tuple[int, int, List[int]]] = None
    # Max chunk size for two-level chunking:
    # 1. Request-level: Pack multiple small requests into one chunk (up to indexer_max_chunk_size)
    # 2. Intra-request: Split large requests into Q-blocks when seq_len > max_chunk_size
    indexer_max_chunk_size: int
    # TopK for static token sparse attention
    num_sparse_topk: int
    # TopK for dynamic sparse MLA
    sparse_mla_topk: int
    radix_aux_indices: Optional[torch.Tensor] = field(default=None, init=False)
    radix_aux_logits: Optional[torch.Tensor] = field(default=None, init=False)
    # max number of draft tokens
    max_draft_tokens: int = 0
    # Indexer head dimension
    indexer_head_dim: int = 128
    # Elements per four-byte scale word, matching Indexer.prepare().
    indexer_quant_block_size: int = 128
    # Enable indexer skip for short sequences
    enable_indexer_skip: bool = False
    # Build the skip-indexer dense top-k table on the device instead of the host. A model
    # sets this on the metadata it is given; the default keeps the host build.
    dense_topk_on_device: bool = False
    shared_topk_indices: Optional[torch.Tensor] = None
    indexer_skip_topk: bool = False
    in_mtp_draft_loop: bool = False
    mtp_num_accepted: Optional[torch.Tensor] = None
    # Set by on_update_kv_lens(skip_indexer_schedule=True): the DeepGEMM MQA-logits schedule, the
    # 2D/expanded indexer KV lengths and the GVR row order were left untouched. Legal only if no
    # MQA-logits + TopK pass runs before the next full rebuild; the indexer asserts via this marker.
    indexer_schedule_stale: bool = False
    # Whether skip the indexer for context requests
    skip_indexer_for_ctx_reqs: bool = False
    # Whether skip the indexer for generation requests
    skip_indexer_for_gen_reqs: bool = False
    # Whether to use the expanded buffers for MTP support
    use_expanded_buffers_for_mtp: bool = False
    # Whether to reshape the DSL paged MQA logits Q tensor into a kernel-
    # supported `effective_next_n` via caller-side atom-split (FP4: {1,2,3};
    # FP8: {1,2,3,4}; see `_pick_dsl_expand`). Reuses
    # `kv_lens_expanded_cuda` / `block_table_expanded` /
    # `scheduler_metadata_buffer_expanded`; runtime mutually exclusive with
    # `use_expanded_buffers_for_mtp` (the latter requires `not _use_dsl`).
    expand_for_dsl: bool = False
    # Cached (expand_factor, atom) decision from the wave-aware picker. Set at
    # `prepare()` time and read by forward call sites — avoids re-running the
    # picker per call and guarantees prepare/forward use the SAME decision
    # (otherwise the populated buffers would mismatch the kernel reshape).
    dsl_expand_factor: int = 1
    dsl_atom: int = 1
    # In-kernel uneven split (``_pick_dsl_split``): atom count, the window it
    # was picked for, and the per-atom causal stagger on device. Its schedule
    # reuses ``kv_lens_expanded_cuda`` / ``scheduler_metadata_buffer_expanded``.
    dsl_kernel_atoms: int = 1
    dsl_kernel_next_n: int = 0
    dsl_atom_ctx_offsets: Optional[torch.Tensor] = None
    dsl_atom_ctx_offsets_key: Tuple[int, int] = (0, 0)
    # Compression ratio for KV tokens
    compress_ratios: List[int] = field(default_factory=lambda: [1])
    # Number of compressed KV tokens for context requests
    num_ctx_kv_tokens: int = 0
    gen_indexer_kv_lens_cuda_runtime: Optional[torch.Tensor] = None
    # Rebound by on_update_kv_lens(); the decode graph recomputes it.
    graph_temporary_attrs: ClassVar[FrozenSet[str]] = frozenset(
        {"gen_indexer_kv_lens_cuda_runtime"}
    )
    # Temporal-GVR prior state: allocated only when the two-level dispatch
    # selects the temporal engine (the self-sampling engine keeps no
    # cross-step state).
    needs_gvr_prior: bool = field(default=False, init=False)
    gvr_prior_indices: Optional[torch.Tensor] = field(default=None, init=False)
    # Per-executor zeroed scratch for adaptive-split self-sampling GVR (>256K).
    gvr_workspace: Optional[torch.Tensor] = field(default=None, init=False)
    # Query tokens per generation request for a uniform runtime tier. Zero
    # falls back to the static draft-token ceiling.
    runtime_tokens_per_gen_step: int = 0
    _preserve_ix_bt_shadow: bool = field(default=False, init=False)
    _dsa_defer_decode_outputs: bool = field(default=False, init=False, repr=False)
    supports_helix_deferred_decode_outputs: ClassVar[bool] = True

    @property
    def has_mixed_precision_high_rows(self) -> bool:
        """Whether this batch reads and writes the selected rows of a mixed-precision high layer
        through the high page table (the sparse backends' way; dense attention redirects block
        offsets instead)."""
        return self.mixed_precision_high_block_table is not None

    @property
    def gen_token_stride(self) -> int:
        stride = int(self.runtime_tokens_per_gen_step)
        return stride if stride > 0 else 1 + self.max_draft_tokens

    def update_indexer_kv_lens_2d(self, gen_kv_lens: torch.Tensor) -> torch.Tensor:
        """Fill and return the active query-width view of persistent storage."""
        width = min(self.gen_token_stride, self.kv_lens_cuda_2d.shape[1])
        context_lens = self.kv_lens_cuda_2d[: self.num_generations, :width]
        context_lens.copy_(gen_kv_lens.unsqueeze(-1).expand(-1, width))
        return context_lens

    def gen_token_repeat_list(self) -> List[int]:
        if not self.is_ragged_verify:
            return [self.gen_token_stride] * self.num_generations
        return list(self.ragged_verify_lens)

    def gen_token_repeats(self, device: Optional[torch.device] = None) -> torch.Tensor:
        return torch.tensor(self.gen_token_repeat_list(), dtype=torch.long, device=device)

    def expand_per_gen_token(self, values: torch.Tensor, dim: int = 0) -> Tuple[torch.Tensor, int]:
        """Repeat request values once per generation query token."""
        repeats = self.gen_token_repeat_list()
        num_tokens = sum(repeats)
        if not self.is_ragged_verify:
            return values.repeat_interleave(self.gen_token_stride, dim=dim), num_tokens
        if values.device == self.gen_token_repeats_cuda.device:
            repeats_dev = self.gen_token_repeats_cuda[: self.num_generations]
        else:
            repeats_dev = torch.tensor(repeats, dtype=torch.long, device=values.device)
        return (
            values.repeat_interleave(repeats_dev, dim=dim, output_size=num_tokens),
            num_tokens,
        )

    def __init__(self, *args, **kwargs):
        """Initialize DSA metadata with SM count and indexer chunk size."""
        sparse_attention_config = kwargs.pop("sparse_attention_config", None)
        if (
            kwargs.get("sparse_metadata_params") is None
            and sparse_attention_config is not None
            and hasattr(sparse_attention_config, "to_sparse_metadata_params")
        ):
            kwargs["sparse_metadata_params"] = sparse_attention_config.to_sparse_metadata_params()
        self.num_sms = tensorrt_llm.deep_gemm.get_num_sms()
        # Cached step-invariant values for transform_local_topk_and_prepare_pool_view.
        # These are recomputed once per step in _ensure_pool_view_cached() and
        # reused across all layers to avoid redundant Python/CUDA overhead.
        # Initialized here as plain instance attributes (not class-level
        # annotations) to stay invisible to dataclass/torch.compile introspection.
        self._pool_cache_valid = False
        self._cached_pool_key = None
        self._cached_pool_view = None
        self._cached_num_pool_tokens = 0
        self._cached_tokens_per_block = 0
        self._cached_block_table_ctx = None
        self._cached_block_table_gen = None
        self._cached_req_idx_ctx = None
        self._cached_req_idx_gen = None
        self._floodgate_step = None
        self._floodgate_scalars = None
        # Cross-layer fan-out of the DSA index remap (TRTLLM_DISABLE_DSA_GROUP_REMAP).
        # `_group_remap_struct` is the (static) full+shared indexer
        # group layout; `_group_remap_batched` holds the current forward's
        # per-group batched remap output (leader writes, shared members read).
        self._group_remap_struct = None
        self._group_remap_struct_kv_id = 0
        self._group_remap_batched = {}
        self._skipped_topk_groups: dict[int, int] = {}  # leader -> exclusive end layer
        self.num_ctx_mla_kv_tokens = 0
        self.nvfp4_mla_context_fp8_scratch = None
        self._radix_rows_per_sequence = 1
        self._dsa_defer_decode_outputs = False
        super().__init__(*args, **kwargs)
        sparse_metadata_params = self.sparse_metadata_params
        if not isinstance(sparse_metadata_params, DSAMetadataParams):
            raise ValueError("DSA sparse attention metadata params are not set")
        self.indexer_max_chunk_size = sparse_metadata_params.indexer_max_chunk_size

    @property
    def use_cute_dsl_paged_mqa_logits(self) -> bool:
        """The Indexer's decision: the config flag gated on SM100 and cutlass-dsl."""
        return use_cute_dsl_paged_mqa_logits(
            self.sparse_metadata_params.use_cute_dsl_paged_mqa_logits
        )

    def __post_init__(self):
        """Allocate indexer K-cache buffers and heuristic TopK metadata."""
        super().__post_init__()
        if not is_dsa_cache_manager(self.kv_cache_manager):
            has_deepseek_v4_cache_interface = all(
                hasattr(self.kv_cache_manager, attr)
                for attr in ("compressed_block_sizes", "get_cache_indices")
            )
            assert has_deepseek_v4_cache_interface, (
                "DSAtrtllmAttentionMetadata requires DSACacheManager-compatible "
                f"cache manager, got {type(self.kv_cache_manager)}"
            )
        self.use_fp8_ds_mla = getattr(self.kv_cache_manager, "use_fp8_ds_mla", False)

        sparse_metadata_params = self.sparse_metadata_params
        if not isinstance(sparse_metadata_params, DSAMetadataParams):
            raise ValueError("DSA sparse attention metadata params are not set")
        self.num_sparse_topk = sparse_metadata_params.max_sparse_topk
        self.sparse_mla_topk = self.num_sparse_topk
        self.indexer_head_dim = sparse_metadata_params.index_head_dim
        self.indexer_quant_block_size = 128
        self.enable_indexer_skip = sparse_metadata_params.enable_indexer_skip
        self.use_cute_dsl_topk = (
            sparse_metadata_params.use_cute_dsl_topk and IS_CUTLASS_DSL_AVAILABLE
        )
        self.enable_gvr_topk = (
            sparse_metadata_params.enable_heuristic_topk and get_sm_version() >= 100
        )
        self.kv_lens_row_reorder = None
        capture_graph = self.is_cuda_graph
        # Plain DSA has no compression and uses the default [1]. DeepSeek-V4's
        # metadata params carry the model-specific compression ratios.
        self.compress_ratios = getattr(sparse_metadata_params, "compress_ratios", [1])

        # Effective tokens-per-block for the indexer k-cache slot mapping.
        # DeepSeek-V4's indexer cache uses layer-dependent compressed block sizes
        # (tokens_per_block // compress_ratio), so slot mappings must be built
        # against that stride — not kv_cache_manager.tokens_per_block directly.
        tpb = self.kv_cache_manager.tokens_per_block
        self._indexer_compress_ratio = _select_indexer_compress_ratio(self.compress_ratios)
        if hasattr(self.kv_cache_manager, "compressed_block_sizes"):
            tpb = tpb // _effective_compress_ratio_divisor(self._indexer_compress_ratio)
        self._tokens_per_block = tpb
        # Mirror the indexer's two-level GVR decision. The representative
        # compress ratio matches every live indexer: the DeepSeek-V4 backend
        # only builds indexers on cr=4 layers and plain DSA uses cr=1.
        self.use_self_sampling_topk = use_self_sampling_gvr(
            enable_heuristic_topk=self.enable_gvr_topk,
            use_self_sampling_topk=sparse_metadata_params.use_self_sampling_topk,
            index_topk=self.num_sparse_topk,
            compress_ratio=self._indexer_compress_ratio,
            is_cute_dsl_available=IS_CUTLASS_DSL_AVAILABLE,
            sm_version=get_sm_version(),
        )
        self.needs_gvr_prior = (
            self.enable_gvr_topk
            and IS_CUTLASS_DSL_AVAILABLE
            and get_sm_version() in (100, 103)
            and not self.use_self_sampling_topk
        )

        if self.use_self_sampling_topk and not capture_graph and self.gvr_workspace is None:
            from tensorrt_llm._torch.kernels.blackwell.top_k import (
                gvr_topk_decode_self_sampling_host as ss_host,
            )

            # Graph metadata inherits this tensor by shallow copy. Other executors
            # need separate split counters, even on the same device.
            if self.get_indexer_max_seq_len() > ss_host._ADAPTIVE_SPLIT_MIN_N:
                self.gvr_workspace = torch.zeros(
                    ss_host.WS_BYTES // 4, dtype=torch.int32, device="cuda"
                )

        self.create_buffers_for_mla_rope_append(capture_graph=capture_graph)
        self.create_buffers_for_indexer(capture_graph=capture_graph)
        self._create_nvfp4_mla_generation_buffers(capture_graph=capture_graph)
        self._init_dsa_sparse_offload_state()

    def _offloads_dsa_latent(self) -> bool:
        """Whether attention reads a DSA cache manager's MLA latent through the offload arena."""
        return self.sparse_metadata_params.enable_kv_cache_offload and is_dsa_cache_manager(
            self.kv_cache_manager
        )

    def _init_dsa_sparse_offload_state(self) -> None:
        """Validate the fixed offload configuration and allocate its persistent state.

        Besides the shared offload state, the MLA latent writer gets a one-token
        page table [1, B, 2, Q] and per-token write slots [B * Q]: the writer stores
        each request's new latent row at its arena write row through them. An
        NVFP4 latent is dequantized for attention into the state's FP8 scratch.
        """
        self.sparse_offload_state: Optional[SparseOffloadState] = None
        self.sparse_latent_block_offsets: Optional[torch.Tensor] = None
        self.sparse_latent_write_slots: Optional[torch.Tensor] = None
        self.sparse_offload_attn_indices: Optional[torch.Tensor] = None
        self.sparse_offload_stream: Optional[torch.cuda.Stream] = None
        self.sparse_offload_write_pending: Optional[int] = None
        self.sparse_offload_fetch_pending: Optional[int] = None
        self.sparse_offload_next_shared_layer: dict[int, int] = {}
        if not self._offloads_dsa_latent():
            return
        if self.enable_ragged_verification:
            raise NotImplementedError(
                "DSA KV cache offload does not support ragged speculative verification"
            )
        self.sparse_offload_stream = torch.cuda.Stream()
        self.sparse_offload_start_event = torch.cuda.Event()
        self.sparse_offload_write_event = torch.cuda.Event()
        self.sparse_offload_fetch_event = torch.cuda.Event()
        manager: "DSACacheManagerV2" = self.kv_cache_manager
        # The DSA writer and merge address every query token of a request, so
        # one-model MTP can verify and draft over offloaded history.
        layers = get_sparse_offload_metadata_layers(self)
        local_layers = manager.pp_layers
        indexer_mask = manager.indexer_k_cache_local_layer_mask
        self.sparse_offload_next_shared_layer = {
            previous: following
            for previous, following, has_indexer in zip(
                local_layers, local_layers[1:], indexer_mask[1:]
            )
            if not has_indexer and previous in layers and following in layers
        }
        batch = manager.max_batch_size
        init_config = manager.impl.init_config
        # Query tokens a request feeds one forward: the sampled token and its drafts.
        queries = init_config.sparse_queries_per_request

        def allocate(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return self.get_empty(
                self.cuda_graph_buffers,
                shape,
                dtype=dtype,
                cache_name=f"dsa_sparse_offload_{name}",
                capture_graph=self.is_cuda_graph,
            )

        # Native fetch always processes every Batch row, including for smaller
        # graph profiles. Its selection width is fixed by the layer's sparse_cache.
        self.sparse_offload_state = manager.allocate_sparse_offload_state(
            allocate,
            layers,
            self.sparse_mla_topk,
        )
        # The latent writer addresses each request through one-token pages, one per
        # query token, each holding the arena row of the unit that token completes.
        self.sparse_latent_block_offsets = allocate(
            "latent_block_offsets", (1, batch, 2, queries), torch.int32
        )
        self.sparse_latent_block_offsets.fill_(-1)
        self.sparse_latent_write_slots = allocate(
            "latent_write_slots", (batch * queries,), torch.int32
        )
        self.sparse_latent_write_slots.fill_(-1)
        self.sparse_offload_attn_indices = allocate(
            "attn_indices", (batch * queries, self.sparse_mla_topk), torch.int32
        )

    def _validate_dsa_sparse_offload_batch(self) -> None:
        """Reject batches offload cannot run, on the host before any model writes.

        An offloading worker only decodes. A request feeds a forward one query
        token, or with speculative decoding its sampled token and drafts, at most
        ``state.queries_per_request`` of them.
        """
        state = self.sparse_offload_state
        assert state is not None
        state.prepared = False
        validate_sparse_offload_batch(
            self.num_contexts,
            self.seq_lens,
            self.seq_lens_kv,
            queries_per_request=state.queries_per_request,
        )

    def _has_mixed_precision_staging(self) -> bool:
        # No staging: attention reads the gather's FP8 scratch.
        return False

    @contextmanager
    def defer_cuda_graph_decode_outputs(self):
        """Engine-only scope for pure-decode CUDA graph preparation.

        Allows ``Indexer.prepare_scheduler_metadata`` to defer schedule builds to
        ``on_update_kv_lens`` during graph replay. Direct ``prepare`` callers stay eager.
        """
        previous = self._dsa_defer_decode_outputs
        self._dsa_defer_decode_outputs = True
        try:
            yield
        finally:
            self._dsa_defer_decode_outputs = previous

    def _defers_scheduler_metadata_to_refresh(self) -> bool:
        """Whether ``Indexer.prepare_scheduler_metadata`` may defer DeepGEMM schedules to
        ``on_update_kv_lens`` while staged ``kv_lens`` uploads remain in an open pack.

        Requires the runner's ``defer_cuda_graph_decode_outputs`` scope and
        ``_indexer_compress_ratio <= 1`` so ``get_indexer_kv_lens`` reads no staged
        device lengths before the pack flushes.
        """
        return (
            self._dsa_defer_decode_outputs
            and self.is_cuda_graph
            and self.num_contexts == 0
            and not self.is_ragged_verify
            and self._indexer_compress_ratio <= 1
            and (not self.enable_helix or self._helix_spec_tokens_valid)
        )

    def _owns_local_state(self) -> bool:
        """Return True unless local DSA bookkeeping was shallow-copied from another instance."""
        owner_id = getattr(self, "_dsa_state_owner_id", None)
        return owner_id is None or owner_id == id(self)

    def _detach_inherited_local_state(self) -> None:
        """Break shared references to local DSA bookkeeping inherited via shallow copy."""
        if not self._owns_local_state():
            self._dsa_copy_state = None
            self._dsa_staging_rings = None
            self._dsa_preserving_storages = None
            self._dsa_private_storages = None
            self._dsa_table_pool = None
            self._dsa_host_ix_ref = None
            self._dsa_host_ix_populated_rows = None
            self._dsa_writer_state = None
        self._dsa_state_owner_id = id(self)

    def _get_local_host_ix_populated_rows(self, host_ix: torch.Tensor) -> Optional[int]:
        if not self._owns_local_state():
            return None
        ref = getattr(self, "_dsa_host_ix_ref", None)
        if ref is None or ref() is not host_ix:
            return None
        return getattr(self, "_dsa_host_ix_populated_rows", None)

    def _set_local_host_ix_populated_rows(self, host_ix: torch.Tensor, rows: int) -> None:
        self._detach_inherited_local_state()
        self._dsa_host_ix_ref = weakref.ref(host_ix)
        self._dsa_host_ix_populated_rows = rows

    def _mark_local_host_ix_extent_unknown(
        self,
        *,
        written_tensors: Optional[tuple[Optional[torch.Tensor], ...]] = None,
    ) -> None:
        if not self._owns_local_state():
            self._detach_inherited_local_state()
            return
        if written_tensors is None:
            self._dsa_host_ix_populated_rows = None
            return
        ref = getattr(self, "_dsa_host_ix_ref", None)
        tracked = ref() if ref is not None else None
        if tracked is None:
            self._dsa_host_ix_populated_rows = None
            return
        if any(_tensors_overlap_bytes(tracked, tensor) for tensor in written_tensors):
            self._dsa_host_ix_populated_rows = None

    def _get_copy_state(
        self, *, create: bool = False, owner: Optional[object] = None
    ) -> Optional[_DSACopyState]:
        if owner is None:
            owner = self.cuda_graph_buffers if self.cuda_graph_buffers is not None else self
        if owner is self and not self._owns_local_state():
            if not create:
                return None
            self._detach_inherited_local_state()
        state: Optional[_DSACopyState] = getattr(owner, "_dsa_copy_state", None)
        if state is None and create:
            state = _DSACopyState()
            setattr(owner, "_dsa_copy_state", state)
            if owner is self:
                self._dsa_state_owner_id = id(self)
            register_hook = getattr(owner, "register_release_hook", None)
            if callable(register_hook):
                register_hook(state.forget_storages)
        return state

    def _get_dsa_page_table_pool(self) -> tuple[Optional[Buffers], bool]:
        """Return ``(pool, is_private_pool)`` for ``block_table`` and indexer offsets.

        When ``cuda_graph_buffers`` is the process-global ``get_memory_buffers()``:
        - with a per-runner ``forward_scratch_buffers`` pool, return a runner-owned
          sibling ``Buffers`` pool tied to its release lifecycle;
        - without one, return ``(None, True)`` so tables stay metadata-owned instead
          of aliasing the global pool.
        """
        cg_pool = self.cuda_graph_buffers
        if cg_pool is None:
            return (None, True)
        if cg_pool is not get_memory_buffers():
            return (cg_pool, False)
        scratch = getattr(self, "forward_scratch_buffers", None)
        if isinstance(scratch, Buffers):
            runner_pool: Optional[Buffers] = getattr(scratch, "_dsa_page_table_buffers", None)
            if runner_pool is None:
                runner_pool = Buffers()
                claim_buffer_pool(runner_pool)
                setattr(scratch, "_dsa_page_table_buffers", runner_pool)
                scratch.register_release_hook(
                    lambda ptrs, p=runner_pool: p.clear_all() if ptrs is None else None
                )
            return (runner_pool, True)
        return (None, True)

    @classmethod
    def _ensure_owner_release_hook(cls, owner: object) -> None:
        if getattr(owner, "_dsa_release_hook_registered", False):
            return
        register_hook = getattr(owner, "register_release_hook", None)
        if not callable(register_hook):
            return
        owner_ref = weakref.ref(owner)
        owner_id = id(owner)

        def _on_release(storage_ptrs: Optional[set[int]]) -> None:
            obj = owner_ref()
            if obj is not None:
                cls._on_owner_storages_released(obj, storage_ptrs)
            elif storage_ptrs is None:
                cls._invalidate_shadows_for_owner(owner_id)
            else:
                cls._invalidate_shadows_for_storages(storage_ptrs)

        register_hook(_on_release)
        setattr(owner, "_dsa_release_hook_registered", True)

    def _record_table_storage(
        self,
        owner: object,
        buf: torch.Tensor,
        *,
        existing_ptrs: Optional[set[int]] = None,
        byte_preserving: bool,
        private: bool,
    ) -> None:
        storage = buf.untyped_storage()
        key = (int(storage.data_ptr()), int(storage.nbytes()))
        is_fresh = existing_ptrs is None or key[0] not in existing_ptrs
        if owner is self:
            self._detach_inherited_local_state()
        if byte_preserving:
            preserving: Optional[set[tuple[int, int]]] = getattr(
                owner, "_dsa_preserving_storages", None
            )
            if preserving is None:
                preserving = set()
                setattr(owner, "_dsa_preserving_storages", preserving)
            if is_fresh or key in preserving:
                preserving.add(key)
        if private:
            priv: Optional[set[tuple[int, int]]] = getattr(owner, "_dsa_private_storages", None)
            if priv is None:
                priv = set()
                setattr(owner, "_dsa_private_storages", priv)
            if is_fresh or key in priv:
                priv.add(key)
        if byte_preserving or private:
            self._ensure_owner_release_hook(owner)

    def forget_copy_records(self) -> None:
        """Drop host-side upload records pinning this metadata's retired graph buffers."""
        owns_local = self._owns_local_state()
        table_pool = getattr(self, "_dsa_table_pool", None) if owns_local else None
        views = [
            buf
            for buf in (
                getattr(self, "block_table", None),
                getattr(self, "indexer_k_cache_block_offsets", None),
                getattr(self, "block_table_expanded", None),
                getattr(self, "draft_block_table", None),
                getattr(self, "draft_indexer_k_cache_block_offsets", None),
                getattr(self, "draft_block_table_expanded", None),
            )
            if buf is not None
        ]
        storage_ptrs = {int(v.untyped_storage().data_ptr()) for v in views}
        seen_owners: set[int] = set()
        writer_candidates: list[object] = []
        for candidate in (
            table_pool,
            getattr(self, "cuda_graph_buffers", None),
        ):
            if candidate is None or id(candidate) in seen_owners:
                continue
            seen_owners.add(id(candidate))
            writer_candidates.append(candidate)
            pool_state: Optional[_DSACopyState] = getattr(candidate, "_dsa_copy_state", None)
            if pool_state is not None:
                pool_state.copies.forget_tensors(views)
                for v in views:
                    pool_state.clear_clamped(v)
        if owns_local:
            if id(self) not in seen_owners:
                writer_candidates.append(self)
            local_state: Optional[_DSACopyState] = getattr(self, "_dsa_copy_state", None)
            if local_state is not None:
                local_state.clear()
                delattr(self, "_dsa_copy_state")
            local_rings: Optional[dict] = getattr(self, "_dsa_staging_rings", None)
            if local_rings:
                for ring in local_rings.values():
                    ring.clear()
                local_rings.clear()
            self._dsa_host_ix_populated_rows = None
        else:
            # Shallow clone: detach inherited references without clearing the parent's state.
            self._detach_inherited_local_state()
        if (
            owns_local
            or table_pool is not None
            or getattr(self, "cuda_graph_buffers", None) is not None
        ):
            self._invalidate_shadows_for_storages(storage_ptrs)
            for candidate in writer_candidates:
                self._queue_forget_writer_for_owner(candidate, storage_ptrs)

    def _copy_clamped_rows(
        self,
        site: CopySite,
        dst_buf: torch.Tensor,
        src_rows: torch.Tensor,
        num_rows: int,
        *,
        force: bool = False,
        owner: Optional[object] = None,
    ) -> None:
        """Upload ``src_rows`` into ``dst_buf[:num_rows]`` and keep ``dst_buf >= 0``.

        When ``site`` merges into an open pack, clamp the device buffer once and clamp staged
        host rows thereafter. No device ``clamp_`` runs between staging and flush.
        """
        if device_copy.merges_now(site):
            clamped = src_rows.clamp(min=0)
            state = self._get_copy_state(create=True, owner=owner)
            assert state is not None
            if force:
                state.clear_clamped(dst_buf)
            state.clamp_once(dst_buf)
            on_drop = state.unclamp_callback(dst_buf) if device_copy.CHECK_MODE else None
            if site is CopySite.DSA_INDEXER_BLOCK_OFFSETS:
                # DeviceCopyBuffer owns its pinned snapshot on eager fallback, so keep
                # host rows pageable on unchanged and changed_span decode steps.
                state.copies.update(
                    dst_buf,
                    site,
                    clamped,
                    view=dst_buf[:num_rows],
                    changed_span=True,
                    pin_memory=prefer_pinned(),
                    force=force,
                    on_drop=on_drop,
                )
            else:
                device_copy.copy(site, dst_buf[:num_rows], clamped, on_drop=on_drop)
        else:
            state = self._get_copy_state(create=False, owner=owner)
            if state is not None and site is CopySite.DSA_INDEXER_BLOCK_OFFSETS:
                state.copies.invalidate(dst_buf)
            device_copy.copy(site, dst_buf[:num_rows], src_rows)
            dst_buf.clamp_(min=0)
            if state is not None:
                state.record_clamped(dst_buf)

    def prepare(self):
        self._validate_ragged_verification()
        if self.sparse_offload_state is not None:
            self._validate_dsa_sparse_offload_batch()
            manager: "SparseOffloadCacheMixin" = self.kv_cache_manager
            manager.prepare_sparse_batch(self.request_ids)
        super().prepare()
        self._invalidate_pool_view_cache()

        # Get kv lengths
        assert self.kv_cache_params.use_cache is True, "DSA requires use_cache to be True"
        cached_token_lens = torch.tensor(
            self.kv_cache_params.num_cached_tokens_per_seq,
            dtype=torch.int,
            device="cpu",
        )
        if self.enable_helix:
            # For Helix CP, inactive ranks only attend to previously cached
            # tokens (no new token appended), while active ranks add new tokens.
            # This mirrors the kv_lens logic in TrtllmAttentionMetadata.prepare().
            active_rank = ~self.helix_is_inactive_rank_cpu[: self.num_seqs]
            kv_lens = cached_token_lens.clone()
            kv_lens[active_rank] += self.seq_lens_kv[active_rank]
        else:
            kv_lens = cached_token_lens + self.seq_lens_kv

        kv_lens = self._prepare_device_window_kv_lens(kv_lens)

        # For mla_rope_append_paged_kv_assign_q
        self.prepare_for_mla_rope_append(cached_token_lens, kv_lens)

        # Prepare to support skip indexer
        self.prepare_for_skip_indexer(kv_lens)

        # For indices conversion
        self.prepare_for_indices_conversion()

        # For indexer k cache
        self.prepare_for_indexer_k_cache()

        # For spec decode
        self.prepare_for_spec_decode(kv_lens)

        # Prepare metadata for indexer
        Indexer.prepare(metadata=self)

        if self.sparse_offload_state is not None:
            manager = self.kv_cache_manager
            manager.prepare_sparse_offload(
                self.sparse_offload_state, self.request_ids, beam_width=self.beam_width
            )

    @property
    def _max_verify_window(self) -> int:
        """The anchor and every draft of the current draft length, which a runtime
        tier may keep below the sizing cap."""
        return 1 + self.max_draft_tokens

    def prepare_for_draft_forward(self) -> dict | None:
        """Select native DSA indexer metadata for a draft forward."""
        # DeepSeek-V4 metadata inherits DSA metadata, but its cache manager uses a
        # different dual-pool layout. Only native DSA cache managers use the DSA
        # draft-replay buffers below.
        if not is_dsa_cache_manager(self.kv_cache_manager):
            return None

        saved_state = {
            "host_indexer_k_cache_block_offsets": self.host_indexer_k_cache_block_offsets,
            "indexer_k_cache_block_offsets": self.indexer_k_cache_block_offsets,
            "host_slot_mapping_fp8": self.host_slot_mapping_fp8,
            "host_slot_mapping_scale": self.host_slot_mapping_scale,
            "slot_mapping_fp8": self.slot_mapping_fp8,
            "slot_mapping_scale": self.slot_mapping_scale,
            "block_table": self.block_table,
            "block_table_expanded": self.block_table_expanded,
        }
        # The cached-KV feature owns these references even when an optimized
        # path aliases them to slot_mapping_*. With the feature disabled, the
        # aliases are lazy and may not exist on the first generation replay.
        if self.enable_context_mla_with_cached_kv:
            saved_state.update(
                {
                    "slot_mapping_fp8_fullkv": self.slot_mapping_fp8_fullkv,
                    "slot_mapping_scale_fullkv": self.slot_mapping_scale_fullkv,
                }
            )

        # Rebind to the draft manager's dedicated buffers instead of
        # overwriting the target tensors in place. Rebinding is invisible to
        # CUDA graph capture, so the target and draft segments of the graph
        # bake distinct addresses (like draft_kv_cache_block_offsets) and no
        # graph-recorded copy from a transient host buffer is needed.
        try:
            self.swap_for_draft(
                "host_indexer_k_cache_block_offsets", self.host_draft_indexer_k_cache_block_offsets
            )
            self.swap_for_draft(
                "indexer_k_cache_block_offsets", self.draft_indexer_k_cache_block_offsets
            )
            self.swap_for_draft("host_slot_mapping_fp8", self.host_draft_slot_mapping_fp8)
            self.swap_for_draft("slot_mapping_fp8", self.draft_slot_mapping_fp8)
            self.swap_for_draft("host_slot_mapping_scale", self.host_draft_slot_mapping_scale)
            self.swap_for_draft("slot_mapping_scale", self.draft_slot_mapping_scale)
            self.swap_for_draft("block_table", self.draft_block_table)
            self.swap_for_draft("block_table_expanded", self.draft_block_table_expanded)
            # recompute_context_kv_gather_mappings() rebinds the aliases below.
            self.record_draft_swap("slot_mapping_fp8_fullkv")
            self.record_draft_swap("slot_mapping_scale_fullkv")
            self._invalidate_pool_view_cache()

            # Recording a capture executes no kernels, so the draft mappings only
            # need refreshing when the transfers actually run: eager forwards
            # (warmup) and the pre-replay call from model_engine. The per-step
            # advance inside the captured graph re-derives slot mappings on
            # device from the rebound block-offset buffer.
            # kv_cache_manager was already swapped to the draft manager above.
            # Outside capture, snapshot the three reusable host_draft_* workspaces
            # and the freshly built expanded_blocks tensor via
            # device_copy.copy(..., snapshot=device_copy.snapshot_host) so
            # overlapping iterations cannot overwrite queued H2D DMA sources.
            indexer_params = None
            if not torch.cuda.is_current_stream_capturing():
                indexer_params = Indexer.build_indexer_params(self)
                self._snapshot_draft_host_copies = True
                try:
                    self._mark_local_host_ix_extent_unknown(
                        written_tensors=(
                            self.host_indexer_k_cache_block_offsets,
                            self.host_slot_mapping_fp8,
                            self.host_slot_mapping_scale,
                        )
                    )
                    self.prepare_for_indexer_k_cache()
                    self._refresh_expanded_block_table()
                    Indexer.recompute_slot_mappings(self, indexer_params=indexer_params)
                finally:
                    self._snapshot_draft_host_copies = False
            Indexer.recompute_context_kv_gather_mappings(self, indexer_params=indexer_params)
        except BaseException:
            # The caller installs draft-manager swaps before invoking this hook
            # and only enters its restore guard after we return. Roll back all
            # recorded bindings and invalidate layout state on failure.
            self.restore_draft_swaps()
            if self.enable_flash_mla:
                self._flash_mla_metadata_valid = False
            self.restore_after_draft_forward(saved_state)
            raise

        return saved_state

    def restore_after_draft_forward(self, saved_state: dict | None) -> None:
        """Restore native DSA indexer metadata after a draft forward."""
        if saved_state is None:
            return

        # restore_draft_swaps() has already rebound the swapped fields.
        self._invalidate_pool_view_cache()
        if "slot_mapping_fp8_fullkv" not in saved_state:
            # Without cached-KV context MLA the aliases track the target mappings.
            self.slot_mapping_fp8_fullkv = self.slot_mapping_fp8
            self.slot_mapping_scale_fullkv = self.slot_mapping_scale

    def get_indexer_kv_lens(self, kv_lens: torch.Tensor) -> torch.Tensor:
        if self._indexer_compress_ratio <= 1:
            return kv_lens
        return kv_lens // self._indexer_compress_ratio

    def get_indexer_max_seq_len(self) -> int:
        if self._indexer_compress_ratio <= 1:
            return self.kv_cache_manager.max_seq_len
        return max(1, self.kv_cache_manager.max_seq_len // self._indexer_compress_ratio)

    def warmup_cute_dsl_radix_topk(self, next_n: int) -> None:
        """Pre-compile CuTe DSL radix variants not covered by engine warmup."""
        sparse_params = self.sparse_metadata_params
        if not self.use_cute_dsl_topk or (
            sparse_params.enable_heuristic_topk and get_sm_version() >= 100
        ):
            return
        if self.kv_cache_manager is None:
            return
        top_k = self.sparse_mla_topk
        if not top_k:
            return
        if self._indexer_compress_ratio > 1 and next_n > 1:
            return
        try:
            from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
                warmup_cute_dsl_radix_topk_decode,
            )
        except ImportError:
            return

        warmup_cute_dsl_radix_topk_decode(
            top_k=int(top_k),
            num_cols=int(self.get_indexer_max_seq_len()),
            next_n=next_n,
            dtype=_INDEXER_LOGITS_DTYPE,
            num_sms=self.num_sms,
        )

    def warmup_selfsampling_topk(
        self, next_n: int, batch_sizes: Optional[List[int]] = None
    ) -> None:
        """Pre-compile the self-sampling GVR varlen engine during warmup.

        Mirrors ``warmup_cute_dsl_radix_topk``. The varlen launcher is keyed
        by the exact row count AND the logits row stride: rows cover the
        small eager batches plus every configured CUDA-graph batch size, and
        the stride mirrors what the active paged-MQA producer emits, so the
        warmed keys are the ones dispatch actually looks up. Batches outside
        this set still compile lazily on first touch. The helper enumerates
        one representative row per distinct engine compile key, so large
        batch lists warm in bounded time and memory. No-op unless the
        two-level dispatch (enable_heuristic_topk + use_self_sampling_topk)
        selects the self-sampling engine.
        """
        # same two-level dispatch and hardware gates as the indexer __init__:
        # never compile these kernels on unsupported stacks during warmup
        if not IS_CUTLASS_DSL_AVAILABLE or get_sm_version() not in (100, 103):
            return
        if not self.enable_gvr_topk or self.kv_cache_manager is None:
            return
        if not self.use_self_sampling_topk:
            return
        top_k = self.sparse_mla_topk
        if not top_k or int(top_k) not in (512, 1024, 2048):
            return
        cr = int(self._indexer_compress_ratio) if self._indexer_compress_ratio else 1
        if cr not in (1, 4):
            return
        try:
            from tensorrt_llm._torch.kernels.blackwell.top_k import (
                gvr_topk_decode_self_sampling_host as _ss_host,
            )
        except ImportError:
            return
        nn = int(next_n)
        # warm the small row counts eager mixed batches commonly produce;
        # larger eager row counts lazy-JIT on first touch, and CUDA-graph
        # geometries are covered through ``batch_sizes`` below
        eager_warm_rows = 32
        rows = set(range(nn, eager_warm_rows + 1, nn)) or {nn}
        for bs in batch_sizes or ():
            rows.add(int(bs) * nn)
        msl_c = int(self.get_indexer_max_seq_len())
        # Prefill leg first: the decode-stride guard below may return early for
        # an odd msl_c, but the DeepGEMM prefill stride is always 256-aligned.
        # forwarded only when enabled (keeps the default warmup calls unchanged)
        det_kw = (
            {"deterministic": True}
            if getattr(self.sparse_metadata_params, "gvr_deterministic_topk", False)
            else {}
        )
        try:
            _ss_host.warmup_prefill(int(top_k), max(msl_c, 32768), **det_kw)
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "self-sampling GVR prefill warmup ran out of memory; prefill "
                "engines will JIT-compile lazily on first touch instead."
            )
        if self.use_cute_dsl_paged_mqa_logits:
            # mirror the DSL paged-MQA arena stride (rows round up to 256
            # elements). A drift here only degrades warmup to unused keys —
            # dispatch still lazy-JITs the true key outside capture.
            row_stride = (msl_c + 255) // 256 * 256
        else:
            # DeepGEMM emits exact-width rows; a non-float4 width falls
            # through at the dispatch format gate, so there is nothing to warm
            row_stride = msl_c
            if row_stride % 4:
                return
        # The helper takes max_seq_len in KV-token space;
        # get_indexer_max_seq_len is compressed, so multiply it back as at
        # the dispatch seam.
        adaptive_kw = {"adaptive_split": True} if self.gvr_workspace is not None else {}
        try:
            _ss_host.warmup_varlen(
                int(top_k),
                msl_c * cr,
                compress_ratio=cr,
                next_n=int(next_n),
                num_rows_list=tuple(sorted(rows)),
                row_stride=row_stride,
                **det_kw,
                **adaptive_kw,
            )
            remap_bs = int(getattr(self.kv_cache_manager, "tokens_per_block", 0))
            if (
                remap_bs > 0
                and getattr(self, "shared_topk_indices", None) is None
                and not getattr(self, "enable_helix", False)
                and not getattr(self.sparse_metadata_params, "enable_kv_cache_offload", False)
            ):
                _ss_host.warmup_varlen(
                    int(top_k),
                    msl_c * cr,
                    compress_ratio=cr,
                    next_n=int(next_n),
                    num_rows_list=tuple(sorted(rows)),
                    row_stride=row_stride,
                    remap_block_size=remap_bs,
                    **det_kw,
                    **adaptive_kw,
                )
        except torch.cuda.OutOfMemoryError:
            # warmup is best-effort: the dispatch works without it (engines
            # JIT lazily outside capture), so do not fail engine init
            logger.warning(
                "self-sampling GVR warmup ran out of memory; varlen engines "
                "will JIT-compile lazily on first touch instead."
            )

    def on_update_kv_lens(self, skip_indexer_schedule: bool = False) -> None:
        # After changing the kv_lens/kv_lens_cuda, we may need to update other metadatas.
        # Especially for the changes in DecoderInputPreparer.preprocess_inputs().
        #
        # NOTE:
        # In overlap scheduler + speculative decoding, kv_lens_cuda can be corrected at runtime
        # (inside preprocess_inputs) to account for variable accepted tokens. The indexer
        # slot_mapping_* buffers also depend on these effective cached lengths. If we do not
        # refresh slot mappings here, indexer K-cache updates can be written with stale offsets.
        #
        # skip_indexer_schedule leaves the indexer's MQA-logits schedule as is; see
        # indexer_schedule_stale for what that covers and when it is legal.
        self.indexer_schedule_stale = skip_indexer_schedule

        super().on_update_kv_lens()

        # preprocess_inputs() also uses this as a general hook to "invalidate per-forward-pass
        # caches so they are recomputed (and captured) on every _forward_step". Invalidate the
        # pool_view cache here so it is recomputed on the next
        # transform_local_topk_and_prepare_pool_view() call.
        self._invalidate_pool_view_cache()

        # Default fused path: collapse the eager DSA decode-metadata chain
        # (req_idx_per_token + slot mappings + the two gen indptr cumsums) into
        # one fused Triton launch. Only for the pure-decode/generation step
        # (num_contexts == 0); see kernels.py and
        # _run_fused_dsa_decode_metadata().
        #
        # The fused kernel produces the five shared decode-metadata outputs but
        # NOT token_positions_cuda, which the eager slot block writes only when
        # use_fp8_ds_mla is set (consumed by the FlashInfer sparse-attention
        # paths for RoPE). Exclude that cache mode so the fused path never leaves
        # it stale; those configs keep the eager chain.
        fused_eligible = (
            _fused_dsa_meta_enabled()
            and self.kv_cache_manager is not None
            and self.num_tokens > 0
            and self.num_generations > 0
            and self.num_contexts == 0
            and not self.use_fp8_ds_mla
        )

        # The draft loop can rewrite seq_lens after prepare() built this map.
        if self.num_tokens > 0 and not fused_eligible:
            self.req_idx_per_token[: self.num_tokens] = build_req_idx_per_token(
                self.seq_lens_cuda[: self.num_seqs], self.num_tokens
            ).to(self.req_idx_per_token.dtype)

        # The overlap correction may have changed request KV lengths after
        # prepare(); rebuild each ragged row's causal extent on device.
        if self.enable_ragged_verification:
            self.refresh_ragged_row_kv_lens()
            self.refresh_token_major_gen_rows()

        # Uncached DSA prefill aliases these scatter maps as gather maps.
        if self.kv_cache_manager is not None and self.num_tokens > 0 and not fused_eligible:
            seq_lens = self.seq_lens_cuda[: self.num_seqs]
            # Runtime cached lengths after overlap/spec-dec correction.
            start_positions = self.kv_lens_cuda[: self.num_seqs] - seq_lens

            req_indices = self.req_idx_per_token[: self.num_tokens].to(dtype=torch.int64)
            seq_starts = torch.cumsum(seq_lens, dim=0, dtype=torch.int64) - seq_lens.to(torch.int64)
            token_offsets = (
                torch.arange(self.num_tokens, device=seq_lens.device, dtype=torch.int64)
                - seq_starts[req_indices]
            )

            global_positions = start_positions[req_indices] + token_offsets
            if self.use_fp8_ds_mla:
                self.token_positions_cuda[: self.num_tokens] = global_positions.to(torch.int32)
            # Honor MXFP4 indexer K cache layout (½ byte per value vs FP8's
            # 1 byte) when the cache manager exposes a use_fp4 flag.
            indexer: "_IndexerFormat" = self.kv_cache_manager
            index_head_dim = indexer.index_head_dim
            use_fp4 = getattr(indexer, "use_fp4", False)
            data_bytes_per_token = index_head_dim // 2 if use_fp4 else index_head_dim
            fp8_indices, scale_indices = _compute_slot_mappings(
                global_positions,
                self.indexer_k_cache_block_offsets,
                req_indices,
                index_head_dim,
                self._tokens_per_block,
                self.indexer_quant_block_size,
                data_bytes_per_token=data_bytes_per_token,
            )
            self.slot_mapping_fp8[: self.num_tokens] = fp8_indices
            self.slot_mapping_scale[: self.num_tokens] = scale_indices

        if self.num_generations > 0:
            if not fused_eligible:
                torch.cumsum(
                    self.kv_lens_cuda[
                        self.num_contexts : self.num_seqs
                    ],  # num_contexts should be 0
                    dim=0,
                    dtype=torch.int64,
                    out=self.gen_kv_indptr[1 : self.num_generations + 1],
                )
                torch.cumsum(
                    (
                        self.kv_lens_cuda[self.num_contexts : self.num_seqs]
                        - self.seq_lens_cuda[self.num_contexts : self.num_seqs]
                    ),
                    dim=0,
                    dtype=torch.int64,
                    out=self.gen_cached_token_indptr[1 : self.num_generations + 1],
                )
        if self.num_generations > 0 and not skip_indexer_schedule:
            self._rebuild_indexer_schedule()

        if fused_eligible:
            if not getattr(self, "_fused_dsa_meta_armed", False):
                logger.info(
                    "Fused DSA decode-metadata "
                    f"kernel armed (num_seqs={self.num_seqs}, "
                    f"num_tokens={self.num_tokens})."
                )
                self._fused_dsa_meta_armed = True
            self._run_fused_dsa_decode_metadata()

        if not skip_indexer_schedule:
            self._compute_kv_lens_row_reorder()
        self.prepare_dense_topk_indices(self.kv_lens_cuda, device=True)

    def _rebuild_indexer_schedule(self) -> None:
        """Rebuild what the indexer's MQA-logits + TopK pass reads from the gen KV lengths:
        the DeepGEMM schedule(s), the 2D/expanded indexer KV lengths and their runtime copy."""
        gen_kv_lens = self.kv_lens_cuda[self.num_contexts : self.num_seqs]
        gen_indexer_kv_lens = self.get_indexer_kv_lens(gen_kv_lens)
        self.gen_indexer_kv_lens_cuda_runtime = gen_indexer_kv_lens
        scheduler_context_lens = self.update_indexer_kv_lens_2d(gen_indexer_kv_lens)
        scheduler_metadata_buffer = get_paged_mqa_logits_metadata(
            gen_indexer_kv_lens.view(-1, 1), _DG_SCHEDULE_BLOCK_KV, self.num_sms
        )
        self.scheduler_metadata_buffer.copy_(scheduler_metadata_buffer, non_blocking=True)
        if (
            self.max_draft_tokens > 0
            and not self.use_expanded_buffers_for_mtp
            and not self.use_cute_dsl_paged_mqa_logits
        ):
            scheduler_metadata_buffer_full_next_n = get_paged_mqa_logits_metadata(
                scheduler_context_lens.contiguous(),
                _DG_SCHEDULE_BLOCK_KV,
                self.num_sms,
            )
            self.scheduler_metadata_buffer_full_next_n.copy_(
                scheduler_metadata_buffer_full_next_n, non_blocking=True
            )
        if self.use_expanded_buffers_for_mtp:
            kv_lens_expanded, num_tokens = self.expand_per_gen_token(gen_indexer_kv_lens)
            self.kv_lens_expanded_cuda[:num_tokens].copy_(kv_lens_expanded)
            scheduler_metadata_buffer_expanded = get_paged_mqa_logits_metadata(
                self.kv_lens_expanded_cuda[:num_tokens].view(-1, 1),
                _DG_SCHEDULE_BLOCK_KV,
                self.num_sms,
            )
            self.scheduler_metadata_buffer_expanded.copy_(
                scheduler_metadata_buffer_expanded, non_blocking=True
            )
        if self.expand_for_dsl and self.dsl_kernel_atoms > 1:
            num_rows = self.num_generations * self.dsl_kernel_atoms
            atom_lens = gen_indexer_kv_lens.unsqueeze(1) - self.dsl_atom_ctx_offsets
            self.kv_lens_expanded_cuda[:num_rows].copy_(atom_lens.reshape(-1))
            scheduler_metadata_buffer_expanded = get_paged_mqa_logits_metadata(
                self.kv_lens_expanded_cuda[:num_rows].view(-1, 1),
                _DG_SCHEDULE_BLOCK_KV,
                self.num_sms,
            )
            self.scheduler_metadata_buffer_expanded.copy_(
                scheduler_metadata_buffer_expanded, non_blocking=True
            )
        if self.expand_for_dsl and self.dsl_expand_factor > 1:
            expand_factor = self.dsl_expand_factor
            num_tokens = self.num_generations * expand_factor
            gen_kv_lens_expanded = gen_indexer_kv_lens.repeat_interleave(expand_factor)
            self.kv_lens_expanded_cuda[:num_tokens].copy_(gen_kv_lens_expanded)
            scheduler_metadata_buffer_expanded = get_paged_mqa_logits_metadata(
                self.kv_lens_expanded_cuda[:num_tokens].view(-1, 1),
                _DG_SCHEDULE_BLOCK_KV,
                self.num_sms,
            )
            self.scheduler_metadata_buffer_expanded.copy_(
                scheduler_metadata_buffer_expanded, non_blocking=True
            )

    def _run_fused_dsa_decode_metadata(self):
        """Fill req_idx_per_token + slot mappings + gen indptrs via one Triton
        launch (see kernels.py), replacing the eager chain for the
        pure-decode step. Capture-safe: the launch is pre-compiled at warmup and
        replays inside the decode CUDA graph."""
        num_tokens = self.num_tokens
        num_seqs = self.num_seqs
        # The fused header writes gen_*_indptr[1 : num_seqs + 1] while the eager
        # chain writes [1 : num_generations + 1]; they coincide only because the
        # eligibility gate requires num_contexts == 0 (=> num_seqs ==
        # num_generations). Pin that coupling down explicitly.
        assert num_seqs == self.num_generations, (
            f"fused DSA metadata expects num_seqs ({num_seqs}) == "
            f"num_generations ({self.num_generations})"
        )
        indexer: "_IndexerFormat" = self.kv_cache_manager
        index_head_dim = indexer.index_head_dim
        use_fp4 = getattr(indexer, "use_fp4", False)
        data_bytes_per_token = index_head_dim // 2 if use_fp4 else index_head_dim

        fused_dsa_decode_metadata(
            self.seq_lens_cuda[:num_seqs],
            self.kv_lens_cuda[:num_seqs],
            self.indexer_k_cache_block_offsets[:num_seqs],
            self.req_idx_per_token[:num_tokens],
            self.slot_mapping_fp8[:num_tokens],
            self.slot_mapping_scale[:num_tokens],
            self.gen_kv_indptr[: num_seqs + 1],
            self.gen_cached_token_indptr[: num_seqs + 1],
            num_tokens=num_tokens,
            max_query_len=1 + self.max_draft_tokens,
            tokens_per_block=self._tokens_per_block,
            index_head_dim=index_head_dim,
            quant_block_size=self.indexer_quant_block_size,
            data_bytes_per_token=data_bytes_per_token,
        )

    def _compute_kv_lens_row_reorder(self) -> None:
        """Prepare the longest-job-first GVR row order once per forward step."""
        next_n = self.gen_token_stride
        if self.needs_gvr_prior and self.num_generations * next_n >= 2 * self.num_sms:
            gen_kv_lens = self.kv_lens_cuda[self.num_contexts : self.num_seqs]
            order = torch.argsort(gen_kv_lens, descending=True).to(torch.int32)
            self.kv_lens_row_reorder_buffer[: self.num_generations].copy_(order)
            self.kv_lens_row_reorder = self.kv_lens_row_reorder_buffer[: self.num_generations]
        else:
            self.kv_lens_row_reorder = None

    def update_for_spec_dec(self):
        super().update_for_spec_dec()
        # host
        self.max_ctx_kv_len = 0
        self.num_ctx_cached_tokens = 0
        self.max_gen_seq_len = 1

        # device. Inside an index-sharing draft loop every call here prepares either a
        # TopK-reuse draft step or the post-loop target forward, which rebuilds in
        # _preprocess_inputs: the indexer schedule is never read before its next full rebuild.
        skip_indexer_schedule = (
            self.in_mtp_draft_loop and self.sparse_metadata_params.mtp_index_share
        )
        self.on_update_kv_lens(skip_indexer_schedule=skip_indexer_schedule)

    # Create buffers for mla_rope_append_paged_kv_assign_q
    def create_buffers_for_mla_rope_append(self, capture_graph=False):
        # New context buffers for dsa
        if not self.enable_context_mla_with_cached_kv:
            self.ctx_cached_token_indptr = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_requests + 1,),
                cache_name="ctx_cached_token_indptr",
                dtype=torch.int64,
                capture_graph=capture_graph,
            )
            self.host_ctx_cached_token_indptr = torch.zeros_like(
                self.ctx_cached_token_indptr,
                device="cpu",
                pin_memory=prefer_pinned(),
            )
            self.ctx_kv_indptr = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_requests + 1,),
                cache_name="ctx_kv_indptr",
                dtype=torch.int64,
                capture_graph=capture_graph,
            )
            self.host_ctx_kv_indptr = torch.zeros_like(
                self.ctx_kv_indptr,
                device="cpu",
                pin_memory=prefer_pinned(),
            )

        # New generation buffers for dsa
        self.gen_cached_token_indptr = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_requests + 1,),
            cache_name="gen_cached_token_indptr",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.host_gen_cached_token_indptr = torch.zeros_like(
            self.gen_cached_token_indptr,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.gen_kv_indptr = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_requests + 1,),
            cache_name="gen_kv_indptr",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.host_gen_kv_indptr = torch.zeros_like(
            self.gen_kv_indptr,
            device="cpu",
            pin_memory=prefer_pinned(),
        )

    def _create_nvfp4_mla_generation_buffers(self, capture_graph=False):
        """Allocate stable NVFP4 gather outputs for all MTP generation rows."""
        self.nvfp4_mla_fp8_scratch = None
        self.nvfp4_mla_compact_indices = None
        if getattr(self.kv_cache_manager, "dtype", None) != tensorrt_llm.bindings.DataType.NVFP4:
            return
        if self._offloads_dsa_latent():
            # Offloaded rows are dequantized into the offload state's scratch instead.
            return
        from ...fmha.prims_ts_dsa_sparse_mla import prims_ts_reads_nvfp4_mla_records

        if prims_ts_reads_nvfp4_mla_records(self):
            # PrimTS reads the records in place, so generation gathers no FP8 rows. A layer
            # that gathers nevertheless calls ensure_nvfp4_mla_generation_buffers().
            return
        self._allocate_nvfp4_mla_generation_buffers(capture_graph=capture_graph)

    def ensure_nvfp4_mla_generation_buffers(self) -> None:
        """Allocate the gather outputs for a layer that gathers after creation left them out.

        Creation decides without the attention layers. A layer whose FMHA list lacks the PrimTS
        record reader (skip-correction, an unsupported head count) gathers although the metadata
        expected the records to be read in place. The first such step allocates the rows, in
        eager execution: CUDA graph capture needs their addresses fixed beforehand.
        """
        if self.nvfp4_mla_fp8_scratch is not None and self.nvfp4_mla_compact_indices is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "NVFP4 MLA gather buffers must be allocated during eager warmup, not under "
                "CUDA graph capture"
            )
        self._allocate_nvfp4_mla_generation_buffers(capture_graph=self.is_cuda_graph)

    def _allocate_nvfp4_mla_generation_buffers(self, capture_graph=False):
        # MTP verifies the current token and max_draft_tokens draft tokens for
        # every generation request. Each query row has its own TopK selection,
        # so the dequantized FP8 rows and compact offsets must cover the full
        # verification window. The buffers have stable addresses for CUDA
        # graphs and are reused sequentially by every attention layer.
        max_gen_tokens = self.max_num_sequences * (1 + self.max_draft_tokens)
        self.nvfp4_mla_fp8_scratch = self.get_empty(
            self.cuda_graph_buffers,
            (
                max_gen_tokens,
                self.num_sparse_topk,
                self.kv_cache_manager.head_dim,
            ),
            cache_name="nvfp4_mla_fp8_scratch",
            dtype=torch.float8_e4m3fn,
            capture_graph=capture_graph,
        )
        self.nvfp4_mla_compact_indices = self.get_empty(
            self.cuda_graph_buffers,
            (max_gen_tokens, self.num_sparse_topk),
            cache_name="nvfp4_mla_compact_indices",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )

    def _create_radix_aux_buffers(self, capture_graph: bool) -> None:
        max_num_rows = self.max_num_sequences * self._radix_rows_per_sequence
        radix_shape = (max_num_rows, _MAX_RADIX_BLOCKS_PER_ROW, self.num_sparse_topk)
        self.radix_aux_indices = self.get_empty(
            self.cuda_graph_buffers,
            radix_shape,
            cache_name="radix_aux_indices",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.radix_aux_logits = self.get_empty(
            self.cuda_graph_buffers,
            radix_shape,
            cache_name="radix_aux_logits",
            dtype=torch.float32,
            capture_graph=capture_graph,
        )

    def create_buffers_for_indexer(self, capture_graph=False):
        sparse_metadata_params = self.sparse_metadata_params
        if not isinstance(sparse_metadata_params, DSAMetadataParams):
            raise ValueError("DSA sparse attention metadata params are not set")
        self._detach_inherited_local_state()
        table_pool, is_private_pool = self._get_dsa_page_table_pool()
        self._dsa_table_pool = table_pool
        table_owner: object = table_pool if table_pool is not None else self
        sleep_active = _has_active_or_registered_sleep_pools()
        existing_pool_ptrs: Optional[set[int]] = None
        if isinstance(table_pool, Buffers):
            existing_pool_ptrs = {
                int(blk.buffer.untyped_storage().data_ptr())
                for blocks in table_pool.buffers.values()
                for blk in blocks
            }
        self.indexer_k_cache_block_offsets = self.get_empty(
            table_pool,
            [self.max_num_sequences, self.kv_cache_manager.max_blocks_per_seq],
            cache_name="indexer_k_cache_block_offsets",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self._record_table_storage(
            table_owner,
            self.indexer_k_cache_block_offsets,
            existing_ptrs=existing_pool_ptrs,
            byte_preserving=not sleep_active,
            private=is_private_pool,
        )
        self.host_indexer_k_cache_block_offsets = torch.zeros_like(
            self.indexer_k_cache_block_offsets,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._set_local_host_ix_populated_rows(self.host_indexer_k_cache_block_offsets, 0)
        # Local TopK reused across layers or MTP draft steps.
        if (
            sparse_metadata_params.has_shared_indexer_layers
            or sparse_metadata_params.mtp_index_share
        ):
            self.shared_topk_indices = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_tokens, self.num_sparse_topk),
                cache_name="shared_topk_indices",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        else:
            self.shared_topk_indices = None

        self.indexer_skip_topk = False
        self.in_mtp_draft_loop = False
        self.mtp_num_accepted = None
        self.indexer_schedule_stale = False

        # Indexer metadata
        # Separate slot mappings for non-interleaved layout (flat byte indices)
        self.slot_mapping_fp8 = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_tokens,),
            cache_name="slot_mapping_fp8",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.host_slot_mapping_fp8 = torch.zeros_like(
            self.slot_mapping_fp8,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.slot_mapping_scale = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_tokens,),
            cache_name="slot_mapping_scale",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.host_slot_mapping_scale = torch.zeros_like(
            self.slot_mapping_scale,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.token_positions_cuda = None
        if self.use_fp8_ds_mla:
            self.token_positions_cuda = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_tokens,),
                cache_name="token_positions_cuda",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        # Allocate separate indexer block-offset and slot-mapping buffers for
        # the draft KV cache manager, mirroring draft_kv_cache_block_offsets:
        # the draft-replay context swaps these in by rebinding, so CUDA graph
        # capture bakes distinct addresses for the target and draft segments
        # and both sides can be refreshed eagerly outside the graph.
        if is_dsa_cache_manager(self.draft_kv_cache_manager):
            self.draft_indexer_k_cache_block_offsets = self.get_empty(
                table_pool,
                [self.max_num_sequences, self.draft_kv_cache_manager.max_blocks_per_seq],
                cache_name="draft_indexer_k_cache_block_offsets",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self._record_table_storage(
                table_owner,
                self.draft_indexer_k_cache_block_offsets,
                existing_ptrs=existing_pool_ptrs,
                byte_preserving=not sleep_active,
                private=is_private_pool,
            )
            # Keep persistent draft host workspaces pageable; non-capture draft
            # replay pins per-upload snapshots via device_copy.snapshot_host.
            self.host_draft_indexer_k_cache_block_offsets = torch.zeros_like(
                self.draft_indexer_k_cache_block_offsets,
                device="cpu",
            )
            self.draft_slot_mapping_fp8 = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_tokens,),
                cache_name="draft_slot_mapping_fp8",
                dtype=torch.int64,
                capture_graph=capture_graph,
            )
            self.host_draft_slot_mapping_fp8 = torch.zeros_like(
                self.draft_slot_mapping_fp8,
                device="cpu",
            )
            self.draft_slot_mapping_scale = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_tokens,),
                cache_name="draft_slot_mapping_scale",
                dtype=torch.int64,
                capture_graph=capture_graph,
            )
            self.host_draft_slot_mapping_scale = torch.zeros_like(
                self.draft_slot_mapping_scale,
                device="cpu",
            )
        # Only when MLA chunked prefill is enabled, we need to gather the full KV for indexer's logit computation.
        # Allocate these buffers dynamically in Indexer.prepare()
        # based on the actual total_kv_len to save memory.
        if self.enable_context_mla_with_cached_kv:
            self.slot_mapping_fp8_fullkv = None
            self.slot_mapping_scale_fullkv = None
        # Per-token request index buffer for topk_indices conversion
        self.req_idx_per_token = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_tokens,),
            cache_name="req_idx_per_token",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.host_req_idx_per_token = torch.empty_like(
            self.req_idx_per_token, device="cpu", pin_memory=prefer_pinned()
        )
        # Block table for topk_indices conversion (shared for context and generation)
        self.block_table = self.get_empty(
            table_pool,
            [self.max_num_sequences, self.kv_cache_manager.max_blocks_per_seq],
            cache_name="block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self._record_table_storage(
            table_owner,
            self.block_table,
            existing_ptrs=existing_pool_ptrs,
            byte_preserving=not sleep_active,
            private=is_private_pool,
        )
        if is_dsa_cache_manager(self.draft_kv_cache_manager):
            self.draft_block_table = self.get_empty(
                table_pool,
                [
                    self.max_num_sequences,
                    self.draft_kv_cache_manager.max_blocks_per_seq,
                ],
                cache_name="draft_block_table",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self._record_table_storage(
                table_owner,
                self.draft_block_table,
                existing_ptrs=existing_pool_ptrs,
                byte_preserving=not sleep_active,
                private=is_private_pool,
            )
        self.scheduler_metadata_buffer = self.get_empty(
            self.cuda_graph_buffers,
            (self.num_sms + 1, 2),
            cache_name="scheduler_metadata_buffer",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # When MTP runs without the expanded-tokens path, the same forward step
        # alternates between full-window calls (next_n == 1 + max_draft_tokens)
        # and per-token draft calls (next_n == 1). The 2D DeepGEMM metadata
        # API encodes next_n into the schedule, so the precomputed schedule
        # for one shape cannot be reused for the other. Maintain a second
        # buffer holding the schedule for the full next_n window; the draft
        # path keeps using `scheduler_metadata_buffer`. Always allocate (a
        # few KB) so transitions in `update_spec_dec_param` don't have to
        # special-case its existence.
        self.scheduler_metadata_buffer_full_next_n = self.get_empty(
            self.cuda_graph_buffers,
            (self.num_sms + 1, 2),
            cache_name="scheduler_metadata_buffer_full_next_n",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # Pre-allocated 2D kv_lens buffer for the new DeepGEMM 2D context_lens
        # API. Shape: (max_num_sequences, 1 + max_draft_tokens). Each row
        # broadcasts the same kv_len across next_n positions; kernel reads a
        # slice per forward. Avoids per-forward .expand().contiguous()
        # allocations that would break CUDA graphs.
        self._create_kv_lens_2d_buffer(capture_graph=capture_graph)
        self.cu_seqlen_ks = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_tokens,),
            cache_name="cu_seqlen_ks",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.cu_seqlen_ke = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_tokens,),
            cache_name="cu_seqlen_ke",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # Topk indices buffer to support skip indexer for requests with short sequence lengths
        if self.enable_indexer_skip:
            self.topk_indices_buffer = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_tokens, self.num_sparse_topk),
                cache_name="topk_indices_buffer",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self.host_topk_indices_buffer = torch.zeros_like(
                self.topk_indices_buffer,
                device="cpu",
                pin_memory=prefer_pinned(),
            )
        if self.needs_gvr_prior:
            self.gvr_prior_indices = self.get_empty(
                self.cuda_graph_buffers,
                (
                    self.kv_cache_manager.num_local_layers,
                    self.max_num_sequences,
                    self.num_sparse_topk,
                ),
                cache_name="gvr_prior_indices",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
            self.gvr_prior_indices.zero_()
            self.kv_lens_row_reorder_buffer = self.get_empty(
                self.cuda_graph_buffers,
                (self.max_num_sequences,),
                cache_name="kv_lens_row_reorder_buffer",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        self._create_radix_aux_buffers(capture_graph)
        # Create expanded buffers for MTP support
        self.create_expanded_buffers(capture_graph=capture_graph)

    def _generation_block_offsets_need_capacity(self) -> bool:
        # A shorter verification tier can accept tokens from the previous, wider tier.
        return (
            type(self) is DSAtrtllmAttentionMetadata and self._draft_alloc_cap > 0
        ) or super()._generation_block_offsets_need_capacity()

    @property
    def _draft_sizing_cap(self) -> int:
        """Process-wide draft ceiling used only for persistent buffer sizing."""
        return max(self._draft_alloc_cap, self.max_draft_tokens)

    def _create_kv_lens_2d_buffer(self, capture_graph=False):
        """Pre-allocated buffer for the DeepGEMM 2D context_lens API.

        Preparation and on_update_kv_lens fill the persistent backing storage
        in place. Scheduling receives a contiguous view at the active runtime
        query width, which may be smaller than the allocation ceiling.
        """
        self.kv_lens_cuda_2d = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_sequences, 1 + self._draft_sizing_cap),
            cache_name="kv_lens_cuda_2d",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )

    # TODO: remove these expanded buffers when fp8_paged_mqa_logits supports an arbitrary number of MTP draft tokens.
    def create_expanded_buffers(self, capture_graph=False):
        """Create expanded KV-length and block-table buffers for speculative decoding."""
        self.kv_lens_expanded_cuda = self.get_empty(
            self.cuda_graph_buffers,
            (self.max_num_sequences * (1 + self._draft_sizing_cap),),
            cache_name="kv_lens_expanded_cuda",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.kv_lens_expanded_host = torch.zeros_like(
            self.kv_lens_expanded_cuda,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.gen_token_repeats_cuda = None
        self.host_gen_token_repeats = None
        self._reset_ragged_verification_buffers()
        if self.enable_ragged_verification:
            self._create_ragged_verification_buffers(self.cuda_graph_buffers, capture_graph)
        self.block_table_expanded = self.get_empty(
            self.cuda_graph_buffers,
            [
                self.max_num_sequences * (1 + self._draft_sizing_cap),
                self.kv_cache_manager.max_blocks_per_seq,
            ],
            cache_name="block_table_expanded",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.host_block_table_expanded = torch.zeros_like(
            self.block_table_expanded,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        if is_dsa_cache_manager(self.draft_kv_cache_manager):
            self.draft_block_table_expanded = self.get_empty(
                self.cuda_graph_buffers,
                [
                    self.max_num_sequences * (1 + self._draft_sizing_cap),
                    self.draft_kv_cache_manager.max_blocks_per_seq,
                ],
                cache_name="draft_block_table_expanded",
                dtype=torch.int32,
                capture_graph=capture_graph,
            )
        self.scheduler_metadata_buffer_expanded = self.get_empty(
            self.cuda_graph_buffers,
            (self.num_sms + 1, 2),
            cache_name="scheduler_metadata_buffer_expanded",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )

    def _create_ragged_verification_buffers(self, buffers, capture_graph: bool) -> None:
        """Allocate persistent row layouts required only by ragged verification."""
        # Stable-address repeat vector used by in-graph ragged expansions.
        self.gen_token_repeats_cuda = self.get_empty(
            buffers,
            (self.max_num_sequences,),
            cache_name="gen_token_repeats_cuda",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.host_gen_token_repeats = torch.empty_like(
            self.gen_token_repeats_cuda,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        super()._create_ragged_verification_buffers(buffers, capture_graph)

    # This function is only used to create the expanded buffers when the max_draft_tokens is changed.
    # TODO: remove this function once fp8_paged_mqa_logits supports an arbitrary number of MTP draft tokens.
    def update_spec_dec_param(
        self,
        batch_size,
        is_spec_decoding_enabled,
        is_spec_dec_tree,
        is_spec_dec_dynamic_tree,
        max_draft_len,
        max_total_draft_tokens,
        spec_metadata: Optional["SpecMetadata"] = None,
        spec_tree_manager: Optional["SpecTreeManager"] = None,
        num_contexts: int = 0,
    ):
        """Update speculative decoding parameters and create expanded buffers."""
        super().update_spec_dec_param(
            batch_size,
            is_spec_decoding_enabled,
            is_spec_dec_tree,
            is_spec_dec_dynamic_tree,
            max_draft_len,
            max_total_draft_tokens,
            spec_metadata,
            spec_tree_manager,
            num_contexts=num_contexts,
        )
        self.max_draft_tokens = max_draft_len
        rows_per_sequence = max(1 + max_draft_len, 1 + (max_total_draft_tokens or 0))
        if is_spec_dec_dynamic_tree and spec_tree_manager is not None:
            rows_per_sequence = max(rows_per_sequence, spec_tree_manager._internal_buf_dim)
        resize_radix_workspace = rows_per_sequence != self._radix_rows_per_sequence
        self._radix_rows_per_sequence = rows_per_sequence
        self._draft_alloc_cap = max(int(max_total_draft_tokens), self._draft_alloc_cap)
        capture_graph = self.is_cuda_graph
        max_gen_tokens = self.max_num_sequences * (1 + self.max_draft_tokens)
        if (
            self.nvfp4_mla_fp8_scratch is not None
            and self.nvfp4_mla_fp8_scratch.shape[0] != max_gen_tokens
        ):
            # Resize what exists, whether creation or a gathering layer allocated it.
            self._allocate_nvfp4_mla_generation_buffers(capture_graph=capture_graph)
        previous_cap = int(getattr(self, "_expanded_alloc_draft_cap", -1))
        allocation_cap = max(self._draft_sizing_cap, previous_cap)
        if allocation_cap > previous_cap:
            self._expanded_alloc_draft_cap = allocation_cap
            self._create_kv_lens_2d_buffer(capture_graph=capture_graph)
            self.create_expanded_buffers(capture_graph=capture_graph)
        if resize_radix_workspace:
            self._create_radix_aux_buffers(capture_graph)

    def _update_indexer_k_cache_block_offsets(
        self,
        max_blocks: int | None = None,
        *,
        backing_info: Optional[tuple[object, bool, bool, bool, bool]] = None,
    ) -> torch.Tensor:
        """Refresh INDEX_KEY offsets and return their physical pool slots."""
        cache_manager: "_IndexerPages" = self.kv_cache_manager
        dev_bt = getattr(self, "block_table", None)
        dev_ix = self.indexer_k_cache_block_offsets
        if backing_info is None and dev_bt is not None and dev_ix is not None:
            backing_info = self._resolve_table_backing(dev_bt, dev_ix, for_incremental=False)
        if backing_info is not None:
            table_owner, is_exclusive, is_byte_preserving, has_overlap, is_proven_private = (
                backing_info
            )
        else:
            table_owner = self.cuda_graph_buffers if self.cuda_graph_buffers is not None else self
            is_exclusive = False
            is_byte_preserving = False
            has_overlap = False
            is_proven_private = False
        force_rebuild = (not is_exclusive) or (not is_byte_preserving) or has_overlap
        self._mark_local_host_ix_extent_unknown(
            written_tensors=(self.host_indexer_k_cache_block_offsets,)
        )
        if dev_bt is not None and dev_ix is not None:
            self._invalidate_shadows_for_storages(
                {
                    int(dev_bt.untyped_storage().data_ptr()),
                    int(dev_ix.untyped_storage().data_ptr()),
                }
            )
            if not is_proven_private:
                self._order_and_invalidate_overlapping_writers(
                    table_owner, dev_bt, dev_ix, has_overlap=has_overlap
                )
        # Raw block IDs can exceed the primary pool after host-cache offload;
        # the manager resolves their current physical slots.
        pool_indices = cache_manager.get_pool_block_indices(
            self.num_seqs,
            request_ids=self.request_ids,
            num_contexts=self.num_contexts,
            beam_width=self.beam_width,
            **({"max_blocks": max_blocks} if max_blocks is not None else {}),
        )
        num_blocks = pool_indices.shape[1]
        if max_blocks is not None:
            self.host_indexer_k_cache_block_offsets[: self.num_seqs, num_blocks:].zero_()
        torch.mul(
            pool_indices,
            cache_manager.indexer_k_cache_page_scale,
            out=self.host_indexer_k_cache_block_offsets[: self.num_seqs, :num_blocks],
        )
        offsets_dst = dev_ix[: self.num_seqs]
        offsets_src = self.host_indexer_k_cache_block_offsets[: self.num_seqs]
        queued_write = False
        upload_exc = False
        try:
            if getattr(self, "_snapshot_draft_host_copies", False):
                state = self._get_copy_state(create=False, owner=table_owner)
                if state is not None:
                    state.copies.invalidate(dev_ix)
                queued_write = True
                device_copy.copy(
                    DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS,
                    offsets_dst,
                    offsets_src,
                    snapshot=device_copy.snapshot_host,
                )
                if device_copy.merges_now(DSACopySite.DRAFT_INDEXER_BLOCK_OFFSETS):
                    device_copy.barrier()
                dev_ix.clamp_(min=0)
                if state is not None:
                    state.record_clamped(dev_ix)
            elif (
                not device_copy.merges_now(CopySite.DSA_INDEXER_BLOCK_OFFSETS)
                and dev_ix.is_cuda
                and prefer_pinned()
                and self.num_seqs > 0
                and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
                and not self.host_indexer_k_cache_block_offsets.is_pinned()
                and dev_bt is not None
                and dev_bt.ndim == 2
                and dev_ix.ndim == 2
            ):
                state = self._get_copy_state(create=False, owner=table_owner)
                if state is not None:
                    state.copies.invalidate(dev_ix)
                n_elems = int(self.num_seqs) * int(dev_ix.shape[1])
                if is_exclusive:
                    ring = self._get_owner_staging_ring(table_owner, dev_bt, dev_ix)
                    with ring.checkout(dev_ix.device) as slot:
                        slot.reserve(0, n_elems)
                        stage_ix = slot.alloc_ix_2d(self.num_seqs, int(dev_ix.shape[1]))
                        stage_ix.copy_(offsets_src)
                        slot.submitted = True
                        queued_write = True
                        device_copy.copy(CopySite.DSA_INDEXER_BLOCK_OFFSETS, offsets_dst, stage_ix)
                else:
                    with torch.inference_mode(False):
                        stage_ix = torch.empty(
                            (self.num_seqs, int(dev_ix.shape[1])),
                            dtype=dev_ix.dtype,
                            device="cpu",
                            pin_memory=prefer_pinned(),
                        )
                    stage_ix.copy_(offsets_src)
                    queued_write = True
                    device_copy.copy(CopySite.DSA_INDEXER_BLOCK_OFFSETS, offsets_dst, stage_ix)
                # Sanitize graph-padding entries that may be stale after cache
                # eviction or host-cache onboarding.
                dev_ix.clamp_(min=0)
                if state is not None:
                    state.record_clamped(dev_ix)
            else:
                # Sanitize graph-padding entries that may be stale after cache
                # eviction or host-cache onboarding.
                queued_write = True
                self._copy_clamped_rows(
                    CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                    dev_ix,
                    offsets_src,
                    self.num_seqs,
                    force=force_rebuild,
                    owner=table_owner,
                )
        except BaseException:
            upload_exc = True
            err_state = self._get_copy_state(create=False, owner=table_owner)
            if err_state is not None:
                err_state.copies.invalidate(dev_ix)
                err_state.clear_clamped(dev_ix)
            raise
        finally:
            if queued_write and not is_proven_private and dev_bt is not None and dev_ix is not None:
                if upload_exc:
                    try:
                        self._record_writer_access(table_owner, dev_bt, dev_ix)
                    except Exception:
                        pass
                else:
                    self._record_writer_access(table_owner, dev_bt, dev_ix)
        return pool_indices

    def set_skip_topk(self, skip: bool) -> None:
        self.indexer_skip_topk = skip

    def set_in_mtp_draft_loop(self, active: bool) -> None:
        self.in_mtp_draft_loop = active

    def set_mtp_num_accepted(self, num_accepted: Optional[torch.Tensor]) -> None:
        self.mtp_num_accepted = num_accepted

    def _invalidate_pool_view_cache(self):
        """Invalidate the cached pool view and related step-invariant values.

        Must be called at the start of each forward step (in prepare()) so that
        _ensure_pool_view_cached() recomputes them for the new batch.
        """
        self._pool_cache_valid = False
        # The grouped remap batches (leader-written, follower-read) are only
        # valid within one forward. Drop them at the step boundary so a follower
        # can never read a previous step's batch, and so the tensors are not
        # retained across idle steps. Python-only -> safe under graph replay
        # (replay does not re-run this).
        self._group_remap_batched.clear()
        self._skipped_topk_groups = {}
        self.nvfp4_mla_context_fp8_scratch = None
        self._floodgate_step = None

    def _ensure_pool_view_cached(self, local_layer_idx: int | None = None):
        """Compute and cache values used by
        transform_local_topk_and_prepare_pool_view().

        These values (pool view, block table slices, and request index slices)
        are constant across all layers sharing the same KV pool and batch
        dimensions within a forward pass. Caching them avoids redundant
        Python/CUDA overhead per layer.

        Safety: _invalidate_pool_view_cache() is called unconditionally at the
        start of every step (prepare() and on_update_kv_lens()), so the boolean
        flag is always cleared before the first per-layer call within a step.
        """
        kv_cache_manager = self.kv_cache_manager
        assert kv_cache_manager is not None
        mgr_id = id(kv_cache_manager)
        if self._pool_cache_valid and self._cached_pool_key == (mgr_id, None):
            return
        get_primary_pool = (
            getattr(kv_cache_manager, "get_primary_pool", None)
            if local_layer_idx is not None
            else None
        )
        if not callable(get_primary_pool):
            # Single-pool cache manager (or caller passing no layer): use the unique primary pool.
            pool_key = (mgr_id, None)
            get_unique_primary_pool = getattr(kv_cache_manager, "get_unique_primary_pool", None)
            if not callable(get_unique_primary_pool):
                raise AttributeError(
                    f"{type(kv_cache_manager).__name__} has no get_unique_primary_pool"
                )
            pool = get_unique_primary_pool()
            packed_fp4 = kv_cache_manager.dtype == tensorrt_llm.bindings.DataType.NVFP4
        else:
            # A manager with a pool per storage dtype: the layer's pool, which carries its own
            # dtype (FP4 is packed int8).
            pool = get_primary_pool(local_layer_idx)
            pool_key = (mgr_id, pool.data_ptr())
            if self._pool_cache_valid and self._cached_pool_key == pool_key:
                return
            packed_fp4 = pool.dtype == torch.int8

        num_blocks, num_layers = pool.shape[:2]
        self._cached_tokens_per_block = kv_cache_manager.tokens_per_block
        head_dim = kv_cache_manager.head_dim
        self._cached_num_pool_tokens = num_blocks * num_layers * self._cached_tokens_per_block
        if packed_fp4:
            # FP4 packs two values per byte and therefore cannot use the
            # ordinary [token, head_dim] view. Its gather op reads the raw
            # data/scale pools through their stable host pointers instead.
            self._cached_pool_view = None
        else:
            self._cached_pool_view = pool.squeeze(2).view(-1, 1, head_dim)
        self._cached_block_table_ctx = self.block_table[: self.num_contexts]
        self._cached_block_table_gen = self.block_table[self.num_contexts : self.num_seqs]
        self._cached_req_idx_ctx = self.req_idx_per_token[: self.num_ctx_tokens]
        self._cached_req_idx_gen = (
            self.req_idx_per_token[self.num_ctx_tokens : self.num_tokens] - self.num_contexts
        )
        self._cached_pool_key = pool_key
        self._pool_cache_valid = True

    def skip_shared_topk_copy(
        self, local_layer_idx: int, topk_shape: tuple[int, ...], *, group_remap: bool
    ) -> bool:
        """Record whether this leader skips publishing generation TopK for its followers.

        Offload and mixed-precision readers still need the local TopK values.
        Keep the copy until the current cache manager's group layout is built.
        """
        self._skipped_topk_groups.pop(local_layer_idx, None)
        if not group_remap:
            return False
        struct = self._group_remap_struct
        shared_topk_indices = self.shared_topk_indices
        if (
            self.in_mtp_draft_loop
            or self.sparse_metadata_params.enable_kv_cache_offload
            or self.has_mixed_precision_high_rows
            or struct is None
            or self._group_remap_struct_kv_id != id(self.kv_cache_manager)
            or shared_topk_indices is None
        ):
            return False
        leader_of = struct.get("leader_of")
        if (
            leader_of is None
            or not 0 <= local_layer_idx < len(leader_of)
            or leader_of[local_layer_idx] != local_layer_idx
        ):
            return False
        if struct["group_active"].get(local_layer_idx, False) and topk_shape == (
            self.num_tokens - self.num_ctx_tokens,
            shared_topk_indices.shape[1],
        ):
            self._skipped_topk_groups[local_layer_idx] = (
                local_layer_idx + struct["group_size"][local_layer_idx]
            )
            return True
        return False

    def check_shared_topk_fallback(self, local_layer_idx: int) -> None:
        for leader, end in self._skipped_topk_groups.items():
            if leader < local_layer_idx < end:
                raise RuntimeError(
                    f"DSA layer {local_layer_idx} needs local TopK, but leader {leader} skipped the copy"
                )

    def _ensure_group_remap_struct(self):
        """Build (once) the static full+shared indexer group layout used by the
        cross-layer fan-out remap (``TRTLLM_DISABLE_DSA_GROUP_REMAP``).

        Groups are runs of consecutive local layers starting at a full-indexer
        layer (``indexer_k_cache_local_layer_mask[L] == True``, i.e.
        ``is_full_indexer_layer``); the shared layers that follow reuse the
        leader's top-k. Within a group, the remap output for each member differs
        from the leader's only by the additive ``layer_offset * tokens_per_block``
        term, so one launch (grid.z = group_size) covers the whole group.

        A group is marked active only when it has >= 2 members (a genuine
        fan-out) and a uniform primary-pool page scale (required for a single
        stride_factor). Singleton / non-uniform groups fall back to the
        per-layer single-op path (identical to flag-off behavior).
        """
        kvm: "_PageIndexProvider" = self.kv_cache_manager
        if self._group_remap_struct is not None and self._group_remap_struct_kv_id == id(kvm):
            return self._group_remap_struct

        # Building the small per-group layer-offset device tensors must happen
        # eagerly (host->device copy), never inside a CUDA-graph capture. TRT-LLM
        # runs an eager warmup before capture, so return an uncached empty struct
        # if somehow reached first during capture; it is (re)built on the next
        # eager step and grouping simply falls back to per-layer until then.
        if torch.cuda.is_current_stream_capturing():
            return {}

        mask = getattr(kvm, "indexer_k_cache_local_layer_mask", None)
        if mask is None:
            self._group_remap_struct = {}
            self._group_remap_struct_kv_id = id(kvm)
            return self._group_remap_struct

        n = len(mask)
        leader_of = [-1] * n
        slot_of = [0] * n
        members = {}  # leader local idx -> [member local idx, ...]
        cur_leader = None
        for local_idx in range(n):
            if mask[local_idx]:
                cur_leader = local_idx
                members[cur_leader] = [local_idx]
            else:
                if cur_leader is None:
                    # Shouldn't happen (layer 0 forced full); be safe.
                    cur_leader = local_idx
                    members[cur_leader] = [local_idx]
                else:
                    members[cur_leader].append(local_idx)
            leader_of[local_idx] = cur_leader
            slot_of[local_idx] = len(members[cur_leader]) - 1

        # Device for the small per-group layer-offset tensors.
        device = None
        if self.shared_topk_indices is not None:
            device = self.shared_topk_indices.device
        elif self.block_table is not None:
            device = self.block_table.device

        get_primary_pool = getattr(kvm, "get_primary_pool", None)
        group_active = {}
        group_scale = {}
        group_size = {}
        group_layer_ids = {}
        for leader, member_list in members.items():
            group_size[leader] = len(member_list)
            params = [kvm.get_primary_pool_page_index_params(m) for m in member_list]
            scale0 = params[0][0]
            uniform_scale = all(p[0] == scale0 for p in params)
            if len(member_list) >= 2 and uniform_scale and callable(get_primary_pool):
                pool0_ptr = get_primary_pool(member_list[0]).data_ptr()
                same_pool = all(
                    get_primary_pool(m).data_ptr() == pool0_ptr for m in member_list[1:]
                )
            else:
                same_pool = True
            offsets = [int(p[1]) for p in params]
            active = len(member_list) >= 2 and uniform_scale and same_pool and device is not None
            group_active[leader] = active
            group_scale[leader] = int(scale0)
            if active:
                group_layer_ids[leader] = torch.tensor(offsets, dtype=torch.int32, device=device)

        struct = {
            "leader_of": leader_of,
            "slot_of": slot_of,
            "group_active": group_active,
            "group_scale": group_scale,
            "group_size": group_size,
            "group_layer_ids": group_layer_ids,
        }
        self._group_remap_struct = struct
        self._group_remap_struct_kv_id = id(kvm)
        return struct

    @maybe_compile(dynamic=True)
    def _get_dense_topk_indices(self, seq_lens, kv_lens, num_tokens):
        device = kv_lens.device
        past_kv_lens = kv_lens - seq_lens
        # get position ids
        seq_ends = torch.cumsum(seq_lens, dim=0)
        seq_starts = seq_ends - seq_lens
        per_seq_offsets = past_kv_lens - seq_starts  # Shape: [batch_size]
        global_indices = torch.arange(num_tokens, device=device)
        batch_indices = torch.searchsorted(seq_ends, global_indices, side="right")
        repeated_offsets = per_seq_offsets[batch_indices]
        position_ids = global_indices + repeated_offsets
        # get the dense topk indices with causal mask
        range_row = torch.arange(self.num_sparse_topk, device=device)
        mask = range_row <= position_ids.unsqueeze(1)
        return torch.where(mask, range_row, -1)

    def prepare_dense_topk_indices(self, kv_lens, device=False):  # device=False means use CPU
        """Prepare dense TopK indices for short sequences that skip the indexer."""

        if self.num_contexts > 0 and self.skip_indexer_for_ctx_reqs:
            ctx_range = slice(self.num_ctx_tokens)
            if device:
                self.topk_indices_buffer[ctx_range, :].copy_(
                    self._get_dense_topk_indices(
                        self.seq_lens_cuda[: self.num_contexts],
                        kv_lens[: self.num_contexts],
                        self.num_ctx_tokens,
                    ),
                    non_blocking=True,
                )
            else:
                self.host_topk_indices_buffer[ctx_range, :] = self._get_dense_topk_indices(
                    self.seq_lens[: self.num_contexts],
                    kv_lens[: self.num_contexts],
                    self.num_ctx_tokens,
                )
                self.topk_indices_buffer[ctx_range, :].copy_(
                    self.host_topk_indices_buffer[ctx_range, :], non_blocking=True
                )

        if self.num_generations > 0 and self.skip_indexer_for_gen_reqs:
            gen_range = slice(self.num_ctx_tokens, self.num_tokens)
            if device:
                self.topk_indices_buffer[gen_range, :].copy_(
                    self._get_dense_topk_indices(
                        self.seq_lens_cuda[self.num_contexts : self.num_seqs],
                        kv_lens[self.num_contexts : self.num_seqs],
                        self.num_tokens - self.num_ctx_tokens,
                    ),
                    non_blocking=True,
                )
            else:
                self.host_topk_indices_buffer[gen_range, :] = self._get_dense_topk_indices(
                    self.seq_lens[self.num_contexts : self.num_seqs],
                    kv_lens[self.num_contexts : self.num_seqs],
                    self.num_tokens - self.num_ctx_tokens,
                )
                self.topk_indices_buffer[gen_range, :].copy_(
                    self.host_topk_indices_buffer[gen_range, :], non_blocking=True
                )

    def prepare_for_spec_decode(self, kv_lens: torch.Tensor):
        # The DeepGEMM paged-MQA kernel (fp8_paged_mqa_logits) runs a native
        # next_n >= 1 on sm100+: its scheduler tiles the query tokens into
        # BLOCK_Q-sized blocks (num_q_blocks = ceil_div(num_q_tokens, BLOCK_Q)),
        # so any MTP depth is handled without a per-draft-token Q flatten /
        # kv_lens / block_table expansion on Blackwell. sm90 still lacks native
        # MTP support (seq_len 1/2 only) and must expand for max_draft_tokens > 1.
        # TODO:
        # - Drop this sm90 branch (and the expanded buffers) once
        #   fp8_paged_mqa_logits supports an arbitrary next_n on sm90 too.
        use_dsl = self.use_cute_dsl_paged_mqa_logits
        if not self.is_ragged_verify:
            self._ragged_num_rows = 0
            self._attn_num_rows = 0
        else:
            # The DSL paged-MQA path reconstructs rows from one scalar window
            # and cannot express a per-request split.
            use_dsl = False
            assert not self.is_spec_decoding_enabled, (
                "ragged verification requires dense spec-decoding metadata to be disabled"
            )

        self.use_expanded_buffers_for_mtp = not use_dsl and (
            self.is_ragged_verify or (self.max_draft_tokens > 1 and get_sm_version() == 90)
        )
        if self.use_expanded_buffers_for_mtp:
            if self.is_ragged_verify:
                n_gen = self.num_generations
                self.host_gen_token_repeats[:n_gen].copy_(
                    torch.tensor(self.gen_token_repeat_list(), dtype=torch.int64)
                )
                self.gen_token_repeats_cuda[:n_gen].copy_(
                    self.host_gen_token_repeats[:n_gen], non_blocking=True
                )

            gen_kv_lens = self.get_indexer_kv_lens(kv_lens[self.num_contexts : self.num_seqs])
            gen_kv_lens_expanded, num_tokens = self.expand_per_gen_token(gen_kv_lens)
            self.kv_lens_expanded_host[:num_tokens].copy_(gen_kv_lens_expanded)
            device_copy.copy(
                CopySite.DSA_KV_LENS_EXPANDED,
                self.kv_lens_expanded_cuda[:num_tokens],
                self.kv_lens_expanded_host[:num_tokens],
            )

            if self.kv_cache_manager is not None and self.num_generations > 0:
                max_len = self.host_indexer_k_cache_block_offsets.shape[1]
                gen_blocks = self.host_indexer_k_cache_block_offsets[
                    self.num_contexts : self.num_seqs, :max_len
                ]
                expanded_blocks, _ = self.expand_per_gen_token(gen_blocks, dim=0)
                self.host_block_table_expanded[:num_tokens, :max_len].copy_(expanded_blocks)
                self._copy_clamped_rows(
                    CopySite.DSA_BLOCK_TABLE_EXPANDED,
                    self.block_table_expanded,
                    self.host_block_table_expanded[:num_tokens],
                    num_tokens,
                )

            if self.is_ragged_verify:
                self._prepare_ragged_row_kv_lens(kv_lens)
                self._prepare_token_major_gen_rows(kv_lens)

        self.expand_for_dsl = (
            use_dsl and self.kv_cache_manager is not None and self.max_draft_tokens >= 1
        )
        if self.expand_for_dsl and self.num_generations > 0:
            next_n = self.gen_token_stride
            indexer: "_IndexerFormat" = self.kv_cache_manager
            kernel_atoms = (1, 2, 3) if indexer.use_fp4 else (1, 2, 3, 4)
            gen_kv_lens = self.get_indexer_kv_lens(kv_lens[self.num_contexts : self.num_seqs])
            max_ctx = int(gen_kv_lens.max().item()) if gen_kv_lens.numel() else 0
            expand_factor, atom, kernel_split_atoms = _pick_dsl_split(
                next_n,
                batch_size=self.num_generations,
                max_ctx=max_ctx,
                num_sms=self.num_sms,
                kernel_atoms=kernel_atoms,
            )
            self.dsl_expand_factor = expand_factor
            self.dsl_atom = atom
            self.dsl_kernel_atoms = kernel_split_atoms
            self.dsl_kernel_next_n = next_n
            if kernel_split_atoms > 1:
                offsets = _atom_ctx_offsets(next_n, kernel_split_atoms)
                if self.dsl_atom_ctx_offsets_key != (next_n, kernel_split_atoms):
                    # Built outside graph capture; on_update_kv_lens only subtracts.
                    self.dsl_atom_ctx_offsets = torch.tensor(
                        offsets, dtype=torch.int32, device="cuda"
                    )
                    self.dsl_atom_ctx_offsets_key = (next_n, kernel_split_atoms)
                num_rows = self.num_generations * kernel_split_atoms
                atom_lens = gen_kv_lens.unsqueeze(1) - torch.tensor(
                    offsets, dtype=gen_kv_lens.dtype, device=gen_kv_lens.device
                )
                atom_lens = atom_lens.reshape(-1)
                self.kv_lens_expanded_host[:num_rows].copy_(atom_lens)
                device_copy.copy(
                    CopySite.DSA_KV_LENS_EXPANDED,
                    self.kv_lens_expanded_cuda[:num_rows],
                    self.kv_lens_expanded_host[:num_rows],
                )
            if expand_factor > 1:
                num_tokens = self.num_generations * expand_factor
                gen_kv_lens_expanded = gen_kv_lens.repeat_interleave(expand_factor)
                self.kv_lens_expanded_host[:num_tokens].copy_(gen_kv_lens_expanded)
                device_copy.copy(
                    CopySite.DSA_KV_LENS_EXPANDED,
                    self.kv_lens_expanded_cuda[:num_tokens],
                    self.kv_lens_expanded_host[:num_tokens],
                )
                self._refresh_expanded_block_table(expand_factor)
        else:
            self.dsl_expand_factor = 1
            self.dsl_atom = self.gen_token_stride
            self.dsl_kernel_atoms = 1

    def apply_device_ragged_layout(
        self,
        verify_lens: torch.Tensor,
        req_idx: torch.Tensor,
        kv_correction: torch.Tensor,
    ) -> None:
        """Install device-selected windows, including the indexer's row maps."""
        super().apply_device_ragged_layout(verify_lens, req_idx, kv_correction)
        num_contexts = self.num_contexts
        num_rows = self._ragged_num_rows
        self.gen_token_repeats_cuda[: self.num_generations] = verify_lens.to(torch.int64)
        token_start = self.num_ctx_tokens
        token_end = token_start + num_rows
        self.req_idx_per_token[token_start:token_end] = (req_idx + num_contexts).to(
            self.req_idx_per_token.dtype
        )
        width = min(
            self.indexer_k_cache_block_offsets.shape[-1],
            self.block_table_expanded.shape[-1],
        )
        self.block_table_expanded[:num_rows, :width] = (
            self.indexer_k_cache_block_offsets[num_contexts : self.num_seqs, :width]
            .index_select(0, req_idx)
            .clamp_(min=0)
        )

    def _refresh_expanded_block_table(self, repeat_factor: Optional[int] = None):
        """Refresh the active cache's expanded INDEX_KEY page table."""
        if self.kv_cache_manager is None or self.num_generations == 0:
            return
        use_runtime_layout = False
        if repeat_factor is None:
            if self.use_expanded_buffers_for_mtp:
                use_runtime_layout = True
            elif self.expand_for_dsl and self.dsl_expand_factor > 1:
                repeat_factor = self.dsl_expand_factor
            else:
                return

        max_len = self.host_indexer_k_cache_block_offsets.shape[1]
        gen_block_tensor = self.host_indexer_k_cache_block_offsets[
            self.num_contexts : self.num_seqs, :max_len
        ]
        if use_runtime_layout:
            expanded_blocks, num_tokens = self.expand_per_gen_token(gen_block_tensor, dim=0)
        else:
            num_tokens = self.num_generations * repeat_factor
            expanded_blocks = gen_block_tensor.repeat_interleave(repeat_factor, dim=0)
        if getattr(self, "_snapshot_draft_host_copies", False):
            state = self._get_copy_state(create=False)
            if state is not None:
                state.copies.invalidate(self.block_table_expanded)
            device_copy.copy(
                DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE,
                self.block_table_expanded[:num_tokens, :max_len],
                expanded_blocks,
                snapshot=device_copy.snapshot_host,
            )
            if device_copy.merges_now(DSACopySite.DRAFT_EXPANDED_BLOCK_TABLE):
                device_copy.barrier()
            self.block_table_expanded.clamp_(min=0)
            if state is not None:
                state.record_clamped(self.block_table_expanded)
        else:
            self.host_block_table_expanded[:num_tokens, :max_len].copy_(
                expanded_blocks, non_blocking=True
            )
            self._copy_clamped_rows(
                CopySite.DSA_BLOCK_TABLE_EXPANDED,
                self.block_table_expanded,
                self.host_block_table_expanded[:num_tokens],
                num_tokens,
            )

    # Process-global shadow keyed by
    # (id(cache_manager), id(table_owner), dev_bt.data_ptr(), dev_ix.data_ptr())
    # so CUDA-graph buckets sharing the same runner-owned buffers track GPU state together.
    _GLOBAL_IX_BT_SHADOWS: ClassVar[dict] = {}
    _MAX_GLOBAL_SHADOWS: ClassVar[int] = 64
    _RING_SLOTS: ClassVar[int] = 8
    _BULK_DIRTY_ROWS_THRESHOLD: ClassVar[int] = 16
    _use_incremental_ix_bt_shadow: ClassVar[bool] = True
    # Storage writer tracker for cross-owner overlap detection and cross-stream ordering:
    # storage_ptr -> {owner_id: (start_byte, end_byte, owner_ref, pending_events, gen, retired)}
    _STORAGE_WRITER_LOCK: ClassVar[threading.Lock] = threading.Lock()
    _STORAGE_WRITER_REGISTRY: ClassVar[dict] = {}
    _STORAGE_WRITER_FINALIZERS: ClassVar[dict] = {}
    _STORAGE_WRITER_GEN: ClassVar[int] = 0
    _RETIRED_WRITER_PTRS: ClassVar[set[int]] = set()
    _PENDING_WRITER_OWNER_RETIREMENTS: ClassVar[deque[tuple[int, object]]] = deque()

    @classmethod
    def _detach_shadow_finalizers(cls, shadow: Optional[dict]) -> None:
        if not isinstance(shadow, dict):
            return
        finalizers = shadow.pop("finalizers", None)
        if not finalizers:
            return
        for fin in finalizers:
            fin.detach()

    @classmethod
    def _pop_global_ix_bt_shadow(cls, key: tuple[int, int, int, int]) -> Optional[dict]:
        shadow = cls._GLOBAL_IX_BT_SHADOWS.pop(key, None)
        if shadow is not None:
            cls._detach_shadow_finalizers(shadow)
        return shadow

    @classmethod
    def _invalidate_global_ix_bt_shadow(
        cls,
        cache_manager: object,
        table_owner: object,
        dev_bt: Optional[torch.Tensor],
        dev_ix: Optional[torch.Tensor],
    ) -> None:
        if cache_manager is None or table_owner is None or dev_bt is None or dev_ix is None:
            return
        key = (
            id(cache_manager),
            id(table_owner),
            int(dev_bt.data_ptr()),
            int(dev_ix.data_ptr()),
        )
        cls._pop_global_ix_bt_shadow(key)

    @classmethod
    def _invalidate_shadows_for_storages(cls, storage_ptrs: Optional[set[int]]) -> None:
        if not cls._GLOBAL_IX_BT_SHADOWS:
            return
        if storage_ptrs is None:
            for key in list(cls._GLOBAL_IX_BT_SHADOWS):
                cls._pop_global_ix_bt_shadow(key)
            return
        for key in list(cls._GLOBAL_IX_BT_SHADOWS):
            sh = cls._GLOBAL_IX_BT_SHADOWS.get(key)
            if sh is not None and (
                sh["bt_storage_ptr"] in storage_ptrs or sh["ix_storage_ptr"] in storage_ptrs
            ):
                cls._pop_global_ix_bt_shadow(key)

    @classmethod
    def _invalidate_shadows_for_owner(cls, owner_id: int) -> None:
        for key in list(cls._GLOBAL_IX_BT_SHADOWS):
            if key[1] == owner_id:
                cls._pop_global_ix_bt_shadow(key)

    @staticmethod
    def _live_writer_events(
        events: tuple[tuple[torch.cuda.Event, int], ...],
    ) -> tuple[tuple[torch.cuda.Event, int], ...]:
        if not events:
            return ()
        return tuple((ev, sh) for ev, sh in events if not ev.query())

    @classmethod
    def _retire_writer_owner(cls, owner_id: int, token: object) -> None:
        """Queue an owner ID for lock-free cleanup from a GC finalizer."""
        cls._PENDING_WRITER_OWNER_RETIREMENTS.append((owner_id, token))

    @classmethod
    def _queue_forget_writer_for_owner(
        cls, owner: object, storage_ptrs: Optional[set[int]] = None
    ) -> None:
        """Queue one-shot lock-free cleanup only for storages this owner registered."""
        if isinstance(owner, DSAtrtllmAttentionMetadata) and not owner._owns_local_state():
            return
        wstate = getattr(owner, "_dsa_writer_state", None)
        if wstate is None:
            return
        owner_id = id(owner)
        last_gen, retired_gen, ptr_gens, retired_ptr_gens = wstate
        if storage_ptrs is None:
            if last_gen > retired_gen:
                wstate[1] = last_gen
                retired_ptr_gens.update(ptr_gens)
                cls._PENDING_WRITER_OWNER_RETIREMENTS.append((owner_id, ("owner", last_gen)))
            return
        pending_pairs: list[tuple[int, int]] = []
        for sptr in storage_ptrs:
            pgen = ptr_gens.get(sptr, 0)
            if pgen > retired_gen and pgen > retired_ptr_gens.get(sptr, 0):
                retired_ptr_gens[sptr] = pgen
                pending_pairs.append((sptr, pgen))
        if pending_pairs:
            cls._PENDING_WRITER_OWNER_RETIREMENTS.append(
                (owner_id, ("storages", tuple(pending_pairs)))
            )

    @classmethod
    def _retire_writer_storage_locked(
        cls,
        sptr: int,
        owner_id: int,
        *,
        max_gen: Optional[int],
    ) -> bool:
        """Retire ``owner_id`` at ``sptr`` up to ``max_gen``; return True if still retained."""
        owners = cls._STORAGE_WRITER_REGISTRY.get(sptr)
        if not owners:
            return False
        entry = owners.get(owner_id)
        if entry is None:
            return False
        lo, hi, o_ref, o_events, o_gen, _o_retired = entry
        if max_gen is not None and o_gen > max_gen:
            return True
        live_events = cls._live_writer_events(o_events)
        if live_events:
            owners[owner_id] = (lo, hi, o_ref, live_events, o_gen, True)
            cls._RETIRED_WRITER_PTRS.add(sptr)
            return True
        owners.pop(owner_id, None)
        if not owners:
            cls._STORAGE_WRITER_REGISTRY.pop(sptr, None)
            cls._RETIRED_WRITER_PTRS.discard(sptr)
        return False

    @classmethod
    def _retire_writer_owner_locked(
        cls,
        owner_id: int,
        *,
        max_gen: Optional[int],
    ) -> bool:
        """Retire all entries of ``owner_id`` up to ``max_gen``; return True if any remain."""
        still_retained = False
        for sptr in list(cls._STORAGE_WRITER_REGISTRY):
            if cls._retire_writer_storage_locked(sptr, owner_id, max_gen=max_gen):
                still_retained = True
        return still_retained

    @classmethod
    def _prune_retired_writer_ptrs_locked(cls) -> None:
        if not cls._RETIRED_WRITER_PTRS:
            return
        for sptr in list(cls._RETIRED_WRITER_PTRS):
            owners = cls._STORAGE_WRITER_REGISTRY.get(sptr)
            if not owners:
                cls._RETIRED_WRITER_PTRS.discard(sptr)
                continue
            any_retired = False
            for oid, entry in list(owners.items()):
                lo, hi, o_ref, o_events, o_gen, o_retired = entry
                if not o_retired and o_ref() is not None:
                    continue
                live_events = cls._live_writer_events(o_events)
                if live_events:
                    owners[oid] = (lo, hi, o_ref, live_events, o_gen, True)
                    any_retired = True
                else:
                    owners.pop(oid, None)
            if not owners:
                cls._STORAGE_WRITER_REGISTRY.pop(sptr, None)
                cls._RETIRED_WRITER_PTRS.discard(sptr)
            elif not any_retired:
                cls._RETIRED_WRITER_PTRS.discard(sptr)

    @classmethod
    def _drain_retired_writer_owners_locked(cls) -> None:
        while True:
            try:
                owner_id, payload = cls._PENDING_WRITER_OWNER_RETIREMENTS.popleft()
            except IndexError:
                break
            if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "owner":
                max_gen = int(payload[1])
                still_live = cls._retire_writer_owner_locked(owner_id, max_gen=max_gen)
                if not still_live:
                    entry = cls._STORAGE_WRITER_FINALIZERS.get(owner_id)
                    if entry is not None:
                        obj = entry[2]()
                        wstate = (
                            getattr(obj, "_dsa_writer_state", None) if obj is not None else None
                        )
                        if obj is None or wstate is None or wstate[0] <= max_gen:
                            cls._STORAGE_WRITER_FINALIZERS.pop(owner_id, None)
                            entry[1].detach()
                continue
            if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "storages":
                for sptr, pgen in payload[1]:
                    cls._retire_writer_storage_locked(int(sptr), owner_id, max_gen=int(pgen))
                continue
            entry = cls._STORAGE_WRITER_FINALIZERS.get(owner_id)
            if entry is None or entry[0] is not payload:
                continue
            cls._STORAGE_WRITER_FINALIZERS.pop(owner_id, None)
            cls._retire_writer_owner_locked(owner_id, max_gen=None)
        cls._prune_retired_writer_ptrs_locked()

    @classmethod
    def _forget_writer_owner(cls, owner_id: int) -> None:
        with cls._STORAGE_WRITER_LOCK:
            cls._drain_retired_writer_owners_locked()
            entry = cls._STORAGE_WRITER_FINALIZERS.pop(owner_id, None)
            if entry is not None:
                entry[1].detach()
            cls._retire_writer_owner_locked(owner_id, max_gen=None)

    @classmethod
    def _forget_writer_storages(cls, storage_ptrs: Optional[set[int]]) -> None:
        with cls._STORAGE_WRITER_LOCK:
            cls._drain_retired_writer_owners_locked()
            if storage_ptrs is None:
                cls._PENDING_WRITER_OWNER_RETIREMENTS.clear()
                cls._STORAGE_WRITER_REGISTRY.clear()
                cls._RETIRED_WRITER_PTRS.clear()
                cls._STORAGE_WRITER_GEN = 0
                for entry in cls._STORAGE_WRITER_FINALIZERS.values():
                    entry[1].detach()
                cls._STORAGE_WRITER_FINALIZERS.clear()
                return
            for sptr in storage_ptrs:
                owners = cls._STORAGE_WRITER_REGISTRY.get(sptr)
                if not owners:
                    continue
                for oid in list(owners):
                    cls._retire_writer_storage_locked(sptr, oid, max_gen=None)

    @classmethod
    def _on_owner_storages_released(
        cls,
        owner: object,
        storage_ptrs: Optional[set[int]],
    ) -> None:
        for attr in ("_dsa_preserving_storages", "_dsa_private_storages"):
            tracked: Optional[set[tuple[int, int]]] = getattr(owner, attr, None)
            if tracked is not None:
                if storage_ptrs is None:
                    tracked.clear()
                else:
                    tracked.difference_update({k for k in tracked if k[0] in storage_ptrs})
        if storage_ptrs is None:
            rings: Optional[dict] = getattr(owner, "_dsa_staging_rings", None)
            if rings:
                for ring in rings.values():
                    ring.clear()
                rings.clear()
            cls._invalidate_shadows_for_owner(id(owner))
            cls._queue_forget_writer_for_owner(owner, None)
        else:
            cls._invalidate_shadows_for_storages(storage_ptrs)
            cls._queue_forget_writer_for_owner(owner, storage_ptrs)

    @classmethod
    def _get_owner_staging_ring(
        cls,
        owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
    ) -> _DSAStagingRing:
        """Return the owner-scoped staging ring for ``(owner, dev_idx, bt_dtype, ix_dtype)``."""
        dev_idx = dev_bt.device.index if dev_bt.is_cuda and dev_bt.device.index is not None else -1
        rkey = (dev_idx, dev_bt.dtype, dev_ix.dtype)
        if isinstance(owner, DSAtrtllmAttentionMetadata) and not owner._owns_local_state():
            owner._detach_inherited_local_state()
        rings: Optional[dict] = getattr(owner, "_dsa_staging_rings", None)
        if rings is None:
            rings = {}
            setattr(owner, "_dsa_staging_rings", rings)
            if isinstance(owner, DSAtrtllmAttentionMetadata):
                owner._dsa_state_owner_id = id(owner)
            cls._ensure_owner_release_hook(owner)
        ring = rings.get(rkey)
        if ring is None:
            pin = bool(dev_bt.is_cuda and prefer_pinned())
            ring = _DSAStagingRing(
                num_slots=cls._RING_SLOTS,
                is_cuda=bool(dev_bt.is_cuda),
                pin=pin,
                bt_dtype=dev_bt.dtype,
                ix_dtype=dev_ix.dtype,
            )
            rings[rkey] = ring
        return ring

    def _resolve_table_backing(
        self,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
        *,
        for_incremental: bool,
    ) -> tuple[object, bool, bool, bool, bool]:
        """Resolve ``(owner, is_exclusive, is_byte_preserving, has_overlap, is_proven_private)``."""
        global_pool = get_memory_buffers()
        owns_local = self._owns_local_state()
        table_pool = getattr(self, "_dsa_table_pool", None) if owns_local else None
        cg_pool = getattr(self, "cuda_graph_buffers", None)
        if table_pool is not None and table_pool is not global_pool:
            owner: object = table_pool
            is_exclusive = True
        elif cg_pool is not None:
            if cg_pool is global_pool and table_pool is None and owns_local:
                local_priv: Optional[set[tuple[int, int]]] = getattr(
                    self, "_dsa_private_storages", None
                )
                bt_k = (
                    int(dev_bt.untyped_storage().data_ptr()),
                    int(dev_bt.untyped_storage().nbytes()),
                )
                ix_k = (
                    int(dev_ix.untyped_storage().data_ptr()),
                    int(dev_ix.untyped_storage().nbytes()),
                )
                if local_priv is not None and bt_k in local_priv and ix_k in local_priv:
                    owner = self
                    is_exclusive = True
                else:
                    owner = cg_pool
                    is_exclusive = False
            else:
                owner = cg_pool
                is_exclusive = cg_pool is not global_pool
        else:
            owner = self
            is_exclusive = True

        bt_storage = dev_bt.untyped_storage()
        ix_storage = dev_ix.untyped_storage()
        bt_key = (int(bt_storage.data_ptr()), int(bt_storage.nbytes()))
        ix_key = (int(ix_storage.data_ptr()), int(ix_storage.nbytes()))
        can_read_owner_marks = (owner is not self) or owns_local
        preserving = (
            getattr(owner, "_dsa_preserving_storages", None) if can_read_owner_marks else None
        )
        priv_storages = (
            getattr(owner, "_dsa_private_storages", None) if can_read_owner_marks else None
        )
        explicit_flag = getattr(self, "_dsa_tables_byte_preserving", None)
        if explicit_flag is False:
            is_byte_preserving = False
        elif explicit_flag is True:
            is_byte_preserving = True
        elif preserving is not None and bt_key in preserving and ix_key in preserving:
            is_byte_preserving = True
        elif _has_active_or_registered_sleep_pools():
            is_byte_preserving = False
        else:
            is_byte_preserving = not for_incremental

        is_proven_private = bool(
            is_exclusive
            and priv_storages is not None
            and bt_key in priv_storages
            and ix_key in priv_storages
        )
        has_overlap = (
            False if is_proven_private else self._has_other_writer_overlap(owner, dev_bt, dev_ix)
        )
        return (owner, is_exclusive, is_byte_preserving, has_overlap, is_proven_private)

    @classmethod
    def _has_other_writer_overlap(
        cls,
        owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
    ) -> bool:
        owner_id = id(owner)
        bt_sptr, bt_lo, bt_hi = _tensor_byte_range(dev_bt)
        ix_sptr, ix_lo, ix_hi = _tensor_byte_range(dev_ix)
        with cls._STORAGE_WRITER_LOCK:
            cls._drain_retired_writer_owners_locked()
            for sptr, lo, hi in ((bt_sptr, bt_lo, bt_hi), (ix_sptr, ix_lo, ix_hi)):
                owners = cls._STORAGE_WRITER_REGISTRY.get(sptr)
                if not owners:
                    continue
                for other_id, entry in list(owners.items()):
                    if other_id == owner_id:
                        continue
                    o_lo, o_hi, o_ref, o_events, o_gen, o_retired = entry
                    if o_retired or o_ref() is None:
                        live_events = cls._live_writer_events(o_events)
                        if not live_events:
                            owners.pop(other_id, None)
                            continue
                        owners[other_id] = (o_lo, o_hi, o_ref, live_events, o_gen, True)
                        cls._RETIRED_WRITER_PTRS.add(sptr)
                    if lo < o_hi and o_lo < hi:
                        return True
                if not owners:
                    cls._STORAGE_WRITER_REGISTRY.pop(sptr, None)
                    cls._RETIRED_WRITER_PTRS.discard(sptr)
        return False

    @classmethod
    def _order_and_invalidate_overlapping_writers(
        cls,
        owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
        *,
        has_overlap: bool,
    ) -> bool:
        owner_id = id(owner)
        bt_sptr, bt_lo, bt_hi = _tensor_byte_range(dev_bt)
        ix_sptr, ix_lo, ix_hi = _tensor_byte_range(dev_ix)
        events_to_wait: list[torch.cuda.Event] = []
        seen_event_ids: set[int] = set()
        other_owners: list[object] = []
        found_other_overlap = False
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        cur_stream = (
            torch.cuda.current_stream(dev_bt.device) if dev_bt.is_cuda and not capturing else None
        )
        cur_stream_handle = int(cur_stream.cuda_stream) if cur_stream is not None else None
        with cls._STORAGE_WRITER_LOCK:
            cls._drain_retired_writer_owners_locked()
            for sptr, lo, hi in ((bt_sptr, bt_lo, bt_hi), (ix_sptr, ix_lo, ix_hi)):
                owners = cls._STORAGE_WRITER_REGISTRY.get(sptr)
                if not owners:
                    continue
                for other_id, entry in list(owners.items()):
                    o_lo, o_hi, o_ref, o_events, o_gen, o_retired = entry
                    other_obj = o_ref()
                    if o_retired or other_obj is None:
                        live_events = cls._live_writer_events(o_events)
                        if not live_events:
                            owners.pop(other_id, None)
                            continue
                        owners[other_id] = (o_lo, o_hi, o_ref, live_events, o_gen, True)
                        cls._RETIRED_WRITER_PTRS.add(sptr)
                        o_events = live_events
                    if not (lo < o_hi and o_lo < hi):
                        continue
                    if other_id == owner_id and other_obj is owner:
                        if cur_stream is not None:
                            for o_ev, o_sh in o_events:
                                if o_sh != cur_stream_handle and id(o_ev) not in seen_event_ids:
                                    seen_event_ids.add(id(o_ev))
                                    events_to_wait.append(o_ev)
                    else:
                        found_other_overlap = True
                        if cur_stream is not None:
                            for o_ev, _o_sh in o_events:
                                if id(o_ev) not in seen_event_ids:
                                    seen_event_ids.add(id(o_ev))
                                    events_to_wait.append(o_ev)
                        if other_obj is not None:
                            other_owners.append(other_obj)
                if not owners:
                    cls._STORAGE_WRITER_REGISTRY.pop(sptr, None)
                    cls._RETIRED_WRITER_PTRS.discard(sptr)
        if cur_stream is not None:
            for ev in events_to_wait:
                cur_stream.wait_event(ev)
        if has_overlap or found_other_overlap:
            storage_ptrs = {bt_sptr, ix_sptr}
            cls._invalidate_shadows_for_storages(storage_ptrs)
            for other_obj in other_owners:
                other_state: Optional[_DSACopyState] = getattr(other_obj, "_dsa_copy_state", None)
                if other_state is not None:
                    other_state.forget_storages(storage_ptrs)
            return True
        return False

    @classmethod
    def _record_writer_access(
        cls,
        owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
    ) -> None:
        if isinstance(owner, DSAtrtllmAttentionMetadata) and not owner._owns_local_state():
            owner._detach_inherited_local_state()
        cls._ensure_owner_release_hook(owner)
        owner_id = id(owner)
        bt_sptr, bt_lo, bt_hi = _tensor_byte_range(dev_bt)
        ix_sptr, ix_lo, ix_hi = _tensor_byte_range(dev_ix)
        ev: Optional[torch.cuda.Event] = None
        stream_handle: Optional[int] = None
        if (
            dev_bt.is_cuda
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            stream = torch.cuda.current_stream(dev_bt.device)
            stream_handle = int(stream.cuda_stream)
            ev = torch.cuda.Event()
            ev.record(stream)
        owner_ref = weakref.ref(owner)
        with cls._STORAGE_WRITER_LOCK:
            cls._drain_retired_writer_owners_locked()
            cls._STORAGE_WRITER_GEN += 1
            gen = cls._STORAGE_WRITER_GEN
            existing = cls._STORAGE_WRITER_FINALIZERS.get(owner_id)
            if existing is None or existing[2]() is not owner:
                if existing is not None:
                    existing[1].detach()
                    cls._retire_writer_owner_locked(owner_id, max_gen=None)
                token = object()
                cls._STORAGE_WRITER_FINALIZERS[owner_id] = (
                    token,
                    weakref.finalize(owner, cls._retire_writer_owner, owner_id, token),
                    owner_ref,
                )
            wstate = getattr(owner, "_dsa_writer_state", None)
            if wstate is None:
                wstate = [gen, 0, {}, {}]
                setattr(owner, "_dsa_writer_state", wstate)
                if isinstance(owner, DSAtrtllmAttentionMetadata):
                    owner._dsa_state_owner_id = owner_id
            else:
                wstate[0] = gen
            ptr_gens: dict[int, int] = wstate[2]
            for sptr, lo, hi in ((bt_sptr, bt_lo, bt_hi), (ix_sptr, ix_lo, ix_hi)):
                ptr_gens[sptr] = gen
                owners = cls._STORAGE_WRITER_REGISTRY.setdefault(sptr, {})
                prev = owners.get(owner_id)
                prev_live: tuple[tuple[torch.cuda.Event, int], ...] = ()
                if prev is not None:
                    p_lo, p_hi, _p_ref, p_events, _p_gen, _p_retired = prev
                    prev_live = cls._live_writer_events(p_events)
                    if prev_live:
                        lo = min(lo, p_lo)
                        hi = max(hi, p_hi)
                if ev is not None and stream_handle is not None:
                    merged_events = tuple(
                        (pev, psh) for pev, psh in prev_live if psh != stream_handle
                    ) + ((ev, stream_handle),)
                else:
                    merged_events = prev_live
                owners[owner_id] = (lo, hi, owner_ref, merged_events, gen, False)

    @classmethod
    def _lookup_valid_ix_bt_shadow(
        cls,
        cache_manager: object,
        table_owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
        *,
        num_blocks_total: int,
        page_scale: int,
    ) -> Optional[dict]:
        """Return an existing matching shadow without allocating or mutating tables."""
        key = (
            id(cache_manager),
            id(table_owner),
            int(dev_bt.data_ptr()),
            int(dev_ix.data_ptr()),
        )
        shadow = cls._GLOBAL_IX_BT_SHADOWS.get(key)
        if shadow is None:
            return None
        bt_storage = dev_bt.untyped_storage()
        ix_storage = dev_ix.untyped_storage()
        if (
            shadow["cols"] != int(dev_bt.shape[1])
            or shadow["ix_cols"] != int(dev_ix.shape[1])
            or shadow["dev_rows"] != int(dev_bt.shape[0])
            or shadow["bt_dtype"] != dev_bt.dtype
            or shadow["ix_dtype"] != dev_ix.dtype
            or shadow["bt_device"] != dev_bt.device
            or shadow["ix_device"] != dev_ix.device
            or shadow["bt_storage_ptr"] != int(bt_storage.data_ptr())
            or shadow["ix_storage_ptr"] != int(ix_storage.data_ptr())
            or shadow["bt_storage_nbytes"] != int(bt_storage.nbytes())
            or shadow["ix_storage_nbytes"] != int(ix_storage.nbytes())
            or shadow["num_blocks_total"] != num_blocks_total
            or shadow["page_scale"] != page_scale
            or shadow["mgr_ref"]() is not cache_manager
            or shadow["pool_ref"]() is not table_owner
        ):
            return None
        return shadow

    @classmethod
    def _publish_global_ix_bt_shadow(
        cls,
        shadow: dict,
        cache_manager: object,
        table_owner: object,
    ) -> None:
        """Publish ``shadow`` into ``_GLOBAL_IX_BT_SHADOWS`` while enforcing the entry cap."""
        key = shadow["key"]
        cls._pop_global_ix_bt_shadow(key)
        mgr_id = id(cache_manager)
        owner_id = id(table_owner)
        for old_key in list(cls._GLOBAL_IX_BT_SHADOWS):
            if old_key[0] == mgr_id and old_key[1] == owner_id:
                cls._pop_global_ix_bt_shadow(old_key)
        if len(cls._GLOBAL_IX_BT_SHADOWS) >= cls._MAX_GLOBAL_SHADOWS:
            dead_keys = [
                k
                for k, v in cls._GLOBAL_IX_BT_SHADOWS.items()
                if v["mgr_ref"]() is None or v["pool_ref"]() is None
            ]
            for dk in dead_keys:
                cls._pop_global_ix_bt_shadow(dk)
            while len(cls._GLOBAL_IX_BT_SHADOWS) >= cls._MAX_GLOBAL_SHADOWS:
                cls._pop_global_ix_bt_shadow(next(iter(cls._GLOBAL_IX_BT_SHADOWS)))
        cls._GLOBAL_IX_BT_SHADOWS[key] = shadow
        fin_mgr = weakref.finalize(cache_manager, cls._pop_global_ix_bt_shadow, key)
        fin_pool = weakref.finalize(table_owner, cls._pop_global_ix_bt_shadow, key)
        shadow["finalizers"] = (fin_mgr, fin_pool)

    @classmethod
    def _get_or_create_ix_bt_shadow(
        cls,
        cache_manager: object,
        table_owner: object,
        dev_bt: torch.Tensor,
        dev_ix: torch.Tensor,
        cap: int,
        *,
        num_blocks_total: int,
        page_scale: int,
        existing_shadow: Optional[dict] = None,
        publish: bool = True,
    ) -> tuple[dict, bool]:
        """Return ``(shadow, created_fresh)`` tracking ``block_table`` and indexer offsets."""
        key = (
            id(cache_manager),
            id(table_owner),
            int(dev_bt.data_ptr()),
            int(dev_ix.data_ptr()),
        )
        cols = int(dev_bt.shape[1])
        ix_cols = int(dev_ix.shape[1])
        cur_dev_rows = int(dev_bt.shape[0])
        bt_storage = dev_bt.untyped_storage()
        ix_storage = dev_ix.untyped_storage()
        bt_storage_ptr = int(bt_storage.data_ptr())
        ix_storage_ptr = int(ix_storage.data_ptr())
        bt_storage_nbytes = int(bt_storage.nbytes())
        ix_storage_nbytes = int(ix_storage.nbytes())
        shadow = (
            existing_shadow
            if existing_shadow is not None
            else (
                cls._lookup_valid_ix_bt_shadow(
                    cache_manager,
                    table_owner,
                    dev_bt,
                    dev_ix,
                    num_blocks_total=num_blocks_total,
                    page_scale=page_scale,
                )
                if publish
                else None
            )
        )
        if shadow is None:
            alloc_cap = max(cap, cur_dev_rows)
            with torch.inference_mode(False):
                bt_t = torch.full((alloc_cap, cols), -1, dtype=dev_bt.dtype, device="cpu")
                ix_t = torch.zeros((alloc_cap, ix_cols), dtype=dev_ix.dtype, device="cpu")
            shadow = {
                "key": key,
                "cap": alloc_cap,
                "cols": cols,
                "ix_cols": ix_cols,
                "dev_rows": cur_dev_rows,
                "populated_rows": 0,
                "bt_dtype": dev_bt.dtype,
                "ix_dtype": dev_ix.dtype,
                "bt_device": dev_bt.device,
                "ix_device": dev_ix.device,
                "bt_storage_ptr": bt_storage_ptr,
                "ix_storage_ptr": ix_storage_ptr,
                "bt_storage_nbytes": bt_storage_nbytes,
                "ix_storage_nbytes": ix_storage_nbytes,
                "num_blocks_total": num_blocks_total,
                "page_scale": page_scale,
                "last_host_ix_ref": None,
                "mgr_ref": weakref.ref(cache_manager),
                "pool_ref": weakref.ref(table_owner),
                "bt_t": bt_t,
                "bt_np": bt_t.numpy(),
                "ix_t": ix_t,
                "ix_np": ix_t.numpy(),
                "rows_state": [None] * alloc_cap,
                "finalizers": (),
            }
            if publish:
                dev_ix.zero_()
                dev_bt.fill_(-1)
                cls._publish_global_ix_bt_shadow(shadow, cache_manager, table_owner)
            return shadow, True

        if shadow["cap"] < cap:
            new_cap = max(cap, cur_dev_rows, shadow["cap"] * 2)
            with torch.inference_mode(False):
                new_bt_t = torch.full((new_cap, cols), -1, dtype=dev_bt.dtype, device="cpu")
                new_ix_t = torch.zeros((new_cap, ix_cols), dtype=dev_ix.dtype, device="cpu")
                old_cap = shadow["cap"]
                new_bt_t[:old_cap].copy_(shadow["bt_t"])
                new_ix_t[:old_cap].copy_(shadow["ix_t"])
            shadow["bt_t"] = new_bt_t
            shadow["bt_np"] = new_bt_t.numpy()
            shadow["ix_t"] = new_ix_t
            shadow["ix_np"] = new_ix_t.numpy()
            shadow["rows_state"].extend([None] * (new_cap - old_cap))
            shadow["cap"] = new_cap
        return shadow, False

    def _try_incremental_prepare_indexer_k_cache(
        self,
        num_blocks_per_seq: torch.Tensor,
        max_blocks_used: int,
        *,
        backing_info: tuple[object, bool, bool, bool, bool],
    ) -> bool:
        """Incrementally update ``block_table`` and ``indexer_k_cache_block_offsets``.

        Compares the current per-request block rows in ``kv_cache_manager`` against
        a host shadow and uploads only changed spans through contiguous slices of
        an owner-scoped 1D staging ring and the two named DSA ``CopySite``s.
        Returns False when preconditions are not met so the caller runs the full
        refresh path.
        """
        if not getattr(self, "_use_incremental_ix_bt_shadow", True):
            return False
        if getattr(self, "_snapshot_draft_host_copies", False):
            return False
        if device_copy.merges_now(CopySite.DSA_BLOCK_TABLE) or device_copy.merges_now(
            CopySite.DSA_INDEXER_BLOCK_OFFSETS
        ):
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        table_owner, is_exclusive, is_byte_preserving, has_overlap, is_proven_private = backing_info
        if not is_exclusive or not is_byte_preserving or has_overlap:
            return False
        cache_manager = self.kv_cache_manager
        if (
            cache_manager is None
            or self.enable_helix
            or self.beam_width != 1
            or self.num_seqs <= 0
            or self.request_ids is None
            or len(self.request_ids) != self.num_seqs
            or getattr(cache_manager, "_has_windowed_layer_groups", False)
        ):
            return False
        host_off = getattr(cache_manager, "host_kv_cache_block_offsets", None)
        index_mapper = getattr(cache_manager, "index_mapper", None)
        num_blocks_total = getattr(cache_manager, "num_blocks", None)
        if num_blocks_total is None:
            num_blocks_total = getattr(cache_manager, "blocks_in_primary_pool", None)
        page_scale = getattr(cache_manager, "indexer_k_cache_page_scale", None)
        kv_cache_map = getattr(cache_manager, "kv_cache_map", None)
        if (
            host_off is None
            or index_mapper is None
            or num_blocks_total is None
            or page_scale is None
            or not isinstance(kv_cache_map, dict)
            or hasattr(cache_manager, "_attention_pool_id")
            or getattr(cache_manager, "_use_per_layer_page_tables", False)
            or not isinstance(host_off, torch.Tensor)
            or host_off.ndim != 4
            or host_off.device.type != "cpu"
        ):
            return False
        dev_ix = self.indexer_k_cache_block_offsets
        dev_bt = self.block_table
        self_host_ix = self.host_indexer_k_cache_block_offsets
        if (
            dev_ix is None
            or dev_bt is None
            or self_host_ix is None
            or dev_ix.ndim != 2
            or dev_bt.ndim != 2
            or dev_ix.shape != dev_bt.shape
            or self_host_ix.shape != dev_ix.shape
            or dev_ix.dtype != torch.int32
            or dev_bt.dtype != torch.int32
            or self_host_ix.dtype != torch.int32
            or not dev_ix.is_contiguous()
            or not dev_bt.is_contiguous()
            or dev_bt.shape[0] < self.num_seqs
        ):
            return False
        src_np = host_off.numpy()
        if src_np.dtype != np.int32:
            return False
        max_cols = int(src_np.shape[3])
        if max_cols <= 0 or max_cols > int(dev_bt.shape[1]) or max_blocks_used > max_cols:
            return False
        max_beam_width = int(getattr(cache_manager, "max_beam_width", 1))
        if hasattr(index_mapper, "get_index"):
            try:
                copy_idx = [
                    int(index_mapper.get_index(rid)) * max_beam_width for rid in self.request_ids
                ]
            except (KeyError, RuntimeError):
                return False
        else:
            raw_copy_idx = index_mapper.get_copy_index(list(self.request_ids), self.num_contexts, 1)
            if raw_copy_idx is None or len(raw_copy_idx) != self.num_seqs:
                return False
            copy_idx = (
                raw_copy_idx.tolist()
                if isinstance(raw_copy_idx, torch.Tensor)
                else [int(r) for r in raw_copy_idx]
            )
        src_max_row = int(src_np.shape[1])
        for row_i in copy_idx:
            if row_i < 0 or row_i >= src_max_row:
                return False

        num_seqs = self.num_seqs
        num_blocks_i = int(num_blocks_total)
        scale_i = int(page_scale)
        nb_list = num_blocks_per_seq[:num_seqs].tolist()
        req_ids = self.request_ids

        # Look up any existing shadow BEFORE allocating or touching destination tables.
        existing_shadow = self._lookup_valid_ix_bt_shadow(
            cache_manager,
            table_owner,
            dev_bt,
            dev_ix,
            num_blocks_total=num_blocks_i,
            page_scale=scale_i,
        )
        ex_rows_state = existing_shadow["rows_state"] if existing_shadow is not None else None
        ex_bt_np = existing_shadow["bt_np"] if existing_shadow is not None else None
        ex_ix_np = existing_shadow["ix_np"] if existing_shadow is not None else None
        memcmp_fn = _LIBC_MEMCMP
        src_base_ptr = int(src_np.ctypes.data)
        src_row_stride_bytes = int(src_np.strides[1])
        can_memcmp = (
            memcmp_fn is not None
            and ex_bt_np is not None
            and src_np.strides[3] == 4
            and ex_bt_np.strides[1] == 4
        )
        sh_bt_base_ptr = int(ex_bt_np.ctypes.data) if ex_bt_np is not None else 0
        sh_bt_row_stride_bytes = int(ex_bt_np.strides[0]) if ex_bt_np is not None else 0

        # Classify every active row and reject ambiguous widths or negative/OOB IDs
        # before creating/growing a shadow or modifying either device table.
        actions: list[tuple[int, int, int, int, int, int]] = []
        for s in range(num_seqs):
            row_i = copy_idx[s]
            n_bt = min(int(nb_list[s]), max_cols)
            kv_entry = kv_cache_map.get(req_ids[s])
            alloc_blocks = getattr(kv_entry, "num_blocks", None) if kv_entry is not None else None
            if alloc_blocks is None:
                return False
            alloc_i = int(alloc_blocks)
            if alloc_i < 0 or n_bt > alloc_i:
                return False
            n_ix = min(alloc_i if alloc_i > n_bt else n_bt, max_cols)
            src_row = src_np[0, row_i, 0]
            prev = (
                ex_rows_state[s] if ex_rows_state is not None and s < len(ex_rows_state) else None
            )
            if prev is not None and ex_bt_np is not None and ex_ix_np is not None:
                p_row_i, p_bt, p_ix = prev
                if p_row_i == row_i and n_bt >= p_bt and n_ix >= p_ix:
                    if p_bt == 0:
                        prefix_same = True
                    elif can_memcmp:
                        prefix_same = (
                            memcmp_fn(
                                src_base_ptr + row_i * src_row_stride_bytes,
                                sh_bt_base_ptr + s * sh_bt_row_stride_bytes,
                                p_bt * 4,
                            )
                            == 0
                        )
                    else:
                        prefix_same = bool(np.array_equal(src_row[:p_bt], ex_bt_np[s, :p_bt]))
                    if prefix_same and p_ix > p_bt:
                        prefix_same = bool(
                            np.array_equal(
                                np.maximum(src_row[p_bt:p_ix], 0) * scale_i,
                                ex_ix_np[s, p_bt:p_ix],
                            )
                        )
                    if prefix_same:
                        has_oob = False
                        for col in range(p_bt, n_bt):
                            val = int(src_row[col])
                            if val < 0 or val >= num_blocks_i:
                                has_oob = True
                                break
                        if not has_oob and n_ix > n_bt:
                            ix_lo = p_ix if p_ix > n_bt else n_bt
                            for col in range(ix_lo, n_ix):
                                val = int(src_row[col])
                                if val < 0 or val >= num_blocks_i:
                                    has_oob = True
                                    break
                        if has_oob:
                            return False
                        actions.append((0, row_i, n_bt, n_ix, p_bt, p_ix))
                        continue
            row_len = n_ix if n_ix > n_bt else n_bt
            if row_len > 0 and (
                int(src_row[:row_len].min()) < 0 or int(src_row[:row_len].max()) >= num_blocks_i
            ):
                return False
            actions.append((1, row_i, n_bt, n_ix, prev[1] if prev else 0, prev[2] if prev else 0))

        # Order pending producer writes before updating or verifying reused prefixes.
        if device_copy.is_open():
            device_copy.barrier()
        invalidated_overlap = False
        if not is_proven_private:
            invalidated_overlap = self._order_and_invalidate_overlapping_writers(
                table_owner, dev_bt, dev_ix, has_overlap=False
            )
        if existing_shadow is not None and invalidated_overlap:
            return False
        copy_state = self._get_copy_state(create=False, owner=table_owner)
        if copy_state is not None:
            copy_state.copies.invalidate(dev_bt)
            copy_state.copies.invalidate(dev_ix)

        min_cap = int(dev_bt.shape[0])
        shadow, created_fresh = self._get_or_create_ix_bt_shadow(
            cache_manager,
            table_owner,
            dev_bt,
            dev_ix,
            min_cap,
            num_blocks_total=num_blocks_i,
            page_scale=scale_i,
            existing_shadow=existing_shadow,
            publish=False,
        )

        sh_bt_np = shadow["bt_np"]
        sh_ix_np = shadow["ix_np"]
        rows_state = shadow["rows_state"]
        host_ix_np = self_host_ix.numpy()
        local_populated = self._get_local_host_ix_populated_rows(self_host_ix)
        last_host_ref = shadow["last_host_ix_ref"]
        last_host_ix = last_host_ref() if last_host_ref is not None else None
        same_host_ix = (
            (not created_fresh) and (local_populated is not None) and (last_host_ix is self_host_ix)
        )

        # Choose sparse vs bulk independently per table by dirty rows and dirty bytes.
        n_dirty_ix = 0
        dirty_ix_elems = 0
        bulk_ix_w = 0
        n_dirty_bt = 0
        dirty_bt_elems = 0
        bulk_bt_w = 0
        for kind, _row_i, n_bt, n_ix, p_bt, p_ix in actions:
            row_ix_hi = max(n_ix, p_ix, n_bt, p_bt)
            if row_ix_hi > bulk_ix_w:
                bulk_ix_w = row_ix_hi
            row_bt_hi = n_bt if n_bt > p_bt else p_bt
            if row_bt_hi > bulk_bt_w:
                bulk_bt_w = row_bt_hi
            if kind == 1:
                if row_ix_hi > 0:
                    n_dirty_ix += 1
                    dirty_ix_elems += row_ix_hi
                if row_bt_hi > 0:
                    n_dirty_bt += 1
                    dirty_bt_elems += row_bt_hi
            else:
                if n_ix > p_ix:
                    n_dirty_ix += 1
                    dirty_ix_elems += n_ix - p_ix
                if n_bt > p_bt:
                    n_dirty_bt += 1
                    dirty_bt_elems += n_bt - p_bt

        bulk_thresh = self._BULK_DIRTY_ROWS_THRESHOLD
        use_bulk_ix = (
            n_dirty_ix > 0
            and bulk_ix_w > 0
            and (n_dirty_ix >= bulk_thresh or dirty_ix_elems * 2 >= num_seqs * bulk_ix_w)
        )
        use_bulk_bt = (
            n_dirty_bt > 0
            and bulk_bt_w > 0
            and (n_dirty_bt >= bulk_thresh or dirty_bt_elems * 2 >= num_seqs * bulk_bt_w)
        )
        need_ix_elems = (num_seqs * bulk_ix_w) if use_bulk_ix else dirty_ix_elems
        need_bt_elems = (num_seqs * bulk_bt_w) if use_bulk_bt else dirty_bt_elems

        # Scan only up to the last successfully populated row extent for retirement.
        clr_max_bt = 0
        clr_max_ix = 0
        clr_hi_row = num_seqs
        prev_populated = int(shadow["populated_rows"])
        scan_hi = min(prev_populated, len(rows_state), int(dev_bt.shape[0]))
        for s in range(num_seqs, scan_hi):
            prev = rows_state[s]
            if prev is not None:
                _, p_bt, p_ix = prev
                if p_bt > clr_max_bt:
                    clr_max_bt = p_bt
                if p_ix > clr_max_ix:
                    clr_max_ix = p_ix
                clr_hi_row = s + 1

        # Submit all uploads and shrink fills before publishing rows_state;
        # on any error, keep queued sources event-protected and invalidate state.
        table_storage_ptrs = {
            int(dev_bt.untyped_storage().data_ptr()),
            int(dev_ix.untyped_storage().data_ptr()),
        }
        use_runtime_2d = None if table_owner is not self else False
        wrote_gpu = False
        recorded_writer = False
        try:
            if created_fresh:
                wrote_gpu = True
                dev_ix.zero_()
                dev_bt.fill_(-1)
            if need_bt_elems > 0 or need_ix_elems > 0:
                ring = self._get_owner_staging_ring(table_owner, dev_bt, dev_ix)
                with ring.checkout(dev_bt.device) as slot:
                    slot.reserve(need_bt_elems, need_ix_elems)

                    if use_bulk_ix:
                        row_indices = [a[1] for a in actions]
                        raw_ix = src_np[0, row_indices, 0, :bulk_ix_w]
                        sh_ix_slice = sh_ix_np[:num_seqs, :bulk_ix_w]
                        sh_ix_slice[:] = np.maximum(raw_ix, 0) * scale_i
                        for s, (_kind, _row_i, _n_bt, n_ix, _p_bt, _p_ix) in enumerate(actions):
                            if n_ix < bulk_ix_w:
                                sh_ix_slice[s, n_ix:bulk_ix_w] = 0
                        host_ix_np[:num_seqs, :bulk_ix_w] = sh_ix_slice
                        if not same_host_ix and bulk_ix_w < max_cols:
                            host_ix_np[:num_seqs, bulk_ix_w:max_cols] = sh_ix_np[
                                :num_seqs, bulk_ix_w:max_cols
                            ]
                        stage_ix = slot.alloc_ix_2d(num_seqs, bulk_ix_w)
                        stage_ix.numpy()[:] = sh_ix_slice
                        slot.submitted = True
                        wrote_gpu = True
                        _async_h2d_copy(
                            dev_ix[:num_seqs, :bulk_ix_w],
                            stage_ix,
                            site=CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                            use_runtime_2d=use_runtime_2d,
                        )
                    elif n_dirty_ix > 0:
                        for s, (kind, row_i, n_bt, n_ix, p_bt, p_ix) in enumerate(actions):
                            src_row = src_np[0, row_i, 0]
                            if kind == 1:
                                row_len = max(n_ix, p_ix, n_bt, p_bt)
                                if row_len > 0:
                                    sh_ix_np[s, :row_len] = (
                                        np.maximum(src_row[:row_len], 0) * scale_i
                                    )
                                    if n_ix < row_len:
                                        sh_ix_np[s, n_ix:row_len] = 0
                                    if same_host_ix:
                                        host_ix_np[s, :row_len] = sh_ix_np[s, :row_len]
                                    stage_ix = slot.alloc_ix_1d(row_len)
                                    stage_ix.numpy()[:] = sh_ix_np[s, :row_len]
                                    slot.submitted = True
                                    wrote_gpu = True
                                    _async_h2d_copy(
                                        dev_ix[s, :row_len],
                                        stage_ix,
                                        site=CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                                    )
                            elif n_ix > p_ix:
                                cnt = n_ix - p_ix
                                if cnt == 1:
                                    val = int(src_row[p_ix])
                                    sval = (val if val > 0 else 0) * scale_i
                                    sh_ix_np[s, p_ix] = sval
                                    host_ix_np[s, p_ix] = sval
                                    stage_ix = slot.alloc_ix_1d(1)
                                    stage_ix[0] = sval
                                else:
                                    vals = np.maximum(src_row[p_ix:n_ix], 0) * scale_i
                                    sh_ix_np[s, p_ix:n_ix] = vals
                                    host_ix_np[s, p_ix:n_ix] = vals
                                    stage_ix = slot.alloc_ix_1d(cnt)
                                    stage_ix.numpy()[:] = vals
                                slot.submitted = True
                                wrote_gpu = True
                                _async_h2d_copy(
                                    dev_ix[s, p_ix:n_ix],
                                    stage_ix,
                                    site=CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                                )

                    if use_bulk_bt:
                        row_indices = [a[1] for a in actions]
                        raw_bt = src_np[0, row_indices, 0, :bulk_bt_w]
                        sh_bt_slice = sh_bt_np[:num_seqs, :bulk_bt_w]
                        sh_bt_slice[:] = raw_bt
                        for s, (_kind, _row_i, n_bt, _n_ix, _p_bt, _p_ix) in enumerate(actions):
                            if n_bt < bulk_bt_w:
                                sh_bt_slice[s, n_bt:bulk_bt_w] = -1
                        stage_bt = slot.alloc_bt_2d(num_seqs, bulk_bt_w)
                        stage_bt.numpy()[:] = sh_bt_slice
                        slot.submitted = True
                        wrote_gpu = True
                        _async_h2d_copy(
                            dev_bt[:num_seqs, :bulk_bt_w],
                            stage_bt,
                            site=CopySite.DSA_BLOCK_TABLE,
                            use_runtime_2d=use_runtime_2d,
                        )
                    elif n_dirty_bt > 0:
                        for s, (kind, row_i, n_bt, _n_ix, p_bt, _p_ix) in enumerate(actions):
                            src_row = src_np[0, row_i, 0]
                            if kind == 1:
                                bt_w = n_bt if n_bt > p_bt else p_bt
                                if bt_w > 0:
                                    if n_bt > 0:
                                        sh_bt_np[s, :n_bt] = src_row[:n_bt]
                                    if n_bt < bt_w:
                                        sh_bt_np[s, n_bt:bt_w] = -1
                                    stage_bt = slot.alloc_bt_1d(bt_w)
                                    stage_bt.numpy()[:] = sh_bt_np[s, :bt_w]
                                    slot.submitted = True
                                    wrote_gpu = True
                                    _async_h2d_copy(
                                        dev_bt[s, :bt_w],
                                        stage_bt,
                                        site=CopySite.DSA_BLOCK_TABLE,
                                    )
                            elif n_bt > p_bt:
                                cnt = n_bt - p_bt
                                if cnt == 1:
                                    val = int(src_row[p_bt])
                                    sh_bt_np[s, p_bt] = val
                                    stage_bt = slot.alloc_bt_1d(1)
                                    stage_bt[0] = val
                                else:
                                    vals = src_row[p_bt:n_bt]
                                    sh_bt_np[s, p_bt:n_bt] = vals
                                    stage_bt = slot.alloc_bt_1d(cnt)
                                    stage_bt.numpy()[:] = vals
                                slot.submitted = True
                                wrote_gpu = True
                                _async_h2d_copy(
                                    dev_bt[s, p_bt:n_bt],
                                    stage_bt,
                                    site=CopySite.DSA_BLOCK_TABLE,
                                )

            # Keep switched or freshly rebuilt host mirrors current; limit tail clearing
            # to rows previously populated in this mirror when its extent is known.
            if not same_host_ix:
                if not use_bulk_ix:
                    host_ix_np[:num_seqs, :max_cols] = sh_ix_np[:num_seqs, :max_cols]
                dev_rows = int(dev_bt.shape[0])
                tail_hi = dev_rows if local_populated is None else min(local_populated, dev_rows)
                if tail_hi > num_seqs:
                    host_ix_np[num_seqs:tail_hi, :max_cols] = 0

            # Clean trailing rows with ordered device fills (avoids staging slot checkout
            # and constant PCIe H2D traffic on clean shrinks).
            if clr_hi_row > num_seqs:
                if clr_max_ix > 0:
                    wrote_gpu = True
                    dev_ix[num_seqs:clr_hi_row, :clr_max_ix].zero_()
                    sh_ix_np[num_seqs:clr_hi_row, :clr_max_ix] = 0
                    if same_host_ix:
                        host_clr_hi = (
                            clr_hi_row
                            if local_populated is None
                            else min(clr_hi_row, local_populated)
                        )
                        if host_clr_hi > num_seqs:
                            host_ix_np[num_seqs:host_clr_hi, :clr_max_ix] = 0
                if clr_max_bt > 0:
                    wrote_gpu = True
                    dev_bt[num_seqs:clr_hi_row, :clr_max_bt].fill_(-1)
                    sh_bt_np[num_seqs:clr_hi_row, :clr_max_bt] = -1

            if wrote_gpu and not is_proven_private:
                recorded_writer = True
                self._record_writer_access(table_owner, dev_bt, dev_ix)
        except BaseException:
            self._mark_local_host_ix_extent_unknown()
            self._invalidate_shadows_for_storages(table_storage_ptrs)
            if self._GLOBAL_IX_BT_SHADOWS.get(shadow["key"]) is shadow:
                self._pop_global_ix_bt_shadow(shadow["key"])
            if copy_state is not None:
                copy_state.copies.invalidate(dev_bt)
                copy_state.copies.invalidate(dev_ix)
                copy_state.clear_clamped(dev_ix)
            if wrote_gpu and not is_proven_private and not recorded_writer:
                try:
                    self._record_writer_access(table_owner, dev_bt, dev_ix)
                except Exception:
                    pass
            raise

        # Commit shadow state only after every upload and cleanup op has been accepted.
        for s, (_kind, row_i, n_bt, n_ix, _p_bt, _p_ix) in enumerate(actions):
            rows_state[s] = (row_i, n_bt, n_ix)
        for s in range(num_seqs, clr_hi_row):
            rows_state[s] = None
        shadow["populated_rows"] = num_seqs
        shadow["last_host_ix_ref"] = weakref.ref(self_host_ix)
        self._set_local_host_ix_populated_rows(self_host_ix, num_seqs)
        if created_fresh:
            self._publish_global_ix_bt_shadow(shadow, cache_manager, table_owner)
        if copy_state is not None:
            copy_state.record_clamped(dev_ix)

        # Report reused prefixes through the two named CopySites after pending writes land
        # so TLLM_DEVICE_COPY_CHECK=1 (or an active copier) validates skipped device pages.
        if device_copy.CHECK_MODE or device_copy._active.get() is not None:
            if not use_bulk_ix:
                reused_ix = [(s, a[5]) for s, a in enumerate(actions) if a[0] == 0 and a[5] > 0]
                if reused_ix:
                    first_p_ix = reused_ix[0][1]
                    if len(reused_ix) == num_seqs and all(p == first_p_ix for _, p in reused_ix):
                        device_copy.copy(
                            CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                            dev_ix[:num_seqs, :first_p_ix],
                            shadow["ix_t"][:num_seqs, :first_p_ix],
                            unchanged=True,
                        )
                    else:
                        for s, p_ix in reused_ix:
                            device_copy.copy(
                                CopySite.DSA_INDEXER_BLOCK_OFFSETS,
                                dev_ix[s, :p_ix],
                                shadow["ix_t"][s, :p_ix],
                                unchanged=True,
                            )
            if not use_bulk_bt:
                reused_bt = [(s, a[4]) for s, a in enumerate(actions) if a[0] == 0 and a[4] > 0]
                if reused_bt:
                    first_p_bt = reused_bt[0][1]
                    if len(reused_bt) == num_seqs and all(p == first_p_bt for _, p in reused_bt):
                        device_copy.copy(
                            CopySite.DSA_BLOCK_TABLE,
                            dev_bt[:num_seqs, :first_p_bt],
                            shadow["bt_t"][:num_seqs, :first_p_bt],
                            unchanged=True,
                        )
                    else:
                        for s, p_bt in reused_bt:
                            device_copy.copy(
                                CopySite.DSA_BLOCK_TABLE,
                                dev_bt[s, :p_bt],
                                shadow["bt_t"][s, :p_bt],
                                unchanged=True,
                            )
        return True

    def prepare_for_indexer_k_cache(self):
        if self.kv_cache_manager is None:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare_for_indexer_k_cache() cannot run during CUDA-graph capture; "
                "prepare metadata before graph capture or replay."
            )

        # Build block_table for topk_indices conversion (actual block allocation)
        cached_token_lens = torch.tensor(
            self.kv_cache_params.num_cached_tokens_per_seq,
            dtype=torch.int,
            device="cpu",
        )
        if self.enable_helix:
            active_rank = ~self.helix_is_inactive_rank_cpu[: self.num_seqs]
            kv_lens = cached_token_lens.clone()
            kv_lens[active_rank] += self.seq_lens_kv[active_rank]
        else:
            kv_lens = cached_token_lens + self.seq_lens_kv
        tokens_per_block = self.kv_cache_manager.tokens_per_block
        if self._draft_alloc_cap and self.num_seqs and not self.enable_helix:
            # Ordinary MTP keeps the allocation stride even when the packed target shrinks.
            # Draft passes can also extend a newly admitted context before the next upload.
            cap = self._draft_alloc_cap
            if self.num_contexts:
                kv_lens[: self.num_contexts] += cap
            if self.num_generations:
                gen = slice(self.num_contexts, self.num_seqs)
                extra = self.kv_cache_params.num_extra_kv_tokens or 0
                if self.is_ragged_verify or self.max_gen_seq_len < 1 + cap:
                    kv_lens[gen] = cached_token_lens[gen] + 1 + cap
                if extra > 0:
                    kv_lens[gen] += extra
        num_blocks_per_seq = (kv_lens[: self.num_seqs] + tokens_per_block - 1) // tokens_per_block
        dev_bt = getattr(self, "block_table", None)
        max_blocks_used = int(num_blocks_per_seq.max().item()) if self.num_seqs > 0 else 1
        if dev_bt is not None:
            max_blocks_used = min(max_blocks_used, int(dev_bt.shape[1]))

        dev_ix = getattr(self, "indexer_k_cache_block_offsets", None)
        if dev_bt is not None and dev_ix is not None:
            inc_backing = self._resolve_table_backing(dev_bt, dev_ix, for_incremental=True)
            if self._try_incremental_prepare_indexer_k_cache(
                num_blocks_per_seq, max_blocks_used, backing_info=inc_backing
            ):
                return
            full_backing = self._resolve_table_backing(dev_bt, dev_ix, for_incremental=False)
        else:
            full_backing = None

        # Keep physical slots for the primary-pool TopK conversion below.
        # Preserve the full indexer mapping for non-speculative and specialized backends.
        if (
            self._draft_alloc_cap
            and not self.enable_helix
            and type(self) is DSAtrtllmAttentionMetadata
            and type(self.kv_cache_manager) in (DSACacheManager, DSACacheManagerV2)
        ):
            pool_indices = self._update_indexer_k_cache_block_offsets(
                max_blocks_used, backing_info=full_backing
            )
        else:
            pool_indices = self._update_indexer_k_cache_block_offsets(backing_info=full_backing)
        max_blocks_used = min(max_blocks_used, pool_indices.shape[1])
        if self.num_seqs <= 0 or max_blocks_used <= 0:
            return
        if full_backing is not None:
            table_owner, is_exclusive, is_byte_preserving, has_overlap, is_proven_private = (
                full_backing
            )
        else:
            table_owner = self.cuda_graph_buffers if self.cuda_graph_buffers is not None else self
            is_exclusive = False
            is_byte_preserving = False
            has_overlap = False
            is_proven_private = False
        force_rebuild = (not is_exclusive) or (not is_byte_preserving) or has_overlap
        is_draft_snapshot = getattr(self, "_snapshot_draft_host_copies", False)
        use_pool_buffer = not is_draft_snapshot and device_copy.merges_now(CopySite.DSA_BLOCK_TABLE)
        dst = self.block_table[: self.num_seqs, :max_blocks_used]
        pad_cols = torch.arange(max_blocks_used, dtype=num_blocks_per_seq.dtype)
        pad_mask = pad_cols.unsqueeze(0) >= num_blocks_per_seq[: self.num_seqs].unsqueeze(1)
        if use_pool_buffer:
            # CopyPlan tracks unchanged/changed-span uploads through DeviceCopyBuffer
            # when DSA_BLOCK_TABLE merges into an open pack.
            with torch.inference_mode(False):
                host_block_table = torch.empty(
                    (pool_indices.shape[0], max_blocks_used),
                    dtype=pool_indices.dtype,
                    pin_memory=False,
                )
            host_block_table.copy_(pool_indices[:, :max_blocks_used])
            host_block_table.masked_fill_(pad_mask, -1)
            state = self._get_copy_state(create=True, owner=table_owner)
            assert state is not None
            state.copies.update(
                self.block_table,
                CopySite.DSA_BLOCK_TABLE,
                host_block_table,
                view=dst,
                changed_span=True,
                pin_memory=prefer_pinned(),
                force=force_rebuild,
            )
            if not is_proven_private and dev_bt is not None and dev_ix is not None:
                self._record_writer_access(table_owner, dev_bt, dev_ix)
            return

        state = self._get_copy_state(create=False, owner=table_owner)
        if state is not None:
            state.copies.invalidate(self.block_table)

        def _emit_primary_h2d(
            src_bt: torch.Tensor, *, site: Optional[object], use_rt_2d: Optional[bool]
        ) -> None:
            try:
                _async_h2d_copy(dst, src_bt, site=site, use_runtime_2d=use_rt_2d)
            except BaseException:
                if dev_bt is not None and dev_ix is not None:
                    self._invalidate_shadows_for_storages(
                        {
                            int(dev_bt.untyped_storage().data_ptr()),
                            int(dev_ix.untyped_storage().data_ptr()),
                        }
                    )
                if state is not None:
                    state.copies.invalidate(self.block_table)
                if not is_proven_private and dev_bt is not None and dev_ix is not None:
                    try:
                        self._record_writer_access(table_owner, dev_bt, dev_ix)
                    except Exception:
                        pass
                raise

        # pool_indices already has correct values; set padding to -1 in a contiguous
        # host view from the owner-scoped staging ring (or a private per-call source).
        n_elems = int(self.num_seqs) * max_blocks_used
        if is_exclusive and not is_draft_snapshot and dev_ix is not None:
            ring = self._get_owner_staging_ring(table_owner, self.block_table, dev_ix)
            with ring.checkout(self.block_table.device) as slot:
                slot.reserve(n_elems, 0)
                host_bt = slot.alloc_bt_2d(self.num_seqs, max_blocks_used)
                host_bt.copy_(pool_indices[: self.num_seqs, :max_blocks_used])
                host_bt.masked_fill_(pad_mask, -1)
                if device_copy.is_open():
                    device_copy.barrier()
                slot.submitted = True
                _emit_primary_h2d(
                    host_bt,
                    site=CopySite.DSA_BLOCK_TABLE,
                    use_rt_2d=(None if table_owner is not self else False),
                )
        else:
            pin = bool(self.block_table.is_cuda and prefer_pinned())
            with torch.inference_mode(False):
                host_bt = torch.empty(
                    (self.num_seqs, max_blocks_used),
                    dtype=self.block_table.dtype,
                    device="cpu",
                    pin_memory=pin,
                )
            host_bt.copy_(pool_indices[: self.num_seqs, :max_blocks_used])
            host_bt.masked_fill_(pad_mask, -1)
            if device_copy.is_open():
                device_copy.barrier()
            # Keep PyTorch host-allocator event tracking active for this local pinned source.
            # Draft snapshots stay eager (site=None) so target CopySite.DSA_BLOCK_TABLE packs
            # and draft copy recorders remain untouched.
            bt_site = None if is_draft_snapshot else CopySite.DSA_BLOCK_TABLE
            _emit_primary_h2d(host_bt, site=bt_site, use_rt_2d=False)
        if not is_proven_private and dev_bt is not None and dev_ix is not None:
            self._record_writer_access(table_owner, dev_bt, dev_ix)

    def prepare_for_skip_indexer(self, kv_lens: torch.Tensor):
        num_extra_kv_tokens = self.kv_cache_params.num_extra_kv_tokens
        if self.num_contexts > 0 and self.enable_indexer_skip:
            # Minus the number of extra KV tokens because when using one-model MTP, the
            # draft layers needs more KV tokens for the next draft forwards.
            self.skip_indexer_for_ctx_reqs = (
                kv_lens[: self.num_contexts].max().item()
                <= self.num_sparse_topk - num_extra_kv_tokens
            )
        else:
            self.skip_indexer_for_ctx_reqs = False

        if self.num_generations > 0 and self.enable_indexer_skip and not self.enable_helix:
            # Minus the number of extra KV tokens because when using one-model MTP, the
            # draft layers needs more KV tokens for the next draft forwards.
            self.skip_indexer_for_gen_reqs = (
                kv_lens[self.num_contexts : self.num_seqs].max().item()
                <= self.num_sparse_topk - num_extra_kv_tokens
            )
        else:
            self.skip_indexer_for_gen_reqs = False
        if self.dense_topk_on_device:
            self.prepare_dense_topk_indices(
                kv_lens.to(self.seq_lens_cuda.device, non_blocking=True), device=True
            )
        else:
            self.prepare_dense_topk_indices(kv_lens)

    def prepare_for_mla_rope_append(self, cached_token_lens: torch.Tensor, kv_lens: torch.Tensor):
        if self.num_contexts > 0:
            self.num_ctx_cached_tokens = cached_token_lens[: self.num_contexts].sum().item()
            self.num_ctx_mla_kv_tokens = kv_lens[: self.num_contexts].sum().item()
            self.max_ctx_kv_len = kv_lens[: self.num_contexts].max().item()
            self.max_ctx_seq_len = self.seq_lens[: self.num_contexts].max().item()
            # context cached token indptr
            torch.cumsum(
                cached_token_lens[: self.num_contexts],
                dim=0,
                dtype=torch.int64,
                out=self.host_ctx_cached_token_indptr[1 : self.num_contexts + 1],
            )
            self.ctx_cached_token_indptr[: self.num_contexts + 1].copy_(
                self.host_ctx_cached_token_indptr[: self.num_contexts + 1], non_blocking=True
            )
            # context kv indptr
            torch.cumsum(
                kv_lens[: self.num_contexts],
                dim=0,
                dtype=torch.int64,
                out=self.host_ctx_kv_indptr[1 : self.num_contexts + 1],
            )
            self.ctx_kv_indptr[: self.num_contexts + 1].copy_(
                self.host_ctx_kv_indptr[: self.num_contexts + 1], non_blocking=True
            )
        else:
            self.num_ctx_cached_tokens = 0
            self.num_ctx_mla_kv_tokens = 0
            self.max_ctx_kv_len = 0
            self.max_ctx_seq_len = 0

        if self.num_generations > 0:
            self.max_gen_seq_len = self.seq_lens[self.num_contexts : self.num_seqs].max().item()
            # generation cached token indptr
            torch.cumsum(
                cached_token_lens[self.num_contexts : self.num_seqs],
                dim=0,
                dtype=torch.int64,
                out=self.host_gen_cached_token_indptr[1 : self.num_generations + 1],
            )
            device_copy.copy(
                CopySite.DSA_GEN_CACHED_TOKEN_INDPTR,
                self.gen_cached_token_indptr[: self.num_generations + 1],
                self.host_gen_cached_token_indptr[: self.num_generations + 1],
            )
            # generation kv indptr
            torch.cumsum(
                kv_lens[self.num_contexts : self.num_seqs],
                dim=0,
                dtype=torch.int64,
                out=self.host_gen_kv_indptr[1 : self.num_generations + 1],
            )
            device_copy.copy(
                CopySite.DSA_GEN_KV_INDPTR,
                self.gen_kv_indptr[: self.num_generations + 1],
                self.host_gen_kv_indptr[: self.num_generations + 1],
            )
        else:
            self.max_gen_seq_len = 0

    def prepare_for_indices_conversion(self):
        # Build req_idx_per_token for topk_indices conversion
        # Use pinned staging buffer to avoid pageable H2D memcpy
        self.host_req_idx_per_token.numpy()[: self.num_tokens] = np.repeat(
            np.arange(self.num_seqs, dtype=np.int32), self.seq_lens.numpy()
        )
        device_copy.copy(
            CopySite.DSA_REQ_IDX_PER_TOKEN,
            self.req_idx_per_token[: self.num_tokens],
            self.host_req_idx_per_token[: self.num_tokens],
        )
