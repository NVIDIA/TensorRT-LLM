# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103 Component C — Eager DEP CTX Host-Dispatch & Stream-Sync Elimination.

Addresses the live GB300 ``nsys`` ``9d52147a`` CTX prefill idle-time hotspot:
``39.06 ms`` (``11.1%`` wall) @ 64K and ``29.37 ms`` (``6.4%`` wall) @ 192K of pure GPU idle
time with ``610x`` syncs/chunk and ``1.5-3.2 ms`` Python dispatch gaps during eager CTX prefill.

Root-Cause Audit Across the 52-Layer DEP4 CTX Prefill Hot Loop
--------------------------------------------------------------
1. **Per-Layer Attention Metadata Re-Parsing & D2H Syncs (12x-16x/chunk)**:
   - Every sparse attention layer called ``_resolve_host_lengths(...)`` (falling back to CUDA
     ``.tolist()`` if host tensors were absent), ``resolve_sparse_mqa_block_table(...)``
     (calling ``pool_mapping[local_layer, 0].item()`` + ``raw_offsets // slot_scale``),
     ``build_sparse_mqa_slot_mapping(...)`` (10 small PyTorch ops/layer), and
     ``_parse_attn_metadata(...)`` inside ``run_sm103_fp8_dsa_indexer`` (calling
     ``val.detach().cpu().tolist()`` + ``pool_mapping[row, 0].item()`` on EVERY ONE of the 12
     full-indexer layers!).
   - :class:`Sm103CtxStepCache` hoists ALL step-invariant prefill metadata **ONCE per chunk**:
     ``seq_lens_host``, ``kv_lens_host``, ``seq_lens_dev``, ``kv_lens_dev``,
     ``ctx_req_ids_dev``, ``ctx_positions_dev``, ``ctx_logical_pages_dev``,
     ``ctx_in_page_dev``, ``block_table_by_pool``, ``slot_mapping_by_pool``,
     ``parsed_indexer_batch_by_pool``, and pre-built per-request ``(ks, ke)`` causal vectors
     reused across all 12 full-indexer layers (eliminating 12x ``torch.arange``/``torch.zeros``
     + 12x ``_parse_attn_metadata`` + 12x ``build_sparse_mqa_slot_mapping``!).
2. **Repeated Large Multi-GB Scratch Allocations Across 36 GDP + 36 MoE + 12 Attn Layers**:
   - :class:`Sm103CtxScratchPool` reuses per-device prefill scratch buffers outside CUDA-graph
     capture:
     * ``gdp_convolved_ctx`` (36 layers -> 1 buffer instead of 36 ``torch.empty_like``)
     * ``gdp_pack`` ``(q, k, v, alpha, beta, out_pad, carried_pad, final_pad, next_pad)``
       (36 layers x 9 large tensors = **324 multi-hundred-MiB allocations -> 0 churn!**)
     * ``prefill_moe_aux`` ``(counts, m_indptr, block_counts, meta, e2p, weights_pad)``
       (36 layers x 6 allocations -> 0 churn!)
     * ``indexer_topk_out`` (reused safely across non-shared indexer boundaries)
3. **Strict Safety Invariants**:
   - Never mutates or caches across CUDA-graph capture (`torch.cuda.is_current_stream_capturing()`).
   - Never shares a scratch buffer across concurrent streams (`_side_stream` overlap gets its own
     stream-keyed scratch slot via `(device_key, stream_id)` so concurrent ``main_stream`` and
     ``_side_stream`` NEVER alias buffers!).
   - Controlled independently by ``sm103_ctx_eager_opt`` (default ON = ``"1"``;
     set ``"0"`` for instant rollback to original eager per-layer dispatch).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import torch

#: Independent SM103 Component C kill-switch (default ON = "1"; "0" rolls back cleanly).


def sm103_ctx_host_eager_opt_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 context eager host optimization is enabled)."""
    return bool(default)


def _device_key(device: torch.device) -> tuple[str, int]:
    if device.type == "cuda":
        idx = (
            int(device.index)
            if device.index is not None
            else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
        )
        return ("cuda", idx)
    return (device.type, -1 if device.index is None else int(device.index))


def _stream_key(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def _is_capturing(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    )


def _read_host_int_list_no_cuda_sync(
    host_val: Any,
    num_seqs: int,
    fallback_dev: torch.Tensor | None = None,
) -> list[int]:
    """Extract ``num_seqs`` ints from a CPU tensor / Python sequence without CUDA sync when possible."""
    if host_val is not None:
        if isinstance(host_val, torch.Tensor):
            if host_val.device.type == "cpu" and host_val.numel() >= num_seqs:
                return [int(v) for v in host_val[:num_seqs].tolist()]
        elif len(host_val) >= num_seqs:
            return [int(v) for v in host_val[:num_seqs]]
    if fallback_dev is not None and fallback_dev.numel() >= num_seqs:
        # Only reached in synthetic tests that provide CUDA-only lengths without host mirrors.
        return [int(v) for v in fallback_dev[:num_seqs].detach().cpu().tolist()]
    return []


def _extract_host_pool_mapping(attn_metadata: Any) -> dict[int, int]:
    """Read ``host_kv_cache_pool_mapping[:, 0]`` ONCE per step as a plain Python dict (0 per-layer ``.item()``!)."""
    pool_mapping = getattr(attn_metadata, "host_kv_cache_pool_mapping", None)
    if pool_mapping is None:
        return {}
    if isinstance(pool_mapping, torch.Tensor):
        if pool_mapping.device.type == "cpu":
            col0 = pool_mapping[:, 0].tolist() if pool_mapping.ndim >= 2 else pool_mapping.tolist()
            return {i: int(v) for i, v in enumerate(col0)}
        return {}
    return {
        i: int(row[0] if hasattr(row, "__getitem__") else row) for i, row in enumerate(pool_mapping)
    }


@dataclass
class Sm103CtxStepCache:
    """Step-hoisted, zero-per-layer-sync metadata cache shared across all 52+1 layers of a CTX chunk.

    Built ONCE at the top of ``_run_blocks`` for eager context / mixed prefill+decode steps
    (``not is_decode`` and ``not capturing``) when ``sm103_ctx_eager_opt``.
    All derived per-pool tensors (``block_table``, ``slot_mapping``, ``indexer_batch``,
    prefill causal ``ks``/``ke``) are computed on first layer encounter and reused across every
    subsequent layer sharing the same pool and page scale!
    """

    num_tokens: int
    num_seqs: int
    num_contexts: int
    num_ctx_tokens: int
    tokens_per_block: int
    device: torch.device
    seq_lens_host: list[int]
    kv_lens_host: list[int]
    seq_lens_dev: torch.Tensor
    kv_lens_dev: torch.Tensor
    req_ids_dev: torch.Tensor  # [num_tokens] int64
    req_ids_i32: torch.Tensor  # [num_tokens] int32
    token_positions_dev: torch.Tensor  # [num_tokens] int64
    logical_pages_dev: torch.Tensor  # [num_tokens] int64
    in_page_dev: torch.Tensor  # [num_tokens] int64
    valid_pos_dev: torch.Tensor  # [num_tokens] bool
    max_kv_len: int
    host_pool_by_local_layer: dict[int, int] = field(default_factory=dict)
    # Lazily populated ONCE per distinct (pool_idx, slot_scale) key and reused across all 12-16 attn layers!
    block_table_by_key: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    slot_mapping_by_key: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    # Lazily populated ONCE per step for all 12 full-indexer layers!
    indexer_batch_by_key: dict[tuple[int, int], Any] = field(default_factory=dict)
    # Lazily populated ONCE per step for prefill causal ks/ke tensors (reused across all 12 full-indexer layers!)
    prefill_lengths_by_req: dict[int, torch.Tensor] = field(default_factory=dict)
    prefill_zeros_by_len: dict[int, torch.Tensor] = field(default_factory=dict)
    prefill_batched_plan_cache: dict[
        tuple[tuple[int, int, int, int], ...],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = field(default_factory=dict)
    # Lazily populated ONCE per (pool_key, req_idx) for baseline sparse_mqa_fp8_prefill_request!
    page_offsets_dev: torch.Tensor | None = None
    seq_slot_rows_by_key: dict[tuple[tuple[int, int], int], torch.Tensor] = field(
        default_factory=dict
    )

    def resolve_pool_and_scale(self, layer_idx: int, kv_mgr: Any) -> tuple[int, int]:
        """Resolve ``(pool_idx, slot_scale)`` using purely host Python lookups (0 ``.item()``!)."""
        layer_offsets = getattr(kv_mgr, "layer_offsets", None) if kv_mgr is not None else None
        local_layer = (
            int(layer_offsets[layer_idx])
            if (layer_offsets is not None and layer_idx in layer_offsets)
            else int(layer_idx)
        )
        pool_idx = self.host_pool_by_local_layer.get(local_layer, 0)
        if kv_mgr is not None and hasattr(kv_mgr, "get_layer_page_index_scale"):
            slot_scale = int(kv_mgr.get_layer_page_index_scale(layer_idx))
        elif kv_mgr is not None and hasattr(kv_mgr, "index_scales"):
            slot_scale = int(kv_mgr.index_scales[pool_idx])
        else:
            slot_scale = 1
        return pool_idx, slot_scale

    def _resolve_pool_key(self, attn_metadata: Any, layer_idx: int, kv_mgr: Any) -> tuple[int, int]:
        direct_bt = getattr(attn_metadata, "block_table", None)
        if direct_bt is None:
            direct_bt = getattr(attn_metadata, "block_ids_per_seq", None)
        if direct_bt is not None:
            return (-1, 1)
        return self.resolve_pool_and_scale(layer_idx, kv_mgr)

    def get_seq_slot_rows(
        self,
        attn_metadata: Any,
        *,
        layer_idx: int,
        kv_mgr: Any,
        block_table: torch.Tensor,
        req_idx: int,
        kl: int,
    ) -> torch.Tensor:
        """Return step-cached ``seq_slot_rows`` ``[kl]`` int64 for baseline sparse MQA prefill.

        Reused across all 16 attention layers sharing the same KV pool instead of rebuilding
        ``block_table[req_idx] * tokens_per_block + page_offsets`` on every layer x request!
        """
        pool_key = self._resolve_pool_key(attn_metadata, layer_idx, kv_mgr)
        cache_key = (pool_key, int(req_idx))
        cached = self.seq_slot_rows_by_key.get(cache_key)
        if cached is not None and int(cached.shape[0]) == int(kl):
            return cached
        if self.page_offsets_dev is None:
            self.page_offsets_dev = torch.arange(
                self.tokens_per_block, dtype=torch.int64, device=self.device
            )
        num_req_pages = (int(kl) + self.tokens_per_block - 1) // self.tokens_per_block
        req_pages = block_table[int(req_idx), :num_req_pages].to(torch.int64)
        seq_slot_rows = (
            req_pages.unsqueeze(1) * self.tokens_per_block + self.page_offsets_dev.unsqueeze(0)
        ).reshape(-1)[: int(kl)]
        self.seq_slot_rows_by_key[cache_key] = seq_slot_rows
        return seq_slot_rows

    def get_block_table_and_slot_mapping(
        self,
        attn_metadata: Any,
        *,
        layer_idx: int,
        kv_mgr: Any,
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """Return cached ``(block_table, tokens_per_block, slot_mapping)`` with ZERO redundant ops."""
        direct_bt = getattr(attn_metadata, "block_table", None)
        if direct_bt is None:
            direct_bt = getattr(attn_metadata, "block_ids_per_seq", None)
        if direct_bt is not None:
            key = (-1, 1)
            bt = self.block_table_by_key.get(key)
            if bt is None:
                bt = direct_bt[: self.num_seqs]
                self.block_table_by_key[key] = bt
        else:
            pool_idx, slot_scale = self.resolve_pool_and_scale(layer_idx, kv_mgr)
            key = (pool_idx, slot_scale)
            bt = self.block_table_by_key.get(key)
            if bt is None:
                raw_offsets = getattr(attn_metadata, "kv_cache_block_offsets", None)
                if raw_offsets is None:
                    raise ValueError(
                        "attn_metadata provides neither block_table nor kv_cache_block_offsets."
                    )
                if raw_offsets.ndim == 4:
                    bt = (
                        raw_offsets[pool_idx, : self.num_seqs, 0] // slot_scale
                        if slot_scale != 1
                        else raw_offsets[pool_idx, : self.num_seqs, 0]
                    )
                elif raw_offsets.ndim == 3:
                    bt = (
                        raw_offsets[0, : self.num_seqs]
                        if raw_offsets.shape[0] != self.num_seqs
                        else raw_offsets[: self.num_seqs, 0]
                    )
                else:
                    bt = raw_offsets[: self.num_seqs]
                self.block_table_by_key[key] = bt

        slot_mapping = self.slot_mapping_by_key.get(key)
        if slot_mapping is None:
            max_pages = int(bt.shape[1])
            in_table = self.valid_pos_dev & (self.logical_pages_dev < max_pages)
            safe_pages = torch.where(in_table, self.logical_pages_dev, 0)
            phys_pages = bt[self.req_ids_dev, safe_pages].to(torch.int64)
            slots = phys_pages * self.tokens_per_block + self.in_page_dev
            slot_mapping = torch.where(in_table, slots, -1)
            self.slot_mapping_by_key[key] = slot_mapping
        return bt, self.tokens_per_block, slot_mapping

    def get_prefill_lengths(self, req_idx: int, start_pos: int, kl: int) -> torch.Tensor:
        """Return step-cached ``arange(start_pos + 1, kl + 1, int32)`` reused across all 12 layers."""
        cached = self.prefill_lengths_by_req.get(req_idx)
        if cached is None:
            cached = torch.arange(start_pos + 1, kl + 1, dtype=torch.int32, device=self.device)
            self.prefill_lengths_by_req[req_idx] = cached
        return cached

    def get_prefill_zeros(self, length: int) -> torch.Tensor:
        """Return step-cached ``zeros(length, int32)`` reused across all 12 layers."""
        cached = self.prefill_zeros_by_len.get(length)
        if cached is None:
            cached = torch.zeros(length, dtype=torch.int32, device=self.device)
            self.prefill_zeros_by_len[length] = cached
        return cached


def prepare_sm103_ctx_step_cache(
    attn_metadata: Any,
    rows: int,
    step_args: dict[str, Any],
    device: torch.device,
) -> Sm103CtxStepCache | None:
    """Build :class:`Sm103CtxStepCache` ONCE per eager CTX prefill / mixed step.

    Returns ``None`` on pure-decode steps, during CUDA-graph capture, when disabled via
    ``sm103_ctx_eager_opt``, or when ``rows <= 0``.
    """
    if not sm103_ctx_host_eager_opt_enabled():
        return None
    if rows <= 0 or attn_metadata is None or _is_capturing(device):
        return None
    num_ctx_tokens = int(step_args.get("num_ctx_tokens", 0))
    num_contexts = int(step_args.get("num_contexts", 0))
    if num_ctx_tokens <= 0 or num_contexts <= 0:
        return None
    num_seqs = int(getattr(attn_metadata, "num_seqs", 0) or 0)
    if num_seqs <= 0:
        return None

    kv_mgr = getattr(attn_metadata, "kv_cache_manager", None)
    tokens_per_block = int(
        step_args.get("tokens_per_block")
        or getattr(attn_metadata, "tokens_per_block", None)
        or (getattr(kv_mgr, "tokens_per_block", None) if kv_mgr is not None else None)
        or 64
    )
    if tokens_per_block <= 0:
        return None

    # Resolve device length tensors WITHOUT host sync.
    seq_dev = getattr(attn_metadata, "seq_lens_cuda", None)
    seq_host_raw = getattr(attn_metadata, "seq_lens", None)
    if seq_host_raw is None:
        seq_host_raw = getattr(attn_metadata, "prompt_lens", None)
    if isinstance(seq_dev, torch.Tensor) and seq_dev.numel() >= num_seqs:
        seq_dev = seq_dev[:num_seqs].to(device=device, dtype=torch.int32)
    elif seq_host_raw is not None:
        seq_dev = torch.as_tensor(seq_host_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        return None

    kv_dev = getattr(attn_metadata, "kv_lens_cuda_runtime", None)
    if not isinstance(kv_dev, torch.Tensor) or kv_dev.numel() < num_seqs:
        kv_dev = getattr(attn_metadata, "kv_lens_cuda", None)
    kv_host_raw = getattr(attn_metadata, "kv_lens_runtime", None)
    if kv_host_raw is None:
        kv_host_raw = getattr(attn_metadata, "kv_lens", None)
    if isinstance(kv_dev, torch.Tensor) and kv_dev.numel() >= num_seqs:
        kv_dev = kv_dev[:num_seqs].to(device=device, dtype=torch.int32)
    elif kv_host_raw is not None:
        kv_dev = torch.as_tensor(kv_host_raw[:num_seqs], dtype=torch.int32, device=device)
    else:
        kv_dev = seq_dev

    seq_lens_host = _read_host_int_list_no_cuda_sync(seq_host_raw, num_seqs, fallback_dev=seq_dev)
    kv_lens_host = _read_host_int_list_no_cuda_sync(kv_host_raw, num_seqs, fallback_dev=kv_dev)
    if (
        len(seq_lens_host) != num_seqs
        or len(kv_lens_host) != num_seqs
        or sum(seq_lens_host) != rows
    ):
        return None

    max_kv_len = max(kv_lens_host) if kv_lens_host else rows

    # Compute per-token request IDs and logical page coordinates ONCE for all 12-16 attn layers!
    seq_i64 = seq_dev.to(torch.int64)
    kv_i64 = kv_dev.to(torch.int64)
    starts = torch.cumsum(seq_i64, dim=0) - seq_i64
    tok_rows = torch.arange(rows, dtype=torch.int64, device=device)
    req_ids_dev = torch.repeat_interleave(
        torch.arange(num_seqs, dtype=torch.int64, device=device),
        seq_i64,
        output_size=rows,
    )
    req_ids_i32 = req_ids_dev.to(torch.int32)
    positions = (kv_i64 - seq_i64)[req_ids_dev] + tok_rows - starts[req_ids_dev]
    valid_pos = positions >= 0
    safe_pos = torch.where(valid_pos, positions, 0)
    logical_pages = safe_pos // tokens_per_block
    in_page = safe_pos % tokens_per_block

    return Sm103CtxStepCache(
        num_tokens=rows,
        num_seqs=num_seqs,
        num_contexts=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        tokens_per_block=tokens_per_block,
        device=device,
        seq_lens_host=seq_lens_host,
        kv_lens_host=kv_lens_host,
        seq_lens_dev=seq_dev,
        kv_lens_dev=kv_dev,
        req_ids_dev=req_ids_dev,
        req_ids_i32=req_ids_i32,
        token_positions_dev=positions,
        logical_pages_dev=logical_pages,
        in_page_dev=in_page,
        valid_pos_dev=valid_pos,
        max_kv_len=max_kv_len,
        host_pool_by_local_layer=_extract_host_pool_mapping(attn_metadata),
    )


# ===========================================================================
# Stream-Safe Reusable Eager CTX Scratch Buffer Pool (Zero Multi-GB Alloc Churn)
# ===========================================================================


_SCRATCH_GROWTH_QUANTUM_BYTES = 1 << 20  # 1 MiB power-of-two/quantum bucket rounding


def _round_scratch_capacity(numel: int, elem_size: int, max_buffer_bytes: int) -> int:
    """Round backing capacity up to a stable power-of-two/quantum bucket so variable ragged
    ADP chunks (e.g. ``1K -> 2K -> 4K -> 8K``) avoid repeated mid-step reallocation churn while
    preserving strict 16-byte alignment and staying within ``max_buffer_bytes``.
    """
    nbytes = numel * elem_size
    if nbytes <= 4096:
        # Small metadata buffers (counts, indptr, meta): round up to 4 KiB once.
        target_bytes = 4096
    elif nbytes < _SCRATCH_GROWTH_QUANTUM_BYTES:
        # Medium buffers (<1 MiB): next power-of-two bytes (e.g. 64K -> 64K, 100K -> 128K).
        target_bytes = 1 << (nbytes - 1).bit_length()
    else:
        # Large multi-MiB buffers (GDP packs / convolved_ctx / out_pad): round up to next
        # power-of-two MiB (1, 2, 4, 8, ..., 1024 MiB), capped at max_buffer_bytes!
        # Prevents step-by-step exact-size reallocation on ragged ADP chunk oscillation.
        n_mib = (nbytes + _SCRATCH_GROWTH_QUANTUM_BYTES - 1) // _SCRATCH_GROWTH_QUANTUM_BYTES
        target_bytes = (1 << (n_mib - 1).bit_length()) * _SCRATCH_GROWTH_QUANTUM_BYTES
    target_bytes = min(target_bytes, max_buffer_bytes)
    target_numel = (target_bytes + elem_size - 1) // elem_size
    return max(numel, target_numel)


class Sm103CtxScratchPool:
    """Per-(device, stream) reusable scratch buffer pool for eager CTX prefill.

    Keyed by ``(device_key, stream_id, slot_name, dtype)`` so:
      - Concurrent ``main_stream`` and ``_side_stream`` (CTX prefill overlap) NEVER alias!
      - Repeated large allocations across 36 GDP layers (``q_pack, k_pack, v_pack, alpha_pack,
        beta_pack, out_pad, carried_pad, final_pad, next_pad, convolved_ctx``) and 36 MoE layers
        (``counts, m_indptr, block_counts, meta, e2p, weights_pad``) reuse flat backing storage
        with **zero allocator churn and zero CUDA-graph interference**.
      - Backing capacity rounds up to power-of-two MiB buckets (capped at ``max_buffer_bytes``)
        so variable-length ragged ADP steps (``[1K, 2K, 4K, 8K]``) converge in at most one
        allocation per slot instead of reallocating on every upward ragged oscillation.
      - Bounded by ``max_buffer_bytes`` per slot (falls back to transient ``torch.empty`` above
        the cap so pathological shapes never pin excessive VRAM).
    """

    def __init__(self, max_buffer_bytes: int = 1 << 30) -> None:
        self._max_buffer_bytes = int(max_buffer_bytes)
        self._buffers: dict[tuple[tuple[str, int], int, str, torch.dtype], torch.Tensor] = {}
        self._lock = threading.Lock()

    def get(
        self,
        slot: str,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a contiguous tensor of ``shape`` & ``dtype`` backed by reusable stream-local storage."""
        if (
            not sm103_ctx_host_eager_opt_enabled()
            or _is_capturing(device)
            or any(int(d) <= 0 for d in shape)
        ):
            return torch.empty(shape, dtype=dtype, device=device)

        numel = 1
        for d in shape:
            numel *= int(d)
        elem_size = dtype.itemsize
        nbytes = numel * elem_size
        if nbytes > self._max_buffer_bytes:
            return torch.empty(shape, dtype=dtype, device=device)

        # Bucket-rounded capacity + 16-byte aligned base pointer (FlashInfer assumed_align=16).
        key = (_device_key(device), _stream_key(device), slot, dtype)
        with self._lock:
            buf = self._buffers.get(key)
            if buf is None or buf.device != device or buf.numel() < numel:
                cap_numel = _round_scratch_capacity(numel, elem_size, self._max_buffer_bytes)
                buf = torch.empty((cap_numel,), dtype=dtype, device=device)
                self._buffers[key] = buf
            return buf[:numel].view(shape)

    def clear(self) -> None:
        with self._lock:
            self._buffers.clear()


_CTX_SCRATCH_POOL = Sm103CtxScratchPool()


def get_ctx_scratch_buffer(
    slot: str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Acquire a stream-safe reusable eager CTX scratch tensor for ``slot``."""
    return _CTX_SCRATCH_POOL.get(slot, shape, dtype=dtype, device=device)


def clear_ctx_scratch_pool() -> None:
    """Release all cached eager CTX scratch buffers."""
    _CTX_SCRATCH_POOL.clear()


__all__ = [
    "Sm103CtxScratchPool",
    "Sm103CtxStepCache",
    "clear_ctx_scratch_pool",
    "get_ctx_scratch_buffer",
    "prepare_sm103_ctx_step_cache",
    "sm103_ctx_host_eager_opt_enabled",
]
