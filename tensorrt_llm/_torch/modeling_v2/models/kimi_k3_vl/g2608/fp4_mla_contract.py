# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP4 MLA KV-cache contract the target's attention reads, over this tree's FP4 MLA backend.

The target's FP4 MLA cache update and decode share the backend's cache layout, its length and
page-table kernels and its per-step metadata. It was written against a backend that keeps that
per-step metadata on ``metadata.fp4_mla_state``; this tree's backend keeps the same fields on the
attention metadata itself (``metadata._fp4_mla_*`` / ``metadata.fp4_mla_*``), with the same
life cycle: ``prepare`` configures the page table, ``on_update_kv_lens`` and
``update_for_spec_dec`` invalidate the generation lengths, the packed-plan key and the
materialized page table. :class:`Fp4MlaStateView` is the target's ``fp4_mla_state``: each field
reads and writes this tree's field, so the backend's resets also reset what the target memoizes.
The few fields the backend does not keep (the target's own workspaces and step record) are
per-metadata state of the view.

The layout constants, the global scales (including the data-free mode and its P headroom check)
and the helpers are this tree's, re-exported. Three helpers keep the target's signatures:
:func:`_fp4_mla_packed_rows_per_seq` (the target runs the DUAL_COPY V layout),
:func:`_fp4_mla_cutedsl_fused_v_transpose_enabled` (off in that layout) and
:func:`_ensure_workspace_tensor` (the target's workspaces, owned by the view).
"""

from __future__ import annotations

from math import prod
from typing import Any, Optional

import torch

from tensorrt_llm._torch.attention_backend import fp4_mla as _backend
from tensorrt_llm._torch.attention_backend.fp4_mla import (
    _FP4_MLA_CUTEDSL_BACKEND,
    _FP4_MLA_K_RESIDUAL_BACKENDS,
    _FP4_MLA_MAX_GRID_Z,
    _FP4_MLA_PACKED_MAX_M,
    _FP4_MLA_PACKED_MAX_SPLITS,
    FP4_BLOCK_SIZE,
    FP4_MLA_DATA_FREE_SCALES,
    FP4_MLA_K_RESIDUAL_DIM,
    FP4_MLA_KV_GLOBAL_SCALE,
    FP4_MLA_P_GLOBAL_SCALE,
    FP4_MLA_Q1_PREFIX_BLOCK_DIM,
    FP4_MLA_Q_GLOBAL_SCALE,
    FP4_MLA_Q_LOGICAL_DIM,
    FP4_MLA_Q_PACKED_DIM,
    FP4_MLA_Q_PREFIX_BLOCK_DIM,
    FP4_MLA_Q_PREFIX_DIM,
    FP4_MLA_Q_RESIDUAL_DIM,
    FP4_MLA_Q_SF_GROUPS,
    FP4_MLA_SCALE_ROW_GROUP,
    FP4_MLA_TOKENS_PER_BLOCK,
    HP_BLOCK_SIZE,
    Fp4MlaVLayout,
    _ceil_div,
    _cutedsl_backend_available,
    _fp4_mla_attention_backend,
    _fp4_mla_generation_hp_page_ids,
    _fp4_mla_generation_page_ids,
    _fp4_mla_helix_plan_bounds,
    _fp4_mla_packed_plan_geometry,
    _fp4_mla_q1_kv_blocks_per_program,
    _fp4_mla_q1_prefix_blocks_per_program,
    _fp4_mla_uniform_generation_lengths,
    _get_fp4_mla_global_scale,
    _get_fp4_mla_hp_pool_layout,
    _get_fp4_mla_kv_cache_tensors,
    _get_fp4_mla_q_global_scale,
    _get_fp4_mla_swizzled_scale_size,
    _get_linear_mtp_query_len_per_seq,
    _HPUpdatePhase,
    _materialize_fp4_mla_device_page_table_for_forward,
    _max_generation_pages,
    _validate_fp4_mla_attention_q_shape,
    _validate_fp4_mla_cache_shape,
    _validate_fp4_mla_hp_generation_width,
    _validate_fp4_mla_kv_storage_shape,
    check_fp4_mla_p_anchor_headroom,
    get_fp4_mla_v_scale_pool_view,
    materialize_fp4_mla_device_page_table,
    populate_fp4_mla_generation_lengths,
)

#: The V layout the target's decode and cache update are written for (the V^T sidecar pool).
TARGET_V_LAYOUT = Fp4MlaVLayout.DUAL_COPY


def _fp4_mla_cutedsl_fused_v_transpose_enabled() -> bool:
    """Whether the CuTe DSL decode transposes V itself (FUSED_V): never in the target's layout
    (:data:`TARGET_V_LAYOUT`, checked when the target is deployed)."""
    return False


def _fp4_mla_packed_rows_per_seq(num_heads: int, query_len: int) -> int:
    """Rows one request owns in the packed Q layout, or 0 when packing is off, for the target's
    V layout."""
    return _backend._fp4_mla_packed_rows_per_seq(num_heads, query_len, TARGET_V_LAYOUT)


# ---------------------------------------------------------------------------
# metadata.fp4_mla_state
# ---------------------------------------------------------------------------

#: The target's ``fp4_mla_state`` field -> (this tree's metadata attribute, the value when the
#: attribute is not set). The defaults are those of the state the target was written against.
_FIELDS: dict[str, tuple[str, Any]] = {
    "hp_pool": ("high_precision_kv_pool", None),
    "hp_page_indices": ("_fp4_mla_hp_page_indices", None),
    "v_scale_pool": ("fp4_mla_v_scale_pool", None),
    "q_global_scale": ("_fp4_mla_q_global_scale", None),
    "kv_global_scale": ("_fp4_mla_kv_global_scale", None),
    "batch_indices": ("batch_indices", None),
    "positions": ("positions", None),
    "generation_kv_lens": ("fp4_mla_generation_kv_lens", None),
    "generation_append_lens": ("fp4_mla_generation_append_lens", None),
    "generation_lengths_num_tokens": ("fp4_mla_generation_lengths_num_tokens", -1),
    "generation_lengths_num_seqs": ("fp4_mla_generation_lengths_num_seqs", -1),
    "generation_lengths_num_contexts": ("fp4_mla_generation_lengths_num_contexts", -1),
    "generation_lengths_capture_recorded": ("_fp4_mla_generation_lengths_capture_recorded", False),
    "packed_plan_key": ("_fp4_mla_packed_plan_key", None),
    "generation_cache_scattered": ("_fp4_mla_generation_cache_scattered", False),
    "device_page_table": ("_fp4_mla_device_page_table", False),
    "device_page_table_valid": ("_fp4_mla_device_page_table_valid", False),
    "page_table_stride": ("fp4_mla_page_table_stride", 0),
    "context_repack_max_touched_pages": ("fp4_mla_context_repack_max_touched_pages", 1),
    "cache_pool_id": ("_fp4_mla_cache_pool_id", 0),
    "cache_page_index_scale": ("_fp4_mla_cache_page_index_scale", 0),
    "hp_pool_id": ("_fp4_mla_hp_pool_id", 0),
    "hp_page_index_scale": ("_fp4_mla_hp_page_index_scale", 0),
    "prequantized_q": ("_fp4_mla_prequantized_q", None),
    "prequantized_q_sf": ("_fp4_mla_prequantized_q_sf", None),
    "q_batch_capacity": ("_fp4_mla_q_batch_capacity", None),
    "prequantized_q_rows_per_seq": ("_fp4_mla_prequantized_q_rows_per_seq", None),
    "_paged_kv_indptr": ("_paged_kv_indptr", None),
    "paged_kv_indptr_decode": ("paged_kv_indptr_decode", None),
    "_paged_kv_indices": ("_paged_kv_indices", None),
    "num_context_blocks": ("num_context_blocks", 0),
    "num_generation_blocks": ("num_generation_blocks", 0),
}

#: Fields the target reads that this tree computes from others (read-only).
_DERIVED = ("paged_kv_indices", "paged_kv_indptr")


class Fp4MlaStateView:
    """``metadata.fp4_mla_state`` of the target over this tree's attention metadata ``md``.

    Fields in :data:`_FIELDS` read and write ``md``'s attribute of this tree's name. The view's
    own state (the target's workspaces, its decode step record and its FP8 context state) lives
    on the view, which belongs to exactly one metadata object: :func:`bind_fp4_mla_state` gives a
    metadata copy (CUDA-graph metadata is a shallow copy of the eager one) its own view.
    """

    __slots__ = ("_md", "workspaces", "fp8_context_state", "_k3_fp4_mla_decode")

    def __init__(self, md: Any) -> None:
        object.__setattr__(self, "_md", md)
        object.__setattr__(self, "workspaces", {})
        object.__setattr__(self, "fp8_context_state", None)
        object.__setattr__(self, "_k3_fp4_mla_decode", None)

    @property
    def metadata(self) -> Any:
        """The attention metadata this view belongs to."""
        return self._md

    def __getattr__(self, name: str) -> Any:
        # Called only for names that are not slots or class attributes.
        entry = _FIELDS.get(name)
        if entry is not None:
            attr, default = entry
            return getattr(self._md, attr, default)
        if name in _DERIVED:
            return getattr(self._md, name)
        raise AttributeError(f"FP4 MLA state has no field {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in Fp4MlaStateView.__slots__:
            object.__setattr__(self, name, value)
            return
        entry = _FIELDS.get(name)
        if entry is None:
            raise AttributeError(f"FP4 MLA state has no writable field {name!r}")
        setattr(self._md, entry[0], value)


def bind_fp4_mla_state(md: Any) -> Optional[Fp4MlaStateView]:
    """Give ``md`` its ``fp4_mla_state`` view, once per metadata object.

    Metadata without the FP4 MLA high-precision pool (no FP4 MLA KV cache) gets ``None``, as the
    target expects of a backend without FP4 MLA state. Returns the bound value.
    """
    state = getattr(md, "fp4_mla_state", None)
    if isinstance(state, Fp4MlaStateView) and state._md is md:
        return state
    state = Fp4MlaStateView(md) if getattr(md, "high_precision_kv_pool", None) is not None else None
    md.fp4_mla_state = state
    return state


def _ensure_workspace_tensor(
    metadata: Any,
    attr_name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    shared: bool,
    capacity_numel: int | None = None,
) -> torch.Tensor:
    """Contiguous scratch named ``attr_name`` of ``metadata``'s FP4 MLA state, grown on demand.

    The target's workspaces are per-metadata: this tree's graph runner has no shared per-forward
    scratch pool, so ``shared`` changes nothing. ``capacity_numel`` reserves a larger backing for
    later, larger requests. Allocating while capturing a CUDA graph raises: the warmup forward
    that precedes the capture allocates every workspace the capture uses.
    """
    del shared
    numel = prod(shape)
    workspaces = metadata.fp4_mla_state.workspaces
    capturing = torch.cuda.is_current_stream_capturing()
    capacity = max(numel, int(capacity_numel or 0))
    tensor = workspaces.get(attr_name)
    needs_alloc = (
        tensor is None
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
        or tensor.numel() < (numel if capturing else capacity)
    )
    if needs_alloc:
        if capturing:
            raise ValueError(
                f"Cannot allocate {attr_name} while capturing a CUDA graph. "
                "Run a warmup prepare/forward first."
            )
        allocation_shape = shape if capacity == numel else (capacity,)
        tensor = torch.empty(allocation_shape, dtype=dtype, device=device)
        workspaces[attr_name] = tensor
    return tensor.reshape(-1)[:numel].view(shape)


__all__ = [
    "FP4_BLOCK_SIZE",
    "FP4_MLA_DATA_FREE_SCALES",
    "FP4_MLA_KV_GLOBAL_SCALE",
    "FP4_MLA_K_RESIDUAL_DIM",
    "FP4_MLA_P_GLOBAL_SCALE",
    "FP4_MLA_Q1_PREFIX_BLOCK_DIM",
    "FP4_MLA_Q_GLOBAL_SCALE",
    "FP4_MLA_Q_LOGICAL_DIM",
    "FP4_MLA_Q_PACKED_DIM",
    "FP4_MLA_Q_PREFIX_BLOCK_DIM",
    "FP4_MLA_Q_PREFIX_DIM",
    "FP4_MLA_Q_RESIDUAL_DIM",
    "FP4_MLA_Q_SF_GROUPS",
    "FP4_MLA_SCALE_ROW_GROUP",
    "FP4_MLA_TOKENS_PER_BLOCK",
    "Fp4MlaStateView",
    "HP_BLOCK_SIZE",
    "TARGET_V_LAYOUT",
    "_FP4_MLA_CUTEDSL_BACKEND",
    "_FP4_MLA_K_RESIDUAL_BACKENDS",
    "_FP4_MLA_MAX_GRID_Z",
    "_FP4_MLA_PACKED_MAX_M",
    "_FP4_MLA_PACKED_MAX_SPLITS",
    "_HPUpdatePhase",
    "_ceil_div",
    "_cutedsl_backend_available",
    "_ensure_workspace_tensor",
    "_fp4_mla_attention_backend",
    "_fp4_mla_cutedsl_fused_v_transpose_enabled",
    "_fp4_mla_generation_hp_page_ids",
    "_fp4_mla_generation_page_ids",
    "_fp4_mla_helix_plan_bounds",
    "_fp4_mla_packed_plan_geometry",
    "_fp4_mla_packed_rows_per_seq",
    "_fp4_mla_q1_kv_blocks_per_program",
    "_fp4_mla_q1_prefix_blocks_per_program",
    "_fp4_mla_uniform_generation_lengths",
    "_get_fp4_mla_global_scale",
    "_get_fp4_mla_hp_pool_layout",
    "_get_fp4_mla_kv_cache_tensors",
    "_get_fp4_mla_q_global_scale",
    "_get_fp4_mla_swizzled_scale_size",
    "_get_linear_mtp_query_len_per_seq",
    "_materialize_fp4_mla_device_page_table_for_forward",
    "_max_generation_pages",
    "_validate_fp4_mla_attention_q_shape",
    "_validate_fp4_mla_cache_shape",
    "_validate_fp4_mla_hp_generation_width",
    "_validate_fp4_mla_kv_storage_shape",
    "bind_fp4_mla_state",
    "check_fp4_mla_p_anchor_headroom",
    "get_fp4_mla_v_scale_pool_view",
    "materialize_fp4_mla_device_page_table",
    "populate_fp4_mla_generation_lengths",
]
