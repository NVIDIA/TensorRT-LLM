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
"""KV cache management for MiniMax-M3 sparse attention.

Provides:
  * :class:`MiniMaxM3SparseIndexCache` — plain-tensor side cache used by
    algorithm-only unit tests (no pyexecutor dependency required for
    construction).
  * :class:`MiniMaxM3KVCacheManagerV2` — :class:`KVCacheManagerV2`
    subclass that registers a per-sparse-layer ``Role.INDEX_KEY`` paged
    buffer alongside the standard K/V buffers; shared Eagle3 draft layers get
    their own virtual attention-op pools.
  * :class:`MiniMaxM3DraftKVCacheView` — FP8/P128 view of the shared Eagle3
    draft layer when the target KV cache is NVFP4.
  * :class:`MiniMaxM3SparseOffloadMixin` — host-backed sparse K/V history
    for KV cache offload, read through the sparse cache arena.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from tensorrt_llm._device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheManagerV2,
    Role,
    _BasePageTableMaterializer,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import ByHead, PageTableSpec, Replicated
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_config
from tensorrt_llm._utils import (
    TensorWrapper,
    binding_to_torch_dtype,
    convert_to_torch_tensor,
    get_sm_version,
    prefer_pinned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    AttentionLayerConfig,
    BufferConfig,
    BufferId,
    DataRole,
    KVCacheManagerConfig,
    LayerId,
    PageIndexMode,
)

from ..offload import (
    SPARSE_OFFLOAD_STATE_COPIES,
    SparseOffloadCacheMixin,
    SparseOffloadLayerDescriptor,
)
from .common import get_sparse_layer_ids

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.virtual_memory import RestoreMode
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, MiniMaxM3SparseAttentionConfig


class MiniMaxM3SparseIndexCache:
    """Plain-tensor side cache for the M3 sparse index branch.

    Slot layout matches the main ``KVCacheManagerV2`` paged buffer
    geometry so the same ``req_to_token`` mapping addresses both
    caches. One ``[num_slots, 1, sparse_index_dim]`` index-K buffer is
    allocated per sparse layer; index-V is allocated only for layers
    not listed in ``disable_index_value_layer_ids``.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        sparse_layer_ids: List[int],
        disable_index_value_layer_ids: List[int],
        num_slots: int,
        sparse_index_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        if num_slots <= 0:
            raise ValueError(f"num_slots must be > 0, got {num_slots}")
        if sparse_index_dim <= 0:
            raise ValueError(f"sparse_index_dim must be > 0, got {sparse_index_dim}")
        self.num_layers = int(num_layers)
        self.sparse_layer_ids = sorted(int(i) for i in sparse_layer_ids)
        self.disable_index_value_layer_ids = set(int(i) for i in disable_index_value_layer_ids)
        self.num_slots = int(num_slots)
        self.sparse_index_dim = int(sparse_index_dim)
        self.dtype = dtype
        self.device = device

        self._index_k: dict[int, torch.Tensor] = {}
        self._index_v: dict[int, torch.Tensor] = {}
        for layer_idx in self.sparse_layer_ids:
            if not (0 <= layer_idx < self.num_layers):
                raise ValueError(f"sparse layer_idx {layer_idx} outside [0, {self.num_layers})")
            self._index_k[layer_idx] = torch.zeros(
                (self.num_slots, 1, self.sparse_index_dim),
                dtype=dtype,
                device=device,
            )
            if layer_idx not in self.disable_index_value_layer_ids:
                self._index_v[layer_idx] = torch.zeros(
                    (self.num_slots, 1, self.sparse_index_dim),
                    dtype=dtype,
                    device=device,
                )

    def has_index_value(self, layer_idx: int) -> bool:
        return layer_idx in self._index_v

    def get_index_k_buffer(self, layer_idx: int) -> torch.Tensor:
        if layer_idx not in self._index_k:
            raise KeyError(
                f"layer_idx {layer_idx} is not a sparse layer; "
                f"sparse layers: {self.sparse_layer_ids}"
            )
        return self._index_k[layer_idx]

    def get_index_v_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        return self._index_v.get(layer_idx)

    def set_index_k(self, layer_idx: int, out_cache_loc: torch.Tensor, idx_k: torch.Tensor) -> None:
        """Write ``idx_k`` into the index-K cache at ``out_cache_loc``."""
        buf = self.get_index_k_buffer(layer_idx)
        if idx_k.shape[1] != 1:
            raise ValueError(
                f"index K is replicated single-head; expected shape "
                f"[N, 1, {self.sparse_index_dim}], got {tuple(idx_k.shape)}"
            )
        buf.index_copy_(0, out_cache_loc.to(torch.long), idx_k.to(buf.dtype))

    def set_index_v(self, layer_idx: int, out_cache_loc: torch.Tensor, idx_v: torch.Tensor) -> None:
        """Write ``idx_v`` into the index-V cache (only when allocated)."""
        buf = self.get_index_v_buffer(layer_idx)
        if buf is None:
            raise RuntimeError(
                f"layer {layer_idx} has disable_index_value=True; index V is not allocated"
            )
        if idx_v.shape[1] != 1:
            raise ValueError(
                f"index V is replicated single-head; expected shape "
                f"[N, 1, {self.sparse_index_dim}], got {tuple(idx_v.shape)}"
            )
        buf.index_copy_(0, out_cache_loc.to(torch.long), idx_v.to(buf.dtype))


# SM107: price M3's real per-token footprint in the pre-allocation estimate (index-K on every sparse layer, FP8 dense
# and shared Eagle layers) instead of the generic all-NVFP4 K/V sum. Kill switch: False keeps the generic estimate.
_SM107_EXACT_KV_SIZE_ESTIMATE = True


def shared_draft_layer_count(spec_config, layer_mask) -> int:
    """How many one-model draft layers the base manager appends to this one.

    Same rule as ``get_pp_layers``: only with a speculative config and no
    ``layer_mask`` (a separate draft manager setup always passes a mask).
    """
    if spec_config is None or layer_mask is not None:
        return 0
    from tensorrt_llm._torch.speculative.utils import get_num_spec_layers

    return int(get_num_spec_layers(spec_config))


def derive_shared_draft_layout(
    num_layers: Optional[int],
    num_kv_heads,
    num_draft: int,
) -> Tuple[List[int], Optional[int]]:
    """Locate the draft layers the base manager appends after the target's.

    ``num_layers`` is the target count; a per-layer ``num_kv_heads`` list (a
    drafter with a different head count) already includes the draft tail and
    pins the total. Returns ``(draft_layer_ids, num_target_layers)``, or
    ``([], None)`` when nothing pins the range.
    """
    num_draft = max(0, int(num_draft))
    if isinstance(num_kv_heads, (list, tuple)):
        total = len(num_kv_heads)
        if num_layers is not None:
            total = max(total, int(num_layers))
    elif num_layers is not None:
        total = int(num_layers) + num_draft
    else:
        return [], None
    num_target = total - num_draft
    return list(range(num_target, total)), num_target


def default_sparse_layer_ids(
    pretrained_config: Optional[PretrainedConfig], num_target_layers: Optional[int]
) -> List[int]:
    """Sparse target layers for a manager built without ``sparse_layer_ids``.

    The model picks dense or sparse attention per layer from the checkpoint's
    ``sparse_attention_config`` (:func:`get_sparse_layer_ids`), so the index-K
    cache follows the same split whenever the config describes exactly the
    target layers. Without such a config, layers 0..2 are dense and the rest
    sparse, as in the MiniMax-M3 checkpoint.
    """
    if num_target_layers is None:
        return []
    num_hidden_layers = getattr(pretrained_config, "num_hidden_layers", None)
    if num_hidden_layers is not None and int(num_hidden_layers) == num_target_layers:
        return get_sparse_layer_ids(pretrained_config)[1]
    if num_hidden_layers is not None:
        # Expected for a manager that does not hold the target decoder layers
        # (a separate draft manager). Say so when the config's own split is not
        # the default, since the cache then follows a different split than the model.
        try:
            config_sparse = get_sparse_layer_ids(pretrained_config)[1]
        except ValueError:
            config_sparse = None
        if config_sparse is not None and config_sparse != list(range(3, int(num_hidden_layers))):
            logger.info(
                f"MiniMax-M3 KV cache: the model config has {int(num_hidden_layers)} layers but this "
                f"manager holds {num_target_layers} target layers, so its sparse layers default to "
                f"layers 3..{num_target_layers - 1} instead of the config's split."
            )
    return list(range(3, num_target_layers))


def extend_attention_op_pools_for_shared_draft_layers(
    pool_pointers: torch.Tensor,
    pool_mapping: torch.Tensor,
    num_pools: int,
    draft_layers: Sequence[Tuple[int, int, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """Give each shared draft layer its own attention-op pool rooted at its K page.

    ``draft_layers`` holds ``(local_layer_idx, key_base_addr, sub_pages_per_slot)``.
    With ``index_scale = sub_pages_per_slot`` and ``kv_offset = 1``, slot ``s``
    maps to page ``s * scale`` (K) and ``s * scale + 1`` (V). Returns
    ``(pool_pointers, pool_mapping, index_scales, kv_offsets, op_pools)`` with
    ``op_pools = [(attention_op_pool_id, source_storage_pool_id)]``.
    """
    if pool_pointers.dim() == 3:
        # NVFP4 pools carry [data, scale] pointer pairs; the draft layer's
        # block-scale pages would need their own root and stride.
        raise NotImplementedError(
            "MiniMax-M3 shared Eagle3 draft layers do not support an NVFP4 KV cache."
        )
    pointer_rows = pool_pointers.tolist()
    mapping_rows = pool_mapping.tolist()
    index_scales: List[int] = []
    kv_offsets: List[int] = []
    op_pools: List[Tuple[int, int]] = []
    for i, (local_layer_idx, key_base_addr, sub_pages_per_slot) in enumerate(draft_layers):
        op_pool_id = num_pools + i
        source_pool_id = int(mapping_rows[local_layer_idx][0])
        pointer_rows.append([key_base_addr, 0])
        mapping_rows[local_layer_idx] = [op_pool_id, 0]
        index_scales.append(int(sub_pages_per_slot))
        kv_offsets.append(1)
        op_pools.append((op_pool_id, source_pool_id))
    pinned = prefer_pinned()
    return (
        torch.tensor(pointer_rows, dtype=pool_pointers.dtype, device="cpu", pin_memory=pinned),
        torch.tensor(mapping_rows, dtype=pool_mapping.dtype, device="cpu", pin_memory=pinned),
        torch.tensor(index_scales, dtype=torch.int32, device="cpu", pin_memory=pinned),
        torch.tensor(kv_offsets, dtype=torch.int32, device="cpu", pin_memory=pinned),
        op_pools,
    )


# Zero every KV pool view (NVFP4 + FP8 K/V, NVFP4 block scales, paged index keys) once at allocation, so no reader
# ever sees uninitialized bytes. Kill switch (diagnostics only): TRTLLM_M3_KV_POOL_ZERO_INIT=0.
_KV_POOL_ZERO_INIT = os.environ.get("TRTLLM_M3_KV_POOL_ZERO_INIT", "1") == "1"


def _require_trtllm_gen_extra_page_route(tokens_per_block: int) -> None:
    """Fail at setup, not at the first prefill, when the P128 opt-in has no FMHA (SM107).

    On SM107 only FlashInfer TRTLLM-Gen has paged-context kernels for the extra
    page sizes (its cubins ship with it), so the route exists iff it is enabled.
    """
    if get_sm_version() != 107:
        return
    # Imported here: the FMHA backends import the attention classes this module serves.
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )
    from tensorrt_llm._torch.attention.backends.fmha.registry import get_enabled_fmha_lib_classes

    if FlashInferTrtllmGenFmha not in get_enabled_fmha_lib_classes():
        raise RuntimeError(
            f"SM107 with {tokens_per_block}-token KV pages needs the flashinfer_trtllm_gen FMHA "
            "library, the only one with paged-context kernels for this page size here, but "
            "TLLM_FMHA_LIBS excludes it. Keep flashinfer_trtllm_gen in TLLM_FMHA_LIBS (or unset it)."
        )


# NVFP4 block-scale roles, which only sparse layers carry.
_M3_SCALE_ROLES = frozenset({Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE})
# A sparse layer's main K/V roles, the ones offload keeps in host memory.
_M3_SPARSE_MAIN_ROLES = frozenset({Role.KEY, Role.VALUE}) | _M3_SCALE_ROLES

# Token write slots are int32 ``cell * tokens_per_block + offset``, so a layer's K
# arena may hold at most this many tokens.
_MAX_SPARSE_ARENA_TOKEN_SLOTS = 2**31


class MiniMaxM3SparseOffloadMixin(SparseOffloadCacheMixin):
    """Keep dense layers and index keys resident while offloading sparse K/V blocks.

    An offloaded layer's K/V history lives in host-backed pools, so the layer has
    no page-indexed GPU view: ``get_buffers`` and ``get_block_scale_buffers``
    return None for it, as page-indexed consumers expect of host-backed layers.
    Attention reads the layer's selected history through
    ``get_sparse_arena_buffers``, whose rows are sparse cache arena cells.
    """

    _m3_offloaded_layer_ids: frozenset[int] = frozenset()
    # A head-major page holds one chunk per KV head, so the fetch moves only the heads that read a unit.
    _sparse_offload_unit_masks: bool = True

    def _init_m3_sparse_offload(self, config: MiniMaxM3SparseAttentionConfig | None) -> None:
        sizing = None if config is None else config.get_kv_cache_offload_config()
        self._init_sparse_offload(enabled=sizing is not None, topk=None)
        self._m3_topk_blocks = 0 if config is None else config.sparse_topk_blocks
        self._m3_offload_descriptors: dict[int, SparseOffloadLayerDescriptor] | None = None
        self._m3_arena_views: dict[tuple[int, bool], torch.Tensor] = {}
        # Each physical arena as {base address: bytes}. The layer views alias one another,
        # since every one starts at its pool's base and spans the whole pool.
        self._m3_arena_regions: dict[int, int] = {}

    def _set_m3_offloaded_layers(self, sparse_layer_ids: Sequence[int]) -> None:
        self._m3_offloaded_layer_ids = (
            frozenset(sparse_layer_ids) if self._enable_kv_cache_offload else frozenset()
        )

    def offloads_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._m3_offloaded_layer_ids

    def _build_cache_config(self, config: KVCacheManagerConfig) -> KVCacheManagerConfig:
        config = super()._build_cache_config(config)
        if not self._enable_kv_cache_offload:
            return config
        if self.tokens_per_block != 128:
            raise ValueError("MiniMax-M3 KV cache offload requires 128-token pages")
        if self.dtype not in (DataType.FP8, DataType.NVFP4, DataType.BF16, DataType.HALF):
            raise ValueError(f"Unsupported MiniMax-M3 offload KV dtype: {self.dtype}")
        heads = {
            self.num_kv_heads_per_layer[self.layer_offsets[layer]]
            for layer in self.sparse_layer_ids
            if layer in self.layer_offsets
        }
        if len(heads) != 1:
            raise ValueError("MiniMax-M3 offload requires uniform sparse-layer KV head counts")
        local_heads = heads.pop()
        self._sparse_offload_topk = self._m3_topk_blocks * local_heads
        layers = []
        for layer in config.layers:
            if not isinstance(layer, AttentionLayerConfig) or not self.offloads_layer(
                self.pp_layers[int(layer.layer_id)]
            ):
                layers.append(layer)
                continue
            sparse_layer = copy(layer)
            buffers = []
            for buffer in layer.buffers:
                sparse_buffer = copy(buffer)
                if buffer.role in _M3_SPARSE_MAIN_ROLES:
                    sparse_buffer.is_sparse = True
                    sparse_buffer.sparse_unit_chunks = local_heads
                    sparse_buffer.sparse_write_back_granularity = (
                        4 if buffer.role == Role.VALUE_BLOCK_SCALE else 1
                    )
                buffers.append(sparse_buffer)
            sparse_layer.buffers = buffers
            sparse_layer.sparse_cache = sparse_cache_config(
                num_selected_units=self._sparse_offload_topk,
                unit_tokens=self.tokens_per_block,
                tokens_per_block=self.tokens_per_block,
                gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
                include_partial_units=True,
            )
            layers.append(sparse_layer)
        return replace(config, layers=layers)

    def get_sparse_offload_descriptors(self) -> dict[int, SparseOffloadLayerDescriptor]:
        if self._m3_offload_descriptors is None:
            layout = self._sparse_arena_layout()
            descriptors = {
                layer: replace(
                    self._build_sparse_offload_descriptor(
                        layout,
                        self.layer_offsets[layer],
                        Role.KEY,
                        unit_tokens=self.tokens_per_block,
                        scale_role=Role.KEY_BLOCK_SCALE if self.is_nvfp4_layer(layer) else None,
                        name=f"MiniMax-M3 layer {layer}",
                    ),
                    padding_regions=(),
                )
                for layer in self.pp_layers
                if self.offloads_layer(layer)
            }
            for layer, descriptor in descriptors.items():
                cells = descriptor.arena_row_counts[descriptor.data_buffer_index]
                if cells * descriptor.unit_tokens > _MAX_SPARSE_ARENA_TOKEN_SLOTS:
                    raise ValueError(
                        f"MiniMax-M3 KV cache offload: layer {layer}'s sparse cache arena has "
                        f"{cells} cells of {descriptor.unit_tokens} tokens, but token write "
                        "slots are int32 and address at most "
                        f"{_MAX_SPARSE_ARENA_TOKEN_SLOTS // descriptor.unit_tokens} cells. "
                        "Lower max_batch_size or "
                        "sparse_attention_config.kv_cache_offload_config.gpu_cache_factor."
                    )
            self._m3_offload_descriptors = descriptors
        return self._m3_offload_descriptors

    def get_sparse_arena_buffers(
        self, layer_idx: int, kv_layout: Optional[str] = None, *, scales: bool = False
    ) -> torch.Tensor:
        """Return an offloaded layer's K/V arena view, or its NVFP4 scale arena view.

        The view is ``[cells, 2, heads, tokens_per_block, dim]`` for HND and swaps
        the head and token dimensions for NHD. It is indexed by arena cell: the
        layer's write slots and sparse block table name cells, not KV pages.
        """
        if not self.offloads_layer(layer_idx):
            raise ValueError(f"MiniMax-M3 layer {layer_idx} is resident and has no sparse arena")
        view = self._m3_sparse_arena_view(layer_idx, scales=scales)
        return view.transpose(2, 3) if kv_layout == "NHD" else view

    def _m3_sparse_arena_view(self, layer_idx: int, *, scales: bool = False) -> torch.Tensor:
        """A strided [arena pages, K/V, heads, 128, dim] view addressed by K's indices.

        Each lease stores all K cells followed by all V cells. Their displacement
        is constant across leases, so both planes can use K's returned page index.
        NVFP4 scale arenas have the same buffer positions as their data arenas.
        """
        key = (layer_idx, scales)
        if key in self._m3_arena_views:
            return self._m3_arena_views[key]
        descriptor = self.get_sparse_offload_descriptors()[layer_idx]
        layout = self._sparse_arena_layout()
        local = self.layer_offsets[layer_idx]
        k_role, v_role = (
            (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE) if scales else (Role.KEY, Role.VALUE)
        )
        k_id, v_id = BufferId(local, k_role), BufferId(local, v_role)
        k_index, v_index = descriptor.buffer_ids.index(k_id), descriptor.buffer_ids.index(v_id)
        if layout.pool_indices[k_id] != layout.pool_indices[v_id]:
            raise ValueError("MiniMax-M3 sparse K/V must share one arena pool")
        if scales and layout.positions[v_id] != layout.positions[BufferId(local, Role.VALUE)]:
            raise ValueError("MiniMax-M3 value data and scales must have matching arena indices")
        units = layout.max_units_by_group[descriptor.group_id]
        offset = (layout.positions[v_id][1] - layout.positions[k_id][1]) * units
        if (
            offset <= 0
            or descriptor.arena_base_addresses[k_index] != descriptor.arena_base_addresses[v_index]
        ):
            raise ValueError("MiniMax-M3 sparse value cells must follow key cells")
        heads = self.num_kv_heads_per_layer[local]
        dim = self.head_dim_per_layer[local]
        if scales:
            dim, dtype = dim // 16, torch.uint8
        elif self.is_nvfp4_layer(layer_idx):
            dim, dtype = dim // 2, torch.int8
        else:
            dtype = binding_to_torch_dtype(self.dtype)
        page = self.tokens_per_block
        elements = heads * page * dim
        shape = (descriptor.arena_row_counts[k_index] - offset, 2, heads, page, dim)
        strides = (elements, offset * elements, page * dim, dim, 1)
        base = descriptor.arena_base_addresses[k_index]
        view = convert_to_torch_tensor(TensorWrapper(base, dtype, shape, strides=strides))
        self._m3_arena_views[key] = view
        self._m3_arena_regions[base] = (
            descriptor.arena_row_counts[k_index] * elements * view.element_size()
        )
        return view

    def get_sparse_offload_scratch_bytes(self, config: KVCacheManagerConfig) -> int:
        shared = super().get_sparse_offload_scratch_bytes(config)
        if not shared:
            return 0
        # Deduplicated per-head selections, write slots, request IDs, unit lengths,
        # and the logical-block to arena-page table, for eager and graph metadata.
        entries = self.max_batch_size * (
            self._sparse_offload_topk + 3 + self._get_max_blocks_per_seq(self.max_seq_len)
        )
        return shared + SPARSE_OFFLOAD_STATE_COPIES * entries * torch.int32.itemsize


class MiniMaxM3KVCacheManagerV2(MiniMaxM3SparseOffloadMixin, KVCacheManagerV2):
    """KVCacheManagerV2 subclass with a V2-managed paged index-K cache
    per sparse layer.

    Each sparse local layer registers a ``Role.INDEX_KEY``
    :class:`BufferConfig` via :meth:`_extra_buffers_per_layer` so the
    index-K cache participates in the V2 paged lifecycle (allocation,
    free, prefix reuse) and shares ``life_cycle_id`` with main K/V.

    The optional index-V branch is kept as a plain CUDA tensor for the
    rare ``disable_index_value=False`` test path. M3 production sets
    ``disable_index_value=True`` everywhere, so ``_index_v_buffers``
    stays empty in production.

    Constructor extras (forwarded kwargs go to :class:`KVCacheManagerV2`):
      * ``sparse_layer_ids`` — layer indices using sparse attention;
        defaults to :func:`default_sparse_layer_ids`.
      * ``disable_index_value_layer_ids`` — subset whose index-V is
        omitted.
      * ``sparse_index_dim`` — width of the index-K/V vectors.

    Unquantized dense Triton-path layers and shared Eagle3 draft layers run the
    generic TRTLLM attention op, which needs a uniform
    per-layer stride inside a pool. M3's pool is not uniform: here an index-K
    page is as large as a K or V page, so V2 packs K, V and index-K of all
    layers into one pool (3 sub-pages per sparse layer, 2 per dense or draft
    layer). M3's sparse kernels use :meth:`get_buffers`, but native attention
    would read the wrong pages. Each native attention layer gets its own
    virtual attention-op pool rooted at its K page, like
    ``DeepseekV4CacheManager`` does for SWA layers; see
    :meth:`_prepare_page_table_tensor`.
    """

    # Decode-step shortcuts a model opts into (RuntimeHooks.msa); see configure_decode_shortcuts.
    skip_unchanged_block_offsets = False
    reuse_pool_views = False

    _main_kv_storage_layout = "HND"
    _main_kv_view_layout = "NHD"
    _dense_native_layer_ids: Tuple[int, ...] = ()
    # Virtual attention-op pools for dense target and shared draft layers:
    # (attention_op_pool_id, source_storage_pool_id) plus their copy parameters.
    _draft_op_pools: Tuple[Tuple[int, int], ...] = ()
    _draft_page_table_materializers: Tuple[_BasePageTableMaterializer, ...] = ()
    _draft_index_scales: Optional[torch.Tensor] = None
    _draft_kv_offsets: Optional[torch.Tensor] = None
    # Extra page sizes trtllm-gen may use with this manager (see
    # FlashInferTrtllmGenFmha); set with the virtual pools.
    trtllm_gen_extra_tokens_per_block: frozenset = frozenset()
    # A standalone DFlash/DSpark drafter's layers may join as explicit draft layer specs: their own
    # lifecycle keeps them out of the index-K pools, and size-only coalescing keeps the target pools.
    hosts_unified_draft_layers = True
    _separate_nvfp4_coalescing = False

    def __init__(
        self,
        *args,
        sparse_layer_ids=None,
        disable_index_value_layer_ids=None,
        sparse_index_dim: Optional[int] = None,
        **kwargs,
    ):
        # Resolve M3 sparse-layer metadata from explicit kwargs first, then
        # from the executor's ``sparse_attention_config`` and
        # ``pretrained_config`` keywords, then from the M3 checkpoint
        # convention (layers 0..2 dense, 3..N-1 sparse,
        # disable_index_value=True, sparse_index_dim=128). Honoring the
        # executor keywords also makes a non-default sparse layer split or
        # sparse_index_dim authoritative for the cache layout.
        # Peeked (not popped) so the base __init__ still receives them.
        sparse_attention_config = kwargs.get("sparse_attention_config")
        self._init_m3_sparse_offload(sparse_attention_config)
        if self._enable_kv_cache_offload:
            kwargs["sparse_kv_offload_config"] = (
                sparse_attention_config.get_kv_cache_offload_config()
            )
        num_layers = kwargs.get("num_layers")
        implementation = getattr(sparse_attention_config, "implementation", "triton")
        self._main_kv_view_layout = "HND" if implementation == "msa" else "NHD"
        native_dense_cache = kwargs.get("dtype") not in (DataType.FP8, DataType.NVFP4)
        if not self.main_kv_is_head_major(sparse_attention_config, kwargs.get("dtype")):
            self._main_kv_storage_layout = "NHD"

        if sparse_index_dim is None:
            sparse_index_dim = getattr(sparse_attention_config, "sparse_index_dim", None)
            if sparse_index_dim is None:
                sparse_index_dim = 128
        sparse_index_dim = int(sparse_index_dim)
        if sparse_index_dim <= 0:
            raise ValueError(
                f"MiniMax M3 sparse_index_dim must be greater than 0, got {sparse_index_dim}."
            )
        # Shared draft layers sit above the target layers and have no index-K
        # cache, so the sparse-layer default stops at the target range.
        self._shared_draft_layer_ids, num_target_layers = derive_shared_draft_layout(
            num_layers,
            kwargs.get("num_kv_heads"),
            shared_draft_layer_count(kwargs.get("spec_config"), kwargs.get("layer_mask")),
        )
        layer_specs = kwargs.get("layer_specs")
        # Explicit specs declare the draft layers, which are never sparse or native target layers.
        draft_ids = {
            spec.global_layer_id
            for spec in (layer_specs or ())
            if spec.owner is KVCacheLayerOwner.DRAFT
        }
        if layer_specs is not None:
            # Layer specs may be a PP rank's subset: the checkpoint's layer count is the global
            # target count, and without it draft layers still follow every target layer.
            num_hidden_layers = getattr(kwargs.get("pretrained_config"), "num_hidden_layers", None)
            if num_hidden_layers is not None:
                num_target_layers = int(num_hidden_layers)
            elif draft_ids:
                num_target_layers = min(draft_ids)
        if sparse_layer_ids is None:
            sparse_layer_ids = default_sparse_layer_ids(
                kwargs.get("pretrained_config"), num_target_layers
            )
        sparse_layer_ids = [i for i in sparse_layer_ids if int(i) not in draft_ids]
        if disable_index_value_layer_ids is None:
            disable_index_value_layer_ids = list(sparse_layer_ids)

        # Must be set BEFORE super().__init__ — the base
        # ``_build_base_config`` invokes ``_extra_buffers_per_layer``
        # which reads these attributes.
        self.sparse_layer_ids = sorted(int(i) for i in sparse_layer_ids)
        self._set_m3_offloaded_layers(self.sparse_layer_ids)
        if implementation == "triton" and native_dense_cache and num_target_layers is not None:
            self._dense_native_layer_ids = tuple(
                i
                for i in range(num_target_layers)
                if i not in self.sparse_layer_ids and i not in draft_ids
            )
        self.disable_index_value_layer_ids = set(int(i) for i in disable_index_value_layer_ids)
        self.sparse_index_dim = sparse_index_dim
        self.indexer_kv_dtype = str(getattr(sparse_attention_config, "indexer_kv_dtype", "bf16"))
        if self.indexer_kv_dtype not in ("bf16", "fp8"):
            raise ValueError(
                "MiniMax M3 indexer_kv_dtype must be 'bf16' or 'fp8', got "
                f"{self.indexer_kv_dtype!r}."
            )
        # Filled at the end of __init__; the base __init__ may already call get_buffers.
        self._kv_buffers: dict[tuple[int, str], torch.Tensor] = {}
        self._block_scale_buffers: dict[tuple[int, str], torch.Tensor] = {}
        if layer_specs is not None and any(
            spec.owner is KVCacheLayerOwner.DRAFT and spec.dtype == DataType.NVFP4
            for spec in layer_specs
        ):
            # Block scales here belong to the MSA sparse target layers only.
            raise ValueError(f"{type(self).__name__} does not host NVFP4 draft layers.")
        hosts_draft_layers = layer_specs is not None and any(
            spec.owner is KVCacheLayerOwner.DRAFT for spec in layer_specs
        )
        if hosts_draft_layers and kwargs.get("is_disagg") and self._main_kv_storage_layout != "HND":
            # Drafters write head-major K/V, but transfer reads every K/V buffer with the main mapper.
            raise ValueError(
                f"{type(self).__name__} transfers draft layers only with the HND K/V layout."
            )
        if layer_specs is not None and kwargs.get("dtype") == DataType.NVFP4:
            # The hybrid layout of _build_cache_config as specs: FP8 on the dense target layers.
            kwargs["layer_specs"] = tuple(
                replace(spec, dtype=DataType.FP8, buffer_roles=(Role.KEY, Role.VALUE))
                if spec.owner is KVCacheLayerOwner.TARGET
                and spec.dtype == DataType.NVFP4
                and spec.global_layer_id not in self.sparse_layer_ids
                else spec
                for spec in layer_specs
            )
        super().__init__(*args, **kwargs)
        self._unchanged_copies: Dict[int, DeviceCopyBuffer] = {}
        self._pool_views: Dict[tuple, torch.Tensor] = {}

        if hosts_draft_layers:
            groups = self.layer_to_pool_mapping_dict
            target_groups = {groups[self.layer_offsets[layer]] for layer in self.target_layer_ids}
            if any(
                groups[self.layer_offsets[layer]] in target_groups for layer in self.draft_layer_ids
            ):
                # Coalesced with target buffers, draft layers would get target-relative pool offsets.
                self.shutdown()
                raise ValueError(
                    f"{type(self).__name__} hosts draft layers only in their own lifecycle."
                )

        if self.dtype == DataType.NVFP4:
            dense_target_layers = [
                layer
                for layer in (
                    self.target_layer_ids if self.layer_specs is not None else self.layer_offsets
                )
                if layer not in self.sparse_layer_ids and layer not in self._shared_draft_layer_ids
            ]
            logger.info(
                "[m3-kv] hybrid cache active: "
                f"{len(self.sparse_layer_ids)} sparse target layer(s)=NVFP4/P128, "
                f"{len(dense_target_layers)} dense target layer(s)=FP8/P128, "
                f"{len(self._shared_draft_layer_ids)} shared Eagle layer(s)=FP8/P128"
            )

        self._draft_kv_cache_view: Optional["MiniMaxM3DraftKVCacheView"] = None
        index_v_layer_ids = set(self.sparse_layer_ids) - self.disable_index_value_layer_ids
        if self.is_disagg and index_v_layer_ids:
            raise ValueError(
                "MiniMax M3 disaggregated serving requires disable_index_value=True "
                "for every sparse layer because the optional test-only index-V cache "
                "is not managed or transferred by KVCacheManagerV2; enabled layers="
                f"{sorted(index_v_layer_ids)}"
            )

        # Optional plain-tensor index-V cache for non-disabled sparse
        # layers (test-only; production has disable_index_value=True
        # on every sparse layer).
        num_total_slots = self._compute_num_total_slots()
        torch_dtype = self._torch_dtype_for_index_cache()
        device = torch.device("cuda")
        # Resolve the zero-copy index-K views eagerly. The V2 pool geometry
        # stays fixed for this manager's lifetime, but resolving it calls
        # nanobind methods that Dynamo cannot trace from the fused FP8 indexer.
        # Index-K has one head, so HND and NHD share the same physical
        # token order even when the main K/V cache has multiple heads.
        kv_layout = self._main_kv_view_layout
        self._index_k_buffers: dict[int, Optional[torch.Tensor]] = {}
        self._index_v_buffers: dict[int, torch.Tensor] = {}
        for layer_idx in self.sparse_layer_ids:
            if layer_idx not in self.layer_offsets:
                continue
            self._index_k_buffers[layer_idx] = super().get_index_k_buffer(
                layer_idx,
                num_heads=1,
                head_dim=self.sparse_index_dim,
                dtype=torch_dtype,
                kv_layout=kv_layout,
            )
            if layer_idx not in self.disable_index_value_layer_ids:
                self._index_v_buffers[layer_idx] = torch.zeros(
                    (num_total_slots, 1, self.sparse_index_dim),
                    dtype=torch_dtype,
                    device=device,
                )
        # Resolve the K/V and NVFP4 scale views once too: the forward fetches them every step.
        for layer_idx in self.layer_offsets:
            nvfp4 = self.is_nvfp4_layer(layer_idx)
            if self.offloads_layer(layer_idx):
                self.get_sparse_arena_buffers(layer_idx, kv_layout)
                if nvfp4:
                    self.get_sparse_arena_buffers(layer_idx, kv_layout, scales=True)
                continue
            self._kv_buffers[layer_idx, kv_layout] = self.get_buffers(layer_idx, kv_layout)
            if nvfp4:
                self._block_scale_buffers[layer_idx, kv_layout] = self.get_block_scale_buffers(
                    layer_idx, kv_layout
                )
        if _KV_POOL_ZERO_INIT:
            # The KV pools are written only at live slots, and readers that consume a whole block or page (the CSR
            # sparse prefill's V dequant, the full-context decode on a last page's tail) would turn uninitialized
            # bytes into 0 * NaN = NaN. Zero every layer's K/V bytes (NVFP4 sparse, FP8 dense, the drafter's in its
            # own manager), the NVFP4 block scales, the sparse cache arenas and the paged index keys once, before
            # any request runs: every byte a kernel writes is unchanged.
            for view in (
                *self._kv_buffers.values(),
                *self._block_scale_buffers.values(),
                *self._index_k_buffers.values(),
            ):
                if view is not None:
                    view.zero_()
            # Every offloaded layer's arena view spans its whole pool, with overlapping K and V
            # planes, so each physical arena is cleared once as one contiguous byte range.
            for base, nbytes in self._m3_arena_regions.items():
                convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [nbytes])).zero_()

    @staticmethod
    def main_kv_is_head_major(sparse_attention_config: Any, dtype: Optional[DataType]) -> bool:
        """Whether the main K/V buffers use the HND mapper.

        The Triton implementation keeps an FP8 or NVFP4 cache NHD.
        """
        implementation = getattr(sparse_attention_config, "implementation", "triton")
        return not (implementation == "triton" and dtype in (DataType.FP8, DataType.NVFP4))

    def _validate_speculative_config(self, spec_config: DecodingBaseConfig | None) -> None:
        # Dynamic-tree relocation moves packed K/V bytes without their NVFP4
        # block scales, which would pair accepted tokens with stale scales.
        # Linear Eagle3 appends tokens without this relocation.
        if (
            self.dtype == DataType.NVFP4
            and spec_config is not None
            and getattr(spec_config, "use_dynamic_tree", False)
        ):
            raise NotImplementedError(
                "MiniMax-M3 NVFP4 KV cache supports linear Eagle3, but not "
                "dynamic-tree Eagle: accepted-token relocation does not yet "
                "move NVFP4 K/V block scales."
            )

    def _build_cache_config(self, config):
        """Keep dense and Eagle layers in FP8 when sparse layers use NVFP4."""
        layers = []
        for layer in config.layers:
            dense = int(self.pp_layers[int(layer.layer_id)]) not in self.sparse_layer_ids
            if self.dtype == DataType.NVFP4 and dense:
                layer = copy(layer)
                layer.buffers = [
                    buffer for buffer in layer.buffers if buffer.role not in _M3_SCALE_ROLES
                ]
            layers.append(layer)
        return super()._build_cache_config(replace(config, layers=layers))

    def get_disagg_pool_view_partition(self, layer_id: LayerId, role: DataRole) -> tuple:
        """Match resident and offloaded transfer views without splitting resident pools."""
        sparse_main = (
            int(self.pp_layers[int(layer_id)]) in self.sparse_layer_ids
            and role in _M3_SPARSE_MAIN_ROLES
        )
        return super().get_disagg_pool_view_partition(layer_id, role), sparse_main

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role) -> int:
        """Report the hybrid sparse-NVFP4 / dense-FP8 storage footprint."""
        if data_role == Role.ALL and self.offloads_layer(self.pp_layers[local_layer_idx]):
            return self._index_k_bytes_per_token()
        global_layer_idx = int(self.pp_layers[int(local_layer_idx)])
        has_index_k = global_layer_idx in self.sparse_layer_ids
        if data_role == Role.INDEX_KEY:
            return self._index_k_bytes_per_token() if has_index_k else 0

        if self.layer_specs is not None or self.dtype != DataType.NVFP4 or has_index_k:
            # Explicit layer specs carry K/V and scales; index-K is this manager's extra buffer.
            cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        else:
            # NVFP4 dense-target / shared-Eagle FP8 cache calculation.
            if data_role in (Role.KEY_BLOCK_SCALE, Role.VALUE_BLOCK_SCALE):
                return 0
            if data_role == Role.ALL:
                kv_factor = self.kv_factor
            elif data_role in (Role.KEY, Role.VALUE):
                kv_factor = 1
            else:
                return super().get_layer_bytes_per_token(local_layer_idx, data_role)
            cache_bytes = (
                kv_factor
                * self.num_kv_heads_per_layer[int(local_layer_idx)]
                * self.head_dim_per_layer[int(local_layer_idx)]
            )

        if data_role == Role.ALL and has_index_k:
            cache_bytes += self.get_layer_bytes_per_token(local_layer_idx, Role.INDEX_KEY)
        return cache_bytes

    def get_cache_bytes_per_token(self) -> int:
        """GPU pool bytes per token, including index keys and excluding offloaded history."""
        if self._enable_kv_cache_offload:
            return sum(
                self.get_layer_bytes_per_token(layer, Role.ALL)
                for layer in range(self.num_local_layers)
            )
        return super().get_cache_bytes_per_token() + sum(
            self.get_layer_bytes_per_token(local_layer_idx, Role.INDEX_KEY)
            for local_layer_idx in range(self.num_local_layers)
        )

    @classmethod
    def get_cache_size_per_token(cls, model_config, mapping, num_layers=None, **kwargs):
        """Pre-allocation bytes per token, including what the generic estimate leaves out.

        The base classmethod sums K/V for the target layers only, all at the cache dtype. This manager also holds
        one index-K head per sparse layer (replicated on every TP rank), keeps the dense target layers and the
        appended one-model Eagle layers in FP8 when the cache is NVFP4 (see :meth:`_build_cache_config`), and
        allocates those shared draft layers itself. On SM107 the difference is added to the per-token term.
        """
        base = super().get_cache_size_per_token(model_config, mapping, num_layers, **kwargs)
        if (
            not _SM107_EXACT_KV_SIZE_ESTIMATE
            or get_sm_version() != 107
            or kwargs.get("is_draft", False)
        ):
            return base
        extra = cls._extra_bytes_per_token(model_config, mapping, num_layers, kwargs)
        if isinstance(base, tuple):
            return (base[0] + extra,) + tuple(base[1:])
        return base + extra

    @classmethod
    def _extra_bytes_per_token(cls, model_config, mapping, num_layers, kwargs) -> int:
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        num_target_layers = int(num_layers if num_layers is not None else config.num_hidden_layers)
        local_layers = (
            list(mapping.pp_layers(num_target_layers))
            if mapping.pp_size > 1
            else list(range(num_target_layers))
        )
        sparse_layer_ids = kwargs.get("sparse_layer_ids")
        if sparse_layer_ids is None:
            sparse_layer_ids = default_sparse_layer_ids(config, num_target_layers)
        sparse_layer_ids = set(int(layer) for layer in sparse_layer_ids)
        sparse_layers = [layer for layer in local_layers if layer in sparse_layer_ids]
        dense_layers = [layer for layer in local_layers if layer not in sparse_layer_ids]
        tp = 1 if mapping.enable_attention_dp else mapping.tp_size
        kv_heads = max(1, int(config.num_key_value_heads) // tp)
        head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )

        sparse_config = getattr(model_config, "sparse_attention_config", None)
        index_dim = int(getattr(sparse_config, "sparse_index_dim", None) or 128)
        index_elem = 1 if str(getattr(sparse_config, "indexer_kv_dtype", "bf16")) == "fp8" else 2
        extra = len(sparse_layers) * index_dim * index_elem

        kv_elems = 2 * kv_heads * head_dim  # K and V
        quant_config = model_config.quant_config
        nvfp4 = quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache()
        if nvfp4:
            # The base prices every layer as NVFP4 data + block scales; dense layers are FP8.
            extra += len(dense_layers) * (kv_elems - (kv_elems // 2 + kv_elems // 16))
            draft_layer_bytes = kv_elems
        else:
            draft_layer_bytes = None
        spec_config = kwargs.get("spec_config")
        if spec_config is not None and not kwargs.get("use_separate_draft_kv_cache", False):
            num_draft = shared_draft_layer_count(spec_config, None)
            if draft_layer_bytes is None:
                elem = (
                    1
                    if quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache()
                    else 2
                )
                draft_layer_bytes = kv_elems * elem
            extra += num_draft * draft_layer_bytes
        return extra

    def is_nvfp4_layer(self, layer_idx: int) -> bool:
        """Whether ``layer_idx`` stores packed NVFP4 data and block scales."""
        return self.dtype == DataType.NVFP4 and int(layer_idx) in self.sparse_layer_ids

    def is_fp8_dense_layer(self, layer_idx: int) -> bool:
        """Whether a dense target/Eagle layer is the FP8 half of hybrid KV."""
        return self.dtype == DataType.NVFP4 and int(layer_idx) not in self.sparse_layer_ids

    def is_hybrid_draft_layer(self, layer_idx: int) -> bool:
        """Whether a shared Eagle layer is read through :class:`MiniMaxM3DraftKVCacheView`."""
        return self.is_fp8_dense_layer(layer_idx) and int(layer_idx) in self._shared_draft_layer_ids

    @property
    def uses_hybrid_nvfp4_kv_cache(self) -> bool:
        return self.dtype == DataType.NVFP4

    def _get_block_scale_role(self, role_a: DataRole, layer_id: int) -> Optional[DataRole]:
        if not self.is_nvfp4_layer(int(self.pp_layers[layer_id])):
            return None
        return super()._get_block_scale_role(role_a, layer_id)

    def get_draft_kv_cache_view(
        self,
    ) -> Optional[Union["MiniMaxM3DraftKVCacheView", "MiniMaxM3KVCacheManagerV2"]]:
        """FP8/P128 view of the shared draft layer in a hybrid NVFP4 cache, or None.

        FP8/BF16 caches address the draft layer through this manager's own
        attention-op pools instead. With explicit draft layer specs, this
        manager itself is the draft view.

        Only meaningful on a target manager carrying appended one-model
        draft layers; built lazily so the manager's page tables exist. A
        method rather than a property so ``getattr`` fetches it without
        executing it (see ``get_draft_kv_cache_manager``).
        """
        if self.layer_specs is not None:
            # Explicit draft layers are addressed through this manager itself.
            return super().get_draft_kv_cache_view()
        if self.dtype != DataType.NVFP4 or self.is_draft or not self._shared_draft_layer_ids:
            return None
        if self.enable_swa_scratch_reuse:
            raise NotImplementedError(
                "MiniMax-M3 shared Eagle3 draft layers do not support SWA scratch reuse."
            )
        # Shared IDs are global, but only the last pipeline rank owns draft layers.
        draft_layers = [
            layer_idx
            for layer_idx in self._shared_draft_layer_ids
            if layer_idx in self.layer_offsets
        ]
        if not draft_layers:
            return None
        if self._draft_kv_cache_view is None:
            self._draft_kv_cache_view = MiniMaxM3DraftKVCacheView(self, draft_layers)
            logger.info(
                "[unified-kv] draft KV cache view active "
                f"(flat_page_bound={self._draft_kv_cache_view.blocks_in_primary_pool})"
            )
        return self._draft_kv_cache_view

    def _iter_cache_buffers_for_invalid_check(self) -> Iterator[Tuple[int, torch.Tensor]]:
        """Scan target layers through their slot-indexed views, which cover only that layer.

        The base class's explicit-spec path selects rows of a base view, which only draft layers
        keep here.
        """
        for layer_id, buffer in super()._iter_cache_buffers_for_invalid_check():
            if self.layer_specs is None or (
                self.get_layer_owner(layer_id) is KVCacheLayerOwner.DRAFT
            ):
                yield layer_id, buffer
            else:
                yield layer_id, self.get_buffers(layer_id)

    def add_dummy_requests(self, *args: Any, **kwargs: Any) -> Optional[List[LlmRequest]]:
        """Drop the draft KV cache view before delegating.

        The base method mirrors dummy KV caches into a *separate* draft
        manager. With shared draft layers a dummy request's blocks already
        span the drafter's pool (pools allocate in lockstep per logical
        block), and the view owns no block lifecycle. Explicit draft layers
        are this manager's own, so their view is this manager itself.
        """
        draft_kv_cache_manager = kwargs.get("draft_kv_cache_manager")
        if draft_kv_cache_manager is self or isinstance(
            draft_kv_cache_manager, MiniMaxM3DraftKVCacheView
        ):
            kwargs["draft_kv_cache_manager"] = None
        return super().add_dummy_requests(*args, **kwargs)

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        """Base pool tables plus one virtual pool per native attention layer.

        See the class docstring for why. The virtual pool reuses the source
        pool's slot ids; :meth:`copy_batch_block_offsets` scales them.
        """
        super()._prepare_page_table_tensor(index_mapper_capacity)
        # Explicit draft layers keep the pools: the unified drafter reads their block offsets.
        if self.dtype == DataType.NVFP4 and self.layer_specs is None:
            # Nothing reads a hybrid cache's own block offsets: MSA layers address pages
            # by slot id and the shared draft layer reads MiniMaxM3DraftKVCacheView's
            # table. Without pools, a new reader fails instead of reading unfilled offsets.
            self.num_attention_op_pools = 0
        native_layers = [
            layer_idx
            for layer_idx in (*self._dense_native_layer_ids, *self._shared_draft_layer_ids)
            if layer_idx in self.layer_offsets
        ]
        if self.is_draft:
            # A separate draft manager holds only draft layers, which all run
            # native attention and use their own pool tables; it needs the P128
            # opt-in but no virtual pools. (MiniMax-M3 Eagle3 shares the target
            # manager today; this keeps a separate one on the trtllm-gen route.)
            if self.tokens_per_block == 128 and self.dtype != DataType.NVFP4:
                _require_trtllm_gen_extra_page_route(128)
                self.trtllm_gen_extra_tokens_per_block = frozenset({128})
            return
        if not native_layers:
            return
        if self.enable_swa_scratch_reuse:
            raise NotImplementedError(
                "MiniMax-M3 native attention layers do not support SWA scratch reuse."
            )
        if self.dtype == DataType.NVFP4:
            # Hybrid draft layers use MiniMaxM3DraftKVCacheView, which also
            # carries their P128 trtllm-gen opt-in.
            return
        # Native layers run at the target's 128-token pages. trtllm-gen has P128
        # kernels for their dense-GQA shapes but not for every shape, so opt in
        # here rather than in the global allowlist. On SM107 this opt-in is the
        # only route for these layers: the native FMHA libraries have no P128 paged-context kernels.
        if self.tokens_per_block == 128:
            # On SM107 the dense layers keep SDPA (see the model's native dense attention
            # setup), so only the shared draft layers need the route there.
            if any(i in self.layer_offsets for i in self._shared_draft_layer_ids):
                _require_trtllm_gen_extra_page_route(128)
            self.trtllm_gen_extra_tokens_per_block = frozenset({128})
        if self._use_per_layer_page_tables:
            # Per-layer page tables already give every layer its own pool.
            return
        geometry = []
        for layer_idx in native_layers:
            key_base_addr, _dtype, _num_slots, sub_pages_per_slot, _shape = self._kv_slot_geometry(
                layer_idx
            )
            geometry.append((self.layer_offsets[layer_idx], key_base_addr, sub_pages_per_slot))
        (
            self.kv_cache_pool_pointers,
            self.kv_cache_pool_mapping,
            self._draft_index_scales,
            self._draft_kv_offsets,
            op_pools,
        ) = extend_attention_op_pools_for_shared_draft_layers(
            self.kv_cache_pool_pointers, self.kv_cache_pool_mapping, self.num_pools, geometry
        )
        self._draft_op_pools = tuple(op_pools)
        if self._page_table_materializer.uses_device_expansion:
            self._draft_page_table_materializers = tuple(
                _BasePageTableMaterializer(
                    self.host_kv_cache_block_offsets[source_pool_id : source_pool_id + 1],
                    self._stream,
                    self._draft_index_scales[i : i + 1],
                    self._draft_kv_offsets[i : i + 1],
                )
                for i, (_, source_pool_id) in enumerate(op_pools)
            )
        self.num_attention_op_pools = self.num_pools + len(op_pools)
        logger.info(
            f"[unified-kv] native attention layers {native_layers} share the target KV cache manager; "
            f"attention-op pools {[pool for pool, _ in op_pools]} address their pages."
        )

    def _prepare_swa_scratch_copy_tensors(self, index_mapper_capacity: int) -> None:
        # Staging for the per-layer block-offset copy, which a pool-less hybrid NVFP4 cache never runs.
        self._draft_attention_op_rows: Optional[slice] = None
        if self.dtype != DataType.NVFP4 or self.layer_specs is not None:
            super()._prepare_swa_scratch_copy_tensors(index_mapper_capacity)
        if self.dtype != DataType.NVFP4 or self.layer_specs is None:
            return
        # A hybrid cache's target layers address pages by slot id, so only the explicit
        # draft layers read attention-op block offsets: build just their rows each step.
        rows = sorted(
            int(self.layer_offsets[layer])
            for layer in self.draft_layer_ids
            if layer in self.layer_offsets
        )
        if not rows or rows != list(range(rows[0], rows[-1] + 1)):
            return
        sl = slice(rows[0], rows[-1] + 1)
        self._draft_attention_op_rows = sl
        self._device_attention_op_pool_ids = self._device_attention_op_pool_ids[sl].contiguous()
        self._device_attention_op_scales = self._device_attention_op_scales[sl].contiguous()
        self._device_attention_op_layer_offsets = self._device_attention_op_layer_offsets[
            sl
        ].contiguous()
        self._device_attention_op_scratch_pages = self._device_attention_op_scratch_pages[
            sl
        ].contiguous()
        self._device_attention_op_block_offsets_staging = (
            self._device_attention_op_block_offsets_staging[sl].clone()
        )

    def _copy_batch_block_offsets_per_layer(
        self, dst_tensor: torch.Tensor, *args: Any, **kwargs: Any
    ) -> None:
        """Fill only the draft layers' rows when the staging holds just those."""
        rows = getattr(self, "_draft_attention_op_rows", None)
        # The base slices dst and staging to num_attention_op_pools rows; both views
        # here have exactly the draft rows, so the slices keep them whole.
        super()._copy_batch_block_offsets_per_layer(
            dst_tensor if rows is None else dst_tensor[rows], *args, **kwargs
        )

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ) -> None:
        if self.num_attention_op_pools == 0:
            return
        guard = None
        key = (
            dst_tensor.dtype,
            dst_tensor.storage_offset(),
            tuple(dst_tensor.shape),
            tuple(dst_tensor.stride()),
            tuple(request_ids),
            beam_width,
            num_seqs,
            max_blocks,
        )
        if self.skip_unchanged_block_offsets:
            address = dst_tensor.untyped_storage().data_ptr()
            guard = self._unchanged_copies.setdefault(address, DeviceCopyBuffer(dst_tensor))
            if num_contexts != 0 or (
                dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing()
            ):
                guard.invalidate()
                guard = None
            elif guard.matches(self.host_kv_cache_block_offsets, key=key, exact=True):
                return
            else:
                guard.invalidate()
        # The base materializer owns only the storage-pool output rows; virtual
        # draft pools are filled below with their own conversion metadata.
        base_dst = dst_tensor[: self.num_pools] if self._draft_op_pools else dst_tensor
        super().copy_batch_block_offsets(
            base_dst, request_ids, beam_width, num_contexts, num_seqs, max_blocks=max_blocks
        )
        if not self._draft_op_pools:
            if guard is not None:
                guard.record(self.host_kv_cache_block_offsets, key=key)
            return
        # Fill each virtual pool from its source pool's slot ids with the draft
        # layer's scale.
        copy_idx = self.index_mapper.get_copy_index(request_ids, num_contexts, beam_width)
        for i, (op_pool_id, source_pool_id) in enumerate(self._draft_op_pools):
            if self._draft_page_table_materializers:
                self._draft_page_table_materializers[i].copy_block_offsets_to(
                    dst_tensor[op_pool_id : op_pool_id + 1], copy_idx
                )
                continue
            copy_batch_block_offsets_to_device(
                self.host_kv_cache_block_offsets[source_pool_id : source_pool_id + 1],
                dst_tensor[op_pool_id : op_pool_id + 1],
                copy_idx,
                self._draft_index_scales[i : i + 1],
                self._draft_kv_offsets[i : i + 1],
                self._stream.cuda_stream,
            )

        if guard is not None:
            guard.record(self.host_kv_cache_block_offsets, key=key)

    def update_resources(self, scheduled_batch, attn_metadata=None, kv_cache_dtype_byte_size=None):
        # Only tree acceptance relocates draft KV, which M3's pool layout cannot do.
        if any(r.py_num_accepted_draft_tokens_indices for r in scheduled_batch.generation_requests):
            raise NotImplementedError("MiniMax-M3 does not relocate accepted draft tokens.")
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, List[BufferConfig]]:
        """Register a per-sparse-layer ``Role.INDEX_KEY`` :class:`BufferConfig`.

        ``size`` is bytes per **block**: :meth:`_index_k_bytes_per_token`
        times ``tokens_per_block``, the same per-token size
        :meth:`get_layer_bytes_per_token` reports. Keyed by **local** layer
        id — the base ``_build_base_config`` iterates local ids, so keying
        by global ids would silently skip registration on non-trivial
        PP ranks.
        """
        size_per_block = self._index_k_bytes_per_token() * tokens_per_block
        return {
            self.layer_offsets[layer_id]: [BufferConfig(role=Role.INDEX_KEY, size=size_per_block)]
            for layer_id in self.sparse_layer_ids
            if layer_id in self.layer_offsets
        }

    def page_table_spec(self) -> PageTableSpec:
        """K/V and their block scales split by head as the backend writes them: token-major for
        the Triton backend over an FP8 or NVFP4 cache, else head-major (``_main_kv_storage_layout``);
        index-K alike on every rank."""
        return replace(
            super().page_table_spec(),
            role_layouts={Role.INDEX_KEY: Replicated()},
            default_layout=ByHead(token_major=self._main_kv_storage_layout == "NHD"),
        )

    @property
    def _main_kv_mapper_kind(self) -> MapperKind:
        return MapperKind.HND if self._main_kv_storage_layout == "HND" else MapperKind.NHD

    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        """Declare the backend's main K/V layout and replicated index-K."""
        return {
            Role.ALL: self._main_kv_mapper_kind,
            Role.INDEX_KEY: MapperKind.REPLICATED,
        }

    def _main_kv_layout_name(self) -> str:
        """Return the layout name of the main K/V storage, ``"HND"`` or ``"NHD"``."""
        return self._main_kv_storage_layout

    def _compute_num_total_slots(self) -> int:
        """Total token slots across all blocks in the main K pool.

        Sizes the plain-tensor index-V cache only; the V2-managed
        index-K cache pulls its slot count from ``Role.INDEX_KEY``'s
        page upper bound.
        """
        if not self.layer_offsets:
            return int(self.max_batch_size * self.max_seq_len)
        any_layer_offset = next(iter(self.layer_offsets.values()))
        page_upper = self.impl.get_page_index_upper_bound(any_layer_offset, Role.KEY)
        kv_factor = 1 if self.kv_cache_type == CacheTypeCpp.SELFKONLY else 2
        return int((page_upper // kv_factor) * self.tokens_per_block)

    def _index_k_bytes_per_token(self) -> int:
        """Bytes of one token's index-K row on a sparse layer."""
        index_dtype = self._torch_dtype_for_index_cache()
        return self.sparse_index_dim * torch.empty(0, dtype=index_dtype).element_size()

    def _torch_dtype_for_index_cache(self) -> torch.dtype:
        """Return the independently configured index-cache storage dtype."""
        if self.indexer_kv_dtype == "fp8":
            return torch.float8_e4m3fn
        return torch.bfloat16

    def get_index_k_buffer(
        self, layer_idx: int, kv_layout: Optional[str] = None
    ) -> Optional[torch.Tensor]:
        """Return the V2-managed index-K view in the selected backend's layout.

        Views are resolved during initialization so compiled forwards only
        read tensors, without entering the C++ pool-address accessors.
        """
        if kv_layout is None:
            kv_layout = self._main_kv_view_layout
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        buffer = self._index_k_buffers.get(layer_idx)
        if buffer is not None and kv_layout != self._main_kv_view_layout:
            return buffer.transpose(1, 2)
        return buffer

    def get_index_v_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Plain-tensor index-V cache for non-disabled sparse layers."""
        return self._index_v_buffers.get(layer_idx)

    def has_index_value(self, layer_idx: int) -> bool:
        return layer_idx in self._index_v_buffers

    def validate_sleep_config(self, mode: RestoreMode) -> None:
        """Reject KV sleep with external index-V buffers or sparse KV offload."""
        if self._index_v_buffers:
            raise ValueError(
                "KV_CACHE sleep does not support MiniMaxM3 index-V buffers: they are "
                "indexed by KV slot outside the native pools, so restored pages would "
                "not match them."
            )
        if self._enable_kv_cache_offload:
            raise ValueError(
                "KV_CACHE sleep does not support MiniMax-M3 sparse KV offload. "
                "Exclude KV_CACHE from the release."
            )
        super().validate_sleep_config(mode)

    def _kv_slot_geometry(
        self, layer_idx: int, kv_layout: Optional[str] = None
    ) -> Tuple[int, torch.dtype, int, int, List[int]]:
        """Where a layer's K/V live in the coalesced pool.

        Returns ``(addr_key, torch_dtype, num_slots, scale, page_shape)``:
        ``scale`` sub-pages per slot, this layer's K at sub-page 0 and V at
        sub-page 1 from ``addr_key``. Used by :meth:`get_buffers` and the draft
        layers' virtual pools. ``kv_layout`` defaults to the backend's layout.
        """
        if kv_layout is None:
            kv_layout = self._main_kv_layout_name()
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if self.kv_cache_type == CacheTypeCpp.SELFKONLY:
            raise NotImplementedError(
                "MiniMaxM3KVCacheManagerV2 does not support the SELFKONLY cache type"
            )

        layer_offset = self.layer_offsets[layer_idx]
        addr_key = self.impl.get_mem_pool_base_address(layer_offset, Role.KEY)
        addr_value = self.impl.get_mem_pool_base_address(layer_offset, Role.VALUE)
        page_stride_key = self.impl.get_page_stride(layer_offset, Role.KEY)
        page_stride_value = self.impl.get_page_stride(layer_offset, Role.VALUE)
        # V2 always lays V immediately after K within the per-layer
        # contribution to a slot. The slice ``[:, :2]`` depends on this.
        assert addr_key + page_stride_key == addr_value, (
            f"MiniMaxM3 requires addr_K + page_stride "
            f"== addr_V (V immediately after K in slot); got "
            f"addr_K={addr_key} page_stride_K={page_stride_key} "
            f"addr_V={addr_value} for layer {layer_idx}."
        )
        assert page_stride_key == page_stride_value, (
            f"MiniMaxM3 requires equal K and V page "
            f"strides; got K={page_stride_key} V="
            f"{page_stride_value}."
        )

        converter = self.impl.get_page_index_converter(layer_offset, Role.KEY)
        scale = int(converter.scale)
        layer_offset_pages = int(converter.layer_offset)
        page_upper_K = self.impl.get_page_index_upper_bound(layer_offset, Role.KEY)
        num_slots_total = page_upper_K + layer_offset_pages
        assert num_slots_total % scale == 0, (
            f"V2 storage inconsistency: page_upper_K + "
            f"layer_offset_pages = {num_slots_total} is not "
            f"divisible by scale = {scale}."
        )
        num_slots = num_slots_total // scale

        element_per_container = 1
        dtype = self.dtype
        if self.is_nvfp4_layer(layer_idx):
            element_per_container = 2
            torch_dtype = torch.int8
        else:
            dtype = DataType.FP8 if self.is_fp8_dense_layer(layer_idx) else dtype
            torch_dtype = binding_to_torch_dtype(dtype)

        layer_head_dim = self.head_dim_per_layer[layer_offset]
        num_kv_heads = self.num_kv_heads_per_layer[layer_offset]
        containers = layer_head_dim // element_per_container

        if kv_layout == "NHD":
            page_shape = [self.tokens_per_block, num_kv_heads, containers]
        else:
            page_shape = [num_kv_heads, self.tokens_per_block, containers]
        return addr_key, torch_dtype, num_slots, scale, page_shape

    def get_buffers(
        self, layer_idx: int, kv_layout: Optional[str] = None
    ) -> Optional[torch.Tensor]:
        """Return a paged K+V view with strides spanning the coalesced pool.

        The base :meth:`KVCacheManagerV2.get_buffers` produces a
        ``[num_pages, kv_factor, ...]`` view with contiguous strides
        that assume the slot holds exactly one layer's K+V. In M3's
        pool the slot packs K+V for *all* layers of the group
        (``scale >= 2 * num_layers_in_group``), so the base view's
        dim-0 stride does not reach the next slot's K for this layer.
        (When INDEX_KEY's per-block size coincides with K/V's, it is
        coalesced into the same pool and contributes to ``scale`` too.)

        Native dense attention uses HND physical storage. The Triton sparse
        path receives a strided NHD view of the same allocation. The Triton
        NVFP4 configuration retains its legacy storage and dense path;
        MSA retains its existing HND and hybrid NVFP4/FP8 cache layout.

        The override builds a ``[num_slots, scale, ...]`` view rooted
        at K's base, then slices ``[:, :2]`` to extract K+V. The slice
        preserves the dim-0 stride (``scale * page_stride``), so
        ``view[s, 0/1, ...]`` lands on this layer's K/V at slot ``s``.

        Explicit draft layers keep the base view: their own lifecycle's pool holds only their K/V.
        A layer whose history is offloaded to host memory has no paged GPU view and returns None;
        :meth:`get_sparse_arena_buffers` gives the arena its attention reads.
        """
        if self.layer_specs is not None and self.get_layer_owner(layer_idx) is (
            KVCacheLayerOwner.DRAFT
        ):
            return super().get_buffers(
                layer_idx, kv_layout if kv_layout is not None else self._main_kv_layout_name()
            )
        if kv_layout is None:
            kv_layout = self._main_kv_view_layout
        if kv_layout not in ("HND", "NHD"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if self.offloads_layer(layer_idx):
            return None
        view = self._kv_buffers.get((layer_idx, kv_layout))
        if view is not None:
            return view
        addr_key, torch_dtype, num_slots, scale, page_shape = self._kv_slot_geometry(
            layer_idx, self._main_kv_layout_name()
        )
        # Sparse reference kernels use token-major indexing; preserve the
        # native head-major backing and expose a zero-copy strided view.
        return self._pool_view(
            "kv",
            addr_key,
            torch_dtype,
            num_slots,
            scale,
            page_shape,
            transpose=kv_layout != self._main_kv_layout_name(),
        )

    def configure_decode_shortcuts(
        self,
        skip_unchanged_block_offsets: bool,
        reuse_pool_views: bool,
    ) -> None:
        """Turn on the decode-step shortcuts a model opted into.

        ``skip_unchanged_block_offsets``: skip a decode-only block-table copy
        whose inputs equal the previous copy's into the same destination.
        ``reuse_pool_views``: hand out one pool view per geometry instead of
        re-wrapping the pool memory on every attention call.
        """
        self.skip_unchanged_block_offsets = skip_unchanged_block_offsets
        self.reuse_pool_views = reuse_pool_views

    def _pool_view(
        self,
        kind: str,
        addr_key: int,
        torch_dtype: torch.dtype,
        num_slots: int,
        scale: int,
        page_shape: List[int],
        transpose: bool = False,
    ) -> torch.Tensor:
        """The ``[num_slots, 2, ...]`` K+V view of a pool rooted at ``addr_key``; ``transpose`` swaps the
        page's head and token axes (the token-major view of head-major storage).

        The view is a pure function of the pool geometry, which is static once the
        pool is laid out, so with ``reuse_pool_views`` it is built once per geometry
        (a re-laid-out pool has another key). Inference-mode views are inference
        tensors, so each mode keeps its own.
        """
        key = (
            kind,
            addr_key,
            torch_dtype,
            num_slots,
            scale,
            tuple(page_shape),
            transpose,
            torch.is_inference_mode_enabled(),
        )
        view = self._pool_views.get(key) if self.reuse_pool_views else None
        if view is None:
            full_slot_shape = [num_slots, scale, *page_shape]
            full_view = convert_to_torch_tensor(
                TensorWrapper(addr_key, torch_dtype, full_slot_shape)
            )
            view = full_view[:, :2]
            if transpose:
                view = view.transpose(2, 3)
            if self.reuse_pool_views:
                self._pool_views[key] = view
        return view

    def _kv_scale_slot_geometry(
        self, layer_idx: int, kv_layout: Optional[str]
    ) -> Tuple[int, torch.dtype, int, int, List[int]]:
        """Resolve one layer's NVFP4 K/V scale pages in their coalesced pool.

        The scale pool mirrors the packed-data pool's K-then-V ordering, but
        its page unit is one E4M3 byte per 16 logical cache elements.  Keeping
        this geometry separate from :meth:`_kv_slot_geometry` is important:
        the two pools have different byte strides even when their page-index
        converters have the same scale.
        """
        if not self.is_nvfp4_layer(layer_idx):
            raise RuntimeError("NVFP4 block-scale buffers require an NVFP4 KV cache")
        if kv_layout is None:
            kv_layout = self._main_kv_layout_name()
        if kv_layout not in ("NHD", "HND"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        if self.kv_cache_type == CacheTypeCpp.SELFKONLY:
            raise NotImplementedError(
                "MiniMaxM3KVCacheManagerV2 does not support the SELFKONLY cache type"
            )

        layer_offset = self.layer_offsets[layer_idx]
        k_role = Role.KEY_BLOCK_SCALE
        v_role = Role.VALUE_BLOCK_SCALE
        addr_key = self.impl.get_mem_pool_base_address(layer_offset, k_role)
        addr_value = self.impl.get_mem_pool_base_address(layer_offset, v_role)
        page_stride_key = self.impl.get_page_stride(layer_offset, k_role)
        page_stride_value = self.impl.get_page_stride(layer_offset, v_role)
        assert addr_key + page_stride_key == addr_value, (
            "MiniMaxM3 NVFP4 scale pool requires K scale immediately followed "
            f"by V scale; got K={addr_key} stride={page_stride_key} V={addr_value}."
        )
        assert page_stride_key == page_stride_value, (
            "MiniMaxM3 NVFP4 K/V scale page strides differ: "
            f"K={page_stride_key} V={page_stride_value}."
        )

        converter = self.impl.get_page_index_converter(layer_offset, k_role)
        scale = int(converter.scale)
        layer_offset_pages = int(converter.layer_offset)
        page_upper = self.impl.get_page_index_upper_bound(layer_offset, k_role)
        num_slots_total = page_upper + layer_offset_pages
        assert num_slots_total % scale == 0, (
            "NVFP4 scale storage inconsistency: page_upper + layer_offset = "
            f"{num_slots_total} is not divisible by scale={scale}."
        )
        num_slots = num_slots_total // scale

        head_dim = self.head_dim_per_layer[layer_offset]
        assert head_dim % 16 == 0, f"NVFP4 head_dim must be divisible by 16, got {head_dim}"
        num_kv_heads = self.num_kv_heads_per_layer[layer_offset]
        scale_cols = head_dim // 16
        if kv_layout == "NHD":
            page_shape = [self.tokens_per_block, num_kv_heads, scale_cols]
        else:
            page_shape = [num_kv_heads, self.tokens_per_block, scale_cols]
        return addr_key, torch.uint8, num_slots, scale, page_shape

    def get_block_scale_buffers(
        self, layer_idx: int, kv_layout: Optional[str] = None
    ) -> Optional[torch.Tensor]:
        """Return paged NVFP4 K+V E4M3 scale-byte views for ``layer_idx``.

        None for an offloaded layer, like :meth:`get_buffers`.
        """
        if self.offloads_layer(layer_idx):
            return None
        view = self._block_scale_buffers.get((layer_idx, kv_layout or self._main_kv_layout_name()))
        if view is not None:
            return view
        addr_key, torch_dtype, num_slots, scale, page_shape = self._kv_scale_slot_geometry(
            layer_idx, kv_layout
        )
        return self._pool_view("scale", addr_key, torch_dtype, num_slots, scale, page_shape)

    def get_kv_subpage_pool(
        self, layer_idx: int, kv_layout: str = "HND"
    ) -> Tuple[torch.Tensor, int]:
        """Return (flat_pool, subpages_per_slot) for flat-block consumers.

        trtllm-gen addresses K and V pages independently, through a
        [batch, 2, max_blocks] block table into one flat
        [num_subpages, *page_shape] pool. That is expressible here even though
        the per-layer stride is not uniform: a slot packs scale equal-sized
        sub-pages, of which this layer owns two adjacent ones, so rooting the
        flat pool at this layer's K puts slot s's K at s * scale and its V at
        s * scale + 1.

        The view stops two sub-pages past the last slot's K rather than
        spanning num_slots * scale, which would run off the pool by whatever
        this layer's K offset is inside a slot.
        """
        if kv_layout not in ("HND", "NHD"):
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")
        addr_key, torch_dtype, num_slots, scale, page_shape = self._kv_slot_geometry(
            layer_idx, self._main_kv_layout_name()
        )
        num_subpages = (num_slots - 1) * scale + 2
        flat = convert_to_torch_tensor(
            TensorWrapper(addr_key, torch_dtype, [num_subpages, *page_shape])
        )
        return (flat if kv_layout == self._main_kv_layout_name() else flat.transpose(1, 2)), scale

    def _kv_pool_mapping_offset(self, layer_id, layer_group_id, key_base_addr) -> int:
        """Pool-mapping offset from the layer's physical position in its pool.

        The base formula ``exact_div(addr_offset, key_bytes * kv_factor *
        tokens_per_block)`` assumes each layer contributes exactly K+V to
        its pool slot. When index-K coalesces into the K/V pool the layer
        stride is non-uniform (sparse layers add an INDEX_KEY sub-page),
        so no uniform-stride offset exists. The M3 forward path uses
        :meth:`get_buffers` / :meth:`get_index_k_buffer` rather than this
        mapping, so the offset just needs to be a consistent per-layer
        position. Rank the group's layers by their K base address instead
        of by ``layer_grouping`` iteration order: the ordering of
        ``layer_grouping`` is not a V2 API contract, while the address
        rank always reflects the physical slot layout (and keeps the
        NVFP4 ``block_scale_offset == offset`` cross-check in the base
        pool-mapping loop meaningful).
        """
        layers_by_addr = sorted(
            self.impl.layer_grouping[int(layer_group_id)],
            key=lambda lid: self.impl.get_mem_pool_base_address(
                lid, Role.KEY, PageIndexMode.SHARED
            ),
        )
        return layers_by_addr.index(int(layer_id))

    def get_batch_cache_indices(
        self,
        request_ids: List[int],
        layer_idx: Optional[int] = None,
        num_blocks_per_seq: Optional[Sequence[int]] = None,
        *,
        raw_indices: bool = False,
    ) -> List[List[int]]:
        """Return indices into a layer's :meth:`get_buffers` view.

        Explicit draft layers keep the base view, so their indices take the base
        conversion; every other layer gets raw slot ids.
        """
        if (
            self.layer_specs is None
            or layer_idx is None
            or self.get_layer_owner(layer_idx) is not KVCacheLayerOwner.DRAFT
        ):
            return super().get_batch_cache_indices(
                request_ids, layer_idx, num_blocks_per_seq, raw_indices=raw_indices
            )
        return KVCacheManagerV2._get_batch_cache_indices_by_pool_id(
            self,
            request_ids,
            pool_id=self.layer_to_pool_mapping_dict[self.layer_offsets[layer_idx]],
            is_kv_aggregate=not raw_indices,
            num_blocks_per_seq=num_blocks_per_seq,
            index_scale=1 if raw_indices else self.get_layer_page_index_scale(layer_idx),
            kv_factor=self.get_layer_kv_factor(layer_idx),
        )

    def _get_batch_cache_indices_by_pool_id(
        self,
        request_ids,
        *,
        pool_id: int = 0,
        is_kv_aggregate: bool = True,
        num_blocks_per_seq: Optional[Sequence[int]] = None,
        index_scale: Optional[int] = None,
        kv_factor: Optional[int] = None,
    ):
        """Return page indices; padded entries remain ``BAD_PAGE_INDEX`` (-1).

        The base method converts slot ids to V1-style block ids via
        ``base_idx * index_scales[pool_id] // kv_factor``, which is
        only correct when each layer contributes exactly K+V. M3's slot
        packs K+V for all layers of the group, so the scale breaks the
        V1 conversion and produces out-of-bounds block ids during V2
        warmup.

        Bypass the conversion: the M3 forward path indexes paged
        views (built by :meth:`get_buffers` /
        :meth:`get_index_k_buffer`) directly by slot id.
        ``BAD_PAGE_INDEX`` slots remain ``-1`` here because disaggregation's
        :class:`KVRegionExtractorV1` filters ``region_ids >= 0``.
        :meth:`get_block_ids_per_seq` maps them to zero for the attention
        metadata's padded tensor.

        Args:
            request_ids: Request IDs whose page-index rows are returned.
            pool_id: V2 pool whose page indices are requested.
            is_kv_aggregate: Kept for compatibility with the base virtual method.
            num_blocks_per_seq: Optional per-request truncation limits. When
                omitted, preserve the full padded width required by MiniMax
                CUDA-graph metadata initialization.
            index_scale: Kept for compatibility with the base virtual method;
                M3 bypasses the V1 block-id conversion entirely, so any
                caller-supplied scale is ignored alongside ``index_scales``.
            kv_factor: Kept for compatibility with the base virtual method;
                M3 returns raw slot IDs without KV aggregation.
        """
        res = []
        for req_idx, req_id in enumerate(request_ids):
            kv_cache = self.kv_cache_map[req_id]
            base_page_indices = kv_cache.get_base_page_indices(pool_id)
            if num_blocks_per_seq is not None:
                num_blocks = min(kv_cache.num_blocks, num_blocks_per_seq[req_idx])
                base_page_indices = base_page_indices[:num_blocks]
            res.append(list(base_page_indices))
        return res

    def get_block_ids_per_seq(self, request_ids):
        """Return per-request slot ids matching the per-layer paged view's dim-0.

        Drops the base's final ``i // num_local_layers`` step (paired
        with the base ``index_scales`` multiplication that's also
        bypassed here). Pads with ``0`` to preserve shape.

        The rows are written through a numpy view of a single zero-filled,
        pinned result, so the attention metadata builders ship it to the device
        in one asynchronous copy. Each row is slice-copied from the request's
        pool-0 page-index view (an int32 array), the same row
        :meth:`get_batch_cache_indices` returns: the view spans the whole
        ``max_seq_len`` capacity, so building it as a Python list would cost
        host time on every decode step in proportion to ``max_seq_len``, not
        to the live context.
        """
        views = [self.kv_cache_map[req_id].get_base_page_indices(0) for req_id in request_ids]
        max_blocks = max((len(view) for view in views), default=0)
        padded_tensor = torch.zeros(
            (len(views), max_blocks), dtype=torch.int32, pin_memory=prefer_pinned()
        )
        rows = padded_tensor.numpy()
        for row, view in zip(rows, views):
            row[: len(view)] = view
        # BAD_PAGE_INDEX marks padding, which this tensor reports as 0.
        rows[rows == BAD_PAGE_INDEX] = 0
        return padded_tensor

    def block_id_sources(self, request_ids) -> List[np.ndarray]:
        """Copies of the page-index rows :meth:`get_block_ids_per_seq` reads for ``request_ids``.

        The table that method builds is a function of these rows alone, so a
        caller that keeps a table together with its sources can tell, through
        :meth:`block_ids_per_seq_unchanged` or :meth:`block_id_column_updates`,
        whether a rebuild would give the same table.
        """
        return [
            np.array(self.kv_cache_map[req_id].get_base_page_indices(0), copy=True)
            for req_id in request_ids
        ]

    def block_ids_per_seq_unchanged(self, request_ids, sources: Sequence[np.ndarray]) -> bool:
        """Whether :meth:`get_block_ids_per_seq` of ``request_ids`` would rebuild the table made from ``sources``
        (:meth:`block_id_sources` of the same requests): every request's page-index row is still equal to its source,
        in length and values."""
        if len(sources) != len(request_ids):
            return False
        for req_id, source in zip(request_ids, sources):
            row = np.asarray(self.kv_cache_map[req_id].get_base_page_indices(0))
            if row.shape != source.shape or not np.array_equal(row, source):
                return False
        return True

    def block_id_column_updates(
        self, request_ids, sources: Sequence[np.ndarray]
    ) -> Optional[Tuple[List[np.ndarray], List[Tuple[int, int, int, np.ndarray]]]]:
        """The changes :meth:`get_block_ids_per_seq` of ``request_ids`` would show against the table made from
        ``sources`` (:meth:`block_id_sources` of the same requests).

        Returns ``(new_sources, spans)``: ``new_sources`` as :meth:`block_id_sources` returns them now, and for each
        changed row one ``(row, lo, hi, values)``, where ``values`` (int32, ``BAD_PAGE_INDEX`` reported as 0, as in
        :meth:`get_block_ids_per_seq`) are the rebuilt table's columns ``lo:hi``, from the first through the last
        changed one. Every column outside the spans is unchanged. None when the number of rows or a row's length
        changed (the rebuilt table's shape could change).
        """
        if len(sources) != len(request_ids):
            return None
        new_sources = self.block_id_sources(request_ids)
        spans = []
        for row, (old, new) in enumerate(zip(sources, new_sources)):
            if old.shape != new.shape:
                return None
            changed = np.flatnonzero(old != new)
            if changed.size == 0:
                continue
            lo, hi = int(changed[0]), int(changed[-1]) + 1
            values = new[lo:hi].astype(np.int32)
            values[values == BAD_PAGE_INDEX] = 0
            spans.append((row, lo, hi, values))
        return new_sources, spans


class MiniMaxM3DraftKVCacheView:
    """The shared Eagle layer of a hybrid NVFP4 cache, presented as an FP8 cache.

    The draft layer runs the generic TRTLLM attention op, which reads the KV
    dtype, pool pointers and block tables from the metadata's manager; the
    shared manager's are NVFP4, with ``[data, scale]`` pool pointers. This view
    flows wherever a separate draft manager would (``get_draft_kv_cache_manager``
    and the attention-metadata draft swap), with dtype FP8 and one pool rooted at
    the draft layer's K page: slot ``s`` is K page ``s * scale`` and V page
    ``s * scale + 1`` (see :meth:`MiniMaxM3KVCacheManagerV2.get_kv_subpage_pool`).
    Everything else, block lifecycle included, stays with the shared manager.

    Args:
        manager: The shared target manager that owns the draft layer's storage.
        draft_layer_ids: This rank's shared draft layers; exactly one is supported.
    """

    dtype = DataType.FP8
    num_pools = num_attention_op_pools = 1
    # P128 is opted in here, not globally: trtllm-gen ships P128 kernels for this
    # dense-GQA draft shape, but many other shapes in its artifact are P32-only.
    trtllm_gen_extra_tokens_per_block = frozenset({128})

    def __init__(self, manager: MiniMaxM3KVCacheManagerV2, draft_layer_ids: Sequence[int]) -> None:
        if len(draft_layer_ids) != 1:
            raise NotImplementedError(
                "MiniMax-M3 draft KV cache views support exactly one local shared draft layer; "
                f"got {len(draft_layer_ids)}. Multiple layers require separate pool roots."
            )
        if manager.tokens_per_block in self.trtllm_gen_extra_tokens_per_block:
            _require_trtllm_gen_extra_page_route(manager.tokens_per_block)
        self._manager = manager
        self._unchanged_copies: Dict[int, DeviceCopyBuffer] = {}
        layer_id = draft_layer_ids[0]
        local = int(manager.layer_offsets[layer_id])
        self._local_layer_idx = local
        # get_kv_subpage_pool checks that V immediately follows K, hence kv_offset 1.
        flat_pool, slot_stride = manager.get_kv_subpage_pool(layer_id)
        # Set rather than delegated: the manager's bound counts from another pool base.
        self.blocks_in_primary_pool = int(flat_pool.shape[0])
        pinned = prefer_pinned()
        self.kv_cache_pool_pointers = torch.tensor(
            [[flat_pool.data_ptr(), 0]], dtype=torch.int64, pin_memory=pinned
        )
        self.kv_cache_pool_mapping = manager.kv_cache_pool_mapping.clone()
        self.kv_cache_pool_mapping[local] = 0
        # The source pool's own index_scales/kv_offset describe its
        # representative layer, not this rerooted draft layer.
        self.index_scales = torch.tensor([slot_stride], dtype=torch.int32, pin_memory=pinned)
        self.kv_offset = torch.tensor([1], dtype=torch.int32, pin_memory=pinned)
        # Slot ids come from the draft layer's lifecycle pool; with per-layer page
        # tables its pool-mapping row holds the layer index instead. C++ keeps
        # these rows current for every live request.
        source_pool = int(manager.impl.get_layer_group_id(local))
        self.host_kv_cache_block_offsets = manager.host_kv_cache_block_offsets[
            source_pool : source_pool + 1
        ]
        self._page_table_materializer = _BasePageTableMaterializer(
            self.host_kv_cache_block_offsets,
            manager._stream,
            self.index_scales,
            self.kv_offset,
        )

    def _check_layer(self, local_layer_idx: int) -> None:
        if local_layer_idx != self._local_layer_idx:
            raise ValueError("MiniMax-M3 draft cache view only addresses its shared draft layer")

    def get_attention_op_num_blocks(self, local_layer_idx: int) -> int:
        """Page bound relative to this view's draft-K root."""
        self._check_layer(local_layer_idx)
        return self.blocks_in_primary_pool

    def get_attention_op_kv_page_offset(self, local_layer_idx: int) -> int:
        """V immediately follows this layer's K page in each slot."""
        self._check_layer(local_layer_idx)
        return 1

    def __getattr__(self, name):
        manager = self.__dict__.get("_manager")
        if manager is None:
            raise AttributeError(name)
        return getattr(manager, name)

    def free_resources(self, request) -> None:
        """No-op: block lifecycle belongs to the shared manager."""

    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ) -> None:
        """Fill the draft block table with V2's single device copy.

        Not delegated to :meth:`KVCacheManagerV2.copy_batch_block_offsets`, which
        would follow the target's per-layer page tables through ``__getattr__``.
        """
        assert beam_width == 1, "beam_width must be 1 for KVCacheManagerV2"
        manager = self._manager
        guard = None
        key = (
            dst_tensor.dtype,
            dst_tensor.storage_offset(),
            tuple(dst_tensor.shape),
            tuple(dst_tensor.stride()),
            tuple(request_ids),
            beam_width,
            num_seqs,
            max_blocks,
        )
        if manager.skip_unchanged_block_offsets:
            address = dst_tensor.untyped_storage().data_ptr()
            guard = self._unchanged_copies.setdefault(address, DeviceCopyBuffer(dst_tensor))
            if num_contexts != 0 or (
                dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing()
            ):
                guard.invalidate()
                guard = None
            elif guard.matches(self.host_kv_cache_block_offsets, key=key, exact=True):
                return
            else:
                guard.invalidate()
        copy_idx = manager.index_mapper.get_copy_index(request_ids, num_contexts, beam_width)
        assert copy_idx.shape[0] == num_seqs
        if self._page_table_materializer.uses_device_expansion:
            self._page_table_materializer.copy_block_offsets_to(dst_tensor, copy_idx)
        else:
            copy_batch_block_offsets_to_device(
                self.host_kv_cache_block_offsets,
                dst_tensor,
                copy_idx,
                self.index_scales,
                self.kv_offset,
                manager._stream.cuda_stream,
            )
        if guard is not None:
            guard.record(self.host_kv_cache_block_offsets, key=key)


def get_minimax_m3_kv_cache_manager_cls():
    """Backward-compatible accessor; prefer importing the class directly."""
    return MiniMaxM3KVCacheManagerV2


__all__ = [
    "MiniMaxM3DraftKVCacheView",
    "MiniMaxM3KVCacheManagerV2",
    "MiniMaxM3SparseIndexCache",
    "default_sparse_layer_ids",
    "derive_shared_draft_layout",
    "extend_attention_op_pools_for_shared_draft_layers",
    "get_minimax_m3_kv_cache_manager_cls",
    "shared_draft_layer_count",
]
