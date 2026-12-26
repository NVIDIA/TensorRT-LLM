# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store global target KV as E4M3 and keep sliding and draft KV in BF16."""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from tensorrt_llm._torch.model_config import ModelConfig, _get_kv_cache_layer_specs
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
    _raise_on_every_rank,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier, PageIndexMode


class _CopySite(device_copy.CopySiteEnum):
    TABLE = ("ergo.cache.table", device_copy.Direction.D2D)


@dataclass(frozen=True)
class E4m3AttentionPages:
    """Physical HND pages and their pool-indexed K/V offset table, owned by one manager."""

    blocks: torch.Tensor
    table_index: int


@dataclass
class _TableExtents:
    """How many columns of each row plane (one row's K or V of one per-layer table) of a page-table
    storage may hold page indices. The engine's batch-size views of the storage share them."""

    address: int
    nbytes: int
    columns: np.ndarray
    views: list[weakref.ReferenceType[torch.Tensor]] = field(default_factory=list)


class ErgoKVCacheManager(KVCacheManagerV2):
    """Bind global attention to the E4M3 pages of a mixed KV cache."""

    requires_unified_layer_specs = True
    native_per_layer_copy = True
    _supports_defer_decode_resize = True
    _e4m3_attention_pages: tuple[E4m3AttentionPages | None, ...] = ()
    # The storage that bounded per-layer copies write, and the extents of its row planes.
    _table_extents: _TableExtents | None = None
    _captured_per_layer_copy = False

    @classmethod
    def accepts_appended_draft_layers(cls) -> bool:
        return True

    @classmethod
    def resolve_unified_layer_specs(
        cls, model_config: ModelConfig, layers: tuple[KVCacheLayerSpec, ...]
    ) -> tuple[KVCacheLayerSpec, ...]:
        """Use the model's declared windows even if sizing temporarily caps the sequence length."""
        layout = _get_kv_cache_layer_specs(model_config)
        config = model_config.pretrained_config
        if config is None:
            raise ValueError("Ergo KV storage requires a pretrained model configuration")
        target = config.num_hidden_layers
        if not layout or len(layout) != target:
            raise ValueError(f"Expected one layer description per target layer ({target})")
        if len(layers) <= target:
            raise ValueError(f"Expected a standalone drafter after {target} target layers")
        result = []
        for i, spec in enumerate(layers):
            if spec.dtype != DataType.BF16:
                raise ValueError(f"Expected BF16 base KV at layer {i}, got {spec.dtype}")
            if spec.global_layer_id != i:
                raise ValueError(f"Expected global layer {i}, got {spec.global_layer_id}")
            expected = KVCacheLayerOwner.TARGET if i < target else KVCacheLayerOwner.DRAFT
            if spec.owner != expected:
                raise ValueError(f"Expected {expected} at layer {i}, got {spec.owner}")
            if i < target and layout[i].attention_window is None:
                if spec.sliding_window_size is not None:
                    raise ValueError(f"Global KV layer {i} has window {spec.sliding_window_size}")
                spec = replace(spec, dtype=DataType.FP8)
            result.append(spec)
        return tuple(result)

    def bind_unified_layer_specs(self) -> None:
        if not self.is_disagg:
            return
        if self.layer_specs is None:
            raise ValueError("Disaggregated Ergo requires explicit layer specs")
        self.prepare_e4m3_attention_pages(
            frozenset(
                spec.global_layer_id for spec in self.layer_specs if spec.dtype == DataType.FP8
            )
        )

    def prepare_e4m3_attention_pages(self, global_layers: frozenset[int]) -> None:
        """Publish page views only when every participating rank can bind its layout."""
        error = None
        bindings = ()
        try:
            bindings = self._bind_e4m3_attention_pages(global_layers)
        except Exception as exc:  # noqa: BLE001 - propagate a local binding failure to every rank
            error = exc
        _raise_on_every_rank(error, self.mapping, "Binding E4M3 attention pages")
        self._e4m3_attention_pages = bindings

    def _bind_e4m3_attention_pages(
        self, global_layers: frozenset[int]
    ) -> tuple[E4m3AttentionPages | None, ...]:
        """Validate native pool extents and build non-owning HND views before warmup."""
        if not global_layers:
            raise ValueError("Missing E4M3 target layers")
        if self._e4m3_attention_pages:
            raise ValueError("E4M3 attention pages are already bound")
        if not self._use_per_layer_page_tables:
            raise ValueError("E4M3 page binding needs per-layer K/V offset tables")
        if self.layer_specs is None:
            raise ValueError("E4M3 page binding needs explicit layer specs")

        # Block-table offsets address GPU hot pages, even when the manager also offloads to host.
        gpu_roots: dict[int, int] = {}
        for group in self.impl.pool_group_descs:
            for pool in group.pools:
                if pool.storage_medium != CacheTier.GPU_MEM:
                    continue
                root = int(pool.base_address)
                if not root or root in gpu_roots:
                    raise ValueError("Missing or ambiguous native GPU pool root")
                gpu_roots[root] = int(group.num_slots) * int(pool.slot_bytes)
        bindings: list[E4m3AttentionPages | None] = [None] * len(self.layer_specs)
        owned_roots: dict[KVCacheLayerOwner, set[int]] = {
            KVCacheLayerOwner.TARGET: set(),
            KVCacheLayerOwner.DRAFT: set(),
        }
        bound_ids = set()
        for local, spec in enumerate(self.layer_specs):
            if self.layer_offsets[spec.global_layer_id] != local:
                raise ValueError("Attention storage specs are not in local page-table order")
            if spec.buffer_roles != (Role.KEY, Role.VALUE):
                raise ValueError("Only plain K and V planes support this mixed storage layout")
            if spec.global_layer_id not in global_layers and spec.dtype != DataType.BF16:
                raise ValueError("Undeclared and draft KV layers must remain BF16")
            root = int(
                self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.PER_LAYER)
            )
            v_root = int(
                self.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.PER_LAYER)
            )
            if root not in gpu_roots or v_root not in gpu_roots:
                raise ValueError("Hot K/V planes must belong to native GPU pools")
            owned_roots[spec.owner].update((root, v_root))
            if spec.global_layer_id not in global_layers:
                continue
            if spec.owner is not KVCacheLayerOwner.TARGET:
                raise ValueError(f"E4M3 layer {local} has owner {spec.owner}, expected target")
            if spec.dtype != DataType.FP8:
                raise ValueError(f"E4M3 layer {local} has dtype {spec.dtype}, expected FP8")
            if spec.sliding_window_size is not None:
                raise ValueError(f"E4M3 layer {local} has window {spec.sliding_window_size}")
            index, offset = self.kv_cache_pool_mapping[local].tolist()
            if (index, offset) != (local, 0):
                raise ValueError(
                    f"Layer {local} has pool mapping {(index, offset)}, expected {(local, 0)}"
                )
            if root % 128:
                raise ValueError(f"Layer {local} has a K pool alignment remainder of {root % 128}")
            if root != v_root:
                raise ValueError(f"Layer {local} K and V pool origins differ")
            if root != int(self.kv_cache_pool_pointers[index, 0]):
                raise ValueError(f"Layer {local} pool origin differs from attention table {index}")
            page_bytes = self.tokens_per_block * spec.num_kv_heads * spec.head_dim
            blocks, remainder = divmod(gpu_roots[root], page_bytes)
            if remainder or blocks <= 0:
                raise ValueError("E4M3 pages need a GPU pool containing whole physical pages")
            offsets = []
            for role in (Role.KEY, Role.VALUE):
                converter = self.impl.get_page_index_converter(local, role)
                role_offset = int(converter.layer_offset)
                shared = int(self.impl.get_mem_pool_base_address(local, role, PageIndexMode.SHARED))
                name = f"Layer {local} role {role}"
                if converter.expansion != 1:
                    raise ValueError(f"{name} has page expansion {converter.expansion}, expected 1")
                if not 0 <= role_offset < blocks:
                    raise ValueError(f"{name} offset {role_offset} outside [0, {blocks})")
                stride = self.impl.get_page_stride(local, role)
                if stride != page_bytes:
                    raise ValueError(f"{name} stride {stride}, expected {page_bytes} bytes")
                upper = self.impl.get_page_index_upper_bound(local, role)
                if upper + role_offset != blocks:
                    raise ValueError(
                        f"{name} extent {upper + role_offset}, expected {blocks} pages"
                    )
                if shared != root + role_offset * page_bytes:
                    raise ValueError(f"{name} shared offset differs from page {role_offset}")
                offsets.append(role_offset)
            if offsets[0] == offsets[1]:
                raise ValueError("The K and V planes of a layer may not alias")
            shape = (blocks, spec.num_kv_heads, self.tokens_per_block, spec.head_dim)
            pages = convert_to_torch_tensor(TensorWrapper(root, torch.float8_e4m3fn, shape))
            bindings[local] = E4m3AttentionPages(pages, index)
            bound_ids.add(spec.global_layer_id)
        if bound_ids != global_layers:
            raise ValueError(
                f"Expected E4M3 layers {sorted(global_layers)}, got {sorted(bound_ids)}"
            )
        if not owned_roots[KVCacheLayerOwner.DRAFT]:
            raise ValueError("No draft KV pool")
        if owned_roots[KVCacheLayerOwner.TARGET] & owned_roots[KVCacheLayerOwner.DRAFT]:
            raise ValueError("Target and draft layers share a physical pool")
        return tuple(bindings)

    def get_e4m3_attention_pages(self, global_layer_id: int) -> E4m3AttentionPages:
        """Return this manager's prebound view; the caller must keep the manager alive while used."""
        if not self._e4m3_attention_pages:
            raise RuntimeError("E4M3 attention pages have not been prepared")
        binding = self._e4m3_attention_pages[self.layer_offsets[global_layer_id]]
        if binding is None:
            raise ValueError(f"Layer {global_layer_id} has no bound E4M3 target pages")
        return binding

    def _copy_bounded_per_layer_rows(
        self,
        dst_tensor: torch.Tensor,
        request_ids: list[int],
        copy_idx: torch.Tensor,
        num_seqs: int,
        max_blocks: int | None,
    ) -> bool:
        """Copy the live columns and clear what earlier rows left beyond them. Host rows hold
        BAD_PAGE_INDEX after their blocks, reservation included, and the conversion keeps it."""
        state, self._table_extents = self._table_extents, None
        if dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing():
            # A captured writer can run again without a call to this method.
            self._captured_per_layer_copy = True
        width = self.max_blocks_per_seq
        if (
            self._captured_per_layer_copy
            or max_blocks is not None
            or num_seqs < 1
            or len(request_ids) != num_seqs
            or self.max_beam_width != 1
            or self.kv_cache_type == CacheTypeCpp.CROSS
            or self.enable_swa_scratch_reuse
            or self._page_table_materializer.uses_device_staging
            or dst_tensor.dim() != 4
            or dst_tensor.dtype != torch.int32
            or dst_tensor.shape[1] < num_seqs
            or dst_tensor.shape[2:] != (2, width)
            or not dst_tensor.is_contiguous()
            or dst_tensor.storage_offset() % width
        ):
            return False
        allocated = []
        for request_id in request_ids:
            cache = self.kv_cache_map.get(request_id)
            if cache is None or cache.batch_row is not None:
                return False
            allocated.append(int(cache.num_blocks))
        storage = dst_tensor.untyped_storage()
        if (
            state is None
            or state.address != storage.data_ptr()
            or state.nbytes != storage.nbytes()
            # A view the engine dropped: its storage may have been rebound.
            or any(view() is None for view in state.views)
        ):
            # Until its first bounded write, a plane may hold page indices in every column.
            count = storage.nbytes() // (dst_tensor.element_size() * width)
            state = _TableExtents(
                storage.data_ptr(), storage.nbytes(), np.full(count, width, dtype=np.int64)
            )
        if all(view() is not dst_tensor for view in state.views):
            state.views.append(weakref.ref(dst_tensor))
        # The storage planes of the batch's K and V rows in every per-layer table.
        tables = np.arange(self.num_attention_op_pools)[:, None]
        first = dst_tensor.storage_offset() // width
        planes = first + 2 * (tables * dst_tensor.shape[1] + np.arange(num_seqs)[None, :])
        planes = np.stack((planes, planes + 1), axis=-1)
        live = np.asarray(allocated, dtype=np.int64)
        # Rewrite every column an earlier row may have left a page index in, plus the attention
        # kernels' prefetch margin beyond the live range.
        reach = max(int(state.columns[planes].max()), int(live.max()))
        self._copy_per_layer_block_offsets(
            dst_tensor, copy_idx, num_seqs, min(width, reach + 64), self._stream
        )
        state.columns[planes] = live[None, :, None]
        self._table_extents = state
        return True

    def _copy_batch_block_offsets_per_layer(
        self,
        dst_tensor: torch.Tensor,
        request_ids: list[int],
        copy_idx: torch.Tensor,
        num_contexts: int,
        num_seqs: int,
        max_blocks: int | None,
    ) -> None:
        if self.limit_per_layer_block_offsets and self._copy_bounded_per_layer_rows(
            dst_tensor, request_ids, copy_idx, num_seqs, max_blocks
        ):
            return
        super()._copy_batch_block_offsets_per_layer(
            dst_tensor, request_ids, copy_idx, num_contexts, num_seqs, max_blocks
        )

    def _write_per_layer_block_offsets(
        self,
        source: torch.Tensor,
        rows: torch.Tensor,
        dst_tensor: torch.Tensor,
        num_blocks: int,
        stream: torch.cuda.Stream,
    ) -> None:
        # The native kernel addresses contiguous rows. A graph can supply a strided view.
        if dst_tensor.is_contiguous():
            super()._write_per_layer_block_offsets(source, rows, dst_tensor, num_blocks, stream)
            return
        pools = min(dst_tensor.size(0), self.num_attention_op_pools)
        with torch.cuda.stream(stream):
            output = dst_tensor.new_empty((pools, rows.size(0), *dst_tensor.shape[2:]))
            super()._write_per_layer_block_offsets(source, rows, output, num_blocks, stream)
            device_copy.copy(
                _CopySite.TABLE,
                dst_tensor[:pools, : rows.size(0), :, :num_blocks],
                output[..., :num_blocks],
            )

    def _shutdown_caches(self) -> None:
        self._e4m3_attention_pages = ()
        super()._shutdown_caches()
