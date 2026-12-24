# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Store global target KV as E4M3 and keep sliding and draft KV in BF16."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch

from tensorrt_llm._torch.model_config import ModelConfig, _get_kv_cache_layer_specs
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _RESERVED_REQUEST_IDS,
    ContextCacheFactory,
    ContextCachePlan,
    ContextCachePolicy,
    DraftContextWriteSpan,
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    KVCacheManagerV2,
    Role,
    _raise_on_every_rank,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier, PageIndexMode, _KVCache


class _CopySite(device_copy.CopySiteEnum):
    BASE_ROWS = ("ergo.cache.base_rows", device_copy.Direction.H2D)
    TABLE = ("ergo.cache.table", device_copy.Direction.D2D)


@dataclass(frozen=True)
class E4m3AttentionPages:
    """Physical HND pages and their pool-indexed K/V offset table, owned by one manager."""

    blocks: torch.Tensor
    table_index: int


class ErgoKVCacheManager(KVCacheManagerV2):
    """Build mixed storage and bind optional window recovery to its physical pages."""

    requires_unified_layer_specs = True
    native_per_layer_copy = True
    _supports_defer_decode_resize = True
    _e4m3_attention_pages: tuple[E4m3AttentionPages | None, ...] = ()
    _context_cache_policy: ContextCachePolicy | None = None
    # Only the last single-row destination can still have the known invalid suffix.
    _per_layer_extent: tuple[weakref.ReferenceType[torch.Tensor], int, int] | None = None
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

    @property
    def context_cache_policy(self) -> ContextCachePolicy | None:
        return self._context_cache_policy

    def bind_unified_layer_specs(self, plan: ContextCachePlan | None) -> None:
        if not self.is_disagg:
            if plan is not None:
                raise ValueError("Window recovery needs a disaggregated context worker")
            return
        if self.layer_specs is None:
            raise ValueError("Disaggregated Ergo requires explicit layer specs")
        self.prepare_e4m3_attention_pages(
            frozenset(
                spec.global_layer_id for spec in self.layer_specs if spec.dtype == DataType.FP8
            )
        )
        if plan is not None:
            self.bind_context_cache_plan(plan)

    def bind_context_cache_plan(self, plan: ContextCachePlan) -> None:
        """Publish the per-worker policy only after every rank accepts the native layout."""
        error = None
        policy = None
        try:
            if self._context_cache_policy is not None:
                raise ValueError("A context cache plan is already bound")
            if self.kv_cache_map.keys() - _RESERVED_REQUEST_IDS:
                raise ValueError("Bind context cache plans before serving any requests")
            policy = plan.bind(self)
            # A failed first chunk releases the cache, but the request survives to retry.
            self._refused_windows: weakref.WeakSet[LlmRequest] = weakref.WeakSet()
            device = self._device_attention_op_converters.device
            self._window_rows = torch.empty_like(self.host_kv_cache_block_offsets, device=device)
            self._window_indices = torch.arange(
                self.host_kv_cache_block_offsets.size(1), device=device, dtype=torch.int32
            )
        except Exception as exc:  # noqa: BLE001 - agree on binding failures before using the worker
            error = exc
        _raise_on_every_rank(error, self.mapping, "Binding context cache plan")
        self._context_cache_policy = policy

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

    def _copy_single_per_layer_row(
        self,
        dst_tensor: torch.Tensor,
        request_ids: list[int],
        copy_idx: torch.Tensor,
        num_seqs: int,
        max_blocks: int | None,
    ) -> bool:
        """Copy the live columns and clear the previous request's remaining columns.

        The host row contains BAD_PAGE_INDEX after the allocated blocks, including
        the speculative reservation. The native conversion preserves that value.
        A full first write establishes the same suffix in the destination.
        """
        previous = self._per_layer_extent
        self._per_layer_extent = None
        if dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing():
            # A captured writer can run again without a call to this method.
            self._captured_per_layer_copy = True
        if (
            self._captured_per_layer_copy
            or max_blocks is not None
            or num_seqs != 1
            or len(request_ids) != 1
            or self.max_beam_width != 1
            or self.kv_cache_type == CacheTypeCpp.CROSS
            or self._context_cache_policy is not None
            or self.enable_swa_scratch_reuse
            or self._page_table_materializer.uses_device_staging
            or dst_tensor.shape[1:] != (1, 2, self.max_blocks_per_seq)
            or not dst_tensor.is_contiguous()
        ):
            return False
        cache = self.kv_cache_map.get(request_ids[0])
        if cache is None or cache.batch_row is not None:
            return False
        allocated = int(cache.num_blocks)
        width = self.max_blocks_per_seq
        address = dst_tensor.data_ptr()
        if previous is not None and previous[0]() is dst_tensor and previous[1] == address:
            # Include the attention kernel's prefetch margin beyond the live range.
            width = min(width, max(allocated, previous[2]) + 64)
        self._copy_per_layer_block_offsets(dst_tensor, copy_idx, 1, width, self._stream)
        self._per_layer_extent = (weakref.ref(dst_tensor), address, allocated)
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
        if self.limit_per_layer_block_offsets and self._copy_single_per_layer_row(
            dst_tensor, request_ids, copy_idx, num_seqs, max_blocks
        ):
            return
        policy = self._context_cache_policy
        if policy is not None and policy.has_live_windows(request_ids):
            width = self.max_blocks_per_seq if max_blocks is None else max_blocks
            # The transfer source keeps its stable slot order. Only the attention
            # input needs the active rows, with the recovery windows overlaid.
            host = self._page_table_materializer._prepare_host_rows(num_seqs)
            torch.index_select(self.host_kv_cache_block_offsets, 1, copy_idx, out=host)
            rows = self._window_rows.view(-1)[: host.numel()].view_as(host)
            device_copy.copy(_CopySite.BASE_ROWS, rows, host)
            policy.stage_base_rows(request_ids, num_contexts, copy_idx, rows)
            self._write_per_layer_block_offsets(
                rows,
                self._window_indices[:num_seqs],
                dst_tensor,
                width,
                torch.cuda.current_stream(),
            )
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
        with torch.cuda.stream(stream):
            output = dst_tensor.new_empty((dst_tensor.size(0), rows.size(0), *dst_tensor.shape[2:]))
            super()._write_per_layer_block_offsets(source, rows, output, num_blocks, stream)
            device_copy.copy(
                _CopySite.TABLE,
                dst_tensor[:, : rows.size(0), :, :num_blocks],
                output[..., :num_blocks],
            )

    def _match_context_cache(
        self, req: LlmRequest, reuse_limit: int | None, create: ContextCacheFactory
    ) -> tuple[_KVCache | None, int | None]:
        if self._context_cache_policy is not None and self.enable_block_reuse and not req.is_dummy:
            return self._context_cache_policy.match(req, reuse_limit, create)
        return super()._match_context_cache(req, reuse_limit, create)

    def _resume_context_cache(self, req: LlmRequest, kv_cache: _KVCache) -> bool:
        if self._context_cache_policy is not None:
            resumed = self._context_cache_policy.resume(req, kv_cache)
            if resumed is not None:
                return resumed
        return super()._resume_context_cache(req, kv_cache)

    def prepare_context_cache(self, req: LlmRequest, reuse_limit: int | None = None) -> int | None:
        if self._context_cache_policy is not None:
            self._context_cache_policy.check_reuse_limit(req, reuse_limit)
        return super().prepare_context_cache(req, reuse_limit)

    def resize_context(self, req: LlmRequest, num_tokens: int) -> bool:
        resized = super().resize_context(req, num_tokens)
        if (
            not resized
            and self._context_cache_policy is not None
            and req.is_first_context_chunk
            and self._context_cache_policy.context_replay_tokens(req) is not None
        ):
            self._refused_windows.add(req)
        return resized

    def _first_context_position(self, req: LlmRequest, matched: int) -> int:
        if self._context_cache_policy is not None:
            return self._context_cache_policy.first_position(req, matched)
        return matched

    def context_replay_tokens(self, req: LlmRequest) -> int | None:
        if self._context_cache_policy is not None:
            return self._context_cache_policy.context_replay_tokens(req)
        return None

    def draft_context_write_spans(
        self, request_ids: Sequence[int] | None, num_contexts: int
    ) -> dict[int, DraftContextWriteSpan] | None:
        if self._context_cache_policy is not None:
            return self._context_cache_policy.draft_context_write_spans(request_ids, num_contexts)
        return None

    def update_forward_resources(
        self, scheduled_batch: ScheduledRequests, *, wait_for_input_copy: Callable[[], None]
    ) -> None:
        if self._context_cache_policy is not None:
            self._context_cache_policy.after_forward(scheduled_batch)

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False) -> None:
        if self._context_cache_policy is not None:
            self._context_cache_policy.check_request_owner(request)
            if request.is_finished:
                self._refused_windows.discard(request)
        super().free_resources(request, pin_on_release=pin_on_release)

    def _remove_kv_cache(self, request_id: int) -> None:
        if self._context_cache_policy is not None:
            self._context_cache_policy.before_remove(request_id)
        super()._remove_kv_cache(request_id)

    def _shutdown_caches(self) -> None:
        self._e4m3_attention_pages = ()
        if self._context_cache_policy is not None:
            self._context_cache_policy.close()
            self._refused_windows.clear()
        super()._shutdown_caches()
