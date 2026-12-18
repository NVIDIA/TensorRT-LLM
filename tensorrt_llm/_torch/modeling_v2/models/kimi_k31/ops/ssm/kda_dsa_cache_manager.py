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
"""Kimi KDA hybrid cache manager with a DSA indexer K-cache on its MLA layers."""

from __future__ import annotations

import os
import sys
from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

import torch

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_cache import (
    _get_indexer_k_cache_bytes_per_token,
    _get_indexer_k_cache_size_per_token,
    derive_indexer_k_cache_layer_mask,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (
    K31DSAParams,
    k31_dsa_params,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_cache_manager import (
    K31HybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    _is_disagg_context_server,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, PageIndexMode

from .kda_midchunk import KdaMidchunkCacheMixin

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

# Active during PP>1 context lookahead proposals (positive integer pass token; 0 = off)
# so each lookahead pass onboards L1/L2->L0 pages on its own side CUDA stream from a small
# ring instead of stalling the current microbatch's compute stream or head-of-line blocking
# previously proposed microbatches. Requests are adopted onto the main stream in `prepare_resources`.
_PP_ONBOARD_SIDE_STREAM: ContextVar[int] = ContextVar("k31_pp_onboard_side_stream", default=0)


def _apply_k31_periodic_snapshot_env(kv_cache_config) -> None:
    """Apply `TRTLLM_K31_PERIODIC_SNAPSHOT_INTERVAL` to `mamba_state_config` when explicitly set."""
    if kv_cache_config is None or not getattr(kv_cache_config, "enable_block_reuse", False):
        return
    raw = os.environ.get("TRTLLM_K31_PERIODIC_SNAPSHOT_INTERVAL", "").strip()
    if not raw:
        return
    try:
        interval = int(raw)
    except ValueError:
        return
    if interval <= 0:
        return
    state_cfg = getattr(kv_cache_config, "mamba_state_config", None)
    if state_cfg is not None and int(getattr(state_cfg, "periodic_snapshot_interval", 0) or 0) == 0:
        state_cfg.periodic_snapshot_interval = interval


class KimiK3DSAHybridCacheManager(KdaMidchunkCacheMixin, K31HybridCacheManager):
    """Kimi K3 KDA/MLA cache plus a DSA indexer K-cache (Kimi K3.1).

    Kimi K3.1 adds a DeepSeek sparse-attention indexer to its MLA layers. The
    indexer keys live in one extra ``Role.INDEX_KEY`` buffer per indexer layer,
    so they share allocation, reuse and release with the latent KV pages. The
    DSA accessors mirror the engine's V2 DSA cache manager, except that local layer
    indices also cover the KDA layers, which own neither a K page nor an
    indexer buffer.
    """

    # Read by ``is_dsa_cache_manager``: the DSA backend and metadata may use
    # this manager's indexer K-cache and primary-pool page mapping.
    provides_dsa_indexer_k_cache = True
    # Virtual cache levels: 24 FP8 MLA+DSA layers use 352-byte ``fp8rope`` records read in gpu.lo via gather;
    # 69 KDA recurrent-state layers and DFlash2 sliding-window draft layers remain on gpu.hi.
    cache_levels_sparse_record_format = "fp8rope"
    cache_levels_modeling_v2_reader = "gather"
    _supports_periodic_conversation_snapshots = True

    @classmethod
    @override
    def cache_levels_low_formats(cls, facts: object) -> tuple:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import sparse_record_low_formats

        return sparse_record_low_formats(
            facts,
            cls.cache_levels_sparse_record_format,
            lambda f: super(KimiK3DSAHybridCacheManager, cls).cache_levels_low_formats(f),
        )

    @override
    def __init__(
        self,
        *,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config=None,
        model_config=None,
        kda_midchunk_snapshots: Optional[bool] = None,
        **pool_args,
    ) -> None:
        """Build the hybrid manager with an indexer buffer per DSA layer.

        Args:
            sparse_attention_config: DSA sparse-attention config of the model;
                resolved from ``model_config`` when ``None``.
            pretrained_config: Text config; resolves indexer sharing per layer.
                Resolved from ``model_config`` when ``None``.
            model_config: Engine model config from ``_create_kv_cache_manager``.
            kda_midchunk_snapshots: Whether mid-chunk KDA snapshots are enabled for this target.
            **pool_args: ``K31HybridCacheManager`` arguments; ``layer_mask``
                marks the MLA layers.
        """
        target = getattr(model_config, "modeling_v2_target", None)
        self._kda_prefill_reuse_alignment = getattr(target, "kda_prefill_reuse_alignment", 1)
        self._kda_checkpoints = {}
        self._kda_fetched = set()
        if model_config is not None:
            if sparse_attention_config is None:
                sparse_attention_config = model_config.sparse_attention_config
            if pretrained_config is None:
                raw_config = model_config.pretrained_config
                pretrained_config = getattr(raw_config, "text_config", None) or raw_config
            if kda_midchunk_snapshots is None:
                kda_midchunk_snapshots = bool(getattr(target, "kda_midchunk_snapshots", False))
        self._kda_midchunk_snapshots = bool(kda_midchunk_snapshots)
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for the Kimi DSA cache")
        sparse_params = k31_dsa_params(
            sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config),
            pretrained_config,
        )
        if not isinstance(sparse_params, K31DSAParams):
            raise ValueError("The Kimi DSA cache requires DSA sparse parameters")
        if sparse_params.indexer_k_dtype not in ("fp8", "fp4"):
            raise ValueError(
                "The Kimi K3.1 DSA cache stores FP8 or FP4 indexer keys; got "
                f"indexer_k_dtype={sparse_params.indexer_k_dtype!r}"
            )
        layer_mask = pool_args.get("layer_mask")
        if layer_mask is None:
            raise ValueError("The Kimi DSA cache needs layer_mask to place the indexer buffers")

        # Read by _extra_buffers_per_layer during the base construction.
        self.quant_block_size = 128
        self.index_head_dim = sparse_params.index_head_dim
        self.indexer_k_dtype = sparse_params.indexer_k_dtype
        self.use_fp4 = sparse_params.indexer_k_dtype == "fp4"
        self.contiguous_dsa_prefill = False
        if getattr(target, "supports_contiguous_dsa_prefill", False) is True:
            from ..attention.dsa_prefill_share import contiguous_prefill_deployment

            self.contiguous_dsa_prefill = contiguous_prefill_deployment(
                model_config, sparse_params, pool_args.get("kv_cache_config")
            )
        self.mla_kv_cache_residual_dim = 0
        full_indexer_mask = derive_indexer_k_cache_layer_mask(
            sparse_attention_config, pretrained_config, len(layer_mask)
        )
        self._indexer_layer_ids = frozenset(
            layer_idx
            for layer_idx, (is_attention, has_indexer) in enumerate(
                zip(layer_mask, full_indexer_mask)
            )
            if is_attention and has_indexer
        )
        self._unique_primary_pool: Optional[torch.Tensor] = None
        _apply_k31_periodic_snapshot_env(pool_args.get("kv_cache_config"))

        super().__init__(model_config=model_config, **pool_args)

        short_rows = getattr(target, "kda_short_prefill_rows", None)
        if short_rows is not None:
            self._kda_short_prefill_rows = short_rows(model_config)

        # The MLA layers: every local layer that is neither a KDA layer nor a standalone draft layer
        # (the DFlash2 drafter's transferred context, a pool group of its own).
        self._attention_local_layers = [
            local_layer_idx
            for local_layer_idx in range(self.num_local_layers)
            if not self.is_local_recurrent_layer(local_layer_idx)
            and not self._is_standalone_draft_layer(local_layer_idx)
        ]
        if not self._attention_local_layers:
            raise ValueError("DSA requires at least one local MLA layer")
        self._primary_pool_page_index_params = {}
        for local_layer_idx in self._attention_local_layers:
            converter = self.impl.get_page_index_converter(local_layer_idx, Role.KEY)
            self._primary_pool_page_index_params[local_layer_idx] = (
                int(converter.scale),
                int(converter.layer_offset),
            )
        indexer_local_layers = [
            local_layer_idx
            for local_layer_idx, has_indexer in enumerate(self.indexer_k_cache_local_layer_mask)
            if has_indexer
        ]
        indexer_converters = [
            self.impl.get_page_index_converter(local_layer_idx, Role.INDEX_KEY)
            for local_layer_idx in indexer_local_layers
        ]
        if any(int(converter.expansion) != 1 for converter in indexer_converters):
            raise ValueError("DSA indexer K-cache does not support page expansion")
        # Each cache view starts at its SHARED base address, so the converter's
        # layer offset is already represented by the base pointer.
        self.indexer_k_cache_page_scale = (
            int(indexer_converters[0].scale) if indexer_converters else 1
        )
        if any(
            int(converter.scale) != self.indexer_k_cache_page_scale
            for converter in indexer_converters[1:]
        ):
            raise ValueError("DSA requires a uniform shared INDEX_KEY page mapping across layers")
        self._midchunk_enabled = (
            kda_midchunk_snapshots
            and self.enable_block_reuse
            and not self.is_draft
            and _is_disagg_context_server(self.is_disagg)
            and not self._has_cp_helix
            and (not self.draft_layer_ids or self._draft_kv_factor == 2)
            and self.local_num_mamba_layers > 0
        )
        if self._midchunk_enabled and self.mapping.pp_size > 1:
            self._priority_stride = int(os.getenv("TRTLLM_K31_PP_SSM_PRIORITY_STRIDE", "0"))
            if self._priority_stride < 0:
                raise ValueError("TRTLLM_K31_PP_SSM_PRIORITY_STRIDE must be non-negative")
        if (
            self._midchunk_enabled
            and self._kda_prefill_reuse_alignment == 16
            and self.conversation_manager is not None
            and hasattr(self.conversation_manager, "_bt16_fallback_drop")
        ):
            state_cfg = self.kv_cache_config.mamba_state_config
            self.conversation_manager._bt16_fallback_drop = True
            self.conversation_manager._bt16_periodic_interval = int(
                state_cfg.periodic_snapshot_interval or 0
            )
            self.conversation_manager._bt16_from_start = frozenset(
                state_cfg.additional_snapshot_offsets_from_start or ()
            )
            self.conversation_manager._bt16_from_end = tuple(
                state_cfg.additional_snapshot_offsets_from_end or ()
            )
        self._attention_pool_id = self.layer_to_pool_mapping_dict[self._attention_local_layers[0]]
        self._num_attention_slots = self._count_attention_slots()
        self.indexer_k_cache_pool_per_layer = {
            local_layer_idx: self._get_indexer_k_cache_pool_data(local_layer_idx)
            for local_layer_idx in indexer_local_layers
        }

    @property
    def indexer_k_cache_local_layer_mask(self) -> list[bool]:
        """Indexer ownership of each local layer; KDA layers own none."""
        return [layer_idx in self._indexer_layer_ids for layer_idx in self.pp_layers]

    @override
    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        """One ``Role.INDEX_KEY`` buffer per local indexer layer."""
        return {
            self.layer_offsets[layer_idx]: [
                BufferConfig(
                    role=Role.INDEX_KEY,
                    size=self._indexer_bytes_per_token() * tokens_per_block,
                )
            ]
            for layer_idx in sorted(self._indexer_layer_ids)
            if layer_idx in self.layer_offsets
        }

    def _indexer_bytes_per_token(self) -> int:
        return _get_indexer_k_cache_bytes_per_token(
            self.index_head_dim, self.quant_block_size, self.indexer_k_dtype
        )

    @override
    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        index_bytes = (
            self._indexer_bytes_per_token()
            if local_layer_idx < len(self.pp_layers)
            and self.pp_layers[local_layer_idx] in self._indexer_layer_ids
            else 0
        )
        if data_role == Role.INDEX_KEY:
            return index_bytes
        cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return cache_bytes + index_bytes if data_role == Role.ALL else cache_bytes

    @classmethod
    @override
    def get_cache_size_per_token(
        cls,
        model_config,
        mapping: Mapping,
        *,
        max_batch_size: int,
        kv_cache_config: KvCacheConfig,
        tokens_per_block: int = 32,
        max_seq_len: Optional[int] = None,
        **kwargs,
    ) -> tuple[int, int]:
        _apply_k31_periodic_snapshot_env(kv_cache_config)
        slope, fixed_cost = super().get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        index_bytes_per_token = _get_indexer_k_cache_size_per_token(model_config, mapping)
        state_config = kv_cache_config.mamba_state_config
        seq_limit = max_seq_len if max_seq_len is not None else float("inf")
        has_snapshots = kv_cache_config.enable_block_reuse and (
            0 < state_config.periodic_snapshot_interval <= seq_limit
            or any(
                offset <= seq_limit
                for offset in state_config.additional_snapshot_offsets_from_start
            )
            or any(
                offset < seq_limit for offset in state_config.additional_snapshot_offsets_from_end
            )
        )
        # V2 reserves one partial attention page per resident lineage when
        # snapshots are reachable; include the indexer section of those pages.
        if has_snapshots:
            fixed_cost += (
                max_batch_size * mapping.pp_size * tokens_per_block * index_bytes_per_token
            )
        return slope + index_bytes_per_token, fixed_cost

    @override
    def _num_ssm_states_per_typical_request(
        self,
        capacity: int,
        kv_cache_config: KvCacheConfig,
    ) -> int:
        default_states = super()._num_ssm_states_per_typical_request(capacity, kv_cache_config)
        if not kv_cache_config.enable_block_reuse:
            return default_states
        raw = os.environ.get("TRTLLM_K31_GPU_SSM_STATES_PER_REQUEST", "").strip()
        if not raw:
            return default_states
        try:
            override_states = int(raw)
        except ValueError:
            return default_states
        if override_states <= 0:
            return default_states
        return min(default_states, override_states)

    def get_primary_pool_page_index_params(self, local_layer_idx: int) -> tuple[int, int]:
        """Return the V2 page scale and layer offset of an MLA layer's K page."""
        return self._primary_pool_page_index_params[local_layer_idx]

    def _count_attention_slots(self) -> int:
        """Physical slot count of the MLA K pool (not its V2 page bound)."""
        local_layer_idx = self._attention_local_layers[0]
        converter = self.impl.get_page_index_converter(local_layer_idx, Role.KEY)
        page_upper = self.impl.get_page_index_upper_bound(local_layer_idx, Role.KEY)
        expansion = int(converter.expansion)
        assert page_upper % expansion == 0
        num_pages_with_offset = page_upper // expansion + int(converter.layer_offset)
        scale = int(converter.scale)
        assert num_pages_with_offset % scale == 0
        return num_pages_with_offset // scale

    def _get_indexer_k_cache_pool_data(self, local_layer_idx: int) -> torch.Tensor:
        """Return a contiguous shared-page view for one indexer K-cache."""
        address = self.impl.get_mem_pool_base_address(
            local_layer_idx, Role.INDEX_KEY, PageIndexMode.SHARED
        )
        page_upper = self.impl.get_page_index_upper_bound(local_layer_idx, Role.INDEX_KEY)
        flat_page_size = self.tokens_per_block * self._indexer_bytes_per_token()
        return convert_to_torch_tensor(
            TensorWrapper(address, torch.uint8, [page_upper, flat_page_size])
        )

    def get_indexer_k_cache_buffers(self, layer_idx: int) -> torch.Tensor:
        """Return the page-indexed indexer K-cache view for a global layer."""
        local_layer_idx = self.layer_offsets[layer_idx]
        pool = self.indexer_k_cache_pool_per_layer.get(local_layer_idx)
        assert pool is not None, f"Layer {layer_idx} owns no DSA indexer K-cache."
        return pool.view(pool.shape[0], self.tokens_per_block, 1, self._indexer_bytes_per_token())

    def get_pool_block_indices(
        self,
        num_seqs: int,
        *,
        request_ids: Optional[list[int]] = None,
        num_contexts: int = 0,
        beam_width: int = 1,
    ) -> torch.Tensor:
        """Read the MLA pool's V2 stable slots in current-batch order."""
        if request_ids is None:
            raise ValueError("KimiK3DSAHybridCacheManager requires request_ids to map slots")
        if len(request_ids) != num_seqs:
            raise ValueError(f"Expected {num_seqs} request IDs, got {len(request_ids)}")
        copy_idx = self.index_mapper.get_copy_index(list(request_ids), num_contexts, beam_width)
        copy_idx = copy_idx.to(device="cpu", dtype=torch.long)
        num_cols = self._batch_block_columns(request_ids)
        block_indices = self.host_kv_cache_block_offsets[
            self._attention_pool_id, copy_idx, 0, :num_cols
        ]
        return block_indices.clamp(min=0, max=self._num_attention_slots - 1).to(torch.int32)

    def _batch_block_columns(self, request_ids: list[int]) -> int:
        """Block-table columns that can hold a page of this batch.

        A request's pages cover its KV capacity (every token any kernel reads, draft slots
        included), so columns past the largest capacity hold no page of the batch. Reading only
        those keeps the per-step host gather proportional to the batch's context instead of
        ``max_seq_len``.
        """
        width = self.host_kv_cache_block_offsets.shape[-1]
        capacity = 0
        for request_id in request_ids:
            kv_cache = self.kv_cache_map.get(request_id)
            if kv_cache is None:
                return width
            capacity = max(capacity, int(kv_cache.capacity))
        return min(width, max(1, -(-capacity // self.tokens_per_block)))

    def get_allocated_block_counts(self, request_ids: list[int]) -> torch.Tensor:
        """Pages each request of the batch holds (its KV capacity in blocks), in batch order.

        A request this manager does not hold counts the whole block-table row, as in
        ``_batch_block_columns``.
        """
        width = self.host_kv_cache_block_offsets.shape[-1]
        counts = []
        for request_id in request_ids:
            kv_cache = self.kv_cache_map.get(request_id)
            if kv_cache is None:
                counts.append(width)
            else:
                counts.append(min(width, -(-int(kv_cache.capacity) // self.tokens_per_block)))
        return torch.tensor(counts, dtype=torch.int32)

    def get_unique_primary_pool(self) -> torch.Tensor:
        """Return the MLA K pool as ``[slots, mla_layers, 1, elements]``."""
        if self._unique_primary_pool is not None:
            return self._unique_primary_pool
        if self.kv_factor != 1:
            raise ValueError("DSA requires a SELFKONLY KV cache")
        attention_layers = self._attention_local_layers
        first_layer = attention_layers[0]
        first_converter = self.impl.get_page_index_converter(first_layer, Role.KEY)
        if int(first_converter.expansion) != 1:
            raise ValueError("DSA MLA K-cache does not support page expansion")
        if int(first_converter.scale) != len(attention_layers):
            raise ValueError("DSA requires one uniformly coalesced K page per local MLA layer")
        page_stride = self.impl.get_page_stride(first_layer, Role.KEY)
        base_address = self.impl.get_mem_pool_base_address(
            first_layer, Role.KEY, PageIndexMode.SHARED
        )
        for ordinal, local_layer_idx in enumerate(attention_layers):
            converter = self.impl.get_page_index_converter(local_layer_idx, Role.KEY)
            if int(converter.scale) != int(first_converter.scale) or int(converter.expansion) != 1:
                raise ValueError("DSA requires a uniform page-index mapping across MLA layers")
            if int(converter.layer_offset) != ordinal:
                raise ValueError("DSA requires K pages to follow local MLA-layer order")
            address = self.impl.get_mem_pool_base_address(
                local_layer_idx, Role.KEY, PageIndexMode.SHARED
            )
            if int(address) != int(base_address + ordinal * page_stride):
                raise ValueError("DSA requires contiguous per-layer K pages in each slot")

        head_dim = self.head_dim_per_layer[first_layer]
        num_heads = self.num_kv_heads_per_layer[first_layer]
        elements_per_layer = self.tokens_per_block * num_heads * head_dim
        shape = [self._num_attention_slots, len(attention_layers), 1, elements_per_layer]
        self._unique_primary_pool = convert_to_torch_tensor(
            TensorWrapper(base_address, self.dtype, shape)
        )
        return self._unique_primary_pool

    def _get_pp_onboard_stream(self, pass_id: int) -> torch.cuda.Stream:
        pool = getattr(self, "_pp_onboard_streams", None)
        if not pool:
            pp_size = int(getattr(getattr(self, "mapping", None), "pp_size", 1) or 1)
            pool_size = max(8, pp_size + 4)
            pool = [torch.cuda.Stream(device=self._stream.device) for _ in range(pool_size)]
            self._pp_onboard_streams = pool
        req_streams = getattr(self, "_pp_request_streams", None)
        if req_streams is None:
            req_streams = {}
            self._pp_request_streams = req_streams
        pass_streams = getattr(self, "_pp_pass_streams", None)
        if pass_streams is None:
            pass_streams = {}
            self._pp_pass_streams = pass_streams
        stream = pass_streams.get(pass_id)
        if stream is not None:
            return stream
        busy = {int(s.cuda_stream) for s in req_streams.values()}
        base = (pass_id - 1) % len(pool)
        stream = next(
            (
                pool[(base + offset) % len(pool)]
                for offset in range(len(pool))
                if int(pool[(base + offset) % len(pool)].cuda_stream) not in busy
            ),
            pool[base],
        )
        pass_streams.clear()
        pass_streams[pass_id] = stream
        return stream

    def _clear_pp_onboard_stream(self, request_id: int) -> None:
        req_streams = getattr(self, "_pp_request_streams", None)
        if req_streams:
            req_streams.pop(request_id, None)
        on_side = getattr(self, "_on_allocation_stream", None)
        if on_side:
            on_side.discard(request_id)

    @override
    def _cache_stream(self, request_id: int) -> int:
        req_streams = getattr(self, "_pp_request_streams", None)
        if req_streams:
            stream = req_streams.get(request_id)
            if stream is not None:
                return stream.cuda_stream
        return super()._cache_stream(request_id)

    @override
    def _place_on_allocation_stream(self, req, kv_cache) -> None:
        pass_id = _PP_ONBOARD_SIDE_STREAM.get()
        if (
            pass_id > 0
            and not getattr(req, "is_dummy_request", False)
            and (kv_cache is None or not kv_cache.is_active)
            and getattr(self, "_stream", None) is not None
        ):
            stream = self._get_pp_onboard_stream(pass_id)
            self._pp_request_streams[req.py_request_id] = stream
            return
        super()._place_on_allocation_stream(req, kv_cache)

    def _adopt_pp_onboard_stream(self, scheduled_batch) -> None:
        req_streams = getattr(self, "_pp_request_streams", None)
        if not req_streams or getattr(self, "_stream", None) is None:
            return
        main_stream = self._stream.cuda_stream
        for req in scheduled_batch.context_requests:
            rid = req.py_request_id
            if req_streams.pop(rid, None) is not None:
                kv_cache = self.kv_cache_map.get(rid)
                if kv_cache is not None and int(kv_cache.cuda_stream) != int(main_stream):
                    kv_cache.cuda_stream = main_stream

    @override
    def prepare_context_cache(self, req, reuse_limit=None):
        reused = None
        try:
            reused = super().prepare_context_cache(req, reuse_limit)
            return reused
        finally:
            if reused is None:
                self._clear_pp_onboard_stream(req.py_request_id)

    @override
    def prepare_resources(self, scheduled_batch):
        self._adopt_pp_onboard_stream(scheduled_batch)
        return super().prepare_resources(scheduled_batch)

    @override
    def free_resources(self, request, pin_on_release=False):
        self._clear_pp_onboard_stream(request.py_request_id)
        return super().free_resources(request, pin_on_release)

    @override
    def shutdown(self) -> None:
        self.indexer_k_cache_pool_per_layer = {}
        self._unique_primary_pool = None
        if getattr(self, "_pp_request_streams", None):
            self._pp_request_streams.clear()
        if getattr(self, "_pp_pass_streams", None):
            self._pp_pass_streams.clear()
        if getattr(self, "_pp_onboard_streams", None):
            self._pp_onboard_streams = []
        super().shutdown()
