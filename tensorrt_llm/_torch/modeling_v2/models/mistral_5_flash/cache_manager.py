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
"""Hybrid GDP recurrent, BF16/FP8 sparse-MQA KV, and FP8 DSA indexer cache manager."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2State
from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
    get_nemotron_shortcut_cache_params,
)
from tensorrt_llm._torch.pyexecutor.config_utils import mamba_effective_tp_size
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    resolve_mamba_layer_masks,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec, Replicated
from tensorrt_llm._torch.pyexecutor.resource_manager import get_pp_layers
from tensorrt_llm._utils import (
    TensorWrapper,
    convert_to_torch_tensor,
    get_size_in_bytes,
    prefer_pinned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    LayerId,
    PageIndexMode,
)

INDEX_KEY_SCALE_ROLE = DataRole("index_key_scale")
SPARSE_MQA_FP8_KV_ROLE = DataRole("sparse_mqa_fp8_kv")

# Paged FP8 DSA indexer cache layout: 128B FP8 E4M3 key + 4B FP32 scale = 132 B/tok.
INDEX_KEY_FP8_DTYPE = torch.float8_e4m3fn
INDEX_KEY_SCALE_DTYPE = torch.float32
INDEX_KEY_SCALE_BYTES = 4

# Packed 528-B/tok FP8 sparse-MQA row: 256B FP8 K + 256B FP8 V + 16B pow2 FP32 scales.
SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN = 528
PHASE2_FP8_KV_BYTES_PER_TOKEN = SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN

_ALLOWED_KV_CACHE_DTYPES = frozenset({"auto", "bfloat16", "bf16", "fp8", "fp8_ds_mla"})
_FP8_KV_CACHE_DTYPES = frozenset({"fp8", "fp8_ds_mla"})
_BF16_KV_CACHE_DTYPES = frozenset({"bfloat16", "bf16"})
_NVFP4_KV_CACHE_DTYPES = frozenset({"nvfp4", "fp4"})


def get_mistral_5_flash_cache_params(
    config: Any, *, spec_config: Any = None, quant_config: Any = None
) -> Any:
    """Return hybrid Mamba/GDP cache sizing parameters for Mistral 5 Flash."""
    return get_nemotron_shortcut_cache_params(
        config, spec_config=spec_config, quant_config=quant_config
    )


def indexer_bytes_per_token(index_head_dim: int) -> int:
    """Return per-token byte footprint of the paged FP8 indexer key and FP32 scale cache."""
    if index_head_dim <= 0:
        return 0
    return index_head_dim + INDEX_KEY_SCALE_BYTES


def _clone_kv_cache_config_with_dtype(kv_cache_config: Any, dtype_str: str) -> Any:
    """Return a copy of ``kv_cache_config`` with ``dtype`` replaced by ``dtype_str``."""
    if kv_cache_config is None:
        return None
    if hasattr(kv_cache_config, "model_copy"):
        return kv_cache_config.model_copy(update={"dtype": dtype_str})
    if isinstance(kv_cache_config, SimpleNamespace):
        attrs = dict(vars(kv_cache_config))
        attrs["dtype"] = dtype_str
        return SimpleNamespace(**attrs)
    return replace(kv_cache_config, dtype=dtype_str)


def _resolve_kv_cache_mode(
    model_config: Any,
    *,
    dtype: DataType | None = None,
    kv_cache_config: Any = None,
    kv_cache_dtype: str | None = None,
    is_draft: bool = False,
) -> tuple[bool, DataType, str]:
    """Resolve ``(use_fp8_sparse_mqa, effective_dtype, requested_dtype_str)``.

    Rejects NVFP4 KV cache unconditionally. Draft managers always use BF16 so MTP
    layer 56 never allocates FP8 KV buffers.
    """
    raw_requested = (
        kv_cache_dtype if kv_cache_dtype is not None else getattr(kv_cache_config, "dtype", "auto")
    )
    requested = str(raw_requested or "auto").lower()

    quant_config = getattr(model_config, "quant_config", None)
    quant_mode = getattr(quant_config, "quant_mode", None)
    has_fp4_quant = bool(quant_mode is not None and quant_mode.has_fp4_kv_cache())
    has_fp8_quant = bool(quant_mode is not None and quant_mode.has_fp8_kv_cache())

    if dtype == DataType.NVFP4 or requested in _NVFP4_KV_CACHE_DTYPES or has_fp4_quant:
        raise ValueError(
            "Mistral 5 Flash does not support NVFP4 KV cache; use BF16 or FP8 KV cache."
        )
    if dtype is not None and dtype not in (DataType.BF16, DataType.FP8):
        raise ValueError(f"Mistral 5 Flash supports BF16 or FP8 attention KV cache; got {dtype}.")
    if requested not in _ALLOWED_KV_CACHE_DTYPES:
        raise ValueError(
            f"Mistral 5 Flash supports KV cache dtype in {sorted(_ALLOWED_KV_CACHE_DTYPES)}; "
            f"got {requested!r}."
        )

    # Separate draft KV managers own only MTP layers, which always stay in BF16.
    if is_draft:
        return False, DataType.BF16, requested

    if dtype == DataType.FP8 and requested in _BF16_KV_CACHE_DTYPES:
        raise ValueError(
            f"Conflicting KV cache dtypes for Mistral 5 Flash: dtype={dtype}, "
            f"kv_cache_config.dtype={requested!r}."
        )

    wants_fp8 = (
        dtype == DataType.FP8
        or requested in _FP8_KV_CACHE_DTYPES
        or (dtype is None and requested == "auto" and has_fp8_quant)
    )
    if wants_fp8:
        return True, DataType.FP8, requested
    return False, DataType.BF16, requested


def _local_attention_layer_counts(
    model_config: Any,
    mapping: Any,
    *,
    spec_config: Any = None,
    is_draft: bool = False,
    use_separate_draft_kv_cache: bool = False,
) -> tuple[int, int]:
    """Return ``(main_attn_layers, mtp_attn_layers)`` resident on this PP rank."""
    from tensorrt_llm._torch.models.modeling_utils import get_model_config_recurrent_state_spec

    config = model_config.pretrained_config
    config = getattr(config, "text_config", None) or config
    num_target_layers = int(config.num_hidden_layers)

    source = get_model_config_recurrent_state_spec(model_config)
    if source is not None:
        mamba_mask, attn_mask = resolve_mamba_layer_masks(
            source,
            spec_config=spec_config,
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )
    else:
        from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params

        params = extract_mamba_kv_cache_params(model_config, spec_config=spec_config)
        mamba_mask, attn_mask = params.get_layer_masks(
            is_draft=is_draft,
            use_separate_draft_kv_cache=use_separate_draft_kv_cache,
        )

    combined = [is_m or is_a for is_m, is_a in zip(mamba_mask, attn_mask)]
    local_layers, _ = get_pp_layers(
        sum(combined),
        mapping,
        spec_config=spec_config,
        layer_mask=combined,
    )
    main_attn = sum(1 for i in local_layers if attn_mask[i] and i < num_target_layers)
    mtp_attn = sum(1 for i in local_layers if attn_mask[i] and i >= num_target_layers)
    return main_attn, mtp_attn


class Mistral5FlashCacheManager(MambaHybridCacheManagerV2):
    """Paged BF16/528-B FP8 KV cache, FP8 DSA indexer cache, and FP32 GDP state."""

    _supports_mixed_precision_kv = False
    provides_dsa_indexer_k_cache = True

    def __init__(
        self,
        *,
        model_config: Any,
        dtype: DataType,
        model: torch.nn.Module | None = None,
        sparse_attention_config: Any = None,
        **kwargs: Any,
    ) -> None:
        del model, sparse_attention_config
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        is_draft = bool(kwargs.get("is_draft", False))
        kv_cache_config = kwargs.get("kv_cache_config")

        use_fp8, effective_dtype, requested = _resolve_kv_cache_mode(
            model_config,
            dtype=dtype,
            kv_cache_config=kv_cache_config,
            is_draft=is_draft,
        )

        # Normalize kv_cache_config dtype for base V2 initialization:
        # - Draft managers normalize FP8 requests to BF16.
        # - Main managers normalize "fp8_ds_mla" to "fp8" so base V2 does not apply MLA rules.
        if kv_cache_config is not None:
            if is_draft and requested in _FP8_KV_CACHE_DTYPES:
                kwargs["kv_cache_config"] = _clone_kv_cache_config_with_dtype(
                    kv_cache_config, "bfloat16"
                )
            elif use_fp8 and requested == "fp8_ds_mla":
                kwargs["kv_cache_config"] = _clone_kv_cache_config_with_dtype(
                    kv_cache_config, "fp8"
                )

        self.use_fp8_sparse_mqa = use_fp8
        self._num_target_layers = int(config.num_hidden_layers)
        self.index_key_dim = config.index_head_dim if config.index_topk is not None else 0
        self.index_bytes_per_token = indexer_bytes_per_token(self.index_key_dim)
        super().__init__(
            pretrained_config=config,
            dtype=effective_dtype,
            conv_section_widths=config.gdp_conv_section_widths,
            **kwargs,
        )

    def _initialize_spec_state(self) -> Mamba2State | None:
        """Allocate external per-candidate GDP state tensors when MTP is active."""
        return Mamba2State() if self.spec_config is not None else None

    def is_local_fp8_attention_layer(self, local_layer_idx: int) -> bool:
        """Return True when ``local_layer_idx`` uses the 528-B/tok FP8 KV role."""
        if not self.use_fp8_sparse_mqa or self.is_local_recurrent_layer(local_layer_idx):
            return False
        return int(self.pp_layers[local_layer_idx]) < self._num_target_layers

    def _primary_kv_role_for_local_layer(self, local_layer_idx: int) -> DataRole:
        if self.is_local_fp8_attention_layer(local_layer_idx):
            return SPARSE_MQA_FP8_KV_ROLE
        return Role.KEY

    def _has_mixed_attention_layer_roles(self) -> bool:
        if not self.use_fp8_sparse_mqa:
            return False
        has_fp8 = any(self.is_local_fp8_attention_layer(i) for i in range(self.num_local_layers))
        has_bf16 = any(
            not self.is_local_recurrent_layer(i) and not self.is_local_fp8_attention_layer(i)
            for i in range(self.num_local_layers)
        )
        return has_fp8 and has_bf16

    def _get_buffer_roles_for_layer(self, local_layer_idx: int) -> list[DataRole]:
        if self.is_local_fp8_attention_layer(local_layer_idx):
            return [SPARSE_MQA_FP8_KV_ROLE]
        return [Role.KEY, Role.VALUE]

    def _get_layer_kv_factor_by_local_id(self, local_layer_id: int) -> int:
        if self.is_local_fp8_attention_layer(local_layer_id):
            return 1
        return 2

    def _get_layer_dtype_by_local_id(self, local_layer_id: int) -> DataType:
        if self.is_local_fp8_attention_layer(local_layer_id):
            return DataType.FP8
        return DataType.BF16

    def get_layer_dtype(self, global_layer_id: int) -> DataType:
        if self.layer_specs is not None:
            return super().get_layer_dtype(global_layer_id)
        local_layer_id = self.layer_offsets[global_layer_id]
        return self._get_layer_dtype_by_local_id(local_layer_id)

    def _build_cache_config(self, config: Any) -> Any:
        config = super()._build_cache_config(config)
        if not self.use_fp8_sparse_mqa:
            return config
        updated_layers = []
        for layer in config.layers:
            if isinstance(layer, AttentionLayerConfig) and self.is_local_fp8_attention_layer(
                int(layer.layer_id)
            ):
                new_buffers = [
                    BufferConfig(
                        role=buf.role,
                        size=buf.size,
                        tokens_per_block_override=buf.tokens_per_block_override,
                        is_sparse=buf.is_sparse,
                        coalescing_group=1,
                        sparse_unit_chunks=buf.sparse_unit_chunks,
                        reuse_policy=buf.reuse_policy,
                        sparse_write_back_granularity=buf.sparse_write_back_granularity,
                    )
                    if buf.role == SPARSE_MQA_FP8_KV_ROLE
                    else buf
                    for buf in layer.buffers
                ]
                layer = AttentionLayerConfig(
                    layer_id=layer.layer_id,
                    buffers=new_buffers,
                    sliding_window_size=layer.sliding_window_size,
                    num_sink_tokens=layer.num_sink_tokens,
                    reuse_policy=layer.reuse_policy,
                    sparse_cache=layer.sparse_cache,
                )
            updated_layers.append(layer)
        return replace(config, layers=updated_layers)

    def _get_pool_roles(self, pool_id: int) -> tuple[DataRole, DataRole | None]:
        buffers = self.impl.buffer_grouping[pool_id]
        first_layer = int(buffers[0].layer_id)
        if first_layer >= self.num_local_layers or self.is_local_recurrent_layer(first_layer):
            return super()._get_pool_roles(pool_id)
        roles_in_pool = {buf.role for buf in buffers}
        if SPARSE_MQA_FP8_KV_ROLE in roles_in_pool:
            return (SPARSE_MQA_FP8_KV_ROLE, None)
        return super()._get_pool_roles(pool_id)

    def _get_layer_page_table_roles(
        self, local_layer_id: int, pool_id: int
    ) -> tuple[DataRole, DataRole | None]:
        idx = int(local_layer_id)
        if self.is_local_recurrent_layer(idx):
            return self._get_pool_roles(pool_id)
        if self.is_local_fp8_attention_layer(idx):
            return (SPARSE_MQA_FP8_KV_ROLE, None)
        return (Role.KEY, Role.VALUE)

    def _get_layer_execution_group(self, layer_id: int) -> int:
        idx = int(layer_id)
        if self.is_local_recurrent_layer(idx):
            return super()._get_layer_execution_group(layer_id)
        group = self.layer_to_pool_mapping_dict.get(idx)
        if group is not None:
            return group
        role = self._primary_kv_role_for_local_layer(idx)
        return int(self.impl.get_buffer_group_id(LayerId(idx), role))

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        if not self._has_mixed_attention_layer_roles():
            super()._prepare_page_table_tensor(index_mapper_capacity)
            return

        # Unified FP8 main + BF16 MTP layers share one lifecycle with distinct physical pools.
        for layer in self.kv_cache_manager_py_config.layers:
            if isinstance(layer, AttentionLayerConfig):
                groups = {
                    self.impl.get_buffer_group_id(layer.layer_id, buf.role) for buf in layer.buffers
                }
                if len(groups) > 1:
                    raise ValueError(
                        f"Attention layer {layer.layer_id} spans multiple lifecycle groups."
                    )

        self._use_per_layer_page_tables = True
        self.num_attention_op_pools = self.num_local_layers
        self.kv_cache_pool_pointers, self.kv_cache_pool_mapping = self._build_pool_mapping_tensors()
        self.index_scales = torch.empty(
            self.num_pools, dtype=torch.int32, pin_memory=prefer_pinned(), device="cpu"
        )
        self.kv_offset = torch.empty(
            self.num_pools, dtype=torch.int32, pin_memory=prefer_pinned(), device="cpu"
        )
        for pool_id in range(self.num_pools):
            role_a, role_b = self._get_pool_roles(pool_id)
            layer_id = self._pool_layer_ids_by_role[(pool_id, role_a)]
            self.index_scales[pool_id] = self.impl.get_page_index_scale(layer_id, role_a)
            if role_b is not None:
                diff = self.impl.get_mem_pool_base_address(
                    layer_id, role_b, PageIndexMode.SHARED
                ) - self.impl.get_mem_pool_base_address(layer_id, role_a, PageIndexMode.SHARED)
                stride = self.impl.get_page_stride(layer_id, role_a)
                if diff % stride != 0:
                    raise ValueError(
                        f"Pool {pool_id} role offset {diff} is not divisible by stride {stride}."
                    )
                self.kv_offset[pool_id] = diff // stride
            else:
                self.kv_offset[pool_id] = 0
        self._index_scale_ints = self.index_scales.tolist()
        self.host_kv_cache_block_offsets = torch.zeros(
            self.num_pools,
            index_mapper_capacity * self.max_beam_width,
            2,
            self.max_blocks_per_seq,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        self._prepare_page_table_materializer(index_mapper_capacity)
        self._prepare_swa_scratch_copy_tensors(index_mapper_capacity)

    def get_layer_page_index_scale(self, layer_idx: int) -> int:
        """Return the page-index scale of ``layer_idx``'s primary KV buffer."""
        local = self.layer_offsets[layer_idx]
        role = self._primary_kv_role_for_local_layer(local)
        return int(self.impl.get_page_index_scale(local, role))

    def _get_num_free_blocks_for_layers(self, local_layer_ids: Iterable[int]) -> int:
        if not self.use_fp8_sparse_mqa:
            return super()._get_num_free_blocks_for_layers(local_layer_ids)
        attention_pages = []
        state_slots = []
        for local_layer_idx in local_layer_ids:
            layer_id = LayerId(local_layer_idx)
            if self.is_local_recurrent_layer(local_layer_idx):
                num_pages = self.impl.get_page_index_upper_bound(layer_id, self._state_anchor_role)
                state_slots.append(self._slots_of(num_pages, self._ssm_page_index_scale))
            else:
                role = self._primary_kv_role_for_local_layer(local_layer_idx)
                kv_factor = self._get_layer_kv_factor_by_local_id(local_layer_idx)
                attention_pages.append(
                    self.impl.get_page_index_upper_bound(layer_id, role) // kv_factor
                )
        if attention_pages:
            return max(attention_pages)
        return max(state_slots) if state_slots else 0

    @property
    def blocks_in_primary_pool(self) -> int:
        if not self.use_fp8_sparse_mqa:
            return super().blocks_in_primary_pool
        attention_layers = [
            idx for idx in range(self.num_local_layers) if not self.is_local_recurrent_layer(idx)
        ]
        if attention_layers:
            first_attn = attention_layers[0]
            role = self._primary_kv_role_for_local_layer(first_attn)
            return self.impl.get_page_index_upper_bound(LayerId(first_attn), role)
        return super().blocks_in_primary_pool

    @classmethod
    def get_cache_size_per_token(
        cls,
        model_config: Any,
        mapping: Any,
        *,
        max_batch_size: int,
        kv_cache_config: Any,
        num_layers: int | None = None,
        tokens_per_block: int = 32,
        max_seq_len: int | None = None,
        draft_scratch_tokens: int = 0,
        **kwargs: Any,
    ) -> tuple[int, int]:
        kwargs.setdefault("kv_cache_dtype", getattr(kv_cache_config, "dtype", None))
        return super().get_cache_size_per_token(
            model_config,
            mapping,
            max_batch_size=max_batch_size,
            kv_cache_config=kv_cache_config,
            num_layers=num_layers,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            draft_scratch_tokens=draft_scratch_tokens,
            **kwargs,
        )

    @classmethod
    def _estimate_attention_cache_cost(
        cls, model_config: Any, mapping: Any, **kwargs: Any
    ) -> tuple[int, int, int]:
        config = model_config.pretrained_config
        config = getattr(config, "text_config", None) or config
        is_draft = bool(kwargs.get("is_draft", False))
        use_fp8, _, _ = _resolve_kv_cache_mode(
            model_config,
            dtype=kwargs.get("dtype"),
            kv_cache_config=kwargs.get("kv_cache_config"),
            kv_cache_dtype=kwargs.get("kv_cache_dtype"),
            is_draft=is_draft,
        )
        main_attn, mtp_attn = _local_attention_layer_counts(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=is_draft,
            use_separate_draft_kv_cache=bool(kwargs.get("use_separate_draft_kv_cache", False)),
        )
        tp = mamba_effective_tp_size(mapping)
        kv_heads = max(1, config.num_key_value_heads // tp)
        bf16_kv_bytes = get_size_in_bytes(2 * kv_heads * config.head_dim, DataType.BF16)
        index_dim = config.index_head_dim if config.index_topk is not None else 0
        index_bytes = indexer_bytes_per_token(index_dim)
        main_kv_bytes = SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN if use_fp8 else bf16_kv_bytes
        total_bytes = main_attn * (main_kv_bytes + index_bytes) + mtp_attn * (
            bf16_kv_bytes + index_bytes
        )
        return total_bytes, 0, 0

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, list[BufferConfig]]:
        if not self.index_key_dim:
            return {}
        fused_bytes = self.index_bytes_per_token * tokens_per_block
        return {
            local: [
                BufferConfig(role=Role.INDEX_KEY, size=fused_bytes, coalescing_group=3),
            ]
            for local in range(self.num_local_layers)
            if not self.is_local_recurrent_layer(local)
        }

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role | DataRole) -> int:
        if self.is_local_recurrent_layer(local_layer_idx):
            if data_role in (Role.INDEX_KEY, INDEX_KEY_SCALE_ROLE, SPARSE_MQA_FP8_KV_ROLE):
                return 0
            return super().get_layer_bytes_per_token(local_layer_idx, data_role)

        if data_role == Role.INDEX_KEY:
            return self.index_bytes_per_token
        if data_role == INDEX_KEY_SCALE_ROLE:
            return INDEX_KEY_SCALE_BYTES if self.index_key_dim else 0

        if self.is_local_fp8_attention_layer(local_layer_idx):
            if data_role == SPARSE_MQA_FP8_KV_ROLE:
                return SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN
            if data_role == Role.ALL:
                return SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN + self.index_bytes_per_token
            if data_role in (Role.KEY, Role.VALUE):
                return 0
            return super().get_layer_bytes_per_token(local_layer_idx, data_role)

        if data_role == SPARSE_MQA_FP8_KV_ROLE:
            return 0
        bf16_per_role = get_size_in_bytes(
            self.num_kv_heads_per_layer[local_layer_idx] * self.head_dim_per_layer[local_layer_idx],
            DataType.BF16,
        )
        if data_role in (Role.KEY, Role.VALUE):
            return bf16_per_role
        if data_role == Role.ALL:
            return 2 * bf16_per_role + self.index_bytes_per_token
        return super().get_layer_bytes_per_token(local_layer_idx, data_role)

    def _attention_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(i, Role.ALL) for i in range(self.num_local_layers)
        )

    def get_sparse_mqa_fp8_kv_buffer(self, layer_idx: int) -> torch.Tensor | None:
        """Return a zero-copy ``[num_blocks, tokens_per_block, 528]`` uint8 view for ``layer_idx``."""
        if not self.use_fp8_sparse_mqa or layer_idx not in self.layer_offsets:
            return None
        layer_offset = self.layer_offsets[layer_idx]
        if not self.is_local_fp8_attention_layer(layer_offset):
            return None

        addr = self.impl.get_mem_pool_base_address(
            layer_offset, SPARSE_MQA_FP8_KV_ROLE, PageIndexMode.SHARED
        )
        page_stride = int(self.impl.get_page_stride(layer_offset, SPARSE_MQA_FP8_KV_ROLE))
        expected_stride = SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN * self.tokens_per_block
        if page_stride != expected_stride:
            raise RuntimeError(
                f"SPARSE_MQA_FP8_KV page stride mismatch for layer {layer_idx}: "
                f"expected {expected_stride}, got {page_stride}."
            )
        converter = self.impl.get_page_index_converter(layer_offset, SPARSE_MQA_FP8_KV_ROLE)
        if int(converter.expansion) != 1:
            raise RuntimeError("SPARSE_MQA_FP8_KV view does not support expanded page indices.")
        scale = int(converter.scale)
        page_upper = int(self.impl.get_page_index_upper_bound(layer_offset, SPARSE_MQA_FP8_KV_ROLE))
        num_pages_with_offset = page_upper + int(converter.layer_offset)
        if num_pages_with_offset % scale != 0:
            raise RuntimeError(
                f"SPARSE_MQA_FP8_KV page count {num_pages_with_offset} is not divisible by "
                f"scale {scale} for layer {layer_idx}."
            )
        num_blocks = num_pages_with_offset // scale
        if scale == 1:
            return convert_to_torch_tensor(
                TensorWrapper(
                    addr,
                    torch.uint8,
                    [num_blocks, self.tokens_per_block, SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN],
                )
            )
        full_view = convert_to_torch_tensor(
            TensorWrapper(
                addr,
                torch.uint8,
                [num_blocks, scale, self.tokens_per_block, SPARSE_MQA_FP8_KV_BYTES_PER_TOKEN],
            )
        )
        return full_view[:, 0]

    def get_indexer_k_cache(self, layer_idx: int) -> torch.Tensor | None:
        """Return coalescing-safe fused 132-B/tok ``[slots, tpb, 1, 132]`` uint8 index cache."""
        if not self.index_key_dim:
            return None
        return self.get_index_k_buffer(
            layer_idx,
            num_heads=1,
            head_dim=self.index_bytes_per_token,
            dtype=torch.uint8,
        )

    def get_index_k_buffers(self, layer_idx: int) -> tuple[torch.Tensor | None, None]:
        """Return ``(fused_k_cache_u8, None)`` view for one attention layer."""
        return self.get_indexer_k_cache(layer_idx), None

    def _iter_cache_buffers_for_invalid_check(self) -> Iterable[tuple[int, torch.Tensor]]:
        if not self.use_fp8_sparse_mqa:
            yield from super()._iter_cache_buffers_for_invalid_check()
            return
        for global_layer_id, local_layer_id in self.layer_offsets.items():
            if self.is_local_recurrent_layer(local_layer_id):
                continue
            if self.is_local_fp8_attention_layer(local_layer_id):
                buf = self.get_sparse_mqa_fp8_kv_buffer(global_layer_id)
                if buf is not None:
                    yield -1, buf
            else:
                buf = KVCacheManagerV2.get_buffers(self, global_layer_id)
                if buf is not None:
                    yield global_layer_id, buf
            if self.index_key_dim:
                idx_buf = self.get_indexer_k_cache(global_layer_id)
                if idx_buf is not None:
                    yield -1, idx_buf
        for (layer_id, role), buffer in self._recurrent_buffers.items():
            if buffer is None:
                raise RuntimeError(
                    f"Recurrent buffer view was not bound: layer={layer_id}, role={role}"
                )
            yield -1, buffer

    def _scratch_replay_roles(self) -> frozenset[DataRole]:
        """Return any pool-owned speculative replay scratch roles, if present."""
        replay = getattr(self, "_replay_region", None)
        if replay is None:
            return frozenset()
        return frozenset(replay.roles)

    def get_disagg_role_mapper_kinds(self) -> dict[DataRole, MapperKind]:
        """Map the replicated 528-B FP8 KV role while preserving BF16/MTP and GDP mappers."""
        return {
            **super().get_disagg_role_mapper_kinds(),
            SPARSE_MQA_FP8_KV_ROLE: MapperKind.REPLICATED,
        }

    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """Exclude any pool-owned speculative scratch roles from disaggregated transfer.

        ``Mamba2State`` keeps intermediate MTP snapshots in external tensors rather than
        KVCM2 pool roles, so no pool roles are ignored unless a replay region is attached.
        """
        return super().get_disagg_ignored_roles() | self._scratch_replay_roles()

    def page_table_spec(self) -> PageTableSpec:
        """Declare replicated 528-B FP8 KV pages alongside BF16 MTP and GDP recurrent layouts."""
        spec = super().page_table_spec()
        replay_roles = self._scratch_replay_roles()
        role_layouts = {
            **spec.role_layouts,
            SPARSE_MQA_FP8_KV_ROLE: Replicated(),
        }
        quant_mode = "fp8_ds_mla" if self.use_fp8_sparse_mqa else spec.quant_mode
        return replace(
            spec,
            role_layouts=role_layouts,
            untransferred_roles=spec.untransferred_roles | replay_roles,
            quant_mode=quant_mode,
        )
