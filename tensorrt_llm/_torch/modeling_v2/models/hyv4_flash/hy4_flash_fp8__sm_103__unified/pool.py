# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash KV cache manager extending ``KVCacheManagerV2`` with per-page IndexPool buffers.

Hy4-Flash has 42 MLA layers sharing one 576-dim (``512 + 64``) latent layout
(``CacheType.SELFKONLY``, ``num_kv_heads = 1`` replicated across TP ranks):

- 12 sparse layers (``[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]``): full context window
  (``max_seq_len``) plus one ``Role.INDEX_KEY`` extra buffer per 64-token page (``18,688`` B/page
  = ``292`` B/token) holding:
  - ``[0 .. 16384)``: ``raw_key_cache`` (``[64, 128]`` BF16, 16,384 B)
  - ``[16384 .. 18432)``: ``group_key_cache`` (``[16, 128]`` FP8 E4M3, 2,048 B)
  - ``[18432 .. 18496)``: ``group_scale_cache`` (``[16]`` FP32, 64 B)
  - ``[18496 .. 18688)``: ``group_pos_cache`` (``[16, 3]`` int32, 192 B)
- 30 SWA layers: sliding window ``512`` tokens, no ``Role.INDEX_KEY`` buffer.

Registering IndexPool state via ``_extra_buffers_per_layer`` under ``Role.INDEX_KEY`` ensures
chunked prefill, KV block (prefix) reuse, and heterogeneous ``tep2 -> tep4`` NIXL disaggregated
KV transfers automatically preserve and move IndexPool state alongside the MLA latents.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import torch
from typing_extensions import override

from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BufferConfig,
    DataRole,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.mapping import Mapping

#: Fixed page size and MLA / IndexPool geometry for Hy4-Flash.
TOKENS_PER_BLOCK = 64
MLA_LATENT_DIM = 576
INDEX_HEAD_DIM = 128
INDEX_COMPRESS_RATIO = 4
GROUPS_PER_PAGE = TOKENS_PER_BLOCK // INDEX_COMPRESS_RATIO  # 16

#: Byte offsets inside one 64-token Role.INDEX_KEY page (16-byte & 256-byte aligned).
_RAW_KEY_OFFSET = 0
_RAW_KEY_BYTES = TOKENS_PER_BLOCK * INDEX_HEAD_DIM * 2  # 16,384 B (BF16)
_GROUP_KEY_OFFSET = _RAW_KEY_OFFSET + _RAW_KEY_BYTES  # 16,384
_GROUP_KEY_BYTES = GROUPS_PER_PAGE * INDEX_HEAD_DIM * 1  # 2,048 B (FP8 E4M3)
_GROUP_SCALE_OFFSET = _GROUP_KEY_OFFSET + _GROUP_KEY_BYTES  # 18,432
_GROUP_SCALE_BYTES = GROUPS_PER_PAGE * 4  # 64 B (FP32)
_GROUP_POS_OFFSET = _GROUP_SCALE_OFFSET + _GROUP_SCALE_BYTES  # 18,496
_GROUP_POS_BYTES = GROUPS_PER_PAGE * 3 * 4  # 192 B (int32)
INDEX_PAGE_BYTES = _GROUP_POS_OFFSET + _GROUP_POS_BYTES  # 18,688 B
INDEX_BYTES_PER_TOKEN = INDEX_PAGE_BYTES // TOKENS_PER_BLOCK  # 292 B/token
assert INDEX_PAGE_BYTES == INDEX_BYTES_PER_TOKEN * TOKENS_PER_BLOCK


def _text_cfg(pretrained_config):
    text = getattr(pretrained_config, "text_config", None)
    return text if text is not None else pretrained_config


def sparse_layer_ids_from_config(pretrained_config, num_layers: int) -> tuple[int, ...]:
    """Return sorted 0-based indices of sparse (non-sliding) layers."""
    text = _text_cfg(pretrained_config)
    layer_types = getattr(text, "layer_types", None)
    if layer_types:
        return tuple(
            i for i in range(num_layers) if "sliding" not in str(layer_types[i]).lower()
        )
    return tuple(i for i in range(num_layers) if i < 2 or (i - 1) % 4 == 0)


def derive_hy4_flash_attention_windows(
    pretrained_config,
    num_layers: int,
    max_seq_len: int,
) -> Optional[List[int]]:
    """Derive per-layer attention windows (512 for SWA, ``max_seq_len`` for sparse)."""
    if pretrained_config is None or num_layers <= 0:
        return None
    text = _text_cfg(pretrained_config)
    layer_types = getattr(text, "layer_types", None)
    if not layer_types:
        return None
    windows: list[int] = []
    for layer_idx in range(num_layers):
        win = get_layer_attention_window(text, layer_idx)
        windows.append(int(max_seq_len) if win is None else min(int(win), int(max_seq_len)))
    if len(set(windows)) <= 1:
        return None
    return windows


class Hy4FlashKVCacheManager(KVCacheManagerV2):
    """``KVCacheManagerV2`` with hybrid SWA + sparse MLA pools and per-page IndexPool buffers."""

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type,
        *,
        num_layers: int,
        tokens_per_block: int,
        max_seq_len: int,
        pretrained_config=None,
        **kwargs,
    ) -> None:
        if tokens_per_block != TOKENS_PER_BLOCK:
            raise ValueError(
                f"Hy4FlashKVCacheManager requires tokens_per_block={TOKENS_PER_BLOCK}, "
                f"got {tokens_per_block}"
            )
        self.sparse_layer_ids: tuple[int, ...] = sparse_layer_ids_from_config(
            pretrained_config, num_layers
        )
        self._sparse_layer_set: frozenset[int] = frozenset(self.sparse_layer_ids)
        self._swa_layer_ids: tuple[int, ...] = tuple(
            i for i in range(num_layers) if i not in self._sparse_layer_set
        )

        # Ensure hybrid SWA (512) + sparse (max_seq_len) windows are set even on the
        # SELFKONLY MLA construction path where _create_kv_cache_manager skips SELF derivation.
        if kv_cache_config.max_attention_window is None:
            windows = derive_hy4_flash_attention_windows(
                pretrained_config, num_layers, max_seq_len
            )
            if windows is not None:
                kv_cache_config = copy.copy(kv_cache_config)
                kv_cache_config.max_attention_window = windows

        self._kv_4d_cache: dict[int, torch.Tensor] = {}
        self._indexpool_view_cache: dict[
            int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]
        ] = {}

        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            pretrained_config=pretrained_config,
            **kwargs,
        )

    @override
    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, List[BufferConfig]]:
        if tokens_per_block != TOKENS_PER_BLOCK:
            raise ValueError(f"Expected tokens_per_block={TOKENS_PER_BLOCK}, got {tokens_per_block}")
        return {
            self.layer_offsets[layer_id]: [
                BufferConfig(role=Role.INDEX_KEY, size=INDEX_PAGE_BYTES)
            ]
            for layer_id in self.sparse_layer_ids
            if layer_id in self.layer_offsets
        }

    @override
    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        is_sparse = self.pp_layers[local_layer_idx] in self._sparse_layer_set
        index_bytes = INDEX_BYTES_PER_TOKEN if is_sparse else 0
        if data_role == Role.INDEX_KEY:
            return index_bytes
        cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        return cache_bytes + index_bytes if data_role == Role.ALL else cache_bytes

    @override
    def _attention_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(local_layer_idx, Role.ALL)
            for local_layer_idx in range(self.num_local_layers)
        )

    @classmethod
    @override
    def get_cache_size_per_token(
        cls,
        model_config,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        *,
        tokens_per_block: int,
        kv_cache_config: Optional[KvCacheConfig] = None,
        max_seq_len: Optional[int] = None,
        **kwargs,
    ):
        pretrained_config = model_config.pretrained_config
        text = _text_cfg(pretrained_config)
        total_layers = (
            num_layers if num_layers is not None else int(getattr(text, "num_hidden_layers", 42))
        )
        eff_kv_cfg = kv_cache_config
        if (
            eff_kv_cfg is not None
            and eff_kv_cfg.max_attention_window is None
            and max_seq_len is not None
        ):
            windows = derive_hy4_flash_attention_windows(
                pretrained_config, total_layers, max_seq_len
            )
            if windows is not None:
                eff_kv_cfg = copy.copy(eff_kv_cfg)
                eff_kv_cfg.max_attention_window = windows

        slope, fixed_cost = super().get_cache_size_per_token(
            model_config,
            mapping,
            num_layers=num_layers,
            tokens_per_block=tokens_per_block,
            kv_cache_config=eff_kv_cfg,
            max_seq_len=max_seq_len,
            **kwargs,
        )
        sparse_ids = sparse_layer_ids_from_config(pretrained_config, total_layers)
        slope += len(sparse_ids) * INDEX_BYTES_PER_TOKEN
        return slope, fixed_cost

    def pool_index_for_layer(self, layer_idx: int) -> int:
        """Return the ``kv_cache_block_offsets`` pool index for ``layer_idx``."""
        return int(self.layer_to_pool_mapping_dict[self.layer_offsets[layer_idx]])

    def get_kv_cache_4d(self, layer_idx: int) -> torch.Tensor:
        """Return a contiguous ``[num_scaled_pages, 1, 64, 576]`` view for ``layer_idx``.

        Satisfies ``FlashinferSparseMla``'s strict contiguous storage invariant and is
        indexed directly by ``kv_cache_block_offsets[pool_idx, :, 0, :]``.
        """
        cached = self._kv_4d_cache.get(layer_idx)
        if cached is not None:
            return cached
        buf = self.get_buffers(layer_idx)
        assert buf is not None, f"No KV buffer allocated for layer {layer_idx}"
        kv_4d = buf.view(-1, 1, self.tokens_per_block, MLA_LATENT_DIM)
        assert kv_4d.is_contiguous(), (
            f"Layer {layer_idx} KV view must be contiguous [P, 1, 64, 576], got stride {kv_4d.stride()}"
        )
        self._kv_4d_cache[layer_idx] = kv_4d
        return kv_4d

    def get_indexpool_views(
        self, layer_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return ``(raw_key, group_key, group_scale, group_pos, kv_to_idx_div)`` for ``layer_idx``.

        When the ``Role.INDEX_KEY`` pool scale equals the sparse ``Role.KEY`` pool scale
        (the normal 12-layer sparse pool case), ``kv_to_idx_div == 1`` and all four views
        are indexed directly by the scaled ``kv_cache_block_offsets[sparse_pool, :, 0, :]``
        with zero conversion. Otherwise ``kv_to_idx_div == scale_kv`` and the views are
        slot-major (indexed by ``kv_page_id // scale_kv``).
        """
        cached = self._indexpool_view_cache.get(layer_idx)
        if cached is not None:
            return cached

        layer_offset = self.layer_offsets[layer_idx]
        addr = self.impl.get_mem_pool_base_address(layer_offset, Role.INDEX_KEY)
        page_stride = int(self.impl.get_page_stride(layer_offset, Role.INDEX_KEY))
        assert page_stride == INDEX_PAGE_BYTES, (
            f"Layer {layer_idx} INDEX_KEY page_stride={page_stride} != {INDEX_PAGE_BYTES}"
        )
        converter = self.impl.get_page_index_converter(layer_offset, Role.INDEX_KEY)
        scale_idx = int(converter.scale)
        layer_off_pages = int(converter.layer_offset)
        page_upper = int(self.impl.get_page_index_upper_bound(layer_offset, Role.INDEX_KEY))
        scale_kv = int(self.get_layer_page_index_scale(layer_idx))

        if scale_idx == scale_kv:
            # Direct scaled-index addressing: kv_page_id = raw_slot * scale_kv indexes
            # addr + (raw_slot * scale_idx) * INDEX_PAGE_BYTES.
            flat = convert_to_torch_tensor(
                TensorWrapper(addr, torch.uint8, [page_upper, INDEX_PAGE_BYTES])
            )
            num_entries = page_upper
            kv_to_idx_div = 1
        else:
            num_slots = (page_upper + layer_off_pages) // scale_idx
            full = convert_to_torch_tensor(
                TensorWrapper(addr, torch.uint8, [num_slots, scale_idx, INDEX_PAGE_BYTES])
            )
            flat = full[:, 0, :]
            num_entries = num_slots
            kv_to_idx_div = scale_kv

        raw_key = (
            flat[:, _RAW_KEY_OFFSET : _RAW_KEY_OFFSET + _RAW_KEY_BYTES]
            .view(torch.bfloat16)
            .view(num_entries, TOKENS_PER_BLOCK, INDEX_HEAD_DIM)
        )
        group_key = (
            flat[:, _GROUP_KEY_OFFSET : _GROUP_KEY_OFFSET + _GROUP_KEY_BYTES]
            .view(torch.float8_e4m3fn)
            .view(num_entries, GROUPS_PER_PAGE, INDEX_HEAD_DIM)
        )
        group_scale = (
            flat[:, _GROUP_SCALE_OFFSET : _GROUP_SCALE_OFFSET + _GROUP_SCALE_BYTES]
            .view(torch.float32)
            .view(num_entries, GROUPS_PER_PAGE)
        )
        group_pos = (
            flat[:, _GROUP_POS_OFFSET : _GROUP_POS_OFFSET + _GROUP_POS_BYTES]
            .view(torch.int32)
            .view(num_entries, GROUPS_PER_PAGE, 3)
        )
        result = (raw_key, group_key, group_scale, group_pos, kv_to_idx_div)
        self._indexpool_view_cache[layer_idx] = result
        return result
