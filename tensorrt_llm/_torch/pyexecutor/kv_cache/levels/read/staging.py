# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense attention staging reader for two GPU cache levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
    KIND_STAGING,
    NO_PAGE,
    CacheLevelsReader,
    LayerGroupPages,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.rows import (
    NVFP4_ROWS,
    ROW_ALIGNMENT,
    row_page_layouts,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mixed_precision_staging import MixedPrecisionKVStaging

STAGING_DECLARATION = "cache_levels_attention_enters_staging"


def attention_enters_staging(manager_cls: type) -> bool:
    declared = manager_cls.__dict__.get(STAGING_DECLARATION)
    if declared is not None:
        return bool(declared)
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return manager_cls is KVCacheManagerV2


@dataclass(frozen=True)
class StagedLayer:
    layer_idx: int
    local_layer: int
    layer_group_id: int
    kv_factor: int
    num_kv_heads: int
    head_dim: int
    low_offset: int
    low_row_bytes: int


@dataclass(frozen=True)
class CacheLevelsStagingLayout:
    level: int
    low_format: str
    tokens_per_block: int
    groups: Mapping[int, LayerGroupPages]
    layers: Mapping[int, StagedLayer]

    @property
    def layer_group_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.groups))

    @property
    def layer_group_id(self) -> int:
        return self.layer_group_ids[0]


class CacheLevelsStagingSource:
    """Adapter presenting two GPU cache levels to ``MixedPrecisionKVStaging``."""

    def __init__(self, reader: "CacheLevelsStagingReader") -> None:
        self.reader = reader
        self.manager = manager = reader.manager
        self.tokens_per_block = int(manager.tokens_per_block)
        self.kv_factor = int(manager.kv_factor)
        self.dtype = manager.dtype
        self.mixed_precision_max_seq_len = int(manager.mixed_precision_max_seq_len)
        self.layer_offsets = manager.layer_offsets
        self.mixed_precision_high_layers = {
            layer.local_layer: layer.local_layer for layer in reader.layout.layers.values()
        }
        self._low_views: dict[tuple[int, str], torch.Tensor] = {}

    @property
    def kv_cache_map(self) -> Mapping[int, object]:
        return self.manager.kv_cache_map

    @property
    def mixed_precision_low_dtype(self) -> object:
        from tensorrt_llm.bindings import DataType

        return DataType.NVFP4

    def get_buffers(
        self, layer_idx: int, kv_layout: str = "NHD", *, mixed_precision_pool: str = "low"
    ) -> torch.Tensor:
        if mixed_precision_pool == "high":
            return self.manager.get_buffers(layer_idx, kv_layout)
        key = (int(layer_idx), kv_layout)
        view = self._low_views.get(key)
        if view is None:
            layout = self.reader.layout
            layer = layout.layers[int(layer_idx)]
            group = layout.groups[layer.layer_group_id]
            pool = self.reader.pool_bytes(group.layer_group_id)
            tokens, heads, row = layout.tokens_per_block, layer.num_kv_heads, layer.low_row_bytes
            kv_bytes = tokens * heads * row
            if kv_layout == "NHD":
                shape = (group.num_slots, layer.kv_factor, tokens, heads, row)
                strides = (group.page_bytes, kv_bytes, heads * row, row, 1)
            elif kv_layout == "HND":
                shape = (group.num_slots, layer.kv_factor, heads, tokens, row)
                strides = (group.page_bytes, kv_bytes, tokens * row, row, 1)
            else:
                raise ValueError(f"Unsupported kv_layout: {kv_layout}")
            view = self._low_views[key] = torch.as_strided(pool, shape, strides, layer.low_offset)
        return view

    def _level0_scale(self, layer_idx: int) -> tuple[int, int]:
        scale = int(self.manager.get_layer_page_index_scale(layer_idx))
        return scale, int(
            self.manager._get_cache_view_page_stride(
                scale, self.manager.get_layer_kv_factor(layer_idx)
            )
        )

    def mixed_precision_page_table_key(self, layer_idx: int) -> tuple:
        return (
            self.reader.layout.layers[int(layer_idx)].layer_group_id,
            *self._level0_scale(int(layer_idx)),
        )

    def fill_mixed_precision_page_tables(
        self, request_ids: Sequence[int], layer_idx: int, out: np.ndarray
    ) -> None:
        group = self.reader.layout.layers[int(layer_idx)].layer_group_id
        scale, divisor = self._level0_scale(int(layer_idx))
        level0, level1 = self.reader.page_tables(request_ids, out.shape[2], group)
        out[0, : len(request_ids)] = level1
        out[1, : len(request_ids)] = np.where(
            level0 < 0, NO_PAGE, level0.astype(np.int64) * scale // divisor
        )


class CacheLevelsStagingReader(CacheLevelsReader):
    kind = KIND_STAGING

    def __init__(self, manager: object, layout: CacheLevelsStagingLayout) -> None:
        super().__init__(layout, manager=manager)
        self._source: Optional[CacheLevelsStagingSource] = None

    @property
    def source(self) -> CacheLevelsStagingSource:
        if self._source is None:
            self._source = CacheLevelsStagingSource(self)
        return self._source

    def create_staging(
        self, manager: object, buffers: object, **kwargs: object
    ) -> MixedPrecisionKVStaging:
        if manager is not self.manager:
            raise RuntimeError("Staging reader belongs to another KV cache manager")
        return MixedPrecisionKVStaging(manager, buffers, source=self.source, **kwargs)

    def reads_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self.layout.layers

    def release(self) -> None:
        super().release()
        if self._source is not None:
            self._source._low_views.clear()
            self._source = None


def attach_cache_levels_staging_reader(
    manager: object, codec_provider: object
) -> Optional[CacheLevelsStagingReader]:
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    from ..plan import first_read_in_place_level, read_in_place_layer_groups

    native = manager.impl
    level = first_read_in_place_level(native)
    if level is None:
        return None
    level = int(level)
    if manager.dtype not in (DataType.FP8, DataType.BF16, DataType.HALF):
        raise NotImplementedError(
            f"Unsupported level-0 KV dtype {manager.dtype} for staging reader"
        )
    tokens_per_block = int(manager.tokens_per_block)
    in_place = read_in_place_layer_groups(native)
    candidates = {
        int(lidx): (int(local), int(native.get_layer_group_id(local)))
        for lidx, local in manager.layer_offsets.items()
        if int(native.get_layer_group_id(local)) in in_place
    }
    reasons: list[str] = [] if candidates else ["no attention layer in a read-in-place layer group"]
    geometry: dict[int, tuple[int, int, int]] = {}
    for lidx, (local, _) in candidates.items():
        kv_factor = int(manager.get_layer_kv_factor(lidx))
        heads, head_dim = (
            int(manager.num_kv_heads_per_layer[local] or 0),
            int(manager.head_dim_per_layer[local]),
        )
        if manager._get_layer_dtype_by_local_id(local) != manager.dtype:
            reasons.append(f"layer {lidx} has a different KV dtype")
        if kv_factor != int(manager.kv_factor):
            reasons.append(f"layer {lidx} kv_factor={kv_factor} != {manager.kv_factor}")
        if heads <= 0 or head_dim % 16:
            reasons.append(
                f"layer {lidx} unsupported geometry (heads={heads}, head_dim={head_dim})"
            )
        geometry[local] = (kv_factor, heads, head_dim)
    pages = row_page_layouts(native, codec_provider) if not reasons else {}
    groups: dict[int, LayerGroupPages] = {}
    layers: dict[int, StagedLayer] = {}
    for lidx, (local, group) in candidates.items() if not reasons else ():
        page = pages.get(group)
        row_layer = None
        if page is not None:
            try:
                row_layer = page.layer(local)
            except KeyError:
                pass
        if row_layer is None:
            reasons.append(f"layer {lidx} (group {group}) missing from row page layout")
            continue
        kv_factor, heads, head_dim = geometry[local]
        if group not in groups:
            pool_base, page_bytes = (
                int(x) for x in native.get_level_pool(CacheLevel(level), group)
            )
            if (
                page_bytes != page.cold_page_bytes
                or page_bytes % ROW_ALIGNMENT
                or pool_base % ROW_ALIGNMENT
            ):
                reasons.append(
                    f"group {group} pool alignment/size mismatch ({page_bytes} B at {pool_base:#x})"
                )
            pg = native.get_life_cycle_pool_group_indices(CacheLevel(level))[group]
            groups[group] = LayerGroupPages(
                group,
                pool_base,
                page_bytes,
                int(native.get_storage_statistics(CacheLevel(level))[pg].total),
            )
        if row_layer.offset % ROW_ALIGNMENT or (
            row_layer.kv_factor,
            row_layer.rows,
            row_layer.head_dim,
        ) != (
            kv_factor,
            tokens_per_block * heads,
            head_dim,
        ):
            reasons.append(f"layer {lidx} page geometry/alignment mismatch")
        layers[lidx] = StagedLayer(
            lidx,
            local,
            group,
            kv_factor,
            heads,
            head_dim,
            int(row_layer.offset),
            int(row_layer.row_bytes),
        )
    if reasons:
        raise NotImplementedError("Cache levels staging unsupported: " + "; ".join(reasons))
    layout = CacheLevelsStagingLayout(
        level, str(getattr(codec_provider, "low_format", None)), tokens_per_block, groups, layers
    )
    return CacheLevelsStagingReader(manager, layout).attach(manager)


def enabled_opt_in_fmha_libraries() -> tuple:
    try:
        from tensorrt_llm._torch.attention.backends.fmha.registry import (
            FMHA_LIBS,
            get_enabled_fmha_lib_classes,
        )
    except (ImportError, RuntimeError, OSError):
        return ()
    enabled = set(get_enabled_fmha_lib_classes())
    return tuple(name for name, fmha_cls in FMHA_LIBS.items() if fmha_cls in enabled)


def dense_staging_low_formats(kv_dtype: object) -> tuple[str, ...]:
    from tensorrt_llm.bindings import DataType

    return (NVFP4_ROWS,) if kv_dtype in (DataType.FP8, DataType.BF16, DataType.HALF) else ()


def dense_staging_unsupported_reasons(facts: object) -> list[str]:
    reasons: list[str] = []
    kv_dtype = getattr(facts, "kv_dtype", None)
    if kv_dtype is not None and not dense_staging_low_formats(kv_dtype):
        reasons.append(f"unsupported KV dtype {kv_dtype}")
    backend = str(
        getattr(facts, "attn_backend_cls", None) or getattr(facts, "attn_backend", None) or ""
    )
    if backend and "trtllm" not in backend.lower() and "flashinfer" not in backend.lower():
        reasons.append(f"unsupported attn backend {backend}")
    sm = getattr(facts, "sm_version", None)
    if sm is not None and int(sm) // 10 not in (10, 12):
        reasons.append("requires Blackwell GPU")
    if getattr(facts, "cp_helix", False):
        reasons.append("HELIX CP unsupported")
    if int(getattr(facts, "max_beam_width", 1) or 1) > 1:
        reasons.append("beam search unsupported")
    if getattr(getattr(facts, "spec_config", None), "use_dynamic_tree", False):
        reasons.append("dynamic-tree speculative decoding unsupported")
    if getattr(facts, "separate_draft_kv", False):
        reasons.append("separate draft KV cache unsupported")
    if int(getattr(facts, "num_kv_shared_layers", 0) or 0):
        reasons.append("KV-shared layers unsupported")
    sparse = getattr(getattr(facts, "sparse_attention_config", None), "algorithm", None)
    if sparse:
        reasons.append(f"sparse attention {sparse} unsupported in dense staging")
    blocked = [
        n
        for n in enabled_opt_in_fmha_libraries()
        if n in ("flash_attn4_generation", "sampling_shared_prefix", "beam_shared_prefix")
    ]
    if blocked:
        reasons.append(f"opt-in FMHA libraries {blocked} unsupported")
    return reasons


def dense_staging_reasons(manager_cls: type, facts: object) -> list:
    if not attention_enters_staging(manager_cls):
        return [f"{manager_cls.__name__} does not declare {STAGING_DECLARATION}"]
    return dense_staging_unsupported_reasons(facts)


def dense_formats(manager_cls: type, facts: object) -> tuple:
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
        COLD_PAGE_BLOB,
        COLD_PAGE_BLOB_PROVIDER,
        NVFP4_ROWS_PROVIDER,
        LowFormat,
        cold_page_blob_problem,
        nvfp4_rows_problem,
    )

    row_problem = nvfp4_rows_problem(facts)
    problems = [row_problem] if row_problem else dense_staging_reasons(manager_cls, facts)
    return (
        LowFormat(NVFP4_ROWS, True, "; ".join(problems) or None, NVFP4_ROWS_PROVIDER),
        LowFormat(COLD_PAGE_BLOB, False, cold_page_blob_problem(facts), COLD_PAGE_BLOB_PROVIDER),
    )
