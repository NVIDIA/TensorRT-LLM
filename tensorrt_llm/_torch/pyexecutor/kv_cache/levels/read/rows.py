# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NVFP4 row page codec for dense attention layers read via mixed-precision staging."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._torch.attention.kernels.blackwell.mixed_precision_kv import (
    convert_mixed_precision_kv,
    get_mixed_precision_kv_row_bytes,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    ColdPageCodecProvider,
    _merge_regions,
)
from tensorrt_llm._utils import TensorWrapper, binding_to_torch_dtype, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger

from ..plan import NVFP4_ROWS

KEY_ROLE, VALUE_ROLE = "key", "value"
ROW_ALIGNMENT = 16
_MAX_PAGES_PER_LAUNCH = 4096


@dataclass(frozen=True)
class RowLayerLayout:
    layer_id: int
    offset: int
    kv_factor: int
    rows: int
    head_dim: int
    element_bytes: int
    row_bytes: int


@dataclass(frozen=True)
class RowPageLayout:
    life_cycle_id: int
    low_format: str
    tokens_per_block: int
    cold_page_bytes: int
    layers: tuple[RowLayerLayout, ...]
    other_buffers: tuple[tuple[int, str, int, int], ...] = ()

    def layer(self, layer_id: int) -> RowLayerLayout:
        for layer in self.layers:
            if layer.layer_id == int(layer_id):
                return layer
        raise KeyError(f"layer {layer_id} not in life cycle {self.life_cycle_id}")


class CacheLevelsRowCodecProvider(ColdPageCodecProvider):
    """Cold-page codec provider for ``nvfp4_rows`` dense attention pages."""

    low_format = NVFP4_ROWS

    def create_cold_page_codec(
        self,
        cache_config: object,
        *,
        runtime_dtype: object = None,
        pp_layers: Sequence[int] = (),
        num_kv_heads_per_layer: Sequence[int] = (),
        head_dim_per_layer: Sequence[int] = (),
        is_draft: bool = False,
    ) -> Optional[object]:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        if runtime_dtype not in (DataType.FP8, DataType.BF16, DataType.HALF):
            return None
        dtype = binding_to_torch_dtype(runtime_dtype)
        elem_bytes = torch.empty(0, dtype=dtype).element_size()
        tokens_per_block = int(cache_config.tokens_per_block)
        geometry: dict[int, tuple[int, int]] = {}
        groups: dict[tuple, list[tuple[int, bool]]] = {}
        for layer in cache_config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                continue
            lid = int(layer.layer_id)
            heads = (
                int(num_kv_heads_per_layer[lid] or 0) if lid < len(num_kv_heads_per_layer) else 0
            )
            head_dim = int(head_dim_per_layer[lid] or 0) if lid < len(head_dim_per_layer) else 0
            sizes = {str(b.role): int(b.size) for b in layer.buffers}
            rows_bytes = tokens_per_block * heads * head_dim * elem_bytes
            ok = (
                layer.sliding_window_size is None
                and heads > 0
                and head_dim > 0
                and head_dim % 16 == 0
                and sizes.get(KEY_ROLE) == rows_bytes
                and sizes.get(VALUE_ROLE, rows_bytes) == rows_bytes
                and len(sizes) == len(layer.buffers)
                and not any(
                    b.tokens_per_block_override is not None or b.is_sparse for b in layer.buffers
                )
            )
            if ok:
                geometry[lid] = (heads, head_dim)
            groups.setdefault((layer.sliding_window_size, layer.num_sink_tokens), []).append(
                (lid, ok)
            )
        layer_ids = sorted(
            lid for ms in groups.values() if all(ok for _, ok in ms) for lid, _ in ms
        )
        if not layer_ids:
            logger.info("Cache levels row codec: no eligible full-history attention group.")
            return None
        return self._create(
            SimpleNamespace(
                layer_ids=tuple(layer_ids),
                tokens_per_block=tokens_per_block,
                dtype=dtype,
                geometry={i: geometry[i] for i in layer_ids},
                layouts=(),
                plans=(),
            )
        )

    def _lay_out(self, codec_state: object, lifecycles: Sequence[object]) -> tuple:
        built = [self.build_layout(lc, codec_state) for lc in lifecycles]
        codec_state.plans = tuple(p for _, p in built)
        return tuple(lo for lo, _ in built)

    @staticmethod
    def _describe(layout: RowPageLayout) -> str:
        hot_bytes = sum(
            layer.kv_factor * layer.rows * layer.head_dim * layer.element_bytes
            for layer in layout.layers
        ) + sum(nb for *_, nb in layout.other_buffers)
        return (
            f"Row codec lc={layout.life_cycle_id}: {len(layout.layers)} layers, "
            f"{layout.cold_page_bytes} B / {hot_bytes} B"
        )

    @staticmethod
    def build_layout(lifecycle: object, codec_state: object) -> tuple[RowPageLayout, tuple]:
        tokens_per_block = codec_state.tokens_per_block
        elem_bytes = torch.empty(0, dtype=codec_state.dtype).element_size()
        offset, layers, converted, others = 0, [], [], []
        by_layer = {
            int(lid): {str(r): h for r, h in roles.items()}
            for lid, roles in lifecycle.layers.items()
        }
        for lid in sorted(by_layer):
            roles = by_layer[lid]
            heads, head_dim = codec_state.geometry[lid]
            rows = tokens_per_block * heads
            row_bytes = get_mixed_precision_kv_row_bytes(DataType.NVFP4, head_dim)
            data_roles = [KEY_ROLE] + ([VALUE_ROLE] if VALUE_ROLE in roles else [])
            for r in data_roles:
                if int(roles[r].raw_bytes) != rows * head_dim * elem_bytes:
                    raise ValueError(
                        f"Layer {lid} {r} bytes={int(roles[r].raw_bytes)} != {rows * head_dim * elem_bytes}"
                    )
            layer = RowLayerLayout(
                lid, offset, len(data_roles), rows, head_dim, elem_bytes, row_bytes
            )
            layers.append(layer)
            converted.append(
                (
                    layer,
                    tuple(
                        (int(roles[r].raw_base), int(roles[r].raw_slot_bytes)) for r in data_roles
                    ),
                )
            )
            offset = (
                -(-(offset + len(data_roles) * rows * row_bytes) // ROW_ALIGNMENT) * ROW_ALIGNMENT
            )
            for r in sorted(set(roles) - set(data_roles)):
                h = roles[r]
                others.append((lid, r, int(h.raw_base), int(h.raw_slot_bytes), int(h.raw_bytes)))
        other_buffers, buf_off = [], offset
        for lid, r, _, _, nb in others:
            other_buffers.append((lid, r, buf_off, nb))
            buf_off += nb
        runs, offset = _merge_regions([(b, sb, nb) for _, _, b, sb, nb in others], offset, (1, 1))
        layout = RowPageLayout(
            int(getattr(lifecycle, "life_cycle_id", -1)),
            NVFP4_ROWS,
            tokens_per_block,
            -(-offset // ROW_ALIGNMENT) * ROW_ALIGNMENT,
            tuple(layers),
            tuple(other_buffers),
        )
        return layout, (tuple(converted), tuple(runs))

    def _convert(
        self,
        codec_state: object,
        lifecycle_index: int,
        cold_base: int,
        cold_pages: np.ndarray,
        hot_slots: np.ndarray,
        encode: bool,
    ) -> None:
        layout = codec_state.layouts[lifecycle_index]
        converted, runs = codec_state.plans[lifecycle_index]
        num_pages, num_cold, num_hot = (
            len(cold_pages),
            int(cold_pages.max()) + 1,
            int(hot_slots.max()) + 1,
        )
        page_bytes = layout.cold_page_bytes
        cold_bytes = convert_to_torch_tensor(
            TensorWrapper(cold_base, torch.uint8, [num_cold * page_bytes])
        )
        cold = cold_bytes.view(num_cold, page_bytes)
        device = cold.device
        all_cold, all_hot = self._upload_indices(cold_pages, hot_slots, device)
        for layer, buffers in converted:
            kv_n = len(buffers)
            hot_bytes, cold_buf_bytes = (
                layer.rows * layer.head_dim * layer.element_bytes,
                layer.rows * layer.row_bytes,
            )
            chunk = max(1, min(self.chunk_bytes // (hot_bytes * kv_n), _MAX_PAGES_PER_LAUNCH))
            hot_runs = [self._view(b, sb, num_hot)[:, :hot_bytes] for b, sb in buffers]
            low = torch.as_strided(
                cold_bytes,
                (num_cold, kv_n, layer.rows, 1, layer.row_bytes),
                (page_bytes, cold_buf_bytes, layer.row_bytes, layer.row_bytes, 1),
                layer.offset,
            )
            for start in range(0, num_pages, chunk):
                cold_index, hot_index = (
                    all_cold[start : start + chunk],
                    all_hot[start : start + chunk],
                )
                count = int(cold_index.shape[0])
                tables = torch.full((2, count, 1), -1, dtype=torch.int32, device=device)
                tables[0, :, 0] = cold_index
                lengths = torch.zeros((2, count), dtype=torch.int32, device=device)
                rows = torch.empty(
                    (count, kv_n, layer.rows, 1, layer.head_dim),
                    dtype=codec_state.dtype,
                    device=device,
                )
                if encode:
                    rows_u8 = rows.view(torch.uint8).view(count, kv_n, hot_bytes)
                    for idx, hot_run in enumerate(hot_runs):
                        rows_u8[:, idx].copy_(hot_run[hot_index])
                    if layer.row_bytes * 16 != layer.head_dim * 9:
                        low[cold_index] = 0
                    lengths[1].fill_(layer.rows)
                else:
                    lengths.fill_(layer.rows)
                convert_mixed_precision_kv(
                    encode,
                    layer.rows,
                    rows,
                    low,
                    rows,
                    tables,
                    lengths,
                    "NHD",
                    low_dtype=DataType.NVFP4,
                )
                if not encode:
                    rows_u8 = rows.view(torch.uint8).view(count, kv_n, hot_bytes)
                    for idx, hot_run in enumerate(hot_runs):
                        hot_run[hot_index] = rows_u8[:, idx]
        self._copy_regions_parallel(runs, id(layout), cold, page_bytes, all_cold, all_hot, encode)


def row_page_layouts(native_manager: object, codec_provider: object) -> dict[int, RowPageLayout]:
    if getattr(codec_provider, "low_format", None) != NVFP4_ROWS:
        raise ValueError(f"{type(codec_provider).__name__} does not produce {NVFP4_ROWS!r} pages")
    for state in reversed(codec_provider.states):
        layouts = {}
        for layout in state.layouts:
            try:
                groups = {
                    int(native_manager.get_layer_group_id(layer.layer_id))
                    for layer in layout.layers
                }
            except (RuntimeError, ValueError, IndexError, KeyError):
                groups = set()
            if len(groups) == 1:
                layouts[groups.pop()] = layout
        if layouts and len(layouts) == len(state.layouts):
            return layouts
    raise ValueError("Row codec provider holds no matching page layout for this manager")
