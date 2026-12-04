# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cache levels prototype, second page format: DeepSeek-V4's compressed history as 288-byte NVFP4 records."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    E2M1_VALUES,
    CacheLevelsRecordCodecProvider,
    _CodecState,
    _merge_regions,
    _Region,
    quantize_fp8_rows,
)
from tensorrt_llm.logger import logger

ROW_DIM = 512
RECORD_BYTES = 288
RECORD_SCALE_OFFSET = ROW_DIM // 2
SCALE_BLOCKS = ROW_DIM // 16
COMPRESS_ROLE = "deepseek_v4_compress"
INDEXER_ROLE = "deepseek_v4_indexer_compress"
#: Rows of one block a DeepSeek-V4 layer may hold: ``tokens_per_block`` divided by its compression ratio.
COMPRESS_RATIOS = (4, 128)

assert RECORD_SCALE_OFFSET + SCALE_BLOCKS == RECORD_BYTES and RECORD_BYTES % 16 == 0


def encode_dsv4_records(rows: torch.Tensor) -> torch.Tensor:
    """FP8 compressed rows ``[rows, 512]`` uint8 -> NVFP4 records ``[rows, 288]`` uint8."""
    packed, scales = quantize_fp8_rows(rows)
    return torch.cat([packed, scales], dim=1)


def decode_e2m1_rows(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 ``[rows, k / 2]`` and E4M3 block scales ``[rows, k / 16]`` -> FP8 rows ``[rows, k]`` uint8: each
    product rounded to the nearest E4M3 value (ties to even), saturating at 448."""
    rows = packed.shape[0]
    e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    nibble = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(rows, scales.shape[1], 16)
    value = e2m1[nibble.long()] * scales.view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    return value.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(rows, -1)


def decode_dsv4_records(record: torch.Tensor) -> torch.Tensor:
    """NVFP4 records ``[rows, 288]`` uint8 -> FP8 compressed rows ``[rows, 512]`` uint8."""
    return decode_e2m1_rows(record[:, :RECORD_SCALE_OFFSET], record[:, RECORD_SCALE_OFFSET:])


@dataclass(frozen=True)
class Dsv4RecordPageLayout:
    """The level-1 page of DeepSeek-V4's compressed history (one life cycle)."""

    life_cycle_id: int
    tokens_per_block: int
    #: ``(layer id, rows per block, byte offset of the layer's first record)`` in page order.
    compress_layers: tuple[tuple[int, int, int], ...]
    #: ``(layer id, role, byte offset, bytes)`` of every buffer copied unchanged.
    other_buffers: tuple[tuple[int, str, int, int], ...]
    used_bytes: int
    cold_page_bytes: int
    compress_regions: tuple[_Region, ...]
    other_regions: tuple[_Region, ...]
    #: Address of slot 0 of each compressed layer's level-0 buffer and that pool's slot stride (to tell managers apart).
    hot_buffers: tuple[tuple[int, int, int], ...]

    @property
    def rows_per_page(self) -> int:
        """Records per page, for a reader that takes record rows counted from the pool base."""
        return self.cold_page_bytes // RECORD_BYTES

    def rows_per_block(self, layer_id: int) -> int:
        for layer, rows, _ in self.compress_layers:
            if layer == int(layer_id):
                return rows
        raise KeyError(f"layer {layer_id} has no compressed rows in this page")


#: Every codec state this process created, newest last; the reader finds its manager's layout here.
_STATES: list["weakref.ReferenceType[_CodecState]"] = []


def dsv4_codec_states() -> list[_CodecState]:
    """The live codec states, oldest first."""
    states = [reference() for reference in _STATES]
    _STATES[:] = [reference for reference, state in zip(_STATES, states) if state is not None]
    return [state for state in states if state is not None]


def _understood_rows(layer: object, tokens_per_block: int) -> Optional[int]:
    """Rows per block of a window-less DeepSeek-V4 layer this format can hold, else None."""
    compress = [buffer for buffer in layer.buffers if str(buffer.role) == COMPRESS_ROLE]
    if len(compress) != 1 or any(buffer.is_sparse for buffer in layer.buffers):
        return None
    if any(buffer.tokens_per_block_override is not None for buffer in layer.buffers):
        return None
    # Level 0 must be plain FP8 rows of 512 bytes: BF16 (1024 bytes per row), the footer-scale fp8_ds_mla page
    # (584 bytes per row) and an NVFP4 level 0 (288 bytes per row plus a block-scale buffer) are other sizes
    # or carry other roles.
    roles = {str(buffer.role) for buffer in layer.buffers}
    if not roles <= {COMPRESS_ROLE, INDEXER_ROLE}:
        return None
    for ratio in COMPRESS_RATIOS:
        rows = tokens_per_block // ratio
        if tokens_per_block % ratio == 0 and int(compress[0].size) == rows * ROW_DIM:
            return rows
    return None


class CacheLevelsDsv4RecordCodecProvider(CacheLevelsRecordCodecProvider):
    """Cold-page provider that writes DeepSeek-V4's compressed history as 288-byte NVFP4 records."""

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
        """A native codec that owns the window-less life cycle of a DeepSeek-V4 FP8 cache."""
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        if is_draft or runtime_dtype != DataType.FP8:
            return None
        tokens_per_block = int(cache_config.tokens_per_block)
        # Layers that share a sliding window and sink share a life cycle; only the window-less one is taken, and
        # whole or not at all.
        members = [
            (int(layer.layer_id), _understood_rows(layer, tokens_per_block))
            for layer in cache_config.layers
            if isinstance(layer, AttentionLayerConfig)
            and layer.sliding_window_size is None
            and layer.num_sink_tokens is None
        ]
        if not members or any(rows is None for _, rows in members):
            return None
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        state = _CodecState(
            layer_ids=tuple(sorted(layer_id for layer_id, _ in members)),
            tokens_per_block=tokens_per_block,
        )
        self.states.append(state)
        _STATES.append(weakref.ref(state))
        return native.create_python_cold_page_codec(self, state)

    def configure(self, codec_state: _CodecState, lifecycles: Sequence[object]) -> list:
        """Lay out the level-1 page of each life cycle and publish its size."""
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        codec_state.layouts = tuple(
            self.build_layout(lifecycle, codec_state.tokens_per_block) for lifecycle in lifecycles
        )
        properties = []
        for layout in codec_state.layouts:
            lifecycle_properties = native.ColdPageLifecycleProperties()
            lifecycle_properties.cold_page_bytes = layout.cold_page_bytes
            lifecycle_properties.page_index_location = native.ColdPageIndexLocation.HOST
            properties.append(lifecycle_properties)
            logger.info(
                f"Cache levels DeepSeek-V4 record codec: life cycle {layout.life_cycle_id}: "
                f"{len(layout.compress_layers)} compressed layers, "
                f"{sum(rows for _, rows, _ in layout.compress_layers)} rows x {RECORD_BYTES} B per block of "
                f"{layout.tokens_per_block} tokens, {len(layout.other_buffers)} buffers copied unchanged, "
                f"page {layout.cold_page_bytes} B = {layout.rows_per_page} rows"
            )
        return properties

    @staticmethod
    def build_layout(lifecycle: object, tokens_per_block: int) -> Dsv4RecordPageLayout:
        compress, others = [], []
        for layer_id, roles in lifecycle.layers.items():
            for role, hot in roles.items():
                entry = (
                    int(layer_id),
                    str(role),
                    int(hot.raw_base),
                    int(hot.raw_slot_bytes),
                    int(hot.raw_bytes),
                )
                (compress if str(role) == COMPRESS_ROLE else others).append(entry)
        if not compress:
            raise ValueError(
                "Cache levels DeepSeek-V4 record codec: a life cycle without compressed rows"
            )
        allowed = {tokens_per_block // ratio * ROW_DIM for ratio in COMPRESS_RATIOS}
        for layer_id, _, _, _, nbytes in compress:
            if nbytes not in allowed:
                raise ValueError(
                    f"Cache levels DeepSeek-V4 record codec: layer {layer_id} holds {nbytes} bytes of compressed "
                    f"rows per block, expected FP8 rows of {ROW_DIM} bytes at a ratio in {COMPRESS_RATIOS}"
                )
        # More rows per block first: every layer's record offset is then a multiple of its own block of records.
        compress.sort(key=lambda entry: (-entry[4], entry[0]))
        others.sort()
        compress_regions, used = _merge_regions(
            [(base, slot, nbytes) for _, _, base, slot, nbytes in compress],
            0,
            (RECORD_BYTES, ROW_DIM),
        )
        records_end = used
        other_regions, used = _merge_regions(
            [(base, slot, nbytes) for _, _, base, slot, nbytes in others], used, (1, 1)
        )
        compress_layers, offset = [], 0
        for layer_id, _, _, _, nbytes in compress:
            rows = nbytes // ROW_DIM
            compress_layers.append((layer_id, rows, offset))
            offset += rows * RECORD_BYTES
        assert offset == records_end
        other_buffers = []
        for layer_id, role, _, _, nbytes in others:
            other_buffers.append((layer_id, role, offset, nbytes))
            offset += nbytes
        assert offset == used
        # 288 = 16 * 18: a multiple of the record is also 16-byte aligned.
        cold_page_bytes = -(-used // RECORD_BYTES) * RECORD_BYTES
        return Dsv4RecordPageLayout(
            life_cycle_id=int(getattr(lifecycle, "life_cycle_id", -1)),
            tokens_per_block=tokens_per_block,
            compress_layers=tuple(compress_layers),
            other_buffers=tuple(other_buffers),
            used_bytes=used,
            cold_page_bytes=cold_page_bytes,
            compress_regions=tuple(compress_regions),
            other_regions=tuple(other_regions),
            hot_buffers=tuple((layer_id, base, slot) for layer_id, _, base, slot, _ in compress),
        )

    _row_dim = ROW_DIM
    _record_bytes = RECORD_BYTES

    @staticmethod
    def _record_regions(layout: Dsv4RecordPageLayout) -> Sequence[object]:
        return layout.compress_regions

    @staticmethod
    def _encode(rows: torch.Tensor) -> torch.Tensor:
        return encode_dsv4_records(rows)

    @staticmethod
    def _decode(records: torch.Tensor) -> torch.Tensor:
        return decode_dsv4_records(records)


def dsv4_provider_of(
    provider: CacheLevelsRecordCodecProvider,
) -> CacheLevelsDsv4RecordCodecProvider:
    """The DeepSeek-V4 format of a cache-levels record codec provider (created on first use, kept on it)."""
    if isinstance(provider, CacheLevelsDsv4RecordCodecProvider):
        return provider
    sibling = getattr(provider, "dsv4", None)
    if sibling is None:
        sibling = provider.dsv4 = CacheLevelsDsv4RecordCodecProvider(
            chunk_bytes=provider.chunk_bytes
        )
    return sibling
