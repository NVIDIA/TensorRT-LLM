# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Level-mix prototype, second page format: DeepSeek-V4's compressed history as 288-byte NVFP4 records.

The sibling of ``level_mix_record_codec.py`` (GLM-5.2, 352-byte ``fp8rope`` records), same provider protocol.

DeepSeek-V4 keeps three kinds of KV (``attention/backends/sparse/deepseek_v4/cache_manager.py``,
``_build_cache_config``): sliding-window caches and compressor state, which have a sliding window and stay in
GPU level 0, and the compressed history, which has no window: per ratio-4 layer a ``deepseek_v4_compress`` buffer
(``tokens_per_block // 4`` rows of 512 FP8 bytes) and a ``deepseek_v4_indexer_compress`` buffer (the indexer
keys), per ratio-128 layer a ``deepseek_v4_compress`` buffer (``tokens_per_block // 128`` rows). All window-less
layers are one life cycle, so one block of a request is one page::

    [compressed rows of layer A: rows_A records][layer B: rows_B records] ...   288 bytes per record; layers with
                                                                                more rows per block first, then by
                                                                                layer id
    [every other buffer of the page (the indexer keys), unchanged, in (layer id, role) order]
    [zero padding to a multiple of 288 bytes]

A record is the D512 NVFP4 record FlashInfer PrimTS reads (``attention/backends/prims_ts/kernels/mla_decode/
helpers/nvfp4_kv.py``: "D512 NVFP4: [packed E2M1: 256 B][E4M3 block16 scales: 32 B]")::

    bytes   0..255   the 512 values as E2M1, value 2k in the low nibble of byte k, value 2k + 1 in the high nibble
    bytes 256..287   one E4M3 scale per 16 values; the scale of block b is byte 256 + b

Scale rule of a block (the rule of the GLM-5.2 record): ``scale = E4M3(max|x| / 6)``, each value ``E2M1(x / scale)``,
both rounded to nearest (ties to the even code); no global scale, no second-level residual code. Values stay in
the numeric domain of the level-0 FP8 bytes.

The reader is ``attention/backends/sparse/deepseek_v4/level_mix.py``: it addresses a record as
``pool base + slot * page bytes + record offset of the layer + row * 288``. Page size and every record offset are
multiples of 288 (and of 16), so a reader that takes row numbers (``base + row * 288``) can read the page too.
"""

from __future__ import annotations

import ctypes
import weakref
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

from .level_mix_record_codec import (
    LevelMixRecordCodecProvider,
    _CodecState,
    _merge_regions,
    _Region,
    _round_to_e4m3,
    _Tables,
)

ROW_DIM = 512
RECORD_BYTES = 288
RECORD_SCALE_OFFSET = ROW_DIM // 2
SCALE_BLOCKS = ROW_DIM // 16
COMPRESS_ROLE = "deepseek_v4_compress"
INDEXER_ROLE = "deepseek_v4_indexer_compress"
#: Rows of one block a DeepSeek-V4 layer may hold: ``tokens_per_block`` divided by its compression ratio.
COMPRESS_RATIOS = (4, 128)

assert RECORD_SCALE_OFFSET + SCALE_BLOCKS == RECORD_BYTES and RECORD_BYTES % 16 == 0


def encode_dsv4_records(rows: torch.Tensor, tables: _Tables) -> torch.Tensor:
    """FP8 compressed rows ``[rows, 512]`` uint8 -> NVFP4 records ``[rows, 288]`` uint8."""
    count = rows.shape[0]
    value = tables.e4m3.index_select(0, rows.reshape(-1).to(torch.int32))
    # The two NaN codes of float8_e4m3fn are stored as 0.
    value = torch.nan_to_num(value, nan=0.0).view(count, SCALE_BLOCKS, 16)
    scale_code = _round_to_e4m3(value.abs().amax(dim=-1) / 6.0, tables)  # [rows, 32]
    scale = tables.e4m3_magnitude.index_select(0, scale_code.reshape(-1)).view(
        count, SCALE_BLOCKS, 1
    )
    ratio = (value / scale).abs()
    # A block whose scale rounds to 0 (all values below 6 * 2^-10) stores zeros.
    ratio = torch.where(scale > 0, ratio, torch.zeros_like(ratio))
    # E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are codes 0..7; ties go to the even code.
    code = (
        (ratio > 0.25).to(torch.uint8)
        + (ratio >= 0.75)
        + (ratio > 1.25)
        + (ratio >= 1.75)
        + (ratio > 2.5)
        + (ratio >= 3.5)
        + (ratio > 5.0)
    )
    code = (code | ((value < 0).to(torch.uint8) << 3)).view(count, ROW_DIM // 2, 2)
    record = torch.empty((count, RECORD_BYTES), dtype=torch.uint8, device=rows.device)
    record[:, :RECORD_SCALE_OFFSET] = code[:, :, 0] | (code[:, :, 1] << 4)
    record[:, RECORD_SCALE_OFFSET:] = scale_code.to(torch.uint8)
    return record


def decode_dsv4_records(record: torch.Tensor, tables: _Tables) -> torch.Tensor:
    """NVFP4 records ``[rows, 288]`` uint8 -> FP8 compressed rows ``[rows, 512]`` uint8.

    Code times scale (exact), rounded to E4M3: what the reader's gather kernel writes for the same record.
    """
    count = record.shape[0]
    packed = record[:, :RECORD_SCALE_OFFSET]
    nibble = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(-1)
    value = tables.e2m1.index_select(0, nibble.to(torch.int32)).view(count, SCALE_BLOCKS, 16)
    scale = tables.e4m3.index_select(0, record[:, RECORD_SCALE_OFFSET:].reshape(-1).to(torch.int32))
    product = value * scale.view(count, SCALE_BLOCKS, 1)
    code = _round_to_e4m3(product.abs(), tables).to(torch.uint8)
    code = code | (torch.signbit(product).to(torch.uint8) << 7)
    return code.view(count, ROW_DIM)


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

    def record_offset(self, layer_id: int) -> int:
        """Byte offset, inside a page, of row 0 of ``layer_id``."""
        for layer, _, offset in self.compress_layers:
            if layer == int(layer_id):
                return offset
        raise KeyError(f"layer {layer_id} has no compressed rows in this page")

    def rows_per_block(self, layer_id: int) -> int:
        for layer, rows, _ in self.compress_layers:
            if layer == int(layer_id):
                return rows
        raise KeyError(f"layer {layer_id} has no compressed rows in this page")

    def buffer_offset(self, layer_id: int, role: str) -> tuple[int, int]:
        """``(byte offset inside a page, bytes)`` of a buffer copied unchanged."""
        for layer, other_role, offset, nbytes in self.other_buffers:
            if layer == int(layer_id) and other_role == str(role):
                return offset, nbytes
        raise KeyError(f"layer {layer_id} has no {role!r} buffer in this page")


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


class LevelMixDsv4RecordCodecProvider(LevelMixRecordCodecProvider):
    """Cold-page provider that writes DeepSeek-V4's compressed history as 288-byte NVFP4 records.

    It is created and called through ``LevelMixRecordCodecProvider.create_cold_page_codec`` (the provider the
    executor builds when ``TRTLLM_KV_LEVEL_MIX`` is set): a cache without GLM-5.2's 576-wide latent is offered
    to this format next.
    """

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
        """A native codec that owns the window-less life cycle of a DeepSeek-V4 FP8 cache.

        None (KV cache manager V2 then keeps its lossless default) for a draft manager, a cache whose dtype is not
        FP8, or when the window-less layers are not plain FP8 DeepSeek-V4 compressed rows.
        """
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
                f"Level-mix DeepSeek-V4 record codec: life cycle {layout.life_cycle_id}: "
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
            raise ValueError("Level-mix DeepSeek-V4 record codec: a life cycle without compressed rows")
        allowed = {tokens_per_block // ratio * ROW_DIM for ratio in COMPRESS_RATIOS}
        for layer_id, _, _, _, nbytes in compress:
            if nbytes not in allowed:
                raise ValueError(
                    f"Level-mix DeepSeek-V4 record codec: layer {layer_id} holds {nbytes} bytes of compressed "
                    f"rows per block, expected FP8 rows of {ROW_DIM} bytes at a ratio in {COMPRESS_RATIOS}"
                )
        # More rows per block first: every layer's record offset is then a multiple of its own block of records.
        compress.sort(key=lambda entry: (-entry[4], entry[0]))
        others.sort()
        compress_regions, used = _merge_regions(
            [(base, slot, nbytes) for _, _, base, slot, nbytes in compress], 0, (RECORD_BYTES, ROW_DIM)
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

    def _convert(
        self,
        layout: Dsv4RecordPageLayout,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
        encode: bool,
    ) -> None:
        if num_pages == 0:
            return
        # KV cache manager V2's host array is valid only during the call.
        pairs = np.empty((num_pages, 2), dtype=np.int32)
        ctypes.memmove(pairs.ctypes.data, page_indices, 8 * num_pages)
        dst, src = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
        cold_pages, hot_slots = (dst, src) if encode else (src, dst)
        num_cold, num_hot = int(cold_pages.max()) + 1, int(hot_slots.max()) + 1
        row_bytes_per_page = sum(region.hot_bytes for region in layout.compress_regions)
        chunk_pages = max(1, self.chunk_bytes // row_bytes_per_page)
        with torch.cuda.stream(self._stream(stream)):
            # The cold base is a pool for a GPU or host level and a staging buffer for a disk level: not cached.
            cold = convert_to_torch_tensor(
                TensorWrapper(cold_base, torch.uint8, [num_cold, layout.cold_page_bytes])
            )
            tables = self._tables_on(cold.device)
            all_cold = torch.from_numpy(cold_pages).to(cold.device)
            all_hot = torch.from_numpy(hot_slots).to(cold.device)
            for start in range(0, num_pages, chunk_pages):
                cold_index = all_cold[start : start + chunk_pages]
                hot_index = all_hot[start : start + chunk_pages]
                count = cold_index.shape[0]
                for region in layout.compress_regions:
                    hot_run = self._view(region.base, region.slot_bytes, num_hot)[:, : region.hot_bytes]
                    cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                    if encode:
                        records = encode_dsv4_records(hot_run[hot_index].view(-1, ROW_DIM), tables)
                        cold_run[cold_index] = records.view(count, -1)
                    else:
                        rows = decode_dsv4_records(cold_run[cold_index].view(-1, RECORD_BYTES), tables)
                        hot_run[hot_index] = rows.view(count, -1)
                for region in layout.other_regions:
                    hot_run = self._view(region.base, region.slot_bytes, num_hot)[:, : region.hot_bytes]
                    cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                    if encode:
                        cold_run[cold_index] = hot_run[hot_index]
                    else:
                        hot_run[hot_index] = cold_run[cold_index]
                if encode and layout.used_bytes < layout.cold_page_bytes:
                    cold[:, layout.used_bytes :][cold_index] = 0


def dsv4_provider_of(provider: LevelMixRecordCodecProvider) -> LevelMixDsv4RecordCodecProvider:
    """The DeepSeek-V4 format of a level-mix record codec provider (created on first use, kept on it)."""
    if isinstance(provider, LevelMixDsv4RecordCodecProvider):
        return provider
    sibling = getattr(provider, "dsv4", None)
    if sibling is None:
        sibling = provider.dsv4 = LevelMixDsv4RecordCodecProvider(chunk_bytes=provider.chunk_bytes)
    return sibling
