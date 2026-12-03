# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Level-mix prototype: cold pages of an FP8 MLA latent as ``fp8rope`` records the NVFP4 MLA gather reads in place.

A life cycle whose every attention layer holds an FP8 ``key`` buffer of ``tokens_per_block * 576`` bytes (the GLM-5.2
latent: 512 NoPE values, then 64 RoPE values, one E4M3 byte each) gets this cold page::

    [key layer 0: tokens_per_block records][key layer 1: ...] ...     352 bytes per record, layers in layer-id order
    [every other buffer of the page, unchanged, in (layer id, role) order]
    [zero padding to a multiple of 352 bytes]

A record is the ``fp8rope`` record of ``TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT`` (``attention/backends/sparse/dsa/
cache_manager.py``; reader ``cpp/tensorrt_llm/kernels/nvfp4MlaKvCacheGather.cu::dequantizeRecordRow``)::

    bytes   0..255   512 NoPE values as E2M1, value 2k in the low nibble of byte k, value 2k + 1 in the high nibble
    bytes 256..319   the 64 RoPE values, the FP8 bytes of the hot page as they are
    bytes 320..351   one E4M3 scale per 16 NoPE values; the scale of block b is byte 320 + 8 * (b % 4) + b // 4

Scale rule of a block (the rule of the record writer in ``mlaKernels.cu``): ``scale = E4M3(max|x| / 6)``, each value
``E2M1(x / scale)``, both rounded to nearest (ties to the even code); there is no global scale.

So ``torch.ops.trtllm.nvfp4_mla_kv_cache_gather`` and ``nvfp4_mla_context_kv_cache_gather`` read the page where it
lies, with the pool pointer set to the level's pool base, ``residual_dim = 128`` and rows counted in records:
``row = page * (cold_page_bytes // 352) + layer_position * tokens_per_block + token``.

The conversion is plain torch over views of the pool memory, enqueued on the stream KV cache manager V2 hands over.
It is written for correctness; it is slow. Life cycles of any other shape keep the lossless default codec.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np
import torch

# The one answer to "is the switch on" (a module that imports nothing of the package). ``LEVEL_MIX_ENV`` (any
# value other than "", "0" or "off" turns level-mix on; unset, the default, leaves everything off) and the two
# helpers below are kept as names of this module for its importers.
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_switch import (
    LEVEL_MIX_ENV,  # noqa: F401  (re-exported)
    level_mix_enabled,
    low_gpu_level_requested,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

#: Hot key bytes converted per launch group; bounds the transient GPU memory of a call (about 15x this).
CHUNK_MB_ENV = "TRTLLM_KV_LEVEL_MIX_CODEC_CHUNK_MB"

LATENT_DIM = 576
NOPE_DIM = 512
ROPE_DIM = LATENT_DIM - NOPE_DIM
RECORD_BYTES = 352
RECORD_ROPE_OFFSET = NOPE_DIM // 2
RECORD_SCALE_OFFSET = RECORD_ROPE_OFFSET + ROPE_DIM
SCALE_BLOCKS = NOPE_DIM // 16
#: The ``residual_dim`` argument that selects the record layout in the NVFP4 MLA gather ops.
RECORD_RESIDUAL_DIM = 2 * ROPE_DIM
KEY_ROLE = "key"

assert RECORD_SCALE_OFFSET + SCALE_BLOCKS == RECORD_BYTES


class _Tables:
    """E4M3 / E2M1 lookup tables on one device."""

    def __init__(self, device: torch.device) -> None:
        codes = torch.arange(256, dtype=torch.int64)
        exponent = (codes >> 3) & 0xF
        mantissa = (codes & 0x7).to(torch.float64)
        magnitude = torch.where(
            exponent == 0,
            mantissa * 2.0**-9,
            (8.0 + mantissa) * torch.pow(2.0, (exponent - 10).to(torch.float64)),
        )
        value = torch.where(codes >= 128, -magnitude, magnitude)
        value[0x7F] = float("nan")  # float8_e4m3fn has no infinity; these two codes are NaN
        value[0xFF] = float("nan")
        #: E4M3 byte -> value.
        self.e4m3 = value.to(torch.float32).to(device)
        #: Codes 0..126 are the non-negative finite values in ascending order.
        self.e4m3_magnitude = magnitude[:127].to(torch.float32).to(device)
        #: Midpoint between code c and c + 1; exact in float32.
        self.e4m3_midpoint = ((magnitude[:126] + magnitude[1:127]) / 2).to(torch.float32).to(device)
        positive = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        #: E2M1 nibble -> value; bit 3 is the sign.
        self.e2m1 = torch.tensor(positive + [-v for v in positive], dtype=torch.float32).to(device)
        block = torch.arange(SCALE_BLOCKS, dtype=torch.int64)
        #: Byte, relative to RECORD_SCALE_OFFSET, that holds the scale of block b.
        self.scale_position = (8 * (block % 4) + block // 4).to(device)


def _round_to_e4m3(magnitude: torch.Tensor, tables: _Tables) -> torch.Tensor:
    """Non-negative float32 -> E4M3 code 0..126 (int32), round to nearest, ties to the even code, saturating at 448."""
    flat = magnitude.reshape(-1)
    low = torch.searchsorted(tables.e4m3_midpoint, flat, right=False, out_int32=True)
    high = torch.searchsorted(tables.e4m3_midpoint, flat, right=True, out_int32=True)
    # low != high only on an exact midpoint, where they are the two neighbouring codes.
    return torch.where((low & 1) == 0, low, high).view(magnitude.shape)


def encode_records(latent: torch.Tensor, tables: _Tables) -> torch.Tensor:
    """FP8 latent rows ``[rows, 576]`` uint8 -> ``fp8rope`` records ``[rows, 352]`` uint8."""
    rows = latent.shape[0]
    nope = tables.e4m3.index_select(0, latent[:, :NOPE_DIM].reshape(-1).to(torch.int32))
    nope = nope.view(rows, SCALE_BLOCKS, 16)
    scale_code = _round_to_e4m3(nope.abs().amax(dim=-1) / 6.0, tables)  # [rows, 32]
    scale = tables.e4m3_magnitude.index_select(0, scale_code.reshape(-1)).view(rows, SCALE_BLOCKS, 1)
    ratio = (nope / scale).abs()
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
    code = (code | ((nope < 0).to(torch.uint8) << 3)).view(rows, NOPE_DIM // 2, 2)
    record = torch.empty((rows, RECORD_BYTES), dtype=torch.uint8, device=latent.device)
    record[:, :RECORD_ROPE_OFFSET] = code[:, :, 0] | (code[:, :, 1] << 4)
    record[:, RECORD_ROPE_OFFSET:RECORD_SCALE_OFFSET] = latent[:, NOPE_DIM:]
    record[:, RECORD_SCALE_OFFSET:][:, tables.scale_position] = scale_code.to(torch.uint8)
    return record


def decode_records(record: torch.Tensor, tables: _Tables) -> torch.Tensor:
    """``fp8rope`` records ``[rows, 352]`` uint8 -> FP8 latent rows ``[rows, 576]`` uint8.

    The same result as the gather's ``dequantizeRecordRow``: code times scale (exact), rounded to E4M3.
    """
    rows = record.shape[0]
    packed = record[:, :RECORD_ROPE_OFFSET]
    nibble = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(-1)
    value = tables.e2m1.index_select(0, nibble.to(torch.int32)).view(rows, SCALE_BLOCKS, 16)
    scale_code = record[:, RECORD_SCALE_OFFSET:][:, tables.scale_position]  # [rows, 32], block order
    scale = tables.e4m3.index_select(0, scale_code.reshape(-1).to(torch.int32))
    product = value * scale.view(rows, SCALE_BLOCKS, 1)
    code = _round_to_e4m3(product.abs(), tables).to(torch.uint8)
    code = code | (torch.signbit(product).to(torch.uint8) << 7)
    latent = torch.empty((rows, LATENT_DIM), dtype=torch.uint8, device=record.device)
    latent[:, :NOPE_DIM] = code.view(rows, NOPE_DIM)
    latent[:, NOPE_DIM:] = record[:, RECORD_ROPE_OFFSET:RECORD_SCALE_OFFSET]
    return latent


@dataclass(frozen=True)
class _Region:
    """A run of hot buffers that is contiguous inside one hot pool slot."""

    base: int  # address of the run in slot 0
    slot_bytes: int  # the hot pool's slot stride
    hot_bytes: int  # bytes of the run in one slot
    cold_offset: int  # where the run (its records, for a key run) starts in the cold page
    cold_bytes: int


@dataclass(frozen=True)
class RecordPageLayout:
    """The cold page of one life cycle."""

    life_cycle_id: int
    tokens_per_block: int
    #: Layers in page order: the records of ``key_layer_ids[i]`` start at byte ``i * tokens_per_block * 352``.
    key_layer_ids: tuple[int, ...]
    #: ``(layer id, role, cold offset, bytes)`` of every buffer copied unchanged.
    other_buffers: tuple[tuple[int, str, int, int], ...]
    used_bytes: int
    cold_page_bytes: int
    key_regions: tuple[_Region, ...]
    other_regions: tuple[_Region, ...]

    @property
    def rows_per_page(self) -> int:
        """Records per cold page: the page stride of the gather ops, in rows."""
        return self.cold_page_bytes // RECORD_BYTES

    def layer_row_offset(self, layer_id: int) -> int:
        """Row of token 0 of ``layer_id`` inside a page."""
        return self.key_layer_ids.index(int(layer_id)) * self.tokens_per_block

    def row_index(self, page: int, layer_id: int, token: int = 0) -> int:
        """Record row, counted from the level's pool base, of ``token`` of ``layer_id`` in cold page ``page``."""
        return page * self.rows_per_page + self.layer_row_offset(layer_id) + token


@dataclass
class _CodecState:
    """State of one native codec (one KV cache manager)."""

    layer_ids: tuple[int, ...]
    tokens_per_block: int
    layouts: tuple[RecordPageLayout, ...] = ()


def _merge_regions(
    buffers: Sequence[tuple[int, int, int]], cold_offset: int, cold_bytes_per_hot_byte: tuple[int, int]
) -> tuple[list[_Region], int]:
    """Merge ``(base, slot_bytes, bytes)`` buffers, in page order, into runs; returns them and the next cold offset."""
    numerator, denominator = cold_bytes_per_hot_byte
    runs: list[list[int]] = []
    for base, slot_bytes, nbytes in buffers:
        if runs and runs[-1][1] == slot_bytes and runs[-1][0] + runs[-1][2] == base:
            runs[-1][2] += nbytes
        else:
            runs.append([base, slot_bytes, nbytes])
    regions = []
    for base, slot_bytes, nbytes in runs:
        cold_bytes = nbytes * numerator // denominator
        regions.append(_Region(base, slot_bytes, nbytes, cold_offset, cold_bytes))
        cold_offset += cold_bytes
    return regions, cold_offset


class LevelMixRecordCodecProvider:
    """Cold-page provider (``native.create_python_cold_page_codec``) that writes ``fp8rope`` record pages."""

    provides_cold_page_codec = True
    uses_iteration_lifecycle = False
    #: No first-N / last-N high-precision layers: the level a page lives in is its precision.
    mixed_precision_high_window = None
    #: KVCacheManagerV2 reads ``config.algorithm`` to tell that cold pages are lossy.
    config = SimpleNamespace(algorithm="quantization_for_cold_page", changes_physical_kv_length=False)

    def __init__(self, chunk_bytes: Optional[int] = None) -> None:
        if chunk_bytes is None:
            chunk_bytes = int(os.environ.get(CHUNK_MB_ENV, "8")) << 20
        self.chunk_bytes = max(int(chunk_bytes), 1)
        #: One entry per codec created, newest last; ``states[-1].layouts`` is what a reader needs.
        self.states: list[_CodecState] = []
        self._tables: dict[torch.device, _Tables] = {}
        self._views: dict[tuple[int, int], torch.Tensor] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}

    # ---- KV cache manager V2 side -------------------------------------------------------------------------------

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
        """A native codec that owns the life cycles made of FP8 576-wide latent layers only.

        None (KV cache manager V2 then uses its lossless default) for a draft manager, a cache that is not FP8, or
        when no life cycle qualifies.
        """
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        if is_draft or runtime_dtype != DataType.FP8:
            logger.info(
                f"Level-mix record codec: not used (is_draft={is_draft}, KV dtype {runtime_dtype}); "
                "cold pages keep the lossless default."
            )
            return None
        tokens_per_block = int(cache_config.tokens_per_block)
        key_bytes = tokens_per_block * LATENT_DIM
        # Layers that share a sliding window and sink share a life cycle; a life cycle is owned whole or not at all.
        groups: dict[tuple, list[tuple[int, bool]]] = {}
        for layer in cache_config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                continue
            keys = [buffer for buffer in layer.buffers if str(buffer.role) == KEY_ROLE]
            understood = (
                len(keys) == 1
                and int(keys[0].size) == key_bytes
                and keys[0].tokens_per_block_override is None
                and not any(buffer.is_sparse for buffer in layer.buffers)
                and not any(str(buffer.role) == "value" for buffer in layer.buffers)
            )
            group = (layer.sliding_window_size, layer.num_sink_tokens)
            groups.setdefault(group, []).append((int(layer.layer_id), understood))
        layer_ids = sorted(
            layer_id
            for members in groups.values()
            if all(understood for _, understood in members)
            for layer_id, _ in members
        )
        if not layer_ids:
            # Second page format (sibling module): DeepSeek-V4's compressed history as 288-byte NVFP4 records.
            from .level_mix_dsv4_record_codec import dsv4_provider_of

            dsv4_codec = dsv4_provider_of(self).create_cold_page_codec(
                cache_config,
                runtime_dtype=runtime_dtype,
                pp_layers=pp_layers,
                num_kv_heads_per_layer=num_kv_heads_per_layer,
                head_dim_per_layer=head_dim_per_layer,
                is_draft=is_draft,
            )
            if dsv4_codec is not None:
                return dsv4_codec
            logger.info(
                "Level-mix record codec: no life cycle of FP8 576-wide latent layers; "
                "cold pages keep the lossless default."
            )
            return None
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        state = _CodecState(layer_ids=tuple(layer_ids), tokens_per_block=tokens_per_block)
        self.states.append(state)
        return native.create_python_cold_page_codec(self, state)

    def configure(self, codec_state: _CodecState, lifecycles: Sequence[object]) -> list:
        """Lay out the cold page of each life cycle and publish its size."""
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
                f"Level-mix record codec: life cycle {layout.life_cycle_id}: {len(layout.key_layer_ids)} latent "
                f"layers x {layout.tokens_per_block} tokens x {RECORD_BYTES} B, {len(layout.other_buffers)} buffers "
                f"copied unchanged, cold page {layout.cold_page_bytes} B = {layout.rows_per_page} rows"
            )
        return properties

    def keeps_bytes(self, codec_state: object, layer_group_id: int) -> bool:
        """Whether the pages of a layer group are stored below level 0 as they are (asked by the native codec
        adapter for ``manager.codec_keeps_bytes``). A life cycle this codec laid out is converted; every other
        life cycle is left to the lossless default codec of KV cache manager V2, which keeps the bytes."""
        return int(layer_group_id) not in {int(layout.life_cycle_id) for layout in codec_state.layouts}

    @staticmethod
    def build_layout(lifecycle: object, tokens_per_block: int) -> RecordPageLayout:
        key_bytes = tokens_per_block * LATENT_DIM
        keys, others = [], []
        for layer_id, roles in lifecycle.layers.items():
            for role, hot in roles.items():
                entry = (
                    int(layer_id),
                    str(role),
                    int(hot.raw_base),
                    int(hot.raw_slot_bytes),
                    int(hot.raw_bytes),
                )
                (keys if str(role) == KEY_ROLE else others).append(entry)
        keys.sort()
        others.sort()
        for layer_id, _, base, slot_bytes, nbytes in keys:
            if nbytes != key_bytes:
                raise ValueError(
                    f"Level-mix record codec: layer {layer_id} key buffer holds {nbytes} bytes, expected "
                    f"{tokens_per_block} tokens x {LATENT_DIM} FP8 bytes"
                )
        if not keys:
            raise ValueError("Level-mix record codec: a life cycle without a key buffer")
        key_regions, used = _merge_regions(
            [(base, slot, nbytes) for _, _, base, slot, nbytes in keys], 0, (RECORD_BYTES, LATENT_DIM)
        )
        other_regions, used = _merge_regions(
            [(base, slot, nbytes) for _, _, base, slot, nbytes in others], used, (1, 1)
        )
        other_buffers, offset = [], len(keys) * tokens_per_block * RECORD_BYTES
        for layer_id, role, _, _, nbytes in others:
            other_buffers.append((layer_id, role, offset, nbytes))
            offset += nbytes
        assert offset == used
        # 352 = 16 * 22: a multiple of the record is also 16-byte aligned, which the gather's vector loads need.
        cold_page_bytes = -(-used // RECORD_BYTES) * RECORD_BYTES
        return RecordPageLayout(
            life_cycle_id=int(getattr(lifecycle, "life_cycle_id", -1)),
            tokens_per_block=tokens_per_block,
            key_layer_ids=tuple(layer_id for layer_id, *_ in keys),
            other_buffers=tuple(other_buffers),
            used_bytes=used,
            cold_page_bytes=cold_page_bytes,
            key_regions=tuple(key_regions),
            other_regions=tuple(other_regions),
        )

    def encode_cold_pages(
        self,
        codec_state: _CodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Hot FP8 pages -> record pages. Each pair is ``{int32 dst cold page, int32 src hot slot}``."""
        self._convert(codec_state.layouts[lifecycle_index], cold_base, page_indices, num_pages, stream, True)

    def decode_cold_pages(
        self,
        codec_state: _CodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Record pages -> hot FP8 pages. Each pair is ``{int32 dst hot slot, int32 src cold page}``."""
        self._convert(codec_state.layouts[lifecycle_index], cold_base, page_indices, num_pages, stream, False)

    # ---- internals ----------------------------------------------------------------------------------------------

    def _convert(
        self,
        layout: RecordPageLayout,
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
        key_bytes_per_page = sum(region.hot_bytes for region in layout.key_regions)
        chunk_pages = max(1, self.chunk_bytes // key_bytes_per_page)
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
                for region in layout.key_regions:
                    hot_run = self._view(region.base, region.slot_bytes, num_hot)[:, : region.hot_bytes]
                    cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                    if encode:
                        records = encode_records(hot_run[hot_index].view(-1, LATENT_DIM), tables)
                        cold_run[cold_index] = records.view(count, -1)
                    else:
                        latent = decode_records(cold_run[cold_index].view(-1, RECORD_BYTES), tables)
                        hot_run[hot_index] = latent.view(count, -1)
                for region in layout.other_regions:
                    hot_run = self._view(region.base, region.slot_bytes, num_hot)[:, : region.hot_bytes]
                    cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                    if encode:
                        cold_run[cold_index] = hot_run[hot_index]
                    else:
                        hot_run[hot_index] = cold_run[cold_index]
                if encode and layout.used_bytes < layout.cold_page_bytes:
                    cold[:, layout.used_bytes :][cold_index] = 0

    def _view(self, base: int, slot_bytes: int, num_slots: int) -> torch.Tensor:
        """``[slots, slot_bytes]`` uint8 view of a hot pool from ``base`` on, covering at least ``num_slots``."""
        view = self._views.get((base, slot_bytes))
        if view is None or view.shape[0] < num_slots:
            view = convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [num_slots, slot_bytes]))
            self._views[(base, slot_bytes)] = view
        return view

    def _tables_on(self, device: torch.device) -> _Tables:
        tables = self._tables.get(device)
        if tables is None:
            tables = self._tables[device] = _Tables(device)
        return tables

    def _stream(self, stream: int) -> torch.cuda.Stream:
        if not stream:
            return torch.cuda.default_stream()
        external = self._streams.get(stream)
        if external is None:
            external = self._streams[stream] = torch.cuda.ExternalStream(stream)
        return external


def level_mix_low_gpu_level_requested() -> bool:
    """Whether the switch asks for a low-precision GPU level that attention reads in place.

    ``level_mix_switch.low_gpu_level_requested`` under the name this module's importers use: true for every
    setting but ``cold_page_host`` (one GPU level; pages are converted on the way to the host). It follows the
    switch, not the cache manager a forward runs on: the KV estimation build and warm-up run on managers with
    one GPU level.
    """
    return low_gpu_level_requested()


def create_provider_from_env() -> Optional[LevelMixRecordCodecProvider]:
    """The record codec provider when the level-mix switch is on, else None."""
    return LevelMixRecordCodecProvider() if level_mix_enabled() else None
