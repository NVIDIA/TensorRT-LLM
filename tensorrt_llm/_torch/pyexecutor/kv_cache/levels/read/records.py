# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cache levels: the record pages of gpu.lo that attention reads in place, one codec for both record formats.

``fp8rope`` (the DSA family, GLM-5.2): a 576-byte FP8 MLA latent row becomes a 352-byte record that main's NVFP4 MLA
gather reads. ``dsv4_records`` (DeepSeek-V4): a 512-byte FP8 compressed row becomes a 288-byte record."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

#: Hot key bytes converted per launch group; bounds the transient GPU memory of a call (about 15x this).
CHUNK_MB_ENV = "TRTLLM_KV_CACHE_LEVELS_CODEC_CHUNK_MB"

LATENT_DIM = 576
NOPE_DIM = 512
ROPE_DIM = LATENT_DIM - NOPE_DIM
RECORD_BYTES = 352
RECORD_ROPE_OFFSET = NOPE_DIM // 2
RECORD_SCALE_OFFSET = RECORD_ROPE_OFFSET + ROPE_DIM
#: The ``residual_dim`` argument that selects the record layout in the NVFP4 MLA gather ops.
RECORD_RESIDUAL_DIM = 2 * ROPE_DIM
KEY_ROLE = "key"

DSV4_ROW_DIM = 512
DSV4_RECORD_BYTES = 288
DSV4_SCALE_OFFSET = DSV4_ROW_DIM // 2
COMPRESS_ROLE = "deepseek_v4_compress"
INDEXER_ROLE = "deepseek_v4_indexer_compress"
#: A DeepSeek-V4 layer's block holds ``tokens_per_block`` divided by its compression ratio rows.
COMPRESS_RATIOS = (4, 128)

assert RECORD_SCALE_OFFSET + NOPE_DIM // 16 == RECORD_BYTES
assert DSV4_SCALE_OFFSET + DSV4_ROW_DIM // 16 == DSV4_RECORD_BYTES

#: E2M1 nibble -> value; bit 3 is the sign.
E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_unit_scales: dict[torch.device, torch.Tensor] = {}


def _unit_scale(device: torch.device) -> torch.Tensor:
    scale = _unit_scales.get(device)
    if scale is None:
        scale = _unit_scales[device] = torch.ones(1, dtype=torch.float32, device=device)
    return scale


def quantize_fp8_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows ``[n, k]`` uint8 -> (``[n, k / 2]`` packed E2M1, ``[n, k / 16]`` E4M3 block scales), with main's NVFP4
    quantizer on their exact BF16 values (global scale 1, scale = E4M3(max / 6)). A negative zero and the two NaN
    codes are stored as +0, and a block whose scale rounds to 0 keeps only its sign bits (it reads back as zeros)."""
    n = rows.shape[0]
    rows = rows.masked_fill((rows == 0x80) | ((rows & 0x7F) == 0x7F), 0)
    packed, scales = torch.ops.trtllm.fp4_quantize(
        rows.view(torch.float8_e4m3fn).to(torch.bfloat16),
        _unit_scale(rows.device),
        16,
        False,
        False,
    )
    packed, scales = packed.view(torch.uint8).view(n, -1, 8), scales.view(torch.uint8).view(n, -1)
    packed = torch.where((scales == 0).unsqueeze(-1), packed & 0x88, packed)
    return packed.view(n, -1), scales


def encode_records(latent: torch.Tensor) -> torch.Tensor:
    """FP8 latent rows ``[rows, 576]`` uint8 -> ``fp8rope`` records ``[rows, 352]`` uint8."""
    rows = latent.shape[0]
    packed, scales = quantize_fp8_rows(latent[:, :NOPE_DIM].contiguous())
    record = torch.empty((rows, RECORD_BYTES), dtype=torch.uint8, device=latent.device)
    record[:, :RECORD_ROPE_OFFSET] = packed
    record[:, RECORD_ROPE_OFFSET:RECORD_SCALE_OFFSET] = latent[:, NOPE_DIM:]
    # The scale of block b is at byte 8 * (b % 4) + b // 4 of the scale part.
    record[:, RECORD_SCALE_OFFSET:] = scales.view(rows, 8, 4).transpose(1, 2).reshape(rows, -1)
    return record


def decode_records(record: torch.Tensor) -> torch.Tensor:
    """``fp8rope`` records ``[rows, 352]`` uint8 -> FP8 latent rows ``[rows, 576]`` uint8 (the NVFP4 MLA gather)."""
    record = record.contiguous()
    rows = record.shape[0]
    latent = torch.empty((rows, 1, LATENT_DIM), dtype=torch.float8_e4m3fn, device=record.device)
    if rows == 0:
        return latent.view(torch.uint8).view(rows, LATENT_DIM)
    indices = torch.arange(rows, dtype=torch.int32, device=record.device).view(rows, 1)
    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        torch.tensor([[[record.data_ptr(), 0], [0, 0]]], dtype=torch.int64),
        torch.zeros((1, 2), dtype=torch.int32),
        indices,
        latent,
        torch.empty_like(indices),
        _unit_scale(record.device),
        0,
        RECORD_RESIDUAL_DIM,
        rows,
    )
    return latent.view(torch.uint8).view(rows, LATENT_DIM)


def encode_dsv4_records(rows: torch.Tensor) -> torch.Tensor:
    """FP8 compressed rows ``[rows, 512]`` uint8 -> NVFP4 records ``[rows, 288]`` uint8 (packed, then scales)."""
    packed, scales = quantize_fp8_rows(rows)
    return torch.cat([packed, scales], dim=1)


def decode_dsv4_records(record: torch.Tensor) -> torch.Tensor:
    """NVFP4 records ``[rows, 288]`` uint8 -> FP8 compressed rows ``[rows, 512]`` uint8: each product rounded to the
    nearest E4M3 value (ties to even), saturating at 448."""
    packed, scales = record[:, :DSV4_SCALE_OFFSET], record[:, DSV4_SCALE_OFFSET:]
    rows = packed.shape[0]
    e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    nibble = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(rows, scales.shape[1], 16)
    value = e2m1[nibble.long()] * scales.view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    return value.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(rows, -1)


def _fp8rope_rows(layer: object, tokens_per_block: int) -> Optional[int]:
    """Rows per block of a layer of FP8 576-wide latents only, else None."""
    keys = [buffer for buffer in layer.buffers if str(buffer.role) == KEY_ROLE]
    understood = (
        len(keys) == 1
        and int(keys[0].size) == tokens_per_block * LATENT_DIM
        and keys[0].tokens_per_block_override is None
        and not any(buffer.is_sparse or str(buffer.role) == "value" for buffer in layer.buffers)
    )
    return tokens_per_block if understood else None


def _dsv4_rows(layer: object, tokens_per_block: int) -> Optional[int]:
    """Rows per block of a DeepSeek-V4 compressed layer, else None. Level 0 must be plain FP8 rows of 512 bytes:
    BF16 (1024 bytes per row), the footer-scale fp8_ds_mla page (584 bytes per row) and an NVFP4 level 0 (288 bytes
    per row plus a block-scale buffer) are other sizes or carry other roles."""
    roles = [str(buffer.role) for buffer in layer.buffers]
    if roles.count(COMPRESS_ROLE) != 1 or not set(roles) <= {COMPRESS_ROLE, INDEXER_ROLE}:
        return None
    if any(
        buffer.is_sparse or buffer.tokens_per_block_override is not None for buffer in layer.buffers
    ):
        return None
    size = next(int(buffer.size) for buffer in layer.buffers if str(buffer.role) == COMPRESS_ROLE)
    for ratio in COMPRESS_RATIOS:
        if tokens_per_block % ratio == 0 and size == tokens_per_block // ratio * DSV4_ROW_DIM:
            return tokens_per_block // ratio
    return None


@dataclass(frozen=True)
class RecordFormat:
    """One record format: the FP8 rows of a level-0 buffer role and the NVFP4 records gpu.lo holds of them."""

    name: str
    role: str
    row_dim: int  # bytes of one FP8 row at level 0
    record_bytes: int
    #: Divisors of tokens_per_block a layer's rows per block may be.
    ratios: tuple[int, ...]
    rows_of: Callable[[object, int], Optional[int]]
    encode: Callable[[torch.Tensor], torch.Tensor]
    decode: Callable[[torch.Tensor], torch.Tensor]


FP8ROPE = RecordFormat(
    "fp8rope",
    KEY_ROLE,
    LATENT_DIM,
    RECORD_BYTES,
    (1,),
    _fp8rope_rows,
    encode_records,
    decode_records,
)
DSV4_RECORDS = RecordFormat(
    "dsv4_records",
    COMPRESS_ROLE,
    DSV4_ROW_DIM,
    DSV4_RECORD_BYTES,
    COMPRESS_RATIOS,
    _dsv4_rows,
    encode_dsv4_records,
    decode_dsv4_records,
)
#: Tried in this order; a manager's layers fit one format at most.
RECORD_FORMATS = (FP8ROPE, DSV4_RECORDS)


@dataclass(frozen=True)
class _Region:
    """A run of hot buffers that is contiguous inside one hot pool slot."""

    base: int  # address of the run in slot 0
    slot_bytes: int  # the hot pool's slot stride
    hot_bytes: int  # bytes of the run in one slot
    cold_offset: int  # where the run (its records, for a record run) starts in the cold page
    cold_bytes: int


@dataclass(frozen=True)
class RecordPageLayout:
    """The cold page of one life cycle: the records of every layer, then the buffers copied unchanged."""

    format: RecordFormat
    life_cycle_id: int
    tokens_per_block: int
    #: ``(layer id, rows per block, byte offset of the layer's first record)`` in page order.
    record_layers: tuple[tuple[int, int, int], ...]
    #: ``(layer id, role, byte offset, bytes)`` of every buffer copied unchanged.
    other_buffers: tuple[tuple[int, str, int, int], ...]
    used_bytes: int
    cold_page_bytes: int
    record_regions: tuple[_Region, ...]
    other_regions: tuple[_Region, ...]
    #: ``(layer id, address of slot 0, slot stride)`` of each layer's level-0 buffer (to tell managers apart).
    hot_buffers: tuple[tuple[int, int, int], ...]

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(layer_id for layer_id, _, _ in self.record_layers)

    @property
    def rows_per_page(self) -> int:
        """Records per cold page: the page stride of a reader that counts record rows from the pool base."""
        return self.cold_page_bytes // self.format.record_bytes


@dataclass
class _CodecState:
    """State of one native codec (one KV cache manager)."""

    format: RecordFormat
    layer_ids: tuple[int, ...]
    tokens_per_block: int
    layouts: tuple[RecordPageLayout, ...] = ()


def _merge_regions(
    buffers: Sequence[tuple[int, int, int]],
    cold_offset: int,
    cold_bytes_per_hot_byte: tuple[int, int],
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


def build_layout(fmt: RecordFormat, lifecycle: object, tokens_per_block: int) -> RecordPageLayout:
    """The cold page of one life cycle the native codec names (its layers' level-0 buffers)."""
    records, others = [], []
    for layer_id, roles in lifecycle.layers.items():
        for role, hot in roles.items():
            entry = (
                int(layer_id),
                str(role),
                int(hot.raw_base),
                int(hot.raw_slot_bytes),
                int(hot.raw_bytes),
            )
            (records if str(role) == fmt.role else others).append(entry)
    if not records:
        raise ValueError(f"Cache levels {fmt.name} codec: a life cycle without {fmt.role!r} rows")
    allowed = {tokens_per_block // ratio * fmt.row_dim for ratio in fmt.ratios}
    for layer_id, _, _, _, nbytes in records:
        if nbytes not in allowed:
            raise ValueError(
                f"Cache levels {fmt.name} codec: layer {layer_id} holds {nbytes} bytes of {fmt.role!r} rows per "
                f"block, expected FP8 rows of {fmt.row_dim} bytes, {tokens_per_block} tokens per block divided by "
                f"one of {fmt.ratios}"
            )
    # More rows per block first: every layer's first record is then at a multiple of its own block of records.
    records.sort(key=lambda entry: (-entry[4], entry[0]))
    others.sort()
    record_regions, used = _merge_regions(
        [(base, slot, nbytes) for _, _, base, slot, nbytes in records],
        0,
        (fmt.record_bytes, fmt.row_dim),
    )
    record_layers, offset = [], 0
    for layer_id, _, _, _, nbytes in records:
        rows = nbytes // fmt.row_dim
        record_layers.append((layer_id, rows, offset))
        offset += rows * fmt.record_bytes
    assert offset == used
    other_regions, used = _merge_regions(
        [(base, slot, nbytes) for _, _, base, slot, nbytes in others], used, (1, 1)
    )
    other_buffers = []
    for layer_id, role, _, _, nbytes in others:
        other_buffers.append((layer_id, role, offset, nbytes))
        offset += nbytes
    assert offset == used
    # Both records are multiples of 16 bytes: a page of whole records keeps the readers' 16-byte loads aligned.
    cold_page_bytes = -(-used // fmt.record_bytes) * fmt.record_bytes
    return RecordPageLayout(
        format=fmt,
        life_cycle_id=int(getattr(lifecycle, "life_cycle_id", -1)),
        tokens_per_block=tokens_per_block,
        record_layers=tuple(record_layers),
        other_buffers=tuple(other_buffers),
        used_bytes=used,
        cold_page_bytes=cold_page_bytes,
        record_regions=tuple(record_regions),
        other_regions=tuple(other_regions),
        hot_buffers=tuple((layer_id, base, slot) for layer_id, _, base, slot, _ in records),
    )


class ColdPageCodecProvider:
    """The skeleton of a Python cold-page provider (``native.create_python_cold_page_codec``) of a cache-levels page
    format: a format lays out the pages of the life cycles it owns (``_lay_out``) and converts pages (``_convert``)."""

    provides_cold_page_codec = True
    uses_iteration_lifecycle = False
    #: No first-N / last-N high-precision layers: the level a page lives in is its precision.
    mixed_precision_high_window = None
    #: KVCacheManagerV2 reads ``config.algorithm`` to tell that cold pages are lossy.
    config = SimpleNamespace(
        algorithm="quantization_for_cold_page", changes_physical_kv_length=False
    )

    def __init__(self, chunk_bytes: Optional[int] = None) -> None:
        if chunk_bytes is None:
            chunk_bytes = int(os.environ.get(CHUNK_MB_ENV, "8")) << 20
        self.chunk_bytes = max(int(chunk_bytes), 1)
        #: One state per codec created, newest last; a reader finds its manager's page layouts here.
        self.states: list = []
        self._views: dict[tuple[int, int], torch.Tensor] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}

    def _create(self, state: object) -> object:
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        self.states.append(state)
        return native.create_python_cold_page_codec(self, state)

    def configure(self, codec_state: object, lifecycles: Sequence[object]) -> list:
        """Lay out the page of each life cycle and publish its size."""
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        codec_state.layouts = self._lay_out(codec_state, lifecycles)
        properties = []
        for layout in codec_state.layouts:
            lifecycle_properties = native.ColdPageLifecycleProperties()
            lifecycle_properties.cold_page_bytes = layout.cold_page_bytes
            lifecycle_properties.page_index_location = native.ColdPageIndexLocation.HOST
            properties.append(lifecycle_properties)
            logger.info(self._describe(layout))
        return properties

    def encode_cold_pages(
        self,
        codec_state: object,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Level-0 pages -> cold pages. Each pair is ``{int32 dst cold page, int32 src hot slot}``."""
        self._run(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, True)

    def decode_cold_pages(
        self,
        codec_state: object,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Cold pages -> level-0 pages. Each pair is ``{int32 dst hot slot, int32 src cold page}``."""
        self._run(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, False)

    def _run(
        self,
        codec_state: object,
        lifecycle_index: int,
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
        with torch.cuda.stream(self._stream(stream)):
            self._convert(codec_state, lifecycle_index, cold_base, cold_pages, hot_slots, encode)

    def _view(self, base: int, slot_bytes: int, num_slots: int) -> torch.Tensor:
        """``[slots, slot_bytes]`` uint8 view of a level-0 pool from ``base`` on, covering at least ``num_slots``."""
        view = self._views.get((base, slot_bytes))
        if view is None or view.shape[0] < num_slots:
            view = convert_to_torch_tensor(
                TensorWrapper(base, torch.uint8, [num_slots, slot_bytes])
            )
            self._views[(base, slot_bytes)] = view
        return view

    def _stream(self, stream: int) -> torch.cuda.Stream:
        if not stream:
            return torch.cuda.default_stream()
        external = self._streams.get(stream)
        if external is None:
            external = self._streams[stream] = torch.cuda.ExternalStream(stream)
        return external


class CacheLevelsRecordCodecProvider(ColdPageCodecProvider):
    """The provider of the record pages, in the first format of :data:`RECORD_FORMATS` the manager's layers fit."""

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
        """A native codec that owns the life cycles whose layers are all of one record format."""
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        if is_draft or runtime_dtype != DataType.FP8:
            logger.info(
                f"Cache levels record codec: not used (is_draft={is_draft}, KV dtype {runtime_dtype}); "
                "cold pages keep the lossless default."
            )
            return None
        tokens_per_block = int(cache_config.tokens_per_block)
        layers = [layer for layer in cache_config.layers if isinstance(layer, AttentionLayerConfig)]
        for fmt in RECORD_FORMATS:
            # Layers that share a sliding window and sink share a life cycle; a life cycle is owned whole or not at
            # all.
            groups: dict[tuple, list[tuple[int, bool]]] = {}
            for layer in layers:
                group = groups.setdefault((layer.sliding_window_size, layer.num_sink_tokens), [])
                group.append(
                    (int(layer.layer_id), fmt.rows_of(layer, tokens_per_block) is not None)
                )
            layer_ids = sorted(
                layer_id
                for members in groups.values()
                if all(understood for _, understood in members)
                for layer_id, _ in members
            )
            if layer_ids:
                return self._create(_CodecState(fmt, tuple(layer_ids), tokens_per_block))
        logger.info(
            "Cache levels record codec: no life cycle of FP8 576-wide latent or 512-wide compressed layers; "
            "cold pages keep the lossless default."
        )
        return None

    @staticmethod
    def _lay_out(codec_state: _CodecState, lifecycles: Sequence[object]) -> tuple:
        return tuple(
            build_layout(codec_state.format, lifecycle, codec_state.tokens_per_block)
            for lifecycle in lifecycles
        )

    @staticmethod
    def _describe(layout: RecordPageLayout) -> str:
        fmt = layout.format
        return (
            f"Cache levels {fmt.name} record codec: life cycle {layout.life_cycle_id}: "
            f"{len(layout.record_layers)} layers, {sum(rows for _, rows, _ in layout.record_layers)} rows x "
            f"{fmt.record_bytes} B per block of {layout.tokens_per_block} tokens, {len(layout.other_buffers)} "
            f"buffers copied unchanged, cold page {layout.cold_page_bytes} B = {layout.rows_per_page} rows"
        )

    def _convert(
        self,
        codec_state: _CodecState,
        lifecycle_index: int,
        cold_base: int,
        cold_pages: np.ndarray,
        hot_slots: np.ndarray,
        encode: bool,
    ) -> None:
        layout = codec_state.layouts[lifecycle_index]
        fmt = layout.format
        num_cold, num_hot = int(cold_pages.max()) + 1, int(hot_slots.max()) + 1
        key_bytes_per_page = sum(region.hot_bytes for region in layout.record_regions)
        chunk_pages = max(1, self.chunk_bytes // key_bytes_per_page)
        # The cold base is a pool for a GPU or host level and a staging buffer for a disk level: not cached.
        cold = convert_to_torch_tensor(
            TensorWrapper(cold_base, torch.uint8, [num_cold, layout.cold_page_bytes])
        )
        all_cold = torch.from_numpy(cold_pages).to(cold.device)
        all_hot = torch.from_numpy(hot_slots).to(cold.device)
        for start in range(0, len(cold_pages), chunk_pages):
            cold_index = all_cold[start : start + chunk_pages]
            hot_index = all_hot[start : start + chunk_pages]
            count = cold_index.shape[0]
            for region in layout.record_regions:
                hot_run = self._view(region.base, region.slot_bytes, num_hot)[:, : region.hot_bytes]
                cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                if encode:
                    records = fmt.encode(hot_run[hot_index].view(-1, fmt.row_dim))
                    cold_run[cold_index] = records.view(count, -1)
                else:
                    rows = fmt.decode(cold_run[cold_index].view(-1, fmt.record_bytes))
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
