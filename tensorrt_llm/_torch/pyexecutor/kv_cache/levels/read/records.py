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
import triton  # pyrefly: ignore[missing-import]
import triton.language as tl

from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, prefer_pinned
from tensorrt_llm.logger import logger

#: Hot key bytes converted per launch group; bounds the transient GPU memory of a call.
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
_e2m1_tables: dict[torch.device, torch.Tensor] = {}


def _unit_scale(device: torch.device) -> torch.Tensor:
    scale = _unit_scales.get(device)
    if scale is None:
        scale = _unit_scales[device] = torch.ones(1, dtype=torch.float32, device=device)
    return scale


def _e2m1_table(device: torch.device) -> torch.Tensor:
    table = _e2m1_tables.get(device)
    if table is None:
        table = _e2m1_tables[device] = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    return table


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


@triton.jit
def _copy_regions_parallel_kernel(
    hot_bases_ptr,
    hot_slot_bytes_ptr,
    cold_offsets_ptr,
    region_bytes_ptr,
    cold_base_ptr,
    cold_page_bytes,
    cold_index_ptr,
    hot_index_ptr,
    ENCODE: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Copy all regions across all pages in parallel: grid = (num_pages, num_regions, cdiv(max_bytes, BLOCK_B))."""
    page_i = tl.program_id(0)
    reg_i = tl.program_id(1)
    tile_i = tl.program_id(2)

    nbytes = tl.load(region_bytes_ptr + reg_i)
    offs = tile_i * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < nbytes
    if tile_i * BLOCK_B < nbytes:
        hot_base = tl.load(hot_bases_ptr + reg_i)
        hot_slot_bytes = tl.load(hot_slot_bytes_ptr + reg_i)
        cold_off = tl.load(cold_offsets_ptr + reg_i)
        c_slot = tl.load(cold_index_ptr + page_i).to(tl.int64)
        h_slot = tl.load(hot_index_ptr + page_i).to(tl.int64)
        hot_ptr = (hot_base + h_slot * hot_slot_bytes).to(tl.pointer_type(tl.uint8))
        cold_ptr = cold_base_ptr + c_slot * cold_page_bytes + cold_off
        if ENCODE:
            tl.store(cold_ptr + offs, tl.load(hot_ptr + offs, mask=mask), mask=mask)
        else:
            tl.store(hot_ptr + offs, tl.load(cold_ptr + offs, mask=mask), mask=mask)


@triton.jit
def _find_region(reg_row_starts_ptr, num_regions, in_page_row):
    """Return (region_index, local_row) for an in-page record row via binary search."""
    lo = 0
    hi = num_regions
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(reg_row_starts_ptr + mid) <= in_page_row:
            lo = mid
        else:
            hi = mid
    return lo, in_page_row - tl.load(reg_row_starts_ptr + lo)


@triton.jit
def _gather_clean_bf16_regions_kernel(
    hot_bases_ptr,
    hot_slot_bytes_ptr,
    reg_row_starts_ptr,
    num_regions,
    hot_index_ptr,
    bf16_out_ptr,
    rows_per_page,
    NOPE_DIM_C: tl.constexpr,
    ROW_DIM_C: tl.constexpr,
):
    """Gather all record regions across pages, sanitize FP8 -0/NaN, and convert NoPE to contiguous BF16."""
    row_i = tl.program_id(0)
    page_i = row_i // rows_per_page
    in_page_row = row_i - page_i * rows_per_page

    reg_i, local_row = _find_region(reg_row_starts_ptr, num_regions, in_page_row)
    hot_base = tl.load(hot_bases_ptr + reg_i)
    hot_slot_bytes = tl.load(hot_slot_bytes_ptr + reg_i)
    h_slot = tl.load(hot_index_ptr + page_i).to(tl.int64)

    offs = tl.arange(0, NOPE_DIM_C)
    src_ptr = (hot_base + h_slot * hot_slot_bytes + local_row.to(tl.int64) * ROW_DIM_C).to(
        tl.pointer_type(tl.uint8)
    )
    raw_u8 = tl.load(src_ptr + offs)
    clean_u8 = tl.where((raw_u8 == 0x80) | ((raw_u8 & 0x7F) == 0x7F), tl.zeros_like(raw_u8), raw_u8)
    bf16_val = clean_u8.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    tl.store(bf16_out_ptr + row_i.to(tl.int64) * NOPE_DIM_C + offs, bf16_val)


@triton.jit
def _pack_records_to_cold_kernel(
    packed_ptr,
    scales_ptr,
    hot_bases_ptr,
    hot_slot_bytes_ptr,
    reg_cold_offsets_ptr,
    reg_row_starts_ptr,
    num_regions,
    cold_base_ptr,
    cold_index_ptr,
    hot_index_ptr,
    cold_page_bytes,
    rows_per_page,
    NOPE_DIM_C: tl.constexpr,
    ROPE_DIM_C: tl.constexpr,
    RECORD_BYTES_C: tl.constexpr,
    ROPE_OFFSET_C: tl.constexpr,
    SCALE_OFFSET_C: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
):
    """Fused post-fp4_quantize scatter-pack across all record regions directly into cold pages: masks zero-scale
    packed nibbles, copies raw FP8 RoPE straight from hot slots (when ROPE_DIM_C > 0), and writes swizzled or
    linear E4M3 scales in one parallel launch."""
    ROW_DIM_C: tl.constexpr = NOPE_DIM_C + ROPE_DIM_C
    PACKED_BYTES: tl.constexpr = NOPE_DIM_C // 2
    NUM_SCALES: tl.constexpr = NOPE_DIM_C // 16

    row_i = tl.program_id(0)
    page_i = row_i // rows_per_page
    in_page_row = row_i - page_i * rows_per_page

    reg_i, local_row = _find_region(reg_row_starts_ptr, num_regions, in_page_row)
    cold_reg_off = tl.load(reg_cold_offsets_ptr + reg_i)
    c_slot = tl.load(cold_index_ptr + page_i).to(tl.int64)
    dst_rec = (
        cold_base_ptr
        + c_slot * cold_page_bytes
        + cold_reg_off
        + local_row.to(tl.int64) * RECORD_BYTES_C
    )

    p_offs = tl.arange(0, PACKED_BYTES)
    s_offs = tl.arange(0, NUM_SCALES)
    scales = tl.load(scales_ptr + row_i.to(tl.int64) * NUM_SCALES + s_offs)
    p_scales = tl.reshape(tl.broadcast_to(scales[:, None], (NUM_SCALES, 8)), (PACKED_BYTES,))
    packed = tl.load(packed_ptr + row_i.to(tl.int64) * PACKED_BYTES + p_offs)
    packed = tl.where(p_scales == 0, packed & 0x88, packed)
    tl.store(dst_rec + p_offs, packed)

    if ROPE_DIM_C > 0:
        hot_base = tl.load(hot_bases_ptr + reg_i)
        hot_slot_bytes = tl.load(hot_slot_bytes_ptr + reg_i)
        h_slot = tl.load(hot_index_ptr + page_i).to(tl.int64)
        rope_src = (
            hot_base + h_slot * hot_slot_bytes + local_row.to(tl.int64) * ROW_DIM_C + NOPE_DIM_C
        ).to(tl.pointer_type(tl.uint8))
        r_offs = tl.arange(0, ROPE_DIM_C)
        tl.store(dst_rec + ROPE_OFFSET_C + r_offs, tl.load(rope_src + r_offs))

    if SWIZZLED_SCALES:
        dst_s_offs = SCALE_OFFSET_C + 8 * (s_offs & 3) + (s_offs >> 2)
    else:
        dst_s_offs = SCALE_OFFSET_C + s_offs
    tl.store(dst_rec + dst_s_offs, scales)


@triton.jit
def _zero_cold_tail_kernel(
    cold_base_ptr,
    cold_index_ptr,
    cold_page_bytes,
    used_bytes,
    tail_bytes,
    BLOCK_B: tl.constexpr,
):
    page_i = tl.program_id(0)
    tile_i = tl.program_id(1)
    offs = tile_i * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < tail_bytes
    c_slot = tl.load(cold_index_ptr + page_i).to(tl.int64)
    tl.store(
        cold_base_ptr + c_slot * cold_page_bytes + used_bytes + offs,
        tl.zeros((BLOCK_B,), dtype=tl.uint8),
        mask=mask,
    )


def decode_dsv4_records(record: torch.Tensor) -> torch.Tensor:
    """NVFP4 records ``[rows, 288]`` uint8 -> FP8 compressed rows ``[rows, 512]`` uint8: each product rounded to the
    nearest E4M3 value (ties to even), saturating at 448."""
    packed, scales = record[:, :DSV4_SCALE_OFFSET], record[:, DSV4_SCALE_OFFSET:]
    rows = packed.shape[0]
    e2m1 = _e2m1_table(packed.device)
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
            chunk_bytes = int(os.environ.get(CHUNK_MB_ENV, "64")) << 20
        self.chunk_bytes = max(int(chunk_bytes), 1)
        #: One state per codec created, newest last; a reader finds its manager's page layouts here.
        self.states: list = []
        self._views: dict[tuple[int, int], torch.Tensor] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}
        self._pinned_pool: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        self._region_descs: dict[tuple[int, torch.device], tuple] = {}

    def _upload_indices(
        self, cold_pages: np.ndarray, hot_slots: np.ndarray, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upload (cold_pages, hot_slots) asynchronously through an event-guarded pinned host buffer pool."""
        n = len(cold_pages)
        buf = None
        ev = None
        for i, (cand_buf, cand_ev) in enumerate(self._pinned_pool):
            if cand_buf.shape[1] >= n and cand_ev.query():
                buf, ev = cand_buf, cand_ev
                self._pinned_pool.pop(i)
                break
        if buf is None:
            buf = torch.empty((2, max(n, 256)), dtype=torch.int64, pin_memory=prefer_pinned())
            ev = torch.cuda.Event()
        view = buf[:, :n]
        view[0].copy_(torch.from_numpy(cold_pages))
        view[1].copy_(torch.from_numpy(hot_slots))
        dev = view.to(device, non_blocking=True)
        assert ev is not None
        ev.record(torch.cuda.current_stream(device))
        if len(self._pinned_pool) < 8:
            self._pinned_pool.append((buf, ev))
        else:
            candidates = [i for i, (_, e) in enumerate(self._pinned_pool) if e.query()] or range(
                len(self._pinned_pool)
            )
            smallest_i = min(candidates, key=lambda i: self._pinned_pool[i][0].shape[1])
            if buf.shape[1] > self._pinned_pool[smallest_i][0].shape[1]:
                self._pinned_pool[smallest_i] = (buf, ev)
        return dev[0], dev[1]

    def _copy_regions_parallel(
        self,
        regions: Sequence[object],
        cache_key: int,
        cold_u8: torch.Tensor,
        cold_page_bytes: int,
        cold_index: torch.Tensor,
        hot_index: torch.Tensor,
        encode: bool,
    ) -> None:
        if not regions:
            return
        device = cold_u8.device
        desc = self._region_descs.get((cache_key, device))
        if desc is None:
            hot_bases = torch.tensor([r.base for r in regions], dtype=torch.int64, device=device)
            hot_slots = torch.tensor(
                [r.slot_bytes for r in regions], dtype=torch.int64, device=device
            )
            cold_offs = torch.tensor(
                [r.cold_offset for r in regions], dtype=torch.int64, device=device
            )
            nbytes_list = [int(r.hot_bytes) for r in regions]
            reg_bytes = torch.tensor(nbytes_list, dtype=torch.int64, device=device)
            desc = (hot_bases, hot_slots, cold_offs, reg_bytes, max(nbytes_list))
            self._region_descs[(cache_key, device)] = desc
        hot_bases, hot_slots, cold_offs, reg_bytes, max_bytes = desc
        if max_bytes <= 0:
            return
        block_b = 1024
        grid = (int(cold_index.shape[0]), len(regions), triton.cdiv(max_bytes, block_b))
        _copy_regions_parallel_kernel[grid](
            hot_bases,
            hot_slots,
            cold_offs,
            reg_bytes,
            cold_u8,
            cold_page_bytes,
            cold_index,
            hot_index,
            ENCODE=encode,
            BLOCK_B=block_b,
            num_warps=4,
        )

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
        # Borrow the host pair array for this call; _upload_indices copies both columns to pinned
        # memory before _run returns.
        pairs = np.ctypeslib.as_array(
            (ctypes.c_int32 * (2 * num_pages)).from_address(page_indices)
        ).reshape(num_pages, 2)
        cold_pages, hot_slots = (pairs[:, 0], pairs[:, 1]) if encode else (pairs[:, 1], pairs[:, 0])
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

    def __init__(self, chunk_bytes: Optional[int] = None) -> None:
        super().__init__(chunk_bytes=chunk_bytes)
        self._record_descs: dict[tuple[int, torch.device], tuple] = {}

    def _record_region_desc(
        self, layout: RecordPageLayout, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        key = (id(layout), device)
        desc = self._record_descs.get(key)
        if desc is None:
            row_dim = layout.format.row_dim
            starts: list[int] = []
            cur = 0
            for region in layout.record_regions:
                starts.append(cur)
                cur += region.hot_bytes // row_dim
            hot_bases = torch.tensor(
                [r.base for r in layout.record_regions], dtype=torch.int64, device=device
            )
            hot_slots = torch.tensor(
                [r.slot_bytes for r in layout.record_regions], dtype=torch.int64, device=device
            )
            cold_offs = torch.tensor(
                [r.cold_offset for r in layout.record_regions], dtype=torch.int64, device=device
            )
            row_starts = torch.tensor(starts, dtype=torch.int32, device=device)
            desc = (hot_bases, hot_slots, cold_offs, row_starts, len(layout.record_regions), cur)
            self._record_descs[key] = desc
        return desc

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
        all_cold, all_hot = self._upload_indices(cold_pages, hot_slots, cold.device)
        rope_dim = fmt.row_dim - NOPE_DIM
        swizzled = fmt.name == "fp8rope"
        rope_offset = RECORD_ROPE_OFFSET if swizzled else DSV4_SCALE_OFFSET
        scale_offset = RECORD_SCALE_OFFSET if swizzled else DSV4_SCALE_OFFSET
        for start in range(0, len(cold_pages), chunk_pages):
            cold_index = all_cold[start : start + chunk_pages]
            hot_index = all_hot[start : start + chunk_pages]
            count = int(cold_index.shape[0])
            if encode and layout.record_regions:
                (
                    hot_bases,
                    hot_slots_t,
                    cold_offs,
                    row_starts,
                    num_regions,
                    rows_per_page,
                ) = self._record_region_desc(layout, cold.device)
                total_rows = count * rows_per_page
                bf16_nope = torch.empty(
                    (total_rows, NOPE_DIM), dtype=torch.bfloat16, device=cold.device
                )
                _gather_clean_bf16_regions_kernel[(total_rows,)](
                    hot_bases,
                    hot_slots_t,
                    row_starts,
                    num_regions,
                    hot_index,
                    bf16_nope,
                    rows_per_page,
                    NOPE_DIM_C=NOPE_DIM,
                    ROW_DIM_C=fmt.row_dim,
                    num_warps=4,
                )
                packed, scales = torch.ops.trtllm.fp4_quantize(
                    bf16_nope,
                    _unit_scale(cold.device),
                    16,
                    False,
                    False,
                )
                _pack_records_to_cold_kernel[(total_rows,)](
                    packed.view(torch.uint8),
                    scales.view(torch.uint8),
                    hot_bases,
                    hot_slots_t,
                    cold_offs,
                    row_starts,
                    num_regions,
                    cold,
                    cold_index,
                    hot_index,
                    layout.cold_page_bytes,
                    rows_per_page,
                    NOPE_DIM_C=NOPE_DIM,
                    ROPE_DIM_C=rope_dim,
                    RECORD_BYTES_C=fmt.record_bytes,
                    ROPE_OFFSET_C=rope_offset,
                    SCALE_OFFSET_C=scale_offset,
                    SWIZZLED_SCALES=swizzled,
                    num_warps=4,
                )
            elif not encode:
                for region in layout.record_regions:
                    hot_run = self._view(region.base, region.slot_bytes, num_hot)[
                        :, : region.hot_bytes
                    ]
                    cold_run = cold[:, region.cold_offset : region.cold_offset + region.cold_bytes]
                    rows = fmt.decode(cold_run[cold_index].view(-1, fmt.record_bytes))
                    hot_run[hot_index] = rows.view(count, -1)
            self._copy_regions_parallel(
                layout.other_regions,
                id(layout),
                cold,
                layout.cold_page_bytes,
                cold_index,
                hot_index,
                encode,
            )
            if encode and layout.used_bytes < layout.cold_page_bytes:
                tail_bytes = layout.cold_page_bytes - layout.used_bytes
                _zero_cold_tail_kernel[(count, triton.cdiv(tail_bytes, 1024))](
                    cold,
                    cold_index,
                    layout.cold_page_bytes,
                    layout.used_bytes,
                    tail_bytes,
                    BLOCK_B=1024,
                    num_warps=2,
                )
