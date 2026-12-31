# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrappers for NVFP4 paged index-key storage and scoring.

Each page of ``TPB`` tokens stores a structure-of-arrays layout inside one contiguous
``TPB * (D // 2 + D // 16)``-byte ``Role.INDEX_KEY`` buffer:
  - bytes ``[0, TPB * D // 2)``: packed E2M1 nibbles ``[TPB, D // 2]`` uint8 (even in low nibble)
  - bytes ``[TPB * D // 2, TPB * (D // 2 + D // 16))``: E4M3 scales ``[TPB, D // 16]`` uint8

``IndexScoresNvfp4`` executes the SM100/SM103/SM107 ``tcgen05.mma.kind::mxf4nvf4`` CuTe DSL kernel.
The kernel quantizes aligned BF16 query rows online to NVFP4 with unit global scale.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
    NVFP4_INDEX_KEY_DIMS,
    NVFP4_INDEX_KEY_TOKENS_PER_BLOCK,
)

from ...kernels.attention.index_nvfp4 import _index_key_store_nvfp4_kernel

_TCGEN05_SCORES_FN = None
_DEVICE_CAPS: dict[int, tuple[int, int]] = {}

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_SUPPORTED_SCORE_DIMS = NVFP4_INDEX_KEY_DIMS
_SUPPORTED_SCORE_TPB = NVFP4_INDEX_KEY_TOKENS_PER_BLOCK


def _device_capability(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAPS.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _DEVICE_CAPS[idx] = cap
    return cap


def compute_target_ctas(
    dim: int,
    tile_n: int,
    num_tiles: int,
    is_decode: bool | None = None,
    *,
    sm_count: int | None = None,
) -> int:
    """Return the target split-K CTA budget for paged NVFP4 index scoring.

    When ``sm_count`` is omitted, use the Blackwell op schedule. When ``sm_count`` is supplied,
    use the automatic Rubin wave schedule (which ignores ``is_decode``).
    """
    if sm_count is not None:
        if dim > 128:
            return 3 * sm_count
        if tile_n == 64:
            return (6 * sm_count) if num_tiles >= 32 else (4 * sm_count)
        if tile_n == 32:
            return (8 * sm_count) if num_tiles >= 32 else (6 * sm_count)
        if tile_n == 8:
            return 8 * sm_count
        if tile_n == 16:
            return (16 * sm_count) if num_tiles >= 64 else (8 * sm_count)
        return (6 * sm_count) if num_tiles >= 16 else (4 * sm_count)
    if dim > 128:
        return 444
    if is_decode is True:
        return 512 if num_tiles >= 16 else 592
    if is_decode is False:
        if tile_n == 64:
            return 592
        if tile_n == 16 and num_tiles >= 16:
            return 3840
        return 888 if num_tiles >= 16 else 592
    if tile_n == 64:
        return 592
    if tile_n == 8 and num_tiles >= 16:
        return 512
    if tile_n == 16 and num_tiles >= 16:
        return 3840
    return 888 if num_tiles >= 16 else 592


def compute_effective_splits(
    dim: int,
    tile_n: int,
    num_tiles: int,
    splits: int,
    is_decode: bool | None = None,
    *,
    sm_count: int | None = None,
    target_ctas_override: int | None = None,
) -> int:
    """Predict split-K parallelism for ``num_tiles`` row tiles (returns ``0`` when ``num_tiles <= 0``).

    Blackwell op calls (``sm_count=None`` and ``target_ctas_override=None``) use floor division
    so ``num_tiles * eff_splits`` never exceeds ``target_ctas``. Automatic Rubin tuning
    (``sm_count`` supplied, ignoring ``is_decode``) and explicit ``target_ctas_override`` budgets
    use ceiling division, so ``target_ctas`` acts as a soft target rather than a hard cap.
    """
    if num_tiles <= 0:
        return 0
    if target_ctas_override is not None:
        target_ctas = int(target_ctas_override)
        max_splits = max(1, (target_ctas + num_tiles - 1) // num_tiles)
    elif sm_count is not None:
        target_ctas = compute_target_ctas(dim, tile_n, num_tiles, sm_count=sm_count)
        max_splits = max(1, (target_ctas + num_tiles - 1) // num_tiles)
    else:
        target_ctas = compute_target_ctas(dim, tile_n, num_tiles, is_decode=is_decode)
        max_splits = max(1, target_ctas // num_tiles)
    return max(1, min(int(splits), max_splits))


def _tcgen05_scores_fn():
    global _TCGEN05_SCORES_FN
    if _TCGEN05_SCORES_FN is None:
        from ...kernels.attention.index_nvfp4_tcgen05 import index_scores_nvfp4_tcgen05

        _TCGEN05_SCORES_FN = index_scores_nvfp4_tcgen05
    return _TCGEN05_SCORES_FN


def _quantize_nvfp4_rows_ref(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2-D rows to per-16 E2M1 codes and E4M3 scales."""
    n, d = rows.shape
    groups = d // 16
    x = rows.float().view(n, groups, 16)
    block_max = x.abs().amax(dim=-1)
    sf_f32 = torch.clamp(block_max / 6.0, max=448.0)
    sf_e4m3 = sf_f32.to(torch.float8_e4m3fn)
    sf_rounded = sf_e4m3.float()
    inv_sf = torch.where(sf_rounded > 0.0, 1.0 / sf_rounded, torch.zeros_like(sf_rounded))
    scaled = x * inv_sf.unsqueeze(-1)
    mag = scaled.abs()
    sign = torch.signbit(scaled).to(torch.uint8) << 3
    levels = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=rows.device)
    # Tie-to-even rounding to nearest E2M1 magnitude code (0..7).
    diffs = (mag.unsqueeze(-1) - levels).abs()
    min_diff = diffs.amin(dim=-1, keepdim=True)
    is_min = diffs == min_diff
    # Break exact midpoints toward even code index (0, 2, 4, 6).
    even_bonus = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32, device=rows.device)
    score = (~is_min).to(torch.int32) * 4 + even_bonus
    code = score.argmin(dim=-1).to(torch.uint8) | sign
    code = code.view(n, d // 2, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).contiguous()
    sf_u8 = sf_e4m3.view(torch.uint8).contiguous()
    return packed, sf_u8


def _dequantize_nvfp4_codes(packed: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1 nibbles and E4M3 scale bytes to float32."""
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lut = torch.cat([lut, -lut])
    codes = packed.long()
    vals = torch.stack([lut[codes & 0xF], lut[codes >> 4]], dim=-1).flatten(-2)
    sf = sf_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _dequantize_nvfp4_page_tokens(
    cache: torch.Tensor, slots: torch.Tensor, within: torch.Tensor, d: int
) -> torch.Tensor:
    """Dequantize ``(slots[i], within[i])`` tokens from SoA NVFP4 index-key pages to float32."""
    tpb = cache.shape[1]
    half = d // 2
    groups = d // 16
    flat = cache.reshape(cache.shape[0], tpb * (half + groups))
    packed = torch.stack(
        [
            flat[int(s), int(w) * half : (int(w) + 1) * half]
            for s, w in zip(slots.tolist(), within.tolist())
        ]
    )
    sf_base = tpb * half
    sf_u8 = torch.stack(
        [
            flat[int(s), sf_base + int(w) * groups : sf_base + (int(w) + 1) * groups]
            for s, w in zip(slots.tolist(), within.tolist())
        ]
    )
    return _dequantize_nvfp4_codes(packed, sf_u8)


def _validate_key_store(
    keys: torch.Tensor,
    cache: torch.Tensor,
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_pos: torch.Tensor,
) -> None:
    assert keys.ndim == 2 and keys.stride(1) == 1
    assert keys.dtype in (torch.bfloat16, torch.float16)
    d = keys.shape[1]
    assert d >= 16 and (d & (d - 1)) == 0, (
        f"IndexKeyStoreNvfp4 head dimension must be a power of two >= 16, got {d}"
    )
    bpt = d // 2 + d // 16
    assert (
        cache.ndim == 4
        and cache.dtype == torch.uint8
        and cache.shape[2] == 1
        and cache.shape[3] == bpt
        and cache.stride(1) == bpt
        and cache.stride(3) == 1
    ), f"IndexKeyStoreNvfp4 invalid cache shape/stride: {cache.shape}, {cache.stride()}"
    tpb = cache.shape[1]
    assert tpb >= 16 and (tpb & (tpb - 1)) == 0, (
        f"IndexKeyStoreNvfp4 page width must be a power of two >= 16, got {tpb}"
    )
    assert k_offsets.ndim == 2 and k_offsets.dtype == torch.int32 and k_offsets.stride(1) == 1
    for name, vec in (("row_req", row_req), ("row_pos", row_pos)):
        assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1, (
            f"IndexKeyStoreNvfp4 requires 1-D unit-stride int32 {name}, "
            f"got shape={vec.shape}, stride={vec.stride()}, dtype={vec.dtype}"
        )
    assert row_req.numel() == keys.shape[0] == row_pos.numel()
    assert slot_scale > 0


def _validate_index_scores(
    q: torch.Tensor,
    cache: torch.Tensor,
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    logits: torch.Tensor,
    splits: int,
    block_m: int,
    *,
    check_device_values: bool = False,
) -> None:
    assert q.ndim == 2 and q.dtype == torch.bfloat16 and q.stride(1) == 1, (
        f"IndexScoresNvfp4 requires 2-D row-contiguous bfloat16 q, "
        f"got shape={q.shape}, stride={q.stride()}, dtype={q.dtype}"
    )
    assert q.stride(0) % 8 == 0 and q.data_ptr() % 16 == 0, (
        f"IndexScoresNvfp4 requires 16-byte aligned q pointer and row stride, "
        f"got ptr={q.data_ptr()}, stride={q.stride()}"
    )
    d = q.shape[1]
    assert d in _SUPPORTED_SCORE_DIMS, (
        f"IndexScoresNvfp4 head dimension must be in {_SUPPORTED_SCORE_DIMS}, got {d}"
    )
    bpt = d // 2 + d // 16
    assert (
        cache.ndim == 4
        and cache.dtype == torch.uint8
        and cache.shape[2] == 1
        and cache.shape[3] == bpt
        and cache.stride(1) == bpt
        and cache.stride(3) == 1
        and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0
    ), f"IndexScoresNvfp4 invalid cache shape/stride/alignment: {cache.shape}, {cache.stride()}"
    tpb = cache.shape[1]
    assert tpb in _SUPPORTED_SCORE_TPB, (
        f"IndexScoresNvfp4 page width must be in {_SUPPORTED_SCORE_TPB}, got {tpb}"
    )
    assert k_offsets.ndim == 2 and k_offsets.dtype == torch.int32 and k_offsets.stride(1) == 1
    for name, vec in (
        ("row_req", row_req),
        ("row_len", row_len),
        ("tile_row0", tile_row0),
        ("tile_rows", tile_rows),
    ):
        assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1, (
            f"IndexScoresNvfp4 requires 1-D unit-stride int32 {name}, "
            f"got shape={vec.shape}, stride={vec.stride()}, dtype={vec.dtype}"
        )
    assert row_req.numel() == q.shape[0] == row_len.numel()
    assert tile_row0.numel() == tile_rows.numel()
    assert (
        logits.ndim == 2
        and logits.dtype in (torch.float16, torch.float32)
        and logits.stride(1) == 1
        and logits.shape[0] == q.shape[0]
    ), f"IndexScoresNvfp4 requires float16/float32 row-contiguous logits, got {logits.dtype}"
    assert slot_scale > 0 and splits >= 1 and 1 <= block_m <= 64, (
        f"IndexScoresNvfp4 requires slot_scale > 0, splits >= 1, and 1 <= block_m <= 64, "
        f"got slot_scale={slot_scale}, splits={splits}, block_m={block_m}"
    )
    if check_device_values and tile_rows.numel() > 0:
        t_row0 = tile_row0.tolist()
        t_rows = tile_rows.tolist()
        min_tile_rows = min(t_rows)
        max_tile_rows = max(t_rows)
        assert min_tile_rows >= 1, f"IndexScoresNvfp4 tile_rows min {min_tile_rows} must be >= 1"
        assert max_tile_rows <= block_m, (
            f"IndexScoresNvfp4 tile_rows max {max_tile_rows} exceeds block_m={block_m}"
        )
        n_rows = q.shape[0]
        req_list = row_req.tolist()
        len_list = row_len.tolist()
        max_row_len = max(len_list)
        assert min(len_list) >= 0, f"IndexScoresNvfp4 row_len must be >= 0, got {min(len_list)}"
        assert max_row_len <= logits.shape[1], (
            f"IndexScoresNvfp4 max row_len {max_row_len} exceeds logits width {logits.shape[1]}"
        )
        for t, (r0, nr) in enumerate(zip(t_row0, t_rows)):
            assert 0 <= r0 and r0 + nr <= n_rows, (
                f"IndexScoresNvfp4 tile {t} rows [{r0}, {r0 + nr}) out of bounds for {n_rows} rows"
            )
            tile_reqs = req_list[r0 : r0 + nr]
            assert all(req == tile_reqs[0] for req in tile_reqs), (
                f"IndexScoresNvfp4 tile {t} mixes multiple requests in row_req: {tile_reqs}"
            )
            tile_lens = len_list[r0 : r0 + nr]
            assert all(a <= b for a, b in zip(tile_lens, tile_lens[1:])), (
                f"IndexScoresNvfp4 tile {t} requires non-decreasing row_len, got {tile_lens}"
            )


class IndexKeyStoreNvfp4(OpWrapper):
    """Quantize BF16/FP16 indexer keys to NVFP4 and store them into SoA paged cache slots.

    Each cache page stores ``[TPB, D // 2]`` packed E2M1 bytes followed by ``[TPB, D // 16]``
    E4M3 scale bytes inside a single ``[num_slots, TPB, 1, D // 2 + D // 16]`` uint8 buffer.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows, 32-token pages, d=128",
            spec=dict(tpb=32, d=128, rows=(1, 1, 1, 1), past=(5, 40, 97, 300), slot_scale=3),
        ),
        Cell(
            why="short chunks, 64-token pages, d=64",
            spec=dict(tpb=64, d=64, rows=(3, 3, 3), past=(61, 128, 250), slot_scale=2),
        ),
        Cell(
            why="prefill chunks, 128-token pages, d=256",
            spec=dict(tpb=128, d=256, rows=(140, 33), past=(0, 120), slot_scale=1),
        ),
    )

    def __call__(
        self,
        keys: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> None:
        """Quantize ``keys`` rows and write them to their paged NVFP4 cache slots.

        Args:
            keys: ``[N, D]`` BF16 or FP16 indexer key vectors with unit last stride.
            cache: ``[num_slots, TPB, 1, D // 2 + D // 16]`` uint8 SoA page pool.
            k_offsets: ``[num_reqs, max_pages]`` int32 page offset table.
            slot_scale: Positive integer divisor mapping page offsets to slot indices.
            row_req: ``[N]`` int32 request indices.
            row_pos: ``[N]`` int32 token positions within each request.
        """
        _validate_key_store(keys, cache, k_offsets, slot_scale, row_req, row_pos)
        n, d = keys.shape
        if n == 0:
            return
        _index_key_store_nvfp4_kernel[(n,)](
            keys,
            keys.stride(0),
            cache,
            cache.stride(0),
            k_offsets,
            k_offsets.stride(0),
            row_req,
            row_pos,
            slot_scale,
            TPB=cache.shape[1],
            D=d,
        )

    def reference(
        self,
        keys: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Return a fresh copy of ``cache`` with quantized keys without mutating inputs."""
        out = cache.clone()
        n, d = keys.shape
        if n == 0:
            return out
        tpb = cache.shape[1]
        half = d // 2
        groups = d // 16
        packed, sf_u8 = _quantize_nvfp4_rows_ref(keys)
        flat = out.view(out.shape[0], tpb * (half + groups))
        for r, (b, pos) in enumerate(zip(row_req.tolist(), row_pos.tolist())):
            slot = int(k_offsets[b, pos // tpb]) // slot_scale
            tok = pos % tpb
            flat[slot, tok * half : (tok + 1) * half] = packed[r]
            flat[slot, tpb * half + tok * groups : tpb * half + (tok + 1) * groups] = sf_u8[r]
        return out

    def is_valid(
        self,
        keys: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> None:
        _validate_key_store(keys, cache, k_offsets, slot_scale, row_req, row_pos)


class IndexScoresNvfp4(OpWrapper):
    """Score causal NVFP4 index keys against BF16 query rows via SM100/SM103/SM107 tcgen05.

    Each tile ``(tile_row0[t], tile_rows[t])`` groups 1 to ``block_m`` consecutive rows from
    one request with non-decreasing ``row_len``. Each cache page uses the single-view SoA byte
    layout written by ``IndexKeyStoreNvfp4``: packed E2M1 nibbles followed by E4M3 scales.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode d=128 tpb=32 fp16 logits (is_decode=True)",
            spec=dict(
                tpb=32,
                d=128,
                rows=(1, 1, 1),
                past=(5, 130, 310),
                splits=4,
                block_m=16,
                logits_dtype=torch.float16,
                is_decode=True,
            ),
        ),
        Cell(
            why="decode d=64 tpb=64 fp32 logits (4B scale alignment)",
            spec=dict(
                tpb=64,
                d=64,
                rows=(3, 3),
                past=(61, 195),
                splits=2,
                block_m=8,
                logits_dtype=torch.float32,
                is_decode=True,
            ),
        ),
        Cell(
            why="prefill d=256 tpb=128 fp32 logits (is_decode=False)",
            spec=dict(
                tpb=128,
                d=256,
                rows=(32, 18),
                past=(0, 140),
                splits=2,
                block_m=16,
                logits_dtype=torch.float32,
                is_decode=False,
            ),
        ),
        Cell(
            why="long-context single-split ring reuse (8 steps, multi-wrap phase flip)",
            spec=dict(
                tpb=32,
                d=128,
                rows=(4,),
                past=(1000,),
                splits=1,
                block_m=16,
                logits_dtype=torch.float16,
                is_decode=True,
            ),
        ),
        Cell(
            why="multi-row d=128 tpb=32 tile_n=32 fp16 logits",
            spec=dict(
                tpb=32,
                d=128,
                rows=(32,),
                past=(130,),
                splits=2,
                block_m=32,
                logits_dtype=torch.float16,
                is_decode=False,
            ),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        is_decode: bool | None = None,
    ) -> torch.Tensor:
        """Compute causal NVFP4 index-key dot products into ``logits`` on SM100/SM103/SM107.

        Args:
            q: ``[N, D]`` 16-byte aligned BF16 query rows with ``D in (64, 128, 256)``.
            cache: ``[num_slots, TPB, 1, D // 2 + D // 16]`` uint8 SoA NVFP4 page pool.
            k_offsets: ``[num_reqs, max_pages]`` int32 page offset table.
            slot_scale: Positive integer divisor mapping page offsets to slot indices.
            row_req: ``[N]`` int32 request indices.
            row_len: ``[N]`` int32 causal lengths (non-decreasing within each tile).
            tile_row0: ``[T]`` int32 starting row index of each tile.
            tile_rows: ``[T]`` int32 row count of each tile (``1 <= tile_rows[t] <= block_m``).
            logits: ``[N, W]`` FP16 or FP32 output buffer with ``W >= max(row_len)``.
            splits: Requested split-K factor (clamped to the CTA concurrency cap).
            block_m: Tile row bound in ``[1, 64]`` selecting ``tile_n in (8, 16, 32, 64)``.
            is_decode: Optional decode flag for CTA concurrency capping.
        """
        _validate_index_scores(
            q,
            cache,
            k_offsets,
            slot_scale,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            splits,
            block_m,
        )
        assert q.is_cuda and _device_capability(q.device) in ((10, 0), (10, 3), (10, 7)), (
            "IndexScoresNvfp4 requires a Blackwell SM100/SM103/SM107 CUDA device"
        )
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return logits
        d = q.shape[1]
        tile_n = 8 if block_m <= 8 else (16 if block_m <= 16 else (32 if block_m <= 32 else 64))
        sm_cnt = (
            torch.cuda.get_device_properties(q.device).multi_processor_count
            if _device_capability(q.device) == (10, 7)
            else None
        )
        eff_splits = compute_effective_splits(
            d, tile_n, num_tiles, splits, is_decode=is_decode, sm_count=sm_cnt
        )
        return _tcgen05_scores_fn()(
            q,
            cache,
            k_offsets,
            slot_scale,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            eff_splits,
            tile_n=tile_n,
        )

    def reference(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        is_decode: bool | None = None,
    ) -> torch.Tensor:
        """Return causal scores over NVFP4-quantized queries and keys without mutating ``logits``."""
        del tile_row0, tile_rows, splits, block_m, is_decode
        out = logits.clone()
        tpb = cache.shape[1]
        d = q.shape[1]
        q_packed, q_sf = _quantize_nvfp4_rows_ref(q)
        q_f32 = _dequantize_nvfp4_codes(q_packed, q_sf)
        for r, (b, n) in enumerate(zip(row_req.tolist(), row_len.tolist())):
            if n <= 0:
                continue
            pos = torch.arange(n, device=q.device)
            slots = k_offsets[b, pos // tpb].long() // slot_scale
            keys = _dequantize_nvfp4_page_tokens(cache, slots, pos % tpb, d)
            scores = keys @ q_f32[r]
            out[r, :n] = scores.to(out.dtype)
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        is_decode: bool | None = None,
    ) -> None:
        del is_decode
        _validate_index_scores(
            q,
            cache,
            k_offsets,
            slot_scale,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            splits,
            block_m,
            check_device_values=True,
        )


index_key_store_nvfp4 = IndexKeyStoreNvfp4()
index_scores_nvfp4 = IndexScoresNvfp4()

__all__ = [
    "IndexKeyStoreNvfp4",
    "IndexScoresNvfp4",
    "compute_effective_splits",
    "compute_target_ctas",
    "index_key_store_nvfp4",
    "index_scores_nvfp4",
]
