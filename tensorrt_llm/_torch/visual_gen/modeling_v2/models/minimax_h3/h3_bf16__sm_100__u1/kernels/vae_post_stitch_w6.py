# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Fused Triton kernels for Video VAE tiling, unpatchify, boundary norms, stitch, and pixel post.

Includes:
  1. ``h3_vae_unpatchify_stitch_2d_triton``: Fuses unpatchify permute and 2D spatial tile
     stitching directly from raw ``proj_out`` into ``[1, C_out, F*pt, H_out, W_out]``.
  2. ``h3_vae_stitch_2d_triton``: Single-launch 2D spatial tile stitcher on 5D tiles.
  3. ``h3_vae_stitch_temporal_clips_triton``, ``h3_vae_stitch_temporal_triton``, and
     ``h3_vae_stitch_temporal_to_uint8_triton``: Single-launch temporal overlap stitchers.
  4. ``h3_vae_norm_out_fp16_triton``: Fused token-sliced ``norm_out`` directly to FP16.
  5. ``h3_vae_append_tokens_norm_triton``: Fused token concat + FP32 residual init + Block-0 RMSNorm.
  6. ``h3_vae_gather_latent_tiles_triton``: Single-launch 5D latent spatial tile gather.
  7. ``apply_vae_pixel_to_uint8``: Bit-exact ``[B, 3, T, H, W] -> [B, T, H, W, 3] uint8``
     conversion with 4-pixel-packed ``int32`` vectorized stores.
"""

import struct
from typing import Optional, Sequence, Union

import torch

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tldevice = None  # type: ignore[assignment]

_DEFAULT_PIXEL_BLOCK_GROUPS = 256  # 256 * 4 = 1024 pixels/program -> 3072 B contiguous writes
_DEFAULT_PIXEL_BLOCK_PIXELS = 1024
_DEFAULT_PIXEL_NUM_WARPS = 8


# =============================================================================
# 1. Pure-Python 1D Overlap LUT Geometry (shared by CPU tests & Triton kernels)
# =============================================================================


def _compute_blend_ramp(overlap: int, blend_mode: str = "arange_div") -> list[float]:
    """Compute linear blend weights w in [0, 1] for overlap indices 0..overlap-1.

    Matches Diffusers overlap blending conventions:
      - ``"arange_div"`` (default; matches ``arange + div`` observed in c14b nsys trace):
        ``w[i] = i / overlap`` (0, 1/ov, ..., (ov-1)/ov).
      - ``"linspace"``: ``w[i] = i / max(1, overlap - 1)`` (0 .. 1 inclusive).
      - ``"half_offset"``: ``w[i] = (i + 0.5) / overlap``.
    """
    if overlap <= 0:
        return []
    if blend_mode == "arange_div":
        return [float(i) / float(overlap) for i in range(overlap)]
    if blend_mode == "linspace":
        if overlap == 1:
            return [0.5]
        return [float(i) / float(overlap - 1) for i in range(overlap)]
    if blend_mode == "half_offset":
        return [(float(i) + 0.5) / float(overlap) for i in range(overlap)]
    raise ValueError(f"Unknown blend_mode={blend_mode!r}")


def build_1d_stitch_lut(
    tile_lengths: Sequence[int],
    overlaps: Sequence[int],
    blend_mode: str = "arange_div",
) -> tuple[int, list[int], list[int], list[int], list[int], list[float]]:
    """Build exact per-pixel 1D stitching LUT for ``N`` adjacent tiles with ``N-1`` overlaps.

    For each output coordinate ``p in [0, total_len)``, returns:
      - ``tile0[p]``, ``local0[p]``: primary (left/top) tile index and local offset.
      - ``tile1[p]``, ``local1[p]``: secondary (right/bottom) tile index (`-1` if unblended)
        and local offset (`0` if unblended).
      - ``weight[p]``: blend weight for ``tile1`` (`0.0` if unblended), so
        ``out[p] = src[tile0[p], local0[p]] * (1 - w) + src[tile1[p], local1[p]] * w``.

    Requires each overlap ``ov_i`` not to overlap the next boundary (i.e. ``ov_{i-1} + ov_i <= L_i``),
    which holds for every valid VAE tiling configuration (`overlap < tile_size / 2`).
    """
    n = len(tile_lengths)
    if n == 0:
        raise ValueError("tile_lengths must be non-empty")
    if len(overlaps) != max(0, n - 1):
        raise ValueError(f"Expected {max(0, n - 1)} overlaps for {n} tiles, got {len(overlaps)}")

    for i, length in enumerate(tile_lengths):
        if length <= 0:
            raise ValueError(f"tile_lengths[{i}] must be > 0, got {length}")
        prev_ov = overlaps[i - 1] if i > 0 else 0
        next_ov = overlaps[i] if i < n - 1 else 0
        if prev_ov < 0 or next_ov < 0:
            raise ValueError("overlaps must be non-negative")
        if prev_ov + next_ov > length:
            raise ValueError(
                f"Triple overlap at tile {i}: prev_ov={prev_ov} + next_ov={next_ov} > len={length}"
            )

    tile0: list[int] = []
    local0: list[int] = []
    tile1: list[int] = []
    local1: list[int] = []
    weight: list[float] = []

    for i in range(n):
        length = int(tile_lengths[i])
        prev_ov = int(overlaps[i - 1]) if i > 0 else 0
        next_ov = int(overlaps[i]) if i < n - 1 else 0

        # Non-overlapping interior of tile i: local offsets [prev_ov, length - next_ov)
        for loc in range(prev_ov, length - next_ov):
            tile0.append(i)
            local0.append(loc)
            tile1.append(-1)
            local1.append(0)
            weight.append(0.0)

        # Overlap seam between tile i (tail [length - next_ov, length)) and tile i+1 (head [0, next_ov))
        if next_ov > 0:
            ramp = _compute_blend_ramp(next_ov, blend_mode=blend_mode)
            for k in range(next_ov):
                tile0.append(i)
                local0.append(length - next_ov + k)
                tile1.append(i + 1)
                local1.append(k)
                weight.append(ramp[k])

    total_len = len(tile0)
    expected_len = sum(int(x) for x in tile_lengths) - sum(int(x) for x in overlaps)
    assert total_len == expected_len, f"LUT len mismatch: {total_len} != {expected_len}"
    return total_len, tile0, local0, tile1, local1, weight


# GPU LUT cache keyed by (device_index, tuple(lengths), tuple(overlaps), blend_mode)
_GPU_LUT_CACHE: dict[
    tuple[int, tuple[int, ...], tuple[int, ...], str],
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def get_gpu_1d_stitch_lut(
    device: torch.device,
    tile_lengths: Sequence[int],
    overlaps: Sequence[int],
    blend_mode: str = "arange_div",
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = (
        device.index
        if device.index is not None
        else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    key = (
        dev_idx,
        tuple(int(x) for x in tile_lengths),
        tuple(int(x) for x in overlaps),
        blend_mode,
    )
    entry = _GPU_LUT_CACHE.get(key)
    if entry is None:
        total_len, t0, l0, t1, l1, w = build_1d_stitch_lut(
            tile_lengths, overlaps, blend_mode=blend_mode
        )
        entry = (
            total_len,
            torch.tensor(t0, dtype=torch.int32, device=device),
            torch.tensor(l0, dtype=torch.int32, device=device),
            torch.tensor(t1, dtype=torch.int32, device=device),
            torch.tensor(l1, dtype=torch.int32, device=device),
            torch.tensor(w, dtype=torch.float32, device=device),
        )
        if len(_GPU_LUT_CACHE) >= 64:
            _GPU_LUT_CACHE.clear()
        _GPU_LUT_CACHE[key] = entry
    return entry


# =============================================================================
# 2. Pure-PyTorch Reference Implementations (for exact parity & blend detection)
# =============================================================================


def blend_1d_reference(
    a: torch.Tensor,
    b: torch.Tensor,
    overlap: int,
    dim: int,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Reference Diffusers-equivalent 1D linear overlap blend along ``dim``."""
    if overlap <= 0:
        return torch.cat([a, b], dim=dim)
    ramp = torch.tensor(
        _compute_blend_ramp(overlap, blend_mode), dtype=torch.float32, device=a.device
    )
    shape = [1] * a.ndim
    shape[dim] = overlap
    w = ramp.view(*shape)
    a_pre = a.narrow(dim, 0, a.shape[dim] - overlap)
    a_ov = a.narrow(dim, a.shape[dim] - overlap, overlap).float()
    b_ov = b.narrow(dim, 0, overlap).float()
    b_post = b.narrow(dim, overlap, b.shape[dim] - overlap)
    blended = (a_ov * (1.0 - w) + b_ov * w).to(a.dtype)
    return torch.cat([a_pre, blended, b_post], dim=dim)


def _blend_raw_neighbor_reference(
    a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int, blend_mode: str = "arange_div"
) -> torch.Tensor:
    """Installed Diffusers blend: replace b's prefix, preserving b.dtype rounding."""
    overlap = min(a.shape[dim], b.shape[dim], overlap)
    shape = [1] * a.ndim
    shape[dim] = overlap
    if blend_mode == "arange_div":
        positions = torch.arange(overlap, device=b.device, dtype=b.dtype)
        weight_a = (1 - positions / overlap).view(shape)
        weight_b = (positions / overlap).view(shape)
    else:
        weights = torch.tensor(
            _compute_blend_ramp(overlap, blend_mode), device=b.device, dtype=b.dtype
        )
        weight_a = (1 - weights).view(shape)
        weight_b = weights.view(shape)
    a_tail = a.narrow(dim, a.shape[dim] - overlap, overlap)
    b_head = b.narrow(dim, 0, overlap)
    blended = a_tail * weight_a + b_head * weight_b
    if overlap == b.shape[dim]:
        return blended
    return torch.cat((blended, b.narrow(dim, overlap, b.shape[dim] - overlap)), dim=dim)


def _has_overlapping_spatial_seams(lengths: Sequence[int], overlaps: Sequence[int]) -> bool:
    """The two-neighbor LUT cannot represent a tile whose incoming/outgoing seams overlap."""
    if len(overlaps) != max(0, len(lengths) - 1):
        return False  # Leave malformed metadata to the existing LUT validator.
    return any(
        (overlaps[i - 1] if i else 0) + (overlaps[i] if i + 1 < len(lengths) else 0) > length
        for i, length in enumerate(lengths)
    )


def stitch_2d_reference(
    rows: list[list[torch.Tensor]],
    y_overlaps: Sequence[int],
    x_overlaps: Sequence[int],
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Installed spatial order: raw upper neighbor, then raw left neighbor, then crop."""
    stitched_rows: list[torch.Tensor] = []
    for i, row in enumerate(rows):
        stitched_tiles: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if i:
                tile = _blend_raw_neighbor_reference(
                    rows[i - 1][j], tile, int(y_overlaps[i - 1]), -2, blend_mode
                )
            if j:
                tile = _blend_raw_neighbor_reference(
                    row[j - 1], tile, int(x_overlaps[j - 1]), -1, blend_mode
                )
            if i + 1 < len(rows):
                tile = tile[..., : -int(y_overlaps[i]), :]
            if j + 1 < len(row):
                tile = tile[..., :, : -int(x_overlaps[j])]
            stitched_tiles.append(tile)
        stitched_rows.append(torch.cat(stitched_tiles, dim=-1))
    return torch.cat(stitched_rows, dim=-2)


def stitch_temporal_reference(
    chunks: Sequence[torch.Tensor],
    t_overlaps: Sequence[int],
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Reference Diffusers temporal stitching along dim=2 (T in [B, C, T, H, W])."""
    out = chunks[0]
    for idx in range(1, len(chunks)):
        out = blend_1d_reference(
            out, chunks[idx], int(t_overlaps[idx - 1]), dim=2, blend_mode=blend_mode
        )
    return out


def pixel_to_uint8_reference(video_bcthw: torch.Tensor) -> torch.Tensor:
    """Exact Video VAE postprocess reference: [B, C, T, H, W] -> [B, T, H, W, C] uint8."""
    v = (video_bcthw.float() * 0.5 + 0.5).clamp_(0.0, 1.0)
    return (v * 255.0).round().to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()


def detect_blend_mode(vae_obj, device: Union[torch.device, str] = "cpu") -> str:
    """Auto-detect exact blend ramp used by a loaded Diffusers ``AutoencoderKLMiniMaxH3``."""
    stitch_fn = getattr(vae_obj, "_stitch_tiles", None)
    if stitch_fn is None:
        return "arange_div"
    t0 = torch.zeros((1, 1, 1, 4, 8), dtype=torch.float32, device=device)
    t1 = torch.ones((1, 1, 1, 4, 8), dtype=torch.float32, device=device)
    ref = stitch_fn([[t0, t1]], [], [4])
    best_mode = "arange_div"
    best_err = float("inf")
    for mode in ("arange_div", "linspace", "half_offset"):
        cand = stitch_2d_reference([[t0, t1]], [], [4], blend_mode=mode)
        err = (cand - ref).abs().max().item()
        if err < best_err:
            best_err = err
            best_mode = mode
    return best_mode


# =============================================================================
# 3. Triton Post-Stitch Kernels
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _blend_raw_neighbor_value(a, b, weight, DTYPE: tl.constexpr):
        # Diffusers uses input-dtype division, subtraction, two multiplies and addition.
        # Round each FP16 operation rather than replacing the chain with FP32/FMA blending.
        weight_b = weight.to(DTYPE).to(tl.float32)
        weight_a = (1.0 - weight_b).to(DTYPE).to(tl.float32)
        left = (a * weight_a).to(DTYPE).to(tl.float32)
        right = (b * weight_b).to(DTYPE).to(tl.float32)
        return (left + right).to(DTYPE).to(tl.float32)

    @triton.jit
    def _vae_stitch_2d_kernel(
        tiles_ptr,  # [B * N_tiles, C, T, H_t, W_t] contiguous (B=1 -> [N_tiles, C, T, H_t, W_t])
        out_ptr,  # [B, C, T, H_out, W_out] contiguous
        yt0_ptr,
        yl0_ptr,
        yt1_ptr,
        yl1_ptr,
        yw_ptr,
        xt0_ptr,
        xl0_ptr,
        xt1_ptr,
        xl1_ptr,
        xw_ptr,
        N_ROWS: tl.constexpr,
        N_COLS: tl.constexpr,
        B_SIZE,
        C: tl.constexpr,
        T: tl.constexpr,
        H_T: tl.constexpr,
        W_T: tl.constexpr,
        H_OUT,
        W_OUT,
        BLOCK_X: tl.constexpr,
    ):
        pid_x = tl.program_id(0)
        y = tl.program_id(1)
        bct = tl.program_id(2)

        ct = C * T
        b = bct // ct
        ct_rem = bct - b * ct

        # Scalar Y LUT lookup (uniform across all threads in block!)
        yt0 = tl.load(yt0_ptr + y)
        yl0 = tl.load(yl0_ptr + y)
        yt1 = tl.load(yt1_ptr + y)
        yl1 = tl.load(yl1_ptr + y)
        wy = tl.load(yw_ptr + y)

        x_offs = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
        x_mask = x_offs < W_OUT

        xt0 = tl.load(xt0_ptr + x_offs, mask=x_mask, other=0)
        xl0 = tl.load(xl0_ptr + x_offs, mask=x_mask, other=0)
        xt1 = tl.load(xt1_ptr + x_offs, mask=x_mask, other=-1)
        xl1 = tl.load(xl1_ptr + x_offs, mask=x_mask, other=0)
        wx = tl.load(xw_ptr + x_offs, mask=x_mask, other=0.0)

        tile_stride = tl.cast(ct * H_T * W_T, tl.int64)
        ct_off = tl.cast(ct_rem * H_T * W_T, tl.int64)

        # Input order matches torch.cat(tiles, dim=0): [N_tiles, B, C, T, H_t, W_t]
        t_tl = (yt0 * N_COLS + xt0) * B_SIZE + b
        idx_tl = tl.cast(t_tl, tl.int64) * tile_stride + ct_off + tl.cast(yl0 * W_T + xl0, tl.int64)
        val0 = tl.load(tiles_ptr + idx_tl, mask=x_mask, other=0.0).to(tl.float32)

        has_x1 = x_mask & (xt1 >= 0)
        t_tr = (yt0 * N_COLS + tl.where(has_x1, xt1, 0)) * B_SIZE + b
        idx_tr = tl.cast(t_tr, tl.int64) * tile_stride + ct_off + tl.cast(yl0 * W_T + xl1, tl.int64)
        val_tr = tl.load(tiles_ptr + idx_tr, mask=has_x1, other=0.0).to(tl.float32)

        # Row 1 (vertical overlap seam -- skipped completely for ~85% of rows!)
        if yt1 >= 0:
            t_bl = (yt1 * N_COLS + xt0) * B_SIZE + b
            idx_bl = (
                tl.cast(t_bl, tl.int64) * tile_stride + ct_off + tl.cast(yl1 * W_T + xl0, tl.int64)
            )
            val_bl = tl.load(tiles_ptr + idx_bl, mask=x_mask, other=0.0).to(tl.float32)

            t_br = (yt1 * N_COLS + tl.where(has_x1, xt1, 0)) * B_SIZE + b
            idx_br = (
                tl.cast(t_br, tl.int64) * tile_stride + ct_off + tl.cast(yl1 * W_T + xl1, tl.int64)
            )
            val_br = tl.load(tiles_ptr + idx_br, mask=has_x1, other=0.0).to(tl.float32)
            vertical_left = _blend_raw_neighbor_value(val0, val_bl, wy, out_ptr.dtype.element_ty)
            vertical_right = _blend_raw_neighbor_value(val_tr, val_br, wy, out_ptr.dtype.element_ty)
            # At an intersection the left source is the raw lower-left tile, not
            # a vertically blended value. This matches Diffusers' per-tile order.
            out_val = tl.where(
                has_x1,
                _blend_raw_neighbor_value(val_bl, vertical_right, wx, out_ptr.dtype.element_ty),
                vertical_left,
            )
        else:
            out_val = tl.where(
                has_x1,
                _blend_raw_neighbor_value(val0, val_tr, wx, out_ptr.dtype.element_ty),
                val0,
            )

        out_base = (tl.cast(bct, tl.int64) * H_OUT + y) * W_OUT
        tl.store(out_ptr + out_base + x_offs, out_val.to(out_ptr.dtype.element_ty), mask=x_mask)

    @triton.jit
    def _vae_unpatchify_stitch_2d_kernel(
        proj_ptr,  # [B * N_tiles, S_total, C_OUT * PT * PH * PW] contiguous
        out_ptr,  # [B, C_OUT, F_LAT * PT, H_OUT, W_OUT] contiguous
        yt0_ptr,
        yl0_ptr,
        yt1_ptr,
        yl1_ptr,
        yw_ptr,
        xt0_ptr,
        xl0_ptr,
        xt1_ptr,
        xl1_ptr,
        xw_ptr,
        N_ROWS: tl.constexpr,
        N_COLS: tl.constexpr,
        B_SIZE,
        S_TOTAL,
        F_LAT: tl.constexpr,
        H_LAT: tl.constexpr,
        W_LAT: tl.constexpr,
        C_OUT: tl.constexpr,
        PT: tl.constexpr,
        PH: tl.constexpr,
        PW: tl.constexpr,
        H_OUT,
        W_OUT,
        BLOCK_X: tl.constexpr,
    ):
        """Fused unpatchify + 2D spatial stitch directly from raw `proj_out` -> stitched video chunk."""
        pid_x = tl.program_id(0)
        y = tl.program_id(1)
        bct = tl.program_id(2)

        t_total = F_LAT * PT
        ct = C_OUT * t_total
        b = bct // ct
        ct_rem = bct - b * ct
        c = ct_rem // t_total
        t = ct_rem - c * t_total
        f_idx = t // PT
        ft = t - f_idx * PT

        sub_dim = C_OUT * PT * PH * PW
        tile_stride = tl.cast(S_TOTAL, tl.int64) * sub_dim
        sub_cft = (c * PT + ft) * PH * PW
        f_patch_base = f_idx * H_LAT * W_LAT

        yt0 = tl.load(yt0_ptr + y)
        yl0 = tl.load(yl0_ptr + y)
        yt1 = tl.load(yt1_ptr + y)
        yl1 = tl.load(yl1_ptr + y)
        wy = tl.load(yw_ptr + y)

        x_offs = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
        x_mask = x_offs < W_OUT

        xt0 = tl.load(xt0_ptr + x_offs, mask=x_mask, other=0)
        xl0 = tl.load(xl0_ptr + x_offs, mask=x_mask, other=0)
        xt1 = tl.load(xt1_ptr + x_offs, mask=x_mask, other=-1)
        xl1 = tl.load(xl1_ptr + x_offs, mask=x_mask, other=0)
        wx = tl.load(xw_ptr + x_offs, mask=x_mask, other=0.0)
        has_x1 = x_mask & (xt1 >= 0)

        hx0 = xl0 // PW
        px0 = xl0 - hx0 * PW
        hx1 = xl1 // PW
        px1 = xl1 - hx1 * PW

        # Row 0 (top)
        hy0 = yl0 // PH
        py0 = yl0 - hy0 * PH
        patch_y0 = f_patch_base + hy0 * W_LAT
        sub_y0 = sub_cft + py0 * PW

        t_tl = (yt0 * N_COLS + xt0) * B_SIZE + b
        idx_tl = (
            tl.cast(t_tl, tl.int64) * tile_stride
            + tl.cast(patch_y0 + hx0, tl.int64) * sub_dim
            + (sub_y0 + px0)
        )
        v_tl = tl.load(proj_ptr + idx_tl, mask=x_mask, other=0.0).to(tl.float32)

        t_tr = (yt0 * N_COLS + tl.where(has_x1, xt1, 0)) * B_SIZE + b
        idx_tr = (
            tl.cast(t_tr, tl.int64) * tile_stride
            + tl.cast(patch_y0 + hx1, tl.int64) * sub_dim
            + (sub_y0 + px1)
        )
        v_tr = tl.load(proj_ptr + idx_tr, mask=has_x1, other=0.0).to(tl.float32)

        # Row 1 (vertical overlap seam)
        if yt1 >= 0:
            hy1 = yl1 // PH
            py1 = yl1 - hy1 * PH
            patch_y1 = f_patch_base + hy1 * W_LAT
            sub_y1 = sub_cft + py1 * PW

            t_bl = (yt1 * N_COLS + xt0) * B_SIZE + b
            idx_bl = (
                tl.cast(t_bl, tl.int64) * tile_stride
                + tl.cast(patch_y1 + hx0, tl.int64) * sub_dim
                + (sub_y1 + px0)
            )
            v_bl = tl.load(proj_ptr + idx_bl, mask=x_mask, other=0.0).to(tl.float32)

            t_br = (yt1 * N_COLS + tl.where(has_x1, xt1, 0)) * B_SIZE + b
            idx_br = (
                tl.cast(t_br, tl.int64) * tile_stride
                + tl.cast(patch_y1 + hx1, tl.int64) * sub_dim
                + (sub_y1 + px1)
            )
            v_br = tl.load(proj_ptr + idx_br, mask=has_x1, other=0.0).to(tl.float32)
            vertical_left = _blend_raw_neighbor_value(v_tl, v_bl, wy, out_ptr.dtype.element_ty)
            vertical_right = _blend_raw_neighbor_value(v_tr, v_br, wy, out_ptr.dtype.element_ty)
            out_val = tl.where(
                has_x1,
                _blend_raw_neighbor_value(v_bl, vertical_right, wx, out_ptr.dtype.element_ty),
                vertical_left,
            )
        else:
            out_val = tl.where(
                has_x1,
                _blend_raw_neighbor_value(v_tl, v_tr, wx, out_ptr.dtype.element_ty),
                v_tl,
            )

        out_base = (tl.cast(bct, tl.int64) * H_OUT + y) * W_OUT
        tl.store(out_ptr + out_base + x_offs, out_val.to(out_ptr.dtype.element_ty), mask=x_mask)

    @triton.jit
    def _vae_stitch_temporal_to_uint8_kernel(
        chunk_ptrs_ptr,  # int64[N_CHUNKS] device pointers to contiguous [B, 3, T_i, H, W] FP16 chunks
        chunk_ts_ptr,  # int32[N_CHUNKS] temporal length T_i of each chunk
        out_u8_ptr,  # [B, T_OUT, H, W, 3] uint8 contiguous
        tc0_ptr,
        tl0_ptr,
        tc1_ptr,
        tl1_ptr,
        tw_ptr,
        T_OUT,
        HW,
        BLOCK_P: tl.constexpr,
    ):
        """Fused 7-chunk temporal overlap stitch + NCHW->NHWC + bit-exact pixel_to_uint8."""
        pid_p = tl.program_id(0)
        bt = tl.program_id(1)

        b = bt // T_OUT
        t = bt - b * T_OUT

        c0 = tl.load(tc0_ptr + t)
        l0 = tl.load(tl0_ptr + t)
        c1 = tl.load(tc1_ptr + t)
        l1 = tl.load(tl1_ptr + t)
        wt = tl.load(tw_ptr + t)

        p0_raw = tl.load(chunk_ptrs_ptr + c0)
        p0_ptr = tl.cast(p0_raw, tl.pointer_type(tl.float16))
        t0_len = tl.load(chunk_ts_ptr + c0)

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < HW
        hw64 = tl.cast(HW, tl.int64)
        ch_stride0 = tl.cast(t0_len, tl.int64) * hw64
        b_base0 = tl.cast(b, tl.int64) * 3 * ch_stride0 + tl.cast(l0, tl.int64) * hw64

        r0 = tl.load(p0_ptr + b_base0 + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        g0 = tl.load(p0_ptr + b_base0 + ch_stride0 + p_offs, mask=p_mask, other=0.0).to(tl.float32)
        b0 = tl.load(p0_ptr + b_base0 + 2 * ch_stride0 + p_offs, mask=p_mask, other=0.0).to(
            tl.float32
        )

        if c1 >= 0:
            p1_raw = tl.load(chunk_ptrs_ptr + c1)
            p1_ptr = tl.cast(p1_raw, tl.pointer_type(tl.float16))
            t1_len = tl.load(chunk_ts_ptr + c1)
            ch_stride1 = tl.cast(t1_len, tl.int64) * hw64
            b_base1 = tl.cast(b, tl.int64) * 3 * ch_stride1 + tl.cast(l1, tl.int64) * hw64

            r1 = tl.load(p1_ptr + b_base1 + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            g1 = tl.load(p1_ptr + b_base1 + ch_stride1 + p_offs, mask=p_mask, other=0.0).to(
                tl.float32
            )
            b1 = tl.load(p1_ptr + b_base1 + 2 * ch_stride1 + p_offs, mask=p_mask, other=0.0).to(
                tl.float32
            )
            inv_wt = 1.0 - wt
            r = r0 * inv_wt + r1 * wt
            g = g0 * inv_wt + g1 * wt
            bl = b0 * inv_wt + b1 * wt
        else:
            r = r0
            g = g0
            bl = b0

        # Exact PyTorch ((x * 0.5 + 0.5).clamp(0, 1) * 255.0).round().to(uint8)
        r_u8 = tl.extra.cuda.libdevice.rint(
            tl.minimum(tl.maximum(r * 0.5 + 0.5, 0.0), 1.0) * 255.0
        ).to(tl.uint8)
        g_u8 = tl.extra.cuda.libdevice.rint(
            tl.minimum(tl.maximum(g * 0.5 + 0.5, 0.0), 1.0) * 255.0
        ).to(tl.uint8)
        b_u8 = tl.extra.cuda.libdevice.rint(
            tl.minimum(tl.maximum(bl * 0.5 + 0.5, 0.0), 1.0) * 255.0
        ).to(tl.uint8)

        out_base = tl.cast(bt, tl.int64) * hw64 * 3 + tl.cast(p_offs, tl.int64) * 3
        tl.store(out_u8_ptr + out_base, r_u8, mask=p_mask)
        tl.store(out_u8_ptr + out_base + 1, g_u8, mask=p_mask)
        tl.store(out_u8_ptr + out_base + 2, b_u8, mask=p_mask)

    @triton.jit
    def _vae_stitch_temporal_fp16_kernel(
        chunk_ptrs_ptr,
        chunk_ts_ptr,
        out_ptr,  # [B, C, T_OUT, H, W] contiguous
        tc0_ptr,
        tl0_ptr,
        tc1_ptr,
        tl1_ptr,
        tw_ptr,
        C: tl.constexpr,
        T_OUT,
        HW,
        BLOCK_P: tl.constexpr,
    ):
        """Single-launch temporal overlap stitcher outputting [B, C, T_OUT, H, W]."""
        pid_p = tl.program_id(0)
        bct = tl.program_id(1)

        ct = C * T_OUT
        b = bct // ct
        ct_rem = bct - b * ct
        c = ct_rem // T_OUT
        t = ct_rem - c * T_OUT

        c0 = tl.load(tc0_ptr + t)
        l0 = tl.load(tl0_ptr + t)
        c1 = tl.load(tc1_ptr + t)
        l1 = tl.load(tl1_ptr + t)
        wt = tl.load(tw_ptr + t)

        p0_ptr = tl.cast(tl.load(chunk_ptrs_ptr + c0), tl.pointer_type(tl.float16))
        t0_len = tl.load(chunk_ts_ptr + c0)

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = p_offs < HW
        hw64 = tl.cast(HW, tl.int64)
        off0 = (tl.cast(b * C + c, tl.int64) * t0_len + l0) * hw64
        v0 = tl.load(p0_ptr + off0 + p_offs, mask=p_mask, other=0.0).to(tl.float32)

        if c1 >= 0:
            p1_ptr = tl.cast(tl.load(chunk_ptrs_ptr + c1), tl.pointer_type(tl.float16))
            t1_len = tl.load(chunk_ts_ptr + c1)
            off1 = (tl.cast(b * C + c, tl.int64) * t1_len + l1) * hw64
            v1 = tl.load(p1_ptr + off1 + p_offs, mask=p_mask, other=0.0).to(tl.float32)
            out_v = v0 * (1.0 - wt) + v1 * wt
        else:
            out_v = v0

        out_off = tl.cast(bct, tl.int64) * hw64
        tl.store(out_ptr + out_off + p_offs, out_v.to(out_ptr.dtype.element_ty), mask=p_mask)

    @triton.jit
    def _vae_norm_out_fp16_kernel(
        x_ptr,  # [B, S_total, D] FP32
        w_ptr,  # [D] FP32 (optional)
        b_ptr,  # [D] FP32 (optional)
        out_ptr,  # [B, S_out, D] FP16
        S_TOTAL,
        S_OUT,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_RMSNORM: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused token-sliced LayerNorm/RMSNorm (FP32 -> FP16) skipping discarded suffix tokens."""
        pid_m = tl.program_id(0)
        b_idx = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < S_OUT
        n_offs = tl.arange(0, D)

        in_rows = tl.cast(b_idx, tl.int64) * S_TOTAL + m_offs
        out_rows = tl.cast(b_idx, tl.int64) * S_OUT + m_offs
        x = tl.load(
            x_ptr + in_rows[:, None] * D + n_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        if IS_RMSNORM:
            var = tl.sum(x * x, axis=1) * (1.0 / D)
            x_norm = x * tl.math.rsqrt(var + eps)[:, None]
        else:
            mean = tl.sum(x, axis=1) * (1.0 / D)
            xc = x - mean[:, None]
            var = tl.sum(xc * xc, axis=1) * (1.0 / D)
            x_norm = xc * tl.math.rsqrt(var + eps)[:, None]

        if HAS_WEIGHT:
            w = tl.load(w_ptr + n_offs, eviction_policy="evict_last").to(tl.float32)
            x_norm = x_norm * w[None, :]
        if HAS_BIAS:
            bias = tl.load(b_ptr + n_offs, eviction_policy="evict_last").to(tl.float32)
            x_norm = x_norm + bias[None, :]

        tl.store(
            out_ptr + out_rows[:, None] * D + n_offs[None, :],
            x_norm.to(tl.float16),
            mask=m_mask[:, None],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _vae_append_tokens_norm_kernel(
        proj_ptr,  # [B, NUM_PATCHES, D] FP16/FP32
        reg_ptr,  # [N_REG, D] FP16/FP32
        w_ptr,  # [D] FP32 (Block-0 norm1.weight)
        res_out_ptr,  # [B, S_TOTAL, D] FP32
        norm_out_ptr,  # [B, S_TOTAL, D] FP16
        B_SIZE,
        NUM_PATCHES,
        N_REG: tl.constexpr,
        S_TOTAL,
        eps,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused [proj_in, register_tokens, zero_cls] -> (residual_fp32, block0_norm1_fp16)."""
        pid_m = tl.program_id(0)
        b_idx = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < S_TOTAL
        n_offs = tl.arange(0, D)

        is_patch = m_mask & (m_offs < NUM_PATCHES)
        is_reg = m_mask & (m_offs >= NUM_PATCHES) & (m_offs < NUM_PATCHES + N_REG)

        p_rows = tl.cast(b_idx, tl.int64) * NUM_PATCHES + tl.where(is_patch, m_offs, 0)
        x_patch = tl.load(
            proj_ptr + p_rows[:, None] * D + n_offs[None, :],
            mask=is_patch[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        r_rows = tl.where(is_reg, m_offs - NUM_PATCHES, 0)
        x_reg = tl.load(
            reg_ptr + r_rows[:, None] * D + n_offs[None, :],
            mask=is_reg[:, None],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)

        # cls_token (m_offs == NUM_PATCHES + N_REG) is exact 0.0!
        x = tl.where(is_patch[:, None], x_patch, tl.where(is_reg[:, None], x_reg, 0.0))

        out_rows = tl.cast(b_idx, tl.int64) * S_TOTAL + m_offs
        tl.store(
            res_out_ptr + out_rows[:, None] * D + n_offs[None, :],
            x,
            mask=m_mask[:, None],
            eviction_policy="evict_first",
        )

        var = tl.sum(x * x, axis=1) * (1.0 / D)
        rstd = tl.math.rsqrt(var + eps)
        w = tl.load(w_ptr + n_offs, eviction_policy="evict_last").to(tl.float32)
        y = (x * rstd[:, None] * w[None, :]).to(tl.float16)
        tl.store(
            norm_out_ptr + out_rows[:, None] * D + n_offs[None, :],
            y,
            mask=m_mask[:, None],
            eviction_policy="evict_first",
        )

    @triton.jit
    def _vae_gather_latent_tiles_kernel(
        z_ptr,  # [B, C, T, H_Z, W_Z] contiguous
        out_ptr,  # [N_TILES * B, C, T, H_T, W_T] contiguous
        y0_ptr,  # int32[N_TILES]
        x0_ptr,  # int32[N_TILES]
        B_SIZE,
        C: tl.constexpr,
        T,
        H_Z,
        W_Z,
        H_T: tl.constexpr,
        W_T: tl.constexpr,
        BLOCK_X: tl.constexpr,
    ):
        """Single-launch 5D latent tile gather replacing 28 per-tile slices + torch.cat."""
        pid_x = tl.program_id(0)
        ly = tl.program_id(1)
        nbct = tl.program_id(2)

        bct_total = B_SIZE * C * T
        tile_idx = nbct // bct_total
        bct = nbct - tile_idx * bct_total

        y0 = tl.load(y0_ptr + tile_idx)
        x0 = tl.load(x0_ptr + tile_idx)

        lx = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
        mask = lx < W_T

        src_off = (tl.cast(bct, tl.int64) * H_Z + (y0 + ly)) * W_Z + (x0 + lx)
        dst_off = (tl.cast(nbct, tl.int64) * H_T + ly) * W_T + lx
        val = tl.load(z_ptr + src_off, mask=mask, other=0.0)
        tl.store(out_ptr + dst_off, val, mask=mask)

    @triton.jit
    def _pixel_channel_to_u8(val_f32, std_t, mean_t):
        """Exact non-FMA IEEE-754 FP32 pixel conversion matching PyTorch eager bit-for-bit.

        Matches:
            video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
            out = (video * 255).round().to(torch.uint8)
        """
        prod = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[val_f32, std_t],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        shifted = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            args=[prod, mean_t],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        clamped = tl.minimum(tl.maximum(shifted, 0.0), 1.0)
        rounded = tldevice.rint(clamped * 255.0)
        return rounded.to(tl.uint8)

    @triton.jit(do_not_specialize=["num_groups", "stride_b", "stride_c"])
    def _minimax_h3_vae_pixel_to_uint8_u32_kernel(
        in_ptr,
        out_i32_ptr,
        num_groups,
        stride_b,
        stride_c,
        mean_r,
        mean_g,
        mean_b,
        std_r,
        std_g,
        std_b,
        BLOCK_G: tl.constexpr,
    ):
        """4-pixel-packed uint32/int32 vectorized pixel conversion for planar-contiguous [B,3,T,H,W].

        Each group processes 4 consecutive pixels (12 RGB uint8 bytes = 3 int32 words),
        reading contiguous R/G/B planes with 128-byte coalescing and writing packed 32-bit
        words into [B, T, H, W, 3] uint8 (requires N = T*H*W divisible by 4).
        """
        pid_g = tl.program_id(0)
        pid_b = tl.program_id(1)

        pid_g64 = pid_g.to(tl.int64)
        pid_b64 = pid_b.to(tl.int64)
        g_offs = pid_g64 * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        lane = tl.arange(0, 4).to(tl.int64)
        pix_2d = g_offs[:, None] * 4 + lane[None, :]
        g_mask = g_offs < num_groups
        mask_2d = g_mask[:, None] & (lane[None, :] < 4)

        b_base = pid_b64 * stride_b
        r_base = b_base
        g_base = b_base + stride_c
        b_ch_base = b_base + 2 * stride_c

        full_tile = (pid_g64 + 1) * BLOCK_G <= num_groups
        if full_tile:
            r_f = tl.load(in_ptr + r_base + pix_2d, eviction_policy="evict_first").to(tl.float32)
            g_f = tl.load(in_ptr + g_base + pix_2d, eviction_policy="evict_first").to(tl.float32)
            b_f = tl.load(in_ptr + b_ch_base + pix_2d, eviction_policy="evict_first").to(tl.float32)
        else:
            r_f = tl.load(
                in_ptr + r_base + pix_2d, mask=mask_2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            g_f = tl.load(
                in_ptr + g_base + pix_2d, mask=mask_2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            b_f = tl.load(
                in_ptr + b_ch_base + pix_2d, mask=mask_2d, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)

        z = tl.zeros((BLOCK_G, 4), dtype=tl.float32)
        sr = z + std_r.to(tl.float32)
        sg = z + std_g.to(tl.float32)
        sb = z + std_b.to(tl.float32)
        mr = z + mean_r.to(tl.float32)
        mg = z + mean_g.to(tl.float32)
        mb = z + mean_b.to(tl.float32)

        r_u8 = _pixel_channel_to_u8(r_f, sr, mr)
        g_u8 = _pixel_channel_to_u8(g_f, sg, mg)
        b_u8 = _pixel_channel_to_u8(b_f, sb, mb)

        # Split [BLOCK_G, 4] -> (p0, p1, p2, p3) of shape [BLOCK_G] via two axis=-1 splits.
        r_ev, r_od = tl.split(tl.reshape(r_u8, (BLOCK_G, 2, 2)))
        r0, r2 = tl.split(r_ev)
        r1, r3 = tl.split(r_od)

        g_ev, g_od = tl.split(tl.reshape(g_u8, (BLOCK_G, 2, 2)))
        g0, g2 = tl.split(g_ev)
        g1, g3 = tl.split(g_od)

        b_ev, b_od = tl.split(tl.reshape(b_u8, (BLOCK_G, 2, 2)))
        b0, b2 = tl.split(b_ev)
        b1, b3 = tl.split(b_od)

        # Little-endian 12-byte packing:
        #   w0 = [r0, g0, b0, r1], w1 = [g1, b1, r2, g2], w2 = [b2, r3, g3, b3]
        w0 = (
            r0.to(tl.uint32)
            | (g0.to(tl.uint32) << 8)
            | (b0.to(tl.uint32) << 16)
            | (r1.to(tl.uint32) << 24)
        ).to(tl.int32)
        w1 = (
            g1.to(tl.uint32)
            | (b1.to(tl.uint32) << 8)
            | (r2.to(tl.uint32) << 16)
            | (g2.to(tl.uint32) << 24)
        ).to(tl.int32)
        w2 = (
            b2.to(tl.uint32)
            | (r3.to(tl.uint32) << 8)
            | (g3.to(tl.uint32) << 16)
            | (b3.to(tl.uint32) << 24)
        ).to(tl.int32)

        out_word_base = (pid_b64 * num_groups + g_offs) * 3
        if full_tile:
            tl.store(out_i32_ptr + out_word_base + 0, w0, eviction_policy="evict_first")
            tl.store(out_i32_ptr + out_word_base + 1, w1, eviction_policy="evict_first")
            tl.store(out_i32_ptr + out_word_base + 2, w2, eviction_policy="evict_first")
        else:
            tl.store(
                out_i32_ptr + out_word_base + 0, w0, mask=g_mask, eviction_policy="evict_first"
            )
            tl.store(
                out_i32_ptr + out_word_base + 1, w1, mask=g_mask, eviction_policy="evict_first"
            )
            tl.store(
                out_i32_ptr + out_word_base + 2, w2, mask=g_mask, eviction_policy="evict_first"
            )

    @triton.jit(do_not_specialize=["N", "HW", "W", "sb", "sc", "st", "sh", "sw"])
    def _minimax_h3_vae_pixel_to_uint8_u8_kernel(
        in_ptr,
        out_ptr,
        N,
        HW,
        W,
        sb,
        sc,
        st,
        sh,
        sw,
        mean_r,
        mean_g,
        mean_b,
        std_r,
        std_g,
        std_b,
        IS_PLANAR_CONTIG: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Universal stride-aware [B,3,T,H,W] -> [B,T,H,W,3] uint8 conversion kernel."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask = p < N

        if IS_PLANAR_CONTIG:
            in_off = pid_b * sb + p
        else:
            t_idx = p // HW
            rem = p - t_idx * HW
            h_idx = rem // W
            w_idx = rem - h_idx * W
            in_off = pid_b * sb + t_idx * st + h_idx * sh + w_idx * sw

        r_f = tl.load(in_ptr + in_off, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        g_f = tl.load(in_ptr + in_off + sc, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        b_f = tl.load(
            in_ptr + in_off + 2 * sc, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)

        z = tl.zeros((BLOCK_P,), dtype=tl.float32)
        sr = z + std_r.to(tl.float32)
        sg = z + std_g.to(tl.float32)
        sb_t = z + std_b.to(tl.float32)
        mr = z + mean_r.to(tl.float32)
        mg = z + mean_g.to(tl.float32)
        mb = z + mean_b.to(tl.float32)

        r_u8 = _pixel_channel_to_u8(r_f, sr, mr)
        g_u8 = _pixel_channel_to_u8(g_f, sg, mg)
        b_u8 = _pixel_channel_to_u8(b_f, sb_t, mb)

        out_base = (pid_b * N + p) * 3
        tl.store(out_ptr + out_base + 0, r_u8, mask=mask, eviction_policy="evict_first")
        tl.store(out_ptr + out_base + 1, g_u8, mask=mask, eviction_policy="evict_first")
        tl.store(out_ptr + out_base + 2, b_u8, mask=mask, eviction_policy="evict_first")


# =============================================================================
# 4. Python Entrypoints (with automatic CPU/PyTorch fallback)
# =============================================================================


def h3_vae_stitch_2d_triton(
    tiles_5d: torch.Tensor,
    n_rows: int,
    n_cols: int,
    y_overlaps: Sequence[int],
    x_overlaps: Sequence[int],
    *,
    batch_size: int = 1,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Single-launch Triton 2D spatial stitch for ``tiles_5d [B * n_rows * n_cols, C, T, H_t, W_t]``."""
    n_tiles = n_rows * n_cols
    assert tiles_5d.ndim == 5 and tiles_5d.shape[0] == batch_size * n_tiles
    _, c, t, h_t, w_t = tiles_5d.shape
    tiles_c = tiles_5d.contiguous()

    if (
        not (_TRITON_AVAILABLE and tiles_c.is_cuda and tiles_c.dtype == torch.float16)
        or _has_overlapping_spatial_seams([h_t] * n_rows, y_overlaps)
        or _has_overlapping_spatial_seams([w_t] * n_cols, x_overlaps)
    ):
        split = list(tiles_c.split(batch_size, dim=0))
        rows = [split[r * n_cols : (r + 1) * n_cols] for r in range(n_rows)]
        return stitch_2d_reference(rows, y_overlaps, x_overlaps, blend_mode=blend_mode)

    h_out, yt0, yl0, yt1, yl1, yw = get_gpu_1d_stitch_lut(
        tiles_c.device, [h_t] * n_rows, y_overlaps, blend_mode=blend_mode
    )
    w_out, xt0, xl0, xt1, xl1, xw = get_gpu_1d_stitch_lut(
        tiles_c.device, [w_t] * n_cols, x_overlaps, blend_mode=blend_mode
    )
    out = torch.empty((batch_size, c, t, h_out, w_out), dtype=tiles_c.dtype, device=tiles_c.device)
    block_x = 256
    grid = (triton.cdiv(w_out, block_x), h_out, batch_size * c * t)
    with torch.cuda.device(tiles_c.device):
        _vae_stitch_2d_kernel[grid](
            tiles_c,
            out,
            yt0,
            yl0,
            yt1,
            yl1,
            yw,
            xt0,
            xl0,
            xt1,
            xl1,
            xw,
            N_ROWS=n_rows,
            N_COLS=n_cols,
            B_SIZE=batch_size,
            C=c,
            T=t,
            H_T=h_t,
            W_T=w_t,
            H_OUT=h_out,
            W_OUT=w_out,
            BLOCK_X=block_x,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def h3_vae_unpatchify_stitch_2d_triton(
    proj_out: torch.Tensor,
    n_rows: int,
    n_cols: int,
    f_lat: int,
    h_lat: int,
    w_lat: int,
    c_out: int,
    pt: int,
    ph: int,
    pw: int,
    y_overlaps: Sequence[int],
    x_overlaps: Sequence[int],
    *,
    batch_size: int = 1,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Single-launch fused unpatchify + 2D spatial stitch directly from raw ``proj_out``."""
    n_tiles = n_rows * n_cols
    assert proj_out.ndim == 3 and proj_out.shape[0] == batch_size * n_tiles
    s_total = proj_out.shape[1]
    num_patches = f_lat * h_lat * w_lat
    assert s_total >= num_patches
    assert proj_out.shape[2] == c_out * pt * ph * pw
    proj_c = proj_out.contiguous()

    h_t = h_lat * ph
    w_t = w_lat * pw
    t_total = f_lat * pt

    if (
        not (_TRITON_AVAILABLE and proj_c.is_cuda and proj_c.dtype == torch.float16)
        or _has_overlapping_spatial_seams([h_t] * n_rows, y_overlaps)
        or _has_overlapping_spatial_seams([w_t] * n_cols, x_overlaps)
    ):
        p = proj_c[:, :num_patches, :].view(
            batch_size * n_tiles, f_lat, h_lat, w_lat, c_out, pt, ph, pw
        )
        tiles_5d = (
            p.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .contiguous()
            .reshape(batch_size * n_tiles, c_out, t_total, h_t, w_t)
        )
        split = list(tiles_5d.split(batch_size, dim=0))
        rows = [split[r * n_cols : (r + 1) * n_cols] for r in range(n_rows)]
        return stitch_2d_reference(rows, y_overlaps, x_overlaps, blend_mode=blend_mode)

    h_out, yt0, yl0, yt1, yl1, yw = get_gpu_1d_stitch_lut(
        proj_c.device, [h_t] * n_rows, y_overlaps, blend_mode=blend_mode
    )
    w_out, xt0, xl0, xt1, xl1, xw = get_gpu_1d_stitch_lut(
        proj_c.device, [w_t] * n_cols, x_overlaps, blend_mode=blend_mode
    )
    out = torch.empty(
        (batch_size, c_out, t_total, h_out, w_out), dtype=proj_c.dtype, device=proj_c.device
    )
    block_x = 256
    grid = (triton.cdiv(w_out, block_x), h_out, batch_size * c_out * t_total)
    with torch.cuda.device(proj_c.device):
        _vae_unpatchify_stitch_2d_kernel[grid](
            proj_c,
            out,
            yt0,
            yl0,
            yt1,
            yl1,
            yw,
            xt0,
            xl0,
            xt1,
            xl1,
            xw,
            N_ROWS=n_rows,
            N_COLS=n_cols,
            B_SIZE=batch_size,
            S_TOTAL=s_total,
            F_LAT=f_lat,
            H_LAT=h_lat,
            W_LAT=w_lat,
            C_OUT=c_out,
            PT=pt,
            PH=ph,
            PW=pw,
            H_OUT=h_out,
            W_OUT=w_out,
            BLOCK_X=block_x,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def h3_vae_stitch_temporal_triton(
    chunks: Sequence[torch.Tensor],
    t_overlaps: Sequence[int],
    *,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Single-launch Triton temporal overlap stitcher for ``[B, C, T_i, H, W]`` FP16 chunks."""
    chunks_c = [c.contiguous() for c in chunks]
    if len(chunks_c) == 1:
        return chunks_c[0]
    ref = chunks_c[0]
    b, c, _, h, w = ref.shape
    if not (_TRITON_AVAILABLE and ref.is_cuda and ref.dtype == torch.float16):
        return stitch_temporal_reference(chunks_c, t_overlaps, blend_mode=blend_mode)

    t_lens = [int(ch.shape[2]) for ch in chunks_c]
    t_out, tc0, tl0, tc1, tl1, tw = get_gpu_1d_stitch_lut(
        ref.device, t_lens, t_overlaps, blend_mode=blend_mode
    )
    chunk_ptrs = torch.tensor(
        [ch.data_ptr() for ch in chunks_c], dtype=torch.int64, device=ref.device
    )
    chunk_ts = torch.tensor(t_lens, dtype=torch.int32, device=ref.device)
    out = torch.empty((b, c, t_out, h, w), dtype=ref.dtype, device=ref.device)
    hw = h * w
    block_p = 1024
    grid = (triton.cdiv(hw, block_p), b * c * t_out)
    with torch.cuda.device(ref.device):
        _vae_stitch_temporal_fp16_kernel[grid](
            chunk_ptrs,
            chunk_ts,
            out,
            tc0,
            tl0,
            tc1,
            tl1,
            tw,
            C=c,
            T_OUT=t_out,
            HW=hw,
            BLOCK_P=block_p,
            num_warps=8,
        )
    return out


_TEMPORAL_CLIPS_LUT_CACHE: dict[
    tuple,
    tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def h3_vae_stitch_temporal_clips_triton(
    clips: Sequence[torch.Tensor],
    chunk_num_frames: int,
    frame_pre_padding: int,
    frame_overlap: int,
    *,
    pad_frames: int = 0,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Zero-copy single-launch temporal overlap stitch matching Diffusers ``AutoencoderKLMiniMaxH3._decode``.

    Reads directly from contiguous ``[B, C, T_clip, H, W]`` FP16 clips (each having
    ``chunk = clip[:, :, frame_pre_padding:chunk_num_frames]`` and
    ``overlap = clip[:, :, chunk_num_frames + frame_pre_padding:2*chunk_num_frames]``)
    with zero intermediate slice copies and zero ``torch.cat`` buffers.
    """
    clips_c = [c if c.is_contiguous() else c.contiguous() for c in clips]
    num_clips = len(clips_c)
    assert num_clips >= 1
    ref = clips_c[0]
    b, c, t_clip, h, w = ref.shape
    l_chunk = int(chunk_num_frames) - int(frame_pre_padding)
    ov_start = int(chunk_num_frames) + int(frame_pre_padding)
    ov_end = min(int(t_clip), 2 * int(chunk_num_frames))
    l_ov = ov_end - ov_start
    ov = min(l_ov, l_chunk, int(frame_overlap))

    if not (
        _TRITON_AVAILABLE
        and ref.is_cuda
        and all(ch.device == ref.device for ch in clips_c)
        and ref.dtype == torch.float16
        and l_chunk > 0
        and l_ov > 0
    ):
        decoded_chunks: list[torch.Tensor] = []
        overlap: torch.Tensor | None = None
        for clip in clips_c:
            for half_idx in range(2):
                frame_start = half_idx * int(chunk_num_frames)
                chunk = clip[:, :, frame_start : frame_start + int(chunk_num_frames)]
                chunk = chunk[:, :, int(frame_pre_padding) :]
                if half_idx == 0:
                    if overlap is not None:
                        blend_ov = min(int(frame_overlap), overlap.shape[2], chunk.shape[2])
                        if blend_ov > 0:
                            ramp_vals = _compute_blend_ramp(blend_ov, blend_mode=blend_mode)
                            w_t = torch.tensor(
                                ramp_vals, dtype=torch.float32, device=chunk.device
                            ).view(1, 1, blend_ov, 1, 1)
                            blended = (
                                overlap[:, :, -blend_ov:].float() * (1.0 - w_t)
                                + chunk[:, :, :blend_ov].float() * w_t
                            ).to(chunk.dtype)
                            chunk = torch.cat((blended, chunk[:, :, blend_ov:]), dim=2)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)
        out_eager = torch.cat(decoded_chunks, dim=2)
        if int(pad_frames) > 0:
            out_eager = out_eager[:, :, : -int(pad_frames)]
        return out_eager.contiguous()

    dev_idx = ref.device.index if ref.device.index is not None else torch.cuda.current_device()
    key = (
        dev_idx,
        num_clips,
        int(t_clip),
        int(chunk_num_frames),
        int(frame_pre_padding),
        int(frame_overlap),
        int(pad_frames),
        str(blend_mode),
    )
    cached = _TEMPORAL_CLIPS_LUT_CACHE.get(key)
    if cached is None:
        ramp = _compute_blend_ramp(ov, blend_mode=blend_mode)
        tc0_l: list[int] = []
        tl0_l: list[int] = []
        tc1_l: list[int] = []
        tl1_l: list[int] = []
        tw_l: list[float] = []
        for i in range(num_clips):
            if i == 0 or ov <= 0:
                for k in range(l_chunk):
                    tc0_l.append(i)
                    tl0_l.append(int(frame_pre_padding) + k)
                    tc1_l.append(-1)
                    tl1_l.append(0)
                    tw_l.append(0.0)
            else:
                # Blend tail `ov` frames of previous overlap with head `ov` frames of current chunk.
                for k in range(ov):
                    tc0_l.append(i - 1)
                    tl0_l.append(ov_start + (l_ov - ov) + k)
                    tc1_l.append(i)
                    tl1_l.append(int(frame_pre_padding) + k)
                    tw_l.append(ramp[k])
                for k in range(ov, l_chunk):
                    tc0_l.append(i)
                    tl0_l.append(int(frame_pre_padding) + k)
                    tc1_l.append(-1)
                    tl1_l.append(0)
                    tw_l.append(0.0)
        # Trailing overlap from final clip.
        for k in range(l_ov):
            tc0_l.append(num_clips - 1)
            tl0_l.append(ov_start + k)
            tc1_l.append(-1)
            tl1_l.append(0)
            tw_l.append(0.0)
        if pad_frames > 0:
            tc0_l = tc0_l[:-pad_frames]
            tl0_l = tl0_l[:-pad_frames]
            tc1_l = tc1_l[:-pad_frames]
            tl1_l = tl1_l[:-pad_frames]
            tw_l = tw_l[:-pad_frames]
        t_out = len(tc0_l)
        cached = (
            t_out,
            torch.tensor(tc0_l, dtype=torch.int32, device=ref.device),
            torch.tensor(tl0_l, dtype=torch.int32, device=ref.device),
            torch.tensor(tc1_l, dtype=torch.int32, device=ref.device),
            torch.tensor(tl1_l, dtype=torch.int32, device=ref.device),
            torch.tensor(tw_l, dtype=torch.float32, device=ref.device),
        )
        if len(_TEMPORAL_CLIPS_LUT_CACHE) >= 32:
            _TEMPORAL_CLIPS_LUT_CACHE.clear()
        _TEMPORAL_CLIPS_LUT_CACHE[key] = cached

    t_out, tc0, tl0, tc1, tl1, tw = cached
    chunk_ptrs = torch.tensor(
        [ch.data_ptr() for ch in clips_c], dtype=torch.int64, device=ref.device
    )
    chunk_ts = torch.tensor(
        [int(ch.shape[2]) for ch in clips_c], dtype=torch.int32, device=ref.device
    )
    out = torch.empty((b, c, t_out, h, w), dtype=ref.dtype, device=ref.device)
    hw = h * w
    block_p = 1024
    grid = (triton.cdiv(hw, block_p), b * c * t_out)
    with torch.cuda.device(ref.device):
        _vae_stitch_temporal_fp16_kernel[grid](
            chunk_ptrs,
            chunk_ts,
            out,
            tc0,
            tl0,
            tc1,
            tl1,
            tw,
            C=c,
            T_OUT=t_out,
            HW=hw,
            BLOCK_P=block_p,
            num_warps=8,
        )
    return out


def h3_vae_stitch_temporal_to_uint8_triton(
    chunks: Sequence[torch.Tensor],
    t_overlaps: Sequence[int],
    *,
    blend_mode: str = "arange_div",
) -> torch.Tensor:
    """Single-launch fused temporal stitch + NCHW->NHWC + bit-exact pixel_to_uint8.

    Eliminates the full-video intermediate ``[B, 3, T_total, H, W]`` FP16 allocation (1.50 GB)!
    """
    chunks_c = [c.contiguous() for c in chunks]
    ref = chunks_c[0]
    b, c, _, h, w = ref.shape
    assert c == 3, f"Expected 3 RGB channels, got {c}"
    if not (_TRITON_AVAILABLE and ref.is_cuda and ref.dtype == torch.float16):
        stitched = stitch_temporal_reference(chunks_c, t_overlaps, blend_mode=blend_mode)
        return pixel_to_uint8_reference(stitched)

    t_lens = [int(ch.shape[2]) for ch in chunks_c]
    t_out, tc0, tl0, tc1, tl1, tw = get_gpu_1d_stitch_lut(
        ref.device, t_lens, t_overlaps, blend_mode=blend_mode
    )
    chunk_ptrs = torch.tensor(
        [ch.data_ptr() for ch in chunks_c], dtype=torch.int64, device=ref.device
    )
    chunk_ts = torch.tensor(t_lens, dtype=torch.int32, device=ref.device)
    out_u8 = torch.empty((b, t_out, h, w, 3), dtype=torch.uint8, device=ref.device)
    hw = h * w
    block_p = 1024
    grid = (triton.cdiv(hw, block_p), b * t_out)
    with torch.cuda.device(ref.device):
        _vae_stitch_temporal_to_uint8_kernel[grid](
            chunk_ptrs,
            chunk_ts,
            out_u8,
            tc0,
            tl0,
            tc1,
            tl1,
            tw,
            T_OUT=t_out,
            HW=hw,
            BLOCK_P=block_p,
            num_warps=8,
        )
    return out_u8


def h3_vae_norm_out_fp16_triton(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    *,
    num_patches: Optional[int] = None,
    is_rmsnorm: bool = False,
) -> torch.Tensor:
    """Fused token-sliced ``norm_out`` (LayerNorm or RMSNorm) outputting FP16 directly."""
    assert x.ndim == 3
    b, s_total, d = x.shape
    s_out = s_total if num_patches is None else int(num_patches)
    assert 0 < s_out <= s_total
    x_c = x.contiguous()
    if not (_TRITON_AVAILABLE and x_c.is_cuda and (d & (d - 1)) == 0):
        xs = x_c[:, :s_out, :].float()
        if is_rmsnorm:
            y = xs * torch.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        else:
            mean = xs.mean(dim=-1, keepdim=True)
            xc = xs - mean
            y = xc * torch.rsqrt(xc.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        if weight is not None:
            y = y * weight.float()
        if bias is not None:
            y = y + bias.float()
        return y.to(torch.float16)

    has_w = weight is not None
    has_b = bias is not None
    w_c = weight.contiguous() if has_w else x_c
    b_c = bias.contiguous() if has_b else x_c
    out = torch.empty((b, s_out, d), dtype=torch.float16, device=x_c.device)
    block_m = 4
    grid = (triton.cdiv(s_out, block_m), b)
    with torch.cuda.device(x_c.device):
        _vae_norm_out_fp16_kernel[grid](
            x_c,
            w_c,
            b_c,
            out,
            S_TOTAL=s_total,
            S_OUT=s_out,
            eps=float(eps),
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            IS_RMSNORM=bool(is_rmsnorm),
            D=d,
            BLOCK_M=block_m,
            num_warps=8,
        )
    return out


def h3_vae_append_tokens_norm_triton(
    proj_in_out: torch.Tensor,
    register_tokens: torch.Tensor,
    norm1_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``[proj_in, register_tokens, zero_cls]`` -> ``(residual_fp32, block0_norm1_fp16)``."""
    assert proj_in_out.ndim == 3
    b, num_patches, d = proj_in_out.shape
    reg_2d = (
        register_tokens.squeeze(0).contiguous()
        if register_tokens.ndim == 3
        else register_tokens.contiguous()
    )
    assert reg_2d.ndim == 2 and reg_2d.shape[1] == d
    n_reg = int(reg_2d.shape[0])
    s_total = num_patches + n_reg + 1
    proj_c = proj_in_out.contiguous()
    w_c = norm1_weight.contiguous()

    if not (_TRITON_AVAILABLE and proj_c.is_cuda and (d & (d - 1)) == 0):
        reg_b = reg_2d.unsqueeze(0).expand(b, -1, -1)
        cls_b = torch.zeros((b, 1, d), dtype=proj_c.dtype, device=proj_c.device)
        res_fp32 = torch.cat([proj_c, reg_b, cls_b], dim=1).float()
        rstd = torch.rsqrt(res_fp32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        norm1_fp16 = (res_fp32 * rstd * w_c.float()).to(torch.float16)
        return res_fp32, norm1_fp16

    res_out = torch.empty((b, s_total, d), dtype=torch.float32, device=proj_c.device)
    norm_out = torch.empty((b, s_total, d), dtype=torch.float16, device=proj_c.device)
    block_m = 4
    grid = (triton.cdiv(s_total, block_m), b)
    with torch.cuda.device(proj_c.device):
        _vae_append_tokens_norm_kernel[grid](
            proj_c,
            reg_2d,
            w_c,
            res_out,
            norm_out,
            B_SIZE=b,
            NUM_PATCHES=num_patches,
            N_REG=n_reg,
            S_TOTAL=s_total,
            eps=float(eps),
            D=d,
            BLOCK_M=block_m,
            num_warps=8,
        )
    return res_out, norm_out


def h3_vae_gather_latent_tiles_triton(
    z: torch.Tensor,
    tiles: Sequence[tuple[int, int, int, int]],
) -> torch.Tensor:
    """Single-launch 5D latent tile gather replacing ``torch.cat([z[..., y:y+h, x:x+w] ...])``."""
    assert z.ndim == 5 and len(tiles) > 0
    b, c, t, h_z, w_z = z.shape
    h_t = int(tiles[0][1])
    w_t = int(tiles[0][3])
    assert all(int(th) == h_t and int(tw) == w_t for _, th, _, tw in tiles)
    z_c = z.contiguous()

    if not (_TRITON_AVAILABLE and z_c.is_cuda):
        return torch.cat([z_c[..., y : y + h, x : x + w] for y, h, x, w in tiles], dim=0)

    n_tiles = len(tiles)
    y0 = torch.tensor([int(y) for y, _, _, _ in tiles], dtype=torch.int32, device=z_c.device)
    x0 = torch.tensor([int(x) for _, _, x, _ in tiles], dtype=torch.int32, device=z_c.device)
    out = torch.empty((n_tiles * b, c, t, h_t, w_t), dtype=z_c.dtype, device=z_c.device)
    block_x = min(256, 1 << max(5, (w_t - 1).bit_length()))
    grid = (triton.cdiv(w_t, block_x), h_t, n_tiles * b * c * t)
    with torch.cuda.device(z_c.device):
        _vae_gather_latent_tiles_kernel[grid](
            z_c,
            out,
            y0,
            x0,
            B_SIZE=b,
            C=c,
            T=t,
            H_Z=h_z,
            W_Z=w_z,
            H_T=h_t,
            W_T=w_t,
            BLOCK_X=block_x,
            num_warps=4,
        )
    return out


# =============================================================================
# 5. Bit-Exact Fused Video VAE Pixel Conversion: [B,3,T,H,W] -> [B,T,H,W,3] u8
# =============================================================================


def _to_exact_fp32_scalar(val: float) -> float:
    """Round a Python float to exact IEEE-754 float32 value matching torch.tensor(..., float32)."""
    return float(struct.unpack("f", struct.pack("f", float(val)))[0])


def launch_vae_pixel_to_uint8(
    video: torch.Tensor,
    out: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
    *,
    num_warps: int = _DEFAULT_PIXEL_NUM_WARPS,
) -> None:
    """Launch bit-exact fused ``[B, 3, T, H, W] -> [B, T, H, W, 3] uint8`` pixel kernel."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for launch_vae_pixel_to_uint8.")
    B, C, T, H, W = video.shape
    if C != 3:
        raise ValueError(f"Expected 3 RGB channels, got shape {tuple(video.shape)}")
    N = T * H * W
    if B == 0 or N == 0:
        return

    sb, sc, st, sh, sw = video.stride()
    is_planar_contig = sw == 1 and (H == 1 or sh == W) and (T == 1 or st == H * W)

    mr0, mr1, mr2 = (
        _to_exact_fp32_scalar(mean[0]),
        _to_exact_fp32_scalar(mean[1]),
        _to_exact_fp32_scalar(mean[2]),
    )
    sr0, sr1, sr2 = (
        _to_exact_fp32_scalar(std[0]),
        _to_exact_fp32_scalar(std[1]),
        _to_exact_fp32_scalar(std[2]),
    )

    with torch.cuda.device(video.device):
        if is_planar_contig and (N % 4 == 0) and out.is_contiguous():
            num_groups = N // 4
            # Flatten before viewing as int32 because out's last dim is 3 (not divisible by 4).
            out_i32 = out.view(-1).view(torch.int32)
            grid = (triton.cdiv(num_groups, _DEFAULT_PIXEL_BLOCK_GROUPS), B)
            _minimax_h3_vae_pixel_to_uint8_u32_kernel[grid](
                video,
                out_i32,
                num_groups,
                sb,
                sc,
                mr0,
                mr1,
                mr2,
                sr0,
                sr1,
                sr2,
                BLOCK_G=_DEFAULT_PIXEL_BLOCK_GROUPS,
                num_warps=num_warps,
            )
        else:
            grid = (triton.cdiv(N, _DEFAULT_PIXEL_BLOCK_PIXELS), B)
            _minimax_h3_vae_pixel_to_uint8_u8_kernel[grid](
                video,
                out,
                N,
                H * W,
                W,
                sb,
                sc,
                st,
                sh,
                sw,
                mr0,
                mr1,
                mr2,
                sr0,
                sr1,
                sr2,
                IS_PLANAR_CONTIG=is_planar_contig,
                BLOCK_P=_DEFAULT_PIXEL_BLOCK_PIXELS,
                num_warps=num_warps,
            )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_pixel_to_uint8_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_pixel_to_uint8_op(
    video: torch.Tensor,
    mean_r: float,
    mean_g: float,
    mean_b: float,
    std_r: float,
    std_g: float,
    std_b: float,
) -> torch.Tensor:
    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError("video must be a 5D tensor [B, 3, T, H, W]")
    if video.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported video dtype for pixel conversion: {video.dtype}")
    if _TRITON_AVAILABLE and video.is_cuda:
        B, _, T, H, W = video.shape
        out = torch.empty((B, T, H, W, 3), dtype=torch.uint8, device=video.device)
        launch_vae_pixel_to_uint8(
            video,
            out,
            (mean_r, mean_g, mean_b),
            (std_r, std_g, std_b),
        )
        return out
    mean_t = torch.tensor((mean_r, mean_g, mean_b), dtype=torch.float32, device=video.device).view(
        1, 3, 1, 1, 1
    )
    std_t = torch.tensor((std_r, std_g, std_b), dtype=torch.float32, device=video.device).view(
        1, 3, 1, 1, 1
    )
    return (
        ((video.float() * std_t + mean_t).clamp(0.0, 1.0).permute(0, 2, 3, 4, 1) * 255.0)
        .round()
        .to(torch.uint8)
        .contiguous()
    )


@_vae_pixel_to_uint8_op.register_fake
def _(
    video: torch.Tensor,
    mean_r: float,
    mean_g: float,
    mean_b: float,
    std_r: float,
    std_g: float,
    std_b: float,
) -> torch.Tensor:
    return video.new_empty(
        (video.shape[0], video.shape[2], video.shape[3], video.shape[4], 3),
        dtype=torch.uint8,
    )


def apply_vae_pixel_to_uint8(
    video: torch.Tensor,
    pixel_mean: Sequence[float],
    pixel_std: Sequence[float],
) -> torch.Tensor:
    """Bit-exact fused ``[B, 3, T, H, W] -> [B, T, H, W, 3] uint8`` pixel post-processing."""
    if torch.is_grad_enabled() and video.requires_grad:
        raise ValueError("MiniMax-H3 fused Video VAE pixel conversion does not support autograd")
    if len(pixel_mean) != 3 or len(pixel_std) != 3:
        raise ValueError("pixel_mean and pixel_std must each have length 3 (R, G, B)")
    if not (_TRITON_AVAILABLE and video.is_cuda):
        if video.ndim != 5 or video.shape[1] != 3:
            raise ValueError("video must be a 5D tensor [B, 3, T, H, W]")
        mean_t = torch.tensor(
            (float(pixel_mean[0]), float(pixel_mean[1]), float(pixel_mean[2])),
            dtype=torch.float32,
            device=video.device,
        ).view(1, 3, 1, 1, 1)
        std_t = torch.tensor(
            (float(pixel_std[0]), float(pixel_std[1]), float(pixel_std[2])),
            dtype=torch.float32,
            device=video.device,
        ).view(1, 3, 1, 1, 1)
        return (
            ((video.float() * std_t + mean_t).clamp(0.0, 1.0).permute(0, 2, 3, 4, 1) * 255.0)
            .round()
            .to(torch.uint8)
            .contiguous()
        )
    return torch.ops.trtllm.minimax_h3_v2_vae_pixel_to_uint8_u1(
        video,
        float(pixel_mean[0]),
        float(pixel_mean[1]),
        float(pixel_mean[2]),
        float(pixel_std[0]),
        float(pixel_std[1]),
        float(pixel_std[2]),
    )


__all__ = [
    "apply_vae_pixel_to_uint8",
    "blend_1d_reference",
    "build_1d_stitch_lut",
    "detect_blend_mode",
    "get_gpu_1d_stitch_lut",
    "h3_vae_append_tokens_norm_triton",
    "h3_vae_gather_latent_tiles_triton",
    "h3_vae_norm_out_fp16_triton",
    "h3_vae_stitch_2d_triton",
    "h3_vae_stitch_temporal_clips_triton",
    "h3_vae_stitch_temporal_to_uint8_triton",
    "h3_vae_stitch_temporal_triton",
    "h3_vae_unpatchify_stitch_2d_triton",
    "launch_vae_pixel_to_uint8",
    "pixel_to_uint8_reference",
    "stitch_2d_reference",
    "stitch_temporal_reference",
]
