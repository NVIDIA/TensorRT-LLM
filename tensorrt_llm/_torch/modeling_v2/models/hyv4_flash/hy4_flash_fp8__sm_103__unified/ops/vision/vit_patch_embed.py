# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-local Hy4-Flash ViT patch embedding: patch Conv2d + 128x128 bilinear pos_embed.

Adapted from HuggingFace Transformers ``HYV4VLVisionPatchEmbed``
(``transformers.models.hy_v4_vl.modeling_hy_v4_vl``) and SGLang ``HYV4VisionPatchEmbed``
(``sglang.srt.models.hunyuan_v4_vl``) for ``hy4_flash_fp8__sm_103__unified``, following
the ``OpWrapper`` structure of ``models/kimi_k31/ops/vision/moonvit_patch_embed.py``.

Computes:

1. Patch projection: ``Conv2d(3 -> 1152, kernel_size=16, stride=16, bias=True)`` on flat
   ``[N, 3 * 16 * 16]`` (or ``[N, 3, 16, 16]``) patches in ``patch_weight.dtype`` (BF16).
2. Learned spatial positional embedding interpolation: skips row 0 (unused CLS token) of
   the ``[16385, 1152]`` table, reshapes rows ``1..16384`` to ``[1, 1152, 128, 128]`` in
   FP32, and resizes each ``(t, h, w)`` item in ``grid_thw`` via bilinear
   ``F.interpolate(..., scale_factor=((h + 0.1) / 128, (w + 0.1) / 128), align_corners=False)``
   (explicitly shifting the sampling grid even at ``h = w = 128`` — never identity-skipped,
   and NO 2D RoPE), casts to ``patch_weight.dtype``, repeats ``t`` times for video frames,
   and adds to the patch projections.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Hy4-Flash checkpoint vision_config geometry.
NUM_CHANNELS = 3
HIDDEN_SIZE = 1152
PATCH_SIZE = 16
POSITION_EDGE = 128
NUM_POSITIONS = POSITION_EDGE * POSITION_EDGE + 1  # 16385 (1 unused CLS + 128x128 grid)


def _normalize_grids(
    grid_thw: Sequence[Sequence[int]] | torch.Tensor,
) -> list[tuple[int, int, int]]:
    """Convert host sequence or 2D tensor ``grid_thw`` into ``[(t, h, w), ...]`` Python ints."""
    raw = grid_thw.tolist() if isinstance(grid_thw, torch.Tensor) else grid_thw
    return [(int(t), int(h), int(w)) for t, h, w in raw]


def _interpolate_pos_grid(
    pos_grid_fp32: torch.Tensor,
    height: int,
    width: int,
    position_edge: int,
    interpolate_mode: str,
) -> torch.Tensor:
    """Resize ``[1, D, edge, edge]`` FP32 grid to ``[height * width, D]`` using HF scale_factor."""
    scale_h = (height + 0.1) / position_edge
    scale_w = (width + 0.1) / position_edge
    resized = F.interpolate(
        pos_grid_fp32,
        scale_factor=(scale_h, scale_w),
        mode=interpolate_mode,
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 1).reshape(height * width, -1)


def _bilinear_interpolate_ref(
    pos_grid_fp32: torch.Tensor,
    height: int,
    width: int,
    position_edge: int,
) -> torch.Tensor:
    """First-principles FP32 bilinear interpolation matching PyTorch ``F.interpolate``
    (``mode="bilinear"``, ``align_corners=False``) with explicit
    ``scale_factor=((height + 0.1) / edge, (width + 0.1) / edge)``.

    Matches ATen's ``upsample_bilinear2d``: when both ``height == position_edge`` and
    ``width == position_edge`` it returns the grid unchanged; whenever either spatial
    dimension differs from ``position_edge`` (including ``(128, 64)`` or ``(64, 128)``),
    both axes sample with ``(size + 0.1) / position_edge``.
    """
    if height == position_edge and width == position_edge:
        return pos_grid_fp32.reshape(height * width, -1)

    device = pos_grid_fp32.device
    scale_h = (height + 0.1) / position_edge
    scale_w = (width + 0.1) / position_edge

    # Match ATen's double-precision area_pixel_compute_source_index(1 / scale, idx, False).
    ys = ((torch.arange(height, device=device, dtype=torch.float64) + 0.5) / scale_h - 0.5).clamp(
        0.0, float(position_edge - 1)
    )
    xs = ((torch.arange(width, device=device, dtype=torch.float64) + 0.5) / scale_w - 0.5).clamp(
        0.0, float(position_edge - 1)
    )
    y0 = ys.floor().long()
    x0 = xs.floor().long()
    y1 = (y0 + 1).clamp_max(position_edge - 1)
    x1 = (x0 + 1).clamp_max(position_edge - 1)

    dy = (ys - y0.double()).float()[:, None, None]
    dx = (xs - x0.double()).float()[None, :, None]

    g00 = pos_grid_fp32[y0[:, None], x0[None, :]]
    g01 = pos_grid_fp32[y0[:, None], x1[None, :]]
    g10 = pos_grid_fp32[y1[:, None], x0[None, :]]
    g11 = pos_grid_fp32[y1[:, None], x1[None, :]]

    top = (1.0 - dx) * g00 + dx * g01
    bot = (1.0 - dx) * g10 + dx * g11
    return ((1.0 - dy) * top + dy * bot).reshape(height * width, -1)


def _cell(
    grids: tuple[tuple[int, int, int], ...],
    why: str,
    *,
    pixel_layout: str = "2d",
    pixel_dtype: torch.dtype = torch.bfloat16,
    grid_as_tensor: bool = False,
) -> Cell:
    return Cell(
        why=why,
        spec=dict(
            grids=grids,
            pixel_layout=pixel_layout,
            pixel_dtype=pixel_dtype,
            grid_as_tensor=grid_as_tensor,
        ),
    )


class VitPatchEmbed(OpWrapper):
    """Hy4-Flash ViT patch embedding: ``Conv2d(3->1152, k=16, s=16, bias)`` + bilinear pos_embed.

    Takes packed patches ``pixel_values`` of shape ``[N, C * P * P]`` (or ``[N, C, P, P]``),
    checkpoint weights ``patch_weight`` ``[D, C, P, P]``, ``patch_bias`` ``[D]`` (or ``None``),
    ``position_weight`` ``[edge**2 + 1, D]`` (row 0 unused CLS token; rows ``1:`` form the
    ``edge x edge`` spatial positional grid), and ``grid_thw`` describing each image/video item's
    ``(t, h, w)`` patch grid. Returns contiguous ``[N, D]`` in ``patch_weight.dtype``.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell(
            ((1, 2, 2),),
            "smallest 2x2 merged image grid (4 patches), bf16 2d flat",
        ),
        _cell(
            ((1, 32, 32),),
            "min_image_size 512x512 (1024 patches), bf16 2d flat",
        ),
        _cell(
            ((1, 24, 48),),
            "non-square landscape 384x768 (1152 patches, scale_h != scale_w)",
        ),
        _cell(
            ((1, 64, 32),),
            "non-square portrait 1024x512 (2048 patches), 4d [N, 3, 16, 16] layout",
            pixel_layout="4d",
        ),
        _cell(
            ((1, 64, 64),),
            "mid-res 1024x1024 (4096 patches), fp32 pixel_values cast to bf16",
            pixel_dtype=torch.float32,
        ),
        _cell(
            ((1, 128, 64),),
            "max-height portrait 2048x1024 (8192 patches, one axis at edge=128 still shifted)",
        ),
        _cell(
            ((1, 128, 128),),
            "max_image_size 2048x2048 at position_edge=128 (16384 patches, ATen identity branch)",
        ),
        _cell(
            ((4, 16, 24),),
            "4-frame video grid (1536 patches, temporal repeat t=4)",
        ),
        _cell(
            ((8, 32, 32),),
            "8-frame video grid (8192 patches), grid_thw as torch.LongTensor",
            grid_as_tensor=True,
        ),
        _cell(
            ((1, 2, 2), (1, 32, 48), (4, 16, 20)),
            "packed mixed batch: tiny image + non-square image + 4-frame video (2820 patches)",
        ),
        _cell(
            ((1, 128, 128), (1, 128, 128)),
            "envelope ceiling: 2 x 2048x2048 images (32768 patches/call)",
        ),
    )

    note = """
    Macro entry (tier 4, native PyTorch composition): composes F.conv2d (cuDNN),
    FP32 F.interpolate (bilinear, align_corners=False, explicit
    scale_factor=((h + 0.1) / edge, (w + 0.1) / edge)), torch.cat, and torch.add
    (no JIT kernel; runs in PyTorch's compiled CUDA/cuDNN kernels during eager-only
    vision prefill). Searched in-tree torch.ops.trtllm, modeling_v2 catalog and
    vision ops (kimi_k31/qwen4_exp/mistral_large4), FlashInfer, SGLang
    (hunyuan_v4_vl.py), and HuggingFace Transformers (hy_v4_vl): no fused kernel
    combines patch Conv2d with HYV4's shifted scale_factor=((h + 0.1) / 128,
    (w + 0.1) / 128) bilinear positional grid interpolation, and both HF and
    SGLang execute eager vision prefill via this same F.conv2d + F.interpolate
    composition. No 2D RoPE is applied (config.json carries dormant rope_2d_*
    keys unused by HF HYV4VLVisionAttention).

    ATen F.interpolate quirk (verified on SM_103): when both h == position_edge
    and w == position_edge (128x128), ATen upsample_bilinear2d short-circuits to
    the unchanged 128x128 grid; whenever either axis differs from 128 (including
    128x64 and 64x128), ATen interpolates both axes with (size + 0.1) / 128
    rather than size=(h, w). Both behaviors match HF HYV4VLVisionPatchEmbed
    bit-for-bit and are mirrored in reference.

    Numerics (SM_103 / NVIDIA GB300): across all 11 CELLS (4 to 32,768 patches,
    2D and 4D inputs, BF16 and FP32 pixel_values, sequence and LongTensor
    grid_thw), bit-identical (torch.equal on int16 view) to verbatim HF
    HYV4VLVisionPatchEmbed; against the single-round FP32 first-principles
    reference, min_cos=0.99999452, rel_l2 in [3.268e-3, 3.316e-3] (~0.84 BF16
    ULP RMS from BF16 intermediate rounding of Conv2d+bias and pos_embed before
    addition), p999=1.5625e-2, max_abs <= 3.125e-2. Negative controls against
    reference show large separation: standard size=(h, w) gives rel_l2=4.090e-2
    (12.4x) at (1, 128, 64) and 7.452e-2 (22.6x) at (1, 32, 48);
    align_corners=True gives 1.264e-1 (38.3x) and 1.919e-1 (58.2x); missing
    CLS row-0 skip gives 6.714e+0 (2035x) and 1.935e-1 (58.6x).

    Silent failures guarded by is_valid (each demonstrated unguarded):
    (1) unpatchified 4D image [1, 3, 32, 32] silently reshaped into 4 scrambled
    patches; (2) broadcastable patch-count mismatch (N=1 vs grid=4 or N=4 vs
    grid=1) silently broadcast by torch.add; (3) missing CLS row [16384, 1152]
    silently truncated via isqrt(16383)=127 (dropping 254 rows); (4) narrow
    position_weight [16385, 1] silently broadcast across hidden_size; (5) a
    zero-frame grid entry silently dropped when remaining grids match N.

    Hard limits: cuDNN/ATen 32-bit element indexing caps output elements at
    2^31 / 1152 = 1,864,135 patches (input 2^31 / 768 = 2,796,202 patches);
    position_weight is fixed at 16385 x 1152 = 18.88M elements; grid sides
    (<= 128) sit far below the FP32 2^24 exact-integer limit. The serving
    envelope max (32,768 patches/call) uses 1.76% of the 2^31 output ceiling.

    Uncertified: architectures other than sm_103; weight dtypes other than
    bfloat16; patch_bias=None; interpolate_mode other than 'bilinear';
    geometries other than (C=3, D=1152, P=16, edge=128); patch counts above
    32,768; CUDA-graph capture (vision tower runs eager-only in prefill).
    """

    def __call__(
        self,
        pixel_values: torch.Tensor,
        patch_weight: torch.Tensor,
        patch_bias: torch.Tensor | None,
        position_weight: torch.Tensor,
        grid_thw: Sequence[Sequence[int]] | torch.Tensor,
        interpolate_mode: str = "bilinear",
    ) -> torch.Tensor:
        _, in_channels, kh, kw = patch_weight.shape
        target_dtype = patch_weight.dtype
        patches = pixel_values.reshape(-1, in_channels, kh, kw).to(dtype=target_dtype)
        embeddings = F.conv2d(patches, patch_weight, patch_bias, stride=(kh, kw)).flatten(1)

        position_edge = math.isqrt(position_weight.shape[0] - 1)
        pos_grid_fp32 = (
            position_weight[1 : position_edge * position_edge + 1]
            .reshape(1, position_edge, position_edge, position_weight.shape[1])
            .permute(0, 3, 1, 2)
            .float()
        )

        pos_list: list[torch.Tensor] = []
        for t, h, w in _normalize_grids(grid_thw):
            pos = _interpolate_pos_grid(pos_grid_fp32, h, w, position_edge, interpolate_mode).to(
                target_dtype
            )
            if t != 1:
                pos = pos.repeat(t, 1)
            pos_list.append(pos)

        position_embeddings = pos_list[0] if len(pos_list) == 1 else torch.cat(pos_list, dim=0)
        return embeddings + position_embeddings

    def reference(
        self,
        pixel_values: torch.Tensor,
        patch_weight: torch.Tensor,
        patch_bias: torch.Tensor | None,
        position_weight: torch.Tensor,
        grid_thw: Sequence[Sequence[int]] | torch.Tensor,
        interpolate_mode: str = "bilinear",
    ) -> torch.Tensor:
        """True-FP32 patch projection + first-principles FP32 bilinear pos_embed, rounded once."""
        out_channels, in_channels, kh, kw = patch_weight.shape
        target_dtype = patch_weight.dtype

        patches = pixel_values.reshape(-1, in_channels * kh * kw).to(dtype=target_dtype).float()
        filters = patch_weight.reshape(out_channels, in_channels * kh * kw).float()
        with true_fp32_matmul():
            embeddings = patches @ filters.t()
        if patch_bias is not None:
            embeddings = embeddings + patch_bias.float()

        position_edge = math.isqrt(position_weight.shape[0] - 1)
        pos_grid_hwc = (
            position_weight[1 : position_edge * position_edge + 1]
            .reshape(position_edge, position_edge, position_weight.shape[1])
            .float()
        )

        pos_list: list[torch.Tensor] = []
        for t, h, w in _normalize_grids(grid_thw):
            if interpolate_mode == "bilinear":
                pos = _bilinear_interpolate_ref(pos_grid_hwc, h, w, position_edge)
            else:
                pos = _interpolate_pos_grid(
                    pos_grid_hwc.permute(2, 0, 1).unsqueeze(0),
                    h,
                    w,
                    position_edge,
                    interpolate_mode,
                )
            if t != 1:
                pos = pos.repeat(t, 1)
            pos_list.append(pos)

        position_embeddings = pos_list[0] if len(pos_list) == 1 else torch.cat(pos_list, dim=0)
        return (embeddings + position_embeddings).to(target_dtype)

    def is_valid(
        self,
        pixel_values: torch.Tensor,
        patch_weight: torch.Tensor,
        patch_bias: torch.Tensor | None,
        position_weight: torch.Tensor,
        grid_thw: Sequence[Sequence[int]] | torch.Tensor,
        interpolate_mode: str = "bilinear",
    ) -> None:
        del patch_bias, interpolate_mode  # validated loudly by F.conv2d / F.interpolate

        out_channels, in_channels, kh, kw = patch_weight.shape
        patch_numel = in_channels * kh * kw
        if pixel_values.dim() == 2:
            one_patch_per_row = pixel_values.shape[1] == patch_numel
        elif pixel_values.dim() == 4:
            one_patch_per_row = tuple(pixel_values.shape[1:]) == (in_channels, kh, kw)
        else:
            one_patch_per_row = False
        if not one_patch_per_row:
            raise ValueError(
                f"each row must be one patch: expected [N, {patch_numel}] or "
                f"[N, {in_channels}, {kh}, {kw}], got {tuple(pixel_values.shape)}"
            )

        if position_weight.dim() != 2 or position_weight.shape[1] != out_channels:
            raise ValueError(
                f"position_weight must have shape [edge**2 + 1, {out_channels}], "
                f"got {tuple(position_weight.shape)}"
            )
        grid_slots = position_weight.shape[0] - 1
        position_edge = math.isqrt(grid_slots) if grid_slots > 0 else 0
        if position_edge == 0 or position_edge * position_edge != grid_slots:
            raise ValueError(
                f"position_weight rows - 1 must be a positive perfect square "
                f"(row 0 is unused CLS + edge x edge grid), got {position_weight.shape[0]}"
            )

        grids = _normalize_grids(grid_thw)
        if not grids:
            raise ValueError("grid_thw must contain at least one (t, h, w) entry")
        total_patches = 0
        for t, h, w in grids:
            if t <= 0 or h <= 0 or w <= 0:
                raise ValueError(f"grid dimensions (t, h, w) must be positive, got {(t, h, w)}")
            total_patches += t * h * w
        if pixel_values.shape[0] != total_patches:
            raise ValueError(
                f"pixel_values patch count ({pixel_values.shape[0]}) must match "
                f"sum(t * h * w) from grid_thw ({total_patches})"
            )


vit_patch_embed = VitPatchEmbed()

__all__ = [
    "HIDDEN_SIZE",
    "NUM_CHANNELS",
    "NUM_POSITIONS",
    "PATCH_SIZE",
    "POSITION_EDGE",
    "VitPatchEmbed",
    "vit_patch_embed",
]
