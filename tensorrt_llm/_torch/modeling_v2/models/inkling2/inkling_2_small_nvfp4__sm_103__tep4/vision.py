# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vision tower and the multimodal splice's host bookkeeping.

The checkpoint's 23-layer ViT (`model.visual.*`, BF16) and its merger turn an image's tiles (the
input processor's `pixel_values`, one 40x40-pixel tile per placeholder token) into one row of the
text width per tile, which the core writes over the normalized embedding of the tile's
placeholder. Per image, the tower runs on its class token and its patches:

    embed       patch embedding + interpolated position grid, a class token in front
                (`inkling2_vision_embed`), then LayerNorm
    23 x        x += ls_1 * out_proj(attention(rope(q), rope(k), v)) of LayerNorm(x)
                x += ls_2 * fc2(gelu(fc1(LayerNorm(x))))
                attention within the image only (`inkling2_vision_attention`), 2-D rotary on q
                and k (`inkling2_vision_rope`), exact GELU
    merger      the class token dropped, each tile's 2x2 patches concatenated, then
                proj_out(gelu(proj_in(.))), no biases

The tower is replicated: every rank holds all of it (625 MiB) and runs it on the images whose
tiles the step computes, and every rank gets the same rows. It runs eagerly, on the forward's
stream, before the decoder's first layer; a decode step carries no image, so a captured CUDA
graph never contains it. A call's time grows faster than its largest image's tiles, so admission
refuses an image with a side over `MAX_IMAGE_SIDE` pixels.

The shell calls `multimodal_embeds` on every step and the executor calls `validate_request` on
every new request; both read only the host side of the payload.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from itertools import accumulate
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._utils import maybe_pin_memory

from ..config import MAX_IMAGE_SIDE, VISION_ROPE_THETA, InklingVisionDims
from ..ops.vision.inkling2_vision_attention import inkling2_vision_attention
from ..ops.vision.inkling2_vision_embed import inkling2_vision_embed, patch_positions, tile_grids
from ..ops.vision.inkling2_vision_rope import inkling2_vision_rope

#: Tensors under `multimodal_data` the executor moves to the device. The grid stays on the host:
#: the tower reads it there, and on the device every read would synchronize.
DEVICE_PATHS = ("image.pixel_values",)


class VisionTower:
    """The ViT and merger over one step's images; see the module docstring.

    `w` is the core's weight table after load (the `vis_*` entries of `weights.py`).
    """

    def __init__(self, w, dims: InklingVisionDims) -> None:
        self.dims = dims
        self.dtype = torch.bfloat16
        self._w = SimpleNamespace(
            patch=w["vis_patch"],
            pos=w["vis_pos"],
            cls=w["vis_cls"],
            pre_w=w["vis_pre_norm_w"],
            pre_b=w["vis_pre_norm_b"],
            proj_in=w["vis_proj_in"].t(),
            proj_out=w["vis_proj_out"].t(),
        )
        self._layers = [
            SimpleNamespace(
                ln1_w=w[f"vis{b}_ln1_w"],
                ln1_b=w[f"vis{b}_ln1_b"],
                qkv=w[f"vis{b}_qkv"].t(),
                qkv_b=w[f"vis{b}_qkv_b"],
                out=w[f"vis{b}_out"].t(),
                out_b=w[f"vis{b}_out_b"],
                ls1=w[f"vis{b}_ls1"],
                ln2_w=w[f"vis{b}_ln2_w"],
                ln2_b=w[f"vis{b}_ln2_b"],
                fc1=w[f"vis{b}_fc1"].t(),
                fc1_b=w[f"vis{b}_fc1_b"],
                fc2=w[f"vis{b}_fc2"].t(),
                fc2_b=w[f"vis{b}_fc2_b"],
                ls2=w[f"vis{b}_ls2"],
            )
            for b in range(dims.num_layers)
        ]

    def __call__(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """`pixel_values` `[tiles, 40, 40, 3]` bf16 on the device, `grid_thw` `[images, 3]` on the
        host -> `[tiles, text_hidden]` bf16, one row per tile in the order of `pixel_values`."""
        d, w = self.dims, self._w
        assert pixel_values.is_cuda and pixel_values.dtype == self.dtype, (
            "pixel_values reach the tower as bf16 on the device"
        )
        assert not grid_thw.is_cuda, "image_grid_thw stays on the host; see DEVICE_PATHS"
        grids = tile_grids(grid_thw)
        merge = d.merge_size
        device = pixel_values.device

        # Host-side layout: each image's segment is its class token, then its patches.
        patches = patch_positions(grids, merge)
        lengths = [rows * cols * merge * merge for rows, cols in grids]
        segments = [n + 1 for n in lengths]
        positions = torch.zeros(sum(segments), 2, dtype=torch.int64)
        keep = torch.empty(sum(lengths), dtype=torch.int64)
        start = row = 0
        for n in lengths:
            positions[row + 1 : row + 1 + n] = patches[start : start + n] + 1
            keep[start : start + n] = torch.arange(row + 1, row + 1 + n)
            start += n
            row += n + 1
        positions = maybe_pin_memory(positions).to(device, non_blocking=True)
        keep = maybe_pin_memory(keep).to(device, non_blocking=True)

        x = inkling2_vision_embed(
            pixel_values, grid_thw, w.patch, w.pos, w.cls, merge, d.posemb_grid_size
        )
        x = F.layer_norm(x, (d.hidden_size,), w.pre_w, w.pre_b, d.layer_norm_eps)
        rows = x.shape[0]
        for layer in self._layers:
            h = F.layer_norm(x, (d.hidden_size,), layer.ln1_w, layer.ln1_b, d.layer_norm_eps)
            qkv = cublas_mm(h, layer.qkv, layer.qkv_b).view(rows, 3, d.num_heads, d.head_dim)
            q, k = inkling2_vision_rope(qkv[:, 0], qkv[:, 1], positions, VISION_ROPE_THETA)
            a = inkling2_vision_attention(q, k, qkv[:, 2], segments)
            x = x + layer.ls1 * cublas_mm(a, layer.out, layer.out_b)
            h = F.layer_norm(x, (d.hidden_size,), layer.ln2_w, layer.ln2_b, d.layer_norm_eps)
            m = cublas_mm(F.gelu(cublas_mm(h, layer.fc1, layer.fc1_b)), layer.fc2, layer.fc2_b)
            x = x + layer.ls2 * m
        merged = x.index_select(0, keep).reshape(-1, d.merged_width)
        return cublas_mm(F.gelu(cublas_mm(merged, w.proj_in)), w.proj_out)


# ------------------------------------------------------------------- the shell's side ---


def multimodal_embeds(tower: Optional[VisionTower], kwargs: dict):
    """The tower's rows for this step's images and the token rows they replace, as `(rows,
    mm_token_indices)`, or None when the step carries no image.

    `multimodal_params` holds one entry per context request with images (not one per request, so
    it is never zipped with the batch). A request whose prompt is split over steps (chunked
    prefill) has `multimodal_runtime`: its rows already computed (`num_cached_mm_tokens`) and those
    in this step (`num_mm_tokens_in_chunk`). The tower runs on the images that hold the step's
    rows (`_images_of_chunk`), and the step keeps its slice. An image's rows depend on the other
    images of a call only through the rounding of the tower's GEMMs: cuBLASLt picks a GEMM's
    kernel by the call's row count (`cublas_mm`). So a step computes no image it does not read.

    `mm_token_indices` names every row of the step's context tokens that holds the placeholder
    id, in ascending order. A request without images can hold that id too, as a plain token: a
    prompt of token ids skips the input processor, and the executor's startup requests draw
    random ids. Such a row keeps its token embedding (`_rows_of_image_requests`).
    """
    mm_params = kwargs.get("multimodal_params") or []
    rows, with_rows = [], []
    for params in mm_params:
        image = (getattr(params, "multimodal_data", None) or {}).get("image")
        if image is None:
            continue
        runtime = getattr(params, "multimodal_runtime", None)
        if runtime is not None and int(runtime.num_mm_tokens_in_chunk) == 0:
            continue
        assert tower is not None, "a request with images reached a model built without its tower"
        pixel_values, grid_thw = image["pixel_values"], image["image_grid_thw"]
        if runtime is None:
            embeds = tower(pixel_values, grid_thw)
        else:
            start, count = int(runtime.num_cached_mm_tokens), int(runtime.num_mm_tokens_in_chunk)
            images, tiles, total = _images_of_chunk(grid_thw, start, count)
            assert int(runtime.total_embeds_in_request) == total, (
                f"the executor counts {runtime.total_embeds_in_request} placeholder rows for the "
                f"request and its images hold {total} tiles"
            )
            embeds = tower(pixel_values[tiles], grid_thw[images])
            assert embeds.shape[0] == tiles.stop - tiles.start, (embeds.shape, tiles)
            embeds = embeds[start - tiles.start : start - tiles.start + count]
        rows.append(embeds)
        with_rows.append((params, embeds.shape[0]))
    if not rows:
        return None
    vision = rows[0] if len(rows) == 1 else torch.cat(rows)
    mm_token_indices = kwargs.get("mm_token_indices")
    assert mm_token_indices is not None, (
        "the executor shipped images without mm_token_indices; the shell's "
        "`multimodal_token_ids` makes it compute them"
    )
    if mm_token_indices.shape[0] != vision.shape[0]:
        mm_token_indices = _rows_of_image_requests(mm_token_indices, with_rows)
    return vision, mm_token_indices


def _images_of_chunk(grid_thw: torch.Tensor, start: int, count: int) -> tuple[slice, slice, int]:
    """The images that hold tiles `[start, start + count)` of a request, with `count` at least 1:
    the slice of those images, the slice of all their tiles, and the request's tiles in total.
    Reads the host's grid only."""
    ends = list(accumulate(rows * cols for rows, cols in tile_grids(grid_thw)))
    assert 0 <= start < start + count <= ends[-1], (start, count, ends[-1])
    first = bisect_right(ends, start)
    last = bisect_left(ends, start + count)
    begin = ends[first - 1] if first else 0
    return slice(first, last + 1), slice(begin, ends[last]), ends[-1]


def _rows_of_image_requests(mm_token_indices: torch.Tensor, with_rows: list) -> torch.Tensor:
    """The entries of `mm_token_indices` that lie in the requests with images. `with_rows` holds,
    per such request, its `MultimodalParams` and how many rows the tower made for it in this step.

    A request's tokens start at `input_ids_start_offset` in the step, and its placeholder rows
    are the first ones from there; with `multimodal_runtime`, they end before the request's chunk
    does. Reads the indices back to the host, so only a step that needs it calls this.
    """
    indices = mm_token_indices.tolist()
    kept = []
    for params, count in with_rows:
        start = int(params.input_ids_start_offset)
        first = bisect_left(indices, start)
        own = indices[first : first + count]
        runtime = getattr(params, "multimodal_runtime", None)
        end = None
        if runtime is not None:
            end = start + int(runtime.chunk_end_pos) - int(runtime.past_seen_token_num)
        found = len(own) if end is None else sum(row < end for row in own)
        assert found == count, (
            f"the request at row {start} of the step has {count} rows from the tower and "
            f"{found} placeholder rows"
        )
        kept.extend(own)
    return torch.tensor(kept, dtype=mm_token_indices.dtype, device=mm_token_indices.device)


def validate_request(tower: Optional[VisionTower], request) -> None:
    """Admission check, run by the executor on every new request. A request with images that the
    step would assert on fails here, as that request's own error. Reads only the host side of
    the payload; a request without images returns at once."""
    data = getattr(request, "py_multimodal_data", None) or {}
    image = data.get("image")
    if image is None:
        return
    if tower is None:
        raise ValueError(
            "Inkling2: this model was built without its vision tower (disable_mm_encoder); it "
            "takes text only"
        )
    pixel_values, grid_thw = image.get("pixel_values"), image.get("image_grid_thw")
    if pixel_values is None or grid_thw is None:
        raise ValueError(
            f"Inkling2: an image payload holds pixel_values and image_grid_thw; got {sorted(image)}"
        )
    tile = tower.dims.tile_size
    if pixel_values.dim() != 4 or tuple(pixel_values.shape[1:]) != (tile, tile, 3):
        raise ValueError(
            f"Inkling2: pixel_values must be [tiles, {tile}, {tile}, 3]; got "
            f"{list(pixel_values.shape)}"
        )
    if (
        grid_thw.dim() != 2
        or grid_thw.shape[1] != 3
        or (grid_thw[:, 0] != 1).any()
        or (grid_thw[:, 1:] < 1).any()
    ):
        raise ValueError(
            "Inkling2: image_grid_thw must be [images, 3] of (1, rows, columns), with at least "
            "one row and one column"
        )
    max_side_tiles = math.ceil(MAX_IMAGE_SIDE / tile)
    for item, (_, rows, cols) in enumerate(grid_thw.tolist()):
        if max(rows, cols) > max_side_tiles:
            raise ValueError(
                f"Inkling2: image {item} has {rows}x{cols} tiles of {tile} pixels; an image's "
                f"side is at most {MAX_IMAGE_SIDE} pixels, so send it at a lower resolution"
            )
    tiles = int(grid_thw[:, 1:].prod(-1).sum())
    if tiles != pixel_values.shape[0]:
        raise ValueError(
            f"Inkling2: image_grid_thw describes {tiles} tiles and pixel_values holds "
            f"{pixel_values.shape[0]}"
        )
    cumsum = data.get("multimodal_embed_mask_cumsum")
    if cumsum is not None and int(cumsum[-1]) != tiles:
        raise ValueError(
            f"Inkling2: the prompt holds {int(cumsum[-1])} image placeholders and its images "
            f"{tiles} tiles"
        )
