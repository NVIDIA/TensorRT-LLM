# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Inkling 2 vision tower in plain torch, step for step as transformers 5.23's
`Inkling2VisionModel.forward` computes it, from checkpoint-named tensors.

The pinned transformers has no Inkling 2 model, so the target's tests compare against this; a
check outside CI compares this with transformers 5.23 itself. Like transformers it runs in bf16:
`nn.Linear` products, the position term's fp32 weighted sum rounded once, fp32 rotary, SDPA per
image, bf16 residual updates.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

#: transformers' default `rope_theta`, which the checkpoint does not override.
ROPE_THETA = 10000.0


def _axis_taps(index, size, side):
    """transformers' `_interpolation_axis_taps_weights` for bilinear, align_corners False."""
    index = index.to(torch.float32)
    src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw = floor.long()[:, None] + offsets
    taps = raw.clamp(0, side - 1)
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    return taps, weights


def interpolation_indices_and_weights(patch_grid_thw, side, merge):
    """transformers' `get_vision_interpolation_indices_and_weights` (bilinear, merge order)."""
    counts = patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]
    heights = torch.repeat_interleave(patch_grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(patch_grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum())) - starts) % (heights * widths)
    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row, col = block_row * merge + in_row, block_col * merge + in_col
    h_taps, h_w = _axis_taps(row, heights, side)
    w_taps, w_w = _axis_taps(col, widths, side)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4)
    return indices, weights


def position_ids(patch_grid_thw, merge):
    """transformers' `get_vision_position_ids`: (row, column) per patch, merge order."""
    out = []
    for t, h, w in patch_grid_thw.tolist():
        rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shape = (h // merge, merge, w // merge, merge)
        rows = rows.reshape(shape).transpose(1, 2).flatten()
        cols = cols.reshape(shape).transpose(1, 2).flatten()
        out.append(torch.stack([rows, cols], dim=-1).repeat(t, 1))
    return torch.cat(out)


def _rotate_pairwise(x):
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


def reference_tower(t: dict, vision, pixel_values, image_grid_thw) -> torch.Tensor:
    """`t`: the checkpoint's `model.visual.*` tensors on the device; `vision`: an
    `InklingVisionDims`; `pixel_values` `[tiles, 40, 40, 3]`; `image_grid_thw` `[images, 3]` on the
    host. Returns `[tiles, text_hidden]` bf16."""
    v = vision
    merge, patch, side = v.merge_size, v.patch_size, v.posemb_grid_size
    heads, head_dim, hidden = v.num_heads, v.head_dim, v.hidden_size
    device = pixel_values.device
    b, e = "model.visual.backbone", "model.visual.backbone.embeddings"
    patch_grid_thw = image_grid_thw.cpu() * torch.tensor([1, merge, merge])
    patches_per_image = patch_grid_thw.prod(-1)
    num_patches = pixel_values.shape[0] * merge**2
    image_ids = torch.arange(1, patch_grid_thw.shape[0] + 1)
    patch_index = torch.arange(num_patches) + torch.repeat_interleave(image_ids, patches_per_image)
    patch_index = patch_index.to(device)

    x = pixel_values.to(torch.bfloat16)
    patches = x.reshape(-1, merge, patch, merge, patch, x.shape[-1]).transpose(2, 3)
    patch_embeddings = F.linear(patches.reshape(num_patches, -1), t[f"{e}.patch_embedding.weight"])
    indices, weights = interpolation_indices_and_weights(patch_grid_thw, side, merge)
    table = t[f"{e}.position_embedding"]
    position = (table[indices.to(device)] * weights.to(device)[:, :, None]).sum(1)
    patch_embeddings = patch_embeddings + position.to(torch.bfloat16)
    cls = (t[f"{e}.class_embedding"] + t[f"{e}.cls_position_embedding"]).to(torch.bfloat16)
    h = cls.repeat(num_patches + patch_grid_thw.shape[0], 1)
    h[patch_index] = patch_embeddings
    eps = v.layer_norm_eps
    h = F.layer_norm(h, (hidden,), t[f"{b}.ln_pre.weight"], t[f"{b}.ln_pre.bias"], eps)

    rows = h.shape[0]
    pos = position_ids(patch_grid_thw, merge).to(device)
    pos = pos.new_zeros(rows, 2).index_copy(0, patch_index, pos + 1)
    half = head_dim // 2
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, half, 2, dtype=torch.float) / half))
    freqs = pos[..., None].float() * inv_freq.to(device)
    cos = torch.cat([freqs.cos()[:, 1], freqs.cos()[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
    sin = torch.cat([freqs.sin()[:, 1], freqs.sin()[:, 0]], dim=-1).repeat_interleave(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    lengths = (patches_per_image + 1).tolist()

    for layer in range(v.num_layers):
        p = f"{b}.layers.{layer}"
        a = f"{p}.self_attn"
        residual = h
        y = F.layer_norm(h, (hidden,), t[f"{p}.ln_1.weight"], t[f"{p}.ln_1.bias"], eps)
        q, k, vv = (
            F.linear(y, t[f"{a}.{n}_proj.weight"], t[f"{a}.{n}_proj.bias"]).view(
                rows, heads, head_dim
            )
            for n in "qkv"
        )
        q = (q.float() * cos + _rotate_pairwise(q.float()) * sin).to(torch.bfloat16)
        k = (k.float() * cos + _rotate_pairwise(k.float()) * sin).to(torch.bfloat16)
        outs = []
        chunks = (torch.split(z.transpose(0, 1), lengths, dim=1) for z in (q, k, vv))
        for qs, ks, vs in zip(*chunks):
            outs.append(F.scaled_dot_product_attention(qs[None], ks[None], vs[None])[0])
        attn = torch.cat(outs, dim=1).transpose(0, 1).reshape(rows, hidden)
        attn = F.linear(attn, t[f"{a}.out_proj.weight"], t[f"{a}.out_proj.bias"])
        h = residual + t[f"{p}.ls_1.gamma"] * attn
        residual = h
        y = F.layer_norm(h, (hidden,), t[f"{p}.ln_2.weight"], t[f"{p}.ln_2.bias"], eps)
        y = F.gelu(F.linear(y, t[f"{p}.mlp.c_fc.weight"], t[f"{p}.mlp.c_fc.bias"]))
        y = F.linear(y, t[f"{p}.mlp.c_proj.weight"], t[f"{p}.mlp.c_proj.bias"])
        h = residual + t[f"{p}.ls_2.gamma"] * y

    merged = h[patch_index].reshape(-1, merge * merge * hidden)
    y = F.gelu(F.linear(merged, t["model.visual.proj_in.weight"]))
    return F.linear(y, t["model.visual.proj_out.weight"])
