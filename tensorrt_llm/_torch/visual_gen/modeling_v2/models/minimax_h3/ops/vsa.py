# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H3 mixed-modality VSA tile routing shared by routed attention adapters.

The FastH3 inference contract uses 64-token (4, 4, 4) video tiles, dense
text/audio segments, and a learned additive compression gate.
"""

import math
from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@dataclass
class H3VSAMetadata:
    source: torch.Tensor
    inverse: torch.Tensor
    sizes: torch.Tensor
    valid_bits: torch.Tensor
    prefix_tiles: int
    sparsity: float


@dataclass
class H3VSARoutes:
    """Backend-neutral VSA tile selections consumed by block-sparse attention adapters."""

    selected: torch.Tensor
    metadata: H3VSAMetadata


def build_h3_vsa_metadata(segments, sparsity, device):
    if not 0 <= sparsity < 1:
        raise ValueError("VSA sparsity must be in [0, 1).")
    tiles = []
    cursor = 0
    prefix_tiles = 0
    for segment in segments:
        if isinstance(segment, int):
            for start in range(0, segment, 64):
                tiles.append(torch.arange(cursor + start, cursor + min(start + 64, segment)))
                prefix_tiles += 1
            cursor += segment
        else:
            t, h, w = segment
            grid = torch.arange(cursor, cursor + t * h * w).reshape(t, h, w)
            for ti in range(0, t, 4):
                for hi in range(0, h, 4):
                    for wi in range(0, w, 4):
                        tiles.append(grid[ti : ti + 4, hi : hi + 4, wi : wi + 4].flatten())
            cursor += t * h * w
    source = torch.full((len(tiles), 64), -1, dtype=torch.long)
    sizes = torch.tensor([tile.numel() for tile in tiles])
    for index, tile in enumerate(tiles):
        source[index, : tile.numel()] = tile
    source = source.flatten()
    valid = source >= 0
    inverse = torch.empty(cursor, dtype=torch.long)
    inverse[source[valid]] = torch.arange(source.numel())[valid]
    words = (valid.reshape(-1, 32).long() * (1 << torch.arange(32))).sum(-1)
    return H3VSAMetadata(
        source.to(device),
        inverse.to(device),
        sizes.to(device),
        words.to(device=device, dtype=torch.uint32),
        prefix_tiles,
        sparsity,
    )


class H3VideoSparseAttention(OpWrapper):
    """Mixed-modality tile routing with dense prefix rows and learned coarse values."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            "partial video tiles with dense text and audio prefixes",
            dict(segments=(7, 5, (5, 5, 7)), batch=2, sparsity=0.5),
        ),
    )

    def __call__(self, q, k, v, gate, metadata, attention):
        """Execute trained H3 selection, sparse fine attention and coarse merge."""
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or gate.shape != q.shape:
            raise ValueError("H3 VSA requires matching BSHD Q/K/V and compression gate.")
        if q.shape[1] != metadata.inverse.numel():
            raise ValueError("H3 VSA metadata does not match the packed sequence.")
        batch, _, heads, dim = q.shape
        ntiles = metadata.sizes.numel()
        valid = (metadata.source >= 0).view(1, -1, 1, 1)

        def tile_pool(x):
            tiled = x.index_select(1, metadata.source.clamp_min(0)).masked_fill(~valid, 0)
            pooled = tiled.view(batch, ntiles, 64, heads, dim).sum(2, dtype=torch.float32)
            pooled = pooled / metadata.sizes.view(1, -1, 1, 1)
            return tiled, pooled.transpose(1, 2)

        qt, qp = tile_pool(q)
        kt, kp = tile_pool(k)
        vt, vp = tile_pool(v)
        scores = torch.matmul(qp, kp.transpose(-2, -1)) * dim**-0.5
        coarse = torch.matmul(scores.softmax(-1), vp).transpose(1, 2).to(q.dtype)
        prefix = metadata.prefix_tiles
        topk = max(1, math.ceil((1 - metadata.sparsity) * (ntiles - prefix)))
        selected = scores[..., prefix:].topk(topk, dim=-1).indices + prefix
        routes = H3VSARoutes(selected=selected, metadata=metadata)
        fine = attention(
            qt.flatten(2),
            kt.flatten(2),
            vt.flatten(2),
            routes=routes,
        ).view(batch, ntiles * 64, heads, dim)
        fine = fine.index_select(1, metadata.inverse)
        coarse = coarse.index_select(1, metadata.inverse // 64)
        return torch.addcmul(fine, coarse, gate)

    def reference(self, q, k, v, gate, metadata, attention):
        del attention
        indices = metadata.source.view(-1, 64)
        valid = indices >= 0

        def pool(tensor):
            tiles = (
                tensor[:, indices.clamp_min(0)]
                .float()
                .masked_fill(~valid[None, :, :, None, None], 0)
            )
            return (tiles.sum(2) / metadata.sizes[None, :, None, None]).transpose(1, 2)

        qp, kp, vp = map(pool, (q, k, v))
        scores = qp @ kp.transpose(-1, -2) / math.sqrt(q.shape[-1])
        prefix = metadata.prefix_tiles
        count = max(1, math.ceil((1 - metadata.sparsity) * (len(indices) - prefix)))
        select = scores[..., prefix:].topk(count, dim=-1).indices + prefix
        allowed = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, select, True)
        allowed[..., :prefix] = True
        allowed[:, :, :prefix] = True
        token_tile = metadata.inverse // 64
        allowed = allowed.index_select(-2, token_tile).index_select(-1, token_tile)
        qh, kh, vh = [t.double().transpose(1, 2) for t in (q, k, v)]
        logits = qh @ kh.transpose(-1, -2) / math.sqrt(q.shape[-1])
        fine = (logits.masked_fill(~allowed, float("-inf")).softmax(-1) @ vh).transpose(1, 2)
        coarse = (scores.softmax(-1) @ vp).transpose(1, 2).index_select(1, token_tile)
        return torch.addcmul(fine.to(q.dtype), coarse.to(q.dtype), gate)


h3_vsa_attention = H3VideoSparseAttention()
