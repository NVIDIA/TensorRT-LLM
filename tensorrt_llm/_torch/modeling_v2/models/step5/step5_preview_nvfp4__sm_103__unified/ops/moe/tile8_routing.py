# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local routing tables for the pre-routed TRT-Gen tile-8 runner."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.step5_tile8_routing_cute import step5_tile8_tables


class Tile8Routing(OpWrapper):
    """Map global top-8 IDs to the current rank's 88 experts in token order.

    Returns expanded-to-permuted indices (-1 for remote slots), inverse token IDs (-1 for padding),
    local expert and exclusive row limit per tile, tile count and padded row count.
    The GEMMs use the first `count` tiles. The inverse map also covers GEMM1's speculative read.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("one mask word and a partial second tile", dict(rows=12, offset=0)),
        Cell("cross the first mask word", dict(rows=33, offset=88)),
        Cell("last rank at maximum capacity", dict(rows=128, offset=264)),
    )

    def __call__(self, ids: torch.Tensor, offset: int, use_pdl: bool) -> list[torch.Tensor]:
        return step5_tile8_tables(ids, offset, use_pdl)

    def is_valid(self, ids: torch.Tensor, offset: int, use_pdl: bool) -> None:
        assert ids.is_cuda and ids.dtype == torch.int32 and ids.is_contiguous()
        assert ids.ndim == 2 and 1 <= ids.shape[0] <= 128 and ids.shape[1] == 8
        assert offset in (0, 88, 176, 264)
        ordered = ids.sort(dim=1).values
        local = (ordered[:, 1:] >= offset) & (ordered[:, 1:] < offset + 88)
        assert not (local & (ordered[:, 1:] == ordered[:, :-1])).any(), "duplicate local expert"

    def reference(self, ids: torch.Tensor, offset: int, use_pdl: bool) -> list[torch.Tensor]:
        """Enumerate each local expert's tokens, padding its last tile to eight rows."""
        flat = ids.cpu().flatten()
        e2p = torch.full_like(flat, -1)
        p2t = torch.full((8 * flat.numel(),), -1, dtype=torch.int32)
        experts, limits = [], []
        for expert in range(88):
            picks = torch.where(flat == offset + expert)[0]
            start = len(experts) * 8
            size = picks.numel()
            e2p[picks] = torch.arange(start, start + size, dtype=torch.int32)
            p2t[start : start + size] = (picks // 8).int()
            for row in range(0, size, 8):
                experts.append(expert)
                limits.append(start + min(row + 8, size))
        count = len(experts)
        return [
            ids.new_tensor(v)
            for v in (
                e2p.tolist(),
                p2t[: 8 * count].tolist(),
                experts,
                limits,
                [count],
                [8 * count],
            )
        ]


tile8_routing = Tile8Routing()
