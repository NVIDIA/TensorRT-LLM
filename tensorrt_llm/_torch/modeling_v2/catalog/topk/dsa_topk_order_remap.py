# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL DSA top-k ascending key-order sort + paged MLA KV-pool remap in one launch."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.attention.kernels.blackwell.dsa_topk_order_remap import (
    dsa_topk_order_remap_into,
)

from .._op import Arch, Cell, OpWrapper


class DsaTopkOrderRemap(OpWrapper):
    """Sort each row's request-local top-k key positions ascending (``-1`` last) and remap
    to physical MLA KV-pool rows: ``block_table[req_id[r], tok // block_size] * stride_factor +
    layer_id * block_size + (tok % block_size)``, ``-1`` for out-of-range/negative pages.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=1, K=2048, page=64, 40k context with unused -1 slots",
            spec=dict(rows=1, requests=1, k=2048, block_size=64, kv_len=40_000, invalid=548),
        ),
        Cell(
            why="mid-batch B=8 next_n=4 (32 rows), K=2048, page=64, 190k context",
            spec=dict(rows=32, requests=8, k=2048, block_size=64, kv_len=190_000, invalid=0),
        ),
        Cell(
            why="long context multi-segment bitmap (>262k keys), K=512, page=128",
            spec=dict(rows=4, requests=2, k=512, block_size=128, kv_len=350_000, invalid=32),
        ),
        Cell(
            why="non-power-of-two K=384 (96 threads, tail-bounded bitmap clear), page=64",
            spec=dict(rows=2, requests=2, k=384, block_size=64, kv_len=20_000, invalid=16),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.attention.kernels.blackwell.dsa_topk_order_remap``. Requires
    duplicate-free int32 CUDA ``token_indices [rows, K]`` (``K % 128 == 0``, ``128 <= K <= 4096``,
    16-byte aligned rows), power-of-two ``block_size``, int32 ``req_id [rows]``, and int32
    ``block_table [num_requests, width]``.
    """

    def __call__(
        self,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        token_indices: torch.Tensor,
        block_size: int,
        num_topk_tokens: int,
        stride_factor: int,
        layer_id: int,
    ) -> torch.Tensor:
        out = torch.empty(
            token_indices.shape[0], num_topk_tokens, dtype=torch.int32, device=token_indices.device
        )
        return dsa_topk_order_remap_into(
            token_indices, out, req_id, block_table, block_size, stride_factor, layer_id
        )

    def reference(
        self,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        token_indices: torch.Tensor,
        block_size: int,
        num_topk_tokens: int,
        stride_factor: int,
        layer_id: int,
    ) -> torch.Tensor:
        unused = torch.iinfo(torch.int32).max
        keyed = torch.where(token_indices < 0, unused, token_indices)
        ordered = keyed.sort(dim=-1).values
        ordered = torch.where(ordered == unused, -1, ordered)
        tok = ordered[:, :num_topk_tokens].long()
        page = tok.clamp_min(0) // block_size
        valid_page = page < block_table.shape[1]
        req = req_id.long()[:, None].expand_as(tok)
        base = block_table[req, page.clamp(max=block_table.shape[1] - 1)].long()
        rows = base * stride_factor + tok.clamp_min(0) % block_size + layer_id * block_size
        valid = (tok >= 0) & valid_page & (base >= 0)
        return torch.where(valid, rows, torch.full_like(rows, -1)).int()

    def is_valid(
        self,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        token_indices: torch.Tensor,
        block_size: int,
        num_topk_tokens: int,
        stride_factor: int,
        layer_id: int,
    ) -> None:
        assert token_indices.dtype == torch.int32 and token_indices.dim() == 2
        assert num_topk_tokens == token_indices.shape[1], "kernel writes whole rows"
        k = num_topk_tokens
        assert k % 128 == 0 and 128 <= k <= 4096, f"top-k width {k} not supported"
        assert token_indices.stride(1) == 1 and token_indices.data_ptr() % 16 == 0
        assert token_indices.shape[0] <= 1 or token_indices.stride(0) % 4 == 0
        assert block_size > 0 and (block_size & (block_size - 1)) == 0, "power-of-two pages"
        assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
        assert req_id.dim() == 1 and req_id.dtype == torch.int32
        assert req_id.shape[0] == token_indices.shape[0]
        if req_id.numel() == 0:
            return
        assert 0 <= int(req_id.min()) and int(req_id.max()) < block_table.shape[0], (
            "req_id out of bounds"
        )
        ordered = torch.where(token_indices < 0, -1, token_indices).sort(dim=-1).values
        dup = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
        assert not bool(dup.any()), "token_indices contains duplicate positions in a row"
        assert int(token_indices.max()) < torch.iinfo(torch.int32).max
        largest = int(block_table.max()) * stride_factor + (layer_id + 1) * block_size
        assert largest < 2**31, "pool rows overflow int32"


dsa_topk_order_remap = DsaTopkOrderRemap()
