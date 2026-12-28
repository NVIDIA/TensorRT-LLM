# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged BF16 K/V scatter into HND attention pools for token-sparse attention."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import triton_qsa_paged_kv_store
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS


class QsaPagedKvStoreBf16(OpWrapper):
    """Write BF16 K/V rows into an HND paged pool indexed by lifecycle slots."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows across aligned, mid-page and unallocated (-1) positions",
            spec=dict(
                hkv=1,
                head_dim=256,
                tokens_per_block=32,
                pages=16,
                slots=4,
                width=8,
                segments=((0, 1), (31, 1), (32, 1), (65, 1)),
                unallocated_row=3,
            ),
        ),
        Cell(
            why="prefill rows writing into strided multi-layer HND planes",
            spec=dict(
                hkv=1,
                head_dim=256,
                tokens_per_block=32,
                pages=24,
                slots=4,
                width=8,
                segments=((0, 64), (16, 48)),
                slot_pages=6,
                layer=2,
            ),
        ),
    )

    def __call__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        triton_qsa_paged_kv_store(
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=request_indices,
            logical_positions=logical_positions,
            block_table=block_table,
            tokens_per_block=tokens_per_block,
        )
        return k_cache, v_cache

    def reference(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_pages = k_cache.shape[0]
        num_requests, table_width = block_table.shape
        for row, (req, pos) in enumerate(
            zip(request_indices.tolist(), logical_positions.tolist(), strict=True)
        ):
            if req < 0 or req >= num_requests or pos < 0:
                continue
            col, slot = divmod(pos, tokens_per_block)
            if col >= table_width:
                continue
            page = int(block_table[req, col].item())
            if page < 0 or page >= num_pages:
                continue
            k_cache[page, :, slot, :] = k[row]
            v_cache[page, :, slot, :] = v[row]
        return k_cache, v_cache

    def is_valid(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> None:
        assert k.ndim == 3 and v.shape == k.shape
        assert k_cache.ndim == 4 and v_cache.shape == k_cache.shape
        assert k.dtype == v.dtype == k_cache.dtype == v_cache.dtype
        assert k.dtype in (torch.bfloat16, torch.float16)
        assert k_cache.shape[1] == k.shape[1] and k_cache.shape[2] == tokens_per_block
        assert k_cache.shape[3] == k.shape[2]
        assert block_table.ndim == 2 and block_table.dtype == torch.int32
        assert request_indices.shape == (k.shape[0],) and logical_positions.shape == (k.shape[0],)
        assert request_indices.dtype in (torch.int32, torch.int64)
        assert logical_positions.dtype in (torch.int32, torch.int64)
        assert request_indices.is_contiguous() and logical_positions.is_contiguous()


qsa_paged_kv_store_bf16 = QsaPagedKvStoreBf16()
