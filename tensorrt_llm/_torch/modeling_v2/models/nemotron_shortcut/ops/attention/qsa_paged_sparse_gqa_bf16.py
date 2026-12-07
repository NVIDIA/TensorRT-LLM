# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paged BF16 token-sparse GQA over HND attention pools, with batch-invariant single-split mode."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import (
    _qsa_paged_sparse_gqa_splitk_kernel,
    triton_qsa_paged_sparse_gqa,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS


class QsaPagedSparseGqaBf16(OpWrapper):
    """Run token-sparse GQA over HND BF16 KV pages referenced by logical token indices."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="split-K decode over strided multi-layer HND BF16 pages with padding (-1) entries",
            spec=dict(
                rows=4,
                heads_q=8,
                hkv=1,
                head_dim=256,
                tokens_per_block=32,
                pages=24,
                topk=128,
                slot_pages=6,
                layer=2,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="single-split batch-invariant mode produces identical reduction order across batch sizes",
            spec=dict(
                rows=8,
                heads_q=8,
                hkv=1,
                head_dim=256,
                tokens_per_block=32,
                pages=24,
                topk=128,
                slot_pages=6,
                layer=2,
                batch_invariant=True,
            ),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        if not batch_invariant:
            return triton_qsa_paged_sparse_gqa(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                block_table=block_table,
                selected_tokens=selected_tokens,
                request_indices=request_indices,
                tokens_per_block=tokens_per_block,
                softmax_scale=softmax_scale,
            )
        rows, num_q_heads, head_dim = q.shape
        output = torch.empty_like(q)
        if rows == 0:
            return output
        num_kv_heads = k_cache.shape[1]
        group_size = num_q_heads // num_kv_heads
        block_m = max(16, triton.next_power_of_2(group_size))
        block_n = 64
        num_tiles = triton.cdiv(selected_tokens.shape[1], block_n)
        _qsa_paged_sparse_gqa_splitk_kernel[(rows, num_kv_heads, 1)](
            q,
            k_cache,
            v_cache,
            block_table,
            selected_tokens,
            request_indices,
            output,
            output,
            output,
            softmax_scale,
            rows,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            block_table.stride(0),
            block_table.stride(1),
            selected_tokens.stride(0),
            selected_tokens.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            NUM_CACHE_PAGES=k_cache.shape[0],
            NUM_REQUESTS=block_table.shape[0],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            NUM_QUERY_HEADS=num_q_heads,
            TOKENS_PER_BLOCK=tokens_per_block,
            TOPK=selected_tokens.shape[1],
            NUM_SPLITS=1,
            NUM_TILES=num_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            USE_PDL=False,
            num_warps=2,
            num_stages=2,
        )
        return output

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        del batch_invariant
        rows, num_q_heads, head_dim = q.shape
        num_kv_heads = k_cache.shape[1]
        group_size = num_q_heads // num_kv_heads
        num_pages = k_cache.shape[0]
        num_requests, table_width = block_table.shape
        out = torch.zeros_like(q)
        for r in range(rows):
            req = int(request_indices[r].item())
            if req < 0 or req >= num_requests:
                continue
            valid_pages = []
            valid_slots = []
            for pos in selected_tokens[r].tolist():
                if pos < 0:
                    continue
                col, slot = divmod(pos, tokens_per_block)
                if col >= table_width:
                    continue
                page = int(block_table[req, col].item())
                if 0 <= page < num_pages:
                    valid_pages.append(page)
                    valid_slots.append(slot)
            if not valid_pages:
                continue
            p_idx = torch.tensor(valid_pages, device=q.device, dtype=torch.long)
            s_idx = torch.tensor(valid_slots, device=q.device, dtype=torch.long)
            k = k_cache[p_idx, :, s_idx, :].float()  # [S, Hkv, D]
            v = v_cache[p_idx, :, s_idx, :].float()
            for kv_h in range(num_kv_heads):
                qh = q[r, kv_h * group_size : (kv_h + 1) * group_size].float()  # [G, D]
                scores = (qh @ k[:, kv_h].T) * softmax_scale
                probs = torch.softmax(scores, dim=-1)
                out[r, kv_h * group_size : (kv_h + 1) * group_size] = (probs @ v[:, kv_h]).to(
                    q.dtype
                )
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        selected_tokens: torch.Tensor,
        request_indices: torch.Tensor,
        tokens_per_block: int,
        softmax_scale: float,
        *,
        batch_invariant: bool = False,
    ) -> None:
        del batch_invariant
        assert q.ndim == 3 and q.dtype in (torch.bfloat16, torch.float16)
        assert k_cache.ndim == 4 and v_cache.shape == k_cache.shape
        assert k_cache.dtype == v_cache.dtype == q.dtype
        assert k_cache.shape[2] == tokens_per_block and k_cache.shape[3] == q.shape[2]
        assert q.shape[1] % k_cache.shape[1] == 0
        assert block_table.ndim == 2 and block_table.dtype == torch.int32
        assert selected_tokens.ndim == 2 and selected_tokens.dtype == torch.int32
        assert selected_tokens.shape[0] == q.shape[0] and selected_tokens.shape[1] > 0
        assert request_indices.shape == (q.shape[0],) and request_indices.is_contiguous()
        assert softmax_scale > 0


qsa_paged_sparse_gqa_bf16 = QsaPagedSparseGqaBf16()
