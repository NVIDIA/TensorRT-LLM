# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL FP8 paged indexer MQA logits (`trtllm::cute_dsl_fp8_paged_mqa_logits`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

SCHEDULE_BLOCK_KV = 64


class CuteDslFp8PagedMqaLogits(OpWrapper):
    """Causal FP8 paged indexer MQA logits ``[B * next_n, max_context_len]``.

    Scores ``q [B, next_n, H, D]`` (``float8_e4m3fn``) against packed paged FP8 K cache
    ``kv_fused [num_pages, page_size, 1, D + 4]`` (D E4M3 bytes + 4 FP32 scale bytes per key)
    and head weights ``weights [B * next_n, H]`` with ``ReLU`` activation:
    ``sum_h weights[r, h] * relu(q[r, h] @ (k_j * scale_j))``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=1 next_n=1 page=32, 128-dim 64 heads",
            spec=dict(batch=1, next_n=1, heads=64, head_dim=128, page=32, ctx=256),
        ),
        Cell(
            why="MTP verify B=4 next_n=3 page=64, 128-dim 64 heads",
            spec=dict(batch=4, next_n=3, heads=64, head_dim=128, page=64, ctx=512),
        ),
        Cell(
            why="mid-batch B=8 next_n=2 page=32, 32 heads",
            spec=dict(batch=8, next_n=2, heads=32, head_dim=128, page=32, ctx=384),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits``. ``schedule_meta`` must come from
    ``deep_gemm.get_paged_mqa_logits_metadata`` built for the active GPU's SM count (shape
    ``[SMs + 1, 2]``): a mismatched SM count silently produces wrong logits or faults.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        acc_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
            q,
            kv_fused,
            weights,
            context_lens,
            block_table,
            schedule_meta,
            max_context_len,
            num_epi_subtiles,
            epi_dtype,
            acc_dtype,
            output_dtype,
        )

    @staticmethod
    def unpack_cache(kv_fused: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract ``(k_codes uint8 [pages, page, D], k_scale fp32 [pages, page])``."""
        pages, page = kv_fused.shape[0], kv_fused.shape[1]
        flat = kv_fused.view(torch.uint8).reshape(pages, -1)
        k = flat[:, : page * head_dim].reshape(pages, page, head_dim)
        k_scale = flat[:, page * head_dim : page * (head_dim + 4)].contiguous()
        return k, k_scale.view(torch.float32).reshape(pages, page)

    def reference(
        self,
        q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        acc_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        del schedule_meta, num_epi_subtiles, epi_dtype, acc_dtype
        batch, next_n, _, head_dim = q.shape
        page = kv_fused.shape[1]
        k_pages, s_pages = self.unpack_cache(kv_fused, head_dim)
        out = torch.full(
            (batch * next_n, max_context_len), float("nan"), dtype=torch.float64, device=q.device
        )
        for b, n in enumerate(context_lens.tolist()):
            if n <= 0:
                continue
            pages = block_table[b, : (n + page - 1) // page].long()
            k = (
                k_pages[pages]
                .reshape(-1, head_dim)[:n]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .double()
            )
            s = s_pages[pages].reshape(-1)[:n].double()
            for t in range(next_n):
                row = b * next_n + t
                end = n - next_n + t + 1
                if end <= 0:
                    continue
                dots = (q[b, t].float().double() @ k[:end].t()).relu()
                w = weights[row].double().unsqueeze(1)
                out[row, :end] = (dots * w).sum(0) * s[:end]
        return out.to(output_dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        acc_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
    ) -> None:
        del num_epi_subtiles, epi_dtype, acc_dtype, output_dtype
        assert q.dim() == 4 and q.dtype == torch.float8_e4m3fn and q.is_cuda
        b, next_n, heads, head_dim = q.shape
        assert weights.shape == (b * next_n, heads) and context_lens.shape == (b,)
        assert block_table.dim() == 2 and block_table.shape[0] == b
        assert kv_fused.dim() == 4 and kv_fused.shape[2] == 1
        expected = torch.cuda.get_device_properties(q.device).multi_processor_count + 1
        assert tuple(schedule_meta.shape) == (expected, 2), (
            f"schedule_meta must be ({expected}, 2) for this GPU's SM count, got {tuple(schedule_meta.shape)}"
        )
        if context_lens.numel():
            assert int(context_lens.max()) <= max_context_len, (
                f"context_len {int(context_lens.max())} exceeds max_context_len {max_context_len}"
            )


cute_dsl_fp8_paged_mqa_logits = CuteDslFp8PagedMqaLogits()
