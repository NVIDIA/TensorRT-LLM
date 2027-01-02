# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL FP4 paged indexer MQA logits (`trtllm::cute_dsl_fp4_paged_mqa_logits`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _decode_e2m1(codes_u8: torch.Tensor) -> torch.Tensor:
    table = _E2M1.to(codes_u8.device)
    lo = (codes_u8 & 0xF).long()
    hi = ((codes_u8 >> 4) & 0xF).long()
    lo_v = torch.where((lo & 8) != 0, -table[lo & 7], table[lo & 7])
    hi_v = torch.where((hi & 8) != 0, -table[hi & 7], table[hi & 7])
    return torch.stack((lo_v, hi_v), dim=-1).reshape(*codes_u8.shape[:-1], -1)


def _decode_ue8m0_i32(sf_i32: torch.Tensor, head_dim: int = 128) -> torch.Tensor:
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=sf_i32.device)
    exp = (sf_i32.unsqueeze(-1) >> shifts) & 0xFF
    scale = torch.where(exp > 0, (exp << 23).view(torch.float32), 2.0**-127)
    return scale.repeat_interleave(head_dim // 4, dim=-1)


class CuteDslFp4PagedMqaLogits(OpWrapper):
    """Causal FP4 paged indexer MQA logits ``[B * next_n, max_context_len]``.

    Scores packed E2M1 ``q [B, next_n, H, D/2]`` + packed UE8M0 ``sf_q [B, next_n, H] int32``
    against paged FP4 KV cache ``kv_fused [num_pages, page_size, 1, D/2 + 4]`` and head weights
    ``weights [B * next_n, H]``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=1 next_n=1 page=64, 64 heads, fp32 output",
            spec=dict(batch=1, next_n=1, heads=64, page=64, ctx=256, output_dtype=torch.float32),
        ),
        Cell(
            why="MTP verify B=4 next_n=3 page=32, 64 heads, bf16 output",
            spec=dict(batch=4, next_n=3, heads=32, page=32, ctx=512, output_dtype=torch.bfloat16),
        ),
        Cell(
            why="single-atom page=128 with online SF transpose removed",
            spec=dict(
                batch=2,
                next_n=2,
                heads=64,
                page=128,
                ctx=384,
                remove_online_sf_transpose=True,
                output_dtype=torch.float32,
            ),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits``. ``num_epi_subtiles`` must be
    ``1``, ``2``, or ``4``, and ``schedule_meta`` must match the GPU's SM count (``[SMs + 1, 2]``).
    When ``remove_online_sf_transpose=True`` and ``page == 128``, physical KV scale bytes are
    pre-transposed into UTCCP chunk order; ``reference`` un-permutes them transparently.
    """

    def __call__(
        self,
        q: torch.Tensor,
        sf_q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
        remove_online_sf_transpose: bool = False,
        row_heads: int = 0,
        block_max32_out: Optional[torch.Tensor] = None,
        row_visible: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
            q,
            sf_q,
            kv_fused,
            weights,
            context_lens,
            block_table,
            schedule_meta,
            max_context_len,
            num_epi_subtiles=num_epi_subtiles,
            epi_dtype=epi_dtype,
            output_dtype=output_dtype,
            remove_online_sf_transpose=remove_online_sf_transpose,
            row_heads=row_heads,
            block_max32_out=block_max32_out,
            row_visible=row_visible,
        )

    def reference(
        self,
        q: torch.Tensor,
        sf_q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
        remove_online_sf_transpose: bool = False,
        row_heads: int = 0,
        block_max32_out: Optional[torch.Tensor] = None,
        row_visible: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del schedule_meta, num_epi_subtiles, epi_dtype, row_heads, block_max32_out, row_visible
        batch, next_n, _, half_d = q.shape
        head_dim = half_d * 2
        pages, page = kv_fused.shape[0], kv_fused.shape[1]
        flat = kv_fused.view(torch.uint8).reshape(pages, -1)
        k_codes = flat[:, : page * half_d].reshape(pages, page, half_d)
        k_sf = (
            flat[:, page * half_d : page * (half_d + 4)]
            .contiguous()
            .view(torch.int32)
            .reshape(pages, page)
        )
        if remove_online_sf_transpose and page == 128:
            k_sf = k_sf.reshape(pages, 32, 4).transpose(-1, -2).contiguous().reshape(pages, page)
        q_deq = (_decode_e2m1(q) * _decode_ue8m0_i32(sf_q, head_dim)).double()
        k_deq = (_decode_e2m1(k_codes) * _decode_ue8m0_i32(k_sf, head_dim)).double()

        out = torch.full(
            (batch * next_n, max_context_len), float("nan"), dtype=torch.float64, device=q.device
        )
        for b, n in enumerate(context_lens.tolist()):
            if n <= 0:
                continue
            pids = block_table[b, : (n + page - 1) // page].long()
            k_seq = k_deq[pids].reshape(-1, head_dim)[:n]
            for t in range(next_n):
                row = b * next_n + t
                end = n - next_n + t + 1
                if end <= 0:
                    continue
                dots = (q_deq[b, t] @ k_seq[:end].t()).relu()
                w = weights[row].double().unsqueeze(1)
                out[row, :end] = (dots * w).sum(0)
        return out.to(output_dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        sf_q: torch.Tensor,
        kv_fused: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_meta: torch.Tensor,
        max_context_len: int,
        num_epi_subtiles: int = 1,
        epi_dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype = torch.float32,
        remove_online_sf_transpose: bool = False,
        row_heads: int = 0,
        block_max32_out: Optional[torch.Tensor] = None,
        row_visible: Optional[torch.Tensor] = None,
    ) -> None:
        del (
            epi_dtype,
            output_dtype,
            remove_online_sf_transpose,
            row_heads,
            block_max32_out,
            row_visible,
        )
        assert num_epi_subtiles in (1, 2, 4), (
            f"num_epi_subtiles must be 1, 2, or 4, got {num_epi_subtiles}"
        )
        assert q.dim() == 4 and q.dtype == torch.uint8 and q.is_cuda
        b, next_n, heads, half_d = q.shape
        assert sf_q.shape == (b, next_n, heads) and sf_q.dtype == torch.int32
        assert weights.shape == (b * next_n, heads) and context_lens.shape == (b,)
        assert block_table.dim() == 2 and block_table.shape[0] == b
        assert kv_fused.dim() == 4 and kv_fused.shape[2] == 1 and kv_fused.shape[3] == half_d + 4
        expected = torch.cuda.get_device_properties(q.device).multi_processor_count + 1
        assert tuple(schedule_meta.shape) == (expected, 2), (
            f"schedule_meta must be ({expected}, 2), got {tuple(schedule_meta.shape)}"
        )
        if context_lens.numel():
            assert int(context_lens.max()) <= max_context_len


cute_dsl_fp4_paged_mqa_logits = CuteDslFp4PagedMqaLogits()
