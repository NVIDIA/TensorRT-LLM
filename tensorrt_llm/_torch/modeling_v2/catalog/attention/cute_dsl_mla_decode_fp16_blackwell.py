# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL FP16/BF16 MLA decode (``trtllm::cute_dsl_mla_decode_fp16_blackwell``)."""

from __future__ import annotations

import math
from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class CuteDslMlaDecodeFp16Blackwell(OpWrapper):
    """Paged FP16/BF16 latent MQA decode on Blackwell CuTe DSL."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=4 seq_len_q=1, 16 heads, page=64, BF16 cache",
            spec=dict(
                heads=16,
                seq_len_q=1,
                kv_lens=(64, 150, 260, 17),
                page_size=64,
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="MTP verify B=3 seq_len_q=4, 16 heads, page=64, BF16 cache",
            spec=dict(
                heads=16, seq_len_q=4, kv_lens=(130, 64, 210), page_size=64, dtype=torch.bfloat16
            ),
        ),
        Cell(
            why="decode B=2 seq_len_q=2, 16 heads, page=128, FP16 cache",
            spec=dict(
                heads=16, seq_len_q=2, kv_lens=(128, 256), page_size=128, dtype=torch.float16
            ),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_mla_decode_fp16_blackwell``. Requires matching FP16 or BF16
    ``q_latent``/``q_rope``/``c_latent``/``c_rope``/``o``, 16-byte-aligned ``page_table`` and
    ``cache_seqs``, float scalar ``softmax_scale``/``output_scale``, and sized ``workspace``.
    """

    def __call__(
        self,
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        c_latent: torch.Tensor,
        c_rope: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqs: torch.Tensor,
        o: torch.Tensor,
        workspace: torch.Tensor,
        num_heads: int,
        seq_len_q: int,
        page_size: int,
        softmax_scale: float,
        output_scale: float,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        torch.ops.trtllm.cute_dsl_mla_decode_fp16_blackwell(
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            page_table,
            cache_seqs,
            o,
            workspace,
            num_heads,
            seq_len_q,
            page_size,
            softmax_scale,
            output_scale,
            max_batch_size,
            softmax_stats,
            kv_bounds,
            block_split_kvs,
        )
        return o

    def reference(
        self,
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        c_latent: torch.Tensor,
        c_rope: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqs: torch.Tensor,
        o: torch.Tensor,
        workspace: torch.Tensor,
        num_heads: int,
        seq_len_q: int,
        page_size: int,
        softmax_scale: float,
        output_scale: float,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del workspace, max_batch_size, softmax_stats, block_split_kvs
        d_latent = q_latent.shape[1]
        batch = cache_seqs.shape[0]
        ql = q_latent.permute(3, 2, 0, 1).float()
        qr = q_rope.permute(3, 2, 0, 1).float()
        q_full = torch.cat([ql, qr], dim=-1)
        cl = c_latent.permute(2, 0, 1).float()
        cr = c_rope.permute(2, 0, 1).float()
        kv_full = torch.cat([cl, cr], dim=-1)
        out = torch.empty(
            (batch, seq_len_q, num_heads, d_latent), dtype=torch.float32, device=ql.device
        )
        lens = cache_seqs.tolist()
        for r in range(batch):
            pages = page_table[: math.ceil(lens[r] / page_size), r].long()
            rows = kv_full[pages].reshape(-1, kv_full.shape[-1])[: lens[r]]
            for s in range(seq_len_q):
                visible = (
                    int(kv_bounds[r * seq_len_q + s].item())
                    if kv_bounds is not None
                    else lens[r] - seq_len_q + 1 + s
                )
                if visible <= 0:
                    out[r, s].zero_()
                    continue
                scores = (q_full[r, s] @ rows[:visible].t()) * softmax_scale
                out[r, s] = (scores.softmax(dim=-1) @ rows[:visible, :d_latent]) * output_scale
        return out.permute(2, 3, 1, 0).to(o.dtype)

    @staticmethod
    def reference_softmax_stats(
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        c_latent: torch.Tensor,
        c_rope: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqs: torch.Tensor,
        num_heads: int,
        seq_len_q: int,
        page_size: int,
        softmax_scale: float,
        kv_bounds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Expected natural-log log-partition per query row ``[B * S_q, H]`` for Helix ``softmax_stats``."""
        batch = cache_seqs.shape[0]
        q_full = torch.cat(
            [q_latent.permute(3, 2, 0, 1).float(), q_rope.permute(3, 2, 0, 1).float()], dim=-1
        )
        kv_full = torch.cat(
            [c_latent.permute(2, 0, 1).float(), c_rope.permute(2, 0, 1).float()], dim=-1
        )
        lse = torch.full(
            (batch * seq_len_q, num_heads), -float("inf"), dtype=torch.float32, device=q_full.device
        )
        lens = cache_seqs.tolist()
        for r in range(batch):
            pages = page_table[: math.ceil(lens[r] / page_size), r].long()
            rows = kv_full[pages].reshape(-1, kv_full.shape[-1])[: lens[r]]
            for s in range(seq_len_q):
                visible = (
                    int(kv_bounds[r * seq_len_q + s].item())
                    if kv_bounds is not None
                    else lens[r] - seq_len_q + 1 + s
                )
                if visible > 0:
                    scores = (q_full[r, s] @ rows[:visible].t()) * softmax_scale
                    lse[r * seq_len_q + s] = scores.logsumexp(dim=-1)
        return lse

    def is_valid(
        self,
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        c_latent: torch.Tensor,
        c_rope: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqs: torch.Tensor,
        o: torch.Tensor,
        workspace: torch.Tensor,
        num_heads: int,
        seq_len_q: int,
        page_size: int,
        softmax_scale: float,
        output_scale: float,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> None:
        del softmax_scale, output_scale, softmax_stats, kv_bounds, block_split_kvs
        import cutlass

        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            CuteDSLNVMlaDecodeBlackwellRunner,
        )

        batch = cache_seqs.shape[0]
        d_latent = q_latent.shape[1]
        assert 0 < batch <= max_batch_size
        assert q_latent.dtype in (torch.float16, torch.bfloat16)
        assert q_latent.dtype == q_rope.dtype == c_latent.dtype == c_rope.dtype == o.dtype
        assert page_table.dtype == torch.int32 and cache_seqs.dtype == torch.int32
        assert page_table.data_ptr() % 16 == 0 and cache_seqs.data_ptr() % 16 == 0, (
            "page_table and cache_seqs must be 16-byte aligned"
        )
        assert c_latent.shape[0] == page_size and c_rope.shape[0] == page_size
        need = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
            num_heads, seq_len_q, d_latent, max_batch_size, cutlass.Float32
        )
        assert workspace.numel() * workspace.element_size() >= need, (
            f"workspace too small: need {need} B, got {workspace.numel() * workspace.element_size()} B"
        )


cute_dsl_mla_decode_fp16_blackwell = CuteDslMlaDecodeFp16Blackwell()
