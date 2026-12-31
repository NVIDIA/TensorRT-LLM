# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell CuTe DSL FP8 MLA decode (``trtllm::cute_dsl_mla_decode_fp8_blackwell``)."""

from __future__ import annotations

import math
from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class CuteDslMlaDecodeFp8Blackwell(OpWrapper):
    """Paged FP8 latent MQA decode on Blackwell CuTe DSL.

    Writes ``o [num_heads, d_latent, seq_len_q, B]`` BF16 in place (and optional
    ``softmax_stats [B * seq_len_q, num_heads, 2]`` FP32 ``(row_max, row_sum)`` when
    ``softmax_stats is not None``).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=4 seq_len_q=1, 16 heads, page=128, FP8 latent cache",
            spec=dict(
                heads=16, seq_len_q=1, kv_lens=(64, 150, 260, 17), page_size=128, helix=False
            ),
        ),
        Cell(
            why="MTP verify B=3 seq_len_q=4, 16 heads, page=64, FP8 cache",
            spec=dict(heads=16, seq_len_q=4, kv_lens=(130, 64, 210), page_size=64, helix=False),
        ),
        Cell(
            why="Helix bounded decode B=2 seq_len_q=3 with softmax_stats output",
            spec=dict(heads=16, seq_len_q=3, kv_lens=(96, 180), page_size=128, helix=True),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.cute_dsl_mla_decode_fp8_blackwell``. Requires ``q_latent`` /
    ``q_rope`` / ``c_latent`` / ``c_rope`` in ``torch.float8_e4m3fn`` with kernel layouts
    ``(H, D, S_q, B)`` and ``(page_size, D, num_pages)``, 16-byte-aligned ``page_table`` and
    ``cache_seqs``, FP32 scalar ``softmax_scale`` / ``output_scale``, and sized ``workspace``.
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
        softmax_scale: torch.Tensor,
        output_scale: torch.Tensor,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        torch.ops.trtllm.cute_dsl_mla_decode_fp8_blackwell(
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
        softmax_scale: torch.Tensor,
        output_scale: torch.Tensor,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del o, workspace, max_batch_size, softmax_stats, block_split_kvs
        d_latent = q_latent.shape[1]
        batch = cache_seqs.shape[0]
        sm_scale = float(softmax_scale.reshape(-1)[0].item())
        out_scale = float(output_scale.reshape(-1)[0].item())
        # Views -> [B, S_q, H, D]
        ql = q_latent.permute(3, 2, 0, 1).float()
        qr = q_rope.permute(3, 2, 0, 1).float()
        q_full = torch.cat([ql, qr], dim=-1)
        # Cache -> [pages, page_size, D]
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
                if kv_bounds is not None:
                    visible = int(kv_bounds[r * seq_len_q + s].item())
                else:
                    visible = lens[r] - seq_len_q + 1 + s
                if visible <= 0:
                    out[r, s].zero_()
                    continue
                scores = (q_full[r, s] @ rows[:visible].t()) * sm_scale
                probs = scores.softmax(dim=-1)
                out[r, s] = (probs @ rows[:visible, :d_latent]) * out_scale
        return out.permute(2, 3, 1, 0).bfloat16()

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
        softmax_scale: torch.Tensor,
        kv_bounds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Expected natural-log log-partition per query row ``[B * S_q, H]`` for Helix ``softmax_stats``."""
        batch = cache_seqs.shape[0]
        sm_scale = float(softmax_scale.reshape(-1)[0].item())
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
                    scores = (q_full[r, s] @ rows[:visible].t()) * sm_scale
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
        softmax_scale: torch.Tensor,
        output_scale: torch.Tensor,
        max_batch_size: int,
        softmax_stats: Optional[torch.Tensor] = None,
        kv_bounds: Optional[torch.Tensor] = None,
        block_split_kvs: Optional[torch.Tensor] = None,
    ) -> None:
        del block_split_kvs
        import cutlass

        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            CuteDSLNVMlaDecodeBlackwellRunner,
        )

        batch = cache_seqs.shape[0]
        d_latent = q_latent.shape[1]
        assert 0 < batch <= max_batch_size
        assert (
            q_latent.dtype == q_rope.dtype == c_latent.dtype == c_rope.dtype == torch.float8_e4m3fn
        )
        assert o.dtype == torch.bfloat16
        assert page_table.dtype == torch.int32 and cache_seqs.dtype == torch.int32
        assert page_table.data_ptr() % 16 == 0 and cache_seqs.data_ptr() % 16 == 0, (
            "page_table and cache_seqs must be 16-byte aligned"
        )
        assert c_latent.shape[0] == page_size and c_rope.shape[0] == page_size
        assert softmax_scale.dtype == torch.float32 and output_scale.dtype == torch.float32
        if kv_bounds is not None:
            assert kv_bounds.shape == (batch * seq_len_q,) and kv_bounds.dtype == torch.int32
        if softmax_stats is not None:
            assert softmax_stats.shape == (batch * seq_len_q, num_heads, 2)
        need = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
            num_heads, seq_len_q, d_latent, max_batch_size, cutlass.Float32
        )
        assert workspace.numel() * workspace.element_size() >= need, (
            f"workspace too small: need {need} B, got {workspace.numel() * workspace.element_size()} B"
        )


cute_dsl_mla_decode_fp8_blackwell = CuteDslMlaDecodeFp8Blackwell()
