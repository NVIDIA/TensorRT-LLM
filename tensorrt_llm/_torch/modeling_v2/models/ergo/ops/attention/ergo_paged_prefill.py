# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal context attention on BF16 pages staged from a unit-scale E4M3 cache."""

import flashinfer
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class ErgoPagedPrefill(OpWrapper):
    """BF16 query rows and HND scratch pages; one shared K/V page-index row per query segment."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="attention DP over two cached prefixes",
            spec=dict(q=(7, 31), kv=(68, 98), kv_heads=8),
        ),
        Cell(why="TP16 page boundary", spec=dict(q=(16, 17), kv=(32, 65), group=4)),
        Cell(
            why="a one-row suffix whose two keys distinguish BF16 from E4M3 queries",
            spec=dict(q=(1,), kv=(2,)),
        ),
        Cell(
            why="ragged chunks over reused prefixes with different last pages",
            spec=dict(q=(33, 17), kv=(81, 65), kv_heads=2),
        ),
        Cell(
            why="a later query tile and a short chunk sharing the staged history",
            spec=dict(q=(256, 33), kv=(2048, 2081), shared=True),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
        enable_pdl: bool,
    ) -> torch.Tensor:
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=(k, v),
            workspace_buffer=workspace,
            block_tables=table,
            seq_lens=lengths,
            max_q_len=max_q,
            max_kv_len=max_kv,
            bmm1_scale=q.size(-1) ** -0.5,
            bmm2_scale=1.0,
            batch_size=lengths.numel(),
            cum_seq_lens_q=cu_q,
            cum_seq_lens_kv=cu_kv,
            window_left=-1,
            out=out,
            kv_layout="HND",
            enable_pdl=enable_pdl,
            causal=True,
            multi_ctas_kv_counter_buffer=counter,
        )
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
        enable_pdl: bool,
    ) -> None:
        assert q.is_cuda and all(
            t.device == q.device
            for t in (k, v, table, lengths, cu_q, cu_kv, out, workspace, counter)
        )
        assert q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        assert (
            k.shape == v.shape
            and k.ndim == 4
            and k.size(1) in (1, 2, 8)
            and k.shape[2:] == (32, 128)
            and k.is_contiguous()
            and v.is_contiguous()
        )
        assert (
            q.ndim == 3
            and q.shape[2] == 128
            and (k.size(1), q.size(1)) in ((1, 4), (1, 8), (2, 16), (8, 64))
            and out.shape == q.shape
            and out.is_contiguous()
        )
        assert q.stride(-1) == 1 and q.stride(-2) == q.size(-1)
        assert all(
            t.dtype == torch.int32 and t.is_contiguous() for t in (table, lengths, cu_q, cu_kv)
        )
        assert table.ndim == 2 and table.size(0) == lengths.numel() > 0 and lengths.ndim == 1
        assert cu_q.shape == cu_kv.shape == (1 + lengths.numel(),)
        assert 0 < max_q <= max_kv
        assert table.size(1) == 4 * ((max_kv + 127) // 128)
        assert ((table >= 0) & (table < k.size(0))).all()
        for row, length in zip(table.unbind(), lengths.tolist(), strict=True):
            assert 0 < length <= max_kv
            last = (length - 1) // k.size(2)
            assert (row[last:] == row[last]).all()
        assert (
            workspace.dtype == counter.dtype == torch.uint8
            and workspace.is_contiguous()
            and counter.is_contiguous()
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
        enable_pdl: bool,
    ) -> torch.Tensor:
        offsets = cu_q.tolist()
        pieces = []
        for i, length in enumerate(lengths.tolist()):
            begin, end = offsets[i : i + 2]
            indices = table[i, : (length + k.size(2) - 1) // k.size(2)].long()
            keys, values = (
                x[indices].transpose(1, 2).reshape(-1, k.size(1), 128)[:length].double()
                for x in (k, v)
            )
            query = (
                q[begin:end].double().reshape(end - begin, k.size(1), q.size(1) // k.size(1), 128)
            )
            scores = torch.einsum("rhgd,thd->rhgt", query, keys) * q.size(-1) ** -0.5
            right = length - (end - begin) + torch.arange(end - begin, device=q.device)
            visible = torch.arange(length, device=q.device)[None, :] <= right[:, None]
            prob = scores.masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
            pieces.append(
                torch.einsum("rhgt,thd->rhgd", prob, values).reshape_as(q[begin:end]).to(q.dtype)
            )
        return torch.cat(pieces)


ergo_paged_prefill = ErgoPagedPrefill()
