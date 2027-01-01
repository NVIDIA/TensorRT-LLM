# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal context attention on BF16 pages staged from a unit-scale E4M3 cache."""

import torch

from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
    trtllm_gen_paged_context,
)
from tensorrt_llm._torch.attention.backends.fmha.utils import pdl_wait_barrier
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def prepare_plane_table(ids: torch.Tensor, capacity: int, *, enable_pdl: bool) -> torch.Tensor:
    """Build both planes once per step. V starts after the entire allocated K plane."""
    table = torch.stack((ids, ids + capacity), dim=1)
    if table.is_cuda:
        pdl_wait_barrier(table, enable_pdl=enable_pdl)
    return table


class ErgoPagedPrefill(OpWrapper):
    """Read BF16 scratch with one page-index row per query segment and contiguous K and V planes."""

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
        kv: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        trtllm_gen_paged_context(
            q,
            kv.flatten(0, 1),
            table,
            lengths,
            cu_q,
            cu_kv,
            max_q,
            max_kv,
            out,
            causal=True,
        )
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> None:
        assert q.is_cuda and all(
            t.device == q.device for t in (kv, table, lengths, cu_q, cu_kv, out)
        )
        assert q.dtype == kv.dtype == out.dtype == torch.bfloat16
        assert kv.ndim == 5 and kv.size(0) == 2 and kv.shape[3:] == (32, 128) and kv.is_contiguous()
        assert (
            q.ndim == 3
            and q.shape[2] == 128
            and (kv.size(2), q.size(1)) in ((1, 4), (1, 8), (2, 16), (8, 64))
            and out.shape == q.shape
            and out.is_contiguous()
        )
        assert q.stride(-1) == 1 and q.stride(-2) == q.size(-1)
        assert all(
            t.dtype == torch.int32 and t.is_contiguous() for t in (table, lengths, cu_q, cu_kv)
        )
        assert table.ndim == 3 and table.shape[:2] == (lengths.numel(), 2) and lengths.ndim == 1
        assert lengths.numel() > 0
        assert cu_q.shape == cu_kv.shape == (1 + lengths.numel(),)
        assert 0 < max_q <= max_kv
        assert table.size(2) == 4 * ((max_kv + 127) // 128)
        keys, values = table.unbind(1)
        assert ((keys >= 0) & (keys < kv.size(1))).all()
        assert torch.equal(values, keys + kv.size(1))
        for row, length in zip(keys.unbind(), lengths.tolist(), strict=True):
            assert 0 < length <= max_kv
            last = (length - 1) // kv.size(3)
            assert (row[last:] == row[last]).all()

    def reference(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        k, v = kv.unbind()
        offsets = cu_q.tolist()
        pieces = []
        for i, length in enumerate(lengths.tolist()):
            begin, end = offsets[i : i + 2]
            indices = table[i, 0, : (length + k.size(2) - 1) // k.size(2)].long()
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
