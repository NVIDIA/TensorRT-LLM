# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Global decode and fixed-width verification on separate unit-scale FP8 K/V pages."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify import CONTEXT_TILE_ROWS, MAX_UNITS, PagedVerifyPlan

# A full 128-tile launch and up to 64 more tiles for a long query chunk.
MAX_CONTEXT_TILES = MAX_UNITS + MAX_UNITS // 2


class ErgoPagedVerify(OpWrapper):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="attention DP with a padded sequence", spec=dict(batch=12, rows=9, kv_heads=8)),
        Cell(why="attention DP with one decode request", spec=dict(batch=1, rows=1, kv_heads=8)),
        Cell(
            why="one shared context head with 128 causal tiles",
            spec=dict(batch=128, rows=16, kv_heads=1),
        ),
        Cell(
            why="a shared context head with a partial second launch",
            spec=dict(batch=149, rows=16, kv_heads=1),
        ),
        Cell(why="one TP16 verify request", spec=dict(batch=1, rows=9, kv_heads=1, group=4)),
        Cell(
            why="single TP16 verify with padding, a short block, a merge and stage reuse",
            # More than eight pages per CTA forces reuse of the two 128-token stages on 152 SMs.
            spec=dict(
                batch=1, rows=9, kv_heads=1, group=4, single_tep16=True, lengths=(0, 9, 300, 38913)
            ),
        ),
        Cell(why="padded TP16 decode", spec=dict(batch=3, rows=1, kv_heads=1, group=4)),
        Cell(
            why="one BF16 query distinguishable from its E4M3 rounding",
            spec=dict(batch=1, rows=1, kv_heads=1),
        ),
        Cell(
            why="two local KV heads, one more request than a warp and a partial page",
            spec=dict(batch=33, rows=9, kv_heads=2),
        ),
        Cell(
            why="two batched partitions including padded requests",
            spec=dict(batch=56, rows=9, kv_heads=1),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        plan: PagedVerifyPlan,
    ) -> torch.Tensor:
        return plan.run(q, pool, table, lengths, out)

    def is_valid(
        self,
        q: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        plan: PagedVerifyPlan,
    ) -> None:
        assert q.is_cuda and all(
            t.device == q.device for t in (pool, table, lengths, out, plan.workspace)
        )
        assert q.dtype == out.dtype == torch.bfloat16 and pool.dtype == torch.float8_e4m3fn
        assert (
            pool.ndim == 4 and pool.shape[1:] == (plan.kv_heads, 32, 128) and pool.is_contiguous()
        )
        assert lengths.ndim == 1 and lengths.dtype == table.dtype == torch.int32
        assert table.ndim == 3 and table.shape[:2] == (lengths.numel(), 2) and table.stride(-1) == 1
        assert (
            q.shape
            == out.shape
            == (lengths.numel() * plan.rows, plan.heads_per_kv * plan.kv_heads, 128)
        )
        assert q.stride(0) % 128 == 0 and q.stride()[1:] == (128, 1) and out.is_contiguous()
        assert all(t.data_ptr() % 32 == 0 for t in (q, out, pool))
        if plan.rows == CONTEXT_TILE_ROWS:
            assert 0 < lengths.numel() <= MAX_CONTEXT_TILES and table.size(2) <= 32768
        for i, size in enumerate(lengths.tolist()):
            assert size == 0 or plan.rows <= size <= table.size(-1) * 32
            if size:
                pages = table[i, :, : (size + 31) // 32]
                assert (pages >= 0).all() and (pages < pool.size(0)).all()

    def reference(
        self,
        q: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        plan: PagedVerifyPlan,
    ) -> torch.Tensor:
        result = torch.zeros_like(out)
        for i, length in enumerate(lengths.tolist()):
            if length == 0:
                continue
            count = (length + 31) // 32
            k, v = (
                pool.view(torch.uint8)[table[i, j, :count].long()]
                .view(pool.dtype)
                .transpose(1, 2)
                .reshape(-1, plan.kv_heads, 128)[:length]
                .double()
                for j in (0, 1)
            )
            rows = slice(i * plan.rows, (i + 1) * plan.rows)
            queries = q[rows].reshape(plan.rows, plan.kv_heads, plan.heads_per_kv, 128).double()
            scores = torch.einsum("rhgd,thd->rhgt", queries, k) * 128**-0.5
            end = length - plan.rows + torch.arange(plan.rows, device=q.device)
            causal = torch.arange(length, device=q.device) <= end[:, None]
            prob = scores.masked_fill(~causal[:, None, None, :], -torch.inf).softmax(-1)
            result[rows] = torch.einsum("rhgt,thd->rhgd", prob, v).reshape_as(q[rows]).to(q.dtype)
        return result


ergo_paged_verify = ErgoPagedVerify()
