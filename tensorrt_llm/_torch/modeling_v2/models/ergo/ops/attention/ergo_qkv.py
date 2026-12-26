# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused TP16 QKV projection, QK normalization and local RoPE or global E4M3 append."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.qkv_projection_plan import HEAD_DIM, PAGE, Q_HEADS, ROWS, QkvProjectionPlan
from .ergo_paged_kv import ergo_append_kv
from .ergo_qk_norm import ergo_qk_norm


class ErgoQkv(OpWrapper):
    """Project BF16 rows through column-major weights and normalize with FP32 QK weights.

    Inputs are X [9, 8192], W [8192, 768] and QK scales [2, 128].
    Local layers rotate Q and K using int32 positions [9].
    Global layers write K and V to E4M3 pages [blocks, 1, 32, 128].
    The int32 table [1, 2, pages] maps K and V separately. The int32 length [1] includes the new rows.
    Both paths return BF16 QKV [9, 768].
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="rotate four Q heads and one K head after normalization", spec={"local": True}),
        Cell(why="append K and V across distinct E4M3 pages", spec={"length": 35}),
        Cell(why="leave all pages intact for a padded request", spec={"length": 0}),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        qk_weight: torch.Tensor,
        plan: QkvProjectionPlan,
        *,
        positions: torch.Tensor | None = None,
        pool: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        width: int = ROWS,
    ) -> torch.Tensor:
        return plan.run(x, weight, qk_weight, positions, pool, table, lengths, width)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        qk_weight: torch.Tensor,
        plan: QkvProjectionPlan,
        *,
        positions: torch.Tensor | None = None,
        pool: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        width: int = ROWS,
    ) -> torch.Tensor:
        """Use the original BF16 rounding points. Write the reference pages to the caller's pool."""
        with true_fp32_matmul():
            projected = (x.float() @ weight.float()).to(x.dtype)
        result = ergo_qk_norm.reference(
            projected,
            qk_weight,
            plan.eps,
            Q_HEADS,
            1,
            HEAD_DIM,
            position_ids=positions,
            base=plan.theta,
        )
        if pool is not None:
            assert table is not None and lengths is not None
            empty = lengths[:0]
            expected = ergo_append_kv.reference(
                result,
                pool,
                table,
                lengths,
                empty,
                empty,
                empty,
                context_rows=0,
                gen_q=width,
                max_q=width,
            )
            pool.copy_(expected)
        return result

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        qk_weight: torch.Tensor,
        plan: QkvProjectionPlan,
        *,
        positions: torch.Tensor | None = None,
        pool: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        width: int = ROWS,
    ) -> None:
        assert plan.supports(x, weight) and width == ROWS
        assert qk_weight.dtype == torch.float32 and qk_weight.shape == (2, HEAD_DIM)
        assert qk_weight.device == x.device and qk_weight.is_contiguous()
        assert plan.eps > 0 and plan.theta > 0
        if positions is not None:
            assert pool is table is lengths is None
            assert positions.dtype == torch.int32 and positions.device == x.device
            assert positions.shape == (ROWS,) and positions.is_contiguous()
            return
        assert pool is not None and table is not None and lengths is not None
        assert pool.device == table.device == lengths.device == x.device
        assert pool.dtype == torch.float8_e4m3fn and pool.is_contiguous()
        assert pool.shape[1:] == (1, PAGE, HEAD_DIM)
        assert table.dtype == lengths.dtype == torch.int32
        assert table.ndim == 3 and table.shape[:2] == (1, 2) and table.stride(2) == 1
        assert lengths.shape == (1,)
        length = int(lengths.item())
        assert 0 <= length <= table.shape[2] * PAGE
        if length >= width:
            live = table[0, :, (length - width) // PAGE : (length + PAGE - 1) // PAGE]
            assert int(live.min()) >= 0 and int(live.max()) < pool.shape[0]
            assert live.unique().numel() == live.numel()


ergo_qkv = ErgoQkv()
