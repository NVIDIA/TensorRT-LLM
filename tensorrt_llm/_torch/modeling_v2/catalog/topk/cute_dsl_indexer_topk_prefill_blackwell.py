# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL radix prefill Top-K (`trtllm::cute_dsl_indexer_topk_prefill_blackwell`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper
from .cute_dsl_indexer_topk_decode import _ordered_key_fp32


class CuteDslIndexerTopkPrefillBlackwell(OpWrapper):
    """Per-row CuTe DSL radix Top-K for prefill windows (`[row_starts[r], row_ends[r])`).

    Writes local window-relative column indices (`col - row_starts[r]`) into pre-allocated
    `output_indices` (`[num_rows, top_k]` int32) and returns it. Rows whose window length
    `len <= top_k` get `0 .. len - 1` followed by `-1`.

    Fusion boundary: variable-window prefill Top-K selection only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="zero row_starts, mixed short and long rows at top_k=512, width 4096 fp32",
            spec=dict(
                rows=32, width=4096, top_k=512, row_start_offset=0, dtype=torch.float32, ties=False
            ),
        ),
        Cell(
            why="non-zero row_starts (packed requests), top_k=2048, width 8192 fp32",
            spec=dict(
                rows=16,
                width=8192,
                top_k=2048,
                row_start_offset=1024,
                dtype=torch.float32,
                ties=False,
            ),
        ),
        Cell(
            why="all short windows (len <= top_k) with empty window (len=0)",
            spec=dict(
                rows=8,
                width=2048,
                top_k=1024,
                row_start_offset=512,
                dtype=torch.float32,
                ties=False,
                all_short=True,
            ),
        ),
        Cell(
            why="heavy ties at the k-th value in fp32",
            spec=dict(
                rows=16, width=4096, top_k=512, row_start_offset=0, dtype=torch.float32, ties=True
            ),
        ),
        Cell(
            why="bf16 logits path, width 8192, top_k=2048",
            spec=dict(
                rows=8, width=8192, top_k=2048, row_start_offset=0, dtype=torch.bfloat16, ties=False
            ),
        ),
    )

    note = """
    Requires Blackwell (`SM100+`) and CuTe DSL. First call per `(dtype, next_power_of_2(cols),
    top_k)` JIT-compiles via CuTe DSL.

    Silent hazards guarded in `is_valid`:
    - `input_values` must be contiguous `[num_rows, num_cols]` and aligned to `num_copy_bits // 8` bytes
    - `0 <= row_starts[r] <= row_ends[r] <= input_values.shape[1]`: out-of-range windows read
      adjacent rows or past the allocation
    - `output_indices` must be contiguous int32 `[num_rows, top_k]`
    """

    def __call__(
        self,
        input_values: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        num_copy_bits: int = 256,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
    ) -> torch.Tensor:
        torch.ops.trtllm.cute_dsl_indexer_topk_prefill_blackwell(
            input_values,
            row_starts,
            row_ends,
            output_indices,
            top_k,
            num_copy_bits,
            overflow_policy,
            cache_smem_values,
        )
        return output_indices

    def reference(
        self,
        input_values: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        num_copy_bits: int = 256,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
    ) -> torch.Tensor:
        """Return `[num_rows, top_k]` window-local int32 indices sorted ascending per row."""
        rows = input_values.shape[0]
        dev = input_values.device
        out = torch.full((rows, top_k), -1, dtype=torch.int32, device=dev)
        for r in range(rows):
            lo, hi = int(row_starts[r]), int(row_ends[r])
            length = max(hi - lo, 0)
            if length == 0:
                continue
            if length <= top_k:
                out[r, :length] = torch.arange(length, dtype=torch.int32, device=dev)
                continue
            window = input_values[r : r + 1, lo:hi]
            if input_values.dtype == torch.float32:
                order = torch.sort(
                    _ordered_key_fp32(window), dim=1, descending=True, stable=True
                ).indices[0, :top_k]
            else:
                order = torch.sort(-window[0].double(), stable=True).indices[:top_k]
            out[r] = torch.sort(order).values.to(torch.int32)
        return out

    def is_valid(
        self,
        input_values: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        num_copy_bits: int = 256,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
    ) -> None:
        assert input_values.dim() == 2 and input_values.is_contiguous(), (
            "input_values must be contiguous 2-D"
        )
        align = num_copy_bits // 8
        assert input_values.data_ptr() % align == 0, (
            f"input_values must be {align}-byte aligned for {num_copy_bits}-bit vector loads"
        )
        rows = input_values.shape[0]
        assert row_starts.dtype == torch.int32 and row_starts.is_contiguous()
        assert row_ends.dtype == torch.int32 and row_ends.is_contiguous()
        assert row_starts.shape == (rows,) and row_ends.shape == (rows,)
        assert output_indices.dtype == torch.int32 and output_indices.is_contiguous()
        assert output_indices.shape == (rows, top_k)
        if rows > 0:
            assert bool((row_starts >= 0).all()) and bool((row_starts <= row_ends).all()), (
                "every window needs 0 <= row_starts <= row_ends"
            )
            assert int(row_ends.max()) <= input_values.shape[1], (
                f"row_ends max {int(row_ends.max())} exceeds input_values width {input_values.shape[1]}"
            )


cute_dsl_indexer_topk_prefill_blackwell = CuteDslIndexerTopkPrefillBlackwell()
