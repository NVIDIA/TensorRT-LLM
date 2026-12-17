# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL radix/filtered decode Top-K (`trtllm::cute_dsl_indexer_topk_decode`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


def _ordered_key_fp32(values: torch.Tensor) -> torch.Tensor:
    bits = values.contiguous().view(torch.int32).long()
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF) - 1, bits)


class CuteDslIndexerTopkDecode(OpWrapper):
    """Per-row CuTe DSL radix/filtered Top-K for decode (`trtllm::cute_dsl_indexer_topk_decode`).

    Row `r = b * next_n + t` selects `top_k` indices from `input_values[r, :n_r]` where
    `n_r = seq_lens[b] - next_n + t + 1`. When `n_r <= 0`, `output_indices[r]` is all `-1`;
    when `0 < n_r <= top_k`, `0 .. n_r - 1` followed by `-1`. Order among winners and tie
    resolution at the `top_k`-th value are unspecified. Writes `output_indices` in place and
    returns it.

    Fusion boundary: variable-length decode Top-K selection only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="adaptive mode 1, fp32 short/medium rows, next_n=1, top_k=512",
            spec=dict(
                batch=32,
                next_n=1,
                kv_range=(1500, 4000),
                width=4096,
                top_k=512,
                dtype=torch.float32,
                ties=False,
            ),
        ),
        Cell(
            why="MTP verify next_n=2, top_k=2048, wide 32768-column rows with row padding",
            spec=dict(
                batch=8,
                next_n=2,
                kv_range=(4000, 32000),
                width=32000,
                row_pad=256,
                top_k=2048,
                dtype=torch.float32,
                ties=False,
            ),
        ),
        Cell(
            why="short rows at and below top_k plus empty (n_r <= 0) rows",
            spec=dict(
                batch=4,
                next_n=2,
                kv_range=(1, 2055),
                width=4096,
                top_k=2048,
                dtype=torch.float32,
                ties=False,
            ),
        ),
        Cell(
            why="heavy ties at the k-th value in fp32",
            spec=dict(
                batch=16,
                next_n=1,
                kv_range=(3000, 8000),
                width=8192,
                top_k=512,
                dtype=torch.float32,
                ties=True,
            ),
        ),
        Cell(
            why="bf16 logits path (top_k=1024, width=8192)",
            spec=dict(
                batch=8,
                next_n=1,
                kv_range=(2000, 8000),
                width=8192,
                top_k=1024,
                dtype=torch.bfloat16,
                ties=False,
            ),
        ),
    )

    note = """
    Requires Blackwell (`SM100+`). Mode 1 (`radix_filter_single_pass_multi_cta=True`, default)
    auto-selects among radix-SELECT, single-pass multi-CTA cluster, and single-CTA kernels.
    First call per `(dtype, next_power_of_2(width), top_k)` JIT-compiles via CuTe DSL.

    Silent hazards guarded in `is_valid`:
    - `input_values.data_ptr()` must be aligned to `num_copy_bits // 8` bytes (32B for default 256-bit)
    - `seq_lens` values exceeding `input_values.shape[1]` read out of bounds into subsequent rows
    - `output_indices` must be contiguous int32 `[rows, top_k]`
    - `radix_filter_single_pass_multi_cta=True` forbids `single_pass_multi_cta` / cluster overrides
    """

    def __call__(
        self,
        input_values: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        next_n: int = 1,
        num_copy_bits: int = 256,
        dynamic: bool = True,
        single_pass_multi_cta: bool = False,
        single_pass_multi_cta_cluster: bool = False,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
        radix_filter_single_pass_multi_cta: bool = True,
        wide_fp32_rows: bool = False,
        split_long_rows: bool = False,
    ) -> torch.Tensor:
        torch.ops.trtllm.cute_dsl_indexer_topk_decode(
            input_values,
            seq_lens,
            output_indices,
            top_k,
            next_n,
            num_copy_bits,
            dynamic,
            single_pass_multi_cta,
            single_pass_multi_cta_cluster,
            overflow_policy,
            cache_smem_values,
            radix_filter_single_pass_multi_cta,
            wide_fp32_rows,
            split_long_rows,
        )
        return output_indices

    def reference(
        self,
        input_values: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        next_n: int = 1,
        num_copy_bits: int = 256,
        dynamic: bool = True,
        single_pass_multi_cta: bool = False,
        single_pass_multi_cta_cluster: bool = False,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
        radix_filter_single_pass_multi_cta: bool = True,
        wide_fp32_rows: bool = False,
        split_long_rows: bool = False,
    ) -> torch.Tensor:
        """Return `[rows, top_k]` int32 indices sorted ascending per row without mutating inputs."""
        rows = input_values.shape[0]
        dev = input_values.device
        out = torch.full((rows, top_k), -1, dtype=torch.int32, device=dev)
        for r in range(rows):
            n = int(seq_lens[r // next_n]) - next_n + (r % next_n) + 1
            if n <= 0:
                continue
            if n <= top_k:
                out[r, :n] = torch.arange(n, dtype=torch.int32, device=dev)
                continue
            if input_values.dtype == torch.float32:
                key = _ordered_key_fp32(input_values[r : r + 1, :n])
                order = torch.sort(key, dim=1, descending=True, stable=True).indices[0, :top_k]
            else:
                order = torch.sort(-input_values[r, :n].double(), stable=True).indices[:top_k]
            out[r] = torch.sort(order).values.to(torch.int32)
        return out

    def is_valid(
        self,
        input_values: torch.Tensor,
        seq_lens: torch.Tensor,
        output_indices: torch.Tensor,
        top_k: int,
        next_n: int = 1,
        num_copy_bits: int = 256,
        dynamic: bool = True,
        single_pass_multi_cta: bool = False,
        single_pass_multi_cta_cluster: bool = False,
        overflow_policy: str = "REREAD",
        cache_smem_values: bool = False,
        radix_filter_single_pass_multi_cta: bool = True,
        wide_fp32_rows: bool = False,
        split_long_rows: bool = False,
    ) -> None:
        assert input_values.dim() == 2 and input_values.stride(1) == 1, (
            "input_values must be 2-D with unit column stride"
        )
        align = num_copy_bits // 8
        assert input_values.data_ptr() % align == 0, (
            f"input_values must be {align}-byte aligned for {num_copy_bits}-bit vector loads"
        )
        rows = input_values.shape[0]
        assert seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        assert seq_lens.shape == (rows // next_n,)
        assert output_indices.dtype == torch.int32 and output_indices.is_contiguous()
        assert output_indices.shape == (rows, top_k)
        if seq_lens.numel() > 0:
            assert int(seq_lens.max()) <= input_values.shape[1], (
                f"seq_lens max {int(seq_lens.max())} exceeds input_values width {input_values.shape[1]}"
            )


cute_dsl_indexer_topk_decode = CuteDslIndexerTopkDecode()
