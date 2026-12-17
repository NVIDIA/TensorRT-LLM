# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hint-free self-sampling GVR decode Top-K (`selfsampling_topk_run_varlen`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_varlen as _run_varlen

from .._op import Arch, Cell, OpWrapper


def _ordered_key_fp32(values: torch.Tensor) -> torch.Tensor:
    bits = values.contiguous().view(torch.int32).long()
    return torch.where(bits < 0, -(bits & 0x7FFFFFFF) - 1, bits)


class SelfsamplingTopkRunVarlen(OpWrapper):
    """Per-row self-sampling GVR Top-K over variable-length decode prefixes.

    Row `r = b * next_n + t` selects the `k` (`indices.shape[1]`) largest values from
    `logits[r, :n_r]` where `n_r = (kv_lens[b] - next_n + t + 1) // compress_ratio`.
    Rows with `n_r <= k` receive `0 .. n_r - 1` followed by `-1`. With `deterministic=True`
    (fp32 only), ties break toward the smaller index and `sorting="ascending"` sorts rows
    ascending. Writes `indices` (and optional `values`) in place and returns `indices`.

    Fusion boundary: variable-length Top-K selection over `[rows, >= max_n_r]` logits only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode next_n=1, cr=1, fp32 deterministic ascending, 16 requests",
            spec=dict(
                batch=16,
                next_n=1,
                compress_ratio=1,
                kv_range=(3000, 9000),
                width=16384,
                top_k=2048,
                dtype=torch.float32,
                deterministic=True,
                sorting="ascending",
            ),
        ),
        Cell(
            why="MTP verify next_n=4, cr=1, fp32 non-deterministic with wide row stride",
            spec=dict(
                batch=8,
                next_n=4,
                compress_ratio=1,
                kv_range=(4000, 12000),
                width=12000,
                row_stride=12288,
                top_k=2048,
                dtype=torch.float32,
                deterministic=False,
                sorting=None,
            ),
        ),
        Cell(
            why="short rows straddling top_k (2040..2060) with -1 tail padding",
            spec=dict(
                batch=4,
                next_n=4,
                compress_ratio=1,
                kv_range=(2040, 2060),
                width=4096,
                top_k=2048,
                dtype=torch.float32,
                deterministic=True,
                sorting=None,
            ),
        ),
        Cell(
            why="compressed cr=4 (DSv4-style), next_n=4, fp32 deterministic",
            spec=dict(
                batch=4,
                next_n=4,
                compress_ratio=4,
                kv_range=(8000, 16000),
                width=4096,
                top_k=1024,
                dtype=torch.float32,
                deterministic=True,
                sorting=None,
            ),
        ),
        Cell(
            why="bf16 logits path with row stride multiple of 8",
            spec=dict(
                batch=8,
                next_n=1,
                compress_ratio=1,
                kv_range=(2500, 6000),
                width=8192,
                top_k=2048,
                dtype=torch.bfloat16,
                deterministic=False,
                sorting=None,
            ),
        ),
    )

    note = """
    CUDA-graph safe when `max_seq_len` is provided (avoids the host `kv_lens.max()` read);
    warm up before capture so the route launcher is compiled.

    Silent hazards guarded in `is_valid`:
    - `kv_lens.max() // compress_ratio > logits.shape[1]`: kernel reads past the row
    - `max_seq_len is not None and kv_lens.max() > max_seq_len`: truncates the sampling envelope
    - `kv_lens.min() < 0`: negative length produces corrupt row bounds
    """

    def __call__(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int = 1,
        compress_ratio: int = 1,
        values: Optional[torch.Tensor] = None,
        max_seq_len: Optional[int] = None,
        workspace: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        sorting: Optional[str] = None,
        wide_cta_rows: bool = False,
        pdl: bool = False,
        r_cap: int = 0,
        finalize: Optional[dict] = None,
    ) -> torch.Tensor:
        _run_varlen(
            logits,
            kv_lens,
            indices,
            next_n=next_n,
            compress_ratio=compress_ratio,
            values=values,
            max_seq_len=max_seq_len,
            workspace=workspace,
            deterministic=deterministic,
            sorting=sorting,
            wide_cta_rows=wide_cta_rows,
            pdl=pdl,
            r_cap=r_cap,
            finalize=finalize,
        )
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int = 1,
        compress_ratio: int = 1,
        values: Optional[torch.Tensor] = None,
        max_seq_len: Optional[int] = None,
        workspace: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        sorting: Optional[str] = None,
        wide_cta_rows: bool = False,
        pdl: bool = False,
        r_cap: int = 0,
        finalize: Optional[dict] = None,
    ) -> torch.Tensor:
        """Return `[rows, k]` int32 top-k indices sorted ascending per row without mutating inputs."""
        rows, k = indices.shape
        out = torch.full((rows, k), -1, dtype=torch.int32, device=logits.device)
        cshift = 0 if compress_ratio == 1 else 2
        for r in range(rows):
            n = (int(kv_lens[r // next_n]) - next_n + (r % next_n) + 1) >> cshift
            if n <= 0:
                continue
            if n <= k:
                out[r, :n] = torch.arange(n, dtype=torch.int32, device=logits.device)
                continue
            if logits.dtype == torch.float32:
                key = _ordered_key_fp32(logits[r : r + 1, :n])
                order = torch.sort(key, dim=1, descending=True, stable=True).indices[0, :k]
            else:
                order = torch.sort(-logits[r, :n].double(), stable=True).indices[:k]
            out[r] = torch.sort(order).values.to(torch.int32)
        return out

    def is_valid(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int = 1,
        compress_ratio: int = 1,
        values: Optional[torch.Tensor] = None,
        max_seq_len: Optional[int] = None,
        workspace: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        sorting: Optional[str] = None,
        wide_cta_rows: bool = False,
        pdl: bool = False,
        r_cap: int = 0,
        finalize: Optional[dict] = None,
    ) -> None:
        if kv_lens.numel() > 0:
            kv_min = int(kv_lens.min())
            kv_max = int(kv_lens.max())
            assert kv_min >= 0, f"kv_lens must be non-negative, got min={kv_min}"
            assert (kv_max // compress_ratio) <= logits.shape[1], (
                f"kv_lens max {kv_max} (compressed {kv_max // compress_ratio}) exceeds logits width {logits.shape[1]}"
            )
            if max_seq_len is not None:
                assert kv_max <= max_seq_len, (
                    f"kv_lens max {kv_max} exceeds max_seq_len={max_seq_len}"
                )


selfsampling_topk_run_varlen = SelfsamplingTopkRunVarlen()
