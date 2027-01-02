# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless family OpWrappers for single-request vocab-sharded DSpark verification bookkeeping."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.spec.dspark_verify_bookkeeping import finish_single_verify, prepare_single_verify


class K31PrepareSingleVerify(OpWrapper):
    """Fused single-request DSpark verify preparation: dummy-slot masking, int32 draft cast, and RNG offset.

    Args:
        logits: ``[rows, width]`` FP32 or BF16 local vocab-shard logits with ``rows >= K + 1`` and unit inner stride.
        drafts: ``[1, K]`` contiguous int32 / int64 draft token IDs.
        slots: ``[1]`` int32 / int64 request batch slot ID.
        offsets: ``[>= 1]`` int64 per-request RNG offsets.
        dummy: positive dummy-slot row ID to zero-mask, or 0 to disable masking.
        rng_delta: integer offset added to ``offsets[0]`` for the acceptance RNG slot.
    Returns:
        ``(filtered_logits [1, K + 1, width], drafts_i32 [1, K], accept_offset [1])``.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TP16 K=7 active request, BF16 shard width 10240, int64 drafts",
            spec=dict(
                k=7,
                width=10240,
                dtype="bf16",
                is_dummy=False,
                draft_dtype="i64",
                extra_rows=0,
                padded_stride=0,
            ),
        ),
        Cell(
            why="TP16 K=7 dummy padding request with NaN/Inf, FP32 shard width 10240",
            spec=dict(
                k=7,
                width=10240,
                dtype="fp32",
                is_dummy=True,
                draft_dtype="i32",
                extra_rows=4,
                padded_stride=0,
            ),
        ),
        Cell(
            why="TP16 K=7 non-contiguous padded row stride, BF16 shard width 10240",
            spec=dict(
                k=7,
                width=10240,
                dtype="bf16",
                is_dummy=False,
                draft_dtype="i32",
                extra_rows=0,
                padded_stride=128,
            ),
        ),
    )

    note = """
    Kernel: ``kernels/spec/dspark_verify_bookkeeping.py`` (``prepare_single_verify``).
    Bitwise identical to masking dummy-slot rows to +0.0, casting drafts to contiguous int32, and
    computing ``offsets[:1].to(torch.int64) + rng_delta``.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        drafts: torch.Tensor,
        slots: torch.Tensor,
        offsets: torch.Tensor,
        dummy: int,
        rng_delta: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return prepare_single_verify(logits, drafts, slots, offsets, dummy, rng_delta)

    def reference(
        self,
        logits: torch.Tensor,
        drafts: torch.Tensor,
        slots: torch.Tensor,
        offsets: torch.Tensor,
        dummy: int,
        rng_delta: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = drafts.shape[1]
        rows = logits[: k + 1].contiguous()
        if dummy > 0:
            is_pad = slots[:1].eq(dummy).view(1, 1)
            rows = torch.where(is_pad, torch.zeros_like(rows), rows)
        return (
            rows.view(1, k + 1, logits.shape[1]),
            drafts.to(torch.int32).contiguous(),
            offsets[:1].to(torch.int64) + rng_delta,
        )

    def is_valid(
        self,
        logits: torch.Tensor,
        drafts: torch.Tensor,
        slots: torch.Tensor,
        offsets: torch.Tensor,
        dummy: int,
        rng_delta: int,
    ) -> None:
        assert logits.dim() == 2 and logits.stride(1) == 1, "2-D logits with unit inner stride"
        assert logits.dtype in (torch.bfloat16, torch.float32), "BF16 or FP32 logits"
        assert drafts.dim() == 2 and drafts.shape[0] == 1 and drafts.is_contiguous(), (
            "contiguous [1, K] drafts"
        )
        assert drafts.dtype in (torch.int32, torch.int64), "int32/int64 drafts"
        assert logits.shape[0] >= drafts.shape[1] + 1, "at least K + 1 logits rows"
        assert slots.numel() >= 1 and slots.dtype in (torch.int32, torch.int64), "int slot id"
        assert offsets.numel() >= 1 and offsets.dtype == torch.int64, "int64 request offsets"


class K31FinishSingleVerify(OpWrapper):
    """Fused single-request DSpark forced-acceptance suffix restore and shared RNG counter update.

    Args:
        tokens: ``[1, K + 1]`` contiguous int32 accepted token buffer mutated in place (suffix ``[0, 1:K+1]``).
        counts: ``[1]`` contiguous int32 accepted token count mutated in place when ``force_params`` is set.
        drafts: ``[1, K]`` contiguous int32 draft token IDs copied into ``tokens[:, 1:K+1]``.
        force_params: ``None`` (suffix restore only) or ``(base, maximum, fraction, pool, counter, stride, _, size)``.
    Returns:
        ``None`` (mutates ``tokens``, and when forced, ``counts`` and ``counter`` in place).
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="K=7 suffix restore only (eager CUDA-graph warmup)",
            spec=dict(k=7, mode="suffix_only"),
        ),
        Cell(
            why="K=7 deterministic integer forced acceptance count",
            spec=dict(k=7, mode="fixed", base=4, maximum=8),
        ),
        Cell(
            why="K=7 fractional forced acceptance with shared RNG counter advance",
            spec=dict(k=7, mode="fractional", base=3, maximum=8, fraction=0.5),
        ),
    )

    note = """
    Kernel: ``kernels/spec/dspark_verify_bookkeeping.py`` (``finish_single_verify``).
    Bitwise identical to copying ``drafts`` into ``tokens[:, 1:K+1]`` and applying the worker's
    shared forced-acceptance draw and clamp on ``counts`` and ``counter``.
    """

    def __call__(
        self,
        tokens: torch.Tensor,
        counts: torch.Tensor,
        drafts: torch.Tensor,
        force_params: tuple | None,
    ) -> None:
        finish_single_verify(tokens, counts, drafts, force_params)

    def reference(
        self,
        tokens: torch.Tensor,
        counts: torch.Tensor,
        drafts: torch.Tensor,
        force_params: tuple | None,
    ) -> None:
        k = drafts.shape[1]
        tokens[:, 1 : k + 1].copy_(drafts)
        if force_params is None:
            return
        base, maximum, fraction, pool, counter, stride, _, size = force_params
        total = torch.full_like(counts, int(base))
        if pool is not None:
            counter.add_(1)
            idx = (counter * int(stride)) & (int(size) - 1)
            total = total + (pool[idx] < float(fraction)).to(torch.int32)
        counts.copy_(torch.clamp(total, max=int(maximum)).to(torch.int32))

    def is_valid(
        self,
        tokens: torch.Tensor,
        counts: torch.Tensor,
        drafts: torch.Tensor,
        force_params: tuple | None,
    ) -> None:
        assert tokens.dim() == 2 and tokens.shape[0] == 1 and tokens.is_contiguous()
        assert tokens.dtype == torch.int32 and counts.dtype == torch.int32 and counts.numel() == 1
        assert drafts.dim() == 2 and drafts.shape[0] == 1 and drafts.is_contiguous()
        assert drafts.dtype == torch.int32 and tokens.shape[1] >= drafts.shape[1] + 1
        if force_params is not None:
            assert len(force_params) == 8
            _, _, _, pool, counter, _, _, size = force_params
            assert size > 0 and (size & (size - 1)) == 0, "power-of-two RNG pool size"
            if pool is not None:
                assert counter is not None and counter.dtype == torch.int64


k31_prepare_single_verify = K31PrepareSingleVerify()
k31_finish_single_verify = K31FinishSingleVerify()

__all__ = [
    "K31FinishSingleVerify",
    "K31PrepareSingleVerify",
    "k31_finish_single_verify",
    "k31_prepare_single_verify",
]
