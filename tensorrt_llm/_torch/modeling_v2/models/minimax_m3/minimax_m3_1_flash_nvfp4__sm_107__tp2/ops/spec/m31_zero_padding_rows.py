# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TAIL16_G2: the zeroing of the CUDA-graph padding requests' logits rows (the DSpark worker's ``_zero_padding_rows``,
run by the engine's rejection-sampling paths) in place, in one launch
(``mv2_minimax_m3::minimax_m31_zero_padding_rows``) for the uniform layout; the stock
``SpecWorkerBase._zero_padding_rows`` for any other layout (ragged verify, fewer rows than requests x rows per request,
non-fp32 or strided logits, no padding marker).

Real rows are untouched; padding rows become +0.0, as the stock ``masked_fill``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase


def _uniform(
    logits, spec_metadata, num_contexts, batch_size, rows_per_request, packed_verify
) -> bool:
    slot_ids = getattr(spec_metadata, "batch_slot_ids", None)
    num_gens = batch_size - num_contexts
    return (
        slot_ids is not None
        and getattr(spec_metadata, "dummy_slot_row", 0) > 0
        and num_gens > 0
        and not (packed_verify and spec_metadata.is_ragged_verify)
        and logits.dim() == 2
        and logits.shape[0] == num_gens * rows_per_request
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and slot_ids.dtype == torch.int64
    )


class M31ZeroPaddingRows(OpWrapper):
    """``logits`` [num_gens * rows_per_request, vocab] fp32 with the rows of every request whose slot is
    ``spec_metadata.dummy_slot_row`` set to +0.0, in place; returns ``logits`` (the stock code's result for any other
    layout)."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"{why}, {npad} of 4 requests padding",
            spec=dict(rows_per_request=rpr, npad=npad, num_contexts=2, num_gens=4, vocab=200064),
        )
        for rpr, why in (
            (1, "the per-step draft sampler (one row per request)"),
            (7, "a K7 draft block"),
            (8, "the K7 verify rows"),
        )
        for npad in (0, 1, 4)
    )

    note = """
    No floating point arithmetic: rows are copied or zeroed, so the op equals the stock zeroing bit for bit (NaN real
    rows included).
    """

    def __call__(
        self,
        logits,
        spec_metadata,
        num_contexts,
        batch_size,
        rows_per_request,
        *,
        packed_verify=False,
    ):
        if not _uniform(
            logits, spec_metadata, num_contexts, batch_size, rows_per_request, packed_verify
        ):
            return SpecWorkerBase._zero_padding_rows(
                logits,
                spec_metadata,
                num_contexts,
                batch_size,
                rows_per_request,
                packed_verify=packed_verify,
            )
        family_ops().minimax_m31_zero_padding_rows(
            logits,
            spec_metadata.batch_slot_ids[num_contexts:batch_size].contiguous(),
            int(spec_metadata.dummy_slot_row),
            int(rows_per_request),
        )
        return logits

    def reference(
        self,
        logits,
        spec_metadata,
        num_contexts,
        batch_size,
        rows_per_request,
        *,
        packed_verify=False,
    ):
        """The stock zeroing (``SpecWorkerBase._zero_padding_rows``) on a copy."""
        return SpecWorkerBase._zero_padding_rows(
            logits.clone(),
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )


m31_zero_padding_rows = M31ZeroPaddingRows()
