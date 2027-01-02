# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero the logits rows of CUDA-graph padding requests in place (Triton).

Row ``r`` of ``logits`` belongs to request ``first_request + r // rows_per_request``; a request whose slot is
``dummy_row`` is a padding request, and its rows are set to zero. The other rows are not written, so the op costs a
read of one slot per program where the step holds no padding request. This is the result of
``SpecWorkerBase._zero_padding_rows`` (a masked fill into a copy of every row) for the caller that may overwrite its
logits.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Programs per row, and the entries one program stores per loop iteration.
SPLITS = 4
BLOCK = 4096


@triton.jit(
    do_not_specialize=["first_request", "rows_per_request", "dummy_row", "vocab"],
    do_not_specialize_on_alignment=["slots"],
)
def _zero_padding_rows_kernel(
    logits,
    stride,
    slots,
    first_request,
    rows_per_request,
    dummy_row,
    vocab,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    s = tl.program_id(1)
    if tl.load(slots + first_request + r // rows_per_request) == dummy_row:
        part = tl.cdiv(tl.cdiv(vocab, SPLITS), BLOCK) * BLOCK
        lo = s * part
        hi = tl.minimum(lo + part, vocab)
        row = logits + r.to(tl.int64) * stride
        zero = tl.zeros((BLOCK,), dtype=logits.dtype.element_ty)
        for start in range(lo, hi, BLOCK):
            col = start + tl.arange(0, BLOCK)
            tl.store(row + col, zero, mask=col < hi)


class ZeroPaddingRows(OpWrapper):
    """Set to zero, in place, the rows of ``logits`` (``[rows, vocab]``, rows contiguous) whose
    request (``first_request + row // rows_per_request``) has slot ``dummy_row`` in ``slot_ids``;
    returns ``logits``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="28 decode requests' FP32 target logits, MTP-3: 4 rows per request, two padding requests",
            spec=dict(
                requests=28, rows_per_request=4, vocab=154880, dtype=torch.float32, padding=(5, 27)
            ),
        ),
        Cell(
            why="a step of one request: no padding request, nothing written",
            spec=dict(
                requests=1, rows_per_request=4, vocab=154880, dtype=torch.float32, padding=()
            ),
        ),
        Cell(
            why="BF16 draft logits, one row per request, after two context requests",
            spec=dict(
                requests=9,
                rows_per_request=1,
                vocab=154880,
                dtype=torch.bfloat16,
                padding=(8,),
                first=2,
            ),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        slot_ids: torch.Tensor,
        first_request: int,
        rows_per_request: int,
        dummy_row: int,
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        if rows:
            _zero_padding_rows_kernel[(rows, SPLITS)](
                logits,
                logits.stride(0),
                slot_ids,
                first_request,
                rows_per_request,
                dummy_row,
                vocab,
                SPLITS=SPLITS,
                BLOCK=BLOCK,
                num_warps=4,
            )
        return logits

    def reference(
        self,
        logits: torch.Tensor,
        slot_ids: torch.Tensor,
        first_request: int,
        rows_per_request: int,
        dummy_row: int,
    ) -> torch.Tensor:
        """The masked fill into a new tensor."""
        rows = logits.shape[0]
        request = first_request + torch.arange(rows, device=logits.device) // rows_per_request
        return logits.masked_fill((slot_ids[request] == dummy_row).unsqueeze(-1), 0.0)

    def is_valid(
        self,
        logits: torch.Tensor,
        slot_ids: torch.Tensor,
        first_request: int,
        rows_per_request: int,
        dummy_row: int,
    ) -> None:
        rows = logits.shape[0]
        assert logits.dim() == 2 and logits.stride(1) == 1, "the rows must be contiguous"
        assert rows_per_request > 0
        assert slot_ids.shape[0] >= first_request + -(-rows // rows_per_request)


zero_padding_rows = ZeroPaddingRows()
