# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of index_topk_rows_sm90, `index_topk_rows` with its rows put in order by one kernel.

A cell's `lengths[r]` is the number of causal keys row `r` scores, in an FP32 buffer `width`
scores wide at a row stride that is a multiple of four; the stride's slack holds a score above
every drawn one. Each cell runs on three draws: equal scores with one late winner, as in the
`index_topk_rows` test; small integers, whose many equal scores at the cutoff leave each long
row a scattered set of positions; and zeros of random sign, which the engine orders +0.0 above
-0.0. The cell of the smallest certified top-k also draws rows of equal scores. The op only
reorders int32 positions, so it is compared bitwise with its reference and with
`index_topk_rows`.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows import (
    index_topk_rows,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows_sm90 import (
    index_topk_rows_sm90,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

sm90_only = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="index_topk_rows_sm90 is certified on SM90",
)

DEV = "cuda"
#: Pre-fill of the scores' row-stride slack, above every drawn score. Negated, the pre-fill of
#: the selected positions, where it is no valid value.
SENTINEL = 12345


def _why(cell: Cell) -> str:
    return cell.why


def _scores(rows: int, width: int) -> torch.Tensor:
    """FP32 scores `[rows, width]` at a row stride that is a multiple of four."""
    return torch.full((rows, -(-width // 4) * 4), float(SENTINEL), device=DEV)[:, :width]


def _draw(logits: torch.Tensor, lengths: list[int], kind: str, gen: torch.Generator) -> None:
    if kind == "equal":
        logits.fill_(1.0)
    elif kind == "late winner":
        logits.zero_()
        logits[0, lengths[0] - 1] = 1
    elif kind == "signed zeros":
        zeros = torch.zeros_like(logits)
        negative = torch.randint(0, 2, logits.shape, generator=gen, device=DEV).bool()
        logits.copy_(torch.where(negative, zeros.neg(), zeros))
    else:
        logits.copy_(torch.randint(-3, 4, logits.shape, generator=gen, device=DEV))


def _positions(rows: int, topk: int) -> torch.Tensor:
    return torch.full((rows, topk), -SENTINEL, dtype=torch.int32, device=DEV)


@sm90_only
@pytest.mark.parametrize("cell", index_topk_rows_sm90.CELLS, ids=_why)
def test_index_topk_rows_sm90_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(index_topk_rows_sm90)
    spec = cell.spec
    rows, topk = len(spec["lengths"]), spec["topk"]
    gen = torch.Generator(device=DEV).manual_seed(cell.seed_base())
    lengths = torch.tensor(spec["lengths"], dtype=torch.int32, device=DEV)
    logits = _scores(rows, spec["width"])
    for kind in spec.get("draws", ("late winner", "integers", "signed zeros")):
        _draw(logits, spec["lengths"], kind, gen)
        expected = index_topk_rows_sm90.reference(logits, lengths, _positions(rows, topk))
        baseline = index_topk_rows(logits, lengths, _positions(rows, topk))
        indices = _positions(rows, topk)
        assert index_topk_rows_sm90(logits, lengths, indices) is indices
        assert torch.equal(indices, expected), kind
        assert torch.equal(indices, baseline), kind
        again = index_topk_rows_sm90(logits, lengths, _positions(rows, topk))
        assert torch.equal(again, indices), kind


@pytest.mark.cpu_only
def test_index_topk_rows_sm90_rejects_scores_the_engine_would_misread() -> None:
    """The selection engine trusts each row's length and clamps a row only at its padded stride,
    the row stride, so a length inside the stride's slack would select a key that does not
    exist, and a stride below the width would truncate the row. It takes the stride as an
    int32 and orders NaN scores otherwise than the reference. The engine and the sort kernel
    read the stored bits, so a lazily negated view gives them other values. They read every
    tensor on the device of the launch. A top-k that is not a power of two runs
    `index_topk_rows`, whose engine can write only 512 of 1000 positions of a row of tied
    scores, and below 32 the engine's store for tied scores leaves part of a warp out of a
    full-warp shuffle. The engine itself raises for fewer than four positions, a base that is not
    16-byte aligned and rows that run past their storage, so the test does not repeat those
    checks."""
    logits = torch.zeros(2, 40)[:, :33]
    indices = torch.zeros(2, 32, dtype=torch.int32)
    lengths = torch.tensor([33, 0], dtype=torch.int32)
    index_topk_rows_sm90.is_valid(logits, lengths, indices)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        index_topk_rows_sm90.is_valid(torch._neg_view(logits), lengths, indices)
    for wrong in ((34, 3), (-1, 3)):
        with pytest.raises(AssertionError, match="width of the scores"):
            index_topk_rows_sm90.is_valid(logits, torch.tensor(wrong, dtype=torch.int32), indices)
    # Rows of 1024 scores 512 apart: the engine would read only the first 512 of each.
    full = torch.tensor([1024, 1024], dtype=torch.int32)
    picks = torch.zeros(2, 512, dtype=torch.int32)
    overlapping = torch.zeros(1536).as_strided((2, 1024), (512, 1))
    with pytest.raises(AssertionError, match="storage of its own"):
        index_topk_rows_sm90.is_valid(overlapping, full, picks)
    one_row = torch.zeros(1024).as_strided((1, 1024), (512, 1))
    with pytest.raises(AssertionError, match="storage of its own"):
        index_topk_rows_sm90.is_valid(one_row, full[:1], picks[:1])
    nan = torch.zeros(2, 40)
    nan[0, 36] = float("nan")
    index_topk_rows_sm90.is_valid(nan[:, :33], lengths, indices)
    nan[0, 2] = float("nan")
    with pytest.raises(AssertionError, match="not NaN"):
        index_topk_rows_sm90.is_valid(nan[:, :33], lengths, indices)
    # Positions written over the scores of the second row.
    storage = torch.zeros(104)
    scores, over = storage[:80].view(2, 40)[:, :33], storage[40:].view(torch.int32).view(2, 32)
    with pytest.raises(AssertionError, match="share no byte"):
        index_topk_rows_sm90.is_valid(scores, lengths, over)
    # A row stride of 2**31 does not fit the engine's int32 padded width. The check reads the
    # stride only, so a meta tensor stands for the scores.
    far = torch.empty_strided((2, 40), (2**31, 1), device="meta")
    with pytest.raises(AssertionError, match=r"at most 2\*\*21 elements"):
        index_topk_rows_sm90.is_valid(far, lengths, indices)
    # A meta tensor stands for positions on another device than the scores.
    with pytest.raises(AssertionError, match="on one device"):
        index_topk_rows_sm90.is_valid(logits, lengths, indices.to("meta"))
    # One row of 4096 equal scores: a top-k of 1024 is a power of two, one of 1000 is not, and
    # one of 16 is below 32.
    ties, full_row = torch.zeros(1, 4096), torch.tensor([4096], dtype=torch.int32)
    for topk in (1024, 32):
        index_topk_rows_sm90.is_valid(ties, full_row, torch.zeros(1, topk, dtype=torch.int32))
    for topk in (1000, 16):
        with pytest.raises(AssertionError, match="power of two of 32 to 4096"):
            index_topk_rows_sm90.is_valid(ties, full_row, torch.zeros(1, topk, dtype=torch.int32))


@pytest.mark.cpu_only
def test_index_topk_rows_sm90_reference_ranks_positive_zero_first() -> None:
    """The engine ranks +0.0 above -0.0, so a cutoff among zeros keeps the positive ones; every
    other pair of scores ranks as its numbers do, and equal scores keep the earlier position."""
    scores = torch.tensor([[-0.0, -0.0, 0.0, -1.0, 0.0, 2.0, -0.0, 0.0]])
    lengths = torch.tensor([8], dtype=torch.int32)
    picked = index_topk_rows_sm90.reference(scores, lengths, torch.zeros(1, 4, dtype=torch.int32))
    assert picked.tolist() == [[2, 4, 5, 7]]
