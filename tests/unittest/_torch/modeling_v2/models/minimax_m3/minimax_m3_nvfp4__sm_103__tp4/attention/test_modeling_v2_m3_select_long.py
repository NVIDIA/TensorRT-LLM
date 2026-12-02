# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_select_long entry (top-16 MSA block selection for long decode rows)."""

import contextlib
import zlib

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_utils import (
    select_blocks_from_maxscore,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_long_sm103 import (  # noqa: E501
    TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_long_sm103 import (  # noqa: E501
    m3_select_long as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401 — needs the path declared above

assert torch.cuda.is_available(), "m3_select_long requires a CUDA device"

# Valid-block counts that land a row on each of the kernel's paths: <= 16 (all picked), the 2-, 4- and 9-key
# widths, past the row (clamped), and zero (a CUDA-graph padding row).
_MIXED_VALID = (0, 5, 16, 17, 200, 2048, 2049, 4096, 4097, 8193, 9000, 1, 300, 6000, 129, 3000)


def _scores(spec, g):
    nb, tq = spec["num_blocks"], spec["total_q"]
    s = torch.randn(spec["num_kv_heads"], nb, tq, generator=g, device="cuda", dtype=torch.float32)
    kind = spec["scores"]
    if kind == "ties":
        # Even tokens: a flat row with ten winners, so thousands of keys tie at the 16th-largest score (the
        # re-read path). Odd tokens: scores on a coarse grid, so ties are broken by block index.
        s[:, :, 0::2] = 0.25
        winners = torch.randint(0, nb, (spec["num_kv_heads"], 10, tq), generator=g, device="cuda")
        s[:, :, 0::2].scatter_(1, winners[:, :, 0::2], 3.0)
        s[:, :, 1::2] = (s[:, :, 1::2] * 2).round() / 2
    elif kind == "nonfinite":
        s[:, 7::50, :] = float("inf")
        s[:, 11::70, :] = float("nan")
        s[:, 3::40, :] = -0.0
        s[:, 4::40, :] = 0.0
        # Odd tokens: almost everything -inf, so picks run past the finite scores.
        s[:, :, 1::2] = float("-inf")
        s[:, 0:5, 1::2] = 1.0
    return s


def _valid(spec, g):
    tq, nb = spec["total_q"], spec["num_blocks"]
    if spec["valid"] == "mixed":
        vals = [_MIXED_VALID[i % len(_MIXED_VALID)] for i in range(tq)]
    else:
        vals = (nb - torch.randint(0, 12, (tq,), generator=g, device="cuda")).tolist()
        vals[0] = nb
    return torch.tensor(vals, dtype=torch.int32, device="cuda")


def _case(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = _scores(spec, g)
    nvb = _valid(spec, g)
    out = torch.empty(
        spec["num_kv_heads"], spec["total_q"], TOPK, dtype=torch.int32, device="cuda"
    ).permute(1, 0, 2)
    return scores, nvb, out, spec["init_blocks"], spec["local_blocks"], False


def _mass_tie_rows(scores, nvb, init_blocks, local_blocks):
    """[total_q, num_kv_heads] mask of rows where more than 1024 valid blocks share the 16th-largest score."""
    num_kv_heads, num_blocks, total_q = scores.shape
    blocks = torch.arange(num_blocks, device=scores.device)
    raw = nvb[:total_q].long()
    valid = raw.clamp(0, num_blocks)
    forced = scores.permute(2, 0, 1).clone()  # [total_q, heads, blocks]
    forced = torch.where(blocks < init_blocks, 1.0e30, forced)
    forced = torch.where(blocks >= (raw - local_blocks).clamp_min(0)[:, None, None], 1.0e29, forced)
    in_row = (blocks[None, :] < valid[:, None])[:, None, :]
    ranked = torch.where(in_row, forced, float("-inf")).sort(dim=-1, descending=True).values
    kth = ranked[..., min(TOPK, num_blocks) - 1 : min(TOPK, num_blocks)]
    return ((forced == kth) & in_row).sum(dim=-1) > 1024


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    args = _case(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    certifying(op)
    out = op(*args)
    ref = op.reference(*args)

    # Tolerance: exact; the op does no floating point arithmetic (it ranks the given fp32 scores by comparison, forces
    # the init / local blocks and breaks ties by block index), so kernel and reference compare the same values and
    # select the same blocks; a different block is a different attention.
    assert out.dtype is torch.int32
    assert torch.equal(out, ref), "selected blocks differ from the reference"
    # MV2-EXCEPTION(unit-test): bit identity with the in-tree minimax_m3_select_blocks (the op the target falls back
    # to) is this op's contract: it does no floating point arithmetic (an index selection by comparing the given
    # scores) -- except on rows where more than 1024 blocks tie at the 16th-largest score: there the in-tree op does
    # not break the tie to the smallest blocks, while this op and the reference do.
    scores, nvb, _, init_blocks, local_blocks, _ = args
    in_tree = select_blocks_from_maxscore(
        scores,
        topk=TOPK,
        n_valid_blocks=nvb,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        head_major_output=True,
    )
    mass_tie = _mass_tie_rows(scores, nvb, init_blocks, local_blocks)
    assert torch.equal(out[~mass_tie], in_tree[~mass_tie]), (
        "selected blocks differ from the in-tree minimax_m3_select_blocks"
    )


@pytest.mark.parametrize(
    "use_pdl, early_trigger", [(True, False), (True, True)], ids=["pdl", "pdl+early"]
)
def test_the_target_launches_select_the_same(use_pdl, early_trigger) -> None:
    """The cells run without PDL; the target launches with PDL and, for few rows, the early dependents trigger.
    Neither may change the selection."""
    spec = op.CELLS[2].spec
    scores, nvb, out, init_blocks, local_blocks, _ = _case(spec, seed=1)
    launched = torch.empty_like(out)
    op(scores, nvb, launched, init_blocks, local_blocks, use_pdl, early_trigger)
    # Tolerance: exact, as in test_certified_cells (an index selection, no floating point arithmetic).
    ref = op.reference(scores, nvb, out, init_blocks, local_blocks, False)
    assert torch.equal(launched, ref)


def _row_past_its_width():
    """The kernel holds a row of at most 9216 blocks."""
    scores = torch.zeros(1, 9217, 1, device="cuda")
    nvb = torch.ones(1, dtype=torch.int32, device="cuda")
    out = torch.empty(1, 1, TOPK, dtype=torch.int32, device="cuda")
    return scores, nvb, out, 0, 1, False


def _negative_forcing():
    args = list(_case(op.CELLS[0].spec, seed=2))
    args[4] = -1
    return args


def _out_aliasing_scores():
    scores, nvb, _, init_blocks, local_blocks, _ = _case(op.CELLS[0].spec, seed=3)
    aliased = (
        scores.view(torch.int32)
        .reshape(-1)[: scores.shape[2] * TOPK]
        .view(scores.shape[2], 1, TOPK)
    )
    return scores, nvb, aliased, init_blocks, local_blocks, False


# (inputs, error, message): without the refusal each would select wrong blocks or overrun the kernel's row.
_REFUSED = (
    (_row_past_its_width, RuntimeError, "at most 9216"),
    (_negative_forcing, AssertionError, "non-negative"),
    (_out_aliasing_scores, AssertionError, "alias"),
)


@pytest.mark.parametrize(
    "build, error, match", _REFUSED, ids=[b.__name__[1:] for b, _, _ in _REFUSED]
)
def test_guard_refuses(build, error, match) -> None:
    """``is_valid``'s refusals (AssertionError, under ``validating``) and the op's own (RuntimeError)."""
    args = build()
    check = validating(op) if error is AssertionError else contextlib.nullcontext()
    with pytest.raises(error, match=match), check:
        op(*args)
