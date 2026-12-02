# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_select_long entry (top-16 MSA block selection for long decode rows): every cell, at every
launch the op takes, against the reference; and the inputs it refuses."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_select_long import (  # noqa: E501
    TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_select_long import (  # noqa: E501
    m3_select_long as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_select_long requires a CUDA device", allow_module_level=True)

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


# The launches the op takes (use_pdl, early_trigger, trigger_phase, fast_tail): the op's defaults, PDL, the release
# once the row's scores are loaded (dispatch.SELECT_LONG_TRIGGER_PHASE up to SELECT_LONG_TRIGGER_MAX_ROWS rows), and
# the all-thread rank the target passes (ops/long_select: fast_tail False) against the warp-0 tail. None changes the
# selection. (The early release is off on this target: dispatch.SELECT_EARLY_MAX_ROWS = 0.)
_LAUNCHES = (
    (False, False, 0, True),
    (True, False, 0, True),
    (True, False, 1, True),
    (True, False, 0, False),
    (True, False, 1, False),
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    scores, nvb, out, init_blocks, local_blocks, _ = _case(
        cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31
    )
    certifying(op)
    ref = op.reference(scores, nvb, out, init_blocks, local_blocks, False)
    for launch in _LAUNCHES:
        out.fill_(-7)
        op(scores, nvb, out, init_blocks, local_blocks, *launch)
        assert out.dtype is torch.int32
        # Tolerance: exact; the op computes no scores: it ranks the given fp32 scores (comparisons only; forced init /
        # local blocks first, ties to the smaller block) into integer block ids, as the reference does on the same
        # values, so a near-tie needs no band.
        assert torch.equal(out, ref), ("selected blocks differ from the reference", launch)


def _row_past_the_width():
    scores = torch.zeros(1, 9217, 1, device="cuda")
    nvb = torch.ones(1, dtype=torch.int32, device="cuda")
    out = torch.empty(1, 1, TOPK, dtype=torch.int32, device="cuda")
    return scores, nvb, out, 0, 1, False


def _negative_forcing():
    args = list(_case(op.CELLS[0].spec, seed=2))
    args[4] = -1
    return tuple(args)


def _out_aliasing_scores():
    scores, nvb, _, init_blocks, local_blocks, _ = _case(op.CELLS[0].spec, seed=3)
    aliased = (
        scores.view(torch.int32)
        .reshape(-1)[: scores.shape[2] * TOPK]
        .view(scores.shape[2], 1, TOPK)
    )
    return scores, nvb, aliased, init_blocks, local_blocks, False


# (inputs, checked by is_valid (else by the op itself), error, message). A row wider than the CTA's keys, negative
# forcing (accepted and selected as if the forced ranges were elsewhere) and an out overlapping the scores it still
# reads would each select wrong blocks.
_GUARDS = {
    "row_past_the_width": (_row_past_the_width, False, RuntimeError, "at most 9216"),
    "negative_forcing": (_negative_forcing, True, AssertionError, "non-negative"),
    "out_aliasing_scores": (_out_aliasing_scores, True, AssertionError, "alias"),
}


@pytest.mark.parametrize("case", sorted(_GUARDS))
def test_guard_refuses_inputs_it_answers_wrongly(case) -> None:
    build, through_is_valid, error, match = _GUARDS[case]
    args = build()
    with pytest.raises(error, match=match):
        if through_is_valid:
            with validating(op):
                op(*args)
        else:
            op(*args)
