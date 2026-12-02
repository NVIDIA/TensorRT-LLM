# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family's TP2-build m3_select_long entry (ops/attention/m3_select_long_tp2build, the M3 sm_107 TP2
and TP8 ModelCores): top-16 MSA block selection for long decode rows at 2 (TP2) and 1 (TP8) KV heads per rank."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_long_tp2build import (  # noqa: E501
    TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_long_tp2build import (  # noqa: E501
    m3_select_long_tp2build as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_select_long requires a CUDA device", allow_module_level=True)

# modeling.SELECT_LONG_TRIGGER_PHASE of both targets: the dependent grid is released once the row's scores are loaded.
_TARGET_TRIGGER_PHASE = 1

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
    elif kind == "ties1500":
        # Every row: 10 winners above, ~1500 blocks tied at the 16th score, the rest below; the in-tree op stages up to
        # 2048 boundary candidates, so it must break this tie to the smaller block like this op.
        s = torch.full_like(s, -1.0)
        s[:, :1500, :] = 0.25
        winners = torch.randint(
            1500, nb, (spec["num_kv_heads"], 10, tq), generator=g, device="cuda"
        )
        s.scatter_(1, winners, 3.0)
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


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    args = _case(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    certifying(op)
    out = op(*args)
    ref = op.reference(*args)

    # Tolerance: exact; the op does no floating point arithmetic (it ranks the scores' bit patterns as integer keys,
    # ties to the smaller block, and writes block ids): the same blocks or a different attention.
    assert out.dtype is torch.int32
    assert torch.equal(out, ref), "selected blocks differ from the reference"
    # The launch the target runs (PDL, dependents released once the row's scores are loaded) selects the same.
    target_out = torch.full_like(out, -7)
    op(*args[:2], target_out, *args[3:5], True, False, _TARGET_TRIGGER_PHASE)
    assert torch.equal(target_out, ref), "the target's launch selects other blocks"


def _row_past_its_width():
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


@pytest.mark.parametrize(
    "build, error, match",
    [
        # The compiled call: a row wider than the kernel's shared-memory key buffer.
        (_row_past_its_width, RuntimeError, "at most 9216"),
        # is_valid: inputs the op accepts and answers wrongly.
        (_negative_forcing, AssertionError, "non-negative"),
        (_out_aliasing_scores, AssertionError, "alias"),
    ],
    ids=["row_past_width", "negative_forcing", "out_aliasing_scores"],
)
def test_guard_refuses(build, error, match) -> None:
    args = build()
    with pytest.raises(error, match=match):
        if error is AssertionError:
            with validating(op):
                op(*args)
        else:
            op(*args)
