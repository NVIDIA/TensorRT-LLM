# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S4FE and TAIL16_G2 on the tp2 target. ``ops/spec/m31_markov_epilogue.py``: the Markov chain of every draft block
with the fused tail, on its certified cells against the entry's reference within the tolerance derived at the
comparison; every call shares one workspace, so a counter a launch left set would change a later cell's result.
``ops/spec/m31_zero_padding_rows.py``: the padding-row zeroing (one launch) on its cells against its reference (the
stock ``SpecWorkerBase._zero_padding_rows``)."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.spec import (  # noqa: E501
        m31_markov_epilogue as epi,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.spec import (  # noqa: E501
        m31_zero_padding_rows as zpr,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
_RANK, _VOCAB = 256, 200064


def _inputs(b, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn(b, k, _VOCAB, device="cuda", generator=g) * 3
    w1_ = (torch.randn(_VOCAB, _RANK, device="cuda", generator=g) * 0.05).bfloat16()
    w2_ = (torch.randn(_VOCAB, _RANK, device="cuda", generator=g) * 0.05).bfloat16()
    prev = torch.randint(0, _VOCAB, (b,), device="cuda", generator=g)
    return base.contiguous(), prev, w1_, w2_


# Every certified cell on two random draws. The value edges the in-tree comparison also drove (exact bf16 ties,
# operands scaled by 2^-12 / 2^12, NaN / -inf logits) are stress inputs outside CELLS with no PR or bug named: they
# need cells of the op (logged for the owner).
_CASES = [
    pytest.param(c.spec["b"], c.spec["k"], id=c.why[:40]) for c in epi.M31MarkovChainFused.CELLS
]


_WS: list = []


def _workspace():
    """One workspace for every call of the module (as the worker's, allocated once at load)."""
    if not _WS:
        _WS.append(epi.workspace(torch.device("cuda")))
    return _WS[0]


@pytest.mark.parametrize("b, k", _CASES)
def test_certified_cells(b, k):
    op = epi.m31_markov_chain_fused
    for seed in (0, 1):
        args = _inputs(b, k, seed)
        got, want = op(*args, *_workspace()), op.reference(*args)
        # Tolerance: exact. The op's only floating point arithmetic is the fp32 add of the base logits and the step
        # bias; the bias is the in-tree F.linear call itself (the same cuBLAS call on the same operands) cast exactly
        # to fp32, and an IEEE fp32 add of the same two operands has one correctly rounded result. The next step's
        # previous token is the argmax of those identical logits (first index on a tie, as torch.argmax), so no
        # near-tie can send the two chains apart: every later bias is the same call on the same token.
        assert_close_to_reference(got, want, atol=0.0, rtol=0.0, what="logits")


@pytest.mark.parametrize("cell", zpr.M31ZeroPaddingRows.CELLS, ids=lambda c: c.why[:48])
def test_zero_padding_rows_bitwise_the_stock_zeroing(cell):
    spec = cell.spec
    dummy, nc, ng, rpr, npad = (
        7,
        spec["num_contexts"],
        spec["num_gens"],
        spec["rows_per_request"],
        spec["npad"],
    )
    slots = torch.arange(10, 10 + nc + ng, dtype=torch.int64, device="cuda")
    slots[nc + ng - npad : nc + ng] = dummy
    meta = SimpleNamespace(batch_slot_ids=slots, dummy_slot_row=dummy, is_ragged_verify=False)
    logits = torch.randn(ng * rpr, spec["vocab"], device="cuda")
    logits[0, 5] = float("nan")
    op = zpr.m31_zero_padding_rows
    ref = op.reference(logits, meta, nc, nc + ng, rpr)
    got = op(logits.clone(), meta, nc, nc + ng, rpr)
    # Tolerance: exact (bit patterns, so the NaN left in a live row compares too); the op does no floating point
    # arithmetic (it writes a constant into the padding requests' rows and leaves the others as they are).
    assert torch.equal(ref.view(torch.int32), got.view(torch.int32))
