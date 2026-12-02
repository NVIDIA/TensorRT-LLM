# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the family entry gemm/m3_target_logits (the fused Eagle3 verify's target logits shard of the sm_103
tp4 and tp8 ModelCores): every cell against the entry's reference, with the real in-tree ``LMHead`` as the head and
its coded copy built as the ModelCore builds it at load (``kernels.m3_target_head.prepare_head``)."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import (  # noqa: E501
    m3_target_head as coded_head,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_target_logits import (  # noqa: E501
    m3_target_logits as op,
)
from tensorrt_llm._torch.modules.embedding import LMHead

__extra_import_path__ = ["../../../.."]
from _validating import (  # noqa: E402, F401 — needs the path declared above
    assert_within_ulp,
    certifying,
)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the sm_103 targets run on SM103 only", allow_module_level=True)

_HEADS: dict = {}


def _head(n: int, k: int, coded: bool):
    """(an in-tree BF16 ``LMHead`` shard [n, k] of trained-weight scale, its coded copy or None), built once per
    shape."""
    key = (n, k)
    if key not in _HEADS:
        _HEADS.clear()
        g = torch.Generator(device="cuda").manual_seed(n * 31 + k)
        head = LMHead(n, k, dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            head.weight.copy_(
                (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
            )
        copy = coded_head.prepare_head(head)
        assert copy.coded, "a trained-scale shard must round-trip"
        _HEADS[key] = (head, copy)
    head, copy = _HEADS[key]
    return head, (copy if coded else None)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    """Each path against the reference (fp32 products of the same BF16 operands, one BF16 rounding).

    Tolerance: both sides round an fp32 sum of the same exact products once to BF16; the sums differ only by their
    order (relative ~1e-6, far below a BF16 ulp), so a logit differs by at most one BF16 ulp of its own magnitude,
    i.e. at most 2 x 2^-8 of its row's largest logit (``element_ulp=2``), and almost every logit is equal
    (``rms_ulp=0.25``: the RMS of the rare one-ulp flips). The argmax, what the verify reads, is a token decided by
    floats: where two logits of a row are within that band it may land on either, so it is held to the reference's
    logit at it: within twice the element band (the op's own error at its pick and at the reference's) of the row's
    maximum."""
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    head, coded = _head(n, k, spec["coded"])
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    certifying(op)
    out = op(x, head, coded).clone()
    ref = op.reference(x, head, coded)
    torch.cuda.synchronize()
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.25)
    picked = ref.float().gather(-1, out.float().argmax(-1, keepdim=True)).squeeze(-1)
    rows = ref.float()
    band = 2 * 2.0 * 2.0**-8 * rows.abs().amax(-1)
    assert bool((rows.amax(-1) - picked <= band).all()), (
        "the op's argmax is not a near-maximum of the reference"
    )
