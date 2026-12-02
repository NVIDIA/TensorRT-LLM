# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_select_blocks_sm103, the MSA top-16 block selection with the forced init / local
blocks and per-row valid-block masks, as the MiniMax-M3 sm_103 tp4 and tp8 targets run it (both certify the op's same
``CELLS``).

Exact: ties cannot occur (the scores are a permutation) and the op breaks ties toward the lower block id as
``reference`` does, so the ids must match bit for bit.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_select_blocks import (  # noqa: E501
    m3_select_blocks as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _m3_test_inputs import gen, seed_of  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the sm_103 targets run on SM103 only", allow_module_level=True)

TOPK, INIT, LOCAL = 16, 0, 1


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    g = gen(seed_of(cell.why))
    n_blocks, total_q = spec["n_blocks"], spec["total_q"]
    # Distinct scores (a permutation) so the selection has no ties to break.
    scores = (
        torch.randperm(n_blocks * total_q, generator=g, device="cuda")
        .float()
        .view(1, n_blocks, total_q)
    )
    if spec["mixed"]:
        n_valid = torch.randint(
            17, n_blocks + 1, (total_q,), generator=g, device="cuda", dtype=torch.int32
        )
    else:
        n_valid = torch.full((total_q,), n_blocks, dtype=torch.int32, device="cuda")
    with validating(op):
        out = op(scores, TOPK, n_valid, INIT, LOCAL, True)
    ref = op.reference(scores, TOPK, n_valid, INIT, LOCAL, True)
    assert out.shape == ref.shape
    assert torch.equal(out, ref)
    assert out.permute(1, 0, 2).is_contiguous(), "head-major backing"
