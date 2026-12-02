# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_draft_attention_sm103: the Eagle3 drafter layer's attention against its float64
reference, on the runtime's own objects (``_m3_draft_runtime``: the target's hybrid NVFP4 manager with its one-model
Eagle3 draft layer, drafter ``TrtllmAttentionMetadata`` over the manager's FP8 draft view filled by its ``prepare()``,
the drafter's ``TrtllmAttention`` as ``M3Eagle3Draft`` builds it). Earlier rows go into the draft layer's cache through
the in-tree scatter at the slots the manager assigned; the call rotates and appends the step's own.

Shapes: the op's ``CELLS`` at the per-rank heads of the MiniMax-M3 sm_103 tp4 (16 Q / 1 KV) and tp8 (8 / 1) targets.

Band, in BF16 ulps (2^-8) of each token's [heads x 128] row's largest magnitude (element) and of the relative RMS. The
reference reads the same FP8 cache rows the call attends, so what is left is the FP8 FMHA's own arithmetic: it takes
the rotated Q in E4M3 (rounding the reference's Q to E4M3 takes the RMS gap from ~9 to ~7 ulps) and rounds the softmax
probabilities before the PV product. The copies this test replaces recorded (max element / RMS) 13.6 / 8.6, 9.9 / 7.2,
20.4 / 7.7 (tp4) and 14.8 / 8.7, 13.3 / 7.4, 19.1 / 7.7 (tp8) for the verify, decode and context cells. The band
leaves about 1.5x; a reference shifted by one row is far outside it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_draft_attention_sm103 import (  # noqa: E501
    m3_draft_attention as op,
)

__extra_import_path__ = ["../../../..", "../..", "."]
from _m3_draft_runtime import check_draft_step  # noqa: E402 — needs the path declared above
from _m3_test_inputs import seed_of  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the sm_103 targets run on SM103 only", allow_module_level=True)

_ELEMENT_ULP = 30.0
_RMS_ULP = 12.0

#: Cached tokens per request of each cell, by (requests, rows per request); the cell gives the new rows.
_CACHED = {
    (4, 4): (200, 129, 1000, 64),
    (8, 1): (5, 127, 128, 300, 1000, 2047, 64, 900),
    (1, None): (0,),
}
CELLS = [(tp, cell) for tp in (4, 8) for cell in op.CELLS]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:40]}" for tp, c in CELLS])
def test_certified_cells(tp, cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    context = spec.get("context")
    qlens = (context,) if context else (spec["qlen"],) * spec["reqs"]
    cached = _CACHED[spec["reqs"], spec.get("qlen")]
    assert len(cached) == spec["reqs"]
    check_draft_step(
        op,
        tp,
        cell.why,
        cached,
        qlens,
        1 if context else 0,
        seed_of(cell.why),
        paged=False,
        element_ulp=_ELEMENT_ULP,
        rms_ulp=_RMS_ULP,
        arm=certifying,
    )
