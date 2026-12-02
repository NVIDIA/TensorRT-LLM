# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe/m3_moe16_engine entry: the 9..13-row MoE engine on its caller-owned state.

One GB300 rank of the tp4 deployment, the target's build (128 routed CTAs + 24 shared-expert CTAs). Operands and the
band: ``_m3_moe_operands`` and ``test_modeling_v2_m3_moe_engine`` (the same math).
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.moe.m3_moe16_engine import (  # noqa: E501
    M3Moe16State,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.moe.m3_moe16_engine import (  # noqa: E501
    m3_moe16_engine as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "."]
from _m3_moe_operands import H, hidden_states, layer_for  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_moe16_engine requires a CUDA device", allow_module_level=True)

# As test_modeling_v2_m3_moe_engine.compare (same arithmetic, same quantization boundaries).
BAND_ELEMENT = 4.0
BAND_RMS = 0.5

_STATES = {}


def _state(m: int) -> M3Moe16State:
    if m not in _STATES:
        _STATES[m] = M3Moe16State(torch.device("cuda"), num_tokens=m)
    return _STATES[m]


@pytest.mark.parametrize("case", ("random", "concentrated"))
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, case) -> None:
    m = cell.spec["tokens"]
    layer = layer_for(_state(m), case)
    hidden = hidden_states(m, seed=zlib.crc32((cell.why + case).encode()) % 2**31)
    with validating(op):
        out = op(hidden, layer)
        again = op(hidden, layer)
    assert out.shape == (m, H) and out.dtype is torch.bfloat16
    # The workspace is tagged per call and never reset: the repeated call is held to the same reference.
    ref = op.reference(hidden, layer)
    for got in (out, again):
        assert_within_ulp(got, ref, element_ulp=BAND_ELEMENT, rms_ulp=BAND_RMS)
