# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_120 target's MoE sub-layer picks its op sequence by the step's rows, on CPU without a model: `_Layer._ffn`
runs the decode ops (`forward_decode` of the routed and the shared experts) up to 128 rows and the prefill ops above,
and adds the two partials."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2 import (
        modeling,
    )
except NoTarget as error:  # a build without this target's library; a broken library still fails
    pytest.skip(str(error), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


class _Experts:
    """Stands in for `_Moe` / `_SharedExpert`: each op sequence returns its own constant and is recorded."""

    def __init__(self, decode: float, prefill: float):
        self.values = {"decode": decode, "prefill": prefill}
        self.calls = []

    def _run(self, kind: str, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(kind)
        return torch.full_like(x, self.values[kind])

    def forward_decode(self, x: torch.Tensor) -> torch.Tensor:
        return self._run("decode", x)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._run("prefill", x)


@pytest.mark.parametrize("rows, kind", [(1, "decode"), (128, "decode"), (129, "prefill")])
def test_ffn_picks_the_op_sequence_by_rows(rows, kind):
    layer = object.__new__(modeling._Layer)
    torch.nn.Module.__init__(layer)
    layer._shared_stream = None  # the shared expert runs inline (no side stream on CPU)
    layer.moe = moe = _Experts(decode=1.0, prefill=10.0)
    layer.shared = shared = _Experts(decode=100.0, prefill=1000.0)
    out = layer._ffn(torch.zeros(rows, 8), None)
    assert moe.calls == [kind] and shared.calls == [kind]
    want = moe.values[kind] + shared.values[kind]
    assert out.shape == (rows, 8) and bool((out == want).all())
