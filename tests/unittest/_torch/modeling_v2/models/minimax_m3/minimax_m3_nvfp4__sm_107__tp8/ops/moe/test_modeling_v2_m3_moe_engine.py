# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe/m3_moe_engine entry: the 1..8-token MoE engine on its caller-owned state.

One Rubin (SM107) rank of the tp8 deployment: 128 experts (all local, routed and shared intermediate 384 per
rank), top 4, hidden 6144, the shared expert folded in, ``num_ctas`` = SMs - 24 as the target builds it. Operands:
``_m3_moe_operands``.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.moe.m3_moe_engine import (  # noqa: E501
    M3MoeState,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.moe.m3_moe_engine import (  # noqa: E501
    m3_moe_engine as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "."]
from _m3_moe_operands import H, hidden_states, layer_for  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_moe_engine requires a CUDA device", allow_module_level=True)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

_STATES = {}


def _state(m: int) -> M3MoeState:
    if m not in _STATES:
        dev = torch.device("cuda")
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        _STATES[m] = M3MoeState(dev, num_tokens=m, num_ctas=sms - 24, shared=True)
    return _STATES[m]


def compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """The engine against the plain-torch MoE: BAND_ELEMENT bf16 ulp of the row's largest magnitude per element,
    BAND_RMS ulp relative RMS.

    Both sides quantize the same operands with the same recipes (the activation's and the intermediate's NVFP4 codes
    and block scales, the shared expert's MXFP8); they differ in summation order (tensor-core fp32 against fp64) and in
    the PTX approximations (rcp / ex2 / tanh). Such a difference changes the output only where it moves a value across
    a rounding boundary: one bf16 ulp of a slot output or of the sum, or, rarely, one intermediate NVFP4 code, which
    reaches the output as one weight column's share. Measured over every cell, both routing cases and 3 seeds each
    on the tp4 engine (GB300, intermediate 768): at most 1.48 ulp element, 0.18 ulp RMS; the tp8 engine runs the
    same recipes over half the intermediate. The band leaves ~3x on both; a misread recipe (the activation's
    1 / (sf x (1 / sc)) spelling of the reciprocal on ~0.06% of its codes) measured 12 ulp element, 7 ulp RMS.
    """
    assert_within_ulp(out, ref, element_ulp=BAND_ELEMENT, rms_ulp=BAND_RMS)


BAND_ELEMENT = 4.0
BAND_RMS = 0.5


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
    # The workspace is tagged per call and never reset: a repeated call is held to the same reference and band (a
    # leftover partial sum from the first call would add a whole expert output: far outside it).
    ref = op.reference(hidden, layer)
    compare(out, ref)
    compare(again, ref)


def test_layers_on_one_state_do_not_leak_into_each_other() -> None:
    """Two layers share one state's workspace, in stream order: A, B, A gives A's output both times (each held to A's
    reference within the band), and the caller's ``out`` receives the rows."""
    state = _state(4)
    a, b = layer_for(state, "random"), layer_for(state, "concentrated")
    hidden = hidden_states(4, seed=7)
    first = op(hidden, a)
    op(hidden, b)
    out = torch.empty(4, H, dtype=torch.bfloat16, device="cuda")
    second = op(hidden, a, out=out)
    assert second.data_ptr() == out.data_ptr()
    # Band: compare's (derived there); B's leftovers in A's call would mix another layer's experts in: far outside it.
    ref = op.reference(hidden, a)
    compare(first, ref)
    compare(out, ref)


@pytest.mark.parametrize(
    "bad",
    ("tp4 width", "misaligned hidden", "fp32 out", "short out", "long out", "int32 arp"),
)
def test_guard_refuses(bad) -> None:
    """The tp8 engine refuses another TP's intermediate width at construction. Why the entry has no is_valid: the
    compiled call checks each buffer against its signature and raises."""
    if bad == "tp4 width":
        with pytest.raises(ValueError, match="384"):
            M3MoeState(torch.device("cuda"), num_tokens=1, inter=768)
        return
    state = _state(2)
    layer = layer_for(state, "random")
    hidden, kw = hidden_states(2, seed=3), {}
    # The first call compiles the state's kernel for that call's buffers: make a valid call first.
    op(hidden, layer)
    if bad == "misaligned hidden":
        hidden = torch.randn(2 * H + 8, device="cuda").to(torch.bfloat16)[2 : 2 + 2 * H].view(2, H)
    elif bad == "fp32 out":
        kw["out"] = torch.empty(2, H, dtype=torch.float32, device="cuda")
    elif bad == "short out":
        kw["out"] = torch.empty(1, H, dtype=torch.bfloat16, device="cuda")
    elif bad == "long out":
        kw["out"] = torch.empty(3, H, dtype=torch.bfloat16, device="cuda")
    else:
        kw["arp"] = torch.zeros(8, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError):
        op(hidden, layer, **kw)
