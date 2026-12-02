# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe/m3_moe_engine entry: the 1..8-token MoE engine on its caller-owned state.

One Rubin (SM107) rank of the tp2 deployment: 128 experts (all local, routed and shared intermediate 1536 per rank),
top 4, hidden 6144, the shared expert folded in, ``num_ctas`` = SMs - 24 as the target builds it (212 - 24 = 188).
Operands: ``_m3_moe_operands``.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.moe.m3_moe_engine import (  # noqa: E501
    M3MoeState,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.moe.m3_moe_engine import (  # noqa: E501
    m3_moe_engine as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2", "."]
from _m3_moe_operands import H, hidden_states, layer_for  # noqa: E402
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

if not torch.cuda.is_available():
    pytest.skip("m3_moe_engine requires a CUDA device", allow_module_level=True)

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
    on the tp4 engine (GB300, intermediate 768): at most 1.48 ulp element, 0.18 ulp RMS; the tp2 engine runs the
    same recipes over twice the intermediate. A measured tp2 three-token random cell gives 0.98 ulp RMS and passes
    the 4-ulp element band: three shared gate/up bf16 roundings move one MXFP8 down-input code (4.0 vs 4.5).
    BAND_RMS leaves ~1.5x headroom on this observation only; these bands are acceptance criteria, not universal
    error bounds. A misread recipe (the activation's
    1 / (sf x (1 / sc)) spelling of the reciprocal on ~0.06% of its codes) measured 12 ulp element, 7 ulp RMS.
    """
    assert_within_ulp(out, ref, element_ulp=BAND_ELEMENT, rms_ulp=BAND_RMS)


BAND_ELEMENT = 4.0
BAND_RMS = 1.5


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
    ref = op.reference(hidden, layer)
    compare(out, ref)
    # The workspace is tagged per call and never reset: a repeated call is held to the same reference and band.
    compare(again, ref)


def test_layers_on_one_state_do_not_leak_into_each_other() -> None:
    """Two layers share one state's workspace, in stream order: A, B, A gives A's reference both times (within the
    band of :func:`compare`; a leak of B's rows is many ulps off), and the caller's ``out`` receives the rows."""
    state = _state(4)
    a, b = layer_for(state, "random"), layer_for(state, "concentrated")
    hidden = hidden_states(4, seed=7)
    ref_a = op.reference(hidden, a)
    first = op(hidden, a)
    compare(first, ref_a)
    op(hidden, b)
    out = torch.empty(4, H, dtype=torch.bfloat16, device="cuda")
    second = op(hidden, a, out=out)
    assert second.data_ptr() == out.data_ptr()
    compare(out, ref_a)


def _call(**bad) -> None:
    """A call on malformed buffers after a valid one (the first call compiles the state's kernel for its buffers)."""
    layer = layer_for(_state(2), "random")
    hidden = hidden_states(2, seed=3)
    op(hidden, layer)
    op(bad.pop("hidden", hidden), layer, **bad)


#: Inputs the engine would compute a wrong result on, fault on or deadlock on: the TP4 width (the kernel is built for
#: 1536), a routed CTA owning none of the 192 FC2 output blocks (the hand-off deadlocks; routed-only, 212 SMs), and
#: buffers that do not match the compiled call's signature (the entry has no is_valid: the compiled call checks each
#: buffer and raises).
GUARDS = {
    "tp4 width": (lambda: M3MoeState(torch.device("cuda"), num_tokens=1, inter=768), "1536"),
    "more routed ctas than fc2 blocks": (
        lambda: M3MoeState(torch.device("cuda"), num_tokens=4, num_ctas=193, shared=False),
        "192",
    ),
    "misaligned hidden": (
        lambda: _call(
            hidden=torch.randn(2 * H + 8, device="cuda")
            .to(torch.bfloat16)[2 : 2 + 2 * H]
            .view(2, H)
        ),
        None,
    ),
    "fp32 out": (lambda: _call(out=torch.empty(2, H, dtype=torch.float32, device="cuda")), None),
    "short out": (lambda: _call(out=torch.empty(1, H, dtype=torch.bfloat16, device="cuda")), None),
    "long out": (lambda: _call(out=torch.empty(3, H, dtype=torch.bfloat16, device="cuda")), None),
    "int32 arp": (lambda: _call(arp=torch.zeros(8, dtype=torch.int32, device="cuda")), None),
}


@pytest.mark.parametrize("case", list(GUARDS))
def test_guard_refuses_what_it_would_compute_wrong_on(case) -> None:
    fn, match = GUARDS[case]
    with pytest.raises(ValueError, match=match):
        fn()
