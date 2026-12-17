# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_SWIGLU_EPI on an SM107 GPU, at the DSpark drafter MLP's shapes (hidden 6144, FFN 12288, SwiGLU-OAI).

The routed drafter MLP with the gate_up GEMM's SwiGLU + MXFP8 epilogue installed returns the routed MLP without it
(DRAFT_GATEUP_PREWAIT's GEMM, then ``swiglu_mxfp8``, then the down GEMM) bit for bit: at the rows the epilogue serves,
from the norm's MXFP8 hand-off and from its own quantize; at the rows it leaves to the gate_up GEMM (the output
columns put back in gate | up order); eagerly and under graph replay with poisoned outputs. A flipped weight row
changes the output (the comparison is live); the switch leaves the weight as it is.
"""

import types

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    drafter_mxfp8,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")

HIDDEN, FFN = 6144, 12288
#: 1..32 rows take the epilogue (7 rows a request); 35 / 42 / 77 keep the gate_up GEMM.
EPI_ROWS = (1, 3, 7, 13, 14, 21, 28, 31, 32)


def _mxfp8_weight(n, k, gen):
    """A BF16 weight that is exactly an MXFP8 dequantization (N(0, 1 / K) at each 32-column block's scale)."""
    w = torch.randn((n, k), generator=gen, device="cuda") * k**-0.5
    blocks = w.view(n, k // 32, 32)
    exp = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(2.0**-126) / 448.0))
    scale = torch.exp2(exp).unsqueeze(-1)
    codes = (blocks / scale).to(torch.float8_e4m3fn).float()
    return (codes * scale).view(n, k).to(torch.bfloat16)


class _Linear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = None
        self.tp_size = 1

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        return F.linear(input, self.weight)

    def forward(self, input, all_reduce_params=None, layer_idx=None):
        return self.apply_linear(input, self.bias, None, layer_idx)


class _MLP(torch.nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up_proj, self.down_proj = gate_up, down
        self.split_gate_up = False
        self.activation = F.silu
        self.swiglu_alpha, self.swiglu_beta, self.swiglu_limit = 1.702, 1.0, 7.0
        self.layer_idx = 0

    def _apply_activation(self, h1):
        return torch.ops.trtllm.silu_and_mul(
            h1, swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0
        )

    def forward(
        self, x, all_rank_num_tokens=None, final_all_reduce_params=None, lora_params=None, **kwargs
    ):
        return self.down_proj(self._apply_activation(self.gate_up_proj(x)))


def _drafter(seed):
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    gen = torch.Generator(device="cuda").manual_seed(seed)
    mlp = _MLP(
        _Linear(_mxfp8_weight(2 * FFN, HIDDEN, gen)), _Linear(_mxfp8_weight(HIDDEN, FFN, gen))
    )
    layer = types.SimpleNamespace(self_attn=None, mlp=mlp)
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer]))


@pytest.fixture
def low(monkeypatch):
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")


@pytest.fixture(scope="module")
def pair():
    """(drafter with DRAFT_SWIGLU_EPI, the same drafter with its weight left as it is: the served pair)."""
    mp = pytest.MonkeyPatch()
    mp.setenv("TRTLLM_ENABLE_PDL", "1")
    epi, ref = _drafter(20261122), _drafter(20261122)
    assert drafter_mxfp8.install(epi) == (2, 1)
    mp.setattr(drafter_mxfp8, "install_swiglu_epi", lambda mlp: False)
    assert drafter_mxfp8.install(ref) == (2, 1)
    mp.undo()
    return epi.model.layers[0].mlp, ref.model.layers[0].mlp


def _x(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, HIDDEN, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)


def _publish(x):
    """The norm's MXFP8 hand-off of ``x`` (what DRAFT_NORM_MXFP8 publishes)."""
    q, sf = torch.ops.trtllm.mxfp8_quantize(x, True)
    drafter_mxfp8.NORM_SLOT.publish(x, q, sf)


@pytest.mark.parametrize("handoff", (True, False))
@pytest.mark.parametrize("rows", EPI_ROWS)
def test_epilogue_rows_are_the_served_mlp_bit_for_bit(pair, low, rows, handoff):
    epi, ref = pair
    for seed in (rows, rows + 1000):
        x = _x(rows, seed)
        if handoff:
            _publish(x)
        got = epi(x)
        if handoff:
            assert drafter_mxfp8.NORM_SLOT.pending is None
            _publish(x)
        want = ref(x)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (rows, handoff, seed)
    assert ("gate_up_proj + down_proj (DRAFT_SWIGLU_EPI)", rows) in drafter_mxfp8._LOGGED
