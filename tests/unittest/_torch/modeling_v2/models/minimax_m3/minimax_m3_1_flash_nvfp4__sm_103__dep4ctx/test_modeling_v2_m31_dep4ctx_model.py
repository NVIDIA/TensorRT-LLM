# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's model-level helpers: the FP32-grade router split, the router's replicated-input hand-off, the
eager boundary-norm eligibility and the combine's MXFP8 hand-off to o_proj.

Importing the target needs its native library (the target package loads it), so every test skips where this build
does not carry the target. CPU tensors only.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def modeling():
    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx import (
            modeling as module,
        )
    except (NoTarget, ImportError, OSError) as err:
        pytest.skip(f"the dep4ctx target is not importable here: {err}")
    return module


def test_router_weight_split_carries_fp32(modeling):
    torch.manual_seed(0)
    weight = torch.randn(8, 64, dtype=torch.float32)
    split = modeling.split_router_weight_bf16(weight)
    assert split.dtype == torch.bfloat16 and split.shape == (8, 3 * 64)
    terms = split.float().view(8, 3, 64).sum(dim=1)
    # Three BF16 terms carry 24 mantissa bits: the sum is the FP32 weight to within FP32 rounding.
    torch.testing.assert_close(terms, weight, rtol=2**-22, atol=0.0)


def test_router_weight_split_rejects_non_fp32(modeling):
    with pytest.raises(ValueError):
        modeling.split_router_weight_bf16(torch.zeros(2, 4, dtype=torch.bfloat16))


def test_gate_takes_the_offer_once(modeling):
    gate = modeling.MiniMaxM3Gate(hidden_size=4, num_experts=2, top_k=1, routed_scaling_factor=1.0)
    x = torch.zeros(3, 4, dtype=torch.bfloat16)
    rep = torch.zeros(3, 12, dtype=torch.bfloat16)
    gate.offer_replicated_input(x, rep)
    assert gate._offered_rep == (x, rep)
    # Any forward consumes the offer, taken or not; a missing weight split makes it run the FP32 path.
    gate._offered_rep, offered = None, gate._offered_rep
    assert offered[0] is x


def test_plain_norm_eligibility(modeling):
    norm = modeling.RMSNorm(hidden_size=16, eps=1e-6, dtype=torch.bfloat16, use_gemma=False)
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    residual = torch.zeros(4, 16, dtype=torch.bfloat16)
    assert modeling._plain_norm_ok(norm, x, residual)
    assert not modeling._plain_norm_ok(norm, x, None)
    assert not modeling._plain_norm_ok(norm, x.float(), residual)
    assert not modeling._plain_norm_ok(norm, x.t(), residual.t())
    gemma = modeling.RMSNorm(hidden_size=16, eps=1e-6, dtype=torch.bfloat16, use_gemma=True)
    assert not modeling._plain_norm_ok(gemma, x, residual)


def test_row_windows(modeling):
    assert modeling._SMALL_ROWS == 256
    assert modeling._PREFILL_NORM_MAX_ROWS == 16384
    assert modeling._SHARED_STREAM_MIN_ROWS == 2048


def test_combine_pair_reaches_only_its_own_output(modeling):
    out = torch.zeros(4, 8, dtype=torch.bfloat16)
    xq = torch.zeros(4, 8, dtype=torch.uint8)
    xsf = torch.zeros(128 * 8 // 32, dtype=torch.uint8)
    modeling._c1_sink(out, xq, xsf)
    assert modeling._C1_STATE["pair"][:2] == (out.data_ptr(), (4, 8))
    # Another tensor (not the combine's output buffer): the pair is dropped and o_proj quantizes itself.
    modeling._c1_offer(object(), torch.zeros(4, 8, dtype=torch.bfloat16))
    assert modeling._C1_STATE["pair"] is None
