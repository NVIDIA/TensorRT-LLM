# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.nvfp4_producers import (
    gate_res_norm_mod_fp4,
    norm_mod_fp4,
    out_quant_fp4,
    static_nvfp4_input,
    swiglu_fp4,
)


@pytest.mark.cpu_only
def test_static_nvfp4_input_requires_checkpoint_scale():
    linear = SimpleNamespace(has_nvfp4=True, has_static_input_scale=True)
    assert static_nvfp4_input(linear)
    for key, value in (
        ("has_static_input_scale", False),
        ("force_dynamic_quantization", True),
        ("pre_quant_scale", object()),
        ("has_nvfp4", False),
        ("scaling_vector_size", 32),
    ):
        candidate = SimpleNamespace(**vars(linear))
        setattr(candidate, key, value)
        assert not static_nvfp4_input(candidate)


@pytest.mark.parametrize("which", ("norm", "gate", "swiglu", "out"))
@skip_pre_blackwell
def test_producer_wrapper_matches_unfused_quantization(which):
    torch.manual_seed(17)
    rows, hidden = 129, 5120
    x = torch.randn(2, rows, hidden, device="cuda", dtype=torch.bfloat16)
    a = torch.randn_like(x)
    w = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    mod = torch.randn(3, 6 * hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    previous_mod = mod + 0.25
    idx = torch.arange(rows, device="cuda") % 3
    gs = torch.tensor(32.0, device="cuda")
    if which == "norm":
        op, args = norm_mod_fp4, (x, w, mod, idx, gs, 1e-5, 1, 0)
    elif which == "gate":
        # Separate gate/modulation tables guard residual folding across block boundaries.
        op, args = gate_res_norm_mod_fp4, (x, a, w, mod, idx, gs, 1e-5, 2, 4, 3, previous_mod)
    elif which == "swiglu":
        op, args = swiglu_fp4, (x, gs)
    else:
        op, args = out_quant_fp4, (x, gs)
    op.is_valid(*args)
    actual, expected = op(*args), op.reference(*args)
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))
