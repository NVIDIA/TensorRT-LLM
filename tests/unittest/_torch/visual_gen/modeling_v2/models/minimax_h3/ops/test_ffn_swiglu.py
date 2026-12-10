# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    ffn_swiglu_cute as ffn_swiglu_cute_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    ffn_swiglu as ffn_swiglu_op_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.ffn_swiglu import (
    h3_gate_up_swiglu,
)
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides",
    [
        dict(has_any_quant=True),
        dict(tp_size=2),
        dict(has_bias=True),
        dict(in_features=12, out_features=32),
    ],
)
def test_h3_gate_up_swiglu_guards_reject_ineligible_projection_or_cpu(overrides):
    proj_attrs = dict(
        has_any_quant=False,
        tp_size=1,
        has_bias=False,
        in_features=256,
        out_features=400,
    )
    proj_attrs.update(overrides)
    assert not h3_gate_up_swiglu.supports_projection(SimpleNamespace(**proj_attrs))
    x = torch.empty((4, 256), dtype=torch.bfloat16)
    w = torch.empty((400, 256), dtype=torch.bfloat16)
    assert not h3_gate_up_swiglu.can_use(enabled=True, weight=w, x=x)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="MiniMax-H3 fused BF16 FFN SwiGLU requires SM100",
)
@pytest.mark.parametrize("cell", h3_gate_up_swiglu.CELLS, ids=lambda cell: cell.why)
def test_h3_gate_up_swiglu_matches_reference(cell, monkeypatch):
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(
        (spec["tokens"], spec["hidden"]), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    w = (
        torch.randn(
            (2 * spec["intermediate"], spec["hidden"]),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        * spec["hidden"] ** -0.5
    )
    cute_calls = 0
    quack_calls = 0
    orig_cute_run = ffn_swiglu_cute_module.run
    orig_quack_fn = ffn_swiglu_op_module.quack_gate_up_swiglu

    def _spy_cute_run(*args, **kwargs):
        nonlocal cute_calls
        result = orig_cute_run(*args, **kwargs)
        cute_calls += 1
        return result

    def _spy_quack(*args, **kwargs):
        nonlocal quack_calls
        result = orig_quack_fn(*args, **kwargs)
        quack_calls += 1
        return result

    monkeypatch.setattr(ffn_swiglu_cute_module, "run", _spy_cute_run)
    monkeypatch.setattr(ffn_swiglu_op_module, "quack_gate_up_swiglu", _spy_quack)
    assert h3_gate_up_swiglu.available(x.device)
    h3_gate_up_swiglu.is_valid(x, w)
    actual = h3_gate_up_swiglu(x, w)
    if ffn_swiglu_cute_module.ffn_swiglu_cute_shape_ok(w.shape, x.shape[-1]):
        assert cute_calls == 1 and quack_calls == 0
    else:
        assert quack_calls == 1 and cute_calls == 0
    expected = h3_gate_up_swiglu.reference(x, w)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
