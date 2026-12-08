# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm import bf16_gemm_quack as ops
from tensorrt_llm._utils import get_sm_version


@pytest.mark.cpu_only
def test_bf16_gemm_quack_shape_and_linear_guards():
    assert ops.bf16_gemm_quack_shape_ok(2048, 2048)
    assert not ops.bf16_gemm_quack_shape_ok(0, 2048)
    assert not ops.bf16_gemm_quack_shape_ok(2050, 2048)
    assert not ops.bf16_gemm_quack_shape_ok(2048, 2050)
    assert not ops.bf16_gemm_quack.supports_linear(
        in_features=2048, out_features=2048, has_quant=True
    )
    assert not ops.bf16_gemm_quack.supports_linear(
        in_features=2048, out_features=2048, has_bias=True
    )
    assert not ops.bf16_gemm_quack.supports_linear(in_features=1024, out_features=2048)
    x = torch.empty((4096, 2048), dtype=torch.bfloat16)
    w = torch.empty((2048, 2048), dtype=torch.bfloat16)
    assert not ops.bf16_gemm_quack.can_use(enabled=True, x=x, weight=w)


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="QuACK SM100 BF16 GEMM requires SM100",
)
@pytest.mark.parametrize("cell", ops.bf16_gemm_quack.CELLS, ids=lambda cell: cell.why)
def test_bf16_gemm_quack_matches_reference(cell, monkeypatch):
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn((spec["m"], spec["k"]), dtype=torch.bfloat16, device="cuda", generator=gen)
    w = (
        torch.randn((spec["n"], spec["k"]), dtype=torch.bfloat16, device="cuda", generator=gen)
        * spec["k"] ** -0.5
    )
    assert ops.bf16_gemm_quack_available(x.device)
    runner = ops._quack_bf16_gemm_runner()
    assert runner is not None
    orig_gemm_fn, cfg = runner
    quack_calls = 0

    def _spy_gemm_fn(*args, **kwargs):
        nonlocal quack_calls
        result = orig_gemm_fn(*args, **kwargs)
        quack_calls += 1
        return result

    monkeypatch.setattr(ops, "_quack_bf16_gemm_runner", lambda: (_spy_gemm_fn, cfg))
    ops.bf16_gemm_quack.is_valid(x, w)
    actual = torch.compile(ops.bf16_gemm_quack, fullgraph=True)(x, w)
    assert quack_calls == 1
    expected = ops.bf16_gemm_quack.reference(x, w)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)
