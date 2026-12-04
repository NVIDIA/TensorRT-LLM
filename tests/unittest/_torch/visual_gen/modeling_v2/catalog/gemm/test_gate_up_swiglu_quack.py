# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm import gate_up_swiglu_quack as ops
from tensorrt_llm._utils import get_sm_version


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="QuACK BF16 SwiGLU requires SM100 or SM103",
)
@pytest.mark.parametrize("cell", ops.gate_up_swiglu_quack_bf16.CELLS, ids=lambda cell: cell.why)
def test_quack_epilogue(cell):
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(
        (spec["tokens"], spec["hidden"]), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    weight = torch.randn(
        (2 * spec["intermediate"], spec["hidden"]),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    weight = weight * spec["hidden"] ** -0.5
    assert ops.gate_up_swiglu_quack_available()
    compiled = torch.compile(ops.gate_up_swiglu_quack_bf16, fullgraph=True)
    actual = compiled(x, weight)
    assert ops.gate_up_swiglu_quack_available()
    expected = ops.gate_up_swiglu_quack_bf16.reference(x, weight)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)


@pytest.mark.cpu_only
def test_pack_interleaved_swiglu_for_quack():
    w = torch.arange(16, dtype=torch.float16).reshape(4, 4)
    b = torch.tensor([10.0, 11.0, 20.0, 21.0], dtype=torch.float16)
    wi, bi = ops.pack_interleaved_swiglu_for_quack(w, b, gate_first=False)
    assert bi is not None
    # gate_first=False treats second half as gate -> even indices get gate, odd get up.
    torch.testing.assert_close(wi[0::2], w[2:])
    torch.testing.assert_close(wi[1::2], w[:2])
    torch.testing.assert_close(bi[0::2], b[2:])
    torch.testing.assert_close(bi[1::2], b[:2])


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="QuACK FP16 SwiGLU requires SM100 or SM103",
)
@pytest.mark.parametrize("cell", ops.gate_up_swiglu_quack_fp16.CELLS, ids=lambda cell: cell.why)
def test_quack_fp16_epilogue(cell):
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(
        (spec["tokens"], spec["hidden"]), dtype=torch.float16, device="cuda", generator=gen
    )
    weight = (
        torch.randn(
            (2 * spec["intermediate"], spec["hidden"]),
            dtype=torch.float16,
            device="cuda",
            generator=gen,
        )
        * spec["hidden"] ** -0.5
    )
    bias = (
        torch.randn((2 * spec["intermediate"],), dtype=torch.float16, device="cuda", generator=gen)
        * 0.1
        if spec["with_bias"]
        else None
    )
    wi, bi = ops.pack_interleaved_swiglu_for_quack(weight, bias, gate_first=False)
    assert ops.gate_up_swiglu_quack_available()
    ops.gate_up_swiglu_quack_fp16.is_valid(x, wi, bi)
    actual = ops.gate_up_swiglu_quack_fp16(x, wi, bi, tuned=False)
    expected = ops.gate_up_swiglu_quack_fp16.reference(x, wi, bi)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)
