# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as nn_functional

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm import gate_up_swiglu_quack as ops
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm import (
    gate_up_swiglu_quack as quack_mod,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.gate_up_swiglu_quack import (
    GateUpSwiGLUBf16Bias,
    _gate_up_swiglu_bf16_bias,
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_bf16_bias,
    gate_up_swiglu_quack_shape_ok,
    pack_interleaved_swiglu_for_quack,
)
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
    not torch.cuda.is_available() or get_sm_version() != 100,
    reason="QuACK FP16 SwiGLU requires SM100",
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
    assert ops.gate_up_swiglu_quack_fp16_available(x.device)
    ops.gate_up_swiglu_quack_fp16.is_valid(x, wi, bi)
    actual = ops.gate_up_swiglu_quack_fp16(x, wi, bi, tuned=False)
    expected = ops.gate_up_swiglu_quack_fp16.reference(x, wi, bi)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-3)


def _unwrap_custom_op(custom_op):
    return getattr(custom_op, "_init_fn", custom_op)


def _make_mock_cuda_tensor(shape: tuple[int, ...], dtype: torch.dtype, device: str = "cuda:0"):
    return SimpleNamespace(
        is_cuda=True,
        device=device,
        dtype=dtype,
        ndim=len(shape),
        shape=shape,
    )


@pytest.mark.cpu_only
def test_bf16_bias_archs_and_cells_exclude_sm90_and_sm120() -> None:
    expected_archs = frozenset({Arch.SM_100, Arch.SM_103})
    assert GateUpSwiGLUBf16Bias.ARCHS == expected_archs
    assert gate_up_swiglu_quack_bf16_bias.ARCHS == expected_archs
    for disallowed_name in ("SM_90", "SM_120", "SM_121"):
        disallowed_arch = getattr(Arch, disallowed_name, None)
        if disallowed_arch is not None:
            assert disallowed_arch not in GateUpSwiGLUBf16Bias.ARCHS
    assert len(GateUpSwiGLUBf16Bias.CELLS) >= 2
    bias_flags = {cell.spec.get("with_bias") for cell in GateUpSwiGLUBf16Bias.CELLS}
    assert bias_flags == {True, False}


@pytest.mark.cpu_only
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("gate_first", [False, True])
@pytest.mark.parametrize("input_shape", [(17, 32), (2, 13, 32)])
def test_bf16_bias_reference_matches_pytorch_swiglu_cpu(
    input_dtype: torch.dtype,
    with_bias: bool,
    gate_first: bool,
    input_shape: tuple[int, ...],
) -> None:
    hidden_size = input_shape[-1]
    intermediate_size = 24
    generator = torch.Generator(device="cpu").manual_seed(2026)
    inputs = torch.randn(input_shape, dtype=input_dtype, generator=generator) * 0.5
    raw_gate = (
        torch.randn((intermediate_size, hidden_size), dtype=input_dtype, generator=generator) * 0.25
    )
    raw_up = (
        torch.randn((intermediate_size, hidden_size), dtype=input_dtype, generator=generator) * 0.25
    )
    if gate_first:
        stacked_weight = torch.cat((raw_gate, raw_up), dim=0)
    else:
        stacked_weight = torch.cat((raw_up, raw_gate), dim=0)

    raw_gate_bias = None
    raw_up_bias = None
    stacked_bias = None
    if with_bias:
        raw_gate_bias = (
            torch.randn((intermediate_size,), dtype=input_dtype, generator=generator) * 0.1
        )
        raw_up_bias = (
            torch.randn((intermediate_size,), dtype=input_dtype, generator=generator) * 0.1
        )
        if gate_first:
            stacked_bias = torch.cat((raw_gate_bias, raw_up_bias), dim=0)
        else:
            stacked_bias = torch.cat((raw_up_bias, raw_gate_bias), dim=0)

    weight_interleaved, bias_interleaved = pack_interleaved_swiglu_for_quack(
        stacked_weight, stacked_bias, gate_first=gate_first
    )
    actual_ref = gate_up_swiglu_quack_bf16_bias.reference(
        inputs, weight_interleaved, bias_interleaved
    )

    gate_linear = nn_functional.linear(
        inputs.float(),
        raw_gate.float(),
        raw_gate_bias.float() if raw_gate_bias is not None else None,
    )
    up_linear = nn_functional.linear(
        inputs.float(),
        raw_up.float(),
        raw_up_bias.float() if raw_up_bias is not None else None,
    )
    expected = (nn_functional.silu(gate_linear) * up_linear).to(input_dtype)

    assert actual_ref.shape == (*input_shape[:-1], intermediate_size)
    assert actual_ref.dtype == input_dtype
    assert torch.allclose(actual_ref.float(), expected.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.cpu_only
def test_bf16_bias_is_valid_and_input_guards() -> None:
    assert gate_up_swiglu_quack_shape_ok(256, 200) is True
    assert gate_up_swiglu_quack_shape_ok(252, 200) is False
    assert gate_up_swiglu_quack_shape_ok(256, 204) is False

    valid_x = _make_mock_cuda_tensor((16, 32), torch.bfloat16)
    valid_x_3d = _make_mock_cuda_tensor((2, 16, 32), torch.bfloat16)
    valid_weight = _make_mock_cuda_tensor((64, 32), torch.bfloat16)
    valid_bias_bf16 = _make_mock_cuda_tensor((64,), torch.bfloat16)
    valid_bias_fp32 = _make_mock_cuda_tensor((64,), torch.float32)

    gate_up_swiglu_quack_bf16_bias.is_valid(valid_x, valid_weight)
    gate_up_swiglu_quack_bf16_bias.is_valid(valid_x, valid_weight, valid_bias_bf16)
    gate_up_swiglu_quack_bf16_bias.is_valid(valid_x_3d, valid_weight, valid_bias_fp32)

    cpu_x = torch.randn((16, 32), dtype=torch.bfloat16)
    cpu_weight = torch.randn((64, 32), dtype=torch.bfloat16)
    cpu_bias = torch.randn((64,), dtype=torch.bfloat16)

    raw_impl = _unwrap_custom_op(_gate_up_swiglu_bf16_bias)

    invalid_cases = [
        (cpu_x, cpu_weight, cpu_bias),
        (_make_mock_cuda_tensor((16, 32), torch.float16), valid_weight, None),
        (_make_mock_cuda_tensor((16, 32), torch.float32), valid_weight, None),
        (valid_x, _make_mock_cuda_tensor((64, 32), torch.float16), None),
        (valid_x, _make_mock_cuda_tensor((64, 32), torch.bfloat16, device="cuda:1"), None),
        (valid_x, _make_mock_cuda_tensor((64, 24), torch.bfloat16), None),
        (valid_x, _make_mock_cuda_tensor((62, 32), torch.bfloat16), None),
        (valid_x, _make_mock_cuda_tensor((63, 32), torch.bfloat16), None),
        (
            _make_mock_cuda_tensor((16, 20), torch.bfloat16),
            _make_mock_cuda_tensor((64, 20), torch.bfloat16),
            None,
        ),
        (valid_x, valid_weight, _make_mock_cuda_tensor((64,), torch.float16)),
        (valid_x, valid_weight, _make_mock_cuda_tensor((48,), torch.bfloat16)),
        (valid_x, valid_weight, _make_mock_cuda_tensor((2, 32), torch.bfloat16)),
        (valid_x, valid_weight, _make_mock_cuda_tensor((64,), torch.bfloat16, device="cuda:1")),
    ]
    for bad_x, bad_weight, bad_bias in invalid_cases:
        with pytest.raises(AssertionError):
            gate_up_swiglu_quack_bf16_bias.is_valid(bad_x, bad_weight, bad_bias)
        with pytest.raises(ValueError):
            raw_impl(bad_x, bad_weight, bad_bias, False)

    grad_x = torch.randn((16, 32), dtype=torch.bfloat16, requires_grad=True)
    with torch.enable_grad():
        with pytest.raises(ValueError, match="autograd"):
            gate_up_swiglu_quack_bf16_bias(grad_x, cpu_weight, cpu_bias)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cuda_available", "sm_version", "has_quack", "expected"),
    [
        (True, 100, True, True),
        (True, 103, True, True),
        (True, 120, True, False),
        (True, 90, True, False),
        (False, 100, True, False),
        (True, 100, False, False),
    ],
)
def test_availability_rejects_sm120_sm90_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    sm_version: int,
    has_quack: bool,
    expected: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(quack_mod, "get_sm_version", lambda: sm_version)
    monkeypatch.setattr(quack_mod, "_quack_gemm_act", lambda: (object() if has_quack else None))
    assert gate_up_swiglu_quack_available() is expected


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_bf16_bias_cuda_parity_with_reference(with_bias: bool, bias_dtype: torch.dtype) -> None:
    if not gate_up_swiglu_quack_available():
        pytest.skip("SM100/SM103 CUDA device and QuACK gemm_act are required")
    if not with_bias and bias_dtype == torch.float32:
        pytest.skip("duplicate no-bias case")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(2026)
    tokens, hidden_size, intermediate_size = 133, 256, 200
    inputs = (
        torch.randn((tokens, hidden_size), dtype=torch.bfloat16, device=device, generator=generator)
        * 0.35
    )
    raw_weight = (
        torch.randn(
            (2 * intermediate_size, hidden_size),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        * 0.05
    )
    raw_bias = (
        torch.randn((2 * intermediate_size,), dtype=bias_dtype, device=device, generator=generator)
        * 0.05
        if with_bias
        else None
    )
    weight_interleaved, bias_interleaved = pack_interleaved_swiglu_for_quack(
        raw_weight, raw_bias, gate_first=False
    )

    gate_up_swiglu_quack_bf16_bias.is_valid(inputs, weight_interleaved, bias_interleaved)
    with torch.no_grad():
        actual = gate_up_swiglu_quack_bf16_bias(inputs, weight_interleaved, bias_interleaved)
        expected = gate_up_swiglu_quack_bf16_bias.reference(
            inputs, weight_interleaved, bias_interleaved
        )
    torch.cuda.synchronize(device)

    assert actual.shape == expected.shape == (tokens, intermediate_size)
    assert actual.dtype == torch.bfloat16
    assert bool(torch.isfinite(actual).all().item())
    cosine = float(
        nn_functional.cosine_similarity(
            actual.float().reshape(1, -1), expected.float().reshape(1, -1), eps=1e-12
        ).item()
    )
    assert cosine >= 0.9995
    assert torch.allclose(actual.float(), expected.float(), atol=5e-2, rtol=5e-2)
