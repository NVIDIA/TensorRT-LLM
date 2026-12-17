# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact conversions from prebuilt V2 native artifacts, including graph replay."""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import fp8_u1
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import (
    fp8_u1_conversion as conversion,
)


@pytest.fixture(params=(False, True), ids=("no_pdl", "pdl"))
def prepared(request):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Native FP8 U1 conversions require SM107")
    scales = torch.tensor([0.01, 0.1, 1.0, 10.0], device="cuda", dtype=torch.float32)
    device = scales.device.index
    previous = conversion._MODULES.get(device)
    factors = conversion.prepare(scales, pdl=request.param)
    try:
        yield (*conversion.modules_for_device(device), scales, factors)
    finally:
        if previous is None:
            conversion._MODULES.pop(device, None)
        else:
            conversion._MODULES[device] = previous


def test_all_bf16_patterns_and_tail(prepared):
    quant, cast, scales, factors = prepared
    # Every BF16 encoding, plus an odd tail; view compares preserve NaN and signed-zero bits.
    bits = torch.arange(65537, dtype=torch.int32).to(torch.int16)
    raw = bits.view(torch.bfloat16).cuda().reshape(1, -1)
    for index in range(scales.numel()):
        scale = scales[index : index + 1]
        actual = conversion.fp8_u1_quantize(
            quant.quantize_config,
            raw,
            scale,
            factors[index : index + 1],
            0,
            quant.pdl,
            conversion.BLOCKS,
            conversion.THREADS,
        )
        expected = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(raw, scale)[0]
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    actual = conversion.fp8_u1_cast(cast.cast, raw, 1, conversion.BLOCKS, conversion.THREADS)
    reference = conversion.fp8_u1_cast.reference(
        cast.cast, raw, 1, conversion.BLOCKS, conversion.THREADS
    )
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))


def test_output_cast_compile_and_capture(prepared):
    raw = torch.linspace(-450, 450, 2049, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(fp8_u1.fp8_u1_output_cast, fullgraph=True)
    expected = fp8_u1.fp8_u1_output_cast.reference(raw)
    torch.testing.assert_close(compiled(raw), expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = compiled(raw)
    graph.replay()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "length", [cell.spec["length"] for cell in conversion.Fp8U1QuantizeOut.CELLS]
)
def test_native_outputs_preserve_guards(prepared, length):
    quant, cast, scales, factors = prepared
    raw = torch.linspace(-450, 450, length, device="cuda", dtype=torch.bfloat16).reshape(1, -1)
    for dtype, launch in (
        (
            torch.float8_e4m3fn,
            lambda out: conversion.fp8_u1_quantize_out(
                quant.out_config,
                raw,
                scales[:1],
                factors[:1],
                out,
                0,
                quant.pdl,
                conversion.BLOCKS,
                conversion.THREADS,
            ),
        ),
        (
            torch.float32,
            lambda out: conversion.fp8_u1_cast_out(
                cast.out, raw, out, 1, conversion.BLOCKS, conversion.THREADS
            ),
        ),
    ):
        size = torch.empty((), dtype=dtype).element_size()
        owner = torch.full((length * size + 512,), 165, device="cuda", dtype=torch.uint8)
        out = owner[256:-256].view(dtype).reshape_as(raw)
        launch(out)
        reference = torch.empty_like(out)
        if dtype == torch.float8_e4m3fn:
            conversion.fp8_u1_quantize_out.reference(
                quant.out_config,
                raw,
                scales[:1],
                factors[:1],
                reference,
                0,
                quant.pdl,
                conversion.BLOCKS,
                conversion.THREADS,
            )
        else:
            conversion.fp8_u1_cast_out.reference(
                cast.out, raw, reference, 1, conversion.BLOCKS, conversion.THREADS
            )
        assert torch.equal(out.view(torch.uint8), reference.view(torch.uint8))
        assert bool((owner[:256] == 165).all())
        assert bool((owner[-256:] == 165).all())


@pytest.mark.parametrize("case", ("fp32", "noncontiguous_bf16"))
def test_output_cast_fallback_allocates(prepared, case):
    raw = torch.arange(34, device="cuda", dtype=torch.float32)
    if case == "noncontiguous_bf16":
        raw = raw.bfloat16()[::2]
        assert not raw.is_contiguous()
    actual = fp8_u1.fp8_u1_output_cast(raw)
    assert actual.data_ptr() != raw.data_ptr()
    torch.testing.assert_close(actual, raw.float(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", (0, 1, 2))
@pytest.mark.parametrize("length", [cell.spec["length"] for cell in conversion.Fp8U1Quantize.CELLS])
def test_quantize_wrapper_reference_and_guards(prepared, mode, length):
    quant, cast, scales, factors = prepared
    raw = torch.linspace(-500, 500, length, device="cuda", dtype=torch.bfloat16).reshape(1, -1)
    args = (
        quant.quantize_config,
        raw,
        scales[2:3],
        factors[2:3],
        mode,
        quant.pdl,
        conversion.BLOCKS,
        conversion.THREADS,
    )
    op = conversion.fp8_u1_quantize
    op.is_valid(*args)
    actual, expected = op(*args), op.reference(*args)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    cast_args = (cast.cast, raw, 1, conversion.BLOCKS, conversion.THREADS)
    conversion.fp8_u1_cast.is_valid(*cast_args)
    actual_cast = conversion.fp8_u1_cast(*cast_args)
    expected_cast = conversion.fp8_u1_cast.reference(*cast_args)
    assert torch.equal(actual_cast.view(torch.uint8), expected_cast.view(torch.uint8))
    with pytest.raises(AssertionError):
        op.is_valid(quant.quantize_config, raw.float(), *args[2:])
    with pytest.raises(AssertionError):
        op.is_valid(quant.quantize_config, raw, scales[:2], *args[3:])


def test_conversion_output_alias_is_rejected(prepared):
    _, cast, _, _ = prepared
    owner = torch.empty(512, device="cuda", dtype=torch.uint8)
    raw = owner[:128].view(torch.bfloat16)
    output = owner[:256].view(torch.float32)
    with pytest.raises(AssertionError):
        conversion.fp8_u1_cast_out.is_valid(
            cast.out, raw, output, 1, conversion.BLOCKS, conversion.THREADS
        )
