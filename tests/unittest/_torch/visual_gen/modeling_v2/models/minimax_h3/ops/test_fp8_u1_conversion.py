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
        actual = quant.quantize_config(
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
    actual = cast.cast(raw, 1, conversion.BLOCKS, conversion.THREADS)
    assert torch.equal(actual.view(torch.uint8), raw.float().view(torch.uint8))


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


@pytest.mark.parametrize("length", (1, 7, 8, 9, 255, 256, 257))
def test_native_outputs_preserve_guards(prepared, length):
    quant, cast, scales, factors = prepared
    raw = torch.linspace(-450, 450, length, device="cuda", dtype=torch.bfloat16).reshape(1, -1)
    for dtype, launch in (
        (
            torch.float8_e4m3fn,
            lambda out: quant.out_config(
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
        (torch.float32, lambda out: cast.out(raw, out, 1, conversion.BLOCKS, conversion.THREADS)),
    ):
        size = torch.empty((), dtype=dtype).element_size()
        owner = torch.full((length * size + 512,), 165, device="cuda", dtype=torch.uint8)
        out = owner[256:-256].view(dtype).reshape_as(raw)
        launch(out)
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
