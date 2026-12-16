# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared-expert SiTU quantization on GB300 verify batches."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
    situ_and_mul_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.situ_and_mul import situ_and_mul


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
@pytest.mark.parametrize(
    "rows,caps", [(120, (4.0, 25.0)), (129, (4.0, 25.0)), (174, (2.0, 12.5)), (192, (4.0, 25.0))]
)
def test_verify_situ_quant_scale_padding(rows: int, caps: tuple[float, float]) -> None:
    generator = torch.Generator(device="cuda").manual_seed(2012)
    x = torch.randn((rows, 12288), generator=generator, device="cuda", dtype=torch.bfloat16)
    codes, scales = situ_and_mul_mxfp8(x, *caps)

    def check(result: tuple[torch.Tensor, torch.Tensor]) -> None:
        reference = torch.ops.trtllm.mxfp8_quantize(situ_and_mul(x, *caps), True, 32)
        for actual, expected in zip(result, reference, strict=True):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    check((codes, scales))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        codes, scales = situ_and_mul_mxfp8(x, *caps)

    x.uniform_(-8.0, 8.0, generator=generator)
    x[0, :64] = 0
    x[1, 0] = float("inf")
    x[2, 32] = float("nan")
    codes.view(torch.uint8).fill_(0xA5)
    scales.fill_(0xA5)
    graph.replay()
    check((codes, scales))

    # Use the native quantize_with_block_size implementation for the pairwise BF16 maximum.
    # The SM103 MHC quantizer selected by some builds for >=128 rows handles NaN groups differently.
    x[3, 1:32:2] = float("nan")
    x[4, :32:2] = float("nan")
    graph.replay()
    expected_codes, expected_scales = torch.ops.trtllm.mxfp8_quantize(
        situ_and_mul(x[3:5], *caps), True, 32
    )
    assert torch.equal(codes[3:5].view(torch.uint8), expected_codes.view(torch.uint8))
    # R128c4 places these rows' first groups sixteen bytes apart.
    assert torch.equal(scales[48:65:16], expected_scales[:17:16])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_situ_and_mul_mxfp8_handles_65536_rows() -> None:
    """Grid-Y overflow guard: rows >= 65536 must launch cleanly and match reference on tail rows."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
        prepare_bf16_situ_table,
    )

    rows = 65536
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    table = prepare_bf16_situ_table(x.device, 4.0, 25.0)
    for tab in (None, table):
        codes, scales = situ_and_mul_mxfp8(x, 4.0, 25.0, table=tab)
        torch.cuda.synchronize()
        assert codes.shape == (rows, 128)
        ref_codes, _ = torch.ops.trtllm.mxfp8_quantize(situ_and_mul(x[-128:], 4.0, 25.0), True, 32)
        assert torch.equal(codes[-128:].view(torch.uint8), ref_codes.view(torch.uint8))
