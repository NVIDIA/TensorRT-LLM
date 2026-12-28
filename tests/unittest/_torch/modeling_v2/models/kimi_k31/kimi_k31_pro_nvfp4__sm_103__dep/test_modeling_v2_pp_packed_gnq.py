# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import gated_rmsnorm_mxfp8 as gnq


def test_pp_packed_gnq_tail_codes_and_swizzled_scales(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the packed prefill specialization runs on GB300")
    # A partial 128-row scale tile also checks the defined zero padding.
    rows, heads, width = 129, 96, 128
    gen = torch.Generator(device="cuda").manual_seed(182)
    x = torch.randn(rows * heads, width, device="cuda", dtype=torch.bfloat16, generator=gen)
    gate = torch.randn(rows, 4 * heads, width, device="cuda", dtype=x.dtype, generator=gen)[
        :, 3 * heads :
    ]
    weight = torch.randn(width, device="cuda", dtype=x.dtype, generator=gen)
    monkeypatch.delenv("TLLM_K31_FZ1_GNQ_GROUPED", raising=False)
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rms_norm_gated import (
        rms_norm_gated_token_major,
    )

    norm = rms_norm_gated_token_major(x, gate, weight, 1e-5, gate_activation="sigmoid")
    separate = mxfp8_quantize(norm.view(rows, -1), True, 32)
    fused = gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)
    for value, reference in zip(fused, separate, strict=True):
        assert torch.equal(value.view(torch.uint8), reference.view(torch.uint8))

    x[3, :6] = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 2**-126], device=x.device
    )
    expected = gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, grouped=2)
    actual = gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)
    for value, reference in zip(actual, expected, strict=True):
        assert torch.equal(value.view(torch.uint8), reference.view(torch.uint8))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)
    x.neg_()
    graph.replay()
    expected = gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5)
    for value, reference in zip(replay, expected, strict=True):
        assert torch.equal(value.view(torch.uint8), reference.view(torch.uint8))


def test_pp_packed_gnq_requires_aligned_inputs(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the packed prefill specialization runs on GB300")
    rows, heads, width = 129, 96, 128
    calls = []

    class CaptureLaunch:
        def __getitem__(self, grid):
            def capture(*args, **kwargs):
                calls.append(("triton", kwargs["PACKED"], kwargs["GROUPED"]))

            return capture

    monkeypatch.setattr(gnq, "_gated_rmsnorm_mxfp8_kernel", CaptureLaunch())

    def tensor(shape, offset):
        from math import prod

        raw = torch.empty(prod(shape) + 1, device="cuda", dtype=torch.bfloat16)
        return raw[offset : offset + prod(shape)].view(shape)

    monkeypatch.delenv("TLLM_K31_FZ1_GNQ_GROUPED", raising=False)
    for which in (None, "x", "z", "w"):
        x = tensor((rows * heads, width), int(which == "x"))
        packed = tensor((rows, 4 * heads, width), int(which == "z"))
        weight = tensor((width,), int(which == "w"))
        gate = packed[:, 3 * heads :]
        gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)
        if which is None:
            with monkeypatch.context() as mode:
                for value in ("2", "1", "0"):
                    mode.setenv("TLLM_K31_FZ1_GNQ_GROUPED", value)
                    gnq.gated_rmsnorm_mxfp8(x, gate, weight, 1e-5, packed_quant=True)
    assert calls == [
        *[("triton", True, 1)] * 3,
        ("triton", False, 0),
        *[("triton", False, 1)] * 3,
    ]
