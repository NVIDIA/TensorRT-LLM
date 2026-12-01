# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 QA for exact scalar quantization and the shared output cast."""

import pytest
import torch


@pytest.fixture(scope="module")
def conversion_modules(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("The conversion kernels require an SM107 GPU")
    if torch.cuda.get_device_properties(0).multi_processor_count != 212:
        pytest.skip("The fixed conversion grid requires the qualified 212-SM GPU")
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.minimax_h3_fp8__sm_107__u1.kernels import (
        conversion,
    )

    scales = torch.tensor([0.01, 0.1, 1.0, 10.0, 100.0] * 10, device="cuda", dtype=torch.float32)
    modules = conversion.prepare(scales, tmp_path_factory.mktemp("h3_fp8_conversions"))
    if modules[0] is None:
        pytest.skip(f"The conversion kernels were not built: {modules[3]['reason']}")
    return modules


def test_fewer_scales_than_blocks_build_the_same_kernels(tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("The conversion kernels require an SM107 GPU")
    if torch.cuda.get_device_properties(0).multi_processor_count != 212:
        pytest.skip("The fixed conversion grid requires the qualified 212-SM GPU")
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.minimax_h3_fp8__sm_107__u1.kernels import (
        conversion,
    )

    scales = torch.tensor([0.01, 0.1, 1.0, 10.0, 100.0] * 8 + [0.5, 2.0], device="cuda")
    quant, _, factors, proof = conversion.prepare(scales, tmp_path)
    if quant is None:
        pytest.skip(f"The conversion kernels were not built: {proof['reason']}")
    assert proof["unary_qualified"] and proof["scales"] == 42 and len(factors) == 42
    raw = torch.linspace(-450, 450, 2049, device="cuda", dtype=torch.bfloat16).reshape(1, 2049)
    for index in (0, 41):
        scale = scales[index : index + 1]
        expected = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(raw, scale)[0]
        assert torch.equal(
            quant.quantize_config(
                raw, scale, factors[index : index + 1], 0, quant.pdl, 848, 256
            ).view(torch.uint8),
            expected.view(torch.uint8),
        )


@pytest.mark.parametrize("length", [1, 7, 8, 9, 255, 256, 257, 2049])
def test_exact_conversion_and_odd_tails(conversion_modules, length):
    quant, cast, _, proof = conversion_modules
    assert proof["unary_qualified"]
    raw = torch.linspace(-450, 450, length, device="cuda", dtype=torch.bfloat16).reshape(1, length)
    scale = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    factor = quant.factors(scale, True, quant.pdl)
    output = quant.quantize_config(raw, scale, factor, 0, quant.pdl, 848, 256)
    expected = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(raw, scale)[0]
    assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
    converted = cast.cast(raw, 1, 848, 256)
    assert torch.equal(converted.view(torch.uint8), raw.float().view(torch.uint8))


def test_ops_use_the_built_conversions_with_identical_bytes(conversion_modules, monkeypatch):
    """``ops.output_cast`` and the quantize inside ``ops.attention_projection`` on the built kernels."""
    import tensorrt_llm  # noqa: F401  -- registers the trtllm operators
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.minimax_h3_fp8__sm_107__u1 import (
        ops,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.minimax_h3_fp8__sm_107__u1.kernels import (
        conversion,
        projection_residual,
    )

    quant, cast, factors, _ = conversion_modules
    device = torch.cuda.current_device()
    monkeypatch.setitem(conversion._MODULES, device, (quant, cast))
    built_calls = {"quantize": 0, "cast": 0}
    quantize_config, cast_kernel = quant.quantize_config, cast.cast

    def counted_quantize(*args):
        built_calls["quantize"] += 1
        return quantize_config(*args)

    def counted_cast(*args):
        built_calls["cast"] += 1
        return cast_kernel(*args)

    monkeypatch.setattr(quant, "quantize_config", counted_quantize)
    monkeypatch.setattr(cast, "cast", counted_cast)
    gen = torch.Generator(device="cuda").manual_seed(7)
    length, hidden_dim, qk = 2049, 5376, 7168
    hidden = torch.randn((1, length, hidden_dim), generator=gen, device="cuda").to(torch.bfloat16)
    assert torch.equal(ops.output_cast(hidden).view(torch.uint8), hidden.float().view(torch.uint8))
    assert built_calls == {"quantize": 0, "cast": 1}

    projection_residual.compile_kernel(
        device,
        hidden_dim,
        qk,
        projection_residual.ATTENTION_OUTPUT_GATE,
        torch.bfloat16,
        torch.int64,
    )
    raw = (torch.randn((1, length, qk), generator=gen, device="cuda") * 1.5).to(torch.bfloat16)
    weight = (torch.randn((hidden_dim, qk), generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    weight_scale = (weight.float().abs().max() / 448).reshape(1)
    weight = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(weight, weight_scale)[0]
    modulation = (torch.randn((3, 6 * hidden_dim), generator=gen, device="cuda") * 0.2).to(
        torch.bfloat16
    )
    indices = torch.randint(0, 3, (length,), generator=gen, device="cuda")
    norm_weight = torch.ones(hidden_dim, device="cuda", dtype=torch.bfloat16)
    # prepare() was given these scales: index 1 is 0.1.
    input_scale = torch.tensor([0.1], device="cuda", dtype=torch.float32)
    up_reciprocal = torch.reciprocal(torch.tensor([0.027])).cuda()

    def run():
        return ops.attention_projection(
            raw,
            weight.contiguous(),
            input_scale,
            weight_scale,
            hidden,
            norm_weight,
            modulation,
            indices,
            up_reciprocal,
            factors[1:2],
            1e-6,
        )

    built = run()
    assert built_calls == {"quantize": 1, "cast": 1}
    monkeypatch.setitem(conversion._MODULES, device, (None, None))
    installed = run()
    assert built_calls == {"quantize": 1, "cast": 1}
    for a, b in zip(built, installed):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
