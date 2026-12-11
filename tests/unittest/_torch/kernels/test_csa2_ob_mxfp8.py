# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.custom_ops.mxfp8_gemm import MXFP8GemmUnifiedRunner
from tensorrt_llm._torch.modules.mxfp8_swapab import (
    CSA2_STREAMK_CLUSTERS,
    cached_max_active_clusters,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="Requires SM103",
)


@pytest.fixture
def ob_inputs(request):
    def quantize(rows):
        x = torch.randn(rows, 8192, dtype=torch.bfloat16, device="cuda")
        fp8, scale = torch.ops.trtllm.mxfp8_quantize(x, True)
        return fp8, scale

    return [*quantize(getattr(request, "param", 1536)), *quantize(5120)]


def test_high_ob_tactics_bitwise_and_graph(ob_inputs, monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    reference = MXFP8GemmUnifiedRunner(torch.bfloat16, ("trtllm_cutlass",))
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, ("trtllm_cutlass", "cutedsl_sm103_ob"))
    tactics = [
        tactic
        for tactic in runner.get_valid_tactics(ob_inputs, None)
        if tactic[0] == "cutedsl_sm103_ob"
    ]
    assert tactics == [("cutedsl_sm103_ob", 0)]

    expected = reference(ob_inputs)
    for tactic in tactics:
        actual = runner(ob_inputs, tactic=tactic)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [runner(ob_inputs, tactic=tactic) for tactic in tactics]
    # Replay with changed activations at the same addresses.
    first = ob_inputs[0][:1].clone()
    ob_inputs[0].copy_(first.expand_as(ob_inputs[0]))
    expected = reference(ob_inputs)
    for _ in range(2):
        graph.replay()
        for actual in captured:
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    act, *weights_and_scales = ob_inputs
    assert not runner.runners["cutedsl_sm103_ob"].get_valid_tactics(
        [act[:-1], *weights_and_scales], None
    )
    monkeypatch.setattr(runner.runners["cutedsl_sm103_ob"], "kernel_cache", {})
    fallback_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fallback_graph):
        fallback = runner(ob_inputs, tactic=tactics[0])
    fallback_graph.replay()
    assert torch.equal(fallback.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("ob_inputs", [16, 32], indirect=True)
def test_ob_streamk_accuracy_and_graph(ob_inputs, monkeypatch):
    if cached_max_active_clusters(ob_inputs[0].device.index, 2) != CSA2_STREAMK_CLUSTERS:
        pytest.skip("Requires a full GB300 launch")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, ("trtllm_cutlass", "cutedsl_sm103_ob"))
    tactic = ("cutedsl_sm103_ob", 1)
    assert tactic in runner.get_valid_tactics(ob_inputs, None)
    torch.testing.assert_close(
        runner(ob_inputs, tactic=tactic), runner(ob_inputs), atol=0.02, rtol=0.02
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = runner(ob_inputs, tactic=tactic)
    # A repeated row exercises the same partial-plane layout with new values.
    act = ob_inputs[0]
    row = act[:1].clone()
    act.copy_(row.expand_as(act))
    ref = runner(ob_inputs)
    graph.replay()
    torch.testing.assert_close(captured, ref, atol=0.02, rtol=0.02)
    first = captured.clone()
    graph.replay()
    assert torch.equal(captured.view(torch.uint8), first.view(torch.uint8))

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert tactic not in runner.get_valid_tactics(ob_inputs, None)
    assert torch.equal(runner(ob_inputs, tactic=tactic), ref)


@pytest.mark.parametrize("ob_inputs", [64], indirect=True)
@pytest.mark.parametrize("nvfp4,residual_after_wait", [(False, False), (True, True)])
def test_csa2_ob_split_mhc_replay(ob_inputs, nvfp4, residual_after_wait, monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.csa2.module import DeepseekV41Attention
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
    from tensorrt_llm._torch.modules.mhc.hyper_connection import mHC
    from tensorrt_llm._torch.modules.mhc.mhc_lowm import Csa2ObMhc, Csa2ObPartials
    from tensorrt_llm._torch.modules.mxfp8_swapab import (
        _CSA2_STREAMK_CONFIG,
        _run_cutedsl_mxfp8_gemm,
    )

    act, scales, weight, weight_scale = ob_inputs
    if (
        not get_env_enable_pdl()
        or cached_max_active_clusters(act.device.index, 2) != CSA2_STREAMK_CLUSTERS
    ):
        pytest.skip("Requires PDL and a full GB300 launch")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "0")
    request = Csa2ObMhc(1e-6, residual_after_wait=residual_after_wait, nvfp4=nvfp4)
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        reduce_output=False,
        quant_method=SimpleNamespace(uses_mxfp8_backend_autotune=True),
    )
    attn = SimpleNamespace(o_b_proj=linear, mapping=SimpleNamespace(tp_size=1))
    boundary = SimpleNamespace(mult=4, hidden_size=5120, lagged_coefficients=lambda _: (None,) * 3)
    residual = torch.randn((64, 4, 5120), dtype=torch.bfloat16, device=act.device)
    post = torch.randn((64, 4, 1), device=act.device)
    comb = torch.randn((64, 4, 4), device=act.device)
    pre = torch.randn((64, 4), device=act.device)
    norm = torch.ones(5120, dtype=torch.bfloat16, device=act.device)
    scale = torch.ones(1, device=act.device) if nvfp4 else None
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, ("cutedsl_sm103_ob",))
    assert not runner.get_valid_tactics(ob_inputs, None)

    def split(x):
        result = mHC.split_hc_lagged(
            boundary,
            x,
            residual,
            post,
            comb,
            pre,
            norm,
            request.norm_eps,
            nvfp4_scale=scale,
            residual_after_wait=residual_after_wait,
        )
        out = result[4]
        return (
            (result[0], out.unquantized_hidden_states, out.fp4_tensor, out.scaling_factor)
            if nvfp4
            else (result[0], out)
        )

    def fused():
        x = DeepseekV41Attention._quantized_o_b(attn, act, scales, streamk_mhc=request)
        assert isinstance(x, Csa2ObPartials)
        return split(x)

    fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert Csa2ObMhc(3e-6, residual_after_wait, nvfp4).project(ob_inputs) is None
        captured = fused()
    act.copy_(act[:1].clone().expand_as(act))
    expected = split(
        _run_cutedsl_mxfp8_gemm(
            act,
            scales.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            _CSA2_STREAMK_CONFIG,
        )
    )
    for _ in range(2):
        graph.replay()
        assert all(
            torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            for got, ref in zip(captured, expected)
        )
