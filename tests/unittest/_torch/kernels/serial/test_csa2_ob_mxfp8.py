# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.custom_ops.mxfp8_gemm import MXFP8GemmUnifiedRunner
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL
from tensorrt_llm._torch.modules import mxfp8_swapab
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
        return torch.ops.trtllm.mxfp8_quantize(x, True)

    return [*quantize(getattr(request, "param", 1536)), *quantize(5120)]


@triton.jit
def _fill_scales_after_pdl(scales, count: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    start = tl.extra.cuda.globaltimer()
    while tl.extra.cuda.globaltimer() - start < 200_000:
        pass
    for block in range(tl.cdiv(count, 1024)):
        i = block * 1024 + tl.arange(0, 1024)
        tl.store(scales + i, 127, i < count)


def test_high_ob_tactics_bitwise_and_graph(ob_inputs, monkeypatch):
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    backends = ("cutedsl_swap_ab", "trtllm_cutlass", "cutedsl_sm103_ob")
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, backends)
    native = runner.runners["trtllm_cutlass"]
    ob_runner = runner.runners["cutedsl_sm103_ob"]
    available = (cached_max_active_clusters(ob_inputs[0].device.index, 8) or 0) >= 15
    assert ob_runner.get_valid_tactics(ob_inputs, None) == ([0] if available else [])
    if not available:
        pytest.skip("Requires 15 eight-CTA clusters")
    tactic = ("cutedsl_sm103_ob", 0)
    assert torch.equal(runner(ob_inputs, tactic=tactic), native(ob_inputs))
    scale_bytes = ob_inputs[-1].view(torch.uint8)

    def write_scales():
        if TRTLLM_ENABLE_PDL:
            # pyrefly: ignore [unexpected-keyword]  # Triton consumes this launch option.
            _fill_scales_after_pdl[(1,)](scale_bytes, scale_bytes.numel(), launch_pdl=True)

    write_scales()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert ob_runner.get_valid_tactics(ob_inputs, None) == [0]
        write_scales()
        captured = runner(ob_inputs, tactic=tactic)
    act = ob_inputs[0]
    act.copy_(act[:1].clone().expand_as(act))
    expected = native(ob_inputs)
    if TRTLLM_ENABLE_PDL:
        scale_bytes.fill_(126)
    graph.replay()
    assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))

    monkeypatch.setattr(mxfp8_swapab, "_resolve_cache", lambda _: {})
    fallback_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fallback_graph):
        assert ob_runner.get_valid_tactics(ob_inputs, None) == []
        fallback = runner(ob_inputs, tactic=tactic)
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
    act, a_scale, weight, weight_scale = ob_inputs
    project = partial(runner, ob_inputs, tactic=tactic)
    if act.shape[0] == 32:
        from tensorrt_llm._torch.custom_ops import torch_custom_ops
        from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
            csa2_mxfp8_linear as v2,
        )

        def select_tactic(_, candidates, inputs, tune):
            assert tactic in candidates.get_valid_tactics(inputs, None)
            return tactic

        monkeypatch.setattr(torch_custom_ops, "_choose_mxfp8_tactic", select_tactic)
        monkeypatch.setattr(v2, "_tune_rows", (32,))
        monkeypatch.setattr(v2, "_tuned", set())
        v2._tune_weight(weight, weight_scale)
        alpha = torch.ones(1, device=act.device)
        project = partial(v2._quantized_gemm, act, a_scale, weight, weight_scale, alpha)

    project()
    runner(ob_inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert tactic in runner.get_valid_tactics(ob_inputs, None)
        captured = project()
    act.copy_(act[:1].clone().expand_as(act))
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
@pytest.mark.parametrize("nvfp4,residual_after_wait", [(False, False), (False, True), (True, True)])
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
    request = Csa2ObMhc(1e-6, residual_after_wait, nvfp4)
    linear = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        reduce_output=False,
        mxfp8_allowed_backends=("trtllm_cutlass", "cutedsl_sm103_ob"),
        quant_method=SimpleNamespace(uses_mxfp8_backend_autotune=True),
    )
    attn = SimpleNamespace(
        o_b_proj=linear,
        mapping=SimpleNamespace(tp_size=1, enable_attention_dp=False),
        _reduce_o_b=lambda x: x,
    )
    boundary = SimpleNamespace(mult=4, hidden_size=5120, lagged_coefficients=lambda _: (None,) * 3)
    residual = torch.randn((64, 4, 5120), dtype=torch.bfloat16, device=act.device)
    post = torch.randn((64, 4, 1), device=act.device)
    comb = torch.randn((64, 4, 4), device=act.device)
    pre = torch.randn((64, 4), device=act.device)
    norm = torch.ones(5120, dtype=torch.bfloat16, device=act.device)
    scale = torch.ones(1, device=act.device) if nvfp4 else None

    def split(x, norm_eps=request.norm_eps):
        result = mHC.split_hc_lagged(
            boundary,
            x,
            residual,
            post,
            comb,
            pre,
            norm,
            norm_eps,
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
    project = DeepseekV41Attention._quantized_o_b
    cold = Csa2ObMhc(3e-6, residual_after_wait, nvfp4)
    operands = (act, scales.view(torch.uint8), weight, weight_scale.view(torch.uint8))
    if not nvfp4:
        split(project(attn, act, scales), cold.norm_eps)
    fallback = ()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused()
        if not nvfp4:
            ordinary = project(attn, act, scales, streamk_mhc=cold)
            assert isinstance(ordinary, torch.Tensor)
            fallback = split(ordinary, cold.norm_eps)
    act.copy_(act[:1].clone().expand_as(act))
    native = project(attn, act, scales, streamk_mhc=request, allowed_backends=("trtllm_cutlass",))
    assert isinstance(native, torch.Tensor)
    streamk = _run_cutedsl_mxfp8_gemm(*operands, _CSA2_STREAMK_CONFIG)
    torch.testing.assert_close(streamk, native, atol=0.02, rtol=0.02)
    expected = split(streamk)
    if not nvfp4:
        fallback_ref = split(project(attn, act, scales), cold.norm_eps)
        captured, expected = captured + fallback, expected + fallback_ref
    for _ in range(2):
        graph.replay()
        for got, ref in zip(captured, expected, strict=True):
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
