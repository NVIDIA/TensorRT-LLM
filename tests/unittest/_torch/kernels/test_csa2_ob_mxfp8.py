# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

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


@triton.jit
def _fill_scales_after_pdl(scales, count: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    for block in range(tl.cdiv(count, 1024)):
        i = block * 1024 + tl.arange(0, 1024)
        tl.store(scales + i, 127, i < count)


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
    scale_bytes = ob_inputs[-1].view(torch.uint8)
    _fill_scales_after_pdl[(1,)](scale_bytes, scale_bytes.numel(), launch_pdl=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _fill_scales_after_pdl[(1,)](scale_bytes, scale_bytes.numel(), launch_pdl=True)
        captured = [runner(ob_inputs, tactic=tactic) for tactic in tactics]
    # Replay with changed activations at the same addresses.
    first = ob_inputs[0][:1].clone()
    ob_inputs[0].copy_(first.expand_as(ob_inputs[0]))
    expected = reference([*ob_inputs[:-1], torch.full_like(scale_bytes, 127)])
    for _ in range(2):
        scale_bytes.fill_(126)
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
    act, a_scale, weight, weight_scale = ob_inputs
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

        def project():
            return v2._quantized_gemm(act, a_scale, weight, weight_scale, alpha)
    else:

        def project():
            return runner(ob_inputs, tactic=tactic)

    torch.testing.assert_close(project(), runner(ob_inputs), atol=0.02, rtol=0.02)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = project()
    # A repeated row exercises the same partial-plane layout with new values.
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
        mxfp8_allowed_backends=("trtllm_cutlass",),
        quant_method=SimpleNamespace(uses_mxfp8_backend_autotune=True),
    )
    attn = SimpleNamespace(
        o_b_proj=linear, mapping=SimpleNamespace(tp_size=1), _reduce_o_b=lambda x: x
    )
    boundary = SimpleNamespace(mult=4, hidden_size=5120, lagged_coefficients=lambda _: (None,) * 3)
    residual = torch.randn((64, 4, 5120), dtype=torch.bfloat16, device=act.device)
    post = torch.randn((64, 4, 1), device=act.device)
    comb = torch.randn((64, 4, 4), device=act.device)
    pre = torch.randn((64, 4), device=act.device)
    norm = torch.ones(5120, dtype=torch.bfloat16, device=act.device)
    scale = torch.ones(1, device=act.device) if nvfp4 else None
    runner = MXFP8GemmUnifiedRunner(torch.bfloat16, ("cutedsl_sm103_ob",))
    assert not runner.get_valid_tactics(ob_inputs, None)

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
    expected = split(
        _run_cutedsl_mxfp8_gemm(
            act,
            scales.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            _CSA2_STREAMK_CONFIG,
        )
    )
    if not nvfp4:
        fallback_ref = split(project(attn, act, scales), cold.norm_eps)
        captured, expected = captured + fallback, expected + fallback_ref
    for _ in range(2):
        graph.replay()
        assert all(
            torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
            for got, ref in zip(captured, expected)
        )


def test_decoder_forwards_streamk_mhc_to_csa2(monkeypatch):
    from tensorrt_llm._torch.models import modeling_deepseekv41 as model

    attn = model.DeepseekV41Attention.__new__(model.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    attn.o_b_proj = SimpleNamespace(reduce_output=False)

    def project(_, hidden_states, positions, metadata, *, hidden_states_mxfp8, streamk_mhc):
        assert streamk_mhc == (model.Csa2ObMhc(1e-6, True, False) if len(positions) == 64 else None)
        return hidden_states

    monkeypatch.setattr(model.CSA2Attention, "forward", project)
    monkeypatch.setattr(model, "is_in_breakable_cuda_graph", lambda: False)
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    decoder = SimpleNamespace(
        engram=None,
        _mhc_split=lambda *args, ffn=False, **kwargs: ffn,
        hc_attn=SimpleNamespace(pre_mapping_lagged=lambda r, *a, **kw: (None, None, None, r[:, 0])),
        hc_ffn=SimpleNamespace(
            split_hc_lagged=lambda x, r, *a, **kw: (r, None, None, None, x, None)
        ),
        input_layernorm=norm,
        post_attention_layernorm=norm,
        self_attn=attn,
        disable_attn_allreduce=False,
        _moe_nvfp4_input=False,
        _mhc_coeff_stream=None,
        _mhc_ffn_events=None,
        mlp=SimpleNamespace(),
        _v41_defer_post_mapping=True,
        _v41_is_last_layer=False,
        _v41_next_consumes_folded_moe=False,
        forward_MoE=lambda **kw: kw["hidden_states"],
    )
    for rows in (64, 63):
        residual = torch.randn(rows, 4, 8)
        state = model.DeepseekV41DecoderLayer.forward(
            decoder, torch.arange(rows), model.HCState.resolved(residual), None
        )
        torch.testing.assert_close(state.x_prev, residual[:, 0])
