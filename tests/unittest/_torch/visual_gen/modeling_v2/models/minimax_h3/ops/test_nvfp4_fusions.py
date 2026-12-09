# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 Modeling V2 fused SM100 NVFP4 kernels and loading helpers."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.nvfp4_weight_quantize import (
    pack_nvfp4_weight_scales,
    quantize_nvfp4,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    adaln_nvfp4_cute,
    comb_nvfp4_ffn_cutedsl,
    comb_nvfp4_qkv_cutedsl,
    nvfp4_gemm_kf,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import adaln as adaln_ops
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.quantized_gemm import (
    h3_nvfp4_gate_up_swiglu_nvfp4,
    h3_nvfp4_gemm,
    h3_nvfp4_qkv_qk_norm_rope,
    tunable_fp4_quantize,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.weights import (
    remap_feed_forward_weights,
)

_SKIP_NOT_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Requires SM100 (Blackwell B200) CUDA device",
)


@pytest.mark.cpu_only
def test_remap_feed_forward_weights_nvfp4_scales():
    weights = {
        "blocks.0.ff.net.0.proj.weight": torch.arange(32, dtype=torch.uint8).reshape(4, 8),
        "blocks.0.ff.net.0.proj.weight_scale": torch.arange(16, dtype=torch.uint8).reshape(4, 4),
        "blocks.0.ff.net.0.proj.weight_scale_2": torch.tensor(0.25),
        "blocks.0.ff.net.0.proj.input_scale": torch.tensor(0.5),
    }
    remapped = remap_feed_forward_weights(weights)
    assert torch.equal(
        remapped["blocks.0.ff.up.weight"], weights["blocks.0.ff.net.0.proj.weight"][:2]
    )
    assert torch.equal(
        remapped["blocks.0.ff.gate.weight"], weights["blocks.0.ff.net.0.proj.weight"][2:]
    )
    assert torch.equal(
        remapped["blocks.0.ff.up.weight_scale"], weights["blocks.0.ff.net.0.proj.weight_scale"][:2]
    )
    assert torch.equal(
        remapped["blocks.0.ff.gate.weight_scale"],
        weights["blocks.0.ff.net.0.proj.weight_scale"][2:],
    )
    assert remapped["blocks.0.ff.up.weight_scale_2"] is remapped["blocks.0.ff.gate.weight_scale_2"]
    assert remapped["blocks.0.ff.up.input_scale"] is remapped["blocks.0.ff.gate.input_scale"]


@pytest.mark.cpu_only
def test_checkpoint_linear_names_mapping():
    fn = MiniMaxH3Transformer3DModel._checkpoint_linear_names
    assert fn("transformer_blocks.0.attn.qkv_proj") == (
        "transformer_blocks.0.attn.to_q",
        "transformer_blocks.0.attn.to_k",
        "transformer_blocks.0.attn.to_v",
    )
    assert fn("transformer_blocks.0.ff.gate_up_proj") == ("transformer_blocks.0.ff.net.0.proj",)
    assert fn("transformer_blocks.0.ff.down_proj") == ("transformer_blocks.0.ff.net.2",)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cap,expected", [((10, 0), True), ((10, 3), False), ((12, 0), False), ((9, 0), False)]
)
def test_nvfp4_kernel_availability_gates_exact_sm100(cap, expected):
    dev = torch.device("cuda", 0)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=cap),
        patch.object(adaln_nvfp4_cute, "_CUTE_AVAILABLE", True),
        patch.object(comb_nvfp4_ffn_cutedsl, "_CUTE_AVAILABLE", True),
        patch.object(comb_nvfp4_qkv_cutedsl, "_CUTE_AVAILABLE", True),
        patch.object(nvfp4_gemm_kf, "_CUTE_AVAILABLE", True),
    ):
        assert adaln_nvfp4_cute.adaln_nvfp4_cute_available(dev) is expected
        assert comb_nvfp4_ffn_cutedsl.comb_nvfp4_ffn_cutedsl_available(dev) is expected
        assert comb_nvfp4_qkv_cutedsl.comb_nvfp4_qkv_cutedsl_available(dev) is expected
        assert nvfp4_gemm_kf.nvfp4_gemm_kf_available(dev) is expected
        assert adaln_nvfp4_cute.adaln_nvfp4_cute_available(torch.device("cpu")) is False


@pytest.mark.cpu_only
def test_pack_sfb_kf_cpu_shape_and_validation():
    n, k = 896, 64
    b_sf = torch.randint(0, 128, (n * (k // 16),), dtype=torch.uint8)
    packed = nvfp4_gemm_kf.pack_sfb_kf(b_sf, n, k)
    assert packed.dtype == torch.uint8
    assert packed.numel() == nvfp4_gemm_kf.nvfp4_gemm_kf_staged_numel(n, k)
    with pytest.raises(ValueError, match="n % 896"):
        nvfp4_gemm_kf.pack_sfb_kf(b_sf, 512, k)


@_SKIP_NOT_SM100
def test_adaln_nvfp4_cute_parity_and_execution():
    torch.manual_seed(0)
    rows, hidden = 257, adaln_nvfp4_cute.D
    x = torch.randn(1, rows, hidden, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(1, rows, hidden, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(4, hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")
    mod = torch.randn(4, 6 * hidden, dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, 4, (rows,), dtype=torch.int32, device="cuda")
    input_scale = torch.tensor(12.0, dtype=torch.float32, device="cuda")

    calls = {"ffn": 0, "ext": 0, "nm": 0}
    orig_ffn = adaln_nvfp4_cute._get_compiled_ffn
    orig_ext = adaln_nvfp4_cute._get_compiled_ext
    orig_nm = adaln_nvfp4_cute._get_compiled_norm_mod

    def wrap(key, fn):
        def _inner(dev_idx):
            calls[key] += 1
            return fn(dev_idx)

        return _inner

    with (
        patch.object(adaln_nvfp4_cute, "_get_compiled_ffn", wrap("ffn", orig_ffn)),
        patch.object(adaln_nvfp4_cute, "_get_compiled_ext", wrap("ext", orig_ext)),
        patch.object(adaln_nvfp4_cute, "_get_compiled_norm_mod", wrap("nm", orig_nm)),
    ):
        x1, q1, sf1 = adaln_ops.gate_res_norm_mod_nvfp4(
            x, a, w, mod, idx, 1e-6, 2, 4, 3, input_scale
        )
        rx1, rq1, rsf1 = adaln_ops.gate_res_norm_mod_nvfp4.reference(
            x, a, w, mod, idx, 1e-6, 2, 4, 3, input_scale
        )
        torch.testing.assert_close(x1, rx1, rtol=1e-2, atol=2e-2)
        assert q1.shape == rq1.shape and sf1.shape == rsf1.shape

        x2, q2, sf2 = adaln_ops.gate_res_norm_mod_ext_nvfp4(
            x, a, gate, w, mod, idx, 1e-6, 1, 0, input_scale
        )
        rx2, rq2, rsf2 = adaln_ops.gate_res_norm_mod_ext_nvfp4.reference(
            x, a, gate, w, mod, idx, 1e-6, 1, 0, input_scale
        )
        torch.testing.assert_close(x2, rx2, rtol=1e-2, atol=2e-2)
        assert q2.shape == rq2.shape and sf2.shape == rsf2.shape

        q3, sf3 = adaln_ops.norm_mod_nvfp4(x, w, mod, idx, 1e-6, 1, 0, input_scale)
        rq3, rsf3 = adaln_ops.norm_mod_nvfp4.reference(x, w, mod, idx, 1e-6, 1, 0, input_scale)
        assert q3.shape == rq3.shape and sf3.shape == rsf3.shape

    assert all(v == 1 for v in calls.values()), (
        f"Expected all 3 CuTe NVFP4 AdaLN ops to run: {calls}"
    )


@_SKIP_NOT_SM100
def test_comb_nvfp4_ffn_cutedsl_parity_and_execution():
    torch.manual_seed(0)
    rows = 257
    x_bf16 = torch.randn(rows, comb_nvfp4_ffn_cutedsl.K, dtype=torch.bfloat16, device="cuda") * 0.25
    in_scale = torch.tensor(12.0, dtype=torch.float32, device="cuda")
    a_fp4, a_sf = tunable_fp4_quantize(x_bf16, in_scale, 16)
    w_bf16 = (
        torch.randn(
            comb_nvfp4_ffn_cutedsl.N2, comb_nvfp4_ffn_cutedsl.K, dtype=torch.bfloat16, device="cuda"
        )
        * 0.1
    )
    b_fp4, b_sf_lin, w_scale_2 = quantize_nvfp4(w_bf16)
    b_sf = pack_nvfp4_weight_scales(b_sf_lin)
    alpha = (in_scale.reciprocal() * w_scale_2).float()
    out_scale = torch.tensor(12.0, dtype=torch.float32, device="cuda")

    calls = 0
    orig_compile = comb_nvfp4_ffn_cutedsl._get_compiled

    def spy_compile(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_compile(*args, **kwargs)

    with patch.object(comb_nvfp4_ffn_cutedsl, "_get_compiled", spy_compile):
        q_out, sf_out = h3_nvfp4_gate_up_swiglu_nvfp4(a_fp4, a_sf, b_fp4, b_sf, alpha, out_scale)
    assert calls == 1
    rq, rsf = h3_nvfp4_gate_up_swiglu_nvfp4.reference(a_fp4, a_sf, b_fp4, b_sf, alpha, out_scale)
    assert q_out.shape == rq.shape and sf_out.shape == rsf.shape
    match_ratio = (q_out == rq).float().mean().item()
    assert match_ratio > 0.90, f"Low NVFP4 FFN packed nibble match ratio: {match_ratio:.4f}"


@_SKIP_NOT_SM100
def test_comb_nvfp4_qkv_cutedsl_parity_and_execution():
    torch.manual_seed(0)
    rows = 257
    x_bf16 = (
        torch.randn(rows, comb_nvfp4_qkv_cutedsl.K_DIM, dtype=torch.bfloat16, device="cuda") * 0.25
    )
    in_scale = torch.tensor(12.0, dtype=torch.float32, device="cuda")
    a_fp4, a_sf = tunable_fp4_quantize(x_bf16, in_scale, 16)
    w_bf16 = (
        torch.randn(
            comb_nvfp4_qkv_cutedsl.N_QKV,
            comb_nvfp4_qkv_cutedsl.K_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.1
    )
    b_fp4, b_sf_lin, w_scale_2 = quantize_nvfp4(w_bf16)
    b_sf = pack_nvfp4_weight_scales(b_sf_lin)
    alpha = (in_scale.reciprocal() * w_scale_2).float()
    wq = torch.randn(comb_nvfp4_qkv_cutedsl.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    wk = torch.randn(comb_nvfp4_qkv_cutedsl.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    angles = torch.randn(rows, comb_nvfp4_qkv_cutedsl.ROT, dtype=torch.float32, device="cuda")
    cos, sin = torch.cos(angles), torch.sin(angles)

    calls = 0
    orig_compile = comb_nvfp4_qkv_cutedsl._get_compiled

    def spy_compile(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_compile(*args, **kwargs)

    with patch.object(comb_nvfp4_qkv_cutedsl, "_get_compiled", spy_compile):
        q, k, v = h3_nvfp4_qkv_qk_norm_rope(a_fp4, a_sf, b_fp4, b_sf, alpha, wq, wk, cos, sin)
    assert calls == 1
    rq, rk, rv = h3_nvfp4_qkv_qk_norm_rope.reference(
        a_fp4, a_sf, b_fp4, b_sf, alpha, wq, wk, cos, sin
    )
    torch.testing.assert_close(q, rq, rtol=3e-2, atol=8e-2)
    torch.testing.assert_close(k, rk, rtol=3e-2, atol=8e-2)
    torch.testing.assert_close(v, rv, rtol=2e-2, atol=5e-2)


@_SKIP_NOT_SM100
def test_nvfp4_gemm_kf_pack_sfb_gpu_cpu_parity_and_prepacked_gemm():
    torch.manual_seed(0)
    m, n, k = nvfp4_gemm_kf.SUPPORTED_M, 5376, 7168
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
    b_fp4, b_sf_lin, w_scale_2 = quantize_nvfp4(w_bf16)
    b_sf = pack_nvfp4_weight_scales(b_sf_lin)

    staged_gpu = nvfp4_gemm_kf.pack_sfb_kf(b_sf, n, k)
    staged_cpu = nvfp4_gemm_kf.pack_sfb_kf(b_sf.cpu(), n, k)
    assert torch.equal(staged_gpu.cpu(), staged_cpu)

    x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.25
    in_scale = torch.tensor(12.0, dtype=torch.float32, device="cuda")
    a_fp4, a_sf = tunable_fp4_quantize(x_bf16, in_scale, 16)
    alpha = (in_scale.reciprocal() * w_scale_2).float()

    calls = 0
    orig_gemm = nvfp4_gemm_kf._get_compiled_gemm

    def spy_gemm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_gemm(*args, **kwargs)

    with patch.object(nvfp4_gemm_kf, "_get_compiled_gemm", spy_gemm):
        out = h3_nvfp4_gemm(a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16, staged_sfb=staged_gpu)
    assert calls == 1
    ref = h3_nvfp4_gemm.reference(a_fp4, b_fp4, a_sf, b_sf, alpha, torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)
