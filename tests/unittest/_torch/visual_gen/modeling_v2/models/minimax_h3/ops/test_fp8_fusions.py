# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 Modeling V2 static-FP8 fused SM100 kernels and loading helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization._fp8_static_quant import (
    fp8_static_quant,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_quantize import (
    native_static_fp8_per_tensor_quantize,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.mlp import GatedMLP
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
    adaln_cute,
    kf_fp8_down_proj,
    kf_fp8_qkv_rope,
    sp_fp8_ffn_cutedsl,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops import adaln as adaln_ops
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.quantized_gemm import (
    fp8_scaled_gemm,
    h3_fp8_gate_up_swiglu_fp8,
    h3_fp8_qkv_qk_norm_rope,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.weights import (
    remap_feed_forward_weights,
)

_SKIP_NOT_SM100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Requires SM100 (Blackwell B200) CUDA device",
)


@pytest.mark.cpu_only
def test_remap_feed_forward_weights_splits_rows_and_shares_scalar_scales():
    weights = {
        "blocks.0.ff.net.0.proj.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4),
        "blocks.0.ff.net.0.proj.bias": torch.arange(4, dtype=torch.float32),
        "blocks.0.ff.net.0.proj.weight_scale": torch.tensor([0.25]),
        "blocks.0.ff.net.0.proj.input_scale": torch.tensor(0.5),
        "blocks.0.ff.net.0.proj.weight_scale_2": torch.tensor(0.125),
    }
    remapped = remap_feed_forward_weights(weights)
    assert torch.equal(
        remapped["blocks.0.ff.up.weight"], weights["blocks.0.ff.net.0.proj.weight"][:2]
    )
    assert torch.equal(
        remapped["blocks.0.ff.gate.weight"], weights["blocks.0.ff.net.0.proj.weight"][2:]
    )
    assert torch.equal(remapped["blocks.0.ff.up.bias"], weights["blocks.0.ff.net.0.proj.bias"][:2])
    assert torch.equal(
        remapped["blocks.0.ff.gate.bias"], weights["blocks.0.ff.net.0.proj.bias"][2:]
    )
    assert remapped["blocks.0.ff.up.weight_scale"] is remapped["blocks.0.ff.gate.weight_scale"]
    assert remapped["blocks.0.ff.up.input_scale"] is remapped["blocks.0.ff.gate.input_scale"]
    assert remapped["blocks.0.ff.up.weight_scale_2"] is remapped["blocks.0.ff.gate.weight_scale_2"]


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
    assert fn("transformer_blocks.0.attn.to_out.0") == ("transformer_blocks.0.attn.to_out.0",)


@pytest.mark.cpu_only
def test_mlp_refresh_quantization_fusions_respects_down_proj_quant():
    mlp = GatedMLP.__new__(GatedMLP)
    mlp.gate_up_proj = SimpleNamespace(has_any_quant=False, dtype=torch.bfloat16)
    mlp.down_proj = SimpleNamespace(has_fp8_block_scales=False, has_fp8_qdq=True)
    with (
        patch(
            "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.mlp.h3_gate_up_swiglu.available",
            return_value=True,
        ),
        patch(
            "tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.mlp.h3_gate_up_swiglu.supports_projection",
            return_value=True,
        ),
    ):
        mlp.refresh_quantization_fusions()
        assert mlp.fuse_bf16_gate_up_swiglu is False
        assert mlp._fuse_gate_up_swiglu_static is False

        mlp.down_proj.has_fp8_qdq = False
        mlp.down_proj.has_fp8_block_scales = True
        mlp.refresh_quantization_fusions()
        assert mlp.fuse_bf16_gate_up_swiglu is False

        mlp.down_proj.has_fp8_block_scales = False
        mlp.refresh_quantization_fusions()
        assert mlp.fuse_bf16_gate_up_swiglu is True
        assert mlp._fuse_gate_up_swiglu_static is True


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cap,expected", [((10, 0), True), ((10, 3), False), ((12, 0), False), ((9, 0), False)]
)
def test_fp8_kernel_availability_gates_exact_sm100(cap, expected):
    dev = torch.device("cuda", 0)
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=cap),
        patch.object(kf_fp8_down_proj, "_CUTE_DSL_AVAILABLE", True),
        patch.object(kf_fp8_qkv_rope, "_CUTE_DSL_AVAILABLE", True),
        patch.object(sp_fp8_ffn_cutedsl, "_CUTE_DSL_AVAILABLE", True),
    ):
        assert kf_fp8_down_proj.kf_fp8_down_proj_available(dev) is expected
        assert kf_fp8_qkv_rope.kf_fp8_qkv_rope_available(dev) is expected
        assert sp_fp8_ffn_cutedsl.sp_fp8_ffn_cutedsl_available(dev) is expected
        assert kf_fp8_down_proj.kf_fp8_down_proj_available(torch.device("cpu")) is False


@_SKIP_NOT_SM100
def test_fp8_static_quant_custom_op_bit_exact():
    torch.manual_seed(0)
    scale = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    for shape in ((257, 5376), (0, 5376), (17, 64)):
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 4.0
        out = fp8_static_quant(x, scale)
        if x.numel() == 0:
            assert out.shape == shape and out.dtype == torch.float8_e4m3fn
        else:
            ref = native_static_fp8_per_tensor_quantize(x, scale)
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


@_SKIP_NOT_SM100
def test_adaln_fp8_and_ext_cute_parity_and_execution():
    torch.manual_seed(0)
    rows, hidden = 257, adaln_cute.D
    x = torch.randn(1, rows, hidden, dtype=torch.bfloat16, device="cuda")
    a = torch.randn(1, rows, hidden, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(4, hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(hidden, dtype=torch.bfloat16, device="cuda")
    mod = torch.randn(4, 6 * hidden, dtype=torch.bfloat16, device="cuda")
    idx = torch.randint(0, 4, (rows,), dtype=torch.int32, device="cuda")
    scale = torch.tensor(0.25, dtype=torch.float32, device="cuda")

    calls = {"fp8": 0, "ext": 0, "ext_fp8": 0, "nm_fp8": 0}
    orig_fp8 = adaln_cute._get_compiled_fp8
    orig_ext = adaln_cute._get_compiled_ext
    orig_ext_fp8 = adaln_cute._get_compiled_ext_fp8
    orig_nm_fp8 = adaln_cute._get_compiled_norm_mod_fp8

    def wrap(key, fn):
        def _inner(dev_idx):
            calls[key] += 1
            return fn(dev_idx)

        return _inner

    with (
        patch.object(adaln_cute, "_get_compiled_fp8", wrap("fp8", orig_fp8)),
        patch.object(adaln_cute, "_get_compiled_ext", wrap("ext", orig_ext)),
        patch.object(adaln_cute, "_get_compiled_ext_fp8", wrap("ext_fp8", orig_ext_fp8)),
        patch.object(adaln_cute, "_get_compiled_norm_mod_fp8", wrap("nm_fp8", orig_nm_fp8)),
    ):
        x1, q1 = adaln_ops.gate_res_norm_mod_fp8(x, a, w, mod, idx, adaln_cute.EPS, 2, 4, 3, scale)
        rx1, rq1 = adaln_ops.gate_res_norm_mod_fp8.reference(
            x, a, w, mod, idx, adaln_cute.EPS, 2, 4, 3, scale
        )
        torch.testing.assert_close(x1, rx1, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(q1.float(), rq1.float(), rtol=1e-1, atol=0.5)

        x2, m2 = adaln_ops.gate_res_norm_mod_ext(x, a, gate, w, mod, idx, adaln_cute.EPS, 1, 0)
        rx2, rm2 = adaln_ops.gate_res_norm_mod_ext.reference(
            x, a, gate, w, mod, idx, adaln_cute.EPS, 1, 0
        )
        torch.testing.assert_close(x2, rx2, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(m2, rm2.bfloat16(), rtol=2e-2, atol=5e-2)

        x3, q3 = adaln_ops.gate_res_norm_mod_ext_fp8(
            x, a, gate, w, mod, idx, adaln_cute.EPS, 1, 0, scale
        )
        rx3, rq3 = adaln_ops.gate_res_norm_mod_ext_fp8.reference(
            x, a, gate, w, mod, idx, adaln_cute.EPS, 1, 0, scale
        )
        torch.testing.assert_close(x3, rx3, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(q3.float(), rq3.float(), rtol=1e-1, atol=0.5)

        q4 = adaln_ops.norm_mod_fp8(x, w, mod, idx, adaln_cute.EPS, 1, 0, scale)
        rq4 = adaln_ops.norm_mod_fp8.reference(x, w, mod, idx, adaln_cute.EPS, 1, 0, scale)
        torch.testing.assert_close(q4.float(), rq4.float(), rtol=1e-1, atol=0.5)

    assert all(v == 1 for v in calls.values()), f"Expected all 4 CuTe ops to run: {calls}"


@_SKIP_NOT_SM100
def test_kf_fp8_down_proj_parity_and_bounded_compile_cache():
    torch.manual_seed(0)
    weight = (torch.randn(kf_fp8_down_proj.N, kf_fp8_down_proj.K, device="cuda") * 0.1).to(
        torch.float8_e4m3fn
    )
    sa = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    sb = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    kf_fp8_down_proj._compiled.clear()

    for rows in (1, 64, 129, 512, 513):
        x = (torch.randn(rows, kf_fp8_down_proj.K, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        out = fp8_scaled_gemm(x, weight, sa, sb, torch.bfloat16)
        ref = fp8_scaled_gemm.reference(x, weight, sa, sb, torch.bfloat16)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)

    # rows=512 and rows=513 must share the single dynamic large bucket kernel.
    assert len(kf_fp8_down_proj._compiled) == 4


@_SKIP_NOT_SM100
def test_sp_fp8_ffn_cutedsl_parity_and_execution():
    torch.manual_seed(0)
    rows = 257
    x = (torch.randn(rows, sp_fp8_ffn_cutedsl.K_DIM, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    weight = (
        torch.randn(sp_fp8_ffn_cutedsl.N_DIM, sp_fp8_ffn_cutedsl.K_DIM, device="cuda") * 0.1
    ).to(torch.float8_e4m3fn)
    sa = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    sb = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    ds = torch.tensor(0.5, dtype=torch.float32, device="cuda")

    calls = 0
    orig_run = sp_fp8_ffn_cutedsl.run

    def spy_run(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_run(*args, **kwargs)

    with patch.object(sp_fp8_ffn_cutedsl, "run", spy_run):
        out = h3_fp8_gate_up_swiglu_fp8(x, weight, sa, sb, ds)
    assert calls == 1
    ref = h3_fp8_gate_up_swiglu_fp8.reference(x, weight, sa, sb, ds)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-1, atol=0.5)


@_SKIP_NOT_SM100
def test_kf_fp8_qkv_rope_parity_and_execution():
    torch.manual_seed(0)
    weight = (torch.randn(kf_fp8_qkv_rope.N_QKV, kf_fp8_qkv_rope.K_DIM, device="cuda") * 0.1).to(
        torch.float8_e4m3fn
    )
    sa = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    sb = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    wq = torch.randn(kf_fp8_qkv_rope.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    wk = torch.randn(kf_fp8_qkv_rope.HEAD_DIM, dtype=torch.bfloat16, device="cuda")

    for rows in (1, 16, 257):
        x = (torch.randn(rows, kf_fp8_qkv_rope.K_DIM, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        angles = torch.randn(rows, kf_fp8_qkv_rope.ROT, dtype=torch.float32, device="cuda")
        cos, sin = torch.cos(angles), torch.sin(angles)
        q, k, v = h3_fp8_qkv_qk_norm_rope(x, weight, sa, sb, wq, wk, cos, sin)
        rq, rk, rv = h3_fp8_qkv_qk_norm_rope.reference(x, weight, sa, sb, wq, wk, cos, sin)
        torch.testing.assert_close(q, rq, rtol=3e-2, atol=8e-2)
        torch.testing.assert_close(k, rk, rtol=3e-2, atol=8e-2)
        torch.testing.assert_close(v, rv, rtol=2e-2, atol=5e-2)
