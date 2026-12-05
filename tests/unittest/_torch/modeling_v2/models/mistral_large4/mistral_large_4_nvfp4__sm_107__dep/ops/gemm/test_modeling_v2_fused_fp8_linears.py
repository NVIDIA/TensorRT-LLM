# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU tests for the sm_107 dep target's fused FP8 linears:
`layer_norm_fp8_block_scale_linear` and `mla_v_up_fp8_block_scale_linear`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm.layer_norm_fp8_block_scale_linear import (  # noqa: E501
    layer_norm_fp8_block_scale_linear as ln_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm.layer_norm_fp8_block_scale_linear import (  # noqa: E501
    layer_norm_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
    HEADS,
    HIDDEN,
    KV_LORA,
    V_DIM,
    v_up_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
    mla_v_up_fp8_block_scale_linear as vup_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.cute_dsl_fp8_block_scale_linear import (  # noqa: E501
    cute_dsl_fp8_block_scale_linear,
    prepare_weight_scale,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm.quantization.utils.fp8_utils import get_col_major_tma_aligned_packed_tensor

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires a VR200/SM107 device",
)

MAX_CODE_MISMATCH = 1e-3
MAX_SCALE_MISMATCH = 1e-3


def _logical_scale(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    padded = (rows + 127) // 128 * 128
    return (
        scale[: padded * k // 32]
        .reshape(padded // 128, k // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded, k // 32)
    )


def _fp8_weight(n_out: int, k: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.randn(n_out, k, generator=g, device="cuda").to(torch.float8_e4m3fn)
    exponent = torch.randint(-6, 4, (n_out // 128, k // 128), device="cuda", generator=g)
    block_scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)
    packed = get_col_major_tma_aligned_packed_tensor(block_scale.repeat_interleave(128, dim=0))
    return weight, prepare_weight_scale(packed, k)


def _ln_inputs(spec, rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n, n_out = spec["n"], spec["n_out"]
    spread = torch.tensor([1e-3, 1e-2, 1e-1, 1.0], device="cuda").repeat((rows + 3) // 4)[:rows]
    offset = torch.randn(rows, 1, generator=g, device="cuda")
    x = (torch.randn(rows, n, generator=g, device="cuda") * spread[:, None] + offset).to(
        torch.bfloat16
    )
    norm_weight = (1.0 + 0.05 * torch.randn(n, generator=g, device="cuda")).clamp(0.89, 1.14)
    norm_bias = (0.03 * torch.randn(n, generator=g, device="cuda")).clamp(-0.09, 0.09)
    weight, weight_scale = _fp8_weight(n_out, n, g)
    return (
        x,
        norm_weight.to(torch.bfloat16),
        norm_bias.to(torch.bfloat16),
        spec["eps"],
        weight,
        weight_scale,
    )


def _vup_inputs(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    lat = (torch.randn(rows, HEADS, KV_LORA, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    v_half = (torch.randn(HEADS * V_DIM, KV_LORA, generator=g, device="cuda") * 0.05).to(
        torch.bfloat16
    )
    v_b_t = torch.transpose(v_half.reshape(HEADS, V_DIM, KV_LORA), 1, 2)
    weight, weight_scale = _fp8_weight(HIDDEN, HEADS * V_DIM, g)
    return lat, v_b_t, weight, weight_scale


@pytest.mark.parametrize("cell", ln_op.CELLS, ids=[c.why[:48] for c in ln_op.CELLS])
def test_layer_norm_fp8_linear_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ln_op)
    spec, seed = cell.spec, cell.seed_base()
    row_list = (
        list(range(spec["sweep_rows"][0], spec["sweep_rows"][1] + 1, 16)) + [spec["sweep_rows"][1]]
        if "sweep_rows" in spec
        else []
    ) + list(spec.get("graph_rows", ()))
    for rows in sorted(set(row_list)):
        args = _ln_inputs(spec, rows, seed + rows)
        x, nw, nb, eps, w, ws = args
        codes, scale = layer_norm_fp8_quantize(x, nw, nb, eps)
        normed = layer_norm(x, nw, nb, eps)
        ref_codes, ref_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            normed, use_r128c4_layout=True
        )
        assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
        ours = _logical_scale(scale, rows, x.shape[1])
        theirs = _logical_scale(ref_scale, rows, x.shape[1])
        assert torch.equal(ours[:rows], theirs[:rows])
        assert not bool(ours[rows:].any()), "padding rows hold a non-zero scale"
        out = ln_op(*args)
        assert_within_ulp(out, cute_dsl_fp8_block_scale_linear.reference(normed, w, ws), 4, 2)
        # End-to-end against fp64 layer_norm.reference: an occasional 1-bf16-ULP difference in
        # fp32 vs fp64 LayerNorm can straddle an FP8 quantization rounding boundary on one row.
        assert_within_ulp(out, ln_op.reference(*args), 8, 2)

    if spec.get("graph_rows"):
        rows = spec["graph_rows"][-1]
        static = _ln_inputs(spec, rows, seed + 1000)
        fresh = _ln_inputs(spec, rows, seed + 1001)
        layer_norm_fp8_quantize(*static[:4])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_out = layer_norm_fp8_quantize(*static[:4])
        for i in (0, 1, 2):
            static[i].copy_(fresh[i])
        graph.replay()
        exp = layer_norm_fp8_quantize(*fresh[:4])
        assert torch.equal(q_out[0].view(torch.uint8), exp[0].view(torch.uint8))
        assert torch.equal(q_out[1], exp[1])


@pytest.mark.parametrize("cell", vup_op.CELLS, ids=[c.why[:48] for c in vup_op.CELLS])
def test_mla_v_up_fp8_linear_cells(cell, certifying) -> None:  # noqa: F811
    certifying(vup_op)
    spec, seed = cell.spec, cell.seed_base()
    row_list = (
        list(range(spec["sweep_rows"][0], spec["sweep_rows"][1] + 1, 16)) + [spec["sweep_rows"][1]]
        if "sweep_rows" in spec
        else []
    ) + list(spec.get("graph_rows", ()))
    k = HEADS * V_DIM
    for rows in sorted(set(row_list)):
        lat, v_b_t, w, ws = _vup_inputs(rows, seed + rows)
        codes, scale = v_up_fp8_quantize(lat, v_b_t)
        attn = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
        bmm_out(
            torch.transpose(lat, 0, 1),
            v_b_t,
            torch.transpose(attn.reshape(rows, HEADS, V_DIM), 0, 1),
        )
        ref_codes, ref_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
            attn, use_r128c4_layout=True
        )
        ours, theirs = _logical_scale(scale, rows, k), _logical_scale(ref_scale, rows, k)
        assert (ours[:rows] != theirs[:rows]).float().mean().item() <= MAX_SCALE_MISMATCH
        assert not bool(ours[rows:].any()), "padding rows hold a non-zero scale"
        same_scale = (ours[:rows] == theirs[:rows]).repeat_interleave(32, dim=1)
        a, b = codes.view(torch.uint8).to(torch.int32), ref_codes.view(torch.uint8).to(torch.int32)
        differ = (a != b) & same_scale
        assert differ.float().mean().item() <= MAX_CODE_MISMATCH
        assert_within_ulp(vup_op(lat, v_b_t, w, ws), vup_op.reference(lat, v_b_t, w, ws), 4, 2)

    if spec.get("graph_rows"):
        rows = spec["graph_rows"][-1]
        static = _vup_inputs(rows, seed + 1000)
        fresh = _vup_inputs(rows, seed + 1001)
        v_up_fp8_quantize(*static[:2])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_out = v_up_fp8_quantize(*static[:2])
        for i in (0, 1):
            static[i].copy_(fresh[i])
        graph.replay()
        exp = v_up_fp8_quantize(*fresh[:2])
        assert torch.equal(q_out[0].view(torch.uint8), exp[0].view(torch.uint8))
        assert torch.equal(q_out[1], exp[1])
