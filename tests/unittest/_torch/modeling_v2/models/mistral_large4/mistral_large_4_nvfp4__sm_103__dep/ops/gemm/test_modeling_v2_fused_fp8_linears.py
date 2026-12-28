# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU tests for the sm_103 dep target's fused FP8 linears:
`layer_norm_fp8_block_scale_linear` and `mla_v_up_fp8_block_scale_linear`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.layer_norm_fp8_block_scale_linear import (  # noqa: E501
    HIDDEN as LN_HIDDEN,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.layer_norm_fp8_block_scale_linear import (  # noqa: E501
    layer_norm_fp8_block_scale_linear as ln_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.layer_norm_fp8_block_scale_linear import (  # noqa: E501
    layer_norm_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
    HEADS,
    HIDDEN,
    KV_LORA,
    V_DIM,
    v_up_fp8_quantize,
    v_up_fp8_quantize_into,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.gemm.mla_v_up_fp8_block_scale_linear import (  # noqa: E501
    mla_v_up_fp8_block_scale_linear as vup_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
    scale_leading_dim,
)
from tensorrt_llm.quantization.utils.fp8_utils import get_col_major_tma_aligned_packed_tensor

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires a GB300/SM103 device",
)

MAX_CODE_MISMATCH = 1e-3
MAX_SCALE_MISMATCH = 1e-3


def _fp8_weight(n_out: int, k: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.randn(n_out, k, generator=g, device="cuda").to(torch.float8_e4m3fn)
    exponent = torch.randint(-6, 4, (n_out // 128, k // 128), device="cuda", generator=g)
    block_scale = torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)
    packed = get_col_major_tma_aligned_packed_tensor(block_scale.repeat_interleave(128, dim=0))
    return weight, packed


def _unpack_scale_bytes(scale: torch.Tensor, k: int) -> torch.Tensor:
    rows = scale.shape[0]
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=scale.device)
    return ((scale.unsqueeze(-1) >> shifts) & 0xFF).reshape(rows, -1)[:, : k // 128]


def _check_scale_layout_and_padding(scale: torch.Tensor, rows: int, k: int) -> None:
    num_words = ((k // 128) + 3) // 4
    ld = scale_leading_dim(rows)
    assert scale.dtype == torch.int32
    assert scale.shape == (rows, num_words)
    assert scale.stride() == (1, ld)
    if ld > rows:
        full = torch.as_strided(scale, (num_words, ld), (ld, 1))
        assert not bool(full[:, rows:].any()), "padding rows hold a non-zero scale"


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


def _cell_rows(spec) -> list[int]:
    rows = list(spec.get("graph_rows", ())) + list(spec.get("extra_rows", ()))
    if "sweep_rows" in spec:
        lo, hi = spec["sweep_rows"]
        rows.extend(list(range(lo, hi + 1, 16)) + [lo + 2, lo + 4, hi - 2, hi])
    return sorted({r for r in rows if r >= 1})


@pytest.mark.parametrize("cell", ln_op.CELLS, ids=[c.why[:48] for c in ln_op.CELLS])
def test_layer_norm_fp8_linear_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ln_op)
    spec, seed = cell.spec, cell.seed_base()
    for rows in _cell_rows(spec):
        args = _ln_inputs(spec, rows, seed + rows)
        x, nw, nb, eps, w, ws = args
        codes, scale = layer_norm_fp8_quantize(x, nw, nb, eps)
        _check_scale_layout_and_padding(scale, rows, x.shape[1])
        normed = layer_norm(x, nw, nb, eps)
        ref_codes, ref_scale = fp8_quantize_1x128_packed_ue8m0(normed)
        ours = _unpack_scale_bytes(scale, x.shape[1])
        theirs = _unpack_scale_bytes(ref_scale, x.shape[1])
        assert (ours != theirs).float().mean().item() <= MAX_SCALE_MISMATCH
        same_scale = (ours == theirs).repeat_interleave(128, dim=1)
        a = codes.view(torch.uint8).to(torch.int32)
        b = ref_codes.view(torch.uint8).to(torch.int32)
        assert ((a != b) & same_scale).float().mean().item() <= MAX_CODE_MISMATCH

        out = ln_op(*args)
        assert_within_ulp(
            out,
            fp8_prequantized_swap_ab_gemm.reference(
                ref_codes, ref_scale, w, ws, torch.bfloat16, True
            ),
            4,
            2,
        )
        assert_within_ulp(out, ln_op.reference(*args), 8, 2)

    if spec.get("graph_rows"):
        for rows in (spec["graph_rows"][1], spec["graph_rows"][-1]):
            static = _ln_inputs(spec, rows, seed + 1000 + rows)
            fresh = _ln_inputs(spec, rows, seed + 2000 + rows)
            ln_op(*static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = ln_op(*static)
            for i in (0, 1, 2):
                static[i].copy_(fresh[i])
            graph.replay()
            exp = ln_op(fresh[0], fresh[1], fresh[2], fresh[3], static[4], static[5])
            assert torch.equal(g_out, exp)


@pytest.mark.parametrize("cell", vup_op.CELLS, ids=[c.why[:48] for c in vup_op.CELLS])
def test_mla_v_up_fp8_linear_cells(cell, certifying) -> None:  # noqa: F811
    certifying(vup_op)
    spec, seed = cell.spec, cell.seed_base()
    k = HEADS * V_DIM
    for rows in _cell_rows(spec):
        lat, v_b_t, w, ws = _vup_inputs(rows, seed + rows)
        codes, scale = v_up_fp8_quantize(lat, v_b_t)
        _check_scale_layout_and_padding(scale, rows, k)

        attn = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
        bmm_out(
            torch.transpose(lat, 0, 1),
            v_b_t,
            torch.transpose(attn.reshape(rows, HEADS, V_DIM), 0, 1),
        )
        ref_codes, ref_scale = fp8_quantize_1x128_packed_ue8m0(attn)
        ours = _unpack_scale_bytes(scale, k)
        theirs = _unpack_scale_bytes(ref_scale, k)
        assert (ours != theirs).float().mean().item() <= MAX_SCALE_MISMATCH
        same_scale = (ours == theirs).repeat_interleave(128, dim=1)
        a = codes.view(torch.uint8).to(torch.int32)
        b = ref_codes.view(torch.uint8).to(torch.int32)
        assert ((a != b) & same_scale).float().mean().item() <= MAX_CODE_MISMATCH
        assert_within_ulp(vup_op(lat, v_b_t, w, ws), vup_op.reference(lat, v_b_t, w, ws), 4, 2)

    if spec.get("graph_rows"):
        for rows in (spec["graph_rows"][2], spec["graph_rows"][-1]):
            static = _vup_inputs(rows, seed + 1000 + rows)
            fresh = _vup_inputs(rows, seed + 2000 + rows)
            vup_op(*static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = vup_op(*static)
            for i in (0, 1):
                static[i].copy_(fresh[i])
            graph.replay()
            exp = vup_op(fresh[0], fresh[1], static[2], static[3])
            assert torch.equal(g_out, exp)


def test_v_up_fp8_quantize_into_multi_slice_parity() -> None:
    """Verify PrefillTarget's multi-group + mixed-step slice writer matches single-call quant."""
    total_rows = 49  # M % 4 == 1; scale_ld = 52
    splits = ((0, 17), (17, 33), (33, total_rows))
    lat, v_b_t, w, ws = _vup_inputs(total_rows, seed=777)
    ref_codes, ref_scale = v_up_fp8_quantize(lat, v_b_t)

    scale_ld = scale_leading_dim(total_rows)
    codes = torch.empty((total_rows, HEADS * V_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    scale_buf = torch.full((HEADS // 4, scale_ld), -1, dtype=torch.int32, device="cuda")
    for idx, (q0, q1) in enumerate(splits):
        scale_end = scale_ld if idx == len(splits) - 1 else q1
        v_up_fp8_quantize_into(lat[q0:q1], v_b_t, codes, scale_buf, q0, scale_end)

    scale = scale_buf[:, :total_rows].t()
    _check_scale_layout_and_padding(scale, total_rows, HEADS * V_DIM)
    assert not bool(scale_buf[:, total_rows:].any())
    out_sliced = fp8_prequantized_swap_ab_gemm(codes, scale, w, ws, torch.bfloat16, True)
    out_single = fp8_prequantized_swap_ab_gemm(ref_codes, ref_scale, w, ws, torch.bfloat16, True)
    assert_within_ulp(out_sliced, out_single, 2, 1)


def test_guard_refusals() -> None:
    g = torch.Generator(device="cuda").manual_seed(123)
    w_ln, ws_ln = _fp8_weight(4096, LN_HIDDEN, g)
    nw = torch.ones(LN_HIDDEN, dtype=torch.bfloat16, device="cuda")
    nb = torch.zeros(LN_HIDDEN, dtype=torch.bfloat16, device="cuda")
    x_ok = torch.zeros(4, LN_HIDDEN, dtype=torch.bfloat16, device="cuda")
    with validating(ln_op), pytest.raises(ValueError):
        ln_op(x_ok.float(), nw, nb, 1e-6, w_ln, ws_ln)
    with validating(ln_op), pytest.raises(ValueError):
        ln_op(x_ok, nw, nb, 1e-6, w_ln, ws_ln.contiguous())

    lat, v_b_t, w_vup, ws_vup = _vup_inputs(4, seed=456)
    with validating(vup_op), pytest.raises(ValueError):
        vup_op(lat.float(), v_b_t, w_vup, ws_vup)
    with validating(vup_op), pytest.raises(ValueError):
        vup_op(lat, v_b_t, w_vup, ws_vup.contiguous())
