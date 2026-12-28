# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU bit-exact parity tests for SM107 DEP fused add+RMSNorm+R128c4 FP8/NVFP4 ops."""

from __future__ import annotations

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    add2_rmsnorm_fp8_quantize as add2_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_bf16_fp8_quantize as bf16_fp8_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_fp8_fp4_quantize as triple_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_fp8_quantize as dual_op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)


def _inputs(rows: int, hidden: int, seed: int, gscale_val: float = 120.5):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, hidden, device="cuda", generator=gen) * 1.5).to(torch.bfloat16)
    res = (torch.randn(rows, hidden, device="cuda", generator=gen) * 3.0).to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(torch.bfloat16)
    gs = torch.tensor([gscale_val], dtype=torch.float32, device="cuda")
    return x, res, w, gs


def _logical_r128c4(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    padded = (rows + 127) // 128 * 128
    return (
        scale[: padded * k // 32]
        .reshape(padded // 128, k // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded, k // 32)
    )


def _assert_bit_exact_quant(o_bf16, fp8_c, fp8_s, fp4_c, fp4_s, gscale, where: str) -> None:
    rows, k = o_bf16.shape
    ref_fp8_c, ref_fp8_s = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
        o_bf16, use_r128c4_layout=True
    )
    assert torch.equal(fp8_c.view(torch.uint8), ref_fp8_c.view(torch.uint8)), (
        f"{where}: FP8 codes differ from fp8_quantize_1x128_packed_ue8m0(use_r128c4_layout=True)"
    )
    ours = _logical_r128c4(fp8_s, rows, k)
    theirs = _logical_r128c4(ref_fp8_s, rows, k)
    assert torch.equal(ours[:rows], theirs[:rows]), f"{where}: R128c4 FP8 scales differ"
    assert not bool(ours[rows:].any()), f"{where}: R128c4 padding rows non-zero"
    if fp4_c is not None:
        ref_fp4_c, ref_fp4_s = fp4_quantize(o_bf16, gscale, 16, False, False)
        assert torch.equal(fp4_c, ref_fp4_c), f"{where}: FP4 codes differ from fp4_quantize"
        assert torch.equal(fp4_s, ref_fp4_s), f"{where}: FP4 scales differ from fp4_quantize"


@pytest.mark.parametrize("cell", triple_op.CELLS, ids=[c.why[:48] for c in triple_op.CELLS])
def test_triple_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(triple_op)
    spec = cell.spec
    x, res, w, gs = _inputs(spec["rows"], spec["hidden"], cell.seed_base())
    ref_o, ref_fp8_c, ref_fp8_s, ref_fp4_c, ref_fp4_s, ref_res = triple_op.reference(
        x.clone(), res.clone(), w, gs, spec["eps"]
    )
    o, fp8_c, fp8_s, fp4_c, fp4_s, new_res = triple_op(x, res, w, gs, spec["eps"])
    assert torch.equal(new_res.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1, f"{cell.why}: max bf16 ULP diff {int(ulp.max())}"
    assert fp8_c.shape == ref_fp8_c.shape and fp8_s.shape == ref_fp8_s.shape
    assert fp4_c.shape == ref_fp4_c.shape and fp4_s.shape == ref_fp4_s.shape
    _assert_bit_exact_quant(o, fp8_c, fp8_s, fp4_c, fp4_s, gs, cell.why)

    if spec["graph"]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            triple_op(x, res.clone(), w, gs, spec["eps"])
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        gx, gres = x.clone(), res.clone()
        with torch.cuda.graph(graph):
            go, gfp8_c, gfp8_s, gfp4_c, gfp4_s, _ = triple_op(gx, gres, w, gs, spec["eps"])
        for replay in range(3):
            nx, nres, _, _ = _inputs(spec["rows"], spec["hidden"], cell.seed_base() + 50 + replay)
            gx.copy_(nx)
            gres.copy_(nres)
            graph.replay()
            _assert_bit_exact_quant(
                go, gfp8_c, gfp8_s, gfp4_c, gfp4_s, gs, f"{cell.why} replay {replay}"
            )


@pytest.mark.parametrize("cell", dual_op.CELLS, ids=[c.why[:48] for c in dual_op.CELLS])
def test_dual_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(dual_op)
    spec = cell.spec
    x, res, w, gs = _inputs(spec["rows"], spec["hidden"], cell.seed_base())
    ref_fp8_c, ref_fp8_s, ref_res = dual_op.reference(x.clone(), res.clone(), w, spec["eps"])
    o_tri, tri_fp8_c, tri_fp8_s, _, _, _ = triple_op(x, res.clone(), w, gs, spec["eps"])
    ref_o, _ = flashinfer_fused_add_rmsnorm(x.clone(), res.clone(), w, spec["eps"])
    fp8_c, fp8_s, new_res = dual_op(x, res.clone(), w, spec["eps"])
    assert torch.equal(new_res.view(torch.int16), ref_res.view(torch.int16))
    assert fp8_c.shape == ref_fp8_c.shape and fp8_s.shape == ref_fp8_s.shape
    assert torch.equal(fp8_c.view(torch.uint8), tri_fp8_c.view(torch.uint8))
    assert torch.equal(fp8_s, tri_fp8_s)
    ulp = (o_tri.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1


@pytest.mark.parametrize("cell", bf16_fp8_op.CELLS, ids=[c.why[:48] for c in bf16_fp8_op.CELLS])
def test_bf16_fp8_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(bf16_fp8_op)
    spec = cell.spec
    x, res, w, gs = _inputs(spec["rows"], spec["hidden"], cell.seed_base())
    ref_o, ref_fp8_c, ref_fp8_s, ref_res = bf16_fp8_op.reference(
        x.clone(), res.clone(), w, spec["eps"]
    )
    o, fp8_c, fp8_s, new_res = bf16_fp8_op(x, res.clone(), w, spec["eps"])
    assert torch.equal(new_res.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1
    assert fp8_c.shape == ref_fp8_c.shape and fp8_s.shape == ref_fp8_s.shape
    _assert_bit_exact_quant(o, fp8_c, fp8_s, None, None, gs, cell.why)


@pytest.mark.parametrize("cell", add2_op.CELLS, ids=[c.why[:48] for c in add2_op.CELLS])
def test_add2_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(add2_op)
    spec = cell.spec
    x, res, w, gs = _inputs(spec["rows"], spec["hidden"], cell.seed_base())
    shared = (torch.randn(spec["rows"], spec["hidden"], device="cuda") * 0.5).to(torch.bfloat16)
    emit_fp8 = spec["emit_fp8"]
    ref_o, ref_c, ref_s, ref_res = add2_op.reference(
        x, shared, res.clone(), w, spec["eps"], emit_fp8=emit_fp8
    )
    o, c, s, new_res = add2_op(x, shared, res.clone(), w, spec["eps"], emit_fp8=emit_fp8)
    assert torch.equal(new_res.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1
    if emit_fp8:
        assert c.shape == ref_c.shape and s.shape == ref_s.shape
        _assert_bit_exact_quant(o, c, s, None, None, gs, cell.why)
    else:
        assert c is None and s is None


def test_edge_scales_zeros_and_guards() -> None:
    """Zero rows, extreme calibrated gscales (saturation and underflow), and guard refusals."""
    x, res, w, _ = _inputs(16, 6144, 999)
    x[0].zero_()
    res[0].zero_()
    x[1, :32] = 1e-6
    res[1, :32] = 0.0
    for gscale_val in (23.0112, 9039.45, 1e-3, 1e5):
        gs = torch.tensor([gscale_val], dtype=torch.float32, device="cuda")
        o, fp8_c, fp8_s, fp4_c, fp4_s, _ = triple_op(x, res.clone(), w, gs, 1e-5)
        _assert_bit_exact_quant(o, fp8_c, fp8_s, fp4_c, fp4_s, gs, f"gscale={gscale_val}")

    with pytest.raises(ValueError, match="distinct buffers"):
        triple_op.is_valid(x, x, w, torch.ones(1, device="cuda"), 1e-5)
    with pytest.raises(ValueError, match="1-element fp32"):
        triple_op.is_valid(x, res, w, torch.ones(2, device="cuda"), 1e-5)


@pytest.mark.post_merge
@pytest.mark.parametrize("rows", [1, 64, 212, 213, 1924, 5755, 16384])
def test_prefill_shapes_bit_exact_norm_quant_and_add2(rows: int) -> None:
    """Bit-exact parity across SM107 one-pass (<=212) and tiled (>212) prefill shapes."""
    x, res, w, gs = _inputs(rows, 6144, 700 + rows)
    shared = (torch.randn(rows, 6144, device="cuda") * 0.5).to(torch.bfloat16)

    o, fp8_c, fp8_s, fp4_c, fp4_s, res_tri = triple_op(x, res.clone(), w, gs, 1e-5)
    ref_o, ref_res = flashinfer_fused_add_rmsnorm(x.clone(), res.clone(), w, 1e-5)
    assert torch.equal(res_tri.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1
    _assert_bit_exact_quant(o, fp8_c, fp8_s, fp4_c, fp4_s, gs, f"triple rows={rows}")

    d_c, d_s, res_d = dual_op(x, res.clone(), w, 1e-5)
    assert torch.equal(res_d.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(d_c.view(torch.uint8), fp8_c.view(torch.uint8))
    assert torch.equal(d_s, fp8_s)

    b_o, b_c, b_s, res_b = bf16_fp8_op(x, res.clone(), w, 1e-5)
    assert torch.equal(res_b.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(b_o.view(torch.int16), o.view(torch.int16))
    assert torch.equal(b_c.view(torch.uint8), fp8_c.view(torch.uint8))
    assert torch.equal(b_s, fp8_s)

    a2_o, a2_c, a2_s, res_a2 = add2_op(x, shared, res.clone(), w, 1e-5, emit_fp8=True)
    ref_a2_o, _, _, ref_a2_res = add2_op.reference(x, shared, res.clone(), w, 1e-5, emit_fp8=False)
    assert torch.equal(res_a2.view(torch.int16), ref_a2_res.view(torch.int16))
    ulp_a2 = (
        a2_o.view(torch.int16).to(torch.int32) - ref_a2_o.view(torch.int16).to(torch.int32)
    ).abs()
    assert int(ulp_a2.max()) <= 1
    _assert_bit_exact_quant(a2_o, a2_c, a2_s, None, None, gs, f"add2 rows={rows}")

    a2_no_o, a2_no_c, a2_no_s, res_a2_no = add2_op(x, shared, res.clone(), w, 1e-5, emit_fp8=False)
    assert a2_no_c is None and a2_no_s is None
    assert torch.equal(res_a2_no.view(torch.int16), ref_a2_res.view(torch.int16))
    assert torch.equal(a2_no_o.view(torch.int16), a2_o.view(torch.int16))
