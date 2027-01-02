# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU bit-exact parity tests for fused norm+quant ops, zero-copy FP8 GEMM, and GVR clean_logits=False."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    add2_rmsnorm_fp8_quantize as add2_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_bf16_fp8_quantize as bf16_fp8_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_fp8_fp4_quantize as triple_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.norm.fused_add_rmsnorm_quantize import (  # noqa: E501
    fused_add_rmsnorm_fp8_quantize as dual_op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
    cute_dsl_gvr_topk_prefill,
    gvr_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.fp8_mqa_logits import (
    fp8_mqa_logits,
    mqa_logits_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


def _inputs(rows: int, hidden: int, seed: int, gscale_val: float = 120.5):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(rows, hidden, device="cuda", generator=gen) * 1.5).to(torch.bfloat16)
    res = (torch.randn(rows, hidden, device="cuda", generator=gen) * 3.0).to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn(hidden, device="cuda", generator=gen)).to(torch.bfloat16)
    gs = torch.tensor([gscale_val], dtype=torch.float32, device="cuda")
    return x, res, w, gs


def _assert_bit_exact_quant(o_bf16, fp8_c, fp8_s, fp4_c, fp4_s, gscale, where: str) -> None:
    ref_fp8_c, ref_fp8_s = fp8_quantize_1x128_packed_ue8m0(o_bf16)
    assert torch.equal(fp8_c.view(torch.uint8), ref_fp8_c.view(torch.uint8)), (
        f"{where}: FP8 codes differ from fp8_quantize_1x128_packed_ue8m0"
    )
    assert fp8_s.stride() == ref_fp8_s.stride(), (where, fp8_s.stride(), ref_fp8_s.stride())
    assert torch.equal(fp8_s, ref_fp8_s), f"{where}: FP8 scales differ"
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
    assert fp8_c.shape == ref_fp8_c.shape and fp8_s.stride() == ref_fp8_s.stride()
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
    assert fp8_c.shape == ref_fp8_c.shape and fp8_s.stride() == ref_fp8_s.stride()
    assert torch.equal(fp8_c.view(torch.uint8), tri_fp8_c.view(torch.uint8))
    assert fp8_s.stride() == tri_fp8_s.stride()
    assert torch.equal(fp8_s, tri_fp8_s)
    ulp = (o_tri.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1

    if spec["graph"]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            dual_op(x, res.clone(), w, spec["eps"])
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        gx, gres = x.clone(), res.clone()
        with torch.cuda.graph(graph):
            gfp8_c, gfp8_s, gnew_res = dual_op(gx, gres, w, spec["eps"])
        for replay in range(3):
            nx, nres, _, _ = _inputs(spec["rows"], spec["hidden"], cell.seed_base() + 50 + replay)
            gx.copy_(nx)
            gres.copy_(nres)
            graph.replay()
            eo_tri, etri_fp8_c, etri_fp8_s, _, _, enew_res = triple_op(
                nx, nres.clone(), w, gs, spec["eps"]
            )
            assert torch.equal(gnew_res.view(torch.int16), enew_res.view(torch.int16))
            assert torch.equal(gfp8_c.view(torch.uint8), etri_fp8_c.view(torch.uint8))
            assert torch.equal(gfp8_s, etri_fp8_s)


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


@pytest.mark.parametrize("rows", [1, 64, 152, 153, 1924, 5755, 16384])
def test_prefill_shapes_bit_exact_norm_quant_and_add2(rows: int) -> None:
    """Bit-exact parity across one-pass and tiled prefill shapes for all fused norm+quant ops."""
    x, res, w, gs = _inputs(rows, 6144, 700 + rows)
    shared = (torch.randn(rows, 6144, device="cuda") * 0.5).to(torch.bfloat16)

    # Triple-output post-attention MoE prologue.
    o, fp8_c, fp8_s, fp4_c, fp4_s, res_tri = triple_op(x, res.clone(), w, gs, 1e-5)
    ref_o, ref_res = flashinfer_fused_add_rmsnorm(x.clone(), res.clone(), w, 1e-5)
    assert torch.equal(res_tri.view(torch.int16), ref_res.view(torch.int16))
    ulp = (o.view(torch.int16).to(torch.int32) - ref_o.view(torch.int16).to(torch.int32)).abs()
    assert int(ulp.max()) <= 1
    _assert_bit_exact_quant(o, fp8_c, fp8_s, fp4_c, fp4_s, gs, f"triple rows={rows}")

    # Dual-output dense0 post-attention & bf16+fp8 post-dense.
    d_c, d_s, res_d = dual_op(x, res.clone(), w, 1e-5)
    assert torch.equal(res_d.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(d_c.view(torch.uint8), fp8_c.view(torch.uint8))
    assert torch.equal(d_s, fp8_s)
    b_o, b_c, b_s, res_b = bf16_fp8_op(x, res.clone(), w, 1e-5)
    assert torch.equal(res_b.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(b_o.view(torch.int16), o.view(torch.int16))
    assert torch.equal(b_c.view(torch.uint8), fp8_c.view(torch.uint8))
    assert torch.equal(b_s, fp8_s)

    # Fused A2A epilogue add2_rmsnorm_fp8_quantize (emit_fp8=True and emit_fp8=False).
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


def test_gvr_prefill_clean_logits_false_bit_exact() -> None:
    """fp8_mqa_logits(clean_logits=False) + cute_dsl_gvr_topk_prefill is bit-exact with clean_logits=True."""
    ws = gvr_workspace(torch.device("cuda"))
    g = torch.Generator(device="cuda").manual_seed(2026)
    cases = [
        ("causal_4k", [(0, 4096)]),
        ("cached_prefix", [(4096, 1024)]),
        ("packed_unaligned", [(0, 1), (0, 37), (3000, 129), (2050, 2500), (0, 2048)]),
    ]
    for name, seqs in cases:
        ks_list, ke_list = [], []
        k_off = 0
        for cached, new in seqs:
            for t in range(new):
                ks_list.append(k_off)
                ke_list.append(k_off + cached + t + 1)
            k_off += cached + new
        n_q, n_k = len(ks_list), k_off
        ks = torch.tensor(ks_list, dtype=torch.int32, device="cuda")
        ke = torch.tensor(ke_list, dtype=torch.int32, device="cuda")
        # Include an empty-window row in the packed case.
        if name == "packed_unaligned":
            ks[10] = ke[10]
        q = (torch.randn(n_q, 32, 128, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
        k = (torch.randn(n_k, 128, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
        k_s = torch.rand(n_k, device="cuda", generator=g).clamp_min(0.1)
        w = torch.rand(n_q, 32, device="cuda", generator=g)
        sched = mqa_logits_schedule(ks, ke, n_k, 32)
        lg_clean = fp8_mqa_logits(q, (k, k_s), w, ks, ke, clean_logits=True, schedule_meta=sched)
        lg_dirty = fp8_mqa_logits(q, (k, k_s), w, ks, ke, clean_logits=False, schedule_meta=sched)
        out_clean = torch.empty((n_q, 2048), dtype=torch.int32, device="cuda")
        out_dirty = torch.empty((n_q, 2048), dtype=torch.int32, device="cuda")
        cute_dsl_gvr_topk_prefill(lg_clean, ks, ke, out_clean, 2048, ws)
        cute_dsl_gvr_topk_prefill(lg_dirty, ks, ke, out_dirty, 2048, ws)
        assert torch.equal(out_dirty, out_clean), f"{name}: clean_logits=False mismatch"

        # Hostile out-of-window overwrite with +inf/NaN must still match bit-for-bit.
        cols = torch.arange(n_k, device="cuda").unsqueeze(0)
        outside = (cols < ks.unsqueeze(1)) | (cols >= ke.unsqueeze(1))
        stride = (n_k + 255) // 256 * 256
        lg_hostile = torch.empty((n_q, stride), dtype=torch.float32, device="cuda")[:, :n_k]
        lg_hostile.copy_(lg_dirty)
        lg_hostile[outside] = float("nan")
        lg_hostile[outside & ((cols & 1) == 0)] = float("inf")
        out_hostile = torch.empty((n_q, 2048), dtype=torch.int32, device="cuda")
        cute_dsl_gvr_topk_prefill(lg_hostile, ks, ke, out_hostile, 2048, ws)
        assert torch.equal(out_hostile, out_clean), f"{name}: hostile out-of-window mismatch"


def test_fp8_prequantized_swap_ab_gemm_zero_copy_out() -> None:
    """Zero-copy out= path matches allocating fp8_prequantized_swap_ab_gemm bit-for-bit."""
    g = torch.Generator(device="cuda").manual_seed(4242)
    x = (torch.randn(2049, 6144, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    a_c, a_s = fp8_quantize_1x128_packed_ue8m0(x)
    w_bf16 = (torch.randn(6144, 6144, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    w_c, w_s = fp8_quantize_1x128_packed_ue8m0(w_bf16)
    ref = fp8_prequantized_swap_ab_gemm(a_c, a_s, w_c, w_s, torch.bfloat16, True)
    buf = torch.full((2049, 6144), float("nan"), dtype=torch.bfloat16, device="cuda")
    got = fp8_prequantized_swap_ab_gemm(a_c, a_s, w_c, w_s, torch.bfloat16, True, out=buf)
    assert got.data_ptr() == buf.data_ptr()
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
