# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_o_projection entry: inverse RoPE + grouped O-A + O-B over quantized latents.

Gate: relative RMS against the fp32 product with the same weights and unquantized activations: 3e-2 for
the small-M launch (one MXFP8 rounding, of the latent), 5e-2 beyond 16 rows (the activation and the latent are both
quantized), 1e-2 for the low-M pair (cells marked `lowm` and `graph`: O-B's per-row scales passed, a bf16 latent; the
pair runs only in a decode-graph step, so those cells run under `flashinfer_mxfp8_decode_graph_capture`, and a `lowm`
cell without `graph` takes the small-M launch, as the engine's eager steps do).
csa2_o_projection_fp8_in (the O-A input already E4M3 with per-128 scales): 3e-2 against the product of the dequantized
input (one MXFP8 rounding, of the latent).
"""

import contextlib

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.fp8_weights import grouped_o_a_parameters
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.loaders import load_o_a
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_o_projection import (  # noqa: E501
    csa2_o_a_mxfp8_scales,
    csa2_o_projection,
    csa2_o_projection_fp8_in,
    requantize_block128,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)
from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="CuTe-DSL / Triton kernels, SM100 family",
)


def _rel(a, b):
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


def _inputs(s, gen):
    m, g, r, d, n = s["m"], s["g"], s["r"], s["d"], s["n"]
    if s.get("k32"):
        # Exercise a nonzero TP offset and distinct scales within every 128-column tile.
        start = 7 * r if g == 1 else 0
        end = start + g * r
        raw = torch.randn(end, d, generator=gen, device=DEV).to(torch.float8_e4m3fn)
        codes = torch.randint(
            117, 125, (end // 32, d // 32), generator=gen, device=DEV, dtype=torch.uint8
        )
        codes[:, ::4], codes[:, 1::4] = 117, 124
        ckpt = {"wo_a.weight": raw, "wo_a.scale": codes.view(torch.float8_e8m0fnu)}
        with torch.device(DEV):
            q, sc = grouped_o_a_parameters(g * r, d, native_k32=True)
        load_o_a(q, sc, ckpt, "wo_a.weight", DEV, (start, end))
        assert torch.equal(q.view(torch.uint8), raw[start:].view(torch.uint8))
        assert torch.equal(sc, codes[start // 32 :].repeat_interleave(32, 0))
    else:
        dense = (torch.randn(g * r, d, generator=gen, device=DEV) * 0.05).bfloat16()
        q, sc = requantize_block128(dense)
    wo_a, wo_a_scale = q.view(g, r, d), sc.unflatten(0, (g, -1))
    wo_b = (torch.randn(n, g * r, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, ((n + 31) // 32, g * r // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    wo_b_scale = mxfp8_row_scales(blocks, (n, g * r))
    att = torch.randn(m, g * d, generator=gen, device=DEV).bfloat16()
    pos = torch.randint(0, 4000, (m,), generator=gen, device=DEV, dtype=torch.int32)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV))
    args = (
        att,
        pos,
        cos_sin,
        wo_a,
        wo_a_scale,
        csa2_o_a_mxfp8_scales(wo_a_scale),
        wo_b,
        mxfp8_swizzled_scales(wo_b_scale),
        torch.ones(1, device=DEV),
    )
    return args, wo_b_scale


@pytest.mark.parametrize(
    "cell", csa2_o_projection.CELLS, ids=[c.why[:48] for c in csa2_o_projection.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    if cell.spec.get("k32") and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 K32 projection")
    certifying(csa2_o_projection)
    args, wo_b_scale = _inputs(cell.spec, gen_for(cell))
    lowm, graph = cell.spec.get("lowm", False), cell.spec.get("graph", False)
    prequantized = cell.spec.get("prequantized", False)
    inputs = {}
    if prequantized:
        att, *rest = args
        groups = att.view(att.shape[0], cell.spec["g"], -1).unbind(1)
        pairs = [torch.ops.trtllm.mxfp8_quantize(x.contiguous(), True) for x in groups]
        inputs["att_mxfp8"] = tuple(torch.stack(parts) for parts in zip(*pairs))
        args = (None, *rest)
    with flashinfer_mxfp8_decode_graph_capture() if graph else contextlib.nullcontext():
        got = csa2_o_projection(
            *args,
            wo_b_scale=wo_b_scale if lowm else None,
            native_eager=cell.spec.get("native", False),
            **inputs,
        )
    ref = csa2_o_projection.reference(*args, wo_b_scale=wo_b_scale, **inputs)
    assert (
        got.shape == ref.shape == (cell.spec["m"], cell.spec["n"]) and got.dtype == torch.bfloat16
    )
    gate = 1e-2 if lowm and graph else 3e-2 if cell.spec["m"] <= 16 or prequantized else 5e-2
    assert _rel(got, ref) < gate, _rel(got, ref)


@pytest.mark.parametrize(
    "cell", csa2_o_projection_fp8_in.CELLS, ids=[c.why[:48] for c in csa2_o_projection_fp8_in.CELLS]
)
def test_fp8_in_cells(cell, certifying):  # noqa: F811
    if cell.spec.get("k32") and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 K32 context")
    certifying(csa2_o_projection_fp8_in)
    s, gen = cell.spec, gen_for(cell)
    (_, _, _, wo_a, wo_a_scale, wo_a_mx, wo_b, wo_b_sw, alpha), wo_b_scale = _inputs(s, gen)
    m, g, d = s["m"], s["g"], s["d"]
    data = torch.randn(g, m, d, generator=gen, device=DEV).to(torch.float8_e4m3fn)
    scale = torch.rand(g, d // 128, (m + 3) // 4 * 4, generator=gen, device=DEV) * 0.02 + 0.001
    scale[:, :, m:] = float("nan")
    if s.get("token_major"):
        scale = scale.transpose(1, 2).contiguous().transpose(1, 2)
    args = (data, scale, wo_a, wo_a_scale, wo_b, wo_b_sw, alpha)
    out = torch.empty((m, s["n"]), dtype=torch.bfloat16, device=DEV)
    got = csa2_o_projection_fp8_in(*args, out, wo_a_mx=wo_a_mx)
    ref = csa2_o_projection_fp8_in.reference(*args, wo_b_scale=wo_b_scale)
    assert got.data_ptr() == out.data_ptr()
    assert got.shape == ref.shape == (m, s["n"]) and got.dtype == torch.bfloat16
    assert _rel(got, ref) < 3e-2, _rel(got, ref)
