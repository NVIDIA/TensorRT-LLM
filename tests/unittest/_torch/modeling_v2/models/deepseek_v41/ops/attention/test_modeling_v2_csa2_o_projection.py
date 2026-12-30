# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_o_projection entry: inverse RoPE + grouped O-A + O-B over quantized latents."""

import contextlib

import pytest
import torch
from _v41_util import DEV, gen_for, skip_off_arch

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.fp8_weights import grouped_o_a_parameters
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.loaders import load_o_a
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    _quantized_gemm,
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_o_projection import (  # noqa: E501
    csa2_o_a_lowm,
    csa2_o_a_mxfp8,
    csa2_o_a_mxfp8_scales,
    csa2_o_lowm_pair,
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
from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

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
    if cell.spec.get("k32") and torch.cuda.get_device_capability() not in ((10, 3), (10, 7)):
        pytest.skip("SM103 / SM107 K32 projection")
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


def test_sm103_o_projection_tuning(monkeypatch):
    """Only a tuned decode pair may select two tiles. Capture reuses the winner."""
    from _torch.helpers import isolate_autotuner_cache

    from tensorrt_llm._torch.autotuner import autotune
    from tensorrt_llm._torch.modules import low_m_gemm

    if not low_m_gemm.sm103_mhc_build_available(torch.device("cuda", torch.cuda.current_device())):
        pytest.skip("requires an SM103 build and device")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    gen = torch.Generator(device=DEV).manual_seed(45)
    args, scales = _inputs(dict(m=6, g=1, r=1024, d=4096, n=5120), gen)
    tiles = []
    project = low_m_gemm.fp8_grouped_lowm

    def record(*args, **kwargs):
        tiles.append(kwargs.get("n_tiles", 1))
        return project(*args, **kwargs)

    def run():
        return csa2_o_projection(*args, wo_b_scale=scales)

    monkeypatch.setattr(low_m_gemm, "fp8_grouped_lowm", record)
    tuner = isolate_autotuner_cache(monkeypatch)
    with flashinfer_mxfp8_decode_graph_capture():
        ref = run()
        assert tiles == [1]
    # The engine profiles with the decode flag off, then warms the graph without tuning.
    import importlib

    tune_module = importlib.import_module(mxfp8_row_scales.__module__)
    monkeypatch.setattr(tune_module, "_tune_rows", (6,))
    monkeypatch.setattr(tune_module, "_tuned", set())
    tiles.clear()
    # Tuning can still be active during a cold graph capture. No profiling is safe there.
    cold_graph = torch.cuda.CUDAGraph()
    with flashinfer_mxfp8_decode_graph_capture(), autotune(), torch.cuda.graph(cold_graph):
        cold = run()
    cold_graph.replay()
    assert torch.equal(cold, ref)
    assert tiles == [1]
    tiles.clear()
    choose = tuner.choose_one
    choices = []

    def observe(custom_op, *args, **kwargs):
        result = choose(custom_op, *args, **kwargs)
        if custom_op == "trtllm::dsv41_sm103_o_projection":
            choices.append(result[1])
        return result

    monkeypatch.setattr(tuner, "choose_one", observe)
    with autotune():
        csa2_o_projection(args[0][:3], args[1][:3], *args[2:], wo_b_scale=scales)
    assert set(tiles) == {1, 2}
    assert choices[0] in (1, 2)
    with flashinfer_mxfp8_decode_graph_capture():
        assert torch.equal(run(), ref)
        assert choices == [choices[0]] * 2
        winner = tiles[-1]
        tiles.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        assert tiles == [winner]
        assert choices == [winner] * 3
        args[0].normal_(generator=gen)
        graph.replay()
        monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
        assert torch.equal(out, run())
        assert tiles[-1] == 1


@pytest.mark.parametrize("cell", csa2_o_a_lowm.CELLS, ids=[c.why[:48] for c in csa2_o_a_lowm.CELLS])
def test_o_a_lowm_cells(cell, certifying):  # noqa: F811
    if cell.spec.get("k32") and torch.cuda.get_device_capability() not in ((10, 3), (10, 7)):
        pytest.skip("SM103 / SM107 K32 projection")
    skip_off_arch(cell)
    certifying(csa2_o_a_lowm)
    s = dict(cell.spec, n=5120)
    args, wo_b_scale = _inputs(s, gen_for(cell))
    att, pos, cos_sin, wo_a, wo_a_scale, _, wo_b, _, _ = args
    rotated_back = s.get("rotated_back", False)
    forms = dict(
        early_oa=s.get("early_oa", False), oa_default_occupancy=s.get("oa_default_occupancy", False)
    )
    with flashinfer_mxfp8_decode_graph_capture():
        assert csa2_o_lowm_pair(s["m"], wo_a, wo_b, wo_b_scale)
        latent = csa2_o_a_lowm(
            att,
            pos,
            cos_sin,
            wo_a,
            wo_a_scale,
            rotated_back=rotated_back,
            sm107_ll=s.get("ll", False),
            sm103_ll=s.get("sm103_ll", False),
            **forms,
        )
        if forms["early_oa"]:
            # the early conversion and the occupancy are timing only: the plain launch's bits
            plain = csa2_o_a_lowm(att, pos, cos_sin, wo_a, wo_a_scale, rotated_back=True)
            assert torch.equal(latent.view(torch.int16), plain.view(torch.int16))
        pair = None if rotated_back else csa2_o_projection(*args, wo_b_scale=wo_b_scale)
    ref = csa2_o_a_lowm.reference(att, pos, cos_sin, wo_a, wo_a_scale, rotated_back=rotated_back)
    assert latent.shape == ref.shape == (s["m"], s["g"] * s["r"]) and latent.dtype == torch.bfloat16
    assert _rel(latent, ref) < 1e-2, _rel(latent, ref)
    if pair is not None:
        # the deferred form's O-B (the plain low-M GEMM, as the all-reduce boundary projects it) gives the pair's bits
        y = mxfp8_lowm_linear(latent, wo_b, wo_b_scale)
        assert torch.equal(y.view(torch.int16), pair.view(torch.int16))


def _unswizzle(scales: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """The 128x4-swizzled UE8M0 scales of a `[rows, cols]` MXFP8 matrix as `[rows, cols / 32]` codes."""
    tiles = scales.view(-1, cols // 128, 32, 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape(-1, cols // 32)[:rows]


@pytest.mark.parametrize(
    "cell", csa2_o_a_mxfp8.CELLS, ids=[c.why[:48] for c in csa2_o_a_mxfp8.CELLS]
)
def test_o_a_mxfp8_cells(cell, certifying):  # noqa: F811
    """The latent is the one `csa2_o_projection` hands its O-B (the same O-B output bit for bit), and dequantized it
    matches the fp32 latent within one MXFP8 rounding (5e-2 with the activation quantized too)."""
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 K32 projection")
    certifying(csa2_o_a_mxfp8)
    s = cell.spec
    args, _ = _inputs(s, gen_for(cell))
    att, pos, cos_sin, wo_a, wo_a_scale, wo_a_mx, wo_b, wo_b_sw, alpha = args
    inputs = {}
    if s.get("prequantized"):
        groups = att.view(att.shape[0], s["g"], -1).unbind(1)
        pairs = [torch.ops.trtllm.mxfp8_quantize(x.contiguous(), True) for x in groups]
        inputs["att_mxfp8"] = tuple(torch.stack(parts) for parts in zip(*pairs))
        att = None
    data, scales = csa2_o_a_mxfp8(att, pos, cos_sin, wo_a, wo_a_scale, wo_a_mx, alpha, **inputs)
    full = csa2_o_projection(
        att, pos, cos_sin, wo_a, wo_a_scale, wo_a_mx, wo_b, wo_b_sw, alpha, **inputs
    )
    assert torch.equal(_quantized_gemm(data, scales, wo_b, wo_b_sw, alpha), full)
    m, k = s["m"], s["g"] * s["r"]
    codes = _unswizzle(scales.view(torch.uint8), m, k)
    latent = data.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, 1)
    ref = csa2_o_a_mxfp8.reference(att, pos, cos_sin, wo_a, wo_a_scale, wo_a_mx, alpha, **inputs)
    assert latent.shape == ref.shape == (m, k)
    assert _rel(latent, ref) < 5e-2, _rel(latent, ref)
