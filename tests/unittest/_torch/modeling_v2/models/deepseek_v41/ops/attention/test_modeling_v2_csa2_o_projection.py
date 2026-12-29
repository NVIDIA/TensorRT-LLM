# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_o_projection entry: inverse RoPE + grouped O-A + O-B over quantized latents.

Gate: relative RMS against the fp32 product with the same (requantized) weights and unquantized activations: 3e-2 for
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
from _validating import certifying, validating  # noqa: E402,F401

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
    dense = (torch.randn(g * r, d, generator=gen, device=DEV) * 0.05).bfloat16()
    q, sc = requantize_block128(dense)
    wo_a, wo_a_scale = q.view(g, r, d), sc.view(g, r // 128, d // 128)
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
    certifying(csa2_o_projection)
    args, wo_b_scale = _inputs(cell.spec, gen_for(cell))
    lowm, graph = cell.spec.get("lowm", False), cell.spec.get("graph", False)
    with flashinfer_mxfp8_decode_graph_capture() if graph else contextlib.nullcontext():
        native = dict(native_eager=True) if cell.spec.get("native") else {}
        got = (
            csa2_o_projection(*args, wo_b_scale=wo_b_scale, **native)
            if lowm
            else csa2_o_projection(*args, **native)
        )
    ref = csa2_o_projection.reference(*args, wo_b_scale=wo_b_scale)
    assert (
        got.shape == ref.shape == (cell.spec["m"], cell.spec["n"]) and got.dtype == torch.bfloat16
    )
    gate = 1e-2 if lowm and graph else 3e-2 if cell.spec["m"] <= 16 else 5e-2
    assert _rel(got, ref) < gate, _rel(got, ref)


@pytest.mark.parametrize(
    "cell", csa2_o_projection_fp8_in.CELLS, ids=[c.why[:48] for c in csa2_o_projection_fp8_in.CELLS]
)
def test_fp8_in_cells(cell, certifying):  # noqa: F811
    certifying(csa2_o_projection_fp8_in)
    s, gen = cell.spec, gen_for(cell)
    (_, _, _, wo_a, wo_a_scale, _, wo_b, wo_b_sw, alpha), wo_b_scale = _inputs(s, gen)
    m, g, d = s["m"], s["g"], s["d"]
    data = torch.randn(g, m, d, generator=gen, device=DEV).to(torch.float8_e4m3fn)
    scale = torch.rand(g, d // 128, (m + 3) // 4 * 4, generator=gen, device=DEV) * 0.02 + 0.001
    args = (data, scale, wo_a, wo_a_scale, wo_b, wo_b_sw, alpha)
    with validating(csa2_o_projection_fp8_in):
        got = csa2_o_projection_fp8_in(*args)
    ref = csa2_o_projection_fp8_in.reference(*args, wo_b_scale=wo_b_scale)
    assert got.shape == ref.shape == (m, s["n"]) and got.dtype == torch.bfloat16
    print(f"csa2_o_projection_fp8_in rel RMS {cell.why}: {_rel(got, ref):.4f}")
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
