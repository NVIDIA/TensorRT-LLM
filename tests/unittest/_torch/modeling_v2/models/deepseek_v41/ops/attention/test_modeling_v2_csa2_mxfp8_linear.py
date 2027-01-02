# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the attention projections: `csa2_mxfp8_linear` (over the checkpoint's MXFP8 weights), the q_norm that
feeds them quantized (`csa2_rms_norm_mxfp8`; the bf16-out `csa2_q_norm` is tested in `test_modeling_v2_csa2_q_norm.py`),
and `csa2_bf16_lowm_proj` (bf16 projections of the indexer's head weights and the
compressor).

Small decode-graph steps (<= 16 rows under `flashinfer_mxfp8_decode_graph_capture`, cells with `graph`) are exact
FP8-weight products in fp32, gated at a relative RMS of 4e-3 (bf16 rounding of the output). Larger steps, context chunks
and eager steps quantize the activation to MXFP8 as well (the engine's gate); their gate is 3e-2 against the unquantized
product.

q_norm: (1) with quantization, against `mxfp8_quantize` of the float64 reference rounded to bf16: the scales agree and
at most 1% of the E4M3 bytes differ (one step on a rounding tie of the bf16 normalized value); (2) without it, within
one bf16 rounding of the reference and bit for bit the engine's FULL-layer norm (`rms_norm_mxfp8(quantize=False)`).

bf16 projections: fp32 accumulation and one rounding to bf16, so against the float64 product rounded to bf16 at most
one bf16 step of an element (element_ulp 2 in units of the row max's top-of-binade spacing), well under one ulp RMS.
"""

import contextlib

import pytest
import torch
from _v41_util import DEV, gen_for, skip_off_arch

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_bf16_lowm_proj import (  # noqa: E501
    csa2_bf16_lowm_proj,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    SMALL_M_ROWS,
    csa2_mxfp8_linear,
    csa2_mxfp8_pack_n16_k64,
    mxfp8_row_scales,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rms_norm_mxfp8 import (  # noqa: E501
    csa2_rms_norm_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)
from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
)
SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)


def _ids(c):
    return [x.why[:48] for x in c]


def _weights(n, k, gen):
    w = (torch.randn(n, k, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    blocks = torch.randint(
        121, 127, ((n + 31) // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )  # 2^-6 .. 2^-1
    scale = mxfp8_row_scales(blocks, (n, k))
    return w, scale, mxfp8_swizzled_scales(scale)


def _rel(a, b):
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


@pytest.mark.parametrize("cell", csa2_mxfp8_linear.CELLS, ids=_ids(csa2_mxfp8_linear.CELLS))
def test_cells(cell, certifying):  # noqa: F811
    skip_off_arch(cell)
    certifying(csa2_mxfp8_linear)
    s, gen = cell.spec, gen_for(cell)
    m, n, k = s["m"], s["n"], s["k"]
    w, scale, sw = _weights(n, k, gen)
    x = torch.randn(m, k, generator=gen, device=DEV).bfloat16()
    alpha = torch.ones(1, device=DEV)
    kw = {}
    if s.get("split_n"):
        kw["split_n"] = s["split_n"]
    if s.get("rope"):
        table = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV)).view(
            -1, 2, 32
        )
        kw["rope"] = (
            torch.randint(0, 4000, (m,), generator=gen, device=DEV, dtype=torch.int32),
            table,
            s["rope"],
        )
    if s.get("rms"):
        kw["rms_norm"] = (torch.randn(k, generator=gen, device=DEV).bfloat16(), 1e-6)
    args = (x, w, scale, sw, alpha, kw.get("split_n", 0), kw.get("rope"), kw.get("rms_norm"))
    timing_kw = {f: True for f in ("release_at_exit", "rope_ready", "rope_pdl") if s.get(f)}
    call_kw = dict(
        native_eager=s.get("native", False),
        sm107_ll=s.get("ll", False),
        sm103_ll=s.get("sm103_ll", False),
    )
    if s.get("x_mxfp8"):
        call_kw["x_mxfp8"] = torch.ops.trtllm.mxfp8_quantize(x, True)  # as its producer wrote it
    cap = s.get("lowm_max_weight_bytes", 16 << 20)
    if "lowm_max_weight_bytes" in s:
        call_kw["lowm_max_weight_bytes"] = cap
    if s.get("packed"):
        timing_kw = dict(
            weight_n16_k64=csa2_mxfp8_pack_n16_k64(w), early_qkv=s.get("early_qkv", False)
        )
    with (
        flashinfer_mxfp8_decode_graph_capture() if s.get("graph") else contextlib.nullcontext()
    ):  # a decode-graph step
        got = csa2_mxfp8_linear(*args, **call_kw, **timing_kw)
        if "lowm_max_weight_bytes" in s:
            # one launch over the whole weight is the bits of its two 128-row parts under the default cap
            cut = n // 2 // 128 * 128
            parts = [
                csa2_mxfp8_linear(x, w[a:b], scale[a:b], mxfp8_swizzled_scales(scale[a:b]), alpha)
                for a, b in ((0, cut), (cut, n))
            ]
            assert torch.equal(got, torch.cat(parts, dim=1))
        if timing_kw:
            # release point, early RoPE loads, the RoPE's PDL launch, the packed load order and the early weight
            # conversion are timing only: the plain launch's bits
            plain = csa2_mxfp8_linear(*args, **call_kw)
            for g, p in zip(
                got if isinstance(got, tuple) else (got,),
                plain if isinstance(plain, tuple) else (plain,),
            ):
                assert torch.equal(g, p)
    ref = csa2_mxfp8_linear.reference(*args)
    lowm = m <= SMALL_M_ROWS and s.get("graph") and w.numel() <= cap
    gate = (1e-2 if kw.get("rope") or kw.get("rms_norm") else 4e-3) if lowm else 3e-2
    for g, r in zip(
        got if isinstance(got, tuple) else (got,), ref if isinstance(ref, tuple) else (ref,)
    ):
        assert g.shape == r.shape and g.dtype == torch.bfloat16
        assert _rel(g, r) < gate, _rel(g, r)


@SM103
@torch.inference_mode()
def test_capture_launches_the_dense_gemm_its_warmup_compiled():
    """A decode-graph capture of the 64-head q_b (N 32768, K 1280) at 128 rows launches the dense CuTe GEMM that its
    eager warm-up step of the same rows compiled, as the engine's decode-graph warm-up and capture do."""
    gen = torch.Generator(device=DEV).manual_seed(5)
    m, n, k = 128, 32768, 1280
    w, scale, sw = _weights(n, k, gen)
    x = torch.randn(m, k, generator=gen, device=DEV).bfloat16()
    args = (x, w, scale, sw, torch.ones(1, device=DEV), 0, None, None)
    with flashinfer_mxfp8_decode_graph_capture():
        eager = csa2_mxfp8_linear(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = csa2_mxfp8_linear(*args)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


@pytest.mark.parametrize("m", [2, 14])
@pytest.mark.parametrize(
    "form",
    ["qkv_split", "q_b_norm_rope", "q_b_norm", "q_b_rope", "i_q_b_norm_rope", "split_norm_rope"],
)
def test_rows_of_different_scale(form, m):
    """Real activations: every row its own RMS (here spread over three orders of magnitude), checked row by row.

    Decode-graph steps of up to 16 rows (tep8 decode of 6 or 14 rows, dep small decode steps; run here under
    `flashinfer_mxfp8_decode_graph_capture`) take the low-M kernel with these forms (q_b and the index q_b fold the
    q_norm and the RoPE). The kernel's epilogue RoPE rotates with an un-normalized
    partner column when the norm is folded too: rows of RMS ~1 hide it, these do not.
    """
    gen = torch.Generator(device=DEV).manual_seed(100 + m)
    # split_norm_rope: a split projection with the norm folded and a separate RoPE (rotated whole, then split)
    n, k, split = {
        "qkv_split": (1792, 5120, 1280),
        "i_q_b_norm_rope": (8192, 1280, 0),
        "split_norm_rope": (4096, 1280, 1280),
    }.get(form, (4096, 1280, 0))
    w, scale, sw = _weights(n, k, gen)
    x = torch.randn(m, k, generator=gen, device=DEV)
    x = (
        x
        * torch.logspace(-1.5, 1.5, m, device=DEV)[
            torch.randperm(m, generator=gen, device=DEV)
        ].unsqueeze(1)
    ).bfloat16()
    alpha = torch.ones(1, device=DEV)
    rope = rms = None
    if "rope" in form:
        table = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV)).view(
            -1, 2, 32
        )
        head = 128 if form.startswith("i_") else 512  # the index heads are 128 wide
        rope = (
            torch.randint(0, 4000, (m,), generator=gen, device=DEV, dtype=torch.int32),
            table,
            head,
        )
    if "norm" in form:
        rms = ((torch.rand(k, generator=gen, device=DEV) + 0.5).bfloat16(), 1e-6)
    args = (x, w, scale, sw, alpha, split, rope, rms)
    with validating(csa2_mxfp8_linear), flashinfer_mxfp8_decode_graph_capture():
        got = csa2_mxfp8_linear(*args)
    ref = csa2_mxfp8_linear.reference(*args)
    for g, r in zip(
        got if isinstance(got, tuple) else (got,), ref if isinstance(ref, tuple) else (ref,)
    ):
        per_row = [_rel(g[i], r[i]) for i in range(m)]
        assert max(per_row) < 1e-2, (form, m, [f"{e:.2e}" for e in per_row])


# ---- csa2_rms_norm_mxfp8 ----


def _latent(m, k, gen):
    """A column slice of a fused [m, k + 512] projection output, rows of RMS spread over two decades."""
    fused = (
        torch.randn(m, k + 512, generator=gen, device=DEV)
        * torch.logspace(-1, 1, m, device=DEV)[:, None]
    )
    return fused.bfloat16()[:, :k]


# `csa2_q_norm` (bf16 out) has its own reference test, `test_modeling_v2_csa2_q_norm.py`.
_NORM_CELLS = [(csa2_rms_norm_mxfp8, c) for c in csa2_rms_norm_mxfp8.CELLS]


@SM103
@pytest.mark.parametrize(
    "entry, cell", _NORM_CELLS, ids=[f"{type(e).__name__}-{c.why[:40]}" for e, c in _NORM_CELLS]
)
def test_q_norm_cells(entry, cell, certifying):  # noqa: F811
    """The q_a latent's RMSNorm, quantized to MXFP8 (`csa2_rms_norm_mxfp8`)."""
    certifying(entry)
    s, gen = cell.spec, gen_for(cell)
    x = _latent(s["m"], s["k"], gen)
    g = (1 + 0.1 * torch.randn(s["k"], generator=gen, device=DEV)).bfloat16()
    data, scales = csa2_rms_norm_mxfp8(x, g, 1e-6)
    assert data.shape == (s["m"], s["k"]) and data.dtype == torch.float8_e4m3fn
    want_data, want_scales = torch.ops.trtllm.mxfp8_quantize(
        csa2_rms_norm_mxfp8.reference(x, g, 1e-6).bfloat16().contiguous(), True
    )
    # the live scales at their offsets in the 128x4 swizzled tiles (not a flat prefix, which mixes in padding)
    m, cols = s["m"], s["k"] // 32
    r, c = torch.meshgrid(
        torch.arange(m, device=DEV), torch.arange(cols, device=DEV), indexing="ij"
    )
    off = (
        (r // 128) * ((cols + 3) // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + (r % 128 // 32) * 4
        + c % 4
    )
    got_sf = scales.view(torch.uint8).reshape(-1)[off]  # [m, cols]
    want_sf = want_scales.view(torch.uint8).reshape(-1)[off]
    assert (got_sf != want_sf).float().mean() < 1e-2
    assert (data.view(torch.uint8) != want_data.view(torch.uint8)).float().mean() < 1e-2

    # and every differing value is finite and within one E4M3 step of the other (3 mantissa bits, or the block's
    # smallest subnormal)
    def decode(d, sf):
        return d.float() * torch.exp2(sf.float() - 127).repeat_interleave(32, dim=1)

    a, b = decode(data, got_sf), decode(want_data, want_sf)
    tiny = torch.exp2(torch.maximum(got_sf, want_sf).float() - 127 - 9).repeat_interleave(32, dim=1)
    assert torch.isfinite(a).all()
    assert bool(((a - b).abs() <= 2.0**-3 * torch.maximum(a.abs(), b.abs()) + tiny).all())


# ---- csa2_bf16_lowm_proj ----


@SM103
@pytest.mark.parametrize(
    "cell", csa2_bf16_lowm_proj.CELLS, ids=[c.why[:48] for c in csa2_bf16_lowm_proj.CELLS]
)
def test_bf16_lowm_proj_cells(cell, certifying):  # noqa: F811
    certifying(csa2_bf16_lowm_proj)
    s, gen = cell.spec, gen_for(cell)
    x = torch.randn(s["m"], s["k"], generator=gen, device=DEV).bfloat16()
    w = (torch.randn(s["n"], s["k"], generator=gen, device=DEV) * 0.02).bfloat16()
    scale = 128**-0.5 * 32**-0.5 if s["scale"] else None
    kw = {"out_dtype": s["out_dtype"]} if "out_dtype" in s else {}
    with (
        flashinfer_mxfp8_decode_graph_capture() if s.get("graph") else contextlib.nullcontext()
    ):  # a decode-graph step
        got = csa2_bf16_lowm_proj(x, w, scale, **kw)
        fp32_form = csa2_bf16_lowm_proj(x, w, scale) if kw else None
    ref = csa2_bf16_lowm_proj.reference(x, w, scale, **kw)
    assert got.shape == ref.shape and got.dtype == (
        kw.get("out_dtype", torch.float32) if scale else torch.bfloat16
    )
    assert_within_ulp(
        got.float(), ref.float(), element_ulp=2.0, rms_ulp=0.5, ulp=2**-8
    )  # bf16 steps, also for the fp32 form
    if (
        kw
    ):  # tep8's candidate consumers: one launch into bf16, the fp32 form cast to bf16, bit for bit
        assert torch.equal(got, fp32_form.to(torch.bfloat16))
