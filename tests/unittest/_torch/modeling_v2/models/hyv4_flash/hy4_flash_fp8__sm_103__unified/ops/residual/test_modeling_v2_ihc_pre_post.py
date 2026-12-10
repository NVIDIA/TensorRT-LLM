# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash 4-stream identity Hyper-Connections (iHC).

Covers all four OpWrappers in ``ops/residual/ihc_pre_post.py``:
- ``ihc_pre``: 4-stream iHC pre-mapping (``HYV4FlashHyperConnection``).
- ``ihc_post``: 4-stream iHC post-mapping residual update (``HYV4FlashDecoderLayer``).
- ``ihc_head``: final 4-stream ``hc_head`` collapse (``HYV4FlashHyperHead``).
- ``ihc_pre_post``: fused post-update + next pre-mapping boundary (single Triton launch).

Comparison band derivation:
- ``post`` (fp32, in ``(0, hc_magnitude + hc_eps]``): 12288-term fp32 dot product and RMS
  reduction in Triton tree order vs float64 accumulation differ by O(sqrt(12288) * 2^-24)
  ~ 6.6e-6 relative in logits, damped by sigmoid derivative (<= 0.25) and scaled by
  ``hc_magnitude=2.0`` -> <= 1e-5 absolute error in fp32 (rtol=1e-5, atol=1e-5).
- ``out`` and ``updated_streams`` (bf16): fp32 result rounded once to bf16 vs float64
  rounded once can differ only at rounding midpoints -> at most 1 bf16 ULP
  (``element_ulp=2.0`` in units of ``ULP[bf16]=2^-8``, ``rms_ulp=0.2``), cosine similarity
  >= 0.999999, relative L2 <= 1e-3.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.residual.ihc_pre_post import (  # noqa: E501
    ihc_head,
    ihc_post,
    ihc_pre,
    ihc_pre_post,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ihc_pre_post tests require a CUDA device"

DEV = "cuda"
HC_MULT = 4
HIDDEN = 3072
HC_MAGNITUDE = 2.0
HC_EPS = 1e-6
RMS_NORM_EPS = 1e-5


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _make_streams(rows: int, hidden: int, seed: int) -> torch.Tensor:
    g = _gen(seed)
    return (torch.randn(rows, HC_MULT, hidden, generator=g, device=DEV) * 2.0).to(torch.bfloat16)


def _make_pre_weights(hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Distributions modeled after Hy4-Flash checkpoint layers (RMS ~ 0.025, base ~ -1.0, scale ~ 0.5).
    g = _gen(seed)
    hc_fn = torch.randn(2 * HC_MULT, HC_MULT * hidden, generator=g, device=DEV, dtype=torch.float32) * 0.025
    hc_scale = torch.tensor([0.85, 0.12], device=DEV, dtype=torch.float32) + (
        torch.rand(2, generator=g, device=DEV, dtype=torch.float32) * 0.5
    )
    hc_base = torch.randn(2 * HC_MULT, generator=g, device=DEV, dtype=torch.float32) * 0.5 - 1.1
    return hc_fn, hc_scale, hc_base


def _make_head_weights(hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = _gen(seed)
    hc_head_fn = torch.randn(HC_MULT, HC_MULT * hidden, generator=g, device=DEV, dtype=torch.float32) * 0.015
    hc_head_scale = torch.tensor([0.16], device=DEV, dtype=torch.float32)
    hc_head_base = torch.randn(HC_MULT, generator=g, device=DEV, dtype=torch.float32) * 0.3 - 1.05
    return hc_head_fn, hc_head_scale, hc_head_base


def _assert_bf16_match(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype == torch.bfloat16
    assert got.shape == ref.shape
    if got.numel() == 0:
        return
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.2)
    gf, rf = got.float().reshape(-1), ref.float().reshape(-1)
    cos = F.cosine_similarity(gf.unsqueeze(0), rf.unsqueeze(0)).item()
    rel_l2 = ((gf - rf).norm() / rf.norm().clamp_min(1e-9)).item()
    assert cos >= 0.999999, f"cosine similarity {cos:.8f} < 0.999999"
    assert rel_l2 <= 1e-3, f"relative L2 {rel_l2:.3e} > 1e-3"


def _assert_fp32_post_match(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype == torch.float32
    assert got.shape == ref.shape
    if got.numel() == 0:
        return
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def _hf_pre_reference(
    hidden_streams: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim HF ``HYV4FlashHyperConnection.forward`` in true IEEE FP32."""
    with true_fp32_matmul():
        flat = hidden_streams.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_NORM_EPS)
        mixes = F.linear(flat, hc_fn.float()) * inv_rms
        pre_b, post_b = hc_base.split(HC_MULT, dim=-1)
        pre_scale, post_scale = hc_scale.unbind(0)
        pre_logits, post_logits = mixes.split(HC_MULT, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + HC_EPS
        post = HC_MAGNITUDE * torch.sigmoid(post_logits * post_scale + post_b) + HC_EPS
        out = torch.sum(pre.unsqueeze(-1) * hidden_streams, dim=1)
        return post, out.to(hidden_streams.dtype)


def _hf_head_reference(
    hidden_streams: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_scale: torch.Tensor,
    hc_head_base: torch.Tensor,
) -> torch.Tensor:
    """Verbatim HF ``HYV4FlashHyperHead.forward`` in true IEEE FP32."""
    with true_fp32_matmul():
        flat = hidden_streams.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_NORM_EPS)
        mixes = F.linear(flat, hc_head_fn.float()) * inv_rms
        pre = torch.sigmoid(mixes * hc_head_scale.float() + hc_head_base.float()) + HC_EPS
        out = (pre.unsqueeze(-1) * hidden_streams).sum(dim=1)
        return out.to(hidden_streams.dtype)


@pytest.mark.parametrize("cell", ihc_pre.CELLS, ids=[c.why for c in ihc_pre.CELLS])
def test_ihc_pre_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_pre)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    streams = _make_streams(rows, hidden, seed)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, seed + 1)

    post, out = ihc_pre(streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    ref_post, ref_out = ihc_pre.reference(
        streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    _assert_fp32_post_match(post, ref_post)
    _assert_bf16_match(out, ref_out)

    # Direct verification against verbatim HF HYV4FlashHyperConnection.forward (IEEE FP32).
    hf_post, hf_out = _hf_pre_reference(streams, hc_fn, hc_scale, hc_base)
    _assert_fp32_post_match(post, hf_post)
    _assert_bf16_match(out, hf_out)


@pytest.mark.parametrize("cell", ihc_post.CELLS, ids=[c.why for c in ihc_post.CELLS])
def test_ihc_post_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_post)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    g = _gen(seed)
    residual = _make_streams(rows, hidden, seed + 1)
    sublayer_out = (torch.randn(rows, hidden, generator=g, device=DEV) * 1.5).to(torch.bfloat16)
    post = HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=g, device=DEV)) + HC_EPS

    got = ihc_post(residual, sublayer_out, post)
    ref = ihc_post.reference(residual, sublayer_out, post)
    _assert_bf16_match(got, ref)

    # Exact parity with verbatim HF DecoderLayer update.
    hf = (post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2) + residual.float()).to(
        residual.dtype
    )
    _assert_bf16_match(got, hf)


@pytest.mark.parametrize("cell", ihc_head.CELLS, ids=[c.why for c in ihc_head.CELLS])
def test_ihc_head_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_head)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    streams = _make_streams(rows, hidden, seed)
    hc_head_fn, hc_head_scale, hc_head_base = _make_head_weights(hidden, seed + 1)

    out = ihc_head(streams, hc_head_fn, hc_head_scale, hc_head_base, HC_EPS, RMS_NORM_EPS)
    ref_out = ihc_head.reference(
        streams, hc_head_fn, hc_head_scale, hc_head_base, HC_EPS, RMS_NORM_EPS
    )
    _assert_bf16_match(out, ref_out)

    hf_out = _hf_head_reference(streams, hc_head_fn, hc_head_scale, hc_head_base)
    _assert_bf16_match(out, hf_out)


@pytest.mark.parametrize("cell", ihc_pre_post.CELLS, ids=[c.why for c in ihc_pre_post.CELLS])
def test_ihc_pre_post_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_pre_post)
    rows, hidden, has_post = cell.spec["rows"], cell.spec["hidden"], cell.spec["has_post"]
    seed = cell.seed_base()
    g = _gen(seed)
    residual = _make_streams(rows, hidden, seed + 1)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, seed + 2)
    if has_post:
        sublayer_out = (torch.randn(rows, hidden, generator=g, device=DEV) * 1.5).to(torch.bfloat16)
        post_prev = (
            HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=g, device=DEV)) + HC_EPS
        )
    else:
        sublayer_out = None
        post_prev = None

    updated, post_next, out = ihc_pre_post(
        residual, sublayer_out, post_prev, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    ref_updated, ref_post, ref_out = ihc_pre_post.reference(
        residual, sublayer_out, post_prev, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    _assert_bf16_match(updated, ref_updated)
    _assert_fp32_post_match(post_next, ref_post)
    _assert_bf16_match(out, ref_out)

    # Fused boundary must match the two-step ihc_post -> ihc_pre path bit-for-bit.
    if has_post:
        step_updated = ihc_post(residual, sublayer_out, post_prev)
        step_post, step_out = ihc_pre(
            step_updated, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
        )
        assert torch.equal(updated, step_updated)
        assert torch.equal(post_next, step_post)
        assert torch.equal(out, step_out)
    else:
        assert updated.data_ptr() == residual.data_ptr()
        step_post, step_out = ihc_pre(
            residual, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
        )
        assert torch.equal(post_next, step_post)
        assert torch.equal(out, step_out)


def test_empty_batch_and_edge_values():
    """Zero-row batches return empty outputs without launching; near-zero and large inputs stay finite."""
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 101)
    head_fn, head_scale, head_base = _make_head_weights(HIDDEN, 102)

    empty_res = torch.empty((0, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    empty_sub = torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=DEV)
    empty_post = torch.empty((0, HC_MULT), dtype=torch.float32, device=DEV)

    p, o = ihc_pre(empty_res, hc_fn, hc_scale, hc_base)
    assert p.shape == (0, HC_MULT) and o.shape == (0, HIDDEN)
    u = ihc_post(empty_res, empty_sub, empty_post)
    assert u.shape == (0, HC_MULT, HIDDEN)
    h = ihc_head(empty_res, head_fn, head_scale, head_base)
    assert h.shape == (0, HIDDEN)
    u2, p2, o2 = ihc_pre_post(empty_res, empty_sub, empty_post, hc_fn, hc_scale, hc_base)
    assert u2.shape == (0, HC_MULT, HIDDEN) and p2.shape == (0, HC_MULT) and o2.shape == (0, HIDDEN)

    # All-zero streams exercise rms_norm_eps floor and hc_eps floor cleanly.
    zeros = torch.zeros((4, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    p_z, o_z = ihc_pre(zeros, hc_fn, hc_scale, hc_base)
    ref_pz, ref_oz = ihc_pre.reference(zeros, hc_fn, hc_scale, hc_base)
    _assert_fp32_post_match(p_z, ref_pz)
    assert torch.equal(o_z, ref_oz)


def test_negative_controls_detect_wrong_constants():
    """Wrong hc_magnitude or swapping rms_norm_eps/hc_eps fails the certification band by orders of magnitude."""
    streams = _make_streams(16, HIDDEN, 201)
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 202)
    post, _out = ihc_pre(streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    wrong_mag_post, _ = ihc_pre.reference(streams, hc_fn, hc_scale, hc_base, 1.0, HC_EPS, RMS_NORM_EPS)
    assert (post - wrong_mag_post).abs().max().item() > 0.1

    # On tiny streams where rms_norm_eps matters, wrong eps (1e-6 vs 1e-5) moves logits significantly.
    tiny = streams * 1e-3
    p_good, _ = ihc_pre(tiny, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    p_bad, _ = ihc_pre.reference(tiny, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, 1e-6)
    assert (p_good - p_bad).abs().max().item() > 1e-3


def test_is_valid_guards_demonstrated_silent_wrong_answers():
    """Each is_valid refusal prevents a demonstrated silent wrong answer from raw Triton pointer math."""
    rows, hidden = 8, HIDDEN
    streams = _make_streams(rows, hidden, 301)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, 302)
    head_fn, head_scale, head_base = _make_head_weights(hidden, 303)
    sub = (torch.randn(rows, hidden, generator=_gen(304), device=DEV) * 1.5).to(torch.bfloat16)
    post_prev = torch.ones((rows, HC_MULT), dtype=torch.float32, device=DEV)

    # 1. Strided hc_scale (e.g. slice [::2]): unguarded kernel reads adjacent memory [0, 1] instead of [0, 2].
    scale_buf = torch.tensor([0.5, 99.0, 0.25, -50.0], device=DEV, dtype=torch.float32)
    strided_scale = scale_buf[::2]
    bad_post, _ = ihc_pre(streams, hc_fn, strided_scale, hc_base)
    ref_post, _ = ihc_pre.reference(streams, hc_fn, strided_scale, hc_base)
    assert (bad_post - ref_post).abs().max().item() > 0.1
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_scale"):
        ihc_pre(streams, hc_fn, strided_scale, hc_base)

    # 2. Strided hc_base: unguarded kernel reads elements 0..7 instead of 0,2,4..14.
    strided_base = (torch.arange(16, device=DEV, dtype=torch.float32) * -0.2)[::2]
    assert strided_base.stride(0) == 2
    bad_post2, _ = ihc_pre(streams, hc_fn, hc_scale, strided_base)
    ref_post2, _ = ihc_pre.reference(streams, hc_fn, hc_scale, strided_base)
    assert (bad_post2 - ref_post2).abs().max().item() > 0.05
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_base"):
        ihc_pre(streams, hc_fn, hc_scale, strided_base)

    # 3. Non-unit last stride on streams (transposed view): unguarded kernel ignores last-dim stride.
    strided_streams = streams.transpose(1, 2).contiguous().transpose(1, 2)
    assert strided_streams.stride(-1) != 1
    _, bad_out = ihc_pre(strided_streams, hc_fn, hc_scale, hc_base)
    _, ref_out = ihc_pre.reference(strided_streams, hc_fn, hc_scale, hc_base)
    assert (bad_out.float() - ref_out.float()).abs().max().item() > 0.5
    with validating(ihc_pre), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_pre(strided_streams, hc_fn, hc_scale, hc_base)

    # 4. Wrong hc_mult != 4: unguarded kernel only sums 4 streams instead of 2 or 8.
    streams_8 = torch.cat([streams, streams], dim=1).contiguous()
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_pre(streams_8, hc_fn, hc_scale, hc_base)
    with validating(ihc_post), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_post(streams_8, sub, post_prev)
    with validating(ihc_head), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_head(streams_8, head_fn, head_scale, head_base)

    # 5. Mismatched sublayer_out / post_prev on ihc_pre_post.
    with validating(ihc_pre_post), pytest.raises(AssertionError, match="both be provided or both be None"):
        ihc_pre_post(streams, sub, None, hc_fn, hc_scale, hc_base)

    # 6. Non-unit last stride on post in ihc_post: unguarded kernel reads contiguous offsets 0..3.
    strided_post = torch.linspace(0.1, 2.0, rows * 8, device=DEV, dtype=torch.float32).view(rows, 8)[:, ::2]
    bad_u = ihc_post(streams, sub, strided_post)
    ref_u = ihc_post.reference(streams, sub, strided_post)
    assert (bad_u.float() - ref_u.float()).abs().max().item() > 0.1
    with validating(ihc_post), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_post(streams, sub, strided_post)

    # 7. Non-unit last stride on hc_fn (transposed view) and hidden_size > 4096.
    strided_fn = hc_fn.T.contiguous().T
    assert strided_fn.stride(-1) != 1
    bad_post3, _ = ihc_pre(streams, strided_fn, hc_scale, hc_base)
    ref_post3, _ = ihc_pre.reference(streams, strided_fn, hc_scale, hc_base)
    assert (bad_post3 - ref_post3).abs().max().item() > 0.05
    with validating(ihc_pre), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_pre(streams, strided_fn, hc_scale, hc_base)

    wide_streams = torch.empty((1, HC_MULT, 4097), dtype=torch.bfloat16, device=DEV)
    wide_fn = torch.empty((2 * HC_MULT, HC_MULT * 4097), dtype=torch.float32, device=DEV)
    with validating(ihc_pre), pytest.raises(AssertionError, match="hidden_size"):
        ihc_pre(wide_streams, wide_fn, hc_scale, hc_base)

    # 8. Non-fp32 hc_fn / hc_head_fn rejected by is_valid.
    with validating(ihc_pre), pytest.raises(AssertionError, match="float32"):
        ihc_pre(streams, hc_fn.bfloat16(), hc_scale, hc_base)
    with validating(ihc_head), pytest.raises(AssertionError, match="float32"):
        ihc_head(streams, head_fn.bfloat16(), head_scale, head_base)


@pytest.mark.parametrize("rows", [1, 6, 64, 384])
def test_cuda_graph_capture_and_replay(rows: int):
    """All four iHC ops capture cleanly in a CUDA graph on SM_103 and produce exact results on replay."""
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 400 + rows)
    head_fn, head_scale, head_base = _make_head_weights(HIDDEN, 500 + rows)

    res_buf = _make_streams(rows, HIDDEN, 600 + rows)
    sub_buf = (torch.randn(rows, HIDDEN, generator=_gen(700 + rows), device=DEV) * 1.5).to(torch.bfloat16)
    post_prev_buf = (
        HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=_gen(800 + rows), device=DEV))
        + HC_EPS
    )

    # Warmup (compiles Triton kernels before capture).
    _ = ihc_pre(res_buf, hc_fn, hc_scale, hc_base)
    _ = ihc_post(res_buf, sub_buf, post_prev_buf)
    _ = ihc_head(res_buf, head_fn, head_scale, head_base)
    _ = ihc_pre_post(res_buf, sub_buf, post_prev_buf, hc_fn, hc_scale, hc_base)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_post_pre, g_out_pre = ihc_pre(res_buf, hc_fn, hc_scale, hc_base)
        g_u_post = ihc_post(res_buf, sub_buf, post_prev_buf)
        g_out_head = ihc_head(res_buf, head_fn, head_scale, head_base)
        g_u_fused, g_post_fused, g_out_fused = ihc_pre_post(
            res_buf, sub_buf, post_prev_buf, hc_fn, hc_scale, hc_base
        )

    # Mutate input buffers in place and replay the captured graph.
    new_res = _make_streams(rows, HIDDEN, 900 + rows)
    new_sub = (torch.randn(rows, HIDDEN, generator=_gen(1000 + rows), device=DEV) * 1.5).to(torch.bfloat16)
    new_post_prev = (
        HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=_gen(1100 + rows), device=DEV))
        + HC_EPS
    )
    res_buf.copy_(new_res)
    sub_buf.copy_(new_sub)
    post_prev_buf.copy_(new_post_prev)
    g.replay()
    torch.cuda.synchronize()

    ref_post_pre, ref_out_pre = ihc_pre.reference(new_res, hc_fn, hc_scale, hc_base)
    ref_u_post = ihc_post.reference(new_res, new_sub, new_post_prev)
    ref_out_head = ihc_head.reference(new_res, head_fn, head_scale, head_base)
    ref_u_fused, ref_post_fused, ref_out_fused = ihc_pre_post.reference(
        new_res, new_sub, new_post_prev, hc_fn, hc_scale, hc_base
    )

    _assert_fp32_post_match(g_post_pre, ref_post_pre)
    _assert_bf16_match(g_out_pre, ref_out_pre)
    _assert_bf16_match(g_u_post, ref_u_post)
    _assert_bf16_match(g_out_head, ref_out_head)
    _assert_bf16_match(g_u_fused, ref_u_fused)
    _assert_fp32_post_match(g_post_fused, ref_post_fused)
    _assert_bf16_match(g_out_fused, ref_out_fused)
