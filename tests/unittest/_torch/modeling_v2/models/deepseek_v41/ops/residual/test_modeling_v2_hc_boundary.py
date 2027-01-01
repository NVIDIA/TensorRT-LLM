# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the whole-boundary Hyper-Connections entries (mixes, Sinkhorn, collapse, RMSNorm, with or without the
previous sub-layer's post update) against the float64 composition of the plain-torch entries (`reference`):

* `hc_pre_mapping`: the engine's lagged mHC boundary;
* `hc_boundary`: the engine's single-pass lagged boundary (post update included);
* `hc_mega_boundary`: DeepGEMM's one-kernel lagged boundary (the dep2 target from `MIN_ROWS` rows);
* `hc_post_collapse_norm`: the critical half of a decode-sized boundary (post update, collapse, norm).

Bands:

* mixes (`pre`, `post`, `comb`): `hc_pre_mapping` accumulates the K = hc * d mixer product in fp32 on CUDA cores and
  runs the sigmoid / softmax / 20 Sinkhorn normalizations in fp32: measured 2e-7 to 5e-7 against float64, gated at
  atol 2e-6 + rtol 1e-5. The DeepGEMM TF32 split-K tactic the autotuner may pick, and the TF32-class product of
  `hc_boundary` / `hc_mega_boundary`, round every product to 2^-11 (measured max 2.3e-4): the engine's own band,
  `post`/`pre` rtol 1e-4 + atol 1e-3, `comb` rtol 1e-3 + atol 5e-3.
* `residual_cur` (the post update, the function of `hc_post_mapping`): 2 bf16 units elementwise, 0.2 ulp RMS.
* `h`: the collapse is rounded to bf16 before the norm in the kernel and in the reference; fp32 vs float64
  accumulation can flip that rounding (1 ulp) and the output rounding adds one: 2 ulp of the element, which is up to
  4 units of the row scale `assert_within_ulp` measures in (an element in the binade of its row's largest magnitude
  has an ulp of up to 2^-7 of it), 0.2-0.5 ulp RMS. Behind a post update the reference collapses the kernel's own
  `residual_cur` (gated on its own), so its differences do not add to these.
"""

import importlib

import pytest
import torch
from _v41_util import DEV, gen_for

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_boundary import (
    hc_boundary,
    hc_boundary_prewarm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mega_boundary import (
    MIN_ROWS,
    hc_mega_boundary,
    quantizes_ffn,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
    _norm,
    hc_post_collapse_norm,
    shared_add_pair,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre_mapping import (  # noqa: E501
    hc_pre_mapping,
)

_CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
# `hc_pre_mapping` is certified on sm_10x and sm_120 (the sm_120 target's boundary); the other kernels here on sm_10x.
pytestmark = pytest.mark.skipif(
    not (_CAPABILITY[0] == 10 or _CAPABILITY == (12, 0)),
    reason="the mHC kernels are certified on sm_10x, and hc_pre_mapping also on sm_120",
)
_SM10X = pytest.mark.skipif(
    _CAPABILITY[0] != 10, reason="the mHC kernels are Blackwell (sm_10x) kernels"
)
_SM103 = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)),
    reason="DeepGEMM's mega_mhc on SM103",
)

NORM_EPS, RMS_EPS, HC_EPS, POST_MULT, ITERS, HC = 1e-6, 1e-6, 1e-6, 2.0, 20, 4
_TF32_MIXES = dict(pre=dict(rtol=1e-4, atol=1e-3), comb=dict(rtol=1e-3, atol=5e-3))


def _operands(n, d, cell, post=True):
    """The residual, mixer and norm operands of a boundary, and the previous sub-layer's post-update operands."""
    gen = gen_for(cell)
    res = torch.randn(n, HC, d, generator=gen, device=DEV).bfloat16()
    mix = (2 + HC) * HC
    fn = torch.randn(mix, HC * d, generator=gen, device=DEV) * (
        2.0 / (HC * d) ** 0.5
    )  # mixes of order 2
    scale = torch.tensor([0.5, 0.5, 0.5], device=DEV)
    base = torch.randn(mix, generator=gen, device=DEV) * 0.1
    pre_mix = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    norm_w = (1 + 0.1 * torch.randn(d, generator=gen, device=DEV)).bfloat16()
    x_prev = post_p = comb_p = None
    if post:
        x_prev = torch.randn(n, d, generator=gen, device=DEV).bfloat16()
        post_p = 2 * torch.rand(n, HC, generator=gen, device=DEV)
        comb_p = torch.softmax(torch.randn(n, HC, HC, generator=gen, device=DEV), dim=-1)
    return dict(x_prev=x_prev, res=res, post_p=post_p, comb_p=comb_p, pre_mix=pre_mix, fn=fn, scale=scale,
                base=base, norm_w=norm_w)  # fmt: skip


def _pre_mapping_args(n, d, cell):
    o = _operands(n, d, cell, post=False)
    return (o["res"], o["pre_mix"], o["fn"], o["scale"], o["base"], o["norm_w"], HC, ITERS, RMS_EPS,
            NORM_EPS, HC_EPS, POST_MULT)  # fmt: skip


def _boundary_args(n, d, post, cell, fp32=None):
    o = _operands(n, d, cell, post)
    return (o["x_prev"], o["res"], o["post_p"], o["comb_p"], o["pre_mix"], o["fn"],
            hc_boundary.prepare_weight(o["fn"], fp32=fp32), o["scale"], o["base"], o["norm_w"], HC, ITERS, RMS_EPS,
            NORM_EPS, HC_EPS, POST_MULT)  # fmt: skip


def _mega_args(n, d, cell):
    o = _operands(n, d, cell)
    return (o["x_prev"], o["res"], o["post_p"], o["comb_p"], o["pre_mix"], o["fn"], o["scale"], o["base"],
            o["norm_w"], HC, ITERS, RMS_EPS, NORM_EPS, HC_EPS, POST_MULT)  # fmt: skip


def _check_boundary(got, ref, pre_mix, norm_w):
    cur, pre, post, comb, h = got
    rcur, rpre, rpost, rcomb, _ = ref
    assert [t.dtype for t in got] == [torch.bfloat16] + [torch.float32] * 3 + [torch.bfloat16]
    assert_within_ulp(cur, rcur, element_ulp=2.0, rms_ulp=0.2)
    torch.testing.assert_close(pre, rpre.float(), **_TF32_MIXES["pre"])
    torch.testing.assert_close(post, rpost.float(), **_TF32_MIXES["pre"])
    torch.testing.assert_close(comb, rcomb.float(), **_TF32_MIXES["comb"])
    # against the reference collapse and norm of the kernel's own `residual_cur` (gated above)
    rh = _norm(hc_pre.reference(cur, pre_mix), norm_w, NORM_EPS)
    assert_within_ulp(h, rh, element_ulp=4.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", hc_pre_mapping.CELLS, ids=[c.why[:44] for c in hc_pre_mapping.CELLS]
)
def test_pre_mapping_cells(cell, certifying):  # noqa: F811
    certifying(hc_pre_mapping)
    s = cell.spec
    args = _pre_mapping_args(s["n"], s["d"], cell)
    got, ref = hc_pre_mapping(*args), hc_pre_mapping.reference(*args)
    n, hc = s["n"], s["hc"]
    assert [t.shape for t in got] == [(n, hc), (n, hc), (n, hc, hc), ref[3].shape]
    assert [t.dtype for t in got] == [torch.float32] * 3 + [torch.bfloat16]
    if n == 0:
        return
    for g, r in zip(got[:3], ref[:3]):
        torch.testing.assert_close(g, r, atol=2e-6, rtol=1e-5)
    assert_within_ulp(got[3], ref[3], element_ulp=4.0, rms_ulp=0.2)


@_SM10X
def test_pre_mapping_tf32_splitk_tactic_is_within_the_engines_band():
    """The tactic the autotuner may pick instead of the exact-fp32 one."""
    from tensorrt_llm._torch.modules.mhc import mhc_cuda

    if mhc_cuda._get_dg_fn() is None:
        pytest.skip("DeepGEMM tf32_hc_prenorm_gemm is not available")
    args = _pre_mapping_args(96, 5120, hc_pre_mapping.CELLS[2])
    x, pre_mix, fn, scale, base, norm_w = args[:6]
    runner = mhc_cuda._get_pre_mapping_runner(4, 5120, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, ITERS)
    post, comb, h, pre = runner(
        [x.view(96, -1), fn, x, scale, base],
        tactic=("dg_splitk", 0, 0, 256),
        norm_weight=norm_w,
        norm_eps=NORM_EPS,
        pre_mix_ext=pre_mix,
    )
    ref = hc_pre_mapping.reference(*args)
    torch.testing.assert_close(post, ref[1], **_TF32_MIXES["pre"])
    torch.testing.assert_close(comb.view(96, 4, 4), ref[2], **_TF32_MIXES["comb"])
    torch.testing.assert_close(pre, ref[0], **_TF32_MIXES["pre"])
    assert_within_ulp(h, ref[3], element_ulp=4.0, rms_ulp=1.0)


@_SM10X
@pytest.mark.parametrize("cell", hc_boundary.CELLS, ids=[c.why[:44] for c in hc_boundary.CELLS])
def test_boundary_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if s.get("fp32") and _CAPABILITY not in ((10, 3), (10, 7)):
        pytest.skip("the stored FP32 mixer form runs on SM103 and SM107")
    certifying(hc_boundary)
    args = _boundary_args(s["n"], s["d"], s["post"], cell, s.get("fp32"))
    got = hc_boundary(*args)
    _check_boundary(got, hc_boundary.reference(*args), args[4], args[9])
    if s.get("fp32"):
        # the kernel rounds the stored FP32 mixer as the TF32 copy holds it: the same bits
        tf32 = _boundary_args(s["n"], s["d"], s["post"], cell, False)
        for a, b in zip(got, hc_boundary(*tf32)):
            assert torch.equal(a, b)


@_SM10X
@pytest.mark.parametrize("n,post", [(24, True), (160, False)])
def test_boundary_sinkhorn_on_a_side_stream(n, post):
    """`sinkhorn_side`: the boundary without Sinkhorn iterations, then `mhc_sinkhorn` in place on another stream (the
    engine's deferred boundary). After waiting on `done`, every output equals the single-launch boundary's."""
    args = _boundary_args(n, 5120, post, hc_boundary.CELLS[0])
    plain = hc_boundary(*args)
    side = (torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event())
    got = hc_boundary(*args, sinkhorn_side=side)
    torch.cuda.current_stream().wait_event(side[2])
    torch.cuda.synchronize()
    for a, b in zip(got[:3] + got[4:], plain[:3] + plain[4:]):
        assert torch.equal(a, b)
    torch.testing.assert_close(got[3], plain[3], rtol=1e-5, atol=1e-6)


@_SM10X
def test_prewarm_compiles_every_tile_of_an_eager_step_once():
    """After the prewarm every rows tile of the single-pass kernel is compiled in the four variants an eager step takes
    (post update or not, MXFP8 layer input or not; Sinkhorn in the launch), so a serving step never compiles; a second
    call does nothing."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary as kernel

    if not hc_boundary.supported(5120):
        pytest.skip("the single-pass kernel is not available here")
    first = hc_boundary_prewarm(torch.device(DEV), 5120, ITERS)
    assert all(r in {t * kernel.CLUSTERS for t in kernel.TILES} for r, _, _ in first), first
    for tile in kernel.TILES:
        for rows in (tile * kernel.CLUSTERS, max(1, (tile - 1) * kernel.CLUSTERS + 1)):
            for post in (False, True):
                for mx in (False, True):
                    assert kernel.compiled(
                        5120, post, ITERS, rows, mxfp8=mx, fp32=hc_boundary.fp32_weight()
                    ), (
                        tile,
                        rows,
                        post,
                        mx,
                    )
    assert hc_boundary_prewarm(torch.device(DEV), 5120, ITERS) == ()


_MEGA = pytest.mark.skipif(
    _CAPABILITY not in ((10, 3), (10, 7)), reason="DeepGEMM's mega_mhc on SM103 or SM107"
)


# MV2-EXCEPTION(unit-test): verifies hc_mega_boundary prewarm creates the default capture stream before CUDA graph
# capture (tests once-only prewarm behavior per CODE_RULES.md, not per-op graph replay).
@_SM103
def test_mega_boundary_capture_after_eager_launches_before_any_graph(monkeypatch):
    """A capture whose eager launches all ran before any CUDA graph existed takes the kernel: the first eager launch
    also runs on `torch.cuda.graph`'s default capture stream, creating that stream."""
    mega_module = importlib.import_module(hc_mega_boundary.__module__)
    # A process before its first graph: no capture stream, and no stream holds the kernel's split barriers.
    monkeypatch.setattr(torch.cuda.graph, "default_capture_stream", None)
    monkeypatch.setattr(mega_module, "_WARM_STREAMS", set())
    args = _mega_args(MIN_ROWS, 5120, hc_mega_boundary.CELLS[0])
    expected = hc_mega_boundary(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert hc_mega_boundary.available(MIN_ROWS, 5120), "a capture would keep the composition"
        captured = hc_mega_boundary(*args)
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(captured, expected):
        assert torch.equal(got, want)


def _ordered_e4m3(b: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes as integers in value order (-0 and +0 equal): adjacent codes differ by 1."""
    b = b.contiguous().view(torch.uint8).to(torch.int16)
    mag = b & 0x7F
    return torch.where((b & 0x80) != 0, -mag, mag)


def _ordered_e2m1(b: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 nibbles `[n, k]` as integers in value order, `[n, 2k]` (both nibbles of a byte sit in one 16-wide
    scale block, so their order does not matter here)."""
    b = b.contiguous().view(torch.uint8).to(torch.int16)

    def ordered(x):
        mag = x & 0x7
        return torch.where((x & 0x8) != 0, -mag, mag)

    return torch.stack([ordered(b & 0xF), ordered(b >> 4)], -1).flatten(-2)


def _check_ffn_copies(got, ref, n, d, h_got, h_ref):
    """The FFN copies against the reference's: scales within one code (at most 1% of blocks off), NVFP4 within one E2M1
    code and FP8 within two E4M3 roundings where scales agree."""
    fp4, fp4_sf, fp8, fp8_sf = got
    r4, r4_sf, r8, r8_sf = ref
    for name, a, b, block in (
        ("fp4 scales", fp4_sf, r4_sf, 16),
        ("fp8 scales", fp8_sf, r8_sf, 128),
    ):
        a = a.contiguous().view(torch.uint8).view(n, d // block).to(torch.int16)
        b = b.contiguous().view(torch.uint8).view(n, d // block).to(torch.int16)
        if name == "fp4 scales":  # E4M3 scales
            a, b = _ordered_e4m3(a.to(torch.uint8)), _ordered_e4m3(b.to(torch.uint8))
        diff = (a - b).abs()
        assert int(diff.max()) <= 1, f"{name}: a scale {int(diff.max())} codes off the reference's"
        assert float((diff > 0).float().mean()) <= 0.01, (
            f"{name}: {float((diff > 0).float().mean()):.4f} of blocks off"
        )
    same4 = (
        fp4_sf.contiguous().view(torch.uint8).view(n, d // 16)
        == r4_sf.contiguous().view(torch.uint8).view(n, d // 16)
    ).repeat_interleave(16, dim=1)
    d4 = (_ordered_e2m1(fp4) - _ordered_e2m1(r4)).abs()
    assert int(d4[same4].max()) <= 1, (
        "fp4: a value more than one code off the reference's under the same scale"
    )
    e_got = fp8_sf.contiguous().view(torch.uint8).view(n, d // 128)
    same8 = (e_got == r8_sf.contiguous().view(torch.uint8).view(n, d // 128)).repeat_interleave(
        128, dim=1
    )
    s8 = torch.exp2(e_got.float() - 127.0).repeat_interleave(128, dim=1)
    x_got = fp8.contiguous().view(torch.float8_e4m3fn).float() * s8
    x_ref = r8.contiguous().view(torch.float8_e4m3fn).float() * s8
    hg, hr = h_got.float(), h_ref.bfloat16().float()
    bound = (hg - hr).abs() + 2.0**-4 * (hg.abs() + hr.abs()) + 2.0**-9 * s8
    over = ((x_got - x_ref).abs() > bound) & same8
    assert not bool(over.any()), (
        f"fp8 1x128: {int(over.sum())} values outside the two roundings' band, worst "
        f"{float(((x_got - x_ref).abs() - bound)[over].max()):.3e} over"
    )


def _check_ffn_copies_cell(s, cell):
    """`nvfp4`: the same launch also writes the FFN's NVFP4 and FP8 1x128 copies."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (
        nvfp4_fp8_quantize,
    )

    args = _mega_args(s["n"], s["d"], cell)
    plain = hc_mega_boundary(*args)
    g = (448.0 * 6.0 / plain[4].float().abs().amax()).reshape(1).float()
    got = hc_mega_boundary(*args, nvfp4=g)
    assert len(got) == 6
    for a, b in zip(got[:5], plain):
        assert torch.equal(a, b), "the boundary's outputs move with the copies (split count)"
    want = nvfp4_fp8_quantize(plain[4], g)
    for name, a, b in zip(("fp4", "fp4 scales", "fp8 1x128", "fp8 scales"), got[5], want):
        assert a.shape == b.shape and a.stride() == b.stride(), name
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name
    # the entry's own reference with `nvfp4`: the boundary outputs in their bands, the copies within one code step
    ref = hc_mega_boundary.reference(*args, nvfp4=g)
    _check_boundary(got[:5], ref[:5], args[4], args[8])
    _check_ffn_copies(got[5], ref[5], s["n"], s["d"], got[4], ref[4])


def _pulled(n, d, gen, zero_bytes=0):
    """Token-row EP2 partials (own, peer; some rows zero: tokens without an expert on that rank) and the addend."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (
        PulledRows,
    )

    own = (torch.randn(n, d, generator=gen, device=DEV) * 0.5).bfloat16()
    peer = (torch.randn(n, d, generator=gen, device=DEV) * 0.5).bfloat16()
    own[torch.rand(n, generator=gen, device=DEV) < 0.1] = 0
    peer[torch.rand(n, generator=gen, device=DEV) < 0.1] = 0
    addend = torch.randn(n, d, generator=gen, device=DEV).bfloat16()
    zero = zeroed = None
    if zero_bytes:
        zero = torch.full((zero_bytes,), 9, dtype=torch.uint8, device=DEV)
        zeroed = torch.zeros(1, dtype=torch.int64, device=DEV)
    return PulledRows(own, peer, None, None, 0, addend, n, zero, zeroed)


def _check_pulled_cell(s, cell):
    """`pulled`: the post update's X pulled from the two EP2 token-row partials (SM107)."""
    gen = gen_for(cell)
    rows = _pulled(s["n"], s["d"], gen)
    o = _operands(s["n"], s["d"], cell)
    args = (rows, o["res"], o["post_p"], o["comb_p"], o["pre_mix"], o["fn"], o["scale"], o["base"], o["norm_w"], HC,
            ITERS, RMS_EPS, NORM_EPS, HC_EPS, POST_MULT)  # fmt: skip
    assert hc_mega_boundary.available(s["n"], s["d"])
    if s.get("bf16", True):
        _check_boundary(
            hc_mega_boundary(*args), hc_mega_boundary.reference(*args), args[4], args[8]
        )
        return
    # the MXFP8 copy alone: the boundary's own outputs in their bands, `h` as the bf16 launch writes it, and the copy
    # `mxfp8_quantize` of that `h`
    got = hc_mega_boundary(*args, mxfp8=True, bf16=False)
    ref = hc_mega_boundary.reference(*args, mxfp8=True, bf16=False)
    assert got[4] is None and ref[4] is None
    with_h = hc_mega_boundary(*args, mxfp8=True)
    _check_boundary(got[:4] + (with_h[4],), ref[:4] + (None,), args[4], args[8])
    _assert_mxfp8_copy(with_h[4], got[5])


@_MEGA
@pytest.mark.parametrize(
    "cell", hc_mega_boundary.CELLS, ids=[c.why[:44] for c in hc_mega_boundary.CELLS]
)
def test_mega_boundary_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if s.get("pulled") and _CAPABILITY != (10, 7):
        pytest.skip("DeepGEMM's pulled-X mega_mhc (SM107 TMEM shifted kernel)")
    if s.get("nvfp4") and not quantizes_ffn():
        pytest.skip("SM107's TMEM shifted mega mHC writes the FFN copies")
    certifying(hc_mega_boundary)
    if s.get("pulled"):
        _check_pulled_cell(s, cell)
    elif s.get("nvfp4"):
        _check_ffn_copies_cell(s, cell)
    else:
        args = _mega_args(s["n"], s["d"], cell)
        assert hc_mega_boundary.available(s["n"], s["d"])
        _check_boundary(
            hc_mega_boundary(*args), hc_mega_boundary.reference(*args), args[4], args[8]
        )


def _post_collapse_args(n, d, post, cell):
    gen = gen_for(cell)
    res = torch.randn(n, HC, d, generator=gen, device=DEV).bfloat16()
    pre = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    w = (1 + 0.1 * torch.randn(d, generator=gen, device=DEV)).bfloat16()
    if not post:
        return None, res, None, None, pre, w, NORM_EPS
    x = torch.randn(n, d, generator=gen, device=DEV).bfloat16()
    p = 2 * torch.rand(n, HC, generator=gen, device=DEV)
    c = torch.softmax(torch.randn(n, HC, HC, generator=gen, device=DEV), dim=-1)
    return x, res, p, c, pre, w, NORM_EPS


@_SM10X
@pytest.mark.parametrize(
    "cell", hc_post_collapse_norm.CELLS, ids=[c.why[:44] for c in hc_post_collapse_norm.CELLS]
)
def test_post_collapse_norm_cells(cell, certifying):  # noqa: F811
    certifying(hc_post_collapse_norm)
    s = cell.spec
    mx, late = s.get("mxfp8", False), s.get("residual_after_wait", False)
    args = _post_collapse_args(s["n"], s["d"], s["post"], cell)
    if s.get("pair"):
        args = (_pair_of(args[0], cell), *args[1:])
    got = hc_post_collapse_norm(*args, mxfp8=mx, residual_after_wait=late)
    ref = hc_post_collapse_norm.reference(*args, mxfp8=mx)
    assert len(got) == len(ref) == (3 if mx else 2)
    assert got[0].dtype == got[1].dtype == torch.bfloat16
    assert_within_ulp(got[0], ref[0], element_ulp=2.0, rms_ulp=0.2)
    # `h` against the reference collapse and norm of the kernel's own `residual_cur` (gated above): over a reference
    # `residual_cur` the post update's own 2 units would leak into `h` at large row counts
    h_ref = _norm(hc_pre.reference(got[0], args[4]), args[5], args[6])
    assert_within_ulp(got[1], h_ref, element_ulp=4.0, rms_ulp=0.3)
    if mx:
        _assert_mxfp8_copy(got[1], got[2])


def _pair_of(x, cell):
    """An FFN's (routed, shared) outputs summing to about `x`'s scale: random rows plus signed zeros, exact
    cancellation, FP32 RNE ties, subnormals and the largest BF16 values."""
    n, d = x.shape
    gen = gen_for(cell, salt=1)
    routed = torch.randn(n, d, generator=gen, device=DEV).bfloat16()
    shared = (torch.randn(n, d, generator=gen, device=DEV) * 0.25).bfloat16()
    bf = torch.bfloat16
    special = [
        (-0.0, -0.0),
        (0.0, -0.0),
        (-0.0, 0.0),
        (1.5, -1.5),
        (1.0, 2.0**-8),  # an exact tie between two BF16 values: rounds to even
        (1.0 + 2.0**-7, 2.0**-8),  # the other side of the tie
        (2.0**-130, 2.0**-131),  # subnormals
        (3.3895313892515355e38, -3.3895313892515355e38),
    ]
    for j, (a, b) in enumerate(special):
        routed[:, j] = torch.tensor(a, dtype=bf)
        shared[:, j] = torch.tensor(b, dtype=bf)
    return shared_add_pair(routed, shared)


def _assert_mxfp8_copy(h, copy, scales_exact=False):
    """The launch's MXFP8 copy is `mxfp8_quantize(h, True)` of its own `h`, bit for bit in the E4M3 rows (and in the
    scales where the launch also zeroes the last tile's padding rows); where the padding rows are left unwritten
    (torch.empty) no product reads them, so the quantized GEMM over the copy equals the one over a separate quantize."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (
        csa2_mxfp8_linear,
        mxfp8_row_scales,
        mxfp8_swizzled_scales,
    )

    want = torch.ops.trtllm.mxfp8_quantize(h.contiguous(), True)
    assert torch.equal(copy[0].view(torch.uint8), want[0].view(torch.uint8))
    if scales_exact:
        assert torch.equal(copy[1].view(torch.uint8), want[1].view(torch.uint8).reshape(-1))
    gen = torch.Generator(device=DEV).manual_seed(h.shape[0])
    w = (torch.randn(1792, 5120, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    s = mxfp8_row_scales(
        torch.randint(121, 127, (56, 160), generator=gen, device=DEV, dtype=torch.uint8),
        (1792, 5120),
    )
    alpha = torch.ones(1, device=DEV)
    a = csa2_mxfp8_linear(h, w, s, mxfp8_swizzled_scales(s), alpha, 1280, x_mxfp8=copy)
    b = csa2_mxfp8_linear(h, w, s, mxfp8_swizzled_scales(s), alpha, 1280)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@_SM10X
@pytest.mark.parametrize(
    "kind,n,post",
    [
        ("boundary", 24, True),
        ("boundary", 160, False),
        pytest.param("mega", MIN_ROWS, True, marks=_SM103),
        pytest.param("mega", 1300, True, marks=_SM103),
    ],
)
def test_mxfp8_copy_of_the_layer_input(kind, n, post):
    """With `mxfp8` the same launch also writes `h` as `mxfp8_quantize(h, True)` gives it (the dep attention boundary
    hands it to the quantized q_a | kv GEMM), and the other outputs do not change."""
    if kind == "boundary":
        op, args = hc_boundary, _boundary_args(n, 5120, post, hc_boundary.CELLS[0])
    else:
        op, args = hc_mega_boundary, _mega_args(n, 5120, hc_mega_boundary.CELLS[0])
    plain = op(*args)
    got = op(*args, mxfp8=True)
    assert len(plain) == 5 and len(got) == 6
    for a, b in zip(plain, got[:5]):
        assert torch.equal(a, b)
    _assert_mxfp8_copy(got[4], got[5], scales_exact=kind == "mega")


@_SM10X
def test_post_scale_and_row_ranges_are_refused():
    """The kernels hard-code the post multiplier 2 and serve fixed row ranges: another multiplier, or rows outside the
    range, would be computed with the wrong constant or not at all."""
    cell = hc_pre_mapping.CELLS[0]

    def refused(op, args, i, value, match):
        a = list(args)
        a[i] = value
        with pytest.raises(AssertionError, match=match):
            op.is_valid(*a)

    ok = _pre_mapping_args(6, 64, cell)
    hc_pre_mapping.is_valid(*ok)
    refused(hc_pre_mapping, ok, 11, 1.0, "post scale")

    ok = _boundary_args(6, 5120, True, cell)
    hc_boundary.is_valid(*ok)
    refused(hc_boundary, ok, 15, 1.0, "post scale")
    refused(hc_boundary, ok, 6, ok[6].double(), "prepare_weight")
    with pytest.raises(AssertionError, match="single-pass range"):
        hc_boundary.is_valid(*_boundary_args(1024, 5120, True, cell))

    ok = _post_collapse_args(6, 5120, True, cell)
    hc_post_collapse_norm.is_valid(*ok)
    with pytest.raises(AssertionError, match="split boundary's rows"):
        hc_post_collapse_norm.is_valid(*_post_collapse_args(4097, 5120, True, cell))
    with pytest.raises(AssertionError, match="go together"):
        hc_post_collapse_norm.is_valid(None, *ok[1:])


@_SM103
def test_mega_boundary_post_scale_and_row_range_are_refused():
    cell = hc_mega_boundary.CELLS[0]
    ok = _mega_args(MIN_ROWS, 5120, cell)
    hc_mega_boundary.is_valid(*ok)
    a = list(ok)
    a[14] = 1.0
    with pytest.raises(AssertionError, match="post scale"):
        hc_mega_boundary.is_valid(*a)
    with pytest.raises(AssertionError, match="range"):
        hc_mega_boundary.is_valid(*_mega_args(MIN_ROWS - 1, 5120, cell))
