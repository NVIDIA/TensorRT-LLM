# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NATIVE_ADD_RMSNORM (family ``minimax_m3/ops/add_rmsnorm``) on sm_107: each form of
``trtllm::minimax_m31_add_rmsnorm`` against the served kernel (input, residual, MXFP8 rows, swizzled scales with the
zeroed padding rows, replicas): the CuTe DSL ``add_rmsnorm_mxfp8`` / ``add_rmsnorm_replicated`` (2 and 3 copies) /
``add_rmsnorm_replicated_mxfp8`` and FlashInfer's ``fused_add_rmsnorm`` (plain, also through the catalog op), at row
counts on both sides of a launch-shape boundary and of a 128-row scale tile, with zero, huge, tiny and signed-zero
rows and weights.

Tolerances. bf16 outputs (the residual sum, the normed rows, their replicas): atol=0, rtol=2**-7 (one bf16 ulp of the
value): both kernels round x + r once to bf16, and both sum the 6144 squares in fp32 in their own order (relative
6144 * 2**-24 < 2**-11), so rsqrt and the normed fp32 value differ by far less than a bf16 ulp and its rounding moves
by at most one ulp. MXFP8 rows: the UE8M0 scale byte within one code (a normed value one ulp apart can carry a block's
amax across a power of two), the E4M3 data within one code in units of the reference's block scale (atol=2**-9,
rtol=2**-3), the padding rows' scale bytes exact (zero)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import add_rmsnorm as native
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the native add + RMSNorm op runs on sm_107 (Rubin) only",
)

H, EPS = 6144, 1e-6
ROWS = (1, 93, 130)
PLAIN_ROWS = (1, 93, 107, 130)
FORMS = {"mxfp8": (True, 0), "rep2": (False, 2), "rep3": (False, 3), "rep2_mxfp8": (True, 2)}


def _cute():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe import (
        add_rmsnorm_mxfp8 as cute,  # noqa: E501
    )

    return cute


def _scale_bytes(m):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.mxfp8_rows import (
        scale_bytes,
    )

    return scale_bytes(m, H)


def _rows(m, gen):
    x = torch.randn(m, H, device="cuda", generator=gen) * 1.5
    r = torch.randn(m, H, device="cuda", generator=gen) * 3.0
    if m > 3:
        x[1].zero_()
        r[1].zero_()
        x[2] *= 1e4
        r[3] *= 1e-30
        x[3] *= 1e-30
        x[0, ::97] = 0.0
        r[0, 5::101] = -0.0
    return x.to(torch.bfloat16), r.to(torch.bfloat16)


def _weight(gen):
    w = torch.randn(H, device="cuda", generator=gen) * 0.3 + 1.0
    w[32:64] = 0.0
    w[100] = -0.0
    w[200:208] = 300.0
    return w.to(torch.bfloat16)


def _bufs(m, form):
    mx, n = FORMS[form]
    q = torch.zeros(m, H, dtype=torch.float8_e4m3fn, device="cuda") if mx else None
    sf = torch.full((_scale_bytes(m) + 64,), 0xA5, dtype=torch.uint8, device="cuda") if mx else None
    rep = torch.zeros(m, n * H, dtype=torch.bfloat16, device="cuda") if n else None
    return q, sf, rep


def _run(mod, form, x, r, w, q, sf, rep, pdl):
    if form == "mxfp8":
        mod.add_rmsnorm_mxfp8(x, r, w, EPS, q, sf, enable_pdl=pdl)
    elif form in ("rep2", "rep3"):
        mod.add_rmsnorm_replicated(x, r, w, EPS, rep, enable_pdl=pdl)
    else:
        mod.add_rmsnorm_replicated_mxfp8(x, r, w, EPS, rep, q, sf, enable_pdl=pdl)


def _assert_bf16(got, want, name):
    """Tolerance: one bf16 ulp of the value (module docstring)."""
    assert (got is None) == (want is None), name
    if got is not None:
        assert_close_to_reference(got, want, atol=0.0, rtol=2.0**-7, what=name)


def _sf_index(m):
    """[m, H / 32] positions of each row's scale bytes in the 128x4-swizzled layout."""
    nb = H // 32
    nbp = (nb + 3) // 4 * 4
    r = torch.arange(m, device="cuda").view(-1, 1)
    c = torch.arange(nb, device="cuda").view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nbp)
    )


def _assert_mxfp8(q, sf, want_q, want_sf, m):
    """Tolerances in the module docstring: scale bytes within one UE8M0 code, data within one E4M3 code in units of the
    reference's block scale, every other scale byte (padding rows, the buffer's tail) exact."""
    idx = _sf_index(m)
    live = torch.zeros(sf.numel(), dtype=torch.bool, device="cuda")
    live[idx.reshape(-1)] = True
    assert torch.equal(sf[~live], want_sf[~live]), "scale padding"
    code, want_code = sf[idx].long(), want_sf[idx].long()
    assert_close_to_reference(code, want_code, atol=1, rtol=0, what="UE8M0 scale codes")
    shift = torch.exp2((code - want_code).double()).repeat_interleave(32, 1)
    got = (q.float().double() * shift).float()
    assert_close_to_reference(got, want_q.float(), atol=2.0**-9, rtol=2.0**-3, what="E4M3 data")


def _assert_outputs(want, got, rows):
    wx, wr, wq, wsf, wrep = want
    gx, gr, gq, gsf, grep = got
    _assert_bf16(gx, wx, "input")
    _assert_bf16(gr, wr, "residual")
    _assert_bf16(grep, wrep, "replicas")
    assert (gq is None) == (wq is None)
    if gq is not None:
        _assert_mxfp8(gq, gsf, wq, wsf, rows)


@pytest.mark.parametrize("form, pdl", [(form, True) for form in FORMS])
@pytest.mark.parametrize("rows", ROWS)
def test_each_form_writes_the_served_kernels_bytes(form, rows, pdl):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    w = _weight(gen)
    x, r = _rows(rows, gen)
    assert native.takes(x, r, w)
    outs = []
    for mod in (_cute(), native):
        xx, rr = x.clone(), r.clone()
        q, sf, rep = _bufs(rows, form)
        _run(mod, form, xx, rr, w, q, sf, rep, pdl)
        outs.append((xx, rr, q, sf, rep))
    _assert_outputs(outs[0], outs[1], rows)


@pytest.mark.parametrize("rows", PLAIN_ROWS)
def test_the_plain_form_matches_flashinfer(rows):
    gen = torch.Generator(device="cuda").manual_seed(500 + rows)
    w = _weight(gen)
    x, r = _rows(rows, gen)
    want_x, want_r = x.clone(), r.clone()
    torch.ops.trtllm.flashinfer_fused_add_rmsnorm(want_x, want_r, w, EPS)
    got_x, got_r = x.clone(), r.clone()
    assert native.fused_add_rmsnorm(got_x, got_r, w, EPS)
    _assert_bf16(got_x, want_x, "normed")
    _assert_bf16(got_r, want_r, "residual")
    cat_x, cat_r = x.clone(), r.clone()
    flashinfer_fused_add_rmsnorm(cat_x, cat_r, w, EPS)  # the catalog op routes 6144-wide rows here
    _assert_bf16(cat_x, want_x, "catalog normed")
    _assert_bf16(cat_r, want_r, "catalog residual")
