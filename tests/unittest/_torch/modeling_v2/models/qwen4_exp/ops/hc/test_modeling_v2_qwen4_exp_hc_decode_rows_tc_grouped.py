# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test: the rows pair past 16 rows (the target's `TEP_HC_ROWS32_ENV`): the two-group form
(`groups=2`, 18..32 even rows) and the one-launch two-tile form (`groups=1`, 17..32 rows).
Rows are independent in the two-group launches, so every output of the grouped site --
`hc_out`, `low`, the injection weights, `rstd`, `mixed` and the NVFP4 codes and block scales --
must be bitwise the one-group pair run on each half of the rows separately, for every site kind
the tep4 forward sends (combine + injection after a MoE block, MoE site with NVFP4, norm-only).
Plus: both forms within the float64 reference's band, CUDA-graph replay bitwise eager, and the
refusals (odd rows, more than 32 rows)."""

import importlib

import pytest
import torch

P = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc."
rows_mod = importlib.import_module(P + "qwen4_exp_hc_decode_rows_tc")
first_op = rows_mod.qwen4_exp_hc_decode_rows_first
mix_op = rows_mod.qwen4_exp_hc_decode_rows_mix

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the rows pair serves SM10x",
)

DEV = "cuda"
HIDDEN, C, RANK = 2560, 4, 320
WIDTH = HIDDEN * C
EPS = 1e-6


def _operands(rows, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    bf = torch.bfloat16

    def rnd(*s, scale=1.0):
        return (torch.randn(*s, generator=g, device=DEV) * scale).to(bf)

    return dict(
        first=rnd(384, WIDTH, scale=0.01).t(),
        up=rnd(WIDTH, RANK, scale=0.05).t(),
        norm=rnd(WIDTH, scale=0.1),
        hc=rnd(rows, WIDTH, scale=0.5),
        block=rnd(rows, HIDDEN, scale=0.5),
        shared=rnd(rows, HIDDEN, scale=0.5),
        gate=rnd(rows, 1),
        inject=(torch.rand(rows, C, generator=g, device=DEV) * 2).to(bf),
        gscale=torch.tensor([448.0 * 6 / 4.0], device=DEV),
    )


def _site(o, site, groups, lo=None, hi=None):
    """The site over rows [lo, hi): `(hc_out, low, inject_out, rstd, mixed, xq, xsf)`."""
    cut = lambda t: None if t is None else t[lo:hi]  # noqa: E731
    blk, inj = (None, None) if site == "norm" else (cut(o["block"]), cut(o["inject"]))
    kw = dict(shared=cut(o["shared"]), gate_logits=cut(o["gate"])) if site == "combine" else {}
    n_cols = RANK if site == "norm" else RANK + C
    gs = o["gscale"] if site == "inject" else None
    hc_in = cut(o["hc"]).clone()
    hc, low, inj_out, rstd = first_op(
        hc_in, blk, inj, o["norm"], o["first"], C, n_cols, EPS, **kw, groups=groups
    )
    mixed, xq, xsf = mix_op(low, rstd, o["up"], hc, o["norm"], C, gs)
    return hc, low, inj_out, rstd, mixed, xq, xsf


def _cat(a, b):
    return None if a is None else torch.cat([a, b])


@pytest.mark.parametrize("rows", [18, 20, 24, 28, 32])
@pytest.mark.parametrize("site", ["combine", "inject", "norm"])
def test_grouped_bitwise_vs_halves(rows, site) -> None:
    o = _operands(rows, 4000 + rows)
    got = _site(o, site, 2)
    h = rows // 2
    a = _site(o, site, 1, 0, h)
    b = _site(o, site, 1, h, rows)
    names = ("hc_out", "low", "inject_out", "rstd", "mixed", "xq", "xsf")
    for name, g, x, y in zip(names, got, a, b):
        if g is None:
            assert x is None and y is None, name
            continue
        if name == "xsf":
            # Linear block scales: a row's 160 scales after the previous row's.
            want = torch.cat([x.view(h, -1), y.view(rows - h, -1)]).reshape(-1)
        else:
            want = _cat(x, y)
        assert torch.equal(g.view(torch.uint8), want.view(torch.uint8)), f"{name} bitwise"


@pytest.mark.parametrize(
    "rows, groups", [(20, 2), (32, 2), (17, 1), (20, 1), (24, 1), (32, 1)]
)
def test_grouped_within_reference(rows, groups) -> None:
    """Both forms past 16 rows (`groups=2`; one launch of two m16 tiles, `groups=1`) inside the
    float64 composition's band."""
    o = _operands(rows, 5000 + rows)
    hc, low, inj_out, rstd, mixed, _, _ = _site(o, "combine", groups)
    kw = dict(shared=o["shared"], gate_logits=o["gate"])
    ref = first_op.reference(
        o["hc"], o["block"], o["inject"], o["norm"], o["first"], C, RANK + C, EPS, **kw
    )
    err = (hc.float() - ref[0].float()).abs().max() / ref[0].float().abs().max()
    assert err <= 2.0**-7, f"hc_out {err:.2e}"
    rel = (low.float() - ref[1].float()).abs().max() / ref[1].float().abs().max()
    assert rel <= 1e-2, f"low {rel:.2e}"
    m_ref = mix_op.reference(low, rstd, o["up"], hc, o["norm"], C)[0]
    rel = (mixed.float() - m_ref.float()).abs().max() / m_ref.float().abs().max()
    assert rel <= 1e-2, f"mixed {rel:.2e}"


def test_grouped_replay_matches_eager() -> None:
    o = _operands(32, 77)
    _site(o, "inject", 2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    hc_in = o["hc"].clone()
    with torch.cuda.graph(graph):
        hc, low, _, rstd = first_op(
            hc_in, o["block"], o["inject"], o["norm"], o["first"], C, RANK + C, EPS, groups=2
        )
        captured = mix_op(low, rstd, o["up"], hc, o["norm"], C, o["gscale"])
    fresh = _operands(32, 78)
    hc_in.copy_(fresh["hc"])
    o["block"].copy_(fresh["block"])
    graph.replay()
    torch.cuda.synchronize()
    o["hc"] = fresh["hc"]
    eager = _site(o, "inject", 2)
    assert torch.equal(captured[0], eager[4]) and torch.equal(hc, eager[0])
    assert torch.equal(captured[1], eager[5])


def test_grouped_refusals() -> None:
    o = _operands(21, 9)
    args = (o["hc"], o["block"], o["inject"], o["norm"], o["first"], C, RANK + C, EPS)
    with pytest.raises(AssertionError):
        first_op(*args, groups=2)
    o = _operands(34, 9)
    args = (o["hc"], o["block"], o["inject"], o["norm"], o["first"], C, RANK + C, EPS)
    with pytest.raises(AssertionError):
        first_op(*args, groups=2)
