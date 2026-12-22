# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 ModelCore's resident top-p renorm (`ops/sampling/m31_topp_det`,
`minimax_m31_tp4_topp_renorm_resident`) against FlashInfer's `top_p_renorm_probs(is_deterministic=True)`, bit for bit,
on one sm_103 GPU: every cell of the op, LM-like, flat, peaked, tied and uniform rows (the last two take the global
radix passes), top_p 1, 0.95, 0.5 and mixed per row; the sampler override's two-request rows (9 to 16) run it; a
workspace shared across launches of different row counts and CTA counts stays exact."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the sampler kernels run on sm_103",
)

VOCAB = 200064
KINDS = ("lm", "flat", "peaked", "ties", "uniform", "fewhot")
TOP_P = ("1.0", "0.95", "0.5", "mixed")


@pytest.fixture(scope="module")
def topp():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.sampling import (  # noqa: E501
            m31_topp_det,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    pytest.importorskip("flashinfer.sampling")
    m31_topp_det.prebuild()
    return m31_topp_det


def _probs(kind, rows, d, seed, temperature=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "lm":  # a few dominant tokens over a long Gaussian tail
        logits = torch.randn(rows, d, generator=g, device="cuda") * 2.5
        idx = torch.randint(0, d, (rows, 16), generator=g, device="cuda")
        logits.scatter_(1, idx, 10 + 4 * torch.rand(rows, 16, generator=g, device="cuda"))
    elif kind == "flat":
        logits = torch.randn(rows, d, generator=g, device="cuda")
    elif kind == "peaked":
        logits = torch.randn(rows, d, generator=g, device="cuda") * 2
        idx = torch.randint(0, d, (rows, 4), generator=g, device="cuda")
        logits.scatter_(1, idx, 20.0)
    elif kind == "ties":  # many exactly equal values in every bucket
        logits = torch.round(torch.randn(rows, d, generator=g, device="cuda") * 2) / 2
    elif kind == "uniform":  # one pass-0 bucket holds the row
        logits = torch.zeros(rows, d, device="cuda")
    elif kind == "fewhot":
        logits = torch.full((rows, d), -30.0, device="cuda")
        idx = torch.randint(0, d, (rows, 3), generator=g, device="cuda")
        logits.scatter_(1, idx, torch.rand(rows, 3, generator=g, device="cuda") * 3)
    else:
        raise ValueError(kind)
    return torch.softmax(logits / temperature, -1).contiguous()


def _top_p(mode, rows, seed):
    if mode == "mixed":
        g = torch.Generator(device="cuda").manual_seed(seed + 7)
        p = 0.05 + 0.95 * torch.rand(rows, generator=g, device="cuda")
        p[::3] = 1.0
        return p.contiguous()
    return torch.full((rows,), float(mode), device="cuda")


def _same(a, b, what):
    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), f"{what}: fp32 bits differ"


@pytest.mark.parametrize("mode", TOP_P)
@pytest.mark.parametrize("kind", KINDS)
def test_resident_equals_flashinfer_det(topp, kind, mode):
    """Every cell of the op, at temperatures 1 and 0.7, twice (the second launch reuses the workspace)."""
    op = topp.m31_topp_det_resident
    for cell in op.CELLS:
        rows, d = cell.spec["rows"], cell.spec["d"]
        ctas = topp.resident_ctas_per_row(rows, d, torch.device("cuda"))
        assert ctas in (8, 16), f"the resident grid does not fit this device at {rows} rows"
        for seed, temperature in ((rows * 31 + 1, 1.0), (rows * 31 + 2, 0.7)):
            probs = _probs(kind, rows, d, seed, temperature)
            top_p = _top_p(mode, rows, seed)
            want = op.reference(probs, top_p)
            got = op(probs, top_p, topp.resident_workspace(), ctas)
            assert got is not None
            what = f"{rows} rows, {kind}, top_p {mode}, T {temperature}"
            _same(got, want, what)
            _same(op(probs, top_p, topp.resident_workspace(), ctas), want, f"{what}, second launch")


@pytest.mark.parametrize("rows", [9, 12, 14, 16])
def test_override_runs_resident_for_two_requests(topp, rows):
    """The sampler override's 9 to 16 rows are FlashInfer's det renorm (top_p 1 rows included) and run the resident
    kernel; the CTA count is the one the override picks (16 at 9 rows, 8 above)."""
    probs = _probs("lm", rows, VOCAB, rows)
    top_p = _top_p("mixed", rows, rows)
    want = topp.m31_topp_det_resident.reference(probs, top_p)
    _same(topp.top_p_renorm_det(probs, top_p), want, f"override at {rows} rows")
    resident = topp._renorm_resident(probs, top_p)
    assert resident is not None, f"the override would not run the resident kernel at {rows} rows"
    _same(resident, want, f"resident at {rows} rows")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    expect = 16 if 16 * rows <= sms else (8 if 8 * rows <= sms else 0)
    assert topp.resident_ctas_per_row(rows, VOCAB, torch.device("cuda")) == expect


def test_workspace_reuse_across_shapes(topp):
    """One workspace, launches alternating row counts (16 and 8 CTAs per row) and list / global radix passes: every
    launch stays exact (the grow-only barriers, the parity of pass 0's histograms and the deferred clears)."""
    op = topp.m31_topp_det_resident
    ws = topp.resident_workspace()
    for step, (rows, kind, mode) in enumerate(
        [
            (9, "lm", "1.0"),
            (16, "uniform", "0.95"),
            (14, "ties", "mixed"),
            (9, "uniform", "0.5"),
            (16, "lm", "0.95"),
            (16, "lm", "1.0"),
            (10, "flat", "mixed"),
            (9, "lm", "0.5"),
        ]
    ):
        probs = _probs(kind, rows, VOCAB, 500 + step)
        top_p = _top_p(mode, rows, 500 + step)
        ctas = topp.resident_ctas_per_row(rows, VOCAB, torch.device("cuda"))
        _same(
            op(probs, top_p, ws, ctas),
            op.reference(probs, top_p),
            f"step {step}: {rows} {kind} {mode}",
        )


def test_declines_outside_its_contract(topp):
    """A width not divisible by 4 and a top_p of the wrong dtype keep the caller's other kernel."""
    op = topp.m31_topp_det_resident
    ws = topp.resident_workspace()
    probs = _probs("lm", 16, VOCAB, 3)
    top_p = _top_p("0.95", 16, 3)
    assert op(probs[:, :-2].contiguous(), top_p, ws, 8) is None
    assert op(probs, top_p.double(), ws, 8) is None
    assert topp.resident_ctas_per_row(16, VOCAB - 2, torch.device("cuda")) == 0
