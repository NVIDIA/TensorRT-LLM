# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the shared_expert_fp8_1x128 entry: this rank's shared-expert piece on the SM120 FP8 block-scale GEMMs
against the fp32 product over the dequantized weights and unquantized activations.

Weights are random E4M3 codes with random power-of-two per-row 1x128 scales (exact operands on both sides), laid out
as the target holds them: the 576-row piece zero-padded to 640 (each half of `w13`, and the columns of `w2`). The gate
is a relative RMS error of 6%: both activations are quantized to E4M3 per 1x128 block with a rounded-up power-of-two
scale (3 mantissa bits), which the reference keeps exact -- the family's SM100 shared-expert entries take the same two
quantizations and measured 4.2-4.4% under the same gate; not yet measured on SM120.

`load_shared_expert` is checked separately: with checkpoint scales that agree across each 128-column group, the
requantization is exact, so the four ranks' pieces decode to the checkpoint's own slices bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.moe_weights import (  # noqa: E501
    load_shared_expert,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.shared_expert_fp8_1x128 import (  # noqa: E501
    packed_row_scales,
    row_scales,
    shared_expert_fp8_1x128,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's entry (SM120 FP8 block-scale GEMM)",
)
E4M3 = torch.float8_e4m3fn


def _rel(y, ref):
    return (
        (y.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()
    ).item()


def _proj(rows, k, gen, live_rows=None, live_cols=None):
    """E4M3 `[rows, k]` (codes of standard deviation 32) with per-row 1x128 scales `2**[-12, -8)`, so the FC1 outputs
    of the cells' inputs sit near a standard deviation of 4 and the SwiGLU limit of 10 clamps a few percent of them;
    rows / columns past `live_*` are zero."""
    w = (torch.randn(rows, k, generator=gen, device=DEV) * 32).clamp(-448, 448)
    if live_rows is not None:
        w[live_rows:] = 0
    if live_cols is not None:
        w[:, live_cols:] = 0
    exps = torch.randint(-12, -8, (rows, k // 128), generator=gen, device=DEV).float()
    return w.to(E4M3), packed_row_scales(torch.exp2(exps))


@pytest.mark.parametrize(
    "cell", shared_expert_fp8_1x128.CELLS, ids=[c.why[:44] for c in shared_expert_fp8_1x128.CELLS]
)
def test_shared_expert_fp8_1x128_cells(cell, certifying):  # noqa: F811
    certifying(shared_expert_fp8_1x128)
    s = cell.spec
    gen = gen_for(cell)
    h, part, pp, n, lim = s["hidden"], s["part"], s["part_p"], s["n"], s["limit"]
    gate, gsf = _proj(pp, h, gen, live_rows=part)
    up, usf = _proj(pp, h, gen, live_rows=part)
    w13 = torch.cat([gate, up])
    sf13 = packed_row_scales(torch.cat([row_scales(gsf, h), row_scales(usf, h)]))
    w2, sf2 = _proj(h, pp, gen, live_cols=part)
    x = (torch.randn(n, h, generator=gen, device=DEV) * 2).bfloat16()
    y = shared_expert_fp8_1x128(x, w13, sf13, w2, sf2, lim)
    ref = shared_expert_fp8_1x128.reference(x, w13, sf13, w2, sf2, lim)
    assert y.shape == ref.shape == (n, h) and y.dtype == torch.bfloat16
    assert _rel(y, ref) < 0.06, _rel(y, ref)


def test_loaded_pieces_decode_to_the_checkpoint_slices():
    """Four ranks' pieces of a block-32 E4M3 shared expert (intermediate 384: pieces of 96, padded to 128)."""
    gen = torch.Generator(device=DEV).manual_seed(5)
    hidden, inter, tp = 512, 384, 4
    part, pp = inter // tp, 128
    ckpt, dense = {}, {}
    for w, (rows, cols) in {
        "w1": (inter, hidden),
        "w3": (inter, hidden),
        "w2": (hidden, inter),
    }.items():
        q = (torch.randn(rows, cols, generator=gen, device=DEV) * 32).clamp(-448, 448).to(E4M3)
        # exponents that agree over every 128-column group the requantization forms, so it is exact: one per 128
        # columns of w1 / w3 (their groups are the checkpoint's own), one per 32-row block of w2 (its pieces start
        # every 96 columns, across the checkpoint's 128-column groups)
        groups = cols // 128 if w != "w2" else 1
        e = torch.randint(
            118, 124, (rows // 32, groups), generator=gen, device=DEV, dtype=torch.uint8
        )
        e = e.repeat_interleave(cols // 32 // groups, dim=1)
        # Exercise both raw exponent bytes and typed UE8M0 in the real target loader.
        dtype = torch.float8_e8m0fnu if w == "w3" else torch.uint8
        ckpt[f"{w}.weight"], ckpt[f"{w}.scale"] = q.cpu(), e.cpu().view(dtype)
        s = torch.exp2(e.float() - 127.0).repeat_interleave(32, 0).repeat_interleave(32, 1)
        dense[w] = q.float() * s
    for rank in range(tp):
        se = SimpleNamespace(
            part=part, part_p=pp,
            w13=torch.empty(2 * pp, hidden, dtype=E4M3, device=DEV),
            w13_s=torch.empty(2 * pp, hidden // 128, device=DEV),
            w2=torch.empty(hidden, pp, dtype=E4M3, device=DEV),
            w2_s=torch.empty(hidden, pp // 128, device=DEV),
        )  # fmt: skip
        load_shared_expert(se, ckpt, "", DEV, tp, rank)
        got13 = se.w13.float() * se.w13_s.repeat_interleave(128, 1)
        got2 = se.w2.float() * se.w2_s.repeat_interleave(128, 1)
        sl = slice(rank * part, (rank + 1) * part)
        assert torch.equal(got13[:part], dense["w1"][sl]) and torch.equal(
            got13[pp : pp + part], dense["w3"][sl]
        )
        assert torch.equal(got2[:, :part], dense["w2"][:, sl])
        assert (
            not got13[part:pp].any() and not got13[pp + part :].any() and not got2[:, part:].any()
        )
