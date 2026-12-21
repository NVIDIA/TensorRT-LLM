# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the MoE decode ops (``ops/moe/moe_decode.py``), each on its CELLS against its fp64 reference.

``dsv4_fused_router_sm12x_moe``: the router launch that also routes for the SM12x chain, then the
chain's persistent fc1 + fc2, against the fp64 routing and routed-expert references.

Inputs as the helpers below draw them (about half of the picks fall outside the rank's window and must contribute
nothing). Gates: the router's, on rows without a near-tie
(`clear_rows`): the picked expert sets are equal and the weights of the same experts agree within
1e-5 relative / 1e-6 absolute (the kernel's logits are fp32 sums of exact bf16 products, a few fp32 ulp from fp64, and
the softplus / sqrt / normalisation add a few more; a wrong pick, a missing scale or a lost bias is far outside); and
the chain's, relative L2 below 3e-2 -- the band the earlier sm_120 implementation's test measured for this chain and
reference (the reference keeps the fc1 output and activation in fp32, and fc2 adds each pick's bf16 row with
atomics). The workspace's counters are back at 0 after the launches.

Tail rows: an fc2 tile reads 32 q1 rows from its expert's first row on; the rows past the expert's last row must never
reach the output, whatever they hold: q1 is filled with NaN before each launch, so those rows give non-finite
accumulators (the reviewer's case: four tokens on local experts 0 and 1, expert 1's q1 and expert 0's down weights
large enough to overflow if they met; the exact output is 0).

Input checks: inputs the kernels would compute wrongly are refused before a launch (a strided counter of the router,
a hidden width the split gate | up launch does not cover with whole unrolled steps, strided scales).

``shared_decode_fp8_1x128``: this rank's shared-expert piece at 1..128 rows on three small Triton
launches, against the fp64 product of the dequantized weights and the quantized activations.

Weights as test_modeling_v2_shared_expert_fp8_1x128.py draws them (E4M3 codes of standard deviation 32 with per-row
1x128 power-of-two scales 2**[-12, -8), the 576-row piece zero-padded to 640), the activations bf16 of standard
deviation 2. The reference applies the kernel's own quantizations and roundings (1x128 E4M3 of x and of the bf16
activation, bf16 gate | up), so the two differ only in fp32 accumulation order: that moves a bf16 rounding of a gate /
up value by one ulp in rare elements, and through the activation's E4M3 step one term of a down-projection sum. Gate
(`assert_within_ulp`, derived, not yet measured on SM120): 8 bf16 ulp of the row's magnitude per element, 2 ulp of
relative RMS -- one ulp is the outputs' own rounding.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
    # before the target import, which loads the sm_120 native library
    pytest.skip("the sm_120 target's native router and MoE decode kernels", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget  # noqa: E402

try:
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.kernels.moe import (  # noqa: E501
        routed_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe import (  # noqa: E501
        moe_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.moe_decode import (  # noqa: E501
        dsv4_fused_router_sm12x_moe,
        routed_scratch,
        shared_counters,
        shared_decode_fp8_1x128,
    )
except NoTarget as error:  # an SM120 build without this target's library; a broken one still fails
    pytest.skip(str(error), allow_module_level=True)

_ROUTED = dsv4_fused_router_sm12x_moe
_SHARED = shared_decode_fp8_1x128


# ----------------------------------------------------------------------------------------------------------------------
# Inputs of the routed-expert test, in the layouts the target loads.
#
# * Routed experts: random packed E2M1 bytes with UE8M0 exponents in [120, 123), in `load_routed_experts`'s CUTLASS
#   layout (w3 rows then w1 rows, scales 128x4-swizzled per expert, int64 / int32 views). The window puts the FC1
#   outputs of unit-variance rows near a standard deviation of 4, so the SwiGLU limit of 10 clamps a few percent.
# * Router: bf16 weights of standard deviation 0.02 and fp32 biases of 0.01 (a trained router's scale), so the
#   logits of unit-variance rows sit near 1.4.
# * Near-ties: rows whose 6th and 7th biased fp64 scores lie within `TIE_GAP` may route differently on the kernel's
#   fp32 logits (a few fp32 ulp of error); the tests compare the other rows.

TIE_GAP = 1e-5
_EXP_LO, _EXP_HI = 120, 123


def experts(gen: torch.Generator, local: int, inter: int, hidden: int):
    """(w31 int64 [E, 2I, H/16], w31_sf int32 [E, 2I, H/128], w2 int64 [E, H, I/16], w2_sf int32 [E, H, I/128])."""

    def weights(rows, k):
        packed = torch.randint(
            0, 256, (local, rows, k // 2), dtype=torch.uint8, device=DEV, generator=gen
        )
        exps = torch.randint(
            _EXP_LO, _EXP_HI, (local, rows, k // 32), dtype=torch.uint8, device=DEV, generator=gen
        )
        swz = (
            torch.ops.trtllm.block_scale_interleave(exps.contiguous())
            .view(exps.shape)
            .view(torch.int32)
        )
        return packed.view(torch.int64), swz

    w31, w31_sf = weights(2 * inter, hidden)
    w2, w2_sf = weights(hidden, inter)
    return w31, w31_sf, w2, w2_sf


def router(gen: torch.Generator, num_experts: int, hidden: int):
    """(gate weight bf16 [E, H], selection bias fp32 [E])."""
    w = (torch.randn(num_experts, hidden, generator=gen, device=DEV) * 0.02).to(torch.bfloat16)
    bias = torch.randn(num_experts, generator=gen, device=DEV) * 0.01
    return w, bias


def clear_rows(
    x: torch.Tensor, gate_weight: torch.Tensor, bias: torch.Tensor, top_k: int
) -> torch.Tensor:
    """bool [n]: the rows whose top_k-th and (top_k + 1)-th biased fp64 scores are more than TIE_GAP apart."""
    scores = (
        torch.sqrt(torch.nn.functional.softplus(x.double() @ gate_weight.double().t()))
        + bias.double()
    )
    top = scores.topk(top_k + 1, dim=-1).values
    return (top[:, top_k - 1] - top[:, top_k]) > TIE_GAP


def same_picks(ids: torch.Tensor, ref_ids: torch.Tensor) -> torch.Tensor:
    """bool [n]: the rows that pick the same expert set."""
    return (ids.long().sort(-1).values == ref_ids.long().sort(-1).values).all(-1)


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


@pytest.mark.parametrize("cell", _ROUTED.CELLS, ids=[c.why[:44] for c in _ROUTED.CELLS])
def test_dsv4_fused_router_sm12x_moe_cells(cell, certifying):  # noqa: F811
    certifying(_ROUTED)
    s = cell.spec
    gen = gen_for(cell)
    n, k, local = s["n"], s["top_k"], s["local"]
    gw, gb = router(gen, s["experts"], s["hidden"])
    w31, w31_sf, w2, w2_sf = experts(gen, local, s["inter"], s["hidden"])
    x = torch.randn(n, s["hidden"], generator=gen, device=DEV).bfloat16()
    args = (x, gw, gb, s["scale"], w31, w31_sf, w2, w2_sf, s["limit"], s["slot_start"])
    ids, weights, y = _ROUTED(*args)
    rids, rweights, ref = _ROUTED.reference(*args)
    assert y.dtype == torch.bfloat16 and y.shape == (n, s["hidden"])
    clear = clear_rows(x, gw, gb, k)
    assert bool(clear.all()), "a row of the cell near-ties: draw another seed"
    assert bool(same_picks(ids, rids).all()), "different experts picked"
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    torch.testing.assert_close(
        weights.gather(1, order), rweights.gather(1, rorder), rtol=1e-5, atol=1e-6
    )
    assert rel_l2(y, ref) < 3e-2, rel_l2(y, ref)
    torch.cuda.synchronize()
    ws = routed_scratch(x.device)
    assert not bool(ws["router_counter"].any()), "the kernel resets its arrival words"
    assert not bool(ws["sync"].any()) and not bool(ws["split_counters"].any()), (
        "control words left set"
    )


def _proj(rows, k, gen, live_rows=None, live_cols=None):
    """E4M3 `[rows, k]` with per-row 1x128 fp32 scales `2**[-12, -8)`; rows / columns past `live_*` are zero."""
    w = (torch.randn(rows, k, generator=gen, device=DEV) * 32).clamp(-448, 448)
    if live_rows is not None:
        w[live_rows:] = 0
    if live_cols is not None:
        w[:, live_cols:] = 0
    exps = torch.randint(-12, -8, (rows, k // 128), generator=gen, device=DEV).float()
    return w.to(torch.float8_e4m3fn), torch.exp2(exps)


@pytest.mark.parametrize("cell", _SHARED.CELLS, ids=[c.why[:44] for c in _SHARED.CELLS])
def test_shared_decode_fp8_1x128_cells(cell, certifying):  # noqa: F811
    certifying(_SHARED)
    s = cell.spec
    gen = gen_for(cell)
    h, part, pp, n = s["hidden"], s["part"], s["part_p"], s["n"]
    gate, gs = _proj(pp, h, gen, live_rows=part)
    up, us = _proj(pp, h, gen, live_rows=part)
    w2, s2 = _proj(h, pp, gen, live_cols=part)
    w13, s13 = torch.cat([gate, up]), torch.cat([gs, us])
    x = (torch.randn(n, h, generator=gen, device=DEV) * 2).bfloat16()
    y = _SHARED(x, w13, s13, w2, s2, s["limit"])
    ref = _SHARED.reference(x, w13, s13, w2, s2, s["limit"])
    assert y.shape == ref.shape == (n, h) and y.dtype == torch.bfloat16
    assert_within_ulp(y, ref, element_ulp=8, rms_ulp=2)
    torch.cuda.synchronize()
    assert not bool(shared_counters(x.device).any()), "the kernel resets its tile counters"


def test_moe_decode_refuses_inputs_the_kernels_would_compute_wrongly(monkeypatch):
    # The router's counter must be dense: a strided view is refused before the launch.
    gen = torch.Generator(device=DEV).manual_seed(0)
    gw, gb = router(gen, 384, 5120)
    w31, w31_sf, w2r, w2r_sf = experts(gen, 192, 1152, 5120)
    scratch = routed_scratch(torch.device(DEV))
    strided = torch.zeros(6, dtype=torch.int32, device=DEV)[::2]
    monkeypatch.setattr(
        moe_decode, "routed_scratch", lambda d: {**scratch, "router_counter": strided}
    )
    x = torch.randn(1, 5120, generator=gen, device=DEV).bfloat16()
    with pytest.raises(RuntimeError, match="counter must be a contiguous"):
        _ROUTED(x, gw, gb, 1.5, w31, w31_sf, w2r, w2r_sf, 10.0, 0)
    # Shared expert at hidden 1536 (12 blocks of 128): 16 rows run unsplit in steps of 2 blocks (covered); 17 rows
    # split four ways in steps of 2 (3 blocks per split: the unrolled loop would read a block twice) are refused.
    w13, s13 = _proj(256, 1536, gen)
    w2, s2 = _proj(1536, 128, gen)
    for rows, ok in ((16, True), (17, False)):
        xs = torch.zeros(rows, 1536, dtype=torch.bfloat16, device=DEV)
        if ok:
            _SHARED.is_valid(xs, w13, s13, w2, s2, 10.0)
        else:
            with pytest.raises(AssertionError, match="no whole-tile launch"):
                _SHARED.is_valid(xs, w13, s13, w2, s2, 10.0)
    # A scale view with a column stride of 2 has the right shape but reads every other scale.
    wide = torch.cat([s13, s13], dim=1)[:, ::2]
    with pytest.raises(AssertionError):
        _SHARED.is_valid(
            torch.zeros(1, 1536, dtype=torch.bfloat16, device=DEV), w13, wide, w2, s2, 10.0
        )


def _mxfp4(rows, k, e, set_ones, exps_of):
    """MXFP4 experts [e, rows, k] in the stored layout: E2M1 1.0 at `set_ones` ((expert, row, col) list, written at
    col and col + 1 so either nibble order holds it), zero elsewhere; UE8M0 exponents `exps_of(exps)` (default 127)."""
    nib = torch.zeros(e, rows, k, dtype=torch.uint8, device=DEV)
    for ex, r, c in set_ones:
        nib[ex, r, c] = nib[ex, r, c + 1] = 2  # E2M1 1.0
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
    exps = torch.full((e, rows, k // 32), 127, dtype=torch.uint8, device=DEV)
    exps_of(exps)
    swz = (
        torch.ops.trtllm.block_scale_interleave(exps.contiguous())
        .view(exps.shape)
        .view(torch.int32)
    )
    return packed.view(torch.int64), swz


def test_routed_tail_rows_never_reach_the_output(monkeypatch):
    s = _ROUTED.CELLS[0].spec
    h, inter, local = s["hidden"], s["inter"], s["local"]
    gw = torch.zeros(s["experts"], h, dtype=torch.bfloat16, device=DEV)
    gb = torch.zeros(s["experts"], dtype=torch.float32, device=DEV)
    # every row picks local experts 0, 1 and four remote ones
    gb[[0, 1]] = 1.0
    gb[[200, 201, 202, 203]] = 0.5
    # expert 1: up and gate rows 32 j, 32 j + 1 read x's first columns, so its q1 is large at those columns
    rows = [r for j in range(10) for r in (32 * j, 32 * j + 1)]
    up_gate = [(1, r, 0) for r in rows] + [(1, inter + r, 0) for r in rows]
    w31, w31_sf = _mxfp4(2 * inter, h, local, up_gate, lambda ex: None)

    def down_exps(ex):
        for j in range(10):
            ex[0, 0, j] = 248 - j  # expert 0, output column 0, K block j: 2**(121 - j)

    w2, w2_sf = _mxfp4(h, inter, local, [(0, 0, 32 * j) for j in range(10)], down_exps)
    x = torch.zeros(4, h, dtype=torch.bfloat16, device=DEV)
    x[:, :2] = 8.0
    args = (x, gw, gb, s["scale"], w31, w31_sf, w2, w2_sf, s["limit"], 0)
    # q1 starts as NaN, so every row fc1 does not write (each expert's gap) is non-finite: the tail rows of a tile
    # give non-finite accumulators, which must not reach the output
    real_out_buffers = routed_decode.out_buffers

    def nan_q1(*a, **k):
        zeroed, q1, sf1, out = real_out_buffers(*a, **k)
        q1.view(torch.uint8).fill_(0x7F)  # E4M3 NaN
        return zeroed, q1, sf1, out

    monkeypatch.setattr(routed_decode, "out_buffers", nan_q1)
    for _ in range(3):
        _, _, y = _ROUTED(*args)
        torch.cuda.synchronize()
        assert bool(torch.isfinite(y).all()) and not bool(y.any()), "a tail row reached the output"
    _, _, ref = _ROUTED.reference(*args)
    assert not bool(ref.any())
