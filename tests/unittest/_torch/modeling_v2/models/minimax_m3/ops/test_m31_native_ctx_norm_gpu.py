# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp2ctx sequence-parallel boundary's norm ops, held to their reference, the CTXNORMQ base op composition, within
the tolerances derived at ``_assert_like_base_op``:

* minimax_m31_ctx_residual_rmsnorm_mxfp8_f32 = the base op with write_norm=True, plus norm_out.float();
* minimax_m31_tp2ctx_peer_add_normq_out = the peer add (bf16 sum of the local and peer rows) followed by the base op,
  every output in place. The "peer" rows are a second buffer on the same GPU, so one device suffices.

(Family native ops, run by the MiniMax-M3.1-Flash tp2ctx and tp2 targets, the _f32 form also by dep2ctx; moved
here from the tp2ctx test directory.)
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="SM107 (Rubin) only"
)

HIDDEN = 6144
EPS = 1e-6
ROWS = (1, 129, 1000)


def _inputs(rows, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    inter = (torch.randn(rows, HIDDEN, device="cuda", generator=g) * scale).bfloat16()
    residual = (torch.randn(rows, HIDDEN, device="cuda", generator=g) * scale).bfloat16()
    weight = (1 + 0.3 * torch.randn(HIDDEN, device="cuda", generator=g)).bfloat16()
    weight[::97] = -weight[::97]  # negative gamma: zero rows give -0 bytes
    return inter, residual, weight


def _mx_index(rows: int, nb: int) -> torch.Tensor:
    """Flat positions of the [rows, nb] blocks in the 128x4-swizzled UE8M0 layout (nb a multiple of 4)."""
    r = torch.arange(rows, device="cuda").view(-1, 1)
    c = torch.arange(nb, device="cuda").view(1, -1)
    return (
        (c % 4) + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (r // 128) * (128 * nb)
    )


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Values of packed E2M1 bytes [rows, H / 2] -> [rows, H] (both sides unpack alike)."""
    b = packed.view(torch.uint8).long()
    codes = torch.stack([b & 0xF, b >> 4], dim=-1).flatten(-2)
    vals = _E2M1.to(packed.device)[codes & 7]
    return torch.where(codes >= 8, -vals, vals)


def _assert_like_base_op(
    name: str, got: torch.Tensor, want: torch.Tensor, rows: int, scales=None
) -> None:
    """Hold one output to the base op's.

    The two run the same steps from the same bf16 inputs: an fp32 sum of squares over H=6144 positive terms (any
    order is within relative 6144 * 2**-24 < 2**-11 of the other), rsqrt and the weight product in fp32, one bf16
    rounding of the norm; the quantized outputs then quantize that bf16 norm. So:
    - inter: exact; it is the bf16 rounding of the fp32 sum of two bf16 values on both sides (the op's documented
      sequence), one correctly rounded add of the same operands each time;
    - norm: atol=0, rtol=2**-7 (one bf16 ulp from the fp32 differences above);
    - MXFP8 q / sf: the scale code (UE8M0 of the block amax / 448, rounded up) within one, from a one-ulp amax;
      values in units of the reference's block scale within one E4M3 code (rtol 2**-3; atol 2**-8, the subnormal
      step 2**-9 doubled for a scale one code higher);
    - NVFP4 values / scales: the E4M3 block scale (amax / 6 at the global scale) within one E4M3 code (rtol 2**-3,
      atol 2**-9), the E2M1 values in units of the reference's block scale within one E2M1 step (atol 0.5 below 2,
      rtol 0.5 above: the grid {0, .5, 1, 1.5, 2, 3, 4, 6}) plus the scale's code (2**-3 of the value).
    A wrong row, a dropped residual or weight, or a wrong layout is many ulps / codes off."""
    if name == "inter":
        assert torch.equal(got, want), name
    elif name == "norm":
        assert_close_to_reference(got, want, atol=0.0, rtol=2**-7, what=name)
    elif name == "q":
        sf, rsf = scales
        idx = _mx_index(rows, HIDDEN // 32)
        e, re = (
            sf.view(torch.uint8).flatten()[idx].float(),
            rsf.view(torch.uint8).flatten()[idx].float(),
        )
        assert_close_to_reference(e, re, atol=1.0, rtol=0.0, what="sf code")
        v = got.float().view(rows, -1, 32) * torch.exp2(e - re).unsqueeze(-1)
        assert_close_to_reference(
            v, want.float().view(rows, -1, 32), atol=2**-8, rtol=2**-3, what=name
        )
    elif name == "fp4":
        sf, rsf = (t.view(torch.float8_e4m3fn).view(rows, HIDDEN // 16).float() for t in scales)
        assert_close_to_reference(sf, rsf, atol=2**-9, rtol=2**-3, what="fp4 sf")
        ratio = torch.where(rsf > 0, sf / rsf.clamp_min(2**-9), torch.ones_like(sf))
        v = _e2m1(got).view(rows, -1, 16) * ratio.unsqueeze(-1)
        assert_close_to_reference(
            v, _e2m1(want).view(rows, -1, 16), atol=0.5, rtol=0.5 + 2**-3, what=name
        )


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("fp4", [False, True])
def test_f32_op_is_base_op_plus_exact_widen(rows, fp4):
    inter, residual, weight = _inputs(rows, 11 * rows + fp4)
    inter[0].zero_()
    residual[0].zero_()
    gs = torch.tensor([0.37], device="cuda") if fp4 else None
    ref_inter = inter.clone()
    ref = family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8(
        ref_inter, residual, weight, EPS, True, gs
    )
    got = family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8_f32(inter, residual, weight, EPS, gs)
    torch.cuda.synchronize()
    # Tolerances: derived at _assert_like_base_op.
    _assert_like_base_op("inter", inter, ref_inter, rows)
    _assert_like_base_op("norm", got[0], ref[0], rows)
    _assert_like_base_op("q", got[1], ref[1], rows, (got[2], ref[2]))
    if fp4:
        _assert_like_base_op("fp4", got[3], ref[3], rows, (got[4], ref[4]))
    # Tolerance: exact; the fp32 norm is the op's own bf16 norm widened (no arithmetic).
    assert torch.equal(got[5], got[0].float())


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("variant", ["no_norm", "norm_fp4", "norm_fp4_f32"])
@pytest.mark.parametrize("ctas_per_sm", [2])
def test_sp_addnorm_is_peer_add_then_base_op(rows, variant, ctas_per_sm):
    local, residual, weight = _inputs(rows, 7 * rows + len(variant))
    peer, _, _ = _inputs(rows, 13 * rows + 1)
    local[0].zero_()
    peer[0].zero_()
    residual[0].zero_()
    write_norm = variant != "no_norm"
    fp4 = "fp4" in variant
    f32 = "f32" in variant
    gs = torch.tensor([0.61], device="cuda") if fp4 else None

    ref_inter = (local.float() + peer.float()).bfloat16()  # the peer add's rounding
    ref = family_ops().minimax_m31_ctx_residual_rmsnorm_mxfp8(
        ref_inter, residual, weight, EPS, write_norm, gs
    )

    inter_out = torch.empty_like(local)
    norm = torch.empty_like(local) if write_norm else None
    q = torch.empty(rows, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty((rows + 127) // 128 * 128 * (HIDDEN // 32), dtype=torch.uint8, device="cuda")
    f4 = torch.empty(rows, HIDDEN // 2, dtype=torch.uint8, device="cuda") if fp4 else None
    f4sf = torch.empty(rows * (HIDDEN // 16), dtype=torch.uint8, device="cuda") if fp4 else None
    f32_out = torch.empty(rows, HIDDEN, dtype=torch.float32, device="cuda") if f32 else None
    family_ops().minimax_m31_tp2ctx_peer_add_normq_out(
        local.data_ptr(),
        peer.data_ptr(),
        inter_out,
        residual,
        weight,
        EPS,
        norm,
        q,
        sf,
        f4,
        f4sf,
        gs,
        f32_out,
        ctas_per_sm,
        False,
    )
    torch.cuda.synchronize()
    # Tolerances: derived at _assert_like_base_op.
    _assert_like_base_op("inter", inter_out, ref_inter, rows)
    if write_norm:
        _assert_like_base_op("norm", norm, ref[0], rows)
    _assert_like_base_op("q", q, ref[1], rows, (sf, ref[2]))
    if fp4:
        _assert_like_base_op("fp4", f4, ref[3], rows, (f4sf, ref[4]))
    if f32:
        # Tolerance: exact; the fp32 norm is the op's own bf16 norm widened (no arithmetic).
        assert torch.equal(f32_out, norm.float())
