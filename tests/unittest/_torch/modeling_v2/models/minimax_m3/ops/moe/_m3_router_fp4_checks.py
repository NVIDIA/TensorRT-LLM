# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The NVFP4 half of the MiniMax-M3 fused router's output (``m3_router_tc`` / ``m3_router_gemv_fp4`` and the entries
that dispatch to them) against its reference, within the tolerances derived below: block scales exact except at an
E4M3 rounding midpoint, e2m1 codes exact except at an e2m1 rounding tie, and one e2m1 step at the block's scale where
the two scales are adjacent codes."""

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_gemv import (  # noqa: E501
    near_tie,
    nvfp4_quantize,
)


def codes(packed: torch.Tensor) -> torch.Tensor:
    """[M, K / 2] packed e2m1 bytes -> [M, K] 4-bit codes, low nibble first."""
    lo, hi = packed & 0xF, packed >> 4
    return torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)


#: e2m1 magnitude of each 3-bit code, and the larger of its gaps to the neighbouring magnitudes.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_GAP = (0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0, 2.0)

#: Relative distance from an E4M3 rounding midpoint inside which the kernel's and the reference's block scales may
#: round to adjacent codes (derivation at the use).
_SF_TIE_WINDOW = 2.0**-20


def _e2m1(codes: torch.Tensor) -> torch.Tensor:
    """Signed e2m1 values (fp64) of 4-bit codes."""
    mag = torch.tensor(_E2M1, dtype=torch.float64, device=codes.device)[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -mag, mag)


def _units(sf: torch.Tensor, blocks: torch.Size, sf_scale: float) -> torch.Tensor:
    """Each element's dequantization unit, its block's E4M3 scale / sf_scale, as [M, K] fp64."""
    scale = sf.view(torch.uint8).reshape(blocks).view(torch.float8_e4m3fn).double()
    return (scale / sf_scale).repeat_interleave(16, dim=1)


def _check_block_scales(
    x: torch.Tensor, sf_scale: float, sf: torch.Tensor, ref_sf: torch.Tensor
) -> torch.Tensor:
    """The E4M3 block scales against the reference's; returns the [M, K / 16] mask of blocks whose scales differ.

    Tolerance: exact, except at an E4M3 rounding midpoint, where the two may be adjacent codes. Both sides take the
    block's amax exactly (the max of BF16 magnitudes) and round sf_scale * amax / 6 once to E4M3; they differ only in
    how they form that fp32 value: the reference divides by 6 and multiplies (two correctly rounded steps, ~2^-23
    relative), the kernel multiplies by ``rcp.approx.ftz(6)`` (~2^-23) and by sf_scale (two more roundings), so the
    two fp32 values sit within ~2^-21 relative of the exact sf_scale * amax / 6 (computed here in fp64). Their E4M3
    roundings agree unless that exact value lies within 2^-20 (``_SF_TIE_WINDOW``) of an E4M3 midpoint, and there
    they are the two codes either side of it. A wrong amax, block or layout moves a scale by many codes.
    """
    m, k = x.shape
    got, want = (
        sf.view(torch.uint8).reshape(m, k // 16),
        ref_sf.view(torch.uint8).reshape(m, k // 16),
    )
    differ = got != want
    if bool(differ.any()):
        amax = x.double().view(m, k // 16, 16).abs().amax(-1)
        exact = (amax * sf_scale / 6.0).clamp(max=448.0)
        got_v = got.view(torch.float8_e4m3fn).double()
        want_v = want.view(torch.float8_e4m3fn).double()
        # Non-negative E4M3 bytes order as their values, so adjacent codes are adjacent bytes.
        adjacent = (got.int() - want.int()).abs() == 1
        at_midpoint = (exact - (got_v + want_v) / 2).abs() <= _SF_TIE_WINDOW * exact
        bad = differ & ~(adjacent & at_midpoint)
        assert not bool(bad.any()), (
            f"{int(bad.sum())} block scales differ away from an E4M3 midpoint"
        )
    return differ


def check_nvfp4(x: torch.Tensor, sf_scale: torch.Tensor, q, sf, ref_q, ref_sf) -> None:
    """The kernel's packed e2m1 ``q`` and E4M3 block scales ``sf`` against the reference's ``ref_q`` / ``ref_sf``."""
    gs = float(sf_scale)
    sf_differ = _check_block_scales(x, gs, sf, ref_sf)
    _, _, scaled = nvfp4_quantize(x, sf_scale.reshape(1))
    got, want = codes(q), codes(ref_q)
    other_scale = sf_differ.repeat_interleave(16, dim=1)
    # Tolerance (blocks whose scales agree): exact away from an e2m1 rounding tie, one code at a tie. Both sides
    # multiply x by the block's output scale sf_scale / sf (the kernel through two approximate reciprocals, ~2^-22
    # relative; ``near_tie``'s window is 2^-20) and round once to e2m1, so the codes differ only where that product is
    # within the window of an e2m1 midpoint, and then by one code.
    differ = (got != want) & ~other_scale
    assert not bool((differ & ~near_tie(scaled)).any()), (
        "e2m1 codes differ away from a rounding tie"
    )
    assert bool((((got & 7).int() - (want & 7).int()).abs()[differ] <= 1).all())
    if bool(sf_differ.any()):
        # Tolerance (blocks whose scales are adjacent E4M3 codes): one e2m1 step at the block's scale, dequantized.
        # Each side rounds x to nearest at its own scale, so each dequantized value is within half of its local e2m1
        # gap (in units of its scale / sf_scale) of x; the two scales differ by one E4M3 code (at most 2^-3
        # relative), so the two values differ by at most the larger local gap at the larger scale. A wrong sign or a
        # misplaced element is at least that far off.
        unit_got, unit_want = (_units(v, sf_differ.shape, gs) for v in (sf, ref_sf))
        gap = torch.tensor(_E2M1_GAP, dtype=torch.float64, device=x.device)
        step = gap[torch.maximum(got & 7, want & 7).long()] * torch.maximum(unit_got, unit_want)
        off = (_e2m1(got) * unit_got - _e2m1(want) * unit_want).abs()
        assert not bool((off > step)[other_scale].any()), (
            "dequantized values beyond one e2m1 step on a block whose scale is the adjacent code"
        )
