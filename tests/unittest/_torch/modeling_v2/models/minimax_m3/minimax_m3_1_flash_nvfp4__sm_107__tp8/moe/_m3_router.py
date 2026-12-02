# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared operands and gates of the router entry's tests (m3_router_tc)."""

import zlib

import torch

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.moe.m3_router_tc import (  # noqa: E501
    fp32_logits,
    near_tie,
    nvfp4_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.moe.m3_router_tc import (  # noqa: E501
    m3_router_tc as tc,
)

__all__ = [
    "SF_SCALE",
    "_build",
    "_compare_fp4",
    "_compare_logits",
    "_seed",
    "fp32_logits",
    "tc",
]

#: The experts' NVFP4 input scale the tc cells use: 448 * 6 / 8, block scales well inside E4M3.
SF_SCALE = 336.0


def _build(m: int, e: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, k, generator=g, device="cuda") * 2.0).to(torch.bfloat16)
    w = torch.randn(e, k, generator=g, device="cuda") * 0.02
    return x, w


def _seed(cell) -> int:
    return zlib.crc32(cell.why.encode()) % 2**31


def _compare_logits(out: torch.Tensor, ref: torch.Tensor) -> None:
    """fp32 logits that differ from a true fp32 product only in summation order.

    Over K = 6144 products a reordered fp32 sum moves by a few ulps of the sum of magnitudes, which near
    cancellation is ~sqrt(K) times the row's largest logit's ulp at most. Gated in fp32 ulps of each row's largest
    logit: 64 element-wise, 8 in relative RMS. Measured on GB300: GEMV 1.6 / 1.4 ulp, tensor-core router 3.8 / 2.0
    ulp at 2..48 tokens; the tensor-core logits against a true fp32 product (the TF32 rounding the band must see)
    sit at 2200+ / 1700 ulp.
    """
    assert out.dtype == ref.dtype == torch.float32 and out.shape == ref.shape
    assert_within_ulp(out, ref, element_ulp=64.0, rms_ulp=8.0)


def _codes(packed: torch.Tensor) -> torch.Tensor:
    """[M, K / 2] packed e2m1 bytes -> [M, K] 4-bit codes, low nibble first."""
    lo, hi = packed & 0xF, packed >> 4
    return torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _compare_fp4(
    q: torch.Tensor, sf: torch.Tensor, x: torch.Tensor, sf_scale: torch.Tensor
) -> None:
    """Block scales within one E4M3 code; where a block's scale is the reference's, its codes are the reference's
    except within ``TIE_WINDOW`` of an e2m1 midpoint, where the kernel's approximate reciprocals choose the side (and
    then only by one code); where it is one code off, the block's values within one e2m1 step of the reference's."""
    ref_q, ref_sf, scaled = nvfp4_quantize(x, sf_scale)
    assert q.dtype == torch.uint8 and q.shape == ref_q.shape
    s_got = sf.view(torch.float8_e4m3fn).float().view(q.shape[0], -1)
    s_want = ref_sf.view(torch.float8_e4m3fn).float().view(q.shape[0], -1)
    # Tolerance (block scales): atol=0, rtol=2**-3 (one E4M3 code): each is e4m3(sf_scale * amax / 6) of an exact
    # amax; the kernel's fp32 product and approximate division differ from torch's in the last fp32 bits, which
    # moves the E4M3 rounding by at most one code, and only for a product within ~2**-22 of a midpoint.
    torch.testing.assert_close(
        s_got, s_want, atol=0.0, rtol=2**-3, msg=lambda e: f"block scales: {e}"
    )
    got, want = _codes(q), _codes(ref_q)
    same_scale = (s_got == s_want).repeat_interleave(16, dim=1)
    # Tolerance (codes in equal-scale blocks): exact away from a rounding tie, one code within TIE_WINDOW of one.
    differ = (got != want) & same_scale
    assert not bool((differ & ~near_tie(scaled)).any()), (
        f"{(differ & ~near_tie(scaled)).sum().item()} e2m1 codes differ away from a rounding tie"
    )
    magnitude = ((got & 7).int() - (want & 7).int()).abs()
    assert bool((magnitude[differ] <= 1).all()), "a tie resolved more than one code away"
    # A code that moves across a tie keeps its sign; only a zero magnitude may carry either sign.
    same_sign = ((got >> 3) == (want >> 3)) | (((got & 7) == 0) & ((want & 7) == 0))
    assert bool(same_sign[differ].all()), "a tie resolved to the opposite sign"
    # Tolerance (values in blocks whose scale is one code off, in units of the reference block scale): atol=1.25,
    # rtol=0.5: one e2m1 step on the grid {0, .5, 1, 1.5, 2, 3, 4, 6} is at most max(0.5, 0.5 * |value|), and a
    # scale one E4M3 code off moves a code of at most 6 by 6 * 2**-3 = 0.75.
    grid = torch.tensor(_E2M1, device=q.device)

    def values(codes):
        return grid[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)

    ratio = (s_got / s_want.clamp_min(torch.finfo(torch.float32).tiny)).repeat_interleave(16, dim=1)
    other = ~same_scale
    torch.testing.assert_close(
        (values(got) * ratio)[other],
        values(want)[other],
        atol=1.25,
        rtol=0.5,
        msg=lambda e: f"values in blocks whose scale moved: {e}",
    )
