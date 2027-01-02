# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Philox-4x32-10 for this target's sampling kernels: the uniforms they draw (Triton) and the same numbers in torch
for the references.

The generator is curand's ``curandStatePhilox4_32_10_t`` (and Triton's ``philox``, the same rounds): key ``(seed &
0xffffffff, seed >> 32)``, a 128-bit counter ``(c0, c1, c2, c3)`` and four 32-bit outputs per counter.
``curand_init(seed, subsequence, 0)`` starts at counter ``(0, 0, subsequence & 0xffffffff, subsequence >> 32)`` and
its ``i``-th ``curand`` call returns output ``i % 4`` of counter ``(i // 4, 0, ...)``; ``curand_uniform`` maps an
output ``r`` to ``r * 2^-32 + 2^-33`` in FP32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.random import philox

__all__ = [
    "curand_row_uniforms",
    "curand_row_uniforms_reference",
    "interleave4",
    "philox",
    "philox4x32_10",
]

#: curand_uniform's scale and offset: 2^-32 and 2^-33 (both exact in FP32).
CURAND_SCALE = 2.0**-32
CURAND_OFFSET = 2.0**-33
#: The subsequence bit of the per-row streams of the stock sampling and acceptance kernels
#: (``kPerRowSubsequenceBase``): a row with its own seed and offset draws from subsequence ``2^63 | offset``.
PER_ROW_SUBSEQUENCE_BIT = 1 << 63


@triton.jit
def curand_row_uniforms(seed, offset):
    """The first eight ``curand_uniform`` draws of ``curand_init(seed, 2^63 | offset, 0)``, ``[8]`` FP32."""
    counter = tl.arange(0, 2).to(tl.uint32)
    zero = counter * 0
    lo = zero + (offset & 0xFFFFFFFF).to(tl.uint32)
    hi = zero + (((offset >> 32) & 0x7FFFFFFF) | 0x80000000).to(tl.uint32)
    r0, r1, r2, r3 = philox(seed, counter, zero, lo, hi)
    return (
        interleave4(r0, r1, r2, r3, 8).to(tl.float32) * 2.3283064365386963e-10
        + 1.1641532182693481e-10
    )


@triton.jit
def interleave4(r0, r1, r2, r3, N: tl.constexpr):
    """``[n]`` blocks of Philox outputs as one ``[4 * n]`` block in draw order: ``r0[0], r1[0], r2[0], r3[0], r0[1],
    ...``. ``tl.join`` stacks along a new last dimension, so the pairs are ``(r0, r2)`` and ``(r1, r3)``."""
    return tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), [N])


# --------------------------------------------------------------------------------------------------------------------
# torch references
# --------------------------------------------------------------------------------------------------------------------

_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9
_W1 = 0xBB67AE85
_MASK = 0xFFFFFFFF


def _mulhilo(a: int, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The high and low 32 bits of ``a * b`` for a 32-bit constant ``a`` and int64 tensors of 32-bit values, without
    overflowing int64: split ``b`` into 16-bit halves."""
    b_lo, b_hi = b & 0xFFFF, b >> 16
    lo_part = a * b_lo  # < 2^48
    hi_part = a * b_hi  # < 2^48
    low = (lo_part + ((hi_part & 0xFFFF) << 16)) & _MASK
    high = (hi_part + (lo_part >> 16)) >> 16
    return high & _MASK, low


def philox4x32_10(
    seed: torch.Tensor, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The four outputs of Philox-4x32-10 for int64 tensors holding 32-bit counter words and an int64 seed, as int64
    tensors of 32-bit values (broadcast together)."""
    seed = seed.to(torch.int64)
    k0 = seed & _MASK
    k1 = (seed >> 32) & _MASK
    c = [x.to(torch.int64) & _MASK for x in (c0, c1, c2, c3)]
    for _ in range(10):
        hi0, lo0 = _mulhilo(_M0, c[0])
        hi1, lo1 = _mulhilo(_M1, c[2])
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0]
        k0 = (k0 + _W0) & _MASK
        k1 = (k1 + _W1) & _MASK
    return c[0], c[1], c[2], c[3]


def curand_row_uniforms_reference(seed: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """``curand_row_uniforms`` for ``[n]`` seeds and offsets: ``[n, 8]`` FP32."""
    seed = seed.to(torch.int64)[:, None]
    offset = offset.to(torch.int64)[:, None]
    counter = torch.arange(2, dtype=torch.int64, device=seed.device)[None, :]
    lo = offset & _MASK
    hi = ((offset >> 32) & 0x7FFFFFFF) | 0x80000000
    r = torch.stack(philox4x32_10(seed, counter, torch.zeros_like(counter), lo, hi), dim=-1)
    # [n, counter, lane] -> draw counter * 4 + lane; float32(r) rounds like the kernel's uint32 conversion.
    r = r.reshape(r.shape[0], 8).to(torch.float64).to(torch.float32)
    return r * CURAND_SCALE + CURAND_OFFSET
