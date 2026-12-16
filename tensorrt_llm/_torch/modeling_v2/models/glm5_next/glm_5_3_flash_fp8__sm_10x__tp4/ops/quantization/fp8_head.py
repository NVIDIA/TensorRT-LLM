# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 copy of this rank's LM head shard that the MTP draft passes project with
(``draft_lm_head_dtype: mxfp8``, ``ops/gemm/fp8_head_gemm``).

The copy holds E4M3 codes ``[N, K]`` and one power-of-two scale per 128 x 128 block: an MXFP8
weight whose 1 x 32 UE8M0 scales are uniform over each block. The scale of a block is the smallest
power of two ``s`` with ``amax <= 448 s``, so its codes ``e4m3(w / s)`` round once and never
saturate. The scales are stored as UE8M0 bytes (``log2(s) + 127``) in the DeepGEMM-packed layout
the GEMM reads: int32 ``[N, ceil(K / 512)]`` with strides ``(1, N)``, one byte per row and K block
(the block's byte repeated over its 128 rows), four K blocks per word, the lowest first.

``quantize_head_into`` writes a copy in place, so CUDA graphs that read it see a refit: it runs at
load and after every weight update of ``lm_head.weight``.
"""

from __future__ import annotations

import torch

#: Rows and K columns of a scale block.
BLOCK = 128
#: K blocks per packed scale word.
_BLOCKS_PER_WORD = 4
#: Rows quantized per step (bounds the FP32 scratch to 32 MiB at K = 4096).
_CHUNK_ROWS = 2048


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def empty_head_copy(n: int, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Uninitialized ``(codes, scales)`` of an ``[n, k]`` head in the layout above."""
    if k % BLOCK:
        raise ValueError(f"the FP8 head copy needs K={k} to be a multiple of {BLOCK}")
    words = _ceil_div(k // BLOCK, _BLOCKS_PER_WORD)
    codes = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((words, n), dtype=torch.int32, device=device).t()
    return codes, scales


def _check_copy(n: int, k: int, codes: torch.Tensor, scales: torch.Tensor) -> None:
    words = _ceil_div(k // BLOCK, _BLOCKS_PER_WORD)
    if (
        codes.dtype != torch.float8_e4m3fn
        or tuple(codes.shape) != (n, k)
        or not codes.is_contiguous()
    ):
        raise ValueError(f"codes must be contiguous float8_e4m3fn [{n}, {k}]")
    if (
        scales.dtype != torch.int32
        or tuple(scales.shape) != (n, words)
        or scales.stride(0) != 1
        or (words > 1 and scales.stride(1) != n)
    ):
        raise ValueError(f"scales must be int32 [{n}, {words}] with strides (1, {n})")


def pow2(e: torch.Tensor) -> torch.Tensor:
    """FP32 ``2^e`` of int32 ``e`` in ``[-127, 127]``, built from its bits (exact; ``2^-127`` is
    subnormal)."""
    biased = e.to(torch.int32) + 127
    bits = torch.where(biased > 0, biased << 23, torch.full_like(biased, 1 << 22))
    return bits.view(torch.float32)


def block_exponents(amax: torch.Tensor) -> torch.Tensor:
    """int32 ``e`` of the smallest power of two ``2^e >= amax / 448`` for FP32 block maxima,
    clamped to UE8M0's ``[-127, 127]``.

    For ``amax = 2^E (1 + f)``: ``amax <= 448 * 2^(E - 8) = 1.75 * 2^E`` iff ``f <= 0.75``, so
    ``e = E - 8``, plus one when the 23-bit mantissa exceeds ``0x600000``. Exact, unlike a rounded
    ``ceil(log2(amax / 448))``. A zero or subnormal maximum takes the smallest scale."""
    bits = amax.float().contiguous().view(torch.int32)
    biased = (bits >> 23) & 0xFF
    e = biased - 127 - 8 + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    return torch.where(biased == 0, torch.full_like(e, -127), e).clamp(-127, 127)


@torch.no_grad()
def quantize_head_into(weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Write the FP8 copy of ``weight`` (BF16 or FP32 ``[N, K]``) into ``codes`` and ``scales``
    (``empty_head_copy``) in place."""
    n, k = weight.shape
    _check_copy(n, k, codes, scales)
    kb = k // BLOCK
    exponents = torch.zeros(
        (n, _ceil_div(kb, _BLOCKS_PER_WORD) * _BLOCKS_PER_WORD),
        dtype=torch.uint8,
        device=codes.device,
    )
    for lo in range(0, n, _CHUNK_ROWS):
        hi = min(n, lo + _CHUNK_ROWS)
        rows = hi - lo
        blocks = _ceil_div(rows, BLOCK)
        w = weight[lo:hi].to(device=codes.device, dtype=torch.float32)
        if blocks * BLOCK != rows:
            w = torch.nn.functional.pad(w, (0, 0, 0, blocks * BLOCK - rows))
        w = w.view(blocks, BLOCK, kb, BLOCK)
        e = block_exponents(w.abs().amax(dim=(1, 3)))
        # A power of two: the product is exact, and |w| * 2^-e <= 448.
        scaled = (w * pow2(-e)[:, None, :, None]).view(blocks * BLOCK, k)[:rows]
        codes[lo:hi].copy_(scaled)
        exponents[lo:hi, :kb] = (e + 127).to(torch.uint8).repeat_interleave(BLOCK, dim=0)[:rows]
    scales.copy_(exponents.view(torch.int32))


def scale_bytes(scales: torch.Tensor) -> torch.Tensor:
    """The UE8M0 bytes of packed ``scales``: uint8 ``[N, 4 * words]``, row-major, K block ``b`` of
    row ``r`` at ``[r, b]``."""
    return scales.clone(memory_format=torch.contiguous_format).view(torch.uint8)


def dequantize_head(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP32 ``[N, K]`` values of a copy: ``codes * 2^(byte - 127)`` per block."""
    kb = codes.shape[1] // BLOCK
    exponents = scale_bytes(scales)[:, :kb].to(torch.int32) - 127
    return codes.float() * pow2(exponents).repeat_interleave(BLOCK, dim=1)
