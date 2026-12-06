# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuBLAS split-K GEMMs as FP32 partials, so the next kernel performs the split-K reduce (bit for bit).

A cuBLAS split-K BF16 GEMM with S equal K slices (the decode-row ``kv_a_proj_with_mqa`` of GLM-5.3 above 16 rows:
S = 3 at 18-30 rows) is S sequential-K FP32 partial GEMMs followed by ``splitKreduce``, which sums them in split
order in FP32 and rounds to BF16 once. cuBLAS's own strided-batched GEMM over the same K slices with an FP32 output
yields the same partials (each slice is one sequential FP32 K chain whatever the tile), so a consumer that sums them in
split order and rounds once reproduces the split-K output bit for bit, and the reduce launch disappears.

Which S cuBLAS uses is its heuristic's choice per shape. ``SplitKPartials`` learns it on eager calls: it runs the
module's own GEMM and the partials for the candidate slice counts and keeps the S whose in-order sum equals the
module's output bit for bit (re-checked on every later eager call; a mismatch turns the shape off for good). Captured
CUDA graphs use only a shape decided that way; any other shape, and every call outside a decided shape, runs the
module's own GEMM.
"""

import torch

_GRANULE = 64  # cuBLAS's K block


def strided_partials(x: torch.Tensor, weight: torch.Tensor, num_slices: int) -> torch.Tensor:
    """FP32 partial products of ``x @ weight.T`` over ``num_slices`` equal K slices: [S, M, N]."""
    m, k = x.shape
    n = weight.shape[0]
    ks = k // num_slices
    a = x.as_strided((num_slices, m, ks), (ks, x.stride(0), 1))
    b = weight.as_strided((num_slices, ks, n), (ks, 1, weight.stride(0)))
    return torch.bmm(a, b, out_dtype=torch.float32)


def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    acc = partials[0].clone()
    for s in range(1, partials.shape[0]):
        acc = acc + partials[s]
    return acc.to(torch.bfloat16)


class SplitKPartials:
    """Per-row-count split-K decisions for one weight shape ([N, K], BF16, contiguous)."""

    def __init__(self, n: int, k: int, candidates=(2, 3, 4, 6, 8)):
        self.n, self.k = n, k
        self.candidates = tuple(s for s in candidates if k % (s * _GRANULE) == 0)
        self.decided = {}  # rows -> S (> 1), or 0 for "module GEMM"
        self.checks = 0

    def eligible(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape[1] == self.k
            and x.stride(1) == 1
            and x.stride(0) == self.k
            and tuple(weight.shape) == (self.n, self.k)
            and weight.is_contiguous()
        )

    def learn(self, x: torch.Tensor, weight: torch.Tensor, reference: torch.Tensor) -> int:
        """Eager call: given the module's own output for ``x``, (re)decide the row count's S. Returns it."""
        rows = x.shape[0]
        known = self.decided.get(rows)
        if known == 0:
            return 0
        order = (known,) if known else self.candidates
        found = 0
        for s in order:
            if torch.equal(
                sum_partials(strided_partials(x, weight, s)).view(torch.int16),
                reference.view(torch.int16),
            ):
                found = s
                break
        self.decided[rows] = found
        self.checks += 1
        return found


__all__ = ["SplitKPartials", "strided_partials", "sum_partials"]
