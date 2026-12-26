# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefetch dense projection weights into L2 on the current CUDA stream."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefetch_kernel(base, nbytes, CHUNK: tl.constexpr, THREADS: tl.constexpr):
    index = tl.program_id(0) * THREADS + tl.arange(0, THREADS)
    offset = index.to(tl.int64) * CHUNK
    # Keep the last block's inactive lanes within the allocation.
    address = tl.where(offset < nbytes, base + offset, base)
    size = tl.where(offset < nbytes, tl.minimum(nbytes - offset, CHUNK), 16)
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2; // dummy $0",
        "=r,l,r",
        [address, size.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


def prefetch_weights(weights: tuple[torch.Tensor, ...]) -> None:
    """Issue one cache hint per 4 KiB of each dense BF16 matrix in storage order."""
    chunk, threads = 4096, 128
    for weight in weights:
        nbytes = weight.numel() * weight.element_size()
        address = weight.data_ptr()
        if address % 16 or nbytes < 16:
            continue
        if not (weight.is_contiguous() or weight.t().is_contiguous()):
            continue
        nbytes -= nbytes % 16
        grid = (triton.cdiv(nbytes, chunk * threads),)
        _prefetch_kernel[grid](address, nbytes, CHUNK=chunk, THREADS=threads)
