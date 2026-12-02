# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2CTX_GATE_CAST (CTX's ROUTER_CAST item): the router input's bf16 -> fp32 cast through one vectorized kernel
(the family op minimax_m31_bf16_to_fp32; the target calls it from 1024 contiguous rows).

bf16 -> fp32 widening is exact, so the cast must equal ``.to(torch.float32)`` bit for bit on every input: random rows
plus every adversarial bf16 pattern (+-0, +-inf, quiet / signalling NaN of both signs, subnormals, the extreme
normals), at aligned, odd and tail sizes and a misaligned base.

(A family native op, run by the MiniMax-M3.1-Flash tp2ctx and dep2ctx targets; moved here from the tp2ctx test
directory.)
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="SM107 (Rubin) only"
)


def _special_bits():
    # bf16 bit patterns: +-0, +-inf, NaNs (quiet / signalling, both signs), subnormals, smallest / largest normals.
    return (
        torch.tensor(
            [
                0x0000,
                0x8000,
                0x7F80,
                0xFF80,
                0x7FC0,
                0xFFC0,
                0x7F81,
                0xFF81,
                0x0001,
                0x807F,
                0x0080,
                0x7F7F,
                0xFF7F,
            ],
            dtype=torch.int32,
        )
        .to(torch.int16)
        .view(torch.bfloat16)
    )  # int32 literals, wrapped to the int16 bit patterns


def _rows(rows, cols, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32, generator=gen).to(
        torch.bfloat16
    )
    flat = x.view(-1)
    specials = _special_bits().cuda()
    idx = torch.randint(0, flat.numel(), (4096,), device="cuda", generator=gen)
    flat[idx] = specials[torch.arange(4096, device="cuda") % specials.numel()]
    return x


@pytest.mark.parametrize("numel_rows", [1, 7, 1160, 4097, 16384])
def test_the_compiled_op_is_bitwise_aten(numel_rows):
    """The production op (CUDA C++ kernel rule): aligned, odd and tail sizes up to the 16384-row prefill, specials."""
    op = getattr(family_ops(), "minimax_m31_bf16_to_fp32", None)
    assert op is not None, "the family library lacks minimax_m31_bf16_to_fp32"
    x = _rows(numel_rows, 6144, 7)
    got = op(x)
    assert got.dtype == torch.float32 and got.shape == x.shape
    # Tolerance: exact; the op does no floating point arithmetic (bf16 -> fp32 is an exact widening of the bits; its
    # reference is .to(torch.float32)), so every bit, NaN payloads included, is the reference's.
    assert torch.equal(got.view(torch.int32), x.to(torch.float32).view(torch.int32))
    odd = _rows(1, 6151, 8).view(-1)[1:]  # misaligned base and an odd length: the scalar path
    odd = odd.contiguous() if not odd.is_contiguous() else odd
    assert torch.equal(op(odd).view(torch.int32), odd.to(torch.float32).view(torch.int32))
