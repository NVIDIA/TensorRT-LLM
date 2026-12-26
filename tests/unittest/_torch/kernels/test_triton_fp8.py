# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.triton_fp8 import fp8_to_bf16


@triton.jit
def _decode_kernel(src, dst, N: tl.constexpr):
    offsets = tl.arange(0, N)
    tl.store(dst + offsets, fp8_to_bf16(tl.load(src + offsets)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_raw_byte_decode_is_exact() -> None:
    src = torch.arange(256, dtype=torch.uint8, device="cuda")
    expected = src.view(torch.float8_e4m3fn).to(torch.bfloat16)
    decoded = torch.empty_like(expected)
    _decode_kernel[(1,)](src, decoded, N=256)
    assert torch.equal(decoded.isnan(), expected.isnan())
    finite = ~expected.isnan()
    # Compare bits to cover signed zeros.
    assert torch.equal(decoded[finite].view(torch.int16), expected[finite].view(torch.int16))
