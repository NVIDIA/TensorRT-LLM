# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 E4M3 in Triton kernels on GPUs without ``fp8e4nv``."""

import triton
import triton.language as tl

from tensorrt_llm._utils import get_sm_version


def triton_supports_fp8e4nv() -> bool:
    return get_sm_version() >= 89


@triton.jit
def fp8_to_bf16(values):
    """Convert E4M3 values, loaded as ``fp8e4nv`` or as raw ``uint8``, to BF16."""
    if values.dtype == tl.uint8:
        bits = values.to(tl.uint16)
        bits = ((bits & 0x80) << 8) | ((bits & 0x7F) << 4)
        # 2**120 corrects the exponent bias (127 - 7), also for subnormals.
        scaled = bits.to(tl.bfloat16, bitcast=True).to(tl.float32) * 1.329227995784916e36
        return tl.where((values & 0x7F) == 0x7F, float("nan"), scaled).to(tl.bfloat16)
    return values.to(tl.bfloat16)
