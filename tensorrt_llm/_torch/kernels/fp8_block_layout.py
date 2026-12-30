# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""E4M3 activations and packed UE8M0 scales for block-scale GEMM."""

import torch
import triton
import triton.language as tl


@triton.jit
def quantize_packed_fp8(y) -> tuple[tl.tensor, tl.tensor]:
    """Scale [groups, 4, 128] by powers of two and pack four biased exponents per word."""
    amax = tl.max(tl.abs(y), 2)
    raw = tl.maximum(amax, 1e-10) * (1.0 / 448.0)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23).to(tl.uint32)
    inverse_scale = tl.exp2(127.0 - exponent.to(tl.float32))
    packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), 1)
    return y * inverse_scale[:, :, None], packed


def allocate_packed_fp8(x: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack four UE8M0 scales per word. Pad the column stride for 16-byte TMA alignment."""
    rows = x.shape[0]
    ld = (rows + 3) // 4 * 4
    quant = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty_strided((ld, width // 512), (1, ld), dtype=torch.int32, device=x.device)
    return quant, scales[:rows]
