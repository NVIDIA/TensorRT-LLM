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
"""1x128 UE8M0 activation scales from DeepGEMM's packed MN-major layout to the K32 R128c4 layout of the SM107 CuTe
DSL MXFP8 GEMMs (each 1x128 scale in its four K32 slots, zero scales for the padding rows)."""

import torch
import triton
import triton.language as tl

_ROWS = 128


@triton.jit
def _packed_1x128_to_r128c4_kernel(
    packed_ptr, out_ptr, rows, packed_ld, k_blocks, ROWS: tl.constexpr
):
    row_block = tl.program_id(0)
    word_idx = tl.program_id(1)
    r = tl.arange(0, ROWS)
    row = row_block * ROWS + r
    word = tl.load(packed_ptr + word_idx.to(tl.int64) * packed_ld + row, mask=row < rows, other=0)
    # R128c4: a 512-byte atom per (128 rows, 4 K32 slots); row r of the atom at (r % 32) * 16 + (r // 32) * 4 bytes.
    in_atom = (r % 32) * 4 + r // 32
    for b in tl.static_range(4):
        k_block = word_idx * 4 + b
        exponent = (word >> (8 * b)) & 0xFF
        offset = (row_block.to(tl.int64) * k_blocks + k_block) * 128 + in_atom
        tl.store(out_ptr + offset, exponent * 0x01010101, mask=(k_block < k_blocks) & (r < ROWS))


def packed_1x128_to_r128c4(packed: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """R128c4 uint8 scales (``pad_up(rows, 128) * k // 32`` bytes) of ``packed`` ``[rows, ceil(k / 512)]`` int32
    words (stride ``(1, ld)``, four 1x128 UE8M0 exponents per word, low byte first)."""
    if packed.dtype != torch.int32 or packed.stride(0) != 1 or k % 128:
        raise ValueError(
            "packed_1x128_to_r128c4 takes int32 words of stride (1, ld) and K a multiple of 128"
        )
    row_blocks = triton.cdiv(rows, _ROWS)
    k_blocks = k // 128
    out = torch.empty(row_blocks * _ROWS * k_blocks, dtype=torch.int32, device=packed.device)
    _packed_1x128_to_r128c4_kernel[(row_blocks, packed.size(1))](
        packed, out, rows, packed.stride(1), k_blocks, ROWS=_ROWS, num_warps=4
    )
    return out.view(torch.uint8)
