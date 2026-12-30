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
"""Indexed GDP decode update, including uncommitted MTP candidate states."""

import triton
import triton.language as tl


@triton.jit
def decode_update(
    Q,
    K,
    V,
    DECAY,
    BETA,
    POOL,
    SLOTS,
    OUT,
    INTERMEDIATE,
    ROWS,
    SLOT_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    INTER_ROW_STRIDE: tl.constexpr,
    INTER_TOKEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    # Coalesced cache planes can place a live slot more than 2**31 elements away.
    slot = tl.load(SLOTS + seq).to(tl.int64)
    k_col = tl.arange(0, DK)
    v_row = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    address = POOL + slot * SLOT_STRIDE + head * HEAD_STRIDE + v_row[:, None] * DK + k_col[None, :]
    live = (slot >= 0) & (v_row < DV)
    state = tl.load(address, mask=live[:, None], other=0.0).to(tl.float32)
    if TOKENS > 1:
        row = tl.load(ROWS + seq).to(tl.int64)
        scratch = INTERMEDIATE + row * INTER_ROW_STRIDE + head * DV * DK
        scratch += v_row[:, None] * DK + k_col[None, :]
    for t in tl.static_range(TOKENS):
        token_head = (seq * TOKENS + t) * H + head
        state *= tl.load(DECAY + token_head)
        for j in tl.static_range(M):
            offset = ((seq * TOKENS + t) * M + j) * H + head
            key = tl.load(K + offset * DK + k_col).to(tl.float32)
            key *= tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
            value = tl.load(V + offset * DV + v_row, v_row < DV, 0.0).to(tl.float32)
            beta = tl.load(BETA + offset).to(tl.float32)
            delta = (value - tl.sum(state * key[None, :], axis=1)) * beta
            state += delta[:, None] * key[None, :]
        if TOKENS > 1:
            tl.store(scratch + t * INTER_TOKEN_STRIDE, state, mask=live[:, None])
        else:
            tl.store(address, state, mask=live[:, None])
        query = tl.load(Q + token_head * DK + k_col).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (DK**-0.5)
        value = tl.sum(state * query[None, :], axis=1)
        tl.store(OUT + token_head * DV + v_row, value, mask=v_row < DV)
