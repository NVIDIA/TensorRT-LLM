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
"""Walsh-Hadamard transform of a row that the threads of a warp hold in registers.

The transform of 2^n values is n rounds. Round b adds and subtracts the pairs of values whose
indices differ in bit b. Each thread of a row holds a part of the row.

`single_thread_butterflies` does the rounds between the values of one thread. The thread works
on its part of the row independently. `lane_butterflies` does the rounds between the threads
of a row. The threads cooperate: each one exchanges its values with a partner thread.

Example: a row of 128 channels in 8 threads with 16 channels each has 7 rounds. The first 4
rounds are `single_thread_butterflies`. The last 3 rounds are `lane_butterflies`.

`hadamard_row_part` and `hadamard_warp` do the two types of rounds for their layout of a row.
"""

import math

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from ..constants import HEAD_DIM
from .common import _flat, _pairs, _times


def single_thread_butterflies(values, count=None, packed: bool = True):
    """Unnormalized Walsh-Hadamard transform of the `count` values that one thread holds in
    registers. `count` is a power of two and is the length of `values` by default.

    With `packed`, each instruction adds two pairs of values, and `count` is at least 4. Without
    it, each instruction adds one pair. The results are the same. Which one is faster depends
    on where the caller has its values: the packed instructions need them in adjacent registers.
    """
    if count is None:
        count = len(values)
    if not packed:
        span = 1
        while span < count:
            nxt = list(values)
            for start in range(0, count, 2 * span):
                for i in range(start, start + span):
                    nxt[i], nxt[i + span] = (
                        values[i] + values[i + span],
                        values[i] - values[i + span],
                    )
            values = nxt
            span *= 2
        return values
    row = values
    values = []
    for quad in range(0, count, 4):
        a, b, c, d = (row[quad + j] for j in range(4))
        sums = cute.arch.add_packed_f32x2((a, c), (b, d))
        diffs = cute.arch.add_packed_f32x2((a, c), (-b, -d))
        lo = cute.arch.add_packed_f32x2((sums[0], diffs[0]), (sums[1], diffs[1]))
        hi = cute.arch.add_packed_f32x2((sums[0], diffs[0]), (-sums[1], -diffs[1]))
        values.extend([lo[0], lo[1], hi[0], hi[1]])
    span = 4
    while span < count:
        next_values = []
        for start in range(0, count, span * 2):
            low, high = [], []
            for i in range(start, start + span, 2):
                a = (values[i], values[i + 1])
                b = (values[i + span], values[i + span + 1])
                low.extend(cute.arch.add_packed_f32x2(a, b))
                high.extend(cute.arch.add_packed_f32x2(a, (-b[0], -b[1])))
            next_values.extend(low)
            next_values.extend(high)
        values = next_values
        span *= 2
    return values


def lane_butterflies(values, lane, stages):
    """Walsh butterflies across `stages` lane bits: the lower lane of each pair keeps own +
    partner, the upper lane partner - own, as one packed FMA with a per-lane sign."""
    for shift in range(stages):
        partner = [cute.arch.shuffle_sync_bfly(v, offset=1 << shift) for v in values]
        sign = Float32(1.0) - Float32(2.0) * Float32((lane >> shift) & 1)
        nxt = []
        for i in range(0, len(values), 2):
            nxt.extend(
                cute.arch.fma_packed_f32x2(
                    (values[i], values[i + 1]), (sign, sign), (partner[i], partner[i + 1])
                )
            )
        values = nxt
    return values


def hadamard_row_part(values, part: Int32):
    """The row part's values of the orthonormal Walsh-Hadamard transform of the row, the stages
    in the order of the channel bits (bit 0 first)."""
    # Channel bit 0: neighbouring slots.
    pairs = [(a + b, a - b) for a, b in _pairs(values)]
    values = _flat(pairs)
    # Channel bits 1 and 2: the parts part ^ 1 and part ^ 2 hold the partners. x + other in the
    # lower part and other - x in the upper one, as one fused multiply-add of x and a sign.
    for bit in range(2):
        lower = (part & (1 << bit)) == 0
        sign = cutlass.select_(lower, Float32(1.0), Float32(-1.0))
        values = _flat(
            [
                cute.arch.fma_packed_f32x2(
                    pair,
                    (sign, sign),
                    tuple(cute.arch.shuffle_sync_bfly(x, offset=1 << bit) for x in pair),
                )
                for pair in _pairs(values)
            ]
        )
    # Channel bits 3 to 6: slot bits 1 to 4.
    pairs = _pairs(values)
    minus = (Float32(-1.0), Float32(-1.0))
    stride = 1
    while stride < len(pairs):
        out = list(pairs)
        for base in range(0, len(pairs), 2 * stride):
            for j in range(stride):
                a, b = pairs[base + j], pairs[base + j + stride]
                out[base + j] = cute.arch.add_packed_f32x2(a, b)
                out[base + j + stride] = cute.arch.fma_packed_f32x2(b, minus, a)
        pairs = out
        stride *= 2
    return _times(_flat(pairs), Float32(1.0 / math.sqrt(HEAD_DIM)))


def hadamard_warp(values, lane: Int32):
    """The lane's 4 values (channels 4 lane .. 4 lane + 3) of the orthonormal Walsh-Hadamard
    transform of a row held by a warp, the stages in the order of the channel bits (bit 0
    first)."""
    # Channel bit 0, then bit 1: within the lane.
    a0, a1 = values[0] + values[1], values[0] - values[1]
    a2, a3 = values[2] + values[3], values[2] - values[3]
    minus = (Float32(-1.0), Float32(-1.0))
    low = cute.arch.add_packed_f32x2((a0, a1), (a2, a3))
    high = cute.arch.fma_packed_f32x2((a2, a3), minus, (a0, a1))
    values = [low[0], low[1], high[0], high[1]]
    # Channel bits 2 to 6: lane bits 0 to 4.
    for bit in range(5):
        lower = (lane & (1 << bit)) == 0
        out = []
        for x in values:
            other = cute.arch.shuffle_sync_bfly(x, offset=1 << bit)
            out.append(cutlass.select_(lower, x + other, other - x))
        values = out
    return _times(values, Float32(1.0 / math.sqrt(HEAD_DIM)))
