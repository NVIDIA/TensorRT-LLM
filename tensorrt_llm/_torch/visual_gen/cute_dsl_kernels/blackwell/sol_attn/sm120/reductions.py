# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small CuTe reductions needed by the SM120 Sol-Attn softmax."""

from __future__ import annotations

import math
from typing import Callable

import cutlass
import cutlass.cute as cute


@cute.jit
def warp_reduce(
    value: cute.TensorSSA | cute.Numeric,
    operation: Callable,
    width: cutlass.Constexpr[int] = cute.arch.WARP_SIZE,
) -> cute.TensorSSA | cute.Numeric:
    if cutlass.const_expr(isinstance(value, cute.TensorSSA)):
        result = cute.make_rmem_tensor(value.shape, value.dtype)
        result.store(value)
        for index in cutlass.range_constexpr(cute.size(value.shape)):
            result[index] = warp_reduce(result[index], operation, width)
        return result.load()
    for index in cutlass.range_constexpr(int(math.log2(width))):
        value = operation(value, cute.arch.shuffle_sync_bfly(value, offset=1 << index))
    return value


@cute.jit
def fmax_reduce(
    values: cute.TensorSSA,
    init_val: cutlass.Float32,
    arch: cutlass.Constexpr[int] = 80,
) -> cutlass.Float32:
    return values.reduce(cute.ReductionOp.MAX, init_val, 0)


@cute.jit
def fadd_reduce(
    values: cute.TensorSSA,
    init_val: cutlass.Float32,
    arch: cutlass.Constexpr[int] = 80,
) -> cutlass.Float32:
    return values.reduce(cute.ReductionOp.ADD, init_val, 0)
