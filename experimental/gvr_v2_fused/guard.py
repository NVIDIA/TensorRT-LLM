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

"""Queue exact recovery for rows outside the fast ReLU input range."""

from collections.abc import Callable
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute


@cute.jit
def _large_scale(word):
    # A bound of 159 on each UE8M0 byte bounds each scale by 2**32.
    return (
        ((word & 255) > 159)
        | (((word >> 8) & 255) > 159)
        | (((word >> 16) & 255) > 159)
        | (((word >> 24) & 255) > 159)
    )


class CheckGvrKeyScales:
    """Share one device flag across rows with the same padded key prefix."""

    @cute.jit
    def __call__(self, scales: cute.Tensor, flag: cute.Tensor, stream: cuda.CUstream):
        self.kernel(scales, flag).launch(
            grid=(scales.shape[0] // 256, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, scales: cute.Tensor, flag: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        i = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        votes = cute.arch.vote_ballot_sync(_large_scale(scales[i]))
        if cute.arch.lane_idx() == 0 and votes != 0:
            cute.arch.atomic_exch(
                flag.iterator.llvm_ptr, cutlass.Int32(1), sem="relaxed", scope="gpu"
            )


class CheckGvrQueryRows:
    """Validate one query per warp after the filter finishes publishing candidates."""

    @cute.jit
    def __call__(
        self,
        qs: cute.Tensor,
        weights: cute.Tensor,
        flag: cute.Tensor,
        counts: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(qs, weights, flag, counts).launch(
            grid=(qs.shape[0] // 8, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(self, qs: cute.Tensor, weights: cute.Tensor, flag: cute.Tensor, counts: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        row = cute.arch.block_idx()[0] * 8 + cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        # Read FP32 weights as int32. This test includes subnormal inputs.
        magnitude = weights[row, lane] & 0x7FFFFFFF
        tiny = (magnitude != 0) & (magnitude < 0x01000000)
        bad_weight = tiny | (magnitude >= 0x7F800000)
        bad_lane = (lane < 24) & (_large_scale(qs[row, lane]) | bad_weight)
        votes = cute.arch.vote_ballot_sync(bad_lane)
        if lane == 0:
            if (flag[0] != 0) | (votes != 0):
                # Zero is an underflow. Pack and recovery must both see it.
                counts[row] = cutlass.Int32(0)


CheckGvrKeyScales.kernel.set_name_prefix(
    CheckGvrKeyScales.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
CheckGvrQueryRows.kernel.set_name_prefix(
    CheckGvrQueryRows.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=8)
def compile_guards(device: int) -> tuple[Callable, Callable]:
    """Use a separate pair of dynamic-shape kernels on each CUDA device."""

    def vector():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=16
        )

    def matrix():
        return cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(), 32), stride_order=(1, 0), assumed_align=16
        )

    def stream():
        return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    keys = cute.compile(
        CheckGvrKeyScales(), vector(), vector(), stream(), options="--enable-tvm-ffi"
    )
    rows = cute.compile(
        CheckGvrQueryRows(),
        matrix(),
        matrix(),
        vector(),
        vector(),
        stream(),
        options="--enable-tvm-ffi",
    )
    return keys, rows
