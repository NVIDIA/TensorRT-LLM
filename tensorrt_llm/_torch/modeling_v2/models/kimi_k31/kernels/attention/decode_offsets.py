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
"""Correct eight positions and one KV length at the overlap-scheduled graph entry."""

import functools

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64


class K31DecodeOffsetsKernel:
    """One warp applies the two independent int32 corrections."""

    @cute.jit
    def __call__(
        self, pos: Int64, delta: Int64, kv: Int64, shift: Int64, stream: cuda.CUstream
    ) -> None:
        self.kernel(pos, delta, kv, shift).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True
        )

    @cute.jit
    def _row(self, addr: Int64, size: int) -> cute.Tensor:
        return cute.make_tensor(
            cute.make_ptr(Int32, addr, cute.AddressSpace.gmem, assumed_align=4),
            cute.make_layout((size,)),
        )

    @cute.kernel
    def kernel(self, pos: Int64, delta: Int64, kv: Int64, shift: Int64) -> None:
        lane, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if lane < 8:
            positions = self._row(pos, 8)
            offsets = self._row(delta, 8)
            positions[lane] = positions[lane] + offsets[lane]
        if lane == 8:
            length = self._row(kv, 1)
            correction = self._row(shift, 1)
            length[0] = length[0] + correction[0]


K31DecodeOffsetsKernel.kernel.set_name_prefix(
    K31DecodeOffsetsKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def _compiled(device: torch.device) -> object:
    with torch.cuda.device(device):
        return cute.compile(
            K31DecodeOffsetsKernel(),
            *(Int64(1 << 20) for _ in range(4)),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )


def correct_decode_offsets(
    positions: torch.Tensor,
    position_offsets: torch.Tensor,
    kv_lens: torch.Tensor,
    kv_offsets: torch.Tensor,
) -> bool:
    """Accept device int32 vectors of lengths 8, 8, 1, 1 with distinct writes."""
    tensors = (positions, position_offsets, kv_lens, kv_offsets)
    if not positions.is_cuda or any(
        t.device != positions.device
        or t.dtype != torch.int32
        or t.shape != (n,)
        or t.stride(0) != 1
        for t, n in zip(tensors, (8, 8, 1, 1))
    ):
        return False
    ptrs = tuple(t.data_ptr() for t in tensors)
    ranges = sorted((addr, addr + 4 * t.numel()) for addr, t in zip(ptrs, tensors))
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        return False
    _compiled(positions.device)(
        *(Int64(ptr) for ptr in ptrs),
        cuda.CUstream(torch.cuda.current_stream(positions.device).cuda_stream),
    )
    return True
