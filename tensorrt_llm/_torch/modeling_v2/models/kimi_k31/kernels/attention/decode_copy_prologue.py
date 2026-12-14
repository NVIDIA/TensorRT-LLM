# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scatter the decode window's staged host copies and dependent device copies in one CTA."""

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64


class K31DecodeCopyPrologue:
    def __init__(self, epoch: bool):
        self.epoch = epoch

    @cute.jit
    def __call__(self, base: Int64, epoch: Int64, limit: Int32, stream: cuda.CUstream):
        self.kernel(base, epoch, limit).launch(
            grid=(1, 1, 1), block=(256, 1, 1), use_pdl=True, stream=stream
        )

    @cute.kernel
    def kernel(self, base: Int64, epoch: Int64, limit: Int32):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid & 31
        words = cute.make_tensor(
            cute.make_ptr(Int64, base, cute.AddressSpace.gmem, assumed_align=8),
            cute.make_layout((Int32(2) + limit * 3,)),
        )
        nh = cutlass.min(Int32(words[0]), limit)
        nd = cutlass.min(Int32(words[1]), limit)
        for phase in cutlass.range_constexpr(2):
            count = nh if phase == 0 else nd
            start = Int32(0) if phase == 0 else nh
            for ix in cutlass.range(warp, count, 8):
                desc = (ix + start) * 3 + 2
                dst = Int64(words[desc])
                src = Int64(words[desc + 1])
                n = Int32(words[desc + 2])
                if cutlass.const_expr(phase == 0):
                    src += base
                # Page indices, RNG state and graph indices are word-aligned. Byte tails and
                # deliberately unaligned descriptors use the same ordered copy contract.
                aligned = ((src | dst) & Int64(3)) == Int64(0)
                end = Int32(0)
                if aligned:
                    end = n & -4
                    d = cute.make_tensor(
                        cute.make_ptr(Int32, dst, cute.AddressSpace.gmem, assumed_align=4),
                        cute.make_layout((n // 4,)),
                    )
                    s = cute.make_tensor(
                        cute.make_ptr(Int32, src, cute.AddressSpace.gmem, assumed_align=4),
                        cute.make_layout((n // 4,)),
                    )
                    for k in cutlass.range(lane, n // 4, 32):
                        d[k] = s[k]
                if end < n:
                    d8 = cute.make_tensor(
                        cute.make_ptr(cutlass.Uint8, dst, cute.AddressSpace.gmem, assumed_align=1),
                        cute.make_layout((n,)),
                    )
                    s8 = cute.make_tensor(
                        cute.make_ptr(cutlass.Uint8, src, cute.AddressSpace.gmem, assumed_align=1),
                        cute.make_layout((n,)),
                    )
                    for k in cutlass.range(end + lane, n, 32):
                        d8[k] = s8[k]
            cute.arch.barrier()
        if tid < 2:
            words[tid] = Int64(0)
        if cutlass.const_expr(self.epoch):
            if tid == 0:
                counter = cute.make_tensor(
                    cute.make_ptr(Int64, epoch, cute.AddressSpace.gmem, assumed_align=8),
                    cute.make_layout((1,)),
                )
                counter[0] = counter[0] + 1


K31DecodeCopyPrologue.kernel.set_name_prefix(
    K31DecodeCopyPrologue.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def _compiled(device, epoch):
    with torch.cuda.device(device):
        return cute.compile(
            K31DecodeCopyPrologue(epoch),
            Int64(1 << 20),
            Int64(1 << 20),
            Int32(64),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )


def scatter_decode_window(window, epoch, max_desc):
    _compiled(window.device, epoch is not None)(
        Int64(window.data_ptr()),
        Int64(epoch.data_ptr() if epoch is not None else 0),
        Int32(max_desc),
        cuda.CUstream(torch.cuda.current_stream(window.device).cuda_stream),
    )
