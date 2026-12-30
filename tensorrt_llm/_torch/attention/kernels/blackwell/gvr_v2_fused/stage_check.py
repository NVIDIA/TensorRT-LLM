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

"""Fused Stage-0 K-scale safety scan, UTCCP scale pre-transpose, and miss-queue reset."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)


@dsl_user_op
def _bmax_4words(
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    v2: cutlass.Int32,
    v3: cutlass.Int32,
    acc: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [
                cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
                cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
                cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
                cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
                cutlass.Int32(acc).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .u32 b0, b1, b2, b3, m01, m23, m;\n"
            "  and.b32 b0, $1, 255; bfe.u32 b1, $1, 8, 8; bfe.u32 b2, $1, 16, 8; shr.u32 b3, $1, 24;\n"
            "  max.u32 m01, b0, b1; max.u32 m23, b2, b3; max.u32 m, m01, m23;\n"
            "  and.b32 b0, $2, 255; bfe.u32 b1, $2, 8, 8; bfe.u32 b2, $2, 16, 8; shr.u32 b3, $2, 24;\n"
            "  max.u32 m01, b0, b1; max.u32 m23, b2, b3; max.u32 m01, m01, m23; max.u32 m, m, m01;\n"
            "  and.b32 b0, $3, 255; bfe.u32 b1, $3, 8, 8; bfe.u32 b2, $3, 16, 8; shr.u32 b3, $3, 24;\n"
            "  max.u32 m01, b0, b1; max.u32 m23, b2, b3; max.u32 m01, m01, m23; max.u32 m, m, m01;\n"
            "  and.b32 b0, $4, 255; bfe.u32 b1, $4, 8, 8; bfe.u32 b2, $4, 16, 8; shr.u32 b3, $4, 24;\n"
            "  max.u32 m01, b0, b1; max.u32 m23, b2, b3; max.u32 m01, m01, m23; max.u32 m, m, m01;\n"
            "  max.s32 $0, m, $5;\n"
            "}",
            "=r,r,r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v4_u32_global(
    dst_addr: cutlass.Int64,
    v0: cutlass.Int32,
    v1: cutlass.Int32,
    v2: cutlass.Int32,
    v3: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(dst_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


class GvrV2ZeroCopyCheck:
    """Fast Stage-0 scan + UTCCP K-scale pre-transpose (overlapped with Stage-1 P1 via PDL)."""

    def __init__(self, num_ctas: int = 148) -> None:
        self.num_ctas = num_ctas

    @cute.jit
    def __call__(
        self,
        ks: cute.Tensor,
        ks_utccp: cute.Tensor,
        bad_key: cute.Tensor,
        miss_queue: cute.Tensor,
        keys: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        # Each CTA covers eight 128-key tiles per pass.
        blocks = cutlass.min((keys + 1023) // 1024, cutlass.Int32(self.num_ctas))
        blocks = cutlass.max(blocks, cutlass.Int32(1))
        self.kernel(ks, ks_utccp, bad_key, miss_queue, keys).launch(
            grid=(blocks, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        ks: cute.Tensor,
        ks_utccp: cute.Tensor,
        bad_key: cute.Tensor,
        miss_queue: cute.Tensor,
        keys: cutlass.Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()
        bid = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warp = tid >> 5
        lane = tid & 31
        gwarp = bid * 8 + warp
        blocks = cute.arch.grid_dim()[0]
        g_warps = blocks * 8
        ks_ut_ptr = ks_utccp.iterator.toint()

        bmax = cutlass.Int32(0)
        full_blks = keys >> 7
        num_blks = (keys + 127) >> 7
        blk = gwarp
        while blk < full_blks:
            base = blk << 7
            v0 = ks[base + lane]
            v1 = ks[base + 32 + lane]
            v2 = ks[base + 64 + lane]
            v3 = ks[base + 96 + lane]
            bmax = _bmax_4words(v0, v1, v2, v3, bmax)
            _st_v4_u32_global(
                ks_ut_ptr + (cutlass.Int64(base + (lane << 2)) << cutlass.Int64(2)),
                v0,
                v1,
                v2,
                v3,
            )
            blk = blk + g_warps

        while blk < num_blks:
            base = blk << 7
            i0 = base + lane
            i1 = base + 32 + lane
            i2 = base + 64 + lane
            i3 = base + 96 + lane
            v0 = ks[i0] if i0 < keys else cutlass.Int32(0)
            v1 = ks[i1] if i1 < keys else cutlass.Int32(0)
            v2 = ks[i2] if i2 < keys else cutlass.Int32(0)
            v3 = ks[i3] if i3 < keys else cutlass.Int32(0)
            bmax = _bmax_4words(v0, v1, v2, v3, bmax)
            _st_v4_u32_global(
                ks_ut_ptr + (cutlass.Int64(base + (lane << 2)) << cutlass.Int64(2)),
                v0,
                v1,
                v2,
                v3,
            )
            blk = blk + g_warps

        for sh in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(bmax, offset=1 << sh)
            if other > bmax:
                bmax = other

        smem = SmemAllocator()
        s_wmax = smem.allocate_tensor(
            element_type=cutlass.Int32, layout=cute.make_layout((8,)), byte_alignment=16
        )
        if lane == 0:
            s_wmax[warp] = bmax
        cute.arch.sync_threads()

        if tid == 0:
            cmax = s_wmax[0]
            for w_i in cutlass.range_constexpr(1, 8):
                v = s_wmax[w_i]
                if v > cmax:
                    cmax = v
            bad_key[16 + bid] = cmax
            if bid == 0:
                bad_key[2] = blocks
                miss_queue[0] = cutlass.Int32(0)


GvrV2ZeroCopyCheck.kernel.set_name_prefix(
    GvrV2ZeroCopyCheck.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
