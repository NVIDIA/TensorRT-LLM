# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
"""Use the Step-5 warp-MMA projection order and multicast each BF16 output tile."""

from __future__ import annotations

import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack

from tensorrt_llm._torch.kernels.blackwell.low_m_mma_gemm import LowMMmaGemmKernel, _g2r_atom

from . import step5_lamport as lam
from . import step5_push_gemm as gemm

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator


class Step5WarpPush(LowMMmaGemmKernel):
    """Use a shared tile for the warp-MMA output so that each multicast store writes 16 bytes."""

    def __init__(self, rows: int, world: int, use_pdl: bool):
        if not (world == 4 and 2 <= rows <= 8 or world == 8 and 2 <= rows <= 16):
            raise ValueError(f"No warp-MMA push tactic for TP{world}, rows={rows}")
        super().__init__(
            num_rows=rows,
            k_extent=12288 // world,
            k_warps=16 if world == 4 else 4 if rows <= 8 else 8,
            use_pdl=use_pdl,
            n_bf16=4096,
            n_tiles_bf16=4,
            swap_ab=rows <= 8,
            release_after_wait=True,
        )
        self.world = world

    @cute.jit
    def _finish(
        self, gC: cute.Tensor, gC2: cute.Tensor, row, out_col, value: Float32, out_factor: Float32
    ) -> None:
        gC[row, out_col % self.max_cols] = value.to(BFloat16)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        mc: Int64,
        flags: Int64,
        rank: Int32,
        stream,
    ):
        load_x = _g2r_atom(BFloat16, streaming=False)
        load_w = _g2r_atom(BFloat16, streaming=True)
        self.kernel(x, weight, mc, flags, rank, load_x, load_w).launch(
            grid=(self.bf16_ctas, 1, 1),
            block=(32 * self.k_warps, 1, 1),
            smem=(4 * self.k_warps + 2) * 16 * self.max_cols,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        mc: Int64,
        flags: Int64,
        rank: Int32,
        load_x: cute.CopyAtom,
        load_w: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = SmemAllocator()
        red = smem.allocate_tensor(
            Float32,
            cute.make_layout(
                (self.k_warps, 16, self.max_cols), stride=(16 * self.max_cols, self.max_cols, 1)
            ),
            byte_alignment=16,
        )
        tile = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((16, self.max_cols), stride=(self.max_cols, 1)),
            byte_alignment=16,
        )
        # The BF16 specialization removes the FP8, convolution, and split-K arguments.
        self._cta(
            x,
            x,
            x,
            x,
            x,
            x,
            weight,
            tile,
            tile,
            x,
            x,
            x,
            x,
            red,
            red,
            red,
            load_x,
            load_x,
            load_w,
            load_w,
            tid,
            cta,
            0,
            False,
        )
        cute.arch.sync_threads()
        if tid < self.num_rows * self.n_tiles_bf16:
            cur, _, nbytes, _ = lam.ld_volatile_v4(flags)
            col = cta * self.max_cols + (tid % self.n_tiles_bf16) * 8
            addr = lam.push_slot(
                Int64(0),
                mc,
                cur,
                nbytes,
                tid // self.n_tiles_bf16,
                rank,
                col,
                self.world,
                4096,
                True,
            )
            v = gemm._load_shared_u32x4(tile.iterator + tid * 8)
            lam.push_v4(addr, v[0], v[1], v[2], v[3], True)


Step5WarpPush.kernel.set_name_prefix(
    Step5WarpPush.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def compile_warp(rows: int, world: int, use_pdl: bool):
    k = 12288 // world
    x = torch.empty((rows, k), device="cuda", dtype=torch.bfloat16)
    w = torch.empty((4096, k), device="cuda", dtype=torch.bfloat16)
    return cute.compile(
        Step5WarpPush(rows, world, use_pdl),
        from_dlpack(x, assumed_align=32),
        from_dlpack(w, assumed_align=32),
        Int64(0),
        Int64(0),
        Int32(0),
        lam._stream(),
    )


def run_warp(compiled, x: torch.Tensor, w_t: torch.Tensor, ws):
    compiled(
        from_dlpack(x.detach(), assumed_align=32),
        from_dlpack(w_t.t().detach(), assumed_align=32),
        Int64(ws._mc_ptr),
        Int64(ws._ctl_ptr),
        Int32(ws.rank),
        lam._stream(),
    )
