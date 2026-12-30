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
"""Step-5 SM103 attention projection with multicast stores and a fused consumer."""

from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack

from . import step5_lamport as lam
from . import step5_push_gemm as gemm
from .step5_comm_fp4_cute import HIDDEN, _ldg_v4_f32, _rmsnorm_and_nvfp4_epilogue
from .step5_mnnvl_ar_cute import THREADS, SmemAllocator, Step5MnnvlArRuntime
from .step5_warp_push import compile_warp, run_warp

MAX_ROWS = 128
_WARP_ROWS = {4: (2, 3, 4, 8), 8: (2, 3, 4, 8, 12, 16)}
_TC_ROWS = {
    4: range(12, MAX_ROWS + 1, 4),
    8: (20, 24, 28, 32, 36, 40, 48, 64, 72, 80, 88, 96, 112, 124, 128),
}


class Step5OprojPushFinish:
    """Each CTA reduces one row in rank order and applies the Step-5 epilogue."""

    def __init__(self, world: int, use_pdl: bool):
        self.world = world
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        own: Int64,
        flags: Int64,
        residual: Int64,
        weight: Int64,
        scale: Int64,
        out: Int64,
        quant: Int64,
        sf: Int64,
        rows: Int32,
        eps: Float32,
        stream,
    ):
        self.kernel(own, flags, residual, weight, scale, out, quant, sf, rows, eps).launch(
            grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        own: Int64,
        flags: Int64,
        residual: Int64,
        weight: Int64,
        scale: Int64,
        out: Int64,
        quant: Int64,
        sf: Int64,
        rows: Int32,
        eps: Float32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        sums = SmemAllocator().allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
        world: cutlass.Constexpr = self.world
        stride: cutlass.Constexpr = HIDDEN * 2

        # The producer releases this grid only after the previous consumer has completed.
        cur, dirty, nbytes, _, clear, _, _, _ = lam.lamport_state(flags)
        if cutlass.const_expr(self.use_pdl):
            lam.griddepcontrol_launch_dependents()
        # These values are independent of the projection producer.
        offset = Int64(tid) * 32
        res = residual + Int64(row) * (HIDDEN * 4) + offset
        preloaded = (
            _ldg_v4_f32(res),
            _ldg_v4_f32(res + 16),
            _ldg_v4_f32(weight + offset),
            _ldg_v4_f32(weight + offset + 16),
        )
        # The previous batch can have more rows than this one.
        previous = own + Int64(dirty) * Int64(nbytes)
        if clear == rows * (world * stride):
            first = previous + Int64(row * world) * stride + Int64(tid) * 16
            for r in cutlass.range_constexpr(world):
                lam.st_sentinel_v4(first + Int64(r * stride))
        else:
            lam.clear_stage(previous, clear, row * THREADS + tid, rows * THREADS)
        base = own + Int64(cur) * Int64(nbytes) + Int64(row * world) * stride + Int64(tid) * 16
        acc = lam.poll_reduce_v4(base, stride, world, world)
        # All producer CTAs must finish reading the flags before the last consumer rotates them.
        if cutlass.const_expr(self.use_pdl):
            lam.griddepcontrol_wait()
        cute.arch.sync_threads()
        if tid == 0:
            lam.arrive_finish(flags, rows, cur, nbytes, rows, world, HIDDEN, True)
        _rmsnorm_and_nvfp4_epilogue(
            row,
            tid,
            warp,
            lane,
            sums,
            acc[0],
            acc[1],
            acc[2],
            acc[3],
            acc[4],
            acc[5],
            acc[6],
            acc[7],
            residual,
            weight,
            scale,
            out,
            quant,
            sf,
            eps,
            True,
            True,
            False,
            preloaded,
        )


Step5OprojPushFinish.kernel.set_name_prefix(
    Step5OprojPushFinish.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def tactic_for(rows: int, world: int) -> gemm.SplitKTactic:
    """Use the full K extent to keep the accumulation order of the projection."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"Unsupported projection row count {rows}")
    # Two token tiles give 128 CTAs. Wider tiles leave less shared memory for the pipeline.
    bucket = (rows - 1) // 16
    stages = (12, 8, 10, 9, 8, 7, 7, 6) if world == 4 else (8, 8, 8, 8, 8, 6, 6, 6)
    return gemm.SplitKTactic(64, 8 * (bucket + 1), 1, stages[bucket])


def _tokens(x: torch.Tensor):
    return from_dlpack(x, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))


class Step5OprojPushRuntime:
    """Use a dedicated three-slot workspace. All ranks must run the same calls in stream order."""

    def __init__(self, mapping, max_rows: int = MAX_ROWS):
        self.world = int(mapping.tp_size)
        if self.world not in (4, 8):
            raise ValueError("Step-5 projection push requires TP4 or TP8")
        self.k = 12288 // self.world
        # The GEMM uses a global slot counter. The normal Step-5 AR uses one counter per row.
        if not 1 <= max_rows <= MAX_ROWS:
            raise ValueError(f"Projection push requires max_rows in [1, {MAX_ROWS}]")
        self.ws = Step5MnnvlArRuntime(mapping, max_rows=max_rows)
        self.compiled = {}
        self.ws._ctl[1].fill_(2)
        self.ws._ctl[2].fill_(self.ws.region_bytes)
        self.ws._ctl[3].fill_(1)
        self.device = self.ws.device
        self.use_pdl = self.ws.use_pdl
        ptr = Int64(1 << 20)
        self.finish = cute.compile(
            Step5OprojPushFinish(self.world, self.use_pdl),
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            Int32(1),
            Float32(1e-5),
            lam._stream(),
        )

    def warmup(self):
        """Compile all selected producers before CUDA graph capture."""
        for rows in _WARP_ROWS[self.world]:
            if rows <= self.ws.max_rows:
                self.compiled[rows] = compile_warp(rows, self.world, self.use_pdl)
        for rows in _TC_ROWS[self.world]:
            if rows <= self.ws.max_rows and rows not in self.compiled:
                self.compiled[rows] = gemm._compiled(
                    tactic_for(rows, self.world),
                    HIDDEN,
                    self.k,
                    self.k,
                    self.world,
                    True,
                    self.use_pdl,
                    self.device.index,
                )
        # TRTLLM_STEP5_OPROJ_PUSH_LOG=1 samples the first 85 rank-zero dispatches
        # to verify shape coverage. Leave it unset to avoid Python instrumentation.
        if self.ws.rank == 0 and os.environ.get("TRTLLM_STEP5_OPROJ_PUSH_LOG") == "1":
            self._log_first_layers()

    def _log_first_layers(self):
        """Count the first 85 calls on rank zero. Restore normal dispatch after the sample."""
        run = self.run
        counts = {}

        def sample(x, w_t, residual, weight, eps, scale):
            outputs = run(x, w_t, residual, weight, eps, scale)
            rows = x.shape[0]
            counts[rows] = counts.get(rows, 0) + 1
            if sum(counts.values()) == 85:
                del self.run
                print(
                    f"STEP5_OPROJ_PUSH tp={self.world} hits_by_rows={counts} "
                    f"input={tuple(x.shape)} weight={tuple(w_t.shape)} stride={w_t.stride()} "
                    f"dtype={w_t.dtype} norm={tuple(weight.shape)}/{weight.dtype} "
                    f"scale={tuple(scale.shape)}/{scale.dtype} "
                    f"capture={torch.cuda.is_current_stream_capturing()}",
                    flush=True,
                )
            return outputs

        self.run = sample

    def project(self, compiled, x: torch.Tensor, w_t: torch.Tensor, out: torch.Tensor):
        compiled(
            from_dlpack(w_t.t().detach(), assumed_align=32),
            _tokens(x.detach().as_strided((x.shape[0], self.k), (self.k, 1))),
            _tokens(out),
            Int32(x.shape[0]),
            Int64(0),
            Int64(self.ws._mc_ptr),
            Int64(self.ws._ctl_ptr),
            Int32(self.ws.rank),
            lam._stream(),
        )

    def run(
        self,
        x: torch.Tensor,
        w_t: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = x.shape[0]
        assert 1 <= rows <= self.ws.max_rows and x.shape[1] == self.k and x.is_contiguous()
        assert w_t.shape == (self.k, HIDDEN) and w_t.t().is_contiguous()
        assert x.dtype == w_t.dtype == torch.bfloat16
        assert residual.dtype == weight.dtype == scale.dtype == torch.float32
        assert residual.shape == (rows, HIDDEN) and residual.is_contiguous()
        assert weight.numel() == HIDDEN and weight.is_contiguous()
        assert scale.numel() >= 1
        compiled = self.compiled[rows]
        out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        quant = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, device=self.device)
        sf = torch.empty((rows * (HIDDEN // 16),), dtype=torch.uint8, device=self.device)
        # The producer uses the output layout. It stores data only in the multicast slots.
        if rows in _WARP_ROWS[self.world]:
            run_warp(compiled, x, w_t, self.ws)
        else:
            self.project(compiled, x, w_t, out)
        self.finish(
            Int64(self.ws._own_ptr),
            Int64(self.ws._ctl_ptr),
            Int64(residual.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(scale.data_ptr()),
            Int64(out.data_ptr()),
            Int64(quant.data_ptr()),
            Int64(sf.data_ptr()),
            Int32(rows),
            Float32(eps),
            lam._stream(),
        )
        return out, quant, sf
