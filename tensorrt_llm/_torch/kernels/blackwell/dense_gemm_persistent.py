# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This file is copied and modified from cutlass example https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py

from typing import Literal, Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils

from ...cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
    from cutlass import testing
else:
    import cutlass.cute.testing as testing
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.cute.nvgpu.common import CacheEvictionPriority
except ImportError:
    CacheEvictionPriority = None
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .argmax_epilogue import (
    GREEDY_TEMPERATURE_THRESHOLD,
    LOG2_E,
    argmax_add_base_fold_fast_row,
    argmax_fold_bf16x2_row,
    argmax_fold_gumbel_row,
    argmax_red_max,
    i64_hi_u32,
    i64_lo_u32,
    ldg_bf16x8_4rows_to_smem,
    ldg_bf16x8_to_smem,
)
from .custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from .utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    is_power_of_2,
    wait_for_tmem_alloc,
)


def _identity_epilogue_op(x):
    return x


_NO_ALLOCATE_KWARGS = (
    {"l1c_evict_priority": CacheEvictionPriority.NO_ALLOCATE}
    if CacheEvictionPriority is not None
    else {}
)


@dsl_user_op
def _atomic_max_shared_u32(ptr, value, *, loc=None, ip=None):
    """Atomically maximize a positive-float bit pattern in shared memory."""
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                ptr.toint(loc=loc, ip=ip).ir_value(),
                cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.max.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_u32(value, *, loc=None, ip=None):
    return cutlass.Uint32(llvm.bitcast(T.i32(), cutlass.Float32(value).ir_value(loc=loc, ip=ip)))


@dsl_user_op
def _u32_as_f32(value, *, loc=None, ip=None):
    return cutlass.Float32(llvm.bitcast(T.f32(), cutlass.Uint32(value).ir_value(loc=loc, ip=ip)))


@dsl_user_op
def _round_up_ue8m0(value, *, loc=None, ip=None):
    """Convert positive FP32 to UE8M0 with round-toward-positive-infinity."""
    packed = llvm.inline_asm(
        T.i16(),
        [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
        "cvt.rp.satfinite.ue8m0x2.f32 $0, 0f00000000, $1;",
        "=h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint8(
        llvm.inline_asm(
            T.i32(),
            [packed],
            "mov.b32 $0, { $1, 0 };",
            "=r,h",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _compute_stages(
    tiled_mma: cute.TiledMma,
    mma_tiler_mnk: Tuple[int, int, int],
    a_dtype: Type[cutlass.Numeric],
    b_dtype: Type[cutlass.Numeric],
    c_dtype: Type[cutlass.Numeric],
    smem_capacity: int,
    occupancy: int,
    use_tma_store: bool,
    c_smem_layout: Union[cute.Layout, None],
    skip_c_smem: bool = False,
    extra_smem_bytes: int = 0,
) -> Tuple[int, int, int]:
    """Computes the number of stages for A/B/C operands based on heuristics."""
    num_acc_stage = 2
    use_c_smem = use_tma_store and not skip_c_smem
    num_c_stage = 2 if use_c_smem else 0

    a_smem_layout_stage_one = utils.sm100.make_smem_layout_a(tiled_mma, mma_tiler_mnk, a_dtype, 1)
    b_smem_layout_staged_one = utils.sm100.make_smem_layout_b(tiled_mma, mma_tiler_mnk, b_dtype, 1)

    ab_bytes_per_stage = cute.size_in_bytes(a_dtype, a_smem_layout_stage_one) + cute.size_in_bytes(
        b_dtype, b_smem_layout_staged_one
    )
    mbar_helpers_bytes = 1024

    c_bytes_per_stage = (
        cute.size_in_bytes(c_dtype, c_smem_layout)
        if (use_c_smem and c_smem_layout is not None)
        else 0
    )
    c_bytes = c_bytes_per_stage * num_c_stage
    align_slack = (2048 if skip_c_smem else 0) + extra_smem_bytes

    num_ab_stage = (
        smem_capacity // occupancy - (mbar_helpers_bytes + align_slack + c_bytes)
    ) // ab_bytes_per_stage

    if use_c_smem and c_bytes_per_stage > 0:
        num_c_stage += max(
            0,
            (
                smem_capacity
                - occupancy * ab_bytes_per_stage * num_ab_stage
                - occupancy * (mbar_helpers_bytes + align_slack + c_bytes)
            )
            // (occupancy * c_bytes_per_stage),
        )
    return num_acc_stage, num_ab_stage, num_c_stage


class PersistentDenseGemmKernel:
    """Persistent batched dense GEMM (C = A x B) for Blackwell SM100 using CuTe DSL.

    Supports BF16/FP16 inputs with FP32 accumulator and BF16/FP16 output.

    Notes:
        - A and B tensor must have the same data type.
        - Supported A/B data types: Float16, BFloat16, TFloat32, Float8E4M3FN,
          Float8E5M2, Int8, Uint8
        - Supported accumulator: Float32, Float16, Int32
        - MMA tiler M: 64/128 (1CTA) or 128/256 (2CTA)
        - MMA tiler N: 32-256, step 32
        - Cluster M must be multiple of 2 if 2CTA
        - Cluster M*N <= 16, positive powers of 2
        - argmax_out: Fuse row-wise BF16 argmax into the epilogue and emit 64-bit ordered keys
          via ``red.max.u64`` with zero logits writeback; implied by ``argmax_gumbel`` and
          ``argmax_add_base``.
        - argmax_add_base: Fuse ``argmax(base + bf16(acc))`` with a BF16 base tensor loaded
          through shared memory.
        - argmax_gumbel: Fuse exact Block-32/64 Gumbel-Max sampling (falling back to greedy
          argmax when ``temperature <= GREEDY_TEMPERATURE_THRESHOLD``).
        - argmax_mslots: Number of M-tile rows cached in shared memory before global flush
          (0 uses a single-register cache with zero shared-memory overhead).
    """

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        use_tma_store: bool = True,
        swizzle_size: int = 1,
        raster_along: Literal["m", "n"] = "m",
        split_k_slices: int = 1,
        fp8_quantize_1x128: bool = False,
        use_direct_split_k_reduce: bool = False,
        argmax_out: bool = False,
        argmax_add_base: bool = False,
        argmax_gumbel: bool = False,
        argmax_mslots: int = 8,
    ):
        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along = raster_along
        self.mma_tiler_mn = mma_tiler_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.use_tma_store = use_tma_store
        self.argmax_gumbel = argmax_gumbel
        self.argmax_add_base = argmax_add_base
        self.argmax_out = argmax_out or argmax_gumbel or argmax_add_base
        self.argmax_mslots = int(argmax_mslots)
        if self.argmax_gumbel and self.argmax_add_base:
            raise ValueError("argmax_gumbel cannot combine with argmax_add_base")
        if self.argmax_out and (fp8_quantize_1x128 or split_k_slices > 1 or not use_tma_store):
            raise ValueError(
                "argmax_out requires use_tma_store=True and cannot combine with "
                "fp8_quantize_1x128 or split_k_slices > 1"
            )
        if self.argmax_mslots < 0:
            raise ValueError(f"argmax_mslots must be >= 0, got {self.argmax_mslots}")
        self.arch = "sm_100"
        # Split-K: number of partitions of the K dimension.  The legacy mode
        # writes FP32 partials to a workspace and launches ``split_k_reduction``.
        # Rubin enables ``use_direct_split_k_reduce`` instead: scheduler L is
        # expanded by the split factor and each CTA atomically reduce-adds its
        # partial directly into a pre-zeroed final C tensor through TMA.
        if split_k_slices < 1:
            raise ValueError(f"split_k_slices must be >= 1, got {split_k_slices}")
        if use_direct_split_k_reduce and split_k_slices > 1 and not use_tma_store:
            raise ValueError("direct split-K reduction requires a TMA store epilogue")
        if split_k_slices > 1 and not use_direct_split_k_reduce:
            raise ValueError(
                "workspace split-K reduction is not wired up; use use_direct_split_k_reduce=True"
            )
        if fp8_quantize_1x128 and split_k_slices > 1:
            raise ValueError(
                "fp8_quantize_1x128 cannot be combined with split-K: the reduction "
                "would sum already-quantized partials"
            )
        if fp8_quantize_1x128 and mma_tiler_mn[1] % 128 != 0:
            raise ValueError(
                f"fp8_quantize_1x128 requires mma_tiler_mn[1] to be a multiple of 128, "
                f"got {mma_tiler_mn[1]}"
            )
        self.split_k_slices = split_k_slices
        self.use_direct_split_k_reduce = use_direct_split_k_reduce
        self.fp8_quantize_1x128 = fp8_quantize_1x128

        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilogue_warp_id)
        )
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3

    def _create_tiled_mma(self):
        return utils.sm100.make_trivial_tiled_mma(
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs."""
        tiled_mma = self._create_tiled_mma()

        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        if cutlass.const_expr(self.use_tma_store):
            self.epi_tile = utils.sm100.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )
        else:
            self.epi_tile = self.cta_tile_shape_mnk[:2]
        self.epi_tile_n = int(cute.size(self.epi_tile[1]))

        if self.argmax_out:
            if (
                self.c_layout != utils.LayoutEnum.ROW_MAJOR
                or self.c_dtype != cutlass.BFloat16
                or self.cta_tile_shape_mnk[0] != 128
                or int(cute.size(self.epi_tile[0])) != 128
                or self.epi_tile_n not in (32, 64)
            ):
                raise ValueError(
                    "argmax_out requires row-major BF16 with CTA M=128 and "
                    "128x32 or 128x64 epilogue tiles"
                )
            if self.argmax_add_base and (
                self.epi_tile_n != 32 or self.cta_tile_shape_mnk[1] % 128 != 0
            ):
                raise ValueError(
                    "argmax_add_base requires 128x32 epilogue tiles and CTA N divisible by 128"
                )

        c_smem_layout = None
        if cutlass.const_expr(self.use_tma_store and not self.argmax_out):
            c_smem_layout = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )

        self.smem_capacity = utils.get_smem_capacity_in_bytes()
        sbase_bytes = (self.cta_tile_shape_mnk[0] * 136 * 2) if self.argmax_add_base else 0
        sargmax_bytes = (self.argmax_mslots * 128 * 8) if self.argmax_out else 0
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = _compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.c_dtype,
            self.smem_capacity,
            self.occupancy,
            self.use_tma_store,
            c_smem_layout,
            skip_c_smem=self.argmax_out,
            extra_smem_bytes=sbase_bytes + sargmax_bytes,
        )
        if self.num_ab_stage < 1:
            raise ValueError(f"Insufficient shared memory for argmax_mslots={self.argmax_mslots}")

        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )

        self.c_smem_layout_staged = None
        if self.use_tma_store and not self.argmax_out:
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )

        self.num_tmem_alloc_cols = self._compute_num_tmem_alloc_cols(
            tiled_mma, self.mma_tiler, self.num_acc_stage, self.arch
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = _identity_epilogue_op,
        fp8_scale: Optional[cute.Tensor] = None,
        base_tensor: Optional[cute.Tensor] = None,
        argmax_tensor: Optional[cute.Tensor] = None,
        vocab_offset: cutlass.Int32 = cutlass.Int32(0),
        argmax_temps_tensor: Optional[cute.Tensor] = None,
        argmax_seeds_tensor: Optional[cute.Tensor] = None,
        argmax_offsets_tensor: Optional[cute.Tensor] = None,
    ):
        """Execute the GEMM operation."""
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = b.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")
        if cutlass.const_expr(self.argmax_out and epilogue_op is not _identity_epilogue_op):
            raise ValueError("argmax_out does not support custom epilogue_op")
        if cutlass.const_expr(self.argmax_out != (argmax_tensor is not None)):
            raise ValueError("argmax_out requires argmax_tensor and vice versa")
        if cutlass.const_expr(self.argmax_out):
            am_stride = (
                argmax_tensor.stride[0]
                if isinstance(argmax_tensor.stride, tuple)
                else argmax_tensor.stride
            )
            am_m = (
                argmax_tensor.shape[0]
                if isinstance(argmax_tensor.shape, tuple)
                else argmax_tensor.shape
            )
            am_contig = (isinstance(am_stride, int) and am_stride == 1) or (
                isinstance(am_m, int) and am_m == 1
            )
            if cutlass.const_expr(
                cute.rank(argmax_tensor) != 1
                or argmax_tensor.element_type != cutlass.Int64
                or not am_contig
            ):
                raise ValueError("argmax_tensor must be a 1D contiguous Int64 tensor")
            c_m = c.shape[0]
            if cutlass.const_expr(isinstance(am_m, int) and isinstance(c_m, int) and am_m < c_m):
                raise ValueError(f"argmax_tensor length ({am_m}) must be >= M ({c_m})")
        if cutlass.const_expr(self.argmax_add_base != (base_tensor is not None)):
            raise ValueError("argmax_add_base requires base_tensor and vice versa")
        if cutlass.const_expr(
            self.argmax_gumbel
            and (
                argmax_temps_tensor is None
                or argmax_seeds_tensor is None
                or argmax_offsets_tensor is None
            )
        ):
            raise ValueError(
                "argmax_gumbel requires argmax_temps_tensor, argmax_seeds_tensor, "
                "and argmax_offsets_tensor"
            )
        if cutlass.const_expr(
            not self.argmax_gumbel
            and (
                argmax_temps_tensor is not None
                or argmax_seeds_tensor is not None
                or argmax_offsets_tensor is not None
            )
        ):
            raise ValueError("Gumbel sampling tensors require argmax_gumbel=True")
        if cutlass.const_expr(
            self.argmax_out and not (isinstance(c.shape[2], int) and c.shape[2] == 1)
        ):
            raise ValueError("argmax_out requires static batch dimension L == 1")

        tiled_mma = self._create_tiled_mma()
        self._setup_attributes()

        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # Setup TMA load for A
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.TFloat32 if a.element_type is cutlass.Float32 else None),
        )

        # Setup TMA load for B
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=(cutlass.TFloat32 if b.element_type is cutlass.Float32 else None),
        )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

        # Setup TMA store for C
        tma_atom_c = None
        tma_tensor_c = None
        if cutlass.const_expr(self.use_tma_store and not self.argmax_out):
            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            c_store_op = cpasync.CopyBulkTensorTileS2GOp()
            if cutlass.const_expr(self.use_direct_split_k_reduce and self.split_k_slices > 1):
                c_store_op = cpasync.CopyReduceBulkTensorTileS2GOp()
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                c_store_op, c, epi_smem_layout, self.epi_tile
            )

        # Compute grid size
        self.tile_sched_params, grid = self._compute_grid(
            c,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            self.swizzle_size,
            self.raster_along,
            max_active_clusters,
        )

        # Launch the kernel
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c if (self.use_tma_store and not self.argmax_out) else c,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
            epilogue_op,
            fp8_scale,
            base_tensor,
            argmax_tensor,
            vocab_offset,
            argmax_temps_tensor,
            argmax_seeds_tensor,
            argmax_offsets_tensor,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )
        return

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
        fp8_scale: Optional[cute.Tensor],
        mBase: Optional[cute.Tensor],
        mArgmax: Optional[cute.Tensor],
        vocab_offset: cutlass.Int32,
        mArgmaxTemps: Optional[cute.Tensor],
        mArgmaxSeeds: Optional[cute.Tensor],
        mArgmaxOffsets: Optional[cute.Tensor],
    ):
        """GPU device kernel performing the Persistent batched GEMM computation."""
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        # Prefetch tma desc
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            if cutlass.const_expr(self.use_tma_store and not self.argmax_out):
                cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        # Setup cta/thread coordinates
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        _tmem_dealloc_barrier = None
        if cutlass.const_expr(not self.use_tma_store):
            _tmem_dealloc_barrier = pipeline.NamedBarrier(  # noqa: F841
                barrier_id=self.tmem_dealloc_sync_bar_id,
                num_threads=32 * len(self.epilogue_warp_id),
            )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        # Setup smem tensor A/B
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )

        # Compute multicast mask for A/B buffer full
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

        # Local_tile partition global tensors
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        cC_mnl = cute.make_identity_tensor(mC_mnl.shape)
        cC_mnl = cute.local_tile(
            cC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        # Partition global tensor for TiledMMA_A/B/C
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)
        tCcC = thr_mma.partition_C(cC_mnl)

        # Partition global/shared tensor for TMA load A/B
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Cluster wait before tensor memory alloc
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # Construct the scheduler
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
        )
        work_tile = tile_sched.initial_work_tile_info()

        # PDL: Wait for previous grid to finish
        griddepcontrol_wait()

        # Specialized TMA load warp
        if warp_idx == self.tma_warp_id:
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                # When split-K is active the scheduler L coordinate enumerates
                # ``batch * split_k_slices`` tiles.  A/B are indexed by the real
                # batch (``batch_idx``); the K-tile range is restricted to this
                # split's slice (``k_tile_begin .. k_tile_begin + k_tiles_this``).
                if cutlass.const_expr(self.split_k_slices > 1):
                    batch_idx = cur_tile_coord[2] // self.split_k_slices
                    split_idx = cur_tile_coord[2] % self.split_k_slices
                else:
                    batch_idx = cur_tile_coord[2]
                    split_idx = 0
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    batch_idx,
                )

                k_tile_begin, k_tiles_this = self._split_k_range(k_tile_cnt, split_idx)

                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()

                for k_tile in cutlass.range(0, k_tiles_this, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)

                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k_tile_begin + handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k_tile_begin + handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        mcast_mask=b_full_mcast_mask,
                    )

                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tiles_this:
                        peek_ab_empty_status = ab_producer.try_acquire()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            ab_producer.tail()

        # Specialized MMA warp
        if warp_idx == self.mma_warp_id:
            wait_for_tmem_alloc(tmem_alloc_barrier)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx

                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]

                ab_consumer.reset()
                peek_ab_full_status = cutlass.Boolean(1)
                if is_leader_cta:
                    peek_ab_full_status = ab_consumer.try_wait()

                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                # Reset ACCUMULATE for each new output tile
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                # split_k_slices == 1: iterate the full (dynamic) K-tile count,
                # exactly like the original kernel.  split_k_slices > 1: restrict
                # to this split's K-tile range (derived from the scheduler L
                # coordinate).
                if cutlass.const_expr(self.split_k_slices == 1):
                    k_tiles_this = k_tile_cnt
                else:
                    split_idx = cur_tile_coord[2] % self.split_k_slices
                    _, k_tiles_this = self._split_k_range(k_tile_cnt, split_idx)
                for k_tile in cutlass.range(0, k_tiles_this, 1, unroll=1):
                    if is_leader_cta:
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)

                        # Inner loop over kblocks within each K tile.
                        # Set ACCUMULATE=True after first gemm call to
                        # avoid clearing the accumulator on each sub-MMA.
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_crd = (None, None, kblock_idx, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblock_crd], tCrB[kblock_crd], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        handle.release()

                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tiles_this:
                            peek_ab_full_status = ab_consumer.try_wait()

                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            acc_pipeline.producer_tail(acc_producer_state)

        sC = None
        if cutlass.const_expr(self.use_tma_store and not self.argmax_out):
            sC = smem.allocate_tensor(
                element_type=self.c_dtype,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )
        sBase = None
        if cutlass.const_expr(self.argmax_add_base):
            # 128 rows x 128 cols BF16 (padded stride 136 avoids SMEM bank conflicts).
            sBase = smem.allocate_tensor(
                element_type=cutlass.BFloat16,
                layout=cute.make_layout((self.cta_tile_shape_mnk[0], 128), stride=(136, 1)),
                byte_alignment=128,
            )
        sArgmax = None
        if cutlass.const_expr(self.argmax_out and self.argmax_mslots > 0):
            sArgmax = smem.allocate_tensor(
                element_type=cutlass.Int64,
                layout=cute.make_layout((self.argmax_mslots, 128), stride=(128, 1)),
                byte_alignment=128,
            )
        sAmax = None
        if cutlass.const_expr(self.fp8_quantize_1x128):
            sAmax = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout(
                    (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1] // 128)
                ),
                byte_alignment=16,
            )

        # Specialized epilogue warps
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)

            wait_for_tmem_alloc(tmem_alloc_barrier)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            # -- Epilogue partition setup (TMA store path) --
            assert cutlass.const_expr(self.use_tma_store)
            if cutlass.const_expr(not self.argmax_out):
                assert tma_atom_c is not None and sC is not None

            # TMEM -> RMEM copy setup
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                self.c_layout,
                self.c_dtype,
                self.acc_dtype,
                epi_tile,
                use_2cta_instrs,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

            gC_mnl_epi = cute.flat_divide(tCgC[((None, None), 0, 0, None, None, None)], epi_tile)
            tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
            cC_mnl_epi = cute.flat_divide(tCcC[((None, None), 0, 0, None, None, None)], epi_tile)
            tTR_cC = thr_copy_t2r.partition_D(cC_mnl_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
            )

            if cutlass.const_expr(not self.argmax_out):
                # RMEM -> SMEM copy setup
                copy_atom_r2s = utils.sm100.get_smem_store_op(
                    self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                # SMEM -> GMEM TMA store setup
                sC_for_tma = cute.group_modes(sC, 0, 2)
                gC_for_tma = cute.group_modes(gC_mnl_epi, 0, 2)
                bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
                    tma_atom_c, 0, cute.make_layout(1), sC_for_tma, gC_for_tma
                )

                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * len(self.epilogue_warp_id),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage, producer_group=c_producer_group
                )
            else:
                am_best = cute.make_rmem_tensor((1,), cutlass.Int64)
                am_rows = cutlass.Int32(mC_mnl.shape[0])
                am_k_rows = cutlass.Int32(
                    mArgmax.shape[0] if isinstance(mArgmax.shape, tuple) else mArgmax.shape
                )
                if am_k_rows < am_rows:
                    am_rows = am_k_rows
                am_cols = cutlass.Int32(mC_mnl.shape[1])
                if cutlass.const_expr(self.argmax_add_base):
                    am_base_vec = cute.make_rmem_tensor((8, 4), cutlass.BFloat16)
                    am_base_flat = cute.make_tensor(am_base_vec.iterator, cute.make_layout(32))
                if cutlass.const_expr(self.argmax_mslots == 0):
                    am_best[0] = cutlass.Int64(0)
                    am_reg_tile_m = cute.make_rmem_tensor((1,), cutlass.Int32)
                    am_reg_tile_m[0] = cutlass.Int32(-1)
                else:
                    for am_mi in cutlass.range_constexpr(self.argmax_mslots):
                        sArgmax[am_mi, tidx] = cutlass.Int64(0)

            # -- Epilogue tile scheduling loop --
            while work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                output_l = cur_tile_coord[2]
                if cutlass.const_expr(self.use_direct_split_k_reduce and self.split_k_slices > 1):
                    output_l = output_l // self.split_k_slices
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    output_l,
                )
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

                num_tiles_executed = tile_sched.num_tiles_executed

                # Slice to per mma tile
                if cutlass.const_expr(not self.argmax_out):
                    bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]
                    bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                acc_stage_index = acc_consumer_state.index
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]

                epilog_threads = 32 * len(self.epilogue_warp_id)
                if cutlass.const_expr(self.argmax_out):
                    if cutlass.const_expr(self.argmax_mslots == 0):
                        if cur_tile_coord[0] != am_reg_tile_m[0]:
                            if am_reg_tile_m[0] >= cutlass.Int32(0) and am_best[0] != cutlass.Int64(
                                0
                            ):
                                prev_row = am_reg_tile_m[0] * self.cta_tile_shape_mnk[0] + tidx
                                if prev_row < am_rows:
                                    argmax_red_max(
                                        mArgmax.iterator.toint().to(cutlass.Int64)
                                        + cutlass.Int64(prev_row) * 8,
                                        am_best[0],
                                    )
                            am_best[0] = cutlass.Int64(0)
                            am_reg_tile_m[0] = cur_tile_coord[0]
                    else:
                        am_mslot = mma_tile_coord_mnl[0]
                        if am_mslot < cutlass.Int32(self.argmax_mslots):
                            am_best[0] = sArgmax[am_mslot, tidx]
                        else:
                            am_best[0] = cutlass.Int64(0)

                    am_tile_row = cur_tile_coord[0] * self.cta_tile_shape_mnk[0]
                    am_row = am_tile_row + tidx
                    am_tile_col = cur_tile_coord[1] * self.cta_tile_shape_mnk[1]
                    am_row_valid = am_row < am_rows

                    if cutlass.const_expr(self.argmax_add_base):
                        am_n_chunks = self.cta_tile_shape_mnk[1] // 128
                        # Pre-load chunk 0 of mBase into sBase before waiting on MMA.
                        self._load_argmax_base_chunk128(
                            mBase, sBase, am_tile_row, am_tile_col, am_rows, am_cols, tidx
                        )
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )
                        for am_ci in cutlass.range_constexpr(am_n_chunks):
                            am_chunk_col = am_tile_col + am_ci * 128
                            if cutlass.const_expr(am_ci > 0):
                                self._load_argmax_base_chunk128(
                                    mBase, sBase, am_tile_row, am_chunk_col, am_rows, am_cols, tidx
                                )
                                cute.arch.barrier(
                                    barrier_id=self.epilog_sync_bar_id,
                                    number_of_threads=epilog_threads,
                                )
                            for am_si in cutlass.range_constexpr(4):
                                subtile_idx = am_ci * 4 + am_si
                                tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                                cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                                if am_row_valid:
                                    am_values = cute.make_tensor(
                                        tTR_rAcc.iterator, cute.make_layout(32)
                                    )
                                    am_col = am_chunk_col + am_si * 32
                                    s_my_v = cute.zipped_divide(sBase[tidx, None], (8,))
                                    for am_v in cutlass.range_constexpr(4):
                                        cute.autovec_copy(
                                            s_my_v[None, am_si * 4 + am_v],
                                            am_base_vec[None, am_v],
                                        )
                                    argmax_add_base_fold_fast_row(
                                        am_values,
                                        am_base_flat,
                                        am_col,
                                        am_cols,
                                        vocab_offset,
                                        am_best,
                                        32,
                                    )
                            cute.arch.barrier(
                                barrier_id=self.epilog_sync_bar_id,
                                number_of_threads=epilog_threads,
                            )
                    else:
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        if cutlass.const_expr(self.argmax_gumbel):
                            g_temp = cutlass.Float32(0.0)
                            g_seed = cutlass.Int64(0)
                            g_offset = cutlass.Int64(0)
                            if am_row_valid:
                                g_temp = mArgmaxTemps[am_row]
                                g_seed = mArgmaxSeeds[am_row]
                                g_offset = mArgmaxOffsets[am_row]
                            g_sampled = g_temp > cutlass.Float32(GREEDY_TEMPERATURE_THRESHOLD)
                            g_inv_temp = cutlass.Float32(0.0)
                            if g_sampled:
                                g_inv_temp = cutlass.Float32(LOG2_E) / g_temp
                            g_seed_lo = i64_lo_u32(g_seed)
                            g_seed_hi = i64_hi_u32(g_seed)
                            g_off_lo = i64_lo_u32(g_offset)
                            g_off_hi = i64_hi_u32(g_offset)

                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                        for subtile_idx in cutlass.range(subtile_cnt):
                            tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                            if am_row_valid:
                                am_values = cute.make_tensor(
                                    tTR_rAcc.iterator, cute.make_layout(self.epi_tile_n)
                                )
                                am_col = am_tile_col + subtile_idx * self.epi_tile_n
                                if cutlass.const_expr(self.argmax_gumbel):
                                    if g_sampled:
                                        argmax_fold_gumbel_row(
                                            am_values,
                                            am_col,
                                            am_cols,
                                            vocab_offset,
                                            g_inv_temp,
                                            g_seed_lo,
                                            g_seed_hi,
                                            g_off_lo,
                                            g_off_hi,
                                            am_best,
                                            self.epi_tile_n,
                                        )
                                    else:
                                        argmax_fold_bf16x2_row(
                                            am_values,
                                            am_col,
                                            am_cols,
                                            am_best,
                                            self.epi_tile_n,
                                            vocab_offset=vocab_offset,
                                        )
                                else:
                                    argmax_fold_bf16x2_row(
                                        am_values,
                                        am_col,
                                        am_cols,
                                        am_best,
                                        self.epi_tile_n,
                                        vocab_offset=vocab_offset,
                                    )

                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                    if cutlass.const_expr(self.argmax_mslots > 0):
                        am_mslot = mma_tile_coord_mnl[0]
                        if am_mslot < cutlass.Int32(self.argmax_mslots):
                            sArgmax[am_mslot, tidx] = am_best[0]
                        elif am_row_valid:
                            argmax_red_max(
                                mArgmax.iterator.toint().to(cutlass.Int64)
                                + cutlass.Int64(am_row) * 8,
                                am_best[0],
                            )
                else:
                    # Wait for accumulator buffer full
                    acc_pipeline.consumer_wait(acc_consumer_state)

                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                    tTR_cC_tile = tTR_cC[(None, None, None, None, None, *mma_tile_coord_mnl)]
                    tTR_cC_tile = cute.group_modes(tTR_cC_tile, 3, cute.rank(tTR_cC_tile))

                    # Store accumulator to global memory in sub-tiles
                    subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                    num_prev_subtiles = (num_tiles_executed - 1) * subtile_cnt
                    if cutlass.const_expr(self.fp8_quantize_1x128):
                        assert sAmax is not None and fp8_scale is not None
                        for amax_idx in cutlass.range(tidx, cute.size(sAmax), epilog_threads):
                            sAmax[amax_idx] = cutlass.Uint32(0)
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                        # First pass: round the GEMM result to BF16 and collect one
                        # CTA-local amax for every 1x128 output block.
                        for subtile_idx in cutlass.range(subtile_cnt):
                            tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                            acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load().to(cutlass.BFloat16)
                            coord_vec = tiled_copy_r2s.retile(
                                tTR_cC_tile[(None, None, None, subtile_idx)]
                            )
                            for value_idx in cutlass.range_constexpr(cute.size(acc_vec.shape)):
                                coord = coord_vec[value_idx]
                                value = cutlass.Float32(acc_vec[value_idx])
                                if cute.elem_less(coord, mC_mnl.shape):
                                    local_m = coord[0] % self.cta_tile_shape_mnk[0]
                                    local_sf = (coord[1] % self.cta_tile_shape_mnk[1]) // 128
                                    value = cute.arch.fmax(value, -value)
                                    _atomic_max_shared_u32(
                                        sAmax.iterator
                                        + local_m * (self.cta_tile_shape_mnk[1] // 128)
                                        + local_sf,
                                        _f32_as_u32(value),
                                    )
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                    for subtile_idx in cutlass.range(subtile_cnt):
                        # Load accumulator from TMEM to RMEM
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                        # Convert to output type and apply epilogue op
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                        if cutlass.const_expr(self.fp8_quantize_1x128):
                            coord_vec = tiled_copy_r2s.retile(
                                tTR_cC_tile[(None, None, None, subtile_idx)]
                            )
                            quantized = cute.make_rmem_tensor(acc_vec.shape, self.c_dtype)
                            sf_bytes = fp8_scale
                            flat_k = mC_mnl.shape[1] * mC_mnl.shape[2]
                            sf_k_padded = ((flat_k + 31) // 32 + 3) // 4 * 4
                            for value_idx in cutlass.range_constexpr(cute.size(acc_vec.shape)):
                                coord = coord_vec[value_idx]
                                bf16_value = acc_vec[value_idx].to(cutlass.BFloat16)
                                if cute.elem_less(coord, mC_mnl.shape):
                                    local_m = coord[0] % self.cta_tile_shape_mnk[0]
                                    local_sf = (coord[1] % self.cta_tile_shape_mnk[1]) // 128
                                    amax_bits = sAmax[
                                        local_m * (self.cta_tile_shape_mnk[1] // 128) + local_sf
                                    ]
                                    amax = cute.arch.fmax(_u32_as_f32(amax_bits), 1.0e-10)
                                    sf_byte = _round_up_ue8m0(amax / 448.0)
                                    quant_exp = cutlass.Uint32(254) - cutlass.Uint32(sf_byte)
                                    if sf_byte == 0:
                                        quant_exp = cutlass.Uint32(127)
                                    quant_scale = _u32_as_f32(quant_exp << 23)
                                    quantized[value_idx] = (
                                        cutlass.Float32(bf16_value) * quant_scale
                                    ).to(self.c_dtype)
                                    if coord[1] % 128 == 0:
                                        sf_k_base = (coord[2] * mC_mnl.shape[1] + coord[1]) // 32
                                        for sf_replica in cutlass.range_constexpr(4):
                                            sf_k = sf_k_base + sf_replica
                                            byte_offset = (
                                                (
                                                    (
                                                        (coord[0] // 128) * (sf_k_padded // 4)
                                                        + sf_k // 4
                                                    )
                                                    * 32
                                                    + coord[0] % 32
                                                )
                                                * 4
                                                + (coord[0] % 128) // 32
                                            ) * 4 + sf_k % 4
                                            sf_bytes[byte_offset] = sf_byte
                            acc_vec = quantized.load()
                        else:
                            acc_vec = epilogue_op(acc_vec.to(self.c_dtype))
                        tRS_rC.store(acc_vec)

                        # Store to SMEM
                        c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])

                        # Fence and barrier
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                        # TMA store from SMEM to GMEM
                        if warp_idx == self.epilogue_warp_id[0]:
                            cute.copy(
                                tma_atom_c, bSG_sC[(None, c_buffer)], bSG_gC[(None, subtile_idx)]
                            )
                            c_pipeline.producer_commit()
                            c_pipeline.producer_acquire()
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                    # Release accumulator buffer
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

            if cutlass.const_expr(self.argmax_out):
                if cutlass.const_expr(self.argmax_mslots == 0):
                    if am_reg_tile_m[0] >= cutlass.Int32(0) and am_best[0] != cutlass.Int64(0):
                        am_row = am_reg_tile_m[0] * self.cta_tile_shape_mnk[0] + tidx
                        if am_row < am_rows:
                            argmax_red_max(
                                mArgmax.iterator.toint().to(cutlass.Int64)
                                + cutlass.Int64(am_row) * 8,
                                am_best[0],
                            )
                else:
                    am_cta_in_m = cute.arch.block_idx()[0] % cute.size(tiled_mma.thr_id.shape)
                    for am_mi in cutlass.range_constexpr(self.argmax_mslots):
                        am_v = sArgmax[am_mi, tidx]
                        if am_v != cutlass.Int64(0):
                            am_row = (
                                cutlass.Int32(am_mi) * cute.size(tiled_mma.thr_id.shape)
                                + am_cta_in_m
                            ) * self.cta_tile_shape_mnk[0] + tidx
                            if am_row < am_rows:
                                argmax_red_max(
                                    mArgmax.iterator.toint().to(cutlass.Int64)
                                    + cutlass.Int64(am_row) * 8,
                                    am_v,
                                )

            # Wait for C store complete and deallocate TMEM.
            # In argmax/Gumbel mode the four epilogue warps fold independently, so synchronize
            # them before warp 0 deallocates TMEM.
            if cutlass.const_expr(self.argmax_out):
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id,
                    number_of_threads=32 * len(self.epilogue_warp_id),
                )
            else:
                c_pipeline.producer_tail()

            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # PDL: Launch dependent kernels
        griddepcontrol_launch_dependents()

    @cute.jit
    def _load_argmax_base_chunk128(
        self,
        mBase: cute.Tensor,
        sBase: cute.Tensor,
        tile_row: cutlass.Int32,
        chunk_col: cutlass.Int32,
        am_rows: cutlass.Int32,
        am_cols: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Coalesced 128-bit load of a 128x128 BF16 base logit chunk into shared memory."""
        ld_row = tidx // 16
        ld_vec = tidx % 16
        base_g_ptr = mBase.iterator.toint().to(cutlass.Int64)
        base_row_bytes = cutlass.Int64(mBase.stride[0]) * 2
        aligned16 = ((base_g_ptr | base_row_bytes) & cutlass.Int64(15)) == cutlass.Int64(0)
        if chunk_col + 128 <= am_cols and aligned16:
            sbase_ptr = sBase.iterator.toint().to(cutlass.Uint32)
            sbase_row_bytes = cutlass.Uint32(136 * 2)
            col_bytes = cutlass.Int64(chunk_col + ld_vec * 8) * 2
            scol_bytes = cutlass.Uint32(ld_vec * 16)
            if tile_row + 128 <= am_rows:
                for g in cutlass.range_constexpr(4):
                    r0 = (g * 4 + 0) * 8 + ld_row
                    r1 = (g * 4 + 1) * 8 + ld_row
                    r2 = (g * 4 + 2) * 8 + ld_row
                    r3 = (g * 4 + 3) * 8 + ld_row
                    ldg_bf16x8_4rows_to_smem(
                        base_g_ptr + cutlass.Int64(tile_row + r0) * base_row_bytes + col_bytes,
                        base_g_ptr + cutlass.Int64(tile_row + r1) * base_row_bytes + col_bytes,
                        base_g_ptr + cutlass.Int64(tile_row + r2) * base_row_bytes + col_bytes,
                        base_g_ptr + cutlass.Int64(tile_row + r3) * base_row_bytes + col_bytes,
                        sbase_ptr + cutlass.Uint32(r0) * sbase_row_bytes + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r1) * sbase_row_bytes + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r2) * sbase_row_bytes + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r3) * sbase_row_bytes + scol_bytes,
                    )
            else:
                for ri in cutlass.range_constexpr(16):
                    r_loc = ri * 8 + ld_row
                    r_glb = tile_row + r_loc
                    if r_glb < am_rows:
                        ldg_bf16x8_to_smem(
                            base_g_ptr + cutlass.Int64(r_glb) * base_row_bytes + col_bytes,
                            sbase_ptr + cutlass.Uint32(r_loc) * sbase_row_bytes + scol_bytes,
                        )
        else:
            for ri in cutlass.range_constexpr(16):
                r_loc = ri * 8 + ld_row
                r_glb = tile_row + r_loc
                if r_glb < am_rows:
                    for k_idx in cutlass.range_constexpr(8):
                        c_loc = ld_vec * 8 + k_idx
                        c_glb = chunk_col + c_loc
                        if c_glb < am_cols:
                            sBase[r_loc, c_loc] = mBase[r_glb, c_glb]
                        else:
                            sBase[r_loc, c_loc] = cutlass.BFloat16(0.0)

    @cute.kernel
    def _split_k_reduction_kernel(
        self,
        gAcc: cute.Tensor,
        gC: cute.Tensor,
        cC: cute.Tensor,
        shape: cute.Shape,
        spatial_blocks: cutlass.Int32,
        thr_layout: cute.Layout,
        val_layout: cute.Layout,
        need_pred: cutlass.Constexpr,
        epilogue_op: cutlass.Constexpr,
    ):
        """Sum ``split_k_slices`` FP32 partials into the final output tile.

        ``gAcc`` is the FP32 workspace tiled as ``((TileM,TileN),(RestM,RestN,L))``
        with logical L = ``batch * split_k_slices``; ``gC`` is the output tiled the
        same way over its ``batch`` L slots; ``cC`` is the identity coordinate
        tensor for one (M, N) plane (rest mode ``(RestM, RestN)``).

        Modes [1..] of each rest group are addressed with a single *linear*
        coordinate (CuTe maps it through the layout iterator).  ``spatial_blocks``
        is ``RestM * RestN`` (blocks per batch).  Each CTA owns one output block:

            block_idx = bidx % spatial_blocks      # spatial (M, N) tile
            batch_idx = bidx // spatial_blocks     # output batch

        and the workspace slot for ``(block_idx, batch_idx, split)`` is

            acc_linear = block_idx + (batch_idx * split_k_slices + split) * spatial_blocks

        matching the GEMM, which writes split ``s`` of batch ``b`` to workspace
        L slot ``b * split_k_slices + s``.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        block_idx = bidx % spatial_blocks
        batch_idx = bidx // spatial_blocks

        # The workspace partials are read exactly once and never reused, so tag
        # the loads/stores NO_ALLOCATE to avoid polluting L1/L2.  The DSL chooses
        # the copy width from the provable pointer alignment; we keep the value
        # layout contiguous so it can widen when alignment allows.
        copy_atom_load = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            gAcc.element_type,
            **_NO_ALLOCATE_KWARGS,
        )
        copy_atom_store = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            gC.element_type,
            **_NO_ALLOCATE_KWARGS,
        )

        tiled_copy_acc = cute.make_tiled_copy_tv(copy_atom_load, thr_layout, val_layout)
        tiled_copy_c = cute.make_tiled_copy_tv(copy_atom_store, thr_layout, val_layout)

        thr_copy_acc = tiled_copy_acc.get_slice(tidx)
        thr_copy_c = tiled_copy_c.get_slice(tidx)

        # Output block (linear index over (RestM, RestN, batch)).
        blk_c = gC[((None, None), bidx)]
        blk_crd = cC[((None, None), block_idx)]
        thr_c = thr_copy_c.partition_S(blk_c)
        thr_crd = thr_copy_c.partition_S(blk_crd)

        frg_c = cute.make_fragment_like(thr_c)
        frg_acc = cute.make_fragment_like(thr_c, dtype=gAcc.element_type)
        frg_acc.fill(0.0)

        # Boundary predicate (only built when the tile does not evenly divide the
        # (M, N) plane).  When ``need_pred`` is False the fast path issues fully
        # vectorized, unpredicated 128-bit copies — this is the common case for
        # the shapes split-K targets (N a multiple of the tile, M tiled exactly).
        frg_pred = None
        if cutlass.const_expr(need_pred):
            frg_pred = cute.make_rmem_tensor(thr_crd.shape, cutlass.Boolean)
            for i in cutlass.range(cute.size(frg_pred), unroll_full=True):
                frg_pred[i] = cute.elem_less(thr_crd[i], shape)

        # Base workspace L slot for this (batch, block); advance by a constant
        # ``spatial_blocks`` stride per split instead of recomputing the index.
        acc_base = block_idx + batch_idx * self.split_k_slices * spatial_blocks
        for split in cutlass.range(self.split_k_slices, unroll=1):
            blk_acc = gAcc[((None, None), acc_base + split * spatial_blocks)]
            thr_acc = thr_copy_acc.partition_S(blk_acc)
            frg_acc_split = cute.make_fragment_like(thr_acc)
            if cutlass.const_expr(need_pred):
                cute.copy(copy_atom_load, thr_acc, frg_acc_split, pred=frg_pred)
            else:
                cute.copy(copy_atom_load, thr_acc, frg_acc_split)
            frg_acc.store(frg_acc_split.load() + frg_acc.load())

        acc_vec = epilogue_op(frg_acc.load())
        frg_c.store(acc_vec.to(gC.element_type))
        if cutlass.const_expr(need_pred):
            cute.copy(copy_atom_store, frg_c, thr_c, pred=frg_pred)
        else:
            cute.copy(copy_atom_store, frg_c, thr_c)

    @cute.jit
    def split_k_reduction(
        self,
        m_acc: cute.Tensor,
        m_c: cute.Tensor,
        stream: cuda.CUstream,
        m: cutlass.Constexpr = None,
        n: cutlass.Constexpr = None,
        epilogue_op: cutlass.Constexpr = lambda x: x,
        copy_bits: cutlass.Constexpr = 128,
    ):
        """Launch the split-K reduction over an FP32 workspace.

        Args:
            m_acc: FP32 workspace, logical shape ``(M, N, batch * split_k_slices)``.
            m_c: Output tensor, logical shape ``(M, N, batch)``.
            stream: CUDA stream.
            m, n: Static output dims, if known by the caller.  Used to decide at
                compile time whether boundary predication is needed (so the fast
                path can issue unpredicated vectorized copies).  If ``None``,
                predication is conservatively enabled.
            epilogue_op: Elementwise op applied to the FP32 sum before cast.
            copy_bits: Vectorization width for the universal copy (default 128b).
        """
        dtype = m_acc.element_type
        vector_size = copy_bits // dtype.width

        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
        val_layout = cute.make_ordered_layout((4, vector_size), order=(1, 0))
        tiler_mn, _ = cute.make_layout_tv(thr_layout, val_layout)

        # Tile the (M, N) plane; keep the L (batch * splits) mode as a separate dim.
        gAcc = cute.zipped_divide(m_acc, tiler_mn)  # ((TileM,TileN),(RestM,RestN,L))
        gC = cute.zipped_divide(m_c, tiler_mn)

        mn_shape = cute.select(m_c.shape, mode=[0, 1])
        id_c = cute.make_identity_tensor(mn_shape)
        cC = cute.zipped_divide(id_c, tiler=tiler_mn)  # ((TileM,TileN),(RestM,RestN))

        # If the TV tile divides the (M, N) plane exactly, no boundary
        # predication is needed and the kernel can issue fully-vectorized copies.
        # Decide at compile time from the caller-supplied static (m, n); if those
        # are unknown, conservatively predicate.
        tile_m = cute.size(tiler_mn, mode=[0])
        tile_n = cute.size(tiler_mn, mode=[1])
        if cutlass.const_expr(m is not None and n is not None):
            need_pred = (m % tile_m != 0) or (n % tile_n != 0)
        else:
            need_pred = True

        # Spatial (M, N) blocks per batch, and the total CTA grid (one per
        # output block per batch).
        spatial_blocks = cute.size(cC, mode=[1])
        num_blocks = cute.size(gC, mode=[1])
        self._split_k_reduction_kernel(
            gAcc,
            gC,
            cC,
            mn_shape,
            cutlass.Int32(spatial_blocks),
            thr_layout,
            val_layout,
            need_pred,
            epilogue_op,
        ).launch(
            grid=[num_blocks, 1, 1],
            block=[cute.size(thr_layout), 1, 1],
            stream=stream,
        )

    def _split_k_range(self, k_tile_cnt, split_idx):
        """Return ``(k_tile_begin, k_tiles_this_split)`` for a given split.

        Uses a balanced partition that spreads the remainder K tiles across
        the leading splits:

            begin = floor(k_tile_cnt * split_idx       / splits)
            end   = floor(k_tile_cnt * (split_idx + 1) / splits)

        ``split_idx`` is a runtime value; ``k_tile_cnt`` and ``self.split_k_slices``
        are compile-time constants, so this is pure integer arithmetic with no
        data-dependent branch.  For ``split_k_slices == 1`` the range collapses
        to the full ``[0, k_tile_cnt)`` and matches the original kernel exactly.
        """
        if cutlass.const_expr(self.split_k_slices == 1):
            # Keep static (compile-time) bounds so the mainloop unrolls exactly
            # as the original kernel does.
            return 0, k_tile_cnt
        splits = self.split_k_slices
        k_tile_begin = (k_tile_cnt * split_idx) // splits
        k_tile_end = (k_tile_cnt * (split_idx + 1)) // splits
        return k_tile_begin, k_tile_end - k_tile_begin

    def _compute_grid(
        self,
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        swizzle_size: int,
        raster_along: Literal["m", "n"],
        max_active_clusters: cutlass.Constexpr,
    ) -> Tuple[utils.PersistentTileSchedulerParams, Tuple[int, int, int]]:
        """Compute grid size using persistent tile scheduler."""
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        if self.use_direct_split_k_reduce and self.split_k_slices > 1:
            num_ctas_mnl = (
                num_ctas_mnl[0],
                num_ctas_mnl[1],
                num_ctas_mnl[2] * self.split_k_slices,
            )
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along == "m"
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        return tile_sched_params, grid

    @staticmethod
    def _compute_num_tmem_alloc_cols(
        tiled_mma: cute.TiledMma,
        mma_tiler: Tuple[int, int, int],
        num_acc_stage: int,
        arch: str = "sm_100",
    ) -> int:
        """Compute the number of tensor memory allocation columns."""
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage))
        tmem_arch = arch.removesuffix("a")
        num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=tmem_arch)
        return num_tmem_alloc_cols

    @staticmethod
    def check_supported_dtypes(
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        allow_mixed_ab: bool = False,
    ) -> bool:
        """Check if the dtypes are valid."""
        valid_ab_dtypes = {
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.TFloat32,
            cutlass.Uint8,
            cutlass.Int8,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }
        if a_dtype not in valid_ab_dtypes or b_dtype not in valid_ab_dtypes:
            return False
        if not allow_mixed_ab and a_dtype != b_dtype:
            return False
        if acc_dtype not in {cutlass.Float32, cutlass.Float16, cutlass.Int32}:
            return False

        acc_ab_compatibility = {
            cutlass.Float32: {
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.TFloat32,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },
            cutlass.Float16: {cutlass.Float16, cutlass.Float8E4M3FN, cutlass.Float8E5M2},
            cutlass.Int32: {cutlass.Uint8, cutlass.Int8},
        }
        if a_dtype not in acc_ab_compatibility.get(
            acc_dtype, set()
        ) or b_dtype not in acc_ab_compatibility.get(acc_dtype, set()):
            return False

        acc_c_compatibility = {
            cutlass.Float32: {
                cutlass.Float32,
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
                cutlass.Int32,
                cutlass.Int8,
                cutlass.Uint8,
            },
            cutlass.Float16: {cutlass.BFloat16, cutlass.Float16},
            cutlass.Int32: {
                cutlass.BFloat16,
                cutlass.Float16,
                cutlass.Float32,
                cutlass.Int32,
                cutlass.Int8,
                cutlass.Uint8,
            },
        }
        if c_dtype not in acc_c_compatibility.get(acc_dtype, set()):
            return False

        return True

    def check_mma_tiler_and_cluster_shape(self) -> None:
        """Raise when the configured MMA tiler or cluster shape is invalid."""
        if not self.is_valid_mma_tiler_and_cluster_shape(
            self.use_2cta_instrs,
            self.mma_tiler_mn,
            self.cluster_shape_mn,
        ):
            raise testing.CantImplementError(
                "Invalid MMA tiler, CTA mode, or cluster shape: "
                f"{self.mma_tiler_mn}, {self.use_2cta_instrs}, "
                f"{self.cluster_shape_mn}"
            )

    def check_tensor_alignment(
        self,
        m: int,
        n: int,
        k: int,
        batch_size: int,
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> None:
        """Raise when a tensor's contiguous dimension is not 16-byte aligned."""

        def is_aligned(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_contiguous_elements = 16 * 8 // dtype.width
            return tensor_shape[major_mode_idx] % num_contiguous_elements == 0

        if (
            not is_aligned(a_dtype, a_major == "m", (m, k, batch_size))
            or not is_aligned(b_dtype, b_major == "n", (n, k, batch_size))
            or not is_aligned(c_dtype, c_major == "m", (m, n, batch_size))
        ):
            raise testing.CantImplementError(
                "Invalid tensor alignment: "
                f"{m}, {n}, {k}, {batch_size}, {a_dtype}, {b_dtype}, "
                f"{c_dtype}, {a_major}, {b_major}, {c_major}"
            )

    def check_epilog_store_option(self, m: int, n: int) -> None:
        """Raise when a non-TMA epilogue cannot cover the problem exactly."""
        if self.use_tma_store:
            return

        cta_tile_shape_mn = (
            self.mma_tiler_mn[0] // (2 if self.use_2cta_instrs else 1),
            self.mma_tiler_mn[1],
        )
        if m % cta_tile_shape_mn[0] != 0 or n % cta_tile_shape_mn[1] != 0:
            raise testing.CantImplementError(
                f"Problem shape {m}, {n} must be divisible by CTA tile shape "
                f"{cta_tile_shape_mn} for non-TMA store"
            )

        m_per_swizzle = (m // cta_tile_shape_mn[0]) // self.cluster_shape_mn[0]
        n_per_swizzle = (n // cta_tile_shape_mn[1]) // self.cluster_shape_mn[1]
        if m_per_swizzle % self.swizzle_size != 0 or n_per_swizzle % self.swizzle_size != 0:
            raise testing.CantImplementError(
                f"Problem shape {m}, {n} must be divisible by swizzle size "
                f"{self.swizzle_size} for non-TMA store"
            )

    @staticmethod
    def is_valid_mma_tiler_and_cluster_shape(
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
    ) -> bool:
        """Check if the mma tiler and cluster shape are valid."""
        if not (
            (not use_2cta_instrs and mma_tiler_mn[0] in [64, 128])
            or (use_2cta_instrs and mma_tiler_mn[0] in [128, 256])
        ):
            return False
        if mma_tiler_mn[1] not in range(32, 257, 32):
            return False
        if cluster_shape_mn[0] % (2 if use_2cta_instrs else 1) != 0:
            return False
        if (
            cluster_shape_mn[0] * cluster_shape_mn[1] > 16
            or cluster_shape_mn[0] <= 0
            or cluster_shape_mn[1] <= 0
            or not is_power_of_2(cluster_shape_mn[0])
            or not is_power_of_2(cluster_shape_mn[1])
        ):
            return False
        return True

    @staticmethod
    def is_valid_tensor_alignment(
        m: int,
        n: int,
        k: int,
        batch_size: int,
        ab_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Check if the tensor alignment is valid (contiguous dim 16-byte aligned)."""

        def check_contiguous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        if (
            not check_contiguous_16B_alignment(ab_dtype, a_major == "m", (m, k, batch_size))
            or not check_contiguous_16B_alignment(ab_dtype, b_major == "n", (n, k, batch_size))
            or not check_contiguous_16B_alignment(c_dtype, c_major == "m", (m, n, batch_size))
        ):
            return False
        return True

    @staticmethod
    def can_implement(
        ab_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        m: int,
        n: int,
        k: int,
        batch_size: int,
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Check if the gemm can be implemented."""
        if not PersistentDenseGemmKernel.check_supported_dtypes(
            ab_dtype, ab_dtype, acc_dtype, c_dtype
        ):
            return False
        if not PersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(
            use_2cta_instrs, mma_tiler_mn, cluster_shape_mn
        ):
            return False
        if not PersistentDenseGemmKernel.is_valid_tensor_alignment(
            m, n, k, batch_size, ab_dtype, c_dtype, a_major, b_major, c_major
        ):
            return False
        # Check epilogue store alignment for non-TMA store
        # (TMA store handles OOB; we always use TMA store)
        return True

    @cute.jit
    def wrapper(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        batch_size: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Executes the wrapped GEMM kernel with dynamically shaped tensors.

        Args:
            m: The M dimension of the GEMM problem.
            n: The N dimension of the GEMM problem.
            k: The K dimension of the GEMM problem.
            batch_size: The batch dimension.
            a_ptr: Pointer to the A tensor (M x K x batch_size, row-major K).
            b_ptr: Pointer to the B tensor (N x K x batch_size, row-major K).
            c_tensor: Output tensor as cute.Tensor for TVM FFI stream detection.
            max_active_clusters: Maximum number of active clusters.
            stream: CUDA stream for the operation.
        """
        # m, k, batch_size with inner most dimension as k
        a_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_ordered_layout((m, k, batch_size), order=(1, 0, 2)),
        )
        # n, k, batch_size with inner most dimension as k
        b_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_ordered_layout(
                (n, k, batch_size),
                order=(1, 0, 2),
            ),
        )

        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
        )

    @cute.jit
    def wrapper_argmax(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        vocab_offset: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Execute dense GEMM with fused greedy row-argmax (zero logits writeback)."""
        a_tensor = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2))
        )
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)),
        )
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
            argmax_tensor=argmax_tensor,
            vocab_offset=vocab_offset,
        )

    @cute.jit
    def wrapper_argmax_base(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        base_row_stride: cutlass.Int64,
        vocab_offset: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        base_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Execute dense GEMM with fused ``argmax(base + bf16(acc))`` epilogue."""
        a_tensor = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2))
        )
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)),
        )
        base_tensor = cute.make_tensor(
            base_ptr, layout=cute.make_layout((m, n), stride=(base_row_stride, 1))
        )
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
            base_tensor=base_tensor,
            argmax_tensor=argmax_tensor,
            vocab_offset=vocab_offset,
        )

    @cute.jit
    def wrapper_argmax_gumbel(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        vocab_offset: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        temps_ptr: cute.Pointer,
        seeds_ptr: cute.Pointer,
        offsets_ptr: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Execute dense GEMM with exact Block-32/64 Gumbel-Max / greedy epilogue."""
        a_tensor = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2))
        )
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)),
        )
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        temps_tensor = cute.make_tensor(temps_ptr, layout=cute.make_layout(m))
        seeds_tensor = cute.make_tensor(seeds_ptr, layout=cute.make_layout(m))
        offsets_tensor = cute.make_tensor(offsets_ptr, layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
            argmax_tensor=argmax_tensor,
            vocab_offset=vocab_offset,
            argmax_temps_tensor=temps_tensor,
            argmax_seeds_tensor=seeds_tensor,
            argmax_offsets_tensor=offsets_tensor,
        )

    @cute.jit
    def wrapper_strided_fp8_quantized(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        batch_size: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_tensor: cute.Tensor,
        scale_tensor: cute.Tensor,
        a_stride_m: cutlass.Int32,
        a_stride_batch: cutlass.Int32,
        b_stride_n: cutlass.Int32,
        b_stride_batch: cutlass.Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Execute strided batched BF16 GEMM with fused FP8 quantization."""
        a_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_layout(
                (m, k, batch_size),
                stride=(a_stride_m, 1, a_stride_batch),
            ),
        )
        b_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_layout(
                (n, k, batch_size),
                stride=(b_stride_n, 1, b_stride_batch),
            ),
        )
        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
            fp8_scale=scale_tensor,
        )

    @cute.jit
    def wrapper_strided_c(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        batch_size: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        a_stride_m: cutlass.Int32,
        a_stride_batch: cutlass.Int32,
        b_stride_n: cutlass.Int32,
        b_stride_batch: cutlass.Int32,
        c_stride_m: cutlass.Int32,
        c_stride_batch: cutlass.Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """``wrapper_strided`` with C also built from a raw pointer plus explicit
        (M, batch) strides; the N stride is 1. The C element type comes from
        ``c_ptr`` (e.g. FP8, which DLPack cannot carry), and C may be a column
        slice of a wider buffer.
        """
        a_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_layout(
                (m, k, batch_size),
                stride=(a_stride_m, 1, a_stride_batch),
            ),
        )
        b_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_layout(
                (n, k, batch_size),
                stride=(b_stride_n, 1, b_stride_batch),
            ),
        )
        c_tensor = cute.make_tensor(
            c_ptr,
            layout=cute.make_layout(
                (m, n, batch_size),
                stride=(c_stride_m, 1, c_stride_batch),
            ),
        )
        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
        )

    @cute.jit
    def wrapper_strided(
        self,
        m: cutlass.Int32,
        n: cutlass.Int32,
        k: cutlass.Int32,
        batch_size: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_tensor: cute.Tensor,
        a_stride_m: cutlass.Int32,
        a_stride_batch: cutlass.Int32,
        b_stride_n: cutlass.Int32,
        b_stride_batch: cutlass.Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Executes the GEMM kernel with explicit A and B tensor strides.

        Like ``wrapper`` but allows non-contiguous A and B tensors by
        accepting the M/N and batch strides directly.  The K stride is
        assumed to be 1 for both operands (K innermost); callers must
        reject K-strided (e.g. transposed-view) operands.

        Args:
            m: The M dimension of the GEMM problem.
            n: The N dimension of the GEMM problem.
            k: The K dimension of the GEMM problem.
            batch_size: The batch dimension.
            a_ptr: Pointer to the A tensor data.
            b_ptr: Pointer to the B tensor data.
            c_tensor: Output tensor as cute.Tensor.
            a_stride_m: Stride of A along the M dimension (in elements).
            a_stride_batch: Stride of A along the batch dimension (in elements).
            b_stride_n: Stride of B along the N dimension (in elements).
            b_stride_batch: Stride of B along the batch dimension (in elements).
            max_active_clusters: Maximum number of active clusters.
            stream: CUDA stream for the operation.
        """
        # A with explicit strides: (M, K, batch_size), K stride = 1
        a_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_layout(
                (m, k, batch_size),
                stride=(a_stride_m, 1, a_stride_batch),
            ),
        )
        # B with explicit strides: (N, K, batch_size), K stride = 1
        b_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_layout(
                (n, k, batch_size),
                stride=(b_stride_n, 1, b_stride_batch),
            ),
        )

        self(
            a_tensor,
            b_tensor,
            c_tensor,
            max_active_clusters,
            stream,
        )


PersistentDenseGemmKernel.kernel.set_name_prefix(
    PersistentDenseGemmKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
