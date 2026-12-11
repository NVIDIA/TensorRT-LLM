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

# This file is copied and modified from cutlass example https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py

from typing import Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from .argmax_epilogue import (GREEDY_TEMPERATURE_THRESHOLD, LOG2_E,
                              argmax_add_base_fold_fast_row,
                              argmax_fold_bf16x2_row, argmax_fold_gumbel_row,
                              argmax_red_max, i64_hi_u32, i64_lo_u32,
                              ldg_bf16x8_4rows_to_smem, ldg_bf16x8_to_smem)
from .custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from .mxfp8_streamk_gemm import reduce_streamk, streamk_grid, streamk_tile
from .ptx_helpers import _policy_evict_first, _policy_evict_last
from .utils import (TRTLLM_ENABLE_PDL, griddepcontrol_launch_dependents,
                    griddepcontrol_wait, is_power_of_2)


def _identity_epilogue_op(x):
    return x


@dsl_user_op
def _indexer_q_pack_fp4x4(value0: cutlass.Float32,
                          value1: cutlass.Float32,
                          value2: cutlass.Float32,
                          value3: cutlass.Float32,
                          *,
                          loc=None,
                          ip=None) -> cutlass.Uint16:
    """Pack four FP32 values with two native E2M1x2 conversions."""
    return cutlass.Uint16(
        llvm.inline_asm(
            cutlass.Uint16.mlir_type,
            [
                value0.ir_value(loc=loc, ip=ip),
                value1.ir_value(loc=loc, ip=ip),
                value2.ir_value(loc=loc, ip=ip),
                value3.ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b8 byte0, byte1;
                cvt.rn.satfinite.e2m1x2.f32 byte0, $2, $1;
                cvt.rn.satfinite.e2m1x2.f32 byte1, $4, $3;
                mov.b16 $0, {byte0, byte1};
            }""",
            "=h,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        ))


@dsl_user_op
def _q_rope_mul_add(a: cutlass.Float32,
                    b: cutlass.Float32,
                    c: cutlass.Float32,
                    d: cutlass.Float32,
                    *,
                    loc=None,
                    ip=None) -> cutlass.Float32:
    """Preserve the CUDA RoPE kernel's rounded product followed by FMA."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [value.ir_value(loc=loc, ip=ip) for value in (a, b, c, d)],
            "{ .reg .f32 product; mul.rn.f32 product, $3, $4; fma.rn.f32 $0, $1, $2, product; }",
            "=f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip))


@dsl_user_op
def _bf16x2_abs_max(a: cutlass.Uint32,
                    b: cutlass.Uint32,
                    *,
                    loc=None,
                    ip=None) -> cutlass.Uint32:
    """Lane-wise max(|a|, |b|) of two BF16 pairs; NaN wins and sign bits are meaningless."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [a.ir_value(loc=loc, ip=ip),
             b.ir_value(loc=loc, ip=ip)],
            "max.NaN.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip))


@cute.jit
def _absmax_tree_16(values: cute.Tensor,
                    base: cutlass.Constexpr) -> cutlass.Float32:
    """Balanced pairwise FP32 abs-max reduction tree over 16 consecutive elements."""
    a0 = cute.arch.fmax(
        cute.arch.fmax(
            cute.arch.fmax(values[base + 0].to(cutlass.Float32),
                           -values[base + 0].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 1].to(cutlass.Float32),
                           -values[base + 1].to(cutlass.Float32)),
        ),
        cute.arch.fmax(
            cute.arch.fmax(values[base + 2].to(cutlass.Float32),
                           -values[base + 2].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 3].to(cutlass.Float32),
                           -values[base + 3].to(cutlass.Float32)),
        ),
    )
    a1 = cute.arch.fmax(
        cute.arch.fmax(
            cute.arch.fmax(values[base + 4].to(cutlass.Float32),
                           -values[base + 4].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 5].to(cutlass.Float32),
                           -values[base + 5].to(cutlass.Float32)),
        ),
        cute.arch.fmax(
            cute.arch.fmax(values[base + 6].to(cutlass.Float32),
                           -values[base + 6].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 7].to(cutlass.Float32),
                           -values[base + 7].to(cutlass.Float32)),
        ),
    )
    a2 = cute.arch.fmax(
        cute.arch.fmax(
            cute.arch.fmax(values[base + 8].to(cutlass.Float32),
                           -values[base + 8].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 9].to(cutlass.Float32),
                           -values[base + 9].to(cutlass.Float32)),
        ),
        cute.arch.fmax(
            cute.arch.fmax(values[base + 10].to(cutlass.Float32),
                           -values[base + 10].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 11].to(cutlass.Float32),
                           -values[base + 11].to(cutlass.Float32)),
        ),
    )
    a3 = cute.arch.fmax(
        cute.arch.fmax(
            cute.arch.fmax(values[base + 12].to(cutlass.Float32),
                           -values[base + 12].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 13].to(cutlass.Float32),
                           -values[base + 13].to(cutlass.Float32)),
        ),
        cute.arch.fmax(
            cute.arch.fmax(values[base + 14].to(cutlass.Float32),
                           -values[base + 14].to(cutlass.Float32)),
            cute.arch.fmax(values[base + 15].to(cutlass.Float32),
                           -values[base + 15].to(cutlass.Float32)),
        ),
    )
    return cute.arch.fmax(cute.arch.fmax(a0, a1), cute.arch.fmax(a2, a3))


class Sm100BlockScaledPersistentDenseGemmKernel:
    """Implements batched matrix multiplication (C = A x SFA x B x SFB) with support for various data types
    and Blackwell GPU architectural features, including persistent tile scheduling and warp specialization.

    Notes:
        - In the current version, tensors A and B must have the same data type.
          For example, using Float8E4M3FN for A and Float8E5M2 for B is not supported.
        - Supported combinations of A/B data types, scale factor (SF) data types, and SF vector size:
            * MXF8:   A/B: Float8E5M2/Float8E4M3FN, SF: Float8E8M0FNU, sf_vec_size: 32
            * MXF4:   A/B: Float4E2M1FN,            SF: Float8E8M0FNU, sf_vec_size: 32
            * NVF4:   A/B: Float4E2M1FN,            SF: Float8E8M0FNU/Float8E4M3FN, sf_vec_size: 16
        - Supported accumulator data types:
            * Float32
        - Supported C data types:
            * Float32
            * Float16/BFloat16
            * Float8E4M3FN/Float8E5M2
        - Constraints:
            * MMA tiler M must be 128 or 256 (use_2cta_instrs).
            * MMA tiler N must be 64/128/192/256
            * Cluster shape M must be a multiple of 2 if MMA tiler M is 256.
            * Cluster shape M/N must be positive and a power of 2, with total cluster size <= 16.
            * Cluster shape M/N must be <= 4 for scale factor multicasts due to limited scale factor size.

    Example:
        >>> gemm = Sm100BlockScaledPersistentDenseGemmKernel(
        ...     sf_vec_size=16,
        ...     mma_tiler_mn=(256, 128),
        ...     cluster_shape_mn=(2, 1)
        ... )
        >>> gemm(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, max_active_clusters, stream)
    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        use_prefetch: bool = False,
        swizzle_size: int = 1,
        raster_along_m: bool = True,
        indexer_q_fusion: bool = False,
        indexer_transform_warps: int = 4,
        q_rope_fusion: bool = False,
        mxfp8_out: bool = False,
        q_fp8_amax: bool = False,
        q_fp8_only: bool = False,
        split_k: int = 1,
        use_sm107_mma: bool = False,
        reclaim_sc: bool = False,
        b_evict_first: bool = False,
        a_evict_first: bool = False,
        wide_fp8_epi: bool = False,
        early_pdl: bool = False,
        early_pdl_mode: int = 1,
        pdl_prefetch_b: int = 0,
        pdl_prefetch_a: int = 0,
        argmax_out: bool = False,
        argmax_add_base: bool = False,
        argmax_gumbel: bool = False,
        wide_argmax_epi: bool = False,
        argmax_mslots: int = 8,
        prewait_weight_k: int = 0,
        stream_k: bool = False,
        stream_k_planes: int = 3,
    ):
        """Initializes the configuration for a Blackwell dense GEMM kernel.

        This configuration includes several key aspects:

        1.  MMA Instruction Settings (tcgen05):
            - acc_dtype: Data types for MMA accumulator, always set to Float32
            - sf_vec_size: Scalefactor A/B vector size.
            - mma_tiler_mn: The (M, N) shape of the MMA instruction tiler.

        2.  Cluster Shape:
            - cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster.

        3.  Persistent tile scheduler:
            - swizzle_size: cluster-swizzle size for L2-locality (1 = no swizzle).
            - raster_along_m: cluster rasterization order (M-major when True).
            - split_k: number of K slices per output tile.

        Args:
            sf_vec_size (int): Scalefactor vector size.
            mma_tiler_mn (Tuple[int, int]): Shape of the Matrix Multiply-Accumulate (MMA) tile (M, N).
            cluster_shape_mn (Tuple[int, int]): Cluster dimensions (M, N) for parallel processing.
            swizzle_size (int): Tile-scheduler swizzle size in clusters (default 1).
            raster_along_m (bool): Tile-scheduler rasterization order (default M-major).
            mxfp8_out (bool): Quantize each BF16 output row's 32/64-column epilogue slices to
                MXFP8 into ``q_fp8_tensor`` with UE8M0 scales in ``out_scale_tensor``, laid
                out as the CUTLASS 128x4 activation scales of a ``[M, N * L]`` operand, and
                skip the BF16 store.
            q_fp8_amax (bool): With ``q_rope_fusion``, store only the unit-scale E4M3
                output into ``q_fp8_tensor`` (no BF16 store) and raise ``q_amax_tensor[0]``
                to the FP32 bits of the largest rotated BF16 magnitude (one atomic max per
                epilogue warp).
            q_fp8_only (bool): With ``q_rope_fusion``, store only the unit-scale E4M3
                output into ``q_fp8_tensor`` (no BF16 store, no amax); implied by
                ``q_fp8_amax``.
            split_k (int): Number of K slices per output tile (default 1). Each
                slice reduce-adds its partial into C through TMA, so callers
                must zero C before every launch. Fused epilogues require
                ``split_k=1``.
            use_sm107_mma (bool): Use SM107 K64 MXFP8 instructions, keeping the
                K128 pipeline stage and query epilogue unchanged.
            reclaim_sc (bool): Skip allocating the unused BF16 ``sC`` shared-memory stage
                when only FP8 output is stored, returning its SMEM to A/B stages.
            b_evict_first (bool): Mark TMA loads of B/SFB as L2 evict-first and A/SFA as
                L2 evict-last (for normal GEMMs where B holds streamed weights).
            a_evict_first (bool): Mark TMA loads of A/SFA as L2 evict-first and B/SFB as
                L2 evict-last (for swap-AB GEMMs where A holds streamed weights).
            wide_fp8_epi (bool): Use a 128x64 epilogue subtile for ``mxfp8_out`` or
                ``q_fp8_only`` to halve epilogue iterations and barriers.
            early_pdl (bool): Signal PDL dependent launches earlier than kernel exit
                (mode 1: after each warp's persistent tile loop; mode 2: immediately after
                ``griddepcontrol_wait``).
            early_pdl_mode (int): Early PDL mode (1 or 2) when ``early_pdl=True``.
            pdl_prefetch_b (int): Number of initial K-blocks of B/SFB to TMA-prefetch into
                L2 before ``griddepcontrol_wait`` (valid only when B is static weights).
            prewait_weight_k (int): Number of initial K-blocks of static B/SFB to load
                into the mainloop's SMEM pipeline before the PDL wait.
            pdl_prefetch_a (int): Number of initial K-blocks of A/SFA to TMA-prefetch into
                L2 before ``griddepcontrol_wait`` (valid only when A is static weights).
            argmax_out (bool): Fuse row-wise BF16 argmax into the epilogue and
                emit 64-bit ordered keys via ``red.max.u64`` with zero logits
                writeback; implied by ``argmax_gumbel`` and ``argmax_add_base``.
            argmax_add_base (bool): Fuse ``argmax(base + bf16(acc))`` with a
                BF16 base tensor pre-loaded through shared memory.
            argmax_gumbel (bool): Fuse exact Block-32/64 Gumbel-Max sampling
                (falling back to exact greedy argmax for rows with
                ``temperature <= 1e-4``).
            wide_argmax_epi (bool): Use a 128x64 epilogue tile for argmax /
                Gumbel-Max modes (halves TMEM loads and Philox calls).
            argmax_mslots (int): Number of M-tile rows cached in shared memory
                before global ``red.max.u64`` flush (0 uses a single-register
                per-M-tile cache with zero shared-memory overhead).
        """

        if use_sm107_mma and (not q_rope_fusion or sf_vec_size != 32):
            raise ValueError("SM107 MMA requires an MXFP8 query projection")
        if a_evict_first and b_evict_first:
            raise ValueError(
                "a_evict_first and b_evict_first are mutually exclusive")
        if early_pdl_mode not in (1, 2):
            raise ValueError(
                f"early_pdl_mode must be 1 or 2, got {early_pdl_mode}")
        if pdl_prefetch_a < 0 or pdl_prefetch_b < 0:
            raise ValueError("pdl_prefetch_a and pdl_prefetch_b must be >= 0")
        if prewait_weight_k and (prewait_weight_k < 0 or split_k != 1
                                 or not b_evict_first or early_pdl_mode == 2
                                 or use_prefetch):
            raise ValueError(
                "Incompatible mainloop options for pre-wait B loads")
        self.prewait_weight_k = prewait_weight_k if TRTLLM_ENABLE_PDL else 0
        self.use_sm107_mma = use_sm107_mma
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = sf_vec_size
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.use_prefetch = use_prefetch
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.indexer_q_fusion = indexer_q_fusion
        self.q_rope_fusion = q_rope_fusion
        self.mxfp8_out = mxfp8_out
        self.q_fp8_amax = q_fp8_amax
        self.q_fp8_only = q_fp8_only or q_fp8_amax
        self.argmax_gumbel = argmax_gumbel
        self.argmax_add_base = argmax_add_base
        self.argmax_out = argmax_out or argmax_gumbel or argmax_add_base
        self.wide_argmax_epi = wide_argmax_epi
        self.argmax_mslots = int(argmax_mslots)
        if self.argmax_gumbel and self.argmax_add_base:
            raise ValueError(
                "argmax_gumbel cannot combine with argmax_add_base")
        if self.argmax_out and (q_rope_fusion or indexer_q_fusion or mxfp8_out
                                or self.q_fp8_only or split_k > 1):
            raise ValueError(
                "argmax_out cannot combine with other fused epilogues or split_k"
            )
        if self.argmax_mslots < 0:
            raise ValueError(
                f"argmax_mslots must be >= 0, got {self.argmax_mslots}")
        if self.wide_argmax_epi and not (self.argmax_out
                                         and not self.argmax_add_base):
            raise ValueError(
                "wide_argmax_epi requires argmax_out=True and argmax_add_base=False"
            )
        self.reclaim_sc = bool(reclaim_sc)
        self.b_evict_first = bool(b_evict_first)
        self.a_evict_first = bool(a_evict_first)
        self.wide_fp8_epi = bool(wide_fp8_epi)
        self.early_pdl = (bool(early_pdl) and TRTLLM_ENABLE_PDL
                          and not indexer_q_fusion and not self.argmax_out)
        self.early_pdl_mode = int(early_pdl_mode) if self.early_pdl else 0
        self.pdl_prefetch_b = (int(pdl_prefetch_b) if
                               (TRTLLM_ENABLE_PDL and not indexer_q_fusion
                                and not self.argmax_out) else 0)
        self.pdl_prefetch_a = (int(pdl_prefetch_a) if
                               (TRTLLM_ENABLE_PDL and not indexer_q_fusion
                                and not self.argmax_out) else 0)
        self.indexer_transform_warps = indexer_transform_warps
        if split_k < 1:
            raise ValueError(f"split_k must be >= 1, got {split_k}")
        if indexer_q_fusion and split_k > 1:
            raise ValueError("The indexer-Q epilogue does not support split-K")
        if (mxfp8_out or q_rope_fusion) and split_k > 1:
            raise ValueError(
                "The MXFP8 and Q-RoPE epilogues do not support split-K")
        if stream_k and (split_k != 1 or prewait_weight_k or indexer_q_fusion
                         or q_rope_fusion or mxfp8_out or self.q_fp8_only
                         or self.argmax_out):
            raise ValueError(
                "Stream-K requires the plain FP32 partial epilogue")
        self.stream_k = stream_k
        self.stream_k_planes = stream_k_planes
        self.split_k = split_k
        if self.indexer_q_fusion and (sf_vec_size != 32 or mma_tiler_mn[0]
                                      != 128 or mma_tiler_mn[1] != 16
                                      or cluster_shape_mn != (1, 1)
                                      or indexer_transform_warps not in (4, 8)):
            raise ValueError(
                "The swapped indexer-Q epilogue currently requires "
                "MXF8, a 128x16 MMA tile, a 1x1 cluster, and 4 or 8 "
                "row-transform warps")
        self.cta_group = (tcgen05.CtaGroup.TWO
                          if self.use_2cta_instrs else tcgen05.CtaGroup.ONE)

        self.occupancy = 1
        # Set specialized warp ids
        self.epilog_warp_id = (
            0,
            1,
            2,
            3,
        )
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.indexer_extra_warp_id = tuple(
            range(self.tma_warp_id + 1, self.tma_warp_id + 1 +
                  indexer_transform_warps - 4)) if self.indexer_q_fusion else ()
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id,
             *self.indexer_extra_warp_id))
        # Set barrier id for cta sync, epilogue sync and tmem ptr sync
        self.cta_sync_bar_id = 0
        self.epilog_sync_bar_id = 1
        self.tmem_ptr_sync_bar_id = 2
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=self.threads_per_warp * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_ptr_sync_bar_id,
            num_threads=self.threads_per_warp * len(
                (self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

    def _split_k_range(self, k_block_cnt, l_coord):
        """Return ``(k_block_begin, k_blocks)`` of the split-K slice at scheduler L ``l_coord``.

        Slices take balanced ranges, ``[floor(k_block_cnt * s / split_k),
        floor(k_block_cnt * (s + 1) / split_k))`` for slice ``s = l_coord % split_k``,
        so any ``split_k <= k_block_cnt`` gives every slice at least one K block.
        """
        if cutlass.const_expr(self.split_k == 1):
            return 0, k_block_cnt
        split_idx = l_coord % self.split_k
        k_block_begin = (k_block_cnt * split_idx) // self.split_k
        k_block_end = (k_block_cnt * (split_idx + 1)) // self.split_k
        return k_block_begin, k_block_end - k_block_begin

    def _make_tiled_mma(self, shape, cta_group):
        if self.use_sm107_mma:
            import cutlass.utils.rubin_helpers as sm107_utils

            return sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype, self.b_dtype, self.a_major_mode,
                self.b_major_mode, self.sf_dtype, self.sf_vec_size, cta_group,
                shape)
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype,
            self.sf_vec_size, cta_group, shape[:2])

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B/SFA/SFB
        - Computing epilogue subtile
        - Setting up A/B/SFA/SFB/C stage counts in shared memory
        - Computing A/B/SFA/SFB/C shared memory layout
        - Computing tensor memory allocation columns
        """
        # Compute mma instruction shapes
        mma_inst_bits_k = 512 if self.use_sm107_mma else 256
        # (MMA_Tile_Shape_M, MMA_Tile_Shape_N, MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_bits_k // self.a_dtype.width,
        )
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk_sfb = (
            self.mma_inst_shape_mnk[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mnk[1], 128),
            self.mma_inst_shape_mnk[2],
        )

        tiled_mma = self._make_tiled_mma(self.mma_inst_shape_mnk,
                                         self.cta_group)

        tiled_mma_sfb = self._make_tiled_mma(self.mma_inst_shape_mnk_sfb,
                                             cute.nvgpu.tcgen05.CtaGroup.ONE)

        # Compute mma/cluster/tile shapes
        mma_inst_tile_k = 2 if self.use_sm107_mma else 4
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape, ),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape, ),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(
            self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        # Compute epilogue subtile
        if self.wide_argmax_epi:
            if (self.cta_tile_shape_mnk[0] != 128
                    or self.cta_tile_shape_mnk[1] % 64 != 0):
                raise ValueError(
                    "wide_argmax_epi requires CTA tile M=128 and N divisible by 64"
                )
            self.epi_tile = (128, 64)
        elif self.wide_fp8_epi and (self.mxfp8_out or self.q_fp8_only):
            self.epi_tile = (128, 64)
        else:
            self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
                self.cta_tile_shape_mnk,
                self.use_2cta_instrs,
                self.c_layout,
                self.c_dtype,
            )

        self.epi_tile_n = cute.size(self.epi_tile[1])
        if self.argmax_out:
            if (self.c_layout != utils.LayoutEnum.ROW_MAJOR
                    or self.c_dtype != cutlass.BFloat16
                    or self.cta_tile_shape_mnk[0] != 128
                    or cute.size(self.epi_tile[0]) != 128
                    or self.epi_tile_n not in (32, 64)):
                raise ValueError(
                    "argmax_out requires row-major BF16 with 128x32 or 128x64 epilogue tiles"
                )
            if self.argmax_add_base and (self.epi_tile_n != 32 or
                                         self.cta_tile_shape_mnk[1] % 64 != 0):
                raise ValueError(
                    "argmax_add_base requires 128x32 epilogue tiles and CTA N divisible by 64"
                )
        if self.q_rope_fusion and (self.indexer_q_fusion
                                   or self.sf_vec_size != 32 or self.c_layout
                                   != utils.LayoutEnum.ROW_MAJOR
                                   or self.c_dtype != cutlass.BFloat16
                                   or cute.size(self.epi_tile[0]) != 128
                                   or self.epi_tile_n not in (32, 64)):
            raise ValueError(
                "Q RoPE fusion requires row-major BF16 MXFP8 with 128x32/64-aligned epilogue tiles"
            )
        if self.mxfp8_out and (self.indexer_q_fusion or self.q_rope_fusion
                               or self.c_layout != utils.LayoutEnum.ROW_MAJOR
                               or self.c_dtype != cutlass.BFloat16
                               or cute.size(self.epi_tile[0]) != 128
                               or self.epi_tile_n not in (32, 64)):
            raise ValueError(
                "MXFP8 output requires row-major BF16 with 128x32/64 epilogue tiles"
            )
        if self.q_fp8_only and (not self.q_rope_fusion or self.mxfp8_out):
            raise ValueError("Q FP8-only output requires the Q RoPE fusion")
        expected_indexer_epi_n = min(self.mma_tiler[1], 32)
        if (self.indexer_q_fusion
                and (cute.size(self.epi_tile[0]) != 128
                     or self.epi_tile_n != expected_indexer_epi_n)):
            raise ValueError(
                f"Unexpected swapped indexer-Q epilogue tile {self.epi_tile}; "
                f"expected a 128-feature by {expected_indexer_epi_n}-token "
                "BF16 stage")

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory.
        # argmax_out never stages C to SMEM, so sC is reclaimed for sBase/sArgmax and A/B stages;
        # reclaim_sc similarly drops unused BF16 sC for mxfp8_out / q_fp8_only.
        # Pad sBase row stride to 72 BF16 elems (144 B) to avoid 8-way SMEM bank conflicts.
        self._skip_bf16_sc = bool(self.reclaim_sc
                                  and (self.mxfp8_out or self.q_fp8_only))
        self._add_base_sbase_elems = (self.cta_tile_shape_mnk[0] *
                                      72 if self.argmax_add_base else 0)
        sargmax_elems = self.argmax_mslots * 128 * 4 if self.argmax_out else 0
        self._argmax_sc_elems = (max(1, self._add_base_sbase_elems +
                                     sargmax_elems) if self.argmax_out else 0)
        argmax_extra_bytes = ((self._add_base_sbase_elems + sargmax_elems) *
                              2 if self.argmax_out else 0)
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.a_major_mode,
            self.b_dtype,
            self.b_major_mode,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.smem_capacity,
            self.occupancy,
            self.q_fp8_fusion,
            self._skip_bf16_sc or self.argmax_out,
            argmax_extra_bytes,
        )
        if self.num_ab_stage < 1:
            raise ValueError(
                f"Insufficient shared memory for argmax_mslots={self.argmax_mslots}"
            )

        # Compute A/B/SFA/SFB/C shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )
        self.q_fp8_smem_size = 0
        self.q_fp8_smem_layout = None
        if self.q_fp8_fusion:
            self.q_fp8_smem_layout = sm100_utils.make_smem_layout_epi(
                cutlass.Float8E4M3FN, self.c_layout, self.epi_tile,
                self.num_c_stage)
            self.q_fp8_smem_size = cute.cosize(self.q_fp8_smem_layout.outer)

        self.overlapping_accum = self.num_acc_stage == 1
        if self.indexer_q_fusion and self.overlapping_accum:
            raise ValueError(
                "The swapped indexer-Q transform-warp schedule requires at "
                "least two accumulator stages")
        # Scale storage covers the same K stage with either instruction width.
        sf_inst_tile_k = 4
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] //
                                  sf_atom_mn) * sf_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] //
                                  sf_atom_mn) * sf_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[
            1] * self.num_acc_stage if not self.overlapping_accum else self.cta_tile_shape_mnk[
                1] * 2 - self.num_sf_tmem_cols

        # Only when overlapping_accum is enabled, we need to release accumulator buffer early in epilogue
        self.iter_acc_early_release_in_epilogue = self.num_sf_tmem_cols // self.epi_tile_n

        # TODO: [alel] Currently set prefetch dist to num_ab_stage, we may have more options for prefetch dist auto tuning
        self.prefetch_dist = self.num_ab_stage

    @cute.jit
    def __call__(
        self,
        a_tensor: cute.Tensor,
        b_tensor: cute.Tensor,
        sfa_tensor: cute.Tensor,
        sfb_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        alpha: cute.Tensor,  # Single-element tensor containing alpha value
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = _identity_epilogue_op,
        packed_tensor: Optional[cute.Tensor] = None,
        indexer_scale_tensor: Optional[cute.Tensor] = None,
        position_ids_tensor: Optional[cute.Tensor] = None,
        cos_sin_cache_tensor: Optional[cute.Tensor] = None,
        q_fp8_tensor: Optional[cute.Tensor] = None,
        out_scale_tensor: Optional[cute.Tensor] = None,
        q_amax_tensor: Optional[cute.Tensor] = None,
        argmax_tensor: Optional[cute.Tensor] = None,
        argmax_base_tensor: Optional[cute.Tensor] = None,
        vocab_offset: cutlass.Int32 = cutlass.Int32(0),
        argmax_temps_tensor: Optional[cute.Tensor] = None,
        argmax_seeds_tensor: Optional[cute.Tensor] = None,
        argmax_offsets_tensor: Optional[cute.Tensor] = None,
    ):
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        Args:
            a_tensor (cute.Tensor): Input tensor A
            b_tensor (cute.Tensor): Input tensor B
            sfa_tensor (cute.Tensor): Scale factor tensor A
            sfb_tensor (cute.Tensor): Scale factor tensor B
            c_tensor (cute.Tensor): Output tensor C
            alpha (cute.Tensor): Single-element FP32 alpha scale tensor. In
                ``argmax_out`` mode, NVFP4 (``sf_vec_size == 16``) applies
                ``alpha`` before folding while MXFP8 (``sf_vec_size == 32``)
                ranks raw block-scaled accumulators assuming unit ``alpha == 1.0``.
            max_active_clusters (cutlass.Constexpr): Maximum number of active clusters
            stream (cuda.CUstream): CUDA stream for asynchronous execution
            epilogue_op (cutlass.Constexpr): Optional elementwise lambda function to apply to the output tensor

        Raises:
            TypeError: If input data types are incompatible with the MMA instruction.
        """
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: Type[cutlass.Numeric] = a_tensor.element_type
        self.b_dtype: Type[cutlass.Numeric] = b_tensor.element_type
        self.sf_dtype: Type[cutlass.Numeric] = sfa_tensor.element_type
        self.c_dtype: Type[cutlass.Numeric] = c_tensor.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(
            a_tensor).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(
            b_tensor).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c_tensor)
        self.q_fp8_fusion = q_fp8_tensor is not None
        if cutlass.const_expr(
                self.mxfp8_out
                and (q_fp8_tensor is None or out_scale_tensor is None)):
            raise ValueError(
                "MXFP8 output requires the E4M3 output and its scale tensor")
        if cutlass.const_expr(self.q_fp8_amax and
                              (q_fp8_tensor is None or q_amax_tensor is None)):
            raise ValueError(
                "Q FP8 amax output requires the E4M3 output and the amax word")
        if cutlass.const_expr(self.q_fp8_only and q_fp8_tensor is None):
            raise ValueError("Q FP8-only output requires the E4M3 output")
        if cutlass.const_expr(self.argmax_out and q_fp8_tensor is not None):
            raise ValueError("argmax_out cannot combine with q_fp8_tensor")
        if cutlass.const_expr(self.argmax_out
                              and epilogue_op is not _identity_epilogue_op):
            raise ValueError("argmax_out does not support custom epilogue_op")
        if cutlass.const_expr(self.argmax_out != (argmax_tensor is not None)):
            raise ValueError("argmax_out requires argmax_tensor and vice versa")
        if cutlass.const_expr(self.argmax_out):
            am_stride = (argmax_tensor.stride[0] if isinstance(
                argmax_tensor.stride, tuple) else argmax_tensor.stride)
            am_m = (argmax_tensor.shape[0] if isinstance(
                argmax_tensor.shape, tuple) else argmax_tensor.shape)
            am_contig = (isinstance(am_stride, int)
                         and am_stride == 1) or (isinstance(am_m, int)
                                                 and am_m == 1)
            if cutlass.const_expr(
                    cute.rank(argmax_tensor) != 1
                    or argmax_tensor.element_type != cutlass.Int64
                    or not am_contig):
                raise ValueError(
                    "argmax_tensor must be a 1D contiguous Int64 tensor")
            c_m = c_tensor.shape[0]
            if cutlass.const_expr(
                    isinstance(am_m, int) and isinstance(c_m, int)
                    and am_m < c_m):
                raise ValueError(
                    f"argmax_tensor length ({am_m}) must be >= M ({c_m})")
        if cutlass.const_expr(
                self.argmax_add_base != (argmax_base_tensor is not None)):
            raise ValueError(
                "argmax_add_base requires argmax_base_tensor and vice versa")
        if cutlass.const_expr(
                self.argmax_gumbel
                and (argmax_temps_tensor is None or argmax_seeds_tensor is None
                     or argmax_offsets_tensor is None)):
            raise ValueError(
                "argmax_gumbel requires argmax_temps_tensor, argmax_seeds_tensor, "
                "and argmax_offsets_tensor")
        if cutlass.const_expr(
                not self.argmax_gumbel and
            (argmax_temps_tensor is not None or argmax_seeds_tensor is not None
             or argmax_offsets_tensor is not None)):
            raise ValueError(
                "Gumbel sampling tensors require argmax_gumbel=True")
        if cutlass.const_expr(self.argmax_out
                              and not (isinstance(c_tensor.shape[2], int)
                                       and c_tensor.shape[2] == 1)):
            raise ValueError(
                "argmax_out requires static batch dimension L == 1")

        if cutlass.const_expr(
                self.indexer_q_fusion and
            (self.c_dtype != cutlass.BFloat16
             or self.c_layout != utils.LayoutEnum.COL_MAJOR
             or packed_tensor is None or indexer_scale_tensor is None
             or position_ids_tensor is None or cos_sin_cache_tensor is None)):
            raise ValueError(
                "The swapped indexer-Q epilogue requires a column-major BF16 "
                "GEMM boundary plus packed output, scale, position, and RoPE tensors"
            )
        if cutlass.const_expr(
                self.split_k > 1 and self.c_dtype
                not in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16)):
            raise ValueError("split_k > 1 needs an FP32, FP16 or BF16 output")

        # Check if input data types are compatible with MMA instruction
        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(
                f"Type must match: {self.a_dtype} != {self.b_dtype}")

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()

        # Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
        # ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            a_tensor.shape, self.sf_vec_size)
        sfa_tensor = cute.make_tensor(sfa_tensor.iterator, sfa_layout)

        # ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            b_tensor.shape, self.sf_vec_size)
        sfb_tensor = cute.make_tensor(sfb_tensor.iterator, sfb_layout)

        tiled_mma = self._make_tiled_mma(self.mma_inst_shape_mnk,
                                         self.cta_group)

        tiled_mma_sfb = self._make_tiled_mma(self.mma_inst_shape_mnk_sfb,
                                             cute.nvgpu.tcgen05.CtaGroup.ONE)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # Setup TMA load for A
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn,
                                                       tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged,
                                    (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # Setup TMA load for B
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn,
                                                       tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged,
                                    (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # Setup TMA load for SFA
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged,
                                      (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        # Setup TMA load for SFB
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mn, tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged,
                                      (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
            x = tma_tensor_sfb.stride[0][1]
            y = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)

            new_shape = ((tma_tensor_sfb.shape[0][0], ((2, 2), y)),
                         tma_tensor_sfb.shape[1], tma_tensor_sfb.shape[2])
            # Use right multiplication for ScaledBasis (3 * x instead of x * 3)
            x_times_3 = 3 * x
            new_stride = ((tma_tensor_sfb.stride[0][0], ((x, x), x_times_3)),
                          tma_tensor_sfb.stride[1], tma_tensor_sfb.stride[2])
            tma_tensor_sfb_new_layout = cute.make_layout(new_shape,
                                                         stride=new_stride)
            tma_tensor_sfb = cute.make_tensor(tma_tensor_sfb.iterator,
                                              tma_tensor_sfb_new_layout)

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size + sfa_copy_size +
                                   sfb_copy_size) * atom_thr_size

        # Setup TMA store for C (skipped when C is never written to SMEM/GMEM)
        tma_atom_c = None
        tma_tensor_c = c_tensor
        if cutlass.const_expr(not (self.argmax_out or self._skip_bf16_sc)):
            epi_smem_layout = cute.slice_(self.c_smem_layout_staged,
                                          (None, None, 0))
            c_store_op = cpasync.CopyBulkTensorTileS2GOp()
            if cutlass.const_expr(self.split_k > 1):
                c_store_op = cpasync.CopyReduceBulkTensorTileS2GOp()
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                c_store_op,
                c_tensor,
                epi_smem_layout,
                self.epi_tile,
            )
        tma_atom_q_fp8 = None
        tma_tensor_q_fp8 = None
        if cutlass.const_expr(self.q_fp8_fusion):
            tma_atom_q_fp8, tma_tensor_q_fp8 = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q_fp8_tensor,
                cute.slice_(self.q_fp8_smem_layout, (None, None, 0)),
                self.epi_tile)

        # Compute grid size
        self.tile_sched_params, grid = self._compute_grid(
            c_tensor,
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            max_active_clusters,
            self.swizzle_size,
            self.raster_along_m,
            self.split_k,
        )

        if cutlass.const_expr(self.stream_k):
            grid = (*self.cluster_shape_mn, max_active_clusters)

        self.buffer_align_bytes = 1024
        self._sc_mem_elems = (self._argmax_sc_elems if self.argmax_out else
                              (1 if self._skip_bf16_sc else cute.cosize(
                                  self.c_smem_layout_staged.outer)))

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64,
                                                   self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64,
                                                    self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64,
                                                    self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64,
                                                     self.num_acc_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # (EPI_TILE_M, EPI_TILE_N, STAGE), or reclaimed sBase/sArgmax storage
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    self._sc_mem_elems,
                ],
                self.buffer_align_bytes,
            ]
            sQFp8: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN,
                                     self.q_fp8_smem_size],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype,
                    cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype,
                    cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype,
                                     cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype,
                                     cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            packed_tensor,
            indexer_scale_tensor,
            position_ids_tensor,
            cos_sin_cache_tensor,
            tma_atom_q_fp8,
            tma_tensor_q_fp8,
            out_scale_tensor,
            q_amax_tensor,
            argmax_tensor,
            argmax_base_tensor,
            vocab_offset,
            argmax_temps_tensor,
            argmax_seeds_tensor,
            argmax_offsets_tensor,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.q_fp8_smem_layout,
            self.epi_tile,
            self.tile_sched_params,
            epilogue_op,
            alpha,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )
        return

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        mPacked_nml: Optional[cute.Tensor],
        mIndexerScale_nml: Optional[cute.Tensor],
        mPositionIds: Optional[cute.Tensor],
        mCosSinCache: Optional[cute.Tensor],
        tma_atom_q_fp8: Optional[cute.CopyAtom],
        mQFp8: Optional[cute.Tensor],
        mOutScale: Optional[cute.Tensor],
        mQAmax: Optional[cute.Tensor],
        mArgmax: Optional[cute.Tensor],
        mArgmaxBase: Optional[cute.Tensor],
        vocab_offset: cutlass.Int32,
        mArgmaxTemps: Optional[cute.Tensor],
        mArgmaxSeeds: Optional[cute.Tensor],
        mArgmaxOffsets: Optional[cute.Tensor],
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        q_fp8_smem_layout: Optional[cute.ComposedLayout],
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(not (self.argmax_out or self._skip_bf16_sc)):
                cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(self.q_fp8_fusion):
                cpasync.prefetch_descriptor(tma_atom_q_fp8)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster)
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr
        tmem_holding_buf = storage.tmem_holding_buf

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer)
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread)
        num_acc_consumer_threads = len(
            self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Tensor memory dealloc barrier init
        if use_2cta_instrs:
            if warp_idx == self.tma_warp_id:
                num_tmem_dealloc_threads = 32
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(tmem_dealloc_mbar_ptr,
                                            num_tmem_dealloc_threads)
        cute.arch.mbarrier_init_fence()

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed(aligned=True)

        #
        # Setup smem tensor A/B/SFA/SFB/C
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        sC = None
        if cutlass.const_expr(not (self.argmax_out or self._skip_bf16_sc)):
            sC = storage.sC.get_tensor(c_smem_layout_staged.outer,
                                       swizzle=c_smem_layout_staged.inner)
        sBase_raw = None
        if cutlass.const_expr(self.argmax_add_base):
            sBase_raw = cute.make_tensor(
                storage.sC.data_ptr(),
                cute.make_layout((self.cta_tile_shape_mnk[0], 64),
                                 stride=(72, 1)),
            )
        if cutlass.const_expr(self.q_fp8_fusion):
            sQFp8 = storage.sQFp8.get_tensor(q_fp8_smem_layout.outer,
                                             swizzle=q_fp8_smem_layout.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer,
                                   swizzle=a_smem_layout_staged.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer,
                                   swizzle=b_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (MMA, MMA_N, MMA_K, STAGE)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        #
        # Compute multicast mask for A/B/SFA/SFB buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast
                              or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk,
                block_in_cluster_coord_sfb_vmnk,
                mcast_mode=1)

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(mA_mkl,
                                 cute.slice_(self.mma_tiler, (None, 0, None)),
                                 (None, None, None))
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(mB_nkl,
                                 cute.slice_(self.mma_tiler, (0, None, None)),
                                 (None, None, None))
        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(mSFA_mkl,
                                   cute.slice_(self.mma_tiler, (None, 0, None)),
                                   (None, None, None))
        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None))
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(mC_mnl,
                                 cute.slice_(self.mma_tiler, (None, None, 0)),
                                 (None, None, None))
        k_block_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))
        if cutlass.const_expr(self.stream_k):
            clusters = cute.arch.grid_dim()[2]
            cluster_m, cluster_n = self.cluster_shape_mn
            m_tiles, full_waves, stream_iters = streamk_grid(
                cutlass.Int32(mC_mnl.shape[0]),
                cutlass.Int32(mC_mnl.shape[1]),
                k_block_cnt,
                cluster_m * self.cta_tile_shape_mnk[0],
                cluster_n * self.cta_tile_shape_mnk[1],
                clusters,
            )
            dp_iters = full_waves * k_block_cnt
            stream_start = bidz * stream_iters // clusters
            stream_end = (bidz + 1) * stream_iters // clusters
            work_end = dp_iters + stream_end - stream_start

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)
        if cutlass.const_expr(self.q_fp8_fusion):
            gQFp8 = cute.local_tile(
                mQFp8, cute.slice_(self.mma_tiler, (None, None, 0)),
                (None, None, None))
            tCgQFp8 = thr_mma.partition_C(gQFp8)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA load SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped))
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(tCtAcc_fake.shape,
                                 stride=(tCtAcc_fake.stride[0],
                                         tCtAcc_fake.stride[1],
                                         tCtAcc_fake.stride[2],
                                         (256 - self.num_sf_tmem_cols) *
                                         tCtAcc_fake.stride[0][1])))
        else:
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage))

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(barrier_id=self.cta_sync_bar_id,
                              number_of_threads=self.threads_per_cta)

        # Pre-wait TMA L2 prefetch of static operands under PDL.
        if cutlass.const_expr(self.pdl_prefetch_b > 0
                              or self.pdl_prefetch_a > 0):
            if warp_idx == self.tma_warp_id:
                if cutlass.const_expr(self.stream_k):
                    pre_valid = work_end > 0
                else:
                    pre_sched = utils.StaticPersistentTileScheduler.create(
                        tile_sched_params, cute.arch.block_idx(),
                        cute.arch.grid_dim())
                    pre_wt = pre_sched.initial_work_tile_info()
                    pre_valid = pre_wt.is_valid_tile
                if pre_valid:
                    if cutlass.const_expr(self.stream_k):
                        pre_tile, pre_kb, pre_kcnt = streamk_tile(
                            cutlass.Int32(0), k_block_cnt, m_tiles, dp_iters,
                            stream_start, stream_end, stream_iters,
                            *self.cluster_shape_mn)
                        pre_coord = (pre_tile[0], pre_tile[1], 0)
                    else:
                        pre_coord = pre_wt.tile_idx
                    pre_mnl = (
                        pre_coord[0] // cute.size(tiled_mma.thr_id.shape),
                        pre_coord[1],
                        pre_coord[2],
                    )
                    if cutlass.const_expr(not self.stream_k):
                        pre_kb, pre_kcnt = self._split_k_range(
                            k_block_cnt, pre_mnl[2])
                    if cutlass.const_expr(self.split_k > 1):
                        pre_mnl = (
                            pre_mnl[0],
                            pre_mnl[1],
                            pre_mnl[2] // self.split_k,
                        )
                    if cutlass.const_expr(self.pdl_prefetch_b > 0):
                        pre_b_slice = tBgB[(None, pre_mnl[1], None, pre_mnl[2])]
                        pre_sn = (pre_mnl[1] // 2 if cutlass.const_expr(
                            self.cta_tile_shape_mnk[1] == 64) else pre_mnl[1])
                        pre_sfb_slice = tBgSFB[(None, pre_sn, None, pre_mnl[2])]
                        for pf_k in cutlass.range(min(self.prewait_weight_k,
                                                      self.num_ab_stage),
                                                  min(self.pdl_prefetch_b,
                                                      pre_kcnt),
                                                  unroll=1):
                            pf_kc = pre_kb + pf_k
                            cute.prefetch(tma_atom_b,
                                          pre_b_slice[(None, pf_kc)])
                            cute.prefetch(tma_atom_sfb,
                                          pre_sfb_slice[(None, pf_kc)])
                    if cutlass.const_expr(self.pdl_prefetch_a > 0):
                        pre_a_slice = tAgA[(None, pre_mnl[0], None, pre_mnl[2])]
                        pre_sfa_slice = tAgSFA[(None, pre_mnl[0], None,
                                                pre_mnl[2])]
                        for pf_k in cutlass.range(0,
                                                  min(self.pdl_prefetch_a,
                                                      pre_kcnt),
                                                  unroll=1):
                            pf_kc = pre_kb + pf_k
                            cute.prefetch(tma_atom_a,
                                          pre_a_slice[(None, pf_kc)])
                            cute.prefetch(tma_atom_sfa,
                                          pre_sfa_slice[(None, pf_kc)])

        if cutlass.const_expr(self.prewait_weight_k):
            if warp_idx != self.tma_warp_id:
                griddepcontrol_wait()
        else:
            griddepcontrol_wait()
        if cutlass.const_expr(self.early_pdl and self.early_pdl_mode == 2):
            griddepcontrol_launch_dependents()

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            #
            # Persistent tile scheduling loop
            #
            if cutlass.const_expr(self.stream_k):
                work = cutlass.Int32(0)
                tile_valid = work < work_end
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(),
                    cute.arch.grid_dim())
                work_tile = tile_sched.initial_work_tile_info()
                tile_valid = work_tile.is_valid_tile

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage)

            a_cache_policy = None
            b_cache_policy = None
            if cutlass.const_expr(self.b_evict_first or self.a_evict_first):
                if cutlass.const_expr(self.a_evict_first):
                    a_cache_policy = _policy_evict_first()
                    b_cache_policy = _policy_evict_last()
                else:
                    a_cache_policy = _policy_evict_last()
                    b_cache_policy = _policy_evict_first()

            while tile_valid:
                if cutlass.const_expr(self.stream_k):
                    stream_coord, k_block_begin, tile_k_block_cnt = streamk_tile(
                        work, k_block_cnt, m_tiles, dp_iters, stream_start,
                        stream_end, stream_iters, *self.cluster_shape_mn)
                    cur_tile_coord = (stream_coord[0], stream_coord[1], 0)
                else:
                    cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                # The scheduler's L enumerates (batch, split-K slice) pairs.
                if cutlass.const_expr(not self.stream_k):
                    k_block_begin, tile_k_block_cnt = self._split_k_range(
                        k_block_cnt, mma_tile_coord_mnl[2])
                if cutlass.const_expr(self.split_k > 1):
                    mma_tile_coord_mnl = (
                        mma_tile_coord_mnl[0],
                        mma_tile_coord_mnl[1],
                        mma_tile_coord_mnl[2] // self.split_k,
                    )

                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), RestK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None,
                                   mma_tile_coord_mnl[2])]
                # ((atom_v, rest_v), RestK)
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None,
                                   mma_tile_coord_mnl[2])]

                # ((atom_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None,
                                       mma_tile_coord_mnl[2])]
                slice_n = mma_tile_coord_mnl[1]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_mnl[1] // 2
                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None,
                                       mma_tile_coord_mnl[2])]

                if cutlass.const_expr(self.use_prefetch):
                    # Prefetch both A and B (default behavior)
                    for pf_k_block in cutlass.range(0,
                                                    min(self.prefetch_dist,
                                                        tile_k_block_cnt),
                                                    unroll=1):
                        pf_k_coord = pf_k_block
                        if cutlass.const_expr(self.split_k > 1):
                            pf_k_coord = k_block_begin + pf_k_block
                        cute.prefetch(
                            tma_atom_a,
                            tAgA_slice[(None, pf_k_coord)],
                        )
                        cute.prefetch(
                            tma_atom_b,
                            tBgB_slice[(None, pf_k_coord)],
                        )
                        cute.prefetch(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, pf_k_coord)],
                        )
                        cute.prefetch(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, pf_k_coord)],
                        )

                # Fill the first tile's B/SFB stages while the producer of A drains.
                ab_producer_state.reset_count()
                preload_k = cutlass.Int32(0)
                if cutlass.const_expr(self.prewait_weight_k):
                    if tile_sched.num_tiles_executed == 0:
                        preload = pipeline.make_pipeline_state(
                            pipeline.PipelineUserType.Producer,
                            self.num_ab_stage)
                        preload_k = min(
                            tile_k_block_cnt,
                            min(self.prewait_weight_k, self.num_ab_stage))
                        for k_block in cutlass.range(preload_k):
                            ab_pipeline.producer_acquire(preload)
                            barrier = ab_pipeline.producer_get_barrier(preload)
                            cute.copy(tma_atom_b,
                                      tBgB_slice[(None, k_block)],
                                      tBsB[(None, preload.index)],
                                      tma_bar_ptr=barrier,
                                      mcast_mask=b_full_mcast_mask,
                                      cache_policy=b_cache_policy)
                            cute.copy(tma_atom_sfb,
                                      tBgSFB_slice[(None, k_block)],
                                      tBsSFB[(None, preload.index)],
                                      tma_bar_ptr=barrier,
                                      mcast_mask=sfb_full_mcast_mask,
                                      cache_policy=b_cache_policy)
                            preload.advance()
                        griddepcontrol_wait()
                # The barrier for a preloaded stage already expects the full A/B byte count.
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < tile_k_block_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state)
                #
                # Tma load loop
                #
                for k_block in cutlass.range(0, tile_k_block_cnt, 1, unroll=1):
                    if k_block >= preload_k:
                        ab_pipeline.producer_acquire(ab_producer_state,
                                                     peek_ab_empty_status)

                    k_coord = ab_producer_state.count
                    if cutlass.const_expr(self.split_k > 1 or self.stream_k):
                        k_coord = k_block_begin + ab_producer_state.count

                    # TMA load A/B/SFA/SFB
                    if cutlass.const_expr(self.b_evict_first
                                          or self.a_evict_first):
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, k_coord)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=a_cache_policy,
                        )
                        if k_block >= preload_k:
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, k_coord)],
                                tBsB[(None, ab_producer_state.index)],
                                tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                    ab_producer_state),
                                mcast_mask=b_full_mcast_mask,
                                cache_policy=b_cache_policy,
                            )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, k_coord)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=sfa_full_mcast_mask,
                            cache_policy=a_cache_policy,
                        )
                        if k_block >= preload_k:
                            cute.copy(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, k_coord)],
                                tBsSFB[(None, ab_producer_state.index)],
                                tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                    ab_producer_state),
                                mcast_mask=sfb_full_mcast_mask,
                                cache_policy=b_cache_policy,
                            )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, k_coord)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=a_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, k_coord)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=b_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, k_coord)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=sfa_full_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, k_coord)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state),
                            mcast_mask=sfb_full_mcast_mask,
                        )

                    # Prefetch: Rolling prefetch for next tiles
                    if cutlass.const_expr(self.use_prefetch):
                        if k_block < tile_k_block_cnt - self.prefetch_dist:
                            future_k_block = k_coord + self.prefetch_dist
                            # Prefetch both A and B (default behavior)
                            cute.prefetch(
                                tma_atom_a,
                                tAgA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_b,
                                tBgB_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfa,
                                tAgSFA_slice[(None, future_k_block)],
                            )
                            cute.prefetch(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, future_k_block)],
                            )

                    # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt + k_block + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < tile_k_block_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state)

                #
                # Advance to next tile
                #
                if cutlass.const_expr(self.stream_k):
                    work += tile_k_block_cnt
                    tile_valid = work < work_end
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                    tile_valid = work_tile.is_valid_tile

            if cutlass.const_expr(self.early_pdl and self.early_pdl_mode == 1):
                griddepcontrol_launch_dependents()
            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem_ptr_read_threads = 32 * len(
                (self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator/SFA/SFB tensor
            #
            # Make accumulator tmem tensor
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols +
                self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            #
            # Partition for S2T copy of SFA/SFB
            #
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA))
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB))

            #
            # Persistent tile scheduling loop
            #
            if cutlass.const_expr(self.stream_k):
                work = cutlass.Int32(0)
                tile_valid = work < work_end
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(),
                    cute.arch.grid_dim())
                work_tile = tile_sched.initial_work_tile_info()
                tile_valid = work_tile.is_valid_tile

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage)

            while tile_valid:
                if cutlass.const_expr(self.stream_k):
                    cur_tile_coord, _, tile_k_block_cnt = streamk_tile(
                        work, k_block_cnt, m_tiles, dp_iters, stream_start,
                        stream_end, stream_iters, *self.cluster_shape_mn)
                else:
                    cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                if cutlass.const_expr(not self.stream_k):
                    _, tile_k_block_cnt = self._split_k_range(
                        k_block_cnt, cur_tile_coord[2])

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                # Peek (try_wait) AB buffer full for k_block = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < tile_k_block_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state)

                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words (ignores first 64 columns of SFB)
                    offset = cutlass.Int32(
                        2) if mma_tile_coord_mnl[1] % 2 == 1 else cutlass.Int32(
                            0)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols +
                        self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Move in increments of 64 columns of SFB
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols +
                        self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                #
                # Mma mainloop
                #
                for k_block in range(tile_k_block_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(ab_consumer_state,
                                                  peek_ab_full_status)

                        #  Copy SFA/SFB from smem to tmem
                        s2t_stage_coord = (
                            None,
                            None,
                            None,
                            None,
                            ab_consumer_state.index,
                        )
                        tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[
                            s2t_stage_coord]
                        tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[
                            s2t_stage_coord]
                        cute.copy(
                            tiled_copy_s2t_sfa,
                            tCsSFA_compact_s2t_staged,
                            tCtSFA_compact_s2t,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_compact_s2t_staged,
                            tCtSFB_compact_s2t,
                        )

                        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                        num_kphases = cute.size(tCrA, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases,
                                                        unroll_full=True):
                            kphase_coord = (
                                None,
                                None,
                                kphase_idx,
                                ab_consumer_state.index,
                            )

                            # Set SFA/SFB tensor to tiled_mma
                            sf_kphase_coord = (None, None, kphase_idx)
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                tCtSFA[sf_kphase_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB_mma[sf_kphase_coord].iterator,
                            )

                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[kphase_coord],
                                tCrB[kphase_coord],
                                tCtAcc,
                            )

                            # Enable accumulate on tCtAcc after first kphase
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)

                    # Peek (try_wait) AB buffer full for k_block = k_block + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < tile_k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state)

                #
                # Async arrive accumulator buffer full
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                if cutlass.const_expr(self.stream_k):
                    work += tile_k_block_cnt
                    tile_valid = work < work_end
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                    tile_valid = work_tile.is_valid_tile

            if cutlass.const_expr(self.early_pdl and self.early_pdl_mode == 1):
                griddepcontrol_launch_dependents()
            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)
        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(
                    self.num_tmem_alloc_cols,
                    tmem_holding_buf,
                    is_two_cta=use_2cta_instrs,
                )

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem_ptr_read_threads = 32 * len(
                (self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue
            #
            alpha_f32 = alpha[0]
            alpha_value = alpha_f32.to(self.c_dtype)
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                self.epilog_tmem_copy_and_partition(epi_tidx, tCtAcc_base, tCgC,
                                                    epi_tile, use_2cta_instrs))

            if cutlass.const_expr(not self.argmax_out):
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                if cutlass.const_expr(self._skip_bf16_sc):
                    copy_atom_r2s_d = sm100_utils.get_smem_store_op(
                        self.c_layout, self.c_dtype, self.acc_dtype,
                        tiled_copy_t2r)
                    tiled_copy_r2s = cute.make_tiled_copy_D(
                        copy_atom_r2s_d, tiled_copy_t2r)
                    tRS_rC = tiled_copy_r2s.retile(tTR_rC)
                    tRS_sC = None
                    bSG_sC = None
                    bSG_gC_partitioned = None
                else:
                    tiled_copy_r2s, tRS_rC, tRS_sC = (
                        self.epilog_smem_copy_and_partition(
                            tiled_copy_t2r, tTR_rC, epi_tidx, sC))
                    tma_atom_c, bSG_sC, bSG_gC_partitioned = (
                        self.epilog_gmem_copy_and_partition(
                            epi_tidx, tma_atom_c, tCgC, epi_tile, sC))
                if cutlass.const_expr(self.q_fp8_fusion):
                    tTR_rQFp8 = cute.make_rmem_tensor(tTR_rAcc.shape,
                                                      cutlass.Float8E4M3FN)
                    copy_r2s_q_fp8, tRS_rQFp8, tRS_sQFp8 = (
                        self.epilog_smem_copy_and_partition(
                            tiled_copy_t2r, tTR_rQFp8, epi_tidx, sQFp8))
                    tma_atom_q_fp8, bSG_sQFp8, bSG_gQFp8_partitioned = (
                        self.epilog_gmem_copy_and_partition(
                            epi_tidx, tma_atom_q_fp8, tCgQFp8, epi_tile, sQFp8))

            #
            # Persistent tile scheduling loop
            #
            if cutlass.const_expr(self.stream_k):
                work = cutlass.Int32(0)
                tile_valid = work < work_end
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(),
                    cute.arch.grid_dim())
                work_tile = tile_sched.initial_work_tile_info()
                tile_valid = work_tile.is_valid_tile

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            # Two BF16 lanes whose magnitudes hold the largest |C| seen.
            q_amax = cutlass.Uint32(0)
            stream_tiles_done = cutlass.Int32(0)
            rope = None
            rope_next = None
            lookahead = None
            if cutlass.const_expr(self.q_rope_fusion):
                # This thread's token row of the RoPE table (32 cosines, then 32 sines) for
                # the current tile; the next tile's row loads one tile ahead.
                rope = cute.make_rmem_tensor((64, ), cutlass.Float32)
                rope_next = cute.make_rmem_tensor((64, ), cutlass.Float32)
                lookahead = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(),
                    cute.arch.grid_dim())
                first = lookahead.get_current_work()
                if first.is_valid_tile:
                    self._q_rope_load(first.tile_idx[0], first.tile_idx[1],
                                      mPositionIds, mCosSinCache, rope)
                lookahead.advance_to_next_work()

            if cutlass.const_expr(not self.argmax_out):
                # Threads/warps participating in tma store pipeline
                c_producer_group = pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * len(self.epilog_warp_id),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=c_producer_group,
                )
            else:
                am_best = cute.make_rmem_tensor((1, ), cutlass.Int64)
                am_rows = cutlass.Int32(mC_mnl.shape[0])
                am_k_rows = cutlass.Int32(mArgmax.shape[0] if isinstance(
                    mArgmax.shape, tuple) else mArgmax.shape)
                if am_k_rows < am_rows:
                    am_rows = am_k_rows
                am_cols = cutlass.Int32(mC_mnl.shape[1])
                if cutlass.const_expr(self.argmax_add_base):
                    am_base_vec = cute.make_rmem_tensor((8, 4),
                                                        cutlass.BFloat16)
                    am_base_flat = cute.make_tensor(am_base_vec.iterator,
                                                    cute.make_layout(32))
                if cutlass.const_expr(self.argmax_mslots == 0):
                    am_best[0] = cutlass.Int64(0)
                    am_reg_tile_m = cute.make_rmem_tensor((1, ), cutlass.Int32)
                    am_reg_tile_m[0] = cutlass.Int32(-1)
                else:
                    sArgmax = cute.make_tensor(
                        cute.recast_ptr(storage.sC.data_ptr() +
                                        self._add_base_sbase_elems,
                                        dtype=cutlass.Int64),
                        cute.make_layout((self.argmax_mslots, 128),
                                         stride=(128, 1)),
                    )
                    for am_mi in cutlass.range_constexpr(self.argmax_mslots):
                        sArgmax[am_mi, epi_tidx] = cutlass.Int64(0)

            while tile_valid:
                if cutlass.const_expr(self.stream_k):
                    cur_tile_coord, _, tile_k_block_cnt = streamk_tile(
                        work, k_block_cnt, m_tiles, dp_iters, stream_start,
                        stream_end, stream_iters, *self.cluster_shape_mn)
                else:
                    cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )
                if cutlass.const_expr(self.split_k > 1):
                    mma_tile_coord_mnl = (
                        mma_tile_coord_mnl[0],
                        mma_tile_coord_mnl[1],
                        mma_tile_coord_mnl[2] // self.split_k,
                    )

                bSG_gC = None
                if cutlass.const_expr(not self.argmax_out):
                    #
                    # Slice to per mma tile index
                    #
                    # ((ATOM_V, REST_V), EPI_M, EPI_N)
                    if cutlass.const_expr(not self._skip_bf16_sc):
                        bSG_gC = bSG_gC_partitioned[(
                            None,
                            None,
                            None,
                            *mma_tile_coord_mnl,
                        )]
                    if cutlass.const_expr(self.q_fp8_fusion):
                        bSG_gQFp8 = bSG_gQFp8_partitioned[(None, None, None,
                                                           *mma_tile_coord_mnl)]

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = cutlass.Boolean(
                        True) if acc_stage_index == 0 else cutlass.Boolean(
                            False)
                else:
                    acc_stage_index = acc_consumer_state.index

                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None,
                                          acc_stage_index)]

                if cutlass.const_expr(self.q_rope_fusion):
                    upcoming = lookahead.get_current_work()
                    if upcoming.is_valid_tile:
                        self._q_rope_load(upcoming.tile_idx[0],
                                          upcoming.tile_idx[1], mPositionIds,
                                          mCosSinCache, rope_next)
                    lookahead.advance_to_next_work()

                if cutlass.const_expr(self.argmax_out):
                    if cutlass.const_expr(self.argmax_mslots == 0):
                        if cur_tile_coord[0] != am_reg_tile_m[0]:
                            if (am_reg_tile_m[0] >= cutlass.Int32(0)
                                    and am_best[0] != cutlass.Int64(0)):
                                prev_row = (am_reg_tile_m[0] *
                                            self.cta_tile_shape_mnk[0] +
                                            epi_tidx)
                                if prev_row < am_rows:
                                    argmax_red_max(
                                        mArgmax.iterator.toint().to(
                                            cutlass.Int64) +
                                        cutlass.Int64(prev_row) * 8,
                                        am_best[0],
                                    )
                            am_best[0] = cutlass.Int64(0)
                            am_reg_tile_m[0] = cur_tile_coord[0]
                    else:
                        am_mslot = mma_tile_coord_mnl[0]
                        if am_mslot < cutlass.Int32(self.argmax_mslots):
                            am_best[0] = sArgmax[am_mslot, epi_tidx]
                        else:
                            am_best[0] = cutlass.Int64(0)

                    am_tile_row = cur_tile_coord[0] * self.cta_tile_shape_mnk[0]
                    am_row = am_tile_row + epi_tidx
                    am_tile_col = cur_tile_coord[1] * self.cta_tile_shape_mnk[1]
                    am_row_valid = am_row < am_rows

                    if cutlass.const_expr(self.argmax_add_base):
                        am_n_chunks = self.cta_tile_shape_mnk[1] // 64
                        am_c0_col = am_tile_col
                        if cutlass.const_expr(self.overlapping_accum):
                            if reverse_subtile:
                                am_c0_col = am_tile_col + (am_n_chunks - 1) * 64
                        # Pre-load chunk 0 of mArgmaxBase before waiting on MMA.
                        self._load_argmax_base_chunk64(mArgmaxBase, sBase_raw,
                                                       am_tile_row, am_c0_col,
                                                       am_rows, am_cols,
                                                       epi_tidx)
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3,
                                                    cute.rank(tTR_tAcc))
                        epilog_threads = 32 * len(self.epilog_warp_id)
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )
                        for am_ci in cutlass.range_constexpr(am_n_chunks):
                            real_ci = am_ci
                            if cutlass.const_expr(self.overlapping_accum):
                                if reverse_subtile:
                                    real_ci = am_n_chunks - 1 - am_ci
                            am_chunk_col = am_tile_col + real_ci * 64
                            if cutlass.const_expr(am_ci > 0):
                                self._load_argmax_base_chunk64(
                                    mArgmaxBase, sBase_raw, am_tile_row,
                                    am_chunk_col, am_rows, am_cols, epi_tidx)
                                cute.arch.barrier(
                                    barrier_id=self.epilog_sync_bar_id,
                                    number_of_threads=epilog_threads,
                                )
                            for am_si in cutlass.range_constexpr(2):
                                subtile_idx = am_ci * 2 + am_si
                                real_si = am_si
                                if cutlass.const_expr(self.overlapping_accum):
                                    if reverse_subtile:
                                        real_si = 1 - am_si
                                real_subtile_idx = real_ci * 2 + real_si
                                tTR_tAcc_mn = tTR_tAcc[(None, None, None,
                                                        real_subtile_idx)]
                                cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                                if cutlass.const_expr(self.overlapping_accum):
                                    if subtile_idx == self.iter_acc_early_release_in_epilogue:
                                        cute.arch.fence_view_async_tmem_load()
                                        with cute.arch.elect_one():
                                            acc_pipeline.consumer_release(
                                                acc_consumer_state)
                                        acc_consumer_state.advance()
                                if am_row_valid:
                                    am_values = cute.make_tensor(
                                        tTR_rAcc.iterator, cute.make_layout(32))
                                    am_col = am_chunk_col + real_si * 32
                                    s_my_v = cute.zipped_divide(
                                        sBase_raw[epi_tidx, None], (8, ))
                                    for am_v in cutlass.range_constexpr(4):
                                        cute.autovec_copy(
                                            s_my_v[None, real_si * 4 + am_v],
                                            am_base_vec[None, am_v],
                                        )
                                    am_apply_alpha: cutlass.Constexpr = (
                                        self.sf_vec_size == 16)
                                    argmax_add_base_fold_fast_row(
                                        am_values,
                                        am_base_flat,
                                        am_col,
                                        am_cols,
                                        vocab_offset,
                                        am_best,
                                        32,
                                        scale_alpha=alpha_f32,
                                        apply_alpha=am_apply_alpha,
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
                            g_sampled = g_temp > cutlass.Float32(
                                GREEDY_TEMPERATURE_THRESHOLD)
                            g_inv_temp = cutlass.Float32(0.0)
                            if g_sampled:
                                g_inv_temp = cutlass.Float32(LOG2_E) / g_temp
                            g_seed_lo = i64_lo_u32(g_seed)
                            g_seed_hi = i64_hi_u32(g_seed)
                            g_off_lo = i64_lo_u32(g_offset)
                            g_off_hi = i64_hi_u32(g_offset)

                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3,
                                                    cute.rank(tTR_tAcc))
                        subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                        am_apply_alpha: cutlass.Constexpr = (
                            self.sf_vec_size == 16)
                        for subtile_idx in cutlass.range(subtile_cnt):
                            real_subtile_idx = subtile_idx
                            if cutlass.const_expr(self.overlapping_accum):
                                if reverse_subtile:
                                    real_subtile_idx = (
                                        self.cta_tile_shape_mnk[1] //
                                        self.epi_tile_n - 1 - subtile_idx)
                            tTR_tAcc_mn = tTR_tAcc[(None, None, None,
                                                    real_subtile_idx)]
                            cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                            if cutlass.const_expr(self.overlapping_accum):
                                if subtile_idx == self.iter_acc_early_release_in_epilogue:
                                    cute.arch.fence_view_async_tmem_load()
                                    with cute.arch.elect_one():
                                        acc_pipeline.consumer_release(
                                            acc_consumer_state)
                                    acc_consumer_state.advance()
                            if am_row_valid:
                                am_values = cute.make_tensor(
                                    tTR_rAcc.iterator,
                                    cute.make_layout(self.epi_tile_n))
                                am_col = (am_tile_col +
                                          real_subtile_idx * self.epi_tile_n)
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
                                            scale_alpha=alpha_f32,
                                            apply_alpha=am_apply_alpha,
                                        )
                                    else:
                                        argmax_fold_bf16x2_row(
                                            am_values,
                                            am_col,
                                            am_cols,
                                            am_best,
                                            self.epi_tile_n,
                                            vocab_offset=vocab_offset,
                                            scale_alpha=alpha_f32,
                                            apply_alpha=am_apply_alpha,
                                        )
                                else:
                                    argmax_fold_bf16x2_row(
                                        am_values,
                                        am_col,
                                        am_cols,
                                        am_best,
                                        self.epi_tile_n,
                                        vocab_offset=vocab_offset,
                                        scale_alpha=alpha_f32,
                                        apply_alpha=am_apply_alpha,
                                    )

                    if cutlass.const_expr(not self.overlapping_accum):
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

                    if cutlass.const_expr(self.argmax_mslots > 0):
                        am_mslot = mma_tile_coord_mnl[0]
                        if am_mslot < cutlass.Int32(self.argmax_mslots):
                            sArgmax[am_mslot, epi_tidx] = am_best[0]
                        elif am_row_valid:
                            argmax_red_max(
                                mArgmax.iterator.toint().to(cutlass.Int64) +
                                cutlass.Int64(am_row) * 8,
                                am_best[0],
                            )
                else:
                    #
                    # Wait for accumulator buffer full
                    #
                    acc_pipeline.consumer_wait(acc_consumer_state)

                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3,
                                                cute.rank(tTR_tAcc))
                    if cutlass.const_expr(not self._skip_bf16_sc):
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                    if cutlass.const_expr(self.q_fp8_fusion):
                        bSG_gQFp8 = cute.group_modes(bSG_gQFp8, 1,
                                                     cute.rank(bSG_gQFp8))

                    #
                    # Store accumulator to global memory in sub-tiles
                    #
                    subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                    if cutlass.const_expr(self.stream_k):
                        num_prev_subtiles = stream_tiles_done * subtile_cnt
                        stream_tiles_done += 1
                    else:
                        num_prev_subtiles = tile_sched.num_tiles_executed * subtile_cnt

                    for subtile_idx in cutlass.range(subtile_cnt):
                        real_subtile_idx = subtile_idx
                        if cutlass.const_expr(self.overlapping_accum):
                            if reverse_subtile:
                                real_subtile_idx = self.cta_tile_shape_mnk[
                                    1] // self.epi_tile_n - 1 - subtile_idx
                        #
                        # Load accumulator from tensor memory buffer to register
                        #
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None,
                                                real_subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                        #
                        # Async arrive accumulator buffer empty earlier when overlapping_accum is enabled
                        #
                        if cutlass.const_expr(self.overlapping_accum):
                            if subtile_idx == self.iter_acc_early_release_in_epilogue:
                                # Fence for TMEM load
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(
                                        acc_consumer_state)
                                acc_consumer_state.advance()
                        #
                        # Convert to C type
                        #
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                        acc_vec = epilogue_op(alpha_value *
                                              acc_vec.to(self.c_dtype))
                        tRS_rC.store(acc_vec)
                        if cutlass.const_expr(self.q_rope_fusion):
                            self._q_rope_transform(tRS_rC, cur_tile_coord[0],
                                                   cur_tile_coord[1],
                                                   real_subtile_idx,
                                                   mPositionIds, rope)
                        if cutlass.const_expr(self.mxfp8_out):
                            self._mxfp8_out_transform(tRS_rC, cur_tile_coord[0],
                                                      cur_tile_coord[1],
                                                      cur_tile_coord[2],
                                                      real_subtile_idx, mC_mnl,
                                                      mOutScale)
                        if cutlass.const_expr(self.q_fp8_amax):
                            q_amax = self._q_amax_update(
                                tRS_rC, cur_tile_coord[0],
                                mPositionIds.shape[0], q_amax)

                        #
                        # Store C to shared memory
                        #
                        c_buffer = (num_prev_subtiles +
                                    subtile_idx) % self.num_c_stage
                        if cutlass.const_expr(not (
                                self.mxfp8_out or self.q_fp8_only)):
                            cute.copy(
                                tiled_copy_r2s,
                                tRS_rC,
                                tRS_sC[(None, None, None, c_buffer)],
                            )
                        if cutlass.const_expr(self.q_fp8_fusion):
                            tRS_rQFp8.store(tRS_rC.load().to(
                                cutlass.Float8E4M3FN))
                            cute.copy(copy_r2s_q_fp8, tRS_rQFp8,
                                      tRS_sQFp8[(None, None, None, c_buffer)])
                        # Fence and barrier to make sure shared memory store is visible to TMA store
                        cute.arch.fence_proxy(
                            "async.shared",
                            space="cta",
                        )
                        epilog_threads = 32 * (self.indexer_transform_warps
                                               if self.indexer_q_fusion else
                                               len(self.epilog_warp_id))
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                        #
                        # TMA store C to global memory
                        #
                        if cutlass.const_expr(self.indexer_q_fusion):
                            self._indexer_q_transform_rows(
                                sC,
                                c_buffer,
                                warp_idx,
                                self.indexer_transform_warps,
                                cur_tile_coord[0],
                                cur_tile_coord[1],
                                cur_tile_coord[2],
                                real_subtile_idx,
                                mPacked_nml,
                                mIndexerScale_nml,
                                mPositionIds,
                                mCosSinCache,
                            )
                        else:
                            if warp_idx == self.epilog_warp_id[0]:
                                if cutlass.const_expr(not (
                                        self.mxfp8_out or self.q_fp8_only)):
                                    cute.copy(
                                        tma_atom_c,
                                        bSG_sC[(None, c_buffer)],
                                        bSG_gC[(None, real_subtile_idx)],
                                    )
                                if cutlass.const_expr(self.q_fp8_fusion):
                                    cute.copy(
                                        tma_atom_q_fp8,
                                        bSG_sQFp8[(None, c_buffer)],
                                        bSG_gQFp8[(None, real_subtile_idx)])
                                # Fence and barrier to make sure shared memory store is visible to TMA store
                                c_pipeline.producer_commit()
                                c_pipeline.producer_acquire()
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                    #
                    # Async arrive accumulator buffer empty
                    #
                    if cutlass.const_expr(not self.overlapping_accum):
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                if cutlass.const_expr(self.q_rope_fusion):
                    rope.store(rope_next.load())

                #
                # Advance to next tile
                #
                if cutlass.const_expr(self.stream_k):
                    work += tile_k_block_cnt
                    tile_valid = work < work_end
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                    tile_valid = work_tile.is_valid_tile

            if cutlass.const_expr(self.argmax_out):
                if cutlass.const_expr(self.argmax_mslots == 0):
                    if (am_reg_tile_m[0] >= cutlass.Int32(0)
                            and am_best[0] != cutlass.Int64(0)):
                        am_row = (
                            am_reg_tile_m[0] * self.cta_tile_shape_mnk[0] +
                            epi_tidx)
                        if am_row < am_rows:
                            argmax_red_max(
                                mArgmax.iterator.toint().to(cutlass.Int64) +
                                cutlass.Int64(am_row) * 8,
                                am_best[0],
                            )
                else:
                    am_cta_in_m = cute.arch.block_idx()[0] % cute.size(
                        tiled_mma.thr_id.shape)
                    for am_mi in cutlass.range_constexpr(self.argmax_mslots):
                        am_v = sArgmax[am_mi, epi_tidx]
                        if am_v != cutlass.Int64(0):
                            am_row = (cutlass.Int32(am_mi) * cute.size(
                                tiled_mma.thr_id.shape) + am_cta_in_m
                                      ) * self.cta_tile_shape_mnk[0] + epi_tidx
                            if am_row < am_rows:
                                argmax_red_max(
                                    mArgmax.iterator.toint().to(cutlass.Int64) +
                                    cutlass.Int64(am_row) * 8,
                                    am_v,
                                )

            if cutlass.const_expr(self.q_fp8_amax):
                # Sign-cleared FP32 bit patterns order as integers, NaN above infinity.
                largest = cutlass.Int32((q_amax & cutlass.Uint32(0x7FFF)) << 16)
                high = cutlass.Int32(q_amax & cutlass.Uint32(0x7FFF0000))
                if high > largest:
                    largest = high
                for offset in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(largest,
                                                        offset=1 << offset)
                    if other > largest:
                        largest = other
                if cute.arch.lane_idx() == 0 and largest > 0:
                    cute.arch.atomic_max(mQAmax.iterator, largest)

            if cutlass.const_expr(self.early_pdl and self.early_pdl_mode == 1):
                griddepcontrol_launch_dependents()
            #
            # Dealloc the tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(
                    is_two_cta=use_2cta_instrs)
            epilog_threads = 32 * len(self.epilog_warp_id)
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id,
                              number_of_threads=epilog_threads)
            if warp_idx == self.epilog_warp_id[0]:
                if use_2cta_instrs:
                    cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr,
                                              cta_rank_in_cluster ^ 1)
                    cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
                cute.arch.dealloc_tmem(acc_tmem_ptr,
                                       self.num_tmem_alloc_cols,
                                       is_two_cta=use_2cta_instrs)
            #
            # Wait for C store complete
            #
            if cutlass.const_expr(not self.indexer_q_fusion
                                  and not self.argmax_out):
                c_pipeline.producer_tail()

        # Optional row-transform-only warps.  The four canonical epilogue
        # warps remain the sole TMEM drain owners; these warps join only the
        # two shared-stage barriers and process disjoint complete token rows.
        if cutlass.const_expr(self.indexer_q_fusion
                              and self.indexer_transform_warps > 4):
            if (warp_idx >= self.indexer_extra_warp_id[0]
                    and warp_idx <= self.indexer_extra_warp_id[-1]):
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(),
                    cute.arch.grid_dim())
                work_tile = tile_sched.initial_work_tile_info()
                subtile_cnt = (self.cta_tile_shape_mnk[1] // self.epi_tile_n)
                transform_threads = 32 * self.indexer_transform_warps
                transform_warp_idx = (len(self.epilog_warp_id) + warp_idx -
                                      self.indexer_extra_warp_id[0])

                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    num_prev_subtiles = (tile_sched.num_tiles_executed *
                                         subtile_cnt)
                    for subtile_idx in cutlass.range(subtile_cnt):
                        c_buffer = ((num_prev_subtiles + subtile_idx) %
                                    self.num_c_stage)
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=transform_threads,
                        )
                        self._indexer_q_transform_rows(
                            sC,
                            c_buffer,
                            transform_warp_idx,
                            self.indexer_transform_warps,
                            cur_tile_coord[0],
                            cur_tile_coord[1],
                            cur_tile_coord[2],
                            subtile_idx,
                            mPacked_nml,
                            mIndexerScale_nml,
                            mPositionIds,
                            mCosSinCache,
                        )
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=transform_threads,
                        )
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

        if cutlass.const_expr(not self.early_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def _load_argmax_base_chunk64(
        self,
        mArgmaxBase: cute.Tensor,
        sBase: cute.Tensor,
        tile_row: cutlass.Int32,
        chunk_col: cutlass.Int32,
        am_rows: cutlass.Int32,
        am_cols: cutlass.Int32,
        epi_tidx: cutlass.Int32,
    ):
        """Coalesced 128-bit load of a 128x64 BF16 base logit chunk into shared memory."""
        ld_row = epi_tidx // 8
        ld_vec = epi_tidx % 8
        base_g_ptr = mArgmaxBase.iterator.toint().to(cutlass.Int64)
        base_row_bytes = cutlass.Int64(mArgmaxBase.stride[0]) * 2
        aligned16 = ((base_g_ptr | base_row_bytes)
                     & cutlass.Int64(15)) == cutlass.Int64(0)
        if chunk_col + 64 <= am_cols and aligned16:
            sbase_ptr = sBase.iterator.toint().to(cutlass.Uint32)
            col_bytes = cutlass.Int64(chunk_col + ld_vec * 8) * 2
            scol_bytes = cutlass.Uint32(ld_vec * 16)
            if tile_row + 128 <= am_rows:
                for g in cutlass.range_constexpr(2):
                    r0 = (g * 4 + 0) * 16 + ld_row
                    r1 = (g * 4 + 1) * 16 + ld_row
                    r2 = (g * 4 + 2) * 16 + ld_row
                    r3 = (g * 4 + 3) * 16 + ld_row
                    ldg_bf16x8_4rows_to_smem(
                        base_g_ptr +
                        cutlass.Int64(tile_row + r0) * base_row_bytes +
                        col_bytes,
                        base_g_ptr +
                        cutlass.Int64(tile_row + r1) * base_row_bytes +
                        col_bytes,
                        base_g_ptr +
                        cutlass.Int64(tile_row + r2) * base_row_bytes +
                        col_bytes,
                        base_g_ptr +
                        cutlass.Int64(tile_row + r3) * base_row_bytes +
                        col_bytes,
                        sbase_ptr + cutlass.Uint32(r0 * 144) + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r1 * 144) + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r2 * 144) + scol_bytes,
                        sbase_ptr + cutlass.Uint32(r3 * 144) + scol_bytes,
                    )
            else:
                for ri in cutlass.range_constexpr(8):
                    r_loc = ri * 16 + ld_row
                    r_glb = tile_row + r_loc
                    if r_glb < am_rows:
                        ldg_bf16x8_to_smem(
                            base_g_ptr + cutlass.Int64(r_glb) * base_row_bytes +
                            col_bytes,
                            sbase_ptr + cutlass.Uint32(r_loc * 144) +
                            scol_bytes,
                        )
        else:
            for ri in cutlass.range_constexpr(8):
                r_loc = ri * 16 + ld_row
                r_glb = tile_row + r_loc
                if r_glb < am_rows:
                    for k_idx in cutlass.range_constexpr(8):
                        c_loc = ld_vec * 8 + k_idx
                        c_glb = chunk_col + c_loc
                        if c_glb < am_cols:
                            sBase[r_loc, c_loc] = mArgmaxBase[r_glb, c_glb]
                        else:
                            sBase[r_loc, c_loc] = cutlass.BFloat16(0.0)

    @cute.jit
    def _mxfp8_out_transform(
        self,
        rC: cute.Tensor,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        tile_l: cutlass.Int32,
        subtile: cutlass.Int32,
        mC: cute.Tensor,
        scales: cute.Tensor,
    ):
        """Scale this thread's 32/64 BF16 row values to E4M3 range and store UE8M0 bytes.

        The scaled values are exact in BF16; the FP8 store converts them. Rows past M
        up to the next multiple of 128 store a zero scale; rows beyond, and columns past
        the group's N, store none.
        """
        thread = cute.arch.thread_idx()[0]
        row = tile_m * self.cta_tile_shape_mnk[0] + thread
        width = mC.shape[1]
        base_first = tile_n * self.cta_tile_shape_mnk[
            1] + subtile * self.epi_tile_n
        values = cute.make_tensor(rC.iterator,
                                  cute.make_layout(self.epi_tile_n))
        blocks = width * mC.shape[2] // 32
        for blk in cutlass.range_constexpr(self.epi_tile_n // 32):
            first = base_first + blk * 32
            block = (tile_l * width + first) // 32
            amax = cute.arch.fmax(
                _absmax_tree_16(values, blk * 32),
                _absmax_tree_16(values, blk * 32 + 16),
            )
            bits = cutlass.Uint32(
                llvm.bitcast(cutlass.Uint32.mlir_type,
                             (amax * cutlass.Float32(1.0 / 448.0)).ir_value()))
            exponent = (bits >> 23) & cutlass.Uint32(255)
            if bits & cutlass.Uint32(0x7FFFFF) != cutlass.Uint32(0):
                exponent = exponent + cutlass.Uint32(1)
            if exponent > cutlass.Uint32(254):
                exponent = cutlass.Uint32(254)
            reciprocal = cutlass.Float32(
                llvm.bitcast(
                    cutlass.Float32.mlir_type,
                    ((cutlass.Uint32(254) - exponent) << 23).ir_value()))
            if amax == cutlass.Float32(0.0):
                reciprocal = cutlass.Float32(0.0)
            for column in cutlass.range_constexpr(32):
                values[blk * 32 + column] = (
                    values[blk * 32 + column].to(cutlass.Float32) *
                    reciprocal).to(cutlass.BFloat16)
            if row >= mC.shape[0]:
                exponent = cutlass.Uint32(0)
            offset = ((row // 128) * blocks * 128 + (block // 4) * 512 +
                      (row % 32) * 16 + ((row % 128) // 32) * 4 + block % 4)
            # A tile may run past the group's columns; their scales stay unwritten.
            if (row < (mC.shape[0] + 127) // 128 * 128) & (first < width):
                scales[offset] = cutlass.Uint8(exponent)

    @cute.jit
    def _q_amax_update(
        self,
        rC: cute.Tensor,
        tile_m: cutlass.Int32,
        real_m: cutlass.Int32,
        largest: cutlass.Uint32,
    ) -> cutlass.Uint32:
        """Fold this thread's 32/64 BF16 row values into the BF16 pair ``largest``.

        Rows past ``real_m`` (including TMA padding rows) do not count.
        """
        thread = cute.arch.thread_idx()[0]
        result = largest
        if tile_m * self.cta_tile_shape_mnk[0] + thread < real_m:
            pairs = cute.recast_tensor(
                cute.make_tensor(rC.iterator,
                                 cute.make_layout(self.epi_tile_n)),
                cutlass.Uint32)
            for index in cutlass.range_constexpr(self.epi_tile_n // 2):
                result = _bf16x2_abs_max(result, pairs[index])
        return result

    @cute.jit
    def _q_rope_load(
        self,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        positions: cute.Tensor,
        cos_sin: cute.Tensor,
        rope: cute.Tensor,
    ):
        """Load this thread's token row of ``cos_sin`` if the tile holds rotary channels."""
        thread = cute.arch.thread_idx()[0]
        token = tile_m * self.cta_tile_shape_mnk[0] + thread
        first = tile_n * self.cta_tile_shape_mnk[1] % 512
        if token < positions.shape[0]:
            if first + self.cta_tile_shape_mnk[1] > 448:
                rope.store(cos_sin[positions[token], None].load())

    @cute.jit
    def _q_rope_transform(
        self,
        rC: cute.Tensor,
        tile_m: cutlass.Int32,
        tile_n: cutlass.Int32,
        subtile: cutlass.Int32,
        positions: cute.Tensor,
        rope: cute.Tensor,
    ):
        """Rotate the 32/64 contiguous BF16 Q channels owned by each epilogue thread."""
        thread = cute.arch.thread_idx()[0]
        base_col = tile_n * self.cta_tile_shape_mnk[
            1] + subtile * self.epi_tile_n
        token = tile_m * self.cta_tile_shape_mnk[0] + thread
        values = cute.make_tensor(rC.iterator,
                                  cute.make_layout(self.epi_tile_n))
        if token < positions.shape[0]:
            if cutlass.const_expr(self.epi_tile_n == 64):
                if base_col % 512 >= 448:
                    for pair in cutlass.range_constexpr(32):
                        x = values[2 * pair].to(cutlass.Float32)
                        y = values[2 * pair + 1].to(cutlass.Float32)
                        cosine = rope[pair]
                        sine = rope[pair + 32]
                        values[2 * pair] = _q_rope_mul_add(
                            cosine, x, -sine, y).to(cutlass.BFloat16)
                        values[2 * pair + 1] = _q_rope_mul_add(
                            sine, x, cosine, y).to(cutlass.BFloat16)
            else:
                if base_col % 512 >= 480:
                    self._q_rope_rotate(values, rope, 16)
                elif base_col % 512 >= 448:
                    self._q_rope_rotate(values, rope, 0)

    @cute.jit
    def _q_rope_rotate(self, values: cute.Tensor, rope: cute.Tensor,
                       first_pair: cutlass.Constexpr):
        for pair in cutlass.range_constexpr(16):
            x = values[2 * pair].to(cutlass.Float32)
            y = values[2 * pair + 1].to(cutlass.Float32)
            cosine = rope[first_pair + pair]
            sine = rope[first_pair + pair + 32]
            values[2 * pair] = _q_rope_mul_add(cosine, x, -sine,
                                               y).to(cutlass.BFloat16)
            values[2 * pair + 1] = _q_rope_mul_add(sine, x, cosine,
                                                   y).to(cutlass.BFloat16)

    @cute.jit
    def _indexer_q_transform_rows(
        self,
        sC: cute.Tensor,
        c_buffer: cutlass.Int32,
        row_start: cutlass.Int32,
        row_stride: cutlass.Constexpr,
        head_idx: cutlass.Int32,
        token_tile_idx: cutlass.Int32,
        batch_idx: cutlass.Int32,
        real_subtile_idx: cutlass.Int32,
        mPacked_nml: cute.Tensor,
        mIndexerScale_nml: cute.Tensor,
        mPositionIds: cute.Tensor,
        mCosSinCache: cute.Tensor,
    ):
        """Transform complete BF16 token rows from the shared epilogue tile."""
        lane_idx = cute.arch.lane_idx()
        for row in cutlass.range(row_start,
                                 self.epi_tile_n,
                                 row_stride,
                                 unroll_full=True):
            token_idx = (token_tile_idx * self.cta_tile_shape_mnk[1] +
                         real_subtile_idx * self.epi_tile_n + row)
            if token_idx < mPositionIds.shape[0]:
                values = cute.make_rmem_tensor((4, ), cutlass.Float32)
                for value_idx in cutlass.range_constexpr(4):
                    feature_idx = lane_idx * 4 + value_idx
                    values[value_idx] = cutlass.Float32(sC[(feature_idx, row,
                                                            c_buffer)])

                if lane_idx >= 16:
                    position = mPositionIds[token_idx]
                    pair_base = (lane_idx * 4 - 64) // 2
                    for value_idx in cutlass.range_constexpr(0, 4, 2):
                        cosine = mCosSinCache[position,
                                              pair_base + value_idx // 2]
                        sine = mCosSinCache[position,
                                            pair_base + value_idx // 2 + 32]
                        x = values[value_idx]
                        y = values[value_idx + 1]
                        values[value_idx] = (cosine * x - sine * y).to(
                            cutlass.BFloat16).to(cutlass.Float32)
                        values[value_idx + 1] = (cosine * y + sine * x).to(
                            cutlass.BFloat16).to(cutlass.Float32)

                amax = cute.arch.fmax(
                    cute.arch.fmax(values[0], -values[0]),
                    cute.arch.fmax(values[1], -values[1]),
                )
                amax = cute.arch.fmax(
                    amax,
                    cute.arch.fmax(
                        cute.arch.fmax(values[2], -values[2]),
                        cute.arch.fmax(values[3], -values[3]),
                    ),
                )
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=4))
                if amax < cutlass.Float32(1.0e-12):
                    amax = cutlass.Float32(1.0e-12)

                scale_reg = cute.make_rmem_tensor((1, ), cutlass.Float8E8M0FNU)
                scale_reg[0] = (amax * cutlass.Float32(1.0 / 6.0)).to(
                    cutlass.Float8E8M0FNU)
                scale_byte = cute.recast_tensor(scale_reg, cutlass.Uint8)[0]
                exponent = cutlass.Uint32(scale_byte)
                inverse_bits = cutlass.Uint32(0)
                if exponent == cutlass.Uint32(254):
                    inverse_bits = cutlass.Uint32(0x00400000)
                else:
                    inverse_bits = (cutlass.Uint32(254) - exponent) << 23
                inverse_scale = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type,
                                 inverse_bits.ir_value()))
                for value_idx in cutlass.range_constexpr(4):
                    values[value_idx] = values[value_idx] * inverse_scale

                packed = _indexer_q_pack_fp4x4(
                    values[0],
                    values[1],
                    values[2],
                    values[3],
                )
                midpoint_adjust = cutlass.Uint16(0)
                for value_idx in cutlass.range_constexpr(4):
                    abs_value = cute.arch.fmax(values[value_idx],
                                               -values[value_idx])
                    nibble_adjust = cutlass.Uint16(1 << (value_idx * 4))
                    if abs_value == cutlass.Float32(0.75):
                        midpoint_adjust = midpoint_adjust | nibble_adjust
                    if abs_value == cutlass.Float32(1.75):
                        midpoint_adjust = midpoint_adjust | nibble_adjust
                    if abs_value == cutlass.Float32(3.5):
                        midpoint_adjust = midpoint_adjust | nibble_adjust
                packed = packed - midpoint_adjust
                magnitude = packed & cutlass.Uint16(0x7777)
                nonzero_sign = ((magnitude | (magnitude << 1)
                                 | (magnitude << 2))
                                & cutlass.Uint16(0x4444)) << 1
                packed = cutlass.Uint16(packed & (cutlass.Uint16(0x7777)
                                                  | nonzero_sign))
                mPacked_nml[head_idx * 32 + lane_idx, token_idx,
                            batch_idx] = packed

                exponent0 = cutlass.Uint32(
                    cute.arch.shuffle_sync(exponent, cutlass.Int32(0)))
                exponent1 = cutlass.Uint32(
                    cute.arch.shuffle_sync(exponent, cutlass.Int32(8)))
                exponent2 = cutlass.Uint32(
                    cute.arch.shuffle_sync(exponent, cutlass.Int32(16)))
                exponent3 = cutlass.Uint32(
                    cute.arch.shuffle_sync(exponent, cutlass.Int32(24)))
                if lane_idx == 0:
                    mIndexerScale_nml[
                        head_idx,
                        token_idx,
                        batch_idx,
                    ] = (exponent0 | (exponent1 << 8) | (exponent2 << 16)
                         | (exponent3 << 24))

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for smem to tmem load for scale factor tensor, then use it to partition smem memory (source) and tensor memory (destination).

        Args:
            sSF (cute.Tensor): The scale factor tensor in smem
            tSF (cute.Tensor): The scale factor tensor in tmem

        Returns:
            A tuple containing (tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t) where:
                - tiled_copy_s2t: The tiled copy operation for smem to tmem load for scale factor tensor(s2t)
                - tCsSF_compact_s2t: The partitioned scale factor tensor in smem
                - tSF_compact_s2t: The partitioned scale factor tensor in tmem
        """
        # (MMA, MMA_MN, MMA_K, STAGE)
        tCsSF_compact = cute.filter_zeros(sSF)
        # (MMA, MMA_MN, MMA_K)
        tCtSF_compact = cute.filter_zeros(tSF)

        # Make S2T CopyAtom and tiledCopy
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)

        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: Union[cutlass.Boolean, bool],
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for tensor memory load, then use it to partition tensor memory (source) and register array (destination).

        Args:
            tidx (cutlass.Int32): The thread index in epilogue warp groups
            tAcc (cute.Tensor): The accumulator tensor to be copied and partitioned
            gC_mnl (cute.Tensor): The global tensor C
            epi_tile (cute.Tile): The epilogue tiler
            use_2cta_instrs (bool): Whether use_2cta_instrs is enabled

        Returns:
            A tuple containing (tiled_copy_t2r, tTR_tAcc, tTR_rAcc) where:
                - tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
                - tTR_tAcc: The partitioned accumulator tensor
                - tTR_rAcc: The accumulated tensor in register used to hold t2r results
        """
        # Make tiledCopy for tensor memory load
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
        tAcc_epi = cute.flat_divide(
            tAcc[((None, None), 0, 0, None)],
            epi_tile,
        )
        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r,
                                                tAcc_epi[(None, None, 0, 0, 0)])

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_M, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, RestM, RestN, RestL)
        gC_mnl_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        # (T2R, T2R_M, T2R_N)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype)
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for shared memory store, then use it to partition register array (source) and shared memory (destination).

        Args:
            tiled_copy_t2r (cute.TiledCopy): The tiled copy operation for tmem to register copy(t2r)
            tTR_rC (cute.Tensor): The partitioned accumulator tensor
            tidx (cutlass.Int32): The thread index in epilogue warp groups
            sC (cute.Tensor): The shared memory tensor to be copied and partitioned
            sepi (cute.Tensor):

        Returns:
            A tuple containing (tiled_copy_r2s, tRS_rC, tRS_sC) where:
                - tiled_copy_r2s: The tiled copy operation for register to smem copy(r2s)
                - tRS_rC: The partitioned tensor C (register source)
                - tRS_sC: The partitioned tensor C (smem destination)
        """
        copy_atom_r2s = sm100_utils.get_smem_store_op(self.c_layout,
                                                      tTR_rC.element_type,
                                                      self.acc_dtype,
                                                      tiled_copy_t2r)
        if self.q_rope_fusion and tTR_rC.element_type == cutlass.Float8E4M3FN:
            copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),
                                                cutlass.Float8E4M3FN,
                                                num_bits_per_copy=128)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        # (R2S, R2S_M, R2S_N)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    def epilog_gmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        atom: Union[cute.CopyAtom, cute.TiledCopy],
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
    ) -> Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for global memory store, then use it to:
        partition shared memory (source) and global memory (destination) for TMA store version.

        Args:
            tidx (cutlass.Int32): The thread index in epilogue warp groups
            atom (Union[cute.CopyAtom, cute.TiledCopy]): The copy_atom_c to be used for TMA store version, or tiled_copy_t2r for none TMA store version
            gC_mnl (cute.Tensor): The global tensor C
            epi_tile (cute.Tile): The epilogue tiler
            sC (cute.Tensor): The shared memory tensor to be copied and partitioned

        Returns:
            A tuple containing (tma_atom_c, bSG_sC, bSG_gC) where:
                - tma_atom_c: The TMA copy atom
                - bSG_sC: The partitioned shared memory tensor C
                - bSG_gC: The partitioned global tensor C
        """
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, RestM, RestN, RestL)
        gC_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile)

        tma_atom_c = atom
        sC_for_tma_partition = cute.group_modes(sC, 0, 2)
        gC_for_tma_partition = cute.group_modes(gC_epi, 0, 2)
        # ((ATOM_V, REST_V), EPI_M, EPI_N)
        # ((ATOM_V, REST_V), EPI_M, EPI_N, RestM, RestN, RestL)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            sC_for_tma_partition,
            gC_for_tma_partition,
        )
        return tma_atom_c, bSG_sC, bSG_gC

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        a_major_mode: tcgen05.OperandMajorMode,
        b_dtype: Type[cutlass.Numeric],
        b_major_mode: tcgen05.OperandMajorMode,
        epi_tile: cute.Tile,
        c_dtype: Type[cutlass.Numeric],
        c_layout: utils.LayoutEnum,
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        smem_capacity: int,
        occupancy: int,
        q_fp8_fusion: bool = False,
        skip_c_smem: bool = False,
        extra_smem_bytes: int = 0,
    ) -> Tuple[int, int, int]:
        """Computes the optimal number of pipeline stages for operands.

        This method uses heuristics to determine the number of stages for the
        accumulator (ACC), A/B operands, and C operand based on the kernel
        configuration and available shared memory.

        Args:
            tiled_mma (cute.TiledMma): The tiled MMA object.
            mma_tiler_mnk (Tuple[int, int, int]): The shape (M, N, K) of the
                MMA tiler.
            a_dtype (Type[cutlass.Numeric]): Data type of operand A.
            a_major_mode (tcgen05.OperandMajorMode): Layout of operand A.
            b_dtype (Type[cutlass.Numeric]): Data type of operand B.
            b_major_mode (tcgen05.OperandMajorMode): Layout of operand B.
            epi_tile (cute.Tile): The epilogue tile shape.
            c_dtype (Type[cutlass.Numeric]): Data type of operand C.
            c_layout (utils.LayoutEnum): Layout of operand C.
            sf_dtype (Type[cutlass.Numeric]): Data type of the scale factors.
            sf_vec_size (int): Vector size of the scale factors.
            smem_capacity (int): Total available shared memory in bytes.
            occupancy (int): Target number of CTAs per SM.

        Returns:
            Tuple[int, int, int]: A tuple containing the number of stages for
                (ACC, A/B, C).
        """
        # ACC stages
        num_acc_stage = 1 if mma_tiler_mnk[1] == 256 else 2

        # Default C stages
        num_c_stage = 2

        # Calculate smem layout and size for one stage of A, B, SFA, SFB and C
        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            1,  # a tmp 1 stage is provided
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tiler_mnk,
            b_dtype,
            1,  # a tmp 1 stage is provided
        )
        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )
        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            c_dtype,
            c_layout,
            epi_tile,
            1,
        )

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_stage_one) +
            cute.size_in_bytes(b_dtype, b_smem_layout_staged_one) +
            cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one) +
            cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one))
        mbar_helpers_bytes = 1024
        c_bytes_per_stage = (0 if skip_c_smem else cute.size_in_bytes(
            c_dtype, c_smem_layout_staged_one))
        if q_fp8_fusion:
            c_bytes_per_stage += cute.size_in_bytes(
                cutlass.Float8E4M3FN,
                sm100_utils.make_smem_layout_epi(cutlass.Float8E4M3FN, c_layout,
                                                 epi_tile, 1))
        c_bytes = c_bytes_per_stage * num_c_stage
        # Account for 2048-byte alignment slack when sC is reclaimed plus any extra SMEM.
        align_slack = (2048 if skip_c_smem else 0) + extra_smem_bytes

        # Calculate A/B/SFA/SFB stages:
        # Start with total smem per CTA (capacity / occupancy)
        # Subtract reserved bytes and initial C stages bytes
        # Divide remaining by bytes needed per A/B/SFA/SFB stage
        num_ab_stage = (
            smem_capacity // occupancy -
            (mbar_helpers_bytes + align_slack + c_bytes)) // ab_bytes_per_stage

        # Refine epilogue stages:
        # Calculate remaining smem after allocating for A/B/SFA/SFB stages and reserved bytes
        # Add remaining unused smem to epilogue
        if c_bytes_per_stage > 0:
            num_c_stage += max(
                0,
                (smem_capacity - occupancy * ab_bytes_per_stage * num_ab_stage -
                 occupancy * (mbar_helpers_bytes + align_slack + c_bytes)) //
                (occupancy * c_bytes_per_stage),
            )

        return num_acc_stage, num_ab_stage, num_c_stage

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
        swizzle_size: cutlass.Constexpr = 1,
        raster_along_m: cutlass.Constexpr = True,
        split_k: cutlass.Constexpr = 1,
    ) -> Tuple[utils.PersistentTileSchedulerParams, Tuple[int, int, int]]:
        """Computes the grid size for the kernel launch.

        This method uses a persistent tile scheduler to determine the grid
        dimensions based on the output tensor shape and hardware constraints.

        Args:
            c (cute.Tensor): The output tensor C.
            cta_tile_shape_mnk (Tuple[int, int, int]): The shape (M, N, K) of the
                CTA tile.
            cluster_shape_mn (Tuple[int, int]): The shape of a CTA cluster.
            max_active_clusters (cutlass.Constexpr): The maximum number of
                active clusters supported by the hardware.
            swizzle_size (cutlass.Constexpr): Tile-scheduler swizzle size in
                clusters (1 = no swizzle).
            raster_along_m (cutlass.Constexpr): Tile-scheduler rasterization
                order (M-major when True).
            split_k (cutlass.Constexpr): K slices per output tile; the
                scheduler's L enumerates (batch, slice) pairs.

        Returns:
            A tuple containing the tile scheduler parameters and the computed
            grid shape.
        """
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        if split_k > 1:
            num_ctas_mnl = (
                num_ctas_mnl[0],
                num_ctas_mnl[1],
                num_ctas_mnl[2] * split_k,
            )
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, swizzle_size, raster_along_m)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters)

        return tile_sched_params, grid

    @staticmethod
    def needs_unpack_tma(
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
    ) -> bool:
        """Decide whether TMA must use the UNPACK_U8 variant for operands.

        Unpack is required when operand widths differ or either operand is
        6-bit. Otherwise TMA can use the natural packed format.
        """
        if a_dtype.width != b_dtype.width:
            return True
        if a_dtype.width == 6 or b_dtype.width == 6:
            return True
        return False

    @staticmethod
    def is_valid_dtypes_and_scale_factor_vec_size(
        ab_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        c_dtype: Type[cutlass.Numeric],
    ) -> bool:
        """Checks if the data types and scale factor vector size are a valid combination.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            sf_dtype (Type[cutlass.Numeric]): Data type of the scale factors.
            sf_vec_size (int): Vector size of the scale factors.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.

        Returns:
            bool: True if the combination is valid, False otherwise.
        """
        is_valid = True

        # Check valid ab_dtype
        if ab_dtype not in {
                cutlass.Float4E2M1FN,
                cutlass.Float8E5M2,
                cutlass.Float8E4M3FN,
        }:
            is_valid = False

        # Check valid sf_vec_size
        if sf_vec_size not in {16, 32}:
            is_valid = False

        # Check valid sf_dtype
        if sf_dtype not in {cutlass.Float8E8M0FNU, cutlass.Float8E4M3FN}:
            is_valid = False

        # Check valid sf_dtype and sf_vec_size combinations
        if sf_dtype == cutlass.Float8E4M3FN and sf_vec_size == 32:
            is_valid = False
        if ab_dtype in {cutlass.Float8E5M2, cutlass.Float8E4M3FN
                        } and sf_vec_size == 16:
            is_valid = False

        # Check valid c_dtype
        if c_dtype not in {
                cutlass.Float32,
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float8E5M2,
                cutlass.Float8E4M3FN,
        }:
            is_valid = False

        return is_valid

    @staticmethod
    def is_valid_layouts(
        ab_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the tensor layouts are valid for the given data types.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the layouts are valid, False otherwise.
        """
        is_valid = True

        if ab_dtype is cutlass.Float4E2M1FN and not (a_major == "k"
                                                     and b_major == "k"):
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_mma_tiler_and_cluster_shape(
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
    ) -> bool:
        """Checks if the MMA tiler and cluster shape are a valid combination.

        Args:
            mma_tiler_mn (Tuple[int, int]): The (M, N) shape of the MMA tiler.
            cluster_shape_mn (Tuple[int, int]): The (M, N) shape of the CTA cluster.

        Returns:
            bool: True if the combination is valid, False otherwise.
        """
        is_valid = True
        # Skip invalid mma tile shape
        if mma_tiler_mn[0] not in [128, 256]:
            is_valid = False
        if mma_tiler_mn[1] not in [64, 128, 192, 256]:
            is_valid = False
        # Skip illegal cluster shape
        if cluster_shape_mn[0] % (2 if mma_tiler_mn[0] == 256 else 1) != 0:
            is_valid = False
        # Skip invalid cluster shape
        if (cluster_shape_mn[0] * cluster_shape_mn[1] > 16
                or cluster_shape_mn[0] <= 0 or cluster_shape_mn[1] <= 0
                # Special cluster shape check for scale factor multicasts.
                # Due to limited size of scale factors, we can't multicast among more than 4 CTAs.
                or cluster_shape_mn[0] > 4 or cluster_shape_mn[1] > 4 or
                not is_power_of_2(cluster_shape_mn[0]) or
                not is_power_of_2(cluster_shape_mn[1])):
            is_valid = False
        return is_valid

    @staticmethod
    def is_valid_tensor_alignment(
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,  # noqa: E741 - CUTLASS names the batch mode L.
        ab_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the tensor dimensions are valid for memory alignment.

        Args:
            m (cutlass.Int64): The M dimension of the GEMM problem.
            n (cutlass.Int64): The N dimension of the GEMM problem.
            k (cutlass.Int64): The K dimension of the GEMM problem.
            l (cutlass.Int64): The batch dimension (L) of the GEMM problem.
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the tensor alignment is valid, False otherwise.
        """
        is_valid = True

        def check_contigous_16B_alignment(dtype, is_mode0_major, tensor_shape):
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // dtype.width
            return num_major_elements % num_contiguous_elements == 0

        if (not check_contigous_16B_alignment(ab_dtype, a_major == "m",
                                              (m, k, l))
                or not check_contigous_16B_alignment(ab_dtype, b_major == "n",
                                                     (n, k, l))
                or not check_contigous_16B_alignment(c_dtype, c_major == "m",
                                                     (m, n, l))):
            is_valid = False
        return is_valid

    @classmethod
    def can_implement(
        cls,
        ab_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        c_dtype: Type[cutlass.Numeric],
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,  # noqa: E741 - CUTLASS names the batch mode L.
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        """Checks if the kernel can implement the given GEMM problem.

        This method aggregates checks for data types, layouts, tile shapes,
        and alignment to determine if the configuration is supported.

        Args:
            ab_dtype (Type[cutlass.Numeric]): Data type of operands A and B.
            sf_dtype (Type[cutlass.Numeric]): Data type of the scale factors.
            sf_vec_size (int): Vector size of the scale factors.
            c_dtype (Type[cutlass.Numeric]): Data type of the output tensor C.
            mma_tiler_mn (Tuple[int, int]): The (M, N) shape of the MMA tiler.
            cluster_shape_mn (Tuple[int, int]): The (M, N) shape of the CTA
                cluster.
            m (cutlass.Int64): The M dimension of the GEMM problem.
            n (cutlass.Int64): The N dimension of the GEMM problem.
            k (cutlass.Int64): The K dimension of the GEMM problem.
            l (cutlass.Int64): The batch dimension (L) of the GEMM problem.
            a_major (str): The major layout of tensor A ('k' or 'm').
            b_major (str): The major layout of tensor B ('k' or 'n').
            c_major (str): The major layout of tensor C ('n' or 'm').

        Returns:
            bool: True if the configuration is supported, False otherwise.
        """
        can_implement = True
        # Skip unsupported types
        if not cls.is_valid_dtypes_and_scale_factor_vec_size(
                ab_dtype, sf_dtype, sf_vec_size, c_dtype):
            can_implement = False
        # Skip unsupported layouts
        if not cls.is_valid_layouts(ab_dtype, c_dtype, a_major, b_major,
                                    c_major):
            can_implement = False
        # Skip invalid mma tile shape and cluster shape
        if not cls.is_valid_mma_tiler_and_cluster_shape(mma_tiler_mn,
                                                        cluster_shape_mn):
            can_implement = False
        # Skip illegal problem shape for load/store alignment
        if not cls.is_valid_tensor_alignment(m, n, k, l, ab_dtype, c_dtype,
                                             a_major, b_major, c_major):
            can_implement = False
        return can_implement

    # fully dynamic shape
    @cute.jit
    def wrapper(
            self,
            m: cutlass.Int64,
            n: cutlass.Int64,
            k: cutlass.Int64,
            sf_m: cutlass.Int64,
            sf_n: cutlass.Int64,
            sf_k: cutlass.Int64,
            l: cutlass.
        Constexpr,  # noqa: E741 - Preserve the generic wrapper API.
            a_ptr: cute.Pointer,
            b_ptr: cute.Pointer,
            a_sf_ptr: cute.Pointer,
            b_sf_ptr: cute.Pointer,
            c_ptr: cute.Pointer,
            alpha_tensor: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            current_stream: cuda.CUstream,
            swap_ab: cutlass.Constexpr = False,
            epilogue_op: cutlass.Constexpr = lambda x: x,
            stream_k_out: Optional[cute.Pointer] = None,
            stream_k_masks: cutlass.Constexpr = (),
    ):
        """Executes the wrapped GEMM kernel with dynamically shaped tensors.

        Args:
            m (cutlass.Int64): The M dimension of the GEMM problem.
            n (cutlass.Int64): The N dimension of the GEMM problem.
            k (cutlass.Int64): The K dimension of the GEMM problem.
            sf_m (cutlass.Int64): The M dimension of the scale factor tensor.
            sf_n (cutlass.Int64): The N dimension of the scale factor tensor.
            sf_k (cutlass.Int64): The K dimension of the scale factor tensor.
            l (cutlass.Constexpr): The batch dimension (L) of the GEMM problem.
            a_ptr (cute.Pointer): Pointer to the A tensor.
            b_ptr (cute.Pointer): Pointer to the B tensor.
            a_sf_ptr (cute.Pointer): Pointer to the scale factor tensor for A.
            b_sf_ptr (cute.Pointer): Pointer to the scale factor tensor for B.
            c_ptr (cute.Pointer): Pointer to the C tensor.
            alpha_tensor (cute.Tensor): Device tensor to alpha scaling factor.
            max_active_clusters (cutlass.Constexpr): Maximum number of active
                clusters.
            current_stream (cuda.CUstream): CUDA stream for the operation.
            epilogue_op (cutlass.Constexpr, optional): Elementwise lambda
                function for the epilogue. Defaults to identity.
        """

        # m, k, l
        a_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_ordered_layout((m, k, l), order=(1, 0, 2)),
        )
        # n, k, l
        b_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_ordered_layout(
                (n, k, l),
                order=(1, 0, 2),
            ),
        )
        c_batch = self.stream_k_planes if cutlass.const_expr(
            self.stream_k) else l
        # m, n, l
        if cutlass.const_expr(swap_ab):
            c_tensor = cute.make_tensor(c_ptr,
                                        layout=cute.make_ordered_layout(
                                            (m, n, c_batch),
                                            order=(0, 1, 2),
                                        ))
        else:
            c_tensor = cute.make_tensor(c_ptr,
                                        layout=cute.make_ordered_layout(
                                            (m, n, c_batch),
                                            order=(1, 0, 2),
                                        ))
        # (1, int(sf_m/128), int(sf_k/4), 32, 4, 4).permute(3, 4, 1, 5, 2, 0) => (32, 4, int(sf_m/128), 4, int(sf_k/4), l)
        sfa_tensor = cute.make_tensor(a_sf_ptr,
                                      layout=cute.make_ordered_layout(
                                          (32, 4, sf_m, 4, sf_k, l),
                                          order=(2, 1, 4, 0, 3, 5),
                                      ))
        sfb_tensor = cute.make_tensor(b_sf_ptr,
                                      layout=cute.make_ordered_layout(
                                          (32, 4, sf_n, 4, sf_k, l),
                                          order=(2, 1, 4, 0, 3, 5),
                                      ))

        self(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor, alpha_tensor,
             max_active_clusters, current_stream, epilogue_op)
        if cutlass.const_expr(self.stream_k and stream_k_out is not None):
            span = cute.assume(m * n, 4)
            rows, cols = (n, m) if cutlass.const_expr(swap_ab) else (m, n)
            partials = cute.make_tensor(
                c_ptr,
                cute.make_layout((span, self.stream_k_planes),
                                 stride=(1, span)))
            result = cute.make_tensor(stream_k_out, cute.make_layout(span))
            reduce_streamk(
                partials,
                result,
                cutlass.Int32(cols),
                self.cluster_shape_mn[0] * self.cta_tile_shape_mnk[0],
                stream_k_masks,
                self.early_pdl,
            ).launch(grid=(cute.ceil_div(cols, 512), rows, 1),
                     block=(128, 1, 1),
                     stream=current_stream,
                     use_pdl=self.early_pdl)

    @cute.jit
    def wrapper_argmax(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        vocab_offset: cutlass.Int32,
        l: cutlass.Constexpr,  # noqa: E741 - Preserve wrapper API convention.
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """Execute block-scaled GEMM with fused greedy row-argmax (zero logits writeback)."""
        a_tensor = cute.make_tensor(a_ptr,
                                    layout=cute.make_ordered_layout(
                                        (m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(b_ptr,
                                    layout=cute.make_ordered_layout(
                                        (n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            argmax_tensor=argmax_tensor,
            vocab_offset=vocab_offset,
        )

    @cute.jit
    def wrapper_argmax_base(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        base_row_stride: cutlass.Int64,
        vocab_offset: cutlass.Int32,
        l: cutlass.Constexpr,  # noqa: E741 - Preserve wrapper API convention.
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        base_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """Execute block-scaled GEMM with fused ``argmax(base + bf16(acc))`` epilogue."""
        a_tensor = cute.make_tensor(a_ptr,
                                    layout=cute.make_ordered_layout(
                                        (m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(b_ptr,
                                    layout=cute.make_ordered_layout(
                                        (n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        base_tensor = cute.make_tensor(base_ptr,
                                       layout=cute.make_layout(
                                           (m, n), stride=(base_row_stride, 1)))
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            argmax_tensor=argmax_tensor,
            argmax_base_tensor=base_tensor,
            vocab_offset=vocab_offset,
        )

    @cute.jit
    def wrapper_argmax_gumbel(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        vocab_offset: cutlass.Int32,
        l: cutlass.Constexpr,  # noqa: E741 - Preserve wrapper API convention.
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        argmax_ptr: cute.Pointer,
        temps_ptr: cute.Pointer,
        seeds_ptr: cute.Pointer,
        offsets_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """Execute block-scaled GEMM with exact Block-32/64 Gumbel-Max / greedy epilogue."""
        a_tensor = cute.make_tensor(a_ptr,
                                    layout=cute.make_ordered_layout(
                                        (m, k, l), order=(1, 0, 2)))
        b_tensor = cute.make_tensor(b_ptr,
                                    layout=cute.make_ordered_layout(
                                        (n, k, l), order=(1, 0, 2)))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(argmax_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((m, n, l), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        sfb_tensor = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, l),
                                            order=(2, 1, 4, 0, 3, 5)),
        )
        argmax_tensor = cute.make_tensor(argmax_ptr, layout=cute.make_layout(m))
        temps_tensor = cute.make_tensor(temps_ptr, layout=cute.make_layout(m))
        seeds_tensor = cute.make_tensor(seeds_ptr, layout=cute.make_layout(m))
        offsets_tensor = cute.make_tensor(offsets_ptr,
                                          layout=cute.make_layout(m))
        self(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            argmax_tensor=argmax_tensor,
            vocab_offset=vocab_offset,
            argmax_temps_tensor=temps_tensor,
            argmax_seeds_tensor=seeds_tensor,
            argmax_offsets_tensor=offsets_tensor,
        )

    @cute.jit
    def wrapper_indexer_q_swap_ab(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        cos_sin_rows: cutlass.Int64,
        batch_count: cutlass.Constexpr,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        packed_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        position_ids_ptr: cute.Pointer,
        cos_sin_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        """Run indexer Q with features on MMA-M and tokens on MMA-N.

        The GEMM boundary is a logical column-major BF16 ``[N, M]`` view.
        It is never written to global memory; the custom epilogue drains it to
        the existing BF16 shared-memory stage, then writes the production
        packed-FP4 and four-UE8M0-per-head outputs directly.
        """
        # Swap A/B so the fixed 8192 output features occupy hardware MMA-M and
        # the small dynamic token count occupies hardware MMA-N.
        weight_tensor = cute.make_tensor(
            b_ptr,
            layout=cute.make_ordered_layout((n, k, batch_count),
                                            order=(1, 0, 2)),
        )
        input_tensor = cute.make_tensor(
            a_ptr,
            layout=cute.make_ordered_layout((m, k, batch_count),
                                            order=(1, 0, 2)),
        )
        weight_sf_tensor = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, sf_n, 4, sf_k, batch_count),
                order=(2, 1, 4, 0, 3, 5),
            ),
        )
        input_sf_tensor = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, sf_m, 4, sf_k, batch_count),
                order=(2, 1, 4, 0, 3, 5),
            ),
        )

        # Only the shape/layout participate in scheduling and TMEM partitioning.
        # The custom epilogue does not issue a TMA store through this tensor.
        c_boundary_tensor = cute.make_tensor(
            cute.recast_ptr(packed_ptr, dtype=cutlass.BFloat16),
            layout=cute.make_ordered_layout((n, m, batch_count),
                                            order=(0, 1, 2)),
        )
        packed_tensor = cute.make_tensor(
            cute.recast_ptr(packed_ptr, dtype=cutlass.Uint16),
            layout=cute.make_ordered_layout((n // 4, m, batch_count),
                                            order=(0, 1, 2)),
        )
        scale_tensor = cute.make_tensor(
            cute.recast_ptr(scale_ptr, dtype=cutlass.Uint32),
            layout=cute.make_ordered_layout((n // 128, m, batch_count),
                                            order=(0, 1, 2)),
        )
        position_ids_tensor = cute.make_tensor(position_ids_ptr,
                                               cute.make_layout((m, )))
        cos_sin_cache_tensor = cute.make_tensor(
            cos_sin_ptr,
            layout=cute.make_ordered_layout((cos_sin_rows, 64), order=(1, 0)),
        )

        self(
            weight_tensor,
            input_tensor,
            weight_sf_tensor,
            input_sf_tensor,
            c_boundary_tensor,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            packed_tensor=packed_tensor,
            indexer_scale_tensor=scale_tensor,
            position_ids_tensor=position_ids_tensor,
            cos_sin_cache_tensor=cos_sin_cache_tensor,
        )


Sm100BlockScaledPersistentDenseGemmKernel.kernel.set_name_prefix(
    Sm100BlockScaledPersistentDenseGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@cute.jit
def cvt_sf_MKL_to_M32x4xrm_K4xrk_L(
    sf_ref_tensor: cute.Tensor,
    sf_mma_tensor: cute.Tensor,
):
    """Converts a scale factor tensor from MKL to an MMA-compatible layout.

    Args:
        sf_ref_tensor (cute.Tensor): The source tensor in MKL layout.
        sf_mma_tensor (cute.Tensor): The destination tensor in the target MMA
            layout M(32x4xrest_m) x K(4xrest_k) x L.
    """
    # sf_mma_tensor has flatten shape (32, 4, rest_m, 4, rest_k, l)
    # group to ((32, 4, rest_m), (4, rest_k), l)
    sf_mma_tensor = cute.group_modes(sf_mma_tensor, 0, 3)
    sf_mma_tensor = cute.group_modes(sf_mma_tensor, 1, 3)
    for i in cutlass.range(cute.size(sf_ref_tensor)):
        mkl_coord = sf_ref_tensor.layout.get_hier_coord(i)
        sf_mma_tensor[mkl_coord] = sf_ref_tensor[mkl_coord]
