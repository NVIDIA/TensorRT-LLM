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

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Compute H32 MXFP4 scores and emit Top-512 candidates on SM100.

Adapted from TensorRT-LLM's prefill/fp4_safe_filter.py. Two math groups share
four queries and process adjacent key tiles. Each warp writes its own bank
of (key index, FP32 score) pairs. A negative count requests exact recovery.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float8E8M0FNU
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ._kernels import memory as indexer_memory
from ._kernels import tensor_utils as indexer_tensor_utils
from ._kernels.ordering import PipelineTmaAsync as IndexerPipelineTmaAsync
from ._kernels.packed import add_packed_f32x2 as indexer_add_packed_f32x2
from ._kernels.packed import fma_packed_f32x2 as indexer_fma_packed_f32x2
from ._kernels.pdl import pdl_prologue
from ._kernels.prefill.fp4_safe_filter import (
    FP4PrefillMQALogitsKernel,
    utccp_required_smem_warp_transpose,
)
from ._kernels.prefill.subset_barrier import subset_barrier


@dsl_user_op
def _emit_pair(
    bank,
    x0,
    x1,
    threshold0,
    threshold1,
    end0,
    end1,
    col,
    cursor0,
    cursor1,
    span,
    row_words: int,
    *,
    loc=None,
    ip=None,
):
    """Emit candidates for two rows into private per-warp banks.

    Emit the original FP32 bits, never a narrowed threshold or score. Count
    every hit, including overflow, so K3 can request exact K4 recovery.
    """
    args = [bank.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
    args.extend(
        cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (x0, x1, threshold0, threshold1)
    )
    args.extend(
        cutlass.Int32(v).ir_value(loc=loc, ip=ip) for v in (end0, end1, col, cursor0, cursor1, span)
    )
    # The ballot result is uniform. At long contexts many tiles have no
    # candidates, in which case no lane needs an address or prefix sum.
    asm = """{
        .reg .pred p0, p1, store0, store1;
        .reg .b32 m0, m1, lower, off0, off1, n0, n1, b0, b1;
        .reg .b64 addr0, addr1;
        setp.ge.f32 p0, $3, $5;
        setp.ge.f32 p1, $4, $6;
        setp.lt.and.s32 p0, $9, $7, p0;
        setp.lt.and.s32 p1, $9, $8, p1;
        vote.ballot.sync.b32 m0, p0, 0xffffffff;
        vote.ballot.sync.b32 m1, p1, 0xffffffff;
        .reg .pred empty;
        .reg .b32 hits;
        mov.b32 $0, $10;
        mov.b32 $1, $11;
        or.b32 hits, m0, m1;
        setp.eq.u32 empty, hits, 0;
        @empty bra.uni no_hits;
        mov.u32 lower, %lanemask_lt;
        and.b32 off0, lower, m0;
        and.b32 off1, lower, m1;
        popc.b32 off0, off0;
        popc.b32 off1, off1;
        popc.b32 n0, m0;
        popc.b32 n1, m1;
        add.u32 off0, off0, $10;
        add.u32 off1, off1, $11;
        add.u32 $0, $10, n0;
        add.u32 $1, $11, n1;
        setp.lt.and.u32 store0, off0, $12, p0;
        setp.lt.and.u32 store1, off1, $12, p1;
        mad.wide.u32 addr0, off0, 8, $2;
        mad.wide.u32 addr1, off1, 8, $2;
        mov.b32 b0, $3;
        mov.b32 b1, $4;
        @store0 st.global.v2.b32 [addr0], {$9,b0};
        @store1 st.global.v2.b32 [addr1+ROW_BYTES], {$9,b1};
        no_hits:
    }""".replace("ROW_BYTES", str(row_words * 8))
    r = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32,i32)>"),
        args,
        asm,
        "=&r,=&r,l,f,f,f,f,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, r, [i], loc=loc, ip=ip))
        for i in range(2)
    )


@cute.jit
def _reduce_pair(x, y, w):
    """Mirror DeepGEMM sm100_mqa_logits.cuh's two packed FMA chains.

    The reduction order matters for scores separated by only one FP32 ULP.
    Preserve (lane0 + lane2) + (lane1 + lane3) and do not reassociate.
    """
    zero = cute.full((4,), 0.0, dtype=cutlass.Float32)
    acc0 = cute.full((4,), 0.0, dtype=cutlass.Float32)
    acc1 = cute.full((4,), 0.0, dtype=cutlass.Float32)
    for h4 in cutlass.range_constexpr(8):
        a = cute.make_tensor(x.iterator + 4 * h4, cute.make_layout(4)).load()
        b = cute.make_tensor(y.iterator + 4 * h4, cute.make_layout(4)).load()
        if cutlass.const_expr(h4 < 6):
            r0 = indexer_add_packed_f32x2(a, abs(a), rnd="rn")
            r1 = indexer_add_packed_f32x2(b, abs(b), rnd="rn")
        else:
            r0 = cute.max(a, zero, propagate_nan=False)
            r1 = cute.max(b, zero, propagate_nan=False)
        wa = cute.make_tensor(w.iterator + 4 * h4, cute.make_layout(4)).load()
        wb = cute.make_tensor(w.iterator + 32 + 4 * h4, cute.make_layout(4)).load()
        acc0 = indexer_fma_packed_f32x2(r0, wa, acc0, rnd="rn")
        acc1 = indexer_fma_packed_f32x2(r1, wb, acc1, rnd="rn")
    p, q = indexer_add_packed_f32x2((acc0[0], acc0[1]), (acc0[2], acc0[3]), rnd="rn")
    u, v = indexer_add_packed_f32x2((acc1[0], acc1[1]), (acc1[2], acc1[3]), rnd="rn")
    return p + q, u + v


class GvrV2FusedFilter(FP4PrefillMQALogitsKernel):
    """Reuse the MXFP4 MMA setup with a two-row GVR epilogue."""

    def __init__(self, num_sms: int, row_words: int) -> None:
        super().__init__(
            num_heads=32,
            top_k=512,
            head_dim=128,
            num_sms=num_sms,
            mode="filter",
            full_q_blocks=True,
            num_epi_subtiles=1,
            num_q_stages=1,
            num_umma_stages=1,
            num_kv_stages=4,
            use_batched_store=False,
            math_registers=112,
            store_registers=32,
            max_w_in_reg=32,
            remove_online_sf_transpose=True,
            glm_mid_kv=True,
            glm_dual_kv=True,
            splits=1,
            pdl=True,
        )
        self.row_words = row_words

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,  # KV: [num_kv_tokens, head_dim/2] uint8 (FP4 packed)
        kv_scales: cute.Tensor,  # [num_kv_tokens] int32 (4 UE8M0 packed per token)
        b: cute.Tensor,  # Q: [N, head_dim/2, num_q_blocks] uint8 (FP4 packed)
        sf_q: cute.Tensor,  # Q SF: [N_padded, num_q_blocks] int32 (4 UE8M0 per token)
        weights: cute.Tensor,  # [N, num_q_blocks] epi_dtype (cast by host wrapper)
        tau: cute.Tensor,
        banks: cute.Tensor,
        counts: cute.Tensor,
        cu_seq_len_k_end: cute.Tensor,  # [num_q_tokens] int32
        num_q_tokens: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        half_head_dim = self.head_dim * self.input_dtype.width // 8

        # Recast KV to FP4. Each uint8 byte becomes 2 FP4 elements,
        # so layout positions and the iterator scale accordingly.
        kv_fp4 = cute.recast_tensor(kv, self.input_dtype)

        # Q (b) was passed as uint8 (FP4-packed bytes); recast to FP4 so MMA
        # type inference and TMA descriptors are correct.
        b = cute.recast_tensor(b, self.input_dtype)
        # Contiguous KV view: [block_kv, head_dim, num_kv_blocks] FP4 elements.
        # Two elements share a byte; each row occupies head_dim/2 bytes.
        num_kv_blocks = num_kv_tokens // self.block_kv
        kv_layout = cute.make_layout(
            (self.block_kv, self.head_dim, num_kv_blocks),
            stride=(self.head_dim, 1, self.block_kv * self.head_dim),
        )
        a = cute.make_tensor(kv_fp4.iterator, kv_layout)

        # SF KV view: int32 (4 UE8M0 packed), contiguous per token.
        # [block_kv, num_kv_blocks] stride (1, block_kv)
        sf_kv_layout = cute.make_layout(
            (self.block_kv, num_kv_blocks),
            stride=(1, self.block_kv),
        )
        sf_kv = cute.make_tensor(kv_scales.iterator, sf_kv_layout)

        a_dtype = a.element_type
        b_dtype = b.element_type
        a_major = indexer_tensor_utils.LayoutEnum.from_tensor(a).mma_major_mode()
        b_major = indexer_tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()

        tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # ---- TMA for KV (A): contiguous [block_kv, head_dim, num_kv_blocks] ----
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        self.a_tma_smem_layout = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K,
            (self.block_kv, self.head_dim),
            a_dtype,
            self.num_kv_stages,
        )
        a_smem_per_stage = cute.slice_(self.a_tma_smem_layout, (None, None, 0))
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            tma_load_op,
            a,
            a_smem_per_stage,
            (self.block_kv, self.head_dim),
        )

        # TMA for Q (B) — full K=128, L dim = num_q_blocks
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # TMA for Weights — [N, num_q_blocks], tile [N], L=num_q_blocks
        self.w_smem_layout_staged = cute.make_layout(
            (self.N, self.num_q_stages),
            stride=(1, self.w_stage_stride),
        )
        w_smem_per_stage = cute.select(self.w_smem_layout_staged, mode=[0])
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            tma_load_op,
            weights,
            w_smem_per_stage,
            self.w_smem_layout_staged.shape[:1],
        )

        # TMA loads one int32 scale pack per key; UMMA transposes the
        # row-major SMEM tile into UTCCP chunk layout.
        self.sf_kv_smem_layout_staged = cute.make_layout((self.block_kv, self.num_kv_stages))
        sf_kv_smem_per_block = cute.make_layout((self.block_kv,))
        tma_atom_sf_kv, tma_tensor_sf_kv = cpasync.make_tiled_tma_atom(
            tma_load_op,
            sf_kv,
            sf_kv_smem_per_block,
            (self.block_kv,),
        )

        # TMA loads N Q-scale entries into an N_padded allocation aligned for UTCCP.
        # UTCCP copies the padded region, but MMA and the epilogue consume only N entries.
        N_padded = ((self.N + 127) // 128) * 128
        self.N_padded = N_padded
        # sf_q stage stride in int32 elem (= 4 bytes/elem). Pad to 128B (= 32 int32).
        sf_q_stage_bytes = N_padded * 4
        sf_q_stage_stride_int32 = ((sf_q_stage_bytes + 127) // 128 * 128) // 4
        self.sf_q_smem_layout_staged = cute.make_layout(
            (N_padded, self.num_q_stages),
            stride=(1, sf_q_stage_stride_int32),
        )
        # Use an N-wide TMA view with the padded allocation's stage stride.
        # This satisfies the TMA layout symmetry check while preserving UTCCP alignment.
        self.sf_q_tma_smem_layout_staged = cute.make_layout(
            (self.N, self.num_q_stages),
            stride=(1, sf_q_stage_stride_int32),
        )
        sf_q_tma_smem_per_stage = cute.select(self.sf_q_tma_smem_layout_staged, mode=[0])
        tma_atom_sf_q, tma_tensor_sf_q = cpasync.make_tiled_tma_atom(
            tma_load_op,
            sf_q,
            sf_q_tma_smem_per_stage,
            (self.N,),
        )

        b_copy_size = cute.size_in_bytes(b_dtype, b_smem_layout)
        w_copy_size = self.N * self.weight_bytes
        # Per KV block (FP4):
        #   block_kv * (head_dim/2) bytes data + block_kv * 4 bytes SF
        self.num_kv_sf_tma_bytes = self.block_kv * half_head_dim + self.block_kv * 4
        # Q, Q scales and weights share a barrier; count the Q-scale
        # transfer as N * 4 bytes to match the TMA descriptor.
        sf_q_tma_bytes = self.N * 4
        self.num_q_tma_bytes = b_copy_size * atom_thr_size + sf_q_tma_bytes + w_copy_size

        num_q_blocks = (num_q_tokens + self.block_q - 1) // self.block_q
        num_ctas = min(num_q_blocks, self.num_sms) * self.splits

        @cute.struct
        class SharedStorage:
            kv_mbar_0: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages * 2]
            kv_mbar_1: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages * 2]
            q_mbar: cute.struct.MemRange[cutlass.Int64, self.num_q_stages * 2]
            umma_mbar_0: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages * 2]
            umma_mbar_1: cute.struct.MemRange[cutlass.Int64, self.num_umma_stages * 2]
            # SFB WAR-closure mbarrier pair (1 stage: full + unused empty).
            sfb_war_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_w,
            tma_tensor_w,
            weights,
            tma_atom_sf_kv,
            tma_tensor_sf_kv,
            tma_atom_sf_q,
            tma_tensor_sf_q,
            tau,
            banks,
            counts,
            cu_seq_len_k_end,
            num_q_tokens,
            num_q_blocks,
            num_kv_tokens,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.a_tma_smem_layout,
            self.b_smem_layout_staged,
            self.w_smem_layout_staged,
            self.sf_kv_smem_layout_staged,
            self.sf_q_smem_layout_staged,
            self.sf_q_tma_smem_layout_staged,
            self.tmem_sfa_layout,
            self.tmem_sfb_layout,
            self.sfa_chunk_smem_layout,
            self.sfb_chunk_smem_layout,
            self.copy_atom_s2t,
            self.epi_tile,
            SharedStorage,
        ).launch(
            grid=(1, 1, num_ctas),
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=2 if self.num_groups == 1 else 1,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,  # KV: [block_kv, head_dim, num_kv_blocks] (FP4)
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,  # Q (L dim = num_q_blocks, FP4)
        tma_atom_w: cute.CopyAtom,
        mW_tma: cute.Tensor,  # Weights TMA coord tensor [N, num_q_blocks]
        mW_raw: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,  # SF KV TMA coord tensor [block_kv, num_kv_blocks] int32
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,  # SF Q TMA coord tensor [N_padded, num_q_blocks] int32
        mTau: cute.Tensor,
        mBanks: cute.Tensor,
        mCounts: cute.Tensor,
        mCuSeqLenKEnd: cute.Tensor,  # [num_q_tokens] int32
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        w_smem_layout_staged: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        sf_q_tma_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        pdl_prologue(self.pdl)
        self._gemm_body(
            tiled_mma,
            tma_atom_a,
            mA_mkl,
            tma_atom_b,
            mB_nkl,
            tma_atom_w,
            mW_tma,
            mW_raw,
            tma_atom_sf_kv,
            mSF_KV_tma,
            tma_atom_sf_q,
            mSF_Q_tma,
            mTau,
            mBanks,
            mCounts,
            mCuSeqLenKEnd,
            num_q_tokens,
            num_q_blocks,
            num_kv_tokens,
            cluster_layout_vmnk,
            a_smem_layout_staged,
            a_tma_smem_layout,
            b_smem_layout_staged,
            w_smem_layout_staged,
            sf_kv_smem_layout_staged,
            sf_q_smem_layout_staged,
            sf_q_tma_smem_layout_staged,
            tmem_sfa_layout,
            tmem_sfb_layout,
            sfa_chunk_smem_layout,
            sfb_chunk_smem_layout,
            copy_atom_s2t,
            epi_tile,
            SharedStorage,
        )

    @cute.jit
    def _gemm_body(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW_tma: cute.Tensor,
        mW_raw: cute.Tensor,
        tma_atom_sf_kv: cute.CopyAtom,
        mSF_KV_tma: cute.Tensor,
        tma_atom_sf_q: cute.CopyAtom,
        mSF_Q_tma: cute.Tensor,
        mTau: cute.Tensor,
        mBanks: cute.Tensor,
        mCounts: cute.Tensor,
        mCuSeqLenKEnd: cute.Tensor,
        num_q_tokens: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        num_kv_tokens: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        a_tma_smem_layout: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        w_smem_layout_staged: cute.Layout,
        sf_kv_smem_layout_staged: cute.Layout,
        sf_q_smem_layout_staged: cute.Layout,
        sf_q_tma_smem_layout_staged: cute.Layout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_chunk_smem_layout: cute.Layout,
        sfb_chunk_smem_layout: cute.Layout,
        copy_atom_s2t: cute.CopyAtom,
        epi_tile: cute.Tile,
        SharedStorage: cutlass.Constexpr,
    ):
        smem = indexer_memory.SmemAllocator()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        # Warp roles
        warpgroup_idx = warp_idx // 4
        is_math_warp = warp_idx < self.num_math_warps
        is_tma_warp_0 = warp_idx == self.num_math_warps + 0
        is_tma_warp_1 = warp_idx == self.num_math_warps + 1
        is_tma_warp = is_tma_warp_0 | is_tma_warp_1
        is_umma_warp_0 = warp_idx == self.num_math_warps + 2
        is_umma_warp_1 = warp_idx == self.num_math_warps + 3

        # Grid-stride scheduler: this SM handles q_block_idx = sm_idx,
        # sm_idx+num_sms, ...
        NUM_MATH_WG = self.num_groups  # kNumMathWarpGroups
        sm_idx = bidz // self.splits

        # Shared-K dense score production with row-specific filtering in the
        # epilogue. Only candidates passing the lower bound are stored.
        def _active(qb, _ends=mCuSeqLenKEnd):
            e = max(
                max(_ends[qb * 4], _ends[qb * 4 + 1]), max(_ends[qb * 4 + 2], _ends[qb * 4 + 3])
            )
            return 2 * max(1, (e + 255) // 256)

        current_num_kv = _active(sm_idx)

        def _kv_lo_for_block(qb, _start=(bidz % self.splits) * NUM_MATH_WG):
            return _start

        current_kv_lo = _kv_lo_for_block(sm_idx)

        if is_tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_sf_kv)
            cpasync.prefetch_descriptor(tma_atom_sf_q)

        storage = smem.allocate(SharedStorage)

        # === Pipelines ===
        prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)

        # All 16 math warps signal the Q pipeline once per stage through lane 0.
        q_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_math_warps)
        q_pipeline = IndexerPipelineTmaAsync.create(
            barrier_storage=storage.q_mbar.data_ptr(),
            num_stages=self.num_q_stages,
            producer_group=prod_group,
            consumer_group=q_cons_group,
            tx_count=self.num_q_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            tidx=tidx,
            defer_sync=True,
        )
        q_prod_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_q_stages
        )
        # All four math warp groups advance through the same query tiles.
        q_cons_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )
        # UMMA warps observe Q pipeline (wait only, no release)
        # to ensure Q is in SMEM before GEMM. Critical for UMMA warp 1
        # since TMA warp 1 only loads KV1 (not Q).
        q_cons_state_umma_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )
        q_cons_state_umma_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_q_stages
        )

        # UMMA waits on and releases the shared KV/scale pipeline.
        # Math consumes accumulators and does not release this pipeline.
        kv_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        kv_pipeline_0 = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.kv_mbar_0.data_ptr(),
            num_stages=self.num_kv_stages,
            producer_group=prod_group,
            consumer_group=kv_cons_group,
            tx_count=self.num_kv_sf_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        kv_pipeline_1 = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.kv_mbar_1.data_ptr(),
            num_stages=self.num_kv_stages,
            producer_group=prod_group,
            consumer_group=kv_cons_group,
            tx_count=self.num_kv_sf_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        kv_prod_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_kv_stages
        )
        kv_prod_state_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_kv_stages
        )
        # UMMA consumer states (wait + release, owns the pipeline).
        # Math reads block-scaled accumulators and does not consume the KV+SF pipeline.
        kv_cons_state_umma_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_kv_stages
        )
        kv_cons_state_umma_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_kv_stages
        )

        # UMMA pipelines (per-group)
        math_threads_per_group = self.num_math_threads // self.num_groups
        umma_pipeline_0 = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar_0.data_ptr(),
            num_stages=self.num_umma_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, math_threads_per_group),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        umma_pipeline_1 = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar_1.data_ptr(),
            num_stages=self.num_umma_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, math_threads_per_group),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Both UMMA warps must finish reading SFB before warp 0 overwrites it.
        # Each warp commits its final MMA to this single-stage mbarrier; warp 0
        # waits for both commits. A named barrier orders issue, not MMA completion.
        sfb_war_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.sfb_war_mbar.data_ptr(),
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_groups),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        sfb_war_prod_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
        sfb_war_cons_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

        umma_prod_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_umma_stages
        )
        umma_prod_state_1 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_umma_stages
        )
        umma_cons_state_0 = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_umma_stages
        )

        # TMEM synchronization covers 576 math/UMMA threads, excluding TMA.
        # Math warp 0 allocates and waits for the final epilogue consumers.
        tmem_alloc_num_threads = self.num_math_threads + 32 * self.num_groups
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=tmem_alloc_num_threads)
        tmem = indexer_memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,  # math warp 0 does alloc+free (last TMEM consumer)
            is_two_cta=False,
            arch=self.arch_str,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        # SMEM allocation: per-group KV + shared Q
        sKV_0 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sKV_1 = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sQ = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        # SF_Q SMEM (int32, packed UE8M0; flat layout, transposed
        # in-place by UMMA warp before UTCCP).
        sSF_Q = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_q_smem_layout_staged,
            byte_alignment=128,
        )
        # Weights SMEM: [N, num_q_stages], shared Q barrier
        sW = smem.allocate_tensor(
            element_type=self.weight_dtype,
            layout=w_smem_layout_staged,
            byte_alignment=128,
        )
        # SF_KV SMEM (int32, packed UE8M0; flat layout, transposed
        # in-place by UMMA warp before UTCCP).
        sSF_KV_0 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=128,
        )
        sSF_KV_1 = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=sf_kv_smem_layout_staged,
            byte_alignment=128,
        )

        a_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )
        b_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
        )

        # Partition KV (A): tile [block_kv, head_dim], coord = (0, 0, kv_block_idx)
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        gA = cute.local_tile(
            mA_mkl,
            (self.block_kv, self.head_dim),
            coord=(None, None, None),
        )
        # sKV SMEM view for TMA: group (block_kv, head_dim) into one mode to match
        # GMEM's ((block_kv,head_dim), ...) shape from group_modes(gA, 0, 2).
        # Use .outer (plain layout); swizzle is captured by sKV_0's iterator.
        sKV_0_for_tma = cute.make_tensor(
            sKV_0.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        sKV_1_for_tma = cute.make_tensor(
            sKV_1.iterator, cute.group_modes(a_tma_smem_layout.outer, 0, 2)
        )
        tAsA_0, tAgA_0 = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            sKV_0_for_tma,
            cute.group_modes(gA, 0, 2),
        )
        tAsA_1, tAgA_1 = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            sKV_1_for_tma,
            cute.group_modes(gA, 0, 2),
        )

        # Partition Q (B): shared SMEM, L dim = num_q_blocks
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.mma_tiler, (0, None, None)),
            (None, None, None),
        )
        tCgB = thr_mma.partition_B(gB_nkl)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tBgB = tBgB[(None, 0, None, None)]  # [tma, K, L]

        # Partition Weights: standalone TMA, [N, num_q_blocks] → [N] per stage
        w_cta_layout = cute.make_layout((1,))
        tWsW, tWgW = cpasync.tma_partition(
            tma_atom_w,
            0,
            w_cta_layout,
            cute.group_modes(sW, 0, 1),
            cute.group_modes(mW_tma, 0, 1),
        )

        # Partition SF KV: [block_kv, num_kv_blocks]; tile by (block_kv,).
        # Strides are int32-element units.
        sf_kv_tma_view_layout = cute.make_layout(
            (self.block_kv, self.num_kv_stages),
            stride=(1, self.block_kv),
        )
        sSF_KV_0_for_tma = cute.make_tensor(sSF_KV_0.iterator, sf_kv_tma_view_layout)
        sSF_KV_1_for_tma = cute.make_tensor(sSF_KV_1.iterator, sf_kv_tma_view_layout)
        # GMEM: local_tile by block_kv to match atom's tile size
        gSF_KV = cute.local_tile(mSF_KV_tma, (self.block_kv,), coord=(None, None))
        tSsSF_KV_0, tSgSF_KV_0 = cpasync.tma_partition(
            tma_atom_sf_kv,
            0,
            cute.make_layout(1),
            sSF_KV_0_for_tma,
            gSF_KV,
        )
        tSsSF_KV_1, tSgSF_KV_1 = cpasync.tma_partition(
            tma_atom_sf_kv,
            0,
            cute.make_layout(1),
            sSF_KV_1_for_tma,
            gSF_KV,
        )

        # Partition the N-wide TMA view using the padded SMEM stage stride.
        # UTCCP uses the full N_padded allocation; TMA leaves the tail untouched.
        sSF_Q_for_tma = cute.make_tensor(sSF_Q.iterator, sf_q_tma_smem_layout_staged)
        sf_q_cta_layout = cute.make_layout((1,))
        tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
            tma_atom_sf_q,
            0,
            sf_q_cta_layout,
            cute.group_modes(sSF_Q_for_tma, 0, 1),
            cute.group_modes(mSF_Q_tma, 0, 1),
        )

        # MMA fragments
        tCrA_0 = tiled_mma.make_fragment_A(sKV_0)
        tCrA_1 = tiled_mma.make_fragment_A(sKV_1)
        tCrB = tiled_mma.make_fragment_B(sQ)  # shared
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        # Staged acc (fp16_gemm_3 pattern): append UMMA stage dim
        # shape: (*acc_shape, STAGE) — dynamic index on last dim reduces rank
        us = self.num_umma_stages
        cols = self.num_tmem_alloc_cols
        acc_shape_staged = cute.append(acc_shape, us)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)

        # TMEM layout info (allocation deferred to UMMA/Math warp branches)
        cols_per_group = cols * us * (32 // self.acc_dtype.width)
        num_tmem_alloc_cols_total = self.num_tmem_alloc_cols_total

        # Epilogue setup
        c_layout = indexer_tensor_utils.LayoutEnum.ROW_MAJOR
        epi_sub_mn = (epi_tile[0], 32)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            c_layout,
            self.acc_dtype,
            self.acc_dtype,
            epi_sub_mn,
            use_2cta_instrs,
        )

        # Grid-stride Q scheduling advances by num_sms. Math warps nest
        # KV-pair loops inside Q blocks; TMA/UMMA use a flat loop.
        q_block_idx = cutlass.Int32(sm_idx)
        kv_idx = cutlass.Int32(current_kv_lo)
        num_kv = current_num_kv
        # Sentinel: no previous Q block (forces initial Q load)
        prev_q_block_idx = num_q_blocks  # out-of-range sentinel

        next_q_block_idx = q_block_idx
        next_kv_idx = kv_idx
        next_num_kv = num_kv
        has_work = q_block_idx < num_q_blocks

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # ===== WARP-SPECIALIZED EXECUTION =====

        if is_tma_warp_0:
            # TMA warp 0: loads Q+SF_Q+Weights (on Q-block change) + KV group 0
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

            # Prefetch first Q block before the loop
            q_pipeline.producer_acquire(q_prod_state)
            q_bar = q_pipeline.producer_get_barrier(q_prod_state)
            cute.copy(
                tma_atom_b,
                tBgB[(None, 0, next_q_block_idx)],
                tBsB[(None, q_prod_state.index)],
                tma_bar_ptr=q_bar,
                mcast_mask=b_mcast_mask,
            )
            # SF_Q TMA load — under same q_bar as Q + W.
            cute.copy(
                tma_atom_sf_q,
                tSF_Q_gSF_Q[(None, next_q_block_idx)],
                tSF_Q_sSF_Q[(None, q_prod_state.index)],
                tma_bar_ptr=q_bar,
            )
            cute.copy(
                tma_atom_w,
                tWgW[(None, next_q_block_idx)],
                tWsW[(None, q_prod_state.index)],
                tma_bar_ptr=q_bar,
            )
            q_prod_state.advance()

            while has_work:
                q_block_idx_old = prev_q_block_idx
                prev_q_block_idx = next_q_block_idx
                q_block_idx = next_q_block_idx
                kv_idx = next_kv_idx
                num_kv = next_num_kv

                # On Q-block change: prefetch Q for the NEXT Q block
                if q_block_idx != q_block_idx_old:
                    prefetch_next_q = q_block_idx + cute.arch.grid_dim()[2] // self.splits
                    if cutlass.const_expr(self.num_q_stages == 1):
                        prefetch_next_q = q_block_idx
                    if prefetch_next_q < num_q_blocks and (
                        cutlass.const_expr(self.num_q_stages > 1) or q_block_idx_old < num_q_blocks
                    ):
                        q_pipeline.producer_acquire(q_prod_state)
                        q_bar = q_pipeline.producer_get_barrier(q_prod_state)
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, 0, prefetch_next_q)],
                            tBsB[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                            mcast_mask=b_mcast_mask,
                        )
                        # SF_Q TMA load — under same q_bar.
                        cute.copy(
                            tma_atom_sf_q,
                            tSF_Q_gSF_Q[(None, prefetch_next_q)],
                            tSF_Q_sSF_Q[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                        )
                        cute.copy(
                            tma_atom_w,
                            tWgW[(None, prefetch_next_q)],
                            tWsW[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                        )
                        q_prod_state.advance()

                # Load KV + SF for group 0: block at kv_idx (contiguous,
                # no block_table)
                kv_pipeline_0.producer_acquire(kv_prod_state_0)
                bar = kv_pipeline_0.producer_get_barrier(kv_prod_state_0)
                stage = kv_prod_state_0.index
                cute.copy(
                    tma_atom_a,
                    tAgA_0[(None, 0, 0, kv_idx)],
                    tAsA_0[(None, stage)],
                    tma_bar_ptr=bar,
                    mcast_mask=a_mcast_mask,
                )
                cute.copy(
                    tma_atom_sf_kv,
                    tSgSF_KV_0[(None, 0, kv_idx)],
                    tSsSF_KV_0[(None, stage)],
                    tma_bar_ptr=bar,
                )
                kv_prod_state_0.advance()

                # Scheduler advance
                next_kv_idx = kv_idx + NUM_MATH_WG * self.splits
                if next_kv_idx >= num_kv:
                    next_q_block_idx = (
                        q_block_idx + cute.arch.grid_dim()[2] // self.splits
                    )  # grid-stride
                    next_kv_idx = _kv_lo_for_block(next_q_block_idx)
                    if next_q_block_idx < num_q_blocks:
                        next_num_kv = _active(next_q_block_idx)
                has_work = next_q_block_idx < num_q_blocks

        elif is_tma_warp_1 and cutlass.const_expr(self.num_groups == 2):
            # TMA warp 1: loads KV + SF for group 1 only (contiguous,
            # no block_table)
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

            while has_work:
                q_block_idx = next_q_block_idx
                kv_idx = next_kv_idx
                num_kv = next_num_kv

                # Load KV + SF for group 1: block at kv_idx + 1
                kv_idx_1 = kv_idx + 1
                kv_pipeline_1.producer_acquire(kv_prod_state_1)
                bar = kv_pipeline_1.producer_get_barrier(kv_prod_state_1)
                stage = kv_prod_state_1.index
                cute.copy(
                    tma_atom_a,
                    tAgA_1[(None, 0, 0, kv_idx_1)],
                    tAsA_1[(None, stage)],
                    tma_bar_ptr=bar,
                    mcast_mask=a_mcast_mask,
                )
                cute.copy(
                    tma_atom_sf_kv,
                    tSgSF_KV_1[(None, 0, kv_idx_1)],
                    tSsSF_KV_1[(None, stage)],
                    tma_bar_ptr=bar,
                )
                kv_prod_state_1.advance()

                # Scheduler advance
                next_kv_idx = kv_idx + NUM_MATH_WG * self.splits
                if next_kv_idx >= num_kv:
                    next_q_block_idx = q_block_idx + cute.arch.grid_dim()[2] // self.splits
                    next_kv_idx = _kv_lo_for_block(next_q_block_idx)
                    if next_q_block_idx < num_q_blocks:
                        next_num_kv = _active(next_q_block_idx)
                has_work = next_q_block_idx < num_q_blocks

        elif is_umma_warp_0:
            # Wait for Q independently of KV: separate TMA barriers do not order
            # one another's SMEM writes.
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

            # TMEM: wait for math warp 0's allocation, retrieve pointer
            subset_barrier(
                barrier_id=1, number_of_threads=self.num_math_threads + 32 * self.num_groups
            )
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            tCtAcc_base_1 = cute.make_tensor(tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout)

            # SF TMEM tensors. Per-WG SFA region (group 0 owns
            # cols [sf_base..sf_base+num_sfa_tmem_cols)). SFB is shared (Q SF)
            # and starts after BOTH groups' SFA regions.
            sf_base_offset = self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
            sfa_tmem_ptr = cute.recast_ptr(tmem_ptr + sf_base_offset, dtype=self.sf_dtype)
            sfb_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                dtype=self.sf_dtype,
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tmem_sfb_layout)

            if is_leader_cta:
                num_k_blocks = cute.size(tCrA_0.shape[2])
                q_stage_0 = cutlass.Int32(0)

                while has_work:
                    q_block_idx_old = prev_q_block_idx
                    prev_q_block_idx = next_q_block_idx
                    q_block_idx = next_q_block_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    # Wait for Q pipeline when the Q block changes
                    if q_block_idx != q_block_idx_old:
                        if q_block_idx_old < num_q_blocks:
                            # Commit the preceding Q MMAs to the WAR barrier before replacing
                            # scales; wait::st covers s2t stores, not MMA completion.
                            sfb_war_pipeline.producer_commit(sfb_war_prod_state)
                            q_cons_state_umma_0.advance()
                        q_pipeline.consumer_wait(q_cons_state_umma_0)
                        q_stage_0 = q_cons_state_umma_0.index

                        # New Q stage → re-issue UTCCP for SF Q.
                        # SMEM Q is N_padded tokens; loop over UTCCP atoms (128
                        # tokens each).
                        sf_q_atoms = self.N_padded // 128
                        for atom_idx in cutlass.range_constexpr(sf_q_atoms):
                            atom_offset = atom_idx * 128
                            stage_offset = q_stage_0 * sSF_Q.layout.stride[1]
                            utccp_required_smem_warp_transpose(
                                sSF_Q.iterator + stage_offset + atom_offset
                            )
                        cute.arch.fence_view_async_shared()
                        # Wait for both UMMA commits before overwriting SFB.
                        # The preceding SMEM transpose can overlap the MMA drain.
                        if q_block_idx_old < num_q_blocks:
                            sfb_war_pipeline.consumer_wait(sfb_war_cons_state)
                            sfb_war_cons_state.advance()
                        # Recast int32 scale packs as four UE8M0 cells for UTCCP.
                        sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                        stage_off_ue8m0 = q_stage_0 * sSF_Q_ue8m0.layout.stride[1]
                        sSF_Q_chunk = cute.make_tensor(
                            sSF_Q_ue8m0.iterator + stage_off_ue8m0,
                            sfb_chunk_smem_layout,
                        )
                        tCsSFB_compact = cute.filter_zeros(sSF_Q_chunk)
                        tCtSFB_compact = cute.filter_zeros(tCtSFB)
                        tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_compact)
                        thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
                        tCsSFB_s2t_ = thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
                        tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_copy_s2t_sfb, tCsSFB_s2t_
                        )
                        tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t)
                        # Make SFB TMEM write visible to umma_warp_1 before its
                        # MMA reads the same SFB region. fence orders the async
                        # s2t; barrier crosses the warp boundary.
                        cute.arch.fence_view_async_tmem_store()
                        subset_barrier(barrier_id=2, number_of_threads=32 * self.num_groups)

                    # Wait for KV, then TMEM capacity. Padded iterations compute unused results.
                    kv_pipeline_0.consumer_wait(kv_cons_state_umma_0)
                    umma_pipeline_0.producer_acquire(umma_prod_state_0)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    kv_stage = kv_cons_state_umma_0.index

                    # int32 SMEM → UE8M0 view for UTCCP atom + chunk layout.
                    sSF_KV_0_ue8m0 = cute.recast_tensor(sSF_KV_0, Float8E8M0FNU)
                    stage_off_kv0_ue8m0 = kv_stage * sSF_KV_0_ue8m0.layout.stride[1]
                    sSF_KV_0_chunk = cute.make_tensor(
                        sSF_KV_0_ue8m0.iterator + stage_off_kv0_ue8m0,
                        sfa_chunk_smem_layout,
                    )
                    tCsSFA_compact = cute.filter_zeros(sSF_KV_0_chunk)
                    tCtSFA_compact = cute.filter_zeros(tCtSFA)
                    tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)
                    thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
                    tCsSFA_s2t_ = thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
                    tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t_sfa, tCsSFA_s2t_)
                    tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t)

                    tCtAcc_0 = tCtAcc_base_0[(None, None, None, umma_prod_state_0.index)]
                    # Slice the scale-factor TMEM K mode using the layout-derived sf_k_step.
                    # The last mode is the size-one stage dimension.
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        tCtSFA_k = cute.slice_(tCtSFA, (None, None, k_block * self.sf_k_step, None))
                        tCtSFB_k = cute.slice_(tCtSFB, (None, None, k_block * self.sf_k_step, None))
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc_0,
                            tCrA_0[None, None, k_block, kv_stage],
                            tCrB[None, None, k_block, q_stage_0],
                            tCtAcc_0,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    # UMMA releases the KV+SF stage after consuming its scales.
                    kv_pipeline_0.consumer_release(kv_cons_state_umma_0)
                    kv_cons_state_umma_0.advance()

                    umma_pipeline_0.producer_commit(umma_prod_state_0)
                    umma_prod_state_0.advance()

                    # Synchronize the UMMA warps on every tile so warp 0 cannot reach the next
                    # Q-scale overwrite before warp 1 has committed its MMA.
                    subset_barrier(barrier_id=2, number_of_threads=32 * self.num_groups)

                    # Scheduler advance (grid-stride)
                    next_kv_idx = kv_idx + NUM_MATH_WG * self.splits
                    if next_kv_idx >= num_kv:
                        next_q_block_idx = q_block_idx + cute.arch.grid_dim()[2] // self.splits
                        next_kv_idx = _kv_lo_for_block(next_q_block_idx)
                        if next_q_block_idx < num_q_blocks:
                            next_num_kv = _active(next_q_block_idx)
                    has_work = next_q_block_idx < num_q_blocks

        elif is_umma_warp_1 and cutlass.const_expr(self.num_groups == 2):
            # Group 1 must wait on Q separately: its TMA warp loads only KV1.
            cute.arch.warpgroup_reg_dealloc(self.store_registers)

            # TMEM: wait for umma_warp_0's allocation, retrieve pointer
            subset_barrier(
                barrier_id=1, number_of_threads=self.num_math_threads + 32 * self.num_groups
            )
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            tCtAcc_base_1 = cute.make_tensor(tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout)

            # Group 1 uses the second SFA region. Only warp 0 writes shared SFB.
            sf_base_offset = self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
            sfa_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            sfb_tmem_ptr = cute.recast_ptr(
                tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                dtype=self.sf_dtype,
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tmem_sfb_layout)

            if is_leader_cta:
                num_k_blocks_1 = cute.size(tCrA_1.shape[2])
                q_stage_1 = cutlass.Int32(0)

                while has_work:
                    q_block_idx_old = prev_q_block_idx
                    prev_q_block_idx = next_q_block_idx
                    q_block_idx = next_q_block_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    # Wait for Q pipeline when the Q block changes
                    if q_block_idx != q_block_idx_old:
                        if q_block_idx_old < num_q_blocks:
                            # Warp 0 must wait for the final MMA before overwriting SFB.
                            # The named barrier alone does not establish MMA completion.
                            sfb_war_pipeline.producer_commit(sfb_war_prod_state)
                            q_cons_state_umma_1.advance()
                        q_pipeline.consumer_wait(q_cons_state_umma_1)
                        q_stage_1 = q_cons_state_umma_1.index
                        # Warp 0 owns the Q-scale copy. Warp 1 waits for cross-warp TMEM visibility
                        # before reading SFB; the Q pipeline covers only TMA-to-SMEM ordering.
                        subset_barrier(barrier_id=2, number_of_threads=32 * self.num_groups)

                    # Process KV block for group 1 (kv_idx + 1)
                    # Unconditional UMMA
                    # Wait KV first, then TMEM empty
                    kv_pipeline_1.consumer_wait(kv_cons_state_umma_1)
                    umma_pipeline_1.producer_acquire(umma_prod_state_1)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    kv_stage_1 = kv_cons_state_umma_1.index

                    sSF_KV_1_ue8m0 = cute.recast_tensor(sSF_KV_1, Float8E8M0FNU)
                    stage_off_kv1_ue8m0 = kv_stage_1 * sSF_KV_1_ue8m0.layout.stride[1]
                    sSF_KV_1_chunk = cute.make_tensor(
                        sSF_KV_1_ue8m0.iterator + stage_off_kv1_ue8m0,
                        sfa_chunk_smem_layout,
                    )
                    tCsSFA_compact_1 = cute.filter_zeros(sSF_KV_1_chunk)
                    tCtSFA_compact_1 = cute.filter_zeros(tCtSFA)
                    tiled_copy_s2t_sfa_1 = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact_1)
                    thr_copy_s2t_sfa_1 = tiled_copy_s2t_sfa_1.get_slice(0)
                    tCsSFA_s2t_1_ = thr_copy_s2t_sfa_1.partition_S(tCsSFA_compact_1)
                    tCsSFA_s2t_1 = tcgen05.get_s2t_smem_desc_tensor(
                        tiled_copy_s2t_sfa_1, tCsSFA_s2t_1_
                    )
                    tCtSFA_s2t_1 = thr_copy_s2t_sfa_1.partition_D(tCtSFA_compact_1)
                    cute.copy(tiled_copy_s2t_sfa_1, tCsSFA_s2t_1, tCtSFA_s2t_1)

                    tCtAcc_1 = tCtAcc_base_1[(None, None, None, umma_prod_state_1.index)]
                    # Rank-4 slice mode 2 at k_block*sf_k_step per K-instr.
                    # See umma_warp_0 for sf_k_step rationale.
                    for k_block in cutlass.range_constexpr(num_k_blocks_1):
                        tCtSFA_k = cute.slice_(tCtSFA, (None, None, k_block * self.sf_k_step, None))
                        tCtSFB_k = cute.slice_(tCtSFB, (None, None, k_block * self.sf_k_step, None))
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc_1,
                            tCrA_1[None, None, k_block, kv_stage_1],
                            tCrB[None, None, k_block, q_stage_1],
                            tCtAcc_1,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    # UMMA owns the KV+SF release.
                    kv_pipeline_1.consumer_release(kv_cons_state_umma_1)
                    kv_cons_state_umma_1.advance()

                    umma_pipeline_1.producer_commit(umma_prod_state_1)
                    umma_prod_state_1.advance()

                    # Synchronize both UMMA warps per tile to prevent SFB overwrite
                    # while warp 1's MMA still reads it.
                    subset_barrier(barrier_id=2, number_of_threads=32 * self.num_groups)

                    # Scheduler advance (grid-stride)
                    next_kv_idx = kv_idx + NUM_MATH_WG * self.splits
                    if next_kv_idx >= num_kv:
                        next_q_block_idx = q_block_idx + cute.arch.grid_dim()[2] // self.splits
                        next_kv_idx = _kv_lo_for_block(next_q_block_idx)
                        if next_q_block_idx < num_q_blocks:
                            next_num_kv = _active(next_q_block_idx)
                    has_work = next_q_block_idx < num_q_blocks

        elif is_math_warp:
            cute.arch.warpgroup_reg_alloc(self.math_registers if self.mode == "filter" else 240)

            # TMEM: math warp 0 is the allocator; all math warps wait + retrieve
            tmem.allocate(num_tmem_alloc_cols_total)
            if cutlass.const_expr(self.num_heads == 32):
                tmem.relinquish_alloc_permit()
            subset_barrier(
                barrier_id=1, number_of_threads=self.num_math_threads + 32 * self.num_groups
            )
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
            tCtAcc_base_1 = cute.make_tensor(tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout)

            math_group = warpgroup_idx // (self.num_math_threads // 128 // self.num_groups)
            math_barriers = storage.umma_mbar_0.data_ptr()
            if math_group == 1:
                math_barriers = storage.umma_mbar_1.data_ptr()
            tCtAcc_base_0 = cute.make_tensor(
                tmem_ptr + math_group * cols_per_group, tCtAcc_fake_staged.layout
            )
            local_tidx = tidx % 128
            query_slot = warpgroup_idx % (self.num_math_threads // 128 // self.num_groups)
            cC = cute.make_identity_tensor(epi_sub_mn)
            tAcc_ref = tCtAcc_base_0[(None, None, None, 0)][((None, None), 0, 0)]
            tAcc_ref_epi = cute.flat_divide(tAcc_ref, epi_sub_mn)
            tiled_copy_ref = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_ref_epi[(None, None, 0, 0)])
            thr_copy_ref = tiled_copy_ref.get_slice(local_tidx)
            tTR_cC = thr_copy_ref.partition_D(cC)
            m_coord = tTR_cC[0][0]
            tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)
            # Shared K. Each 128-thread warp group consumes a pair of queries,
            # accumulating the 32 MXFP4 head contributions for one key per thread.
            pair_frag = cute.make_rmem_tensor(tTR_rAcc.layout, cutlass.Float32)
            weights = cute.make_rmem_tensor((64,), cutlass.Float32)
            row_ends = cute.make_rmem_tensor((2,), cutlass.Int32)
            while has_work:
                q_block_idx = next_q_block_idx
                first_row = q_block_idx * 4 + query_slot * 2
                q_pipeline.consumer_wait(q_cons_state)
                q_stage = q_cons_state.index
                for r in cutlass.range_constexpr(2):
                    row_ends[r] = mCuSeqLenKEnd[min(first_row + r, num_q_tokens - 1)]
                    for h in cutlass.range_constexpr(32):
                        w = sW[((2 * query_slot + r) * 32 + h, q_stage)]
                        # The first 24 heads use x + abs(x) for twice the ReLU.
                        if cutlass.const_expr(h < 24):
                            w = w * 0.5
                        weights[32 * r + h] = w
                start0 = mTau[first_row]
                start1 = mTau[first_row + 1]
                # Eight count words precede eight equal-capacity banks.
                bank_id = 4 * math_group + local_tidx // 32
                span = (self.row_words - 8) // 8
                bank_base = mBanks.iterator + (first_row * self.row_words + 8 + bank_id * span)
                cursor0 = cutlass.Int32(0)
                cursor1 = cutlass.Int32(0)
                kv_idx = _kv_lo_for_block(q_block_idx)
                active_kv = _active(q_block_idx)
                # Unroll four pairs of key tiles, then handle up to three pairs.
                while kv_idx + 3 * self.num_groups * self.splits < active_kv:
                    for _u in cutlass.range_constexpr(4):
                        col = (kv_idx + math_group) * 128 + m_coord
                        cute.arch.mbarrier_wait(
                            math_barriers + umma_cons_state_0.index, umma_cons_state_0.phase
                        )
                        tAcc = tCtAcc_base_0[(None, None, None, umma_cons_state_0.index)][
                            ((None, None), 0, 0)
                        ]
                        tTR = thr_copy_ref.partition_S(cute.flat_divide(tAcc, epi_sub_mn))
                        cute.copy(
                            tiled_copy_ref, tTR[(None, None, None, 0, 2 * query_slot)], tTR_rAcc
                        )
                        cute.copy(
                            tiled_copy_ref,
                            tTR[(None, None, None, 0, 2 * query_slot + 1)],
                            pair_frag,
                        )
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.mbarrier_arrive(
                            math_barriers + self.num_umma_stages + umma_cons_state_0.index
                        )
                        umma_cons_state_0.advance()
                        s0, s1 = _reduce_pair(tTR_rAcc, pair_frag, weights)
                        cursor0, cursor1 = _emit_pair(
                            bank_base,
                            s0,
                            s1,
                            start0,
                            start1,
                            row_ends[0],
                            row_ends[1],
                            col,
                            cursor0,
                            cursor1,
                            span,
                            self.row_words,
                        )
                        kv_idx = kv_idx + self.num_groups * self.splits
                while kv_idx < active_kv:
                    col = (kv_idx + math_group) * 128 + m_coord
                    cute.arch.mbarrier_wait(
                        math_barriers + umma_cons_state_0.index, umma_cons_state_0.phase
                    )
                    tAcc = tCtAcc_base_0[(None, None, None, umma_cons_state_0.index)][
                        ((None, None), 0, 0)
                    ]
                    tTR = thr_copy_ref.partition_S(cute.flat_divide(tAcc, epi_sub_mn))
                    cute.copy(tiled_copy_ref, tTR[(None, None, None, 0, 2 * query_slot)], tTR_rAcc)
                    cute.copy(
                        tiled_copy_ref, tTR[(None, None, None, 0, 2 * query_slot + 1)], pair_frag
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.mbarrier_arrive(
                        math_barriers + self.num_umma_stages + umma_cons_state_0.index
                    )
                    umma_cons_state_0.advance()
                    s0, s1 = _reduce_pair(tTR_rAcc, pair_frag, weights)
                    cursor0, cursor1 = _emit_pair(
                        bank_base,
                        s0,
                        s1,
                        start0,
                        start1,
                        row_ends[0],
                        row_ends[1],
                        col,
                        cursor0,
                        cursor1,
                        span,
                        self.row_words,
                    )
                    kv_idx = kv_idx + self.num_groups * self.splits
                if cute.arch.lane_idx() == 0:
                    mBanks[first_row, bank_id] = cutlass.Int64(cursor0)
                    mBanks[first_row + 1, bank_id] = cutlass.Int64(cursor1)
                    # The deficit exceeds the maximum possible number of keys.
                    # Thus the summed signal is negative if any bank overflowed.
                    cute.arch.atomic_add(
                        (mCounts.iterator + first_row).llvm_ptr,
                        cursor0 - cutlass.Int32(cursor0 > span) * 16777216,
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.atomic_add(
                        (mCounts.iterator + first_row + 1).llvm_ptr,
                        cursor1 - cutlass.Int32(cursor1 > span) * 16777216,
                        sem="relaxed",
                        scope="gpu",
                    )
                q_pipeline.consumer_release(q_cons_state)
                q_cons_state.advance()
                next_q_block_idx = q_block_idx + cute.arch.grid_dim()[2] // self.splits
                has_work = next_q_block_idx < num_q_blocks
            # Wait for every math warp to finish its last tcgen05.ld before warp 0
            # frees the columns. Only the UMMA warps receive the empty stage signals.
            subset_barrier(barrier_id=3, number_of_threads=self.num_math_threads)
            tmem.free(tmem_ptr)

        else:
            cute.arch.warpgroup_reg_dealloc(self.store_registers)


GvrV2FusedFilter.kernel.set_name_prefix(
    GvrV2FusedFilter.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
