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
#
# The kernel body below is derived from flash-attention's flash_attn/cute/flash_fwd_combine.py
# (FlashAttentionForwardCombine.kernel), Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang,
# Vijay Thakkar, Pradeep Ramani, Tri Dao, licensed under the BSD 3-Clause License:
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
# following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
#    disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
#    following disclaimer in the documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote
#    products derived from this software without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
# INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""FlashAttention-4's split-KV combine that also writes the MXFP8 form of its output (``combine_mxfp8``).

``flash_attn.cute``'s forward with KV splits ends with ``_flash_attn_fwd_combine``: a kernel that merges the fp32
partial outputs of the splits by their log-sum-exps and writes the BF16 output. A consumer that quantizes that output
to MXFP8 next (an MXFP8 GEMM on it) spends one more launch on a read of what the combine just wrote. This kernel is
the combine with the same arithmetic (its body, launched the same way, plus a PDL wait / trigger: the same BF16
output bit for bit) that also writes, from the BF16 values it holds:

* the MXFP8 form of each output row [b * seqlen + s, h * D + d], bit for bit ``trtllm::mxfp8_quantize(out, True)``
  (``mxfp8_rows``' arithmetic: block amax, UE8M0 scale rounded toward +inf, E4M3 RN satfinite; the swizzled 128x4
  scale layout, with the scale rows that pad the row count to a multiple of 128 zero);
* optionally the zero-fill of a BF16 [rows, Z] buffer (the output of a split-K GEMM that consumes the MXFP8 rows and
  reduce-adds into a zeroed output).

Scope: BF16 output, fp32 partials, head_dim 128 (= the combine's k block and four 32-wide scale blocks), batched
(no cu_seqlens / seqused / LSE output). Each warp owns one (s, h) row of a tile: 32 lanes x 4 elements, so a scale
block is 8 lanes (block amax by three butterfly shuffles) and a row's four scales are one 4-byte scale word.
"""

import functools
import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from ...kernels.megamoe.mxfp8_rows import (
    _abs_f32,
    _e4m3x2,
    _f32_from_bits,
    _sf_word,
    _sf_words,
    _ue8m0_rp,
    rcp_approx_ftz,
    scale_bytes,
)

HEAD_DIM = 128
TILE_M = 8
K_BLOCK = 128
NUM_THREADS = 256


def _base_class():
    from tensorrt_llm._torch.cute_dsl_utils import install_cutlass_dsl_compatibility

    install_cutlass_dsl_compatibility()
    from flash_attn.cute.flash_fwd_combine import FlashAttentionForwardCombine

    return FlashAttentionForwardCombine


@functools.cache
def _kernel_class():
    from cutlass.cute import FastDivmodDivisor
    from flash_attn.cute import utils
    from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
    from flash_attn.cute.seqlen_info import SeqlenInfo

    class CombineMxfp8Kernel(_base_class()):
        """``FlashAttentionForwardCombine`` (BF16 out, fp32 partials, head_dim 128, tile_m 8, 256 threads) whose
        epilogue also stores the MXFP8 rows of its output and zero-fills ``zero_words`` 8-byte words per row of Z."""

        def __init__(self, log_max_splits: int, width: int, zero_words: int, use_pdl: bool):
            super().__init__(
                cutlass.BFloat16,
                Float32,
                HEAD_DIM,
                tile_m=TILE_M,
                k_block_size=K_BLOCK,
                log_max_splits=log_max_splits,
                num_threads=NUM_THREADS,
            )
            self.width = width
            self.num_k_tiles = (width // 32 + 3) // 4
            self.zero_words = zero_words
            self.use_pdl = use_pdl

        @cute.jit
        def __call__(
            self,
            mO_partial: cute.Tensor,
            mLSE_partial: cute.Tensor,
            mO: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            mZ: cute.Tensor,
            num_rows: Int32,
            stream=None,
        ):
            mO_partial, mO = [assume_tensor_aligned(t) for t in (mO_partial, mO)]
            # (num_splits, b, seqlen, h, d) -> (seqlen, d, num_splits, h, b)
            mO_partial = cute.make_tensor(
                mO_partial.iterator, cute.select(mO_partial.layout, mode=[2, 4, 0, 3, 1])
            )
            # (b, seqlen, h, d) -> (seqlen, d, h, b)
            mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[1, 3, 2, 0]))
            # (num_splits, b, seqlen, h) -> (seqlen, num_splits, h, b)
            mLSE_partial = cute.make_tensor(
                mLSE_partial.iterator, cute.select(mLSE_partial.layout, mode=[2, 0, 3, 1])
            )

            self._setup_attributes()

            @cute.struct
            class SharedStorage:
                sLSE: cute.struct.Align[
                    cute.struct.MemRange[Float32, cute.cosize(self.smem_layout_lse)], 128
                ]
                sMaxValidSplit: cute.struct.Align[cute.struct.MemRange[Int32, self.tile_m], 128]
                sO: cute.struct.Align[
                    cute.struct.MemRange[self.dtype_partial, cute.cosize(self.smem_layout_o)], 128
                ]

            smem_size = SharedStorage.size_in_bytes()
            seqlen = mO_partial.shape[0]
            num_head = mO_partial.shape[3]
            batch_size = mO_partial.shape[4]
            seqlen_divmod = FastDivmodDivisor(seqlen)
            head_divmod = FastDivmodDivisor(num_head)
            grid_dim = (
                cute.ceil_div(seqlen * num_head, self.tile_m),
                cute.ceil_div(self.head_dim, self.k_block_size),
                batch_size,
            )
            self.kernel(
                mO_partial,
                mLSE_partial,
                mO,
                mQ,
                mSF,
                mZ,
                num_rows,
                SharedStorage,
                self.smem_layout_lse,
                self.smem_layout_o,
                self.gmem_tiled_copy_O_partial,
                self.gmem_tiled_copy_O,
                self.gmem_tiled_copy_LSE,
                self.s2r_tiled_copy_LSE,
                seqlen_divmod,
                head_divmod,
            ).launch(
                grid=grid_dim,
                block=[self.num_threads, 1, 1],
                smem=smem_size,
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            mO_partial: cute.Tensor,
            mLSE_partial: cute.Tensor,
            mO: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            mZ: cute.Tensor,
            num_rows: Int32,
            SharedStorage: cutlass.Constexpr,
            smem_layout_lse: cute.Layout | cute.ComposedLayout,
            smem_layout_o: cute.Layout,
            gmem_tiled_copy_O_partial: cute.TiledCopy,
            gmem_tiled_copy_O: cute.TiledCopy,
            gmem_tiled_copy_LSE: cute.TiledCopy,
            s2r_tiled_copy_LSE: cute.TiledCopy,
            seqlen_divmod: FastDivmodDivisor,
            head_divmod: FastDivmodDivisor,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            m_block, k_block, batch_idx = cute.arch.block_idx()
            grid_m, _, grid_b = cute.arch.grid_dim()

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            sLSE = storage.sLSE.get_tensor(smem_layout_lse)
            sMaxValidSplit = storage.sMaxValidSplit.get_tensor((self.tile_m,))
            sO = storage.sO.get_tensor(smem_layout_o)

            num_splits = mLSE_partial.shape[1]
            seqlen_info = SeqlenInfo.create(
                batch_idx=batch_idx,
                seqlen_static=mO_partial.shape[0],
                cu_seqlens=None,
                seqused=None,
            )
            seqlen = seqlen_info.seqlen
            num_head = mO_partial.shape[3]
            max_idx = seqlen * num_head

            cute.arch.griddepcontrol_wait()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            # ===============================
            # Step 1: Load LSE_partial from gmem to shared memory
            # ===============================
            mLSE_partial_cur = seqlen_info.offset_batch(mLSE_partial, batch_idx, dim=3)
            mLSE_partial_copy = cute.tiled_divide(mLSE_partial_cur, (1,))
            gmem_thr_copy_LSE = gmem_tiled_copy_LSE.get_slice(tidx)
            tLSEsLSE = gmem_thr_copy_LSE.partition_D(sLSE)
            cLSE = cute.make_identity_tensor((self.max_splits, self.tile_m))
            tLSEcLSE = gmem_thr_copy_LSE.partition_S(cLSE)
            for m in cutlass.range(cute.size(tLSEcLSE, mode=[2]), unroll_full=True):
                mi = tLSEcLSE[0, 0, m][1]
                idx = m_block * self.tile_m + mi
                if idx < max_idx:
                    head_idx, m_idx = divmod(idx, seqlen_divmod)
                    mLSE_partial_cur_copy = mLSE_partial_copy[None, m_idx, None, head_idx]
                    for s in cutlass.range(cute.size(tLSEcLSE, mode=[1]), unroll_full=True):
                        si = tLSEcLSE[0, s, 0][0]
                        if si < num_splits:
                            cute.copy(
                                gmem_thr_copy_LSE,
                                mLSE_partial_cur_copy[None, si],
                                tLSEsLSE[None, s, m],
                            )
                        else:
                            tLSEsLSE[None, s, m].fill(-Float32.inf)
            cute.arch.cp_async_commit_group()

            # ===============================
            # Step 2: Load O_partial for pipeline stages
            # ===============================
            gmem_thr_copy_O_partial = gmem_tiled_copy_O_partial.get_slice(tidx)
            cO = cute.make_identity_tensor((self.tile_m, self.k_block_size))
            tOcO = gmem_thr_copy_O_partial.partition_D(cO)
            tOsO_partial = gmem_thr_copy_O_partial.partition_D(sO)
            mO_partial_cur = seqlen_info.offset_batch(mO_partial, batch_idx, dim=4)

            num_rows_thr = const_expr(cute.size(tOcO, mode=[1]))
            tOmidx = cute.make_rmem_tensor(num_rows_thr, cutlass.Int32)
            tOhidx = cute.make_rmem_tensor(num_rows_thr, cutlass.Int32)
            tOrOptr = cute.make_rmem_tensor(num_rows_thr, cutlass.Int64)
            for m in cutlass.range(num_rows_thr, unroll_full=True):
                mi = tOcO[0, m, 0][0]
                idx = m_block * self.tile_m + mi
                tOhidx[m], tOmidx[m] = divmod(idx, seqlen_divmod)
                tOrOptr[m] = utils.elem_pointer(
                    mO_partial_cur, (tOmidx[m], k_block * self.k_block_size, 0, tOhidx[m])
                ).toint()
                if idx >= max_idx:
                    tOhidx[m] = -1

            load_O_partial = functools.partial(
                self.load_O_partial,
                gmem_tiled_copy_O_partial,
                tOrOptr,
                tOsO_partial,
                tOhidx,
                None,
                tOcO,
                mO_partial_cur.layout,
            )
            for stage in cutlass.range(self.stages - 1, unroll_full=True):
                if stage < num_splits:
                    load_O_partial(stage, stage)
                cute.arch.cp_async_commit_group()

            # ===============================
            # Step 3: Load and transpose LSE from smem to registers
            # ===============================
            cute.arch.cp_async_wait_group(self.stages - 1)
            cute.arch.sync_threads()
            s2r_thr_copy_LSE = s2r_tiled_copy_LSE.get_slice(tidx)
            ts2rsLSE = s2r_thr_copy_LSE.partition_S(sLSE)
            ts2rrLSE = cute.make_rmem_tensor_like(ts2rsLSE)
            cute.copy(s2r_tiled_copy_LSE, ts2rsLSE, ts2rrLSE)

            # ===============================
            # Step 4: Compute final LSE along split dimension
            # ===============================
            lse_sum = cute.make_rmem_tensor(cute.size(ts2rrLSE, mode=[2]), Float32)
            ts2rcLSE = s2r_thr_copy_LSE.partition_D(cLSE)
            max_valid_split = cute.make_rmem_tensor(cute.size(ts2rrLSE, mode=[2]), Int32)
            for m in cutlass.range(cute.size(ts2rrLSE, mode=[2]), unroll_full=True):
                threads_per_col = const_expr(self.smem_threads_per_col_lse)
                lse_max = cute.arch.warp_reduction_max(
                    ts2rrLSE[None, None, m]
                    .load()
                    .reduce(cute.ReductionOp.MAX, init_val=-Float32.inf, reduction_profile=0),
                    threads_in_group=threads_per_col,
                )
                max_valid_idx = -1
                for s in cutlass.range(cute.size(ts2rrLSE, mode=[1]), unroll_full=True):
                    if ts2rrLSE[0, s, m] != -Float32.inf:
                        max_valid_idx = ts2rcLSE[0, s, 0][0]
                max_valid_split[m] = cute.arch.warp_reduction_max(
                    max_valid_idx, threads_in_group=threads_per_col
                )
                lse_max_cur = 0.0 if lse_max == -Float32.inf else lse_max
                LOG2_E = math.log2(math.e)
                lse_sum_cur = 0.0
                for s in cutlass.range(cute.size(ts2rrLSE, mode=[1]), unroll_full=True):
                    scale = cute.math.exp2(
                        ts2rrLSE[0, s, m] * LOG2_E - (lse_max_cur * LOG2_E), fastmath=True
                    )
                    lse_sum_cur += scale
                    ts2rrLSE[0, s, m] = scale
                lse_sum_cur = cute.arch.warp_reduction_sum(
                    lse_sum_cur, threads_in_group=threads_per_col
                )
                lse_sum[m] = cute.math.log(lse_sum_cur, fastmath=True) + lse_max
                inv_sum = (
                    0.0 if (lse_sum_cur == 0.0 or lse_sum_cur != lse_sum_cur) else 1.0 / lse_sum_cur
                )
                ts2rrLSE[None, None, m].store(ts2rrLSE[None, None, m].load() * inv_sum)
            cute.copy(s2r_tiled_copy_LSE, ts2rrLSE, ts2rsLSE)
            for m in cutlass.range(cute.size(ts2rrLSE, mode=[2]), unroll_full=True):
                if ts2rcLSE[0, 0, m][0] == 0:
                    mi = ts2rcLSE[0, 0, m][1]
                    if mi < self.tile_m:
                        sMaxValidSplit[mi] = max_valid_split[m]

            # ===============================
            # Step 6: Read O_partial and accumulate final O
            # ===============================
            cute.arch.sync_threads()
            thr_max_valid_split = sMaxValidSplit[tOcO[0, 0, 0][0]]
            for m in cutlass.range(1, cute.size(tOcO, mode=[1]), unroll_full=True):
                thr_max_valid_split = max(thr_max_valid_split, sMaxValidSplit[tOcO[0, m, 0][0]])

            tOrO_partial = cute.make_rmem_tensor_like(tOsO_partial[None, None, None, 0])
            tOrO = cute.make_rmem_tensor_like(tOrO_partial, Float32)
            tOrO.fill(0.0)
            stage_load = self.stages - 1
            stage_compute = 0
            for s in cutlass.range(thr_max_valid_split + 1, unroll=4):
                scale = cute.make_rmem_tensor(num_rows_thr, Float32)
                for m in cutlass.range(num_rows_thr, unroll_full=True):
                    scale[m] = sLSE[s, tOcO[0, m, 0][0]]
                split_to_load = s + self.stages - 1
                if split_to_load <= thr_max_valid_split:
                    load_O_partial(split_to_load, stage_load)
                cute.arch.cp_async_commit_group()
                stage_load = 0 if stage_load == self.stages - 1 else stage_load + 1
                cute.arch.cp_async_wait_group(self.stages - 1)
                cute.autovec_copy(tOsO_partial[None, None, None, stage_compute], tOrO_partial)
                stage_compute = 0 if stage_compute == self.stages - 1 else stage_compute + 1
                for m in cutlass.range(num_rows_thr, unroll_full=True):
                    if tOhidx[m] >= 0 and scale[m] > 0.0:
                        tOrO[None, m, None].store(
                            tOrO[None, m, None].load()
                            + scale[m] * tOrO_partial[None, m, None].load().to(Float32)
                        )

            # ===============================
            # Step 7: Write final O to gmem
            # ===============================
            rO = cute.make_rmem_tensor_like(tOrO, self.dtype)
            rO.store(tOrO.load().to(self.dtype))
            mO_cur = mO[None, None, None, batch_idx]
            mO_cur = utils.domain_offset_aligned((0, k_block * self.k_block_size, 0), mO_cur)
            elems_per_store = const_expr(cute.size(gmem_tiled_copy_O.layout_tv_tiled[1]))
            gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
            for m in cutlass.range(num_rows_thr, unroll_full=True):
                if tOhidx[m] >= 0:
                    mO_cur_copy = cute.tiled_divide(
                        mO_cur[tOmidx[m], None, tOhidx[m]], (elems_per_store,)
                    )
                    for k in cutlass.range(cute.size(tOcO, mode=[2]), unroll_full=True):
                        k_idx = tOcO[0, 0, k][1] // elems_per_store
                        cute.copy(gmem_thr_copy_O, rO[None, m, k], mO_cur_copy[None, k_idx])

            # ===============================
            # Step 8: the MXFP8 form of the BF16 rows (bit for bit trtllm::mxfp8_quantize(out, True))
            # ===============================
            rcp_448 = rcp_approx_ftz(Float32(448.0))
            words = _sf_words(mSF)
            for m in cutlass.range(num_rows_thr, unroll_full=True):
                for k in cutlass.range(cute.size(tOcO, mode=[2]), unroll_full=True):
                    x = cute.make_rmem_tensor_like(rO[None, m, k], Float32)
                    x.store(rO[None, m, k].load().to(Float32))
                    amax = _abs_f32(x[0])
                    for j in cutlass.range_constexpr(1, cute.size(x)):
                        amax = cute.arch.fmax(amax, _abs_f32(x[j]))
                    # A 32-wide scale block is 8 lanes x 4 elements.
                    for step in cutlass.range_constexpr(3):
                        other = cute.arch.shuffle_sync_bfly(
                            amax, offset=1 << step, mask=-1, mask_and_clamp=31
                        )
                        amax = cute.arch.fmax(other, amax)
                    scale_byte = _ue8m0_rp(amax * rcp_448) & Uint32(0xFF)
                    out_scale = Float32(0.0)
                    if scale_byte != Uint32(0):
                        out_scale = rcp_approx_ftz(_f32_from_bits(scale_byte << Uint32(23)))
                    word = Int32(_e4m3x2(x[0] * out_scale, x[1] * out_scale)) | (
                        Int32(_e4m3x2(x[2] * out_scale, x[3] * out_scale)) << 16
                    )
                    # The row's four block scales sit in lanes 0 / 8 / 16 / 24 of the warp.
                    sc = Int32(scale_byte)
                    s1 = cute.arch.shuffle_sync_down(sc, offset=8, mask=-1, mask_and_clamp=31)
                    s2 = cute.arch.shuffle_sync_down(sc, offset=16, mask=-1, mask_and_clamp=31)
                    s3 = cute.arch.shuffle_sync_down(sc, offset=24, mask=-1, mask_and_clamp=31)
                    if tOhidx[m] >= 0:
                        row = batch_idx * seqlen + tOmidx[m]
                        col = (
                            tOhidx[m] * self.head_dim
                            + k_block * self.k_block_size
                            + tOcO[0, m, k][1]
                        )
                        mQ[row, col // 4] = word
                        if cute.arch.lane_idx() == 0:
                            words[_sf_word(row, col // 128, self.num_k_tiles)] = (
                                sc | (s1 << 8) | (s2 << 16) | (s3 << 24)
                            )

            # The scale rows that pad num_rows to a multiple of 128, and the zero-fill of Z.
            gid = (batch_idx * grid_m + m_block) * self.num_threads + tidx
            stride = grid_m * grid_b * self.num_threads
            tile_words: cutlass.Constexpr[int] = self.num_k_tiles * 128
            last_tile = num_rows // 128
            rows_in_tile = num_rows - last_tile * 128
            if rows_in_tile != 0:
                for word_i in range(gid, tile_words, stride):
                    w = word_i % 128
                    if (w % 4) * 32 + w // 4 >= rows_in_tile:
                        words[last_tile * tile_words + word_i] = Int32(0)
            if const_expr(self.zero_words > 0):
                for word_z in range(gid, num_rows * self.zero_words, stride):
                    mZ[word_z // self.zero_words, word_z % self.zero_words] = Int64(0)

    return CombineMxfp8Kernel


@functools.cache
def _compile(log_max_splits: int, width: int, zero_words: int, use_pdl: bool):
    from quack.compile_utils import make_fake_tensor as fake_tensor

    kernel_obj = _kernel_class()(log_max_splits, width, zero_words, use_pdl)
    sym = cute.sym_int
    div = 128 // Float32.width
    num_splits, batch, seqlen, nheads = sym(), sym(), sym(), sym()
    mO_partial = fake_tensor(
        Float32, (num_splits, batch, seqlen, nheads, HEAD_DIM), divisibility=div
    )
    mLSE_partial = fake_tensor(
        Float32, (num_splits, batch, seqlen, nheads), divisibility=1, leading_dim=2
    )
    mO = fake_tensor(cutlass.BFloat16, (batch, seqlen, nheads, HEAD_DIM), divisibility=128 // 16)
    rows = sym()
    mQ = cute.runtime.make_fake_compact_tensor(
        Int32, (rows, width // 4), stride_order=(1, 0), assumed_align=16
    )
    mSF = cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sym(),), assumed_align=16)
    mZ = cute.runtime.make_fake_compact_tensor(
        Int64, (sym(), max(zero_words, 1)), stride_order=(1, 0), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        mO_partial,
        mLSE_partial,
        mO,
        mQ,
        mSF,
        mZ,
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def log_max_splits(num_splits: int) -> int:
    """The combine's split capacity (log2) for ``num_splits`` splits, as FlashAttention-4 sizes it at head_dim 128."""
    return max(math.ceil(math.log2(num_splits)), 5)


def supported(out_partial: torch.Tensor, lse_partial: torch.Tensor, out: torch.Tensor) -> bool:
    """Whether ``combine_mxfp8`` takes this combine: fp32 batched partials [S, B, L, H, 128] (S <= 256), their
    LSEs, and a contiguous 16-byte-aligned BF16 [B, L, H, 128] output with H * 128 a multiple of 128."""
    return (
        out_partial.dim() == 5
        and out_partial.dtype == torch.float32
        and out_partial.shape[-1] == HEAD_DIM
        and 1 < out_partial.shape[0] <= 256
        and lse_partial.dim() == 4
        and lse_partial.dtype == torch.float32
        and tuple(lse_partial.shape) == tuple(out_partial.shape[:4])
        and out.dim() == 4
        and out.dtype == torch.bfloat16
        and tuple(out.shape) == tuple(out_partial.shape[1:])
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
        and out_partial.is_cuda
    )


def combine_mxfp8(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    q: torch.Tensor,
    sf: torch.Tensor,
    *,
    enable_pdl: bool,
    zero: Optional[torch.Tensor] = None,
) -> None:
    """FlashAttention-4's combine of ``out_partial`` / ``lse_partial`` into ``out`` (the same bits) plus the MXFP8 form
    of ``out`` as [B * L, H * 128] rows into ``q`` / ``sf`` (bit for bit ``trtllm::mxfp8_quantize``), and the
    zero-fill of ``zero`` when given; one launch.

    Args:
        out_partial: fp32 [S, B, L, H, 128], the forward's split partial outputs.
        lse_partial: fp32 [S, B, L, H] (the view FlashAttention-4 passes to its combine).
        out: BF16 [B, L, H, 128], contiguous. Receives the combined output.
        q: E4M3 [B * L, H * 128], contiguous. Receives the MXFP8 rows.
        sf: UINT8, at least ``mxfp8_rows.scale_bytes(B * L, H * 128)``. Receives the swizzled UE8M0 scales.
        enable_pdl: Launch with programmatic dependent launch (wait on the forward, release the consumer early).
        zero: Optional BF16 [B * L, Z], Z a multiple of 8, contiguous, 16-byte aligned: zero-filled.
    """
    if not supported(out_partial, lse_partial, out):
        raise ValueError(
            f"combine_mxfp8 does not take partials {tuple(out_partial.shape)} {out_partial.dtype} / out "
            f"{tuple(out.shape)} {out.dtype}"
        )
    num_splits, batch, seqlen, heads, _ = out_partial.shape
    num_rows, width = batch * seqlen, heads * HEAD_DIM
    if (
        q.dtype != torch.float8_e4m3fn
        or tuple(q.shape) != (num_rows, width)
        or not q.is_contiguous()
        or q.data_ptr() % 16 != 0
    ):
        raise ValueError(
            f"q must be a contiguous 16-byte-aligned float8_e4m3fn [{num_rows}, {width}]"
        )
    need = scale_bytes(num_rows, width)
    if (
        sf.dtype != torch.uint8
        or not sf.is_contiguous()
        or sf.numel() < need
        or sf.data_ptr() % 16 != 0
    ):
        raise ValueError(f"sf must be contiguous 16-byte-aligned uint8 with at least {need} bytes")
    zero_words = 0
    if zero is not None:
        if (
            zero.dim() != 2
            or zero.shape[0] != num_rows
            or zero.shape[1] % 8 != 0
            or zero.dtype != torch.bfloat16
            or not zero.is_contiguous()
            or zero.data_ptr() % 16 != 0
        ):
            raise ValueError(f"zero must be a contiguous 16-byte-aligned BF16 [{num_rows}, 8 k]")
        zero_words = zero.shape[1] // 4
    if num_rows == 0:
        return
    kernel = _compile(log_max_splits(num_splits), width, zero_words, bool(enable_pdl))
    q_words = q.view(torch.int32)
    # Without a zero buffer the kernel never touches Z: an 8-byte [1, 1] stand-in of the compiled [M, 1] layout.
    z_words = (
        zero.view(torch.int64)
        if zero is not None
        else torch.empty((1, 1), dtype=torch.int64, device=q.device)
    )
    kernel(out_partial, lse_partial, out, q_words, sf, z_words, num_rows)


__all__ = ["combine_mxfp8", "log_max_splits", "supported"]
