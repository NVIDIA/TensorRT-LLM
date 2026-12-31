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
"""Kimi K3.1 SM100/SM103 1-pass MXFP4 paged MQA logits + short-row Top-K fast path.

Two zero-spill Blackwell CuTe DSL kernels for Kimi K3.1 decode and speculative verification
(``num_heads = 32``, ``head_dim = 128``, ``next_n in 1..8``, ``top_k in {512, 1024, 2048}``):

1. ``K31FP4MQALogitsKernel``:
   * Native 1-pass execution over the paged MXFP4 K-cache for all ``next_n in 1..8`` on
     512-column Blackwell TMEM (zero register spills on SM103a).
   * For ``next_n * num_heads <= 224`` (``next_n in 1..7`` at 32 heads), issues one
     ``N = next_n * num_heads`` MMA tile per KV tile (2 math warp groups, 256 KV tokens/split).
   * For ``next_n * num_heads == 256`` (``next_n == 8`` at 32 heads), issues two ``N_sub = 128``
     MMA passes over each loaded SMEM KV tile (``288 <= 512`` TMEM columns, single K-cache
     read, single KV SF transpose/UTCCP, overlapping pass-1 MMA with pass-0 epilogue stores).

2. ``K31ShortRowTopKKernel``:
   * Zero-spill single-CTA-per-row fast path when the decode envelope guarantees
     ``max_seq_len <= top_k`` (all visible tokens ``0 .. vis - 1`` are trivially selected in
     ascending order, followed by ``-1`` padding), with optional fused KV-pool row remap and
     PDL early release.
"""

import math
import os
import threading
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

if IS_CUTLASS_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float4E2M1FN, Float8E8M0FNU, Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.arch import get_max_tmem_alloc_cols
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cute.nvgpu.tcgen05 import find_tmem_tensor_col_offset
    from cutlass.cutlass_dsl import BaseDSL, T, const_expr, dsl_user_op
    from cutlass.experimental import primitives as prims
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.mqa_logits_util import (
        ld_shared_b32,
        st_shared_b32,
    )
    from tensorrt_llm._torch.cute_dsl_barrier import SubsetNamedBarrier

#: Compute KV tile size per math warp group (2 WGs = 256 tokens per split).
COMPUTE_BLOCK_KV = 128
SPLIT_KV = 256
#: Supported short-row Top-K sizes.
SUPPORTED_SHORT_ROW_TOPKS = (512, 1024, 2048)
#: Opt-out environment variable for K3.1 1-pass FP4 next_n=8 + short-row/envelope optimizations.
DSA_FP4_FAST_TOPK_ENV = "TRTLLM_K31_DSA_FP4_FAST_TOPK"

_RND_RN = "rn"
_SHORT_ROW_THREADS = 512

# Register weight cache width per next_n slot (multiples of 4), verified 0-spill on SM103a.
_FP32_W_IN_REG_H32 = {1: 32, 2: 32, 3: 32, 4: 32, 5: 20, 6: 20, 7: 16, 8: 16}

_FP4_KERNEL_CACHE = {}
_SHORT_ROW_KERNEL_CACHE = {}
_CACHE_LOCK = threading.Lock()
_EARLY_RELEASE = False


def fp4_fast_topk_enabled() -> bool:
    """Whether the K3.1 1-pass FP4 next_n=8 and short-KV decode optimizations are enabled."""
    raw = os.environ.get(DSA_FP4_FAST_TOPK_ENV, "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def enable_short_row_early_release() -> None:
    """Enable PDL early release on remapped short-row Top-K launches (mirrors GVR early release)."""
    global _EARLY_RELEASE
    _EARLY_RELEASE = True


def short_row_early_release_enabled() -> bool:
    return _EARLY_RELEASE


def logits_aligned_width(max_context_len: int) -> int:
    """Round ``max_context_len`` up to whole 256-token splits."""
    return ((int(max_context_len) + SPLIT_KV - 1) // SPLIT_KV) * SPLIT_KV


def supports_fp4_1pass(num_heads: int, head_dim: int, next_n: int, phys_block_kv: int) -> bool:
    """Whether ``K31FP4MQALogitsKernel`` serves this geometry in a single KV-cache pass."""
    if head_dim != 128 or num_heads <= 0 or num_heads % 4 != 0:
        return False
    if phys_block_kv <= 0 or COMPUTE_BLOCK_KV % phys_block_kv != 0:
        return False
    if COMPUTE_BLOCK_KV // phys_block_kv > 4:
        return False
    if not (1 <= next_n <= 8):
        return False
    n_total = next_n * num_heads
    if n_total <= 224 and n_total % 8 == 0:
        return True
    return next_n % 2 == 0 and (n_total // 2) <= 224 and (n_total // 2) % 8 == 0


def supports_short_row_topk(num_rows: int, next_n: int, top_k: int, max_seq_len: int) -> bool:
    """Whether a decode Top-K call is trivially covered by ``K31ShortRowTopKKernel``."""
    return (
        IS_CUTLASS_DSL_AVAILABLE
        and fp4_fast_topk_enabled()
        and top_k in SUPPORTED_SHORT_ROW_TOPKS
        and num_rows > 0
        and next_n >= 1
        and num_rows % next_n == 0
        and 1 <= max_seq_len <= top_k
    )


if IS_CUTLASS_DSL_AVAILABLE:

    @dsl_user_op
    def _ld_global_s32(addr_i64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int64(addr_i64).ir_value(loc=loc, ip=ip)],
                "ld.global.s32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_global_s32(addr_i64, val, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr_i64).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "st.global.s32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _utccp_required_smem_warp_transpose(smem_ptr) -> None:
        lane_idx = cute.arch.lane_idx()
        values = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            offset = (i ^ (lane_idx >> 3)) * 32 + lane_idx
            values[i] = ld_shared_b32(smem_ptr + offset)
        cute.arch.sync_warp(-1)
        for i in cutlass.range_constexpr(4):
            offset = lane_idx * 4 + (i ^ (lane_idx >> 3))
            st_shared_b32(smem_ptr + offset, values[i])

    def _max_num_w_in_reg_k31(next_n: int, num_heads: int) -> int:
        if num_heads == 32 and next_n in _FP32_W_IN_REG_H32:
            return min(_FP32_W_IN_REG_H32[next_n], num_heads)
        return min(
            {1: 64, 2: 64, 3: 56, 4: 40, 5: 20, 6: 20, 7: 16, 8: 16}.get(next_n, 16), num_heads
        )

    @cute.jit
    def _paged_pool_index(
        tok, block_table_base, req, block_size, max_blocks, stride_factor, layer_term
    ):
        glob = Int32(-1)
        if tok >= Int32(0):
            blk_id = tok // block_size
            if blk_id < max_blocks:
                base = _ld_global_s32(
                    block_table_base + (Int64(req) * Int64(max_blocks) + Int64(blk_id)) * Int64(4)
                )
                if base >= Int32(0):
                    glob = base * stride_factor + (tok - blk_id * block_size) + layer_term
        return glob

    # =========================================================================
    # Kernel 1: 0-spill 1-pass MXFP4 paged MQA logits (next_n in 1..8)
    # =========================================================================

    class K31FP4MQALogitsKernel:
        """1-pass MXFP4 paged MQA logits kernel for Blackwell SM100/SM103 (``next_n in 1..8``)."""

        def __init__(
            self,
            block_kv: int = COMPUTE_BLOCK_KV,
            phys_block_kv: int = 64,
            num_heads: int = 32,
            head_dim: int = 128,
            next_n: int = 8,
            num_sms: int = 152,
            pdl: bool = True,
            use_relu_trick: bool = True,
        ):
            assert block_kv == COMPUTE_BLOCK_KV
            assert head_dim == 128
            assert num_heads % 4 == 0
            assert block_kv % phys_block_kv == 0 and block_kv // phys_block_kv <= 4
            assert 1 <= next_n <= 8

            self.block_kv = block_kv
            self.phys_block_kv = phys_block_kv
            self.num_blocks_per_mma = block_kv // phys_block_kv
            self.num_heads = num_heads
            self.head_dim = head_dim
            self.next_n = next_n
            self.N = next_n * num_heads
            if self.N <= 224:
                self.n_passes = 1
                self.sub_next_n = next_n
                self.N_sub = self.N
            else:
                assert next_n % 2 == 0 and (self.N // 2) <= 224 and (self.N // 2) % 8 == 0
                self.n_passes = 2
                self.sub_next_n = next_n // 2
                self.N_sub = self.N // 2
            assert self.N_sub % 8 == 0

            self.num_sms = num_sms
            self.pdl = bool(pdl)
            self.use_relu_trick = bool(use_relu_trick)

            self.epi_dtype = cutlass.Float32
            self.output_dtype = cutlass.Float32
            self.acc_dtype = cutlass.Float32
            self.epi_bytes = 4
            w_stage_bytes = self.N * self.epi_bytes
            self.w_stage_stride = ((w_stage_bytes + 127) // 128 * 128) // self.epi_bytes

            self.num_groups = 2
            self.num_math_threads = 256
            self.num_specialized_threads = 128
            self.threads_per_cta = 384
            self.num_q_stages = 3
            self.num_umma_stages = 1
            self.num_kv_stages = 6

            self.sf_dtype = Float8E8M0FNU
            self.sf_vec_size = 32
            self.umma_inst_k = 64
            self.cta_group = tcgen05.CtaGroup.ONE
            self.cluster_shape_mn = (1, 1)
            self.mma_tiler_mn = (block_kv, self.N_sub)

        def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
            self.a_dtype = a_dtype
            self.b_dtype = b_dtype
            self.a_major_mode = a_major
            self.b_major_mode = b_major

            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                a_dtype,
                b_dtype,
                a_major,
                b_major,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                self.mma_tiler_mn,
            )
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            mma_inst_tile_k = self.head_dim // mma_inst_shape_k
            full_k = mma_inst_shape_k * mma_inst_tile_k
            self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], full_k)
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.epi_tile = self.cta_tile_shape_mnk[:2]

            self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
            )
            self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, b_dtype, self.num_q_stages
            )

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
            self.num_tmem_alloc_cols = find_tmem_tensor_col_offset(tCtAcc_fake)

            sfa_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, self.sf_vec_size, 1
            )
            sfb_chunk_smem_for_inference = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, self.sf_vec_size, 1
            )
            _tmem_sfa_rank3 = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_chunk_smem_for_inference, (None, None, None, 0)),
            )
            _tmem_sfb_rank3 = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_chunk_smem_for_inference, (None, None, None, 0)),
            )
            self.tmem_sfa_layout = cute.append(_tmem_sfa_rank3, cute.make_layout(1, stride=0))
            self.tmem_sfb_layout = cute.append(_tmem_sfb_rank3, cute.make_layout(1, stride=0))

            _sf_kmode_size = cute.size(_tmem_sfa_rank3, mode=[2])
            _mma_inst_tile_k_for_sf = self.head_dim // self.umma_inst_k
            assert _sf_kmode_size % _mma_inst_tile_k_for_sf == 0
            self.sf_k_step = _sf_kmode_size // _mma_inst_tile_k_for_sf

            sf_atom_mn = 32
            self.N_sub_padded = ((self.N_sub + 127) // 128) * 128
            self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
            self.num_sfb_tmem_cols = (self.N_sub_padded // sf_atom_mn) * mma_inst_tile_k

            raw_total = (
                self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
                + self.num_sfa_tmem_cols * self.num_groups
                + self.num_sfb_tmem_cols * self.n_passes
            )
            arch = BaseDSL._get_dsl().get_arch_enum()
            self.arch_str = f"sm_{arch.major}{arch.minor}"
            max_tmem_cols = get_max_tmem_alloc_cols(self.arch_str)
            if raw_total <= 512:
                self.num_tmem_alloc_cols_total = max(1 << math.ceil(math.log2(raw_total)), 32)
            else:
                self.num_tmem_alloc_cols_total = ((raw_total + 31) // 32) * 32
            assert self.num_tmem_alloc_cols_total <= max_tmem_cols

            self.sfa_chunk_smem_layout = sfa_chunk_smem_for_inference
            self.sfb_chunk_smem_layout = sfb_chunk_smem_for_inference
            self.copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype
            )
            return tiled_mma

        def _epi_subpass(
            self,
            pass_idx: int,
            tTR,
            tiled_copy_ref,
            tTR_rAcc,
            w_cache,
            sW,
            q_stage_local,
            NUM_W_IN_REG: int,
            umma_pipeline,
            umma_cons_state,
            result_arr,
            kv_pos,
            out_row_off,
            logits_stride0,
            mLogits_flat,
        ):
            sub_n = self.sub_next_n
            num_heads = self.num_heads
            t_base = pass_idx * sub_n
            sw_col = sW[(None, q_stage_local)]

            for t in range(sub_n):
                t_global = t_base + t
                if t > 0:
                    cute.copy(
                        tiled_copy_ref,
                        tTR[(None, None, None, 0, t)],
                        tTR_rAcc,
                    )
                    cute.arch.fence_view_async_tmem_load()
                if t == sub_n - 1:
                    umma_pipeline.consumer_release(umma_cons_state)

                acc_vec = tTR_rAcc.load()
                s0x = Float32(0.0)
                s0y = Float32(0.0)
                s1x = Float32(0.0)
                s1y = Float32(0.0)
                for h in range(0, NUM_W_IN_REG, 4):
                    x0 = acc_vec[h]
                    x1 = acc_vec[h + 1]
                    x2 = acc_vec[h + 2]
                    x3 = acc_vec[h + 3]
                    if self.use_relu_trick:
                        a0, a1 = cute.arch.add_packed_f32x2(
                            (x0, x1), (abs(x0), abs(x1)), rnd=_RND_RN
                        )
                        a2, a3 = cute.arch.add_packed_f32x2(
                            (x2, x3), (abs(x2), abs(x3)), rnd=_RND_RN
                        )
                    else:
                        a0 = cute.arch.fmax(x0, Float32(0.0), nan=True)
                        a1 = cute.arch.fmax(x1, Float32(0.0), nan=True)
                        a2 = cute.arch.fmax(x2, Float32(0.0), nan=True)
                        a3 = cute.arch.fmax(x3, Float32(0.0), nan=True)
                    r0 = t_global * NUM_W_IN_REG + h
                    s0x, s0y = cute.arch.fma_packed_f32x2(
                        (a0, a1), (w_cache[r0], w_cache[r0 + 1]), (s0x, s0y), rnd=_RND_RN
                    )
                    s1x, s1y = cute.arch.fma_packed_f32x2(
                        (a2, a3), (w_cache[r0 + 2], w_cache[r0 + 3]), (s1x, s1y), rnd=_RND_RN
                    )
                for h in range(NUM_W_IN_REG, num_heads, 4):
                    x0 = acc_vec[h]
                    x1 = acc_vec[h + 1]
                    x2 = acc_vec[h + 2]
                    x3 = acc_vec[h + 3]
                    a0 = cute.arch.fmax(x0, Float32(0.0), nan=True)
                    a1 = cute.arch.fmax(x1, Float32(0.0), nan=True)
                    a2 = cute.arch.fmax(x2, Float32(0.0), nan=True)
                    a3 = cute.arch.fmax(x3, Float32(0.0), nan=True)
                    w_i = t_global * num_heads + h
                    s0x, s0y = cute.arch.fma_packed_f32x2(
                        (a0, a1), (sw_col[w_i], sw_col[w_i + 1]), (s0x, s0y), rnd=_RND_RN
                    )
                    s1x, s1y = cute.arch.fma_packed_f32x2(
                        (a2, a3), (sw_col[w_i + 2], sw_col[w_i + 3]), (s1x, s1y), rnd=_RND_RN
                    )
                result_arr[t] = s0x + s0y + s1x + s1y

            for t in range(sub_n):
                t_global = t_base + t
                mLogits_flat[out_row_off + t_global * logits_stride0 + kv_pos] = result_arr[t]

        @cute.jit
        def __call__(
            self,
            kv_fused: cute.Tensor,
            b: cute.Tensor,
            sf_q: cute.Tensor,
            weights: cute.Tensor,
            logits: cute.Tensor,
            block_table: cute.Tensor,
            context_lens: cute.Tensor,
            schedule_meta: cute.Tensor,
            num_phys_blocks: Int32,
            batch_size: Int32,
            stream: cuda.CUstream,
        ):
            phys_block_kv = self.phys_block_kv
            half_head_dim = self.head_dim // 2
            scale_offset_bytes = phys_block_kv * half_head_dim

            kv_fp4 = cute.recast_tensor(kv_fused, Float4E2M1FN)
            b_fp4 = cute.recast_tensor(b, Float4E2M1FN)
            kv_block_stride_bytes = kv_fused.layout.stride[0]

            kv_layout = cute.make_layout(
                (phys_block_kv, self.head_dim, num_phys_blocks),
                stride=(self.head_dim, 1, kv_block_stride_bytes * 2),
            )
            a = cute.make_tensor(kv_fp4.iterator, kv_layout)

            sf_kv_uint8_layout = cute.make_layout(
                (phys_block_kv * 4, num_phys_blocks),
                stride=(1, kv_block_stride_bytes),
            )
            sf_kv_uint8 = cute.make_tensor(
                kv_fused.iterator + scale_offset_bytes, sf_kv_uint8_layout
            )
            sf_kv = cute.recast_tensor(sf_kv_uint8, Int32)

            a_dtype = a.element_type
            b_dtype = b_fp4.element_type
            a_major = cutlass.tensor_utils.LayoutEnum.from_tensor(a).mma_major_mode()
            b_major = cutlass.tensor_utils.LayoutEnum.ROW_MAJOR.mma_major_mode()

            tiled_mma = self._setup_mma(a_dtype, b_dtype, a_major, b_major)
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
            self.a_tma_view_layout = sm100_utils.make_smem_layout(
                cute.nvgpu.OperandMajorMode.K,
                (self.block_kv, self.head_dim),
                a_dtype,
                self.num_kv_stages,
            )
            self.a_tma_view_layout = cute.tiled_divide(
                self.a_tma_view_layout, (self.phys_block_kv, self.head_dim)
            )
            self.a_tma_view_layout = cute.select(self.a_tma_view_layout, mode=[0, 1, 3])
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                tma_load_op,
                a,
                self.a_tma_view_layout[0],
                (self.phys_block_kv, self.head_dim),
            )

            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                b_fp4,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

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

            self.sf_kv_smem_layout_staged = cute.make_layout((self.block_kv, self.num_kv_stages))
            sf_kv_smem_per_subblock = cute.make_layout((phys_block_kv,))
            tma_atom_sf_kv, tma_tensor_sf_kv = cpasync.make_tiled_tma_atom(
                tma_load_op,
                sf_kv,
                sf_kv_smem_per_subblock,
                (phys_block_kv,),
            )

            N_padded = self.N_sub_padded * self.n_passes
            self.N_padded = N_padded
            sf_q_stage_bytes = N_padded * 4
            sf_q_stage_stride_int32 = ((sf_q_stage_bytes + 127) // 128 * 128) // 4
            self.sf_q_smem_layout_staged = cute.make_layout(
                (N_padded, self.num_q_stages),
                stride=(1, sf_q_stage_stride_int32),
            )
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
            w_copy_size = self.N * self.epi_bytes
            kv_tma_bytes_per_subblock = phys_block_kv * half_head_dim
            sf_kv_tma_bytes_per_subblock = phys_block_kv * 4
            self.num_kv_sf_tma_bytes = self.num_blocks_per_mma * (
                kv_tma_bytes_per_subblock + sf_kv_tma_bytes_per_subblock
            )
            sf_q_tma_bytes = self.N * 4
            self.num_q_tma_bytes = (
                self.n_passes * b_copy_size * atom_thr_size + sf_q_tma_bytes + w_copy_size
            )

            @cute.struct
            class SharedStorage:
                kv_mbar_0: cute.struct.MemRange[Int64, self.num_kv_stages * 2]
                kv_mbar_1: cute.struct.MemRange[Int64, self.num_kv_stages * 2]
                q_mbar: cute.struct.MemRange[Int64, self.num_q_stages * 2]
                umma_mbar_0: cute.struct.MemRange[Int64, self.num_umma_stages * 2]
                umma_mbar_1: cute.struct.MemRange[Int64, self.num_umma_stages * 2]
                sfb_war_mbar: cute.struct.MemRange[Int64, 2]
                sfb_ready_mbar: cute.struct.MemRange[Int64, 1]
                tmem_holding_buf: Int32

            self.kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_w,
                tma_tensor_w,
                tma_atom_sf_kv,
                tma_tensor_sf_kv,
                tma_atom_sf_q,
                tma_tensor_sf_q,
                logits,
                block_table,
                context_lens,
                schedule_meta,
                batch_size,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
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
                self.a_tma_view_layout,
                self.epi_tile,
                SharedStorage,
            ).launch(
                grid=(1, 1, self.num_sms),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                use_pdl=self.pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_w: cute.CopyAtom,
            mW_tma: cute.Tensor,
            tma_atom_sf_kv: cute.CopyAtom,
            mSF_KV_tma: cute.Tensor,
            tma_atom_sf_q: cute.CopyAtom,
            mSF_Q_tma: cute.Tensor,
            mLogits: cute.Tensor,
            mBlockTable: cute.Tensor,
            mContextLens: cute.Tensor,
            mScheduleMeta: cute.Tensor,
            batch_size: Int32,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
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
            a_tma_view_layout: cute.ComposedLayout,
            epi_tile: cute.Tile,
            SharedStorage: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

            bidx, _, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            tidx, _, _ = cute.arch.thread_idx()

            warpgroup_idx = warp_idx // 4
            is_math_warp = warp_idx < 8
            is_tma_warp_0 = warp_idx == 8
            is_tma_warp_1 = warp_idx == 9
            is_tma_warp = is_tma_warp_0 | is_tma_warp_1
            is_umma_warp_0 = warp_idx == 10
            is_umma_warp_1 = warp_idx == 11

            NUM_MATH_WG = 2
            NUM_BLOCKS_PER_MMA = self.num_blocks_per_mma
            sm_idx = bidz

            if is_tma_warp:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_w)
                cpasync.prefetch_descriptor(tma_atom_sf_kv)
                cpasync.prefetch_descriptor(tma_atom_sf_q)

            smem = cutlass.memory.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            block_kv_val = self.block_kv
            num_heads = self.num_heads
            next_n = self.next_n

            prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            q_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 8)
            q_pipeline = pipeline.PipelineTmaAsync.create(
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
            q_cons_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_q_stages
            )
            q_cons_state_umma_0 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_q_stages
            )
            q_cons_state_umma_1 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_q_stages
            )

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
            kv_cons_state_umma_0 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_kv_stages
            )
            kv_cons_state_umma_1 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_kv_stages
            )

            math_threads_per_group = self.num_math_threads // 2
            umma_pipeline_0 = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.umma_mbar_0.data_ptr(),
                num_stages=self.num_umma_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, math_threads_per_group
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            umma_pipeline_1 = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.umma_mbar_1.data_ptr(),
                num_stages=self.num_umma_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, math_threads_per_group
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            sfb_war_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.sfb_war_mbar.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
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
            umma_cons_state_1 = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_umma_stages
            )

            tmem_alloc_barrier = SubsetNamedBarrier(barrier_id=1, num_threads=320)
            # One arrival covers all SFB copies for a query.
            sfb_ready = storage.sfb_ready_mbar.data_ptr()
            if warp_idx == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(sfb_ready, 1)

            tmem_dealloc_barrier = SubsetNamedBarrier(
                barrier_id=3, num_threads=self.num_math_threads
            )
            tmem = cutlass.memory.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=0,
                is_two_cta=False,
                arch=self.arch_str,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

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
            sQ_0 = smem.allocate_tensor(
                element_type=self.b_dtype,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            if cutlass.const_expr(self.n_passes == 2):
                sQ_1 = smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
            else:
                sQ_1 = None
            sSF_Q = smem.allocate_tensor(
                element_type=Int32,
                layout=sf_q_smem_layout_staged,
                byte_alignment=128,
            )
            sW = smem.allocate_tensor(
                element_type=self.epi_dtype,
                layout=w_smem_layout_staged,
                byte_alignment=128,
            )
            sSF_KV_0 = smem.allocate_tensor(
                element_type=Int32,
                layout=sf_kv_smem_layout_staged,
                byte_alignment=128,
            )
            sSF_KV_1 = smem.allocate_tensor(
                element_type=Int32,
                layout=sf_kv_smem_layout_staged,
                byte_alignment=128,
            )

            a_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            sKV_0_for_tma = cute.make_tensor(sKV_0.iterator, a_tma_view_layout.outer)
            sKV_1_for_tma = cute.make_tensor(sKV_1.iterator, a_tma_view_layout.outer)
            gA = cute.local_tile(
                mA_mkl,
                (self.phys_block_kv, self.head_dim),
                coord=(None, None, None),
            )
            tAsA_0, tAgA_0 = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1), sKV_0_for_tma, cute.group_modes(gA, 0, 2)
            )
            tAsA_1, tAgA_1 = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1), sKV_1_for_tma, cute.group_modes(gA, 0, 2)
            )

            gB_nkl = cute.local_tile(
                mB_nkl,
                cute.slice_(self.mma_tiler, (0, None, None)),
                (None, None, None),
            )
            tCgB = thr_mma.partition_B(gB_nkl)
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsB_0, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sQ_0, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            tBgB = tBgB[(None, 0, None, None)]
            if cutlass.const_expr(self.n_passes == 2):
                tBsB_1, _ = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sQ_1, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
            else:
                tBsB_1 = None

            tWsW, tWgW = cpasync.tma_partition(
                tma_atom_w,
                0,
                cute.make_layout((1,)),
                cute.group_modes(sW, 0, 1),
                cute.group_modes(mW_tma, 0, 1),
            )

            sf_kv_tma_view_layout = cute.make_layout(
                (self.phys_block_kv, self.num_blocks_per_mma, self.num_kv_stages),
                stride=(1, self.phys_block_kv, self.block_kv),
            )
            sSF_KV_0_for_tma = cute.make_tensor(sSF_KV_0.iterator, sf_kv_tma_view_layout)
            sSF_KV_1_for_tma = cute.make_tensor(sSF_KV_1.iterator, sf_kv_tma_view_layout)
            gSF_KV = cute.local_tile(mSF_KV_tma, (self.phys_block_kv,), coord=(None, None))
            tSsSF_KV_0, tSgSF_KV_0 = cpasync.tma_partition(
                tma_atom_sf_kv, 0, cute.make_layout(1), sSF_KV_0_for_tma, gSF_KV
            )
            tSsSF_KV_1, tSgSF_KV_1 = cpasync.tma_partition(
                tma_atom_sf_kv, 0, cute.make_layout(1), sSF_KV_1_for_tma, gSF_KV
            )

            sSF_Q_for_tma = cute.make_tensor(sSF_Q.iterator, sf_q_tma_smem_layout_staged)
            tSF_Q_sSF_Q, tSF_Q_gSF_Q = cpasync.tma_partition(
                tma_atom_sf_q,
                0,
                cute.make_layout((1,)),
                cute.group_modes(sSF_Q_for_tma, 0, 1),
                cute.group_modes(mSF_Q_tma, 0, 1),
            )

            tCrA_0 = tiled_mma.make_fragment_A(sKV_0)
            tCrA_1 = tiled_mma.make_fragment_A(sKV_1)
            tCrB_0 = tiled_mma.make_fragment_B(sQ_0)
            if cutlass.const_expr(self.n_passes == 2):
                tCrB_1 = tiled_mma.make_fragment_B(sQ_1)
            else:
                tCrB_1 = None
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

            us = self.num_umma_stages
            cols = self.num_tmem_alloc_cols
            acc_shape_staged = cute.append(acc_shape, us)
            tCtAcc_fake_staged = tiled_mma.make_fragment_C(acc_shape_staged)
            cols_per_group = cols * us * (32 // self.acc_dtype.width)
            num_tmem_alloc_cols_total = self.num_tmem_alloc_cols_total

            c_layout = cutlass.tensor_utils.LayoutEnum.ROW_MAJOR
            epi_sub_mn = (epi_tile[0], num_heads)
            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                c_layout,
                self.acc_dtype,
                self.acc_dtype,
                epi_sub_mn,
                use_2cta_instrs,
            )

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()

            start_q = mScheduleMeta[(sm_idx, 0)]
            start_kv_half = mScheduleMeta[(sm_idx, 1)]
            end_q_idx = mScheduleMeta[(sm_idx + 1, 0)]
            end_kv_half = mScheduleMeta[(sm_idx + 1, 1)]
            start_q_clamped = cutlass.max(Int32(0), min(start_q, batch_size - 1))
            current_num_kv = (mContextLens[start_q_clamped] + self.block_kv - 1) // self.block_kv

            if is_tma_warp_0:
                cute.arch.warpgroup_reg_dealloc(24)

                end_kv_idx = end_kv_half * NUM_MATH_WG
                next_q_idx = start_q
                next_kv_idx = start_kv_half * NUM_MATH_WG
                next_num_kv = current_num_kv
                q_idx = batch_size
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)
                lane_idx = tidx % 32
                cached_blks = [Int32(0) for _ in range(NUM_BLOCKS_PER_MMA)]
                kv_blk_ptr = Int32(32)

                if has_work:
                    q_pipeline.producer_acquire(q_prod_state)
                    q_bar = q_pipeline.producer_get_barrier(q_prod_state)
                    if cutlass.const_expr(self.n_passes == 2):
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, 0, next_q_idx * 2)],
                            tBsB_0[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                            mcast_mask=b_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, 0, next_q_idx * 2 + 1)],
                            tBsB_1[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                            mcast_mask=b_mcast_mask,
                        )
                    else:
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, 0, next_q_idx)],
                            tBsB_0[(None, q_prod_state.index)],
                            tma_bar_ptr=q_bar,
                            mcast_mask=b_mcast_mask,
                        )
                    cute.copy(
                        tma_atom_sf_q,
                        tSF_Q_gSF_Q[(None, next_q_idx)],
                        tSF_Q_sSF_Q[(None, q_prod_state.index)],
                        tma_bar_ptr=q_bar,
                    )
                    cute.copy(
                        tma_atom_w,
                        tWgW[(None, next_q_idx)],
                        tWsW[(None, q_prod_state.index)],
                        tma_bar_ptr=q_bar,
                    )
                    q_prod_state.advance()

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        kv_blk_ptr = Int32(32)
                        prefetch_next = q_idx + 1
                        need_prefetch = (prefetch_next < end_q_idx) | (
                            (prefetch_next == end_q_idx) & (end_kv_idx > 0)
                        )
                        if need_prefetch:
                            q_pipeline.producer_acquire(q_prod_state)
                            q_bar = q_pipeline.producer_get_barrier(q_prod_state)
                            if cutlass.const_expr(self.n_passes == 2):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, 0, prefetch_next * 2)],
                                    tBsB_0[(None, q_prod_state.index)],
                                    tma_bar_ptr=q_bar,
                                    mcast_mask=b_mcast_mask,
                                )
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, 0, prefetch_next * 2 + 1)],
                                    tBsB_1[(None, q_prod_state.index)],
                                    tma_bar_ptr=q_bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB[(None, 0, prefetch_next)],
                                    tBsB_0[(None, q_prod_state.index)],
                                    tma_bar_ptr=q_bar,
                                    mcast_mask=b_mcast_mask,
                                )
                            cute.copy(
                                tma_atom_sf_q,
                                tSF_Q_gSF_Q[(None, prefetch_next)],
                                tSF_Q_sSF_Q[(None, q_prod_state.index)],
                                tma_bar_ptr=q_bar,
                            )
                            cute.copy(
                                tma_atom_w,
                                tWgW[(None, prefetch_next)],
                                tWsW[(None, q_prod_state.index)],
                                tma_bar_ptr=q_bar,
                            )
                            q_prod_state.advance()

                    if kv_blk_ptr == 32:
                        kv_blk_ptr = Int32(0)
                        prefetch_kv = kv_idx + lane_idx * NUM_MATH_WG
                        max_bt_cols = mBlockTable.shape[1]
                        if prefetch_kv < num_kv:
                            base_phys = prefetch_kv * NUM_BLOCKS_PER_MMA
                            for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                                if base_phys + i < max_bt_cols:
                                    blk_v = mBlockTable[(q_idx, base_phys + i)]
                                    cached_blks[i] = cutlass.max(blk_v, Int32(0))
                                else:
                                    cached_blks[i] = Int32(0)
                        else:
                            for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                                cached_blks[i] = Int32(0)

                    phys_blks = [Int32(0)] * NUM_BLOCKS_PER_MMA
                    for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                        phys_blks[i] = cute.arch.shuffle_sync(cached_blks[i], kv_blk_ptr)
                    kv_blk_ptr = kv_blk_ptr + 1

                    kv_pipeline_0.producer_acquire(kv_prod_state_0)
                    bar = kv_pipeline_0.producer_get_barrier(kv_prod_state_0)
                    stage = kv_prod_state_0.index
                    for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                        cute.copy(
                            tma_atom_a,
                            tAgA_0[(None, 0, 0, phys_blks[i])],
                            tAsA_0[(None, i, stage)],
                            tma_bar_ptr=bar,
                            mcast_mask=a_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sf_kv,
                            tSgSF_KV_0[(None, 0, phys_blks[i])],
                            tSsSF_KV_0[(None, i, stage)],
                            tma_bar_ptr=bar,
                        )
                    kv_prod_state_0.advance()

                    next_kv_idx = kv_idx + NUM_MATH_WG
                    if next_kv_idx >= num_kv:
                        next_q_idx = q_idx + 1
                        next_kv_idx = 0
                        if next_q_idx < batch_size:
                            next_num_kv = (
                                mContextLens[next_q_idx] + block_kv_val - 1
                            ) // block_kv_val
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            elif is_tma_warp_1:
                cute.arch.warpgroup_reg_dealloc(24)

                end_kv_idx = end_kv_half * NUM_MATH_WG
                next_q_idx = start_q
                next_kv_idx = start_kv_half * NUM_MATH_WG
                next_num_kv = current_num_kv
                q_idx = batch_size
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)
                lane_idx = tidx % 32
                cached_blks = [Int32(0) for _ in range(NUM_BLOCKS_PER_MMA)]
                kv_blk_ptr = Int32(32)

                while has_work:
                    q_idx_old = q_idx
                    q_idx = next_q_idx
                    kv_idx = next_kv_idx
                    num_kv = next_num_kv

                    if q_idx != q_idx_old:
                        kv_blk_ptr = Int32(32)

                    if kv_blk_ptr == 32:
                        kv_blk_ptr = Int32(0)
                        prefetch_kv = kv_idx + 1 + lane_idx * NUM_MATH_WG
                        max_bt_cols = mBlockTable.shape[1]
                        if prefetch_kv < num_kv:
                            base_phys = prefetch_kv * NUM_BLOCKS_PER_MMA
                            for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                                if base_phys + i < max_bt_cols:
                                    blk_v = mBlockTable[(q_idx, base_phys + i)]
                                    cached_blks[i] = cutlass.max(blk_v, Int32(0))
                                else:
                                    cached_blks[i] = Int32(0)
                        else:
                            for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                                cached_blks[i] = Int32(0)

                    phys_blks = [Int32(0)] * NUM_BLOCKS_PER_MMA
                    for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                        phys_blks[i] = cute.arch.shuffle_sync(cached_blks[i], kv_blk_ptr)
                    kv_blk_ptr = kv_blk_ptr + 1

                    kv_pipeline_1.producer_acquire(kv_prod_state_1)
                    bar = kv_pipeline_1.producer_get_barrier(kv_prod_state_1)
                    stage = kv_prod_state_1.index
                    for i in cutlass.range_constexpr(NUM_BLOCKS_PER_MMA):
                        cute.copy(
                            tma_atom_a,
                            tAgA_1[(None, 0, 0, phys_blks[i])],
                            tAsA_1[(None, i, stage)],
                            tma_bar_ptr=bar,
                            mcast_mask=a_mcast_mask,
                        )
                        cute.copy(
                            tma_atom_sf_kv,
                            tSgSF_KV_1[(None, 0, phys_blks[i])],
                            tSsSF_KV_1[(None, i, stage)],
                            tma_bar_ptr=bar,
                        )
                    kv_prod_state_1.advance()

                    next_kv_idx = kv_idx + NUM_MATH_WG
                    if next_kv_idx >= num_kv:
                        next_q_idx = q_idx + 1
                        next_kv_idx = 0
                        if next_q_idx < batch_size:
                            next_num_kv = (
                                mContextLens[next_q_idx] + block_kv_val - 1
                            ) // block_kv_val
                    has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            elif is_umma_warp_0:
                cute.arch.warpgroup_reg_dealloc(24)

                end_kv_idx = end_kv_half * NUM_MATH_WG
                next_q_idx = start_q
                next_kv_idx = start_kv_half * NUM_MATH_WG
                next_num_kv = current_num_kv
                q_idx = batch_size
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                tmem_alloc_barrier.arrive_and_wait()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)

                sf_base_offset = self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
                sfa_tmem_ptr = cute.recast_ptr(tmem_ptr + sf_base_offset, dtype=self.sf_dtype)
                sfb0_tmem_ptr = cute.recast_ptr(
                    tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                    dtype=self.sf_dtype,
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
                tCtSFB_0 = cute.make_tensor(sfb0_tmem_ptr, tmem_sfb_layout)
                if cutlass.const_expr(self.n_passes == 2):
                    sfb1_tmem_ptr = cute.recast_ptr(
                        tmem_ptr
                        + sf_base_offset
                        + self.num_sfa_tmem_cols * self.num_groups
                        + self.num_sfb_tmem_cols,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_1 = cute.make_tensor(sfb1_tmem_ptr, tmem_sfb_layout)
                else:
                    tCtSFB_1 = None

                if is_leader_cta:
                    num_k_blocks = cute.size(tCrA_0.shape[2])
                    q_stage_0 = Int32(0)

                    while has_work:
                        q_idx_old = q_idx
                        q_idx = next_q_idx
                        kv_idx = next_kv_idx
                        num_kv = next_num_kv

                        if q_idx != q_idx_old:
                            if q_idx_old < batch_size:
                                sfb_war_pipeline.producer_commit(sfb_war_prod_state)
                                q_cons_state_umma_0.advance()
                            q_pipeline.consumer_wait(q_cons_state_umma_0)
                            q_stage_0 = q_cons_state_umma_0.index

                            sf_q_atoms = self.N_padded // 128
                            for atom_idx in cutlass.range_constexpr(sf_q_atoms):
                                atom_offset = atom_idx * 128
                                stage_offset = q_stage_0 * sSF_Q.layout.stride[1]
                                _utccp_required_smem_warp_transpose(
                                    sSF_Q.iterator + stage_offset + atom_offset
                                )
                            cute.arch.fence_view_async_shared()
                            if q_idx_old < batch_size:
                                sfb_war_pipeline.consumer_wait(sfb_war_cons_state)
                                sfb_war_cons_state.advance()

                            sSF_Q_ue8m0 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)
                            stage_off_ue8m0 = q_stage_0 * sSF_Q_ue8m0.layout.stride[1]
                            sSF_Q_chunk_0 = cute.make_tensor(
                                sSF_Q_ue8m0.iterator + stage_off_ue8m0,
                                sfb_chunk_smem_layout,
                            )
                            tCsSFB0_compact = cute.filter_zeros(sSF_Q_chunk_0)
                            tCtSFB0_compact = cute.filter_zeros(tCtSFB_0)
                            tiled_copy_s2t_sfb0 = tcgen05.make_s2t_copy(
                                copy_atom_s2t, tCtSFB0_compact
                            )
                            thr_copy_s2t_sfb0 = tiled_copy_s2t_sfb0.get_slice(0)
                            tCsSFB0_s2t = tcgen05.get_s2t_smem_desc_tensor(
                                tiled_copy_s2t_sfb0,
                                thr_copy_s2t_sfb0.partition_S(tCsSFB0_compact),
                            )
                            tCtSFB0_s2t = thr_copy_s2t_sfb0.partition_D(tCtSFB0_compact)
                            cute.copy(tiled_copy_s2t_sfb0, tCsSFB0_s2t, tCtSFB0_s2t)

                            if cutlass.const_expr(self.n_passes == 2):
                                half_ue8m0_bytes = self.N_sub_padded * 4
                                sSF_Q_chunk_1 = cute.make_tensor(
                                    sSF_Q_ue8m0.iterator + stage_off_ue8m0 + half_ue8m0_bytes,
                                    sfb_chunk_smem_layout,
                                )
                                tCsSFB1_compact = cute.filter_zeros(sSF_Q_chunk_1)
                                tCtSFB1_compact = cute.filter_zeros(tCtSFB_1)
                                tiled_copy_s2t_sfb1 = tcgen05.make_s2t_copy(
                                    copy_atom_s2t, tCtSFB1_compact
                                )
                                thr_copy_s2t_sfb1 = tiled_copy_s2t_sfb1.get_slice(0)
                                tCsSFB1_s2t = tcgen05.get_s2t_smem_desc_tensor(
                                    tiled_copy_s2t_sfb1,
                                    thr_copy_s2t_sfb1.partition_S(tCsSFB1_compact),
                                )
                                tCtSFB1_s2t = thr_copy_s2t_sfb1.partition_D(tCtSFB1_compact)
                                cute.copy(tiled_copy_s2t_sfb1, tCsSFB1_s2t, tCtSFB1_s2t)

                            # Signal the partner warp after the last SFB copy completes.
                            with cute.arch.elect_one():
                                tcgen05.commit(sfb_ready)

                        kv_pipeline_0.consumer_wait(kv_cons_state_umma_0)
                        kv_stage = kv_cons_state_umma_0.index

                        stage_offset_kv = kv_stage * sSF_KV_0.layout.stride[1]
                        _utccp_required_smem_warp_transpose(sSF_KV_0.iterator + stage_offset_kv)
                        cute.arch.fence_view_async_shared()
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
                        tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_copy_s2t_sfa, thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
                        )
                        tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t)

                        umma_pipeline_0.producer_acquire(umma_prod_state_0)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        tCtAcc_0 = tCtAcc_base_0[(None, None, None, umma_prod_state_0.index)]
                        for k_block in cutlass.range_constexpr(num_k_blocks):
                            tCtSFA_k = cute.slice_(
                                tCtSFA, (None, None, k_block * self.sf_k_step, None)
                            )
                            tCtSFB0_k = cute.slice_(
                                tCtSFB_0, (None, None, k_block * self.sf_k_step, None)
                            )
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB0_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc_0,
                                tCrA_0[None, None, k_block, kv_stage],
                                tCrB_0[None, None, k_block, q_stage_0],
                                tCtAcc_0,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        if cutlass.const_expr(self.n_passes == 1):
                            kv_pipeline_0.consumer_release(kv_cons_state_umma_0)
                            kv_cons_state_umma_0.advance()
                        umma_pipeline_0.producer_commit(umma_prod_state_0)
                        umma_prod_state_0.advance()

                        if cutlass.const_expr(self.n_passes == 2):
                            umma_pipeline_0.producer_acquire(umma_prod_state_0)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            tCtAcc_0b = tCtAcc_base_0[(None, None, None, umma_prod_state_0.index)]
                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                tCtSFA_k = cute.slice_(
                                    tCtSFA, (None, None, k_block * self.sf_k_step, None)
                                )
                                tCtSFB1_k = cute.slice_(
                                    tCtSFB_1, (None, None, k_block * self.sf_k_step, None)
                                )
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB1_k.iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_0b,
                                    tCrA_0[None, None, k_block, kv_stage],
                                    tCrB_1[None, None, k_block, q_stage_0],
                                    tCtAcc_0b,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            kv_pipeline_0.consumer_release(kv_cons_state_umma_0)
                            kv_cons_state_umma_0.advance()
                            umma_pipeline_0.producer_commit(umma_prod_state_0)
                            umma_prod_state_0.advance()

                        next_kv_idx = kv_idx + NUM_MATH_WG
                        if next_kv_idx >= num_kv:
                            next_q_idx = q_idx + 1
                            next_kv_idx = 0
                            if next_q_idx < batch_size:
                                next_num_kv = (
                                    mContextLens[next_q_idx] + block_kv_val - 1
                                ) // block_kv_val
                        has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            elif is_umma_warp_1:
                cute.arch.warpgroup_reg_dealloc(24)

                end_kv_idx = end_kv_half * NUM_MATH_WG
                next_q_idx = start_q
                next_kv_idx = start_kv_half * NUM_MATH_WG
                next_num_kv = current_num_kv
                q_idx = batch_size
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                tmem_alloc_barrier.arrive_and_wait()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_1 = cute.make_tensor(
                    tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout
                )

                sf_base_offset = self.num_tmem_alloc_cols * self.num_groups * self.num_umma_stages
                sfa_tmem_ptr = cute.recast_ptr(
                    tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols,
                    dtype=self.sf_dtype,
                )
                sfb0_tmem_ptr = cute.recast_ptr(
                    tmem_ptr + sf_base_offset + self.num_sfa_tmem_cols * self.num_groups,
                    dtype=self.sf_dtype,
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tmem_sfa_layout)
                tCtSFB_0 = cute.make_tensor(sfb0_tmem_ptr, tmem_sfb_layout)
                if cutlass.const_expr(self.n_passes == 2):
                    sfb1_tmem_ptr = cute.recast_ptr(
                        tmem_ptr
                        + sf_base_offset
                        + self.num_sfa_tmem_cols * self.num_groups
                        + self.num_sfb_tmem_cols,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_1 = cute.make_tensor(sfb1_tmem_ptr, tmem_sfb_layout)
                else:
                    tCtSFB_1 = None

                if is_leader_cta:
                    num_k_blocks_1 = cute.size(tCrA_1.shape[2])
                    q_stage_1 = Int32(0)
                    sfb_ready_phase = Int32(0)

                    while has_work:
                        q_idx_old = q_idx
                        q_idx = next_q_idx
                        kv_idx = next_kv_idx
                        num_kv = next_num_kv

                        if q_idx != q_idx_old:
                            if q_idx_old < batch_size:
                                sfb_war_pipeline.producer_commit(sfb_war_prod_state)
                                q_cons_state_umma_1.advance()
                            q_pipeline.consumer_wait(q_cons_state_umma_1)
                            q_stage_1 = q_cons_state_umma_1.index
                            cute.arch.mbarrier_wait(sfb_ready, sfb_ready_phase)
                            sfb_ready_phase ^= 1
                            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

                        kv_pipeline_1.consumer_wait(kv_cons_state_umma_1)
                        kv_stage_1 = kv_cons_state_umma_1.index

                        stage_offset_kv1 = kv_stage_1 * sSF_KV_1.layout.stride[1]
                        _utccp_required_smem_warp_transpose(sSF_KV_1.iterator + stage_offset_kv1)
                        cute.arch.fence_view_async_shared()
                        sSF_KV_1_ue8m0 = cute.recast_tensor(sSF_KV_1, Float8E8M0FNU)
                        stage_off_kv1_ue8m0 = kv_stage_1 * sSF_KV_1_ue8m0.layout.stride[1]
                        sSF_KV_1_chunk = cute.make_tensor(
                            sSF_KV_1_ue8m0.iterator + stage_off_kv1_ue8m0,
                            sfa_chunk_smem_layout,
                        )
                        tCsSFA_compact_1 = cute.filter_zeros(sSF_KV_1_chunk)
                        tCtSFA_compact_1 = cute.filter_zeros(tCtSFA)
                        tiled_copy_s2t_sfa_1 = tcgen05.make_s2t_copy(
                            copy_atom_s2t, tCtSFA_compact_1
                        )
                        thr_copy_s2t_sfa_1 = tiled_copy_s2t_sfa_1.get_slice(0)
                        tCsSFA_s2t_1 = tcgen05.get_s2t_smem_desc_tensor(
                            tiled_copy_s2t_sfa_1,
                            thr_copy_s2t_sfa_1.partition_S(tCsSFA_compact_1),
                        )
                        tCtSFA_s2t_1 = thr_copy_s2t_sfa_1.partition_D(tCtSFA_compact_1)
                        cute.copy(tiled_copy_s2t_sfa_1, tCsSFA_s2t_1, tCtSFA_s2t_1)

                        umma_pipeline_1.producer_acquire(umma_prod_state_1)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        tCtAcc_1 = tCtAcc_base_1[(None, None, None, umma_prod_state_1.index)]
                        for k_block in cutlass.range_constexpr(num_k_blocks_1):
                            tCtSFA_k = cute.slice_(
                                tCtSFA, (None, None, k_block * self.sf_k_step, None)
                            )
                            tCtSFB0_k = cute.slice_(
                                tCtSFB_0, (None, None, k_block * self.sf_k_step, None)
                            )
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB0_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc_1,
                                tCrA_1[None, None, k_block, kv_stage_1],
                                tCrB_0[None, None, k_block, q_stage_1],
                                tCtAcc_1,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        if cutlass.const_expr(self.n_passes == 1):
                            kv_pipeline_1.consumer_release(kv_cons_state_umma_1)
                            kv_cons_state_umma_1.advance()
                        umma_pipeline_1.producer_commit(umma_prod_state_1)
                        umma_prod_state_1.advance()

                        if cutlass.const_expr(self.n_passes == 2):
                            umma_pipeline_1.producer_acquire(umma_prod_state_1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            tCtAcc_1b = tCtAcc_base_1[(None, None, None, umma_prod_state_1.index)]
                            for k_block in cutlass.range_constexpr(num_k_blocks_1):
                                tCtSFA_k = cute.slice_(
                                    tCtSFA, (None, None, k_block * self.sf_k_step, None)
                                )
                                tCtSFB1_k = cute.slice_(
                                    tCtSFB_1, (None, None, k_block * self.sf_k_step, None)
                                )
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB1_k.iterator)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc_1b,
                                    tCrA_1[None, None, k_block, kv_stage_1],
                                    tCrB_1[None, None, k_block, q_stage_1],
                                    tCtAcc_1b,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            kv_pipeline_1.consumer_release(kv_cons_state_umma_1)
                            kv_cons_state_umma_1.advance()
                            umma_pipeline_1.producer_commit(umma_prod_state_1)
                            umma_prod_state_1.advance()

                        next_kv_idx = kv_idx + NUM_MATH_WG
                        if next_kv_idx >= num_kv:
                            next_q_idx = q_idx + 1
                            next_kv_idx = 0
                            if next_q_idx < batch_size:
                                next_num_kv = (
                                    mContextLens[next_q_idx] + block_kv_val - 1
                                ) // block_kv_val
                        has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

            elif is_math_warp:
                cute.arch.warpgroup_reg_alloc(240)

                end_kv_idx = end_kv_half * NUM_MATH_WG
                next_q_idx = start_q
                next_kv_idx = start_kv_half * NUM_MATH_WG
                next_num_kv = current_num_kv
                q_idx = batch_size
                has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                tmem.allocate(num_tmem_alloc_cols_total)
                tmem_alloc_barrier.arrive_and_wait()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake_staged.layout)
                tCtAcc_base_1 = cute.make_tensor(
                    tmem_ptr + cols_per_group, tCtAcc_fake_staged.layout
                )

                local_tidx = tidx % 128
                cC = cute.make_identity_tensor(epi_sub_mn)
                NUM_W_IN_REG = _max_num_w_in_reg_k31(next_n, num_heads)
                logits_stride0 = Int64(mLogits.layout.stride[0])
                mLogits_flat = cute.make_tensor(
                    mLogits.iterator,
                    cute.make_layout(cute.size(mLogits, mode=[0]) * logits_stride0),
                )

                if warpgroup_idx == 0:
                    tAcc_0_ref = tCtAcc_base_0[(None, None, None, 0)][((None, None), 0, 0)]
                    tAcc_0_ref_epi = cute.flat_divide(tAcc_0_ref, epi_sub_mn)
                    tiled_copy_ref_0 = tcgen05.make_tmem_copy(
                        copy_atom_t2r, tAcc_0_ref_epi[(None, None, 0, 0)]
                    )
                    thr_copy_ref_0 = tiled_copy_ref_0.get_slice(local_tidx)
                    tTR_cC = thr_copy_ref_0.partition_D(cC)
                    m_coord = tTR_cC[0][0]
                    tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)

                    w_cache = cute.make_rmem_tensor((NUM_W_IN_REG * next_n,), self.epi_dtype)
                    result_arr = cute.make_rmem_tensor((self.sub_next_n,), self.output_dtype)
                    q_stage_local = Int32(0)
                    out_row_off = Int64(0)

                    while has_work:
                        q_idx_old = q_idx
                        q_idx = next_q_idx
                        kv_idx = next_kv_idx
                        num_kv = next_num_kv

                        if q_idx != q_idx_old:
                            if q_idx_old < batch_size:
                                q_pipeline.consumer_release(q_cons_state)
                                q_cons_state.advance()
                            q_pipeline.consumer_wait(q_cons_state)
                            q_stage_local = q_cons_state.index
                            out_row_off = Int64(q_idx * next_n) * logits_stride0
                            for t_i in cutlass.range_constexpr(next_n):
                                for w_j in cutlass.range_constexpr(NUM_W_IN_REG):
                                    w_val = sW[(t_i * num_heads + w_j, q_stage_local)]
                                    if cutlass.const_expr(self.use_relu_trick):
                                        w_val = w_val * 0.5
                                    w_cache[t_i * NUM_W_IN_REG + w_j] = w_val

                        kv_go = cutlass.Boolean(True)
                        while kv_go:
                            kv_pos = kv_idx * block_kv_val + m_coord

                            umma_pipeline_0.consumer_wait(umma_cons_state_0)
                            tCtAcc_c0 = tCtAcc_base_0[(None, None, None, umma_cons_state_0.index)]
                            tAcc_c0_epi = cute.flat_divide(
                                tCtAcc_c0[((None, None), 0, 0)], epi_sub_mn
                            )
                            tTR_0 = thr_copy_ref_0.partition_S(tAcc_c0_epi)
                            cute.copy(tiled_copy_ref_0, tTR_0[(None, None, None, 0, 0)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            self._epi_subpass(
                                0,
                                tTR_0,
                                tiled_copy_ref_0,
                                tTR_rAcc,
                                w_cache,
                                sW,
                                q_stage_local,
                                NUM_W_IN_REG,
                                umma_pipeline_0,
                                umma_cons_state_0,
                                result_arr,
                                kv_pos,
                                out_row_off,
                                logits_stride0,
                                mLogits_flat,
                            )
                            umma_cons_state_0.advance()

                            if cutlass.const_expr(self.n_passes == 2):
                                umma_pipeline_0.consumer_wait(umma_cons_state_0)
                                tCtAcc_c0b = tCtAcc_base_0[
                                    (None, None, None, umma_cons_state_0.index)
                                ]
                                tAcc_c0b_epi = cute.flat_divide(
                                    tCtAcc_c0b[((None, None), 0, 0)], epi_sub_mn
                                )
                                tTR_0b = thr_copy_ref_0.partition_S(tAcc_c0b_epi)
                                cute.copy(
                                    tiled_copy_ref_0, tTR_0b[(None, None, None, 0, 0)], tTR_rAcc
                                )
                                cute.arch.fence_view_async_tmem_load()
                                self._epi_subpass(
                                    1,
                                    tTR_0b,
                                    tiled_copy_ref_0,
                                    tTR_rAcc,
                                    w_cache,
                                    sW,
                                    q_stage_local,
                                    NUM_W_IN_REG,
                                    umma_pipeline_0,
                                    umma_cons_state_0,
                                    result_arr,
                                    kv_pos,
                                    out_row_off,
                                    logits_stride0,
                                    mLogits_flat,
                                )
                                umma_cons_state_0.advance()

                            kv_idx = kv_idx + NUM_MATH_WG
                            kv_go = (kv_idx < num_kv) & (
                                (q_idx != end_q_idx) | (kv_idx != end_kv_idx)
                            )

                        if kv_idx >= num_kv:
                            next_q_idx = q_idx + 1
                            next_kv_idx = 0
                            if next_q_idx < batch_size:
                                next_num_kv = (
                                    mContextLens[next_q_idx] + block_kv_val - 1
                                ) // block_kv_val
                        else:
                            next_q_idx = q_idx
                            next_kv_idx = kv_idx
                        has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                    if q_idx < batch_size:
                        q_pipeline.consumer_release(q_cons_state)
                        q_cons_state.advance()

                else:
                    tAcc_1_ref = tCtAcc_base_1[(None, None, None, 0)][((None, None), 0, 0)]
                    tAcc_1_ref_epi = cute.flat_divide(tAcc_1_ref, epi_sub_mn)
                    tiled_copy_ref_1 = tcgen05.make_tmem_copy(
                        copy_atom_t2r, tAcc_1_ref_epi[(None, None, 0, 0)]
                    )
                    thr_copy_ref_1 = tiled_copy_ref_1.get_slice(local_tidx)
                    tTR_cC = thr_copy_ref_1.partition_D(cC)
                    m_coord = tTR_cC[0][0]
                    tTR_rAcc = cute.make_fragment_like(tTR_cC, self.acc_dtype)

                    w_cache = cute.make_rmem_tensor((NUM_W_IN_REG * next_n,), self.epi_dtype)
                    result_arr = cute.make_rmem_tensor((self.sub_next_n,), self.output_dtype)
                    q_stage_local = Int32(0)
                    out_row_off = Int64(0)

                    while has_work:
                        q_idx_old = q_idx
                        q_idx = next_q_idx
                        kv_idx = next_kv_idx
                        num_kv = next_num_kv

                        if q_idx != q_idx_old:
                            if q_idx_old < batch_size:
                                q_pipeline.consumer_release(q_cons_state)
                                q_cons_state.advance()
                            q_pipeline.consumer_wait(q_cons_state)
                            q_stage_local = q_cons_state.index
                            out_row_off = Int64(q_idx * next_n) * logits_stride0
                            for t_i in cutlass.range_constexpr(next_n):
                                for w_j in cutlass.range_constexpr(NUM_W_IN_REG):
                                    w_val = sW[(t_i * num_heads + w_j, q_stage_local)]
                                    if cutlass.const_expr(self.use_relu_trick):
                                        w_val = w_val * 0.5
                                    w_cache[t_i * NUM_W_IN_REG + w_j] = w_val

                        kv_go = cutlass.Boolean(True)
                        while kv_go:
                            kv_pos = (kv_idx + 1) * block_kv_val + m_coord

                            umma_pipeline_1.consumer_wait(umma_cons_state_1)
                            tCtAcc_c1 = tCtAcc_base_1[(None, None, None, umma_cons_state_1.index)]
                            tAcc_c1_epi = cute.flat_divide(
                                tCtAcc_c1[((None, None), 0, 0)], epi_sub_mn
                            )
                            tTR_1 = thr_copy_ref_1.partition_S(tAcc_c1_epi)
                            cute.copy(tiled_copy_ref_1, tTR_1[(None, None, None, 0, 0)], tTR_rAcc)
                            cute.arch.fence_view_async_tmem_load()
                            self._epi_subpass(
                                0,
                                tTR_1,
                                tiled_copy_ref_1,
                                tTR_rAcc,
                                w_cache,
                                sW,
                                q_stage_local,
                                NUM_W_IN_REG,
                                umma_pipeline_1,
                                umma_cons_state_1,
                                result_arr,
                                kv_pos,
                                out_row_off,
                                logits_stride0,
                                mLogits_flat,
                            )
                            umma_cons_state_1.advance()

                            if cutlass.const_expr(self.n_passes == 2):
                                umma_pipeline_1.consumer_wait(umma_cons_state_1)
                                tCtAcc_c1b = tCtAcc_base_1[
                                    (None, None, None, umma_cons_state_1.index)
                                ]
                                tAcc_c1b_epi = cute.flat_divide(
                                    tCtAcc_c1b[((None, None), 0, 0)], epi_sub_mn
                                )
                                tTR_1b = thr_copy_ref_1.partition_S(tAcc_c1b_epi)
                                cute.copy(
                                    tiled_copy_ref_1, tTR_1b[(None, None, None, 0, 0)], tTR_rAcc
                                )
                                cute.arch.fence_view_async_tmem_load()
                                self._epi_subpass(
                                    1,
                                    tTR_1b,
                                    tiled_copy_ref_1,
                                    tTR_rAcc,
                                    w_cache,
                                    sW,
                                    q_stage_local,
                                    NUM_W_IN_REG,
                                    umma_pipeline_1,
                                    umma_cons_state_1,
                                    result_arr,
                                    kv_pos,
                                    out_row_off,
                                    logits_stride0,
                                    mLogits_flat,
                                )
                                umma_cons_state_1.advance()

                            kv_idx = kv_idx + NUM_MATH_WG
                            kv_go = (kv_idx < num_kv) & (
                                (q_idx != end_q_idx) | (kv_idx != end_kv_idx)
                            )

                        if kv_idx >= num_kv:
                            next_q_idx = q_idx + 1
                            next_kv_idx = 0
                            if next_q_idx < batch_size:
                                next_num_kv = (
                                    mContextLens[next_q_idx] + block_kv_val - 1
                                ) // block_kv_val
                        else:
                            next_q_idx = q_idx
                            next_kv_idx = kv_idx
                        has_work = (next_q_idx != end_q_idx) | (next_kv_idx != end_kv_idx)

                    if q_idx < batch_size:
                        q_pipeline.consumer_release(q_cons_state)
                        q_cons_state.advance()

                cute.arch.fence_view_async_tmem_load()
                tmem_dealloc_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr, num_tmem_alloc_cols_total)

                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_launch_dependents()

            else:
                cute.arch.warpgroup_reg_dealloc(24)

    K31FP4MQALogitsKernel.kernel.set_name_prefix(
        K31FP4MQALogitsKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    # =========================================================================
    # Kernel 2: 0-spill short-row exact Top-K (max_seq_len <= top_k)
    # =========================================================================

    class K31ShortRowTopKKernel:
        """Exact short-row Top-K emitter (``vis <= top_k``) with optional fused KV-pool remap."""

        def __init__(
            self,
            top_k: int = 2048,
            next_n: int = 8,
            remap: bool = False,
            early_release: bool = False,
            pdl: bool = True,
        ):
            assert top_k in SUPPORTED_SHORT_ROW_TOPKS
            assert next_n >= 1
            self.top_k = top_k
            self.next_n = next_n
            self.threads = _SHORT_ROW_THREADS
            self.items = top_k // _SHORT_ROW_THREADS
            self.remap = bool(remap)
            self.early_release = bool(early_release and remap)
            self.pdl = bool(pdl)

        @cute.jit
        def __call__(
            self,
            kv_lens: cute.Tensor,
            out: cute.Tensor,
            block_table: cute.Tensor,
            num_rows: Int32,
            max_seq_len: Int32,
            block_size: Int32,
            stride_factor: Int32,
            layer_term: Int32,
            max_blocks: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                kv_lens,
                out,
                block_table,
                max_seq_len,
                block_size,
                stride_factor,
                layer_term,
                max_blocks,
            ).launch(
                grid=(num_rows, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.pdl,
                min_blocks_per_mp=1,
            )

        @cute.kernel
        def kernel(
            self,
            mKvLens: cute.Tensor,
            mOut: cute.Tensor,
            mBlockTable: cute.Tensor,
            max_seq_len: Int32,
            block_size: Int32,
            stride_factor: Int32,
            layer_term: Int32,
            max_blocks: Int32,
        ):
            next_n: cutlass.Constexpr = self.next_n
            items: cutlass.Constexpr = self.items
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()

            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                if const_expr(self.early_release):
                    cute.arch.griddepcontrol_launch_dependents()

            req = row // Int32(next_n)
            off = row - req * Int32(next_n)
            kv_len = mKvLens[req]
            vis = kv_len - Int32(next_n) + off + Int32(1)
            if vis < Int32(0):
                vis = Int32(0)
            if vis > max_seq_len:
                vis = max_seq_len

            out_stride = Int64(mOut.layout.stride[0])
            row_out = Int64(mOut.iterator.toint()) + Int64(row) * out_stride * Int64(4)
            bt_base = Int64(0)
            if const_expr(self.remap):
                bt_base = Int64(mBlockTable.iterator.toint())

            for item in cutlass.range_constexpr(items):
                idx = tidx + Int32(item * _SHORT_ROW_THREADS)
                val = Int32(-1)
                if idx < vis:
                    if const_expr(self.remap):
                        val = _paged_pool_index(
                            idx, bt_base, req, block_size, max_blocks, stride_factor, layer_term
                        )
                    else:
                        val = idx
                _st_global_s32(row_out + Int64(idx) * Int64(4), val)

            if const_expr(self.pdl and not self.early_release):
                cute.arch.griddepcontrol_launch_dependents()

    K31ShortRowTopKKernel.kernel.set_name_prefix(
        K31ShortRowTopKKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


def _get_num_sms(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def is_short_row_topk_compiled(
    top_k: int, next_n: int, remap: bool, early_release: bool, pdl: bool
) -> bool:
    key = (top_k, next_n, bool(remap), bool(early_release and remap), bool(pdl))
    return key in _SHORT_ROW_KERNEL_CACHE


def _get_compiled_fp4_1pass(
    phys_block_kv: int,
    num_heads: int,
    head_dim: int,
    next_n: int,
    num_sms: int,
    pdl: bool,
):
    key = (phys_block_kv, num_heads, head_dim, next_n, num_sms, bool(pdl))
    compiled = _FP4_KERNEL_CACHE.get(key)
    if compiled is not None:
        return compiled
    with _CACHE_LOCK:
        compiled = _FP4_KERNEL_CACHE.get(key)
        if compiled is not None:
            return compiled
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "K31FP4MQALogitsKernel not compiled for this shape; warm up before capture"
            )
        kernel = K31FP4MQALogitsKernel(
            block_kv=COMPUTE_BLOCK_KV,
            phys_block_kv=phys_block_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            next_n=next_n,
            num_sms=num_sms,
            pdl=pdl,
        )
        half_d = head_dim // 2
        block_bytes = phys_block_kv * (half_d + 4)
        sym_pages = cute.sym_int()
        sym_b_l = cute.sym_int()
        sym_batch = cute.sym_int()
        sym_max_ctx = cute.sym_int()
        sym_max_blks = cute.sym_int()
        sym_ctas = cute.sym_int()

        kv_fake = cute.runtime.make_fake_tensor(
            cutlass.Uint8, (sym_pages, block_bytes), stride=(cute.sym_int64(), 1)
        )
        q_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, (kernel.N_sub, half_d, sym_b_l), stride_order=(1, 0, 2)
        )
        sf_q_fake = cute.runtime.make_fake_compact_tensor(
            Int32, (kernel.N, sym_batch), stride_order=(0, 1)
        )
        w_fake = cute.runtime.make_fake_compact_tensor(
            Float32, (kernel.N, sym_batch), stride_order=(0, 1)
        )
        logits_fake = cute.runtime.make_fake_tensor(
            Float32, (cute.sym_int(), sym_max_ctx), stride=(cute.sym_int64(), 1)
        )
        bt_fake = cute.runtime.make_fake_compact_tensor(
            Int32, (sym_batch, sym_max_blks), stride_order=(1, 0)
        )
        cl_fake = cute.runtime.make_fake_compact_tensor(Int32, (sym_batch,), stride_order=(0,))
        sm_fake = cute.runtime.make_fake_compact_tensor(Int32, (sym_ctas, 2), stride_order=(1, 0))
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(
            kernel,
            kv_fake,
            q_fake,
            sf_q_fake,
            w_fake,
            logits_fake,
            bt_fake,
            cl_fake,
            sm_fake,
            Int32(1),
            Int32(1),
            fake_stream,
            options="--enable-tvm-ffi",
        )
        _FP4_KERNEL_CACHE[key] = compiled
        return compiled


def _get_compiled_short_row_topk(
    top_k: int, next_n: int, remap: bool, early_release: bool, pdl: bool
):
    key = (top_k, next_n, bool(remap), bool(early_release and remap), bool(pdl))
    compiled = _SHORT_ROW_KERNEL_CACHE.get(key)
    if compiled is not None:
        return compiled
    with _CACHE_LOCK:
        compiled = _SHORT_ROW_KERNEL_CACHE.get(key)
        if compiled is not None:
            return compiled
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "K31ShortRowTopKKernel not compiled for this shape; warm up before capture"
            )
        kernel = K31ShortRowTopKKernel(
            top_k=top_k, next_n=next_n, remap=remap, early_release=early_release, pdl=pdl
        )
        sym_rows = cute.sym_int()
        kv_fake = cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), stride_order=(0,))
        out_fake = cute.runtime.make_fake_tensor(
            Int32, (sym_rows, top_k), stride=(cute.sym_int64(), 1)
        )
        bt_fake = cute.runtime.make_fake_compact_tensor(
            Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0)
        )
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compiled = cute.compile(
            kernel,
            kv_fake,
            out_fake,
            bt_fake,
            Int32(1),
            Int32(1),
            Int32(64),
            Int32(1),
            Int32(0),
            Int32(1),
            fake_stream,
            options="--enable-tvm-ffi",
        )
        _SHORT_ROW_KERNEL_CACHE[key] = compiled
        return compiled


def k31_fp4_paged_mqa_logits_into(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    logits_out: Optional[torch.Tensor] = None,
    *,
    pdl: bool = True,
) -> torch.Tensor:
    """Run K3.1 1-pass MXFP4 paged MQA logits (``next_n in 1..8``) on SM100/SM103."""
    batch, next_n, num_heads, half_d = q.shape
    head_dim = half_d * 2
    num_pages, phys_block_kv = kv_cache.shape[0], kv_cache.shape[1]
    num_sms = _get_num_sms(q.device)
    aligned_ctx = logits_aligned_width(max_context_len)
    rows = batch * next_n
    n_total = next_n * num_heads
    n_passes = 1 if n_total <= 224 else 2
    n_sub = n_total // n_passes

    reserve = torch.cuda.is_current_stream_capturing()
    if logits_out is None:
        logits_full = get_memory_buffers().get_buffer(
            [rows, aligned_ctx],
            torch.float32,
            buffer_name="cute_dsl_mqa_logits",
            reserve_buffer=reserve,
        )
        logits_out = logits_full[:, :max_context_len]

    q_u8 = q.view(torch.uint8)
    q_3d = q_u8.reshape(-1).as_strided(
        (n_sub, half_d, batch * n_passes), (half_d, 1, n_sub * half_d)
    )
    sf_q_2d = sf_q.reshape(-1).as_strided((n_total, batch), (1, n_total))
    w_2d = weights.reshape(-1).as_strided((n_total, batch), (1, n_total))
    kv_flat = kv_cache.reshape(num_pages, -1)

    compiled = _get_compiled_fp4_1pass(phys_block_kv, num_heads, head_dim, next_n, num_sms, pdl)
    compiled(
        kv_flat,
        q_3d,
        sf_q_2d,
        w_2d,
        logits_out,
        block_table,
        context_lens,
        schedule_meta,
        num_pages,
        batch,
    )
    return logits_out


def k31_short_row_topk(
    kv_lens: torch.Tensor,
    out_indices: torch.Tensor,
    next_n: int,
    max_seq_len: int,
    *,
    remap: Optional[Tuple[torch.Tensor, int, int, int]] = None,
    pdl: bool = True,
) -> bool:
    """Emit exact ascending short-row Top-K (``max_seq_len <= top_k``) with optional pool remap."""
    num_rows, top_k = out_indices.shape
    if num_rows == 0:
        return True
    if not supports_short_row_topk(num_rows, next_n, top_k, max_seq_len):
        return False
    use_remap = remap is not None
    early_rel = _EARLY_RELEASE and use_remap
    if torch.cuda.is_current_stream_capturing() and not is_short_row_topk_compiled(
        top_k, next_n, use_remap, early_rel, pdl
    ):
        return False

    if use_remap:
        block_table, block_size, stride_factor, layer_offset = remap
        layer_term = int(layer_offset) * int(block_size)
        max_blocks = int(block_table.shape[1])
    else:
        block_table = out_indices
        block_size = 64
        stride_factor = 1
        layer_term = 0
        max_blocks = 1

    compiled = _get_compiled_short_row_topk(top_k, next_n, use_remap, early_rel, pdl)
    compiled(
        kv_lens,
        out_indices,
        block_table,
        num_rows,
        int(max_seq_len),
        int(block_size),
        int(stride_factor),
        int(layer_term),
        int(max_blocks),
    )
    return True
