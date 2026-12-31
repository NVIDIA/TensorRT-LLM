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

"""Clean-room SM100 Stage-1 GVR V2 P3 Shared-K 7Q x 32 (N=224) Streaming Filter.

Consumes the certified Higham depth-18 FP16 upper-bound weights and TSH-floor
threshold produced by GvrV2SelfSampleAndLadder, streams all visible keys once
via TMA + tcgen05 MXFP4 UMMA (2-stage TMEM ring, 8-stage KV pipeline), and
emits compact 32-bit (raw12 << 20 | key_id) candidates via L2 evict-first stores.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float4E2M1FN, Float8E8M0FNU
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineTmaAsync,
    PipelineTmaUmma,
    PipelineUmmaAsync,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .primitives import (
    BANK_HEADER,
    FixedStage,
    get_lt_mask,
    ldtm_x32,
    subset_barrier,
    tmem_fence_after,
    tmem_release,
    utccp_smem_warp_transpose,
)


@dsl_user_op
def _fp16_sum_geu_emit_raw12(
    c0,
    tau_u,
    end_q,
    col_base,
    col_off: int,
    check_end: bool,
    lt_mask,
    bank_addr: cutlass.Int64,
    cursor,
    span,
    *,
    loc=None,
    ip=None,
):
    """Certified FP16 single-chain finish + geu ballot + raw12 evict-first private-bank emit."""
    args = [
        cutlass.Uint32(c0).ir_value(loc=loc, ip=ip),
        cutlass.Uint32(tau_u).ir_value(loc=loc, ip=ip),
        cutlass.Int32(col_base).ir_value(loc=loc, ip=ip),
        cutlass.Uint32(lt_mask).ir_value(loc=loc, ip=ip),
        cutlass.Int64(bank_addr).ir_value(loc=loc, ip=ip),
        cutlass.Int32(cursor).ir_value(loc=loc, ip=ip),
        cutlass.Int32(span).ir_value(loc=loc, ip=ip),
    ]
    col_line = f"add.s32 col, $3, {col_off};" if col_off else "mov.s32 col, $3;"
    lines = [
        "{",
        ".reg .b32 mask,off,cnt,col,t,m12;",
        ".reg .b16 h0,h1,tot,th;",
        ".reg .pred p,p_any,p_st;",
        ".reg .b64 addr;",
        "mov.b32 {h0, h1}, $1;",
        "add.rn.f16 tot, h0, h1;",
        "cvt.u16.u32 th, $2;",
        "setp.geu.f16 p, tot, th;",
    ]
    if check_end:
        args.append(cutlass.Int32(end_q).ir_value(loc=loc, ip=ip))
        lines.append(col_line)
        lines.append("setp.lt.and.s32 p, col, $8, p;")
    lines.extend(
        [
            "vote.sync.any.pred p_any, p, 0xffffffff;",
            "mov.b32 $0, $6;",
            "@!p_any bra.uni no_hits;",
            "vote.sync.ballot.b32 mask, p, 0xffffffff;",
        ]
    )
    if not check_end:
        lines.append(col_line)
    lines.extend(
        [
            "cvt.u32.u16 t, tot;",
            "shl.b32 t, t, 16;",
            "mov.b32 m12, 0xfff00000;",
            "lop3.b32 col, col, t, m12, 0xf8;",
            "and.b32 off, $4, mask;",
            "popc.b32 off, off;",
            "popc.b32 cnt, mask;",
            "add.u32 off, off, $6;",
            "add.u32 $0, $6, cnt;",
            "setp.lt.and.u32 p_st, off, $7, p;",
            "mad.wide.u32 addr, off, 4, $5;",
            "@p_st st.global.cs.s32 [addr], col;",
            "no_hits:",
            "}",
        ]
    )
    cons = "=&r,r,r,r,r,l,r,r,r,~{memory}" if check_end else "=&r,r,r,r,r,l,r,r,~{memory}"
    r = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        args,
        "\n".join(lines),
        cons,
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(r)


@dsl_user_op
def _fp16_fused_1chain_asm(
    f0,
    f1,
    f2,
    f3,
    f4,
    f5,
    f6,
    f7,
    f8,
    f9,
    f10,
    f11,
    f12,
    f13,
    f14,
    f15,
    f16,
    f17,
    f18,
    f19,
    f20,
    f21,
    f22,
    f23,
    f24,
    f25,
    f26,
    f27,
    f28,
    f29,
    f30,
    f31,
    w0,
    w1,
    w2,
    w3,
    w4,
    w5,
    w6,
    w7,
    w8,
    w9,
    w10,
    w11,
    w12,
    w13,
    w14,
    w15,
    *,
    loc=None,
    ip=None,
):
    """Strictly interleaved F2FP.RELU + single-chain HFMA2 over 32 heads (16 pairs)."""
    fs = [
        cutlass.Float32(x).ir_value(loc=loc, ip=ip)
        for x in (
            f0,
            f1,
            f2,
            f3,
            f4,
            f5,
            f6,
            f7,
            f8,
            f9,
            f10,
            f11,
            f12,
            f13,
            f14,
            f15,
            f16,
            f17,
            f18,
            f19,
            f20,
            f21,
            f22,
            f23,
            f24,
            f25,
            f26,
            f27,
            f28,
            f29,
            f30,
            f31,
        )
    ]
    ws = [
        cutlass.Uint32(x).ir_value(loc=loc, ip=ip)
        for x in (
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
            w14,
            w15,
        )
    ]
    lines = [
        "{",
        ".reg .b32 h0, h1, c;",
        "cvt.rn.relu.f16x2.f32 h0, $2, $1;",
        "cvt.rn.relu.f16x2.f32 h1, $4, $3;",
        "mul.rn.f16x2 c, h0, $33;",
    ]
    for i in range(1, 15):
        lo = 2 * (i + 1) + 1
        hi = lo + 1
        prev_h = "h1" if (i & 1) else "h0"
        next_h = "h0" if (i & 1) else "h1"
        lines.append(f"cvt.rn.relu.f16x2.f32 {next_h}, ${hi}, ${lo};")
        lines.append(f"fma.rn.f16x2 c, {prev_h}, ${33 + i}, c;")
    lines.append("fma.rn.f16x2 $0, h1, $48, c;")
    lines.append("}")
    cons = "=r," + ",".join(["f"] * 32 + ["r"] * 16)
    r = llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        fs + ws,
        "\n".join(lines),
        cons,
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return cutlass.Uint32(r)


def _fp16_pipelined_1chain(f, ws):
    """Software-pipelined F2FP.RELU + single-chain HFMA2 over 32 heads (16 pairs)."""
    return _fp16_fused_1chain_asm(*f, *ws)


class GvrV2FusedStream7Q:
    """Clean-room SM100 Stage-1 7Q x 32 (N=224) single-pass shared-K streaming filter."""

    def __init__(self, num_sms: int, row_words: int, kv_splits: int = 1) -> None:
        self.num_sms = num_sms
        self.row_words = row_words
        self.kv_splits = kv_splits
        self.num_banks = 4 * kv_splits
        self.q_per_cta = 7
        self.N = 224
        self.mma_tiler_mn = (128, 224)
        self.mma_tiler = (128, 224, 128)
        self.kv_stages = 8
        self.q_stages = 2
        self.umma_stages = 2
        self.num_math_warps = 28
        self.num_math_threads = 896
        self.tma_warp_id = 28
        self.mma_warp_id = 29
        self.threads_per_cta = 1024
        self.sfq_cols = 256
        self.w_stride = 128
        self.sfb_cols = 8

    @cute.jit
    def __call__(
        self,
        kv_u8: cute.Tensor,  # [num_k, 64] uint8 (exact unpadded K; TMA zero-fills OOB!)
        kv_sf_utccp: cute.Tensor,  # Stage-zero transposed int32 scales, padded to 128 keys
        q_u8: cute.Tensor,  # [num_q * 32, 64] uint8 (exact unpadded Q; TMA zero-fills OOB!)
        qs_i32: cute.Tensor,  # [num_q * 32] int32 (exact unpadded QS; TMA zero-fills OOB!)
        w_f32: cute.Tensor,  # [128, num_q_blocks] float32 (recast of w_meta)
        mBanks: cute.Tensor,  # [padded_rows, row_words] int32
        mQMaxEnd: cute.Tensor,  # [num_q_blocks] int32
        num_q: cutlass.Int32,
        num_k: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        num_kv_blocks = (num_k + 127) // 128
        num_q_blocks = (num_q + 6) // 7
        grid_z = cutlass.min(num_q_blocks * self.kv_splits, cutlass.Int32(self.num_sms))
        kv_fp4 = cute.recast_tensor(kv_u8, Float4E2M1FN)
        q_fp4 = cute.recast_tensor(q_u8, Float4E2M1FN)
        a_tensor = cute.make_tensor(
            kv_fp4.iterator,
            cute.make_layout((num_k, 128), stride=(128, 1)),
        )
        sf_kv_tensor = cute.make_tensor(
            kv_sf_utccp.iterator, cute.make_layout((num_kv_blocks * 128,), stride=(1,))
        )
        b_tensor = cute.make_tensor(
            q_fp4.iterator,
            cute.make_layout((num_q * 32, 128, 1), stride=(128, 1, 0)),
        )
        sf_q_tensor = cute.make_tensor(
            qs_i32.iterator, cute.make_layout((num_q * 32,), stride=(1,))
        )
        w_tensor = cute.make_tensor(
            w_f32.iterator,
            cute.make_layout((self.w_stride, num_q_blocks), stride=(1, self.w_stride)),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN,
            Float4E2M1FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float8E8M0FNU,
            32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler_mn,
        )
        cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        a_smem = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, Float4E2M1FN, self.kv_stages
        )
        b_smem = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, Float4E2M1FN, self.q_stages
        )
        a_tma_smem = sm100_utils.make_smem_layout(
            cute.nvgpu.OperandMajorMode.K, (128, 128), Float4E2M1FN, self.kv_stages
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_a, tma_ta = cpasync.make_tiled_tma_atom(
            tma_op, a_tensor, cute.slice_(a_tma_smem, (None, None, 0)), (128, 128)
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        b_smem_0 = cute.slice_(b_smem, (None, None, None, 0))
        tma_b, tma_tb = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b_tensor, b_smem_0, self.mma_tiler, tiled_mma, cl.shape
        )
        tma_sfkv, tma_tsfkv = cpasync.make_tiled_tma_atom(
            tma_op, sf_kv_tensor, cute.make_layout((128,)), (128,)
        )
        tma_sfq, tma_tsfq = cpasync.make_tiled_tma_atom(
            tma_op, sf_q_tensor, cute.make_layout((224,)), (224,)
        )
        tma_w, tma_tw = cpasync.make_tiled_tma_atom(
            tma_op, w_tensor, cute.make_layout((self.w_stride,)), (self.w_stride,)
        )

        sfa_c = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, 32, 1)
        sfb_c = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, 32, 1)
        tsfa_r3 = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, cute.slice_(sfa_c, (None, None, None, 0))
        )
        tsfb_r3 = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, cute.slice_(sfb_c, (None, None, None, 0))
        )
        tsfa_l = cute.append(tsfa_r3, cute.make_layout(1, stride=0))
        tsfb_l = cute.append(tsfb_r3, cute.make_layout(1, stride=0))
        sf_k_step = cute.size(tsfa_r3, mode=[2]) // 2
        copy_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float8E8M0FNU)
        kv_bytes = 128 * 64 + 128 * 4
        q_bytes = cute.size_in_bytes(Float4E2M1FN, b_smem_0) + 224 * 4 + self.w_stride * 4

        @cute.struct
        class SS:
            kv_mbar: cute.struct.MemRange[cutlass.Int64, self.kv_stages * 2]
            q_mbar: cute.struct.MemRange[cutlass.Int64, self.q_stages * 2]
            umma_mbar: cute.struct.MemRange[cutlass.Int64, self.umma_stages * 2]
            tmem_holding_buf: cutlass.Int32

        self.kernel(
            tiled_mma,
            tma_a,
            tma_ta,
            tma_b,
            tma_tb,
            tma_sfkv,
            tma_tsfkv,
            tma_sfq,
            tma_tsfq,
            tma_w,
            tma_tw,
            mBanks,
            mQMaxEnd,
            num_q,
            num_kv_blocks,
            num_q_blocks,
            cl,
            a_smem,
            a_tma_smem,
            b_smem,
            tsfa_l,
            tsfb_l,
            sfa_c,
            sfb_c,
            copy_s2t,
            sf_k_step,
            kv_bytes,
            q_bytes,
            SS,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.jit
    def _wave_task(self, wave, bidz, grid_z, total_tasks):
        base = wave * grid_z
        rem = total_tasks - base
        if rem > grid_z:
            rem = grid_z
        off = bidz if (wave & 1) == 0 else (rem - 1 - bidz)
        return base + off

    @cute.jit
    def _task_info(self, task_id, mQMaxEnd, num_kv_blocks):
        qb = task_id // self.kv_splits
        sp = (task_id + qb) % self.kv_splits
        max_end = mQMaxEnd[qb]
        kv_blks = (max_end + 127) // 128
        if kv_blks > num_kv_blocks:
            kv_blks = num_kv_blocks
        padded_end = ((kv_blks + 7) // 8) * 8
        return sp, qb, padded_end

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_sfkv: cute.CopyAtom,
        mSFKV: cute.Tensor,
        tma_sfq: cute.CopyAtom,
        mSFQ: cute.Tensor,
        tma_w: cute.CopyAtom,
        mW: cute.Tensor,
        mBanks: cute.Tensor,
        mQMaxEnd: cute.Tensor,
        num_q: cutlass.Int32,
        num_kv_blocks: cutlass.Int32,
        num_q_blocks: cutlass.Int32,
        cl: cute.Layout,
        a_smem: cute.ComposedLayout,
        a_tma_smem: cute.ComposedLayout,
        b_smem: cute.ComposedLayout,
        tsfa_l: cute.Layout,
        tsfb_l: cute.Layout,
        sfa_c: cute.Layout,
        sfb_c: cute.Layout,
        copy_s2t: cute.CopyAtom,
        sf_k_step: cutlass.Constexpr[int],
        kv_bytes: cutlass.Constexpr[int],
        q_bytes: cutlass.Constexpr[int],
        SS: cutlass.Constexpr,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()

        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        wg_idx = cute.arch.make_warp_uniform(tidx // 128)
        _, _, bidz = cute.arch.block_idx()
        _, _, grid_z = cute.arch.grid_dim()
        is_tma = warp_idx == self.tma_warp_id
        is_mma = warp_idx == self.mma_warp_id
        is_math = tidx < self.num_math_threads

        smem = utils.SmemAllocator()
        storage = smem.allocate(SS)
        sKV = smem.allocate_tensor(Float4E2M1FN, a_smem.outer, 128, swizzle=a_smem.inner)
        sQ = smem.allocate_tensor(Float4E2M1FN, b_smem.outer, 128, swizzle=b_smem.inner)
        sSF_KV = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128, self.kv_stages)), 128)
        sSF_Q = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((self.sfq_cols, self.q_stages)), 128
        )
        sW = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((self.w_stride, self.q_stages)), 128
        )

        kv_pipe = PipelineTmaUmma.create(
            barrier_storage=storage.kv_mbar.data_ptr(),
            num_stages=self.kv_stages,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread),
            tx_count=kv_bytes,
            cta_layout_vmnk=cl,
        )
        q_pipe = PipelineTmaAsync.create(
            barrier_storage=storage.q_mbar.data_ptr(),
            num_stages=self.q_stages,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, self.num_math_warps + 1),
            tx_count=q_bytes,
            cta_layout_vmnk=cl,
        )
        umma_pipe = PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar.data_ptr(),
            num_stages=self.umma_stages,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, self.num_math_warps),
            cta_layout_vmnk=cl,
        )
        tmem_bar = cutlass.pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_math_threads + 32
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
            is_two_cta=False,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        thr_mma = tiled_mma.get_slice(0)
        gA = cute.local_tile(mA, (128, 128), coord=(None, 0))
        sKV_tma = cute.make_tensor(sKV.iterator, cute.group_modes(a_tma_smem.outer, 0, 2))
        tAsA, tAgA = cpasync.tma_partition(
            tma_a, 0, cute.make_layout(1), sKV_tma, cute.group_modes(gA, 0, 2)
        )
        gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, 0, 0))
        tCgB = thr_mma.partition_B(gB)
        tBsB, tBgB = cpasync.tma_partition(
            tma_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(tCgB, 0, 3)
        )
        gSF_KV = cute.local_tile(mSFKV, (128,), coord=(None,))
        tSsSF, tSgSF = cpasync.tma_partition(tma_sfkv, 0, cute.make_layout(1), sSF_KV, gSF_KV)
        gSF_Q = cute.local_tile(mSFQ, (224,), coord=(None,))
        sSF_Q_224 = cute.make_tensor(
            sSF_Q.iterator, cute.make_layout((224, self.q_stages), stride=(1, self.sfq_cols))
        )
        tSFQ_s, tSFQ_g = cpasync.tma_partition(
            tma_sfq,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sSF_Q_224, 0, 1),
            cute.group_modes(gSF_Q, 0, 1),
        )
        tW_s, tW_g = cpasync.tma_partition(
            tma_w,
            0,
            cute.make_layout((1,)),
            cute.group_modes(sW, 0, 1),
            cute.group_modes(mW, 0, 1),
        )

        tCrA = tiled_mma.make_fragment_A(sKV)
        tCrB = tiled_mma.make_fragment_B(sQ)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.umma_stages))
        q_prod = make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.q_stages)
        q_cons = make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.q_stages)
        pipeline_init_wait(cluster_shape_mn=(1, 1))

        total_tasks = num_q_blocks * self.kv_splits
        chunk_stride = self.kv_splits * 8
        wave = cutlass.Int32(0)

        if is_tma:
            kv_ph = cutlass.Int32(1)
            tAsA_s = tuple(tAsA[(None, s)] for s in range(self.kv_stages))
            tSsSF_s = tuple(tSsSF[(None, s)] for s in range(self.kv_stages))
            last_blk = num_kv_blocks - 1
            while (wave * grid_z + bidz) < total_tasks:
                task_id = self._wave_task(wave, bidz, grid_z, total_tasks)
                sp, qb, padded_end = self._task_info(task_id, mQMaxEnd, num_kv_blocks)
                q_pipe.producer_acquire(q_prod)
                q_bar = q_pipe.producer_get_barrier(q_prod)
                qs = q_prod.index
                cute.copy(tma_b, tBgB[(None, qb)], tBsB[(None, qs)], tma_bar_ptr=q_bar)
                cute.copy(tma_sfq, tSFQ_g[(None, qb)], tSFQ_s[(None, qs)], tma_bar_ptr=q_bar)
                cute.copy(tma_w, tW_g[(None, qb)], tW_s[(None, qs)], tma_bar_ptr=q_bar)
                q_prod.advance()

                kv_base = sp * 8
                while kv_base < padded_end:
                    for _u in cutlass.range_constexpr(8):
                        st = FixedStage(_u, kv_ph)
                        kv_pipe.producer_acquire(st)
                        k_bar = kv_pipe.producer_get_barrier(st)
                        kb = kv_base + _u
                        if kb > last_blk:
                            kb = last_blk
                        cute.copy(tma_a, tAgA[(None, kb)], tAsA_s[_u], tma_bar_ptr=k_bar)
                        cute.copy(tma_sfkv, tSgSF[(None, kb)], tSsSF_s[_u], tma_bar_ptr=k_bar)
                    kv_ph = kv_ph ^ 1
                    kv_base = kv_base + chunk_stride
                wave = wave + 1

        elif is_mma:
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCtAcc_s = tuple(tCtAcc_base[(None, None, None, s)] for s in range(self.umma_stages))
            sfa_base = self.umma_stages * self.N
            sfb_base = sfa_base + 8
            sSF_KV_u8 = cute.recast_tensor(sSF_KV, Float8E8M0FNU)
            sSF_Q_u8 = cute.recast_tensor(sSF_Q, Float8E8M0FNU)

            tCtSFA_k0, tCtSFA_k1, s2t_cp, s2t_dst = [], [], [], []
            for s in cutlass.range_constexpr(2):
                tSFA = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + sfa_base + s * 4, dtype=Float8E8M0FNU), tsfa_l
                )
                tCtSFA_k0.append(cute.slice_(tSFA, (None, None, 0, None)).iterator)
                tCtSFA_k1.append(cute.slice_(tSFA, (None, None, sf_k_step, None)).iterator)
                tC = cute.filter_zeros(tSFA)
                cp = tcgen05.make_s2t_copy(copy_s2t, tC)
                s2t_cp.append(cp)
                s2t_dst.append(cp.get_slice(0).partition_D(tC))
            tCtSFA_k0, tCtSFA_k1 = tuple(tCtSFA_k0), tuple(tCtSFA_k1)
            s2t_cp, s2t_dst = tuple(s2t_cp), tuple(s2t_dst)
            s2t_src = tuple(
                tcgen05.get_s2t_smem_desc_tensor(
                    s2t_cp[ks & 1],
                    s2t_cp[ks & 1]
                    .get_slice(0)
                    .partition_S(
                        cute.filter_zeros(
                            cute.make_tensor(
                                sSF_KV_u8.iterator + ks * sSF_KV_u8.layout.stride[1], sfa_c
                            )
                        )
                    ),
                )
                for ks in range(8)
            )
            tCrA_k0 = tuple(tCrA[None, None, 0, s] for s in range(8))
            tCrA_k1 = tuple(tCrA[None, None, 1, s] for s in range(8))
            kv_ph = cutlass.Int32(0)
            q_empty_base = storage.q_mbar.data_ptr() + 2
            lane = cute.arch.lane_idx()

            while (wave * grid_z + bidz) < total_tasks:
                task_id = self._wave_task(wave, bidz, grid_z, total_tasks)
                sp, qb, padded_end = self._task_info(task_id, mQMaxEnd, num_kv_blocks)
                q_pipe.consumer_wait(q_cons)
                qs = q_cons.index
                kv_base = sp * 8
                if kv_base < padded_end:
                    sSF_Q[(224 + lane, qs)] = cutlass.Int32(0)
                    q_off = qs * sSF_Q.layout.stride[1]
                    utccp_smem_warp_transpose(sSF_Q.iterator + q_off)
                    utccp_smem_warp_transpose(sSF_Q.iterator + q_off + 128)
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp(-1)
                    tCtSFB = cute.make_tensor(
                        cute.recast_ptr(
                            tmem_ptr + sfb_base + qs * self.sfb_cols, dtype=Float8E8M0FNU
                        ),
                        tsfb_l,
                    )
                    sSF_Q_c = cute.make_tensor(
                        sSF_Q_u8.iterator + qs * sSF_Q_u8.layout.stride[1], sfb_c
                    )
                    cp_b = tcgen05.make_s2t_copy(copy_s2t, cute.filter_zeros(tCtSFB))
                    th_b = cp_b.get_slice(0)
                    cute.copy(
                        cp_b,
                        tcgen05.get_s2t_smem_desc_tensor(
                            cp_b, th_b.partition_S(cute.filter_zeros(sSF_Q_c))
                        ),
                        th_b.partition_D(cute.filter_zeros(tCtSFB)),
                    )
                    tCtSFB_k0 = cute.slice_(tCtSFB, (None, None, 0, None)).iterator
                    tCtSFB_k1 = cute.slice_(tCtSFB, (None, None, sf_k_step, None)).iterator
                    tCrB_k0 = tCrB[None, None, 0, qs]
                    tCrB_k1 = tCrB[None, None, 1, qs]

                    while kv_base < padded_end:
                        for _u in cutlass.range_constexpr(8):
                            um_s = cutlass.const_expr(_u & 1)
                            um_ph = cutlass.Int32(((_u >> 1) & 1) ^ 1)
                            kv_st = FixedStage(_u, kv_ph)
                            um_st = FixedStage(um_s, um_ph)
                            kv_pipe.consumer_wait(kv_st)
                            umma_pipe.producer_acquire(um_st)
                            tmem_fence_after()
                            cute.copy(s2t_cp[um_s], s2t_src[_u], s2t_dst[um_s])
                            tAcc = tCtAcc_s[um_s]
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k0[um_s])
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k0)
                            cute.gemm(tiled_mma, tAcc, tCrA_k0[_u], tCrB_k0, tAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k1[um_s])
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k1)
                            cute.gemm(tiled_mma, tAcc, tCrA_k1[_u], tCrB_k1, tAcc)
                            kv_pipe.consumer_release(kv_st)
                            umma_pipe.producer_commit(um_st)
                        kv_ph = kv_ph ^ 1
                        kv_base = kv_base + chunk_stride

                    with cute.arch.elect_one():
                        tcgen05.commit(q_empty_base + qs)
                else:
                    if lane == 0:
                        cute.arch.mbarrier_arrive(q_empty_base + qs)
                q_cons.advance()
                wave = wave + 1

        elif is_math:
            tmem.allocate(512)
            tmem.relinquish_alloc_permit()
            subset_barrier(barrier_id=1, number_of_threads=self.num_math_threads + 32)
            tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
            tmem_base = cute.arch.make_warp_uniform(cutlass.Uint32(tmem_ptr.toint()))
            row_band = cute.arch.make_warp_uniform((tidx & 127) >> 5)
            lane = cute.arch.lane_idx()
            m_coord = row_band * 32 + lane
            is_lane0 = cutlass.Int32(1) if lane == 0 else cutlass.Int32(0)
            lt_mask = get_lt_mask()
            span_i32 = cutlass.Int32((self.row_words - BANK_HEADER) // self.num_banks)

            tmem_row_off = cute.arch.make_warp_uniform(
                cutlass.Uint32(row_band * 32) << cutlass.Uint32(16)
            )
            addr_0 = cute.arch.make_warp_uniform(
                tmem_base + tmem_row_off + cutlass.Uint32(wg_idx * 32)
            )
            addr_1 = cute.arch.make_warp_uniform(addr_0 + cutlass.Uint32(self.N))
            sW_u32 = cute.recast_tensor(sW, cutlass.Uint32)
            umma_full = storage.umma_mbar.data_ptr()
            umma_empty = storage.umma_mbar.data_ptr() + 2
            base_w = cute.arch.make_warp_uniform(wg_idx * 16)
            tau_word_idx = cute.arch.make_warp_uniform(112 + (wg_idx >> 1))
            tau_shift = cute.arch.make_warp_uniform(cutlass.Uint32((wg_idx & 1) * 16))
            end_word_idx = cute.arch.make_warp_uniform(116 + wg_idx)

            while (wave * grid_z + bidz) < total_tasks:
                task_id = self._wave_task(wave, bidz, grid_z, total_tasks)
                sp, qb, padded_end = self._task_info(task_id, mQMaxEnd, num_kv_blocks)
                q_pipe.consumer_wait(q_cons)
                qs = cute.arch.make_warp_uniform(q_cons.index)

                ws = tuple(cute.arch.make_warp_uniform(sW_u32[(base_w + i, qs)]) for i in range(16))
                tau_pair = cute.arch.make_warp_uniform(sW_u32[(tau_word_idx, qs)])
                tau_u = cute.arch.make_warp_uniform(
                    (tau_pair >> tau_shift) & cutlass.Uint32(0xFFFF)
                )
                end_q = cute.arch.make_warp_uniform(cutlass.Int32(sW_u32[(end_word_idx, qs)]))

                orig = cute.arch.make_warp_uniform(qb * 7 + wg_idx)
                safe_orig = cute.arch.make_warp_uniform(orig if orig < num_q else cutlass.Int32(0))
                bank_id = cute.arch.make_warp_uniform(sp * 4 + row_band)
                bank_ptr = mBanks.iterator + (
                    safe_orig * self.row_words + BANK_HEADER + bank_id * span_i32
                )
                bank_addr = bank_ptr.toint()
                cursor = cutlass.Int32(0)

                interior_end = (end_q // 1024) * 8
                if interior_end > padded_end:
                    interior_end = padded_end
                kv_base = sp * 8

                while kv_base < interior_end:
                    col_base = kv_base * 128 + m_coord
                    for _u in cutlass.range_constexpr(8):
                        st = cutlass.const_expr(_u & 1)
                        ph = cutlass.Int32((_u >> 1) & 1)
                        cute.arch.mbarrier_wait(umma_full + st, ph)
                        tmem_fence_after()
                        a_col = addr_0 if st == 0 else addr_1
                        f = ldtm_x32(a_col)
                        tmem_release(umma_empty + st, is_lane0)
                        c0 = _fp16_pipelined_1chain(f, ws)
                        cursor = _fp16_sum_geu_emit_raw12(
                            c0,
                            tau_u,
                            end_q,
                            col_base,
                            _u * 128,
                            False,
                            lt_mask,
                            bank_addr,
                            cursor,
                            span_i32,
                        )
                    kv_base = kv_base + chunk_stride

                if end_q == 0:
                    # Padded and skipped queries still owe one arrival per warp and slot.
                    while kv_base < padded_end:
                        for _u in cutlass.range_constexpr(8):
                            st = cutlass.const_expr(_u & 1)
                            ph = cutlass.Int32((_u >> 1) & 1)
                            cute.arch.mbarrier_wait(umma_full + st, ph)
                            tmem_fence_after()
                            tmem_release(umma_empty + st, is_lane0)
                        kv_base = kv_base + chunk_stride

                while kv_base < padded_end:
                    col_base = kv_base * 128 + m_coord
                    for _u in cutlass.range_constexpr(8):
                        st = cutlass.const_expr(_u & 1)
                        ph = cutlass.Int32((_u >> 1) & 1)
                        cute.arch.mbarrier_wait(umma_full + st, ph)
                        tmem_fence_after()
                        a_col = addr_0 if st == 0 else addr_1
                        f = ldtm_x32(a_col)
                        tmem_release(umma_empty + st, is_lane0)
                        c0 = _fp16_pipelined_1chain(f, ws)
                        cursor = _fp16_sum_geu_emit_raw12(
                            c0,
                            tau_u,
                            end_q,
                            col_base,
                            _u * 128,
                            True,
                            lt_mask,
                            bank_addr,
                            cursor,
                            span_i32,
                        )
                    kv_base = kv_base + chunk_stride

                if (is_lane0 != 0) & (orig < num_q):
                    mBanks[orig, bank_id] = cursor

                # Finish all lanes' shared metadata reads before TMA reuses the Q slot.
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp(-1)
                q_pipe.consumer_release(q_cons)
                q_cons.advance()
                wave = wave + 1

            subset_barrier(barrier_id=2, number_of_threads=self.num_math_threads)
            tmem.free(tmem_ptr)


GvrV2FusedStream7Q.kernel.set_name_prefix(
    GvrV2FusedStream7Q.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
