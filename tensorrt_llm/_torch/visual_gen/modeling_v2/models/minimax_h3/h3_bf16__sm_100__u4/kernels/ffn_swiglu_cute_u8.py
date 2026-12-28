# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL U8-sharded & R4 tail fused FFN Gate+Up+SwiGLU kernel.

Key design points:
- Zero weight prepacking: reads stock ``[2 * I_DIM, K_DIM]`` (``[gate; up]``) BF16 weights
  through a 4D TMA descriptor ``(2, 2, I_DIM // 2, K_DIM)`` that interleaves
  ``(gate0, gate1, up0, up1)`` directly into SMEM and TMEM.
- Dual-tile 2-CTA tcgen05 CLC persistent schedule: ``(256, 256, 64)`` main tiles plus
  ``(128, 256, 64)`` tail tiles (eliminates wasted padding on Ulysses-8 ``M=4720 = 18*256 + 112``
  and serves as the compact zero-idle-MMA 2-CTA tail kernel for R4 ``split_4cta_u8tail`` on
  Ulysses-4 ``M=9472 = 18*512 + 256`` and unpadded VGX ``M=9474/9475/9478 = 18*512 + 258..262``)
  with 6-warp specialization (TMA+CLC warp, UMMA warp, 4 epilogue warps).
- Single 64-column ``Ld32x32bOp(Repetition.x64)`` TMEM load per 32 outputs, packed PTX
  BF16-rounded SwiGLU epilogue, and 256-bit ``CopyR2GOp`` direct register-to-global stores
  with L2 ``EVICT_FIRST`` output/weight and ``EVICT_LAST`` activation policies.
- Dynamic ``M`` via ``cute.sym_int()`` + ``use_tvm_ffi_env_stream=True`` inside an opaque
  ``torch.library.custom_op("trtllm::minimax_h3_v2_ffn_swiglu_cute_u8_u4")``: zero Dynamo graph
  breaks, CUDA-graph-safe, zero recompiles across all prompt shapes.
"""

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .ffn_swiglu_cute import I_DIM, K_DIM, N_DIM, ffn_swiglu_cute

U8_MIN_ROWS = 1024
U8_MAX_ROWS = 7680
BANDED_THRESHOLD = 5120
TAIL_L2_COLS = 42  # Final 42 N-tiles (~50 MB) use EVICT_NORMAL for immediate down_proj L2 hits

_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.utils import blackwell_helpers as sm100

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:
    BF16 = cutlass.BFloat16
    F32 = cutlass.Float32
    K = K_DIM
    I = I_DIM  # noqa: E741
    KT = 64
    K_BLOCKS = K // KT
    MAIN = (256, 256, KT)
    TAIL = (128, 256, KT)
    FEATURES = 64
    OUT_N = 2 * FEATURES
    N_TILES = I // OUT_N
    SHORT_COLS = 4
    REGULAR_PAIRS = (N_TILES - SHORT_COLS) // 2
    ROW_BAND = 18
    WEIGHT_BOX = (2, 2, FEATURES // 2, KT)
    EPILOGUE_FEATURES = 32
    TMEM_PAGE_COLS = 2 * EPILOGUE_FEATURES
    CLUSTER = (2, 1, 1)
    THREADS = 6 * 32
    # Both TMA warps and eight epilogue warps read the response, as does
    # the leading CTA's MMA warp. The leading TMA warp also issues the query.
    CLC_READERS = (2 * (1 + 4) + 1) * 32
    CLC_STAGES = 2
    CLC_RESPONSE_WORDS = 4
    STAGES = 7
    ACC_STAGES = 2
    ACC_COLS = 256
    MAIN_TX = 2 * (MAIN[0] // 2 + MAIN[1] // 2) * KT * 2
    TAIL_TX = 2 * (TAIL[0] // 2 + TAIL[1] // 2) * KT * 2
    # L2 policies: activations are reread for every column group; the final TAIL_L2_COLS
    # output N-tiles retain EVICT_NORMAL for immediate ffn_down_proj L2 hits.
    EVICT_LAST = 0x14F0000000000000
    EVICT_FIRST = 0x12F0000000000000
    EVICT_NORMAL = 0x1000000000000000

    @cute.jit
    def _decode(
        work: cutlass.Int32,
        main_rows: cutlass.Int32,
        tail_blocks: cutlass.Int32,
        banded: cutlass.Constexpr,
    ):
        if cutlass.const_expr(banded):
            # Revisit a group of roughly 50 MB activation rows for all features
            # while it can still fit in L2 with the weights of a few feature tiles.
            main_items = main_rows * N_TILES
            is_main = work < main_items
            tail_work = work - main_items
            row = 2 * main_rows + tail_work // (N_TILES // 2)
            col0 = 2 * (tail_work % (N_TILES // 2))
            sub_tiles = cutlass.Int32(2)
            if is_main:
                items_per_band = ROW_BAND * N_TILES
                band = work // items_per_band
                within = work % items_per_band
                height = cutlass.min(ROW_BAND, main_rows - band * ROW_BAND)
                row = band * ROW_BAND + within % height
                col0 = within // height
                sub_tiles = cutlass.Int32(1)
        else:
            # A group covers a pair of feature tiles: all 256-row tiles of both, then
            # one item with the two 128-row tail tiles. The last feature tiles follow
            # as single 128-row items, so the work claimed last is small.
            per = 2 * main_rows + tail_blocks
            regular = per * REGULAR_PAIRS
            is_main = cutlass.Boolean(False)
            row = cutlass.Int32(0)
            col0 = cutlass.Int32(0)
            sub_tiles = cutlass.Int32(1)
            if work < regular:
                group = work // per
                slot = work % per
                div = cutlass.max(main_rows, 1)
                if slot < 2 * main_rows:
                    is_main = cutlass.Boolean(True)
                    row = slot % div
                    col0 = 2 * group + slot // div
                else:
                    row = slot
                    col0 = 2 * group
                    sub_tiles = cutlass.Int32(2)
            else:
                short = work - regular
                blocks = 2 * main_rows + tail_blocks
                row = short % blocks
                col0 = 2 * REGULAR_PAIRS + short // blocks
        return is_main, row, col0, sub_tiles

    @dsl_user_op
    def _claimed_work(response: cute.Pointer, *, loc=None, ip=None):
        # Work index of the cluster whose launch was cancelled, or -1 when no
        # launch was left to cancel. The CTA id is only defined after a success.
        return cutlass.Int32(
            llvm.inline_asm(
                T.i32(),
                [response.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .b128 result;
                    .reg .pred cancelled;
                    ld.shared.b128 result, [$1];
                    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 cancelled, result;
                    mov.s32 $0, -1;
                    @cancelled clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 $0, result;
                    @cancelled shr.u32 $0, $0, 1;
                }""",
                "=r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _swiglu_pair(gates: cutlass.Uint64, ups: cutlass.Uint64, *, loc=None, ip=None):
        # Round both projections with packed BF16 conversion. Leave the
        # activation, reciprocal, and product in FP32 until the final conversion.
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [gates.ir_value(loc=loc, ip=ip), ups.ir_value(loc=loc, ip=ip)],
                """{
                    .reg .b32 gb, ub, g0bits, g1bits, u0bits, u1bits;
                    .reg .f32 g0, g1, u0, u1, e0, e1, d0, d1, r0, r1;
                    .reg .b64 g, u, e, d, r, quarter, exponent_scale;
                    mov.b64 { g0, g1 }, $1;
                    mov.b64 { u0, u1 }, $2;
                    cvt.rn.bf16x2.f32 gb, g1, g0;
                    cvt.rn.bf16x2.f32 ub, u1, u0;
                    shl.b32 g0bits, gb, 16;
                    and.b32 g1bits, gb, 0xffff0000;
                    shl.b32 u0bits, ub, 16;
                    and.b32 u1bits, ub, 0xffff0000;
                    mov.b64 g, { g0bits, g1bits };
                    mov.b64 u, { u0bits, u1bits };
                    mov.b64 quarter, 0x3e8000003e800000;
                    mov.b64 exponent_scale, 0xbfb8aa3bbfb8aa3b;
                    mul.rn.f32x2 e, g, exponent_scale;
                    mov.b64 { e0, e1 }, e;
                    ex2.approx.f32 e0, e0;
                    ex2.approx.f32 e1, e1;
                    mov.b64 e, { e0, e1 };
                    fma.rn.f32x2 d, e, quarter, quarter;
                    mov.b64 { d0, d1 }, d;
                    rcp.approx.ftz.f32 r0, d0;
                    rcp.approx.ftz.f32 r1, d1;
                    mov.b64 r, { r0, r1 };
                    mul.rn.f32x2 g, g, quarter;
                    mul.rn.f32x2 g, g, r;
                    mul.rn.f32x2 g, g, u;
                    mov.b64 { g0, g1 }, g;
                    cvt.rn.bf16x2.f32 $0, g1, g0;
                }""",
                "=r,l,l",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.struct
    class _SharedBarriers:
        operand: cute.struct.MemRange[cutlass.Int64, 2 * STAGES]
        acc: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
        dealloc: cutlass.Int64
        tmem_address: cutlass.Int32
        clc: cute.struct.MemRange[cutlass.Int64, 2 * CLC_STAGES]
        clc_response: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, CLC_STAGES * CLC_RESPONSE_WORDS], 16
        ]

    @cute.kernel
    def _swiglu(
        mma_main: cute.TiledMma,
        mma_tail: cute.TiledMma,
        xm_tma: cpasync.TmaInfo,
        xt_tma: cpasync.TmaInfo,
        w_tma: cpasync.TmaInfo,
        y: cute.Tensor,
        w_mma_layout: cute.Layout,
        xt_mma_layout: cute.Layout,
        acc_main_layout: cute.Layout,
        acc_tail_layout: cute.Layout,
        cluster_layout: cute.Layout,
        main_rows: cutlass.Int32,
        tail_blocks: cutlass.Int32,
        banded: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer = block % 2
        first_work = block // 2
        arena = utils.SmemAllocator()
        barriers = arena.allocate(_SharedBarriers)
        sx = arena.allocate_tensor(BF16, xm_tma.smem_layout.outer, 1024, xm_tma.smem_layout.inner)
        w_box = arena.allocate_tensor(BF16, w_tma.smem_layout.outer, 1024, w_tma.smem_layout.inner)
        # Tail tiles use the first 64 rows of every activation stage.
        sx_tail = cute.make_tensor(sx.iterator, xt_mma_layout)
        sw = cute.make_tensor(w_box.iterator, w_mma_layout)
        one_thread = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        operand_prod, operand_cons = pipeline.PipelineTmaUmma.create(
            num_stages=STAGES,
            producer_group=one_thread,
            consumer_group=one_thread,
            tx_count=MAIN_TX,
            barrier_storage=barriers.operand.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=ACC_STAGES,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            barrier_storage=barriers.acc.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            barriers.tmem_address.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(1, THREADS),
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=barriers.dealloc.ptr,
        )
        epi_barrier = pipeline.NamedBarrier(2, 128)
        # Every cluster starts on its own launch index and then claims the work
        # of clusters that have not launched yet (cluster launch control).
        schedule = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=barriers.clc.data_ptr(),
            num_stages=CLC_STAGES,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, CLC_READERS),
            tx_count=4 * CLC_RESPONSE_WORDS,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        )
        responses = cute.recast_ptr(barriers.clc_response.data_ptr(), dtype=cutlass.Int128)
        schedule_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, CLC_STAGES
        )

        pipeline.pipeline_init_arrive(cluster_shape_mn=CLUSTER, is_relaxed=True)
        if warp == 5:
            cpasync.prefetch_descriptor(xm_tma.atom)
            cpasync.prefetch_descriptor(xt_tma.atom)
            cpasync.prefetch_descriptor(w_tma.atom)
        pipeline.pipeline_init_wait(cluster_shape_mn=CLUSTER)
        tmem.allocate(ACC_STAGES * ACC_COLS)
        tmem.wait_for_alloc()
        ptr = tmem.retrieve_ptr(F32)

        if warp == 5:
            main_slice = mma_main.get_slice(peer)
            tail_slice = mma_tail.get_slice(peer)
            gxm = cute.local_tile(xm_tma.tma_tensor, (MAIN[0], KT), (None, None))
            gxt = cute.local_tile(xt_tma.tma_tensor, (TAIL[0], KT), (None, None))
            gw = cute.local_tile(w_tma.tma_tensor, WEIGHT_BOX, (None, None, None, None))
            one_cta = cute.make_layout(1)
            sm_xm, gm_xm = cpasync.tma_partition(
                xm_tma.atom,
                0,
                one_cta,
                cute.group_modes(sx, 0, 3),
                cute.group_modes(main_slice.partition_A(gxm), 0, 3),
            )
            sm_xt, gm_xt = cpasync.tma_partition(
                xt_tma.atom,
                0,
                one_cta,
                cute.group_modes(sx_tail, 0, 3),
                cute.group_modes(tail_slice.partition_A(gxt), 0, 3),
            )
            sm_w, gm_w = cpasync.tma_partition(
                w_tma.atom,
                0,
                one_cta,
                cute.group_modes(w_box, 0, 4),
                cute.group_modes(gw, 0, 4),
            )
            fetch_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, CLC_STAGES
            )
            work = first_work
            while work >= 0:
                if peer == 0:
                    schedule.producer_acquire(fetch_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            schedule.producer_get_barrier(fetch_state),
                            responses + fetch_state.index,
                        )
                    fetch_state.advance()
                is_main, row, col0, sub_tiles = _decode(work, main_rows, tail_blocks, banded)
                tx = cutlass.Int32(MAIN_TX)
                if not is_main:
                    tx = cutlass.Int32(TAIL_TX)
                for sub in cutlass.range(sub_tiles, unroll=1):
                    weight_rows = 2 * (col0 + sub) + peer
                    if is_main:
                        for k in cutlass.range(K_BLOCKS, unroll=1):
                            slot = operand_prod.acquire_and_advance(expected_tx=tx)
                            cute.copy(
                                w_tma.atom,
                                gm_w[None, 0, 0, weight_rows, k],
                                sm_w[None, slot.index],
                                tma_bar_ptr=slot.barrier,
                                cache_policy=cutlass.Int64(EVICT_FIRST),
                            )
                            cute.copy(
                                xm_tma.atom,
                                gm_xm[None, row, k],
                                sm_xm[None, slot.index],
                                tma_bar_ptr=slot.barrier,
                                cache_policy=cutlass.Int64(EVICT_LAST),
                            )
                    else:
                        for k in cutlass.range(K_BLOCKS, unroll=1):
                            slot = operand_prod.acquire_and_advance(expected_tx=tx)
                            cute.copy(
                                w_tma.atom,
                                gm_w[None, 0, 0, weight_rows, k],
                                sm_w[None, slot.index],
                                tma_bar_ptr=slot.barrier,
                                cache_policy=cutlass.Int64(EVICT_FIRST),
                            )
                            cute.copy(
                                xt_tma.atom,
                                gm_xt[None, row, k],
                                sm_xt[None, slot.index],
                                tma_bar_ptr=slot.barrier,
                                cache_policy=cutlass.Int64(EVICT_LAST),
                            )
                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()
            operand_prod.tail()
            if peer == 0:
                schedule.producer_tail(fetch_state)

        elif warp == 4:
            if peer == 0:
                xm_frag = mma_main.make_fragment_A(sx)
                wm_frag = mma_main.make_fragment_B(sw)
                xt_frag = mma_tail.make_fragment_A(sx_tail)
                wt_frag = mma_tail.make_fragment_B(sw)
                acc_main = cute.make_tensor(ptr, acc_main_layout)
                acc_tail = cute.make_tensor(ptr, acc_tail_layout)
                work = first_work
                while work >= 0:
                    is_main, _, _, sub_tiles = _decode(work, main_rows, tail_blocks, banded)
                    for _ in cutlass.range(sub_tiles, unroll=1):
                        dst = acc_prod.acquire_and_advance()
                        if is_main:
                            out = acc_main[None, None, None, dst.index]
                            for k in cutlass.range(K_BLOCKS, unroll=1):
                                src = operand_cons.wait_and_advance()
                                mma_main.set(tcgen05.Field.ACCUMULATE, k != 0)
                                coord = (None, None, None, src.index)
                                cute.gemm(mma_main, out, xm_frag[coord], wm_frag[coord], out)
                                src.release()
                        else:
                            out = acc_tail[None, None, None, dst.index]
                            for k in cutlass.range(K_BLOCKS, unroll=1):
                                src = operand_cons.wait_and_advance()
                                mma_tail.set(tcgen05.Field.ACCUMULATE, k != 0)
                                coord = (None, None, None, src.index)
                                cute.gemm(mma_tail, out, xt_frag[coord], wt_frag[coord], out)
                                src.release()
                        dst.commit()
                    schedule.consumer_wait(schedule_state)
                    work = _claimed_work(responses + schedule_state.index)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    schedule.consumer_release(schedule_state)
                    schedule_state.advance()
                acc_prod.tail()

        else:
            # Neighboring channels are staged as gate0, gate1, up0, up1.
            # A 64-column TMEM load gives one lane both projections of 32 outputs.
            acc_pages = cute.flat_divide(
                cute.make_tensor(
                    ptr, cute.make_layout((128, ACC_STAGES * ACC_COLS), stride=(65536, 1))
                ),
                (128, TMEM_PAGE_COLS),
            )
            tmem_op = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), F32)
            t2r = tcgen05.make_tmem_copy(tmem_op, acc_pages[None, None, 0, 0])
            t2r_thread = t2r.get_slice(tid)
            pages = t2r_thread.partition_S(acc_pages)
            coordinates = cute.make_identity_tensor((128, TMEM_PAGE_COLS))
            reg_shape = t2r_thread.partition_D(coordinates).shape
            proj_regs = cute.make_rmem_tensor(reg_shape, F32)
            proj_pairs = cute.recast_tensor(proj_regs, cutlass.Uint64)
            out_layout = cute.make_layout((16, EPILOGUE_FEATURES // 16), stride=(1, 16))
            out_regs = cute.make_rmem_tensor(out_layout, BF16)
            out_pairs = cute.recast_tensor(out_regs, cutlass.Uint32)
            store = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BF16, num_bits_per_copy=256)
            lane, _ = t2r_thread.partition_D(coordinates)[0, 0, 0]
            rows = y.shape[0]

            work = first_work
            while work >= 0:
                is_main, tile_row, col0, sub_tiles = _decode(work, main_rows, tail_blocks, banded)
                groups = cutlass.Int32(2)
                row = tile_row * 128 + peer * 64 + lane % 64
                feature_group = (lane // 64) * FEATURES
                if is_main:
                    groups = cutlass.Int32(4)
                    row = (2 * tile_row + peer) * 128 + lane
                    feature_group = cutlass.Int32(0)
                for sub in cutlass.range(sub_tiles, unroll=1):
                    src = acc_cons.wait_and_advance()
                    for group in cutlass.range(groups, unroll=1):
                        page = src.index * (ACC_COLS // TMEM_PAGE_COLS) + group
                        cute.copy(t2r, pages[None, None, None, 0, page], proj_regs)
                        cute.arch.fence_view_async_tmem_load()
                        if group == groups - 1:
                            with cute.arch.elect_one():
                                src.release()
                        for i in cutlass.range_constexpr(EPILOGUE_FEATURES // 2):
                            out_pairs[i] = _swiglu_pair(proj_pairs[2 * i], proj_pairs[2 * i + 1])
                        if is_main or row < rows:
                            col_tile = col0 + sub
                            col = col_tile * OUT_N + feature_group + group * EPILOGUE_FEATURES
                            offset = cutlass.Int64(row) * I + col
                            address = y.iterator + cute.assume(offset, divby=16)
                            if col_tile >= N_TILES - TAIL_L2_COLS:
                                cute.copy(
                                    store,
                                    out_regs,
                                    cute.make_tensor(address, out_layout),
                                    cache_policy=cutlass.Int64(EVICT_NORMAL),
                                )
                            else:
                                cute.copy(
                                    store,
                                    out_regs,
                                    cute.make_tensor(address, out_layout),
                                    cache_policy=cutlass.Int64(EVICT_FIRST),
                                )
                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()

            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(ptr)

    @cute.jit
    def _launch(
        x: cute.Tensor,
        weight: cute.Tensor,
        y: cute.Tensor,
        stream: cuda.CUstream,
        banded: cutlass.Constexpr,
    ):
        def make_mma(tile):
            return cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    BF16,
                    F32,
                    (tile[0], tile[1], 16),
                    tcgen05.CtaGroup.TWO,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )

        mma_main = make_mma(MAIN)
        mma_tail = make_mma(TAIL)
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (mma_main.thr_id,))
        xm_layout = sm100.make_smem_layout_a(mma_main, MAIN, BF16, STAGES)
        w_layout = sm100.make_smem_layout_b(mma_main, MAIN, BF16, STAGES)
        # The tail activation view keeps the main stage stride and uses its first
        # 64 rows, which have the same SW128 K-major layout as a 64-row tile.
        xt_outer = cute.make_layout(
            ((TAIL[0] // 2, 16), 1, KT // 16, STAGES),
            stride=((KT, 1), 0, 16, (MAIN[0] // 2) * KT),
        )
        xt_layout = cute.make_composed_layout(xm_layout.inner, xm_layout.offset, xt_outer)
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        xm_tma = cute.nvgpu.make_tiled_tma_atom_A(
            load, x, xm_layout, MAIN, mma_main, cluster_layout.shape
        )
        xt_tma = cute.nvgpu.make_tiled_tma_atom_A(
            load, x, xt_layout, TAIL, mma_tail, cluster_layout.shape
        )
        # Pack each pair of features with its two corresponding up channels.
        # The first two row axes are feature-within-pair and projection.
        packed_weight = cute.make_tensor(
            weight.iterator, cute.make_layout((2, 2, I // 2, K), stride=(K, I * K, 2 * K, 1))
        )
        box_smem = cute.make_composed_layout(
            w_layout.inner,
            w_layout.offset,
            cute.make_layout((*WEIGHT_BOX, STAGES), stride=(KT, 2 * KT, 4 * KT, 1, OUT_N * KT)),
        )
        w_tma = cpasync.make_tiled_tma_atom(load, packed_weight, box_smem, WEIGHT_BOX)
        acc_main_layout = mma_main.make_fragment_C(
            cute.append(mma_main.partition_shape_C(MAIN[:2]), ACC_STAGES)
        ).layout
        tail_frag = mma_tail.make_fragment_C(
            cute.append(mma_tail.partition_shape_C(TAIL[:2]), ACC_STAGES)
        ).layout
        acc_tail_layout = cute.make_layout(
            tail_frag.shape,
            stride=(*tail_frag.stride[:3], ACC_COLS),
        )
        blocks = cute.ceil_div(x.shape[0], 128)
        main_rows = x.shape[0] // MAIN[0]
        tail_blocks = blocks - 2 * main_rows
        if cutlass.const_expr(banded):
            work_count = main_rows * N_TILES + tail_blocks * (N_TILES // 2)
        else:
            work_count = (2 * main_rows + tail_blocks) * REGULAR_PAIRS + blocks * SHORT_COLS
        _swiglu(
            mma_main,
            mma_tail,
            xm_tma,
            xt_tma,
            w_tma,
            y,
            w_layout.outer,
            xt_outer,
            acc_main_layout,
            acc_tail_layout,
            cluster_layout,
            main_rows,
            tail_blocks,
            banded,
        ).launch(
            grid=(2 * work_count, 1, 1),
            block=(THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
        )


_compiled = {}
_compile_count = 0
_ffn_swiglu_cute_u8_failed = False


def get_compile_count() -> int:
    """Return total ``cute.compile`` invocations performed by this module."""
    return _compile_count


def reset_compile_count() -> None:
    """Reset the module-local compile counter (does not clear the cubin cache)."""
    global _compile_count
    _compile_count = 0


def ffn_swiglu_cute_u8_available() -> bool:
    """Return True when the SM100+ U8-tuned CuTe-DSL FFN Gate+Up+SwiGLU kernel can run."""
    return (
        not _ffn_swiglu_cute_u8_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def ffn_swiglu_cute_u8_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True when projection dimensions match the compiled H3 FFN shape."""
    return tuple(weight_shape) == (N_DIM, K_DIM) and in_features == K_DIM


def ffn_swiglu_cute_u8_rows_ok(rows: int) -> bool:
    """Return True when token count M is in the sharded U8 regime."""
    return U8_MIN_ROWS <= rows <= U8_MAX_ROWS


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 256) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(device: torch.device, banded: bool):
    global _compile_count
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, banded)
    fn = _compiled.get(key)
    if fn is None:
        with torch.cuda.device(device):
            rows = cute.sym_int()
            x = make_fake_compact_tensor(
                BF16, (rows, K_DIM), stride_order=(1, 0), assumed_align=256
            )
            w = make_fake_compact_tensor(
                BF16, (N_DIM, K_DIM), stride_order=(1, 0), assumed_align=256
            )
            y = make_fake_compact_tensor(
                BF16, (rows, I_DIM), stride_order=(1, 0), assumed_align=256
            )
            fn = cute.compile(
                _launch,
                x,
                w,
                y,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                banded,
                options="--enable-tvm-ffi",
            )
            _compile_count += 1
            _compiled[key] = fn
    return fn


@torch.no_grad()
def run(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Execute the compiled U8 CuTe-DSL FFN Gate+Up+SwiGLU kernel into preallocated ``out``."""
    fn = _get_compiled(x.device, x.shape[0] >= BANDED_THRESHOLD)
    fn(x, weight, out)


@torch.no_grad()
def run_tail(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Execute the compact 2-CTA dual-tile (256+128) tail schedule into preallocated ``out``.

    Used by R4 ``split_4cta_u8tail`` for tail slabs ``1 <= m_tail <= 384`` (e.g., ``256`` for
    ``M=9472`` and ``258..262`` for unpadded VGX ``M=9474/9475/9478``) with zero idle MMA and
    a single symbolic-M compiled cubin.
    """
    if x.shape[0] == 0:
        return
    x_c = _ensure_aligned_contiguous(x, align=256)
    w_c = _ensure_aligned_contiguous(weight, align=256)
    out_needs_copy = not out.is_contiguous() or (out.data_ptr() & 255) != 0
    out_c = torch.empty_like(out) if out_needs_copy else out
    fn = _get_compiled(x_c.device, False)
    fn(x_c, w_c, out_c)
    if out_needs_copy:
        out.copy_(out_c)


@torch.no_grad()
def run_banded(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Execute the single-launch 2-CTA dual-tile banded schedule (``banded=True``) for any ``M``."""
    if x.shape[0] == 0:
        return
    x_c = _ensure_aligned_contiguous(x, align=256)
    w_c = _ensure_aligned_contiguous(weight, align=256)
    out_needs_copy = not out.is_contiguous() or (out.data_ptr() & 255) != 0
    out_c = torch.empty_like(out) if out_needs_copy else out
    fn = _get_compiled(x_c.device, True)
    fn(x_c, w_c, out_c)
    if out_needs_copy:
        out.copy_(out_c)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_swiglu_cute_u8_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_swiglu_cute_u8(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for SM100 U8-tuned H3 BF16 FFN Gate+Up+SwiGLU."""
    global _ffn_swiglu_cute_u8_failed
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[1] != x.shape[1] or weight.shape[0] % 2:
        raise ValueError(
            "Expected 2D x [M, K] and weight [2I, K], got "
            f"x={tuple(x.shape)} weight={tuple(weight.shape)}."
        )
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0] // 2), dtype=x.dtype, device=x.device)
    if (
        not _ffn_swiglu_cute_u8_failed
        and _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape == (N_DIM, K_DIM)
        and x.shape[1] == K_DIM
        and U8_MIN_ROWS <= x.shape[0] <= U8_MAX_ROWS
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        try:
            x_c = _ensure_aligned_contiguous(x, align=256)
            w_c = _ensure_aligned_contiguous(weight, align=256)
            out = torch.empty((x_c.shape[0], I_DIM), dtype=x_c.dtype, device=x_c.device)
            run(x_c, w_c, out)
            return out
        except Exception as exc:
            _ffn_swiglu_cute_u8_failed = True
            logger.warning(
                f"CuTe-DSL U8 FFN Gate+Up+SwiGLU failed; falling back to stock CuTe-DSL FFN SwiGLU: {exc}"
            )
    return ffn_swiglu_cute(x, weight)


@ffn_swiglu_cute_u8.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device)
