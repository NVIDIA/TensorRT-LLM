# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 Full-layer decode logits in one CuTe DSL launch: DeepGEMM's ``fp8_fp4_paged_mqa_logits`` (MXFP4, 32 heads,
64-row index pages, FP32 logits), its split schedule and, optionally, the decode mask, with the same values."""

import torch

_COMPILED: dict = {}
HEADS = 32
PAGE_ROWS = 64
TILE = 128
MAX_ROWS = 8
PAGE_DATA = PAGE_ROWS * 64
RELU_FMA_HEADS = 24
KV_STAGES = 8
#: Warps: 0-7 epilogue (warpgroup g owns rows [g * half, (g + 1) * half)), 8 MMA, 9 key loader, 10-11 idle.
THREADS = 384
MMA_WARP = 8
LOAD_WARP0 = 9


def _kernel_class():
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float4E2M1FN, Float8E8M0FNU, Float32, Int32, Int64, Uint32
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.utils.smem_allocator import SmemAllocator

    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from ._ptx import (
        _asm,
        cp_async_4,
        cp_async_16,
        cp_async_arrive_noinc,
        tcgen05_after_thread_sync,
        tcgen05_before_thread_sync,
        tmem_ld_32x32b_x32,
    )

    _use_pdl = get_env_enable_pdl()

    @dsl_user_op
    def tensormap_acquire(tmap, *, loc=None, ip=None):
        _asm(
            [Int64(tmap).ir_value(loc=loc, ip=ip)],
            "fence.proxy.tensormap::generic.acquire.gpu [$0], 128;",
            "l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def arrive_expect_tx(mbar, nbytes, *, loc=None, ip=None):
        _asm(
            [Int32(mbar).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
            "r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tma_load_page(dst, tmap, page, mbar, *, loc=None, ip=None):
        """One 64 x 64-byte index page (64-byte swizzle) through the page pool's tensor map."""
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            " [$0], [$1, {0, 0, $2}], [$3];",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tma_load_scales(dst, tmap, page, mbar, *, loc=None, ip=None):
        """One page's 64 UE8M0 scale words through the page pool's scale tensor map (bounds-checked like DeepGEMM's)."""
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            " [$0], [$1, {0, $2}], [$3];",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tma_load_page_evict(dst, tmap, page, mbar, *, loc=None, ip=None):
        """One 64 x 64-byte index page with L2::evict_first cache hint."""
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
            " [$0], [$1, {0, 0, $2}], [$3], pol;\n}",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tma_load_scales_evict(dst, tmap, page, mbar, *, loc=None, ip=None):
        """One page's 64 UE8M0 scale words with L2::evict_first cache hint."""
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
            " [$0], [$1, {0, $2}], [$3], pol;\n}",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_i32(addr, *, loc=None, ip=None) -> Int32:
        """Coherent (non-.nc) 32-bit load of predecessor-written data (after the wait, unless final before it)."""
        return Int32(
            _asm(
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.b32 $0, [$1];",
                "=r, l",
                result=T.i32(),
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_u8(addr, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.u8 $0, [$1];",
                "=r, l",
                result=T.i32(),
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_f32(addr, value, *, loc=None, ip=None):
        _asm(
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            "st.global.b32 [$0], $1;",
            "l, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def scale_weight(bits, half: cutlass.Constexpr, *, loc=None, ip=None) -> Uint32:
        """DeepGEMM's ``w * 0.5f`` (``mul.rn.f32``, no FTZ) for the relu24 heads, else ``w``."""
        if half:
            return Uint32(
                _asm(
                    [Uint32(bits).ir_value(loc=loc, ip=ip)],
                    "mul.rn.f32 $0, $1, 0f3F000000;",
                    "=r, r",
                    result=T.i32(),
                    loc=loc,
                    ip=ip,
                )
            )
        return Uint32(bits)

    @dsl_user_op
    def head_sum_f32(acc, w, *, loc=None, ip=None) -> Uint32:
        """DeepGEMM's FP32 head sum of one key (relu24 patch): ``acc`` = the 32 FP32 accumulator words (head h in
        word h), ``w`` = the 32 scaled weights (``w / 2`` for h < 24). Returns the FP32 logit's bits."""
        lines = [
            "{",
            ".reg .b64 s0, s1, s, x, a, w;",
            ".reg .b32 t0, t1, lo, hi;",
            "mov.b64 s0, 0;",
            "mov.b64 s1, 0;",
        ]
        for j in range(0, HEADS, 4):
            for chain, h in (("s0", j), ("s1", j + 2)):
                if h < RELU_FMA_HEADS:
                    lines += [
                        f"mov.b64 x, {{${1 + h}, ${2 + h}}};",
                        f"abs.f32 t0, ${1 + h};",
                        f"abs.f32 t1, ${2 + h};",
                        "mov.b64 a, {t0, t1};",
                        "add.rn.f32x2 a, x, a;",
                    ]
                else:
                    lines += [
                        f"max.f32 t0, ${1 + h}, 0f00000000;",
                        f"max.f32 t1, ${2 + h}, 0f00000000;",
                        "mov.b64 a, {t0, t1};",
                    ]
                lines += [
                    f"mov.b64 w, {{${33 + h}, ${34 + h}}};",
                    f"fma.rn.f32x2 {chain}, a, w, {chain};",
                ]
        lines += [
            "add.rn.f32x2 s, s0, s1;",
            "mov.b64 {lo, hi}, s;",
            "add.rn.f32 $0, lo, hi;",
            "}",
        ]
        res = _asm(
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in acc]
            + [Uint32(v).ir_value(loc=loc, ip=ip) for v in w],
            "\n".join(lines),
            ",".join(["=r"] + ["r"] * 64),
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
        return Uint32(res)

    class FullLogitsKernel:
        """See the module docstring."""

        def __init__(
            self,
            rows: int,
            num_ctas: int,
            evict_first: bool = False,
            hole_skip: bool = False,
            early_loads: bool = False,
        ):
            if not 1 <= rows <= MAX_ROWS:
                raise ValueError(f"CSA2 full logits: 1..{MAX_ROWS} rows")
            self.rows = rows
            self.num_ctas = num_ctas
            self.hole_skip = hole_skip
            self.early_loads = early_loads
            self.half = (rows + 1) // 2
            self.evict_first = evict_first
            self.q_chunks = (rows * 128 + 255) // 256
            # ``group`` rows share one B tile (N = 32 x group), stacked as DeepGEMM stacks a Q block's tokens.
            self.group = next(g for g in (4, 3, 2, 1) if rows % g == 0)
            self.groups = rows // self.group
            self.mma_tiler = (TILE, HEADS * self.group, 128)
            self.sf_cols = (128 // 32) * 2
            # TMEM: acc_stages x rows x 32 accumulator columns, one SFA region per accumulator stage, one SFB per group.
            self.acc_stages = (
                2 if 2 * rows * HEADS + 2 * self.sf_cols + self.groups * self.sf_cols <= 512 else 1
            )
            self.sfa_base = self.acc_stages * rows * HEADS
            self.sfb_base = self.sfa_base + self.acc_stages * self.sf_cols
            used = self.sfb_base + self.groups * self.sf_cols
            self.tmem_cols = 128 if used <= 128 else 256 if used <= 256 else 512

        def _setup_mma(self):
            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                Float4E2M1FN,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
                Float8E8M0FNU,
                32,
                tcgen05.CtaGroup.ONE,
                self.mma_tiler[:2],
            )
            a_smem = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, Float4E2M1FN, KV_STAGES
            )
            b_smem = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, Float4E2M1FN, self.groups
            )
            sfa_chunk = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, 32, 1)
            sfb_chunk = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, 32, 1)
            sfa_rank3 = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, 32, cute.slice_(sfa_chunk, (None, None, None, 0))
            )
            sfb_rank3 = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, 32, cute.slice_(sfb_chunk, (None, None, None, 0))
            )
            tmem_sfa = cute.append(sfa_rank3, cute.make_layout(1, stride=0))
            tmem_sfb = cute.append(sfb_rank3, cute.make_layout(1, stride=0))
            self.sf_k_step = cute.size(sfa_rank3, mode=[2]) // 2
            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float8E8M0FNU
            )
            return (
                tiled_mma,
                copy_atom_s2t,
                (a_smem, b_smem, tmem_sfa, tmem_sfb, sfa_chunk, sfb_chunk),
            )

        @cute.jit
        def __call__(
            self,
            q_ptr: cute.Pointer,
            sfq_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            pages_ptr: cute.Pointer,
            table_ptr: cute.Pointer,
            ctx_ptr: cute.Pointer,
            tmap_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            holes_ptr: cute.Pointer,
            visible_ptr: cute.Pointer,
            valid_ptr: cute.Pointer,
            table_len: Int32,
            out_stride: Int64,
            page_stride: Int64,
            valid_stride: Int64,
            width: Int32,
            stream,
        ):
            tiled_mma, copy_atom_s2t, layouts = self._setup_mma()
            self.kernel(
                tiled_mma,
                copy_atom_s2t,
                *layouts,
                q_ptr,
                sfq_ptr,
                w_ptr,
                pages_ptr,
                table_ptr,
                ctx_ptr,
                tmap_ptr,
                out_ptr,
                holes_ptr,
                visible_ptr,
                valid_ptr,
                table_len,
                out_stride,
                page_stride,
                valid_stride,
                width,
            ).launch(
                grid=(self.num_ctas, 1, 1),
                block=(THREADS, 1, 1),
                stream=stream,
                use_pdl=_use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            copy_atom_s2t: cute.CopyAtom,
            a_smem_layout: cute.ComposedLayout,
            b_smem_layout: cute.ComposedLayout,
            tmem_sfa_layout: cute.Layout,
            tmem_sfb_layout: cute.Layout,
            sfa_chunk_layout: cute.Layout,
            sfb_chunk_layout: cute.Layout,
            q_ptr: cute.Pointer,
            sfq_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            pages_ptr: cute.Pointer,
            table_ptr: cute.Pointer,
            ctx_ptr: cute.Pointer,
            tmap_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            holes_ptr: cute.Pointer,
            visible_ptr: cute.Pointer,
            valid_ptr: cute.Pointer,
            table_len: Int32,
            out_stride: Int64,
            page_stride: Int64,
            valid_stride: Int64,
            width: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            rows = cutlass.const_expr(self.rows)
            half = cutlass.const_expr(self.half)
            stages = cutlass.const_expr(KV_STAGES)
            acc_stages = cutlass.const_expr(self.acc_stages)
            num_ctas = cutlass.const_expr(self.num_ctas)
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tidx % 32

            # ---- Shared memory.
            smem = SmemAllocator()
            # bars: [0, S) keys landed, [S, 2S) keys free, q landed, [acc] accumulators full, [acc] accumulators free.
            kv_full = 0
            kv_empty = stages
            q_bar = 2 * stages
            acc_full = 2 * stages + 1
            acc_empty = acc_full + acc_stages
            nbars = cutlass.const_expr(2 * stages + 1 + 2 * acc_stages)
            bars = smem.allocate_array(Int64, nbars, byte_alignment=8)
            tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
            sKV = smem.allocate_tensor(Float4E2M1FN, a_smem_layout.outer, 1024, a_smem_layout.inner)
            sQ = smem.allocate_tensor(Float4E2M1FN, b_smem_layout.outer, 1024, b_smem_layout.inner)
            # UE8M0 scales as int32 words in the UTCCP order (DeepGEMM's transpose, done by the loads).
            sSFA = smem.allocate_array(Int32, stages * 128, byte_alignment=128)
            sSFB = smem.allocate_array(Int32, self.groups * 128, byte_alignment=128)

            if tidx == 0:
                for s in cutlass.range_constexpr(stages):
                    cute.arch.mbarrier_init(bars + kv_full + s, 1)
                    cute.arch.mbarrier_init(bars + kv_empty + s, 1)
                cute.arch.mbarrier_init(bars + q_bar, 256)
                for a in cutlass.range_constexpr(acc_stages):
                    cute.arch.mbarrier_init(bars + acc_full + a, 1)
                    cute.arch.mbarrier_init(bars + acc_empty + a, 256)
                cute.arch.mbarrier_init_fence()
            # SFB word 4 h + j holds head h of a group's row j; the rest stay zero, as DeepGEMM's padded Q scales.
            sfb_t = cute.make_tensor(sSFB, cute.make_layout(self.groups * 128))
            for i in range(tidx, self.groups * 128, THREADS):
                sfb_t[i] = Int32(0)
            if warp == MMA_WARP:
                cute.arch.alloc_tmem(self.tmem_cols, tmem_holder)
                cute.arch.relinquish_tmem_alloc_permit()
                tcgen05_before_thread_sync()
            cute.arch.sync_threads()
            tcgen05_after_thread_sync()
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
            tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]

            # PDL: dependents launch right after the wait (the decode Top-K waits for this grid before its loads).
            if cutlass.const_expr(self.early_loads):
                # the key loader waits in its loop, after its loads of rows earlier steps wrote
                if warp != LOAD_WARP0:
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()

            if warp == LOAD_WARP0:
                # ---- Key loader warp: lane 0 moves a tile's two pages (64-byte swizzle, K-major A) and their scales
                table = table_ptr.toint()
                tmap = tmap_ptr.toint()
                # The descriptor was written by a copy (generic proxy): acquire it for the tensor-map proxy first.
                if lane == 0:
                    tensormap_acquire(tmap)
                    tensormap_acquire(tmap + 128)
                kv_base = sKV.iterator.toint()
                sfa_base = sSFA.toint()
                context = ld_global_i32(ctx_ptr.toint() + Int64(rows - 1) * 4)
                num_pages = (context + PAGE_ROWS - 1) // PAGE_ROWS
                # DeepGEMM's 256-key splits, a contiguous tile range per CTA: the same columns written.
                ntiles = 2 * ((context + 2 * TILE - 1) // (2 * TILE))
                base_n = ntiles // num_ctas
                rem_n = ntiles % num_ctas
                eb = bidx
                em = Int32(1)
                if bidx >= rem_n:
                    eb = rem_n
                    em = Int32(0)
                t_start = bidx * base_n + eb
                t_end = t_start + base_n + em
                k0 = Int32(0)
                # Block-table entries of 16 tiles (lane l: tile l // 2, page l % 2), refreshed every 16 tiles.
                p_first = 2 * t_start + lane
                entry = Int32(0)
                if p_first < table_len:
                    entry = ld_global_i32(table + Int64(p_first) * 4)
                i = Int32(0)
                t = t_start
                # early loads: tiles below t_final hold keys before the first row's last visible one
                t_final = t_start
                waited = Int32(1)
                if cutlass.const_expr(self.early_loads):
                    vis0 = ld_global_i32(visible_ptr.toint())
                    if vis0 < 1:
                        vis0 = Int32(1)
                    t_final = (vis0 - 1) // TILE
                    waited = Int32(0)
                while t < t_end:
                    if cutlass.const_expr(self.early_loads):
                        if waited == 0:
                            if t >= t_final or i >= stages:
                                cute.arch.griddepcontrol_wait()
                                waited = Int32(1)
                    if i - k0 >= 16:
                        k0 = i
                        p_next = 2 * (t_start + k0) + lane
                        entry = Int32(0)
                        if p_next < table_len:
                            entry = ld_global_i32(table + Int64(p_next) * 4)
                    s = i % stages
                    if i >= stages:
                        cute.arch.mbarrier_wait(bars + kv_empty + s, ((i // stages) - 1) % 2)
                    c0 = cute.arch.shuffle_sync(entry, 2 * (i - k0))
                    c1 = cute.arch.shuffle_sync(entry, 2 * (i - k0) + 1)
                    # unmapped pages and pages past the context read page 0, as DeepGEMM's do
                    if c0 < 0 or 2 * t >= num_pages:
                        c0 = Int32(0)
                    if c1 < 0 or 2 * t + 1 >= num_pages:
                        c1 = Int32(0)
                    if lane == 0:
                        full = (bars + kv_full + s).toint()
                        arrive_expect_tx(full, TILE * 64 + TILE * 4)
                        dst = kv_base + s * (TILE * 64)
                        sf_dst = sfa_base + s * (TILE * 4)
                        if cutlass.const_expr(self.evict_first):
                            tma_load_page_evict(dst, tmap, c0, full)
                            tma_load_page_evict(dst + PAGE_DATA, tmap, c1, full)
                            tma_load_scales_evict(sf_dst, tmap + 128, c0, full)
                            tma_load_scales_evict(sf_dst + PAGE_ROWS * 4, tmap + 128, c1, full)
                        else:
                            tma_load_page(dst, tmap, c0, full)
                            tma_load_page(dst + PAGE_DATA, tmap, c1, full)
                            tma_load_scales(sf_dst, tmap + 128, c0, full)
                            tma_load_scales(sf_dst + PAGE_ROWS * 4, tmap + 128, c1, full)
                    i = i + 1
                    t = t + 1
                if cutlass.const_expr(self.early_loads):
                    if waited == 0:
                        cute.arch.griddepcontrol_wait()

            if warp == MMA_WARP:
                # ---- MMA warp: per tile, UTCCP its scales, then rows x two K-64 MXF4 MMAs into an accumulator stage.
                context = ld_global_i32(ctx_ptr.toint() + Int64(rows - 1) * 4)
                ntiles = 2 * ((context + 2 * TILE - 1) // (2 * TILE))
                tCrA = tiled_mma.make_fragment_A(sKV)
                tCrB = tiled_mma.make_fragment_B(sQ)
                acc_layout = tiled_mma.make_fragment_C(
                    tiled_mma.partition_shape_C(self.mma_tiler[:2])
                ).layout
                cute.arch.mbarrier_wait(bars + q_bar, 0)
                cute.arch.fence_proxy("async.shared", space="cta")
                for gi in cutlass.range_constexpr(self.groups):
                    sfb_tmem = cute.recast_ptr(
                        tmem_ptr + self.sfb_base + gi * self.sf_cols, dtype=Float8E8M0FNU
                    )
                    sfb_chunk = cute.make_tensor(
                        cute.recast_ptr(sSFB + gi * 128, dtype=Float8E8M0FNU), sfb_chunk_layout
                    )
                    self._s2t(copy_atom_s2t, sfb_chunk, cute.make_tensor(sfb_tmem, tmem_sfb_layout))
                base_n = ntiles // num_ctas
                rem_n = ntiles % num_ctas
                eb = bidx
                em = Int32(1)
                if bidx >= rem_n:
                    eb = rem_n
                    em = Int32(0)
                t_start = bidx * base_n + eb
                t_end = t_start + base_n + em
                i = Int32(0)
                t = t_start
                while t < t_end:
                    s = i % stages
                    a = i % acc_stages
                    cute.arch.mbarrier_wait(bars + kv_full + s, (i // stages) % 2)
                    # DeepGEMM's UTCCP transpose of the tile's 128 raw scale words (key m to word 4 (m % 32) + m // 32).
                    sfa_words = cute.make_tensor(sSFA + s * 128, cute.make_layout(128))
                    v0 = sfa_words[lane]
                    v1 = sfa_words[32 + lane]
                    v2 = sfa_words[64 + lane]
                    v3 = sfa_words[96 + lane]
                    cute.arch.sync_warp()
                    sfa_words[lane * 4] = v0
                    sfa_words[lane * 4 + 1] = v1
                    sfa_words[lane * 4 + 2] = v2
                    sfa_words[lane * 4 + 3] = v3
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if i >= acc_stages:
                        cute.arch.mbarrier_wait(bars + acc_empty + a, ((i // acc_stages) - 1) % 2)
                    tcgen05_after_thread_sync()
                    sfa_tmem = cute.recast_ptr(
                        tmem_ptr + self.sfa_base + a * self.sf_cols, dtype=Float8E8M0FNU
                    )
                    tCtSFA = cute.make_tensor(sfa_tmem, tmem_sfa_layout)
                    sfa_chunk = cute.make_tensor(
                        cute.recast_ptr(sSFA + s * 128, dtype=Float8E8M0FNU), sfa_chunk_layout
                    )
                    self._s2t(copy_atom_s2t, sfa_chunk, tCtSFA)
                    for gi in cutlass.range_constexpr(self.groups):
                        sfb_tmem = cute.recast_ptr(
                            tmem_ptr + self.sfb_base + gi * self.sf_cols, dtype=Float8E8M0FNU
                        )
                        tCtSFB = cute.make_tensor(sfb_tmem, tmem_sfb_layout)
                        tAcc = cute.make_tensor(
                            tmem_ptr + (a * rows + gi * self.group) * HEADS, acc_layout
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range_constexpr(2):
                            tCtSFA_k = cute.slice_(tCtSFA, (None, None, k * self.sf_k_step, None))
                            tCtSFB_k = cute.slice_(tCtSFB, (None, None, k * self.sf_k_step, None))
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tAcc,
                                tCrA[None, None, k, s],
                                tCrB[None, None, k, gi],
                                tAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(bars + acc_full + a)
                        tcgen05.commit(bars + kv_empty + s)
                    i = i + 1
                    t = t + 1

            if warp < MMA_WARP:
                # ---- Epilogue warps: first the query, its scales (head h at word 4 h) and this warpgroup's weights.
                wg = warp // 4
                sub = warp % 4
                et = tidx  # 0..255
                q_base = sQ.iterator.toint()
                q_src = q_ptr.toint()
                for c in cutlass.range_constexpr(self.q_chunks):
                    g = c * 256 + et
                    if g < rows * 128:
                        qhc = g % 128
                        qhead = qhc // 4
                        qdst = (
                            q_base
                            + (g // 128) * (HEADS * 64)
                            + qhead * 64
                            + (((qhc % 4) ^ ((qhead // 2) % 4)) * 16)
                        )
                        cp_async_16(qdst, q_src + Int64(g * 16))
                if et < rows * HEADS:
                    sfr = et // HEADS
                    sfw = (sfr // self.group) * 128 + (et % HEADS) * 4 + sfr % self.group
                    cp_async_4(sSFB.toint() + sfw * 4, sfq_ptr.toint() + Int64(et * 4))
                cp_async_arrive_noinc((bars + q_bar).toint())
                weights = []
                for rr in cutlass.range_constexpr(half):
                    rw = wg * half + rr
                    if rw > rows - 1:
                        rw = Int32(rows - 1)
                    row_w = []
                    for hh in cutlass.range_constexpr(HEADS):
                        bits = Uint32(ld_global_i32(w_ptr.toint() + Int64((rw * HEADS + hh) * 4)))
                        row_w.append(scale_weight(bits, hh < RELU_FMA_HEADS))
                    weights.append(row_w)
                limit = []
                for rr in cutlass.range_constexpr(half):
                    rc = wg * half + rr
                    if rc > rows - 1:
                        rc = Int32(rows - 1)
                    lim = ld_global_i32(visible_ptr.toint() + Int64(rc * 4))
                    if lim > width:
                        lim = width
                    limit.append(lim)
                context = ld_global_i32(ctx_ptr.toint() + Int64(rows - 1) * 4)
                ntiles = 2 * ((context + 2 * TILE - 1) // (2 * TILE))
                out = out_ptr.toint()
                base_n = ntiles // num_ctas
                rem_n = ntiles % num_ctas
                eb = bidx
                em = Int32(1)
                if bidx >= rem_n:
                    eb = rem_n
                    em = Int32(0)
                t_start = bidx * base_n + eb
                t_end = t_start + base_n + em
                if cutlass.const_expr(self.hole_skip):
                    has_any_hole = Int32(0)
                    for rr_h in cutlass.range_constexpr(half):
                        rc_h = wg * half + rr_h
                        if rc_h > rows - 1:
                            rc_h = Int32(rows - 1)
                        has_any_hole = has_any_hole | ld_global_i32(
                            holes_ptr.toint() + Int64(rc_h) * 4
                        )
                    if has_any_hole == 0:
                        i = Int32(0)
                        t = t_start
                        while t < t_end:
                            a = i % acc_stages
                            cute.arch.mbarrier_wait(bars + acc_full + a, (i // acc_stages) % 2)
                            tcgen05_after_thread_sync()
                            col = t * TILE + sub * 32 + lane
                            for rr in cutlass.range_constexpr(half):
                                er = wg * half + rr
                                if er < rows:
                                    acc = tmem_ld_32x32b_x32(
                                        tmem_base + (a * rows + er) * HEADS + ((sub * 32) << 16)
                                    )
                                    if rr == half - 1:
                                        tcgen05_before_thread_sync()
                                        cute.arch.mbarrier_arrive(bars + acc_empty + a)
                                    bits = head_sum_f32(acc, weights[rr])
                                    if Int64(col) < out_stride:
                                        st_global_f32(
                                            out + (Int64(er) * out_stride + Int64(col)) * 4,
                                            bits,
                                        )
                                else:
                                    if rr == half - 1:
                                        tcgen05_before_thread_sync()
                                        cute.arch.mbarrier_arrive(bars + acc_empty + a)
                            i = i + 1
                            t = t + 1
                    else:
                        i = Int32(0)
                        t = t_start
                        while t < t_end:
                            a = i % acc_stages
                            cute.arch.mbarrier_wait(bars + acc_full + a, (i // acc_stages) % 2)
                            tcgen05_after_thread_sync()
                            col = t * TILE + sub * 32 + lane
                            for rr in cutlass.range_constexpr(half):
                                er = wg * half + rr
                                if er < rows:
                                    acc = tmem_ld_32x32b_x32(
                                        tmem_base + (a * rows + er) * HEADS + ((sub * 32) << 16)
                                    )
                                    if rr == half - 1:
                                        tcgen05_before_thread_sync()
                                        cute.arch.mbarrier_arrive(bars + acc_empty + a)
                                    bits = head_sum_f32(acc, weights[rr])
                                    if col < limit[rr]:
                                        vbyte = (
                                            valid_ptr.toint()
                                            + Int64(er) * valid_stride
                                            + Int64(col // PAGE_ROWS)
                                        )
                                        if ld_global_u8(vbyte) == 0:
                                            bits = Uint32(0xFF800000)
                                    if Int64(col) < out_stride:
                                        st_global_f32(
                                            out + (Int64(er) * out_stride + Int64(col)) * 4,
                                            bits,
                                        )
                                else:
                                    if rr == half - 1:
                                        tcgen05_before_thread_sync()
                                        cute.arch.mbarrier_arrive(bars + acc_empty + a)
                            i = i + 1
                            t = t + 1
                else:
                    i = Int32(0)
                    t = t_start
                    while t < t_end:
                        a = i % acc_stages
                        cute.arch.mbarrier_wait(bars + acc_full + a, (i // acc_stages) % 2)
                        tcgen05_after_thread_sync()
                        col = t * TILE + sub * 32 + lane
                        for rr in cutlass.range_constexpr(half):
                            er = wg * half + rr
                            if er < rows:
                                acc = tmem_ld_32x32b_x32(
                                    tmem_base + (a * rows + er) * HEADS + ((sub * 32) << 16)
                                )
                                if rr == half - 1:
                                    tcgen05_before_thread_sync()
                                    cute.arch.mbarrier_arrive(bars + acc_empty + a)
                                bits = head_sum_f32(acc, weights[rr])
                                if col < limit[rr]:
                                    vbyte = (
                                        valid_ptr.toint()
                                        + Int64(er) * valid_stride
                                        + Int64(col // PAGE_ROWS)
                                    )
                                    if ld_global_u8(vbyte) == 0:
                                        bits = Uint32(0xFF800000)
                                if Int64(col) < out_stride:
                                    st_global_f32(
                                        out + (Int64(er) * out_stride + Int64(col)) * 4, bits
                                    )
                            else:
                                if rr == half - 1:
                                    tcgen05_before_thread_sync()
                                    cute.arch.mbarrier_arrive(bars + acc_empty + a)
                        i = i + 1
                        t = t + 1

            cute.arch.sync_threads()
            if warp == MMA_WARP:
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

        @cute.jit
        def _s2t(self, copy_atom_s2t, smem_chunk, tmem_tensor):
            """UTCCP of one scale-factor chunk (fp4_paged_mqa_logits' S2T copy)."""
            s_compact = cute.filter_zeros(smem_chunk)
            t_compact = cute.filter_zeros(tmem_tensor)
            tiled = tcgen05.make_s2t_copy(copy_atom_s2t, t_compact)
            thr = tiled.get_slice(0)
            src = tcgen05.get_s2t_smem_desc_tensor(tiled, thr.partition_S(s_compact))
            dst = thr.partition_D(t_compact)
            cute.copy(tiled, src, dst)

    return FullLogitsKernel


_TENSOR_MAPS: dict = {}
_LOGGED: set = set()


def full_logits_applies(
    q: torch.Tensor, q_scale: torch.Tensor, weights: torch.Tensor, pages: torch.Tensor
) -> bool:
    """Input formats the kernel reads (packed MXFP4 queries, int32 scales, FP32 weights, native 64-row index pages)."""
    rows = q.shape[0]
    ok = (
        q.dim() == 3
        and q.shape[1:] == (HEADS, 64)
        and q.dtype in (torch.int8, torch.uint8)
        and q.is_contiguous()
        and q_scale.dtype == torch.int32
        and q_scale.numel() == rows * HEADS
        and q_scale.is_contiguous()
        and weights.dtype == torch.float32
        and weights.shape == (rows, HEADS)
        and weights.is_contiguous()
        and pages.dim() == 4
        and pages.shape[1] == PAGE_ROWS
        and pages.stride(1) == 68
        and pages.stride(3) == 1
        and pages.data_ptr() % 16 == 0
        and pages.stride(0) % 16 == 0
    )
    if ok and rows not in _LOGGED:
        _LOGGED.add(rows)
        from tensorrt_llm.logger import logger

        logger.info(
            f"[c1fil] CSA2 full logits: {rows} decode rows' paged logits, schedule and mask in one CuTe DSL launch"
        )
    return ok


def page_tensor_map(pages: torch.Tensor) -> torch.Tensor:
    """The page pool's key and scale TMA descriptors in one 256-byte device buffer, cached per pool view (built
    outside graph capture). Out-of-pool pages read as zeros, as DeepGEMM's TMA loads."""
    key = (pages.data_ptr(), pages.shape[0], pages.stride(0), pages.device.index)
    buf = _TENSOR_MAPS.get(key)
    if buf is not None:
        return buf
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Build the CSA2 full logits page tensor map before CUDA graph capture")
    import cuda.bindings.driver as drv
    import numpy as np

    if pages.data_ptr() % 16 or pages.stride(0) % 16:
        raise ValueError("CSA2 full logits: 16-byte aligned index pages")

    def encode(dtype, base, dims, strides, box, swizzle):
        err, tmap = drv.cuTensorMapEncodeTiled(
            dtype,
            len(dims),
            base,
            [drv.cuuint64_t(v) for v in dims],
            [drv.cuuint64_t(v) for v in strides],
            [drv.cuuint32_t(v) for v in box],
            [drv.cuuint32_t(1)] * len(dims),
            drv.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            drv.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            drv.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
        if err != drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
        return [int(v) for v in tmap.opaque]

    keys = encode(
        drv.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        pages.data_ptr(),
        (64, PAGE_ROWS, pages.shape[0]),
        (64, pages.stride(0)),
        (64, PAGE_ROWS, 1),
        drv.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
    )
    scales = encode(
        drv.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32,
        pages.data_ptr() + PAGE_DATA,
        (PAGE_ROWS, pages.shape[0]),
        (pages.stride(0),),
        (PAGE_ROWS, 1),
        drv.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
    )
    words = np.array(keys + scales, dtype=np.uint64).view(np.int64)
    buf = torch.from_numpy(words.copy()).to(pages.device)
    _TENSOR_MAPS[key] = buf
    return buf


def full_logits_(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    context: torch.Tensor,
    out: torch.Tensor,
    *,
    visible: torch.Tensor,
    valid: torch.Tensor,
    holes: torch.Tensor | None = None,
    evict_first: bool = False,
    hole_skip: bool = False,
    early_loads: bool = False,
) -> torch.Tensor:
    """FP32 logits of one request's decode rows into ``out``, masked by ``visible`` and ``valid``. ``early_loads``
    needs a producer that releases this launch after its own wait and inputs from earlier launches."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    rows = q.shape[0]
    if q.shape[1:] != (HEADS, 64) or sf_q.shape != (rows, HEADS) or weights.shape != (rows, HEADS):
        raise ValueError("CSA2 full logits: [rows, 32, 64] queries, [rows, 32] scales and weights")
    if weights.dtype != torch.float32 or sf_q.dtype != torch.int32 or out.dtype != torch.float32:
        raise ValueError("CSA2 full logits: FP32 weights / logits, int32 query scales")
    for t, name in (
        (q, "q"),
        (sf_q, "sf_q"),
        (weights, "weights"),
        (table, "table"),
        (context, "context"),
    ):
        if not t.is_contiguous():
            raise ValueError(f"CSA2 full logits: {name} must be contiguous")
    if pages.stride(1) != 68 or pages.stride(3) != 1 or pages.shape[1] != PAGE_ROWS:
        raise ValueError("CSA2 full logits: native [P, 64, 1, 68] index pages")
    if out.stride(1) != 1:
        raise ValueError("CSA2 full logits: row-major logits")
    if valid.stride(1) != 1:
        raise ValueError("CSA2 full logits: the mask needs row-major page validity")
    hole_skip = bool(hole_skip and holes is not None)
    early_loads = bool(early_loads)
    ctas = torch.cuda.get_device_properties(q.device).multi_processor_count
    key = (rows, ctas, bool(evict_first), hole_skip, q.device.index, early_loads)
    gmem = cute.AddressSpace.gmem
    args = (
        make_ptr(cutlass.Uint8, q.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Int32, sf_q.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Float32, weights.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Uint8, pages.data_ptr(), gmem, assumed_align=16),
        make_ptr(cutlass.Int32, table.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Int32, context.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Int64, page_tensor_map(pages).data_ptr(), gmem, assumed_align=64),
        make_ptr(cutlass.Float32, out.data_ptr(), gmem, assumed_align=4),
        make_ptr(
            cutlass.Int32, (holes if holes is not None else out).data_ptr(), gmem, assumed_align=4
        ),
        make_ptr(cutlass.Int32, visible.data_ptr(), gmem, assumed_align=4),
        make_ptr(cutlass.Uint8, valid.data_ptr(), gmem, assumed_align=1),
        cutlass.Int32(table.numel()),
        cutlass.Int64(out.stride(0)),
        cutlass.Int64(pages.stride(0)),
        cutlass.Int64(valid.stride(0)),
        cutlass.Int32(out.shape[1]),
        cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the CSA2 full logits before CUDA graph capture")
        kernel = _kernel_class()(
            rows, ctas, evict_first=bool(evict_first), hole_skip=hole_skip, early_loads=early_loads
        )
        fn = _COMPILED[key] = cute.compile(kernel, *args)
    fn(*args)
    return out


# Per-row hole flags for ``full_logits_(hole_skip=True)``: one CTA per row, 16-byte loads where aligned.
_HOLE_ROWS_SRC = r"""
__device__ __forceinline__ int has_zero_byte(unsigned int x) {
  return ((x - 0x01010101u) & ~x & 0x80808080u) != 0u;
}

extern "C" __global__ void __launch_bounds__(128) csa2_hole_rows(
    const unsigned char* __restrict__ valid, const int* __restrict__ visible, int* __restrict__ holes,
    int capacity, long long valid_stride) {
  const unsigned char* row = valid + blockIdx.x * valid_stride;
  const int vis = visible[blockIdx.x];
  int pages = vis > 0 ? (vis - 1) / 64 + 1 : 0;
  pages = pages < capacity ? pages : capacity;
  int hole = 0;
  int tail = 0;
  if ((reinterpret_cast<unsigned long long>(row) & 15ull) == 0ull) {
    const uint4* row16 = reinterpret_cast<const uint4*>(row);
    tail = pages / 16 * 16;
    for (int i = threadIdx.x; i < pages / 16; i += blockDim.x) {
      const uint4 v = row16[i];
      hole |= has_zero_byte(v.x) | has_zero_byte(v.y) | has_zero_byte(v.z) | has_zero_byte(v.w);
    }
  }
  for (int i = tail + threadIdx.x; i < pages; i += blockDim.x) {
    hole |= row[i] == 0;
  }
  hole = __syncthreads_or(hole);
  if (threadIdx.x == 0) {
    holes[blockIdx.x] = hole;
  }
}
"""
_HOLE_ROWS_THREADS = 128
_HOLE_ROWS: dict = {}


def hole_rows_prime(device_index: int) -> None:
    """Build ``hole_rows``' kernel for this device (load time, never under graph capture)."""
    if device_index not in _HOLE_ROWS:
        from tensorrt_llm._torch.kernels.blackwell.lowm_decode_sm107 import NvrtcKernel

        _HOLE_ROWS[device_index] = NvrtcKernel(device_index, _HOLE_ROWS_SRC, "csa2_hole_rows", {})


def hole_rows(valid: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """int32 ``[rows]``: 1 where a row's first ``ceil(visible / 64)`` pages (at most the width of ``valid``, [rows,
    pages] bool with unit page stride) include one with a zero validity byte; ``visible`` is [rows] int32."""
    import ctypes

    index = valid.device.index if valid.device.index is not None else torch.cuda.current_device()
    if index not in _HOLE_ROWS:
        raise RuntimeError(
            "csa2_hole_rows: no kernel on this device; hole_rows_prime builds it at load"
        )
    rows = valid.shape[0]
    holes = torch.empty(rows, dtype=torch.int32, device=valid.device)
    if rows:
        args = [
            ctypes.c_uint64(valid.data_ptr()),
            ctypes.c_uint64(visible.data_ptr()),
            ctypes.c_uint64(holes.data_ptr()),
            ctypes.c_int32(valid.shape[1]),
            ctypes.c_int64(valid.stride(0)),
        ]
        _HOLE_ROWS[index].launch(rows, _HOLE_ROWS_THREADS, args, valid.device, use_pdl=False)
    return holes
