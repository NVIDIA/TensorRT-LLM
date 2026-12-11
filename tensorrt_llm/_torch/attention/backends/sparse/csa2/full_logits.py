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
"""CSA2 Full-layer decode logits in one SM103 CuTe DSL launch.

Replaces DeepGEMM's ``fp8_fp4_paged_mqa_logits`` (MXFP4, 32 heads, 64-row index pages, FP32 logits)
and the decode page-mask launch for small decode batches (up to ``MAX_REQS`` requests, up to
``MAX_ROWS`` draft rows per request) with a 1D work-balanced ``(num_ctas, 1, 1)`` full-SM grid:

- Each CTA computes work-proportional per-request SM shares after ``griddepcontrol_wait`` so skewed
  or padded multi-request batches allocate SMs proportionally to each request's tile count.
- Each CTA loops over 128-key tiles (two 64-row index pages) using TMA descriptors for the
  persistent page pool (64x64 64B-swizzled key payload + 64 raw UE8M0 scale words).
- MMA warps transpose scales into DeepGEMM's UTCCP layout and execute two K-64 MXFP4
  block-scaled MMAs per tile.
- Epilogue warps compute DeepGEMM's exact FP32 head sum (no FTZ) and mask unbacked visible pages
  to ``-inf`` in the same store, producing bitwise-identical FP32 logits.
"""

import torch

_TENSOR_MAPS: dict = {}
_SM_COUNTS: dict[int, int] = {}

HEADS = 32
PAGE_ROWS = 64
TILE = 128
MAX_ROWS = 8
MAX_REQS = 4
PAGE_DATA = PAGE_ROWS * 64
RELU_FMA_HEADS = 24
THREADS = 384
MMA_WARP = 8
LOAD_WARP0 = 9


def _kernel_class():
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float4E2M1FN, Float8E8M0FNU, Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.utils.smem_allocator import SmemAllocator

    from tensorrt_llm._torch.kernels.blackwell.utils import (
        TRTLLM_ENABLE_PDL,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
    )

    def _asm(operands, text, constraints, result=None, loc=None, ip=None):
        return llvm.inline_asm(
            result,
            operands,
            text,
            constraints,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async_16(dst, src, *, loc=None, ip=None):
        _asm(
            [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
            "cp.async.cg.shared.global [$0], [$1], 16;",
            "r, l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async_4(dst, src, *, loc=None, ip=None):
        _asm(
            [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
            "cp.async.ca.shared.global [$0], [$1], 4;",
            "r, l",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def cp_async_arrive_noinc(mbar, *, loc=None, ip=None):
        _asm(
            [Int32(mbar).ir_value(loc=loc, ip=ip)],
            "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
            "r",
            loc=loc,
            ip=ip,
        )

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
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            ".L2::cache_hint [$0], [$1, {0, 0, $2}], [$3], pol;\n}",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tma_load_scales(dst, tmap, page, mbar, *, loc=None, ip=None):
        _asm(
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(tmap).ir_value(loc=loc, ip=ip),
                Int32(page).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
            ".L2::cache_hint [$0], [$1, {0, $2}], [$3], pol;\n}",
            "r, l, r, r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tcgen05_before_thread_sync(*, loc=None, ip=None):
        _asm([], "tcgen05.fence::before_thread_sync;", "", loc=loc, ip=ip)

    @dsl_user_op
    def tcgen05_after_thread_sync(*, loc=None, ip=None):
        _asm([], "tcgen05.fence::after_thread_sync;", "", loc=loc, ip=ip)

    @dsl_user_op
    def ld_global_i32(addr, *, loc=None, ip=None) -> Int32:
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
    def tmem_ld_32x32b_x32(taddr, *, loc=None, ip=None):
        i32 = T.i32()
        regs = ", ".join(f"${k}" for k in range(32))
        text = (
            f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32];\n"
            "tcgen05.wait::ld.sync.aligned;"
        )
        res = _asm(
            [Int32(taddr).ir_value(loc=loc, ip=ip)],
            text,
            ",".join(["=r"] * 32 + ["r"]),
            result=llvm.StructType.get_literal([i32] * 32),  # pyrefly: ignore [missing-attribute]
            loc=loc,
            ip=ip,
        )
        return [Uint32(llvm.extractvalue(i32, res, [k], loc=loc, ip=ip)) for k in range(32)]

    @dsl_user_op
    def head_sum_f32(acc, w, *, loc=None, ip=None) -> Uint32:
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
        """2D multi-request FP32 paged MQA logits kernel with optional in-kernel page masking."""

        def __init__(
            self,
            rows: int,
            num_ctas: int,
            kv_stages: int = 8,
            mask: bool = True,
            num_reqs: int = 1,
        ):
            if not 1 <= rows <= MAX_ROWS:
                raise ValueError(f"CSA2 full logits: expected 1..{MAX_ROWS} rows per request")
            if num_reqs < 1:
                raise ValueError("CSA2 full logits: expected num_reqs >= 1")
            self.rows = rows
            self.num_reqs = num_reqs
            self.num_ctas = num_ctas
            self.kv_stages = kv_stages
            self.mask = mask
            self.half = (rows + 1) // 2
            self.q_chunks = (rows * 128 + 255) // 256
            self.group = next(g for g in (4, 3, 2, 1) if rows % g == 0)
            self.groups = rows // self.group
            self.mma_tiler = (TILE, HEADS * self.group, 128)
            self.sf_cols = (128 // 32) * 2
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
                tiled_mma, self.mma_tiler, Float4E2M1FN, self.kv_stages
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
            table_ptr: cute.Pointer,
            ctx_ptr: cute.Pointer,
            tmap_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            visible_ptr: cute.Pointer,
            valid_ptr: cute.Pointer,
            table_len: Int32,
            table_stride: Int64,
            out_stride: Int64,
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
                table_ptr,
                ctx_ptr,
                tmap_ptr,
                out_ptr,
                visible_ptr,
                valid_ptr,
                table_len,
                table_stride,
                out_stride,
                valid_stride,
                width,
            ).launch(
                grid=(self.num_ctas, 1, 1),
                block=(THREADS, 1, 1),
                stream=stream,
                use_pdl=TRTLLM_ENABLE_PDL,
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
            table_ptr: cute.Pointer,
            ctx_ptr: cute.Pointer,
            tmap_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            visible_ptr: cute.Pointer,
            valid_ptr: cute.Pointer,
            table_len: Int32,
            table_stride: Int64,
            out_stride: Int64,
            valid_stride: Int64,
            width: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            rows = cutlass.const_expr(self.rows)
            half = cutlass.const_expr(self.half)
            stages = cutlass.const_expr(self.kv_stages)
            acc_stages = cutlass.const_expr(self.acc_stages)
            num_ctas = cutlass.const_expr(self.num_ctas)
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tidx % 32

            smem = SmemAllocator()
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

            griddepcontrol_wait()
            griddepcontrol_launch_dependents()

            if cutlass.const_expr(self.num_reqs > 1):
                req_tiles_list = []
                req_ctas_list = []
                total_w = Int32(0)
                max_t = Int32(-1)
                max_r = Int32(0)
                for r in cutlass.range_constexpr(self.num_reqs):
                    c_r = ld_global_i32(ctx_ptr.toint() + Int64(r * rows + rows - 1) * 4)
                    t_r = Int32(0)
                    if c_r > 0:
                        t_r = 2 * ((c_r + 2 * TILE - 1) // (2 * TILE))
                    req_tiles_list.append(t_r)
                    w_r = t_r
                    if w_r < 1:
                        w_r = Int32(1)
                    total_w = total_w + w_r
                    if t_r > max_t:
                        max_t = t_r
                        max_r = Int32(r)
                rem_ctas = Int32(num_ctas - self.num_reqs)
                assigned = Int32(0)
                for r in cutlass.range_constexpr(self.num_reqs):
                    w_r = req_tiles_list[r]
                    if w_r < 1:
                        w_r = Int32(1)
                    ex = Int32((Int64(rem_ctas) * Int64(w_r)) // Int64(total_w))
                    n_r = Int32(1) + ex
                    req_ctas_list.append(n_r)
                    assigned = assigned + n_r
                leftover = Int32(num_ctas) - assigned
                req_id = Int32(self.num_reqs - 1)
                local_cta = Int32(0)
                req_ctas = Int32(1)
                ntiles = Int32(0)
                prefix = Int32(0)
                found = Int32(0)
                for r in cutlass.range_constexpr(self.num_reqs):
                    n_r = req_ctas_list[r]
                    if r == max_r:
                        n_r = n_r + leftover
                    if found == 0:
                        if bidx < prefix + n_r:
                            req_id = Int32(r)
                            local_cta = bidx - prefix
                            req_ctas = n_r
                            ntiles = req_tiles_list[r]
                            found = Int32(1)
                    prefix = prefix + n_r
                req_row = Int64(req_id) * Int64(rows)
                q_ptr = q_ptr + req_row * Int64(HEADS * 64)
                sfq_ptr = sfq_ptr + req_row * Int64(HEADS)
                w_ptr = w_ptr + req_row * Int64(HEADS)
                table_ptr = table_ptr + Int64(req_id) * table_stride
                ctx_ptr = ctx_ptr + req_row
                out_ptr = out_ptr + req_row * out_stride
                if cutlass.const_expr(self.mask):
                    visible_ptr = visible_ptr + req_row
                    valid_ptr = valid_ptr + req_row * valid_stride
                context = ld_global_i32(ctx_ptr.toint() + Int64(rows - 1) * 4)
            else:
                context = ld_global_i32(ctx_ptr.toint() + Int64(rows - 1) * 4)
                ntiles = Int32(0)
                if context > 0:
                    ntiles = 2 * ((context + 2 * TILE - 1) // (2 * TILE))
                local_cta = bidx
                req_ctas = Int32(num_ctas)
            base_n = ntiles // req_ctas
            rem_n = ntiles % req_ctas
            eb = local_cta
            em = Int32(1)
            if local_cta >= rem_n:
                eb = rem_n
                em = Int32(0)
            t_start = local_cta * base_n + eb
            t_end = t_start + base_n + em

            if warp == LOAD_WARP0:
                table = table_ptr.toint()
                tmap = tmap_ptr.toint()
                if lane == 0:
                    tensormap_acquire(tmap)
                    tensormap_acquire(tmap + 128)
                kv_base = sKV.iterator.toint()
                sfa_base = sSFA.toint()
                num_pages = (context + PAGE_ROWS - 1) // PAGE_ROWS
                k0 = Int32(0)
                p_first = 2 * t_start + lane
                entry = Int32(0)
                if t_start < t_end and p_first < table_len:
                    entry = ld_global_i32(table + Int64(p_first) * 4)
                i = Int32(0)
                t = t_start
                while t < t_end:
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
                    if c0 < 0 or 2 * t >= num_pages:
                        c0 = Int32(0)
                    if c1 < 0 or 2 * t + 1 >= num_pages:
                        c1 = Int32(0)
                    if lane == 0:
                        full = (bars + kv_full + s).toint()
                        arrive_expect_tx(full, TILE * 64 + TILE * 4)
                        dst = kv_base + s * (TILE * 64)
                        sf_dst = sfa_base + s * (TILE * 4)
                        tma_load_page(dst, tmap, c0, full)
                        tma_load_page(dst + PAGE_DATA, tmap, c1, full)
                        tma_load_scales(sf_dst, tmap + 128, c0, full)
                        tma_load_scales(sf_dst + PAGE_ROWS * 4, tmap + 128, c1, full)
                    i = i + 1
                    t = t + 1

            if warp == MMA_WARP:
                tCrA = tiled_mma.make_fragment_A(sKV)
                tCrB = tiled_mma.make_fragment_B(sQ)
                acc_layout = tiled_mma.make_fragment_C(
                    tiled_mma.partition_shape_C(self.mma_tiler[:2])
                ).layout
                cute.arch.mbarrier_wait(bars + q_bar, 0)
                cute.arch.fence_proxy("async.shared", space="cta")
                if t_start < t_end:
                    for gi in cutlass.range_constexpr(self.groups):
                        sfb_tmem = cute.recast_ptr(
                            tmem_ptr + self.sfb_base + gi * self.sf_cols, dtype=Float8E8M0FNU
                        )
                        sfb_chunk = cute.make_tensor(
                            cute.recast_ptr(sSFB + gi * 128, dtype=Float8E8M0FNU), sfb_chunk_layout
                        )
                        self._s2t(
                            copy_atom_s2t, sfb_chunk, cute.make_tensor(sfb_tmem, tmem_sfb_layout)
                        )
                i = Int32(0)
                t = t_start
                while t < t_end:
                    s = i % stages
                    a = i % acc_stages
                    cute.arch.mbarrier_wait(bars + kv_full + s, (i // stages) % 2)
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
                wg = warp // 4
                sub = warp % 4
                half_page = sub // 2
                et = tidx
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
                v_cache = []
                k0_v = Int32(0)
                valid_cols = (width + PAGE_ROWS - 1) // PAGE_ROWS
                if cutlass.const_expr(self.mask):
                    v_base = valid_ptr.toint()
                    vp_first = 2 * t_start + lane
                    for rr in cutlass.range_constexpr(half):
                        rc = wg * half + rr
                        if rc > rows - 1:
                            rc = Int32(rows - 1)
                        lim = ld_global_i32(visible_ptr.toint() + Int64(rc * 4))
                        if lim > width:
                            lim = width
                        limit.append(lim)
                        vc = Int32(1)
                        if t_start < t_end and (wg * half + rr) < rows and vp_first < valid_cols:
                            vc = ld_global_u8(
                                v_base + Int64(wg * half + rr) * valid_stride + Int64(vp_first)
                            )
                        v_cache.append(vc)
                out = out_ptr.toint()
                i = Int32(0)
                t = t_start
                while t < t_end:
                    if cutlass.const_expr(self.mask):
                        if i - k0_v >= 16:
                            k0_v = i
                            vp_next = 2 * (t_start + k0_v) + lane
                            v_base = valid_ptr.toint()
                            for rr in cutlass.range_constexpr(half):
                                er_v = wg * half + rr
                                vc = Int32(1)
                                if er_v < rows and vp_next < valid_cols:
                                    vc = ld_global_u8(
                                        v_base + Int64(er_v) * valid_stride + Int64(vp_next)
                                    )
                                v_cache[rr] = vc
                    a = i % acc_stages
                    cute.arch.mbarrier_wait(bars + acc_full + a, (i // acc_stages) % 2)
                    tcgen05_after_thread_sync()
                    col = t * TILE + sub * 32 + lane
                    v_lane = 2 * (i - k0_v) + half_page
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
                            if cutlass.const_expr(self.mask):
                                page_valid = cute.arch.shuffle_sync(v_cache[rr], v_lane)
                                if col < limit[rr] and page_valid == 0:
                                    bits = Uint32(0xFF800000)
                            if Int64(col) < out_stride:
                                st_global_f32(out + (Int64(er) * out_stride + Int64(col)) * 4, bits)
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
            s_compact = cute.filter_zeros(smem_chunk)
            t_compact = cute.filter_zeros(tmem_tensor)
            tiled = tcgen05.make_s2t_copy(copy_atom_s2t, t_compact)
            thr = tiled.get_slice(0)
            src = tcgen05.get_s2t_smem_desc_tensor(tiled, thr.partition_S(s_compact))
            dst = thr.partition_D(t_compact)
            cute.copy(tiled, src, dst)

    return FullLogitsKernel


def full_logits_covers(
    count: int,
    next_n: int,
    heads: int,
    whole_batch: bool,
    device: torch.device | int | None = None,
) -> bool:
    """Whether a decode batch of ``count`` rows (``next_n`` per request) uses this SM103 kernel."""
    if not (
        whole_batch
        and next_n >= 1
        and count > 0
        and count % next_n == 0
        and 1 <= (count // next_n) <= MAX_REQS
        and 1 <= next_n <= MAX_ROWS
        and heads == HEADS
    ):
        return False
    from .sm103_support import is_sm103_device

    return is_sm103_device(device)


def full_logits_applies(
    q: torch.Tensor, q_scale: torch.Tensor, weights: torch.Tensor, pages: torch.Tensor
) -> bool:
    """Whether the input tensor layouts match the TMA MXFP4 paged-logits contract."""
    from .sm103_support import is_sm103_device

    rows = q.shape[0]
    return bool(
        rows > 0
        and q.is_cuda
        and is_sm103_device(q.device)
        and q.dim() == 3
        and q.shape[1:] == (HEADS, 64)
        and q.dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn)
        and q.is_contiguous()
        and q.data_ptr() % 16 == 0
        and q_scale.device == q.device
        and q_scale.dtype == torch.int32
        and q_scale.numel() == rows * HEADS
        and q_scale.is_contiguous()
        and weights.device == q.device
        and weights.dtype == torch.float32
        and weights.shape == (rows, HEADS)
        and weights.is_contiguous()
        and pages.device == q.device
        and pages.dim() == 4
        and pages.shape[0] > 0
        and pages.shape[1] == PAGE_ROWS
        and pages.stride(1) == 68
        and pages.stride(3) == 1
        and pages.data_ptr() % 16 == 0
        and pages.stride(0) % 16 == 0
    )


def full_logits_inputs_valid(
    table: torch.Tensor,
    context: torch.Tensor,
    out_width: int,
    rows: int,
    num_reqs: int,
    device: torch.device,
    visible: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
) -> bool:
    """Whether table, context, and optional mask tensors satisfy ``full_logits_`` preconditions."""
    if not (
        context.is_cuda
        and context.device == device
        and context.dtype == torch.int32
        and context.is_contiguous()
        and context.numel() >= rows
        and table.is_cuda
        and table.device == device
        and table.dtype == torch.int32
    ):
        return False
    if num_reqs == 1:
        if not table.is_contiguous():
            return False
    elif table.dim() != 2 or table.shape[0] != num_reqs or table.stride(1) != 1:
        return False
    if valid is not None and visible is not None:
        return bool(
            valid.is_cuda
            and valid.device == device
            and valid.dim() == 2
            and valid.stride(1) == 1
            and valid.dtype in (torch.bool, torch.uint8)
            and valid.shape[0] >= rows
            and valid.shape[1] >= -(-out_width // PAGE_ROWS)
            and visible.is_cuda
            and visible.device == device
            and visible.dtype == torch.int32
            and visible.is_contiguous()
            and visible.numel() >= rows
        )
    return True


def page_tensor_map(pages: torch.Tensor) -> torch.Tensor:
    """Build or fetch the persistent 256-byte TMA descriptor buffer for ``pages``."""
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
            drv.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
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


def _device_sm_count(device: torch.device) -> int:
    idx = torch.cuda.current_device() if device.index is None else int(device.index)
    sm_count = _SM_COUNTS.get(idx)
    if sm_count is None:
        sm_count = max(1, int(torch.cuda.get_device_properties(idx).multi_processor_count))
        _SM_COUNTS[idx] = sm_count
    return sm_count


def _full_logits_launch_spec(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    weights: torch.Tensor,
    table: torch.Tensor,
    context: torch.Tensor,
    tmap_buf: torch.Tensor,
    out: torch.Tensor,
    visible: torch.Tensor | None,
    valid: torch.Tensor | None,
    table_len: int,
    table_stride: int,
    num_reqs: int,
    total_ctas: int,
    kv_stages: int,
    mask: bool,
) -> tuple[tuple, tuple]:
    from .kernel import _ptr, _stream

    rows_per_req = q.shape[0] // num_reqs
    key = ("full_logits", rows_per_req, num_reqs, total_ctas, kv_stages, mask, q.device.index)
    vis_t = visible if (mask and visible is not None) else context
    val_t = valid if (mask and valid is not None) else q
    args = (
        _ptr(q, torch.uint8, align=16),
        _ptr(sf_q, torch.int32, align=4),
        _ptr(weights, torch.float32, align=4),
        _ptr(table, torch.int32, align=4),
        _ptr(context, torch.int32, align=4),
        _ptr(tmap_buf, torch.int64, align=64),
        _ptr(out, torch.float32, align=4),
        _ptr(vis_t, torch.int32, align=4),
        _ptr(val_t, torch.uint8, align=1),
        int(table_len),
        int(table_stride),
        int(out.stride(0)),
        int(valid.stride(0) if (mask and valid is not None) else 0),
        int(out.shape[1]),
        _stream(q.device),
    )
    return key, args


def full_logits_capture_ready(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    context: torch.Tensor,
    visible: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    num_reqs: int = 1,
    num_ctas: int | None = None,
    kv_stages: int = 8,
) -> bool:
    """Whether the page tensor map and TVM-FFI kernel specialization are cached for capture."""
    from .kernel import _launch_compiled

    rows = q.shape[0]
    if num_reqs < 1 or rows <= 0 or rows % num_reqs != 0:
        return False
    tmap_key = (pages.data_ptr(), pages.shape[0], pages.stride(0), pages.device.index)
    tmap_buf = _TENSOR_MAPS.get(tmap_key)
    if tmap_buf is None:
        return False
    total_ctas = _device_sm_count(q.device) if num_ctas is None else int(num_ctas)
    if total_ctas < num_reqs:
        return False
    mask = valid is not None and visible is not None
    table_len = table.numel() if num_reqs == 1 else table.shape[1]
    table_stride = 0 if num_reqs == 1 else table.stride(0)
    # ``weights`` is a 4-byte-aligned FP32 CUDA tensor, matching ``out``'s TVM-FFI pointer signature.
    key, args = _full_logits_launch_spec(
        q,
        sf_q,
        weights,
        table,
        context,
        tmap_buf,
        weights,
        visible,
        valid,
        table_len,
        table_stride,
        num_reqs,
        total_ctas,
        kv_stages,
        mask,
    )
    return _launch_compiled(key, *args)


def full_logits_(
    q: torch.Tensor,
    sf_q: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    table: torch.Tensor,
    context: torch.Tensor,
    out: torch.Tensor,
    visible: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    num_ctas: int | None = None,
    kv_stages: int = 8,
    num_reqs: int = 1,
) -> torch.Tensor:
    """Compute bitwise-exact FP32 paged MQA logits into ``out`` across ``num_reqs`` requests.

    Args:
        q: Contiguous 16-byte aligned MXFP4 queries ``[rows, 32, 64]`` (uint8/int8/float8_e4m3fn).
        sf_q: Contiguous int32 query scale words ``[rows, 32]``.
        weights: Contiguous float32 per-head weights ``[rows, 32]``.
        pages: Native 16-byte aligned index pages ``[P, 64, 1, 68]``.
        table: Int32 page table ``[L]`` (single request) or row-major ``[num_reqs, L]``.
        context: Contiguous int32 context lengths ``[>=rows]``.
        out: Row-major float32 output logits ``[rows, width]``.
        visible: Optional contiguous int32 visible lengths ``[>=rows]`` for in-kernel masking.
        valid: Optional row-major bool/uint8 page validity ``[>=rows, >=ceil(width / 64)]``.
        num_ctas: Optional CTA count (defaults to the device SM count; must be ``>= num_reqs``).
        kv_stages: Number of asynchronous TMA KV pipeline stages.
        num_reqs: Number of requests packed into ``rows`` (``rows % num_reqs == 0``).
    """
    from .kernel import _launch

    rows = q.shape[0]
    if num_reqs < 1 or rows % num_reqs != 0:
        raise ValueError(f"CSA2 full logits: rows={rows} must be a multiple of num_reqs={num_reqs}")
    rows_per_req = rows // num_reqs
    if q.shape[1:] != (HEADS, 64) or sf_q.shape != (rows, HEADS) or weights.shape != (rows, HEADS):
        raise ValueError("CSA2 full logits: [rows, 32, 64] queries, [rows, 32] scales and weights")
    if q.data_ptr() % 16 != 0:
        raise ValueError("CSA2 full logits: 16-byte aligned queries required")
    if weights.dtype != torch.float32 or sf_q.dtype != torch.int32 or out.dtype != torch.float32:
        raise ValueError("CSA2 full logits: FP32 weights / logits, int32 query scales")
    for t, name in ((q, "q"), (sf_q, "sf_q"), (weights, "weights"), (context, "context")):
        if not t.is_contiguous():
            raise ValueError(f"CSA2 full logits: {name} must be contiguous")
    if pages.stride(1) != 68 or pages.stride(3) != 1 or pages.shape[1] != PAGE_ROWS:
        raise ValueError("CSA2 full logits: native [P, 64, 1, 68] index pages")
    if out.dim() != 2 or out.shape[0] != rows or out.stride(1) != 1:
        raise ValueError("CSA2 full logits: row-major [rows, width] logits required")
    if context.dtype != torch.int32 or context.numel() < rows or table.dtype != torch.int32:
        raise ValueError("CSA2 full logits: int32 context lengths and page table required")
    mask = valid is not None and visible is not None
    if mask and (
        valid.dim() != 2
        or valid.stride(1) != 1
        or valid.dtype not in (torch.bool, torch.uint8)
        or valid.shape[0] < rows
        or valid.shape[1] < -(-out.shape[1] // PAGE_ROWS)
        or visible.dtype != torch.int32
        or not visible.is_contiguous()
        or visible.numel() < rows
    ):
        raise ValueError("CSA2 full logits: row-major page validity and int32 visible lengths")
    if num_reqs == 1:
        if not table.is_contiguous():
            raise ValueError("CSA2 full logits: 1-request table must be contiguous")
        table_len = table.numel()
        table_stride = 0
    else:
        if table.dim() != 2 or table.shape[0] != num_reqs or table.stride(1) != 1:
            raise ValueError(
                f"CSA2 full logits: expected row-major [num_reqs, L] table, got {tuple(table.shape)}"
            )
        table_len = table.shape[1]
        table_stride = table.stride(0)

    total_ctas = _device_sm_count(q.device) if num_ctas is None else int(num_ctas)
    if total_ctas < num_reqs:
        raise ValueError(f"CSA2 full logits: num_ctas={total_ctas} must be >= num_reqs={num_reqs}")
    tmap_buf = page_tensor_map(pages)
    key, args = _full_logits_launch_spec(
        q,
        sf_q,
        weights,
        table,
        context,
        tmap_buf,
        out,
        visible,
        valid,
        table_len,
        table_stride,
        num_reqs,
        total_ctas,
        kv_stages,
        mask,
    )
    _launch(
        key,
        lambda: _kernel_class()(
            rows_per_req,
            total_ctas,
            kv_stages=kv_stages,
            mask=mask,
            num_reqs=num_reqs,
        ),
        *args,
    )
    return out
