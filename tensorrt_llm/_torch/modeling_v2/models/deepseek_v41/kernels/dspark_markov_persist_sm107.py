# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 persistent DSpark Markov chain for a replicated draft head: all K positions of ``CompactTPArgmax``'s loop in
one launch, with the W2 argmax kernel's bias GEMM and argmax and ``markov_chain.py``'s tagged exchange."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.attention.kernels.blackwell.dspark.markov_chain import (
    _entry,
    _entry_tag,
    _key_index,
    _warp_max_key,
)
from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel import (
    _asm,
    _tma_desc,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
)
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels._ptx import (
    _fence_proxy_async_smem,
    _sts_v4,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    ld_shared_v4_u32,
    mbar_wait,
    not_le_f32,
    tmem_ld_x16_issue,
    tmem_wait_ld,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels.w2_argmax import (
    bf16x2_filter16_only,
)

# TRTLLM_ENABLE_PDL, read once at import: no per-call environment read on the forward path.
_ENABLE_PDL = get_env_enable_pdl()

_INDEX_BITS = 18
_INDEX_MASK = (1 << _INDEX_BITS) - 1
_TAG_MOD = (1 << 14) - 1
_ABS_MASK = 0x7FFFFFFF
_F32_INF_BITS = 0x7F800000
_EVICT_LAST = 0x14F0000000000000


@dsl_user_op
def exact_argmax16_tree(
    best_in: Float32,
    id_in: Int32,
    c0_global: Int32,
    global_vocab: Int32,
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
    b4: Uint32,
    b5: Uint32,
    b6: Uint32,
    b7: Uint32,
    t0: Float32,
    t1: Float32,
    t2: Float32,
    t3: Float32,
    t4: Float32,
    t5: Float32,
    t6: Float32,
    t7: Float32,
    t8: Float32,
    t9: Float32,
    t10: Float32,
    t11: Float32,
    t12: Float32,
    t13: Float32,
    t14: Float32,
    t15: Float32,
    *,
    loc=None,
    ip=None,
):
    """``exact_argmax16_update``'s choice (first NaN, else first maximum, lowest id) by a 4-level pairwise tree over
    ``fp32(base) + fp32(bf16(acc))``, the running (best, id) as the left operand."""
    f32 = T.f32()
    i32 = T.i32()
    args = (
        [
            Float32(best_in).ir_value(loc=loc, ip=ip),
            Int32(id_in).ir_value(loc=loc, ip=ip),
            Int32(c0_global).ir_value(loc=loc, ip=ip),
            Int32(global_vocab).ir_value(loc=loc, ip=ip),
        ]
        + [Uint32(b).ir_value(loc=loc, ip=ip) for b in (b0, b1, b2, b3, b4, b5, b6, b7)]
        + [
            Float32(t).ir_value(loc=loc, ip=ip)
            for t in (t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15)
        ]
    )
    L = [
        "{",
        ".reg .f32 v<16>, w<8>, x<4>, y<2>, zz, bf, bb;",
        ".reg .s32 i<16>, j<8>, k<4>, m<2>, ii, bi;",
        ".reg .b32 hp;",
        ".reg .b16 q0, q1, h0, h1, z;",
        ".reg .f32 f0, f1, g0, g1;",
        ".reg .pred pg, pn, pt;",
        "mov.b16 z, 0;",
    ]
    for j in range(8):
        L += [
            f"cvt.rn.bf16x2.f32 hp, ${15 + 2 * j}, ${14 + 2 * j};",
            f"mov.b32 {{q0, q1}}, ${6 + j};",
            "mov.b32 {h0, h1}, hp;",
            "mov.b32 f0, {z, q0};",
            "mov.b32 f1, {z, q1};",
            "mov.b32 g0, {z, h0};",
            "mov.b32 g1, {z, h1};",
            f"add.rn.f32 v{2 * j}, f0, g0;",
            f"add.rn.f32 v{2 * j + 1}, f1, g1;",
            f"add.s32 i{2 * j}, $4, {2 * j};",
            f"add.s32 i{2 * j + 1}, $4, {2 * j + 1};",
        ]

    def pref(dv, di, lv, li, rv, ri):
        return [
            f"setp.gtu.f32 pg, {rv}, {lv};",
            f"setp.num.f32 pn, {lv}, {lv};",
            "and.pred pt, pg, pn;",
            f"selp.f32 {dv}, {rv}, {lv}, pt;",
            f"selp.s32 {di}, {ri}, {li}, pt;",
        ]

    for j in range(8):
        L += pref(f"w{j}", f"j{j}", f"v{2 * j}", f"i{2 * j}", f"v{2 * j + 1}", f"i{2 * j + 1}")
    for j in range(4):
        L += pref(f"x{j}", f"k{j}", f"w{2 * j}", f"j{2 * j}", f"w{2 * j + 1}", f"j{2 * j + 1}")
    for j in range(2):
        L += pref(f"y{j}", f"m{j}", f"x{2 * j}", f"k{2 * j}", f"x{2 * j + 1}", f"k{2 * j + 1}")
    L += pref("zz", "ii", "y0", "m0", "y1", "m1")
    # the running best on the left; the sentinel (id == global_vocab) always takes the chunk's
    L += [
        "mov.f32 bf, $2;",
        "mov.s32 bi, $3;",
        "setp.gtu.f32 pg, zz, bf;",
        "setp.num.f32 pn, bf, bf;",
        "and.pred pt, pg, pn;",
        "setp.eq.s32 pg, bi, $5;",
        "or.pred pt, pt, pg;",
        "selp.f32 $0, zz, bf, pt;",
        "selp.s32 $1, ii, bi, pt;",
        "}",
    ]
    res_ty = llvm.StructType.get_literal([f32, i32])
    cons = "=f,=r,f,r,r,r," + ",".join(["r"] * 8 + ["f"] * 16)
    res = _asm(args, "\n".join(L), cons, result=res_ty, loc=loc, ip=ip, pure=True)
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def tma3_load_hint(atom, dst, mbar, c0, c1, c2, policy: Int64, *, loc=None, ip=None):
    _asm(
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            _tma_desc(atom, loc, ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [$0], [$1, {$3, $4, $5}], [$2], $6;",
        "r, l, r, r, r, r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            result=T.i32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def _st_relaxed_b64(addr: Int64, value: Int64, *, loc=None, ip=None) -> None:
    _asm(
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_b64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b64 $0, [$1];",
            "=l,l,~{memory}",
            result=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_s32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_s64(addr: Int64, value: Int64, *, loc=None, ip=None) -> None:
    _asm(
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        "st.global.b64 [$0], $1;",
        "l,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b64 $0, [$1];",
            "=l,l",
            result=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_v4(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@cute.jit
def _await_entry(addr: Int64, tag: Int32) -> Int64:
    entry = _ld_relaxed_b64(addr)
    while _entry_tag(entry) != tag:
        entry = _ld_relaxed_b64(addr)
    return entry


@cute.jit
def _is_nan_bits(bits: Int32) -> cutlass.Boolean:
    return (bits & Int32(_ABS_MASK)) > Int32(_F32_INF_BITS)


@cute.jit
def _okey_bits(b: Int32) -> Int32:
    """Int32 ordered as the argmax prefers values: NaN highest, -0.0 equal to +0.0."""
    bits = b
    if bits == Int32(-2147483648):
        bits = Int32(0)
    if bits < Int32(0):
        bits = bits ^ Int32(_ABS_MASK)
    if _is_nan_bits(b):
        bits = Int32(_ABS_MASK)
    return bits


@cute.jit
def _entry_key(entry: Int64) -> Int64:
    """The int64 whose maximum over candidates is the argmax's choice (smaller id on ties)."""
    ok = _okey_bits(Int32(entry & Int64(0xFFFFFFFF)))
    idx = Int32((entry >> 32) & Int64(_INDEX_MASK))
    return (Int64(ok) << 32) | (Int64(0xFFFFFFFF) - Int64(idx))


_KEY_MIN = -(1 << 63)


class DSparkMarkovPersistentSM107:
    """All ``k_pos`` positions of ``B <= 64`` rows in one launch of ``n_units >= B`` co-resident CTAs; ``ws`` is an
    int64 workspace zeroed once: ``[flag, rows, pad x 14, entries[k_pos][128][n_units], winners[k_pos][128]]``, with
    ``rows`` the last launch's ``B``."""

    def __init__(self, vocab: int, k_pos: int, n_units: int, use_pdl: bool = True):
        assert vocab % 128 == 0 and vocab < (1 << _INDEX_BITS)
        assert 1 <= k_pos <= 8
        self.vocab = vocab
        self.k_pos = k_pos
        self.n_units = n_units
        self.n_tiles = vocab // 128
        # one TMA copy per stage: a whole W2 tile (all four 64-wide K blocks) or a whole base tile
        self.b_stages = 2
        self.base_stages = 2
        self.t_stages = 4
        self.use_pdl = use_pdl

    @staticmethod
    def workspace_words(k_pos: int, n_units: int) -> int:
        return 16 + k_pos * 128 * n_units + k_pos * 128

    @cute.jit
    def __call__(
        self,
        w2_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        base_ptr: cute.Pointer,
        bonus_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        B: Int32,
        base_stride: Int64,
        stream: cuda_drv.CUstream,
    ):
        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        # 3D views (64-wide block, rows, blocks): one copy = a whole W2 tile, or a whole 64-row base tile
        b_ten = cute.make_tensor(w2_ptr, cute.make_layout((self.vocab, 64, 4), stride=(256, 1, 64)))
        b_box = cute.tile_to_shape(k128, (128, 64, 4), (0, 1, 2))
        base_ten = cute.make_tensor(
            base_ptr,
            cute.make_layout((B, 64, self.k_pos * self.vocab // 64), stride=(base_stride, 1, 64)),
        )
        base_box = cute.tile_to_shape(k128, (64, 64, 2), (0, 1, 2))
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), b_ten, b_box, (128, 64, 4)
        )
        base_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), base_ten, base_box, (64, 64, 2)
        )
        mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 128),
        )
        self.kernel(b_atom, base_atom, mma, w1_ptr, bonus_ptr, out_ptr, ws_ptr, B).launch(
            grid=[self.n_units, 1, 1],
            block=[18 * 32, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        b_atom: cute.CopyAtom,
        base_atom: cute.CopyAtom,
        mma: cute.TiledMma,
        w1_ptr: cute.Pointer,
        bonus_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        B: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        u, _, _ = cute.arch.block_idx()
        tid = warp * 32 + lane

        V = self.vocab
        KP = self.k_pos
        NU = self.n_units
        B_STAGES = self.b_stages
        BASE_STAGES = self.base_stages
        T_STAGES = self.t_stages
        BR = 64
        B_BYTES = 128 * 256 * 2
        BASE_BYTES = BR * 128 * 2
        A_FULL = 0
        B_FULL = 1
        B_EMPTY = B_FULL + B_STAGES
        BASE_FULL = B_EMPTY + B_STAGES
        BASE_EMPTY = BASE_FULL + BASE_STAGES
        T_FULL = BASE_EMPTY + BASE_STAGES
        T_EMPTY = T_FULL + T_STAGES
        NUM_BARS = T_EMPTY + T_STAGES
        NE = 16  # epilogue warps: TMEM lane quarter = warp % 4, 32-column group = warp // 4
        TMA_WARP = NE
        MMA_WARP = NE + 1
        NT = NE * 32

        smem = SmemAllocator()
        bars = smem.allocate_array(Int64, NUM_BARS, byte_alignment=8)
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
        sMergeVal = smem.allocate_array(Float32, 8 * 128, byte_alignment=16)
        sMergeId = smem.allocate_array(Int32, 8 * 128, byte_alignment=16)
        sTok = smem.allocate_array(Int32, 128, byte_alignment=16)
        sRed = smem.allocate_array(Int64, 16, byte_alignment=16)
        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        a_layout = cute.tile_to_shape(k128, (128, 64, 4), (0, 1, 2))
        b_layout = cute.tile_to_shape(k128, (128, 64, B_STAGES * 4), (0, 1, 2))
        sA = smem.allocate_tensor(BFloat16, a_layout.outer, 1024, a_layout.inner)
        sB = smem.allocate_tensor(BFloat16, b_layout.outer, 1024, b_layout.inner)
        sBase = smem.allocate_array(cutlass.Uint8, BASE_STAGES * BASE_BYTES, byte_alignment=1024)

        if warp == 0:
            if lane == 0:
                cute.arch.mbarrier_init(bars + A_FULL, NE)
                for s in cutlass.range_constexpr(B_STAGES):
                    cute.arch.mbarrier_init(bars + B_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + B_EMPTY + s, 1)
                for s in cutlass.range_constexpr(BASE_STAGES):
                    cute.arch.mbarrier_init(bars + BASE_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + BASE_EMPTY + s, NE)
                for s in cutlass.range_constexpr(T_STAGES):
                    cute.arch.mbarrier_init(bars + T_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + T_EMPTY + s, NE)
                cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(512, tmem_holder)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05_before_thread_sync()
        if (warp == TMA_WARP) & (lane == 0):
            cpasync.prefetch_descriptor(b_atom)
            cpasync.prefetch_descriptor(base_atom)
        cute.arch.sync_threads()
        tcgen05_after_thread_sync()

        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
        tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]
        thr_mma = mma.get_slice(0)
        tCrA = mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = mma.make_fragment_B(thr_mma.partition_B(sB))
        tC_layout = mma.make_fragment_C(mma.partition_shape_C((128, 128))).layout

        base_n = Int32(self.n_tiles // NU)
        rem_n = Int32(self.n_tiles - self.n_tiles // NU * NU)
        nt_start = u * base_n + (u if u < rem_n else rem_n)
        nt_count = base_n + (Int32(1) if u < rem_n else Int32(0))
        nt_end = nt_start + nt_count

        ws = ws_ptr.toint()
        ent_base = ws + Int64(16 * 8)
        win_base = ent_base + Int64(KP * 128 * NU * 8)

        if warp == TMA_WARP:
            if lane == 0:
                b_base = sB.iterator.toint()
                sbase = sBase.toint()
                wpol = Int64(_EVICT_LAST)
                bpol = Int64(0x12F0000000000000)
                # W2 never depends on the predecessor: the first tile's chunks go before the PDL wait
                k_it = Int32(0)
                it = Int32(0)
                for p in cutlass.range_constexpr(KP):
                    for nt in cutlass.range(nt_start, nt_end, unroll=1):
                        bs = k_it % B_STAGES
                        if k_it >= B_STAGES:
                            mbar_wait((bars + B_EMPTY + bs).toint(), (k_it // B_STAGES - 1) & 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + bs, B_BYTES)
                        tma3_load_hint(
                            b_atom,
                            b_base + bs * B_BYTES,
                            (bars + B_FULL + bs).toint(),
                            Int32(0),
                            nt * 128,
                            Int32(0),
                            wpol,
                        )
                        k_it = k_it + 1
                        if cutlass.const_expr(p == 0 and self.use_pdl):
                            if it == 0:
                                griddepcontrol_wait()
                        ms = it % BASE_STAGES
                        if it >= BASE_STAGES:
                            mbar_wait((bars + BASE_EMPTY + ms).toint(), (it // BASE_STAGES - 1) & 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + BASE_FULL + ms, BASE_BYTES)
                        blk0 = (p * V + nt * 128) // 64
                        tma3_load_hint(
                            base_atom,
                            sbase + ms * BASE_BYTES,
                            (bars + BASE_FULL + ms).toint(),
                            Int32(0),
                            Int32(0),
                            blk0,
                            bpol,
                        )
                        it = it + 1
        elif warp == MMA_WARP:
            it = Int32(0)
            k_it = Int32(0)
            for p in cutlass.range_constexpr(KP):
                mbar_wait((bars + A_FULL).toint(), p & 1)
                tcgen05_after_thread_sync()
                for nt in cutlass.range(nt_start, nt_end, unroll=1):
                    ts = it % T_STAGES
                    if it >= T_STAGES:
                        mbar_wait((bars + T_EMPTY + ts).toint(), (it // T_STAGES - 1) & 1)
                    tC = cute.make_tensor(tmem_ptr + ts * 128, tC_layout)
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    bs = k_it % B_STAGES
                    mbar_wait((bars + B_FULL + bs).toint(), (k_it // B_STAGES) & 1)
                    tcgen05_after_thread_sync()
                    for kk in cutlass.range_constexpr(4):
                        for kb in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma,
                                tC,
                                tCrA[None, None, kb, kk],
                                tCrB[None, None, kb, bs * 4 + kk],
                                tC,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(bars + B_EMPTY + bs)
                    k_it = k_it + 1
                    with cute.arch.elect_one():
                        tcgen05.commit(bars + T_FULL + ts)
                    it = it + 1
        else:
            # ---- the 16 epilogue warps: latent gather, per-tile argmax, exchange ----
            a_base = sA.iterator.toint()
            w1 = w1_ptr.toint()
            # Read the epoch after the PDL wait: a dependent launch must see its predecessor's epoch advance, or its
            # stale tag leaves the exchange waiting forever.
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            flag = _ld_relaxed_s32(ws)
            tag = flag + 1
            # Rows that left the batch get tag 0, which no launch awaits, so no wrapped tag can match them.
            prev_rows = _ld_relaxed_s32(ws + Int64(8))
            if prev_rows > B:
                if tid < (prev_rows - B) * KP:
                    _st_relaxed_b64(
                        ent_base + Int64((((tid % KP) * 128 + B + tid // KP) * NU + u) * 8),
                        Int64(0),
                    )
                if (u >= B) & (u < prev_rows) & (tid < KP):
                    _st_relaxed_b64(win_base + Int64((tid * 128 + u) * 8), Int64(0))
            # position 0's tokens: the bonus rows (rows >= B embed as zeros)
            if tid < 128:
                t0 = Int32(-1)
                if tid < B:
                    t0 = Int32(_ld_s64(bonus_ptr.toint() + Int64(tid) * Int64(8)))
                sTok[tid] = t0
            cute.arch.barrier(barrier_id=1, number_of_threads=NT)
            for i in cutlass.range_constexpr(128 * 32 // NT):
                idx = tid + i * NT
                r = idx // 32
                c = idx % 32
                # A rows 64..127 repeat rows 0..63, so all 16 epilogue warps cover the B <= 64 rows
                tok = sTok[r % 64]
                dst = a_base + (c // 8) * 16384 + r * 128 + (((c % 8) ^ (r % 8)) * 16)
                if (tok >= 0) & (tok < V):
                    v = _ld_nc_v4(w1 + Int64(tok) * Int64(512) + Int64(c * 16))
                    _sts_v4(dst, v[0], v[1], v[2], v[3])
                else:
                    _sts_v4(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            _fence_proxy_async_smem()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(bars + A_FULL)

            quarter = warp % 4
            cg = warp // 4
            r_loc = quarter * 32 + lane  # TMEM lane
            lane_addr = (quarter * 32) << 16
            drow = r_loc % 64  # the data row (lanes 64..127 repeat 0..63)
            # this thread's 16 columns of every tile: [16 chunk, 16 chunk + 16)
            chunk = cg * 2 + quarter // 2
            r_in_8 = drow % 8
            # base tile in shared memory: 2 blocks of 64 columns x BR rows (SW128)
            s_row_off = (
                sBase.toint() + (chunk // 4) * (BR * 128) + (drow // 8) * 1024 + r_in_8 * 128
            )
            q0c = (chunk % 4) * 2
            slot = cg * 2 + quarter // 2  # merge slot of this thread
            owner = (slot == 0) & (r_loc < 64)
            it = Int32(0)
            for p in cutlass.range_constexpr(KP):
                best = Float32(-math.inf)
                best_id = Int32(V)
                for nt in cutlass.range(nt_start, nt_end, unroll=1):
                    ts = it % T_STAGES
                    ms = it % BASE_STAGES
                    mbar_wait((bars + T_FULL + ts).toint(), (it // T_STAGES) & 1)
                    mbar_wait((bars + BASE_FULL + ms).toint(), (it // BASE_STAGES) & 1)
                    tcgen05_after_thread_sync()
                    col_base = nt * 128 + chunk * 16
                    box_row = s_row_off + ms * BASE_BYTES
                    tv = tmem_ld_x16_issue(tmem_base + ts * 128 + chunk * 16 + lane_addr)
                    b_lo = ld_shared_v4_u32(box_row + ((q0c ^ r_in_8) * 16))
                    b_hi = ld_shared_v4_u32(box_row + (((q0c + 1) ^ r_in_8) * 16))
                    tmem_wait_ld()
                    cmax_up = bf16x2_filter16_only(
                        b_lo[0],
                        b_lo[1],
                        b_lo[2],
                        b_lo[3],
                        b_hi[0],
                        b_hi[1],
                        b_hi[2],
                        b_hi[3],
                        tv[0],
                        tv[1],
                        tv[2],
                        tv[3],
                        tv[4],
                        tv[5],
                        tv[6],
                        tv[7],
                        tv[8],
                        tv[9],
                        tv[10],
                        tv[11],
                        tv[12],
                        tv[13],
                        tv[14],
                        tv[15],
                    )
                    if (best_id == V) | ((best == best) & (not_le_f32(cmax_up, best) != 0)):
                        best, best_id = exact_argmax16_tree(
                            best,
                            best_id,
                            col_base,
                            Int32(V),
                            b_lo[0],
                            b_lo[1],
                            b_lo[2],
                            b_lo[3],
                            b_hi[0],
                            b_hi[1],
                            b_hi[2],
                            b_hi[3],
                            tv[0],
                            tv[1],
                            tv[2],
                            tv[3],
                            tv[4],
                            tv[5],
                            tv[6],
                            tv[7],
                            tv[8],
                            tv[9],
                            tv[10],
                            tv[11],
                            tv[12],
                            tv[13],
                            tv[14],
                            tv[15],
                        )
                    tcgen05_before_thread_sync()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(bars + T_EMPTY + ts)
                        cute.arch.mbarrier_arrive(bars + BASE_EMPTY + ms)
                    it = it + 1
                # merge the column slots into slot 0 (a total order: the merge order does not matter)
                NSLOT = 8
                if not owner:
                    if slot > 0:
                        sMergeVal[slot * 128 + drow] = best
                        sMergeId[slot * 128 + drow] = best_id
                cute.arch.barrier(barrier_id=1, number_of_threads=NT)
                if owner:
                    if drow < B:
                        for g in cutlass.range_constexpr(1, NSLOT):
                            v1 = sMergeVal[g * 128 + drow]
                            i1 = sMergeId[g * 128 + drow]
                            a_num = best == best
                            b_num = v1 == v1
                            b_nan = not b_num
                            sm = i1 < best_id
                            take1 = (
                                (a_num & b_nan)
                                | ((not a_num) & b_nan & sm)
                                | (a_num & b_num & ((v1 > best) | ((v1 == best) & sm)))
                            )
                            if take1:
                                best = v1
                                best_id = i1
                        _st_relaxed_b64(
                            ent_base + Int64(((p * 128 + drow) * NU + u) * 8),
                            _entry(best, best_id, tag),
                        )
                # level 1: CTA u (< B) reduces row u over every CTA's entry and publishes the winner and the token
                if u < B:
                    key = Int64(_KEY_MIN)
                    if tid < NU:
                        e = _await_entry(ent_base + Int64(((p * 128 + u) * NU + tid) * 8), tag)
                        key = _entry_key(e)
                    key = _warp_max_key(key)
                    if lane == 0:
                        sRed[warp] = key
                    cute.arch.barrier(barrier_id=1, number_of_threads=NT)
                    if tid == 0:
                        best_key = sRed[0]
                        for w in cutlass.range_constexpr(1, NE):
                            kw = sRed[w]
                            if kw > best_key:
                                best_key = kw
                        wid = _key_index(best_key)
                        win = (
                            (Int64(tag) << _INDEX_BITS) | (Int64(wid) & Int64(_INDEX_MASK))
                        ) << 32
                        _st_relaxed_b64(win_base + Int64((p * 128 + u) * 8), win)
                        tok_out = Int64(-1)
                        if wid < V:
                            tok_out = Int64(wid)
                        _st_global_s64(
                            out_ptr.toint() + (Int64(u) * Int64(KP) + Int64(p)) * Int64(8), tok_out
                        )
                if cutlass.const_expr(p + 1 < KP):
                    # level 2: every CTA reads the B winners and gathers the next latent rows
                    if tid < B:
                        e = _await_entry(win_base + Int64((p * 128 + tid) * 8), tag)
                        sTok[tid] = Int32((e >> 32) & Int64(_INDEX_MASK))
                    cute.arch.barrier(barrier_id=1, number_of_threads=NT)
                    for i in cutlass.range_constexpr(128 * 32 // NT):
                        idx = tid + i * NT
                        r = idx // 32
                        c = idx % 32
                        if r % 64 < B:
                            tok = sTok[r % 64]
                            dst = a_base + (c // 8) * 16384 + r * 128 + (((c % 8) ^ (r % 8)) * 16)
                            if tok < V:
                                v = _ld_nc_v4(w1 + Int64(tok) * Int64(512) + Int64(c * 16))
                                _sts_v4(dst, v[0], v[1], v[2], v[3])
                            else:
                                _sts_v4(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                    _fence_proxy_async_smem()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(bars + A_FULL)
            # CTA 0 advances the epoch: every CTA read it before its first entry, which CTA 0 has consumed
            if (u == 0) & (tid == 0):
                nf = flag + 1
                if nf >= Int32(_TAG_MOD):
                    nf = Int32(0)
                _st_relaxed_s32(ws + Int64(8), B)
                _st_relaxed_s32(ws, nf)

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
        cute.arch.sync_threads()
        if warp == MMA_WARP:
            cute.arch.dealloc_tmem(tmem_ptr, 512)


DSparkMarkovPersistentSM107.kernel.set_name_prefix(
    DSparkMarkovPersistentSM107.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ----------------------------------------------------------------------------------------------- torch launcher
_COMPILED: dict = {}
_WORKSPACES: dict = {}
#: Draft block sizes and rows the launcher serves, where the kernel beats the loop (it takes any k_pos in 1..8).
BLOCKS = (4, 5)
MAX_ROWS = 64


def supported(base, w2, w1, bonus) -> bool:
    """Layouts the kernel reads: ``base [B, K, V]`` BF16 contiguous, ``w2`` / ``w1 [V, 256]`` BF16 contiguous, ``bonus``
    int64 [B], V a multiple of 128 below 2^18, 1 <= B <= MAX_ROWS, K in BLOCKS, everything 16-byte aligned."""
    import torch

    if base.dim() != 3 or w2.dim() != 2 or w1.dim() != 2 or bonus.dim() != 1:
        return False
    b, k, v = base.shape
    return (
        base.is_cuda
        and w2.is_cuda
        and w1.is_cuda
        and bonus.is_cuda
        and base.dtype == w2.dtype == w1.dtype == torch.bfloat16
        and bonus.dtype == torch.int64
        and 1 <= b <= MAX_ROWS
        and k in BLOCKS
        and v % 128 == 0
        and v < (1 << _INDEX_BITS)
        and w2.shape == (v, 256)
        and w1.shape == (v, 256)
        and bonus.shape == (b,)
        and base.is_contiguous()
        and w2.is_contiguous()
        and w1.is_contiguous()
        and bonus.is_contiguous()
        and all(t.data_ptr() % 16 == 0 for t in (base, w2, w1))
    )


def _units(device) -> int:
    import torch

    return min(256, torch.cuda.get_device_properties(device).multi_processor_count)


def workspace(device, k_pos: int):
    """The launch's exchange workspace (zeroed once per device and block size; the kernel's tags keep it valid across
    launches). Allocate before a CUDA-graph capture (the draft's eager warm-up does)."""
    import torch

    key = (device.index if device.index is not None else torch.cuda.current_device(), k_pos)
    ws = _WORKSPACES.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate the DSpark Markov workspace before CUDA graph capture")
        units = _units(device)
        ws = torch.zeros(
            DSparkMarkovPersistentSM107.workspace_words(k_pos, units),
            dtype=torch.int64,
            device=device,
        )
        _WORKSPACES[key] = ws
    return ws


def markov_chain(base, w2, w1, bonus):
    """The ``K`` Markov positions of every row of ``base [B, K, V]`` in one launch: int64 tokens ``[B, K]`` (-1 where a
    row has no candidate), the loop's ids (see the module docstring)."""
    import torch
    from cutlass.cute.runtime import make_ptr as _make_ptr

    b, k, v = base.shape
    dev = base.device
    units = _units(dev)
    ws = workspace(dev, k)
    out = torch.empty((b, k), dtype=torch.int64, device=dev)
    use_pdl = _ENABLE_PDL
    key = (v, k, units, use_pdl)
    fn = _COMPILED.get(key)
    args = (
        _make_ptr(BFloat16, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        _make_ptr(BFloat16, w1.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        _make_ptr(BFloat16, base.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        _make_ptr(cutlass.Int64, bonus.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
        _make_ptr(cutlass.Int64, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
        _make_ptr(cutlass.Int64, ws.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
        Int32(b),
        Int64(k * v),
        cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile DSparkMarkovPersistentSM107 before CUDA graph capture")
        kern = DSparkMarkovPersistentSM107(v, k, units, use_pdl=use_pdl)
        fn = cute.compile(kern, *args)
        _COMPILED[key] = fn
    fn(*args)
    return out
