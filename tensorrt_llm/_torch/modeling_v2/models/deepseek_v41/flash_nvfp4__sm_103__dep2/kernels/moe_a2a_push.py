# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's two-rank fence dispatch (prepare + `moeA2ADispatchKernel`) in 128-token tiles on SM107: the same rows,
routes, counters and flags, from a persistent work-stealing grid with bulk copies instead of one CTA per token."""

from __future__ import annotations

from functools import cache
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

TILE = 128  # tokens per tile, one thread each
STAGES = 3  # bulk-copy stages of the large payloads
EP = 2
_ENABLE_PDL = get_env_enable_pdl()


def _asm(result, args, body, constraints, loc, ip, side_effects=True):
    return llvm.inline_asm(
        result,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        body,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int64(addr)], "ld.global.nc.s32 $0, [$1];", "=r,l", loc, ip, False))


@dsl_user_op
def _ldg(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int64(addr)], "ld.global.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _ldg_volatile(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int64(addr)], "ld.volatile.global.s32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _ldg_nc_v2(addr, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        False,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _stg(addr, v, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Int32(v)], "st.global.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def _stg_cs(addr, v, *, loc=None, ip=None):
    _asm(None, [Int64(addr), Int32(v)], "st.global.cs.s32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def _stg_v2(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Int32(w0), Int32(w1)],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _stg_v2_cs(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr), Int32(w0), Int32(w1)],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _lds(addr, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [Int32(addr)], "ld.shared.s32 $0, [$1];", "=r,r", loc, ip))


@dsl_user_op
def _sts(addr, v, *, loc=None, ip=None):
    _asm(None, [Int32(addr), Int32(v)], "st.shared.s32 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def _fence_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm(None, [], "trap;", "", loc, ip)


@dsl_user_op
def _atom_add_relaxed(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr), Int32(val)],
            "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _atom_add_acq_rel(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr), Int32(val)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _atom_load_acquire_gpu(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr)],
            "atom.acquire.gpu.global.add.s32 $0, [$1], 0;",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _atom_exch_release_sys(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr), Int32(val)],
            "atom.release.sys.global.exch.b32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _atom_load_acquire_sys(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr)],
            "atom.acquire.sys.global.add.s32 $0, [$1], 0;",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _warp_inclusive_scan(val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [Int32(val)],
            "{\n.reg .s32 x, t;\n.reg .pred p;\n"
            "mov.s32 x, $1;\n"
            "shfl.sync.up.b32 t|p, x, 1, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
            "shfl.sync.up.b32 t|p, x, 2, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
            "shfl.sync.up.b32 t|p, x, 4, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
            "shfl.sync.up.b32 t|p, x, 8, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
            "shfl.sync.up.b32 t|p, x, 16, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
            "mov.s32 $0, x;\n}",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _mbar_init(bar, count, *, loc=None, ip=None):
    _asm(
        None, [Int32(bar), Int32(count)], "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r", loc, ip
    )


@dsl_user_op
def _mbar_expect_tx(bar, size, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(size)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _mbar_wait(bar, phase, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(bar), Int32(phase)],
        "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n"
        "@!P1 bra LAB_WAIT;\n}",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _bulk_g2s(smem_addr, gmem_addr, nbytes, bar, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(smem_addr), Int64(gmem_addr), Int32(nbytes), Int32(bar)],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _bulk_s2g(gmem_addr, smem_addr, nbytes, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(gmem_addr), Int32(smem_addr), Int32(nbytes)],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "", loc, ip)


@dsl_user_op
def _bulk_wait_read_1(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.wait_group.read 1;", "", loc, ip)


@dsl_user_op
def _bulk_wait_all(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.wait_group 0;", "", loc, ip)


def smem_bytes(row_bytes: Tuple[int, int, int, int], stage_rows: int) -> int:
    """Shared memory of one CTA: the large payloads' stages, their barriers, the tile's destinations and its scan."""
    stage = -(-stage_rows * (row_bytes[0] + row_bytes[1]) // 128) * 128
    return STAGES * stage + 32 + 2 * TILE * 4 + 80


def supported(row_bytes: Tuple[int, int, int, int]) -> bool:
    """Payload rows the kernel moves: two bulk-copied ones of 16-byte multiples, then two of 4-byte multiples."""
    b0, b1, b2, b3 = row_bytes
    return b0 >= 16 and b0 % 16 == 0 and b1 >= 16 and b1 % 16 == 0 and b2 % 4 == 0 and b3 % 4 == 0


@cache
def _prep(use_pdl: bool):
    """The engine's prepare: the next round, the token counter and send counters cleared, the next parity's receive
    counters at -1, and the tile counter cleared."""

    @cute.kernel
    def push_dispatch_prepare(flag: Int64, counter: Int64, send: Int64, recv: Int64, tiles: Int64):
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_wait()
        if tid == Int32(0):
            nxt = _ldg(flag) + Int32(1)
            _stg(flag, nxt)
            _stg(counter, Int32(0))
            _stg(tiles, Int32(0))
            parity = (((nxt - Int32(1)) >> Int32(1)) & Int32(1)) ^ Int32(1)
            for r in cutlass.range_constexpr(EP):
                _stg(send + Int64(r * 4), Int32(0))
                _stg(recv + Int64((parity * Int32(EP) + Int32(r)) * Int32(4)), Int32(-1))
        cute.arch.sync_threads()
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def launch(flag: Int64, counter: Int64, send: Int64, recv: Int64, tiles: Int64, stream):
        push_dispatch_prepare(flag, counter, send, recv, tiles).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=use_pdl
        )

    return cute.compile(launch, *([Int64(0)] * 5), _stream())


@cache
def _push(row_bytes: Tuple[int, int, int, int], top_k: int, stage_rows: int, use_pdl: bool):
    b0, b1, b2, b3 = row_bytes
    sub = stage_rows
    stage_b0 = sub * b0
    stage_bytes = -(-sub * (b0 + b1) // 128) * 128
    off_mbar = STAGES * stage_bytes
    off_own = off_mbar + 32
    off_peer = off_own + TILE * 4
    off_scan = off_peer + TILE * 4
    total_smem = smem_bytes(row_bytes, stage_rows)
    n_v2_p2 = b2 // 8 if b2 % 8 == 0 else 0
    n_u32_p2 = 0 if b2 % 8 == 0 else b2 // 4
    n_v2_p3 = b3 // 8 if b3 % 8 == 0 else 0
    n_u32_p3 = 0 if b3 % 8 == 0 else b3 // 4

    @cute.kernel
    def push_dispatch_tiles(
        slots: Int64,
        ranks: Int64,
        indices: Int64,
        s0: Int64,
        o0: Int64,
        p0: Int64,
        s1: Int64,
        o1: Int64,
        p1: Int64,
        s2: Int64,
        o2: Int64,
        p2: Int64,
        s3: Int64,
        o3: Int64,
        p3: Int64,
        send: Int64,
        counter: Int64,
        flag: Int64,
        recv_own: Int64,
        recv_peer: Int64,
        flags_own: Int64,
        flags_peer: Int64,
        tiles: Int64,
        num_tokens: Int32,
        max_tokens: Int32,
        rank: Int32,
        num_experts: Int32,
        timeout_ns: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        peer = Int32(1) - rank
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = SmemAllocator()
        sbase = smem.allocate(total_smem, 128).toint()
        mbar_base = sbase + Int32(off_mbar)
        s_own = sbase + Int32(off_own)
        s_peer = sbase + Int32(off_peer)
        s_scan = sbase + Int32(off_scan)

        if tid == Int32(0):
            for s in cutlass.range_constexpr(STAGES):
                _mbar_init(mbar_base + Int32(s * 8), Int32(1))
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_wait()

        n_tiles = (num_tokens + Int32(TILE - 1)) // Int32(TILE)
        # contiguous expert windows of two equal halves (the engine's target rank)
        half = num_experts >> Int32(1)
        rank_base = rank * max_tokens
        n_cta_tokens = Int32(0)
        tma_stage = Int32(0)
        tma_phase = Int32(0)

        if tid == Int32(0):
            _sts(s_scan + Int32(64), _atom_add_relaxed(tiles, Int32(1)))
        cute.arch.sync_threads()
        tile_id = _lds(s_scan + Int32(64))

        while tile_id < n_tiles:
            t0 = tile_id * Int32(TILE)
            n_valid = num_tokens - t0
            if n_valid > Int32(TILE):
                n_valid = Int32(TILE)
            n_cta_tokens = n_cta_tokens + n_valid

            # routes: the first slot of each target rank sends; dense indices by a block scan
            t = t0 + tid
            tv = t < num_tokens
            first_own = Int32(top_k)
            first_peer = Int32(top_k)
            if tv:
                row = Int64(t) * Int64(top_k * 4)
                for k in cutlass.range_constexpr(top_k):
                    e = _ldg_nc(slots + row + Int64(k * 4))
                    tr = Int32(-1)
                    if (e >= Int32(0)) & (e < num_experts):
                        tr = cutlass.select_(e < half, Int32(0), Int32(1))
                    if (tr == rank) & (first_own == Int32(top_k)):
                        first_own = Int32(k)
                    if (tr == peer) & (first_peer == Int32(top_k)):
                        first_peer = Int32(k)

            so = cutlass.select_(first_own < Int32(top_k), Int32(1), Int32(0))
            sp = cutlass.select_(first_peer < Int32(top_k), Int32(1), Int32(0))
            inc_o = _warp_inclusive_scan(so)
            inc_p = _warp_inclusive_scan(sp)
            if lane == Int32(31):
                _sts(s_scan + warp * Int32(4), inc_o)
                _sts(s_scan + Int32(16) + warp * Int32(4), inc_p)
            cute.arch.sync_threads()

            if tid == Int32(0):
                wo0 = _lds(s_scan)
                wo1 = _lds(s_scan + Int32(4))
                wo2 = _lds(s_scan + Int32(8))
                wo3 = _lds(s_scan + Int32(12))
                wp0 = _lds(s_scan + Int32(16))
                wp1 = _lds(s_scan + Int32(20))
                wp2 = _lds(s_scan + Int32(24))
                wp3 = _lds(s_scan + Int32(28))
                bo = _atom_add_relaxed(send + Int64(rank) * Int64(4), wo0 + wo1 + wo2 + wo3)
                bp = _atom_add_relaxed(send + Int64(peer) * Int64(4), wp0 + wp1 + wp2 + wp3)
                _sts(s_scan + Int32(32), bo)
                _sts(s_scan + Int32(36), bo + wo0)
                _sts(s_scan + Int32(40), bo + wo0 + wo1)
                _sts(s_scan + Int32(44), bo + wo0 + wo1 + wo2)
                _sts(s_scan + Int32(48), bp)
                _sts(s_scan + Int32(52), bp + wp0)
                _sts(s_scan + Int32(56), bp + wp0 + wp1)
                _sts(s_scan + Int32(60), bp + wp0 + wp1 + wp2)
            cute.arch.sync_threads()

            idx_o = _lds(s_scan + Int32(32) + warp * Int32(4)) + (inc_o - so)
            idx_p = _lds(s_scan + Int32(48) + warp * Int32(4)) + (inc_p - sp)
            _sts(
                s_own + tid * Int32(4),
                cutlass.select_(so != Int32(0), rank_base + idx_o, Int32(-1)),
            )
            _sts(
                s_peer + tid * Int32(4),
                cutlass.select_(sp != Int32(0), rank_base + idx_p, Int32(-1)),
            )
            if tv:
                row = Int64(t) * Int64(top_k * 4)
                for k in cutlass.range_constexpr(top_k):
                    is_o = Int32(k) == first_own
                    is_p = Int32(k) == first_peer
                    _stg(
                        ranks + row + Int64(k * 4),
                        cutlass.select_(is_o, rank, cutlass.select_(is_p, peer, Int32(-1))),
                    )
                    _stg(
                        indices + row + Int64(k * 4),
                        cutlass.select_(is_o, idx_o, cutlass.select_(is_p, idx_p, Int32(-1))),
                    )
            cute.arch.sync_threads()

            # warp 0: the large payloads through shared memory; warps 1-3: the small ones
            if warp == Int32(0):
                if tid == Int32(0):
                    n_subs = (n_valid + Int32(sub - 1)) // Int32(sub)
                    sub_in = Int32(0)
                    st_in = tma_stage
                    prime = cutlass.select_(n_subs < Int32(2), n_subs, Int32(2))
                    while sub_in < prime:
                        r0 = t0 + sub_in * Int32(sub)
                        cnt = n_valid - sub_in * Int32(sub)
                        if cnt > Int32(sub):
                            cnt = Int32(sub)
                        sb = sbase + st_in * Int32(stage_bytes)
                        mb = mbar_base + st_in * Int32(8)
                        _mbar_expect_tx(mb, cnt * Int32(b0 + b1))
                        _bulk_g2s(sb, s0 + Int64(r0) * Int64(b0), cnt * Int32(b0), mb)
                        _bulk_g2s(
                            sb + Int32(stage_b0), s1 + Int64(r0) * Int64(b1), cnt * Int32(b1), mb
                        )
                        sub_in = sub_in + Int32(1)
                        st_in = st_in + Int32(1)
                        if st_in == Int32(STAGES):
                            st_in = Int32(0)

                    sub_out = Int32(0)
                    while sub_out < n_subs:
                        r_off = sub_out * Int32(sub)
                        cnt = n_valid - r_off
                        if cnt > Int32(sub):
                            cnt = Int32(sub)
                        sb = sbase + tma_stage * Int32(stage_bytes)
                        mb = mbar_base + tma_stage * Int32(8)
                        _mbar_wait(mb, tma_phase)

                        o_first = _lds(s_own + r_off * Int32(4))
                        o_last = _lds(s_own + (r_off + cnt - Int32(1)) * Int32(4))
                        if (o_first >= Int32(0)) & (o_last == o_first + cnt - Int32(1)):
                            _bulk_s2g(o0 + Int64(o_first) * Int64(b0), sb, cnt * Int32(b0))
                            _bulk_s2g(
                                o1 + Int64(o_first) * Int64(b1),
                                sb + Int32(stage_b0),
                                cnt * Int32(b1),
                            )
                        else:
                            # one copy per run of consecutive destination rows
                            i = Int32(0)
                            while i < cnt:
                                od_i = _lds(s_own + (r_off + i) * Int32(4))
                                if od_i >= Int32(0):
                                    j = i + Int32(1)
                                    go = Int32(1)
                                    while (j < cnt) & (go != Int32(0)):
                                        od_j = _lds(s_own + (r_off + j) * Int32(4))
                                        if od_j == od_i + (j - i):
                                            j = j + Int32(1)
                                        else:
                                            go = Int32(0)
                                    n_run = j - i
                                    _bulk_s2g(
                                        o0 + Int64(od_i) * Int64(b0),
                                        sb + i * Int32(b0),
                                        n_run * Int32(b0),
                                    )
                                    _bulk_s2g(
                                        o1 + Int64(od_i) * Int64(b1),
                                        sb + Int32(stage_b0) + i * Int32(b1),
                                        n_run * Int32(b1),
                                    )
                                    i = j
                                else:
                                    i = i + Int32(1)

                        p_first = _lds(s_peer + r_off * Int32(4))
                        p_last = _lds(s_peer + (r_off + cnt - Int32(1)) * Int32(4))
                        if (p_first >= Int32(0)) & (p_last == p_first + cnt - Int32(1)):
                            _bulk_s2g(p0 + Int64(p_first) * Int64(b0), sb, cnt * Int32(b0))
                            _bulk_s2g(
                                p1 + Int64(p_first) * Int64(b1),
                                sb + Int32(stage_b0),
                                cnt * Int32(b1),
                            )
                        else:
                            i = Int32(0)
                            while i < cnt:
                                pd_i = _lds(s_peer + (r_off + i) * Int32(4))
                                if pd_i >= Int32(0):
                                    j = i + Int32(1)
                                    go = Int32(1)
                                    while (j < cnt) & (go != Int32(0)):
                                        pd_j = _lds(s_peer + (r_off + j) * Int32(4))
                                        if pd_j == pd_i + (j - i):
                                            j = j + Int32(1)
                                        else:
                                            go = Int32(0)
                                    n_run = j - i
                                    _bulk_s2g(
                                        p0 + Int64(pd_i) * Int64(b0),
                                        sb + i * Int32(b0),
                                        n_run * Int32(b0),
                                    )
                                    _bulk_s2g(
                                        p1 + Int64(pd_i) * Int64(b1),
                                        sb + Int32(stage_b0) + i * Int32(b1),
                                        n_run * Int32(b1),
                                    )
                                    i = j
                                else:
                                    i = i + Int32(1)

                        _bulk_commit()
                        # the stage read by the copy before this one is free again
                        _bulk_wait_read_1()

                        if sub_in < n_subs:
                            r0 = t0 + sub_in * Int32(sub)
                            cnt_in = n_valid - sub_in * Int32(sub)
                            if cnt_in > Int32(sub):
                                cnt_in = Int32(sub)
                            sb_in = sbase + st_in * Int32(stage_bytes)
                            mb_in = mbar_base + st_in * Int32(8)
                            _mbar_expect_tx(mb_in, cnt_in * Int32(b0 + b1))
                            _bulk_g2s(sb_in, s0 + Int64(r0) * Int64(b0), cnt_in * Int32(b0), mb_in)
                            _bulk_g2s(
                                sb_in + Int32(stage_b0),
                                s1 + Int64(r0) * Int64(b1),
                                cnt_in * Int32(b1),
                                mb_in,
                            )
                            sub_in = sub_in + Int32(1)
                            st_in = st_in + Int32(1)
                            if st_in == Int32(STAGES):
                                st_in = Int32(0)

                        sub_out = sub_out + Int32(1)
                        tma_stage = tma_stage + Int32(1)
                        if tma_stage == Int32(STAGES):
                            tma_stage = Int32(0)
                            tma_phase = tma_phase ^ Int32(1)
            else:
                w_idx = tid - Int32(32)
                while w_idx < n_valid:
                    od = _lds(s_own + w_idx * Int32(4))
                    pd = _lds(s_peer + w_idx * Int32(4))
                    if (od >= Int32(0)) | (pd >= Int32(0)):
                        src = Int64(t0 + w_idx)
                        od64 = Int64(od)
                        pd64 = Int64(pd)
                        for k in cutlass.range_constexpr(n_v2_p2):
                            off = Int64(k * 8)
                            a0, a1 = _ldg_nc_v2(s2 + src * Int64(b2) + off)
                            if od >= Int32(0):
                                _stg_v2(o2 + od64 * Int64(b2) + off, a0, a1)
                            if pd >= Int32(0):
                                _stg_v2_cs(p2 + pd64 * Int64(b2) + off, a0, a1)
                        for k in cutlass.range_constexpr(n_u32_p2):
                            off = Int64(k * 4)
                            a0 = _ldg_nc(s2 + src * Int64(b2) + off)
                            if od >= Int32(0):
                                _stg(o2 + od64 * Int64(b2) + off, a0)
                            if pd >= Int32(0):
                                _stg_cs(p2 + pd64 * Int64(b2) + off, a0)
                        for k in cutlass.range_constexpr(n_v2_p3):
                            off = Int64(k * 8)
                            c0, c1 = _ldg_nc_v2(s3 + src * Int64(b3) + off)
                            if od >= Int32(0):
                                _stg_v2(o3 + od64 * Int64(b3) + off, c0, c1)
                            if pd >= Int32(0):
                                _stg_v2_cs(p3 + pd64 * Int64(b3) + off, c0, c1)
                        for k in cutlass.range_constexpr(n_u32_p3):
                            off = Int64(k * 4)
                            c0 = _ldg_nc(s3 + src * Int64(b3) + off)
                            if od >= Int32(0):
                                _stg(o3 + od64 * Int64(b3) + off, c0)
                            if pd >= Int32(0):
                                _stg_cs(p3 + pd64 * Int64(b3) + off, c0)
                    w_idx = w_idx + Int32(TILE - 32)

            cute.arch.sync_threads()
            if tid == Int32(0):
                _sts(s_scan + Int32(64), _atom_add_relaxed(tiles, Int32(1)))
            cute.arch.sync_threads()
            tile_id = _lds(s_scan + Int32(64))

        # drain the bulk copies, fence every thread's stores, then the completion ticket and the handshake
        if tid == Int32(0):
            _bulk_wait_all()
        _fence_sys()
        cute.arch.sync_threads()

        if tid == Int32(0):
            publish = Int32(0)
            if num_tokens == Int32(0):
                if bid == Int32(0):
                    publish = Int32(1)
            else:
                if n_cta_tokens > Int32(0):
                    done = _atom_add_acq_rel(counter, n_cta_tokens) + n_cta_tokens
                    if done == num_tokens:
                        publish = Int32(1)
            if publish != Int32(0):
                round_flag = _ldg(flag)
                parity = ((round_flag - Int32(1)) >> Int32(1)) & Int32(1)
                cnt_own = _atom_load_acquire_gpu(send + Int64(rank) * Int64(4))
                cnt_peer = _atom_load_acquire_gpu(send + Int64(peer) * Int64(4))
                _stg(recv_own + Int64(parity * Int32(EP) + rank) * Int64(4), cnt_own)
                _stg(recv_peer + Int64(parity * Int32(EP) + rank) * Int64(4), cnt_peer)
                _fence_sys()
                _atom_exch_release_sys(flags_own + Int64(rank) * Int64(4), round_flag)
                _atom_exch_release_sys(flags_peer + Int64(rank) * Int64(4), round_flag)
                deadline = _globaltimer() + timeout_ns
                seen = _ldg_volatile(flags_own + Int64(peer) * Int64(4))
                while seen != round_flag:
                    if _globaltimer() > deadline:
                        _trap()
                    seen = _ldg_volatile(flags_own + Int64(peer) * Int64(4))
                _atom_load_acquire_sys(flags_own + Int64(peer) * Int64(4))
        cute.arch.sync_threads()
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def launch(
        slots: Int64,
        ranks: Int64,
        indices: Int64,
        s0: Int64,
        o0: Int64,
        p0: Int64,
        s1: Int64,
        o1: Int64,
        p1: Int64,
        s2: Int64,
        o2: Int64,
        p2: Int64,
        s3: Int64,
        o3: Int64,
        p3: Int64,
        send: Int64,
        counter: Int64,
        flag: Int64,
        recv_own: Int64,
        recv_peer: Int64,
        flags_own: Int64,
        flags_peer: Int64,
        tiles: Int64,
        num_tokens: Int32,
        max_tokens: Int32,
        rank: Int32,
        num_experts: Int32,
        timeout_ns: Int64,
        grid: Int32,
        stream,
    ):
        push_dispatch_tiles(
            slots, ranks, indices, s0, o0, p0, s1, o1, p1, s2, o2, p2, s3, o3, p3, send, counter, flag,
            recv_own, recv_peer, flags_own, flags_peer, tiles, num_tokens, max_tokens, rank, num_experts,
            timeout_ns,
        ).launch(grid=[grid, 1, 1], block=[TILE, 1, 1], stream=stream, use_pdl=use_pdl)  # fmt: skip

    return cute.compile(
        launch, *([Int64(0)] * 23), *([Int32(1)] * 4), Int64(1), Int32(1), _stream()
    )


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


_TILE_COUNTERS = {}


def _tile_counter(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    counter = _TILE_COUNTERS.get(index)
    # MV2-EXCEPTION(kernel): one work-stealing counter per device, allocated at load (`prewarm`) and kept, so a captured
    # dispatch keeps addressing it.
    if counter is None:
        counter = _TILE_COUNTERS[index] = torch.zeros(1, dtype=torch.int32, device=device)
    return counter


def prewarm(row_bytes: Tuple[int, int, int, int], top_k: int, stage_rows: int) -> None:
    """Compile both kernels and allocate the tile counter on the current device (load time, before any capture)."""
    _prep(_ENABLE_PDL)
    _push(tuple(row_bytes), top_k, stage_rows, _ENABLE_PDL)
    _tile_counter(torch.device("cuda", torch.cuda.current_device()))


def launch(
    own: torch.Tensor,
    other: torch.Tensor,
    layout,
    recv_offsets,
    payloads,
    slots: torch.Tensor,
    max_tokens: int,
    rank: int,
    num_experts: int,
    top_k: int,
    timeout_s: float,
    grid: int,
    stage_rows: int,
) -> None:
    """Prepare and run one dispatch on the current stream. `own` / `other`: this rank's and the peer's workspace rows
    (uint8); `layout`: the workspace's byte offsets; `recv_offsets`: each payload's receive region."""
    row_bytes = tuple(p.shape[1] * p.element_size() for p in payloads)
    num_tokens = slots.shape[0]
    base_own, base_other = own.data_ptr(), other.data_ptr()
    tiles = _tile_counter(own.device)
    stream = _stream()
    _prep(_ENABLE_PDL)(
        Int64(base_own + layout.flag),
        Int64(base_own + layout.counter),
        Int64(base_own + layout.send),
        Int64(base_own + layout.recv),
        Int64(tiles.data_ptr()),
        stream,
    )
    rows = []
    for p, off in zip(payloads, recv_offsets):
        src = p.data_ptr() if num_tokens else base_own + off
        rows += [Int64(src), Int64(base_own + off), Int64(base_other + off)]
    _push(row_bytes, top_k, stage_rows, _ENABLE_PDL)(
        Int64(slots.data_ptr()),
        Int64(base_own + layout.ranks),
        Int64(base_own + layout.indices),
        *rows,
        Int64(base_own + layout.send),
        Int64(base_own + layout.counter),
        Int64(base_own + layout.flag),
        Int64(base_own + layout.recv),
        Int64(base_other + layout.recv),
        Int64(base_own + layout.flags),
        Int64(base_other + layout.flags),
        Int64(tiles.data_ptr()),
        Int32(num_tokens),
        Int32(max_tokens),
        Int32(rank),
        Int32(num_experts),
        Int64(int(timeout_s * 1e9)),
        Int32(min(grid, -(-num_tokens // TILE)) if num_tokens else 1),
        stream,
    )
