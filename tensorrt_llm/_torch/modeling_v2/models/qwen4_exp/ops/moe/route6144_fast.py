# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized 128-bit 64-CTA `ids32` routing front (`v6b`):
- Supports `expanded_p2e=True` (Blackwell CUTEDSL) AND `expanded_p2e=False` (trtllm-gen)
- Supports `NL = 32` (512->512) AND `NL = 34` (`EPLB-544`, +2 redundant slots/rank via 2-warp scan!)
- Supports `skip_pass1=True` (`DISP2K_INLINE_PASS1=1`, reading `part[64, NL]` filled inline by
  `_a2a_disp_poll_kernel` -> COMPLETELY DELETES ALL 48 `_route6144_pass1_kernel` = `-0.071 ms`!!)."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_route_front__decode import (
    max_num_tiles,
)


@dsl_user_op
def _ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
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
def _ldg_v4(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_i32(addr: Int64, v: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _s_atom_add(saddr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [saddr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
            "atom.shared.add.s32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.kernel
def _route6144_pass1_kernel(
    ids_base: Int64,
    part_base: Int64,
    local_off: Int32,
    ROWS: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    NL: cutlass.Constexpr[int],
    NCTA: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    smem = cutlass.utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(Int32, cute.make_layout((128,)), byte_alignment=16)
    if tidx < NL:
        s_cnt[tidx] = Int32(0)
    cute.arch.sync_threads()

    s_cnt_addr = Int32(s_cnt.iterator.toint())
    CH4: cutlass.Constexpr = (ROWS * K) // (NCTA * 4)
    NIT: cutlass.Constexpr = (CH4 + 255) // 256
    base4 = bidx * Int32(CH4)
    for _it in cutlass.range_constexpr(NIT):
        idx4 = tidx + Int32(_it * 256)
        if idx4 < CH4:
            v0, v1, v2, v3 = _ldg_v4(ids_base + Int64(base4 + idx4) * 16)
            for v in (v0, v1, v2, v3):
                e = v - local_off
                if e >= 0:
                    if e < NL:
                        _ = _s_atom_add(s_cnt_addr + e * 4, Int32(1))
    cute.arch.sync_threads()

    if tidx < NL:
        _stg_i32(part_base + Int64(bidx * Int32(NL) + tidx) * 4, s_cnt[tidx])
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _route6144_pass2_kernel(
    ids_base: Int64,
    part_base: Int64,
    tab_base: Int64,
    local_off: Int32,
    ROWS: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    NL: cutlass.Constexpr[int],
    TILE: cutlass.Constexpr[int],
    NCTA: cutlass.Constexpr[int],
    MAX_CTAS: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EXPANDED_P2E: cutlass.Constexpr[bool],
    EARLY: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(EARLY):
            cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    OFF_P2T: cutlass.Constexpr = ROWS * K
    OFF_CTE: cutlass.Constexpr = OFF_P2T + (MAX_CTAS + 1) * TILE
    OFF_CTL: cutlass.Constexpr = OFF_CTE + MAX_CTAS
    OFF_NCT: cutlass.Constexpr = OFF_CTL + MAX_CTAS
    OFF_NPD: cutlass.Constexpr = OFF_NCT + 1

    smem = cutlass.utils.SmemAllocator()
    s_cur = smem.allocate_tensor(Int32, cute.make_layout((128,)), byte_alignment=16)
    s_wt = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

    if cutlass.const_expr(NL <= 32):
        if tidx < 32:
            e = tidx
            pre = Int32(0)
            tot = Int32(0)
            n_t = Int32(0)
            if e < NL:
                for c in cutlass.range_constexpr(NCTA):
                    v = _ldg_i32(part_base + Int64(c * NL + e) * 4)
                    if Int32(c) < bidx:
                        pre = pre + v
                    tot = tot + v
                n_t = (tot + Int32(TILE - 1)) // Int32(TILE)
            excl_t = n_t
            for off in (1, 2, 4, 8, 16):
                sh = cute.arch.shuffle_sync_up(excl_t, off)
                if e >= off:
                    excl_t = excl_t + sh
            tot_ctas = cute.arch.shuffle_sync(excl_t, NL - 1)
            if e < NL:
                cta0 = excl_t - n_t
                base_row = cta0 * Int32(TILE)
                s_cur[e] = base_row + pre
                if bidx == 0:
                    if e == 0:
                        _stg_i32(tab_base + Int64(OFF_NCT) * 4, tot_ctas)
                        _stg_i32(tab_base + Int64(OFF_NPD) * 4, tot_ctas * Int32(TILE))
                    for k_c in cutlass.range(n_t, unroll=1):
                        cid = cta0 + k_c
                        _stg_i32(tab_base + Int64(OFF_CTE + cid) * 4, e)
                        _stg_i32(
                            tab_base + Int64(OFF_CTL + cid) * 4,
                            cutlass.min((cid + Int32(1)) * Int32(TILE), base_row + tot),
                        )
        cute.arch.sync_threads()
    else:
        # Multi-warp scan supporting NL in 33..128 (2 warps if NL<=64, 4 warps if NL<=128)
        N_SCAN_W: cutlass.Constexpr = 2 if NL <= 64 else 4
        N_SCAN_T: cutlass.Constexpr = N_SCAN_W * 32
        lane = tidx & Int32(31)
        warp = tidx >> Int32(5)
        pre = Int32(0)
        tot = Int32(0)
        n_t = Int32(0)
        if tidx < NL:
            e = tidx
            for c in cutlass.range_constexpr(NCTA):
                v = _ldg_i32(part_base + Int64(c * NL + e) * 4)
                if Int32(c) < bidx:
                    pre = pre + v
                tot = tot + v
            n_t = (tot + Int32(TILE - 1)) // Int32(TILE)
        inc = n_t
        if tidx < N_SCAN_T:
            for off in (1, 2, 4, 8, 16):
                sh = cute.arch.shuffle_sync_up(inc, off)
                if lane >= off:
                    inc = inc + sh
            if lane == 31:
                s_wt[warp] = inc
        cute.arch.sync_threads()
        if tidx < NL:
            e = tidx
            w_base = Int32(0)
            for wk in cutlass.range_constexpr(N_SCAN_W):
                if Int32(wk) < warp:
                    w_base = w_base + s_wt[wk]
            cta0 = w_base + inc - n_t
            base_row = cta0 * Int32(TILE)
            s_cur[e] = base_row + pre
            if bidx == 0:
                if e == 0:
                    tot_ctas = Int32(0)
                    for wk in cutlass.range_constexpr(N_SCAN_W):
                        tot_ctas = tot_ctas + s_wt[wk]
                    _stg_i32(tab_base + Int64(OFF_NCT) * 4, tot_ctas)
                    _stg_i32(tab_base + Int64(OFF_NPD) * 4, tot_ctas * Int32(TILE))
                for k_c in cutlass.range(n_t, unroll=1):
                    cid = cta0 + k_c
                    _stg_i32(tab_base + Int64(OFF_CTE + cid) * 4, e)
                    _stg_i32(
                        tab_base + Int64(OFF_CTL + cid) * 4,
                        cutlass.min((cid + Int32(1)) * Int32(TILE), base_row + tot),
                    )
        cute.arch.sync_threads()

    s_cur_addr = Int32(s_cur.iterator.toint())
    CH4: cutlass.Constexpr = (ROWS * K) // (NCTA * 4)
    NIT: cutlass.Constexpr = (CH4 + 255) // 256
    base4 = bidx * Int32(CH4)
    for _it in cutlass.range_constexpr(NIT):
        idx4 = tidx + Int32(_it * 256)
        if idx4 < CH4:
            g4 = (base4 + idx4) * Int32(4)
            v0, v1, v2, v3 = _ldg_v4(ids_base + Int64(base4 + idx4) * 16)
            outs = []
            vs = [v0, v1, v2, v3]
            for j in cutlass.range_constexpr(4):
                e = vs[j] - local_off
                p = Int32(-1)
                if e >= 0:
                    if e < NL:
                        p = _s_atom_add(s_cur_addr + e * 4, Int32(1))
                        if cutlass.const_expr(EXPANDED_P2E):
                            _stg_i32(tab_base + Int64(OFF_P2T + p) * 4, g4 + Int32(j))
                        else:
                            _stg_i32(tab_base + Int64(OFF_P2T + p) * 4, (g4 + Int32(j)) // Int32(K))
                outs.append(p)
            _stg_v4(tab_base + Int64(g4) * 4, outs[0], outs[1], outs[2], outs[3])
    if cutlass.const_expr(PDL and not EARLY):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _r1_entry(
    ids_base: Int64,
    part_base: Int64,
    local_off: Int32,
    stream: cuda.CUstream,
    ROWS: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    NL: cutlass.Constexpr[int],
    NCTA: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    _route6144_pass1_kernel(ids_base, part_base, local_off, ROWS, K, NL, NCTA, PDL).launch(
        grid=(NCTA, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=PDL
    )


@cute.jit
def _r2_entry(
    ids_base: Int64,
    part_base: Int64,
    tab_base: Int64,
    local_off: Int32,
    stream: cuda.CUstream,
    ROWS: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    NL: cutlass.Constexpr[int],
    TILE: cutlass.Constexpr[int],
    NCTA: cutlass.Constexpr[int],
    MAX_CTAS: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EXPANDED_P2E: cutlass.Constexpr[bool],
    EARLY: cutlass.Constexpr[bool],
):
    _route6144_pass2_kernel(
        ids_base,
        part_base,
        tab_base,
        local_off,
        ROWS,
        K,
        NL,
        TILE,
        NCTA,
        MAX_CTAS,
        PDL,
        EXPANDED_P2E,
        EARLY,
    ).launch(grid=(NCTA, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=PDL)


_CACHE: dict = {}
_PART_BUFS: dict = {}


def get_part_buf(device: torch.device, num_local: int, ncta: int = 64) -> torch.Tensor:
    device = torch.device(device)
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = ("cuda", dev_idx, ncta, num_local)
    else:
        key = (device.type, device.index, ncta, num_local)
    p = _PART_BUFS.get(key)
    if p is None:
        p = torch.zeros((ncta, num_local), dtype=torch.int32, device=device)
        _PART_BUFS[key] = p
    return p


def route6144_ids32_fast(
    ids: torch.Tensor,
    tables: torch.Tensor,
    tile: int,
    local_offset: int,
    num_local: int,
    ncta: int = 64,
    expanded_p2e: bool = False,
    skip_pass1: bool = False,
    part_buf: torch.Tensor | None = None,
    early: bool = False,
):
    """Drop-in vectorized 128-bit 64-CTA routing front (`NL=32/34`, `expanded_p2e=True` for CUTEDSL,
    `skip_pass1=True` when `disp_poll` already populated `part_buf[64, NL]` inline!)."""
    if skip_pass1 and part_buf is None:
        raise ValueError("route6144_ids32_fast requires part_buf when skip_pass1=True")
    assert ids.is_cuda and tables.is_cuda and ids.device == tables.device
    assert ids.dtype == torch.int32 and tables.dtype == torch.int32
    assert ids.dim() == 2 and ids.is_contiguous() and tables.is_contiguous()
    assert ids.data_ptr() % 16 == 0 and tables.data_ptr() % 16 == 0
    rows, k = int(ids.shape[0]), int(ids.shape[1])
    assert (rows * k) % (ncta * 4) == 0 and 1 <= num_local <= 128
    dev_idx = ids.device.index if ids.device.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl())
    early_b = bool(early) and pdl
    key = (dev_idx, rows, k, num_local, tile, ncta, pdl, bool(expanded_p2e), early_b)
    pair = _CACHE.get(key)
    if part_buf is not None:
        assert (
            part_buf.is_cuda
            and part_buf.device == ids.device
            and part_buf.dtype == torch.int32
            and part_buf.is_contiguous()
            and tuple(part_buf.shape) == (ncta, num_local)
        )
        part = part_buf
    else:
        part = get_part_buf(ids.device, num_local, ncta)
    if pair is None:
        max_ctas = max_num_tiles(rows, k, num_local, tile)
        with torch.cuda.device(ids.device):
            cutlass.cuda.initialize_cuda_context(dev_idx)
            st0 = cuda.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
            f1 = cute.compile(
                _r1_entry,
                Int64(ids.data_ptr()),
                Int64(part.data_ptr()),
                Int32(local_offset),
                st0,
                rows,
                k,
                num_local,
                ncta,
                pdl,
                options="--enable-tvm-ffi",
            )
            f2 = cute.compile(
                _r2_entry,
                Int64(ids.data_ptr()),
                Int64(part.data_ptr()),
                Int64(tables.data_ptr()),
                Int32(local_offset),
                st0,
                rows,
                k,
                num_local,
                tile,
                ncta,
                max_ctas,
                pdl,
                bool(expanded_p2e),
                early_b,
                options="--enable-tvm-ffi",
            )
        pair = (f1, f2)
        _CACHE[key] = pair
    f1, f2 = pair
    st = cuda.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
    if not skip_pass1:
        f1(ids.data_ptr(), part.data_ptr(), int(local_offset), st)
    f2(ids.data_ptr(), part.data_ptr(), tables.data_ptr(), int(local_offset), st)
