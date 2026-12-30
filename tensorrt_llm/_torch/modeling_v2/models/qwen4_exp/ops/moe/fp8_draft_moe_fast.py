# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""A2-v3 (T6-Real): End-to-end 100% GPU, CUDA-graph-safe Fused FP8 Block-Scale Draft MoE
combining:
  - 2.5 us CuTe DSL zero-global-atomic 2-pass `route_draft_cute` (`grid=(32,)`, SMEM prefix + tile builder)
  - 37.3 us flat-tile Triton SM103 FP8 1x128x128 `FC1 + SwiGLU + 1x128 FP8 quant` (eliminates
`activationDeepSeek 50.5 us`!)
  - 18.8 us flat-tile Triton SM103 FP8 1x128x128 `FC2 * weight` directly to BF16
  - 4.7 us zero-atomic token-major BF16 finalize
Total end-to-end: ~69 us/L (0.207 ms / 3L) vs `fp8_block_scale_moe_runner` 111.3 us/L (0.334 ms /
3L) -> `-0.127 ms/step`!"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import Float32, Int32, Int64, const_expr

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op,
)


@cute.kernel
def _draft_r1_k(
    ids_base: Int64,
    part_base: Int64,
    tok_cnt_base: Int64,
    M_IN: Int32,
    LOCAL_OFF: Int32,
    CHUNK: cutlass.Constexpr[int],
    LOCAL_E: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],  # noqa: E501
):
    """Pass 1 (`grid = (N_CHUNKS,)`, `block = (128,)`): each CTA handles `CHUNK` tokens (`<= 128`).
    Counts per-token local hits `tok_cnt[t]` and per-expert counts `part[cta, 0..31]` in SMEM (ZERO global atomics!)."""
    cta, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    scnt = smem.allocate_tensor(Int32, cute.make_layout((LOCAL_E,), stride=(1,)), byte_alignment=16)
    if tidx < LOCAL_E:
        scnt[tidx] = Int32(0)
    if const_expr(PDL):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    cute.arch.sync_threads()

    mIds = cute.make_tensor(
        cute.make_ptr(Int32, ids_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN, K), stride=(K, 1)),
    )  # noqa: E501
    mTokCnt = cute.make_tensor(
        cute.make_ptr(Int32, tok_cnt_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN,), stride=(1,)),
    )  # noqa: E501
    mPart = cute.make_tensor(
        cute.make_ptr(Int32, part_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((32, LOCAL_E), stride=(LOCAL_E, 1)),
    )  # noqa: E501

    if tidx < CHUNK:
        t = cta * Int32(CHUNK) + tidx
        if t < M_IN:
            c_t = Int32(0)
            for k in cutlass.range_constexpr(K):
                loc = mIds[t, k] - LOCAL_OFF
                if (loc >= Int32(0)) & (loc < Int32(LOCAL_E)):
                    c_t = c_t + Int32(1)
                    cute.arch.atomic_add(scnt.iterator + loc, Int32(1))
            mTokCnt[t] = c_t
    cute.arch.sync_threads()
    if tidx < LOCAL_E:
        mPart[cta, tidx] = scnt[tidx]


@cute.kernel
def _draft_r2_k(
    ids_base: Int64,
    wts_base: Int64,
    part_base: Int64,
    tok_ids_base: Int64,
    tok_wts_base: Int64,
    tok_map_base: Int64,
    tile_exp_base: Int64,
    tile_m0_base: Int64,
    tile_mcnt_base: Int64,
    num_mtiles_base: Int64,
    M_IN: Int32,
    LOCAL_OFF: Int32,
    N_CHUNKS: cutlass.Constexpr[int],
    CHUNK: cutlass.Constexpr[int],
    LOCAL_E: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    """Pass 2 (`grid = (N_CHUNKS,)`, `block = (128,)`, PDL behind Pass 1):
    Warp 0 computes exact `s_off[0..31]` from `part[0..N_CHUNKS-1, 0..31]` (and CTA 0 writes flat M-tile schedule!);
    then `CHUNK` threads scatter their tokens in parallel using SMEM atomic cursors (ZERO global atomics!)!"""
    cta, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    soff = smem.allocate_tensor(Int32, cute.make_layout((LOCAL_E,), stride=(1,)), byte_alignment=16)
    stot = smem.allocate_tensor(Int32, cute.make_layout((LOCAL_E,), stride=(1,)), byte_alignment=16)
    swt_e = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)
    swt_t = smem.allocate_tensor(Int32, cute.make_layout((4,), stride=(1,)), byte_alignment=16)
    if const_expr(PDL):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

    mPart = cute.make_tensor(
        cute.make_ptr(Int32, part_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((N_CHUNKS, LOCAL_E), stride=(LOCAL_E, 1)),
    )  # noqa: E501
    mIds = cute.make_tensor(
        cute.make_ptr(Int32, ids_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN, K), stride=(K, 1)),
    )  # noqa: E501
    mWts = cute.make_tensor(
        cute.make_ptr(cutlass.BFloat16, wts_base, cute.AddressSpace.gmem, assumed_align=2),
        cute.make_layout((M_IN, K), stride=(K, 1)),
    )  # noqa: E501
    mTokIds = cute.make_tensor(
        cute.make_ptr(Int32, tok_ids_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN * K,), stride=(1,)),
    )  # noqa: E501
    mTokWts = cute.make_tensor(
        cute.make_ptr(Float32, tok_wts_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN * K,), stride=(1,)),
    )  # noqa: E501
    mTokMap = cute.make_tensor(
        cute.make_ptr(Int32, tok_map_base, cute.AddressSpace.gmem, assumed_align=4),
        cute.make_layout((M_IN, K), stride=(K, 1)),
    )  # noqa: E501

    # Multi-warp scan supporting LOCAL_E in (32, 64, 128)!
    N_SCAN_W: cutlass.Constexpr = (LOCAL_E + 31) // 32
    N_SCAN_T: cutlass.Constexpr = N_SCAN_W * 32
    lane = tidx & Int32(31)
    warp = tidx >> Int32(5)
    tot_e = Int32(0)
    pre_c = Int32(0)
    if tidx < LOCAL_E:
        e = tidx
        for c in cutlass.range_constexpr(N_CHUNKS):
            v = mPart[c, e]
            if Int32(c) < cta:
                pre_c = pre_c + v
            tot_e = tot_e + v
    nt = (tot_e + Int32(BM - 1)) // Int32(BM)
    inc_e = tot_e
    inc_t = nt
    if tidx < N_SCAN_T:
        for off in (1, 2, 4, 8, 16):
            up_e = cute.arch.shuffle_sync_up(inc_e, offset=off)
            up_t = cute.arch.shuffle_sync_up(inc_t, offset=off)
            if lane >= Int32(off):
                inc_e = inc_e + up_e
                inc_t = inc_t + up_t
        if lane == Int32(31):
            swt_e[warp] = inc_e
            swt_t[warp] = inc_t
    cute.arch.sync_threads()
    if tidx < LOCAL_E:
        e = tidx
        we_base = Int32(0)
        wt_base = Int32(0)
        for wk in cutlass.range_constexpr(N_SCAN_W):
            if Int32(wk) < warp:
                we_base = we_base + swt_e[wk]
                wt_base = wt_base + swt_t[wk]
        base_e = we_base + inc_e - tot_e
        soff[e] = base_e + pre_c
        stot[e] = tot_e
        if cta == Int32(0):
            t_start = wt_base + inc_t - nt
            mTE = cute.make_tensor(
                cute.make_ptr(Int32, tile_exp_base, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1 << 20,), stride=(1,)),
            )  # noqa: E501
            mTM0 = cute.make_tensor(
                cute.make_ptr(Int32, tile_m0_base, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1 << 20,), stride=(1,)),
            )  # noqa: E501
            mTMC = cute.make_tensor(
                cute.make_ptr(Int32, tile_mcnt_base, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1 << 20,), stride=(1,)),
            )  # noqa: E501
            mNMT = cute.make_tensor(
                cute.make_ptr(Int32, num_mtiles_base, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,), stride=(1,)),
            )  # noqa: E501
            if e == Int32(LOCAL_E - 1):
                mNMT[0] = wt_base + inc_t
            k_t = Int32(0)
            while k_t < nt:
                tid_w = t_start + k_t
                mTE[tid_w] = e
                mTM0[tid_w] = base_e + k_t * Int32(BM)
                mTMC[tid_w] = cutlass.min(Int32(BM), tot_e - k_t * Int32(BM))
                k_t = k_t + Int32(1)
    cute.arch.sync_threads()

    # Parallel token scatter: `CHUNK` threads in parallel using SMEM atomic cursor `soff[loc]`!
    if tidx < CHUNK:
        t = cta * Int32(CHUNK) + tidx
        if t < M_IN:
            j = Int32(0)
            for k in cutlass.range_constexpr(K):
                loc = mIds[t, k] - LOCAL_OFF
                if (loc >= Int32(0)) & (loc < Int32(LOCAL_E)):
                    row = cute.arch.atomic_add(soff.iterator + loc, Int32(1))
                    mTokIds[row] = t
                    mTokWts[row] = mWts[t, k].to(Float32)
                    mTokMap[t, j] = row
                    j = j + Int32(1)


@cute.jit
def _r1_entry(
    ids_b: Int64,
    part_b: Int64,
    tc_b: Int64,
    m_in: Int32,
    loff: Int32,
    st: cuda.CUstream,
    N_CHUNKS: cutlass.Constexpr[int],
    CHUNK: cutlass.Constexpr[int],
    LOCAL_E: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):  # noqa: E501
    _draft_r1_k(ids_b, part_b, tc_b, m_in, loff, CHUNK, LOCAL_E, K, PDL).launch(
        grid=(N_CHUNKS, 1, 1),
        block=(128, 1, 1),
        smem=LOCAL_E * 4 + 64,
        stream=st,
        use_pdl=PDL,
    )


@cute.jit
def _r2_entry(
    ids_b: Int64,
    wts_b: Int64,
    part_b: Int64,
    tids_b: Int64,
    twts_b: Int64,
    tmap_b: Int64,
    te_b: Int64,
    tm0_b: Int64,
    tmc_b: Int64,
    nmt_b: Int64,
    m_in: Int32,
    loff: Int32,
    st: cuda.CUstream,
    N_CHUNKS: cutlass.Constexpr[int],
    CHUNK: cutlass.Constexpr[int],
    LOCAL_E: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    BM: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    _draft_r2_k(
        ids_b,
        wts_b,
        part_b,
        tids_b,
        twts_b,
        tmap_b,
        te_b,
        tm0_b,
        tmc_b,
        nmt_b,
        m_in,
        loff,
        N_CHUNKS,
        CHUNK,
        LOCAL_E,
        K,
        BM,
        PDL,
    ).launch(  # noqa: E501
        grid=(N_CHUNKS, 1, 1),
        block=(128, 1, 1),
        smem=LOCAL_E * 8 + 128,
        stream=st,
        use_pdl=PDL,
    )


@triton.jit(do_not_specialize=["M_IN"])
def _fp8_draft_fc1_flat_k(
    x_ptr,
    xs_ptr,
    w1_ptr,
    s1_ptr,
    tok_ids_ptr,
    tile_exp_ptr,
    tile_m0_ptr,
    tile_mcnt_ptr,
    num_mtiles_ptr,
    mid_q_ptr,
    mid_s_ptr,
    M_IN,
    H: tl.constexpr,
    I: tl.constexpr,  # noqa: E741
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EXACT_REQUANT_Y1: tl.constexpr,
):
    t_id = tl.program_id(0)
    n_mt = tl.load(num_mtiles_ptr)
    if t_id >= n_mt:
        return
    pid_n = tl.program_id(1)
    pid_e = tl.load(tile_exp_ptr + t_id)
    m0 = tl.load(tile_m0_ptr + t_id)
    m_cnt = tl.load(tile_mcnt_ptr + t_id)

    offs_m = tl.arange(0, BM)
    m_mask = offs_m < m_cnt
    out_rows = m0 + offs_m
    tok_idx = tl.load(tok_ids_ptr + out_rows, mask=m_mask, other=0).to(tl.int64)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    w1_e = w1_ptr + pid_e.to(tl.int64) * (2 * I * H)
    s1_e = s1_ptr + pid_e.to(tl.int64) * ((2 * I // 128) * (H // 128))
    K_BLKS: tl.constexpr = H // BK
    N_BLKS: tl.constexpr = I // 128

    for kb in tl.range(0, K_BLKS):
        k0 = kb * BK
        x_tile = tl.load(
            x_ptr + tok_idx[:, None] * H + (k0 + offs_k)[None, :], mask=m_mask[:, None], other=0.0
        )
        xs = tl.load(xs_ptr + kb * M_IN.to(tl.int64) + tok_idx, mask=m_mask, other=0.0)
        wu = tl.load(w1_e + offs_n[:, None] * H + (k0 + offs_k)[None, :])
        wg = tl.load(w1_e + (I + offs_n)[:, None] * H + (k0 + offs_k)[None, :])
        su = tl.load(s1_e + pid_n * K_BLKS + kb)
        sg = tl.load(s1_e + (N_BLKS + pid_n) * K_BLKS + kb)
        acc_u += tl.dot(x_tile, tl.trans(wu), out_dtype=tl.float32) * (xs[:, None] * su)
        acc_g += tl.dot(x_tile, tl.trans(wg), out_dtype=tl.float32) * (xs[:, None] * sg)

    if EXACT_REQUANT_Y1:
        # Match trtllmGen's exact 1x128 FP8 round-trip on FC1 output before SwiGLU (for strict parity check!)
        su1 = tl.maximum(tl.max(tl.abs(acc_u), axis=1), 1.0e-10) / 448.0
        sg1 = tl.maximum(tl.max(tl.abs(acc_g), axis=1), 1.0e-10) / 448.0
        acc_u = (acc_u / su1[:, None]).to(tl.float8e4nv).to(tl.float32) * su1[:, None]
        acc_g = (acc_g / sg1[:, None]).to(tl.float8e4nv).to(tl.float32) * sg1[:, None]

    y = (acc_g * tl.sigmoid(acc_g)) * acc_u
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    sc = amax / 448.0
    yq = (y / sc[:, None]).to(tl.float8e4nv)
    tl.store(mid_q_ptr + out_rows[:, None] * I + offs_n[None, :], yq, mask=m_mask[:, None])
    tl.store(mid_s_ptr + out_rows * N_BLKS + pid_n, sc, mask=m_mask)


@triton.jit
def _fp8_draft_fc2_flat_k(
    mid_q_ptr,
    mid_s_ptr,
    w2_ptr,
    s2_ptr,
    tok_wts_ptr,
    tile_exp_ptr,
    tile_m0_ptr,
    tile_mcnt_ptr,
    num_mtiles_ptr,
    fc2_out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,  # noqa: E741
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    t_id = tl.program_id(0)
    n_mt = tl.load(num_mtiles_ptr)
    if t_id >= n_mt:
        return
    pid_n = tl.program_id(1)
    pid_e = tl.load(tile_exp_ptr + t_id)
    m0 = tl.load(tile_m0_ptr + t_id)
    m_cnt = tl.load(tile_mcnt_ptr + t_id)

    offs_m = tl.arange(0, BM)
    m_mask = offs_m < m_cnt
    in_rows = m0 + offs_m
    wt = tl.load(tok_wts_ptr + in_rows, mask=m_mask, other=0.0).to(tl.float32)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    w2_e = w2_ptr + pid_e.to(tl.int64) * (H * I)
    s2_e = s2_ptr + pid_e.to(tl.int64) * ((H // 128) * (I // 128))
    K_BLKS: tl.constexpr = I // BK
    for kb in tl.range(0, K_BLKS):
        k0 = kb * BK
        mq = tl.load(
            mid_q_ptr + in_rows[:, None] * I + (k0 + offs_k)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        ms = tl.load(mid_s_ptr + in_rows * K_BLKS + kb, mask=m_mask, other=0.0)
        w2 = tl.load(w2_e + offs_n[:, None] * I + (k0 + offs_k)[None, :])
        s2 = tl.load(s2_e + pid_n * K_BLKS + kb)
        acc += tl.dot(mq, tl.trans(w2), out_dtype=tl.float32) * (ms[:, None] * s2)

    tl.store(
        fc2_out_ptr + in_rows[:, None] * H + offs_n[None, :],
        (acc * wt[:, None]).to(tl.bfloat16),
        mask=m_mask[:, None],
    )  # noqa: E501


@triton.jit(do_not_specialize=["M_IN"])
def _draft_finalize_bf16_k(
    fc2_out_ptr,
    tok_map_ptr,
    tok_cnt_ptr,
    out_ptr,
    M_IN,
    H: tl.constexpr,
    MAX_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    cnt = tl.load(tok_cnt_ptr + t)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.range(0, cnt):
        r = tl.load(tok_map_ptr + t * MAX_K + k).to(tl.int64)
        acc += tl.load(fc2_out_ptr + r * H + offs).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


MAX_FAST_ROWS = 2048
_FIXED_N_CHUNKS = 32
_FIXED_CHUNK = MAX_FAST_ROWS // _FIXED_N_CHUNKS  # 64; both route kernels guard `t < M_IN`
_ROUTE_CACHE: dict = {}
_TRITON_WARMED: set = set()


def _get_route_kernels(
    dev: torch.device,
    n_chunks: int,
    chunk: int,
    local_num_experts: int,
    top_k: int,
    bm: int,
):
    dev_idx = dev.index or 0
    rkey = (dev_idx, n_chunks, chunk, local_num_experts, top_k, bm, False)
    rfns = _ROUTE_CACHE.get(rkey)
    if rfns is None:
        cutlass.cuda.initialize_cuda_context(dev_idx)
        st0 = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        p = Int64(1 << 20)
        f1 = cute.compile(
            _r1_entry,
            p,
            p,
            p,
            Int32(MAX_FAST_ROWS),
            Int32(0),
            st0,
            n_chunks,
            chunk,
            local_num_experts,
            top_k,
            False,
            options="--enable-tvm-ffi",
        )  # noqa: E501
        f2 = cute.compile(
            _r2_entry,
            *([p] * 10),
            Int32(MAX_FAST_ROWS),
            Int32(0),
            st0,
            n_chunks,
            chunk,
            local_num_experts,
            top_k,
            bm,
            False,
            options="--enable-tvm-ffi",
        )  # noqa: E501
        rfns = (f1, f2)
        _ROUTE_CACHE[rkey] = rfns
    return rfns


def alloc_fp8_draft_moe_workspace(
    dev: torch.device,
    h: int,
    i_dim: int,
    local_num_experts: int,
    top_k: int,
    bm: int,
    max_m: int = MAX_FAST_ROWS,
    n_chunks: int = _FIXED_N_CHUNKS,
) -> dict:
    """Allocate a core-owned workspace for `fp8_draft_moe_fast` (freed when the core unloads)."""
    dev_idx = dev.index or 0
    ws_m = int(max_m)
    ws_rows = ws_m * top_k
    ws_mt = (ws_rows + bm - 1) // bm + local_num_experts
    return dict(
        wkey=(dev_idx, h, i_dim, local_num_experts, top_k, bm, n_chunks),
        max_m=ws_m,
        part=torch.empty((n_chunks, local_num_experts), dtype=torch.int32, device=dev),
        tok_cnt=torch.empty((ws_m,), dtype=torch.int32, device=dev),
        tok_ids=torch.empty((ws_rows,), dtype=torch.int32, device=dev),
        tok_wts=torch.empty((ws_rows,), dtype=torch.float32, device=dev),
        tok_map=torch.empty((ws_m, top_k), dtype=torch.int32, device=dev),
        tile_exp=torch.empty((ws_mt,), dtype=torch.int32, device=dev),
        tile_m0=torch.empty((ws_mt,), dtype=torch.int32, device=dev),
        tile_mcnt=torch.empty((ws_mt,), dtype=torch.int32, device=dev),
        num_mtiles=torch.empty((1,), dtype=torch.int32, device=dev),
        mid_q=torch.empty((ws_rows, i_dim), dtype=torch.float8_e4m3fn, device=dev),
        mid_s=torch.empty((ws_rows, i_dim // 128), dtype=torch.float32, device=dev),
        fc2_out=torch.empty((ws_rows, h), dtype=torch.bfloat16, device=dev),
    )


def _resolve_workspace(
    ws: dict | None,
    dev: torch.device,
    h: int,
    i_dim: int,
    local_num_experts: int,
    top_k: int,
    bm: int,
    min_m: int,
    n_chunks: int = _FIXED_N_CHUNKS,
) -> dict:
    dev_idx = dev.index or 0
    wkey = (dev_idx, h, i_dim, local_num_experts, top_k, bm, n_chunks)
    if ws is not None and ws.get("wkey") == wkey and ws["max_m"] >= min_m:
        return ws
    return alloc_fp8_draft_moe_workspace(
        dev, h, i_dim, local_num_experts, top_k, bm, max_m=min_m, n_chunks=n_chunks
    )


def precompile_fp8_draft_moe_fast(
    device: torch.device,
    h: int,
    i_dim: int,
    local_num_experts: int,
    top_k: int = 10,
    bm: int = 32,
    exact_requant_y1: bool = True,
    ws: dict | None = None,
) -> dict | None:
    """Compile route kernels (fixed CHUNK=64 covering m <= 2048), allocate and return a
    core-owned 2048-row workspace before KV-cache sizing, and warm the three Triton kernels
    once at load (idempotent)."""
    if local_num_experts not in (16, 32, 64, 128) or bm <= 0:
        return None
    dev_idx = device.index or 0
    _get_route_kernels(device, _FIXED_N_CHUNKS, _FIXED_CHUNK, local_num_experts, top_k, bm)
    ws = _resolve_workspace(
        ws, device, h, i_dim, local_num_experts, top_k, bm, MAX_FAST_ROWS, n_chunks=_FIXED_N_CHUNKS
    )
    tkey = (dev_idx, h, i_dim, top_k, bm, bool(exact_requant_y1))
    if tkey in _TRITON_WARMED:
        return ws
    ws["num_mtiles"].zero_()
    ws["tok_cnt"][:1].zero_()
    xq = torch.empty((1, h), dtype=torch.float8_e4m3fn, device=device)
    xsf = torch.empty((h // 128, 1), dtype=torch.float32, device=device)
    w1 = torch.empty((1, 2 * i_dim, h), dtype=torch.float8_e4m3fn, device=device)
    s1 = torch.empty((1, 2 * i_dim // 128, h // 128), dtype=torch.float32, device=device)
    w2 = torch.empty((1, h, i_dim), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.empty((1, h // 128, i_dim // 128), dtype=torch.float32, device=device)
    out = torch.empty((1, h), dtype=torch.bfloat16, device=device)
    _fp8_draft_fc1_flat_k[(1, i_dim // 128)](
        xq,
        xsf,
        w1,
        s1,
        ws["tok_ids"],
        ws["tile_exp"],
        ws["tile_m0"],
        ws["tile_mcnt"],
        ws["num_mtiles"],
        ws["mid_q"],
        ws["mid_s"],
        1,
        H=h,
        I=i_dim,
        BM=bm,
        BN=128,
        BK=128,
        EXACT_REQUANT_Y1=exact_requant_y1,
        num_warps=4,
        num_stages=3,
    )
    _fp8_draft_fc2_flat_k[(1, h // 128)](
        ws["mid_q"],
        ws["mid_s"],
        w2,
        s2,
        ws["tok_wts"],
        ws["tile_exp"],
        ws["tile_m0"],
        ws["tile_mcnt"],
        ws["num_mtiles"],
        ws["fc2_out"],
        H=h,
        I=i_dim,
        BM=bm,
        BN=128,
        BK=128,
        num_warps=4,
        num_stages=3,
    )
    _draft_finalize_bf16_k[(1, h // 512)](
        ws["fc2_out"],
        ws["tok_map"],
        ws["tok_cnt"],
        out,
        1,
        H=h,
        MAX_K=top_k,
        BLOCK_H=512,
        num_warps=4,
    )
    _TRITON_WARMED.add(tkey)
    return ws


def fp8_draft_moe_fast(
    logits: torch.Tensor | None,
    xq: torch.Tensor,
    xsf: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    local_expert_offset: int,
    local_num_experts: int = 32,
    top_k: int = 10,
    bm: int = 32,
    exact_requant_y1: bool = False,
    pre_routed: tuple[torch.Tensor, torch.Tensor] | None = None,
    ws: dict | None = None,
) -> torch.Tensor:
    """Drop-in 100% GPU CUDA-graph-safe fused FP8 block-scale draft MoE (CuTe route + Triton fused FC1_SwiGLU + FC2 + finalize)."""  # noqa: E501
    m, h = int(xq.shape[0]), int(xq.shape[1])
    i_dim = int(w2.shape[2])
    dev = xq.device
    n_chunks = _FIXED_N_CHUNKS
    chunk = (
        _FIXED_CHUNK if m <= MAX_FAST_ROWS else max(_FIXED_CHUNK, (m + n_chunks - 1) // n_chunks)
    )
    assert chunk <= 128 and local_num_experts in (16, 32, 64, 128)
    max_rows = m * top_k
    max_mt = (max_rows + bm - 1) // bm + local_num_experts

    rfns = _get_route_kernels(dev, n_chunks, chunk, local_num_experts, top_k, bm)
    ws = _resolve_workspace(ws, dev, h, i_dim, local_num_experts, top_k, bm, m, n_chunks=n_chunks)

    if pre_routed is not None:
        topk_ids, topk_wts = pre_routed
    else:
        topk_ids, topk_wts = renorm_moe_routing_op(logits, topk=top_k, output_dtype=torch.bfloat16)
    st = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    rfns[0](
        topk_ids.data_ptr(),
        ws["part"].data_ptr(),
        ws["tok_cnt"].data_ptr(),
        m,
        int(local_expert_offset),
        st,
    )
    rfns[1](
        topk_ids.data_ptr(),
        topk_wts.data_ptr(),
        ws["part"].data_ptr(),
        ws["tok_ids"].data_ptr(),
        ws["tok_wts"].data_ptr(),
        ws["tok_map"].data_ptr(),
        ws["tile_exp"].data_ptr(),
        ws["tile_m0"].data_ptr(),
        ws["tile_mcnt"].data_ptr(),
        ws["num_mtiles"].data_ptr(),
        m,
        int(local_expert_offset),
        st,
    )
    # Full worst-case M-tile upper bound (unused tiles exit immediately via `t_id >= n_mt`).
    grid_mt = max_mt
    _fp8_draft_fc1_flat_k[(grid_mt, i_dim // 128)](
        xq,
        xsf,
        w1,
        s1,
        ws["tok_ids"],
        ws["tile_exp"],
        ws["tile_m0"],
        ws["tile_mcnt"],
        ws["num_mtiles"],
        ws["mid_q"],
        ws["mid_s"],
        m,
        H=h,
        I=i_dim,
        BM=bm,
        BN=128,
        BK=128,
        EXACT_REQUANT_Y1=exact_requant_y1,
        num_warps=4,
        num_stages=3,
    )
    _fp8_draft_fc2_flat_k[(grid_mt, h // 128)](
        ws["mid_q"],
        ws["mid_s"],
        w2,
        s2,
        ws["tok_wts"],
        ws["tile_exp"],
        ws["tile_m0"],
        ws["tile_mcnt"],
        ws["num_mtiles"],  # noqa: E501
        ws["fc2_out"],
        H=h,
        I=i_dim,
        BM=bm,
        BN=128,
        BK=128,
        num_warps=4,
        num_stages=3,
    )
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    _draft_finalize_bf16_k[(m, h // 512)](
        ws["fc2_out"],
        ws["tok_map"],
        ws["tok_cnt"],
        out,
        m,
        H=h,
        MAX_K=top_k,
        BLOCK_H=512,
        num_warps=4,
    )
    return out
