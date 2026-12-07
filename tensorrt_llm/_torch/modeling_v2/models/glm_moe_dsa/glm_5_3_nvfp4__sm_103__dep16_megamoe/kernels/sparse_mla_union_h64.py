# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 decode sparse MLA over the union of a sequence's MTP rows, 64 heads (attention DP), CuTe DSL.

Under attention DP a rank runs all 64 heads of its requests, and with MTP5 every request verifies 6 query rows per step.
Each row selects 2048 latent rows (576 B each) and the rows' selections overlap, so the per-row kernels gather the same
pool rows several times. Here the selections of a sequence's rows are first merged into one list, the union
(``union_build``: base pool rows in position order and a byte per entry whose bit r says "row r selected it"), and:

* One CTA per (sequence row, chunk of the union). Its 64 heads are the N = 64 columns of the CTA's MMAs, laid out as 4
  blocks of 16 heads (the GLM-5.2 H16 union kernel's 4-row-group arithmetic, every block masked with the CTA's row).
* The CTAs of ``rows_per_cluster`` rows of a sequence that hold the same chunk form one multicast group: each union
  Kv128 tile is gathered once for the group (TMA gather4 with ``.multicast::cluster``, the 32 four-row groups of a slot
  split over the group's CTAs) and every CTA multiplies it against its own row's 64 heads, entries its row did not
  select masked to -inf before the online softmax (so a row's softmax covers exactly its own selections, as the
  per-row kernels compute, up to fp32 summation order). A slot is refilled only after every CTA of the group released
  it (each CTA's MMA commit arrives on the slot's empty barrier in every CTA of the group).
* The ``num_chunks`` CTAs of one row split the union tile by tile and merge their partials through DSMEM (the GLM-5.2
  union kernel's merge, peers addressed by cluster rank).

The cluster is (num_chunks, rows_per_cluster, 1) over the grid (num_chunks, rows per sequence, sequences): the cluster
rank of (chunk k, row r) is k + num_chunks (r % rows_per_cluster).

Scales: the native MLA generation preprocessing writes ``bmm1_scale`` = [s, s log2(e)] (s = q and KV dequant scales
times the softmax scale) and ``bmm2_scale`` = [KV dequant scale]; the kernel reads both from the device, so any FP8
scaling of the checkpoint is honoured. Probabilities enter P V as e4m3(448 p), as in the native kernel; the factor
cancels in the normalization.

Validity: entry e of a sequence's union is a pool row (base row + layer offset); entries past the union's count are
gathered as row -1 (TMA zero fill) and masked for every row. A sequence must carry exactly ``rows_per_seq`` query
rows; the target routes every other step to the native kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
import torch
from cutlass.experimental import primitives as prims

from ...glm_5_2_nvfp4__sm_103__tep4.kernels.attention import (
    self_attn_fmha_sparse_mla_h16_qk576_v512_topk2048_fp8_bf16 as _base,
)
from ...glm_5_2_nvfp4__sm_103__tep4.kernels.attention.self_attn_fmha_sparse_mla_h16_qk576_v512_topk2048_fp8_bf16 import (  # noqa: E501
    ACC_DTYPE,
    BAR_SM0,
    CTA_N,
    EB,
    GRAN,
    H16_LOGICAL_TO_PACKED_STATS,
    IO_DTYPE,
    K_HDIM_STAGES,
    KV_STRIDE,
    LBO_K,
    LBO_V,
    M_TILE,
    N_LAT,
    N_V,
    NUM_GATHER_WARPS,
    OUT_DTYPE,
    PV_M,
    QK_K,
    QK_N,
    SBO_LAT,
    SBO_P,
    SBO_ROPE,
    SBO_V,
    ST_C,
    ST_P,
    ST_S,
    THREADS,
    TOPK,
    V_HDIM_STAGES,
    V_KSTEP,
    W_CORR0,
    W_LOAD_GATHER0,
    W_LOAD_KQ,
    W_MMA_PV,
    W_MMA_QK,
    L,
    R,
    _fmax,
    _fragment_sum4,
    _scale_scores_packed,
    _warpgroup_row_max,
    _warpgroup_row_sum,
)
from ...glm_5_2_nvfp4__sm_103__tep4.kernels.common import compat48 as _compat48
from . import qrope_ptx as _qp

#: Heads of one block (the H16 arithmetic) and blocks per query row: 64 heads per row under attention DP.
NUM_HEADS: int = 16
HEAD_BLOCKS: int = 4
ROW_HEADS: int = NUM_HEADS * HEAD_BLOCKS
#: Columns of one CTA's MMAs (one query row's 64 heads).
NC: int = ROW_HEADS
NUM_KV_SETS: int = 2
N_KV_SLOTS: int = NUM_KV_SETS * K_HDIM_STAGES
LAT_SLOT_BYTES: int = CTA_N * QK_K
ROPE_SLOT_BYTES: int = CTA_N * R
SET_BYTES: int = N_LAT * LAT_SLOT_BYTES + ROPE_SLOT_BYTES
RING_BYTES: int = NUM_KV_SETS * SET_BYTES
#: Four-row gather groups of one tile slot.
GATHER_GROUPS: int = CTA_N // 4
GROUPS_PER_WARP: int = GATHER_GROUPS // NUM_GATHER_WARPS
MAX_ROWS_PER_SEQ: int = 8
MAX_CHUNKS: int = 16
MAX_CLUSTER: int = 16
BAR_CORR: int = 2
CORR_CHUNK: int = 32
REG_SOFTMAX: int = 152
REG_CORRECTION: int = 200
REG_ISSUE: int = 56
REG_GATHER: int = 80
#: Warps that issue the first ``NUM_KV_SETS`` tiles' gathers (the prologue, no slot waits): all 16. Gather issue
#: throughput grows with the number of issuing warps, so the prologue spreads the first gathers over every warp.
PRO_WARPS: int = 16
PRO_ENABLED: bool = True
PRO_GROUPS_PER_WARP: int = GATHER_GROUPS // PRO_WARPS
#: In-kernel query RoPE (per-row mode): the q_b row layout it reads ([rows, 64 heads, 192 nope + 64 rope] BF16) and
#: the RoPE table row (64 float2 per position; pair i of position p is float2 64 p + i, as the native generation
#: preprocessing reads it). 64 heads x 8 vectors of 8 dims = one vector per thread of the 512.
W_DBG: int = 10
#: In-kernel query preparation: q_nope e4m3 vectors (8 elements) per thread: 64 heads x 64 vectors / 512 threads.
QNOPE_VECS: int = 8
#: Lab only (ablate bit 8): byte offset of the raw sQr dumps in the partials workspace.
DBG_OFF: int = (256 - 16) * 64 * 512 * 2
QROPE_HEAD_DIM: int = 256
QROPE_NOPE: int = 192
QROPE_TABLE_FLOAT2: int = 64
_COMPILE_CACHE: dict[tuple[object, ...], object] = {}


def _pow2_at_least(v: int) -> int:
    p = 32
    while p < v:
        p *= 2
    return p


def _col_chunks(nc: int) -> tuple[tuple[int, int], ...]:
    """(offset, width) power-of-two pieces of nc columns, widest first (32x32b repeats)."""
    out, off = [], 0
    for w in (64, 32, 16):
        while nc - off >= w:
            out.append((off, w))
            off += w
    return tuple(out)


def _blocks_per_cta(row_heads: int, rows_per_seq: int) -> int:
    """16-head blocks of one CTA: a 64-head row's 4, or a whole 8-head sequence's rows / 2."""
    if row_heads == ROW_HEADS:
        return HEAD_BLOCKS
    if row_heads != 8 or (rows_per_seq * row_heads) % NUM_HEADS:
        raise ValueError(f"unsupported heads {row_heads} x rows {rows_per_seq}")
    return rows_per_seq * row_heads // NUM_HEADS


@cute.jit
def _tmem_ld_cols(addr, nc: cutlass.Constexpr[int]):
    """32x32b load of nc consecutive fp32 columns (power-of-two pieces); needs a LOAD wait."""
    parts = [
        prims.tcgen05_ld("32x32b", cutlass.inttoptr(addr + off, 6, ACC_DTYPE), num=w)
        for off, w in _col_chunks(nc)
    ]
    return cutlass.Vector.from_elements(
        tuple(parts[k][i] for k, (_, w) in enumerate(_col_chunks(nc)) for i in range(w)),
        dtype=ACC_DTYPE,
    )


@cute.jit
def _tmem_st_cols(addr, values, nc: cutlass.Constexpr[int]):
    for off, w in _col_chunks(nc):
        prims.tcgen05_st(
            "32x32b",
            cutlass.inttoptr(addr + off, 6, ACC_DTYPE),
            cutlass.Vector.from_elements(tuple(values[off + i] for i in range(w)), dtype=ACC_DTYPE),
        )


@cute.jit
def _fragment_max4_f32(values):
    """Per-thread max of a 16-value H16 fragment into its 4 packed head slots (max.f32: scores are finite or -inf)."""
    return cutlass.Vector.from_elements(
        (
            _fmax(_fmax(values[0], values[2]), _fmax(values[8], values[10])),
            _fmax(_fmax(values[1], values[3]), _fmax(values[9], values[11])),
            _fmax(_fmax(values[4], values[6]), _fmax(values[12], values[14])),
            _fmax(_fmax(values[5], values[7]), _fmax(values[13], values[15])),
        ),
        dtype=ACC_DTYPE,
    )


@cute.jit
def _max4_f32(a, b):
    return cutlass.Vector.from_elements(tuple(_fmax(a[i], b[i]) for i in range(4)), dtype=ACC_DTYPE)


@cute.jit
def _tma_gather4_multicast(
    smem_dst, tma_desc, mbarrier, col, row0, row1, row2, row3, cta_mask
) -> None:
    """One TMA gather4 of four pool rows, delivered to the same SMEM offset (and completing on the same
    mbarrier offset) in every CTA of ``cta_mask``; one elected lane of the warp issues it."""
    local_barrier = prims.cvta_to(mbarrier, prims.CvtaSpace.SHARED)
    prims.inline_ptx_hl(
        "{\n\t"
        ".reg .pred leader;\n\t"
        ".reg .b16 ctamask;\n\t"
        "cvt.u16.u32 ctamask, {$r8};\n\t"
        "elect.sync _|leader, -1;\n\t"
        "@leader cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
        ".mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
        " [{$r0}], [{$r1}, {{$r2}, {$r3}, {$r4}, {$r5}, {$r6}}],"
        " [{$r7}], ctamask, {$r9};\n\t"
        "}",
        read_only_args=[
            smem_dst,
            tma_desc,
            col,
            row0,
            row1,
            row2,
            row3,
            local_barrier,
            cta_mask,
            cutlass.Int64(0),
        ],
    )


@cute.jit
def _commit_multicast(mbarrier, cta_mask) -> None:
    """``tcgen05.commit`` of this thread's prior MMAs, arriving once on ``mbarrier``'s offset in every CTA of
    ``cta_mask`` (call from one thread)."""
    local_barrier = prims.cvta_to(mbarrier, prims.CvtaSpace.SHARED)
    prims.inline_ptx_hl(
        "{\n\t"
        ".reg .b16 ctamask;\n\t"
        "cvt.u16.u32 ctamask, {$r1};\n\t"
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
        " [{$r0}], ctamask;\n\t"
        "}",
        read_only_args=[local_barrier, cta_mask],
    )


@cute.jit
def _gather4(
    smem_dst, tma_desc, mbarrier, col, row0, row1, row2, row3, cta_mask, cr: cutlass.Constexpr[int]
):
    """The tile's four-row group into this CTA's slot, and into the group's other CTAs' when there are any."""
    if cutlass.const_expr(cr == 1):
        _base._tma_gather4_cta1(smem_dst, tma_desc, mbarrier, col, row0, row1, row2, row3)
    else:
        _tma_gather4_multicast(smem_dst, tma_desc, mbarrier, col, row0, row1, row2, row3, cta_mask)


@cute.jit
def _release_slot(mbarrier, cta_mask, cr: cutlass.Constexpr[int]):
    """Commit the MMAs that read a K/V slot to its empty barrier in every CTA of the multicast group."""
    if cutlass.const_expr(cr == 1):
        prims.tcgen05_commit(mbarrier, group=prims.CTAGroup.CTA_1)
    else:
        _commit_multicast(mbarrier, cta_mask)


def _qrope_load(q_src, cos_sin, qrow, pos, head, vec):
    """One lane's share of query row ``qrow``'s RoPE at position ``pos``: dims 8 vec .. + 8 of ``head`` (one 16-byte
    q_pe vector of the q_b output [rows, 64, 256] BF16) and their 4 (cos, sin) pairs from the RoPE table (64 float2
    per position). Loads only (issued together); ``_qp.rope_fp8x8`` turns them into the 8 e4m3 bytes."""
    cs_addr = cos_sin.iterator.toint() + (
        cutlass.Int64(pos) * cutlass.Int64(QROPE_TABLE_FLOAT2)
        + cutlass.Int64(vec * cutlass.Int32(4))
    ) * cutlass.Int64(8)
    cs = _qp.ld_global_v4_f32(cs_addr) + _qp.ld_global_v4_f32(cs_addr + cutlass.Int64(16))
    q_addr = q_src.iterator.toint() + (
        (cutlass.Int64(qrow) * cutlass.Int64(ROW_HEADS) + cutlass.Int64(head))
        * cutlass.Int64(QROPE_HEAD_DIM)
        + cutlass.Int64(cutlass.Int32(QROPE_NOPE) + vec * cutlass.Int32(8))
    ) * cutlass.Int64(2)
    return _qp.ld_global_v4_u32(q_addr), cs


@cute.kernel
def _fmha_union_h64_kernel(
    tma_ql: cutlass.GridConstant[cuda.TensorMap],
    tma_qr: cutlass.GridConstant[cuda.TensorMap],
    tma_kv: cutlass.GridConstant[cuda.TensorMap],
    tma_kvr: cutlass.GridConstant[cuda.TensorMap],
    union_rows: cute.Tensor,
    union_mask: cute.Tensor,
    union_count: cute.Tensor,
    o: cute.Tensor,
    bmm1_scale: cute.Tensor,
    bmm2_scale: cute.Tensor,
    layer_offset: cutlass.Int32,
    union_stride: cutlass.Int32,
    rows_per_seq: cutlass.Constexpr[int],
    rows_per_cluster: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
    ablate: cutlass.Constexpr[int],
    row_heads: cutlass.Constexpr[int],
    per_row: cutlass.Constexpr[bool],
    part_ws: cute.Tensor,
    stat_ws: cute.Tensor,
    partials: cutlass.Constexpr[bool],
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    q_nope_src: cute.Tensor,
    qrope: cutlass.Constexpr[bool],
    qnope: cutlass.Constexpr[bool],
) -> None:
    num_heads: cutlass.Constexpr[int] = NUM_HEADS
    # 64 heads (attention DP): one query row per CTA, 4 head blocks. 8 heads (TP8): every row of the sequence in one
    # CTA, head block b holding rows 2b and 2b + 1.
    rg: cutlass.Constexpr[int] = _blocks_per_cta(row_heads, rows_per_seq)
    nc: cutlass.Constexpr[int] = NUM_HEADS * rg
    cr: cutlass.Constexpr[int] = rows_per_cluster
    tmem_o_off: cutlass.Constexpr[int] = ST_S * nc
    tmem_cols: cutlass.Constexpr[int] = _pow2_at_least((ST_S + N_V) * nc)
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.warp_idx()
    chunk, row, seq = cute.arch.block_idx()
    yq = row % cutlass.Int32(cr)
    # Cluster ranks: the multicast group (same chunk, the cluster's rows) and the merge peers (same row).
    peer_base = cutlass.Int32(num_chunks) * yq
    group_mask = cutlass.Int32(0)
    for j in cutlass.range_constexpr(cr):
        group_mask = group_mask | (cutlass.Int32(1) << (chunk + cutlass.Int32(num_chunks * j)))
    num_scale_groups: cutlass.Constexpr[int] = num_heads // 4
    q_repeats: cutlass.Constexpr[int] = num_heads // 8
    scale_alignment: cutlass.Constexpr[int] = 16

    # ---- SMEM ------------------------------------------------------------
    sQ = cutlass.Array(IO_DTYPE, nc * L, space=cutlass.AddressSpace.smem, alignment=1024)
    sQr = cutlass.Array(IO_DTYPE, nc * R, space=cutlass.AddressSpace.smem, alignment=1024)
    sKv = cutlass.Array(IO_DTYPE, RING_BYTES, space=cutlass.AddressSpace.smem, alignment=1024)
    sP = cutlass.Array(IO_DTYPE, ST_P * QK_N * nc, space=cutlass.AddressSpace.smem, alignment=1024)
    softmax_max = cutlass.Array(
        ACC_DTYPE, ST_S * rg * 4 * num_heads, space=cutlass.AddressSpace.smem, alignment=16
    )
    softmax_sum = cutlass.Array(
        ACC_DTYPE, ST_C * rg * 4 * num_heads, space=cutlass.AddressSpace.smem, alignment=16
    )
    compact_stats = cutlass.Array(
        ACC_DTYPE, ST_C * rg * num_heads * 3, space=cutlass.AddressSpace.smem, alignment=16
    )
    partial_stats = cutlass.Array(
        ACC_DTYPE, num_chunks * nc * 2, space=cutlass.AddressSpace.smem, alignment=16
    )
    inv_smem = cutlass.Array(ACC_DTYPE, nc, space=cutlass.AddressSpace.smem, alignment=16)
    coef_smem = cutlass.Array(
        ACC_DTYPE, nc * num_chunks, space=cutlass.AddressSpace.smem, alignment=16
    )
    sole_smem = cutlass.Array(cutlass.Int32, nc, space=cutlass.AddressSpace.smem, alignment=16)
    q_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    kv_full = cutlass.Array(cutlass.Int64, N_KV_SLOTS, space=cutlass.AddressSpace.smem)
    kv_empty = cutlass.Array(cutlass.Int64, N_KV_SLOTS, space=cutlass.AddressSpace.smem)
    s_full = cutlass.Array(cutlass.Int64, ST_S, space=cutlass.AddressSpace.smem)
    s_empty = cutlass.Array(cutlass.Int64, ST_S, space=cutlass.AddressSpace.smem)
    p_full = cutlass.Array(cutlass.Int64, ST_P, space=cutlass.AddressSpace.smem)
    p_empty = cutlass.Array(cutlass.Int64, ST_P, space=cutlass.AddressSpace.smem)
    c_full = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    c_empty = cutlass.Array(cutlass.Int64, ST_C, space=cutlass.AddressSpace.smem)
    o_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    o_empty = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    tmem_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    bounds = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    scales = cutlass.Array(ACC_DTYPE, 4, space=cutlass.AddressSpace.smem, alignment=16)
    if warp_idx == 0:
        if prims.elect_sync():
            # In-kernel query RoPE: every warp's arrive (its RoPE bytes in sQr) joins W9's transaction arrive.
            prims.mbarrier_init(q_full, 1 + THREADS // 32 if qrope else 1)
            for i in cutlass.range_constexpr(N_KV_SLOTS):
                prims.mbarrier_init(kv_full.data_ptr() + i, 1)
                # Every CTA of the multicast group releases the slot (multicast MMA commit).
                prims.mbarrier_init(kv_empty.data_ptr() + i, cr)
            for i in cutlass.range_constexpr(ST_S):
                prims.mbarrier_init(s_full.data_ptr() + i, 1)
                prims.mbarrier_init(s_empty.data_ptr() + i, 1)
            for i in cutlass.range_constexpr(ST_P):
                prims.mbarrier_init(p_full.data_ptr() + i, 4)
                prims.mbarrier_init(p_empty.data_ptr() + i, 1)
            for i in cutlass.range_constexpr(ST_C):
                prims.mbarrier_init(c_full.data_ptr() + i, 16)
                prims.mbarrier_init(c_empty.data_ptr() + i, 4)
            prims.mbarrier_init(o_full, 1)
            prims.mbarrier_init(o_empty, 4)
    prims.fence_mbarrier_init()
    # Every CTA's barriers exist before any peer's multicast gather or commit targets them.
    if cutlass.const_expr(not partials):
        prims.barrier_cluster_arrive_relaxed()

    if warp_idx == W_MMA_PV:
        prims.tcgen05_alloc(tmem_i32, tmem_cols, group="cta_1")
    if warp_idx == W_LOAD_KQ:
        # Only W9 reads the predecessor-owned inputs (PDL wait).
        if prims.elect_sync():
            prims.griddepcontrol(prims.GridDepAction.WAIT)
            if cutlass.const_expr(per_row):
                # Per-row mode: ``union_rows`` are the native global rows [rows, 2048] and ``union_count`` the
                # sequences' KV lengths; row t owns the positional prefix clamp(n - rows + t + 1, 0, 2048).
                valid = union_count[seq] - cutlass.Int32(rows_per_seq) + row + cutlass.Int32(1)
                if valid > cutlass.Int32(TOPK):
                    valid = cutlass.Int32(TOPK)
                if valid < cutlass.Int32(0):
                    valid = cutlass.Int32(0)
                bounds[0] = valid
            else:
                bounds[0] = union_count[seq]
            scales[0] = bmm1_scale[1]
            scales[1] = bmm2_scale[0]
    if cutlass.const_expr(qrope):
        # In-kernel query preparation, loads: every thread waits for the predecessors itself (griddepcontrol.wait;
        # the q_b / w_uk outputs are complete) and issues its loads before the setup barrier, q_nope first (no
        # dependent load), then its q_pe vector (lane: head 4 warp + lane / 8, dims 8 (lane % 8) ..) and the RoPE
        # table row of its position. Used after the prologue gathers.
        prims.griddepcontrol(prims.GridDepAction.WAIT)
        if cutlass.const_expr(qnope):
            # q_nope (w_uk's BF16 output) vector j = i x 512 + tid: head j / 64, elements 8 (j % 64) .. + 8.
            qn_base = q_nope_src.iterator.toint() + cutlass.Int64(
                seq * cutlass.Int32(rows_per_seq) + row
            ) * cutlass.Int64(ROW_HEADS * KV_STRIDE * 2)
            qn_w = [
                _qp.ld_global_v4_u32(
                    qn_base
                    + cutlass.Int64(
                        ((cutlass.Int32(i * THREADS) + tidx) // cutlass.Int32(64))
                        * cutlass.Int32(KV_STRIDE * 2)
                        + ((cutlass.Int32(i * THREADS) + tidx) % cutlass.Int32(64))
                        * cutlass.Int32(16)
                    )
                )
                for i in range(QNOPE_VECS)
            ]
        qr_vec = tidx % cutlass.Int32(8)
        qr_head = tidx // cutlass.Int32(8)
        qr_w, qr_cs = _qrope_load(
            q_src,
            cos_sin,
            seq * cutlass.Int32(rows_per_seq) + row,
            union_count[seq] - cutlass.Int32(rows_per_seq) + row,
            qr_head,
            qr_vec,
        )
    if cutlass.const_expr(not partials):
        prims.barrier_cluster_wait()
    prims.barrier_cta_sync(0)
    # Release the PDL dependents once this CTA is set up (they launch when every CTA of the grid has passed here):
    # the next projection's weight-streaming kernel (attn_gemm.py) takes the SMs this call leaves idle and streams
    # its weights while the attention core runs. Its griddepcontrol.wait still waits for this grid's completion, so
    # the outputs are unchanged.
    if tidx == 0:
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
    tmem_raw = tmem_i32.load()
    tmem_ptr = cutlass.inttoptr(tmem_raw, 6, cutlass.Float32)
    if warp_idx == W_MMA_PV:
        prims.tcgen05_relinquish_alloc_permit(group="cta_1")
    union_total = bounds[0]
    scale_log2 = scales[0]
    o_scale = scales[1]
    # Pseudo-row (16 (row, head) pairs) of this CTA's first head block.
    if cutlass.const_expr(row_heads == ROW_HEADS):
        packed_q0 = (seq * cutlass.Int32(rows_per_seq) + row) * cutlass.Int32(rg)
    else:
        packed_q0 = seq * cutlass.Int32(rg)
    q_bytes = ((0 if qnope else nc * L) + (0 if qrope else nc * R)) * EB
    if warp_idx == W_LOAD_KQ:
        if prims.elect_sync():
            prims.mbarrier_arrive_expect_tx(q_full, q_bytes)
        if prims.elect_sync():
            for c in cutlass.range_constexpr(0 if qnope else N_LAT):
                prims.cp_async_bulk_tensor_shared_cta_global(
                    sQ.data_ptr() + c * (nc * QK_K),
                    tma_ql.get_ptr(),
                    (c * QK_K, 0, packed_q0),
                    q_full,
                )
            if cutlass.const_expr(not qrope):
                prims.cp_async_bulk_tensor_shared_cta_global(
                    sQr,
                    tma_qr.get_ptr(),
                    (0, 0, packed_q0),
                    q_full,
                )

    # This chunk's union tiles (every CTA of the multicast group computes the same range).
    total_tiles = (union_total + cutlass.Int32(QK_N - 1)) // cutlass.Int32(QK_N)
    tiles_per_cta = (total_tiles + cutlass.Int32(num_chunks - 1)) // cutlass.Int32(num_chunks)
    first_entry = chunk * tiles_per_cta * cutlass.Int32(QK_N)
    num_kt = (union_total - first_entry + cutlass.Int32(QK_N - 1)) // cutlass.Int32(QK_N)
    if num_kt > tiles_per_cta:
        num_kt = tiles_per_cta
    if num_kt < cutlass.Int32(0):
        num_kt = cutlass.Int32(0)
    if cutlass.const_expr(per_row):
        rows_ptr = (
            union_rows.iterator.raw_ptr() + (seq * cutlass.Int32(rows_per_seq) + row) * union_stride
        )
    else:
        rows_ptr = union_rows.iterator.raw_ptr() + seq * union_stride
    mask_ptr = union_mask.iterator.raw_ptr() + seq * union_stride
    if tidx < cutlass.Int32(ST_S * rg * num_heads):
        softmax_max[tidx] = ACC_DTYPE(-3.0e38)
    # Prologue tiles (no multicast group): the ring starts empty, so the first NUM_KV_SETS tiles need no slot wait and
    # every warp issues a share of their gathers (tile 0 first). Their slots are armed here, before the barrier that
    # precedes any issue. Same bytes into the same slots as the gather warps would issue: the outputs are unchanged.
    pro_kt = num_kt
    if pro_kt > cutlass.Int32(NUM_KV_SETS):
        pro_kt = cutlass.Int32(NUM_KV_SETS)
    if cutlass.const_expr(cr != 1 or not PRO_ENABLED):
        pro_kt = cutlass.Int32(0)
    if tidx == cutlass.Int32(0):
        for t in cutlass.range_constexpr(NUM_KV_SETS):
            if cutlass.Int32(t) < pro_kt:
                for c in cutlass.range_constexpr(K_HDIM_STAGES):
                    pro_row_bytes: cutlass.Constexpr[int] = QK_K if c < N_LAT else R
                    prims.mbarrier_arrive_expect_tx(
                        kv_full.data_ptr() + cutlass.Int32(t * K_HDIM_STAGES + c),
                        CTA_N * pro_row_bytes,
                    )
    prims.barrier_cta_sync(0)
    if cutlass.const_expr(cr == 1 and PRO_ENABLED):
        plane = tidx % cutlass.Int32(32)
        for t in cutlass.range_constexpr(NUM_KV_SETS):
            if cutlass.Int32(t) < pro_kt:
                # Lane i < 4 x groups holds entry i of this warp's stripe of tile t.
                pe = (
                    first_entry
                    + cutlass.Int32(t * QK_N)
                    + warp_idx * cutlass.Int32(PRO_GROUPS_PER_WARP * 4)
                    + plane
                )
                prow = cutlass.Int32(-1)
                if (plane < cutlass.Int32(PRO_GROUPS_PER_WARP * 4)) and (pe < union_total):
                    prow = (rows_ptr + pe).load() + layer_offset
                for g in cutlass.range_constexpr(PRO_GROUPS_PER_WARP):
                    pr = [
                        prims.shfl_sync(
                            thread_mask=0xFFFFFFFF,
                            val=prow,
                            offset=g * 4 + i,
                            mask_and_clamp=0x1F,
                            kind=prims.Shfl.IDX,
                        )
                        for i in range(4)
                    ]
                    pgroup = warp_idx * cutlass.Int32(PRO_GROUPS_PER_WARP) + cutlass.Int32(g)
                    for c in cutlass.range_constexpr(K_HDIM_STAGES):
                        prb: cutlass.Constexpr[int] = QK_K if c < N_LAT else R
                        pdst = (
                            sKv.data_ptr()
                            + cutlass.Int32(t * SET_BYTES + c * LAT_SLOT_BYTES)
                            + pgroup * cutlass.Int32(4 * prb)
                        )
                        _gather4(
                            pdst,
                            tma_kv.get_ptr() if c < N_LAT else tma_kvr.get_ptr(),
                            kv_full.data_ptr() + cutlass.Int32(t * K_HDIM_STAGES + c),
                            cutlass.Int32(c * QK_K if c < N_LAT else 0),
                            pr[0],
                            pr[1],
                            pr[2],
                            pr[3],
                            group_mask,
                            cr,
                        )

    # =====================================================================
    # In-kernel query RoPE (per-row mode), all warps: the row's q_pe rotated and quantized as the native generation
    # preprocessing does (bit for bit), into sQr where W9's TMA would have put the preprocessed bytes (the 64-byte
    # swizzle: 16-byte chunk c of head h at c ^ ((h >> 1) & 3)); every warp then arrives on q_full.
    # =====================================================================
    if cutlass.const_expr(qrope):
        if cutlass.const_expr(qnope):
            # e4m3 of each q_nope vector into sQ's latent stages (TMA's 128-byte swizzle: 16-byte chunk c of head h's
            # 128-byte row at c ^ (h & 7); stage s holds elements 128 s .. + 128 of every head).
            for i in cutlass.range_constexpr(QNOPE_VECS):
                qn_j = cutlass.Int32(i * THREADS) + tidx
                qn_h = qn_j // cutlass.Int32(64)
                qn_v = qn_j % cutlass.Int32(64)
                qn_o = _qp.bf16x8_to_e4m3x8(qn_w[i][0], qn_w[i][1], qn_w[i][2], qn_w[i][3])
                _qp.sts_v2_u32(
                    cutlass.Int32(sQ.data_ptr().toint())
                    + (qn_v // cutlass.Int32(16)) * cutlass.Int32(nc * QK_K)
                    + qn_h * cutlass.Int32(QK_K)
                    + (
                        (
                            ((qn_v % cutlass.Int32(16)) // cutlass.Int32(2))
                            ^ (qn_h & cutlass.Int32(7))
                        )
                        * cutlass.Int32(16)
                    )
                    + (qn_v & cutlass.Int32(1)) * cutlass.Int32(8),
                    qn_o[0],
                    qn_o[1],
                )
        qr_out = _qp.rope_fp8x8(qr_w[0], qr_w[1], qr_w[2], qr_w[3], qr_cs)
        qr_chunk = (qr_vec >> cutlass.Int32(1)) ^ ((qr_head >> cutlass.Int32(1)) & cutlass.Int32(3))
        _qp.sts_v2_u32(
            cutlass.Int32(sQr.data_ptr().toint())
            + qr_head * cutlass.Int32(R)
            + qr_chunk * cutlass.Int32(16)
            + (qr_vec & cutlass.Int32(1)) * cutlass.Int32(8),
            qr_out[0],
            qr_out[1],
        )
        _qp.fence_proxy_async_shared()
        cute.arch.sync_warp()
        if prims.elect_sync():
            prims.mbarrier_arrive(q_full)
    if cutlass.const_expr((ablate & 8) != 0):
        # Lab only: chunk 0's raw sQr once Q is complete, into the partials workspace's last slots.
        if warp_idx == cutlass.Int32(W_DBG):
            while not prims.mbarrier_try_wait_parity(q_full, 0):
                pass
            if chunk == cutlass.Int32(0):
                dbg_lane = tidx % cutlass.Int32(32)
                dbg_sqr = cutlass.Int32(sQr.data_ptr().toint())
                dbg = (
                    part_ws.iterator.toint()
                    + cutlass.Int64(DBG_OFF)
                    + cutlass.Int64(seq * cutlass.Int32(rows_per_seq) + row)
                    * cutlass.Int64(ROW_HEADS * R)
                )
                for i in cutlass.range_constexpr(ROW_HEADS * R // (32 * 16)):
                    dbg_off = (cutlass.Int32(i * 32) + dbg_lane) * cutlass.Int32(16)
                    dbg_v = _qp.lds_v4_u32(dbg_sqr + dbg_off)
                    _qp.st_global_v4_u32(
                        dbg + cutlass.Int64(dbg_off), dbg_v[0], dbg_v[1], dbg_v[2], dbg_v[3]
                    )

    if (warp_idx >= cutlass.Int32(W_LOAD_GATHER0)) and (
        warp_idx < cutlass.Int32(W_LOAD_GATHER0 + NUM_GATHER_WARPS)
    ):
        prims.setmaxregister(REG_GATHER, prims.SetMaxRegisterAction.DECREASE)
    if (warp_idx >= cutlass.Int32(8)) and (warp_idx < cutlass.Int32(12)):
        prims.setmaxregister(REG_ISSUE, prims.SetMaxRegisterAction.DECREASE)

    # =====================================================================
    # W12-W15 - gather4 producers: this CTA's share of each tile's four-row groups, multicast to the group.
    # =====================================================================
    if (warp_idx >= cutlass.Int32(W_LOAD_GATHER0)) and (
        warp_idx < cutlass.Int32(W_LOAD_GATHER0 + NUM_GATHER_WARPS)
    ):
        producer_rank = warp_idx - cutlass.Int32(W_LOAD_GATHER0)
        glane = tidx % cutlass.Int32(32)
        routed_rows = cutlass.Array(
            cutlass.Int32, GROUPS_PER_WARP * 4, space=cutlass.AddressSpace.rmem
        )
        # Lane i holds entry i of the warp's 32-entry stripe of a tile (one coalesced load), loaded one tile ahead.
        e_next = (
            first_entry
            + pro_kt * cutlass.Int32(QK_N)
            + producer_rank * cutlass.Int32(GROUPS_PER_WARP * 4)
            + glane
        )
        row_next = cutlass.Int32(-1)
        if (num_kt > pro_kt) and (e_next < union_total):
            row_next = (rows_ptr + e_next).load() + layer_offset
        for kt in cutlass.range(pro_kt, num_kt, 1, unroll=1):
            row_cur = row_next
            e_next = e_next + cutlass.Int32(QK_N)
            row_next = cutlass.Int32(-1)
            if (kt + cutlass.Int32(1) < num_kt) and (e_next < union_total):
                row_next = (rows_ptr + e_next).load() + layer_offset
            for i in cutlass.range_constexpr(GROUPS_PER_WARP * 4):
                routed_rows[i] = prims.shfl_sync(
                    thread_mask=0xFFFFFFFF,
                    val=row_cur,
                    offset=i,
                    mask_and_clamp=0x1F,
                    kind=prims.Shfl.IDX,
                )
            set_base = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(K_HDIM_STAGES)
            set_off = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(SET_BYTES)
            empty_phase = ((kt // cutlass.Int32(NUM_KV_SETS)) % cutlass.Int32(2)) ^ cutlass.Int32(1)
            for c in cutlass.range_constexpr(K_HDIM_STAGES):
                slot = set_base + cutlass.Int32(c)
                row_bytes: cutlass.Constexpr[int] = QK_K if c < N_LAT else R
                # The slot is free once every CTA of the group released it.
                while not prims.mbarrier_try_wait_parity(kv_empty.data_ptr() + slot, empty_phase):
                    pass
                if producer_rank == cutlass.Int32(0):
                    if prims.elect_sync():
                        # The whole tile lands here: this CTA's groups and its peers' (multicast).
                        prims.mbarrier_arrive_expect_tx(
                            kv_full.data_ptr() + slot, CTA_N * row_bytes
                        )
                for g in cutlass.range_constexpr(GROUPS_PER_WARP):
                    group = producer_rank * cutlass.Int32(GROUPS_PER_WARP) + cutlass.Int32(g)
                    if (group % cutlass.Int32(cr)) == yq:  # cr == 1: every group is this CTA's
                        dst = (
                            sKv.data_ptr()
                            + set_off
                            + cutlass.Int32(c * LAT_SLOT_BYTES)
                            + group * cutlass.Int32(4 * row_bytes)
                        )
                        if cutlass.const_expr(c < N_LAT):
                            _gather4(
                                dst,
                                tma_kv.get_ptr(),
                                kv_full.data_ptr() + slot,
                                cutlass.Int32(c * QK_K),
                                routed_rows[g * 4],
                                routed_rows[g * 4 + 1],
                                routed_rows[g * 4 + 2],
                                routed_rows[g * 4 + 3],
                                group_mask,
                                cr,
                            )
                        else:
                            _gather4(
                                dst,
                                tma_kvr.get_ptr(),
                                kv_full.data_ptr() + slot,
                                cutlass.Int32(0),
                                routed_rows[g * 4],
                                routed_rows[g * 4 + 1],
                                routed_rows[g * 4 + 2],
                                routed_rows[g * 4 + 3],
                                group_mask,
                                cr,
                            )

    # =====================================================================
    # W8 - QK over the tile's set, N = 64; releases the rope slot (multicast).
    # =====================================================================
    if warp_idx == W_MMA_QK:
        idesc_qk = prims.Tcgen05InstrDesc.build(
            c_dtype=ACC_DTYPE, a_dtype=IO_DTYPE, b_dtype=IO_DTYPE, n_dim=nc, m_dim=M_TILE
        )
        while not prims.mbarrier_try_wait_parity(q_full, 0):
            pass
        dq = _compat48.tcgen05_smem_desc(
            start_address=sQ,
            leading_byte_offset=LBO_K,
            stride_byte_offset=SBO_LAT,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        dqr = _compat48.tcgen05_smem_desc(
            start_address=sQr,
            leading_byte_offset=LBO_K,
            stride_byte_offset=SBO_ROPE,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_64B,
        )
        dk_root = _compat48.tcgen05_smem_desc(
            start_address=sKv,
            leading_byte_offset=LBO_K,
            stride_byte_offset=SBO_LAT,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        dkr_root = _compat48.tcgen05_smem_desc(
            start_address=sKv,
            leading_byte_offset=LBO_K,
            stride_byte_offset=SBO_ROPE,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_64B,
        )
        sst = cutlass.Int32(0)
        sph = cutlass.Int32(0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            while not prims.mbarrier_try_wait_parity(
                s_empty.data_ptr() + sst, sph ^ cutlass.Int32(1)
            ):
                pass
            set_base = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(K_HDIM_STAGES)
            kvph = (kt // cutlass.Int32(NUM_KV_SETS)) % cutlass.Int32(2)
            stmem = cutlass.inttoptr(tmem_raw + sst * cutlass.Int32(nc), 6, cutlass.Float32)
            for c in cutlass.range_constexpr(K_HDIM_STAGES):
                slot = set_base + cutlass.Int32(c)
                while not prims.mbarrier_try_wait_parity(kv_full.data_ptr() + slot, kvph):
                    pass
                ko = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(SET_BYTES) + cutlass.Int32(
                    c * LAT_SLOT_BYTES
                )
                if cutlass.const_expr(c < N_LAT):
                    qo: cutlass.Constexpr[int] = c * nc * QK_K * EB
                    for kb in cutlass.range_constexpr(QK_K // GRAN if (ablate & 4) == 0 else 1):
                        g: cutlass.Constexpr[int] = kb * GRAN * EB
                        if prims.elect_sync():
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F8F6F4,
                                prims.CTAGroup.CTA_1,
                                stmem,
                                dk_root.advance_start_address(ko + g),
                                dq.advance_start_address(qo + g),
                                idesc_qk,
                                (c != 0) or (kb != 0),
                            )
                else:
                    for kb in cutlass.range_constexpr(R // GRAN):
                        g: cutlass.Constexpr[int] = kb * GRAN * EB
                        if prims.elect_sync():
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F8F6F4,
                                prims.CTAGroup.CTA_1,
                                stmem,
                                dkr_root.advance_start_address(ko + g),
                                dqr.advance_start_address(g),
                                idesc_qk,
                                True,
                            )
                    if prims.elect_sync():
                        if kt + cutlass.Int32(NUM_KV_SETS) < num_kt:
                            _release_slot(kv_empty.data_ptr() + slot, group_mask, cr)
            if prims.elect_sync():
                prims.tcgen05_commit(s_full.data_ptr() + sst, group=prims.CTAGroup.CTA_1)
            sst += cutlass.Int32(1)
            if sst == cutlass.Int32(ST_S):
                sst = cutlass.Int32(0)
                sph ^= cutlass.Int32(1)

    # =====================================================================
    # W11 - SwapsAb VP, N = 64; V stripe s is the tile's K latent slot s (released multicast).
    # =====================================================================
    if warp_idx == W_MMA_PV:
        idesc_pv = prims.Tcgen05InstrDesc.build(
            c_dtype=ACC_DTYPE,
            a_dtype=IO_DTYPE,
            b_dtype=IO_DTYPE,
            n_dim=nc,
            m_dim=PV_M,
            a_major=1,
            b_major=0,
        )
        dp_root = _compat48.tcgen05_smem_desc(
            start_address=sP,
            leading_byte_offset=16,
            stride_byte_offset=SBO_P,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        dv_root = _compat48.tcgen05_smem_desc(
            start_address=sKv,
            leading_byte_offset=LBO_V,
            stride_byte_offset=SBO_V,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        pst = cutlass.Int32(0)
        pph = cutlass.Int32(0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            while not prims.mbarrier_try_wait_parity(p_full.data_ptr() + pst, pph):
                pass
            oph = kt % cutlass.Int32(2)
            while not prims.mbarrier_try_wait_parity(o_empty, oph ^ cutlass.Int32(1)):
                pass
            pbase = pst * cutlass.Int32(QK_N * nc)
            set_base = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(K_HDIM_STAGES)
            kvph = (kt // cutlass.Int32(NUM_KV_SETS)) % cutlass.Int32(2)
            for s in cutlass.range_constexpr(V_HDIM_STAGES):
                slot = set_base + cutlass.Int32(s)
                while not prims.mbarrier_try_wait_parity(kv_full.data_ptr() + slot, kvph):
                    pass
                vso = (kt % cutlass.Int32(NUM_KV_SETS)) * cutlass.Int32(SET_BYTES) + cutlass.Int32(
                    s * LAT_SLOT_BYTES
                )
                otp = cutlass.inttoptr(tmem_raw + tmem_o_off + s * nc, 6, cutlass.Float32)
                for kb in cutlass.range_constexpr(QK_N // GRAN):
                    po: cutlass.Constexpr[int] = kb * GRAN * EB
                    vo: cutlass.Constexpr[int] = kb * V_KSTEP
                    if prims.elect_sync():
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F8F6F4,
                            prims.CTAGroup.CTA_1,
                            otp,
                            dv_root.advance_start_address(vso + vo),
                            dp_root.advance_start_address(pbase + po),
                            idesc_pv,
                            (kt > 0) or (kb != 0),
                        )
                if prims.elect_sync():
                    if kt + cutlass.Int32(NUM_KV_SETS) < num_kt:
                        _release_slot(kv_empty.data_ptr() + slot, group_mask, cr)
            if prims.elect_sync():
                prims.tcgen05_commit(o_full, group=prims.CTAGroup.CTA_1)
            if prims.elect_sync():
                if kt + cutlass.Int32(ST_P) < num_kt:
                    prims.tcgen05_commit(p_empty.data_ptr() + pst, group=prims.CTAGroup.CTA_1)
            pst += cutlass.Int32(1)
            if pst == cutlass.Int32(ST_P):
                pst = cutlass.Int32(0)
                pph ^= cutlass.Int32(1)

    # =====================================================================
    # W0-W3 - online softmax over the row's 4 head blocks, entries the row did not select masked.
    # =====================================================================
    if warp_idx < cutlass.Int32(4):
        prims.setmaxregister(REG_SOFTMAX, prims.SetMaxRegisterAction.INCREASE)
        lane = tidx % cutlass.Int32(32)
        col_group = lane % cutlass.Int32(4)
        row_idx = lane // cutlass.Int32(4)
        local_row_idx = row_idx % cutlass.Int32(4)
        base = prims.TmemAddr(tmem_raw)
        row0_t = base.row_id + warp_idx * cutlass.Int32(32)
        addr0 = (row0_t << cutlass.Int32(16)) | base.col_id
        addr1 = ((row0_t + cutlass.Int32(16)) << cutlass.Int32(16)) | base.col_id
        prev_max = cutlass.Array(ACC_DTYPE, rg * num_scale_groups, space=cutlass.AddressSpace.rmem)
        for i in cutlass.range_constexpr(rg * num_scale_groups):
            prev_max[i] = ACC_DTYPE(-3.0e38)
        stage = cutlass.Int32(0)
        phase = cutlass.Int32(0)
        # The four KV rows of a tile this thread's 16x256b fragments hold (offsets 0/8/16/24).
        kv_row_base = warp_idx * cutlass.Int32(32) + row_idx
        # This row's selection bits of those four entries, loaded one tile ahead (global, hidden behind a tile).
        sel_next = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
        sel_cur = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
        for k in cutlass.range_constexpr(4):
            e0 = first_entry + kv_row_base + cutlass.Int32(8 * k)
            m0 = cutlass.Int32(0)
            if (num_kt > cutlass.Int32(0)) and (e0 < union_total):
                if cutlass.const_expr(per_row):
                    # A negative global row inside the prefix is skipped (the gather zero-fills it).
                    if (rows_ptr + e0).load() >= cutlass.Int32(0):
                        m0 = cutlass.Int32(1)
                else:
                    m0 = cutlass.Int32((mask_ptr + e0).load()) & cutlass.Int32(0xFF)
            sel_next[k] = m0

        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            for k in cutlass.range_constexpr(4):
                sel_cur[k] = sel_next[k]
            for k in cutlass.range_constexpr(4):
                e1 = (
                    first_entry
                    + (kt + cutlass.Int32(1)) * cutlass.Int32(QK_N)
                    + kv_row_base
                    + cutlass.Int32(8 * k)
                )
                m1 = cutlass.Int32(0)
                if (kt + cutlass.Int32(1) < num_kt) and (e1 < union_total):
                    if cutlass.const_expr(per_row):
                        if (rows_ptr + e1).load() >= cutlass.Int32(0):
                            m1 = cutlass.Int32(1)
                    else:
                        m1 = cutlass.Int32((mask_ptr + e1).load()) & cutlass.Int32(0xFF)
                sel_next[k] = m1
            while not prims.mbarrier_try_wait_parity(s_full.data_ptr() + stage, phase):
                pass
            all_scores = cutlass.Array(ACC_DTYPE, rg * 16, space=cutlass.AddressSpace.rmem)
            for r in cutlass.range_constexpr(rg):
                frag0 = prims.tcgen05_ld(
                    "16x256b",
                    cutlass.inttoptr(
                        addr0 + stage * cutlass.Int32(nc) + cutlass.Int32(r * 16), 6, ACC_DTYPE
                    ),
                    num=q_repeats,
                )
                frag1 = prims.tcgen05_ld(
                    "16x256b",
                    cutlass.inttoptr(
                        addr1 + stage * cutlass.Int32(nc) + cutlass.Int32(r * 16), 6, ACC_DTYPE
                    ),
                    num=q_repeats,
                )
                for i in cutlass.range_constexpr(8):
                    all_scores[r * 16 + i] = frag0[i]
                    all_scores[r * 16 + 8 + i] = frag1[i]
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            # Fragment value i of a head block sits at KV row offset 8 * (((i%4)//2) + 2*(i//8)).
            for r in cutlass.range_constexpr(rg):
                for i in cutlass.range_constexpr(16):
                    sel: cutlass.Constexpr[int] = ((i % 4) // 2) + 2 * (i // 8)
                    if cutlass.const_expr(per_row):
                        bit = cutlass.Int32(0)
                    elif cutlass.const_expr(row_heads == ROW_HEADS):
                        bit = row
                    else:
                        # Value i of a 16-head block is head 8 ((i // 4) % 2) + ...: the block's second row.
                        bit = cutlass.Int32(2 * r + (i // 4) % 2)
                    if ((sel_cur[sel] >> bit) & cutlass.Int32(1)) == cutlass.Int32(0):
                        all_scores[r * 16 + i] = ACC_DTYPE(float("-inf"))
            for r in cutlass.range_constexpr(rg):
                scores_r = cutlass.Vector.from_elements(
                    tuple(all_scores[r * 16 + i] for i in range(16)), dtype=ACC_DTYPE
                )
                thread_max = _fragment_max4_f32(scores_r)
                reduced_max = cutlass.Vector.from_elements(
                    tuple(_warpgroup_row_max(thread_max[i]) for i in range(4)), dtype=ACC_DTYPE
                )
                atomic_value = reduced_max[0]
                if local_row_idx == cutlass.Int32(1):
                    atomic_value = reduced_max[1]
                elif local_row_idx == cutlass.Int32(2):
                    atomic_value = reduced_max[2]
                elif local_row_idx == cutlass.Int32(3):
                    atomic_value = reduced_max[3]
                atomic_value = _fmax(
                    atomic_value,
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=atomic_value,
                        offset=16,
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    ),
                )
                if lane < cutlass.Int32(16):
                    max_head = col_group * cutlass.Int32(4) + local_row_idx
                    max_slot = (
                        (stage * cutlass.Int32(rg) + cutlass.Int32(r))
                        * cutlass.Int32(4 * num_heads)
                        + warp_idx * cutlass.Int32(num_heads)
                        + max_head
                    )
                    softmax_max[max_slot] = atomic_value
            prims.barrier_cta_sync(BAR_SM0, thread_count=128)
            if (warp_idx == cutlass.Int32(0)) and (lane == cutlass.Int32(0)):
                prims.mbarrier_arrive(s_empty.data_ptr() + stage, relaxed=True)
            tile_max = cutlass.Array(
                ACC_DTYPE, rg * num_scale_groups, space=cutlass.AddressSpace.rmem
            )
            max_group = col_group * cutlass.Int32(num_scale_groups)
            for r in cutlass.range_constexpr(rg):
                max_stage = (stage * cutlass.Int32(rg) + cutlass.Int32(r)) * cutlass.Int32(
                    4 * num_heads
                )
                tm = (softmax_max.data_ptr() + max_stage + max_group).load(
                    count=num_scale_groups, alignment=scale_alignment
                )
                for max_warp in cutlass.range_constexpr(1, 4):
                    tm = _max4_f32(
                        tm,
                        (
                            softmax_max.data_ptr() + max_stage + max_warp * num_heads + max_group
                        ).load(count=num_scale_groups, alignment=scale_alignment),
                    )
                for i in cutlass.range_constexpr(num_scale_groups):
                    tile_max[r * num_scale_groups + i] = tm[i]

            while not prims.mbarrier_try_wait_parity(
                c_empty.data_ptr() + stage, phase ^ cutlass.Int32(1)
            ):
                pass
            while not prims.mbarrier_try_wait_parity(
                p_empty.data_ptr() + stage, phase ^ cutlass.Int32(1)
            ):
                pass

            stat_base = stage * cutlass.Int32(rg * num_heads * 3)
            head_base = lane * cutlass.Int32(num_scale_groups)
            smem_swizzle = cutlass.Swizzle.from_name("s128b")
            for r in cutlass.range_constexpr(rg):
                pm = cutlass.Vector.from_elements(
                    tuple(prev_max[r * num_scale_groups + i] for i in range(num_scale_groups)),
                    dtype=ACC_DTYPE,
                )
                tm = cutlass.Vector.from_elements(
                    tuple(tile_max[r * num_scale_groups + i] for i in range(num_scale_groups)),
                    dtype=ACC_DTYPE,
                )
                new_max = _max4_f32(pm, tm)
                corr = cute.math.exp2((pm - new_max) * scale_log2, fastmath=True)
                scores_r = cutlass.Vector.from_elements(
                    tuple(all_scores[r * 16 + i] for i in range(16)), dtype=ACC_DTYPE
                )
                scaled = _scale_scores_packed(scores_r, new_max, scale_log2, num_heads)
                # An unselected entry (-inf) contributes exactly 0, even while the row's max is
                # still the -3e38 of "no selection seen yet": -inf * s + bias is -inf.
                if cutlass.const_expr((ablate & 2) == 0):
                    probs = cute.math.exp2(scaled, fastmath=True)
                else:
                    probs = scaled
                thread_sum = _fragment_sum4(probs)
                warp_sum = cutlass.Vector.from_elements(
                    tuple(_warpgroup_row_sum(thread_sum[i]) for i in range(4)), dtype=ACC_DTYPE
                )
                if lane < cutlass.Int32(4):
                    (
                        softmax_sum.data_ptr()
                        + stage * cutlass.Int32(rg * 4 * num_heads)
                        + cutlass.Int32(r * 4 * num_heads)
                        + warp_idx * cutlass.Int32(num_heads)
                        + lane * cutlass.Int32(num_scale_groups)
                    ).store(warp_sum, alignment=scale_alignment)
                if (warp_idx == cutlass.Int32(0)) and (lane < cutlass.Int32(4)):
                    rb = stat_base + cutlass.Int32(r * num_heads * 3)
                    (compact_stats.data_ptr() + rb + cutlass.Int32(num_heads) + head_base).store(
                        new_max, alignment=scale_alignment
                    )
                    (
                        compact_stats.data_ptr() + rb + cutlass.Int32(2 * num_heads) + head_base
                    ).store(corr, alignment=scale_alignment)
                for half in cutlass.range_constexpr(2):
                    half_probs = cutlass.Vector.from_elements(
                        tuple(probs[half * 8 + i] for i in range(8)), dtype=ACC_DTYPE
                    )
                    packed_p = half_probs.to(IO_DTYPE).bitcast(cutlass.Int32)
                    address_row = lane % cutlass.Int32(8)
                    address_segment = (lane // cutlass.Int32(8)) % cutlass.Int32(2)
                    row_start = (
                        stage * cutlass.Int32(nc * QK_N)
                        + (cutlass.Int32(r * 16) + address_segment * cutlass.Int32(8) + address_row)
                        * cutlass.Int32(QK_N)
                        + (warp_idx * cutlass.Int32(2) + cutlass.Int32(half)) * cutlass.Int32(16)
                    )
                    prims.stmatrix(
                        (sP.data_ptr() + row_start).apply_swizzle(smem_swizzle),
                        [packed_p[0], packed_p[1]],
                        prims.MMALayout.COL,
                        shape=prims.StoreShape.M16N8,
                    )
                for i in cutlass.range_constexpr(num_scale_groups):
                    prev_max[r * num_scale_groups + i] = new_max[i]
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            if prims.elect_sync():
                prims.mbarrier_arrive(p_full.data_ptr() + stage)
            if lane < cutlass.Int32(4):
                prims.mbarrier_arrive(c_full.data_ptr() + stage)
            stage += cutlass.Int32(1)
            if stage == cutlass.Int32(ST_S):
                stage = cutlass.Int32(0)
                phase ^= cutlass.Int32(1)

    # =====================================================================
    # W4-7 - correction / rescale / epilogue over the 64 columns.
    # =====================================================================
    if (warp_idx >= cutlass.Int32(W_CORR0)) and (warp_idx < cutlass.Int32(W_CORR0 + 4)):
        prims.setmaxregister(REG_CORRECTION, prims.SetMaxRegisterAction.INCREASE)
        lane = tidx % cutlass.Int32(32)
        corr_warp = warp_idx - cutlass.Int32(W_CORR0)
        out_row = corr_warp * cutlass.Int32(32) + lane
        base = prims.TmemAddr(tmem_raw)
        my_addr = ((base.row_id + corr_warp * cutlass.Int32(32)) << 16) | base.col_id
        cst = cutlass.Int32(0)
        cph = cutlass.Int32(0)
        cthread = corr_warp * cutlass.Int32(32) + lane
        # Thread j < 64 keeps column j's running sum; (head block, head, packed stats slot) of column j.
        jr = cthread // cutlass.Int32(num_heads)
        jh = cthread % cutlass.Int32(num_heads)
        jph = (
            (jh % cutlass.Int32(2))
            + cutlass.Int32(4) * ((jh // cutlass.Int32(2)) % cutlass.Int32(4))
            + cutlass.Int32(2) * (jh // cutlass.Int32(8))
        )
        run_sum = ACC_DTYPE(0.0)
        for kt in cutlass.range(0, num_kt, 1, unroll=1):
            while not prims.mbarrier_try_wait_parity(c_full.data_ptr() + cst, cph):
                pass
            if cthread < cutlass.Int32(nc):
                rbj = cst * cutlass.Int32(rg * num_heads * 3) + jr * cutlass.Int32(num_heads * 3)
                cj = compact_stats[rbj + cutlass.Int32(2 * num_heads) + jph]
                pb = (cst * cutlass.Int32(rg) + jr) * cutlass.Int32(4 * num_heads) + jph
                ts = softmax_sum[pb]
                for w in cutlass.range_constexpr(1, 4):
                    ts = ts + softmax_sum[pb + cutlass.Int32(w * num_heads)]
                run_sum = run_sum * cj + ts
            oph = kt % cutlass.Int32(2)
            if kt > cutlass.Int32(0):
                while not prims.mbarrier_try_wait_parity(o_full, oph ^ cutlass.Int32(1)):
                    pass
                rbs = cst * cutlass.Int32(rg * num_heads * 3)
                for s in cutlass.range_constexpr(N_V if (ablate & 1) == 0 else 0):
                    for c0 in cutlass.range_constexpr(0, nc, CORR_CHUNK):
                        cw: cutlass.Constexpr[int] = min(CORR_CHUNK, nc - c0)
                        tile_c = _tmem_ld_cols(my_addr + tmem_o_off + s * nc + c0, cw)
                        factors = []
                        for r in cutlass.range_constexpr(c0 // num_heads, (c0 + cw) // num_heads):
                            packed_corr = (
                                compact_stats.data_ptr()
                                + rbs
                                + cutlass.Int32(r * num_heads * 3 + 2 * num_heads)
                            ).load(count=num_heads, alignment=16)
                            for h in cutlass.range_constexpr(num_heads):
                                ph: cutlass.Constexpr[int] = H16_LOGICAL_TO_PACKED_STATS[h]
                                factors.append(packed_corr[ph])
                        corr_c = cutlass.Vector.from_elements(tuple(factors), dtype=ACC_DTYPE)
                        prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                        _tmem_st_cols(my_addr + tmem_o_off + s * nc + c0, tile_c * corr_c, cw)
                prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                if prims.elect_sync():
                    prims.mbarrier_arrive(o_empty, relaxed=True)
            if prims.elect_sync():
                prims.mbarrier_arrive(c_empty.data_ptr() + cst, relaxed=True)
            cst += cutlass.Int32(1)
            if cst == cutlass.Int32(ST_C):
                cst = cutlass.Int32(0)
                cph ^= cutlass.Int32(1)

        # Final normalization into this CTA's partial (bf16, in the K/V ring: every MMA that read the ring has
        # completed once the last o_full has landed, and every peer's multicast into it before its last kv_full).
        partial_o = sKv.data_ptr()
        po16 = cutlass.Pointer(partial_o, dtype=OUT_DTYPE)
        if num_kt > cutlass.Int32(0):
            final_phase = (num_kt - cutlass.Int32(1)) % cutlass.Int32(2)
            while not prims.mbarrier_try_wait_parity(o_full, final_phase):
                pass
            last_stage = (num_kt - cutlass.Int32(1)) % cutlass.Int32(ST_C)
            if cthread < cutlass.Int32(nc):
                jr = cthread // cutlass.Int32(num_heads)
                jh = cthread % cutlass.Int32(num_heads)
                ph = (
                    (jh % cutlass.Int32(2))
                    + cutlass.Int32(4) * ((jh // cutlass.Int32(2)) % cutlass.Int32(4))
                    + cutlass.Int32(2) * (jh // cutlass.Int32(8))
                )
                rb = last_stage * cutlass.Int32(rg * num_heads * 3) + jr * cutlass.Int32(
                    num_heads * 3
                )
                fsum = run_sum
                fmax = compact_stats[rb + cutlass.Int32(num_heads) + ph]
                # The native bmm2 scale (KV dequant) folds into the normalization.
                inv_smem[cthread] = o_scale / _fmax(fsum, ACC_DTYPE(1.0e-30))
                if cutlass.const_expr(partials):
                    _store_stats(stat_ws, packed_q0, chunk, cthread, fmax, fsum, nc, num_chunks)
                else:
                    _publish_stats(
                        partial_stats, chunk, peer_base, cthread, fmax, fsum, nc, num_chunks
                    )
            prims.barrier_cta_sync(BAR_CORR, thread_count=128)
            for s in cutlass.range_constexpr(N_V):
                out_col = s * PV_M + out_row
                for c0 in cutlass.range_constexpr(0, nc, CORR_CHUNK):
                    cw: cutlass.Constexpr[int] = min(CORR_CHUNK, nc - c0)
                    tile_c = _tmem_ld_cols(my_addr + tmem_o_off + s * nc + c0, cw)
                    inv_c = (inv_smem.data_ptr() + c0).load(count=cw, alignment=16)
                    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                    for j in cutlass.range_constexpr(cw):
                        (po16 + _pswz(cutlass.Int32(c0 + j), out_col, nc)).store(
                            OUT_DTYPE(tile_c[j] * inv_c[j])
                        )
        else:
            # Empty participant: the neutral partial (O = 0, max = -3e38, sum = 0).
            for s in cutlass.range_constexpr(N_V):
                out_col = s * PV_M + out_row
                for j in cutlass.range_constexpr(nc):
                    (po16 + cutlass.Int32(j * L) + out_col).store(OUT_DTYPE(0.0))
            if cthread < cutlass.Int32(nc):
                if cutlass.const_expr(partials):
                    _store_stats(
                        stat_ws,
                        packed_q0,
                        chunk,
                        cthread,
                        ACC_DTYPE(-3.0e38),
                        ACC_DTYPE(0.0),
                        nc,
                        num_chunks,
                    )
                else:
                    _publish_stats(
                        partial_stats,
                        chunk,
                        peer_base,
                        cthread,
                        ACC_DTYPE(-3.0e38),
                        ACC_DTYPE(0.0),
                        nc,
                        num_chunks,
                    )

    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    prims.barrier_cta_sync(0)
    if cutlass.const_expr(partials):
        # No cluster: this CTA's normalized partial (swizzled head rows, as in SMEM) goes to its global slot
        # [row][chunk] and ``merge_partials`` combines the chunks with the DSMEM merge's arithmetic.
        if warp_idx == W_MMA_PV:
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            prims.tcgen05_dealloc(tmem_ptr, tmem_cols, group="cta_1")
        _store_partial(
            cutlass.Pointer(sKv.data_ptr(), dtype=OUT_DTYPE),
            part_ws,
            packed_q0,
            chunk,
            tidx,
            nc,
            num_chunks,
        )
    else:
        if cutlass.const_expr(num_chunks == 1):
            if warp_idx == W_MMA_PV:
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                prims.tcgen05_dealloc(tmem_ptr, tmem_cols, group="cta_1")
        _reduce_union_output(
            cutlass.Pointer(sKv.data_ptr(), dtype=OUT_DTYPE),
            partial_stats,
            coef_smem,
            sole_smem,
            o,
            tidx,
            packed_q0,
            chunk,
            peer_base,
            scale_log2,
            nc,
            num_chunks,
        )
        prims.barrier_cta_sync(0)
        if cutlass.const_expr(num_chunks > 1):
            if warp_idx == W_MMA_PV:
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                prims.tcgen05_dealloc(tmem_ptr, tmem_cols, group="cta_1")
        # No CTA leaves while a peer may still read its partial (DSMEM) or target its barriers.
        if cutlass.const_expr(num_chunks * rows_per_cluster > 1):
            prims.barrier_cluster_arrive()
            prims.barrier_cluster_wait()


@cute.jit
def _pswz(j, col, nc: cutlass.Constexpr[int]):
    """Element offset of (head j, latent column col) in a CTA's BF16 partial [nc][512] in SMEM: with 64 heads the
    16-byte chunk index of each head row is XOR-swizzled by j % 8 (the merge reads the same map). Layout only: values
    are unchanged."""
    if cutlass.const_expr(nc == ROW_HEADS):
        return (
            j * cutlass.Int32(L)
            + (((col >> cutlass.Int32(3)) ^ (j & cutlass.Int32(7))) << cutlass.Int32(3))
            + (col & cutlass.Int32(7))
        )
    return j * cutlass.Int32(L) + col


@cute.jit
def _store_stats(
    stat_ws,
    packed_q0,
    chunk,
    j,
    fmax,
    fsum,
    nc: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
):
    """Column j's (max, sum) of this chunk into the global stats slot [query row][chunk][j] (partials mode)."""
    qrow = packed_q0 // cutlass.Int32(nc // NUM_HEADS)
    off = ((qrow * cutlass.Int32(num_chunks) + chunk) * cutlass.Int32(nc) + j) * cutlass.Int32(2)
    sp = stat_ws.iterator.raw_ptr()
    (sp + off).store(fmax)
    (sp + off + cutlass.Int32(1)).store(fsum)


@cute.jit
def _store_partial(
    po16,
    part_ws,
    packed_q0,
    chunk,
    tidx,
    nc: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
):
    """The CTA's BF16 partial [nc][512] (SMEM, swizzled) into its global slot [query row][chunk], 16-byte vectors."""
    qrow = packed_q0 // cutlass.Int32(nc // NUM_HEADS)
    gp = part_ws.iterator.raw_ptr() + (qrow * cutlass.Int32(num_chunks) + chunk) * cutlass.Int32(
        nc * L
    )
    for it in cutlass.range_constexpr(nc * L // 8 // THREADS):
        v = tidx * cutlass.Int32(8) + cutlass.Int32(it * THREADS * 8)
        (gp + v).store((po16 + v).load(count=8, alignment=16), alignment=16)


#: Heads of one merge CTA (512 threads, one 16-byte output vector each).
MERGE_HEADS: int = 8


@cute.kernel
def _merge_partials_kernel(
    part_ws: cute.Tensor,
    stat_ws: cute.Tensor,
    o: cute.Tensor,
    bmm1_scale: cute.Tensor,
    num_chunks: cutlass.Constexpr[int],
) -> None:
    """Merge the chunk partials of one query row's 8 heads: the DSMEM merge's arithmetic (``_reduce_union_output``)
    on the partials and stats the chunk CTAs left in global memory, so the output is bit for bit the clustered
    kernel's at the same chunk count."""
    coef_smem = cutlass.Array(
        ACC_DTYPE, MERGE_HEADS * num_chunks, space=cutlass.AddressSpace.smem, alignment=16
    )
    sole_smem = cutlass.Array(
        cutlass.Int32, MERGE_HEADS, space=cutlass.AddressSpace.smem, alignment=16
    )
    tidx, _, _ = cute.arch.thread_idx()
    hg, qrow, _ = cute.arch.block_idx()
    # The consumer (the w_uv weight stream) may launch at once; it waits for this grid before reading the output.
    if tidx == cutlass.Int32(0):
        prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
    prims.griddepcontrol(prims.GridDepAction.WAIT)
    scale_log2 = bmm1_scale[1]
    jl = tidx // cutlass.Int32(L // 8)
    j = hg * cutlass.Int32(MERGE_HEADS) + jl
    col = (tidx % cutlass.Int32(L // 8)) * cutlass.Int32(8)
    pp = part_ws.iterator.raw_ptr()
    sp = stat_ws.iterator.raw_ptr()
    # This thread's vector of every partial is requested first, so its loads overlap the coefficients' (one round).
    raws = [
        (
            pp
            + (qrow * cutlass.Int32(num_chunks) + cutlass.Int32(k)) * cutlass.Int32(ROW_HEADS * L)
            + _pswz(j, col, ROW_HEADS)
        ).load(count=8, alignment=16)
        for k in range(num_chunks)
    ]
    if tidx < cutlass.Int32(MERGE_HEADS):
        jc = hg * cutlass.Int32(MERGE_HEADS) + tidx
        global_max = ACC_DTYPE(-3.0e38)
        for peer in cutlass.range_constexpr(num_chunks):
            off = (
                (qrow * cutlass.Int32(num_chunks) + cutlass.Int32(peer)) * cutlass.Int32(ROW_HEADS)
                + jc
            ) * 2
            global_max = _fmax(global_max, (sp + off).load())
        weights = cutlass.Array(ACC_DTYPE, num_chunks, space=cutlass.AddressSpace.rmem)
        global_mass = ACC_DTYPE(0.0)
        nonzero_peers = cutlass.Int32(0)
        sole_peer = cutlass.Int32(0)
        for peer in cutlass.range_constexpr(num_chunks):
            off = (
                (qrow * cutlass.Int32(num_chunks) + cutlass.Int32(peer)) * cutlass.Int32(ROW_HEADS)
                + jc
            ) * 2
            peer_max = (sp + off).load()
            peer_sum = (sp + off + cutlass.Int32(1)).load()
            if peer_sum != ACC_DTYPE(0.0):
                nonzero_peers += cutlass.Int32(1)
                sole_peer = cutlass.Int32(peer)
            w = peer_sum * cute.math.exp2((peer_max - global_max) * scale_log2, fastmath=True)
            weights[peer] = w
            global_mass += w
        inv_mass = ACC_DTYPE(1.0) / _fmax(global_mass, ACC_DTYPE(1.0e-30))
        for peer in cutlass.range_constexpr(num_chunks):
            coef_smem[tidx * cutlass.Int32(num_chunks) + cutlass.Int32(peer)] = (
                weights[peer] * inv_mass
            )
        sole = cutlass.Int32(-1)
        if nonzero_peers == cutlass.Int32(1):
            sole = sole_peer
        sole_smem[tidx] = sole
    prims.barrier_cta_sync(0)
    merged_v = cutlass.Vector.from_elements(
        tuple(ACC_DTYPE(0.0) for _ in range(8)), dtype=ACC_DTYPE
    )
    for k in cutlass.range_constexpr(num_chunks):
        merged_v += (
            raws[k].to(ACC_DTYPE) * coef_smem[jl * cutlass.Int32(num_chunks) + cutlass.Int32(k)]
        )
    merged = merged_v.to(OUT_DTYPE)
    sole = sole_smem[jl]
    for k in cutlass.range_constexpr(num_chunks):
        if sole == cutlass.Int32(k):
            merged = raws[k]
    (o.iterator.raw_ptr() + (qrow * cutlass.Int32(ROW_HEADS) + j) * cutlass.Int32(L) + col).store(
        merged, alignment=16
    )


@cute.jit
def _launch_merge_partials(
    part_ws: cute.Tensor,
    stat_ws: cute.Tensor,
    output: cute.Tensor,
    bmm1_scale: cute.Tensor,
    num_rows: cutlass.Int32,
    stream: cuda_driver.CUstream,
    num_chunks: cutlass.Constexpr[int],
) -> None:
    _merge_partials_kernel(part_ws, stat_ws, output, bmm1_scale, num_chunks).launch(
        grid=(ROW_HEADS // MERGE_HEADS, num_rows, 1),
        block=(THREADS, 1, 1),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def _publish_stats(
    partial_stats,
    chunk,
    peer_base,
    j,
    fmax,
    fsum,
    nc: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
):
    """Column j's (max, sum) of this chunk into slot [chunk][j] of every merge peer's table (its own included);
    the cluster barrier before the merge orders the stores."""
    off = (chunk * cutlass.Int32(nc) + j) * cutlass.Int32(2)
    if cutlass.const_expr(num_chunks == 1):
        partial_stats[off] = fmax
        partial_stats[off + cutlass.Int32(1)] = fsum
    else:
        for peer in cutlass.range_constexpr(num_chunks):
            remote = prims.mapa(partial_stats.data_ptr(), peer_base + cutlass.Int32(peer))
            remote[off] = fmax
            remote[off + cutlass.Int32(1)] = fsum


@cute.jit
def _reduce_union_output(
    po16,
    partial_stats,
    coef_smem,
    sole_smem,
    o: cute.Tensor,
    tidx,
    packed_q0,
    chunk,
    peer_base,
    scale_log2,
    nc: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
) -> None:
    """Merge the row's chunk partials of its 64 head outputs and store them: pseudo-row (packed_q0 + j // 16), head
    j % 16, for j < 64. One chunk copies its normalized partial; with several, thread j < 64 turns column j's peer
    stats into per-peer weights (the GLM-5.2 union kernel's arithmetic), and a column with exactly one nonzero partial
    copies that partial through unchanged. Chunk k stores the k-th share of the row's output."""
    if cutlass.const_expr(num_chunks > 1):
        prims.barrier_cluster_arrive()
        prims.barrier_cluster_wait()
        if tidx < cutlass.Int32(nc):
            global_max = ACC_DTYPE(-3.0e38)
            for peer in cutlass.range_constexpr(num_chunks):
                global_max = _fmax(
                    global_max,
                    partial_stats[(cutlass.Int32(peer * nc) + tidx) * cutlass.Int32(2)],
                )
            weights = cutlass.Array(ACC_DTYPE, num_chunks, space=cutlass.AddressSpace.rmem)
            global_mass = ACC_DTYPE(0.0)
            nonzero_peers = cutlass.Int32(0)
            sole_peer = cutlass.Int32(0)
            for peer in cutlass.range_constexpr(num_chunks):
                stat_offset = (cutlass.Int32(peer * nc) + tidx) * cutlass.Int32(2)
                peer_max = partial_stats[stat_offset]
                peer_sum = partial_stats[stat_offset + cutlass.Int32(1)]
                if peer_sum != ACC_DTYPE(0.0):
                    nonzero_peers += cutlass.Int32(1)
                    sole_peer = cutlass.Int32(peer)
                w = peer_sum * cute.math.exp2((peer_max - global_max) * scale_log2, fastmath=True)
                weights[peer] = w
                global_mass += w
            inv_mass = ACC_DTYPE(1.0) / _fmax(global_mass, ACC_DTYPE(1.0e-30))
            for peer in cutlass.range_constexpr(num_chunks):
                coef_smem[tidx * cutlass.Int32(num_chunks) + cutlass.Int32(peer)] = (
                    weights[peer] * inv_mass
                )
            sole = cutlass.Int32(-1)
            if nonzero_peers == cutlass.Int32(1):
                sole = sole_peer
            sole_smem[tidx] = sole
        prims.barrier_cta_sync(0)
    total_vectors: cutlass.Constexpr[int] = nc * L // 8
    first_vector = (chunk * cutlass.Int32(total_vectors)) // cutlass.Int32(num_chunks)
    end_vector = ((chunk + cutlass.Int32(1)) * cutlass.Int32(total_vectors)) // cutlass.Int32(
        num_chunks
    )
    vectors_per_thread: cutlass.Constexpr[int] = (total_vectors + num_chunks * THREADS - 1) // (
        num_chunks * THREADS
    )
    o_ptr = o.iterator.raw_ptr()
    for vector_iter in cutlass.range_constexpr(vectors_per_thread):
        flat_vector = first_vector + tidx + cutlass.Int32(vector_iter * THREADS)
        if flat_vector < end_vector:
            j = flat_vector // cutlass.Int32(L // 8)
            col = (flat_vector % cutlass.Int32(L // 8)) * cutlass.Int32(8)
            out_off = (packed_q0 * cutlass.Int32(NUM_HEADS) + j) * cutlass.Int32(L) + col
            if cutlass.const_expr(num_chunks == 1):
                v = (po16 + _pswz(j, col, nc)).load(count=8, alignment=16)
                (o_ptr + out_off).store(v, alignment=16)
            else:
                raws = [
                    (prims.mapa(po16, peer_base + cutlass.Int32(k)) + _pswz(j, col, nc)).load(
                        count=8, alignment=16
                    )
                    for k in range(num_chunks)
                ]
                merged_v = cutlass.Vector.from_elements(
                    tuple(ACC_DTYPE(0.0) for _ in range(8)), dtype=ACC_DTYPE
                )
                for k in cutlass.range_constexpr(num_chunks):
                    merged_v += (
                        raws[k].to(ACC_DTYPE)
                        * coef_smem[j * cutlass.Int32(num_chunks) + cutlass.Int32(k)]
                    )
                merged = merged_v.to(OUT_DTYPE)
                sole = sole_smem[j]
                for k in cutlass.range_constexpr(num_chunks):
                    if sole == cutlass.Int32(k):
                        merged = raws[k]
                (o_ptr + out_off).store(merged, alignment=16)


@cute.jit
def _launch_fmha_union_h64(
    q_storage: cute.Tensor,
    kv_storage: cute.Tensor,
    union_rows: cute.Tensor,
    union_mask: cute.Tensor,
    union_count: cute.Tensor,
    output: cute.Tensor,
    bmm1_scale: cute.Tensor,
    bmm2_scale: cute.Tensor,
    layer_offset: cutlass.Int32,
    union_stride: cutlass.Int32,
    num_seqs: cutlass.Int32,
    part_ws: cute.Tensor,
    stat_ws: cute.Tensor,
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    q_nope_src: cute.Tensor,
    stream: cuda_driver.CUstream,
    rows_per_seq: cutlass.Constexpr[int],
    rows_per_cluster: cutlass.Constexpr[int],
    num_chunks: cutlass.Constexpr[int],
    ablate: cutlass.Constexpr[int] = 0,
    row_heads: cutlass.Constexpr[int] = ROW_HEADS,
    per_row: cutlass.Constexpr[bool] = False,
    partials: cutlass.Constexpr[bool] = False,
    qrope: cutlass.Constexpr[bool] = False,
    qnope: cutlass.Constexpr[bool] = False,
) -> None:
    num_heads = NUM_HEADS
    blocks = _blocks_per_cta(row_heads, rows_per_seq)

    def q_tensor_map(offset, inner, box_inner, swizzle):
        # Q [rows, 64, 576] viewed as [rows x 4 head blocks, 16, 576]; a box is one query row's 4 blocks.
        return cuda.create_tensor_map_tiled(
            global_address=(q_storage.iterator + offset).toint(),
            dtype=IO_DTYPE,
            global_dims=[inner, num_heads, q_storage.shape[0]],
            global_strides=[
                KV_STRIDE * EB // 16,
                num_heads * KV_STRIDE * EB // 16,
            ],
            box_dims=[box_inner, num_heads, blocks],
            swizzle=swizzle,
        )

    tma_ql = q_tensor_map(0, L, QK_K, cuda.TensorMapSwizzle.s128b)
    tma_qr = q_tensor_map(L, R, R, cuda.TensorMapSwizzle.s64b)
    tma_kv = cuda.create_tensor_map_tiled(
        global_address=kv_storage.iterator.toint(),
        dtype=IO_DTYPE,
        global_dims=[KV_STRIDE, kv_storage.shape[0]],
        global_strides=[KV_STRIDE * EB // 16],
        box_dims=[QK_K, 1],
        swizzle=cuda.TensorMapSwizzle.s128b,
    )
    tma_kvr = cuda.create_tensor_map_tiled(
        global_address=(kv_storage.iterator + L).toint(),
        dtype=IO_DTYPE,
        global_dims=[R, kv_storage.shape[0]],
        global_strides=[KV_STRIDE * EB // 16],
        box_dims=[R, 1],
        swizzle=cuda.TensorMapSwizzle.s64b,
    )
    _fmha_union_h64_kernel(
        tma_ql,
        tma_qr,
        tma_kv,
        tma_kvr,
        union_rows,
        union_mask,
        union_count,
        output,
        bmm1_scale,
        bmm2_scale,
        layer_offset,
        union_stride,
        rows_per_seq,
        rows_per_cluster,
        num_chunks,
        ablate,
        row_heads,
        per_row,
        part_ws,
        stat_ws,
        partials,
        q_src,
        cos_sin,
        q_nope_src,
        qrope,
        qnope,
    ).launch(
        grid=(num_chunks, rows_per_seq if row_heads == ROW_HEADS else 1, num_seqs),
        block=(THREADS, 1, 1),
        cluster=(1, 1, 1) if partials else (num_chunks, rows_per_cluster, 1),
        stream=stream,
        min_blocks_per_mp=1,
        use_pdl=True,
    )


@dataclass(frozen=True)
class UnionH64Specialization:
    rows_per_seq: int
    rows_per_cluster: int
    num_chunks: int
    #: Lab-only removal oracles (wrong outputs): bit0 no O rescale, bit1 no exp, bit2 1/4 of the latent QK.
    ablate: int = 0
    #: Heads per query row: 64 (attention DP, a CTA per row) or 8 (TP8, a CTA per sequence's rows).
    row_heads: int = ROW_HEADS
    #: Per-row mode (64 heads): every row attends its own native global rows, no union (``prepare_per_row_runner``).
    per_row: bool = False
    #: Per-row mode without a cluster: each chunk CTA writes its normalized partial + (max, sum) to global memory and
    #: ``merge_partials`` combines them (bit for bit the cluster's DSMEM merge at the same chunk count).
    partials: bool = False
    #: Per-row mode: W10 rotates and quantizes the row's q_pe in the kernel (``q_src`` / ``cos_sin``) instead of W9
    #: loading the preprocessed rope segment of ``quant_q_buffer`` (bit for bit the same bytes in sQr).
    qrope: bool = False
    #: With ``qrope``: the q_nope e4m3 bytes too, converted from w_uk's BF16 output (``quantCopy`` at unit scale).
    qnope: bool = False

    def validate(self) -> None:
        if not 1 <= self.rows_per_seq <= MAX_ROWS_PER_SEQ:
            raise ValueError(
                f"rows_per_seq must be in [1, {MAX_ROWS_PER_SEQ}], got {self.rows_per_seq}"
            )
        if self.rows_per_cluster < 1 or self.rows_per_seq % self.rows_per_cluster:
            raise ValueError(
                f"rows_per_cluster {self.rows_per_cluster} must divide rows_per_seq {self.rows_per_seq}"
            )
        if self.partials and not self.per_row:
            raise ValueError("partials mode is per-row only")
        if self.qrope and not self.per_row:
            raise ValueError("the in-kernel query RoPE is per-row only")
        if self.qnope and not self.qrope:
            raise ValueError("the in-kernel q_nope conversion comes with the in-kernel query RoPE")
        if not 1 <= self.num_chunks <= MAX_CHUNKS:
            raise ValueError(f"num_chunks must be in [1, {MAX_CHUNKS}], got {self.num_chunks}")
        blocks = _blocks_per_cta(self.row_heads, self.rows_per_seq)
        if self.per_row and (self.row_heads != ROW_HEADS or self.rows_per_cluster != 1):
            raise ValueError("per-row mode: 64 heads, no multicast group")
        if self.row_heads != ROW_HEADS and (self.rows_per_cluster != 1 or blocks > HEAD_BLOCKS):
            raise ValueError(
                "8-head rows: one CTA holds a whole sequence of at most 8 rows, no multicast group"
            )
        if not self.partials and self.num_chunks * self.rows_per_cluster > MAX_CLUSTER:
            raise ValueError(
                f"a cluster of {self.num_chunks} x {self.rows_per_cluster} CTAs exceeds {MAX_CLUSTER}"
            )


def _fake_tensors() -> tuple[object, ...]:
    make_fake = cute.runtime.make_fake_compact_tensor
    total_q = cute.sym_int64()
    seqs = cute.sym_int64()
    ucap = cute.sym_int64()
    return (
        make_fake(
            cutlass.Uint8, (total_q, NUM_HEADS, KV_STRIDE), stride_order=(2, 1, 0), assumed_align=16
        ),
        make_fake(
            cutlass.Uint8, (cute.sym_int64(), KV_STRIDE), stride_order=(1, 0), assumed_align=16
        ),
        make_fake(cutlass.Int32, (seqs, ucap), stride_order=(1, 0), assumed_align=16),
        make_fake(
            cutlass.Uint8,
            (cute.sym_int64(), cute.sym_int64()),
            stride_order=(1, 0),
            assumed_align=16,
        ),
        make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
        make_fake(OUT_DTYPE, (total_q, NUM_HEADS, L), stride_order=(2, 1, 0), assumed_align=16),
        make_fake(cutlass.Float32, (2,), stride_order=(0,), assumed_align=4),
        make_fake(cutlass.Float32, (1,), stride_order=(0,), assumed_align=4),
    )


def _fake_ws() -> tuple[object, ...]:
    make_fake = cute.runtime.make_fake_compact_tensor
    return (
        make_fake(OUT_DTYPE, (cute.sym_int64(),), stride_order=(0,), assumed_align=16),
        make_fake(cutlass.Float32, (cute.sym_int64(),), stride_order=(0,), assumed_align=16),
    )


def _fake_qrope() -> tuple[object, ...]:
    make_fake = cute.runtime.make_fake_compact_tensor
    return (
        make_fake(
            cutlass.BFloat16,
            (cute.sym_int64(), ROW_HEADS, QROPE_HEAD_DIM),
            stride_order=(2, 1, 0),
            assumed_align=16,
        ),
        make_fake(cutlass.Float32, (cute.sym_int64(),), stride_order=(0,), assumed_align=16),
        make_fake(
            cutlass.BFloat16,
            (cute.sym_int64(), ROW_HEADS, KV_STRIDE),
            stride_order=(2, 1, 0),
            assumed_align=16,
        ),
    )


def compile_union_h64(spec: UnionH64Specialization, device_index: int) -> object:
    spec.validate()
    key = (device_index, spec)
    cached = _COMPILE_CACHE.get(key)
    if cached is not None:
        return cached
    cutlass.cuda.initialize_cuda_context(device_index)
    compiled = cute.compile(
        _launch_fmha_union_h64,
        *_fake_tensors(),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(0),
        *_fake_ws(),
        *_fake_qrope(),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        spec.rows_per_seq,
        spec.rows_per_cluster,
        spec.num_chunks,
        spec.ablate,
        spec.row_heads,
        spec.per_row,
        spec.partials,
        spec.qrope,
        spec.qnope,
        options=_base._compile_options(),
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


@dataclass
class PreparedUnionH64Runner:
    compiled: object
    args: tuple
    device_index: int
    stream: cuda_driver.CUstream | None
    spec: UnionH64Specialization

    def __call__(self) -> None:
        stream = self.stream
        if stream is None:
            stream = _base._current_stream(self.device_index)
        self.compiled(*self.args, stream)


def prepare_union_h64_runner(
    quant_q_buffer: torch.Tensor,
    kv_pool_view: torch.Tensor,
    union_rows: torch.Tensor,
    union_mask: torch.Tensor,
    union_count: torch.Tensor,
    output: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    *,
    layer_offset: int,
    rows_per_seq: int,
    rows_per_cluster: int,
    num_chunks: int,
    refresh_stream: bool = False,
    ablate: int = 0,
    row_heads: int = ROW_HEADS,
) -> PreparedUnionH64Runner:
    """Validated launcher.

    ``quant_q_buffer`` [S x rows_per_seq, 64, 576] FP8 (the native generation preprocessing's query), ``kv_pool_view``
    the FP8 latent pool as rows of 576 bytes, ``union_rows`` [>= S, U] int32 base pool rows (``union_build``),
    ``union_mask`` [>= S, U] uint8 row bits, ``union_count`` [>= S] int32, ``output`` [S x rows_per_seq, 64 x 512]
    BF16, ``bmm1_scale`` [2] / ``bmm2_scale`` [1] float32 (native), ``layer_offset`` the layer's additive pool-row term.
    """
    q_storage = _base._as_uint8_storage(quant_q_buffer, name="quant_q_buffer")
    kv_storage = _base._as_uint8_storage(kv_pool_view, name="kv_pool_view")
    total_q = int(q_storage.shape[0])
    if total_q % rows_per_seq:
        raise ValueError(f"{total_q} query rows do not tile {rows_per_seq} rows per sequence")
    q_storage = q_storage.reshape(total_q, row_heads, KV_STRIDE)
    packed = total_q * row_heads // NUM_HEADS
    num_seqs = total_q // rows_per_seq
    if union_rows.dtype != torch.int32 or union_rows.dim() != 2 or not union_rows.is_contiguous():
        raise ValueError("union_rows must be a contiguous [seqs, capacity] int32 tensor")
    if union_mask.dtype != torch.uint8 or tuple(union_mask.shape) != tuple(union_rows.shape):
        raise ValueError("union_mask must be uint8 shaped as union_rows")
    if not union_mask.is_contiguous():
        raise ValueError("union_mask must be contiguous")
    if union_rows.shape[0] < num_seqs or union_count.numel() < num_seqs:
        raise ValueError("the union covers fewer sequences than the query rows")
    if output.numel() != total_q * row_heads * L or not output.is_contiguous():
        raise ValueError(f"output must be contiguous [rows, {row_heads} x 512]")
    spec = UnionH64Specialization(
        rows_per_seq=int(rows_per_seq),
        rows_per_cluster=int(rows_per_cluster),
        num_chunks=int(num_chunks),
        ablate=int(ablate),
        row_heads=int(row_heads),
    )
    device_index = _base._device_index(quant_q_buffer)
    compiled = compile_union_h64(spec, device_index)
    stream = None if refresh_stream else _base._current_stream(device_index)
    return PreparedUnionH64Runner(
        compiled=compiled,
        args=(
            q_storage.view(packed, NUM_HEADS, KV_STRIDE),
            kv_storage.reshape(-1, KV_STRIDE),
            union_rows,
            union_mask,
            union_count,
            output.view(packed, NUM_HEADS, L),
            bmm1_scale,
            bmm2_scale,
            int(layer_offset),
            int(union_rows.stride(0)),
            int(num_seqs),
            *_dummy_ws(device_index),
            *_dummy_qrope(device_index),
        ),
        device_index=device_index,
        stream=stream,
        spec=spec,
    )


_DUMMY_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
#: Partials workspace capacity in (query row, chunk) slots: one per CTA of a one-wave grid with room to spare.
WS_SLOTS: int = 256


_DUMMY_QROPE: dict[int, tuple[torch.Tensor, ...]] = {}


def _qrope_args(
    q_rope, total_q: int, q_nope=None, device_index: int = 0
) -> tuple[torch.Tensor, ...]:
    """(q rows as [rows, 64, 256] BF16, the RoPE table as float32 [n], w_uk's output rows as [rows, 64, 576] BF16 or a
    dummy) after the layout checks the kernel relies on."""
    q, cos_sin = q_rope
    q3 = q.view(-1, ROW_HEADS, QROPE_HEAD_DIM) if q.dim() == 2 else q
    if (
        q3.dtype != torch.bfloat16
        or q3.dim() != 3
        or tuple(q3.shape[1:]) != (ROW_HEADS, QROPE_HEAD_DIM)
        or q3.shape[0] < total_q
        or not q3.is_contiguous()
        or q3.data_ptr() % 16
    ):
        raise ValueError(
            f"q must be contiguous [rows, {ROW_HEADS} x {QROPE_HEAD_DIM}] BF16, 16-byte aligned"
        )
    if cos_sin.dtype != torch.float32 or not cos_sin.is_contiguous() or cos_sin.data_ptr() % 16:
        raise ValueError("the RoPE table must be contiguous float32, 16-byte aligned")
    if q_nope is None:
        return q3, cos_sin.view(-1), _dummy_qrope(device_index)[2]
    n3 = q_nope.view(-1, ROW_HEADS, KV_STRIDE) if q_nope.dim() == 2 else q_nope
    if (
        n3.dtype != torch.bfloat16
        or tuple(n3.shape[1:]) != (ROW_HEADS, KV_STRIDE)
        or n3.shape[0] < total_q
        or not n3.is_contiguous()
        or n3.data_ptr() % 16
    ):
        raise ValueError(
            f"q_nope must be contiguous [rows, {ROW_HEADS} x {KV_STRIDE}] BF16 (fused_q), 16-byte aligned"
        )
    return q3, cos_sin.view(-1), n3


def _dummy_qrope(device_index: int) -> tuple[torch.Tensor, ...]:
    t = _DUMMY_QROPE.get(device_index)
    if t is None:
        dev = torch.device("cuda", device_index)
        t = (
            torch.zeros(1, ROW_HEADS, QROPE_HEAD_DIM, dtype=torch.bfloat16, device=dev),
            torch.zeros(4, dtype=torch.float32, device=dev),
            torch.zeros(1, ROW_HEADS, KV_STRIDE, dtype=torch.bfloat16, device=dev),
        )
        _DUMMY_QROPE[device_index] = t
    return t


def _dummy_ws(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _DUMMY_WS.get(device_index)
    if ws is None:
        dev = torch.device("cuda", device_index)
        ws = (
            torch.zeros(8, dtype=torch.bfloat16, device=dev),
            torch.zeros(4, dtype=torch.float32, device=dev),
        )
        _DUMMY_WS[device_index] = ws
    return ws


def partials_workspace(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-device partials workspace: [WS_SLOTS x 64 x 512] BF16 partials and [WS_SLOTS x 64 x 2] FP32 stats
    (allocate before any CUDA-graph capture; calls on one stream reuse it in order)."""
    ws = _WS.get(device_index)
    if ws is None:
        dev = torch.device("cuda", device_index)
        ws = (
            torch.zeros(WS_SLOTS * ROW_HEADS * L, dtype=torch.bfloat16, device=dev),
            torch.zeros(WS_SLOTS * ROW_HEADS * 2, dtype=torch.float32, device=dev),
        )
        _WS[device_index] = ws
    return ws


_MERGE_CACHE: dict[tuple[int, int], object] = {}


def compile_merge_partials(num_chunks: int, device_index: int) -> object:
    key = (device_index, num_chunks)
    cached = _MERGE_CACHE.get(key)
    if cached is not None:
        return cached
    cutlass.cuda.initialize_cuda_context(device_index)
    make_fake = cute.runtime.make_fake_compact_tensor
    compiled = cute.compile(
        _launch_merge_partials,
        *_fake_ws(),
        make_fake(
            OUT_DTYPE, (cute.sym_int64(), NUM_HEADS, L), stride_order=(2, 1, 0), assumed_align=16
        ),
        make_fake(cutlass.Float32, (2,), stride_order=(0,), assumed_align=4),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        int(num_chunks),
        options=_base._compile_options(),
    )
    _MERGE_CACHE[key] = compiled
    return compiled


@cute.kernel
def _qrope_fp8_kernel(
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    q_nope_src: cute.Tensor,
    kv_lens: cute.Tensor,
    quant_q: cute.Tensor,
    rows_per_seq: cutlass.Constexpr[int],
    qnope: cutlass.Constexpr[bool],
) -> None:
    """The query RoPE segment of ``quant_q`` [rows, 64, 576] e4m3 for every row (and with ``qnope`` its q_nope e4m3
    bytes from w_uk's BF16 output), one CTA per row: the sparse MLA kernel's in-kernel query arithmetic (bit for bit
    the native generation preprocessing)."""
    tidx, _, _ = cute.arch.thread_idx()
    qrow, _, _ = cute.arch.block_idx()
    prims.griddepcontrol(prims.GridDepAction.WAIT)
    seq = qrow // cutlass.Int32(rows_per_seq)
    pos = kv_lens[seq] - cutlass.Int32(rows_per_seq) + (qrow - seq * cutlass.Int32(rows_per_seq))
    vec = tidx % cutlass.Int32(8)
    head = tidx // cutlass.Int32(8)
    w, cs = _qrope_load(q_src, cos_sin, qrow, pos, head, vec)
    out = _qp.rope_fp8x8(w[0], w[1], w[2], w[3], cs)
    q_row = quant_q.iterator.toint() + cutlass.Int64(qrow) * cutlass.Int64(ROW_HEADS * KV_STRIDE)
    _qp.st_global_v2_u32(
        q_row
        + cutlass.Int64(
            head * cutlass.Int32(KV_STRIDE) + cutlass.Int32(L) + vec * cutlass.Int32(8)
        ),
        out[0],
        out[1],
    )
    if cutlass.const_expr(qnope):
        n_row = q_nope_src.iterator.toint() + cutlass.Int64(qrow) * cutlass.Int64(
            ROW_HEADS * KV_STRIDE * 2
        )
        for i in cutlass.range_constexpr(QNOPE_VECS):
            j = cutlass.Int32(i * ROW_HEADS * 8) + tidx
            off = (j // cutlass.Int32(64)) * cutlass.Int32(KV_STRIDE) + (
                j % cutlass.Int32(64)
            ) * cutlass.Int32(8)
            v = _qp.ld_global_v4_u32(n_row + cutlass.Int64(off) * cutlass.Int64(2))
            o8 = _qp.bf16x8_to_e4m3x8(v[0], v[1], v[2], v[3])
            _qp.st_global_v2_u32(q_row + cutlass.Int64(off), o8[0], o8[1])
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.jit
def _launch_qrope_fp8(
    q_src: cute.Tensor,
    cos_sin: cute.Tensor,
    q_nope_src: cute.Tensor,
    kv_lens: cute.Tensor,
    quant_q: cute.Tensor,
    num_rows: cutlass.Int32,
    stream: cuda_driver.CUstream,
    rows_per_seq: cutlass.Constexpr[int],
    qnope: cutlass.Constexpr[bool],
) -> None:
    _qrope_fp8_kernel(q_src, cos_sin, q_nope_src, kv_lens, quant_q, rows_per_seq, qnope).launch(
        grid=(num_rows, 1, 1),
        block=(ROW_HEADS * 8, 1, 1),
        stream=stream,
        use_pdl=True,
    )


_QROPE_CACHE: dict[tuple[int, int, bool], object] = {}


def compile_qrope_fp8(rows_per_seq: int, device_index: int, qnope: bool = False) -> object:
    key = (device_index, rows_per_seq, bool(qnope))
    cached = _QROPE_CACHE.get(key)
    if cached is not None:
        return cached
    cutlass.cuda.initialize_cuda_context(device_index)
    make_fake = cute.runtime.make_fake_compact_tensor
    compiled = cute.compile(
        _launch_qrope_fp8,
        *_fake_qrope(),
        make_fake(cutlass.Int32, (cute.sym_int64(),), stride_order=(0,), assumed_align=4),
        make_fake(
            cutlass.Uint8,
            (cute.sym_int64(), ROW_HEADS, KV_STRIDE),
            stride_order=(2, 1, 0),
            assumed_align=16,
        ),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        int(rows_per_seq),
        bool(qnope),
        options=_base._compile_options(),
    )
    _QROPE_CACHE[key] = compiled
    return compiled


def qrope_fp8(
    q: torch.Tensor,
    cos_sin: torch.Tensor,
    kv_lens: torch.Tensor,
    quant_q_buffer: torch.Tensor,
    rows_per_seq: int,
    q_nope: "torch.Tensor | None" = None,
) -> None:
    """Write ``quant_q_buffer[..., 512:]`` (the query's RoPE segment, e4m3) of every row on the current stream, and
    with ``q_nope`` (w_uk's BF16 output, fused_q [rows, 64, 576]) also ``[..., :512]``: the bytes the sparse MLA
    kernel's in-kernel query preparation puts in shared memory (``prepare_per_row_runner(q_rope=..., q_nope=...)``)."""
    total_q = int(quant_q_buffer.shape[0])
    device_index = _base._device_index(quant_q_buffer)
    q3, cs, n3 = _qrope_args((q, cos_sin), total_q, q_nope, device_index)
    qq = _base._as_uint8_storage(quant_q_buffer, name="quant_q_buffer").reshape(
        total_q, ROW_HEADS, KV_STRIDE
    )
    if (
        kv_lens.dtype != torch.int32
        or total_q % rows_per_seq
        or kv_lens.numel() < total_q // rows_per_seq
    ):
        raise ValueError("kv_lens must be int32 with one entry per sequence of rows_per_seq rows")
    compile_qrope_fp8(int(rows_per_seq), device_index, q_nope is not None)(
        q3, cs, n3, kv_lens, qq, total_q, _base._current_stream(device_index)
    )


@dataclass
class PreparedPartialsRunner:
    """The partials-mode sparse MLA launch followed by the merge launch (same stream, PDL)."""

    attention: PreparedUnionH64Runner
    merge: object
    merge_args: tuple

    def __call__(self) -> None:
        self.attention()
        stream = self.attention.stream
        if stream is None:
            stream = _base._current_stream(self.attention.device_index)
        self.merge(*self.merge_args, stream)


def prepare_per_row_runner(
    quant_q_buffer: torch.Tensor,
    kv_pool_view: torch.Tensor,
    global_rows: torch.Tensor,
    kv_lens: torch.Tensor,
    output: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    *,
    rows_per_seq: int,
    num_chunks: int,
    refresh_stream: bool = False,
    partials: bool = False,
    q_rope: "tuple[torch.Tensor, torch.Tensor] | None" = None,
    q_nope: "torch.Tensor | None" = None,
    ablate: int = 0,
):
    """Per-row mode: query row t of sequence s (``rows_per_seq`` rows each) attends the native global pool rows
    ``global_rows[s x rows_per_seq + t, :v]``, v = clamp(kv_lens[s] - rows_per_seq + t + 1, 0, 2048), negative
    rows skipped; 64 heads, one CTA per (row, chunk), chunks merged through DSMEM. Same arithmetic as the union mode
    (each row its own one-row union, in the indexer's order).

    ``q_rope`` = (q, cos_sin): the query's RoPE segment is not in ``quant_q_buffer`` yet; the kernel rotates and
    quantizes it from ``q`` (the q_b output, [rows, 64 x 256] BF16: 192 nope + 64 rope per head) at position
    kv_lens[s] - rows_per_seq + t with the RoPE table ``cos_sin`` (64 float2 per position), bit for bit the native
    generation preprocessing's bytes (``qrope_fp8`` writes the same bytes to global memory)."""
    q_storage = _base._as_uint8_storage(quant_q_buffer, name="quant_q_buffer")
    kv_storage = _base._as_uint8_storage(kv_pool_view, name="kv_pool_view")
    total_q = int(q_storage.shape[0])
    if total_q % rows_per_seq:
        raise ValueError(f"{total_q} query rows do not tile {rows_per_seq} rows per sequence")
    q_storage = q_storage.reshape(total_q, ROW_HEADS, KV_STRIDE)
    num_seqs = total_q // rows_per_seq
    if (
        global_rows.dtype != torch.int32
        or global_rows.dim() != 2
        or global_rows.shape[0] < total_q
        or global_rows.shape[1] < 2048
        or global_rows.stride(1) != 1
    ):
        raise ValueError("global_rows must be [rows, >= 2048] int32 with unit inner stride")
    if kv_lens.dtype != torch.int32 or kv_lens.numel() < num_seqs:
        raise ValueError("kv_lens must be int32 with one entry per sequence")
    if output.numel() != total_q * ROW_HEADS * L or not output.is_contiguous():
        raise ValueError("output must be contiguous [rows, 64 x 512]")
    spec = UnionH64Specialization(
        rows_per_seq=int(rows_per_seq),
        rows_per_cluster=1,
        num_chunks=int(num_chunks),
        per_row=True,
        partials=bool(partials),
        qrope=q_rope is not None,
        qnope=q_nope is not None,
        ablate=int(ablate),
    )
    device_index = _base._device_index(quant_q_buffer)
    compiled = compile_union_h64(spec, device_index)
    stream = None if refresh_stream else _base._current_stream(device_index)
    packed = total_q * ROW_HEADS // NUM_HEADS
    if partials:
        if total_q * int(num_chunks) > WS_SLOTS:
            raise ValueError(
                f"{total_q} rows x {num_chunks} chunks exceed the partials workspace ({WS_SLOTS})"
            )
        ws = partials_workspace(device_index)
    else:
        ws = _dummy_ws(device_index)
    runner = PreparedUnionH64Runner(
        compiled=compiled,
        args=(
            q_storage.view(packed, NUM_HEADS, KV_STRIDE),
            kv_storage.reshape(-1, KV_STRIDE),
            global_rows,
            global_rows.view(torch.uint8),
            kv_lens,
            output.view(packed, NUM_HEADS, L),
            bmm1_scale,
            bmm2_scale,
            0,
            int(global_rows.stride(0)),
            int(num_seqs),
            *ws,
            *(
                _dummy_qrope(device_index)
                if q_rope is None
                else _qrope_args(q_rope, total_q, q_nope, device_index)
            ),
        ),
        device_index=device_index,
        stream=stream,
        spec=spec,
    )
    if not partials:
        return runner
    return PreparedPartialsRunner(
        attention=runner,
        merge=compile_merge_partials(int(num_chunks), device_index),
        merge_args=(ws[0], ws[1], output.view(packed, NUM_HEADS, L), bmm1_scale, int(total_q)),
    )
