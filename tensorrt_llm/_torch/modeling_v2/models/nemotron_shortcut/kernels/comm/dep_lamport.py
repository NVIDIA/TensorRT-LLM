# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot Lamport packed AllGather and ReduceScatter for single-node attention-DP MoE.

Under single-node DEP2 / DEP4 with uniform per-rank token count `m` (every CUDA-graph decode
step), each MoE layer exchanges:
  1. `(latent [m, L] BF16, ids [m, K] int32, weights [m, K] FP32)` across all DP ranks:
     one Triton launch packs and pushes all three slices into peers' 3-slot CUDA IPC buffers
     and unpacks peers' slices directly into `(out_latent, out_ids, out_weights)`, replacing
     three separate NCCL AllGather calls per layer.
  2. `mixed [world * m, L] FP32` -> `out [m, L] FP32`:
     one Triton launch pushes each peer's own `m`-row slice into that peer's 3-slot IPC buffer
     and sums all ranks' contributions in deterministic rank order `0 .. world - 1` into `out`,
     replacing NCCL ReduceScatter.

Sentinel: `0x7FC17FC1` (quiet non-canonical NaN in FP32 and in both BF16 halves, > 2.14e9 as
int32, impossible in finite FP8 E4M3 because `0x7F` is NaN). Before storing to both local output
and peer slots, matching words are sanitized to `0x7FC00000` (canonical FP32 quiet NaN) for FP32
streams and `0x7FC07FC0` (canonical BF16x2 quiet NaN; for packed NVFP4 E2M1x8, shifts only two
`+0.5` nibbles to `+0.0` at 2^-32 probability while keeping all ranks bitwise identical).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm.logger import logger

from ...ops.attention.qsa_paged_kv_store_nvfp4 import _e2m1x2, _rcp_approx


def _aq_padded_rows(rows: int) -> int:
    return -(-rows // 128) * 128


def _aq_padded_scale_cols(k: int) -> int:
    return -(-(k // 16) // 4) * 4


SLOTS = 3
# Quiet non-canonical NaN in FP32 and both BF16 halves; impossible as an expert ID or finite E4M3.
SENTINEL = 0x7FC17FC1
_SENTINEL_C = tl.constexpr(0x7FC17FC1)
_FALLBACK_C = tl.constexpr(0x7FC00000)
_FALLBACK_FP4_C = tl.constexpr(0x7FC07FC0)
_E4M3_MAX_C = tl.constexpr(448.0)
_ENABLE_PDL = bool(get_env_enable_pdl())

_BLOCK = 256
_PROGRAMS = 128
# Ragged Lamport CTA grid knobs (adaptive SM budget for decode/mixed/prefill overlap):
# - TLLM_SHORTCUT_RAGGED_SMALL_CTAS: exists to leave SMs free during small ragged decode steps;
#   default "32"; change when tuning on GPUs with fewer/more SMs than GB300.
# - TLLM_SHORTCUT_RAGGED_LARGE_CTAS: exists to saturate NVLink on medium ragged batches;
#   default "96"; change if NVLink bandwidth plateaus at a different CTA count.
# - TLLM_SHORTCUT_RAGGED_SYNC_CTAS: exists to maximize NVLink throughput on large prefill steps;
#   default "148"; change to match SM count on other Blackwell SKUs.
# - TLLM_SHORTCUT_RAGGED_LARGE_THRESH: exists to select the medium CTA grid and BF16 wire mode;
#   default "1024" total rows; change when retuning the small/medium crossover.
# - TLLM_SHORTCUT_RAGGED_SYNC_THRESH: exists to switch to full-GPU CTAs on large prefill batches;
#   default "4096" total rows; change when retuning the medium/large crossover.
# - TLLM_SHORTCUT_DEP_RS_BF16: exists to halve NVLink ReduceScatter traffic above
#   _RAGGED_LARGE_THRESH by casting peer partials to BF16x2 on the wire (lossy vs FP32 wire,
#   verified within GSM8K run noise); default "1" (enabled); set "0" for exact FP32 wire sums.
_RAGGED_SMALL_CTAS = int(os.environ.get("TLLM_SHORTCUT_RAGGED_SMALL_CTAS", "32"))
_RAGGED_LARGE_CTAS = int(os.environ.get("TLLM_SHORTCUT_RAGGED_LARGE_CTAS", "96"))
_RAGGED_SYNC_CTAS = int(os.environ.get("TLLM_SHORTCUT_RAGGED_SYNC_CTAS", "148"))
_RAGGED_LARGE_THRESH = int(os.environ.get("TLLM_SHORTCUT_RAGGED_LARGE_THRESH", "1024"))
_RAGGED_SYNC_THRESH = int(os.environ.get("TLLM_SHORTCUT_RAGGED_SYNC_THRESH", "4096"))
_USE_DEP_RS_BF16 = os.environ.get("TLLM_SHORTCUT_DEP_RS_BF16", "1") == "1"


def _ragged_grid(total_rows: int) -> int:
    if total_rows > _RAGGED_SYNC_THRESH:
        return _RAGGED_SYNC_CTAS
    return _RAGGED_LARGE_CTAS if total_rows > _RAGGED_LARGE_THRESH else _RAGGED_SMALL_CTAS


if TYPE_CHECKING:
    from tensorrt_llm._ipc_utils import IpcMemory


@dataclass(frozen=True)
class _Ring:
    rank: int
    world: int
    max_words: int
    buffers: IpcMemory
    state: torch.Tensor
    args: torch.Tensor


@dataclass(frozen=True)
class DepLamport:
    """Per-rank IPC rings for attention-DP MoE packed AllGather and FP32 ReduceScatter."""

    rank: int
    world: int
    max_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring

    def fits_rows(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows


def _build_ring(mapping, max_words: int, device: torch.device) -> _Ring | None:
    from tensorrt_llm._ipc_utils import IpcMemory, cuda

    rank, world = mapping.tp_rank, mapping.tp_size
    ipc = IpcMemory(mapping, SLOTS * max_words * 4, open_ipc=True)
    if not ipc.open_ipc:
        return None
    (err,) = cuda.cuMemsetD32(ipc.local_ptr, SENTINEL, SLOTS * max_words)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32 of DEP Lamport ring failed: {err!r}")
    state = torch.zeros(12, dtype=torch.int32, device=device)
    peers = [int(ptr) for ptr in ipc.peer_ptrs]
    args = torch.tensor(peers + [0] * (8 - world), dtype=torch.int64, device=device)
    return _Ring(
        rank=rank,
        world=world,
        max_words=max_words,
        buffers=ipc,
        state=state,
        args=args,
    )


@triton.jit(do_not_specialize=["n_lat", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_allgather_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    n_lat,
    n_kw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    n_lat64 = n_lat.to(tl.int64)
    n_kw64 = n_kw.to(tl.int64)

    n_lat_kw = n_lat + n_kw

    # 1. Push own (latent | ids | weights) as one flat share to own outputs and peers' slots.
    own_lat_dst = dst_lat + rank.to(tl.int64) * n_lat64
    own_ids_dst = dst_ids + rank.to(tl.int64) * n_kw64
    own_w_dst = dst_w + rank.to(tl.int64) * n_kw64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        m_lat = w < n_lat
        m_ids = (w >= n_lat) & (w < n_lat_kw)
        m_w = (w >= n_lat_kw) & m
        v_lat = tl.load(src_lat + w, mask=m_lat, other=0)
        v_ids = tl.load(src_ids + (w - n_lat), mask=m_ids, other=0)
        v_w = tl.load(src_w + (w - n_lat_kw), mask=m_w, other=0)
        v = tl.where(m_lat, v_lat, tl.where(m_ids, v_ids, v_w))
        vp = tl.where(
            m_lat & (v == _SENTINEL_C), _FALLBACK_FP4_C, tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
        )
        tl.store(own_lat_dst + w, vp, mask=m_lat)
        tl.store(own_ids_dst + (w - n_lat), vp, mask=m_ids)
        tl.store(own_w_dst + (w - n_lat_kw), vp, mask=m_w)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, vp, mask=m)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)

    # 3. Poll each peer's flat share (one while per loop) and unpack to (dst_lat, dst_ids, dst_w).
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share.to(tl.int64)
            q_lat_dst = dst_lat + q * n_lat64
            q_ids_dst = dst_ids + q * n_kw64
            q_w_dst = dst_w + q * n_kw64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                m_lat = w < n_lat
                m_ids = (w >= n_lat) & (w < n_lat_kw)
                m_w = (w >= n_lat_kw) & m
                tl.store(q_lat_dst + w, v, mask=m_lat)
                tl.store(q_ids_dst + (w - n_lat), v, mask=m_ids)
                tl.store(q_w_dst + (w - n_lat_kw), v, mask=m_w)


@triton.jit(do_not_specialize=["share", "rank", "slot_words"])
def _dep_lamport_reducescatter_kernel(
    src_i32,
    dst_f32,
    args,
    state,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own_slot_off = rank.to(tl.int64) * share64

    # 1. Push each peer q's row slice src[q * share : (q + 1) * share] into peer q's slot.
    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + own_slot_off
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(src_q + w, mask=m, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                tl.store(dst_p + w, vp, mask=m)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)

    # 3. Seed dst_f32 with own slice, then poll & add each peer q in rank order (one while per loop).
    own_src = src_i32 + rank.to(tl.int64) * share64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        m = w < share
        v = tl.load(own_src + w, mask=m, other=0)
        tl.store(dst_f32 + w, v.to(tl.float32, bitcast=True), mask=m)
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                m = w < share
                v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                cur = tl.load(dst_f32 + w, mask=m, other=0.0)
                tl.store(dst_f32 + w, cur + v.to(tl.float32, bitcast=True), mask=m)


@triton.jit(do_not_specialize=["m", "n_fp4", "n_sf", "n_kw", "share", "rank", "slot_words"])
def _dep_lamport_allgather_nvfp4_kernel(
    src_lat,
    gs_ptr,
    src_ids,
    src_w,
    dst_fp4,
    dst_sf,
    dst_ids,
    dst_w,
    args,
    state,
    m,
    n_fp4,
    n_sf,
    n_kw,
    share,
    rank,
    slot_words,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    N_FP4_ROW: tl.constexpr = L // 8
    N_SF_ROW: tl.constexpr = L // 64
    Q_PAD: tl.constexpr = L_PAD // 8
    SF_PAD: tl.constexpr = L_PAD // 64
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    own0 = rank.to(tl.int64) * share
    n_fp4_64 = n_fp4.to(tl.int64)
    n_sf_64 = n_sf.to(tl.int64)
    n_kw_64 = n_kw.to(tl.int64)
    n_fp4_sf = n_fp4 + n_sf
    n_fp4_sf_kw = n_fp4_sf + n_kw

    gs = tl.load(gs_ptr)
    inv_gs = _rcp_approx(gs)
    rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    q_idx = tl.arange(0, Q_PAD)
    q_ok = q_idx < N_FP4_ROW
    sf_idx = tl.arange(0, SF_PAD)
    sf_ok = sf_idx < N_SF_ROW

    # 1a. Full-row vectorized BF16->NVFP4 quantize + coalesced NVLink burst push (100% warp active).
    own_dst_base = rank.to(tl.int64) * m
    for row in range(pid, m, nprog):
        row64 = row.to(tl.int64)
        x_f = tl.load(src_lat + row64 * L + cols, mask=col_ok, other=0.0).to(tl.float32)
        v_blk = tl.reshape(x_f, [N_BLK_PAD, 16])
        block_max = tl.max(tl.abs(v_blk), axis=1)
        sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
        sf_code = sf_val.to(tl.float8e4nv)
        sf_rnd = sf_code.to(tl.float32)
        out_sc = tl.where((block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0)
        v_sc = v_blk * out_sc[:, None]
        v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
        codes = _e2m1x2(v_even, v_odd) & 0xFF
        c4 = tl.reshape(codes, [Q_PAD, 4])
        c_even, c_odd = tl.split(tl.reshape(c4, [Q_PAD, 2, 2]))
        b0, b2 = tl.split(c_even)
        b1, b3 = tl.split(c_odd)
        q_w = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.int32)
        q_w = tl.where(q_w == _SENTINEL_C, _FALLBACK_FP4_C, q_w)
        sf_u8 = sf_code.to(tl.uint8, bitcast=True).to(tl.int32)
        s4 = tl.reshape(sf_u8, [SF_PAD, 4])
        s_even, s_odd = tl.split(tl.reshape(s4, [SF_PAD, 2, 2]))
        sb0, sb2 = tl.split(s_even)
        sb1, sb3 = tl.split(s_odd)
        sf_w = (sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24)).to(tl.int32)
        sf_w = tl.where(sf_w == _SENTINEL_C, _FALLBACK_C, sf_w)

        dst_row = own_dst_base + row64
        fp4_off = row64 * N_FP4_ROW + q_idx
        sf_off = row64 * N_SF_ROW + sf_idx
        tl.store(dst_fp4 + dst_row * N_FP4_ROW + q_idx, q_w, mask=q_ok)
        tl.store(dst_sf + dst_row * N_SF_ROW + sf_idx, sf_w, mask=sf_ok)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                pbase = peer + slot_off + own0
                tl.store(pbase + fp4_off, q_w, mask=q_ok)
                tl.store(pbase + n_fp4_64 + sf_off, sf_w, mask=sf_ok)

    # 1b. Push own ids and router weights to local output and peers' slots.
    own_ids_dst = dst_ids + rank.to(tl.int64) * n_kw_64
    own_w_dst = dst_w + rank.to(tl.int64) * n_kw_64
    for start in range(pid * BLOCK, n_kw, nprog * BLOCK):
        w = start + offs
        mw = w < n_kw
        vi = tl.load(src_ids + w, mask=mw, other=0)
        vw = tl.load(src_w + w, mask=mw, other=0)
        vip = tl.where(vi == _SENTINEL_C, _FALLBACK_C, vi)
        vwp = tl.where(vw == _SENTINEL_C, _FALLBACK_C, vw)
        tl.store(own_ids_dst + w, vip, mask=mw)
        tl.store(own_w_dst + w, vwp, mask=mw)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                pbase = peer + slot_off + own0
                tl.store(pbase + n_fp4_64 + n_sf_64 + w, vip, mask=mw)
                tl.store(pbase + n_fp4_64 + n_sf_64 + n_kw_64 + w, vwp, mask=mw)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)

    # 3. Poll each peer's compact share (single while per loop) and unpack directly.
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share.to(tl.int64)
            q_fp4_dst = dst_fp4 + q * n_fp4_64
            q_sf_dst = dst_sf + q * n_sf_64
            q_ids_dst = dst_ids + q * n_kw_64
            q_w_dst = dst_w + q * n_kw_64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                m_fp4 = w < n_fp4
                m_sf = (w >= n_fp4) & (w < n_fp4_sf)
                m_ids = (w >= n_fp4_sf) & (w < n_fp4_sf_kw)
                m_w = (w >= n_fp4_sf_kw) & mw
                tl.store(q_fp4_dst + w, v, mask=m_fp4)
                tl.store(q_sf_dst + (w - n_fp4), v, mask=m_sf)
                tl.store(q_ids_dst + (w - n_fp4_sf), v, mask=m_ids)
                tl.store(q_w_dst + (w - n_fp4_sf_kw), v, mask=m_w)


def dep_lamport_allgather_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `latent` to NVFP4 inline and gather `(x_q, x_sf, ids, weights)` in one launch."""
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 64 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    n_fp4 = rows * (lat // 8)
    n_sf = rows * (lat // 64)
    n_kw = rows * topk
    share = n_fp4 + n_sf + 2 * n_kw
    assert share * lam.world <= lam.ag.max_words
    dev = latent.device
    total_rows = lam.world * rows
    out_fp4 = torch.empty((total_rows, lat // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (lat // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    l_pad = triton.next_power_of_2(lat)
    pdl = _ENABLE_PDL
    _dep_lamport_allgather_nvfp4_kernel[(_PROGRAMS,)](
        latent,
        inv_input_scale,
        ids,
        weights.view(torch.int32),
        out_fp4.view(torch.int32),
        out_sf.view(torch.int32),
        out_ids,
        out_w.view(torch.int32),
        lam.ag.args,
        lam.ag.state,
        rows,
        n_fp4,
        n_sf,
        n_kw,
        share,
        lam.rank,
        lam.ag.max_words,
        L=lat,
        L_PAD=l_pad,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out_fp4, out_sf, out_ids, out_w


def dep_lamport_allgather(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather `(latent, ids, weights)` across `lam.world` DEP ranks in one launch."""
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 2 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk == lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    half_lat = lat // 2
    n_lat = rows * half_lat
    n_kw = rows * topk
    share = n_lat + 2 * n_kw
    assert share * lam.world <= lam.ag.max_words
    dev = latent.device
    out_lat = torch.empty((lam.world * rows, lat), dtype=torch.bfloat16, device=dev)
    out_ids = torch.empty((lam.world * rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((lam.world * rows, topk), dtype=torch.float32, device=dev)
    pdl = _ENABLE_PDL
    _dep_lamport_allgather_kernel[(_PROGRAMS,)](
        latent.view(torch.int32),
        ids,
        weights.view(torch.int32),
        out_lat.view(torch.int32),
        out_ids,
        out_w.view(torch.int32),
        lam.ag.args,
        lam.ag.state,
        n_lat,
        n_kw,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out_lat, out_ids, out_w


@triton.jit(do_not_specialize=["rows", "padded_rows", "share", "rank", "slot_words"])
def _dep_lamport_reducescatter_rmsnorm_kernel(
    src_i32,
    norm_w,
    gs_ptr,
    dst_bf16,
    dst_fp4,
    dst_sf,
    args,
    state,
    rows,
    padded_rows,
    share,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm (+ optional inline NVFP4/FP8 quant)."""
    N_BLK: tl.constexpr = L // 16
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L: tl.constexpr = L // 2
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own_slot_off = rank.to(tl.int64) * share64

    # 1. Push each peer q's slice src[q * share : (q + 1) * share] into peer q's slot.
    # For rows >= nprog (high-concurrency decode), push in exact row-strided order matching phase-3
    # polling so peer pid k never stalls on other CTAs; keep word-strided push for small rows.
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    if rows >= nprog:
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + q * share64
                dst_p = peer + slot_off + own_slot_off
                for row in range(pid, rows, nprog):
                    row_off = row.to(tl.int64) * L
                    v = tl.load(src_q + row_off + cols, mask=col_ok, other=0)
                    vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                    tl.store(dst_p + row_off + cols, vp, mask=col_ok)
    else:
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + q * share64
                dst_p = peer + slot_off + own_slot_off
                for start in range(pid * BLOCK, share, nprog * BLOCK):
                    w = start + offs
                    m = w < share
                    v = tl.load(src_q + w, mask=m, other=0)
                    vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                    tl.store(dst_p + w, vp, mask=m)

    # 2. Clear previous slot's peer shares back to SENTINEL and advance slot state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)

    # 3. Row-owned poll + deterministic rank-order sum + RMSNorm (+ optional inline NVFP4 quant).
    wn = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
    own_src = src_i32 + rank.to(tl.int64) * share64
    if QUANT_NVFP4:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        blk = tl.arange(0, N_BLK_PAD)
        blk_ok = blk < N_BLK
        half_cols = tl.arange(0, HALF_L_PAD)
        half_ok = half_cols < HALF_L
    if QUANT_FP8:
        inv_fp8_s = tl.math.div_rn(1.0, tl.load(gs_ptr))

    for row in range(pid, rows, nprog):
        row64 = row.to(tl.int64)
        row_off = row64 * L
        acc = tl.zeros([L_PAD], tl.float32)
        for q in tl.static_range(WORLD):
            if q == rank:
                v = tl.load(own_src + row_off + cols, mask=col_ok, other=0)
            else:
                q_ptr = local + slot_off + q * share64 + row_off + cols
                v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
            acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
        x_bf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
        inv = tl.math.rsqrt(tl.sum(x_bf * x_bf, axis=0) * (1.0 / L) + eps)
        normed = (x_bf * inv).to(tl.bfloat16).to(tl.float32)
        out_bf = (normed * wn).to(tl.bfloat16)
        tl.store(dst_bf16 + row_off + cols, out_bf, mask=col_ok)
        if QUANT_FP8:
            q_fp8 = tl.clamp(out_bf.to(tl.float32) * inv_fp8_s, -_E4M3_MAX_C, _E4M3_MAX_C).to(
                tl.float8e4nv
            )
            tl.store(dst_fp4 + row_off + cols, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok)
        if QUANT_NVFP4:
            v_blk = tl.reshape(tl.where(col_ok, out_bf.to(tl.float32), 0.0), [N_BLK_PAD, 16])
            block_max = tl.max(tl.abs(v_blk), axis=1)
            sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
            sf_code = sf_val.to(tl.float8e4nv)
            sf_rnd = sf_code.to(tl.float32)
            out_sc = tl.where(
                (block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0
            )
            v_sc = v_blk * out_sc[:, None]
            v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
            codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
            tl.store(dst_fp4 + row64 * HALF_L + half_cols, codes, mask=half_ok)
            sf_u8 = sf_code.to(tl.uint8, bitcast=True)
            sf_off = (
                (blk % 4)
                + (blk // 4) * 512
                + (row64 % 32) * 16
                + ((row64 % 128) // 32) * 4
                + (row64 // 128) * (128 * N_BLK)
            )
            tl.store(dst_sf + sf_off, sf_u8, mask=blk_ok)

    if QUANT_NVFP4:
        z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
        for prow in range(rows + pid, padded_rows, nprog):
            p64 = prow.to(tl.int64)
            sf_off = (
                (blk % 4)
                + (blk // 4) * 512
                + (p64 % 32) * 16
                + ((p64 % 128) // 32) * 4
                + (p64 // 128) * (128 * N_BLK)
            )
            tl.store(dst_sf + sf_off, z_sf, mask=blk_ok)


def _launch_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamport,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
):
    total_rows, lat = mixed.shape
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows % lam.world == 0
    assert lat > 0 and lat % 64 == 0
    mixed = mixed.contiguous()
    norm_weight = norm_weight.contiguous()
    rows = total_rows // lam.world
    share = rows * lat
    assert share * lam.world <= lam.rs.max_words
    dev = mixed.device
    out_bf16 = torch.empty((rows, lat), dtype=torch.bfloat16, device=dev)
    quant_nvfp4 = quant_kind == "nvfp4"
    quant_fp8 = quant_kind == "fp8"
    if quant_nvfp4:
        assert scale is not None
        out_q = torch.empty((rows, lat // 2), dtype=torch.uint8, device=dev)
        out_sf = torch.empty(
            _aq_padded_rows(rows) * _aq_padded_scale_cols(lat), dtype=torch.uint8, device=dev
        )
        dst_fp4 = out_q
        dst_sf = out_sf
        gs_ptr = scale
        p_rows = _aq_padded_rows(rows)
    elif quant_fp8:
        assert scale is not None
        out_q = torch.empty((rows, lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = None
        dst_fp4 = out_q.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = scale
        p_rows = rows
    else:
        out_q = None
        out_sf = None
        dst_fp4 = out_bf16.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = norm_weight
        p_rows = rows
    l_pad = triton.next_power_of_2(lat)
    pdl = _ENABLE_PDL
    _dep_lamport_reducescatter_rmsnorm_kernel[(_PROGRAMS,)](
        mixed.view(torch.int32),
        norm_weight,
        gs_ptr,
        out_bf16,
        dst_fp4,
        dst_sf,
        lam.rs.args,
        lam.rs.state,
        rows,
        p_rows,
        share,
        lam.rank,
        lam.rs.max_words,
        float(eps),
        L=lat,
        L_PAD=l_pad,
        WORLD=lam.world,
        BLOCK=1024,
        QUANT_NVFP4=quant_nvfp4,
        QUANT_FP8=quant_fp8,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    if quant_nvfp4:
        return out_bf16, out_q, out_sf
    if quant_fp8:
        return out_bf16, out_q
    return out_bf16


def dep_lamport_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamport,
) -> torch.Tensor:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm."""
    return _launch_reducescatter_rmsnorm(mixed, norm_weight, eps, lam, quant_kind="none")


def dep_lamport_reducescatter_rmsnorm_fp8(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm + FP8 E4M3 quantization."""
    return _launch_reducescatter_rmsnorm(
        mixed, norm_weight, eps, lam, quant_kind="fp8", scale=fp8_scale
    )


def dep_lamport_reducescatter_rmsnorm_nvfp4(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    nvfp4_inv_scale: torch.Tensor,
    lam: DepLamport,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Lamport ReduceScatter + BF16-rounded RMSNorm + 128x4-swizzled NVFP4 quantization."""
    return _launch_reducescatter_rmsnorm(
        mixed, norm_weight, eps, lam, quant_kind="nvfp4", scale=nvfp4_inv_scale
    )


def dep_lamport_reducescatter(mixed: torch.Tensor, lam: DepLamport) -> torch.Tensor:
    """Sum `mixed` `[world * rows, latent]` FP32 across ranks and return this rank's `[rows, latent]`."""
    total_rows, lat = mixed.shape
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows % lam.world == 0
    mixed = mixed.contiguous()
    rows = total_rows // lam.world
    share = rows * lat
    assert share * lam.world <= lam.rs.max_words
    out = torch.empty((rows, lat), dtype=torch.float32, device=mixed.device)
    pdl = _ENABLE_PDL
    _dep_lamport_reducescatter_kernel[(_PROGRAMS,)](
        mixed.view(torch.int32),
        out,
        lam.rs.args,
        lam.rs.state,
        share,
        lam.rank,
        lam.rs.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return out


@dataclass(frozen=True)
class DepLamportRagged:
    """Dedicated per-rank IPC rings for ragged attention-DP MoE prefill / mixed-step AG & RS."""

    rank: int
    world: int
    max_rank_rows: int
    max_total_rows: int
    latent: int
    topk: int
    ag: _Ring
    rs: _Ring | None = None
    max_rs_rank_rows: int = 0

    def fits_sizes(self, sizes: list[int]) -> bool:
        if (
            len(sizes) != self.world
            or not all(s >= 0 for s in sizes)
            or not any(s > 0 for s in sizes)
        ):
            return False
        total = sum(sizes)
        return total <= self.max_total_rows and max(sizes) <= self.max_rank_rows

    def fits_rs_sizes(self, sizes: list[int]) -> bool:
        if self.rs is None or not self.fits_sizes(sizes):
            return False
        return max(sizes) <= self.max_rs_rank_rows


@triton.jit(
    do_not_specialize=[
        "s0",
        "s1",
        "s2",
        "s3",
        "half_lat",
        "topk",
        "rank",
        "slot_words",
    ]
)
def _dep_lamport_allgather_ragged_kernel(
    src_lat,
    src_ids,
    src_w,
    dst_lat,
    dst_ids,
    dst_w,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    half_lat,
    topk,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_slot = (slot + 2) % 3
    prev_tot_words = tl.load(state + 3 + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    row_words = half_lat + 2 * topk

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    tot_rows = (s0 + s1) if WORLD == 2 else (off3 + s3)
    tot_words = tot_rows * row_words

    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_lat = own_rows * half_lat
    own_kw = own_rows * topk
    own_lat_kw = own_lat + own_kw
    own_words = own_rows * row_words

    # 1. Push own (latent | ids | weights) share to own output and every peer's IPC slot.
    if own_rows > 0:
        own_lat_dst = dst_lat + own_off.to(tl.int64) * half_lat
        own_ids_dst = dst_ids + own_off.to(tl.int64) * topk
        own_w_dst = dst_w + own_off.to(tl.int64) * topk
        own_slot_base = own_off.to(tl.int64) * row_words
        for start in range(pid * BLOCK, own_words, nprog * BLOCK):
            w = start + offs
            m = w < own_words
            m_lat = w < own_lat
            m_ids = (w >= own_lat) & (w < own_lat_kw)
            m_w = (w >= own_lat_kw) & m
            v_lat = tl.load(src_lat + w, mask=m_lat, other=0)
            v_ids = tl.load(src_ids + (w - own_lat), mask=m_ids, other=0)
            v_w = tl.load(src_w + (w - own_lat_kw), mask=m_w, other=0)
            v = tl.where(m_lat, v_lat, tl.where(m_ids, v_ids, v_w))
            vp = tl.where(
                m_lat & (v == _SENTINEL_C),
                _FALLBACK_FP4_C,
                tl.where(v == _SENTINEL_C, _FALLBACK_C, v),
            )
            tl.store(own_lat_dst + w, vp, mask=m_lat)
            tl.store(own_ids_dst + (w - own_lat), vp, mask=m_ids)
            tl.store(own_w_dst + (w - own_lat_kw), vp, mask=m_w)
            for q in tl.static_range(WORLD):
                if q != rank:
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    tl.store(peer + slot_off + own_slot_base + w, vp, mask=m)

    # 2. Clear previous slot's contiguous [0..prev_tot_words) back to SENTINEL and advance state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for start in range(pid * BLOCK, prev_tot_words, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < prev_tot_words,
        )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        own_start_w = own_off * row_words
        own_end_w = (own_off + own_rows) * row_words
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 3 + slot, tot_words)
        tl.store(state + 6 + slot, own_start_w)
        tl.store(state + 9 + slot, own_end_w)
        tl.store(state + 2, 0)

    # 3. Poll each non-empty peer q != rank and unpack directly into (dst_lat, dst_ids, dst_w).
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_lat = sq * half_lat
                q_kw = sq * topk
                q_lat_kw = q_lat + q_kw
                q_words = sq * row_words
                q_base = local + slot_off + oq.to(tl.int64) * row_words
                q_lat_dst = dst_lat + oq.to(tl.int64) * half_lat
                q_ids_dst = dst_ids + oq.to(tl.int64) * topk
                q_w_dst = dst_w + oq.to(tl.int64) * topk
                for start in range(pid * BLOCK, q_words, nprog * BLOCK):
                    w = start + offs
                    m = w < q_words
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    m_lat = w < q_lat
                    m_ids = (w >= q_lat) & (w < q_lat_kw)
                    m_w = (w >= q_lat_kw) & m
                    tl.store(q_lat_dst + w, v, mask=m_lat)
                    tl.store(q_ids_dst + (w - q_lat), v, mask=m_ids)
                    tl.store(q_w_dst + (w - q_lat_kw), v, mask=m_w)


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "lat", "rank", "slot_words"])
def _dep_lamport_reducescatter_ragged_kernel(
    src_i32,
    dst_f32,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    lat,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_slot = (slot + 2) % 3
    prev_own_words = tl.load(state + 3 + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_words = own_rows * lat

    # 1. Push each non-empty peer q's slice src[off_q : off_q + s_q] into peer q's IPC slot.
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_words = sq * lat
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + oq.to(tl.int64) * lat
                dst_p = peer + slot_off + rank.to(tl.int64) * q_words.to(tl.int64)
                for start in range(pid * BLOCK, q_words, nprog * BLOCK):
                    w = start + offs
                    m = w < q_words
                    v = tl.load(src_q + w, mask=m, other=0)
                    vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                    tl.store(dst_p + w, vp, mask=m)

    # 2. Clear previous slot's peer slices (q != rank only — self slice is never polled, saving 25% writes).
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    prev_own64 = prev_own_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_own64
            for start in range(pid * BLOCK, prev_own_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_own_words,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 3 + slot, own_words)
        tl.store(state + 2, 0)

    # 3. If this rank owns rows, seed dst_f32 and accumulate all peers in deterministic rank order.
    if own_rows > 0:
        own_words64 = own_words.to(tl.int64)
        own_src = src_i32 + own_off.to(tl.int64) * lat
        for start in range(pid * BLOCK, own_words, nprog * BLOCK):
            w = start + offs
            m = w < own_words
            v = tl.load(own_src + w, mask=m, other=0)
            tl.store(dst_f32 + w, v.to(tl.float32, bitcast=True), mask=m)
        for q in tl.static_range(WORLD):
            if q != rank:
                q_base = local + slot_off + q * own_words64
                for start in range(pid * BLOCK, own_words, nprog * BLOCK):
                    w = start + offs
                    m = w < own_words
                    v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_base + w, mask=m, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & m).to(tl.int32), axis=0)
                    cur = tl.load(dst_f32 + w, mask=m, other=0.0)
                    tl.store(dst_f32 + w, cur + v.to(tl.float32, bitcast=True), mask=m)


def dep_lamport_allgather_ragged(
    latent: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ragged NVLink P2P packed AllGather of `(latent, ids, weights)` across `lam.world` ranks."""
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 2 == 0
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk <= lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    total_rows = sum(sizes)
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    dev = latent.device
    out_lat = torch.empty((total_rows, lat), dtype=torch.bfloat16, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    pdl = _ENABLE_PDL
    _dep_lamport_allgather_ragged_kernel[(64,)](
        latent.view(torch.int32),
        ids,
        weights.view(torch.int32),
        out_lat.view(torch.int32),
        out_ids,
        out_w.view(torch.int32),
        lam.ag.args,
        lam.ag.state,
        s0,
        s1,
        s2,
        s3,
        lat // 2,
        topk,
        lam.rank,
        lam.ag.max_words,
        WORLD=lam.world,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out_lat, out_ids, out_w


def dep_lamport_reducescatter_ragged(
    mixed: torch.Tensor, sizes: list[int], lam: DepLamportRagged
) -> torch.Tensor:
    """Ragged NVLink P2P FP32 ReduceScatter across `lam.world` DEP ranks."""
    total_rows, lat = mixed.shape
    assert lam.rs is not None and lam.fits_rs_sizes(sizes)
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows == sum(sizes)
    mixed = mixed.contiguous()
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    own_rows = sizes[lam.rank]
    out = torch.empty((own_rows, lat), dtype=torch.float32, device=mixed.device)
    pdl = _ENABLE_PDL
    _dep_lamport_reducescatter_ragged_kernel[(_ragged_grid(total_rows),)](
        mixed.view(torch.int32),
        out,
        lam.rs.args,
        lam.rs.state,
        s0,
        s1,
        s2,
        s3,
        lat,
        lam.rank,
        lam.rs.max_words,
        WORLD=lam.world,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "rank", "slot_words", "eps", "padded_rows"])
def _dep_lamport_reducescatter_ragged_rmsnorm_kernel(
    src_i32,
    norm_w,
    gs_ptr,
    dst_bf16,
    dst_fp4,
    dst_sf,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    padded_rows,
    rank,
    slot_words,
    eps,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    WIRE_BF16: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm (+ inline FP8/NVFP4 quant)."""
    N_BLK: tl.constexpr = L // 16
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L: tl.constexpr = L // 2
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    ROW_W: tl.constexpr = HALF_L if WIRE_BF16 else L
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_slot = (slot + 2) % 3
    prev_own_words = tl.load(state + 3 + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))
    own_words = own_rows * ROW_W

    # 1. Push each non-empty peer q's slice src[off_q : off_q + s_q] in exact row-strided order
    # matching phase-3 polling (pid k pushes rows k, k+nprog, ... so peer pid k never stalls on other CTAs).
    cols = tl.arange(0, L_PAD)
    col_ok = cols < L
    half_cols = tl.arange(0, HALF_L_PAD)
    half_ok = half_cols < HALF_L
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                q_words64 = sq.to(tl.int64) * ROW_W
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                src_q = src_i32 + oq.to(tl.int64) * L
                dst_p = peer + slot_off + rank.to(tl.int64) * q_words64
                for row in range(pid, sq, nprog):
                    row64 = row.to(tl.int64)
                    v = tl.load(src_q + row64 * L + cols, mask=col_ok, other=0)
                    if WIRE_BF16:
                        v_bf = v.to(tl.float32, bitcast=True).to(tl.bfloat16)
                        v_e, v_o = tl.split(tl.reshape(v_bf, [HALF_L_PAD, 2]))
                        lo = v_e.to(tl.uint16, bitcast=True).to(tl.int32)
                        hi = v_o.to(tl.uint16, bitcast=True).to(tl.int32)
                        vp = lo | (hi << 16)
                        vp = tl.where(vp == _SENTINEL_C, _FALLBACK_FP4_C, vp)
                        tl.store(dst_p + row64 * HALF_L + half_cols, vp, mask=half_ok)
                    else:
                        vp = tl.where(v == _SENTINEL_C, _FALLBACK_C, v)
                        tl.store(dst_p + row64 * L + cols, vp, mask=col_ok)

    # 2. Clear previous slot's peer slices (q != rank only — self slice is never polled, saving 25% writes).
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    prev_own64 = prev_own_words.to(tl.int64)
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_own64
            for start in range(pid * BLOCK, prev_own_words, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_own_words,
                )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 3 + slot, own_words)
        tl.store(state + 2, 0)

    # 3. If this rank owns rows, poll + sum in deterministic rank order + RMSNorm (+ inline quant).
    if own_rows > 0:
        wn = tl.load(norm_w + cols, mask=col_ok, other=0.0).to(tl.float32)
        own_words64 = own_words.to(tl.int64)
        own_src = src_i32 + own_off.to(tl.int64) * L
        if QUANT_NVFP4:
            gs = tl.load(gs_ptr)
            inv_gs = _rcp_approx(gs)
            rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
            blk = tl.arange(0, N_BLK_PAD)
            blk_ok = blk < N_BLK
            half_cols = tl.arange(0, HALF_L_PAD)
            half_ok = half_cols < HALF_L
        if QUANT_FP8:
            inv_fp8_s = tl.math.div_rn(1.0, tl.load(gs_ptr))

        for row in range(pid, own_rows, nprog):
            row64 = row.to(tl.int64)
            row_off = row64 * L
            acc = tl.zeros([L_PAD], tl.float32)
            for q in tl.static_range(WORLD):
                if q == rank:
                    v = tl.load(own_src + row_off + cols, mask=col_ok, other=0)
                    acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
                elif WIRE_BF16:
                    q_ptr = local + slot_off + q * own_words64 + row64 * HALF_L + half_cols
                    vp = tl.load(q_ptr, mask=half_ok, other=0, volatile=True)
                    pending = tl.sum(((vp == _SENTINEL_C) & half_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        vp = tl.load(q_ptr, mask=half_ok, other=0, volatile=True)
                        pending = tl.sum(((vp == _SENTINEL_C) & half_ok).to(tl.int32), axis=0)
                    lo_f = (vp & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                    hi_f = (
                        ((vp >> 16) & 0xFFFF)
                        .to(tl.uint16)
                        .to(tl.bfloat16, bitcast=True)
                        .to(tl.float32)
                    )
                    vf = tl.reshape(tl.join(lo_f, hi_f), [L_PAD])
                    acc = acc + tl.where(col_ok, vf, 0.0)
                else:
                    q_ptr = local + slot_off + q * own_words64 + row_off + cols
                    v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    while pending > 0:
                        v = tl.load(q_ptr, mask=col_ok, other=0, volatile=True)
                        pending = tl.sum(((v == _SENTINEL_C) & col_ok).to(tl.int32), axis=0)
                    acc = acc + tl.where(col_ok, v.to(tl.float32, bitcast=True), 0.0)
            x_bf = tl.where(col_ok, acc.to(tl.bfloat16).to(tl.float32), 0.0)
            inv = tl.math.rsqrt(tl.sum(x_bf * x_bf, axis=0) * (1.0 / L) + eps)
            normed = (x_bf * inv).to(tl.bfloat16).to(tl.float32)
            out_bf = (normed * wn).to(tl.bfloat16)
            tl.store(dst_bf16 + row_off + cols, out_bf, mask=col_ok)
            if QUANT_FP8:
                q_fp8 = tl.clamp(out_bf.to(tl.float32) * inv_fp8_s, -_E4M3_MAX_C, _E4M3_MAX_C).to(
                    tl.float8e4nv
                )
                tl.store(dst_fp4 + row_off + cols, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok)
            if QUANT_NVFP4:
                v_blk = tl.reshape(tl.where(col_ok, out_bf.to(tl.float32), 0.0), [N_BLK_PAD, 16])
                block_max = tl.max(tl.abs(v_blk), axis=1)
                sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
                sf_code = sf_val.to(tl.float8e4nv)
                sf_rnd = sf_code.to(tl.float32)
                out_sc = tl.where(
                    (block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0
                )
                v_sc = v_blk * out_sc[:, None]
                v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
                codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
                tl.store(dst_fp4 + row64 * HALF_L + half_cols, codes, mask=half_ok)
                sf_u8 = sf_code.to(tl.uint8, bitcast=True)
                sf_off = (
                    (blk % 4)
                    + (blk // 4) * 512
                    + (row64 % 32) * 16
                    + ((row64 % 128) // 32) * 4
                    + (row64 // 128) * (128 * N_BLK)
                )
                tl.store(dst_sf + sf_off, sf_u8, mask=blk_ok)

        if QUANT_NVFP4:
            z_sf = tl.zeros([N_BLK_PAD], tl.uint8)
            for prow in range(own_rows + pid, padded_rows, nprog):
                p64 = prow.to(tl.int64)
                sf_off = (
                    (blk % 4)
                    + (blk // 4) * 512
                    + (p64 % 32) * 16
                    + ((p64 % 128) // 32) * 4
                    + (p64 // 128) * (128 * N_BLK)
                )
                tl.store(dst_sf + sf_off, z_sf, mask=blk_ok)


def _launch_reducescatter_ragged_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamportRagged,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
    wire_bf16: bool | None = None,
):
    total_rows, lat = mixed.shape
    assert lam.rs is not None and lam.fits_rs_sizes(sizes)
    assert mixed.dtype == torch.float32 and lat == lam.latent and total_rows == sum(sizes)
    assert lat > 0 and lat % 64 == 0
    mixed = mixed.contiguous()
    norm_weight = norm_weight.contiguous()
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    own_rows = sizes[lam.rank]
    dev = mixed.device
    out_bf16 = torch.empty((own_rows, lat), dtype=torch.bfloat16, device=dev)
    quant_nvfp4 = quant_kind == "nvfp4"
    quant_fp8 = quant_kind == "fp8"
    if quant_nvfp4:
        assert scale is not None
        out_q = torch.empty((own_rows, lat // 2), dtype=torch.uint8, device=dev)
        out_sf = torch.empty(
            _aq_padded_rows(own_rows) * _aq_padded_scale_cols(lat), dtype=torch.uint8, device=dev
        )
        dst_fp4 = out_q
        dst_sf = out_sf
        gs_ptr = scale
        p_rows = _aq_padded_rows(own_rows)
    elif quant_fp8:
        assert scale is not None
        out_q = torch.empty((own_rows, lat), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = None
        dst_fp4 = out_q.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = scale
        p_rows = own_rows
    else:
        out_q = None
        out_sf = None
        dst_fp4 = out_bf16.view(torch.uint8)
        dst_sf = out_bf16.view(torch.uint8)
        gs_ptr = norm_weight
        p_rows = own_rows
    l_pad = triton.next_power_of_2(lat)
    pdl = _ENABLE_PDL
    use_wire_bf16 = (
        (_USE_DEP_RS_BF16 and total_rows > _RAGGED_LARGE_THRESH)
        if wire_bf16 is None
        else bool(wire_bf16)
    )
    _dep_lamport_reducescatter_ragged_rmsnorm_kernel[(_ragged_grid(total_rows),)](
        mixed.view(torch.int32),
        norm_weight,
        gs_ptr,
        out_bf16,
        dst_fp4,
        dst_sf,
        lam.rs.args,
        lam.rs.state,
        s0,
        s1,
        s2,
        s3,
        p_rows,
        lam.rank,
        lam.rs.max_words,
        float(eps),
        L=lat,
        L_PAD=l_pad,
        WORLD=lam.world,
        BLOCK=1024,
        QUANT_NVFP4=quant_nvfp4 and own_rows > 0,
        QUANT_FP8=quant_fp8 and own_rows > 0,
        WIRE_BF16=use_wire_bf16,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    if quant_nvfp4:
        return out_bf16, out_q, out_sf
    if quant_fp8:
        return out_bf16, out_q
    return out_bf16


def dep_lamport_reducescatter_ragged_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool | None = None,
) -> torch.Tensor:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed, sizes, norm_weight, eps, lam, quant_kind="none", wire_bf16=wire_bf16
    )


def dep_lamport_reducescatter_ragged_rmsnorm_fp8(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    fp8_scale: torch.Tensor,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm + FP8 E4M3 quantization."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed,
        sizes,
        norm_weight,
        eps,
        lam,
        quant_kind="fp8",
        scale=fp8_scale,
        wire_bf16=wire_bf16,
    )


def dep_lamport_reducescatter_ragged_rmsnorm_nvfp4(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    nvfp4_inv_scale: torch.Tensor,
    lam: DepLamportRagged,
    *,
    wire_bf16: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ragged Lamport ReduceScatter + BF16-rounded RMSNorm + 128x4 NVFP4 quantization."""
    return _launch_reducescatter_ragged_rmsnorm(
        mixed,
        sizes,
        norm_weight,
        eps,
        lam,
        quant_kind="nvfp4",
        scale=nvfp4_inv_scale,
        wire_bf16=wire_bf16,
    )


@triton.jit(
    do_not_specialize=[
        "s0",
        "s1",
        "s2",
        "s3",
        "topk",
        "rank",
        "slot_words",
    ]
)
def _dep_lamport_allgather_ragged_nvfp4_kernel(
    src_bf16,
    gs_ptr,
    src_ids,
    src_w,
    dst_q_i32,
    dst_sf_i32,
    dst_ids,
    dst_w,
    args,
    state,
    s0,
    s1,
    s2,
    s3,
    topk,
    rank,
    slot_words,
    L: tl.constexpr,
    L_PAD: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Ragged NVLink P2P fused BF16->NVFP4 quantize + packed AllGather(x_q, x_sf, ids, weights)."""
    Q_WORDS: tl.constexpr = L // 8
    SF_WORDS: tl.constexpr = L // 64
    Q_PAD: tl.constexpr = L_PAD // 8
    SF_PAD: tl.constexpr = L_PAD // 64
    N_BLK_PAD: tl.constexpr = L_PAD // 16
    HALF_L_PAD: tl.constexpr = L_PAD // 2
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_slot = (slot + 2) % 3
    prev_tot_words = tl.load(state + 3 + prev_slot)
    prev_own_start = tl.load(state + 6 + prev_slot)
    prev_own_end = tl.load(state + 9 + prev_slot)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    row_words = Q_WORDS + SF_WORDS + 2 * topk

    off0 = s0 * 0
    off1 = s0
    off2 = s0 + s1
    off3 = s0 + s1 + s2
    tot_rows = (s0 + s1) if WORLD == 2 else (off3 + s3)
    tot_words = tot_rows * row_words

    own_rows = tl.where(rank == 0, s0, tl.where(rank == 1, s1, tl.where(rank == 2, s2, s3)))
    own_off = tl.where(rank == 0, off0, tl.where(rank == 1, off1, tl.where(rank == 2, off2, off3)))

    q_idx = tl.arange(0, Q_PAD)
    q_ok = q_idx < Q_WORDS
    sf_idx = tl.arange(0, SF_PAD)
    sf_ok = sf_idx < SF_WORDS
    k_offs = tl.arange(0, 32)
    k_ok = k_offs < topk

    # 1. Quantize own rows BF16 -> NVFP4 + linear SF, store locally, and push packed rows to peers.
    if own_rows > 0:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        cols = tl.arange(0, L_PAD)
        col_ok = cols < L
        for r in range(pid, own_rows, nprog):
            r64 = r.to(tl.int64)
            gr = own_off.to(tl.int64) + r64
            x_f = tl.load(src_bf16 + r64 * L + cols, mask=col_ok, other=0.0).to(tl.float32)
            v_blk = tl.reshape(x_f, [N_BLK_PAD, 16])
            block_max = tl.max(tl.abs(v_blk), axis=1)
            sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
            sf_code = sf_val.to(tl.float8e4nv)
            sf_rnd = sf_code.to(tl.float32)
            out_sc = tl.where(
                (block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0
            )
            v_sc = v_blk * out_sc[:, None]
            v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_L_PAD, 2]))
            codes = _e2m1x2(v_even, v_odd) & 0xFF
            c4 = tl.reshape(codes, [Q_PAD, 4])
            c_even, c_odd = tl.split(tl.reshape(c4, [Q_PAD, 2, 2]))
            b0, b2 = tl.split(c_even)
            b1, b3 = tl.split(c_odd)
            q_w = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.int32)
            sf_u8 = sf_code.to(tl.uint8, bitcast=True).to(tl.int32)
            s4 = tl.reshape(sf_u8, [SF_PAD, 4])
            s_even, s_odd = tl.split(tl.reshape(s4, [SF_PAD, 2, 2]))
            sb0, sb2 = tl.split(s_even)
            sb1, sb3 = tl.split(s_odd)
            sf_w = (sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24)).to(tl.int32)
            iv = tl.load(src_ids + r64 * topk + k_offs, mask=k_ok, other=0)
            wv = tl.load(src_w + r64 * topk + k_offs, mask=k_ok, other=0)
            qp = tl.where(q_w == _SENTINEL_C, _FALLBACK_FP4_C, q_w)
            sfp = tl.where(sf_w == _SENTINEL_C, _FALLBACK_C, sf_w)
            ip = tl.where(iv == _SENTINEL_C, _FALLBACK_C, iv)
            wp = tl.where(wv == _SENTINEL_C, _FALLBACK_C, wv)
            tl.store(dst_q_i32 + gr * Q_WORDS + q_idx, qp, mask=q_ok)
            tl.store(dst_sf_i32 + gr * SF_WORDS + sf_idx, sfp, mask=sf_ok)
            tl.store(dst_ids + gr * topk + k_offs, ip, mask=k_ok)
            tl.store(dst_w + gr * topk + k_offs, wp, mask=k_ok)
            row_base = gr * row_words
            for q in tl.static_range(WORLD):
                if q != rank:
                    peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                    p_row = peer + slot_off + row_base
                    tl.store(p_row + q_idx, qp, mask=q_ok)
                    tl.store(p_row + Q_WORDS + sf_idx, sfp, mask=sf_ok)
                    tl.store(p_row + Q_WORDS + SF_WORDS + k_offs, ip, mask=k_ok)
                    tl.store(p_row + Q_WORDS + SF_WORDS + topk + k_offs, wp, mask=k_ok)

    # 2. Clear previous slot's peer ranges only (skip [prev_own_start..prev_own_end), which is never polled).
    offs = tl.arange(0, BLOCK)
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for start in range(pid * BLOCK, prev_own_start, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < prev_own_start,
        )
    tail_words = prev_tot_words - prev_own_end
    for start in range(pid * BLOCK, tail_words, nprog * BLOCK):
        w = start + offs
        tl.store(
            local + prev_off + prev_own_end.to(tl.int64) + w,
            tl.full([BLOCK], _SENTINEL_C, tl.int32),
            mask=w < tail_words,
        )
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        own_start_w = own_off * row_words
        own_end_w = (own_off + own_rows) * row_words
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 3 + slot, tot_words)
        tl.store(state + 6 + slot, own_start_w)
        tl.store(state + 9 + slot, own_end_w)
        tl.store(state + 2, 0)

    # 3. Poll each non-empty peer q != rank row-by-row and unpack into (dst_q, dst_sf, dst_ids, dst_w).
    for q in tl.static_range(WORLD):
        if q != rank:
            sq = s0 if q == 0 else (s1 if q == 1 else (s2 if q == 2 else s3))
            oq = off0 if q == 0 else (off1 if q == 1 else (off2 if q == 2 else off3))
            if sq > 0:
                for r in range(pid, sq, nprog):
                    gr = oq.to(tl.int64) + r.to(tl.int64)
                    p_row = local + slot_off + gr * row_words
                    # Issue all 4 NVLink volatile loads back-to-back in a single pipelined burst
                    # instead of 4 serial dependent spin loops per row.
                    vq = tl.load(p_row + q_idx, mask=q_ok, other=0, volatile=True)
                    vsf = tl.load(p_row + Q_WORDS + sf_idx, mask=sf_ok, other=0, volatile=True)
                    vi = tl.load(
                        p_row + Q_WORDS + SF_WORDS + k_offs, mask=k_ok, other=0, volatile=True
                    )
                    vw = tl.load(
                        p_row + Q_WORDS + SF_WORDS + topk + k_offs,
                        mask=k_ok,
                        other=0,
                        volatile=True,
                    )
                    pending = (
                        tl.sum(((vq == _SENTINEL_C) & q_ok).to(tl.int32), axis=0)
                        + tl.sum(((vsf == _SENTINEL_C) & sf_ok).to(tl.int32), axis=0)
                        + tl.sum(((vi == _SENTINEL_C) & k_ok).to(tl.int32), axis=0)
                        + tl.sum(((vw == _SENTINEL_C) & k_ok).to(tl.int32), axis=0)
                    )
                    while pending > 0:
                        vq = tl.load(p_row + q_idx, mask=q_ok, other=0, volatile=True)
                        vsf = tl.load(p_row + Q_WORDS + sf_idx, mask=sf_ok, other=0, volatile=True)
                        vi = tl.load(
                            p_row + Q_WORDS + SF_WORDS + k_offs, mask=k_ok, other=0, volatile=True
                        )
                        vw = tl.load(
                            p_row + Q_WORDS + SF_WORDS + topk + k_offs,
                            mask=k_ok,
                            other=0,
                            volatile=True,
                        )
                        pending = (
                            tl.sum(((vq == _SENTINEL_C) & q_ok).to(tl.int32), axis=0)
                            + tl.sum(((vsf == _SENTINEL_C) & sf_ok).to(tl.int32), axis=0)
                            + tl.sum(((vi == _SENTINEL_C) & k_ok).to(tl.int32), axis=0)
                            + tl.sum(((vw == _SENTINEL_C) & k_ok).to(tl.int32), axis=0)
                        )
                    tl.store(dst_q_i32 + gr * Q_WORDS + q_idx, vq, mask=q_ok)
                    tl.store(dst_sf_i32 + gr * SF_WORDS + sf_idx, vsf, mask=sf_ok)
                    tl.store(dst_ids + gr * topk + k_offs, vi, mask=k_ok)
                    tl.store(dst_w + gr * topk + k_offs, vw, mask=k_ok)


def dep_lamport_allgather_ragged_nvfp4(
    latent: torch.Tensor,
    inv_scale_1: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    lam: DepLamportRagged,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ragged fused BF16->NVFP4 quantize + NVLink P2P AllGather(x_q, x_sf, ids, weights)."""
    rows, lat = latent.shape
    topk = ids.shape[1]
    assert lam.fits_sizes(sizes) and sizes[lam.rank] == rows
    assert latent.dtype == torch.bfloat16 and lat == lam.latent and lat % 64 == 0 and topk <= 32
    assert ids.dtype == torch.int32 and ids.shape == (rows, topk) and topk <= lam.topk
    assert weights.dtype == torch.float32 and weights.shape == (rows, topk)
    latent = latent.contiguous()
    ids = ids.contiguous()
    weights = weights.contiguous()
    total_rows = sum(sizes)
    s0 = sizes[0]
    s1 = sizes[1]
    s2 = sizes[2] if lam.world > 2 else 0
    s3 = sizes[3] if lam.world > 3 else 0
    dev = latent.device
    out_q = torch.empty((total_rows, lat // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows, lat // 16), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    pdl = _ENABLE_PDL
    _dep_lamport_allgather_ragged_nvfp4_kernel[(_ragged_grid(total_rows),)](
        latent,
        inv_scale_1,
        ids,
        weights.view(torch.int32),
        out_q.view(torch.int32),
        out_sf.view(torch.int32),
        out_ids,
        out_w.view(torch.int32),
        lam.ag.args,
        lam.ag.state,
        s0,
        s1,
        s2,
        s3,
        topk,
        lam.rank,
        lam.ag.max_words,
        L=lat,
        L_PAD=triton.next_power_of_2(lat),
        WORLD=lam.world,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out_q, out_sf.view(-1), out_ids, out_w


def build_dep_lamport_ragged(
    mapping,
    latent: int,
    topk: int,
    max_rank_rows: int,
    max_total_rows: int,
    device: torch.device,
) -> DepLamportRagged | None:
    """Build and warm up dedicated IPC ring for ragged DEP prefill / mixed-step packed AllGather."""
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or latent % 2 != 0 or max_rank_rows <= 0 or max_total_rows <= 0:
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    ag = None
    rs = None
    max_rs_rank = min(max_rank_rows, 8192)
    alloc_ok = False
    try:
        max_ag_words = max_total_rows * (latent // 2 + 2 * topk)
        ag = _build_ring(mapping, max_ag_words, device)
        if ag is not None:
            max_rs_words = world * max_rs_rank * latent
            try:
                rs = _build_ring(mapping, max_rs_words, device)
            except Exception as rs_err:  # noqa: BLE001
                logger.warning(
                    f"Nemotron Shortcut DEP Ragged RS ring disabled ({type(rs_err).__name__}: {rs_err})"
                )
                rs = None
            torch.cuda.synchronize()
            alloc_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Ragged Lamport init disabled ({type(error).__name__}: {error})"
        )
    all_ok = all(dist.tp_allgather(alloc_ok))
    all_rs = all(dist.tp_allgather(rs is not None)) if all_ok else False
    if not all_ok or ag is None:
        return None
    if not all_rs:
        rs = None
    lam = DepLamportRagged(
        rank=rank,
        world=world,
        max_rank_rows=max_rank_rows,
        max_total_rows=max_total_rows,
        latent=latent,
        topk=topk,
        ag=ag,
        rs=rs,
        max_rs_rank_rows=max_rs_rank if rs is not None else 0,
    )
    warm_ok = False
    try:
        warm_sizes = [2 if r == 0 else 1 for r in range(world)]
        w_r = warm_sizes[rank]
        w_lat = torch.zeros((w_r, latent), dtype=torch.bfloat16, device=device)
        w_ids = torch.zeros((w_r, topk), dtype=torch.int32, device=device)
        w_w = torch.zeros((w_r, topk), dtype=torch.float32, device=device)
        dep_lamport_allgather_ragged(w_lat, w_ids, w_w, warm_sizes, lam)
        if latent % 64 == 0 and topk <= 32:
            w_gs = torch.ones((1,), dtype=torch.float32, device=device)
            dep_lamport_allgather_ragged_nvfp4(w_lat, w_gs, w_ids, w_w, warm_sizes, lam)
        if rs is not None:
            w_mix = torch.zeros((sum(warm_sizes), latent), dtype=torch.float32, device=device)
            dep_lamport_reducescatter_ragged(w_mix, warm_sizes, lam)
            if latent % 64 == 0:
                w_nw = torch.ones((latent,), dtype=torch.bfloat16, device=device)
                w_gs = torch.ones((1,), dtype=torch.float32, device=device)
                for wire_bf16 in (False, True) if _USE_DEP_RS_BF16 else (False,):
                    dep_lamport_reducescatter_ragged_rmsnorm(
                        w_mix, warm_sizes, w_nw, 1e-6, lam, wire_bf16=wire_bf16
                    )
                    dep_lamport_reducescatter_ragged_rmsnorm_fp8(
                        w_mix, warm_sizes, w_nw, 1e-6, w_gs, lam, wire_bf16=wire_bf16
                    )
                    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4(
                        w_mix, warm_sizes, w_nw, 1e-6, w_gs, lam, wire_bf16=wire_bf16
                    )
        torch.cuda.synchronize()
        warm_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Ragged Lamport warmup disabled ({type(error).__name__}: {error})"
        )
    if not all(dist.tp_allgather(warm_ok)):
        return None
    logger.info(
        f"Nemotron Shortcut DEP{world} Ragged Lamport packed AG/RS active "
        f"(rank {rank}, max_rank_rows={max_rank_rows}, max_total_rows={max_total_rows}, "
        f"max_rs_rank={lam.max_rs_rank_rows})"
    )
    return lam


def build_dep_lamport(
    mapping, latent: int, topk: int, max_rows: int, device: torch.device
) -> DepLamport | None:
    """Build and warm up per-rank IPC rings for attention-DP MoE exchange."""
    rank, world = mapping.tp_rank, mapping.tp_size
    if world not in (2, 4) or latent % 2 != 0 or max_rows <= 0:
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    ag = None
    rs = None
    alloc_ok = False
    try:
        max_ag_words = world * max_rows * (latent // 2 + 2 * topk)
        max_rs_words = world * max_rows * latent
        ag = _build_ring(mapping, max_ag_words, device)
        if ag is not None:
            rs = _build_ring(mapping, max_rs_words, device)
        if ag is not None and rs is not None:
            torch.cuda.synchronize()
            alloc_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Lamport init disabled ({type(error).__name__}: {error})"
        )
    if not all(dist.tp_allgather(alloc_ok)) or ag is None or rs is None:
        return None
    lam = DepLamport(
        rank=rank,
        world=world,
        max_rows=max_rows,
        latent=latent,
        topk=topk,
        ag=ag,
        rs=rs,
    )
    warm_ok = False
    try:
        w_lat = torch.zeros((1, latent), dtype=torch.bfloat16, device=device)
        w_gs = torch.ones((1,), dtype=torch.float32, device=device)
        w_ids = torch.zeros((1, topk), dtype=torch.int32, device=device)
        w_w = torch.zeros((1, topk), dtype=torch.float32, device=device)
        dep_lamport_allgather(w_lat, w_ids, w_w, lam)
        if latent % 64 == 0:
            dep_lamport_allgather_nvfp4(w_lat, w_gs, w_ids, w_w, lam)
        w_mix = torch.zeros((world, latent), dtype=torch.float32, device=device)
        dep_lamport_reducescatter(w_mix, lam)
        if latent % 64 == 0:
            w_nw = torch.ones((latent,), dtype=torch.bfloat16, device=device)
            dep_lamport_reducescatter_rmsnorm(w_mix, w_nw, 1e-6, lam)
            dep_lamport_reducescatter_rmsnorm_nvfp4(w_mix, w_nw, 1e-6, w_gs, lam)
            dep_lamport_reducescatter_rmsnorm_fp8(w_mix, w_nw, 1e-6, w_gs, lam)
        torch.cuda.synchronize()
        warm_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Lamport warmup disabled ({type(error).__name__}: {error})"
        )
    if not all(dist.tp_allgather(warm_ok)):
        return None
    logger.info(
        f"Nemotron Shortcut DEP{world} Lamport MoE comm active "
        f"(rank {rank}, max_rows={max_rows}, nvfp4_ag={latent % 64 == 0})"
    )
    return lam


@dataclass(frozen=True)
class DepLmHeadLamport:
    """Per-rank IPC rings for vocab-sharded FP8 LMHead (FP8 AG + direct-transpose A2A + draft argmax)."""

    rank: int
    world: int
    max_rows: int
    hidden: int
    vocab_shard: int
    elem_bytes: int
    ag: _Ring
    a2a: _Ring
    arg: _Ring

    def fits_rows(self, rows: int, elem_bytes: int) -> bool:
        return 0 < rows <= self.max_rows and elem_bytes <= self.elem_bytes


@triton.jit(do_not_specialize=["m", "share", "rank", "slot_words"])
def _dep_lmhead_allgather_fp8_kernel(
    src_bf16,
    scale_ptr,
    dst_i32,
    args,
    state,
    m,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    inv_scale = tl.math.div_rn(1.0, tl.load(scale_ptr))
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    own0 = rank.to(tl.int64) * share64
    own_dst = dst_i32 + own0

    # 1. Quantize own [m, H] BF16 -> FP8 E4M3 packed as int32 quads; store locally & push to peers.
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        base = w.to(tl.int64) * 4
        v0 = tl.load(src_bf16 + base, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v1 = tl.load(src_bf16 + base + 1, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v2 = tl.load(src_bf16 + base + 2, mask=mw, other=0.0).to(tl.float32) * inv_scale
        v3 = tl.load(src_bf16 + base + 3, mask=mw, other=0.0).to(tl.float32) * inv_scale
        q0 = (
            tl.clamp(v0, -_E4M3_MAX_C, _E4M3_MAX_C)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
        q1 = (
            tl.clamp(v1, -_E4M3_MAX_C, _E4M3_MAX_C)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
        q2 = (
            tl.clamp(v2, -_E4M3_MAX_C, _E4M3_MAX_C)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
        q3 = (
            tl.clamp(v3, -_E4M3_MAX_C, _E4M3_MAX_C)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
        word = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
        wp = tl.where(word == _SENTINEL_C, _FALLBACK_FP4_C, word)
        tl.store(own_dst + w, wp, mask=mw)
        for q in tl.static_range(WORLD):
            if q != rank:
                peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
                tl.store(peer + slot_off + own0 + w, wp, mask=mw)

    # 2. Clear previous slot's peer shares back to SENTINEL.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )

    # 3. Poll each peer's quantized share and store into dst_i32[q].
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_dst = dst_i32 + q * share64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                tl.store(q_dst + w, v, mask=mw)

    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["m", "vw", "share", "rank", "slot_words"])
def _dep_lmhead_alltoall_transpose_kernel(
    src_i32,
    dst_i32,
    args,
    state,
    m,
    vw,
    share,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """AllToAll + direct [world, m, vw] -> [m, world * vw] transpose over NVLink IPC."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_share = tl.load(state + 1)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share64 = share.to(tl.int64)
    vw64 = vw.to(tl.int64)
    full_vw64 = WORLD * vw64
    own_slot_off = rank.to(tl.int64) * share64

    # 1a. Push each peer q's slice src[q, 0..m, 0..vw] into peer q's slot at own rank offset.
    for q in tl.static_range(WORLD):
        if q != rank:
            peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
            src_q = src_i32 + q * share64
            dst_p = peer + slot_off + own_slot_off
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(src_q + w, mask=mw, other=0)
                vp = tl.where(v == _SENTINEL_C, _FALLBACK_FP4_C, v)
                tl.store(dst_p + w, vp, mask=mw)

    # 1b. Copy own slice src[rank, row, col] directly into dst[row, rank * vw + col].
    src_own = src_i32 + rank.to(tl.int64) * share64
    own_col0 = rank.to(tl.int64) * vw64
    for start in range(pid * BLOCK, share, nprog * BLOCK):
        w = start + offs
        mw = w < share
        row = w // vw
        col = w - row * vw
        v = tl.load(src_own + w, mask=mw, other=0)
        vp = tl.where(v == _SENTINEL_C, _FALLBACK_FP4_C, v)
        tl.store(dst_i32 + row.to(tl.int64) * full_vw64 + own_col0 + col.to(tl.int64), vp, mask=mw)

    # 2. Clear previous slot's peer shares back to SENTINEL.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for q in tl.static_range(WORLD):
        if q != rank:
            q0 = q * prev_share.to(tl.int64)
            for start in range(pid * BLOCK, prev_share, nprog * BLOCK):
                w = start + offs
                tl.store(
                    local + prev_off + q0 + w,
                    tl.full([BLOCK], _SENTINEL_C, tl.int32),
                    mask=w < prev_share,
                )

    # 3. Poll each peer q's slice and scatter directly into dst[row, q * vw + col].
    for q in tl.static_range(WORLD):
        if q != rank:
            q_base = local + slot_off + q * share64
            q_col0 = q * vw64
            for start in range(pid * BLOCK, share, nprog * BLOCK):
                w = start + offs
                mw = w < share
                v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                while pending > 0:
                    v = tl.load(q_base + w, mask=mw, other=0, volatile=True)
                    pending = tl.sum(((v == _SENTINEL_C) & mw).to(tl.int32), axis=0)
                row = w // vw
                col = w - row * vw
                tl.store(
                    dst_i32 + row.to(tl.int64) * full_vw64 + q_col0 + col.to(tl.int64),
                    v,
                    mask=mw,
                )

    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, share)
        tl.store(state + 2, 0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def dep_lmhead_allgather_fp8(
    x: torch.Tensor, input_scale: torch.Tensor, lam: DepLmHeadLamport
) -> torch.Tensor:
    """Quantize [m, H] BF16 -> FP8 E4M3 and all-gather to [world * m, H] FP8 via NVLink IPC."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    m, h = x.shape
    assert h == lam.hidden and h % 4 == 0 and 0 < m <= lam.max_rows
    x = x.contiguous()
    h_quads = h // 4
    share = m * h_quads
    assert share * lam.world <= lam.ag.max_words
    dst = torch.empty((lam.world * m, h), dtype=torch.float8_e4m3fn, device=x.device)
    pdl = _ENABLE_PDL
    _dep_lmhead_allgather_fp8_kernel[(_PROGRAMS,)](
        x,
        input_scale,
        dst.view(torch.int32),
        lam.ag.args,
        lam.ag.state,
        m,
        share,
        lam.rank,
        lam.ag.max_words,
        WORLD=lam.world,
        BLOCK=_BLOCK,
        USE_PDL=pdl,
        num_warps=4,
        launch_pdl=pdl,
    )
    return dst


def dep_lmhead_alltoall_transpose(shard_out: torch.Tensor, lam: DepLmHeadLamport) -> torch.Tensor:
    """AllToAll [world * m, V_shard] -> [m, world * V_shard] directly transposed via NVLink IPC."""
    assert shard_out.ndim == 2 and shard_out.shape[0] % lam.world == 0
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    assert v_shard == lam.vocab_shard and lam.fits_rows(m, shard_out.element_size())
    assert (v_shard * shard_out.element_size()) % 4 == 0
    shard_out = shard_out.contiguous()
    vw = (v_shard * shard_out.element_size()) // 4
    share = m * vw
    assert share * lam.world <= lam.a2a.max_words
    out = torch.empty((m, lam.world * v_shard), dtype=shard_out.dtype, device=shard_out.device)
    pdl = _ENABLE_PDL
    _dep_lmhead_alltoall_transpose_kernel[(_PROGRAMS,)](
        shard_out.view(torch.int32),
        out.view(torch.int32),
        lam.a2a.args,
        lam.a2a.state,
        m,
        vw,
        share,
        lam.rank,
        lam.a2a.max_words,
        WORLD=lam.world,
        BLOCK=1024,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out


@triton.jit(do_not_specialize=["m", "v_shard", "rank", "slot_words"])
def _dep_lmhead_argmax_exchange_kernel(
    shard_ptr,
    out_i32,
    args,
    state,
    m,
    v_shard,
    rank,
    slot_words,
    WORLD: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Split-V local shard argmax + tiny NVLink P2P exchange + global 4-rank greedy argmax."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    slot = tl.load(state)
    prev_tot = tl.load(state + 1)
    offs = tl.arange(0, BLOCK)
    local = tl.load(args + rank).to(tl.pointer_type(tl.int32))
    slot_off = slot.to(tl.int64) * slot_words
    share = m * 2
    share64 = share.to(tl.int64)
    v64 = v_shard.to(tl.int64)
    gbase = rank.to(tl.int64) * v64
    total_rows = WORLD * m
    total_tasks = total_rows * SPLITS
    chunk_v = (v_shard + SPLITS - 1) // SPLITS

    # 1. Each task computes (order-preserving key, global_idx) over 1/SPLITS of V_shard and pushes to owner.
    for task in range(pid, total_tasks, nprog):
        row_idx = task // SPLITS
        s_idx = task - row_idx * SPLITS
        q = row_idx // m
        r = row_idx - q * m
        c_start = s_idx * chunk_v
        c_end = tl.minimum(c_start + chunk_v, v_shard)
        row_ptr = shard_ptr + row_idx.to(tl.int64) * v64
        best_val = tl.full([], -float("inf"), tl.float32)
        best_col = tl.full([], 0x7FFFFFFF, tl.int32)
        has_nan_any = tl.full([], 0, tl.int32)
        for c0 in range(c_start, c_end, BLOCK):
            col = c0 + offs
            mc = col < c_end
            val = tl.load(row_ptr + col, mask=mc, other=-float("inf")).to(tl.float32)
            if has_nan_any == 0:
                is_nan = (val != val) & mc
                if tl.sum(is_nan.to(tl.int32), axis=0) > 0:
                    has_nan_any = tl.full([], 1, tl.int32)
                    best_col = tl.min(tl.where(is_nan, col, 0x7FFFFFFF), axis=0)
                else:
                    cmax = tl.max(val, axis=0)
                    if cmax > best_val:
                        best_val = cmax
                        best_col = tl.min(tl.where((val == cmax) & mc, col, 0x7FFFFFFF), axis=0)
                    elif (cmax == best_val) & (best_col == 0x7FFFFFFF):
                        best_col = tl.min(tl.where((val == cmax) & mc, col, 0x7FFFFFFF), axis=0)
        v_bits = best_val.to(tl.uint32, bitcast=True)
        v_neg = (v_bits >> 31) != 0
        v_flip = tl.where(
            v_neg, tl.full([], 0xFFFFFFFF, tl.uint32), tl.full([], 0x80000000, tl.uint32)
        )
        best_key_u = tl.where(has_nan_any != 0, tl.full([], 0xFFFFFFFF, tl.uint32), v_bits ^ v_flip)
        best_key = best_key_u.to(tl.int32, bitcast=True)
        best_gidx = tl.where(
            best_col == 0x7FFFFFFF,
            tl.full([], 0x7FFFFFFF, tl.int32),
            (gbase + best_col.to(tl.int64)).to(tl.int32),
        )
        key_s = tl.where(best_key == _SENTINEL_C, _SENTINEL_C + 1, best_key)
        peer = tl.load(args + q).to(tl.pointer_type(tl.int32))
        dst = peer + slot_off + (rank * SPLITS + s_idx).to(tl.int64) * share64 + r.to(tl.int64) * 2
        tl.atomic_xchg(dst, key_s, sem="release", scope="sys")
        tl.atomic_xchg(dst + 1, best_gidx, sem="release", scope="sys")

    # 2. Clear previous slot back to SENTINEL and advance slot state.
    prev_off = ((slot + 2) % 3).to(tl.int64) * slot_words
    for w in range(pid, prev_tot, nprog):
        tl.atomic_xchg(local + prev_off + w, _SENTINEL_C, sem="relaxed", scope="sys")
    cur_tot = WORLD * SPLITS * share
    tl.debug_barrier()
    ticket = tl.atomic_add(state + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == nprog - 1:
        tl.store(state, (slot + 1) % 3)
        tl.store(state + 1, cur_tot)
        tl.store(state + 2, 0)

    # 3. For each own row r in [0..m), poll all WORLD*SPLITS partials and write global argmax.
    for r in range(pid, m, nprog):
        r2 = r.to(tl.int64) * 2
        best_pack = tl.full([], 0, tl.uint64)
        for ps in tl.static_range(WORLD * SPLITS):
            p_ptr = local + slot_off + ps * share64 + r2
            kv = tl.load(p_ptr, volatile=True)
            while kv == _SENTINEL_C:
                kv = tl.load(p_ptr, volatile=True)
            iv = tl.load(p_ptr + 1, volatile=True)
            while iv == _SENTINEL_C:
                iv = tl.load(p_ptr + 1, volatile=True)
            ku = kv.to(tl.uint32, bitcast=True)
            iu = iv.to(tl.uint32, bitcast=True)
            pack = (ku.to(tl.uint64) << 32) | (0xFFFFFFFF - iu).to(tl.uint64)
            best_pack = tl.maximum(best_pack, pack)
        final_idx = (0xFFFFFFFF - (best_pack & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        tl.store(out_i32 + r, final_idx)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def dep_lmhead_argmax_exchange(
    shard_out: torch.Tensor, lam: DepLmHeadLamport, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Split-V local shard argmax + NVLink P2P reduction -> [m] int32 greedy tokens (zero full-vocab A2A)."""
    assert shard_out.ndim == 2 and shard_out.shape[0] % lam.world == 0
    m = shard_out.shape[0] // lam.world
    v_shard = shard_out.shape[1]
    assert v_shard == lam.vocab_shard and 0 < m <= lam.max_rows
    shard_out = shard_out.contiguous()
    if out is None:
        out = torch.empty((m,), dtype=torch.int32, device=shard_out.device)
    else:
        assert out.dtype == torch.int32 and out.is_contiguous() and out.shape == (m,)
    total_rows = lam.world * m
    if total_rows <= 16:
        splits = 8
    elif total_rows <= 32:
        splits = 4
    elif total_rows <= 64:
        splits = 2
    else:
        splits = 1
    assert lam.world * splits * m * 2 <= lam.arg.max_words
    nprog = min(_PROGRAMS, total_rows * splits)
    pdl = _ENABLE_PDL
    _dep_lmhead_argmax_exchange_kernel[(nprog,)](
        shard_out,
        out,
        lam.arg.args,
        lam.arg.state,
        m,
        v_shard,
        lam.rank,
        lam.arg.max_words,
        WORLD=lam.world,
        SPLITS=splits,
        BLOCK=2048,
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out


def build_dep_lmhead_lamport(
    mapping,
    hidden: int,
    vocab_shard: int,
    elem_bytes: int,
    max_rows: int,
    device: torch.device,
) -> DepLmHeadLamport | None:
    """Build and warm up dedicated IPC rings for DEP vocab-sharded FP8 LMHead."""
    rank, world = mapping.tp_rank, mapping.tp_size
    if (
        world not in (2, 4)
        or hidden % 4 != 0
        or (vocab_shard * elem_bytes) % 4 != 0
        or max_rows <= 0
    ):
        return None
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    ag = a2a = arg = None
    alloc_ok = False
    try:
        max_ag_words = world * max_rows * (hidden // 4)
        max_a2a_words = world * max_rows * ((vocab_shard * elem_bytes) // 4)
        max_arg_words = world * max(max_rows, 16) * 8 * 2
        ag = _build_ring(mapping, max_ag_words, device)
        if ag is not None:
            a2a = _build_ring(mapping, max_a2a_words, device)
        if ag is not None and a2a is not None:
            arg = _build_ring(mapping, max_arg_words, device)
        if ag is not None and a2a is not None and arg is not None:
            torch.cuda.synchronize()
            alloc_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Lamport LMHead init disabled ({type(error).__name__}: {error})"
        )
    if not all(dist.tp_allgather(alloc_ok)) or ag is None or a2a is None or arg is None:
        return None
    lam = DepLmHeadLamport(
        rank=rank,
        world=world,
        max_rows=max_rows,
        hidden=hidden,
        vocab_shard=vocab_shard,
        elem_bytes=elem_bytes,
        ag=ag,
        a2a=a2a,
        arg=arg,
    )
    warm_ok = False
    try:
        w_x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        w_s = torch.ones((1,), dtype=torch.float32, device=device)
        dep_lmhead_allgather_fp8(w_x, w_s, lam)
        out_dtype = torch.float32 if elem_bytes == 4 else torch.bfloat16
        w_sh = torch.zeros((world, vocab_shard), dtype=out_dtype, device=device)
        dep_lmhead_alltoall_transpose(w_sh, lam)
        for wm in (1, 8, 16, 32):
            if wm <= max_rows:
                w_m = torch.zeros((world * wm, vocab_shard), dtype=out_dtype, device=device)
                dep_lmhead_argmax_exchange(w_m, lam)
                if elem_bytes == 4:
                    w_m16 = torch.zeros(
                        (world * wm, vocab_shard), dtype=torch.bfloat16, device=device
                    )
                    dep_lmhead_argmax_exchange(w_m16, lam)
        if elem_bytes == 4:
            w_sh16 = torch.zeros((world, vocab_shard), dtype=torch.bfloat16, device=device)
            dep_lmhead_alltoall_transpose(w_sh16, lam)
        torch.cuda.synchronize()
        warm_ok = True
    except Exception as error:  # noqa: BLE001 (fall back to NCCL)
        logger.warning(
            f"Nemotron Shortcut DEP Lamport LMHead warmup disabled ({type(error).__name__}: {error})"
        )
    if not all(dist.tp_allgather(warm_ok)):
        return None
    logger.info(
        f"Nemotron Shortcut DEP{world} Lamport LMHead active "
        f"(rank {rank}, max_rows={max_rows}, vocab_shard={vocab_shard}, draft_argmax=True)"
    )
    return lam
