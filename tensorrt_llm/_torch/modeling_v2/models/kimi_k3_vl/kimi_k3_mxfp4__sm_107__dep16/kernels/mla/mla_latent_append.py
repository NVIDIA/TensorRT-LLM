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
"""Kimi K3 MLA decode latent append: one CuTe DSL launch for the BF16 latent cache.

For a BF16 cache, the identity (NoPE) rope table, no helix and a uniform query length per request, computes what
``torch.cat([compressed_kv, k_pe])`` + ``torch.ops.trtllm.mla_rope_generation`` + the decode page-table add do:

  fused_q[t, h, latent:] = q_pe[t, h]
  cache row (b, kv_len[b] - seq_len_q + u) = [compressed_kv[t] | k_pe[t]]
  page_table_out[j, b] = page_table[b, j] + layer_in_pool
  cu_q_seqlens[i] = i * H * seq_len_q, cu_kv_seqlens = exclusive scan of kv_len, fmha_scheduler_counter = 0

Every write is a copy, so the result is bit-identical to the stock sequence, except that the stock identity
rotation computes x*1 - y*0 in fp32 and can turn a -0.0 in q_pe / k_pe into +0.0.

CTA roles (blockIdx.x ranges, 256 threads, one 16-byte vector or one int per thread):
  [0, ctas_q)        q_pe -> fused_q[..., latent:]
  [.., +ctas_kv)     latent rows -> paged cache (row = (page_table[b][p / P] + page_offset) * P + p % P)
  [.., +ctas_pt)     page_table_out (when write_pt)
  last (n_meta = 1)  warp 0: cu_q_seqlens, cu_kv_seqlens (warp scan), scheduler counter (when write_meta)

Fine-grained sync (Lamport) modes:
  fgs_consumer  q_pe, compressed_kv and k_pe are FGS slots: launched with PDL, no ``griddepcontrol.wait``; the
                step inputs (kv_lens, page table) are read first. One CTA per token; warp 0 TMA-loads the token's
                q_pe tile (H x rope) and its cache row (compressed_kv | k_pe, 1152 B) into shared memory with
                ``report_valid`` (sentinel in element 0 of each 16-B chunk) and re-issues a load while its
                completion reports a sentinel.
  fgs_producer  (with ``fgs_consumer``) fused_q[..., latent:] and the cache rows are published to FGS consumers:
                dependents are triggered on entry. The copies hold no -0.0 because the inputs hold none: their
                producers (the q_b and kv_a GEMMs, the kv_a RMSNorm) store -0.0 as +0.0; this kernel copies the bits
                unchanged. A caller that passes other inputs must give the same guarantee. ``fgs_store="tma"``: the smem
                tiles leave through TMA stores (the fused_q rope tile and the 1152-B cache row), else every 16-B
                chunk is one ``st.global.v4``.
In the FGS modes the page table is not written (the decode kernel prefetches it before its first wait, so it must be
complete before the step: ``mla_decode_page_table``).
"""

import os
from typing import Callable, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.dsl import BaseDSL
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr

from ..fgs.wait_timeout import _trap
from . import mla_fgs_tma as tma
from .mla_fgs import st_global_v4

THREADS = 256
VEC = 8  # bf16 elements per 16-byte access
STORES = ("thread", "tma")
# "1" builds the append with a range check on every page-table row (debug only; the default build has none).
DEBUG_CHECKS_ENV = "TRTLLM_KIMI_K3_DEBUG_CHECKS"


@cute.jit
def _check_pool_row(row: cutlass.Int32, mPool: cute.Tensor):
    """Trap when a page-table row is outside the latent pool. Called only in debug builds."""
    rows = cutlass.Int32(cute.size(mPool, mode=[0]))
    if row < cutlass.Int32(0):
        cute.printf("Kimi K3 latent append: pool row %d outside [0, %d)", row, rows)
        _trap()
    if row >= rows:
        cute.printf("Kimi K3 latent append: pool row %d outside [0, %d)", row, rows)
        _trap()


@cute.jit
def _write_page_table(
    mPtIn: cute.Tensor,
    mPtOut: cute.Tensor,
    batch: cutlass.Int32,
    first_cta: cutlass.Int32,
    max_blocks: cutlass.Int32,
    pt_in_stride: cutlass.Int32,
    page_offset: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    e = (bidx - first_cta) * cutlass.Int32(THREADS) + tidx
    if e < batch * max_blocks:
        b = e // max_blocks
        j = e - b * max_blocks
        mPtOut[e] = cutlass.Int32(mPtIn[b * pt_in_stride + j]) + page_offset


@cute.jit
def _write_meta(
    mKvLens: cute.Tensor,
    mCuQ: cute.Tensor,
    mCuKv: cute.Tensor,
    mCounter: cute.Tensor,
    batch: cutlass.Int32,
    seq_len_q: cutlass.Int32,
    num_heads: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < cutlass.Int32(32):
        if tidx == cutlass.Int32(0):
            mCounter[0] = cutlass.Int32(0)
        carry = cutlass.Int32(0)
        # cu_kv_seqlens has batch + 1 entries.
        n_chunks = (batch + cutlass.Int32(32)) // cutlass.Int32(32)
        for c in cutlass.range(0, n_chunks, 1, unroll=1):
            i = c * cutlass.Int32(32) + tidx
            x = cutlass.Int32(0)
            if i < batch:
                x = cutlass.Int32(mKvLens[i])
            incl = x
            for off in (1, 2, 4, 8, 16):
                y = cute.arch.shuffle_sync_up(incl, off)
                if tidx >= cutlass.Int32(off):
                    incl = incl + y
            if i <= batch:
                mCuKv[i] = carry + incl - x
                mCuQ[i] = i * seq_len_q * cutlass.Int32(num_heads)
            carry = carry + cute.arch.shuffle_sync(incl, 31)


@cute.jit
def _append_tma(
    mQpe: cute.Tensor,
    mFusedQ: cute.Tensor,
    mCkv: cute.Tensor,
    mKpe: cute.Tensor,
    mPool: cute.Tensor,
    mPtIn: cute.Tensor,
    mKvLens: cute.Tensor,
    atom_q: cute.CopyAtom,
    tma_q: cute.Tensor,
    atom_ckv: cute.CopyAtom,
    tma_ckv: cute.Tensor,
    atom_kpe: cute.CopyAtom,
    tma_kpe: cute.Tensor,
    atom_fq: Optional[cute.CopyAtom],
    tma_fq: Optional[cute.Tensor],
    atom_row: Optional[cute.CopyAtom],
    tma_row: Optional[cute.Tensor],
    seq_len_q: cutlass.Int32,
    pt_in_stride: cutlass.Int32,
    page_offset: cutlass.Int32,
    pool_row_stride: cutlass.Int64,
    num_heads: cutlass.Constexpr,
    latent: cutlass.Constexpr,
    rope: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    tma_store: cutlass.Constexpr,
    spin_limit: cutlass.Constexpr,
    debug_checks: cutlass.Constexpr,
):
    """One CTA per token: q_pe (H, rope) and the cache row [compressed_kv | k_pe] TMA-loaded into smem on two
    barriers (re-issued while invalid), then stored by TMA or by 16-B thread stores."""
    tidx, _, _ = cute.arch.thread_idx()
    t, _, _ = cute.arch.block_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    row_elems: cutlass.Constexpr = latent + rope
    q_elems: cutlass.Constexpr = num_heads * rope
    smem = cutlass.utils.SmemAllocator()
    sQ = smem.allocate_tensor(
        cutlass.BFloat16,
        cute.make_layout((1, num_heads, rope, 1), stride=(q_elems, rope, 1, q_elems)),
        byte_alignment=tma.SMEM_ALIGN,
    )
    sRow = smem.allocate_tensor(
        cutlass.BFloat16, tma.tile_layout(1, row_elems), byte_alignment=tma.SMEM_ALIGN
    )
    sCkv = cute.make_tensor(sRow.iterator, tma.tile_layout(1, latent))
    sKpe = cute.make_tensor(sRow.iterator + latent, tma.tile_layout(1, rope))
    bars = smem.allocate_array(cutlass.Int64, 2, byte_alignment=8)
    if warp_idx == 0:
        tma.init_barrier(bars, True)
        tma.init_barrier(bars + 1, True)
    cute.arch.barrier()
    b = t // seq_len_q
    pos = cutlass.Int32(mKvLens[b]) - seq_len_q + (t - b * seq_len_q)
    row_index = cutlass.Int32(0)
    if pos >= cutlass.Int32(0):
        page = (
            cutlass.Int32(mPtIn[b * pt_in_stride + pos // cutlass.Int32(page_size)]) + page_offset
        )
        row_index = page * cutlass.Int32(page_size) + pos % cutlass.Int32(page_size)
        if cutlass.const_expr(debug_checks):
            _check_pool_row(row_index, mPool)
    if warp_idx == 0:
        gQ = cute.local_tile(tma_q, (1, num_heads, rope), (None, 0, 0))
        tSq, tGq = cpasync.tma_partition(
            atom_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(gQ, 0, 3)
        )
        tSc, tGc = tma.partition_row_tiles(atom_ckv, tma_ckv, sCkv, 1, latent)
        tSk, tGk = tma.partition_row_tiles(atom_kpe, tma_kpe, sKpe, 1, rope)

        def issue_q():
            cute.copy(
                atom_q,
                tGq[(None, t)],
                tSq[(None, 0)],
                tma_bar_ptr=bars,
                report_valid=tma.BF16_PATTERN,
            )

        def issue_row():
            cute.copy(
                atom_ckv,
                tGc[(None, t)],
                tSc[(None, 0)],
                tma_bar_ptr=bars + 1,
                report_valid=tma.BF16_PATTERN,
            )
            cute.copy(
                atom_kpe,
                tGk[(None, t)],
                tSk[(None, 0)],
                tma_bar_ptr=bars + 1,
                report_valid=tma.BF16_PATTERN,
            )

        tma.checked_load(
            bars, cutlass.Int32(q_elems * 2), issue_q, True, spin_limit, cutlass.Int32(0)
        )
        tma.checked_load(
            bars + 1, cutlass.Int32(row_elems * 2), issue_row, True, spin_limit, cutlass.Int32(0)
        )
    cute.arch.barrier()
    if cutlass.const_expr(tma_store):
        if warp_idx == 0:
            gF = cute.local_tile(tma_fq, (1, num_heads, rope), (None, 0, 0))
            tSf, tGf = cpasync.tma_partition(
                atom_fq,
                0,
                cute.make_layout(1),
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(gF, 0, 3),
            )
            cute.copy(atom_fq, tSf[(None, 0)], tGf[(None, t)])
            if pos >= cutlass.Int32(0):
                tSr, tGr = tma.partition_row_tiles(atom_row, tma_row, sRow, 1, row_elems)
                cute.copy(atom_row, tSr[(None, 0)], tGr[(None, row_index)])
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)
    else:
        q_words = cute.recast_tensor(
            cute.make_tensor(sQ.iterator, cute.make_layout((q_elems,))), cutlass.Int32
        )
        row_words = cute.recast_tensor(
            cute.make_tensor(sRow.iterator, cute.make_layout((row_elems,))), cutlass.Int32
        )
        fq_base = mFusedQ.iterator.toint() + cutlass.Int64(2) * (
            cutlass.Int64(t) * cutlass.Int64(num_heads * row_elems) + cutlass.Int64(latent)
        )
        for c in cutlass.range_constexpr(q_elems // VEC // THREADS):
            chunk = c * THREADS + tidx
            h = chunk // (rope // VEC)
            v = chunk - h * (rope // VEC)
            dst = fq_base + cutlass.Int64(2) * (
                cutlass.Int64(h) * cutlass.Int64(row_elems) + cutlass.Int64(v * VEC)
            )
            st_global_v4(
                dst,
                q_words[4 * chunk],
                q_words[4 * chunk + 1],
                q_words[4 * chunk + 2],
                q_words[4 * chunk + 3],
            )
        if tidx < cutlass.Int32(row_elems // VEC):
            if pos >= cutlass.Int32(0):
                dst = mPool.iterator.toint() + cutlass.Int64(2) * (
                    cutlass.Int64(row_index) * pool_row_stride + cutlass.Int64(tidx * VEC)
                )
                st_global_v4(
                    dst, row_words[4 * tidx], row_words[4 * tidx + 1], row_words[4 * tidx + 2],
                    row_words[4 * tidx + 3],
                )  # fmt: skip


@cute.kernel
def _latent_append_kernel(
    mQpe: cute.Tensor,
    mFusedQ: cute.Tensor,
    mCkv: cute.Tensor,
    mKpe: cute.Tensor,
    mPool: cute.Tensor,
    mPtIn: cute.Tensor,
    mKvLens: cute.Tensor,
    mPtOut: cute.Tensor,
    mCuQ: cute.Tensor,
    mCuKv: cute.Tensor,
    mCounter: cute.Tensor,
    atom_q: Optional[cute.CopyAtom],
    tma_q: Optional[cute.Tensor],
    atom_ckv: Optional[cute.CopyAtom],
    tma_ckv: Optional[cute.Tensor],
    atom_kpe: Optional[cute.CopyAtom],
    tma_kpe: Optional[cute.Tensor],
    atom_fq: Optional[cute.CopyAtom],
    tma_fq: Optional[cute.Tensor],
    atom_row: Optional[cute.CopyAtom],
    tma_row: Optional[cute.Tensor],
    num_tokens: cutlass.Int32,
    seq_len_q: cutlass.Int32,
    batch: cutlass.Int32,
    ctas_q: cutlass.Int32,
    ctas_kv: cutlass.Int32,
    ctas_pt: cutlass.Int32,
    max_blocks: cutlass.Int32,
    pt_in_stride: cutlass.Int32,
    page_offset: cutlass.Int32,
    q_tok_stride: cutlass.Int64,
    q_head_stride: cutlass.Int64,
    ckv_stride: cutlass.Int64,
    kpe_stride: cutlass.Int64,
    pool_row_stride: cutlass.Int64,
    num_heads: cutlass.Constexpr,
    latent: cutlass.Constexpr,
    rope: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    write_pt: cutlass.Constexpr,
    write_meta: cutlass.Constexpr,
    consumer: cutlass.Constexpr,
    producer: cutlass.Constexpr,
    tma_in: cutlass.Constexpr,
    tma_store: cutlass.Constexpr,
    spin_limit: cutlass.Constexpr,
    debug_checks: cutlass.Constexpr,
):
    if cutlass.const_expr(producer):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    rope_vecs: cutlass.Constexpr = rope // VEC
    latent_vecs: cutlass.Constexpr = latent // VEC
    row_vecs: cutlass.Constexpr = (latent + rope) // VEC
    q_row: cutlass.Constexpr = latent + rope

    qpe = cutlass.make_array_view(mQpe)
    fused_q = cutlass.make_array_view(mFusedQ)
    ckv = cutlass.make_array_view(mCkv)
    kpe = cutlass.make_array_view(mKpe)
    pool = cutlass.make_array_view(mPool)

    if cutlass.const_expr(tma_in):
        if bidx < ctas_q:
            _append_tma(
                mQpe, mFusedQ, mCkv, mKpe, mPool, mPtIn, mKvLens, atom_q, tma_q, atom_ckv, tma_ckv, atom_kpe,
                tma_kpe, atom_fq, tma_fq, atom_row, tma_row, seq_len_q, pt_in_stride, page_offset,
                pool_row_stride, num_heads, latent, rope, page_size, tma_store, spin_limit, debug_checks,
            )  # fmt: skip
        else:
            if cutlass.const_expr(write_meta):
                _write_meta(mKvLens, mCuQ, mCuKv, mCounter, batch, seq_len_q, num_heads)
    else:
        if bidx < ctas_q:
            gid = bidx * cutlass.Int32(THREADS) + tidx
            if gid < num_tokens * cutlass.Int32(num_heads * rope_vecs):
                row = gid // cutlass.Int32(rope_vecs)
                v = gid - row * cutlass.Int32(rope_vecs)
                t = row // cutlass.Int32(num_heads)
                h = row - t * cutlass.Int32(num_heads)
                src = (
                    cutlass.Int64(t) * q_tok_stride
                    + cutlass.Int64(h) * q_head_stride
                    + cutlass.Int64(v * cutlass.Int32(VEC))
                )
                dst = (
                    cutlass.Int64(row) * cutlass.Int64(q_row)
                    + cutlass.Int64(latent)
                    + cutlass.Int64(v * cutlass.Int32(VEC))
                )
                fused_q.store(
                    qpe.load(src, VEC, alignment=16), idx=dst, vector_size=VEC, alignment=16
                )
        elif bidx < ctas_q + ctas_kv:
            gid = (bidx - ctas_q) * cutlass.Int32(THREADS) + tidx
            if gid < num_tokens * cutlass.Int32(row_vecs):
                t = gid // cutlass.Int32(row_vecs)
                v = gid - t * cutlass.Int32(row_vecs)
                b = t // seq_len_q
                pos = cutlass.Int32(mKvLens[b]) - seq_len_q + (t - b * seq_len_q)
                if pos >= cutlass.Int32(0):
                    page = (
                        cutlass.Int32(mPtIn[b * pt_in_stride + pos // cutlass.Int32(page_size)])
                        + page_offset
                    )
                    if cutlass.const_expr(debug_checks):
                        _check_pool_row(
                            page * cutlass.Int32(page_size) + pos % cutlass.Int32(page_size), mPool
                        )
                    dst = (
                        cutlass.Int64(page) * cutlass.Int64(page_size)
                        + cutlass.Int64(pos % cutlass.Int32(page_size))
                    ) * pool_row_stride + cutlass.Int64(v * cutlass.Int32(VEC))
                    if v < cutlass.Int32(latent_vecs):
                        pool.store(
                            ckv.load(
                                cutlass.Int64(t) * ckv_stride
                                + cutlass.Int64(v * cutlass.Int32(VEC)),
                                VEC,
                                alignment=16,
                            ),
                            idx=dst,
                            vector_size=VEC,
                            alignment=16,
                        )
                    else:
                        pool.store(
                            kpe.load(
                                cutlass.Int64(t) * kpe_stride
                                + cutlass.Int64(
                                    (v - cutlass.Int32(latent_vecs)) * cutlass.Int32(VEC)
                                ),
                                VEC,
                                alignment=16,
                            ),
                            idx=dst,
                            vector_size=VEC,
                            alignment=16,
                        )
        elif bidx < ctas_q + ctas_kv + ctas_pt:
            if cutlass.const_expr(write_pt):
                _write_page_table(
                    mPtIn, mPtOut, batch, ctas_q + ctas_kv, max_blocks, pt_in_stride, page_offset
                )
        else:
            if cutlass.const_expr(write_meta):
                _write_meta(mKvLens, mCuQ, mCuKv, mCounter, batch, seq_len_q, num_heads)


@cute.jit
def _latent_append_host(
    q_pe_ptr: cute.Pointer,
    fused_q_ptr: cute.Pointer,
    ckv_ptr: cute.Pointer,
    kpe_ptr: cute.Pointer,
    pool_ptr: cute.Pointer,
    pt_in_ptr: cute.Pointer,
    kv_lens_ptr: cute.Pointer,
    pt_out_ptr: cute.Pointer,
    cu_q_ptr: cute.Pointer,
    cu_kv_ptr: cute.Pointer,
    counter_ptr: cute.Pointer,
    stream: cuda.CUstream,
    num_tokens: cutlass.Int32,
    seq_len_q: cutlass.Int32,
    batch: cutlass.Int32,
    ctas_q: cutlass.Int32,
    ctas_kv: cutlass.Int32,
    ctas_pt: cutlass.Int32,
    n_meta: cutlass.Int32,
    max_blocks: cutlass.Int32,
    pt_in_stride: cutlass.Int32,
    page_offset: cutlass.Int32,
    pool_rows: cutlass.Int32,
    q_tok_stride: cutlass.Int64,
    q_head_stride: cutlass.Int64,
    ckv_stride: cutlass.Int64,
    kpe_stride: cutlass.Int64,
    pool_row_stride: cutlass.Int64,
    num_heads: cutlass.Constexpr,
    latent: cutlass.Constexpr,
    rope: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    write_pt: cutlass.Constexpr,
    write_meta: cutlass.Constexpr,
    consumer: cutlass.Constexpr,
    producer: cutlass.Constexpr,
    tma_in: cutlass.Constexpr,
    tma_store: cutlass.Constexpr,
    spin_limit: cutlass.Constexpr,
    debug_checks: cutlass.Constexpr,
):
    mQpe = cute.make_tensor(
        q_pe_ptr,
        cute.make_layout((num_tokens, num_heads, rope), stride=(q_tok_stride, q_head_stride, 1)),
    )
    mFusedQ = cute.make_tensor(
        fused_q_ptr,
        cute.make_layout(
            (num_tokens, num_heads, latent + rope),
            stride=(num_heads * (latent + rope), latent + rope, 1),
        ),
    )
    mCkv = cute.make_tensor(ckv_ptr, cute.make_layout((num_tokens, latent), stride=(ckv_stride, 1)))
    mKpe = cute.make_tensor(kpe_ptr, cute.make_layout((num_tokens, rope), stride=(kpe_stride, 1)))
    mPool = cute.make_tensor(
        pool_ptr, cute.make_layout((pool_rows, latent + rope), stride=(pool_row_stride, 1))
    )
    mPtIn = cute.make_tensor(pt_in_ptr, cute.make_layout((batch * pt_in_stride,), stride=(1,)))
    mKvLens = cute.make_tensor(kv_lens_ptr, cute.make_layout((batch,), stride=(1,)))
    mPtOut = cute.make_tensor(pt_out_ptr, cute.make_layout((batch * max_blocks,), stride=(1,)))
    mCuQ = cute.make_tensor(cu_q_ptr, cute.make_layout((batch + 1,), stride=(1,)))
    mCuKv = cute.make_tensor(cu_kv_ptr, cute.make_layout((batch + 1,), stride=(1,)))
    mCounter = cute.make_tensor(counter_ptr, cute.make_layout((1,), stride=(1,)))
    atoms = [None] * 10
    smem = 0
    if cutlass.const_expr(tma_in):
        q_layout = cute.make_layout(
            (1, num_heads, rope, 1), stride=(num_heads * rope, rope, 1, num_heads * rope)
        )
        atoms[0], atoms[1] = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mQpe, q_layout, (1, num_heads, rope)
        )
        atoms[2], atoms[3] = tma.make_row_tile_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mCkv, 1, latent
        )
        atoms[4], atoms[5] = tma.make_row_tile_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mKpe, 1, rope
        )
        if cutlass.const_expr(tma_store):
            mFq = cute.make_tensor(
                fused_q_ptr + latent,
                cute.make_layout(
                    (num_tokens, num_heads, rope),
                    stride=(num_heads * (latent + rope), latent + rope, 1),
                ),
            )
            atoms[6], atoms[7] = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mFq, q_layout, (1, num_heads, rope)
            )
            atoms[8], atoms[9] = tma.make_row_tile_atom(
                cpasync.CopyBulkTensorTileS2GOp(), mPool, 1, latent + rope
            )
        smem = (num_heads * rope + latent + rope) * 2 + 16 + 3 * tma.SMEM_ALIGN
    _latent_append_kernel(
        mQpe,
        mFusedQ,
        mCkv,
        mKpe,
        mPool,
        mPtIn,
        mKvLens,
        mPtOut,
        mCuQ,
        mCuKv,
        mCounter,
        *atoms,
        num_tokens,
        seq_len_q,
        batch,
        ctas_q,
        ctas_kv,
        ctas_pt,
        max_blocks,
        pt_in_stride,
        page_offset,
        q_tok_stride,
        q_head_stride,
        ckv_stride,
        kpe_stride,
        pool_row_stride,
        num_heads,
        latent,
        rope,
        page_size,
        write_pt,
        write_meta,
        consumer,
        producer,
        tma_in,
        tma_store,
        spin_limit,
        debug_checks,
    ).launch(
        grid=(ctas_q + ctas_kv + ctas_pt + n_meta, 1, 1),
        block=(THREADS, 1, 1),
        smem=smem,
        stream=stream,
        use_pdl=consumer or producer,
    )


_COMPILED: dict[tuple, Callable] = {}


def _ptr(dtype, address: int, align: int) -> cute.Pointer:
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def _ptrs(addrs):
    bf16, i32 = cutlass.BFloat16, cutlass.Int32
    kinds = (bf16, bf16, bf16, bf16, bf16, i32, i32, i32, i32, i32, i32)
    aligns = (16, 16, 16, 16, 16, 4, 4, 4, 4, 4, 4)
    return [_ptr(k, a, al) for k, a, al in zip(kinds, addrs, aligns)]


def _compiled(key: tuple, addrs, stream) -> Callable:
    fn = _COMPILED.get(key)
    if fn is None:
        (num_heads, latent, rope, page_size, write_pt, write_meta, consumer, producer, tma_in, tma_store,
         spin_limit, debug_checks) = key  # fmt: skip
        one32, eight64 = cutlass.Int32(1), cutlass.Int64(8)
        with BaseDSL.enable_pyir():
            fn = cute.compile(
                _latent_append_host,
                *_ptrs(addrs),
                stream,
                *([one32] * 11),
                *([eight64] * 5),
                num_heads,
                latent,
                rope,
                page_size,
                write_pt,
                write_meta,
                consumer,
                producer,
                tma_in,
                tma_store,
                spin_limit,
                debug_checks,
            )
        _COMPILED[key] = fn
    return fn


def kv_pool_geometry(kv_pool: torch.Tensor) -> tuple[int, int, int, int, bool]:
    """(base address, total rows, row stride in elements, layer_in_pool, interleaved) of the paged latent pool.

    ``kv_pool`` is ``kv_cache_manager.get_buffers(layer_idx)``, ``[pages, 1, page_size, 1, dim]``.
    Mirrors ``CuteDslMlaFmha._run_mla_decode``: a V1 per-layer view over an interleaved pool is
    addressed as the packed combined-slot pool with this layer's slot added to every page index.
    """
    if (
        kv_pool.dim() != 5
        or kv_pool.shape[1] != 1
        or kv_pool.shape[3] != 1
        or kv_pool.stride(-1) != 1
    ):
        raise ValueError(
            f"expected a [pages, 1, page_size, 1, dim] pool, got {tuple(kv_pool.shape)}"
        )
    packed = 1
    for size in kv_pool.shape[1:]:
        packed *= size
    block_stride = kv_pool.stride(0)
    layers_in_pool = block_stride // packed if packed else 1
    if layers_in_pool > 1 and block_stride == layers_in_pool * packed:
        layer_in_pool = kv_pool.storage_offset() // packed
        base = kv_pool.data_ptr() - kv_pool.storage_offset() * kv_pool.element_size()
        pages = kv_pool.shape[0] * layers_in_pool
        page_stride = packed
    else:
        layers_in_pool = 1
        layer_in_pool = 0
        base = kv_pool.data_ptr()
        pages = kv_pool.shape[0]
        page_stride = block_stride
    page_size = kv_pool.shape[2]
    row_stride = kv_pool.stride(2)
    if page_stride != page_size * row_stride:
        raise ValueError(
            f"pool page stride {page_stride} != page_size {page_size} * row stride {row_stride}"
        )
    return base, pages * page_size, row_stride, layer_in_pool, layers_in_pool > 1


def mla_latent_append(
    q_pe: torch.Tensor,
    compressed_kv: torch.Tensor,
    k_pe: torch.Tensor,
    fused_q: torch.Tensor,
    kv_pool: torch.Tensor,
    page_table_rows: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    page_table_out: Optional[torch.Tensor] = None,
    cu_q_seqlens: Optional[torch.Tensor] = None,
    cu_kv_seqlens: Optional[torch.Tensor] = None,
    fmha_scheduler_counter: Optional[torch.Tensor] = None,
    fgs_consumer: bool = False,
    fgs_producer: bool = False,
    fgs_spin_limit: int = 0,
    fgs_store: str = "thread",
) -> Optional[torch.Tensor]:
    """Append this step's latent rows to the paged cache and copy q_pe into fused_q.

    q_pe [T, H, rope] (strided view, unit last stride), compressed_kv [T, latent] (normalized),
    k_pe [T, rope], fused_q [T, H, latent + rope] contiguous, all bf16.
    kv_pool: this layer's ``get_buffers`` view. page_table_rows: ``block_offsets[pool, gen rows, 0, :]``
    [B, max_blocks] int32. kv_lens: int32 [B], KV length including this step's tokens.
    page_table_out: [max_blocks, B] int32 with strides (1, max_blocks); when the pool is
    interleaved it receives page_table_rows^T + layer_in_pool (the decode kernel's page table).
    cu_q_seqlens / cu_kv_seqlens ([>= B + 1] int32) and fmha_scheduler_counter ([1] 32-bit) are
    written only when all three are given (the trtllm-gen decode reads them, the CuTe one does not).

    Returns the page table the CuTe MLA decode kernel consumes ([max_blocks, B]), or None in the FGS modes
    (``fgs_consumer`` / ``fgs_producer``, see the module docstring), which never write it: the caller provides it
    before the step (``mla_decode_page_table``). ``fgs_spin_limit`` > 0 traps after that many TMA re-issues
    (diagnostic). ``fgs_store``: module docstring.
    """
    if fgs_store not in STORES:
        raise ValueError(f"fgs_store {fgs_store!r}")
    if fgs_producer and not fgs_consumer:
        raise ValueError("mla_latent_append: fgs_producer is built with fgs_consumer")
    tma_in = fgs_consumer
    tma_store = fgs_store == "tma"
    if tma_store and not tma_in:
        raise ValueError("fgs_store='tma' needs fgs_consumer")
    fgs = fgs_consumer or fgs_producer
    num_tokens, num_heads, rope = q_pe.shape
    latent = compressed_kv.shape[-1]
    batch, max_blocks = page_table_rows.shape
    if num_tokens == 0 or batch == 0:
        return None if fgs else page_table_rows.transpose(0, 1)
    if num_tokens % batch:
        raise ValueError("every request must contribute the same number of query tokens")
    seq_len_q = num_tokens // batch
    for name, t in (
        ("q_pe", q_pe),
        ("compressed_kv", compressed_kv),
        ("k_pe", k_pe),
        ("fused_q", fused_q),
    ):
        if t.dtype != torch.bfloat16 or t.stride(-1) != 1 or t.data_ptr() % 16:
            raise ValueError(f"{name} must be bf16, unit last stride, 16B aligned")
    if not fused_q.is_contiguous() or tuple(fused_q.shape) != (
        num_tokens,
        num_heads,
        latent + rope,
    ):
        raise ValueError("fused_q must be a contiguous [T, H, latent + rope] tensor")
    strides = (q_pe.stride(0), q_pe.stride(1), compressed_kv.stride(0), k_pe.stride(0))
    if any(s % VEC for s in strides) or latent % VEC or rope % VEC:
        raise ValueError("row strides and widths must be multiples of 8 elements")
    if tma_in and (
        num_heads > 256 or rope > 256 or latent % 64 or rope % 64 or (latent + rope) % 64
    ):
        raise ValueError("the TMA append needs H, rope <= 256 and latent / rope multiples of 64")
    if tma_in and (num_heads * rope // VEC) % THREADS:
        raise ValueError(
            f"the TMA append stores H * rope / {VEC} q_pe chunks with {THREADS} threads per pass"
        )
    if page_table_rows.dtype != torch.int32 or page_table_rows.stride(1) != 1:
        raise ValueError("page_table_rows must be int32 with unit last stride")
    if kv_lens.dtype != torch.int32 or not kv_lens.is_contiguous() or kv_lens.numel() < batch:
        raise ValueError("kv_lens must be a contiguous int32 [B] tensor")

    base, pool_rows, row_stride, layer_in_pool, interleaved = kv_pool_geometry(kv_pool)
    page_size = kv_pool.shape[2]
    if (
        kv_pool.dtype != torch.bfloat16
        or base % 16
        or row_stride % VEC
        or kv_pool.shape[-1] < latent + rope
    ):
        raise ValueError(
            "kv_pool must be a bf16, 16B-aligned pool with rows of at least latent + rope"
        )

    write_pt = interleaved and not fgs
    if fgs:
        result = None
    elif write_pt:
        if page_table_out is None:
            page_table_out = torch.empty_strided(
                (max_blocks, batch), (1, max_blocks), dtype=torch.int32, device=q_pe.device
            )
        elif page_table_out.dtype != torch.int32 or page_table_out.stride() != (1, max_blocks):
            raise ValueError(
                "page_table_out must be int32 [max_blocks, B] with strides (1, max_blocks)"
            )
        result = page_table_out
    else:
        result = page_table_rows.transpose(0, 1)
    write_meta = (
        cu_q_seqlens is not None
        and cu_kv_seqlens is not None
        and fmha_scheduler_counter is not None
    )
    if write_meta and (cu_q_seqlens.numel() < batch + 1 or cu_kv_seqlens.numel() < batch + 1):
        raise ValueError("cu_q_seqlens / cu_kv_seqlens need batch + 1 entries")

    if tma_in:
        ctas_q, ctas_kv = num_tokens, 0
    else:
        ctas_q = -(-num_tokens * num_heads * (rope // VEC) // THREADS)
        ctas_kv = -(-num_tokens * ((latent + rope) // VEC) // THREADS)
    ctas_pt = -(-batch * max_blocks // THREADS) if write_pt else 0
    n_meta = 1 if write_meta else 0
    dummy = kv_lens.data_ptr()
    addrs = (
        q_pe.data_ptr(),
        fused_q.data_ptr(),
        compressed_kv.data_ptr(),
        k_pe.data_ptr(),
        base,
        page_table_rows.data_ptr(),
        kv_lens.data_ptr(),
        page_table_out.data_ptr() if write_pt else dummy,
        cu_q_seqlens.data_ptr() if write_meta else dummy,
        cu_kv_seqlens.data_ptr() if write_meta else dummy,
        fmha_scheduler_counter.data_ptr() if write_meta else dummy,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    spin_limit = fgs_spin_limit if fgs_consumer else 0
    debug_checks = os.environ.get(DEBUG_CHECKS_ENV, "0") == "1"
    key = (num_heads, latent, rope, page_size, write_pt, write_meta, fgs_consumer, fgs_producer, tma_in, tma_store,
           spin_limit, debug_checks)  # fmt: skip
    fn = _compiled(key, addrs, stream)
    i32, i64 = cutlass.Int32, cutlass.Int64
    fn(
        *_ptrs(addrs),
        stream,
        i32(num_tokens),
        i32(seq_len_q),
        i32(batch),
        i32(ctas_q),
        i32(ctas_kv),
        i32(ctas_pt),
        i32(n_meta),
        i32(max_blocks),
        i32(page_table_rows.stride(0)),
        i32(layer_in_pool),
        i32(pool_rows),
        i64(q_pe.stride(0)),
        i64(q_pe.stride(1)),
        i64(compressed_kv.stride(0)),
        i64(k_pe.stride(0)),
        i64(row_stride),
    )
    return result


def mla_decode_page_table(
    kv_pool: torch.Tensor,
    page_table_rows: torch.Tensor,
    page_table_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The decode kernel's page table ([max_blocks, B], strides (1, max_blocks)) for this layer's pool view:
    page_table_rows^T + layer_in_pool for an interleaved pool, the transposed view otherwise.

    What ``mla_latent_append`` writes in its default mode; the FGS modes need it before the step.
    """
    batch, max_blocks = page_table_rows.shape
    base, _, _, layer_in_pool, interleaved = kv_pool_geometry(kv_pool)
    if not interleaved or batch == 0:
        return page_table_rows.transpose(0, 1)
    if page_table_rows.dtype != torch.int32 or page_table_rows.stride(1) != 1:
        raise ValueError("page_table_rows must be int32 with unit last stride")
    if page_table_out is None:
        page_table_out = torch.empty_strided(
            (max_blocks, batch), (1, max_blocks), dtype=torch.int32, device=page_table_rows.device
        )
    elif page_table_out.dtype != torch.int32 or page_table_out.stride() != (1, max_blocks):
        raise ValueError(
            "page_table_out must be int32 [max_blocks, B] with strides (1, max_blocks)"
        )
    pt = page_table_rows.data_ptr()
    addrs = (base, base, base, base, base, pt, pt, page_table_out.data_ptr(), pt, pt, pt)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (1, 8, 8, kv_pool.shape[2], True, False, False, False, False, False, 0, False)
    fn = _compiled(key, addrs, stream)
    i32, i64 = cutlass.Int32, cutlass.Int64
    fn(
        *_ptrs(addrs),
        stream,
        i32(0),
        i32(1),
        i32(batch),
        i32(0),
        i32(0),
        i32(-(-batch * max_blocks // THREADS)),
        i32(0),
        i32(max_blocks),
        i32(page_table_rows.stride(0)),
        i32(layer_in_pool),
        i32(1),
        *([i64(8)] * 5),
    )
    return page_table_out


_latent_append_kernel.set_name_prefix(
    "K3MlaLatentAppend", remove_cutlass_symbol=True, keep_mangled_name=False
)
