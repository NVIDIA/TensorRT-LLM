# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVLink-5 symmetric-memory collectives for TP4 Sparse MLA and DSA Indexer.

Single-launch persistent-grid (<= 128 CTAs) CuTe DSL collectives with 3-slot
device-side ping-pong and NVSwitch hardware multicast (`multimem.st.v4`) built
on PyTorch symmetric memory (`torch.distributed._symmetric_memory`):

- `allgather_u32`: gathers `[rows // 4, K]` int32 shards (e.g. DSA top-2048
  indices for TP4 seq-split decode and q-split prefill) into `[rows, K]`.
- `a2a_q_to_64h`: fused All-to-All + head-concat transpose `[rows, 16, 576]`
  bf16 -> `[rows // 4, 64, 576]` bf16 for native 64-head Sparse MLA.
- `a2a_o_from_64h`: fused All-to-All + head-split transpose `[rows // 4, 64, 512]`
  bf16 -> `[rows, 16, 512]` bf16 back to TP4 head-sharded layout.

All three collectives advance a device-side epoch counter inside a 3-slot
ping-pong symmetric buffer and copy remote slices into caller-owned (or fixed
scratch) destination buffers, guaranteeing race-free execution across arbitrary
back-to-back collective sequences and unlimited CUDA Graph replays.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op
from cutlass.experimental import primitives as prims

from ._lamport import ensure_process_group
from ._lamport_topology import check_lamport_topology

_WORLD = 4
_PING_PONG = 3
_MAX_CTAS = 128
_THREADS = 256
_STATE_LEN = 8  # [epoch, cta_done_0, cta_done_1, cta_done_2, ...]

# Load-time toggle for single-launch NVLink-5 symmetric-memory attention collectives.
# Why it exists: replaces NCCL allgather/A2A on SM103 TP4 co-sharded indexer and 64-head MLA.
# Default on ("1"): builds symmetric workspace when world==4 and intra-node NVLink matches.
# When to change: set TRTLLM_ML4_SYMM_ATTN_COMM=0 to fall back to standard TP collectives.
_SYMM_ATTN_COMM = os.environ.get("TRTLLM_ML4_SYMM_ATTN_COMM", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
    "",
)


@_dsl_user_op
def _ld_v4_u32(addr, *, loc=None, ip=None):
    """128-bit vectorized global load `ld.global.v4.u32` returning 4 Int32 words."""
    i32_ty = _T.i32()
    res_ty = _ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    st = _llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    w0 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [0], loc=loc, ip=ip))
    w1 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [1], loc=loc, ip=ip))
    w2 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [2], loc=loc, ip=ip))
    w3 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [3], loc=loc, ip=ip))
    return w0, w1, w2, w3


@_dsl_user_op
def _st_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    """128-bit vectorized global store `st.global.v4.u32`."""
    _llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@_dsl_user_op
def _multimem_st_v4_u32(mc_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    """NVSwitch hardware multicast 128-bit store `multimem.st.weak.global.v4.f32`."""
    _llvm.inline_asm(
        None,
        [
            mc_addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@_dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    """System-scope acquire-release memory fence `fence.acq_rel.sys;`."""
    _llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@_dsl_user_op
def _ld_cg_v4_u32(addr, *, loc=None, ip=None):
    """128-bit L2-only global load `ld.global.cg.v4.b32` for cross-GPU peer writes."""
    i32_ty = _T.i32()
    res_ty = _ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    st = _llvm.inline_asm(
        res_ty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    w0 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [0], loc=loc, ip=ip))
    w1 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [1], loc=loc, ip=ip))
    w2 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [2], loc=loc, ip=ip))
    w3 = cutlass.Int32(_llvm.extractvalue(i32_ty, st, [3], loc=loc, ip=ip))
    return w0, w1, w2, w3


@cute.jit
def _tensor_addr(t: cute.Tensor) -> cutlass.Int64:
    """Return 64-bit byte base address of a CuTe tensor."""
    return cutlass.Int64(t.iterator.toint())


@cute.jit
def _enter_epoch_slot(state: cute.Tensor):
    """Read current device epoch (1-based) and 3-slot ping-pong index."""
    epoch = cute.arch.load(state.iterator.llvm_ptr, cutlass.Int32, sem="acquire", scope="gpu")
    slot = (epoch - cutlass.Int32(1)) % cutlass.Int32(_PING_PONG)
    return epoch, slot


@cute.jit
def _sys_barrier_4gpu(
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    epoch: cutlass.Int32,
    slot: cutlass.Int32,
    grid_x: cutlass.Int32,
    tidx: cutlass.Int32,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
):
    """Release local NVLink-5 stores, arrive across local CTAs, signal 3 remote peers
    from the last CTA, and spin-acquire all 3 remote peers on every CTA's thread 0."""
    cute.arch.barrier()
    if tidx == cutlass.Int32(0):
        _fence_acq_rel_sys()
        done_ptr = (state.iterator + cutlass.Int64(1) + cutlass.Int64(slot)).llvm_ptr
        prev = prims.atomicrmw(
            prims.AtomicOp.ADD,
            done_ptr,
            cutlass.Int32(1),
            mem_order=prims.MemOrder.ACQ_REL,
            syncscope=prims.MemScope.GPU,
        )
        if prev == grid_x - cutlass.Int32(1):
            cute.arch.store(done_ptr, cutlass.Int32(0), sem="release", scope="gpu")
            cute.arch.store(
                state.iterator.llvm_ptr, epoch + cutlass.Int32(1), sem="release", scope="gpu"
            )
            flag_off = cutlass.Int64(slot) * cutlass.Int64(4) + cutlass.Int64(LOCAL_RANK)
            for p in cutlass.range_constexpr(3):
                peer = PEER_ORDER[p]
                pflag_ptr = (peer_flags[peer].iterator + flag_off).llvm_ptr
                cute.arch.store(pflag_ptr, epoch, sem="release", scope="sys")

        for p in cutlass.range_constexpr(3):
            peer = PEER_ORDER[p]
            my_flag_ptr = (
                peer_flags[LOCAL_RANK].iterator
                + cutlass.Int64(slot) * cutlass.Int64(4)
                + cutlass.Int64(peer)
            ).llvm_ptr
            got = cute.arch.load(my_flag_ptr, cutlass.Int32, sem="acquire", scope="sys")
            while got < epoch:
                got = cute.arch.load(my_flag_ptr, cutlass.Int32, sem="acquire", scope="sys")
    cute.arch.barrier()


@cute.kernel
def _symm_allgather_u32_kernel(
    src: cute.Tensor,
    out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    mc_base: cutlass.Int64,
    slot_bytes: cutlass.Int64,
    chunk_vecs: cutlass.Int32,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    USE_MC: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    epoch, slot = _enter_epoch_slot(state)

    src_base = _tensor_addr(src)
    out_base = _tensor_addr(out)
    slot_byte_off = cutlass.Int64(slot) * slot_bytes
    chunk_bytes = cutlass.Int64(chunk_vecs) * cutlass.Int64(16)
    rank_byte_off = cutlass.Int64(LOCAL_RANK) * chunk_bytes

    total_threads = grid_x * cutlass.Int32(_THREADS)
    gid = bidx * cutlass.Int32(_THREADS) + tidx

    v = gid
    while v < chunk_vecs:
        boff = cutlass.Int64(v) * cutlass.Int64(16)
        w0, w1, w2, w3 = _ld_v4_u32(src_base + boff)
        if USE_MC:
            _multimem_st_v4_u32(mc_base + slot_byte_off + rank_byte_off + boff, w0, w1, w2, w3)
        else:
            for p in cutlass.range_constexpr(3):
                peer = PEER_ORDER[p]
                pbase = _tensor_addr(peer_bufs[peer])
                _st_v4_u32(pbase + slot_byte_off + rank_byte_off + boff, w0, w1, w2, w3)
        _st_v4_u32(out_base + rank_byte_off + boff, w0, w1, w2, w3)
        v = v + total_threads

    _sys_barrier_4gpu(peer_flags, state, epoch, slot, grid_x, tidx, LOCAL_RANK, PEER_ORDER)

    my_base = _tensor_addr(peer_bufs[LOCAL_RANK]) + slot_byte_off
    for p in cutlass.range_constexpr(3):
        peer = PEER_ORDER[p]
        poff = cutlass.Int64(peer) * chunk_bytes
        v = gid
        while v < chunk_vecs:
            boff = cutlass.Int64(v) * cutlass.Int64(16)
            w0, w1, w2, w3 = _ld_cg_v4_u32(my_base + poff + boff)
            _st_v4_u32(out_base + poff + boff, w0, w1, w2, w3)
            v = v + total_threads


@cute.jit
def _symm_allgather_u32_launch(
    src: cute.Tensor,
    out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    mc_base: cutlass.Int64,
    slot_bytes: cutlass.Int64,
    stream: cuda.CUstream,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    USE_MC: cutlass.Constexpr[bool],
) -> None:
    chunk_vecs = cutlass.Int32(src.shape[0]) // cutlass.Int32(4)
    grid_x = (chunk_vecs + cutlass.Int32(_THREADS - 1)) // cutlass.Int32(_THREADS)
    if grid_x > cutlass.Int32(_MAX_CTAS):
        grid_x = cutlass.Int32(_MAX_CTAS)
    if grid_x < cutlass.Int32(1):
        grid_x = cutlass.Int32(1)
    _symm_allgather_u32_kernel(
        src,
        out,
        peer_bufs,
        peer_flags,
        state,
        mc_base,
        slot_bytes,
        chunk_vecs,
        LOCAL_RANK,
        PEER_ORDER,
        USE_MC,
    ).launch(grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@cute.kernel
def _symm_a2a_q_to_64h_kernel(
    q_in: cute.Tensor,
    q_out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    slot_bytes: cutlass.Int64,
    q_r: cutlass.Int32,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
):
    """Fused All-to-All + head-concat transpose: `[rows, 16, 576] -> [rows // 4, 64, 576]`."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    epoch, slot = _enter_epoch_slot(state)

    VECS_PER_SLICE = cutlass.Int32(1152)  # 16 * 576 * 2 / 16
    SLICE_BYTES = cutlass.Int64(18432)
    ROW64_BYTES = cutlass.Int64(73728)

    in_base = _tensor_addr(q_in)
    out_base = _tensor_addr(q_out)
    slot_off = cutlass.Int64(slot) * slot_bytes
    total_vecs = q_r * VECS_PER_SLICE
    total_threads = grid_x * cutlass.Int32(_THREADS)
    gid = bidx * cutlass.Int32(_THREADS) + tidx

    for p in cutlass.range_constexpr(3):
        peer = PEER_ORDER[p]
        p_dst_base = _tensor_addr(peer_bufs[peer]) + slot_off
        p_src_base = in_base + cutlass.Int64(peer) * cutlass.Int64(q_r) * SLICE_BYTES
        v = gid
        while v < total_vecs:
            row_i = v // VECS_PER_SLICE
            vec_j = v - row_i * VECS_PER_SLICE
            w0, w1, w2, w3 = _ld_v4_u32(
                p_src_base
                + cutlass.Int64(row_i) * SLICE_BYTES
                + cutlass.Int64(vec_j) * cutlass.Int64(16)
            )
            dst_off = (
                cutlass.Int64(row_i) * ROW64_BYTES
                + cutlass.Int64(LOCAL_RANK) * SLICE_BYTES
                + cutlass.Int64(vec_j) * cutlass.Int64(16)
            )
            _st_v4_u32(p_dst_base + dst_off, w0, w1, w2, w3)
            v = v + total_threads

    self_src_base = in_base + cutlass.Int64(LOCAL_RANK) * cutlass.Int64(q_r) * SLICE_BYTES
    v = gid
    while v < total_vecs:
        row_i = v // VECS_PER_SLICE
        vec_j = v - row_i * VECS_PER_SLICE
        w0, w1, w2, w3 = _ld_v4_u32(
            self_src_base
            + cutlass.Int64(row_i) * SLICE_BYTES
            + cutlass.Int64(vec_j) * cutlass.Int64(16)
        )
        dst_off = (
            cutlass.Int64(row_i) * ROW64_BYTES
            + cutlass.Int64(LOCAL_RANK) * SLICE_BYTES
            + cutlass.Int64(vec_j) * cutlass.Int64(16)
        )
        _st_v4_u32(out_base + dst_off, w0, w1, w2, w3)
        v = v + total_threads

    _sys_barrier_4gpu(peer_flags, state, epoch, slot, grid_x, tidx, LOCAL_RANK, PEER_ORDER)

    my_src = _tensor_addr(peer_bufs[LOCAL_RANK]) + slot_off
    for p in cutlass.range_constexpr(3):
        peer = PEER_ORDER[p]
        v = gid
        while v < total_vecs:
            row_i = v // VECS_PER_SLICE
            vec_j = v - row_i * VECS_PER_SLICE
            off = (
                cutlass.Int64(row_i) * ROW64_BYTES
                + cutlass.Int64(peer) * SLICE_BYTES
                + cutlass.Int64(vec_j) * cutlass.Int64(16)
            )
            w0, w1, w2, w3 = _ld_cg_v4_u32(my_src + off)
            _st_v4_u32(out_base + off, w0, w1, w2, w3)
            v = v + total_threads


@cute.jit
def _symm_a2a_q_to_64h_launch(
    q_in: cute.Tensor,
    q_out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    slot_bytes: cutlass.Int64,
    q_r: cutlass.Int32,
    stream: cuda.CUstream,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
) -> None:
    total_vecs = q_r * cutlass.Int32(1152)
    grid_x = (total_vecs + cutlass.Int32(_THREADS - 1)) // cutlass.Int32(_THREADS)
    if grid_x > cutlass.Int32(_MAX_CTAS):
        grid_x = cutlass.Int32(_MAX_CTAS)
    if grid_x < cutlass.Int32(1):
        grid_x = cutlass.Int32(1)
    _symm_a2a_q_to_64h_kernel(
        q_in,
        q_out,
        peer_bufs,
        peer_flags,
        state,
        slot_bytes,
        q_r,
        LOCAL_RANK,
        PEER_ORDER,
    ).launch(grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@cute.kernel
def _symm_a2a_o_from_64h_kernel(
    o_in: cute.Tensor,
    o_out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    slot_bytes: cutlass.Int64,
    q_r: cutlass.Int32,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
):
    """Fused All-to-All + head-split transpose: `[rows // 4, 64, 512] -> [rows, 16, 512]`."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    epoch, slot = _enter_epoch_slot(state)

    VECS_PER_SLICE = cutlass.Int32(1024)  # 16 * 512 * 2 / 16
    SLICE_BYTES = cutlass.Int64(16384)
    ROW64_BYTES = cutlass.Int64(65536)

    in_base = _tensor_addr(o_in)
    out_base = _tensor_addr(o_out)
    slot_off = cutlass.Int64(slot) * slot_bytes
    total_vecs = q_r * VECS_PER_SLICE
    total_threads = grid_x * cutlass.Int32(_THREADS)
    gid = bidx * cutlass.Int32(_THREADS) + tidx
    rank_chunk_off = cutlass.Int64(LOCAL_RANK) * cutlass.Int64(q_r) * SLICE_BYTES

    for p in cutlass.range_constexpr(3):
        peer = PEER_ORDER[p]
        p_dst_base = _tensor_addr(peer_bufs[peer]) + slot_off + rank_chunk_off
        v = gid
        while v < total_vecs:
            row_i = v // VECS_PER_SLICE
            vec_j = v - row_i * VECS_PER_SLICE
            src_off = (
                cutlass.Int64(row_i) * ROW64_BYTES
                + cutlass.Int64(peer) * SLICE_BYTES
                + cutlass.Int64(vec_j) * cutlass.Int64(16)
            )
            w0, w1, w2, w3 = _ld_v4_u32(in_base + src_off)
            dst_off = cutlass.Int64(row_i) * SLICE_BYTES + cutlass.Int64(vec_j) * cutlass.Int64(16)
            _st_v4_u32(p_dst_base + dst_off, w0, w1, w2, w3)
            v = v + total_threads

    self_dst_base = out_base + rank_chunk_off
    v = gid
    while v < total_vecs:
        row_i = v // VECS_PER_SLICE
        vec_j = v - row_i * VECS_PER_SLICE
        src_off = (
            cutlass.Int64(row_i) * ROW64_BYTES
            + cutlass.Int64(LOCAL_RANK) * SLICE_BYTES
            + cutlass.Int64(vec_j) * cutlass.Int64(16)
        )
        w0, w1, w2, w3 = _ld_v4_u32(in_base + src_off)
        dst_off = cutlass.Int64(row_i) * SLICE_BYTES + cutlass.Int64(vec_j) * cutlass.Int64(16)
        _st_v4_u32(self_dst_base + dst_off, w0, w1, w2, w3)
        v = v + total_threads

    _sys_barrier_4gpu(peer_flags, state, epoch, slot, grid_x, tidx, LOCAL_RANK, PEER_ORDER)

    my_src = _tensor_addr(peer_bufs[LOCAL_RANK]) + slot_off
    for p in cutlass.range_constexpr(3):
        peer = PEER_ORDER[p]
        poff = cutlass.Int64(peer) * cutlass.Int64(q_r) * SLICE_BYTES
        v = gid
        while v < total_vecs:
            boff = cutlass.Int64(v) * cutlass.Int64(16)
            w0, w1, w2, w3 = _ld_cg_v4_u32(my_src + poff + boff)
            _st_v4_u32(out_base + poff + boff, w0, w1, w2, w3)
            v = v + total_threads


@cute.jit
def _symm_a2a_o_from_64h_launch(
    o_in: cute.Tensor,
    o_out: cute.Tensor,
    peer_bufs: list[cute.Tensor],
    peer_flags: list[cute.Tensor],
    state: cute.Tensor,
    slot_bytes: cutlass.Int64,
    q_r: cutlass.Int32,
    stream: cuda.CUstream,
    LOCAL_RANK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
) -> None:
    total_vecs = q_r * cutlass.Int32(1024)
    grid_x = (total_vecs + cutlass.Int32(_THREADS - 1)) // cutlass.Int32(_THREADS)
    if grid_x > cutlass.Int32(_MAX_CTAS):
        grid_x = cutlass.Int32(_MAX_CTAS)
    if grid_x < cutlass.Int32(1):
        grid_x = cutlass.Int32(1)
    _symm_a2a_o_from_64h_kernel(
        o_in,
        o_out,
        peer_bufs,
        peer_flags,
        state,
        slot_bytes,
        q_r,
        LOCAL_RANK,
        PEER_ORDER,
    ).launch(grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@dataclass
class SymmAttnCommWorkspace:
    """Reusable NVLink-5 symmetric-memory collective workspace for TP4 attention."""

    rank: int
    world: int
    max_rows: int
    slot_bytes: int
    _symm_buf: torch.Tensor
    _symm_flags: torch.Tensor
    _hdl_buf: object
    _hdl_flags: object
    _peer_bufs: list[torch.Tensor]
    _peer_flags: list[torch.Tensor]
    _state: torch.Tensor
    _mc_base: int
    _ag_fn: object
    _a2a_q_fn: object
    _a2a_o_fn: object
    _q64_scratch: torch.Tensor
    _o16_scratch: torch.Tensor

    def _stream(self) -> cuda.CUstream:
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def can_fit_rows(self, total_rows: int) -> bool:
        return total_rows > 0 and total_rows <= self.max_rows and (total_rows % self.world) == 0

    def allgather_u32(self, src_shard: torch.Tensor, dst_full: torch.Tensor) -> torch.Tensor:
        """All-gather contiguous int32 `[rows // 4, K]` into `[rows, K]`."""
        if not src_shard.is_contiguous():
            src_shard = src_shard.contiguous()
        assert dst_full.is_contiguous(), "allgather_u32 dst_full must be contiguous"
        src_flat = src_shard.view(torch.int32).reshape(-1)
        out_flat = dst_full.view(torch.int32).reshape(-1)
        chunk_u32 = src_flat.numel()
        assert chunk_u32 % 4 == 0 and chunk_u32 * 4 * self.world <= self.slot_bytes
        self._ag_fn(
            src_flat,
            out_flat,
            self._peer_bufs,
            self._peer_flags,
            self._state,
            self._mc_base,
            self.slot_bytes,
            self._stream(),
        )
        return dst_full

    def a2a_q_to_64h(
        self, q_16h: torch.Tensor, dst_64h: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """All-to-all `[rows, 16, 576]` bf16 -> `[rows // 4, 64, 576]` bf16."""
        rows, nh, d = q_16h.shape
        assert nh == 16 and d == 576 and rows % self.world == 0 and rows <= self.max_rows
        assert q_16h.dtype == torch.bfloat16
        if not q_16h.is_contiguous():
            q_16h = q_16h.contiguous()
        q_r = rows // self.world
        out = dst_64h if dst_64h is not None else self._q64_scratch[:q_r]
        assert out.is_contiguous(), "a2a_q_to_64h dst_64h must be contiguous"
        self._a2a_q_fn(
            q_16h.view(torch.int32).reshape(-1),
            out.view(torch.int32).reshape(-1),
            self._peer_bufs,
            self._peer_flags,
            self._state,
            self.slot_bytes,
            q_r,
            self._stream(),
        )
        return out

    def a2a_o_from_64h(
        self, o_64h: torch.Tensor, dst_16h: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """All-to-all `[rows // 4, 64, 512]` bf16 -> `[rows, 16, 512]` bf16."""
        q_r, nh, d = o_64h.shape
        rows = q_r * self.world
        assert nh == 64 and d == 512 and rows <= self.max_rows
        assert o_64h.dtype == torch.bfloat16
        if not o_64h.is_contiguous():
            o_64h = o_64h.contiguous()
        out = dst_16h if dst_16h is not None else self._o16_scratch[:rows]
        assert out.is_contiguous(), "a2a_o_from_64h dst_16h must be contiguous"
        self._a2a_o_fn(
            o_64h.view(torch.int32).reshape(-1),
            out.view(torch.int32).reshape(-1),
            self._peer_bufs,
            self._peer_flags,
            self._state,
            self.slot_bytes,
            q_r,
            self._stream(),
        )
        return out


def build_symm_attn_comm_workspace(
    rank: int,
    world: int = _WORLD,
    max_rows: int = 8192,
) -> Optional[SymmAttnCommWorkspace]:
    """Build and compile the TP4 symmetric-memory attention collective workspace.

    Returns `None` if disabled via `TRTLLM_ML4_SYMM_ATTN_COMM=0`, if `world != 4`,
    or if PyTorch symmetric memory cannot be initialized on the current group.
    """
    if not _SYMM_ATTN_COMM or world != _WORLD or torch.cuda.get_device_capability() != (10, 3):
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        import torch.distributed._symmetric_memory as symm_mem

        ensure_process_group(rank, world)
        pg = dist.group.WORLD
        gname = getattr(pg, "group_name", pg)
        probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
        check_lamport_topology(probe, world)
        del probe
    except Exception:
        return None

    cutlass.cuda.initialize_cuda_context(dev.index)

    slot_bytes = max(max_rows * 16 * 576 * 2, max_rows * 2048 * 4)
    slot_bytes = (slot_bytes + 255) & ~255
    slot_u32 = slot_bytes // 4

    symm_buf = symm_mem.empty((_PING_PONG, slot_u32), dtype=torch.int32, device=dev)
    symm_flags = symm_mem.empty((_PING_PONG * world,), dtype=torch.int32, device=dev)
    symm_flags.zero_()

    hdl_buf = symm_mem.rendezvous(symm_buf, group=gname)
    hdl_flags = symm_mem.rendezvous(symm_flags, group=gname)
    peer_bufs = [hdl_buf.get_buffer(p, (_PING_PONG * slot_u32,), torch.int32) for p in range(world)]
    peer_flags = [hdl_flags.get_buffer(p, (_PING_PONG * world,), torch.int32) for p in range(world)]

    state = torch.zeros((_STATE_LEN,), dtype=torch.int32, device=dev)
    state[0] = 1
    try:
        mc_base = int(getattr(hdl_buf, "multicast_ptr", 0) or 0)
    except Exception:
        mc_base = 0
    agreed = torch.tensor([1 if mc_base != 0 else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=pg)
    use_mc = bool(agreed.item())
    if not use_mc:
        mc_base = 0

    peer_order = tuple((rank + 1 + i) % world for i in range(3))

    sym_n = cute.sym_int()
    sym_m = cute.sym_int()
    fake_src = make_fake_compact_tensor(cutlass.Int32, (sym_n,), assumed_align=16)
    fake_out = make_fake_compact_tensor(cutlass.Int32, (sym_m,), assumed_align=16)
    fake_bufs = [
        make_fake_compact_tensor(cutlass.Int32, (_PING_PONG * slot_u32,), assumed_align=16)
        for _ in range(world)
    ]
    fake_flags = [
        make_fake_compact_tensor(cutlass.Int32, (_PING_PONG * world,), assumed_align=16)
        for _ in range(world)
    ]
    fake_state = make_fake_compact_tensor(cutlass.Int32, (_STATE_LEN,), assumed_align=16)
    fake_stream = make_fake_stream()

    ag_fn = cute.compile(
        _symm_allgather_u32_launch,
        fake_src,
        fake_out,
        fake_bufs,
        fake_flags,
        fake_state,
        cutlass.Int64(0),
        cutlass.Int64(0),
        fake_stream,
        rank,
        peer_order,
        use_mc,
        options="--enable-tvm-ffi",
    )
    a2a_q_fn = cute.compile(
        _symm_a2a_q_to_64h_launch,
        fake_src,
        fake_out,
        fake_bufs,
        fake_flags,
        fake_state,
        cutlass.Int64(0),
        cutlass.Int32(0),
        fake_stream,
        rank,
        peer_order,
        options="--enable-tvm-ffi",
    )
    a2a_o_fn = cute.compile(
        _symm_a2a_o_from_64h_launch,
        fake_src,
        fake_out,
        fake_bufs,
        fake_flags,
        fake_state,
        cutlass.Int64(0),
        cutlass.Int32(0),
        fake_stream,
        rank,
        peer_order,
        options="--enable-tvm-ffi",
    )
    q64_scratch = torch.empty((max_rows // world, 64, 576), dtype=torch.bfloat16, device=dev)
    o16_scratch = torch.empty((max_rows, 16, 512), dtype=torch.bfloat16, device=dev)
    torch.cuda.synchronize(dev)
    dist.barrier()

    return SymmAttnCommWorkspace(
        rank=rank,
        world=world,
        max_rows=max_rows,
        slot_bytes=slot_bytes,
        _symm_buf=symm_buf,
        _symm_flags=symm_flags,
        _hdl_buf=hdl_buf,
        _hdl_flags=hdl_flags,
        _peer_bufs=peer_bufs,
        _peer_flags=peer_flags,
        _state=state,
        _mc_base=mc_base,
        _ag_fn=ag_fn,
        _a2a_q_fn=a2a_q_fn,
        _a2a_o_fn=a2a_o_fn,
        _q64_scratch=q64_scratch,
        _o16_scratch=o16_scratch,
    )
