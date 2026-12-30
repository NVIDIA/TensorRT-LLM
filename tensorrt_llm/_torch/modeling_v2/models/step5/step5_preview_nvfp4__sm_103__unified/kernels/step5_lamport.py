# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lamport slot addressing, signaling and reduction for Step-5 MNNVL kernels.

This subset of kimi_k31/kernels/comm/lamport_ar.py shares the peer protocol
with the Step-5 projection and reduction kernels. Their workspace and finish
operations are specific to this model.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

#: Number of Lamport buffers in a workspace (rotation period).
NUM_BUFFERS = 3

#: Word of the CTA arrival counter in the workspace's state flags (uint32 [9]: current buffer,
#: dirty buffer, bytes per buffer, dirty stages, bytes to clear per stage x4, arrivals).
_FLAG_ARRIVALS = 8


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _lv(value, *, loc=None, ip=None):
    return Int64(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def mbarrier_test_wait_acquire_cluster(mbar, parity, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(mbar, loc=loc, ip=ip), _iv(parity, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


def _fv(value, *, loc=None, ip=None):
    return cutlass.Float32(value).ir_value(loc=loc, ip=ip)


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def ld_volatile_v4(addr, *, loc=None, ip=None):
    """16 bytes of a Lamport buffer (or the state flags), read past L1."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def ld_nc_u64(addr, *, loc=None, ip=None):
    """A 64-bit word of a tensor no kernel writes (the peer pointer table)."""
    return Int64(
        _asm(
            T.i64(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    """16-byte store to local memory or to a peer's unicast mapping."""
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    """16-byte store to the address in every rank's buffer (multicast mapping)."""
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_sentinel_v4(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nmov.b32 t, 0x80000000;\nst.global.v4.b32 [$0], {t, t, t, t};\n}",
        "l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def clean4(w0, w1, w2, w3, *, loc=None, ip=None):
    """1 if none of the four words is the sentinel (the vector has arrived)."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x80000000;\nsetp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "setp.ne.and.b32 p, $3, 0x80000000, p;\nsetp.ne.and.b32 p, $4, 0x80000000, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sanitize_bf16x2(word, *, loc=None, ip=None):
    """Replace each ``-0`` half (0x8000) of a BF16 pair by ``+0``."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(word, loc=loc, ip=ip)],
            "{\n.reg .pred p, q;\n.reg .b32 l, h;\n"
            "and.b32 l, $1, 0xffff;\nsetp.eq.b32 p, l, 0x8000;\nselp.b32 l, 0, l, p;\n"
            "and.b32 h, $1, 0xffff0000;\nsetp.eq.b32 q, h, 0x80000000;\nselp.b32 h, 0, h, q;\n"
            "or.b32 $0, l, h;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def acc_bf16x2(word, acc_lo, acc_hi, *, loc=None, ip=None):
    """``(acc_lo + lo, acc_hi + hi)`` in FP32 (round to nearest) for the BF16 pair ``word``."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_iv(word, loc=loc, ip=ip), _fv(acc_lo, loc=loc, ip=ip), _fv(acc_hi, loc=loc, ip=ip)],
        "{\n.reg .b32 l, h;\n.reg .f32 fl, fh;\n"
        "shl.b32 l, $2, 16;\nand.b32 h, $2, 0xffff0000;\n"
        "mov.b32 fl, l;\nmov.b32 fh, h;\n"
        "add.rn.f32 $0, $3, fl;\nadd.rn.f32 $1, $4, fh;\n}",
        "=f,=f,r,f,f",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), cutlass.Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def add_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_acq_rel_u32(addr, value, *, loc=None, ip=None):
    """``atomicAdd`` (acquire-release, GPU scope); returns the old value."""
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_u32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@cute.jit
def lamport_state(flags_addr: Int64):
    """``(cur, dirty, bytes_per_buffer, dirty_stages, clear0, clear1, clear2, clear3)`` of the
    workspace, read past L1. Valid once the previous call on the workspace has completed (see
    the ordering rules of the kernels)."""
    f = ld_volatile_v4(flags_addr)
    c = ld_volatile_v4(flags_addr + Int64(16))
    return f[0], f[1], f[2], f[3], c[0], c[1], c[2], c[3]


@cute.jit
def stage_addr(base: Int64, index: Int32, stage: Int32, num_stages: int, bytes_per_buffer: Int32):
    """Address of ``stage`` of Lamport buffer ``index`` (``LamportBufferLayout::getStagePtr``)."""
    stage_bytes = Int64(bytes_per_buffer // num_stages)
    return base + Int64(index * num_stages + stage) * stage_bytes


@cute.jit
def clear_stage(addr: Int64, nbytes: Int32, gtid: Int32, nthreads: Int32):
    """Re-arm ``nbytes`` (rounded up to 16) at ``addr`` with the sentinel, grid-strided."""
    nvec = (nbytes + 15) // 16
    for i in cutlass.range(gtid, nvec, nthreads, unroll=1):
        st_sentinel_v4(addr + Int64(i) * 16)


@cute.jit
def push_slot(
    peer_ptrs: Int64,
    mc_base: Int64,
    cur: Int32,
    nbytes: Int32,
    tok: Int32,
    rank: Int32,
    elem: Int32,
    world: int,
    hidden: int,
    one_shot: bool,
):
    """Address where ``rank`` stores its values ``[elem, elem + 8)`` of token ``tok``: slot
    ``(tok // W, rank)`` of the owner's scatter stage (two-shot, through the owner's unicast
    mapping), or slot ``(tok, rank)`` of every rank's buffer (one-shot, multicast address)."""
    row_bytes = hidden * 2
    addr = Int64(0)
    if cutlass.const_expr(one_shot):
        addr = stage_addr(mc_base, cur, Int32(0), 1, nbytes) + Int64(tok * world + rank) * row_bytes
    else:
        owner = ld_nc_u64(peer_ptrs + Int64(tok % world) * 8)
        addr = (
            stage_addr(owner, cur, Int32(0), 2, nbytes)
            + Int64((tok // world) * world + rank) * row_bytes
        )
    return addr + Int64(elem) * 2


@cute.jit
def push_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, one_shot: bool):
    """Store one sanitized 16-byte vector into a Lamport slot."""
    s = [sanitize_bf16x2(w) for w in (w0, w1, w2, w3)]
    if cutlass.const_expr(one_shot):
        multimem_st_v4(addr, *s)
    else:
        st_v4(addr, *s)


@cute.jit
def poll_reduce_v4(base: Int64, slot_bytes: int, world: int, chunk: int):
    """Poll the ``world`` 16-byte slots at ``base + r * slot_bytes`` until no word holds the
    sentinel, then sum them in FP32 in rank order, ``chunk`` ranks per partial sum (the order of
    :meth:`LamportFinishKernel.reduce_slots`); returns eight FP32 values (four BF16 pairs)."""
    words = cute.make_rmem_tensor((world * 4,), Int32)
    ready = Int32(0)
    while ready == 0:
        ready = Int32(1)
        for r in cutlass.range_constexpr(world):
            w = ld_volatile_v4(base + Int64(r * slot_bytes))
            for e in cutlass.range_constexpr(4):
                words[r * 4 + e] = w[e]
            ready = ready & clean4(*w)
    acc = [cutlass.Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        part = [cutlass.Float32(0.0)] * 8
        for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
            for q in cutlass.range_constexpr(4):
                part[2 * q], part[2 * q + 1] = acc_bf16x2(
                    words[r * 4 + q], part[2 * q], part[2 * q + 1]
                )
        for i in cutlass.range_constexpr(8):
            acc[i] = add_f32(acc[i], part[i])
    return acc


@cute.jit
def arrive_finish(
    flags: Int64,
    total: Int32,
    cur: Int32,
    nbytes: Int32,
    m: Int32,
    world: int,
    hidden: int,
    one_shot: bool,
    extra_rows: int = 0,
):
    """Count the calling CTA (one thread per CTA, after every thread of the CTA has read the
    rotation state) for a call of ``m`` rows that ``total`` CTAs finish; the last CTA to arrive
    writes the next call's state (buffer ``cur`` becomes the dirty one with the stages and bytes
    the transport used) and resets the counter, as :class:`LamportFinishKernel`'s updater does.
    The caller has passed ``griddepcontrol.wait``: the producer, which reads the state after its
    own wait, has completed. ``extra_rows``: rows per token past the ``world`` slots that the
    next call re-arms too (one-shot transport)."""
    arrivals = flags + Int64(_FLAG_ARRIVALS * 4)
    old = atom_add_acq_rel_u32(arrivals, Int32(1))
    arrive_rotate(flags, old, total, cur, nbytes, m, world, hidden, one_shot, extra_rows)


@cute.jit
def arrive_rotate(
    flags: Int64,
    old: Int32,
    total: Int32,
    cur: Int32,
    nbytes: Int32,
    m: Int32,
    world: int,
    hidden: int,
    one_shot: bool,
    extra_rows: int = 0,
):
    """The rotation half of :func:`arrive_finish`: the CTA whose count ``old`` was the last of
    ``total`` writes the next call's state and resets the counter (read by the next call, which
    starts after this grid has completed). ``extra_rows`` as in :func:`arrive_finish`."""
    if old == total - 1:
        row_bytes = hidden * 2
        if cutlass.const_expr(one_shot):
            st_v4(flags, (cur + 1) % NUM_BUFFERS, cur, nbytes, Int32(1))
            st_v4(
                flags + Int64(16),
                m * ((world + extra_rows) * row_bytes),
                Int32(0),
                Int32(0),
                Int32(0),
            )
        else:
            st_v4(flags, (cur + 1) % NUM_BUFFERS, cur, nbytes, Int32(2))
            st_v4(
                flags + Int64(16),
                ((m + (world - 1)) // world) * (world * row_bytes),
                m * row_bytes,
                Int32(0),
                Int32(0),
            )
        st_u32(arrivals_addr(flags), Int32(0))


def arrivals_addr(flags):
    """Address of the CTA arrival counter in the state words."""
    return flags + Int64(_FLAG_ARRIVALS * 4)


def _stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
