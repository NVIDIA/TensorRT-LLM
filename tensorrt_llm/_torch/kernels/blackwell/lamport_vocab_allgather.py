# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MNNVL Lamport vocab-parallel BF16 all-gather + FP32 widen in one launch (SM100 / SM103).

Shares the engine's MNNVL Lamport triple buffer and ``buffer_flags`` layout with
``trtllm::mnnvl_allreduce``: each rank multicasts its BF16 shard ``[m, shard]`` into the
current Lamport buffer, polls the other ranks' slices until no 32-bit word holds the sentinel
``0x80000000``, clears the previous round's dirty buffer, and writes the widened FP32
``[m, world * shard]`` output.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

#: Threads per CTA; one thread owns one 16-byte vector (8 BF16 values -> 32 bytes FP32).
THREADS = 128
#: Number of Lamport buffers in the engine's rotating MNNVL workspace.
NUM_BUFFERS = 3
_FLAG_ARRIVALS = 8
_VPT1_MAX_ROWS = 2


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


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_volatile_v4(addr, *, loc=None, ip=None):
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
def _ld_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _multimem_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_sentinel_v4(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nmov.b32 t, 0x80000000;\nst.global.v4.b32 [$0], {t, t, t, t};\n}",
        "l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clean4(w0, w1, w2, w3, *, loc=None, ip=None):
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
def _red_release_add(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "red.release.gpu.global.add.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


@dsl_user_op
def _sanitize_f32(word, *, loc=None, ip=None):
    """Replace exact Lamport sentinel ``0x80000000`` by ``0``; every other 32-bit word unchanged."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(word).ir_value(loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x80000000;\nselp.b32 $0, 0, $1, p;\n}",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_lo_f32(word, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(word).ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, $1, 16;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_hi_f32(word, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(word).ir_value(loc=loc, ip=ip)],
            "and.b32 $0, $1, 0xffff0000;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _lamport_state(flags_addr: Int64):
    f = _ld_volatile_v4(flags_addr)
    c = _ld_volatile_v4(flags_addr + Int64(16))
    return f[0], f[1], f[2], f[3], c[0], c[1], c[2], c[3]


@cute.jit
def _stage_addr(base: Int64, index: Int32, stage: Int32, num_stages: int, bytes_per_buffer: Int32):
    stage_bytes = Int64(bytes_per_buffer // num_stages)
    return base + Int64(index * num_stages + stage) * stage_bytes


@cute.jit
def _clear_stage(addr: Int64, nbytes: Int32, gtid: Int32, nthreads: Int32):
    nvec = (nbytes + 15) // 16
    for i in cutlass.range(gtid, nvec, nthreads, unroll=1):
        _st_sentinel_v4(addr + Int64(i) * 16)


@cute.jit
def _clear_dirty_stages(
    uc_local: Int64,
    dirty: Int32,
    nbytes: Int32,
    dstages: Int32,
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    gtid: Int32,
    nthreads: Int32,
):
    clears = (c0, c1, c2, c3)
    for s in cutlass.range_constexpr(4):
        if s < dstages:
            _clear_stage(
                uc_local + Int64(dirty * dstages + s) * Int64(nbytes // dstages),
                clears[s],
                gtid,
                nthreads,
            )


@cute.jit
def _store_widened_v4(dst: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    _st_v4(dst, _bf16x2_lo_f32(w0), _bf16x2_hi_f32(w0), _bf16x2_lo_f32(w1), _bf16x2_hi_f32(w1))
    _st_v4(
        dst + Int64(16),
        _bf16x2_lo_f32(w2),
        _bf16x2_hi_f32(w2),
        _bf16x2_lo_f32(w3),
        _bf16x2_hi_f32(w3),
    )


@cute.jit
def _poll_from_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32):
    a0, a1, a2, a3 = w0, w1, w2, w3
    while _clean4(a0, a1, a2, a3) == 0:
        a0, a1, a2, a3 = _ld_volatile_v4(addr)
    return a0, a1, a2, a3


class LamportVocabGatherKernel:
    """All-gather BF16 ``x [m, shard]`` (``shard`` multiple of 8) into FP32 ``out [m, world * shard]``."""

    def __init__(self, world: int, shard: int, use_pdl: bool, vpt: int = 1):
        if shard % 8:
            raise ValueError(f"shard={shard} must be a multiple of 8 BF16 values")
        self.W = world
        self.shard = shard
        self.vpt = vpt
        self.own_vecs = shard // 8
        self.vecs = world * shard // 8
        self.chunk = THREADS * vpt
        self.cols = (self.vecs + self.chunk - 1) // self.chunk
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        out: Int64,
        m: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel.set_name_prefix(
            type(self).__name__, remove_cutlass_symbol=True, keep_mangled_name=False
        )
        self.kernel(x, uc_local, mc_base, flags, out, m, rank).launch(
            grid=(m * self.cols + 1, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        out: Int64,
        m: Int32,
        rank: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        workers = m * self.cols
        arrivals = flags + Int64(_FLAG_ARRIVALS * 4)
        row_bytes = self.vecs * 16
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        if bidx == workers:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lamport_state(flags)
                arrived = _ld_acquire_u32(arrivals)
                while arrived < workers:
                    arrived = _ld_acquire_u32(arrivals)
                _st_v4(flags, (cur + 1) % NUM_BUFFERS, cur, nbytes, Int32(1))
                _st_v4(flags + Int64(16), m * row_bytes, Int32(0), Int32(0), Int32(0))
                _st_u32(arrivals, Int32(0))
        else:
            tok = bidx // self.cols
            by = bidx - tok * self.cols
            base = by * self.chunk + tidx
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lamport_state(flags)
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()
            cute.arch.barrier()
            if tidx == 0:
                _red_release_add(arrivals, Int32(1))
            stage = _stage_addr(uc_local, cur, Int32(0), 1, nbytes) + Int64(tok) * row_bytes
            mstage = _stage_addr(mc_base, cur, Int32(0), 1, nbytes) + Int64(tok) * row_bytes
            orow = out + Int64(tok) * (self.vecs * 32)
            for j in cutlass.range_constexpr(self.vpt):
                v = base + j * THREADS
                if v < self.vecs:
                    if v // self.own_vecs == rank:
                        src = (
                            x + (Int64(tok) * self.own_vecs + Int64(v - rank * self.own_vecs)) * 16
                        )
                        r = _ld_v4(src)
                        w = [_sanitize_f32(r[e]) for e in range(4)]
                        _multimem_st_v4(mstage + Int64(v) * 16, w[0], w[1], w[2], w[3])
                        _store_widened_v4(orow + Int64(v) * 32, w[0], w[1], w[2], w[3])
            firsts = []
            for j in cutlass.range_constexpr(self.vpt):
                v = base + j * THREADS
                f0 = Int32(0)
                f1 = Int32(0)
                f2 = Int32(0)
                f3 = Int32(0)
                if v < self.vecs:
                    f0, f1, f2, f3 = _ld_volatile_v4(stage + Int64(v) * 16)
                firsts.append((f0, f1, f2, f3))
            for j in cutlass.range_constexpr(self.vpt):
                v = base + j * THREADS
                if v < self.vecs:
                    if v // self.own_vecs != rank:
                        f = firsts[j]
                        a0, a1, a2, a3 = _poll_from_v4(
                            stage + Int64(v) * 16, f[0], f[1], f[2], f[3]
                        )
                        _store_widened_v4(orow + Int64(v) * 32, a0, a1, a2, a3)
            _clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                bidx * THREADS + tidx,
                workers * THREADS,
            )


def vocab_gather_required_bytes(rows: int, shard: int, world: int) -> int:
    """Bytes of one Lamport buffer needed for ``[rows, world * shard]`` BF16 values."""
    return rows * world * shard * 2


def vocab_gather_vpt(rows: int) -> int:
    """Vectors per thread for ``rows`` gathered rows."""
    return 1 if rows <= _VPT1_MAX_ROWS else 4


@functools.cache
def _compiled_vocab(world: int, shard: int, use_pdl: bool, vpt: int):
    kernel = LamportVocabGatherKernel(world, shard, use_pdl, vpt)
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_lamport_vocab_gather(
    x: torch.Tensor,
    out: torch.Tensor,
    uc_local: int,
    mc_base: int,
    flags: torch.Tensor,
    bytes_per_buffer: int,
    world: int,
    rank: int,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Gather contiguous BF16 ``x [m, shard]`` across ``world`` ranks into FP32 ``out [m, world * shard]``."""
    if x.data_ptr() % 16 != 0:
        x = x.clone()
    m, shard = x.shape
    need = vocab_gather_required_bytes(m, shard, world)
    if need > bytes_per_buffer:
        raise ValueError(
            f"Lamport buffer of {bytes_per_buffer} B too small for {m} x {shard} x {world} BF16"
        )
    _compiled_vocab(world, shard, use_pdl, vocab_gather_vpt(m))(
        Int64(x.data_ptr()),
        Int64(uc_local),
        Int64(mc_base),
        Int64(flags.data_ptr()),
        Int64(out.data_ptr()),
        Int32(m),
        Int32(rank),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return out


__all__ = [
    "LamportVocabGatherKernel",
    "run_lamport_vocab_gather",
    "vocab_gather_required_bytes",
    "vocab_gather_vpt",
]
