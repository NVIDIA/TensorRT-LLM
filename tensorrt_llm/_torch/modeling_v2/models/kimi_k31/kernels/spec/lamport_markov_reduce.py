# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused MNNVL Lamport all-gather + Markov split reduction + embedding lookup (SM100 / SM103).

Replaces the per-step ``LamportAllGatherKernel`` + ``_tp_markov_sample_reduce_kernel`` pair in
:mod:`...kernels.spec.tp_markov_sampled_chain` with a single PDL-enabled CuTe DSL launch:

* Worker CTA ``req`` (one per batch request, ``THREADS in (128, 256)``) multicasts this rank's
  ``splits`` 16-byte ``(val, gidx_f32, split_max, split_sum)`` summary vectors into the MNNVL
  Lamport buffer, polls the peer ranks' vectors directly into registers, reduces all
  ``world * splits <= 256`` summaries in shared memory using exact ``argmax_combine`` semantics,
  writes ``tokens[req, step]`` and ``norm[req, 2 * step : 2 * step + 2]``, optionally copies
  ``markov_w1[token] -> emb[req]`` (skipped on the final step), and re-arms the previous call's
  dirty Lamport buffer.
* Updater CTA ``m`` advances the shared Lamport workspace rotation state once every worker CTA has
  read it, matching :class:`...kernels.comm.lamport_allgather.LamportAllGatherKernel`.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..comm import lamport_allgather as _ag
from ..comm import lamport_ar as _lam

#: Maximum total split summaries (``world * splits``) reduced per request CTA.
MAX_TOTAL_SLOTS = 256
_LOG2E = "0f3FB8AA3B"
_NEG_INF_HEX = "0xff800000"


def _asm(res, operands, text, constraints, *, se: bool = False, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=se,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(v, *, loc=None, ip=None):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _lv(v, *, loc=None, ip=None):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _fv(v, *, loc=None, ip=None):
    return Float32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _i32_to_f32_bits(w, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_iv(w, loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _f32_to_i32_bits(f, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_fv(f, loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def _f32_to_i32_rz(f, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_fv(f, loc=loc, ip=ip)], "cvt.rzi.s32.f32 $0, $1;", "=r,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _neg_inf_f32(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], f"mov.b32 $0, {_NEG_INF_HEX};", "=f", loc=loc, ip=ip))


@dsl_user_op
def _is_neg_inf_f32(f, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_fv(f, loc=loc, ip=ip)],
            "{\n.reg .b32 b;\n.reg .pred p;\nmov.b32 b, $1;\n"
            f"setp.eq.b32 p, b, {_NEG_INF_HEX};\nselp.u32 $0, 1, 0, p;\n}}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_f32(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_f32(a, b, *, loc=None, ip=None):
    return Float32(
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
def _sub_f32(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_f32(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_scaled_f32(x, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(x, loc=loc, ip=ip)],
            f"{{\n.reg .f32 t;\nmul.ftz.f32 t, $1, {_LOG2E};\nex2.approx.ftz.f32 $0, t;\n}}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_f32(cond, a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(cond, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
            "=f,r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _argmax_combine_pair(va, ia, vb, ib, *, loc=None, ip=None):
    """Exact ``vocab_parallel.argmax_combine``: NaN beats any number, ties go to lower index."""
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [
            _fv(va, loc=loc, ip=ip),
            _iv(ia, loc=loc, ip=ip),
            _fv(vb, loc=loc, ip=ip),
            _iv(ib, loc=loc, ip=ip),
        ],
        "{\n.reg .pred na, nb, nnb, gt, eq, lt, p1, p2, take;\n"
        "setp.nan.f32 na, $2, $2;\n"
        "setp.nan.f32 nb, $4, $4;\n"
        "not.pred nnb, nb;\n"
        "setp.lt.s32 lt, $3, $5;\n"
        "setp.gt.f32 gt, $2, $4;\n"
        "setp.eq.f32 eq, $2, $4;\n"
        "and.pred p1, eq, lt;\n"
        "or.pred p1, p1, gt;\n"
        "or.pred p1, p1, na;\n"
        "and.pred p1, p1, nnb;\n"
        "and.pred p2, na, nb;\n"
        "and.pred p2, p2, lt;\n"
        "or.pred take, p1, p2;\n"
        "selp.f32 $0, $2, $4, take;\n"
        "selp.b32 $1, $3, $5, take;\n}",
        "=f,=r,f,r,f,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _shfl_xor_f32(val, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(val, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            se=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(val, offset: int, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(val, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            se=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_f32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _fv(val, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(addr, loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            se=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_i32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.shared.s32 [$0], $1;",
        "r,r",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(addr, loc=loc, ip=ip)],
            "ld.shared.s32 $0, [$1];",
            "=r,r",
            se=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_f32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _fv(val, loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_i32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_nc_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        se=True,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


class LamportMarkovReduceKernel:
    """Fused 1-shot MNNVL Lamport all-gather + Markov split reduction + ``markov_w1`` gather.

    Grid ``(m + 1, 1, 1)``: CTAs ``0 .. m - 1`` reduce one request each; CTA ``m`` advances the
    shared Lamport rotation state.
    """

    def __init__(
        self,
        world: int,
        splits: int,
        row_bytes_emb: int,
        use_pdl: bool,
        write_emb: bool,
    ):
        total_splits = world * splits
        if total_splits < 1 or total_splits > MAX_TOTAL_SLOTS:
            raise ValueError(f"total_splits={total_splits} must be in [1, {MAX_TOTAL_SLOTS}]")
        if write_emb and (row_bytes_emb <= 0 or row_bytes_emb % 16 != 0):
            raise ValueError(f"row_bytes_emb={row_bytes_emb} must be a positive multiple of 16")
        self.W = world
        self.splits = splits
        self.total_splits = total_splits
        self.threads = 256 if total_splits > 128 else 128
        self.warps = self.threads // 32
        self.row_bytes_emb = row_bytes_emb
        self.copy_vecs = row_bytes_emb // 16 if write_emb else 0
        self.use_pdl = use_pdl
        self.write_emb = write_emb

    @cute.jit
    def __call__(
        self,
        local_stats: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        w1_ptr: Int64,
        emb_ptr: Int64,
        tokens_ptr: Int64,
        norm_ptr: Int64,
        m: Int32,
        rank: Int32,
        stride_tokens: Int32,
        stride_norm: Int32,
        vocab: Int32,
        step: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            wmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            wval: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            widx: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 8], 16]
            wsum: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            tok_out: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            local_stats,
            uc_local,
            mc_base,
            flags,
            w1_ptr,
            emb_ptr,
            tokens_ptr,
            norm_ptr,
            m,
            rank,
            stride_tokens,
            stride_norm,
            vocab,
            step,
        ).launch(
            grid=(m + 1, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        local_stats: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        w1_ptr: Int64,
        emb_ptr: Int64,
        tokens_ptr: Int64,
        norm_ptr: Int64,
        m: Int32,
        rank: Int32,
        stride_tokens: Int32,
        stride_norm: Int32,
        vocab: Int32,
        step: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        smem_max = storage.wmax.data_ptr().toint()
        smem_val = storage.wval.data_ptr().toint()
        smem_idx = storage.widx.data_ptr().toint()
        smem_sum = storage.wsum.data_ptr().toint()
        smem_tok = storage.tok_out.data_ptr().toint()

        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.total_splits * 16

        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()

        if bidx == m:
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < m:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m * row_bytes, Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
        else:
            req = bidx
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))

            val = _neg_inf_f32()
            gidx = Int32(0x7FFFFFFF)
            smax = _neg_inf_f32()
            ssum = Float32(0.0)

            # Push this rank's splits before any thread in the warp begins polling peers.
            if tidx < self.total_splits:
                off = Int64(req) * row_bytes + Int64(tidx) * 16
                q = tidx // self.splits
                if q == rank:
                    src = (
                        local_stats
                        + (Int64(req) * self.splits + Int64(tidx - rank * self.splits)) * 16
                    )
                    w = _lam.ld_v4(src)
                    s0 = _ag.sanitize_f32(w[0])
                    s1 = _ag.sanitize_f32(w[1])
                    s2 = _ag.sanitize_f32(w[2])
                    s3 = _ag.sanitize_f32(w[3])
                    _lam.multimem_st_v4(
                        _lam.stage_addr(mc_base, cur, Int32(0), 1, nbytes) + off,
                        s0,
                        s1,
                        s2,
                        s3,
                    )
                    val = _i32_to_f32_bits(s0)
                    gidx = _f32_to_i32_rz(_i32_to_f32_bits(s1))
                    smax = _i32_to_f32_bits(s2)
                    ssum = _i32_to_f32_bits(s3)
            cute.arch.sync_warp()
            if tidx < self.total_splits:
                off = Int64(req) * row_bytes + Int64(tidx) * 16
                q = tidx // self.splits
                if q != rank:
                    w = _lam.poll_v4(_lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + off)
                    val = _i32_to_f32_bits(w[0])
                    gidx = _f32_to_i32_rz(_i32_to_f32_bits(w[1]))
                    smax = _i32_to_f32_bits(w[2])
                    ssum = _i32_to_f32_bits(w[3])

            # Pass 1: global row_max across all warps in the CTA.
            rm = smax
            for offset in cutlass.range_constexpr(5):
                rm = _max_f32(rm, _shfl_xor_f32(rm, 16 >> offset))
            if lane == 0:
                _sts_f32(smem_max + warp * 4, rm)
            cute.arch.barrier()
            if warp == 0:
                wm = _neg_inf_f32()
                if lane < self.warps:
                    wm = _lds_f32(smem_max + lane * 4)
                for offset in cutlass.range_constexpr(3):
                    wm = _max_f32(wm, _shfl_xor_f32(wm, 4 >> offset))
                if lane == 0:
                    _sts_f32(smem_max, wm)
            cute.arch.barrier()
            row_max = _lds_f32(smem_max)

            # Pass 2: shift Gumbel-max scores and rescale softmax sums relative to row_max.
            is_ninf = _is_neg_inf_f32(smax)
            shift = _selp_f32(is_ninf, Float32(0.0), _sub_f32(smax, row_max))
            adj_val = _add_f32(val, shift)
            scale = _selp_f32(is_ninf, Float32(0.0), _ex2_scaled_f32(shift))
            term = _mul_f32(ssum, scale)

            bv, bi = adj_val, gidx
            rs = term
            for offset in cutlass.range_constexpr(5):
                sh = 16 >> offset
                ov = _shfl_xor_f32(bv, sh)
                oi = _shfl_xor_i32(bi, sh)
                bv, bi = _argmax_combine_pair(bv, bi, ov, oi)
                rs = _add_f32(rs, _shfl_xor_f32(rs, sh))
            if lane == 0:
                _sts_f32(smem_val + warp * 4, bv)
                _sts_i32(smem_idx + warp * 4, bi)
                _sts_f32(smem_sum + warp * 4, rs)
            cute.arch.barrier()

            if warp == 0:
                wv = _neg_inf_f32()
                wi = Int32(0x7FFFFFFF)
                ws = Float32(0.0)
                if lane < self.warps:
                    wv = _lds_f32(smem_val + lane * 4)
                    wi = _lds_i32(smem_idx + lane * 4)
                    ws = _lds_f32(smem_sum + lane * 4)
                for offset in cutlass.range_constexpr(3):
                    sh = 4 >> offset
                    ov = _shfl_xor_f32(wv, sh)
                    oi = _shfl_xor_i32(wi, sh)
                    wv, wi = _argmax_combine_pair(wv, wi, ov, oi)
                    ws = _add_f32(ws, _shfl_xor_f32(ws, sh))
                if lane == 0:
                    _stg_i32(tokens_ptr + (Int64(req) * stride_tokens + Int64(step)) * 4, wi)
                    norm_base = norm_ptr + (Int64(req) * stride_norm + Int64(2 * step)) * 4
                    _stg_f32(norm_base, row_max)
                    _stg_f32(norm_base + Int64(4), ws)
                    if cutlass.const_expr(self.write_emb):
                        _sts_i32(smem_tok, wi)

            if cutlass.const_expr(self.write_emb):
                cute.arch.barrier()
                tok = _lds_i32(smem_tok)
                valid = (tok >= 0) & (tok < vocab)
                dst_row = emb_ptr + Int64(req) * self.row_bytes_emb
                src_row = w1_ptr + Int64(tok) * self.row_bytes_emb
                for v in cutlass.range(tidx, self.copy_vecs, self.threads, unroll=1):
                    voff = Int64(v) * 16
                    if valid:
                        d0, d1, d2, d3 = _ldg_nc_v4(src_row + voff)
                        _lam.st_v4(dst_row + voff, d0, d1, d2, d3)
                    else:
                        _lam.st_v4(dst_row + voff, Int32(0), Int32(0), Int32(0), Int32(0))

            # Re-arm the previous call's dirty buffer across all worker threads.
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                bidx * self.threads + tidx,
                m * self.threads,
            )


LamportMarkovReduceKernel.kernel.set_name_prefix(
    LamportMarkovReduceKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def required_bytes(rows: int, splits: int, world: int) -> int:
    """Bytes of one Lamport buffer needed for ``rows`` requests of ``world * splits`` summaries."""
    return rows * world * splits * 16


@functools.cache
def _compiled(world: int, splits: int, row_bytes_emb: int, use_pdl: bool, write_emb: bool):
    kernel = LamportMarkovReduceKernel(world, splits, row_bytes_emb, use_pdl, write_emb)
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(0),
        Int32(7),
        Int32(14),
        Int32(163840),
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_lamport_markov_reduce(
    ws: "_lam.LamportWorkspace",
    local_stats: torch.Tensor,
    markov_w1: torch.Tensor,
    emb: torch.Tensor,
    tokens: torch.Tensor,
    norm: torch.Tensor,
    vocab: int,
    step: int,
    *,
    write_emb: bool = True,
    use_pdl: bool = True,
) -> None:
    """Fused Lamport all-gather + Markov split reduction + optional ``markov_w1`` gather."""
    m = local_stats.shape[0]
    splits = local_stats.shape[1] // 4
    row_bytes_emb = markov_w1.shape[1] * markov_w1.element_size() if write_emb else 0
    need = required_bytes(m, splits, ws.world)
    if need > ws.bytes_per_buffer:
        raise ValueError(
            f"Lamport buffer of {ws.bytes_per_buffer} B too small for {m} x {splits} x {ws.world}"
        )
    _compiled(ws.world, splits, row_bytes_emb, use_pdl, write_emb)(
        Int64(local_stats.data_ptr()),
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int64(markov_w1.data_ptr()),
        Int64(emb.data_ptr()),
        Int64(tokens.data_ptr()),
        Int64(norm.data_ptr()),
        Int32(m),
        Int32(ws.rank),
        Int32(tokens.stride(0)),
        Int32(norm.stride(0)),
        Int32(vocab),
        Int32(step),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


__all__ = [
    "LamportMarkovReduceKernel",
    "MAX_TOTAL_SLOTS",
    "required_bytes",
    "run_lamport_markov_reduce",
]
