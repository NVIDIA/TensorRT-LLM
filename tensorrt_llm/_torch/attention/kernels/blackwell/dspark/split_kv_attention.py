# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSpark draft attention for a few heads per rank with ``DSparkAttention``'s contract: one 8-CTA cluster per (request,
token, 8 heads), keys as the MMA's M. Each CTA rounds its probabilities to BF16 against its own key slice's maximum,
without the sink, so the BF16 rounding of P and the order of the sums differ from the unsplit kernel."""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

HEAD_DIM = 512
WINDOW = 128
BLOCK_STORAGE = 8
GROUP_HEADS = 8
CLUSTER = 8
ROPE_DIM = 64
_THREADS = 256
# Key rows per CTA: 16 window rows, then a tile that holds the draft block on the last CTA.
_KEYS = 32
_KEY_ROW = 2 * HEAD_DIM + 16  # bytes per BF16 row in shared memory (16 B bank shift)
LOG2E = 1.4426950408889634
NEG_INF = float("-inf")


def smem_layout() -> dict:
    """Byte offsets of one CTA's shared memory."""
    prow = 2 * _KEYS + 16
    q = _KEYS * _KEY_ROW
    p = q + GROUP_HEADS * _KEY_ROW
    red = p + GROUP_HEADS * prow
    fac = red + 2 * 8 * GROUP_HEADS * 4
    recv = -(-(fac + GROUP_HEADS * 9 * 4) // 128) * 128
    # Per source: [4 tiles][32 lanes][4] FP32 partial outputs, then (max, sum) per head.
    block = 4 * 32 * 16 + GROUP_HEADS * 8
    mbar = recv + CLUSTER * block
    return {
        "q": q,
        "p": p,
        "prow": prow,
        "red": red,
        "fac": fac,
        "recv": recv,
        "block": block,
        "mbar": mbar,
        "bytes": mbar + 16,
    }


def _asm(res, operands, text, constraints, *, side_effects=True, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _words(out, count, loc, ip):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(count))


def _floats(out, count, loc, ip):
    return tuple(
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(count)
    )


@dsl_user_op
def ld_global_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cp_async16(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.commit_group;\n\tcp.async.wait_group 0;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def st_shared_zero16(addr: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "st.shared.v4.b32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_f32(addr: Int32, a: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(a).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_f32x4(
    addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_f32x2(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _floats(out, 2, loc, ip)


@dsl_user_op
def ld_shared_f32x4(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _floats(out, 4, loc, ip)


@dsl_user_op
def st_shared_b16(addr: Int32, w: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.shared.b16 [$0], h;\n\t}",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_b16(addr: Int64, w: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldmatrix_x4(addr: Int32, trans: bool, *, loc=None, ip=None):
    op = (
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
        if trans
        else "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    )
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        op + " {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _words(out, 4, loc, ip)


@dsl_user_op
def ldmatrix_x2(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _words(out, 2, loc, ip)


@dsl_user_op
def mma_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(v).ir_value(loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _floats(out, 4, loc, ip)


@dsl_user_op
def exp2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16_halves(w: Int32, *, loc=None, ip=None):
    """BF16 pair (element 0 in the low half) -> two FP32 values, exact."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [Int32(w).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 lo, hi;\n\tshl.b32 lo, $2, 16;\n\tand.b32 hi, $2, 0xffff0000;\n\t"
        "mov.b32 $0, lo;\n\tmov.b32 $1, hi;\n\t}",
        "=f,=f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _floats(out, 2, loc, ip)


@dsl_user_op
def shfl_max(v: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 o;\n\tshfl.sync.bfly.b32 o, $1, "
            + str(mask)
            + ", 0x1f, 0xffffffff;\n\tmax.f32 $0, $1, o;\n\t}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_sum(v: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 o;\n\tshfl.sync.bfly.b32 o, $1, "
            + str(mask)
            + ", 0x1f, 0xffffffff;\n\tadd.f32 $0, $1, o;\n\t}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_xor(v: Int32, mask: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(v).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, " + str(mask) + ", 0x1f, 0xffffffff;",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx8(v: Float32, k: int, *, loc=None, ip=None) -> Float32:
    """Lane ``k`` of the caller's aligned group of 8 lanes."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, " + str(k) + ", 0x181f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_async_f32x4(
    addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
        "r,r,f,f,f,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_async_f32x2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b)],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];",
        "r,r,f,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_init_expect(mbar: Int32, tx_bytes: int, *, loc=None, ip=None) -> None:
    """One-arrival mbarrier expecting ``tx_bytes`` (its own arrive done), released to the
    cluster (a cluster barrier must follow before others complete bytes on it)."""
    _asm(
        None,
        [Int32(mbar).ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], 1;\n\t"
        f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], {tx_bytes};\n\t"
        "fence.mbarrier_init.release.cluster;",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait0(mbar: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(mbar).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\t"
        "WAIT${:uid}:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n\t"
        "@!p bra WAIT${:uid};\n\t}",
        "r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def cluster_wait_aligned(*, loc=None, ip=None) -> None:
    _asm(None, [], "barrier.cluster.wait.aligned;", "~{memory}", loc=loc, ip=ip)


class DSparkSplitKVAttention:
    """One compiled launch per (heads, block size, history page size, PDL)."""

    def __init__(self, heads: int, block: int, page_size: int, use_pdl: bool):
        if heads % GROUP_HEADS or not 1 <= block <= BLOCK_STORAGE:
            raise ValueError(f"DSpark split-KV attention: unsupported heads {heads} block {block}")
        if page_size & (page_size - 1):
            raise ValueError(
                f"DSpark split-KV attention: page size {page_size} is not a power of 2"
            )
        self.heads = heads
        self.block = block
        self.page_size = page_size
        self.use_pdl = use_pdl
        self.layout = smem_layout()

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        pages: cute.Pointer,
        draft: cute.Pointer,
        table: cute.Pointer,
        positions: cute.Pointer,
        valid_lens: cute.Pointer,
        capacities: cute.Pointer,
        sink: cute.Pointer,
        freqs: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        page_stride: Int64,
        table_width: Int32,
        table_stride: Int64,
        scale_log2: Float32,
        stream,
    ):
        self.kernel(
            q,
            pages,
            draft,
            table,
            positions,
            valid_lens,
            capacities,
            sink,
            freqs,
            out,
            page_stride,
            table_width,
            table_stride,
            scale_log2,
        ).launch(
            grid=[CLUSTER, rows, 1],
            block=[_THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            smem=self.layout["bytes"] + _KEYS * 4 + 16 * 8 + GROUP_HEADS * 4 + 64 * 4 + 4 * 128,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        pages: cute.Pointer,
        draft: cute.Pointer,
        table: cute.Pointer,
        positions: cute.Pointer,
        valid_lens: cute.Pointer,
        capacities: cute.Pointer,
        sink: cute.Pointer,
        freqs: cute.Pointer,
        out: cute.Pointer,
        page_stride: Int64,
        table_width: Int32,
        table_stride: Int64,
        scale_log2: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        rank, row, _ = cute.arch.block_idx()
        heads: cutlass.Constexpr = self.heads
        block: cutlass.Constexpr = self.block
        groups: cutlass.Constexpr = heads // GROUP_HEADS
        lay = self.layout
        # Row = (request, token, head group); the token's flat row bt = request * block + token.
        group = row % groups
        bt = row // groups
        request = bt // block

        smem = SmemAllocator()
        sBase = smem.allocate_tensor(Uint8, cute.make_layout((lay["bytes"],)), byte_alignment=128)
        sAddr = smem.allocate_tensor(Int64, cute.make_layout((16,)), byte_alignment=16)
        sValid = smem.allocate_tensor(Int32, cute.make_layout((_KEYS,)), byte_alignment=16)
        sSink = smem.allocate_tensor(Float32, cute.make_layout((GROUP_HEADS,)), byte_alignment=16)
        # The token's inverse RoPE cos (32) then sin (32).
        sRope = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        base = Int32(sBase.iterator.toint())
        k_addr = base
        q_addr = base + lay["q"]
        mbar = base + lay["mbar"]

        # partial outputs and (max, sum) pairs complete on two mbarriers, initialized before cluster barrier phase 1
        if tidx == 0:
            mbar_init_expect(mbar, CLUSTER * (lay["block"] - GROUP_HEADS * 8))
            mbar_init_expect(mbar + 8, CLUSTER * GROUP_HEADS * 8)
        cluster_arrive_relaxed()
        if const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
        if tidx < GROUP_HEADS:
            sSink[tidx] = (
                ld_global_f32(Int64(sink.toint()) + Int64(4 * (GROUP_HEADS * group + tidx))) * LOG2E
            )
        # The draft-block tile: rows of the last CTA's block, zero elsewhere (no NaN reaches P V).
        if tidx < 16:
            sValid[16 + tidx] = Int32(0)
            if rank == CLUSTER - 1:
                if tidx < block:
                    sValid[16 + tidx] = Int32(1)
        for i in cutlass.range_constexpr(16 * (HEAD_DIM // 8) // _THREADS):
            c = tidx + _THREADS * i
            r = c // (HEAD_DIM // 8)
            dst = k_addr + (16 + r) * _KEY_ROW + (c % (HEAD_DIM // 8)) * 16
            if rank != CLUSTER - 1 or r >= block:
                st_shared_zero16(dst)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()

        self._load_query(tidx, q, q_addr, bt, group)
        self._load_block(tidx, rank, draft, k_addr, request)
        self._resolve(
            tidx,
            rank,
            request,
            pages,
            table,
            positions,
            valid_lens,
            capacities,
            page_stride,
            table_width,
            table_stride,
            sAddr,
            sValid,
        )
        cute.arch.sync_threads()
        self._load_window(tidx, k_addr, sAddr, sValid)
        if rank == CLUSTER - 1:
            if tidx < 64:
                sRope[tidx] = ld_global_f32(
                    Int64(freqs.toint())
                    + Int64(4) * (Int64(bt) * ROPE_DIM + Int64(2 * (tidx % 32) + tidx // 32))
                )
        cp_async_wait_all()
        cute.arch.sync_threads()
        self._core(
            tidx, rank, k_addr, q_addr, base, sValid, sSink, sRope, out, bt, group, scale_log2
        )

    @cute.jit
    def _load_query(self, tidx, q, q_addr, bt, group):
        """This group's 8 query rows of the token into shared memory."""
        src = Int64(q.toint()) + Int64(2 * HEAD_DIM) * (
            Int64(bt) * self.heads + Int64(GROUP_HEADS * group)
        )
        for i in cutlass.range_constexpr(GROUP_HEADS * (HEAD_DIM // 8) // _THREADS):
            c = tidx + _THREADS * i
            h = c // (HEAD_DIM // 8)
            chunk = c % (HEAD_DIM // 8)
            cp_async16(q_addr + h * _KEY_ROW + chunk * 16, src + Int64(16 * c))

    @cute.jit
    def _load_block(self, tidx, rank, draft, k_addr, request):
        """The last CTA's draft-block rows into key rows 16 .. 16 + block - 1."""
        if rank == CLUSTER - 1:
            src = Int64(draft.toint()) + Int64(2 * HEAD_DIM * BLOCK_STORAGE) * Int64(request)
            for i in cutlass.range_constexpr(BLOCK_STORAGE * (HEAD_DIM // 8) // _THREADS):
                c = tidx + _THREADS * i
                r = c // (HEAD_DIM // 8)
                if r < self.block:
                    cp_async16(
                        k_addr + (16 + r) * _KEY_ROW + (c % (HEAD_DIM // 8)) * 16,
                        src + Int64(16 * c),
                    )

    @cute.jit
    def _resolve(
        self,
        tidx,
        rank,
        request,
        pages,
        table,
        positions,
        valid_lens,
        capacities,
        page_stride,
        table_width,
        table_stride,
        sAddr,
        sValid,
    ):
        """Each of this CTA's 16 window rows (position ``p = r mod 128``): its history row address and whether it is
        attended (among the last ``min(128, length, end)`` positions, below the capacity, on a mapped page)."""
        if tidx < 16:
            r = Int64(16 * rank + tidx)
            end = ld_global_s64(Int64(positions.toint()) + Int64(8) * Int64(request))
            length = ld_global_s64(Int64(valid_lens.toint()) + Int64(8) * Int64(request))
            capacity = ld_global_s64(Int64(capacities.toint()) + Int64(8) * Int64(request))
            span = cutlass.min(cutlass.max(length, Int64(0)), cutlass.min(Int64(WINDOW), end))
            if capacity <= Int64(0):
                span = Int64(0)
            age = (end + Int64(WINDOW - 1) - r) & Int64(WINDOW - 1)
            position = end - Int64(1) - age
            valid = Int32(0)
            addr = Int64(0)
            if age < span:
                if position < capacity:
                    column = position // self.page_size
                    if column < Int64(table_width):
                        page = ld_global_s32(
                            Int64(table.toint())
                            + Int64(4) * (Int64(request) * table_stride + column)
                        )
                        if page >= 0:
                            valid = Int32(1)
                            addr = Int64(pages.toint()) + Int64(2) * (
                                Int64(page) * page_stride
                                + (position % self.page_size) * Int64(HEAD_DIM)
                            )
            sValid[tidx] = valid
            sAddr[tidx] = addr

    @cute.jit
    def _load_window(self, tidx, k_addr, sAddr, sValid):
        """This CTA's 16 window rows into key rows 0 .. 15; rows not attended are zero."""
        for i in cutlass.range_constexpr(16 * (HEAD_DIM // 8) // _THREADS):
            c = tidx + _THREADS * i
            r = c // (HEAD_DIM // 8)
            chunk = c % (HEAD_DIM // 8)
            dst = k_addr + r * _KEY_ROW + chunk * 16
            if sValid[r] != 0:
                cp_async16(dst, sAddr[r] + Int64(16 * chunk))
            else:
                st_shared_zero16(dst)

    @cute.jit
    def _s_chain(self, acc, slot: cutlass.Constexpr, a_row, b_row, chain):
        """Accumulator chain ``chain`` of a key tile's S^T (k steps ``chain + 4i``, in order)
        into ``acc[slot]``."""
        for i in cutlass.range_constexpr(HEAD_DIM // 64):
            j = chain + 4 * i
            qa0, qa1, qa2, qa3 = ldmatrix_x4(a_row + 32 * j, False)
            qb0, qb1 = ldmatrix_x2(b_row + 32 * j)
            r0, r1, r2, r3 = mma_bf16(
                qa0,
                qa1,
                qa2,
                qa3,
                qb0,
                qb1,
                acc[slot, 0],
                acc[slot, 1],
                acc[slot, 2],
                acc[slot, 3],
            )
            acc[slot, 0] = r0
            acc[slot, 1] = r1
            acc[slot, 2] = r2
            acc[slot, 3] = r3

    @cute.jit
    def _rope_back_lanes(self, sRope, pair, odd, wa, wb):
        """A BF16 channel of two heads (``wa``, ``wb``) rotated back by the token's RoPE angle in
        FP32 with one BF16 rounding; the pair partners are lane ``^ 4``'s."""
        own = wa | (wb << 16)
        xa, xb = bf16_halves(own)
        pa, pb = bf16_halves(shfl_xor(own, 4))
        c = sRope[pair]
        s = sRope[32 + pair]
        if odd == 1:
            s = -s
        return bf16_bits(fma_rn(xa, c, mul_rn(pa, s))), bf16_bits(fma_rn(xb, c, mul_rn(pb, s)))

    @cute.jit
    def _core(
        self, tidx, rank, k_addr, q_addr, base, sValid, sSink, sRope, out, bt, group, scale_log2
    ):
        """Keys-as-M attention of the group's 8 heads over this CTA's 32 key rows, then the
        cluster merge of channels ``64 rank .. 64 rank + 63``."""
        kt: cutlass.Constexpr = _KEYS // 16
        lay = self.layout
        prow: cutlass.Constexpr = lay["prow"]
        block: cutlass.Constexpr = lay["block"]
        p_addr = base + lay["p"]
        red_max = base + lay["red"]
        red_sum = red_max + 8 * GROUP_HEADS * 4
        recv_addr = base + lay["recv"]
        mbar = base + lay["mbar"]
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        t = lane % 4
        key_lo = 16 * warp + g
        key_hi = key_lo + 8
        # ---- S^T: chain 0 of tile w on warp w < kt, chains 1-3 of the tiles on the other warps ----
        v0 = Float32(NEG_INF)
        v1 = Float32(NEG_INF)
        v2 = Float32(NEG_INF)
        v3 = Float32(NEG_INF)
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), Float32)
        acc.fill(0.0)
        a_lane = (lane % 16) * _KEY_ROW + 16 * (lane // 16)
        b_row = q_addr + (lane % 8) * _KEY_ROW + 16 * ((lane // 8) % 2)
        if warp < kt:
            self._s_chain(acc, 0, k_addr + 16 * warp * _KEY_ROW + a_lane, b_row, 0)
        v = (warp + 8 - kt) % 8
        if v < 3 * kt:
            self._s_chain(acc, 1, k_addr + 16 * (v // 3) * _KEY_ROW + a_lane, b_row, 1 + v % 3)
        cute.arch.sync_threads()
        # The query rows are no longer read: chains 1-3 pass through them.
        if v < 3 * kt:
            st_shared_f32x4(
                q_addr + v * 512 + lane * 16, acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]
            )
        cute.arch.sync_threads()
        if warp < kt:
            for c in cutlass.range_constexpr(1, 4):
                p0, p1, p2, p3 = ld_shared_f32x4(q_addr + (3 * warp + c - 1) * 512 + lane * 16)
                acc[c, 0] = p0
                acc[c, 1] = p1
                acc[c, 2] = p2
                acc[c, 3] = p3
            v0 = ((acc[0, 0] + acc[1, 0]) + (acc[2, 0] + acc[3, 0])) * scale_log2
            v1 = ((acc[0, 1] + acc[1, 1]) + (acc[2, 1] + acc[3, 1])) * scale_log2
            v2 = ((acc[0, 2] + acc[1, 2]) + (acc[2, 2] + acc[3, 2])) * scale_log2
            v3 = ((acc[0, 3] + acc[1, 3]) + (acc[2, 3] + acc[3, 3])) * scale_log2
            if sValid[key_lo] == 0:
                v0 = Float32(NEG_INF)
                v1 = Float32(NEG_INF)
            if sValid[key_hi] == 0:
                v2 = Float32(NEG_INF)
                v3 = Float32(NEG_INF)
            wm_a = cute.arch.fmax(v0, v2)
            wm_b = cute.arch.fmax(v1, v3)
            for mask in (4, 8, 16):
                wm_a = shfl_max(wm_a, mask)
                wm_b = shfl_max(wm_b, mask)
            if g == 0:
                st_shared_f32(red_max + (warp * 8 + 2 * t) * 4, wm_a)
                st_shared_f32(red_max + (warp * 8 + 2 * t + 1) * 4, wm_b)
        cute.arch.sync_threads()
        # ---- numerators against the CTA's maximum per head; BF16 probabilities ----
        if warp < kt:
            cm_a = Float32(NEG_INF)
            cm_b = Float32(NEG_INF)
            for w in cutlass.range_constexpr(kt):
                cm_a = cute.arch.fmax(cm_a, ld_shared_f32(red_max + (w * 8 + 2 * t) * 4))
                cm_b = cute.arch.fmax(cm_b, ld_shared_f32(red_max + (w * 8 + 2 * t + 1) * 4))
            if cm_a == Float32(NEG_INF):
                cm_a = Float32(0.0)
            if cm_b == Float32(NEG_INF):
                cm_b = Float32(0.0)
            p0 = exp2(v0 - cm_a)
            p1 = exp2(v1 - cm_b)
            p2 = exp2(v2 - cm_a)
            p3 = exp2(v3 - cm_b)
            st_shared_b16(p_addr + (2 * t) * prow + 2 * key_lo, bf16_bits(p0))
            st_shared_b16(p_addr + (2 * t + 1) * prow + 2 * key_lo, bf16_bits(p1))
            st_shared_b16(p_addr + (2 * t) * prow + 2 * key_hi, bf16_bits(p2))
            st_shared_b16(p_addr + (2 * t + 1) * prow + 2 * key_hi, bf16_bits(p3))
            ps_a = p0 + p2
            ps_b = p1 + p3
            for mask in (4, 8, 16):
                ps_a = shfl_sum(ps_a, mask)
                ps_b = shfl_sum(ps_b, mask)
            if g == 0:
                st_shared_f32(red_sum + (warp * 8 + 2 * t) * 4, ps_a)
                st_shared_f32(red_sum + (warp * 8 + 2 * t + 1) * 4, ps_b)
        cute.arch.sync_threads()
        # all mbarriers are initialized (cluster barrier phase 1): push (max, sum), then the partials, when final
        send = recv_addr + rank * block
        cluster_wait_aligned()
        if tidx < GROUP_HEADS:
            hm = Float32(NEG_INF)
            hl = Float32(0.0)
            for w in cutlass.range_constexpr(kt):
                hm = cute.arch.fmax(hm, ld_shared_f32(red_max + (w * 8 + tidx) * 4))
                hl = hl + ld_shared_f32(red_sum + (w * 8 + tidx) * 4)
            for dest in cutlass.range_constexpr(CLUSTER):
                st_async_f32x2(
                    mapa(send + 4 * 32 * 16 + tidx * 8, dest), mapa(mbar + 8, dest), hm, hl
                )
        # ---- O^T for channels 64w .. 64w + 63 over every key row, to their owner (rank w) ----
        oc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), Float32)
        oc.fill(0.0)
        pb = cute.make_rmem_tensor(cute.make_layout((kt, 2), stride=(2, 1)), Int32)
        pb_row = p_addr + (lane % 8) * prow + 16 * ((lane // 8) % 2)
        v_row = k_addr + (lane % 8 + 8 * (lane // 16)) * _KEY_ROW + 16 * ((lane // 8) % 2)
        for ks in cutlass.range_constexpr(kt):
            pb0, pb1 = ldmatrix_x2(pb_row + 32 * ks)
            pb[ks, 0] = pb0
            pb[ks, 1] = pb1
        # In two halves of 32 channels: the first half's bytes travel under the second's MMAs.
        for half in cutlass.range_constexpr(2):
            for ks in cutlass.range_constexpr(kt):
                for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                    pa0, pa1, pa2, pa3 = ldmatrix_x4(
                        v_row + (16 * ks) * _KEY_ROW + 2 * (64 * warp + 16 * i), True
                    )
                    c0, c1, c2, c3 = mma_bf16(
                        pa0,
                        pa1,
                        pa2,
                        pa3,
                        pb[ks, 0],
                        pb[ks, 1],
                        oc[i, 0],
                        oc[i, 1],
                        oc[i, 2],
                        oc[i, 3],
                    )
                    oc[i, 0] = c0
                    oc[i, 1] = c1
                    oc[i, 2] = c2
                    oc[i, 3] = c3
            for i in cutlass.range_constexpr(2 * half, 2 * half + 2):
                st_async_f32x4(
                    mapa(send + (i * 32 + lane) * 16, warp),
                    mapa(mbar, warp),
                    oc[i, 0],
                    oc[i, 1],
                    oc[i, 2],
                    oc[i, 3],
                )
        # Phase 2 (waited at the end): no CTA exits while another may still store into it.
        cluster_arrive_relaxed()
        # ---- per head: the sources' weights against the cluster maximum (with the sink) ----
        mbar_wait0(mbar + 8)
        fac = base + lay["fac"]
        if tidx < 64:
            # A head's 8 sources are one lane octet.
            fh = tidx // 8
            fs_src = tidx % 8
            sink_h = sSink[fh]
            rm, rl = ld_shared_f32x2(recv_addr + fs_src * block + 4 * 32 * 16 + fh * 8)
            top = cute.arch.fmax(sink_h, rm)
            for mask in (1, 2, 4):
                top = shfl_max(top, mask)
            fs = Float32(0.0)
            if rm != Float32(NEG_INF):
                fs = exp2(rm - top)
            st_shared_f32(fac + (fh * 9 + fs_src) * 4, fs)
            part = fs * rl
            den = exp2(sink_h - top)
            for k in cutlass.range_constexpr(8):
                den = den + shfl_idx8(part, k)
            if fs_src == 0:
                st_shared_f32(fac + (fh * 9 + 8) * 4, Float32(1.0) / den)
        cute.arch.sync_threads()
        mbar_wait0(mbar)
        # ---- this CTA's channels 64 rank .. 64 rank + 63 of every head ----
        if tidx < 128:
            ti = tidx // 32
            gg = lane // 4
            tt = lane % 4
            ha = 2 * tt
            hb = ha + 1
            x0 = Float32(0.0)
            x1 = Float32(0.0)
            x2 = Float32(0.0)
            x3 = Float32(0.0)
            for src in cutlass.range_constexpr(CLUSTER):
                fa = ld_shared_f32(fac + (ha * 9 + src) * 4)
                fb = ld_shared_f32(fac + (hb * 9 + src) * 4)
                y0, y1, y2, y3 = ld_shared_f32x4(recv_addr + src * block + (ti * 32 + lane) * 16)
                x0 = x0 + fa * y0
                x1 = x1 + fb * y1
                x2 = x2 + fa * y2
                x3 = x3 + fb * y3
            inv_a = ld_shared_f32(fac + (ha * 9 + 8) * 4)
            inv_b = ld_shared_f32(fac + (hb * 9 + 8) * 4)
            ch = 64 * rank + 16 * ti + gg
            w0 = bf16_bits(x0 * inv_a)
            w1 = bf16_bits(x1 * inv_b)
            w2 = bf16_bits(x2 * inv_a)
            w3 = bf16_bits(x3 * inv_b)
            # The last CTA's channels 448 .. 511 are the RoPE ones.
            if rank == CLUSTER - 1:
                pair = 8 * ti + gg // 2
                w0, w1 = self._rope_back_lanes(sRope, pair, gg % 2, w0, w1)
                w2, w3 = self._rope_back_lanes(sRope, pair + 4, gg % 2, w2, w3)
            out_row = Int64(out.toint()) + Int64(2 * HEAD_DIM) * (
                Int64(bt) * self.heads + Int64(GROUP_HEADS * group)
            )
            st_global_b16(out_row + Int64((ha * HEAD_DIM + ch) * 2), w0)
            st_global_b16(out_row + Int64((hb * HEAD_DIM + ch) * 2), w1)
            st_global_b16(out_row + Int64((ha * HEAD_DIM + ch + 8) * 2), w2)
            st_global_b16(out_row + Int64((hb * HEAD_DIM + ch + 8) * 2), w3)
        cluster_wait_aligned()


DSparkSplitKVAttention.kernel.set_name_prefix(
    DSparkSplitKVAttention.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _sm107(index: int) -> bool:
    # SM107 only; SM100 / SM103 keep their own kernels (the unsplit kernel, SM103's native one).
    return torch.cuda.get_device_capability(index) == (10, 7)


#: Most clusters (one per request, draft token and 8 heads) one launch takes: about one wave.
MAX_CLUSTERS = 24


def dspark_split_kv_applies(batch: int, block: int, heads: int, device: torch.device) -> bool:
    """Whether the split-KV kernel serves this launch (SM107, at most ``MAX_CLUSTERS``)."""
    return (
        device.type == "cuda"
        and _sm107(device.index if device.index is not None else torch.cuda.current_device())
        and heads % GROUP_HEADS == 0
        and 1 <= block <= BLOCK_STORAGE
        and 0 < batch * block * (heads // GROUP_HEADS) <= MAX_CLUSTERS
    )


_COMPILED: dict = {}


def dspark_split_kv_attention(
    q: torch.Tensor,
    draft_block: torch.Tensor,
    kv_pages: torch.Tensor,
    block_tables: torch.Tensor,
    positions: torch.Tensor,
    valid_lengths: torch.Tensor,
    capacities: torch.Tensor,
    attn_sink: torch.Tensor,
    inverse_rope_freqs: torch.Tensor,
    softmax_scale: float,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """``fused_dsv4_dspark_attention``'s inputs (validated by the caller) -> BF16 output like ``q``."""
    import cuda.bindings.driver as cuda

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    batch, block, heads, _ = q.shape
    clusters = batch * block * (heads // GROUP_HEADS)
    if not 0 < clusters <= MAX_CLUSTERS:
        raise ValueError(
            f"DSpark split-KV attention serves 1-{MAX_CLUSTERS} clusters, got {clusters}"
        )
    page_size = kv_pages.shape[1]
    output = torch.empty_like(q)

    def ptr(tensor, dtype, align):
        return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    args = (
        ptr(q, cutlass.BFloat16, 16),
        ptr(kv_pages, cutlass.BFloat16, 16),
        ptr(draft_block, cutlass.BFloat16, 16),
        ptr(block_tables, cutlass.Int32, 4),
        ptr(positions, cutlass.Int64, 8),
        ptr(valid_lengths, cutlass.Int64, 8),
        ptr(capacities, cutlass.Int64, 8),
        ptr(attn_sink, cutlass.Float32, 4),
        ptr(inverse_rope_freqs, cutlass.Float32, 4),
        ptr(output, cutlass.BFloat16, 16),
        Int32(clusters),
        Int64(kv_pages.stride(0)),
        Int32(block_tables.shape[1]),
        Int64(block_tables.stride(0)),
        Float32(softmax_scale * LOG2E),
        cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    key = (q.device.index, heads, block, page_size, use_pdl)
    compiled = _COMPILED.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the DSpark split-KV attention before CUDA Graph capture")
        kernel = DSparkSplitKVAttention(heads, block, page_size, use_pdl)
        compiled = cute.compile(kernel, *args)
        _COMPILED[key] = compiled
    compiled(*args)
    return output


__all__ = [
    "MAX_CLUSTERS",
    "dspark_split_kv_applies",
    "dspark_split_kv_attention",
]
