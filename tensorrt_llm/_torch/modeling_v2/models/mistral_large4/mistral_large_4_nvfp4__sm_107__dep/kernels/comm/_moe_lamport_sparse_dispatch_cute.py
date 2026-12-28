# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): SM107 target-local CuTe DSL sparse-routed Lamport MoE dispatch kernel,
# kept separate from sm_103__dep to tune SM107 212-SM residency and SM100f PTX rules.
"""CuTe DSL sparse-routed Lamport MoE dispatch kernel for SM107 DEP (W <= 16).

Replaces broadcast-to-all-(W-1)-peers payload writes with sparse target-only payload routing:
each local row is read once at full SM residency, its 16 B routing header (``ids``) is pushed
to all peers (actual ``ids`` to the <= 4 target ranks owning selected experts, ``-1`` to
non-targets), and the 3,472 B NVFP4 payload (``codes`` + ``scales`` + ``weights``) is pushed
ONLY to the <= 4 unique target ranks. Receivers poll 16 B ``ids`` headers in warp-parallel
batches and unpack/clear payloads only on local expert hits with zero barriers during payload
polling. Preserves the existing 3-slot ``MoeCommWorkspace`` ring and in-band ``SYNC_ACK``.

All inline PTX is strictly SM100f/SM107-safe (``ld.global.v4.u32``, ``st.relaxed.sys.global.v4.b32``,
``ld.relaxed.sys.global.v4.u32``, ``st.relaxed.sys.global.L2::cache_hint.v4.b32``,
``fence.acq_rel.sys``, ``atom.add.acq_rel.gpu.u32``) with zero SM103a-exclusive instructions.
"""

from __future__ import annotations

import tempfile
import threading
from dataclasses import dataclass

import cuda.bindings.driver as driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

#: Packed two int16 -32768 (0x8000, bf16 -0.0) sentinel words as signed int32 (0x80008000).
_SENTINEL_I32 = -2147450880
#: Packed four int32 -1 (0xFFFFFFFF) words for non-target rows as signed int32.
_NO_HIT_I32 = -1
#: 16-bit sentinel word for multi-round in-band acks.
_SENTINEL_U16 = 0x8000
#: 3-slot rotating Lamport ring.
_SLOTS = 3
#: Default block size (224 = 7 warps; covers all 217 16B payload vectors of H=6144 in 1 pass).
DEFAULT_THREADS = 224
#: Default warp-parallel header polling batch size.
DEFAULT_RECV_BATCH = 8
#: Default store PTX mode for remote peer writes ("relaxed_sys" or "global").
DEFAULT_STORE_MODE = "relaxed_sys"
#: Default poll PTX mode ("relaxed_sys" or "volatile").
DEFAULT_POLL_MODE = "relaxed_sys"

_COMPILED_LOCK = threading.Lock()
_COMPILED_CACHE: dict[tuple, "CompiledSparseDispatch"] = {}


@dsl_user_op
def _ld_global_v4_u32(addr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_global_v2_u32(addr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(2)
    )


@dsl_user_op
def _st_global_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_u32(addr, w0, w1, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_v4_b32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_v4_u32(addr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_relaxed_sys_v4_u32(addr, *, loc=None, ip=None):
    ret = llvm.inline_asm(
        _ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _create_evict_first_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_evict_first_v4_b32(addr, w0, w1, w2, w3, policy, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.L2::cache_hint.v4.b32 [$0], {$1, $2, $3, $4}, $5;",
        "l,r,r,r,r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_u16(addr, val_i32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.relaxed.sys.global.b16 [$0], h;\n\t}",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_u16(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .u16 h;\n\tld.volatile.global.u16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_sys_u16(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .u16 h;\n\tld.relaxed.sys.global.u16 h, [$1];\n\tcvt.u32.u16 $0, h;\n\t}",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scrub_sentinel_b32(word, *, loc=None, ip=None):
    """Replace any 16-bit halfword equal to 0x8000 with 0x0000 in 6 ALU ops, 0 branches."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p0, p1;\n\t.reg .b32 lo, hi, tmp;\n\t"
            "and.b32 lo, $1, 0xffff;\n\t"
            "and.b32 hi, $1, 0xffff0000;\n\t"
            "setp.eq.u32 p0, lo, 0x8000;\n\t"
            "setp.eq.u32 p1, hi, 0x80000000;\n\t"
            "selp.b32 tmp, hi, $1, p0;\n\t"
            "@p1 and.b32 tmp, tmp, 0xffff;\n\t"
            "mov.b32 $0, tmp;\n\t}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _has_sentinel_v4(w0, w1, w2, w3, *, loc=None, ip=None):
    """Return 1 iff any of the eight 16-bit halfwords in (w0, w1, w2, w3) equals 0x8000."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
                cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
                cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
                cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p0, p1, acc;\n\t.reg .b32 lo, hi;\n\t"
            "and.b32 lo, $1, 0xffff;\n\t"
            "and.b32 hi, $1, 0xffff0000;\n\t"
            "setp.eq.u32 p0, lo, 0x8000;\n\t"
            "setp.eq.u32 p1, hi, 0x80000000;\n\t"
            "or.pred acc, p0, p1;\n\t"
            "and.b32 lo, $2, 0xffff;\n\t"
            "and.b32 hi, $2, 0xffff0000;\n\t"
            "setp.eq.u32 p0, lo, 0x8000;\n\t"
            "setp.eq.u32 p1, hi, 0x80000000;\n\t"
            "or.pred p0, p0, p1;\n\t"
            "or.pred acc, acc, p0;\n\t"
            "and.b32 lo, $3, 0xffff;\n\t"
            "and.b32 hi, $3, 0xffff0000;\n\t"
            "setp.eq.u32 p0, lo, 0x8000;\n\t"
            "setp.eq.u32 p1, hi, 0x80000000;\n\t"
            "or.pred p0, p0, p1;\n\t"
            "or.pred acc, acc, p0;\n\t"
            "and.b32 lo, $4, 0xffff;\n\t"
            "and.b32 hi, $4, 0xffff0000;\n\t"
            "setp.eq.u32 p0, lo, 0x8000;\n\t"
            "setp.eq.u32 p1, hi, 0x80000000;\n\t"
            "or.pred p0, p0, p1;\n\t"
            "or.pred acc, acc, p0;\n\t"
            "selp.u32 $0, 1, 0, acc;\n\t}",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu_i32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.s32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_release_gpu_i32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_gpu_i32(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.add.acq_rel.gpu.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def payload_base_bytes_for(max_rows: int) -> int:
    """Return 128 B-aligned byte offset of the payload section within one peer's slot region."""
    return ((int(max_rows) * 16 + 127) // 128) * 128


def payload_v4_for(hidden: int) -> tuple[int, int, int]:
    """Return ``(codes_v4, scales_v4, payload_v4)`` 16 B vector counts for ``hidden`` (topk=4)."""
    codes_v4 = int(hidden) // 32
    scales_v4 = int(hidden) // 256
    return codes_v4, scales_v4, codes_v4 + scales_v4 + 1


class LamportMoeSparseDispatchCuteKernel:
    """Sparse-routed Lamport MoE dispatch kernel for SM107 DEP (topk=4, world <= 16)."""

    def __init__(
        self,
        *,
        hidden: int,
        world: int,
        local_experts: int,
        sync_ack: bool,
        threads: int = DEFAULT_THREADS,
        recv_batch: int = DEFAULT_RECV_BATCH,
        store_mode: str = DEFAULT_STORE_MODE,
        poll_mode: str = DEFAULT_POLL_MODE,
        use_pdl: bool = True,
    ):
        assert 2 <= world <= 16
        assert hidden % 256 == 0
        assert local_experts > 0
        assert threads in (128, 224, 256)
        assert 1 <= recv_batch <= 32
        assert store_mode in ("relaxed_sys", "global")
        assert poll_mode in ("volatile", "relaxed_sys")
        self.hidden = int(hidden)
        self.world = int(world)
        self.local_experts = int(local_experts)
        self.num_experts = self.world * self.local_experts
        self.sync_ack = bool(sync_ack)
        self.threads = int(threads)
        self.recv_batch = int(recv_batch)
        self.store_mode = str(store_mode)
        self.poll_mode = str(poll_mode)
        self.use_pdl = bool(use_pdl)
        self.codes_v4, self.scales_v4, self.payload_v4 = payload_v4_for(self.hidden)
        self.payload_bytes = self.payload_v4 * 16
        self.codes_row_bytes = self.codes_v4 * 16
        self.scales_row_bytes = self.scales_v4 * 16
        self.vecs_per_thread = (self.payload_v4 + self.threads - 1) // self.threads

    @cute.jit
    def _peer_store_v4(self, addr, w0, w1, w2, w3):
        if cutlass.const_expr(self.store_mode == "relaxed_sys"):
            _st_relaxed_sys_v4_b32(addr, w0, w1, w2, w3)
        else:
            _st_global_v4_u32(addr, w0, w1, w2, w3)

    @cute.jit
    def _poll_v4(self, addr):
        if cutlass.const_expr(self.poll_mode == "relaxed_sys"):
            w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
            while _has_sentinel_v4(w0, w1, w2, w3) != cutlass.Int32(0):
                w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
            return w0, w1, w2, w3
        w0, w1, w2, w3 = _ld_volatile_v4_u32(addr)
        while _has_sentinel_v4(w0, w1, w2, w3) != cutlass.Int32(0):
            w0, w1, w2, w3 = _ld_volatile_v4_u32(addr)
        return w0, w1, w2, w3

    @cute.jit
    def _expert_owner(self, eid):
        owner = cutlass.Int32(-1)
        if (eid >= cutlass.Int32(0)) & (eid < cutlass.Int32(self.num_experts)):
            owner = eid // cutlass.Int32(self.local_experts)
        return owner

    @cute.kernel
    def kernel(
        self,
        codes: cute.Tensor,
        scales: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        out_codes: cute.Tensor,
        out_scales: cute.Tensor,
        out_ids: cute.Tensor,
        out_weights: cute.Tensor,
        buf: cute.Tensor,
        peers: cute.Tensor,
        state: cute.Tensor,
        rank: cutlass.Int32,
        c0: cutlass.Int32,
        c1: cutlass.Int32,
        c2: cutlass.Int32,
        c3: cutlass.Int32,
        c4: cutlass.Int32,
        c5: cutlass.Int32,
        c6: cutlass.Int32,
        c7: cutlass.Int32,
        c8: cutlass.Int32,
        c9: cutlass.Int32,
        c10: cutlass.Int32,
        c11: cutlass.Int32,
        c12: cutlass.Int32,
        c13: cutlass.Int32,
        c14: cutlass.Int32,
        c15: cutlass.Int32,
        region_bytes: cutlass.Int64,
        row_off: cutlass.Int32,
        tile_rows: cutlass.Int32,
        round_widest: cutlass.Int32,
        ack_off_bytes: cutlass.Int64,
        payload_base_bytes: cutlass.Int64,
        programs: cutlass.Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        zero = cutlass.Int32(0)
        neg_one = cutlass.Int32(-1)
        sentinel_u32 = cutlass.Int32(_SENTINEL_I32)
        no_hit_u32 = cutlass.Int32(_NO_HIT_I32)

        smem = SmemAllocator()
        s_peers = smem.allocate_tensor(cutlass.Int64, cute.make_layout((16,)), 16)
        s_rcount = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        s_roffset = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        hit_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.recv_batch, 3)), 16)

        if tid < cutlass.Int32(self.world):
            s_peers[tid] = peers[tid]

        if tid == zero:
            c_vals = (c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15)
            running = zero
            for p in cutlass.range_constexpr(self.world):
                cp = c_vals[p]
                rem = cp - row_off
                rc = rem
                if rc < zero:
                    rc = zero
                if rc > tile_rows:
                    rc = tile_rows
                s_rcount[p] = rc
                s_roffset[p] = running + row_off
                running = running + cp

        cute.arch.barrier()

        state_base = state.iterator.toint()
        slot = _ld_acquire_gpu_i32(state_base)
        slot_base_bytes = cutlass.Int64(slot) * cutlass.Int64(self.world) * region_bytes
        rank_region_off = slot_base_bytes + cutlass.Int64(rank) * region_bytes

        codes_base = codes.iterator.toint()
        scales_base = scales.iterator.toint()
        ids_base = ids.iterator.toint()
        weights_base = weights.iterator.toint()
        out_codes_base = out_codes.iterator.toint()
        out_scales_base = out_scales.iterator.toint()
        out_ids_base = out_ids.iterator.toint()
        out_weights_base = out_weights.iterator.toint()
        buf_base = buf.iterator.toint()

        evict_policy = _create_evict_first_policy()
        rem_peers = cutlass.Int32(self.world - 1)

        # Optional multi-round / 0-row in-band ack send (parallel across W-1 threads on CTA 0).
        if cutlass.const_expr(self.sync_ack):
            if pid == zero:
                if tid < rem_peers:
                    ack_peer = (rank + cutlass.Int32(1) + tid) % cutlass.Int32(self.world)
                    _st_relaxed_sys_u16(
                        s_peers[ack_peer] + rank_region_off + ack_off_bytes,
                        zero,
                    )

        # Phase 1: Single-read local row send (16 B ids to all W-1 peers; payload ONLY to <=4 targets).
        n_own = s_rcount[rank]
        own_out_base = s_roffset[rank]
        j = pid
        while j < n_own:
            in_row = cutlass.Int64(row_off + j)
            id0_raw, id1_raw, id2_raw, id3_raw = _ld_global_v4_u32(
                ids_base + in_row * cutlass.Int64(16)
            )
            id0 = _scrub_sentinel_b32(id0_raw)
            id1 = _scrub_sentinel_b32(id1_raw)
            id2 = _scrub_sentinel_b32(id2_raw)
            id3 = _scrub_sentinel_b32(id3_raw)

            p0 = self._expert_owner(id0)
            p1 = self._expert_owner(id1)
            p2 = self._expert_owner(id2)
            p3 = self._expert_owner(id3)

            # Deduplicate <=4 target ranks in registers.
            t0 = p0
            t1 = p1
            if t1 == t0:
                t1 = neg_one
            t2 = p2
            if (t2 == t0) | (t2 == t1):
                t2 = neg_one
            t3 = p3
            if (t3 == t0) | (t3 == t1) | (t3 == t2):
                t3 = neg_one

            self_hit = (t0 == rank) | (t1 == rank) | (t2 == rank) | (t3 == rank)
            rt0 = neg_one
            if (t0 >= zero) & (t0 != rank):
                rt0 = t0
            rt1 = neg_one
            if (t1 >= zero) & (t1 != rank):
                rt1 = t1
            rt2 = neg_one
            if (t2 >= zero) & (t2 != rank):
                rt2 = t2
            rt3 = neg_one
            if (t3 >= zero) & (t3 != rank):
                rt3 = t3

            # Push 16 B ids header to all W-1 remote peers immediately (parallel across W-1 threads).
            if tid < rem_peers:
                peer = (rank + cutlass.Int32(1) + tid) % cutlass.Int32(self.world)
                hdr_off = rank_region_off + cutlass.Int64(j) * cutlass.Int64(16)
                peer_hdr_addr = s_peers[peer] + hdr_off
                peer_is_target = (peer == rt0) | (peer == rt1) | (peer == rt2) | (peer == rt3)
                if peer_is_target:
                    self._peer_store_v4(peer_hdr_addr, id0, id1, id2, id3)
                else:
                    self._peer_store_v4(
                        peer_hdr_addr, no_hit_u32, no_hit_u32, no_hit_u32, no_hit_u32
                    )

            # Write local output ids header on thread 0.
            out_row = cutlass.Int64(own_out_base + j)
            if tid == zero:
                if self_hit:
                    _st_global_v4_u32(
                        out_ids_base + out_row * cutlass.Int64(16), id0, id1, id2, id3
                    )
                else:
                    _st_global_v4_u32(
                        out_ids_base + out_row * cutlass.Int64(16),
                        no_hit_u32,
                        no_hit_u32,
                        no_hit_u32,
                        no_hit_u32,
                    )

            # Load local payload ONCE and write ONLY to <=4 remote targets (+ local out on self_hit).
            any_target = self_hit | (rt0 >= zero) | (rt1 >= zero) | (rt2 >= zero) | (rt3 >= zero)
            if any_target:
                row_payload_off = (
                    rank_region_off
                    + payload_base_bytes
                    + cutlass.Int64(j) * cutlass.Int64(self.payload_bytes)
                )
                for step in cutlass.range_constexpr(self.vecs_per_thread):
                    vec_idx = tid + cutlass.Int32(step * self.threads)
                    if vec_idx < cutlass.Int32(self.payload_v4):
                        v0 = zero
                        v1 = zero
                        v2 = zero
                        v3 = zero
                        if vec_idx < cutlass.Int32(self.codes_v4):
                            src_off = in_row * cutlass.Int64(self.codes_row_bytes) + cutlass.Int64(
                                vec_idx * cutlass.Int32(16)
                            )
                            v0, v1, v2, v3 = _ld_global_v4_u32(codes_base + src_off)
                        elif vec_idx < cutlass.Int32(self.codes_v4 + self.scales_v4):
                            sc_vec = vec_idx - cutlass.Int32(self.codes_v4)
                            src_off = in_row * cutlass.Int64(self.scales_row_bytes) + cutlass.Int64(
                                sc_vec * cutlass.Int32(16)
                            )
                            v0, v1, v2, v3 = _ld_global_v4_u32(scales_base + src_off)
                        else:
                            v0, v1 = _ld_global_v2_u32(weights_base + in_row * cutlass.Int64(8))
                            v2 = zero
                            v3 = zero

                        v0 = _scrub_sentinel_b32(v0)
                        v1 = _scrub_sentinel_b32(v1)
                        v2 = _scrub_sentinel_b32(v2)
                        v3 = _scrub_sentinel_b32(v3)

                        vec_off = row_payload_off + cutlass.Int64(vec_idx * cutlass.Int32(16))
                        if rt0 >= zero:
                            self._peer_store_v4(s_peers[rt0] + vec_off, v0, v1, v2, v3)
                        if rt1 >= zero:
                            self._peer_store_v4(s_peers[rt1] + vec_off, v0, v1, v2, v3)
                        if rt2 >= zero:
                            self._peer_store_v4(s_peers[rt2] + vec_off, v0, v1, v2, v3)
                        if rt3 >= zero:
                            self._peer_store_v4(s_peers[rt3] + vec_off, v0, v1, v2, v3)

                        if self_hit:
                            if vec_idx < cutlass.Int32(self.codes_v4):
                                dst_off = out_row * cutlass.Int64(
                                    self.codes_row_bytes
                                ) + cutlass.Int64(vec_idx * cutlass.Int32(16))
                                _st_global_v4_u32(out_codes_base + dst_off, v0, v1, v2, v3)
                            elif vec_idx < cutlass.Int32(self.codes_v4 + self.scales_v4):
                                sc_vec = vec_idx - cutlass.Int32(self.codes_v4)
                                dst_off = out_row * cutlass.Int64(
                                    self.scales_row_bytes
                                ) + cutlass.Int64(sc_vec * cutlass.Int32(16))
                                _st_global_v4_u32(out_scales_base + dst_off, v0, v1, v2, v3)
                            else:
                                _st_global_v2_u32(
                                    out_weights_base + out_row * cutlass.Int64(8), v0, v1
                                )
            j = j + programs

        # Phase 2: Coalesced warp-parallel 16 B ids header polling + zero-barrier hit payload unpack.
        lo_exp = rank * cutlass.Int32(self.local_experts)
        hi_exp = lo_exp + cutlass.Int32(self.local_experts)
        peer_batches = (round_widest + cutlass.Int32(self.recv_batch - 1)) // cutlass.Int32(
            self.recv_batch
        )
        num_batches = rem_peers * peer_batches

        batch_idx = pid
        while batch_idx < num_batches:
            q = (batch_idx % rem_peers + cutlass.Int32(1) + rank) % cutlass.Int32(self.world)
            rj_base = (batch_idx // rem_peers) * cutlass.Int32(self.recv_batch)
            if tid < cutlass.Int32(self.recv_batch):
                rj = rj_base + tid
                hit_q = neg_one
                hit_j = zero
                hit_r = zero
                if rj < s_rcount[q]:
                    hdr_addr = (
                        buf_base
                        + slot_base_bytes
                        + cutlass.Int64(q) * region_bytes
                        + cutlass.Int64(rj) * cutlass.Int64(16)
                    )
                    h0, h1, h2, h3 = self._poll_v4(hdr_addr)
                    out_r = s_roffset[q] + rj
                    _st_global_v4_u32(
                        out_ids_base + cutlass.Int64(out_r) * cutlass.Int64(16),
                        h0,
                        h1,
                        h2,
                        h3,
                    )
                    _st_evict_first_v4_b32(
                        hdr_addr,
                        sentinel_u32,
                        sentinel_u32,
                        sentinel_u32,
                        sentinel_u32,
                        evict_policy,
                    )
                    is_hit = (
                        ((h0 >= lo_exp) & (h0 < hi_exp))
                        | ((h1 >= lo_exp) & (h1 < hi_exp))
                        | ((h2 >= lo_exp) & (h2 < hi_exp))
                        | ((h3 >= lo_exp) & (h3 < hi_exp))
                    )
                    if is_hit:
                        hit_q = q
                        hit_j = rj
                        hit_r = out_r
                hit_meta[tid, 0] = hit_q
                hit_meta[tid, 1] = hit_j
                hit_meta[tid, 2] = hit_r

            cute.arch.barrier()

            for h in cutlass.range_constexpr(self.recv_batch):
                hq = hit_meta[h, 0]
                if hq >= zero:
                    hj = hit_meta[h, 1]
                    hr = cutlass.Int64(hit_meta[h, 2])
                    peer_payload_base = (
                        buf_base
                        + slot_base_bytes
                        + cutlass.Int64(hq) * region_bytes
                        + payload_base_bytes
                        + cutlass.Int64(hj) * cutlass.Int64(self.payload_bytes)
                    )
                    for step in cutlass.range_constexpr(self.vecs_per_thread):
                        vec_idx = tid + cutlass.Int32(step * self.threads)
                        if vec_idx < cutlass.Int32(self.payload_v4):
                            src_addr = peer_payload_base + cutlass.Int64(
                                vec_idx * cutlass.Int32(16)
                            )
                            v0, v1, v2, v3 = self._poll_v4(src_addr)
                            if vec_idx < cutlass.Int32(self.codes_v4):
                                dst_off = hr * cutlass.Int64(self.codes_row_bytes) + cutlass.Int64(
                                    vec_idx * cutlass.Int32(16)
                                )
                                _st_global_v4_u32(out_codes_base + dst_off, v0, v1, v2, v3)
                            elif vec_idx < cutlass.Int32(self.codes_v4 + self.scales_v4):
                                sc_vec = vec_idx - cutlass.Int32(self.codes_v4)
                                dst_off = hr * cutlass.Int64(self.scales_row_bytes) + cutlass.Int64(
                                    sc_vec * cutlass.Int32(16)
                                )
                                _st_global_v4_u32(out_scales_base + dst_off, v0, v1, v2, v3)
                            else:
                                _st_global_v2_u32(out_weights_base + hr * cutlass.Int64(8), v0, v1)
                            _st_evict_first_v4_b32(
                                src_addr,
                                sentinel_u32,
                                sentinel_u32,
                                sentinel_u32,
                                sentinel_u32,
                                evict_policy,
                            )

            cute.arch.barrier()
            batch_idx = batch_idx + programs

        # Optional multi-round / 0-row in-band ack receive (parallel across W-1 threads on CTA 0).
        if cutlass.const_expr(self.sync_ack):
            if pid == zero:
                if tid < rem_peers:
                    ack_peer = (rank + cutlass.Int32(1) + tid) % cutlass.Int32(self.world)
                    ack_addr = (
                        buf_base
                        + slot_base_bytes
                        + cutlass.Int64(ack_peer) * region_bytes
                        + ack_off_bytes
                    )
                    if cutlass.const_expr(self.poll_mode == "relaxed_sys"):
                        av = _ld_relaxed_sys_u16(ack_addr)
                        while av == cutlass.Int32(_SENTINEL_U16):
                            av = _ld_relaxed_sys_u16(ack_addr)
                    else:
                        av = _ld_volatile_u16(ack_addr)
                        while av == cutlass.Int32(_SENTINEL_U16):
                            av = _ld_volatile_u16(ack_addr)
                    _st_relaxed_sys_u16(ack_addr, cutlass.Int32(_SENTINEL_U16))

        # Every thread fences its own system-scope peer stores and sentinel clears before
        # CTA synchronization so all warps reach system coherence prior to slot rotation.
        _fence_acq_rel_sys()
        cute.arch.barrier()

        # Last-CTA 3-slot ring rotation and PDL dependent launch (tid 0 only, after state publish).
        if tid == zero:
            arrived = _atom_add_acq_rel_gpu_i32(state_base + cutlass.Int64(4), cutlass.Int32(1))
            if arrived + cutlass.Int32(1) == programs:
                _st_release_gpu_i32(state_base + cutlass.Int64(4), zero)
                next_slot = slot + cutlass.Int32(1)
                if next_slot >= cutlass.Int32(_SLOTS):
                    next_slot = zero
                _st_release_gpu_i32(state_base, next_slot)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        codes: cute.Tensor,
        scales: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        out_codes: cute.Tensor,
        out_scales: cute.Tensor,
        out_ids: cute.Tensor,
        out_weights: cute.Tensor,
        buf: cute.Tensor,
        peers: cute.Tensor,
        state: cute.Tensor,
        rank: cutlass.Int32,
        c0: cutlass.Int32,
        c1: cutlass.Int32,
        c2: cutlass.Int32,
        c3: cutlass.Int32,
        c4: cutlass.Int32,
        c5: cutlass.Int32,
        c6: cutlass.Int32,
        c7: cutlass.Int32,
        c8: cutlass.Int32,
        c9: cutlass.Int32,
        c10: cutlass.Int32,
        c11: cutlass.Int32,
        c12: cutlass.Int32,
        c13: cutlass.Int32,
        c14: cutlass.Int32,
        c15: cutlass.Int32,
        region_bytes: cutlass.Int64,
        row_off: cutlass.Int32,
        tile_rows: cutlass.Int32,
        round_widest: cutlass.Int32,
        ack_off_bytes: cutlass.Int64,
        payload_base_bytes: cutlass.Int64,
        programs: cutlass.Int32,
        stream: driver.CUstream,
    ):
        self.kernel(
            codes,
            scales,
            ids,
            weights,
            out_codes,
            out_scales,
            out_ids,
            out_weights,
            buf,
            peers,
            state,
            rank,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            c8,
            c9,
            c10,
            c11,
            c12,
            c13,
            c14,
            c15,
            region_bytes,
            row_off,
            tile_rows,
            round_widest,
            ack_off_bytes,
            payload_base_bytes,
            programs,
        ).launch(
            grid=(programs, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


LamportMoeSparseDispatchCuteKernel.kernel.set_name_prefix(
    LamportMoeSparseDispatchCuteKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@dataclass(frozen=True)
class CompiledSparseDispatch:
    """Compiled TVM-FFI launcher plus hardware residency metadata from its CUBIN."""

    launch: object
    sm_count: int
    max_blocks_per_sm: int
    num_regs: int
    local_size_bytes: int
    shared_size_bytes: int
    threads: int
    recv_batch: int

    @property
    def max_resident_ctas(self) -> int:
        return max(1, self.sm_count * self.max_blocks_per_sm)


def _query_cubin_metrics(cubin: bytes | None, threads: int) -> tuple[int, int, int, int]:
    """Return ``(max_blocks_per_sm, num_regs, local_size_bytes, shared_size_bytes)``."""
    if not cubin:
        return 1, -1, -1, -1
    lib = None
    try:
        err, lib = driver.cuLibraryLoadData(cubin, None, None, 0, None, None, 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            return 1, -1, -1, -1
        err, kernels = driver.cuLibraryEnumerateKernels(1, lib)
        if err != driver.CUresult.CUDA_SUCCESS or not kernels:
            return 1, -1, -1, -1
        err, fn = driver.cuKernelGetFunction(kernels[0])
        if err != driver.CUresult.CUDA_SUCCESS:
            return 1, -1, -1, -1
        err, num_regs = driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn
        )
        num_regs = int(num_regs) if err == driver.CUresult.CUDA_SUCCESS else -1
        err, local_bytes = driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn
        )
        local_bytes = int(local_bytes) if err == driver.CUresult.CUDA_SUCCESS else -1
        err, shared_bytes = driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn
        )
        shared_bytes = int(shared_bytes) if err == driver.CUresult.CUDA_SUCCESS else -1
        err, max_blocks = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, int(threads), 0)
        max_blocks = max(1, int(max_blocks)) if err == driver.CUresult.CUDA_SUCCESS else 1
        return max_blocks, num_regs, local_bytes, shared_bytes
    finally:
        if lib is not None:
            driver.cuLibraryUnload(lib)


def get_compiled_sparse_dispatch(
    device_id: int,
    *,
    hidden: int,
    world: int,
    local_experts: int,
    sync_ack: bool,
    threads: int = DEFAULT_THREADS,
    recv_batch: int = DEFAULT_RECV_BATCH,
    store_mode: str = DEFAULT_STORE_MODE,
    poll_mode: str = DEFAULT_POLL_MODE,
    use_pdl: bool = True,
) -> CompiledSparseDispatch:
    """Compile (or fetch cached) CuTe DSL sparse Lamport dispatch kernel for ``device_id``."""
    key = (
        int(device_id),
        int(hidden),
        int(world),
        int(local_experts),
        bool(sync_ack),
        int(threads),
        int(recv_batch),
        str(store_mode),
        str(poll_mode),
        bool(use_pdl),
    )
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    with _COMPILED_LOCK:
        cached = _COMPILED_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.cuda.device(device_id):

            def fake_u8():
                return make_fake_compact_tensor(cutlass.Uint8, (cute.sym_int(),), assumed_align=16)

            def fake_u8_8():
                return make_fake_compact_tensor(cutlass.Uint8, (cute.sym_int(),), assumed_align=8)

            fake_peers = make_fake_compact_tensor(
                cutlass.Int64, (cute.sym_int(),), assumed_align=16
            )
            fake_state = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=8)
            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            kernel = LamportMoeSparseDispatchCuteKernel(
                hidden=hidden,
                world=world,
                local_experts=local_experts,
                sync_ack=sync_ack,
                threads=threads,
                recv_batch=recv_batch,
                store_mode=store_mode,
                poll_mode=poll_mode,
                use_pdl=use_pdl,
            )
            i32 = cutlass.Int32(0)
            i64 = cutlass.Int64(0)
            with tempfile.TemporaryDirectory() as dump_dir:
                launch = cute.compile(
                    kernel,
                    fake_u8(),
                    fake_u8(),
                    fake_u8(),
                    fake_u8_8(),
                    fake_u8(),
                    fake_u8(),
                    fake_u8(),
                    fake_u8_8(),
                    fake_u8(),
                    fake_peers,
                    fake_state,
                    i32,
                    *(i32 for _ in range(16)),
                    i64,
                    i32,
                    i32,
                    i32,
                    i64,
                    i64,
                    i32,
                    fake_stream,
                    options=f"--enable-tvm-ffi --dump-dir={dump_dir} --keep-cubin",
                )
            cubin = getattr(getattr(launch, "artifacts", None), "CUBIN", None)
            max_blocks, num_regs, local_bytes, shared_bytes = _query_cubin_metrics(cubin, threads)
            sm_count = int(torch.cuda.get_device_properties(device_id).multi_processor_count)
            compiled = CompiledSparseDispatch(
                launch=launch,
                sm_count=sm_count,
                max_blocks_per_sm=max_blocks,
                num_regs=num_regs,
                local_size_bytes=local_bytes,
                shared_size_bytes=shared_bytes,
                threads=int(threads),
                recv_batch=int(recv_batch),
            )
        _COMPILED_CACHE[key] = compiled
        return compiled
