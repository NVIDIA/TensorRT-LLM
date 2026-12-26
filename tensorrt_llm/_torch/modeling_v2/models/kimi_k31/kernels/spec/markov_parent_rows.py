# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Concurrent sampling of likely DSpark transition rows, with exact fallback on every miss."""

from __future__ import annotations

import functools

from cutlass._mlir.dialects import llvm
from cutlass._mlir.extras import types as T

from . import k31_markov_cluster_push as base
from .k31_markov_cluster_push import (
    Float32,
    Int32,
    Int64,
    _asm,
    _cuda,
    _iv,
    _lam,
    _ld_i32,
    _ld_i64,
    _lmr,
    cute,
    cutlass,
    dsl_user_op,
    torch,
    utils,
)
from .lookup_markov import K31LookupSampledMarkovKernel, _step_progress

_EXCHANGE_BYTES = 3 * 16 * 10 * 16
_SCORE_ROW_BYTES = 10240 * 4


# Branch 7 is the second candidate for position zero. Only the verified anchor
# can precede that position, so its ten score-ready words are never published.
_MISS_BASE = 15 + 7 * 10


@dsl_user_op
def _await_token(address: Int64, wait_for_miss: bool = False, *, loc=None, ip=None) -> Int32:
    """Acquire a single-assignment local ticket, including the preceding workspace rotation."""
    # Future positions can wait through several full exchanges. Only the final
    # acquire passes the token to a reader; polling never consumes payload.
    probe = (
        "ld.relaxed.gpu.global.u32 v, [$1]; setp.eq.u32 p, v, 0; @p bra L; "
        if wait_for_miss
        else ""
    )
    return Int32(
        _asm(
            T.i32(),
            [base._lv(address, loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b32 v; L: "
            + probe
            + "ld.acquire.gpu.global.u32 v, [$1]; setp.eq.u32 p, v, 0; @p bra L; "
            "not.b32 $0, v; }",
            "=r,l",
            se=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _other_parent(x, anchor, lane, min_support, *, loc=None, ip=None):
    result = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            _iv(x, loc=loc, ip=ip),
            _iv(anchor, loc=loc, ip=ip),
            _iv(lane, loc=loc, ip=ip),
            _iv(min_support, loc=loc, ip=ip),
        ],
        "{.reg .pred v,a,in8,other,enable,good; .reg .b32 bits,n,key,best,at,alt,nb,am,match,support,ok;"
        "match.any.sync.b32 bits,$2,0xffffffff; and.b32 bits,bits,255; popc.b32 n,bits;"
        "setp.lt.u32 in8,$4,8; setp.ne.s32 other,$2,$3; and.pred enable,in8,other;"
        "shl.b32 key,n,3; sub.u32 at,7,$4; add.u32 key,key,at; selp.u32 key,key,0,enable;"
        "redux.sync.max.u32 best,key,0xffffffff; and.b32 at,best,7; sub.u32 at,7,at;"
        "shfl.sync.idx.b32 alt,$2,at,31,0xffffffff; setp.ne.u32 other,best,0; selp.b32 $0,alt,$3,other;"
        "setp.eq.s32 a,$2,$3; vote.sync.ballot.b32 am,a,0xffffffff; and.b32 am,am,255; popc.b32 am,am;"
        "shr.u32 nb,best,3; add.u32 support,am,nb; setp.ge.u32 good,support,$5;"
        "setp.lt.u32 v,$2,163840; vote.sync.ballot.b32 match,v,0xffffffff; and.b32 ok,match,255;"
        "setp.eq.u32 v,ok,255; and.pred good,good,v; setp.lt.u32 v,$3,163840;"
        "and.pred good,good,v; selp.u32 $1,1,0,good;}",
        "=&r,=&r,r,r,r,r",
        se=True,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), result, [j], loc=loc, ip=ip)) for j in range(2))


class K31PositionMarkovKernel(K31LookupSampledMarkovKernel):
    """Evaluate each prospective parent independently and replay the exact sampled chain."""

    def __init__(self, config, history_i64: bool):
        super().__init__(config)
        self.history_i64 = history_i64

    @cute.jit
    def _select_position(
        self,
        step: Int32,
        bx: Int32,
        lane: Int32,
        progress: Int64,
        anchor: Int32,
        other: Int32,
        usable: cutlass.Boolean,
        state: Int32,
    ) -> None:
        """Resolve this position using only the released prefix of the sampled chain."""
        previous = anchor
        winner = Int32(0)
        if usable:
            # Lanes 0..6 and 8..13 hold the two possible transitions in registers.
            # Their publishers depend only on the verified block, never on these readers.
            candidate = Int32(0)
            if (lane <= step) | ((lane > 7) & (lane <= step + 7) & (other != anchor)):
                candidate = _await_token(progress + Int64(1 + lane) * 4)
            for pos in cutlass.range(step, unroll=1):
                branch = pos + cutlass.select_(previous == anchor, Int32(0), Int32(7))
                selected = cute.arch.shuffle_sync(candidate, branch)
                if (previous != anchor) & (previous != other):
                    if lane == 0:
                        selected = _await_token(progress + Int64(_MISS_BASE + pos) * 4, True)
                    selected = cute.arch.shuffle_sync(selected, 0)
                previous = selected
            branch = step + cutlass.select_(previous == anchor, Int32(0), Int32(7))
            winner = cute.arch.shuffle_sync(candidate, branch)
            if cutlass.const_expr(self.store_scaled):
                if (lane == 0) & ((previous == anchor) | (previous == other)):
                    _step_progress(progress + Int64(15 + branch * 10 + bx) * 4, Int32(1), False)
        else:
            if (step != 0) & (lane == 0):
                previous = _await_token(progress + Int64(_MISS_BASE + step - 1) * 4, True)
        if lane == 0:
            _lmr._sts_i32(state, previous)
            _lmr._sts_i32(state + 4, winner)

    @cute.jit
    def __call__(
        self,
        prev: Int64,
        weight: Int64,
        logits: Int64,
        logstep: Int64,
        out: Int64,
        outstep: Int64,
        osl: Int64,
        slots: Int64,
        pad: Int64,
        temp: Int64,
        seed: Int64,
        off: Int64,
        offstride: Int64,
        delta: Int64,
        span: Int64,
        uc: Int64,
        mc: Int64,
        flags: Int64,
        progress: Int64,
        toks: Int64,
        norm: Int64,
        ts: Int32,
        ns: Int32,
        rank: Int32,
        dummy: Int32,
        gt: Float32,
        history: Int64,
        private_uc: Int64,
        private_mc: Int64,
        private_flags: Int64,
        answers: Int64,
        moments: Int64,
        branch_logits: Int64,
        stream: _cuda.CUstream,
    ):
        self.kernel(
            prev,
            weight,
            logits,
            logstep,
            out,
            outstep,
            osl,
            slots,
            pad,
            temp,
            seed,
            off,
            offstride,
            delta,
            span,
            uc,
            mc,
            flags,
            progress,
            toks,
            norm,
            ts,
            ns,
            rank,
            dummy,
            gt,
            history,
            private_uc,
            private_mc,
            private_flags,
            answers,
            moments,
            branch_logits,
        ).launch(
            grid=(10, 7, 2),
            block=(256, 1, 1),
            smem=3456,
            stream=stream,
            cooperative=True,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        prev: Int64,
        weight: Int64,
        logits: Int64,
        logstep: Int64,
        out: Int64,
        outstep: Int64,
        osl: Int64,
        slots: Int64,
        pad: Int64,
        temp: Int64,
        seed: Int64,
        off: Int64,
        offstride: Int64,
        delta: Int64,
        span: Int64,
        uc: Int64,
        mc: Int64,
        flags: Int64,
        progress: Int64,
        toks: Int64,
        norm: Int64,
        ts: Int32,
        ns: Int32,
        rank: Int32,
        dummy: Int32,
        gt: Float32,
        history: Int64,
        private_uc: Int64,
        private_mc: Int64,
        private_flags: Int64,
        answers: Int64,
        moments: Int64,
        branch_logits: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, which_step, domain = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arena = utils.SmemAllocator()
        stat = arena.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        fin = arena.allocate_tensor(Int32, cute.make_layout((700,)), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        prepared = self._prepare_position(
            logits + Int64(which_step) * logstep, bx * 256 + tid, slots, pad, dummy, temp, gt
        )
        anchor = Int32(_ld_i64(prev)) if cutlass.const_expr(self.prev_i64) else _ld_i32(prev)
        token_index = lane & 7
        if cutlass.const_expr(self.history_i64):
            past = Int32(_ld_i64(history + Int64(token_index) * 8))
        else:
            past = _ld_i32(history + Int64(token_index) * 4)
        other, active = _other_parent(past, anchor, lane, Int32(6))
        usable = active != 0
        # Each of the two parent candidates has one independent mailbox per draft position.
        branch = which_step + domain * 7
        # The Philox counters depend on the position, not on its sampled parent.
        # Keep the four variates live across the prefix wait and reuse them on a miss.
        noise = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        if (domain == 0) | (usable & (which_step != 0) & (other != anchor)):
            noise = base._tile_noise(
                seed,
                off + Int64(which_step) * offstride,
                delta + Int64(which_step) * span,
                Int32(0),
                rank * 10240,
                bx * 1024 + tid * 4,
                prepared[0],
            )
        if usable and (domain == 0 or (which_step != 0 and other != anchor)):
            parent = cutlass.select_(domain == 0, anchor, other)
            # No other position rotates this private mailbox.
            private_header = _lam.ld_volatile_v4(private_flags + Int64(branch) * 32)
            self.local_summary(
                bx * 8 + warp,
                lane,
                weight,
                parent,
                stat.iterator.toint() + warp * 16,
                logits + Int64(which_step) * logstep,
                branch_logits + Int64(branch) * _SCORE_ROW_BYTES,
                Int64(0),
                slots,
                pad,
                temp,
                seed,
                off + Int64(which_step) * offstride,
                delta + Int64(which_step) * span,
                rank * 10240,
                dummy,
                gt,
                noise,
                prepared,
            )
            cute.arch.barrier()
            # Publish this CTA's scaled-logit slice before another CTA can copy it.
            if cutlass.const_expr(self.store_scaled):
                if tid == 0:
                    _step_progress(progress + Int64(15 + branch * 10 + bx) * 4, Int32(1), True)
            if warp == 0:
                self.publish(
                    bx,
                    lane,
                    stat.iterator.toint(),
                    private_mc + Int64(branch) * _EXCHANGE_BYTES,
                    private_flags + Int64(branch) * 32,
                    rank,
                    which_step,
                    private_header,
                )
            if bx == 0:
                self.finish_step(
                    tid,
                    warp,
                    lane,
                    fin.iterator.toint(),
                    private_uc + Int64(branch) * _EXCHANGE_BYTES,
                    private_flags + Int64(branch) * 32,
                    answers + Int64(domain) * 28,
                    moments + Int64(domain) * 56,
                    Int32(7),
                    Int32(14),
                    which_step,
                    progress + Int64(1 + branch) * 4,
                    private_header,
                )
            cute.arch.barrier()
        # Each position owns one ten-CTA team, including when all proposals are
        # declined. Only a miss publishes to the shared Lamport workspace. Its
        # successor must acquire that ticket before any warp reads the flags.
        if domain == 0:
            step = which_step
            state = fin.iterator.toint() + 672 * 4
            if warp == 0:
                self._select_position(step, bx, lane, progress, anchor, other, usable, state)
            cute.arch.barrier()
            previous = _lmr._lds_i32(state)
            hit = usable & ((previous == anchor) | (previous == other))
            if hit:
                chosen = step + cutlass.select_(previous == anchor, Int32(0), Int32(7))
                if cutlass.const_expr(self.store_scaled):
                    output_slot = prepared[2]
                    if cutlass.const_expr(self.has_slots and self.slots_i64):
                        output_slot = _ld_i64(slots)
                    at = Int64(bx * 1024 + tid * 4) * 4
                    words = _lam.ld_v4(branch_logits + Int64(chosen) * _SCORE_ROW_BYTES + at)
                    _lam.st_v4(
                        out + Int64(step) * outstep + output_slot * osl * 4 + at,
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                if bx == 0 and tid == 0:
                    _lmr._stg_i32(toks + Int64(step) * 4, _lmr._lds_i32(state + 4))
                    for word in cutlass.range_constexpr(2):
                        _lmr._stg_i32(
                            norm + Int64(step) * 8 + word * 4,
                            _ld_i32(moments + Int64(chosen) * 8 + word * 4),
                        )
            else:
                # The CTA acquired the last miss ticket above. Snapshot this
                # epoch before scoring, never across a shared-ring rotation.
                header = _lam.ld_volatile_v4(flags)
                self.local_summary(
                    bx * 8 + warp,
                    lane,
                    weight,
                    previous,
                    stat.iterator.toint() + warp * 16,
                    logits + Int64(step) * logstep,
                    out + Int64(step) * outstep,
                    osl,
                    slots,
                    pad,
                    temp,
                    seed,
                    off + Int64(step) * offstride,
                    delta + Int64(step) * span,
                    rank * 10240,
                    dummy,
                    gt,
                    noise,
                    prepared,
                )
                cute.arch.barrier()
                if warp == 0:
                    self.publish(bx, lane, stat.iterator.toint(), mc, flags, rank, step, header)
                if bx == 0:
                    self.finish_step(
                        tid,
                        warp,
                        lane,
                        fin.iterator.toint(),
                        uc,
                        flags,
                        toks,
                        norm,
                        ts,
                        ns,
                        step,
                        progress + Int64(_MISS_BASE + step) * 4,
                        header,
                    )


K31PositionMarkovKernel.kernel.set_name_prefix(
    K31PositionMarkovKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def compiled_parent_rows(config, device, history_i64):
    with torch.cuda.device(device):
        return cute.compile(
            K31PositionMarkovKernel(config, history_i64),
            *[Int64(1048576)] * 21,
            *[Int32(1)] * 4,
            Float32(0.01),
            *[Int64(1048576)] * 7,
            _cuda.CUstream(0),
        )


# Each parent/position gets three multicast stages of sixteen ranks by ten vocabulary tiles.
_ROW_BYTES = 16 * 10 * 16
_BRANCHES = 14


class MarkovParentWorkspace:
    def __init__(self, storage, unicast, multicast, flags):
        self.storage = storage
        self.unicast = unicast
        self.multicast = multicast
        self.flags = flags


def parent_workspace(all_reduce, mapping, device):
    """Allocate collective state on the sampler's TP group during eager warmup."""
    ws = getattr(all_reduce, "_k31_markov_parent_workspace", None)
    if ws is not None or torch.cuda.is_current_stream_capturing():
        return ws
    from tensorrt_llm._torch.distributed import ops

    comm = ops._get_mnnvl_workspace_comm(mapping)
    size = _BRANCHES * _lam.NUM_BUFFERS * _ROW_BYTES
    storage = ops._make_mnnvl_mcast_buffer(comm, size, mapping, mapping.is_multi_node())
    unicast = storage.get_uc_buffer(mapping.tp_rank, (size // 4,), torch.int32, 0)
    multicast = storage.get_mc_buffer((size // 4,), torch.int32, 0)
    if not ops._mnnvl_workspace_all_succeeded(comm, multicast.data_ptr() != 0):
        return None
    flags = None
    local_ok = False
    try:
        unicast.fill_(-2147483648)
        flags = torch.zeros((_BRANCHES, 8), device=device, dtype=torch.int32)
        flags[:, 1] = _lam.NUM_BUFFERS - 1
        flags[:, 2] = _ROW_BYTES
        torch.cuda.synchronize(device)
        local_ok = True
    except Exception:
        local_ok = False
    if not ops._mnnvl_workspace_all_succeeded(comm, local_ok):
        return None
    ws = MarkovParentWorkspace(storage, unicast, multicast, flags)
    all_reduce._k31_markov_parent_workspace = ws
    return ws
