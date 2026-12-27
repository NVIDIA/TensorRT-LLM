# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate the emitted-token candidates along with each verification residual before the last TP exchange."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Float64, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ..attention import mla_vb_gate as vb
from ..norm.attn_res import _warp_sum
from . import k31_markov_cluster_push as mk
from . import lamport_markov_reduce as red


@dsl_user_op
def _load(ptr, *, loc=None, ip=None):
    return Int32(
        vb._asm(
            T.i32(),
            [vb._lv(ptr, loc=loc, ip=ip)],
            "ld.global.b32 $0,[$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store(ptr, value, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._lv(ptr, loc=loc, ip=ip), vb._iv(value, loc=loc, ip=ip)],
        "st.global.b32 [$0],$1;",
        "l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16(ptr, *, loc=None, ip=None):
    return Float32(
        vb._asm(
            T.f32(),
            [vb._lv(ptr, loc=loc, ip=ip)],
            "{.reg .b16 v;ld.global.b16 v,[$1];cvt.f32.bf16 $0,v;}",
            "=f,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _send(addr, bits, generation, *, loc=None, ip=None):
    vals = [
        vb._lv(addr, loc=loc, ip=ip),
        vb._iv(bits, loc=loc, ip=ip),
        vb._iv(generation, loc=loc, ip=ip),
    ]
    vb._asm(
        None,
        vals,
        "{.reg .b64 x;mov.b64 x,{$1,$2};multimem.st.relaxed.sys.global.b64 [$0],x;}",
        "l,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _packet(addr, generation, *, loc=None, ip=None):
    """Acquire a single source rank's complete six-word publication for this epoch."""
    vals = [vb._lv(addr, loc=loc, ip=ip), vb._iv(generation, loc=loc, ip=ip)]
    assembly = (
        "{.reg .b32 a,b,c,d,e,f,g,h,i,j,k,l,ms,t;.reg .b64 packet;.reg .pred bad; K31_VERIFY_SET:"
    )
    for i, (bits, tag) in enumerate(zip("acegik", "bdfhjl")):
        assembly += (
            f"ld.acquire.sys.global.u64 packet,[$6+{8 * i}];mov.b64 {{{bits},{tag}}},packet;"
        )
    assembly += (
        "xor.b32 ms,b,$7;"
        + "".join("xor.b32 t," + h + ",$7;or.b32 ms,ms,t;" for h in ("d", "f", "h", "j", "l"))
        + "setp.ne.u32 bad,ms,0;@bad bra K31_VERIFY_SET;"
    )
    assembly += (
        "".join(f"mov.b32 ${i},{v};" for i, v in enumerate(("a", "c", "e", "g", "i", "k"))) + "}"
    )
    entry = vb._asm(
        llvm.StructType.get_literal([T.i32()] * 6),
        vals,
        assembly,
        "=r,=r,=r,=r,=r,=r,l,r",
        True,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), entry, [i], loc=loc, ip=ip)) for i in range(6))


@dsl_user_op
def _peer_result(ptr, rk, *, loc=None, ip=None):
    entry = vb._asm(
        T.i32(),
        [vb._iv(ptr, loc=loc, ip=ip), vb._iv(rk, loc=loc, ip=ip)],
        "{.reg .u32 u;mapa.shared::cluster.u32 u,$1,$2;ld.shared::cluster.b32 $0,[u];}",
        "=r,r,r",
        True,
        loc=loc,
        ip=ip,
    )
    return Int32(entry)


@cute.jit
def _mix32(v):
    logit = Uint32(v)
    logit = logit ^ (logit >> 16)
    logit = logit * Uint32(0x7FEB352D)
    logit = logit ^ (logit >> 15)
    logit = logit * Uint32(0x846CA68B)
    return logit ^ (logit >> 16)


@cute.jit
def _warp_argmax(val, idx):
    for off in (16, 8, 4, 2, 1):
        peer_score = cute.arch.shuffle_sync_bfly(val, offset=off, mask=-1, mask_and_clamp=31)
        peer_index = cute.arch.shuffle_sync_bfly(idx, offset=off, mask=-1, mask_and_clamp=31)
        val, idx = red._argmax_combine_pair(val, idx, peer_score, peer_index)
    return val, idx


class K31VerifyDrawTiles:
    """Accumulate residual masses and both possible Gumbel-max draws for all eight positions."""

    def __init__(self, tile, logits_bf16, slots_i64):
        self.tile = tile
        self.logits_bf16 = logits_bf16
        self.slots_i64 = slots_i64

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        proposal: Int64,
        norm: Int64,
        weights: Int64,
        slots: Int64,
        temp: Int64,
        seed: Int64,
        off: Int64,
        parts: Int64,
        logit_row_bytes: Int64,
        proposal_slot_bytes: Int64,
        proposal_row_bytes: Int64,
        rank: Int32,
        greedy_threshold: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            logits,
            proposal,
            norm,
            weights,
            slots,
            temp,
            seed,
            off,
            parts,
            logit_row_bytes,
            proposal_slot_bytes,
            proposal_row_bytes,
            rank,
            greedy_threshold,
        ).launch(grid=(10240 // self.tile, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        proposal: Int64,
        norm: Int64,
        weights: Int64,
        slots: Int64,
        temp: Int64,
        seed: Int64,
        off: Int64,
        parts: Int64,
        logit_row_bytes: Int64,
        proposal_slot_bytes: Int64,
        proposal_row_bytes: Int64,
        rank: Int32,
        greedy_threshold: Float32,
    ):
        tile, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        position = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        noise = utils.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout((self.tile,)), byte_alignment=16
        )
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        seed_low, seed_high = mk._split_i64_u32(mk._ld_i64(seed))
        offset_low, offset_high = mk._split_i64_u32(mk._ld_i64(off))
        base = rank * 10240 + tile * self.tile
        temperature = _load(temp).bitcast(Float32)
        greedy = temperature <= greedy_threshold
        # Philox draws use the request and vocabulary column for every acceptance position.
        if thread < self.tile // 2:
            even_noise, odd_noise = Float32(0.0), Float32(0.0)
            if not greedy:
                even_noise, odd_noise = mk._philox4x32_gumbel_pair(
                    seed_low, seed_high, base // 2 + thread, offset_low, offset_high
                )
            noise[2 * thread] = even_noise
            noise[2 * thread + 1] = odd_noise
        cute.arch.barrier()
        slot = mk._ld_i64(slots) if cutlass.const_expr(self.slots_i64) else Int64(_load(slots))
        row_max = _load(norm + Int64(position) * 8).bitcast(Float32)
        row_normalizer = _load(norm + Int64(position) * 8 + 4).bitcast(Float32)
        inv_mass = Float32(0.0)
        if row_normalizer > 0.0:
            inv_mass = mk._div_rn_f32(Float32(1.0), row_normalizer)
        prefix_weight = Float32(1.0)
        if position > 0:
            prefix_weight = _load(weights + Int64(position - 1) * 4).bitcast(Float32)
        inv_temperature = mk._div_rn_f32(
            Float32(1.0), cutlass.select_(greedy, Float32(1.0), temperature)
        )
        mass = Float32(0.0)
        invalid = Int32(0)
        residual_score = Float32(float("-inf"))
        residual_index = Int32(2147483647)
        target_score = residual_score
        target_index = residual_index
        for i in cutlass.range_constexpr(self.tile // 32):
            col = tile * self.tile + i * 32 + lane
            idx = rank * 10240 + col
            addr = (
                logits
                + Int64(position) * logit_row_bytes
                + Int64(col) * (2 if cutlass.const_expr(self.logits_bf16) else 4)
            )
            logit = (
                _bf16(addr)
                if cutlass.const_expr(self.logits_bf16)
                else _load(addr).bitcast(Float32)
            )
            q = Float32(0.0)
            if position < 7:
                q = _load(
                    proposal
                    + slot * proposal_slot_bytes
                    + Int64(position) * proposal_row_bytes
                    + Int64(col) * 4
                ).bitcast(Float32)
            if not (q >= 0.0 and q <= 1.0):
                invalid = Int32(1)
            scaled_logit = logit * inv_temperature
            prob = Float32(0.0)
            target_draw = Float32(float("-inf"))
            residual_draw = target_draw
            if greedy:
                prob = Float32(idx == Int32(row_normalizer))
                target_draw = cutlass.select_(
                    idx == Int32(row_normalizer), Float32(0.0), Float32(float("-inf"))
                )
                residual_draw = target_draw
            elif scaled_logit > Float32(float("-inf")):
                prob = red._ex2_scaled_f32(scaled_logit - row_max) * inv_mass
                target_draw = scaled_logit - row_max + noise[i * 32 + lane]
            diff = vb._fma(prefix_weight, prob, -q)
            if diff > 0.0:
                mass += diff
                if not greedy:
                    residual_draw = cute.math.log(diff, fastmath=True) + noise[i * 32 + lane]
            residual_score, residual_index = red._argmax_combine_pair(
                residual_score, residual_index, residual_draw, idx
            )
            target_score, target_index = red._argmax_combine_pair(
                target_score, target_index, target_draw, idx
            )
        mass = _warp_sum(mass)
        invalid = Int32(cute.arch.vote_any_sync(invalid != 0, mask=-1))
        residual_score, residual_index = _warp_argmax(residual_score, residual_index)
        target_score, target_index = _warp_argmax(target_score, target_index)
        if lane == 0:
            ptr = parts + Int64((position * (10240 // self.tile) + tile) * 6) * 4
            for i, val in enumerate(
                (
                    mass.bitcast(Int32),
                    invalid,
                    residual_score.bitcast(Int32),
                    residual_index,
                    target_score.bitcast(Int32),
                    target_index,
                )
            ):
                _store(ptr + 4 * i, val)


class K31VerifyDrawExchange:
    """Assign each verification position to one CTA in the cluster and emit the accepted prefix."""

    def __init__(self, tile):
        self.count = 10240 // tile

    @cute.jit
    def __call__(
        self,
        parts: Int64,
        weights: Int64,
        draft: Int64,
        seed: Int64,
        off: Int64,
        local_buffer: Int64,
        multicast: Int64,
        epochs: Int64,
        toks: Int64,
        length: Int64,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            parts, weights, draft, seed, off, local_buffer, multicast, epochs, toks, length, rank
        ).launch(grid=(8, 1, 1), cluster=(8, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(
        self,
        parts: Int64,
        weights: Int64,
        draft: Int64,
        seed: Int64,
        off: Int64,
        local_buffer: Int64,
        multicast: Int64,
        epochs: Int64,
        toks: Int64,
        length: Int64,
        rank: Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        mem = utils.SmemAllocator()
        shared = mem.allocate_tensor(
            Int32,
            cute.make_layout(
                (32,),
            ),
            byte_alignment=16,
        )
        row_result = mem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # Each position double-buffers six tagged words per TP rank.
        generation = _load(epochs + Int64(row) * 4) + 1
        peer_row_bytes = Int64(((generation & 1) * 8 + row) * 16) * 48
        mass = Float32(0.0)
        invalid = Int32(0)
        residual_score = Float32(float("-inf"))
        residual_index = Int32(2147483647)
        target_score = residual_score
        target_index = residual_index
        if thread < self.count:
            ptr = parts + Int64(row * self.count + thread) * 24
            mass = _load(ptr).bitcast(Float32)
            invalid = _load(ptr + 4)
            residual_score = _load(ptr + 8).bitcast(Float32)
            residual_index = _load(ptr + 12)
            target_score = _load(ptr + 16).bitcast(Float32)
            target_index = _load(ptr + 20)
        mass = _warp_sum(mass)
        invalid = Int32(cute.arch.vote_any_sync(invalid != 0, mask=-1))
        residual_score, residual_index = _warp_argmax(residual_score, residual_index)
        target_score, target_index = _warp_argmax(target_score, target_index)
        if lane == 0:
            for i, entry in enumerate(
                (
                    mass.bitcast(Int32),
                    invalid,
                    residual_score.bitcast(Int32),
                    residual_index,
                    target_score.bitcast(Int32),
                    target_index,
                )
            ):
                shared[warp * 6 + i] = entry
        cute.arch.barrier()
        if warp == 0:
            mass = Float32(0.0)
            invalid = Int32(0)
            residual_score = Float32(float("-inf"))
            residual_index = Int32(2147483647)
            target_score = residual_score
            target_index = residual_index
            if lane < 4:
                mass = shared[lane * 6].bitcast(Float32)
                invalid = shared[lane * 6 + 1]
                residual_score = shared[lane * 6 + 2].bitcast(Float32)
                residual_index = shared[lane * 6 + 3]
                target_score = shared[lane * 6 + 4].bitcast(Float32)
                target_index = shared[lane * 6 + 5]
            mass = _warp_sum(mass)
            invalid = Int32(cute.arch.vote_any_sync(invalid != 0, mask=-1))
            residual_score, residual_index = _warp_argmax(residual_score, residual_index)
            target_score, target_index = _warp_argmax(target_score, target_index)
            if lane == 0:
                for i, entry in enumerate(
                    (
                        mass.bitcast(Int32),
                        invalid,
                        residual_score.bitcast(Int32),
                        residual_index,
                        target_score.bitcast(Int32),
                        target_index,
                    )
                ):
                    _send(multicast + peer_row_bytes + Int64(rank) * 48 + i * 8, entry, generation)
            total = Float64(0.0)
            invalid = Int32(0)
            residual_score = Float32(float("-inf"))
            residual_index = Int32(2147483647)
            target_score = residual_score
            target_index = residual_index
            if lane < 16:
                rec = _packet(local_buffer + peer_row_bytes + Int64(lane) * 48, generation)
                total = Float64(rec[0].bitcast(Float32))
                invalid = rec[1]
                residual_score = rec[2].bitcast(Float32)
                residual_index = rec[3]
                target_score = rec[4].bitcast(Float32)
                target_index = rec[5]
            for d in (16, 8, 4, 2, 1):
                total += cute.arch.shuffle_sync_bfly(total, offset=d, mask=-1, mask_and_clamp=31)
            invalid = Int32(cute.arch.vote_any_sync(invalid != 0, mask=-1))
            residual_score, residual_index = _warp_argmax(residual_score, residual_index)
            target_score, target_index = _warp_argmax(target_score, target_index)
            if lane == 0:
                draft_index = cutlass.max(Int32(0), row - 1)
                prefix_weight = Float64(_load(weights + Int64(draft_index) * 4).bitcast(Float32))
                # The last position uses the cap from the ordered FP64 acceptance prefix.
                denom = total + (Float64(1.0) - prefix_weight)
                threshold = Float64(0.0)
                if invalid == 0:
                    if denom > 0.0:
                        threshold = total / denom
                    elif denom == 0.0:
                        threshold = Float64(1.0)
                if row == 7:
                    threshold = prefix_weight
                seed_low, seed_high = mk._split_i64_u32(mk._ld_i64(seed))
                offset_low, offset_high = mk._split_i64_u32(mk._ld_i64(off))
                key = _mix32(
                    _mix32(
                        _mix32(_mix32(Uint32(seed_low) ^ Uint32(0x5BD1E995)) ^ Uint32(seed_high))
                        ^ Uint32(offset_low)
                    )
                    ^ Uint32(offset_high)
                )
                raw = _mix32(_mix32(key ^ Uint32(draft_index)))
                uniform = (Float64(raw) + Float64(0.5)) * Float64(2.3283064365386963e-10)
                row_result[0] = cutlass.select_((row > 0) & (uniform <= threshold), row, Int32(0))
                chosen = cutlass.select_(
                    (row != 7) & (invalid == 0) & (total > 0.0), residual_index, target_index
                )
                row_result[1] = cutlass.select_((chosen >= 0) & (chosen < 163840), chosen, Int32(0))
                _store(epochs + Int64(row) * 4, generation)
        # Make all eight thresholds and alternate token IDs visible to their cluster peers.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if thread == 0:
            winner = Int32(0)
            for i in cutlass.range_constexpr(8):
                winner = cutlass.max(winner, _peer_result(row_result.iterator.toint(), Int32(i)))
            emit = _peer_result((row_result.iterator + 1).toint(), winner)
            value = Int32(-1)
            if row < winner:
                value = _load(draft + Int64(row) * 4)
            elif row == winner:
                value = emit
            _store(toks + Int64(row) * 4, value)
            if row == 0:
                _store(length, winner + 1)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()


K31VerifyDrawTiles.kernel.set_name_prefix(
    K31VerifyDrawTiles.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
K31VerifyDrawExchange.kernel.set_name_prefix(
    K31VerifyDrawExchange.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@cache
def _compile_tiles(tile, logits_bf16, slots_i64, dev):
    with torch.cuda.device(dev):
        return cute.compile(
            K31VerifyDrawTiles(tile, logits_bf16, slots_i64),
            *[Int64(1 << 24)] * 9,
            *[Int64(40960)] * 3,
            Int32(0),
            Float32(1.0e-5),
            cuda.CUstream(0),
        )


@cache
def _compile_exchange(tile, dev):
    with torch.cuda.device(dev):
        return cute.compile(
            K31VerifyDrawExchange(tile), *[Int64(1 << 24)] * 10, Int32(0), cuda.CUstream(0)
        )


# One 16 KiB bank holds the original four-word exchanges. The two alternate-draw slots
# take 12 KiB in the remaining half of the model's 32 KiB view.
_DRAW_BYTES = 16 * 1024
_TILE = 128


def finish_block_verify(
    logits,
    drafts,
    proposals,
    temperatures,
    seeds,
    offsets,
    slots,
    norm,
    prefix_weights,
    rank,
    greedy_threshold,
    multicast_address,
    local_address,
    epochs,
    tokens,
    count,
):
    """Complete block verification into the caller's two existing output tensors."""
    tile_partials = torch.empty((8, 10240 // _TILE, 6), dtype=torch.int32, device=logits.device)
    stream = cuda.CUstream(torch.cuda.current_stream(logits.device).cuda_stream)
    arguments = (
        logits,
        proposals,
        norm,
        prefix_weights,
        slots,
        temperatures,
        seeds,
        offsets,
        tile_partials,
    )
    _compile_tiles(
        _TILE, logits.dtype == torch.bfloat16, slots.dtype == torch.int64, logits.device
    )(
        *[Int64(tensor.data_ptr()) for tensor in arguments],
        Int64(logits.stride(1) * logits.element_size()),
        Int64(proposals.stride(0) * 4),
        Int64(proposals.stride(1) * 4),
        Int32(rank),
        Float32(greedy_threshold),
        stream,
    )
    inputs = (tile_partials, prefix_weights, drafts, seeds, offsets)
    _compile_exchange(_TILE, logits.device)(
        *[Int64(tensor.data_ptr()) for tensor in inputs],
        Int64(local_address + _DRAW_BYTES),
        Int64(multicast_address + _DRAW_BYTES),
        Int64(epochs[16:].data_ptr()),
        Int64(tokens.data_ptr()),
        Int64(count.data_ptr()),
        Int32(rank),
        stream,
    )
