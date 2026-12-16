# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cooperative single-request Markov sampling from checkpoint-derived transition biases."""

from __future__ import annotations

from . import k31_markov_cluster_push as base
from .k31_markov_cluster_push import (
    _CTA_M,
    _EMPTY_INDEX_F32,
    _INT32_MAX,
    GREEDY_TEMPERATURE_THRESHOLD,
    Float32,
    Int32,
    Int64,
    Optional,
    _ag,
    _asm,
    _cuda,
    _div_rn_f32,
    _eq_i32_i32,
    _i32_to_f32_rn,
    _iv,
    _lam,
    _ld_i32,
    _ld_i64,
    _ld_nc_f32,
    _ld_v2_b32,
    _lds_v4_b32,
    _le_f32_i32,
    _lmr,
    _lv,
    _sts_v4_b32,
    _unpack_bf16x2_f32,
    cute,
    cutlass,
    dsl_user_op,
    functools,
    torch,
    utils,
)


@dsl_user_op
def _step_progress(p, epoch, store, *, loc=None, ip=None):
    code = (
        "st.release.gpu.global.u32 [$0],$1;"
        if store
        else "{.reg .u32 x; .reg .pred p; L: ld.acquire.gpu.global.u32 x,[$0];setp.lt.u32 p,x,$1; @p bra L;}"
    )
    _asm(
        None,
        [_lv(p, loc=loc, ip=ip), _iv(epoch, loc=loc, ip=ip)],
        code,
        "l,r",
        se=True,
        loc=loc,
        ip=ip,
    )


class K31LookupSampledMarkovKernel:
    def __init__(self, cf):
        (
            self.prev_i64,
            self.logits_bf16,
            self.has_slots,
            self.slots_i64,
            self.has_dummy_slot,
            self.pad_slots_i64,
            self.store_scaled,
        ) = cf
        self.W = 16
        self.warps = 5
        self.total_slots = 160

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
        ).launch(
            grid=(10, 1, 1),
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
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arena = utils.SmemAllocator()
        stat = arena.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
        fin = arena.allocate_tensor(Int32, cute.make_layout((700,)), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        for step in cutlass.range(7, unroll=1):
            previous = Int32(0)
            if step == 0:
                previous = (
                    Int32(_ld_i64(prev)) if cutlass.const_expr(self.prev_i64) else _ld_i32(prev)
                )
            else:
                previous = _ld_i32(toks + Int64(step - 1) * 4)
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
            )
            cute.arch.barrier()
            if warp == 0:
                self.publish(bx, lane, stat.iterator.toint(), mc, flags, rank, step)
            if bx == 0:
                self.finish_step(
                    tid, warp, lane, fin.iterator.toint(), uc, flags, toks, norm, ts, ns, step
                )
                if tid == 0:
                    _step_progress(progress, step + 1, True)
            if tid == 0:
                _step_progress(progress, step + 1, False)
            cute.arch.barrier()

    @cute.jit
    def _prepare_position(
        self,
        logits: Int64,
        tid: Int32,
        slots: Int64,
        pad: Int64,
        dummy: Int32,
        temp_ptr: Int64,
        threshold: Float32,
    ):
        """Fetch parent-independent data after the PDL wait, before the token ticket."""
        temp = _ld_nc_f32(temp_ptr)
        greedy = _le_f32_i32(temp, threshold)
        inv_t = _div_rn_f32(Float32(1.0), _lmr._selp_f32(greedy, Float32(1.0), temp))
        slot = Int64(0)
        if cutlass.const_expr(self.store_scaled and self.has_slots and not self.slots_i64):
            slot = Int64(_ld_i32(slots))
        skip = Int32(0)
        if cutlass.const_expr(self.has_dummy_slot):
            row = Int32(_ld_i64(pad)) if cutlass.const_expr(self.pad_slots_i64) else _ld_i32(pad)
            if row == dummy:
                skip = Int32(1)
        x0, x1, x2, x3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if skip == 0:
            if cutlass.const_expr(self.logits_bf16):
                a, b = _ld_v2_b32(logits + Int64(tid) * 8)
                x0, x1 = _unpack_bf16x2_f32(a)
                x2, x3 = _unpack_bf16x2_f32(b)
            else:
                values = _lam.ld_v4(logits + Int64(tid) * 16)
                x0 = _lmr._i32_to_f32_bits(values[0])
                x1 = _lmr._i32_to_f32_bits(values[1])
                x2 = _lmr._i32_to_f32_bits(values[2])
                x3 = _lmr._i32_to_f32_bits(values[3])
        return greedy, inv_t, slot, x0, x1, x2, x3

    @cute.jit
    def local_summary(
        self,
        bidx: Int32,
        epi_tid: Int32,
        transition: Int64,
        previous: Int32,
        local_stat: Int32,
        base_ptr: Int64,
        out_ptr: Int64,
        stride_out_slot: Int64,
        slots_ptr: Int64,
        pad_slots_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        offset_ptr: Int64,
        offset_delta: Int64,
        col_base: Int32,
        dummy_slot_row: Int32,
        greedy_threshold: Float32,
        prepared_noise=None,
        prepared=None,
    ):
        elane = epi_tid
        v0 = bidx * Int32(_CTA_M)

        req = Int32(0)
        if cutlass.const_expr(prepared is not None):
            is_greedy, inv_t, slot_id, x0, x1, x2, x3 = prepared
            if cutlass.const_expr(self.store_scaled and self.has_slots and self.slots_i64):
                slot_id = _ld_i64(slots_ptr)
            is_pad = Int32(0)
            out_row_ptr = out_ptr + slot_id * stride_out_slot * Int64(4)
            tile = (x0, x1, x2, x3)
        else:
            tile = None
            temp = _ld_nc_f32(temp_ptr)
            is_greedy = _le_f32_i32(temp, greedy_threshold)
            inv_t = _div_rn_f32(Float32(1.0), _lmr._selp_f32(is_greedy, Float32(1.0), temp))
            is_pad = Int32(0)
            if cutlass.const_expr(self.has_dummy_slot):
                ps = Int32(0)
                if cutlass.const_expr(self.pad_slots_i64):
                    ps = Int32(_ld_i64(pad_slots_ptr + Int64(req) * Int64(8)))
                else:
                    ps = _ld_i32(pad_slots_ptr + Int64(req) * Int64(4))
                if ps == dummy_slot_row:
                    is_pad = Int32(1)
            out_row_ptr = Int64(0)
            if cutlass.const_expr(self.store_scaled):
                slot_id = Int64(req)
                if cutlass.const_expr(self.has_slots):
                    if cutlass.const_expr(self.slots_i64):
                        slot_id = _ld_i64(slots_ptr + Int64(req) * Int64(8))
                    else:
                        slot_id = Int64(_ld_i32(slots_ptr + Int64(req) * Int64(4)))
                out_row_ptr = out_ptr + slot_id * stride_out_slot * Int64(4)
        base_row_ptr = base_ptr

        c4 = elane * Int32(4)
        v_c0 = v0 + c4
        b0, b1, b2, b3 = Float32(0), Float32(0), Float32(0), Float32(0)
        if (previous >= 0) & (previous < 163840):
            w0, w1 = _ld_v2_b32(transition + (Int64(previous) * 10240 + Int64(v_c0)) * 2)
            b0, b1 = _unpack_bf16x2_f32(w0)
            b2, b3 = _unpack_bf16x2_f32(w1)

        bv, bi, cta_max, rs = base._score_warp(
            b0,
            b1,
            b2,
            b3,
            base_row_ptr,
            out_row_ptr,
            seed_ptr,
            offset_ptr,
            offset_delta,
            req,
            v_c0,
            col_base,
            is_pad,
            is_greedy,
            inv_t,
            self.logits_bf16,
            self.store_scaled,
            prepared_noise,
            tile,
        )
        if elane == Int32(0):
            gidx_f = _lmr._selp_f32(
                _eq_i32_i32(bi, Int32(_INT32_MAX)),
                Float32(_EMPTY_INDEX_F32),
                _i32_to_f32_rn(bi),
            )
            w0 = _lmr._f32_to_i32_bits(bv)
            w1 = _lmr._f32_to_i32_bits(gidx_f)
            w2 = _lmr._f32_to_i32_bits(cta_max)
            w3 = _lmr._f32_to_i32_bits(rs)
            _sts_v4_b32(local_stat, w0, w1, w2, w3)

    @cute.jit
    def publish(
        self,
        bidx: Int32,
        elane: Int32,
        local_stats: Int32,
        mc_base: Int64,
        flags_ptr: Int64,
        rank: Int32,
        step: Int32,
        header=None,
    ):
        epi_tid = elane
        num_reqs = Int32(1)
        shard_width = Int32(10240)
        req_cl = epi_tid >> Int32(3)  # 0..15
        sub = epi_tid & Int32(7)  # 0..7
        pv = _lmr._neg_inf_f32()
        pi = Int32(_INT32_MAX)
        pmax = _lmr._neg_inf_f32()
        psum = Float32(0.0)
        if req_cl < num_reqs:
            pw = _lds_v4_b32(local_stats + sub * 16)
            pv = _lmr._i32_to_f32_bits(pw[0])
            pi = _lmr._f32_to_i32_rz(_lmr._i32_to_f32_bits(pw[1]))
            pmax = _lmr._i32_to_f32_bits(pw[2])
            psum = _lmr._i32_to_f32_bits(pw[3])

        # Only lanes 0..7 carry a live group; all other lanes have -inf
        # and INT_MAX. The other Markov GEMM packs four live groups per warp.
        gbv, gbi, grm, grs = base._merge_eight(pv, pi, pmax, psum, header is not None)
        if req_cl < num_reqs and sub == Int32(0):
            if cutlass.const_expr(header is not None):
                cur, nbytes = header[0], header[2]
            else:
                cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags_ptr)
            gidx_f = _lmr._selp_f32(
                _eq_i32_i32(gbi, Int32(_INT32_MAX)),
                Float32(_EMPTY_INDEX_F32),
                _i32_to_f32_rn(gbi),
            )
            s0 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(gbv))
            s1 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(gidx_f))
            s2 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(grm))
            s3 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(grs))
            cl_id = bidx
            n_cl = shard_width >> Int32(10)
            row_bytes = Int64(self.W) * Int64(n_cl) * Int64(16)
            mc_row = _lam.stage_addr(mc_base, cur, Int32(0), 1, nbytes) + Int64(req_cl) * row_bytes
            slot_off = Int64(rank * n_cl + cl_id) * Int64(16)
            _lam.multimem_st_v4(mc_row + slot_off, s0, s1, s2, s3)

    @cute.jit
    def finish_step(
        self,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        s: Int32,
        uc_local: Int64,
        flags: Int64,
        tokens_ptr: Int64,
        norm_ptr: Int64,
        stride_tokens: Int32,
        stride_norm: Int32,
        step: Int32,
        ticket=None,
        header=None,
    ):
        bidx = Int32(0)
        m = Int32(1)
        smem_max = s
        smem_val = s + 32
        smem_idx = s + 64
        smem_sum = s + 96
        row_bytes = self.total_slots * 16

        req = bidx
        if cutlass.const_expr(header is not None):
            cur, dirty, nbytes, dstages = header
            c0, c1, c2, c3 = _lam.ld_volatile_v4(flags + Int64(16))
        else:
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
        cute.arch.barrier()

        for batch in cutlass.range_constexpr(1):
            idx = tidx + batch * 256
            if idx < self.total_slots:
                words = _lam.poll_v4(
                    _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + Int64(idx * 16)
                )
                _sts_v4_b32(s + 128 + idx * 16, words[0], words[1], words[2], words[3])
                rm = _lmr._i32_to_f32_bits(words[2])
                for off in cutlass.range_constexpr(5):
                    rm = _lmr._max_f32(rm, _lmr._shfl_xor_f32(rm, 16 >> off))
                if lane == 0:
                    _lmr._sts_f32(smem_max + (warp + batch * 4) * 4, rm)
        if cutlass.const_expr(header is not None):
            # Five warps poll all 160 slots. The other three re-arm the last
            # collective, which may have used a different size and stage count.
            if tidx >= 160:
                _lam.clear_dirty_stages(
                    uc_local, dirty, nbytes, dstages, c0, c1, c2, c3, tidx - 160, Int32(96)
                )
        else:
            _lam.clear_dirty_stages(
                uc_local, dirty, nbytes, dstages, c0, c1, c2, c3, tidx, Int32(256)
            )
        cute.arch.barrier()
        if warp == 0:
            wm = _lmr._neg_inf_f32()
            if lane < self.warps:
                wm = _lmr._lds_f32(smem_max + lane * 4)
            for off in cutlass.range_constexpr(3):
                wm = _lmr._max_f32(wm, _lmr._shfl_xor_f32(wm, 4 >> off))
            if lane == 0:
                _lmr._sts_f32(smem_max, wm)
        cute.arch.barrier()
        row_max = _lmr._lds_f32(smem_max)

        for batch in cutlass.range_constexpr(1):
            idx = tidx + batch * 256
            if idx < self.total_slots:
                words = _lds_v4_b32(s + 128 + idx * 16)
                val = _lmr._i32_to_f32_bits(words[0])
                gidx = _lmr._f32_to_i32_rz(_lmr._i32_to_f32_bits(words[1]))
                smax = _lmr._i32_to_f32_bits(words[2])
                ssum = _lmr._i32_to_f32_bits(words[3])
                is_ni = _lmr._is_neg_inf_f32(smax)
                shift = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._sub_f32(smax, row_max))
                adj_val = _lmr._add_f32(val, shift)
                scale = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._ex2_scaled_f32(shift))
                term = _lmr._mul_f32(ssum, scale)

                bv, bi, rs = adj_val, gidx, term
                if cutlass.const_expr(header is not None):
                    bv, bi = base._warp_winner(bv, bi)
                for off in cutlass.range_constexpr(5):
                    sh = 16 >> off
                    if cutlass.const_expr(header is None):
                        ov = _lmr._shfl_xor_f32(bv, sh)
                        oi = _lmr._shfl_xor_i32(bi, sh)
                        bv, bi = _lmr._argmax_combine_pair(bv, bi, ov, oi)
                    rs = _lmr._add_f32(rs, _lmr._shfl_xor_f32(rs, sh))
                if lane == 0:
                    _lmr._sts_f32(smem_val + (warp + batch * 4) * 4, bv)
                    _lmr._sts_i32(smem_idx + (warp + batch * 4) * 4, bi)
                    _lmr._sts_f32(smem_sum + (warp + batch * 4) * 4, rs)
        cute.arch.barrier()

        wi = Int32(_INT32_MAX)
        if warp == 0:
            wv = _lmr._neg_inf_f32()
            ws = Float32(0.0)
            if lane < self.warps:
                wv = _lmr._lds_f32(smem_val + lane * 4)
                wi = _lmr._lds_i32(smem_idx + lane * 4)
                ws = _lmr._lds_f32(smem_sum + lane * 4)
            if cutlass.const_expr(header is not None):
                wv, wi = base._warp_winner(wv, wi)
            for off in cutlass.range_constexpr(3):
                sh = 4 >> off
                if cutlass.const_expr(header is None):
                    ov = _lmr._shfl_xor_f32(wv, sh)
                    oi = _lmr._shfl_xor_i32(wi, sh)
                    wv, wi = _lmr._argmax_combine_pair(wv, wi, ov, oi)
                ws = _lmr._add_f32(ws, _lmr._shfl_xor_f32(ws, sh))
            if lane == 0:
                _lmr._stg_i32(
                    tokens_ptr + (Int64(req) * stride_tokens + Int64(step)) * Int64(4), wi
                )
                norm_base = norm_ptr + (Int64(req) * stride_norm + Int64(2 * step)) * Int64(4)
                _lmr._stg_f32(norm_base, row_max)
                _lmr._stg_f32(norm_base + Int64(4), ws)

        cute.arch.barrier()
        if tidx == 0:
            _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
            _lam.st_v4(flags + Int64(16), m * row_bytes, Int32(0), Int32(0), Int32(0))
            if cutlass.const_expr(ticket is not None):
                # The complement of any nonnegative token is nonzero. Publish only after
                # the output, dirty-stage cleanup and both rotation-state writes.
                _step_progress(ticket, Int32(-1) - wi, True)


K31LookupSampledMarkovKernel.kernel.set_name_prefix(
    K31LookupSampledMarkovKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def compiled(cf, device):
    with torch.cuda.device(device):
        return cute.compile(
            K31LookupSampledMarkovKernel(cf),
            *[Int64(1048576)] * 21,
            *[Int32(1)] * 4,
            Float32(0.01),
            _cuda.CUstream(0),
        )


def materialize_transition(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Compute BF16 transition rows with the same four K tiles as the decode W2 projection."""
    from ..gemm.splitk_chunked import run_chunked_splitk

    with torch.no_grad():
        table = w1.new_empty((w1.size(0), w2.size(0)))
        for start in range(0, w1.size(0), 64):
            run_chunked_splitk(
                w1[start : start + 64], w2.T, table[start : start + 64], False, (128, 64, 1, 4)
            )
    return table


def run_lookup_chain(
    local_block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    transition: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    stage_probs: Optional[torch.Tensor],
    slots: Optional[torch.Tensor],
    tokens_out: torch.Tensor,
    norm_out: torch.Tensor,
    *,
    ws: "_lam.LamportWorkspace",
    tp_rank: int,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    dummy_slot_row: int = 0,
    pad_slots: Optional[torch.Tensor] = None,
    offset_base_delta: int = 0,
    offset_step_span: int = 0,
    use_pdl: bool = True,
    parent_input: Optional[torch.Tensor] = None,
    parent_workspace=None,
) -> torch.Tensor:
    """Sample seven dependent tokens and write their rank-local probabilities."""
    num_reqs, num_steps, shard_width = local_block_logits.shape
    col_base = tp_rank * shard_width
    device = local_block_logits.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)

    logits_bf16 = local_block_logits.dtype == torch.bfloat16
    prev_i64 = first_prev_tokens.dtype == torch.int64
    has_slots = stage_probs is not None and slots is not None
    slots_i64 = has_slots and slots.dtype == torch.int64
    has_dummy_slot = dummy_slot_row > 0 and pad_slots is not None
    pad_slots_i64 = has_dummy_slot and pad_slots.dtype == torch.int64
    store_scaled = stage_probs is not None
    offsets_1d = offsets.ndim == 1
    if (
        (num_reqs, num_steps, shard_width) != (1, 7, 10240)
        or transition.shape != (163840, 10240)
        or not transition.is_contiguous()
    ):
        raise ValueError(
            "Single-request lookup requires a contiguous transition table and seven 10,240-column vocabulary shards"
        )
    use_parents = parent_input is not None and parent_workspace is not None
    progress = torch.zeros((155 if use_parents else 1,), device=device, dtype=torch.int32)

    def tensor_address(t):
        return Int64(0 if t is None else t.data_ptr())

    cf = (prev_i64, logits_bf16, has_slots, slots_i64, has_dummy_slot, pad_slots_i64, store_scaled)
    extra = ()
    if use_parents:
        from .markov_parent_rows import compiled_parent_rows

        assert parent_input is not None and parent_workspace is not None
        launch = compiled_parent_rows(cf, dev_idx, parent_input.dtype == torch.int64)
        answers = torch.empty((2, 7), device=device, dtype=torch.int32)
        moments = torch.empty((2, 7, 2), device=device, dtype=torch.float32)
        scores = (
            torch.empty((2, 7, shard_width), device=device, dtype=torch.float32)
            if store_scaled
            else None
        )
        extra = (
            tensor_address(parent_input),
            tensor_address(parent_workspace.unicast),
            tensor_address(parent_workspace.multicast),
            tensor_address(parent_workspace.flags),
            tensor_address(answers),
            tensor_address(moments),
            tensor_address(scores),
        )
    else:
        launch = compiled(cf, dev_idx)
    launch(
        tensor_address(first_prev_tokens),
        tensor_address(transition),
        tensor_address(local_block_logits),
        Int64(local_block_logits.stride(1) * local_block_logits.element_size()),
        tensor_address(stage_probs),
        Int64(stage_probs.stride(1) * 4 if store_scaled else 0),
        Int64(stage_probs.stride(0) if store_scaled else 0),
        tensor_address(slots),
        tensor_address(pad_slots),
        tensor_address(temperatures),
        tensor_address(seeds),
        tensor_address(offsets),
        Int64(0 if offsets_1d else offsets.stride(0) * 8),
        Int64(offset_base_delta if offsets_1d else 0),
        Int64(offset_step_span if offsets_1d else 0),
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        tensor_address(progress),
        tensor_address(tokens_out),
        tensor_address(norm_out),
        Int32(tokens_out.stride(0)),
        Int32(norm_out.stride(0)),
        Int32(ws.rank),
        Int32(dummy_slot_row),
        Float32(float(greedy_threshold)),
        *extra,
        stream,
    )
    if store_scaled:
        norm_fn = base._compiled_normalize(has_slots, slots_i64, use_pdl)
        norm_fn(
            Int64(stage_probs.data_ptr()),
            Int64(stage_probs.stride(0)),
            Int64(stage_probs.stride(1)),
            Int64(slots.data_ptr() if has_slots else 0),
            Int64(temperatures.data_ptr()),
            Int64(norm_out.data_ptr()),
            Int64(norm_out.stride(0)),
            Int64(tokens_out.data_ptr()),
            Int64(tokens_out.stride(0)),
            Int32(num_reqs),
            Int32(num_steps),
            Int32(shard_width),
            Int32(col_base),
            Float32(float(greedy_threshold)),
            stream,
        )

    return tokens_out
