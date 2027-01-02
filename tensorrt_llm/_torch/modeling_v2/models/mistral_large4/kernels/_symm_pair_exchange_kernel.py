# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MNNVL ``symm_mem`` multicast pair-exchange and fused RNN-Markov gate kernels.

1. :class:`SymmPairExchangeKernel`: 1-CTA 3-slot MNNVL multicast pair-exchange + exact
   ``torch.argmax`` reduction using ``ld.relaxed.sys.global.v4.u32`` spin-polling with a single
   post-poll ``fence.acquire.sys``, overlapped ``st.relaxed.sys.global.v4.b32`` clear of
   ``clear_slot = (cur_slot + 2) % 3`` during the NVLink flight, and optional direct store of
   int32 token ids into ``tokens[:, tok_col]``.
2. :class:`FusedSymmExchangeMarkovGateKernel`: 64-CTA fused kernel combining optional
   :class:`SymmPairExchangeKernel` (on CTA 0) + token store + ``[state | emb(prev)]`` gather +
   L2-resident ``W_se`` (``[1536, 1024]``) GEMV + pre-projected ``h_proj`` + ``joint_bias`` +
   exact BF16-rounded RNN-Markov gate (``state_out``, ``emitted_out``).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir as _ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

PING_PONG = 3
EPOCH_WRAP = (
    PING_PONG << 29
)  # Multiple of PING_PONG below 2^31 so cur_epoch % 3 never wraps negative.
STATE_WORDS = 8
_STATE_EPOCH = 0
_STATE_SLOT_ROWS = 1  # slots 1, 2, 3
_STATE_READY_EPOCH = 4
_STATE_DONE_CNT = 5
SENTINEL_U32 = 0xFFFFFFFF
SENTINEL_I32 = -1
NUM_THREADS = 256
NUM_WARPS = NUM_THREADS // 32
FUSED_GRID_CTAS = 64
MARKOV_RANK = 512
_TILE_ROWS = 4
_LOG2E = 1.4426950408889634


@dsl_user_op
def _multimem_st_relaxed_sys_v4_u32(mc_addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(mc_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_v4_u32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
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
        cutlass.Uint32(llvm.extractvalue(T.i32(), ret, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_global_i32(addr, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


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
def _fence_acquire_sys(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acquire.sys;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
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
def _fence_proxy_alias(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.alias;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_release_gpu_u32(addr, val, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.add.release.gpu.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _round_bf16_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\t.reg .u32 r;\n\t"
            "cvt.rn.bf16.f32 h, $1;\n\t"
            "cvt.u32.u16 r, h;\n\t"
            "shl.b32 r, r, 16;\n\t"
            "mov.b32 $0, r;\n\t}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _tanh_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_dot_f32(w_a, w_b, acc, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Int32(w_a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(w_b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(acc).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .u32 al, ah, bl, bh;\n\t.reg .f32 fal, fah, fbl, fbh, t;\n\t"
            "shl.b32 al, $1, 16;\n\t"
            "and.b32 ah, $1, 0xFFFF0000;\n\t"
            "shl.b32 bl, $2, 16;\n\t"
            "and.b32 bh, $2, 0xFFFF0000;\n\t"
            "mov.b32 fal, al;\n\t"
            "mov.b32 fah, ah;\n\t"
            "mov.b32 fbl, bl;\n\t"
            "mov.b32 fbh, bh;\n\t"
            "fma.rn.f32 t, fal, fbl, $3;\n\t"
            "fma.rn.f32 $0, fah, fbh, t;\n\t}",
            "=f,r,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _f32_to_u32(x):
    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, x.ir_value()))


@cute.jit
def _u32_to_f32(x):
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, x.ir_value()))


@cute.jit
def _argmax_combine(val_a, idx_a, val_b, idx_b):
    """Exact ``torch.argmax`` order: NaN beats any number, equal values go to lower index."""
    nan_a = val_a != val_a
    nan_b = val_b != val_b
    take_a = cutlass.Boolean(False)
    if nan_a:
        take_a = (not nan_b) | (idx_a < idx_b)
    elif not nan_b:
        take_a = (val_a > val_b) | ((val_a == val_b) & (idx_a < idx_b))
    out_v = val_b
    out_i = idx_b
    if take_a:
        out_v = val_a
        out_i = idx_a
    return out_v, out_i


@cute.jit
def _warp_argmax_32(val, idx):
    lane = cute.arch.lane_idx()
    for off in cutlass.range_constexpr(5):
        step = 16 >> off
        ov = cute.arch.shuffle_sync(val, lane ^ cutlass.Int32(step))
        oi = cute.arch.shuffle_sync(idx, lane ^ cutlass.Int32(step))
        val, idx = _argmax_combine(val, idx, ov, oi)
    return val, idx


@cute.jit
def _warp_sum_32(val):
    lane = cute.arch.lane_idx()
    for off in cutlass.range_constexpr(5):
        step = 16 >> off
        val = val + cute.arch.shuffle_sync(val, lane ^ cutlass.Int32(step))
    return val


class SymmPairExchangeKernel:
    """1-CTA 3-slot MNNVL multicast pair-exchange + exact argmax reduction."""

    def __init__(
        self,
        tp_rank: int,
        world_size: int,
        max_rows: int,
        use_multicast: bool = True,
        use_pdl: bool = False,
    ):
        assert 2 <= world_size <= 32
        self.tp_rank = int(tp_rank)
        self.world = int(world_size)
        self.max_rows = int(max_rows)
        self.use_mc = bool(use_multicast)
        self.use_pdl = bool(use_pdl)

    @cute.kernel
    def kernel(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        out_pairs: cute.Tensor,
        out_tokens_i64: cute.Tensor,
        out_tokens_i32: cute.Tensor,
        tok_col: cutlass.Int32,
        write_mode: cutlass.Int32,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        mc_base: cutlass.Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        zero = cutlass.Int32(0)
        rows = cute.size(local_pairs, mode=[0])
        neg_inf = _u32_to_f32(cutlass.Uint32(0xFF800000))
        int32_max = cutlass.Int32(0x7FFFFFFF)
        sentinel = cutlass.Uint32(SENTINEL_U32)

        epoch_ptr = (state.iterator + cutlass.Int64(_STATE_EPOCH)).llvm_ptr
        cur_epoch = cute.arch.load(epoch_ptr, cutlass.Int32, sem="acquire", scope="gpu")
        cur_slot = cur_epoch % cutlass.Int32(PING_PONG)
        clear_slot = (cur_slot + cutlass.Int32(2)) % cutlass.Int32(PING_PONG)
        clear_rows_ptr = (
            state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(clear_slot)
        ).llvm_ptr
        clear_rows = cute.arch.load(clear_rows_ptr, cutlass.Int32, sem="acquire", scope="gpu")
        uc_base = uc_buf.iterator.toint()

        # Step 1: Reduce local splits per row and 1-shot multicast publish to all peers.
        if cutlass.const_expr(self.use_mc):
            _fence_proxy_alias()
        row = warp
        while row < rows:
            best_v = neg_inf
            best_i = int32_max
            s = lane
            while s < splits:
                v = local_pairs[row, s * cutlass.Int32(2)]
                gi = cutlass.Int32(local_pairs[row, s * cutlass.Int32(2) + cutlass.Int32(1)])
                best_v, best_i = _argmax_combine(best_v, best_i, v, gi)
                s = s + cutlass.Int32(32)
            best_v, best_i = _warp_argmax_32(best_v, best_i)
            if lane == zero:
                off = (
                    (cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows) + cutlass.Int64(row))
                    * cutlass.Int64(self.world)
                    + cutlass.Int64(self.tp_rank)
                ) * cutlass.Int64(16)
                w0 = _f32_to_u32(best_v)
                w0 = cutlass.select_(w0 == sentinel, cutlass.Uint32(0x7FC00000), w0)
                w1 = cutlass.Uint32(best_i)
                w2 = cutlass.Uint32(cur_slot)
                w3 = cutlass.Uint32(0)
                if cutlass.const_expr(self.use_mc):
                    _multimem_st_relaxed_sys_v4_u32(mc_base + off, w0, w1, w2, w3)
                else:
                    for peer in cutlass.range_constexpr(self.world):
                        _st_relaxed_sys_v4_u32(peer_ptrs[peer] + off, w0, w1, w2, w3)
            row = row + cutlass.Int32(NUM_WARPS)

        # Step 1b: Overlap local clear_slot=(cur_slot+2)%3 reset with the NVLink flight.
        total_clear = clear_rows * cutlass.Int32(self.world)
        clear_base = uc_base + cutlass.Int64(clear_slot) * cutlass.Int64(
            self.max_rows * self.world
        ) * cutlass.Int64(16)
        cidx = tid
        while cidx < total_clear:
            _st_relaxed_sys_v4_u32(
                clear_base + cutlass.Int64(cidx) * cutlass.Int64(16),
                sentinel,
                sentinel,
                sentinel,
                sentinel,
            )
            cidx = cidx + cutlass.Int32(NUM_THREADS)
        if cutlass.const_expr(self.use_mc):
            _fence_proxy_alias()
        _fence_acq_rel_sys()

        # Step 2: Relaxed-sys poll all W peers per row + single acquire fence + global argmax.
        row = warp
        while row < rows:
            pv = neg_inf
            pi = int32_max
            if lane < cutlass.Int32(self.world):
                peer = (cutlass.Int32(self.tp_rank) + lane) % cutlass.Int32(self.world)
                addr = uc_base + (
                    (cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows) + cutlass.Int64(row))
                    * cutlass.Int64(self.world)
                    + cutlass.Int64(peer)
                ) * cutlass.Int64(16)
                w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
                while (w0 == sentinel) | (w1 == sentinel) | (w2 == sentinel) | (w3 == sentinel):
                    w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
                pv = _u32_to_f32(w0)
                pi = cutlass.Int32(w1)
            _fence_acquire_sys()
            pv, pi = _warp_argmax_32(pv, pi)
            if lane == zero:
                out_pairs[row, zero] = pv
                out_pairs[row, cutlass.Int32(1)] = cutlass.Float32(pi)
                if write_mode == cutlass.Int32(1):
                    out_tokens_i64[row] = cutlass.Int64(pi)
                elif write_mode == cutlass.Int32(2):
                    out_tokens_i32[row, tok_col] = pi
            row = row + cutlass.Int32(NUM_WARPS)

        # Step 3: CTA barrier ensures all clears + polls finished before advancing epoch.
        cute.arch.barrier()
        if tid == zero:
            cur_rows_ptr = (
                state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(cur_slot)
            ).llvm_ptr
            cute.arch.store(cur_rows_ptr, rows, sem="release", scope="gpu")
            cute.arch.store(
                epoch_ptr,
                (cur_epoch + cutlass.Int32(1)) % cutlass.Int32(EPOCH_WRAP),
                sem="release",
                scope="gpu",
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        out_pairs: cute.Tensor,
        out_tokens_i64: cute.Tensor,
        out_tokens_i32: cute.Tensor,
        tok_col: cutlass.Int32,
        write_mode: cutlass.Int32,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        mc_base: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local_pairs,
            splits,
            out_pairs,
            out_tokens_i64,
            out_tokens_i32,
            tok_col,
            write_mode,
            uc_buf,
            peer_ptrs,
            state,
            mc_base,
        ).launch(
            grid=(1, 1, 1),
            block=(NUM_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


SymmPairExchangeKernel.kernel.set_name_prefix(
    SymmPairExchangeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class FusedSymmExchangeMarkovGateKernel:
    """64-CTA fused (optional SymmPairExchange) + emb/state gather + W_se GEMV + MarkovGate.

    Grid = (64, 1, 1), block = (256, 1, 1) -> 512 warps total, 1 warp per output dim
    ``d in [0, 512)`` computing ``(gate_d, cand_d, emit_d)`` simultaneously.
    When ``do_exchange=False`` (step 0): reads ``anchor_tok``, skips ``W_s`` (initial state=0),
    reads only ``W_e`` (1.57 MB), adds ``h_proj + joint_bias``, and writes ``state_out, emit_out``.
    When ``do_exchange=True`` (steps 1..K-1): CTA 0 performs MNNVL multicast exchange + overlapped
    ``clear_slot`` + stores ``tokens_out[:, write_col]`` and signals ``ready_epoch``; all 64 CTAs
    then read ``W_se`` (3.15 MB, tiled up to 4 rows per weight pass) and compute the gated update.
    """

    def __init__(
        self,
        tp_rank: int,
        world_size: int,
        max_rows: int,
        do_exchange: bool = True,
        use_multicast: bool = True,
        use_pdl: bool = False,
    ):
        assert 1 <= world_size <= 32
        self.tp_rank = int(tp_rank)
        self.world = int(world_size)
        self.max_rows = int(max_rows)
        self.do_exchange = bool(do_exchange)
        self.use_mc = bool(use_multicast)
        self.use_pdl = bool(use_pdl)

    @cute.kernel
    def kernel(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        anchor_tok: cute.Tensor,
        tokens_out: cute.Tensor,
        write_col: cutlass.Int32,
        emb_w: cute.Tensor,
        vocab: cutlass.Int32,
        state_in: cute.Tensor,
        w_se: cute.Tensor,
        h_proj: cute.Tensor,
        joint_bias: cute.Tensor,
        state_out: cute.Tensor,
        emitted_out: cute.Tensor,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        scratch_tok: cute.Tensor,
        mc_base: cutlass.Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = tid // cutlass.Int32(32)
        zero = cutlass.Int32(0)
        rows = cute.size(state_out, mode=[0])
        d = cta * cutlass.Int32(NUM_WARPS) + warp

        smem = SmemAllocator()
        # 4 rows x 512 int32 (= 1024 bf16: [state(256 i32) | emb(256 i32)]) = 8 KB SMEM
        s_se = smem.allocate_tensor(cutlass.Int32, cute.make_layout((_TILE_ROWS, MARKOV_RANK)), 128)

        # Preload this warp's 3 scalar biases (hidden during NVLink flight on CTA > 0).
        bias_g = cutlass.Float32(joint_bias[d])
        bias_c = cutlass.Float32(joint_bias[d + cutlass.Int32(MARKOV_RANK)])
        bias_e = cutlass.Float32(joint_bias[d + cutlass.Int32(2 * MARKOV_RANK)])

        cur_epoch = cutlass.Int32(0)
        cur_slot = cutlass.Int32(0)
        target_epoch = cutlass.Int32(0)
        epoch_ptr = (state.iterator + cutlass.Int64(_STATE_EPOCH)).llvm_ptr
        ready_ptr = (state.iterator + cutlass.Int64(_STATE_READY_EPOCH)).llvm_ptr

        if cutlass.const_expr(self.do_exchange):
            cur_epoch = cute.arch.load(epoch_ptr, cutlass.Int32, sem="acquire", scope="gpu")
            cur_slot = cur_epoch % cutlass.Int32(PING_PONG)
            target_epoch = (cur_epoch + cutlass.Int32(1)) % cutlass.Int32(EPOCH_WRAP)
            if cta == zero:
                neg_inf = _u32_to_f32(cutlass.Uint32(0xFF800000))
                int32_max = cutlass.Int32(0x7FFFFFFF)
                sentinel = cutlass.Uint32(SENTINEL_U32)
                clear_slot = (cur_slot + cutlass.Int32(2)) % cutlass.Int32(PING_PONG)
                clear_rows_ptr = (
                    state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(clear_slot)
                ).llvm_ptr
                clear_rows = cute.arch.load(
                    clear_rows_ptr, cutlass.Int32, sem="acquire", scope="gpu"
                )
                uc_base = uc_buf.iterator.toint()

                # Publish local argmax per row.
                if cutlass.const_expr(self.use_mc):
                    _fence_proxy_alias()
                row = warp
                while row < rows:
                    best_v = neg_inf
                    best_i = int32_max
                    s = lane
                    while s < splits:
                        v = local_pairs[row, s * cutlass.Int32(2)]
                        gi = cutlass.Int32(
                            local_pairs[row, s * cutlass.Int32(2) + cutlass.Int32(1)]
                        )
                        best_v, best_i = _argmax_combine(best_v, best_i, v, gi)
                        s = s + cutlass.Int32(32)
                    best_v, best_i = _warp_argmax_32(best_v, best_i)
                    if lane == zero:
                        off = (
                            (
                                cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows)
                                + cutlass.Int64(row)
                            )
                            * cutlass.Int64(self.world)
                            + cutlass.Int64(self.tp_rank)
                        ) * cutlass.Int64(16)
                        w0 = _f32_to_u32(best_v)
                        w0 = cutlass.select_(w0 == sentinel, cutlass.Uint32(0x7FC00000), w0)
                        w1 = cutlass.Uint32(best_i)
                        w2 = cutlass.Uint32(cur_slot)
                        w3 = cutlass.Uint32(0)
                        if cutlass.const_expr(self.use_mc):
                            _multimem_st_relaxed_sys_v4_u32(mc_base + off, w0, w1, w2, w3)
                        else:
                            for peer in cutlass.range_constexpr(self.world):
                                _st_relaxed_sys_v4_u32(peer_ptrs[peer] + off, w0, w1, w2, w3)
                    row = row + cutlass.Int32(NUM_WARPS)

                # Overlapped local clear of clear_slot during NVLink flight.
                total_clear = clear_rows * cutlass.Int32(self.world)
                clear_base = uc_base + cutlass.Int64(clear_slot) * cutlass.Int64(
                    self.max_rows * self.world
                ) * cutlass.Int64(16)
                cidx = tid
                while cidx < total_clear:
                    _st_relaxed_sys_v4_u32(
                        clear_base + cutlass.Int64(cidx) * cutlass.Int64(16),
                        sentinel,
                        sentinel,
                        sentinel,
                        sentinel,
                    )
                    cidx = cidx + cutlass.Int32(NUM_THREADS)
                if cutlass.const_expr(self.use_mc):
                    _fence_proxy_alias()
                _fence_acq_rel_sys()

                # Poll all W peers with relaxed.sys + single acquire fence.
                row = warp
                while row < rows:
                    pv = neg_inf
                    pi = int32_max
                    if lane < cutlass.Int32(self.world):
                        peer = (cutlass.Int32(self.tp_rank) + lane) % cutlass.Int32(self.world)
                        addr = uc_base + (
                            (
                                cutlass.Int64(cur_slot) * cutlass.Int64(self.max_rows)
                                + cutlass.Int64(row)
                            )
                            * cutlass.Int64(self.world)
                            + cutlass.Int64(peer)
                        ) * cutlass.Int64(16)
                        w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
                        while (
                            (w0 == sentinel)
                            | (w1 == sentinel)
                            | (w2 == sentinel)
                            | (w3 == sentinel)
                        ):
                            w0, w1, w2, w3 = _ld_relaxed_sys_v4_u32(addr)
                        pv = _u32_to_f32(w0)
                        pi = cutlass.Int32(w1)
                    _fence_acquire_sys()
                    pv, pi = _warp_argmax_32(pv, pi)
                    if lane == zero:
                        tokens_out[row, write_col] = pi
                        scratch_tok[row] = pi
                    row = row + cutlass.Int32(NUM_WARPS)

                cute.arch.barrier()
                if tid == zero:
                    cute.arch.store(ready_ptr, target_epoch, sem="release", scope="gpu")
            else:
                if tid == zero:
                    seen = cute.arch.load(ready_ptr, cutlass.Int32, sem="acquire", scope="gpu")
                    while seen != target_epoch:
                        seen = cute.arch.load(ready_ptr, cutlass.Int32, sem="acquire", scope="gpu")
                cute.arch.barrier()

        # Phase B: Tile rows in chunks of _TILE_ROWS=4, reading W_se ONCE per tile.
        w_se_base = w_se.iterator.toint()
        emb_base = emb_w.iterator.toint()
        state_in_base = state_in.iterator.toint()
        row_g_base = w_se_base + cutlass.Int64(d) * cutlass.Int64(2 * MARKOV_RANK * 2)
        row_c_base = w_se_base + cutlass.Int64(d + cutlass.Int32(MARKOV_RANK)) * cutlass.Int64(
            2 * MARKOV_RANK * 2
        )
        row_e_base = w_se_base + cutlass.Int64(d + cutlass.Int32(2 * MARKOV_RANK)) * cutlass.Int64(
            2 * MARKOV_RANK * 2
        )
        k_start: cutlass.Constexpr[int] = 0 if self.do_exchange else 256
        k_iters: cutlass.Constexpr[int] = 4 if self.do_exchange else 2

        r0 = cutlass.Int32(0)
        while r0 < rows:
            r_cnt = rows - r0
            if r_cnt > cutlass.Int32(_TILE_ROWS):
                r_cnt = cutlass.Int32(_TILE_ROWS)

            # Cooperatively fill s_se[0.._TILE_ROWS-1, :] using all 256 threads (2 bf16 / thread).
            for rb in cutlass.range_constexpr(_TILE_ROWS):
                if cutlass.Int32(rb) < r_cnt:
                    r_cur = r0 + cutlass.Int32(rb)
                    if cutlass.const_expr(self.do_exchange):
                        tok_i = scratch_tok[r_cur]
                        st_ptr = (
                            state_in_base
                            + cutlass.Int64(r_cur) * cutlass.Int64(MARKOV_RANK * 2)
                            + cutlass.Int64(tid) * cutlass.Int64(4)
                        )
                        s_se[rb, tid] = _ld_global_i32(st_ptr)
                    else:
                        tok_i = cutlass.Int32(anchor_tok[r_cur])
                    valid = (tok_i >= zero) & (tok_i < vocab)
                    emb_word = cutlass.Int32(0)
                    if valid:
                        e_ptr = (
                            emb_base
                            + cutlass.Int64(tok_i) * cutlass.Int64(MARKOV_RANK * 2)
                            + cutlass.Int64(tid) * cutlass.Int64(4)
                        )
                        emb_word = _ld_global_i32(e_ptr)
                    s_se[rb, tid + cutlass.Int32(256)] = emb_word
                else:
                    if cutlass.const_expr(self.do_exchange):
                        s_se[rb, tid] = zero
                    s_se[rb, tid + cutlass.Int32(256)] = zero
            cute.arch.barrier()

            ag0 = cutlass.Float32(0.0)
            ag1 = cutlass.Float32(0.0)
            ag2 = cutlass.Float32(0.0)
            ag3 = cutlass.Float32(0.0)
            ac0 = cutlass.Float32(0.0)
            ac1 = cutlass.Float32(0.0)
            ac2 = cutlass.Float32(0.0)
            ac3 = cutlass.Float32(0.0)
            ae0 = cutlass.Float32(0.0)
            ae1 = cutlass.Float32(0.0)
            ae2 = cutlass.Float32(0.0)
            ae3 = cutlass.Float32(0.0)

            for ki in cutlass.range_constexpr(k_iters):
                w_word_off = cutlass.Int32(k_start + ki * 128) + lane * cutlass.Int32(4)
                byte_off = cutlass.Int64(w_word_off) * cutlass.Int64(4)
                wg = _ld_global_v4_u32(row_g_base + byte_off)
                wc = _ld_global_v4_u32(row_c_base + byte_off)
                we = _ld_global_v4_u32(row_e_base + byte_off)
                for j in cutlass.range_constexpr(4):
                    xw0 = s_se[0, w_word_off + cutlass.Int32(j)]
                    xw1 = s_se[1, w_word_off + cutlass.Int32(j)]
                    xw2 = s_se[2, w_word_off + cutlass.Int32(j)]
                    xw3 = s_se[3, w_word_off + cutlass.Int32(j)]
                    ag0 = _bf16x2_dot_f32(wg[j], xw0, ag0)
                    ac0 = _bf16x2_dot_f32(wc[j], xw0, ac0)
                    ae0 = _bf16x2_dot_f32(we[j], xw0, ae0)
                    ag1 = _bf16x2_dot_f32(wg[j], xw1, ag1)
                    ac1 = _bf16x2_dot_f32(wc[j], xw1, ac1)
                    ae1 = _bf16x2_dot_f32(we[j], xw1, ae1)
                    ag2 = _bf16x2_dot_f32(wg[j], xw2, ag2)
                    ac2 = _bf16x2_dot_f32(wc[j], xw2, ac2)
                    ae2 = _bf16x2_dot_f32(we[j], xw2, ae2)
                    ag3 = _bf16x2_dot_f32(wg[j], xw3, ag3)
                    ac3 = _bf16x2_dot_f32(wc[j], xw3, ac3)
                    ae3 = _bf16x2_dot_f32(we[j], xw3, ae3)

            sg_tuple = (_warp_sum_32(ag0), _warp_sum_32(ag1), _warp_sum_32(ag2), _warp_sum_32(ag3))
            sc_tuple = (_warp_sum_32(ac0), _warp_sum_32(ac1), _warp_sum_32(ac2), _warp_sum_32(ac3))
            se_tuple = (_warp_sum_32(ae0), _warp_sum_32(ae1), _warp_sum_32(ae2), _warp_sum_32(ae3))
            for rb in cutlass.range_constexpr(_TILE_ROWS):
                if (cutlass.Int32(rb) < r_cnt) & (lane == zero):
                    r_cur = r0 + cutlass.Int32(rb)
                    hg = cutlass.Float32(h_proj[r_cur, d])
                    hc = cutlass.Float32(h_proj[r_cur, d + cutlass.Int32(MARKOV_RANK)])
                    he = cutlass.Float32(h_proj[r_cur, d + cutlass.Int32(2 * MARKOV_RANK)])
                    g_v = _round_bf16_f32(_round_bf16_f32(sg_tuple[rb] + hg) + bias_g)
                    c_v = _round_bf16_f32(_round_bf16_f32(sc_tuple[rb] + hc) + bias_c)
                    e_v = _round_bf16_f32(_round_bf16_f32(se_tuple[rb] + he) + bias_e)
                    gate_v = _round_bf16_f32(
                        _div_rn_f32(
                            cutlass.Float32(1.0),
                            cutlass.Float32(1.0) + _ex2_approx_f32(-g_v * cutlass.Float32(_LOG2E)),
                        )
                    )
                    st_old = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.do_exchange):
                        st_old = cutlass.Float32(state_in[r_cur, d])
                    kept = _round_bf16_f32(gate_v * st_old)
                    upd = _round_bf16_f32(
                        _round_bf16_f32(cutlass.Float32(1.0) - gate_v)
                        * _round_bf16_f32(_tanh_approx_f32(c_v))
                    )
                    state_out[r_cur, d] = cutlass.BFloat16(kept + upd)
                    emitted_out[r_cur, d] = cutlass.BFloat16(_tanh_approx_f32(e_v))
            cute.arch.barrier()
            r0 = r0 + cutlass.Int32(_TILE_ROWS)

        if cutlass.const_expr(self.do_exchange):
            if tid == zero:
                done_ptr = state.iterator.toint() + cutlass.Int64(_STATE_DONE_CNT * 4)
                prev_done = _atom_add_release_gpu_u32(done_ptr, cutlass.Int32(1))
                if prev_done == cutlass.Int32(FUSED_GRID_CTAS - 1):
                    done_llvm = (state.iterator + cutlass.Int64(_STATE_DONE_CNT)).llvm_ptr
                    cur_rows_ptr = (
                        state.iterator + cutlass.Int64(_STATE_SLOT_ROWS) + cutlass.Int64(cur_slot)
                    ).llvm_ptr
                    cute.arch.store(done_llvm, zero, sem="release", scope="gpu")
                    cute.arch.store(cur_rows_ptr, rows, sem="release", scope="gpu")
                    cute.arch.store(epoch_ptr, target_epoch, sem="release", scope="gpu")
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        local_pairs: cute.Tensor,
        splits: cutlass.Int32,
        anchor_tok: cute.Tensor,
        tokens_out: cute.Tensor,
        write_col: cutlass.Int32,
        emb_w: cute.Tensor,
        vocab: cutlass.Int32,
        state_in: cute.Tensor,
        w_se: cute.Tensor,
        h_proj: cute.Tensor,
        joint_bias: cute.Tensor,
        state_out: cute.Tensor,
        emitted_out: cute.Tensor,
        uc_buf: cute.Tensor,
        peer_ptrs: cute.Tensor,
        state: cute.Tensor,
        scratch_tok: cute.Tensor,
        mc_base: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            local_pairs,
            splits,
            anchor_tok,
            tokens_out,
            write_col,
            emb_w,
            vocab,
            state_in,
            w_se,
            h_proj,
            joint_bias,
            state_out,
            emitted_out,
            uc_buf,
            peer_ptrs,
            state,
            scratch_tok,
            mc_base,
        ).launch(
            grid=(FUSED_GRID_CTAS, 1, 1),
            block=(NUM_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


FusedSymmExchangeMarkovGateKernel.kernel.set_name_prefix(
    FusedSymmExchangeMarkovGateKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
