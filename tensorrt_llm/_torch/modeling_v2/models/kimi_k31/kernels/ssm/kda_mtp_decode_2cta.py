# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA multi-token verify sized for two CTAs per SM (large batches).

``kda_mtp_decode_v2.k31_kda_mtp_verify`` runs it by default for every packed, fused-norm verify whose grid has
more (head, request) tiles than the GPU has SMs (attention-DP generation servers); the host side is at the end of
this module.

Computes exactly what ``kda_mtp_decode_v2.kda_decode_mtp_v2_kernel`` computes on its runtime
contract (packed rows, fused gated RMSNorm with a bf16 output, 3xTF32 chunk recurrence, fp32
state, bf16 projections and conv caches, fp32 replay gates, one CTA per (head, request)
tile, forget gate from the projection) with the same arithmetic in the same order, so outputs,
committed state, conv windows and replay caches are bitwise identical. A tile still takes one
512-thread CTA; the footprint shrinks so that two tiles share an SM when the grid has more tiles
than SMs:

* **Tensor memory: 256 columns.** S0 enters GEMM1 as two sequential A operands in the same 128
  columns (S0 hi for GEMM1, then S0 lo for the K~ sweep, issued in v2's order), and the GEMM2
  accumulator (S0 * decay) is seeded into those columns once GEMM1 is done. D4 | D2 | D1 | D3
  = 208 columns.
* **Shared memory: <= 114 KB** (113.7 KB at seven drafts). One 64 KB region holds, in turn, the
  S0 TMA boxes (S0 is moved into registers and its hi part into tensor memory right after the
  precompute), the GEMM3 tiles with the cumulative gates and e^{G_c}, the GEMM1 / Kbar / Bcoef
  tiles once GEMM3 is done, V' over the GEMM1 tiles once GEMM1 is done, and finally the
  committed-state TMA boxes. The raw conv inputs stay bf16 (the committed window and replay
  rows land through ``cp.async``; the new tokens are indexed by token, not position, so their
  placement does not wait for the accepted count), q is staged for the new tokens only, the
  gate warps keep their token's raw gate, dt_bias and A_log in registers (gate of four
  consecutive channels per lane), the epilogue keeps its output-norm operands in registers, and
  the GEMM3 result reuses the conv-weight words. Kbar and V' go straight into their swizzled
  tiles from the row-per-thread producers.
* **Registers: 64 per thread** (``min_blocks_per_mp=2``); D1 is read from tensor memory in the
  16-column pieces each consumer needs. The tensor-memory allocation permit is released right
  after the allocation so that the SM's other CTA can allocate.
The SM103 streaming k5 variant interleaves GEMM3 and GEMM1 operands in four 16 KiB K slices.
It publishes both together so GEMM1 can consume S0 hi before GEMM3 starts and S0 lo while
GEMM3 runs. Each of the two warpgroups owns two 32-column strips of the same state tile.
Eight warps share the new-token and replay work and each live token gets a warp for its output
norm. The BF16 beta path stages aligned read-only pairs in shared memory. Both variants
preserve the order of all reductions.

* **Named barriers: ids <= 4, all compile-time constants** (see ``BAR_WG0``), which SM107 needs
  to co-schedule two CTAs.

A tile alone on an SM is in general not faster than in the v2 kernel (the precompute reads bf16
and GEMM1's two A operands are serialized), while two tiles per SM finish sooner than two waves
of v2 tiles, so the kernel pays off for grids with more tiles than SMs.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.typing import Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda.kda_mtp_decode import (
    NUM_THREADS,
    T_PAD,
    TILE_K,
    round_tf32,
    swz64_k16,
    tcgen05_fence_after_thread_sync,
    tcgen05_fence_before_thread_sync,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_v2 import (
    _state_tma_atoms,
    _verify_mma_atoms,
    asm_words,
    gaddr,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    ld_row4,
    saddr,
    st_asm,
    st_global_b32x2,
    st_row4,
    st_shared_f32x4,
    unpack4,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.kda_mtp_decode_v2 import (
    ld_shared_f32x4 as _ld_shared_f32x4,
)

TMEM_COLS = 256
# L2 cache policy of an evict-last load (the 64-bit value ``createpolicy.fractional.L2::evict_last`` makes for the
# whole line range): the S0 lines then outlive the streaming weight reads of the kernels around this one.
L2_EVICT_LAST_POLICY = 0x14F0000000000000
L2_EVICT_FIRST_POLICY = 0x12F0000000000000
# The 64 KB operand region (floats), used in turn as
#   P0: the S0 TMA boxes (128 B swizzled rows: four 128 x 32 fp32 boxes),
#       until S0 is in registers
#   P1: A3 = [Kf; Qf hi; Qf lo; -] 64 x 128, B3 hi / lo 16 x 128 (GEMM3), the cumulative gates
#       and e^{G_c} (both kept through P2 / P3)
#   P2 (once GEMM3 is done): B1 = [K~hi; Q~; K~lo] 48 x 128, B1k = K~hi 16 x 128, then
#      [Bcoef hi; Kbar hi] and [Bcoef lo; Kbar lo] (16 + 128) x 16 each (GEMM2 B tiles)
#   P3 (once GEMM1 is done): A2 hi / lo = V'^T 128 x 16 over B1
#   P4 (once GEMM2 is done): the committed-state TMA boxes
OFF_A3 = 0
OFF_B3HI = 8192
OFF_B3LO = 10240
OFF_B1 = 0
OFF_B1K = 6144
OFF_B4HI = 8192
OFF_B2HI = 8448
OFF_B4LO = 10496
OFF_B2LO = 10752
OFF_E = 12800
OFF_EC = 14720
OFF_A2HI = 0
OFF_A2LO = 2048
REGION_FLOATS = 16384
# Named barrier ids (0 is the CTA-wide barrier), all compile-time constants. An SM reserves
# (max id + 1) named barriers per CTA and SM107 co-schedules two CTAs only up to id 4, so the ids
# are reused across phases that CTA-wide barriers separate: BAR_WG0 + wg (1..4) are the
# per-warpgroup GEMM3 barriers, the store / TMEM-release barriers of the epilogue take ids 1..3
# again.
BAR_WG0 = 1
BAR_STORE_LO = 1  # committed-state boxes staged, threads 0..255
BAR_STORE_HI = 2  # committed-state boxes staged, threads 256..511
BAR_TMEM_FREE = 3  # last TMEM reads done -> warp 0 frees the columns


@dsl_user_op
def _cp_async_4(smem_addr, gmem_addr, *, loc=None, ip=None):
    st_asm(
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_8(smem_addr, gmem_addr, *, loc=None, ip=None):
    st_asm(
        "cp.async.ca.shared.global [$0], [$1], 8;",
        "r,l",
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16(smem_addr, gmem_addr, *, loc=None, ip=None):
    st_asm(
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        [
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    st_asm("cp.async.commit_group;", "", [], loc=loc, ip=ip)


@dsl_user_op
def _cp_async_wait_all(*, loc=None, ip=None):
    st_asm("cp.async.wait_group 0;", "", [], loc=loc, ip=ip)


@dsl_user_op
def _tmem_ld_x1(taddr, *, loc=None, ip=None) -> cutlass.Float32:
    """One 32-bit tensor-memory word per lane (``tcgen05.ld 32x32b.x1``) at ``taddr``."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(taddr).ir_value(loc=loc, ip=ip)],
            "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _ld_shared_b32x2(addr):
    return asm_words(
        2,
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        [cutlass.Int32(addr).ir_value()],
        loc=None,
        ip=None,
    )


def _st_shared_b32x2(addr, a, b):
    st_asm(
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        [cutlass.Int32(addr).ir_value(), cutlass.Int32(a).ir_value(), cutlass.Int32(b).ir_value()],
    )


def _st_global_u8(addr, value):
    st_asm(
        "st.global.u8 [$0], $1;",
        "l,r",
        [Int64(addr).ir_value(), cutlass.Int32(value).ir_value()],
    )


@dsl_user_op
def _absmax_bf16x2(a, b, *, loc=None, ip=None):
    """``max.xorsign.abs.bf16x2``: the |x| max of the MXFP8 quantizer (``mxfp8_lowm_gemm``)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip)],
            "max.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_b32(cond, a, b, *, loc=None, ip=None):
    """32-bit ``a if cond != 0 else b``."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (cond, a, b)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b32 $0, $2, $3, p;\n}",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _mx_sf_offset(row, i_hv, i, sf_blocks):
    """Scale byte of row ``row``, 32-element group ``4 i_hv + i`` in the mid-M MXFP8 GEMM's
    ``[K/128][sf_blocks][512 B]`` layout (``mxfp8_lowm_gemm.Mxfp8MidQuantKernel``)."""
    rr = row & 127
    return (i_hv * sf_blocks + (row >> 7)) * 512 + (rr & 31) * 16 + (rr >> 5) * 4 + i


def _mx_mid_store(q_ptr, s_ptr, ys, row, i_hv, lane, sf_blocks, row_bytes):
    """The mid-M MXFP8 GEMM's activation of one (row, head) of the BF16 output on one warp:
    ``ys[i]`` (FP32, a BF16 value widened) is column ``128 i_hv + 32 i + lane``, so group ``i`` is
    the warp's ``ys[i]``. ``Mxfp8MidQuantKernel`` takes the |x| max of a group's even and of its odd
    elements (``max.xorsign.abs.bf16x2`` on packed pairs) and then ``_ue8m0_of_amax`` of the pair:
    here the butterfly over lane offsets 16, 8, 4, 2 keeps the parities apart (the max is order-free)
    and offset 1 brings the other one; the scale, the multiplier and the E4M3 conversion are the
    quantizer's own instructions on the same BF16 value. Every lane stores its code byte and the
    group's scale byte (one address, one value). Plain Python inlined at trace time."""
    from ..gemm.mxfp8_lowm_gemm import _bf16x2_inv_scale, _quant_bf16x8_to_e4m3, _ue8m0_of_amax

    odd = lane & cutlass.Int32(1)
    q_row = q_ptr + Int64(row) * row_bytes + Int64(i_hv * 128 + lane)
    for i in range(4):
        b32 = ys[i].bitcast(cutlass.Int32)
        word = b32 | ((b32 >> 16) & cutlass.Int32(0xFFFF))
        m = word
        for offset in [16, 8, 4, 2]:
            m = _absmax_bf16x2(
                m, cute.arch.shuffle_sync_bfly(m, offset=offset, mask=-1, mask_and_clamp=31)
            )
        other = cute.arch.shuffle_sync_bfly(m, offset=1, mask=-1, mask_and_clamp=31)
        even_max = _selp_b32(odd, other, m)
        odd_max = _selp_b32(odd, m, other)
        packed = (even_max & cutlass.Int32(0xFFFF)) | (odd_max & cutlass.Int32(-65536))
        e_a = _ue8m0_of_amax(packed)
        p0, _ = _quant_bf16x8_to_e4m3(word, word, word, word, _bf16x2_inv_scale(e_a))
        _st_global_u8(q_row + Int64(32 * i), p0 & cutlass.Int32(0xFF))
        _st_global_u8(s_ptr + Int64(_mx_sf_offset(row, i_hv, i, sf_blocks)), e_a)


def _load_new_token_qkv(
    x_q, x_k, x_v, tok_row, hk_off, hv_off, k4, r_new, use_flat_layout, i_h, i_hv
):
    """v2's new-token q / k / v loads (raw bf16 words, four channels per lane)."""
    if cutlass.const_expr(use_flat_layout):
        ld_row4(x_q, (0, tok_row, hk_off + k4), r_new, 0)
        ld_row4(x_k, (0, tok_row, hk_off + k4), r_new, 4)
        ld_row4(x_v, (0, tok_row, hv_off + k4), r_new, 8)
    else:
        ld_row4(x_q, (0, tok_row, i_h, k4), r_new, 0)
        ld_row4(x_k, (0, tok_row, i_h, k4), r_new, 4)
        ld_row4(x_v, (0, tok_row, i_hv, k4), r_new, 8)


@dsl_user_op
def _store_state_f32x8(addr: Int64, values, *, loc=None, ip=None):
    """Store one aligned 32-byte sector of committed FP32 state."""
    st_asm(
        "st.global.L1::no_allocate.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,f,f,f,f,f,f,f,f",
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [values[i].ir_value(loc=loc, ip=ip) for i in range(8)],
        loc=loc,
        ip=ip,
    )


@cute.jit
def _commit_state_half(
    state,
    slot,
    head,
    flat_head,
    value_row,
    warpgroup,
    atom,
    tile,
    fragment,
    half: cutlass.Constexpr[int],
    flat: cutlass.Constexpr[bool],
):
    """Drain two 32-column strips after their producing MMA has completed."""
    for strip in cutlass.range_constexpr(2 * half, 2 * half + 2):
        if warpgroup == strip % 2:
            for group in cutlass.range_constexpr(4):
                cute.copy(atom, tile[(None, None, None, 4 * strip + group)], fragment)
                cute.arch.fence_view_async_tmem_load()
                col = 32 * strip + 8 * group
                if cutlass.const_expr(flat):
                    ptr = gaddr(state, (flat_head, value_row, col))
                else:
                    ptr = gaddr(state, (slot, head, value_row, col))
                _store_state_f32x8(ptr, [fragment[i] for i in range(8)])


def _conv_weight_taps(weights, base, channel, channels, taps, packed):
    """Read a channel's four contiguous FP32 weights or the tap-major shared layout."""
    if packed:
        return _ld_shared_f32x4(saddr(weights, base + channel * 4))
    return [weights[base + tap * channels + channel] for tap in range(taps)]


def _interleave_k_slices(layout, slice_stride):
    """Keep the row swizzle and place successive 32-channel slices at a shared pitch."""
    outer = layout.outer
    stride = (outer.stride[0], outer.stride[1], (outer.stride[2][0], slice_stride), outer.stride[3])
    return cute.make_composed_layout(layout.inner, 0, cute.make_layout(outer.shape, stride=stride))


def _state_strip(iteration, wg, num_warpgroups, pipelined):
    if pipelined:
        return wg + iteration * num_warpgroups, iteration, True
    return iteration, iteration // num_warpgroups, wg == iteration % num_warpgroups


@cute.jit
def _project_state(
    mma,
    result,
    state,
    weight,
    barrier,
    K: cutlass.Constexpr[int],
    initialize: cutlass.Constexpr[bool],
):
    mma.set(tcgen05.Field.ACCUMULATE, not initialize)
    for kb_i in cutlass.range_constexpr(K // 8):
        cute.gemm(mma, result, state[(None, None, kb_i)], weight[(None, None, kb_i, 0)], result)
        if cutlass.const_expr(initialize):
            mma.set(tcgen05.Field.ACCUMULATE, True)
    with cute.arch.elect_one():
        tcgen05.commit(barrier)


@cute.jit
def _project_low_state(
    r_state,
    r8,
    st8,
    tX_st8,
    wg,
    warp_idx,
    num_warpgroups: cutlass.Constexpr[int],
    PIPELINED_STATE_STORE: cutlass.Constexpr[bool],
    tiled_mma1k,
    tD1k,
    tX_tf,
    tCrB1k,
    mbar1a,
    mbar1,
    K: cutlass.Constexpr[int],
):
    state_strips = 4 // num_warpgroups if PIPELINED_STATE_STORE else 4
    # ---- GEMM1's S0 lo sweep once the hi pass has read X
    cute.arch.mbarrier_wait(mbar1a, 0)
    tcgen05_fence_after_thread_sync()
    for iteration in cutlass.range_constexpr(state_strips):
        jj, register_strip, owned = _state_strip(
            iteration, wg, num_warpgroups, PIPELINED_STATE_STORE
        )
        if owned:
            for c in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(8):
                    s_hi = round_tf32(r_state[register_strip * 32 + 8 * c + i])
                    r8[i] = r_state[register_strip * 32 + 8 * c + i] - s_hi
                cute.copy(st8, r8, tX_st8[(None, None, None, 4 * jj + c)])
    cute.arch.fence_view_async_tmem_store()
    cute.arch.fence_view_async_shared()
    tcgen05_fence_before_thread_sync()
    cute.arch.barrier()
    tcgen05_fence_after_thread_sync()
    if warp_idx == 0:
        _project_state(tiled_mma1k, tD1k, tX_tf, tCrB1k, mbar1, K, False)


@cute.jit
def _seed_state(
    mbar1,
    r_state,
    sEc,
    r8,
    st8,
    tX_st8,
    wg,
    num_warpgroups: cutlass.Constexpr[int],
    PIPELINED_STATE_STORE: cutlass.Constexpr[bool],
):
    state_strips = 4 // num_warpgroups if PIPELINED_STATE_STORE else 4
    # ---- GEMM2 accumulator seed S0 * e^{G_c} into X once GEMM1 is done
    cute.arch.mbarrier_wait(mbar1, 0)
    tcgen05_fence_after_thread_sync()
    for iteration in cutlass.range_constexpr(state_strips):
        jj, register_strip, owned = _state_strip(
            iteration, wg, num_warpgroups, PIPELINED_STATE_STORE
        )
        if owned:
            for c in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(8):
                    r8[i] = r_state[register_strip * 32 + 8 * c + i] * sEc[jj * 32 + 8 * c + i]
                cute.copy(st8, r8, tX_st8[(None, None, None, 4 * jj + c)])
    cute.arch.fence_view_async_tmem_store()


@cute.kernel
def kda_decode_mtp_2cta_kernel(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    o: cute.Tensor,
    k_cache: cute.Tensor,
    g_cache: cute.Tensor,
    v_cache: cute.Tensor,
    beta_cache: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    num_accepted_tokens: cute.Tensor,
    tiled_mma1: cute.TiledMma,
    tiled_mma3: cute.TiledMma,
    tiled_mma1k: cute.TiledMma,
    smem_layout_b1: cute.ComposedLayout,
    smem_layout_a2: cute.ComposedLayout,
    smem_layout_a3: cute.ComposedLayout,
    smem_layout_b3: cute.ComposedLayout,
    smem_layout_b1k: cute.ComposedLayout,
    tiled_mma4: cute.TiledMma,
    tiled_mma2h: cute.TiledMma,
    smem_layout_b2h: cute.ComposedLayout,
    tiled_mma2q: cute.TiledMma,
    smem_layout_b2q: cute.ComposedLayout,
    tma_atom_l: cute.CopyAtom,
    mS_tma: cute.Tensor,
    box_layout: cute.ComposedLayout,
    tma_atom_t: cute.CopyAtom,
    mT_tma: cute.Tensor,
    mx_q_ptr: cutlass.Int64,
    mx_s_ptr: cutlass.Int64,
    mx_rows: cutlass.Int32,
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    NUM_SPEC: cutlass.Constexpr[int],
    KERNEL_WIDTH: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    onorm_eps: cutlass.Constexpr[float],
    USE_FLAT_LAYOUT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool] = False,
    EARLY_TRIGGER: cutlass.Constexpr[bool] = False,
    S0_EVICT_LAST: cutlass.Constexpr[bool] = False,
    ACCEPTED_REPLAY_ONLY: cutlass.Constexpr[bool] = False,
    MX_OUT: cutlass.Constexpr[bool] = False,
    MX_SF_BLOCKS: cutlass.Constexpr[int] = 1,
    CTA_THREADS: cutlass.Constexpr[int] = NUM_THREADS,
    ASYNC_BETA_PAIRS: cutlass.Constexpr[bool] = False,
    S0_EVICT_FIRST: cutlass.Constexpr[bool] = False,
    PIPELINED_STATE_STORE: cutlass.Constexpr[bool] = False,
):
    """See the module docstring. Grid ``(HV, N, 1)``, one (head, request) tile per CTA.

    ``PDL``: launched as a programmatic dependent of the previous grid; the new-token rows and
    gates (written by the previous grid) are read after ``griddepcontrol.wait``, everything else
    (slot, accepted count, S0, replay entries, conv windows, weights) before it.
    ``EARLY_TRIGGER`` (with ``PDL``): release the dependent grid right after the wait.
    ``S0_EVICT_LAST``: the S0 TMA loads carry an L2 evict-last cache policy (same bits)."""
    num_warpgroups = CTA_THREADS // 128
    assert CTA_THREADS in (256, 512)
    assert not PIPELINED_STATE_STORE or CTA_THREADS == 256
    streamed_k5 = PIPELINED_STATE_STORE and S0_EVICT_FIRST and NUM_SPEC == 5
    if cutlass.const_expr(CTA_THREADS == 256):
        # These TF32 operands already have their mathematical signs. The issuer
        # can form instruction descriptors with both input-negation bits constant.
        tiled_mma1.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma1.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma1k.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma1k.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma2q.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma2q.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma2h.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma2h.set(tcgen05.Field.NEGATE_B, False)
        tiled_mma3.set(tcgen05.Field.NEGATE_A, False)
        tiled_mma3.set(tcgen05.Field.NEGATE_B, False)
    tidx, _, _ = cute.arch.thread_idx()
    in_warp_tid = tidx % 32
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    i_hv, i_n, _ = cute.arch.block_idx()
    i_h = i_hv
    slot32 = ssm_state_indices[i_n]
    hk_off = i_h * K
    hv_off = i_hv * V
    N1 = 3 * T_PAD
    K_CACHE_DTYPE = k_cache.element_type
    V_CACHE_DTYPE = v_cache.element_type
    BETA_CACHE_DTYPE = beta_cache.element_type
    t_max = 2 * NUM_SPEC + 1
    NEW_TOK = 1 + NUM_SPEC
    NUM_OLD = KERNEL_WIDTH - 1 + NUM_SPEC  # committed window + replay rows of the raw staging
    vec_size = TILE_K // 32
    REPLAY_WARP0 = 0 if CTA_THREADS == 256 else 8
    TMA_WARP = CTA_THREADS // 32 - 1
    assert NUM_SPEC <= 7 and t_max <= T_PAD
    assert NEW_TOK <= 8 and REPLAY_WARP0 + NUM_SPEC <= TMA_WARP
    assert K == 128 and V == 128 and KERNEL_WIDTH == 4
    STATE_DTYPE = h0.element_type
    assert STATE_DTYPE == cutlass.Float32, "fp32 recurrent state"
    BOX_COLS = 128 // (STATE_DTYPE.width // 8)  # state columns per 128 B swizzled box row
    NUM_SLABS = K // BOX_COLS
    assert g_cache.element_type == cutlass.Float32, "fp32 replay gates (cp.async into sG)"
    assert cs_q.element_type == cutlass.BFloat16 and x_q.element_type == cutlass.BFloat16
    k_weight_base = KERNEL_WIDTH * K
    v_weight_base = 2 * KERNEL_WIDTH * K
    conv_weight_elems = 2 * KERNEL_WIDTH * K + KERNEL_WIDTH * V
    # The aligned SM103 96-head K5 state path has four contiguous FP32 taps per channel.
    packed_conv_weights = (
        PIPELINED_STATE_STORE
        and KERNEL_WIDTH == 4
        and w_q.element_type == w_k.element_type == w_v.element_type == cutlass.Float32
    )

    smem = cutlass.utils.SmemAllocator()
    if cutlass.const_expr(ASYNC_BETA_PAIRS):
        # A four-byte async copy stages read-only new-token beta for this head and its aligned
        # neighbor. Only this head's BF16 value is consumed after the placement barrier.
        s_beta_pairs = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout((2 * NEW_TOK,)), 16)
    sQn = smem.allocate_tensor(cutlass.Float32, cute.make_layout((NEW_TOK * K,)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((t_max, K), stride=(K, 1)), 16)
    sG = smem.allocate_tensor(cutlass.Float32, cute.make_layout((t_max, K), stride=(K, 1)), 16)
    sVall = smem.allocate_tensor(cutlass.Float32, cute.make_layout((t_max * V,)), 16)
    # Conv weights during the precompute; the GEMM3 result [L; B hi; B lo; -] (64 x 16) after.
    sConvW = smem.allocate_tensor(cutlass.Float32, cute.make_layout((conv_weight_elems,)), 16)
    sLB = cute.make_tensor(sConvW.iterator, cute.make_layout((4 * T_PAD, T_PAD), stride=(T_PAD, 1)))
    # Raw conv inputs (bf16): [window; replayed drafts] and the new tokens, per q / k / v.
    # rows [0, NUM_OLD): window + replay rows, then the new tokens' rows
    sXq = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(((NUM_OLD + NEW_TOK) * K,)), 16)
    sXk = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(((NUM_OLD + NEW_TOK) * K,)), 16)
    sXv = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(((NUM_OLD + NEW_TOK) * V,)), 16)
    sXrq, sXrk, sXrv = sXq, sXk, sXv
    sXnq = cute.make_tensor(sXq.iterator + NUM_OLD * K, cute.make_layout((NEW_TOK * K,)))
    sXnk = cute.make_tensor(sXk.iterator + NUM_OLD * K, cute.make_layout((NEW_TOK * K,)))
    sXnv = cute.make_tensor(sXv.iterator + NUM_OLD * V, cute.make_layout((NEW_TOK * V,)))
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((t_max,)), 16)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    mbar1a = smem.allocate_array(cutlass.Int64, 1)
    mbar1 = smem.allocate_array(cutlass.Int64, 1)
    mbar3 = smem.allocate_array(cutlass.Int64, 1)
    mbar2 = smem.allocate_array(cutlass.Int64, 1)
    mbar2b = smem.allocate_array(cutlass.Int64, 1)
    mbar_ld = smem.allocate_array(cutlass.Int64, 1)
    sRegion = smem.allocate_tensor(cutlass.Float32, cute.make_layout((REGION_FLOATS,)), 1024)

    def region_tile(off, layout):
        return cute.make_tensor(
            cute.recast_ptr(sRegion.iterator + off, layout.inner, dtype=cutlass.Float32),
            layout.outer,
        )

    if cutlass.const_expr(PIPELINED_STATE_STORE):
        # Each K32 slice holds 48 rows of A3, the two 16-row B3 operands and 48 rows of B1.
        # B1k reads the first 16 rows of B1. A3's unused fourth row group aliases B3hi.
        slice_stride = 128 * BOX_COLS
        smem_layout_a3 = _interleave_k_slices(smem_layout_a3, slice_stride)
        smem_layout_b3 = _interleave_k_slices(smem_layout_b3, slice_stride)
        smem_layout_b1 = _interleave_k_slices(smem_layout_b1, slice_stride)
        smem_layout_b1k = _interleave_k_slices(smem_layout_b1k, slice_stride)
        off_b3hi, off_b3lo = 3 * T_PAD * BOX_COLS, 4 * T_PAD * BOX_COLS
        off_b1 = off_b1k = 5 * T_PAD * BOX_COLS
        # GEMM2's B tiles fit ahead of B1k. Its A tiles follow the GEMM1 completion wait.
        off_b4hi, off_b2hi = 0, T_PAD * T_PAD
        off_b4lo, off_b2lo = slice_stride, slice_stride + T_PAD * T_PAD
        off_a2hi, off_a2lo = 2 * slice_stride, 3 * slice_stride
    else:
        off_b3hi, off_b3lo = OFF_B3HI, OFF_B3LO
        off_b1, off_b1k = OFF_B1, OFF_B1K
        off_b4hi, off_b2hi = OFF_B4HI, OFF_B2HI
        off_b4lo, off_b2lo = OFF_B4LO, OFF_B2LO
        off_a2hi, off_a2lo = OFF_A2HI, OFF_A2LO
    sA3 = region_tile(OFF_A3, smem_layout_a3)
    sB3hi = region_tile(off_b3hi, smem_layout_b3)
    sB3lo = region_tile(off_b3lo, smem_layout_b3)
    sB1 = region_tile(off_b1, smem_layout_b1)
    sB1k = region_tile(off_b1k, smem_layout_b1k)
    sA2hi = region_tile(off_a2hi, smem_layout_a2)
    sA2lo = region_tile(off_a2lo, smem_layout_a2)

    # Flat views include the full span of the swizzled writes across all K32 slices.
    def flat_operand(off, layout):
        span = cute.cosize(layout.outer)
        return cute.make_tensor(sRegion.iterator + off, cute.make_layout((span,)))

    sA3f = flat_operand(OFF_A3, smem_layout_a3)
    sB3hif = flat_operand(off_b3hi, smem_layout_b3)
    sB3lof = flat_operand(off_b3lo, smem_layout_b3)
    sB1f = flat_operand(off_b1, smem_layout_b1)
    sB1kf = flat_operand(off_b1k, smem_layout_b1k)
    sB4hif = cute.make_tensor(sRegion.iterator + off_b4hi, cute.make_layout((T_PAD * T_PAD,)))
    sB4lof = cute.make_tensor(sRegion.iterator + off_b4lo, cute.make_layout((T_PAD * T_PAD,)))
    # Cumulative gates G_t (P1 / P2) and the S0 / committed-state boxes (P0 / P4).
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        sE = smem.allocate_tensor(cutlass.Float32, cute.make_layout((t_max * K,)), 16)
        sEc = smem.allocate_tensor(cutlass.Float32, cute.make_layout((K,)), 16)
    else:
        sE = cute.make_tensor(sRegion.iterator + OFF_E, cute.make_layout((t_max * K,)))
        sEc = cute.make_tensor(sRegion.iterator + OFF_EC, cute.make_layout((K,)))
    sBoxf = cute.make_tensor(sRegion.iterator, cute.make_layout((V * K,)))

    # ---- load phase (v2's schedule): slot-independent loads under the slot load; then the
    #      slot-dependent ones. Window and replay raw conv rows and replay gates go to smem through
    #      cp.async (no registers); replay k / v / beta (converted on placement) and the new
    #      tokens through registers.
    ch = tidx % 128
    quad = tidx // 128
    k4 = 4 * in_warp_tid
    if cutlass.const_expr(packed_conv_weights):
        # Each producer warp commits its group after issuing all of its channel rows.
        if quad == 0:
            _cp_async_16(saddr(sConvW, 4 * ch), gaddr(w_q, (hk_off + ch, 0)))
            _cp_async_16(saddr(sConvW, v_weight_base + 4 * ch), gaddr(w_v, (hv_off + ch, 0)))
            _cp_async_commit()
        if quad == 1:
            _cp_async_16(saddr(sConvW, k_weight_base + 4 * ch), gaddr(w_k, (hk_off + ch, 0)))
            _cp_async_commit()
    else:
        r_w = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        if quad == 0:
            ld_row4(w_q, (hk_off + ch, 0), r_w, 0)
        if quad == 1:
            ld_row4(w_k, (hk_off + ch, 0), r_w, 0)
        if cutlass.const_expr(CTA_THREADS == 256):
            if quad == 0:
                r_wv = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                ld_row4(w_v, (hv_off + ch, 0), r_wv, 0)
                wv = unpack4(w_v.element_type, r_wv, 0)
                for w in cutlass.range_constexpr(KERNEL_WIDTH):
                    sConvW[v_weight_base + w * K + ch] = wv[w]
        elif quad == 2:
            ld_row4(w_v, (hv_off + ch, 0), r_w, 0)
    # gate warps (REPLAY_WARP0 + j): this lane's dt_bias channels [4 l, 4 l + 4) and A_log
    j_gate = warp_idx - REPLAY_WARP0
    tok_row_g = i_n * NEW_TOK + j_gate
    r_dtb = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    r_gate = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    r_gb = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    if (warp_idx >= REPLAY_WARP0) & (j_gate < NEW_TOK):
        ld_row4(dt_bias, (hk_off + k4,), r_dtb, 0)
        r_gb[1] = cutlass.Float32(A_log[i_h])
    r_new = cute.make_rmem_tensor(cute.make_layout((3 * 4,)), cutlass.Int32)
    tok_row = i_n * NEW_TOK + warp_idx
    if cutlass.const_expr(not PDL):
        if warp_idx < NEW_TOK:
            _load_new_token_qkv(
                x_q,
                x_k,
                x_v,
                tok_row,
                hk_off,
                hv_off,
                k4,
                r_new,
                USE_FLAT_LAYOUT,
                i_h,
                i_hv,
            )
        if (warp_idx >= REPLAY_WARP0) & (j_gate < NEW_TOK):
            ld_row4(g, (0, tok_row_g, i_hv, k4), r_gate, 0)
            if cutlass.const_expr(ASYNC_BETA_PAIRS):
                if in_warp_tid == 0:
                    _cp_async_4(
                        saddr(s_beta_pairs, 2 * j_gate),
                        gaddr(beta, (0, tok_row_g, i_hv & -2)),
                    )
                    _cp_async_commit()
            else:
                r_gb[0] = cutlass.Float32(beta[0, tok_row_g, i_hv])
    # The TMA warp, the first to use an mbarrier, initializes them; every other warp first touches
    # one after the placement barrier.
    if warp_idx == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(mbar1a, 1)
            cute.arch.mbarrier_init(mbar1, 1)
            cute.arch.mbarrier_init(mbar3, 1)
            cute.arch.mbarrier_init(mbar2, 1)
            cute.arch.mbarrier_init(mbar2b, 1)
            cute.arch.mbarrier_init(mbar_ld, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.fence_view_async_shared()
    slot = Int64(slot32)
    commit_len = (
        num_accepted_tokens[slot] if cutlass.const_expr(ACCEPTED_REPLAY_ONLY) else cutlass.Int32(0)
    )
    h0_idx = slot * HV + i_hv
    # byte step between consecutive window positions (mode 2) of the conv states
    cs_step = [cute.crd2idx((0, 0, 1), t.layout) * 2 for t in (cs_q, cs_k, cs_v)]
    rep = warp_idx - REPLAY_WARP0
    r_rep = cute.make_rmem_tensor(cute.make_layout((2 * 4,)), cutlass.Int32)
    r_repb = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    load_replay = (warp_idx >= REPLAY_WARP0) & (rep < NUM_SPEC)
    if cutlass.const_expr(ACCEPTED_REPLAY_ONLY):
        load_replay = load_replay & (rep < commit_len)
    if load_replay:
        ld_row4(k_cache, (slot, rep, hk_off + k4), r_rep, 0)
        ld_row4(v_cache, (slot, rep, hv_off + k4), r_rep, 4)
        # Keep replay beta_cache scalar per head: neighboring heads live in independent CTAs that
        # overwrite their own beta_cache[slot, p, i_hv] slot without inter-CTA ordering.
        if cutlass.const_expr(not PIPELINED_STATE_STORE):
            r_repb[0] = cutlass.Float32(beta_cache[slot, rep, i_hv])
        # every pending entry lands in its row; rows from the accepted count on are overwritten
        # by the new tokens' precompute before they are read
        _cp_async_16(saddr(sG, rep * K + k4), gaddr(g_cache, (slot, rep, hk_off + k4)))
        rr = KERNEL_WIDTH - 1 + rep
        _cp_async_8(saddr(sXrq, rr * K + k4), gaddr(cs_q, (slot, hk_off + k4, rr)))
        _cp_async_8(saddr(sXrk, rr * K + k4), gaddr(cs_k, (slot, hk_off + k4, rr)))
        _cp_async_8(saddr(sXrv, rr * V + k4), gaddr(cs_v, (slot, hv_off + k4, rr)))
        _cp_async_commit()
    if warp_idx == TMA_WARP:
        # committed window rows 0 .. KERNEL_WIDTH - 2: one base per conv state
        wq_base = gaddr(cs_q, (slot, hk_off + k4, 0))
        wk_base = gaddr(cs_k, (slot, hk_off + k4, 0))
        wv_base = gaddr(cs_v, (slot, hv_off + k4, 0))
        for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
            _cp_async_8(saddr(sXrq, w * K + k4), wq_base + w * cs_step[0])
            _cp_async_8(saddr(sXrk, w * K + k4), wk_base + w * cs_step[1])
            _cp_async_8(saddr(sXrv, w * V + k4), wv_base + w * cs_step[2])
        _cp_async_commit()
    if cutlass.const_expr(not ACCEPTED_REPLAY_ONLY):
        commit_len = num_accepted_tokens[slot]
    # S0 into the region's boxes (consumed right after the precompute)
    if warp_idx == TMA_WARP:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_ld, V * K * (STATE_DTYPE.width // 8))
    for sl_h in cutlass.range_constexpr(NUM_SLABS):
        sTl_h = cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + sl_h * (V * 32), box_layout.inner, dtype=STATE_DTYPE
            ),
            box_layout.outer,
        )
        gS_h_all = cute.local_tile(mS_tma, (V, BOX_COLS, 1), (0, sl_h, None))
        if cutlass.const_expr(USE_FLAT_LAYOUT):
            gS_h = gS_h_all[(None, None, 0, h0_idx)]
        else:
            gS_h = gS_h_all[(None, None, 0, (i_hv, slot))]
        tSl_h, tGl_h = cpasync.tma_partition(
            tma_atom_l,
            0,
            cute.make_layout(1),
            cute.group_modes(sTl_h, 0, 2),
            cute.group_modes(gS_h, 0, 2),
        )
        if warp_idx == TMA_WARP:
            if cutlass.const_expr(S0_EVICT_LAST or S0_EVICT_FIRST):
                cute.copy(
                    tma_atom_l,
                    tGl_h,
                    tSl_h,
                    tma_bar_ptr=mbar_ld,
                    cache_policy=Int64(
                        L2_EVICT_FIRST_POLICY if S0_EVICT_FIRST else L2_EVICT_LAST_POLICY
                    ),
                )
            else:
                cute.copy(tma_atom_l, tGl_h, tSl_h, tma_bar_ptr=mbar_ld)
    if cutlass.const_expr(PDL):
        griddepcontrol_wait()
        if cutlass.const_expr(EARLY_TRIGGER):
            griddepcontrol_launch_dependents()
        if warp_idx < NEW_TOK:
            _load_new_token_qkv(
                x_q,
                x_k,
                x_v,
                tok_row,
                hk_off,
                hv_off,
                k4,
                r_new,
                USE_FLAT_LAYOUT,
                i_h,
                i_hv,
            )
        if (warp_idx >= REPLAY_WARP0) & (j_gate < NEW_TOK):
            ld_row4(g, (0, tok_row_g, i_hv, k4), r_gate, 0)
            if cutlass.const_expr(ASYNC_BETA_PAIRS):
                if in_warp_tid == 0:
                    _cp_async_4(
                        saddr(s_beta_pairs, 2 * j_gate),
                        gaddr(beta, (0, tok_row_g, i_hv & -2)),
                    )
                    _cp_async_commit()
            else:
                r_gb[0] = cutlass.Float32(beta[0, tok_row_g, i_hv])
    if warp_idx == 0:
        cute.arch.alloc_tmem(TMEM_COLS, tmem_holder)
        # the SM's other CTA allocates its 256 columns as soon as we hold ours
        cute.arch.relinquish_tmem_alloc_permit()
    # ---- placement
    if cutlass.const_expr(not packed_conv_weights):
        if quad < 3:
            wv = unpack4(w_q.element_type, r_w, 0)
            for w in cutlass.range_constexpr(KERNEL_WIDTH):
                sConvW[quad * (KERNEL_WIDTH * K) + w * K + ch] = wv[w]
    if commit_len > NUM_SPEC:
        commit_len = cutlass.Int32(NUM_SPEC)
    T_loop = commit_len + NEW_TOK
    if warp_idx < NEW_TOK:
        # raw rows of new token j stay bf16 and are indexed by j
        _st_shared_b32x2(saddr(sXnq, warp_idx * K + k4), r_new[0], r_new[1])
        _st_shared_b32x2(saddr(sXnk, warp_idx * K + k4), r_new[4], r_new[5])
        _st_shared_b32x2(saddr(sXnv, warp_idx * V + k4), r_new[8], r_new[9])
    if (warp_idx >= REPLAY_WARP0) & (rep < commit_len):
        st_shared_f32x4(saddr(sK, rep * K + k4), *unpack4(K_CACHE_DTYPE, r_rep, 0))
        st_shared_f32x4(saddr(sVall, rep * V + k4), *unpack4(V_CACHE_DTYPE, r_rep, 4))
        if cutlass.const_expr(not PIPELINED_STATE_STORE):
            if in_warp_tid == 0:
                sBeta[rep] = r_repb[0]
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        # One free warp stages the accepted scalars while the token warps place their vectors.
        if (warp_idx == NEW_TOK) & (in_warp_tid < commit_len):
            sBeta[in_warp_tid] = cutlass.Float32(beta_cache[slot, in_warp_tid, i_hv])
    if cutlass.const_expr(ASYNC_BETA_PAIRS or packed_conv_weights):
        _cp_async_wait_all()
    elif ((warp_idx >= REPLAY_WARP0) & (rep < NUM_SPEC)) | (warp_idx == TMA_WARP):
        _cp_async_wait_all()
    if cutlass.const_expr(streamed_k5):
        # Two 128-thread groups clear alternate rows beyond the live prefix.
        for it in cutlass.range_constexpr(3):
            z = NEW_TOK + it * 2 + tidx // K
            if (z >= T_loop) & (z < t_max):
                sG[z, tidx % K] = cutlass.Float32(0.0)
                sVall[z * V + tidx % K] = cutlass.Float32(0.0)
                if tidx % K == 0:
                    sBeta[z] = cutlass.Float32(0.0)
    elif tidx < K:
        for _z in cutlass.range(T_loop, t_max, 1):
            sG[_z, tidx] = cutlass.Float32(0.0)
            sVall[_z * V + tidx] = cutlass.Float32(0.0)
            if tidx == 0:
                sBeta[_z] = cutlass.Float32(0.0)
    wg = warp_idx // 4
    wg_tidx = tidx % 128
    r_q = cute.make_rmem_tensor(cute.make_layout((vec_size,)), cutlass.Float32)
    r_k = cute.make_rmem_tensor(cute.make_layout((vec_size,)), cutlass.Float32)
    cute.arch.barrier()

    # ---- precompute (v2's arithmetic; raw rows read as bf16 from the split staging)
    half = NUM_THREADS // 64
    role = warp_idx // half
    j = warp_idx if cutlass.const_expr(CTA_THREADS == 256) else warp_idx % half
    if j < NEW_TOK:
        t = commit_len + j
        # raw row of tap w of token j: j + w - 3 >= 0 -> new token row, else window / replay row
        x_row = []
        for w in cutlass.range_constexpr(KERNEL_WIDTH):
            r_new_idx = j + w - (KERNEL_WIDTH - 1)
            old_row = commit_len + j + w
            is_new = cutlass.Int32(r_new_idx >= 0)
            x_row.append(old_row + is_new * (NUM_OLD + r_new_idx - old_row))
        if (role == 0) | cutlass.const_expr(CTA_THREADS == 256):
            for i in cutlass.range(vec_size, unroll_full=True):
                k_idx = i * 32 + in_warp_tid
                q_taps = _conv_weight_taps(sConvW, 0, k_idx, K, KERNEL_WIDTH, packed_conv_weights)
                k_taps = _conv_weight_taps(
                    sConvW, k_weight_base, k_idx, K, KERNEL_WIDTH, packed_conv_weights
                )
                r_conv_0 = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(KERNEL_WIDTH):
                    r_conv_0 += cutlass.Float32(sXq[x_row[w] * K + k_idx]) * q_taps[w]
                r_conv = cutlass.Float32(sXk[x_row[0] * K + k_idx]) * k_taps[0]
                for w in cutlass.range_constexpr(1, KERNEL_WIDTH):
                    r_conv += cutlass.Float32(sXk[x_row[w] * K + k_idx]) * k_taps[w]
                e0 = cute.math.exp(-r_conv_0, fastmath=True)
                r_q[i] = r_conv_0 * cute.arch.rcp_approx(cutlass.Float32(1.0) + e0)
                r_conv = r_conv * cute.arch.rcp_approx(
                    cutlass.Float32(1.0) + cute.math.exp(-r_conv, fastmath=True)
                )
                r_k[i] = r_conv
            sum_q = 0.0
            sum_k = 0.0
            for i in cutlass.range(vec_size, unroll_full=True):
                sum_q += r_q[i] * r_q[i]
                sum_k += r_k[i] * r_k[i]
            for offset in [16, 8, 4, 2, 1]:
                sum_q += cute.arch.shuffle_sync_bfly(
                    sum_q, offset=offset, mask=-1, mask_and_clamp=31
                )
                sum_k += cute.arch.shuffle_sync_bfly(
                    sum_k, offset=offset, mask=-1, mask_and_clamp=31
                )
            rnorm_q_scaled = cute.math.rsqrt(sum_q + 1e-06, fastmath=True) * scale
            rnorm_k = cute.math.rsqrt(sum_k + 1e-06, fastmath=True)
            for i in cutlass.range(vec_size, unroll_full=True):
                k_idx = i * 32 + in_warp_tid
                sQn[j * K + k_idx] = r_q[i] * rnorm_q_scaled
                sK[t, k_idx] = r_k[i] * rnorm_k
        if (role != 0) | cutlass.const_expr(CTA_THREADS == 256):
            # gate of channels [4 l, 4 l + 4) from this warp's registers (v2's per-channel math)
            r_exp_A = cute.math.exp(r_gb[1], fastmath=True)
            g_raw = unpack4(g.element_type, r_gate, 0)
            dtb = unpack4(dt_bias.element_type, r_dtb, 0)
            gates = []
            for i in cutlass.range_constexpr(4):
                r_g_raw = g_raw[i]
                r_g_raw = r_g_raw + dtb[i]
                exp_A_x = r_exp_A * r_g_raw
                sigmoid_val = cute.arch.rcp_approx(
                    cutlass.Float32(1.0) + cute.math.exp(-exp_A_x, fastmath=True)
                )
                gates.append(lower_bound * sigmoid_val)
            st_shared_f32x4(saddr(sG, t * K + k4), *gates)
            if cutlass.const_expr(ASYNC_BETA_PAIRS):
                raw_beta = cutlass.Float32(s_beta_pairs[2 * j_gate + (i_hv & 1)])
            else:
                raw_beta = r_gb[0]
            r_beta_t = cute.arch.rcp_approx(
                cutlass.Float32(1.0) + cute.math.exp(-raw_beta, fastmath=True)
            )
            if in_warp_tid == 0:
                sBeta[t] = r_beta_t
            if cutlass.const_expr(not streamed_k5):
                for i in cutlass.range(vec_size, unroll_full=True):
                    v_idx = i * 32 + in_warp_tid
                    v_taps = _conv_weight_taps(
                        sConvW, v_weight_base, v_idx, V, KERNEL_WIDTH, packed_conv_weights
                    )
                    _v_conv = 0.0
                    for w in cutlass.range_constexpr(KERNEL_WIDTH):
                        _v_conv += cutlass.Float32(sXv[x_row[w] * V + v_idx]) * v_taps[w]
                    _v_conv = _v_conv * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-_v_conv, fastmath=True)
                    )
                    sVall[t * V + v_idx] = _v_conv

    if cutlass.const_expr(streamed_k5):
        # The first six warps own Q, K and gates by token. The last two own V by
        # channel, reusing three committed values and six new values across all taps.
        if warp_idx >= NEW_TOK:
            for channel_tile in cutlass.range_constexpr(2):
                channel = (warp_idx - NEW_TOK) * 64 + in_warp_tid + channel_tile * 32
                taps = _conv_weight_taps(
                    sConvW, v_weight_base, channel, V, KERNEL_WIDTH, packed_conv_weights
                )
                window = []
                for pos in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                    window.append(cutlass.Float32(sXv[(commit_len + pos) * V + channel]))
                for pos in cutlass.range_constexpr(NEW_TOK):
                    window.append(cutlass.Float32(sXnv[pos * V + channel]))
                for token in cutlass.range_constexpr(NEW_TOK):
                    value = 0.0
                    for tap in cutlass.range_constexpr(KERNEL_WIDTH):
                        value += window[token + tap] * taps[tap]
                    value = value * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-value, fastmath=True)
                    )
                    sVall[(commit_len + token) * V + channel] = value

    # =================================================================
    # Chunk (WY-form) recurrence on tensor cores.
    # =================================================================
    tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, tmem_holder)
    pool = cutlass.utils.TmemBufferPool(tmem_ptr, TMEM_COLS)
    tD4_frag = tiled_mma4.make_fragment_C(tiled_mma4.partition_shape_C((V, T_PAD)))
    tD4 = pool.allocate_tensor(tD4_frag.layout, cutlass.Float32)
    tD2h_frag = tiled_mma2h.make_fragment_C(tiled_mma2h.partition_shape_C((V, K // 2)))
    tD2h0 = pool.allocate_tensor(tD2h_frag.layout, cutlass.Float32)
    tD2h1 = pool.allocate_tensor(tD2h_frag.layout, cutlass.Float32)
    tD2q_frag = tiled_mma2q.make_fragment_C(tiled_mma2q.partition_shape_C((V, T_PAD + K // 2)))
    tD2q = cute.make_tensor(tD4.iterator, tD2q_frag.layout)
    tA_frag = tiled_mma1.make_fragment_A(tiled_mma1.partition_shape_A((V, K)))
    # S0 hi, then S0 lo, then the GEMM2 accumulator: the same 128 columns
    tX = cute.make_tensor(tD2h0.iterator, tA_frag.layout)
    tD1_frag = tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((V, N1)))
    tD1 = pool.allocate_tensor(tD1_frag.layout, cutlass.Float32)
    tD3_frag = tiled_mma3.make_fragment_C(tiled_mma3.partition_shape_C((4 * T_PAD, T_PAD)))
    tD3 = pool.allocate_tensor(tD3_frag.layout, cutlass.Float32)

    st8 = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x8), cutlass.Float32)
    ld8 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), cutlass.Float32)
    ld16 = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), cutlass.Float32)
    thr_st8 = tcgen05.make_tmem_copy(st8, tX).get_slice(wg_tidx)
    tX_st8 = thr_st8.partition_D(tX)
    r8 = cute.make_rmem_tensor(thr_st8.partition_S(tX).shape[:-1], cutlass.Float32)
    thr_ld8 = tcgen05.make_tmem_copy(ld8, tX).get_slice(wg_tidx)
    tX_ld8 = thr_ld8.partition_S(tX)
    tS_list = []
    tG_list = []
    for sl_h in cutlass.range_constexpr(NUM_SLABS):
        sT_h = cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + sl_h * (V * 32), box_layout.inner, dtype=STATE_DTYPE
            ),
            box_layout.outer,
        )
        gT_h_all = cute.local_tile(mT_tma, (V, BOX_COLS, 1), (0, sl_h, None))
        if cutlass.const_expr(USE_FLAT_LAYOUT):
            gT_h = gT_h_all[(None, None, 0, h0_idx)]
        else:
            gT_h = gT_h_all[(None, None, 0, (i_hv, slot))]
        tS_h, tG_h = cpasync.tma_partition(
            tma_atom_t,
            0,
            cute.make_layout(1),
            cute.group_modes(sT_h, 0, 2),
            cute.group_modes(gT_h, 0, 2),
        )
        tS_list.append(tS_h)
        tG_list.append(tG_h)

    # ---- S0 row v = wg_tidx, columns [32 wg, +32): from its TMA box (v2's conflict-free 16 B
    #      chunks) into registers, its hi part into X; the boxes are free after the barrier, which
    #      also publishes the precompute
    v_row = wg_tidx
    vx = 4 * (wg_tidx % 8)
    r_state = cute.make_rmem_tensor(cute.make_layout((128 // num_warpgroups,)), cutlass.Float32)
    cute.arch.mbarrier_wait(mbar_ld, 0)
    state_strips = 4 // num_warpgroups if PIPELINED_STATE_STORE else 4
    # A warpgroup covers all V rows and owns one or two 32-column strips of K.
    for strip in cutlass.range_constexpr(4 // num_warpgroups):
        for c in cutlass.range(8, unroll_full=True):
            off_l = (wg + num_warpgroups * strip) * (V * 32) + 32 * wg_tidx + ((4 * c) ^ vx)
            for i in cutlass.range(4, unroll_full=True):
                r_state[32 * strip + 4 * c + i] = sBoxf[off_l + i]
    for iteration in cutlass.range_constexpr(state_strips):
        jj, register_strip, owned = _state_strip(
            iteration, wg, num_warpgroups, PIPELINED_STATE_STORE
        )
        if owned:
            for c in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(8):
                    r8[i] = round_tf32(r_state[register_strip * 32 + 8 * c + i])
                cute.copy(st8, r8, tX_st8[(None, None, None, 4 * jj + c)])
    cute.arch.fence_view_async_tmem_store()
    cute.arch.barrier()

    # ---- cumulative gates (v2), q of the replayed drafts is zero
    kq = tidx % K
    quarter = tidx // K
    t_mid = T_loop // 2
    r_G = cute.make_rmem_tensor(cute.make_layout((T_PAD,)), cutlass.Float32)
    g_run = cutlass.Float32(0.0)
    for t in cutlass.range(T_PAD, unroll_full=True):
        if t < t_max:
            g_run = g_run + sG[t, kq]
        r_G[t] = g_run
    if cutlass.const_expr(streamed_k5):
        # Six new tokens plus 0..5 accepted drafts put the midpoint in [3, 5].
        g_mid = r_G[3]
        if t_mid == 4:
            g_mid = r_G[4]
        if t_mid == 5:
            g_mid = r_G[5]
    else:
        g_mid = cutlass.Float32(0.0)
        for t in cutlass.range(T_PAD, unroll_full=True):
            if t == t_mid:
                g_mid = r_G[t]
    exp_clamp = cutlass.Float32(87.0)
    ka = kq // 32
    kc = kq % 32
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        b1_base = a3_base = b3_base = ka * slice_stride
    else:
        b1_base = ka * (3 * T_PAD * 32)
        a3_base = ka * (4 * T_PAD * 32)
        b3_base = ka * (T_PAD * 32)
        b1k_base = ka * (T_PAD * 32)
    r_b1 = cute.make_rmem_tensor(
        cute.make_layout((3 * (T_PAD // num_warpgroups),)), cutlass.Float32
    )
    for iteration in cutlass.range_constexpr(
        T_PAD // num_warpgroups if PIPELINED_STATE_STORE else T_PAD
    ):
        if cutlass.const_expr(PIPELINED_STATE_STORE):
            t_base = iteration * num_warpgroups
            t = t_base + quarter
            cumulative_gate = r_G[t_base]
            if quarter == 1:
                cumulative_gate = r_G[t_base + 1]
            active_time = t_base < t_max
            owned = True
        else:
            t = iteration
            cumulative_gate = r_G[t]
            active_time = t < t_max
            owned = quarter == t % num_warpgroups
        if owned:
            kt_hi = cutlass.Float32(0.0)
            kt_lo = cutlass.Float32(0.0)
            qt_r = cutlass.Float32(0.0)
            kf = cutlass.Float32(0.0)
            qf_hi = cutlass.Float32(0.0)
            qf_lo = cutlass.Float32(0.0)
            kb_hi = cutlass.Float32(0.0)
            kb_lo = cutlass.Float32(0.0)
            # The first three pairs are live for every accepted length. The
            # remaining pairs are past the committed token and only contain new queries.
            head_pair = streamed_k5 and iteration < 3
            tail_pair = streamed_k5 and iteration >= 3
            if cutlass.const_expr(active_time) and (cutlass.const_expr(head_pair) or t < T_loop):
                d_t = cumulative_gate - g_mid
                e_t = cute.math.exp(-cute.arch.fmax(-d_t, -exp_clamp), fastmath=True)
                e_bt = cute.math.exp(-cute.arch.fmax(d_t, -exp_clamp), fastmath=True)
                eg_t = cute.math.exp(cumulative_gate, fastmath=True)
                sE[t * K + kq] = cumulative_gate
                if cutlass.const_expr(not tail_pair) and t == commit_len:
                    sEc[kq] = eg_t
                k_t = sK[t, kq]
                q_t = cutlass.Float32(0.0)
                if cutlass.const_expr(tail_pair) or t >= commit_len:
                    q_t = sQn[(t - commit_len) * K + kq]
                kt = k_t * eg_t
                kt_hi = round_tf32(kt)
                qt_r = round_tf32(q_t * eg_t)
                kf = round_tf32(k_t * e_t)
                qf = q_t * e_t
                qf_hi = round_tf32(qf)
                kb = k_t * e_bt
                kb_hi = round_tf32(kb)
                kt_lo = kt - kt_hi
                qf_lo = qf - qf_hi
                kb_lo = kb - kb_hi
            xc = kc ^ (4 * (t % 8))
            sA3f[a3_base + 32 * t + xc] = kf
            sA3f[a3_base + 32 * (T_PAD + t) + xc] = qf_hi
            sA3f[a3_base + 32 * (2 * T_PAD + t) + xc] = qf_lo
            sB3hif[b3_base + 32 * t + xc] = kb_hi
            sB3lof[b3_base + 32 * t + xc] = kb_lo
            if cutlass.const_expr(PIPELINED_STATE_STORE):
                sB1f[b1_base + 32 * t + xc] = kt_hi
                sB1f[b1_base + 32 * (T_PAD + t) + xc] = qt_r
                sB1f[b1_base + 32 * (2 * T_PAD + t) + xc] = kt_lo
            else:
                r_b1[3 * (t // num_warpgroups)] = kt_hi
                r_b1[3 * (t // num_warpgroups) + 1] = qt_r
                r_b1[3 * (t // num_warpgroups) + 2] = kt_lo
    cute.arch.fence_view_async_shared()
    tcgen05_fence_before_thread_sync()
    cute.arch.barrier()
    tcgen05_fence_after_thread_sync()
    tCrB1 = tiled_mma1.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(sB1.iterator, smem_layout_b1.inner, dtype=cutlass.TFloat32),
            sB1.layout,
        )
    )
    tCrB1k = tiled_mma1k.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(sB1k.iterator, smem_layout_b1k.inner, dtype=cutlass.TFloat32),
            sB1k.layout,
        )
    )
    tD1k = cute.make_tensor(
        tD1.iterator,
        tiled_mma1k.make_fragment_C(tiled_mma1k.partition_shape_C((V, T_PAD))).layout,
    )
    tX_tf = cute.make_tensor(cute.recast_ptr(tX.iterator, dtype=cutlass.TFloat32), tX.layout)
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        if warp_idx == 0:
            _project_state(tiled_mma1, tD1, tX_tf, tCrB1, mbar1a, K, True)
    tCrA3 = tiled_mma3.make_fragment_A(
        cute.make_tensor(
            cute.recast_ptr(sA3.iterator, smem_layout_a3.inner, dtype=cutlass.TFloat32),
            sA3.layout,
        )
    )
    tCrB3hi = tiled_mma3.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(sB3hi.iterator, smem_layout_b3.inner, dtype=cutlass.TFloat32),
            sB3hi.layout,
        )
    )
    tCrB3lo = tiled_mma3.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(sB3lo.iterator, smem_layout_b3.inner, dtype=cutlass.TFloat32),
            sB3lo.layout,
        )
    )
    if warp_idx == 0:
        tiled_mma3.set(tcgen05.Field.ACCUMULATE, False)
        for kb_i in cutlass.range_constexpr(K // 8):
            cute.gemm(
                tiled_mma3, tD3, tCrA3[(None, None, kb_i, 0)], tCrB3hi[(None, None, kb_i, 0)], tD3
            )
            tiled_mma3.set(tcgen05.Field.ACCUMULATE, True)
        for kb_i in cutlass.range_constexpr(K // 8):
            cute.gemm(
                tiled_mma3, tD3, tCrA3[(None, None, kb_i, 0)], tCrB3lo[(None, None, kb_i, 0)], tD3
            )
        with cute.arch.elect_one():
            tcgen05.commit(mbar3)

    if cutlass.const_expr(PIPELINED_STATE_STORE):
        _project_low_state(
            r_state,
            r8,
            st8,
            tX_st8,
            wg,
            warp_idx,
            num_warpgroups,
            PIPELINED_STATE_STORE,
            tiled_mma1k,
            tD1k,
            tX_tf,
            tCrB1k,
            mbar1a,
            mbar1,
            K,
        )
        cute.arch.mbarrier_wait(mbar3, 0)
        tcgen05_fence_after_thread_sync()
    else:
        # GEMM1 operand rows over the GEMM3 tiles once GEMM3 has read them; D3 -> smem. One warp per
        # warpgroup polls the mbarrier, the others wait at the warpgroup's barrier.
        if warp_idx % 4 == 1:
            cute.arch.mbarrier_wait(mbar3, 0)
        # one compile-time barrier id per warpgroup: a barrier id held in a register makes the CTA
        # reserve all 16 named barriers, which leaves room for one CTA per SM on SM107
        for jj in cutlass.range_constexpr(4):
            if wg == jj:
                prims.barrier_cta_sync(BAR_WG0 + jj, thread_count=128)
        tcgen05_fence_after_thread_sync()
        for t in cutlass.range(T_PAD, unroll_full=True):
            if quarter == t % num_warpgroups:
                xc = kc ^ (4 * (t % 8))
                sB1f[b1_base + 32 * t + xc] = r_b1[3 * (t // num_warpgroups)]
                sB1kf[b1k_base + 32 * t + xc] = r_b1[3 * (t // num_warpgroups)]
                sB1f[b1_base + 32 * (T_PAD + t) + xc] = r_b1[3 * (t // num_warpgroups) + 1]
                sB1f[b1_base + 32 * (2 * T_PAD + t) + xc] = r_b1[3 * (t // num_warpgroups) + 2]
    ld3 = cute.make_copy_atom(
        tcgen05.Ld16x128bOp(tcgen05.Repetition(T_PAD * 32 // 128)), cutlass.Float32
    )
    thr_ld3 = tcgen05.make_tmem_copy(ld3, tD3).get_slice(wg_tidx)
    tD3_ld = thr_ld3.partition_S(tD3)
    sLB3 = cute.make_tensor(
        sLB.iterator,
        cute.make_layout(((4 * T_PAD, T_PAD), 1, 1), stride=((T_PAD, 1), 0, 0)),
    )
    tD3_sm = thr_ld3.partition_D(sLB3)
    rD3 = cute.make_rmem_tensor(tD3_sm.shape, cutlass.Float32)
    if wg == 0:
        cute.copy(ld3, tD3_ld, rD3)
        cute.arch.fence_view_async_tmem_load()
        cute.autovec_copy(rD3, tD3_sm)
    cute.arch.fence_view_async_shared()
    tcgen05_fence_before_thread_sync()
    cute.arch.barrier()
    tcgen05_fence_after_thread_sync()
    if cutlass.const_expr(not PIPELINED_STATE_STORE):
        if warp_idx == 0:
            _project_state(tiled_mma1, tD1, tX_tf, tCrB1, mbar1a, K, True)
    # ---- under GEMM1: D4 zero, Bcoef tiles (warpgroups 1..2, from sLB), Kbar tiles, the new
    #      tokens' replay-cache rows and conv-window commits
    st16 = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition.x16), cutlass.Float32)
    thr_stD4 = tcgen05.make_tmem_copy(st16, tD4).get_slice(wg_tidx)
    tD4_st = thr_stD4.partition_D(tD4)
    r_zero = cute.make_rmem_tensor(thr_stD4.partition_S(tD4).shape, cutlass.Float32)
    for i in cutlass.range(cute.size(r_zero), unroll_full=True):
        r_zero[i] = cutlass.Float32(0.0)
    if wg == 0:
        cute.copy(st16, r_zero, tD4_st)
    coef_start = 0 if CTA_THREADS == 256 else 128
    if (tidx >= coef_start) & (tidx < coef_start + T_PAD * T_PAD):
        t4 = (tidx - coef_start) // T_PAD
        s4 = (tidx - coef_start) % T_PAD
        bc = cutlass.Float32(0.0)
        if (t4 < T_loop) & (s4 <= t4):
            bc = sLB[T_PAD + t4, s4] + sLB[2 * T_PAD + t4, s4]
        bc_hi = round_tf32(bc)
        o_b4 = swz64_k16(t4, s4)
        sB4hif[o_b4] = bc_hi
        sB4lof[o_b4] = bc - bc_hi
    # Kbar[k, s] = K[s, k] e^{G_c[k] - G_s[k]} (s <= c, else 0): thread (k = kq, quarter) owns
    # columns s = 4 quarter + {0..3}, i.e. one 16 B chunk of row k of the SW64 hi / lo tiles
    sB2hi_row = saddr(sRegion, off_b2hi)
    sB2lo_row = saddr(sRegion, off_b2lo)
    # (quarters whose first column is past the committed count hold zeros only)
    kb_0 = cutlass.Float32(0.0)
    kb_1 = cutlass.Float32(0.0)
    kb_2 = cutlass.Float32(0.0)
    kb_3 = cutlass.Float32(0.0)
    s_q = 4 * quarter
    if s_q <= commit_len:
        e_c = sE[commit_len * K + kq]
        kb_0 = sK[s_q, kq] * cute.math.exp(e_c - sE[s_q * K + kq], fastmath=True)
        if s_q + 1 <= commit_len:
            kb_1 = sK[s_q + 1, kq] * cute.math.exp(e_c - sE[(s_q + 1) * K + kq], fastmath=True)
        if s_q + 2 <= commit_len:
            kb_2 = sK[s_q + 2, kq] * cute.math.exp(e_c - sE[(s_q + 2) * K + kq], fastmath=True)
        if s_q + 3 <= commit_len:
            kb_3 = sK[s_q + 3, kq] * cute.math.exp(e_c - sE[(s_q + 3) * K + kq], fastmath=True)
    kb_vals = [kb_0, kb_1, kb_2, kb_3]
    kb_his = [round_tf32(v) for v in kb_vals]
    o_b2 = swz64_k16(kq, 4 * quarter)
    st_shared_f32x4(sB2hi_row + 4 * o_b2, *kb_his)
    st_shared_f32x4(sB2lo_row + 4 * o_b2, *[kb_vals[i] - kb_his[i] for i in range(4)])
    if cutlass.const_expr(CTA_THREADS == 256):
        # Columns 8..15 are beyond every supported accepted count.
        upper_b2 = swz64_k16(kq, 4 * quarter + 8)
        zero = cutlass.Float32(0.0)
        st_shared_f32x4(sB2hi_row + 4 * upper_b2, zero, zero, zero, zero)
        st_shared_f32x4(sB2lo_row + 4 * upper_b2, zero, zero, zero, zero)
    # The streamed k5 issue warp can seed GEMM2 before the cache stores.
    # Keep the window stores on the warpgroup that skips forward substitution.
    if cutlass.const_expr(streamed_k5):
        _seed_state(mbar1, r_state, sEc, r8, st8, tX_st8, wg, num_warpgroups, PIPELINED_STATE_STORE)
    replay_start = 3 if streamed_k5 else 1
    window_start = 4 if streamed_k5 else REPLAY_WARP0
    if (warp_idx >= replay_start) & (warp_idx < replay_start + NUM_SPEC):
        p = warp_idx - replay_start
        t_c = commit_len + 1 + p
        st_row4(k_cache, (slot, p, hk_off + k4), _ld_shared_f32x4(saddr(sK, t_c * K + k4)))
        st_row4(g_cache, (slot, p, hk_off + k4), _ld_shared_f32x4(saddr(sG, t_c * K + k4)))
        st_row4(v_cache, (slot, p, hv_off + k4), _ld_shared_f32x4(saddr(sVall, t_c * V + k4)))
        # draft p is new token 1 + p
        wq = _ld_shared_b32x2(saddr(sXnq, (1 + p) * K + k4))
        st_global_b32x2(gaddr(cs_q, (slot, hk_off + k4, KERNEL_WIDTH - 1 + p)), wq[0], wq[1])
        wk = _ld_shared_b32x2(saddr(sXnk, (1 + p) * K + k4))
        st_global_b32x2(gaddr(cs_k, (slot, hk_off + k4, KERNEL_WIDTH - 1 + p)), wk[0], wk[1])
        wvv = _ld_shared_b32x2(saddr(sXnv, (1 + p) * V + k4))
        st_global_b32x2(gaddr(cs_v, (slot, hv_off + k4, KERNEL_WIDTH - 1 + p)), wvv[0], wvv[1])
        if in_warp_tid == 0:
            beta_cache[slot, p, i_hv] = sBeta[t_c].to(BETA_CACHE_DTYPE)
    # committed window: raw rows commit_len + 1 + w (w = 2 is new token 0)
    for sec in cutlass.range_constexpr(3):
        if warp_idx == window_start + sec:
            cs_sec = (cs_q, cs_k, cs_v)[sec]
            old_sec = (sXrq, sXrk, sXrv)[sec]
            new_sec = (sXnq, sXnk, sXnv)[sec]
            off_sec = hv_off if sec == 2 else hk_off
            sec_base = gaddr(cs_sec, (slot, off_sec + k4, 0))
            for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                if cutlass.const_expr(w + 1 >= KERNEL_WIDTH - 1):
                    src = saddr(new_sec, (w + 1 - (KERNEL_WIDTH - 1)) * K + k4)
                else:
                    src = saddr(old_sec, (commit_len + 1 + w) * K + k4)
                ww = _ld_shared_b32x2(src)
                st_global_b32x2(sec_base + w * cs_step[sec], ww[0], ww[1])
    if cutlass.const_expr(not PIPELINED_STATE_STORE):
        _project_low_state(
            r_state,
            r8,
            st8,
            tX_st8,
            wg,
            warp_idx,
            num_warpgroups,
            PIPELINED_STATE_STORE,
            tiled_mma1k,
            tD1k,
            tX_tf,
            tCrB1k,
            mbar1a,
            mbar1,
            K,
        )
    if cutlass.const_expr(not streamed_k5):
        _seed_state(mbar1, r_state, sEc, r8, st8, tX_st8, wg, num_warpgroups, PIPELINED_STATE_STORE)
    # ---- warpgroup 0: V' by forward substitution (row v per thread) straight into the A2 tiles
    thr_ld1 = tcgen05.make_tmem_copy(ld16, tD1).get_slice(wg_tidx)
    tD1_ld = thr_ld1.partition_S(tD1)
    # 16-column chunks of D1 are mode 1 of the ld16 partition: [K~hi | Q~ | K~lo]
    rD1_shape = thr_ld1.partition_D(tD1)[(None, 0, None, None)].shape
    rD1p = cute.make_rmem_tensor(rD1_shape, cutlass.Float32)
    rD1q = cute.make_rmem_tensor(rD1_shape, cutlass.Float32)
    rD1p_flat = cute.make_tensor(rD1p.iterator, cute.make_layout((T_PAD,)))
    rD1q_flat = cute.make_tensor(rD1q.iterator, cute.make_layout((T_PAD,)))
    if wg == 0:
        cute.copy(ld16, tD1_ld[(None, 0, None, None)], rD1p)
        cute.copy(ld16, tD1_ld[(None, 2, None, None)], rD1q)
        cute.arch.fence_view_async_tmem_load()
        r_Y = cute.make_rmem_tensor(cute.make_layout((T_PAD,)), cutlass.Float32)
        for s in cutlass.range(T_PAD, unroll_full=True):
            y = cutlass.Float32(0.0)
            if s < t_max:
                u0 = rD1p_flat[s] + rD1q_flat[s]
                y = sBeta[s] * (sVall[s * V + v_row] - u0)
            r_Y[s] = y
        r_V = cute.make_rmem_tensor(cute.make_layout((T_PAD,)), cutlass.Float32)
        for t in cutlass.range(T_PAD, unroll_full=True):
            vp = cutlass.Float32(0.0)
            if t < t_max:
                acc0 = cutlass.Float32(0.0)
                acc1 = cutlass.Float32(0.0)
                acc2 = cutlass.Float32(0.0)
                acc3 = cutlass.Float32(0.0)
                for s in range(t):
                    if s % 4 == 0:
                        acc0 = acc0 + sLB[t, s] * r_V[s]
                    elif s % 4 == 1:
                        acc1 = acc1 + sLB[t, s] * r_V[s]
                    elif s % 4 == 2:
                        acc2 = acc2 + sLB[t, s] * r_V[s]
                    else:
                        acc3 = acc3 + sLB[t, s] * r_V[s]
                vp = r_Y[t] - sBeta[t] * ((acc0 + acc1) + (acc2 + acc3))
            r_V[t] = vp
        sA2hi_row = saddr(sRegion, off_a2hi)
        sA2lo_row = saddr(sRegion, off_a2lo)
        for c in cutlass.range_constexpr(4):
            his = [round_tf32(r_V[4 * c + i]) for i in range(4)]
            o_a2 = swz64_k16(v_row, 4 * c)
            st_shared_f32x4(sA2hi_row + 4 * o_a2, *his)
            st_shared_f32x4(sA2lo_row + 4 * o_a2, *[r_V[4 * c + i] - his[i] for i in range(4)])
    cute.arch.fence_view_async_shared()
    tcgen05_fence_before_thread_sync()
    cute.arch.barrier()
    tcgen05_fence_after_thread_sync()
    sA2hi_tf = cute.make_tensor(
        cute.recast_ptr(sA2hi.iterator, smem_layout_a2.inner, dtype=cutlass.TFloat32), sA2hi.layout
    )
    sA2lo_tf = cute.make_tensor(
        cute.recast_ptr(sA2lo.iterator, smem_layout_a2.inner, dtype=cutlass.TFloat32), sA2lo.layout
    )
    tCrA2hi = tiled_mma2h.make_fragment_A(sA2hi_tf)
    tCrA2lo = tiled_mma2h.make_fragment_A(sA2lo_tf)
    tCrB2hi_h1 = tiled_mma2h.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + off_b2hi + 64 * T_PAD,
                smem_layout_b2h.inner,
                dtype=cutlass.TFloat32,
            ),
            smem_layout_b2h.outer,
        )
    )
    tCrB2lo_h1 = tiled_mma2h.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + off_b2lo + 64 * T_PAD,
                smem_layout_b2h.inner,
                dtype=cutlass.TFloat32,
            ),
            smem_layout_b2h.outer,
        )
    )
    tCrA2hi_q = tiled_mma2q.make_fragment_A(sA2hi_tf)
    tCrA2lo_q = tiled_mma2q.make_fragment_A(sA2lo_tf)
    tCrB2q_hi = tiled_mma2q.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + off_b4hi, smem_layout_b2q.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_b2q.outer,
        )
    )
    tCrB2q_lo = tiled_mma2q.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + off_b4lo, smem_layout_b2q.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_b2q.outer,
        )
    )
    if warp_idx == 0:
        tiled_mma2q.set(tcgen05.Field.ACCUMULATE, True)
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2q,
                tD2q,
                tCrA2hi_q[(None, None, kb_i, 0)],
                tCrB2q_hi[(None, None, kb_i, 0)],
                tD2q,
            )
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2q,
                tD2q,
                tCrA2hi_q[(None, None, kb_i, 0)],
                tCrB2q_lo[(None, None, kb_i, 0)],
                tD2q,
            )
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2q,
                tD2q,
                tCrA2lo_q[(None, None, kb_i, 0)],
                tCrB2q_hi[(None, None, kb_i, 0)],
                tD2q,
            )
        with cute.arch.elect_one():
            tcgen05.commit(mbar2)
        tiled_mma2h.set(tcgen05.Field.ACCUMULATE, True)
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2h,
                tD2h1,
                tCrA2hi[(None, None, kb_i, 0)],
                tCrB2hi_h1[(None, None, kb_i, 0)],
                tD2h1,
            )
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2h,
                tD2h1,
                tCrA2hi[(None, None, kb_i, 0)],
                tCrB2lo_h1[(None, None, kb_i, 0)],
                tD2h1,
            )
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma2h,
                tD2h1,
                tCrA2lo[(None, None, kb_i, 0)],
                tCrB2hi_h1[(None, None, kb_i, 0)],
                tD2h1,
            )
        with cute.arch.elect_one():
            tcgen05.commit(mbar2b)
    # output-gate operand of the epilogue (warps 2, 3 of each warpgroup: one token each)
    if cutlass.const_expr(CTA_THREADS == 256):
        token_idx = warp_idx
        norm_warp = token_idx < NEW_TOK
    else:
        token_idx = (warp_idx // 4) * 2 + (warp_idx % 4 - 2)
        norm_warp = ((warp_idx % 4) // 2 == 1) & (token_idx < NEW_TOK)
    r_og = cute.make_rmem_tensor(cute.make_layout((V // 32,)), cutlass.Float32)
    r_ow = cute.make_rmem_tensor(cute.make_layout((V // 32,)), cutlass.Float32)
    if norm_warp:
        for i in cutlass.range(V // 32, unroll_full=True):
            r_og[i] = cutlass.Float32(
                onorm_g[0, i_n * NEW_TOK + token_idx, i_hv, i * 32 + in_warp_tid]
            )
            r_ow[i] = cutlass.Float32(onorm_weight[i * 32 + in_warp_tid])
    # ---- outputs of the new tokens: o_t = Q-part of D1 + D4 (v2), bf16-rounded into sVall rows;
    #      warpgroup wg reads column t of both for its tokens wg and wg + 4 (lane = row v)
    cute.arch.mbarrier_wait(mbar2, 0)
    tcgen05_fence_after_thread_sync()
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        _commit_state_half(h0, slot, i_hv, h0_idx, v_row, wg, ld8, tX_ld8, r8, 0, USE_FLAT_LAYOUT)
    lane_hi = (warp_idx % 4) << 21
    d4_col = cutlass.Int32(tD4.iterator.toint()) + lane_hi
    d1q_col = cutlass.Int32(tD1.iterator.toint()) + lane_hi + T_PAD
    for jw in cutlass.range_constexpr((NEW_TOK + num_warpgroups - 1) // num_warpgroups):
        j_out = wg + num_warpgroups * jw
        if j_out < NEW_TOK:
            t_col = commit_len + j_out
            o_q = _tmem_ld_x1(d1q_col + t_col)
            o_d = _tmem_ld_x1(d4_col + t_col)
            cute.arch.fence_view_async_tmem_load()
            sVall[j_out * V + v_row] = cutlass.Float32(cutlass.BFloat16(o_q + o_d))
    # Direct state stores use TMEM and global memory. The deallocation barrier below
    # publishes the output rows in sVall before the normalization warps read them.
    if cutlass.const_expr(not PIPELINED_STATE_STORE):
        cute.arch.barrier()
    # ---- committed state: PIPELINED_STATE_STORE writes the second half directly to global memory;
    #      otherwise warpgroup wg stages columns [32 wg, +32) into box wg of the region
    #      (free once GEMM2 is done), then one thread per half issues the TMA stores (v2)
    cute.arch.mbarrier_wait(mbar2b, 0)
    tcgen05_fence_after_thread_sync()
    if cutlass.const_expr(PIPELINED_STATE_STORE):
        _commit_state_half(h0, slot, i_hv, h0_idx, v_row, wg, ld8, tX_ld8, r8, 1, USE_FLAT_LAYOUT)
    else:
        for jj in cutlass.range_constexpr(4):
            if wg == jj % num_warpgroups:
                for cc in cutlass.range_constexpr(4):
                    cute.copy(ld8, tX_ld8[(None, None, None, 4 * jj + cc)], r8)
                    cute.arch.fence_view_async_tmem_load()
                    for h in cutlass.range_constexpr(2):
                        c = 2 * cc + h
                        off_b = jj * (V * 32) + 32 * wg_tidx + ((4 * c) ^ vx)
                        for i in cutlass.range_constexpr(4):
                            sBoxf[off_b + i] = r8[4 * h + i]
    tcgen05_fence_before_thread_sync()
    if cutlass.const_expr(CTA_THREADS == 256):
        if cutlass.const_expr(not PIPELINED_STATE_STORE):
            cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        tcgen05_fence_after_thread_sync()
        if cutlass.const_expr(not PIPELINED_STATE_STORE):
            if tidx == 0:
                for sl in cutlass.range_constexpr(NUM_SLABS):
                    cute.copy(tma_atom_t, tS_list[sl], tG_list[sl])
                cute.arch.cp_async_bulk_commit_group()
        if warp_idx == 0:
            cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
    else:
        if warp_idx > 0:
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM_FREE, number_of_threads=NUM_THREADS, aligned=False
            )
        cute.arch.fence_view_async_shared()
        if wg < 2:
            prims.barrier_cta_sync(BAR_STORE_LO, thread_count=256)
            if tidx == 0:
                for sl in cutlass.range_constexpr(NUM_SLABS // 2):
                    cute.copy(tma_atom_t, tS_list[sl], tG_list[sl])
                cute.arch.cp_async_bulk_commit_group()
        else:
            prims.barrier_cta_sync(BAR_STORE_HI, thread_count=256)
            if tidx == 256:
                for sl in cutlass.range_constexpr(NUM_SLABS // 2, NUM_SLABS):
                    cute.copy(tma_atom_t, tS_list[sl], tG_list[sl])
                cute.arch.cp_async_bulk_commit_group()
        if warp_idx == 0:
            prims.barrier_cta_sync(BAR_TMEM_FREE, thread_count=NUM_THREADS)
            tcgen05_fence_after_thread_sync()
            cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
    # ---- gated RMSNorm epilogue (v2)
    if norm_warp:
        pre_values = cute.make_rmem_tensor(cute.make_layout((V // 32,)), cutlass.Float32)
        rms_partial = cutlass.Float32(0.0)
        for i in cutlass.range(V // 32, unroll_full=True):
            v_idx = i * 32 + in_warp_tid
            value = sVall[token_idx * V + v_idx]
            gate = r_og[i]
            sigmoid_gate = cute.arch.rcp_approx(
                cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=True)
            )
            p_v = value * r_ow[i] * sigmoid_gate
            pre_values[i] = p_v
            rms_partial += value * value
        for offset in [16, 8, 4, 2, 1]:
            rms_partial += cute.arch.shuffle_sync_bfly(
                rms_partial, offset=offset, mask=-1, mask_and_clamp=31
            )
        inv_rms = cute.math.rsqrt(
            rms_partial / cutlass.Float32(V) + cutlass.Float32(onorm_eps), fastmath=True
        )
        output_row = i_n * NEW_TOK + token_idx
        if cutlass.const_expr(MX_OUT):
            # ``MX_OUT``: also the MXFP8 activation of the o_proj mid-M GEMM (codes at ``mx_q_ptr``,
            # ``[rows, HV * V]``; scales at ``mx_s_ptr``; ``mx_rows`` rows, the scale-atom padding to
            # 128 * MX_SF_BLOCKS rows scaled 127), the bits of its Mxfp8MidQuantKernel on ``o``.
            ys = []
            for i in cutlass.range_constexpr(V // 32):
                v_idx = i * 32 + in_warp_tid
                y_bf16 = cutlass.BFloat16(pre_values[i] * inv_rms)
                o[0, output_row, i_hv, v_idx] = y_bf16
                ys.append(cutlass.Float32(y_bf16))
            _mx_mid_store(
                mx_q_ptr, mx_s_ptr, ys, output_row, i_hv, in_warp_tid, MX_SF_BLOCKS, HV * V
            )
            if (token_idx == 0) & (in_warp_tid < 4):
                pad_row = mx_rows + i_n
                n_req = mx_rows // NEW_TOK
                while pad_row < MX_SF_BLOCKS * 128:
                    _st_global_u8(
                        mx_s_ptr + Int64(_mx_sf_offset(pad_row, i_hv, in_warp_tid, MX_SF_BLOCKS)),
                        cutlass.Int32(127),
                    )
                    pad_row = pad_row + n_req
        else:
            for i in cutlass.range(V // 32, unroll_full=True):
                v_idx = i * 32 + in_warp_tid
                o[0, output_row, i_hv, v_idx] = cutlass.BFloat16(pre_values[i] * inv_rms)
    # the state stores must have read their smem boxes before the CTA exits
    if cutlass.const_expr(not PIPELINED_STATE_STORE):
        if (tidx == 0) | ((CTA_THREADS == 512) & (tidx == 256)):
            cute.arch.cp_async_bulk_wait_group(0, read=True)


kda_decode_mtp_2cta_kernel.set_name_prefix(
    kda_decode_mtp_2cta_kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------------------------

# CTAs per SM the kernel is compiled for (64 registers per thread).
TWO_CTA_BLOCKS_PER_SM = 2


@cute.jit
def run_kda_decode_mtp_2cta(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    o: cute.Tensor,
    k_cache: cute.Tensor,
    g_cache: cute.Tensor,
    v_cache: cute.Tensor,
    beta_cache: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    num_accepted_tokens: cute.Tensor,
    N: cutlass.Int32,
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    NUM_SPEC: cutlass.Constexpr[int],
    KERNEL_WIDTH: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    onorm_eps: cutlass.Constexpr[float],
    USE_FLAT_LAYOUT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    S0_EVICT_LAST: cutlass.Constexpr[bool] = False,
    ACCEPTED_REPLAY_ONLY: cutlass.Constexpr[bool] = False,
    CTA_THREADS: cutlass.Constexpr[int] = NUM_THREADS,
    ASYNC_BETA_PAIRS: cutlass.Constexpr[bool] = False,
    S0_EVICT_FIRST: cutlass.Constexpr[bool] = False,
    PIPELINED_STATE_STORE: cutlass.Constexpr[bool] = False,
    OPERAND_STRIDES: cutlass.Constexpr = None,
):
    """Host side of ``kda_decode_mtp_2cta_kernel`` with the BF16 output (fp32 state), launched for
    two CTAs per SM (64 registers per thread for the 512-thread build; 122 registers per thread for
    the 256-thread wide DEP24 build). ``PDL``: a programmatic dependent launch that releases its
    dependent right after ``griddepcontrol.wait``. ``S0_EVICT_LAST``: see the kernel."""
    operands = (
        h0,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        onorm_g,
        onorm_weight,
        o,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        ssm_state_indices,
        num_accepted_tokens,
    )
    if cutlass.const_expr(OPERAND_STRIDES is not None):
        # The tile addresses depend on fixed pitches. Token and slot extents still follow the batch.
        operands = tuple(
            cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=strides))
            for t, strides in zip(operands, OPERAND_STRIDES)
        )
    mma = _verify_mma_atoms(cutlass.Float32, V, K, 3 * T_PAD)
    state_tma = _state_tma_atoms(operands[0], operands[0], V, K, 1)
    launched = kda_decode_mtp_2cta_kernel(
        *operands,
        mma.tiled_mma1,
        mma.tiled_mma3,
        mma.tiled_mma1k,
        mma.smem_layout_b1,
        mma.smem_layout_a2,
        mma.smem_layout_a3,
        mma.smem_layout_b3,
        mma.smem_layout_b1k,
        mma.tiled_mma4,
        mma.tiled_mma2h,
        mma.smem_layout_b2h,
        mma.tiled_mma2q,
        mma.smem_layout_b2q,
        state_tma.tma_atom_l,
        state_tma.mS_tma,
        state_tma.box_layout,
        state_tma.tma_atom_t,
        state_tma.mT_tma,
        Int64(0),
        Int64(0),
        cutlass.Int32(0),
        scale,
        HV,
        K,
        V,
        NUM_SPEC,
        KERNEL_WIDTH,
        lower_bound,
        onorm_eps,
        USE_FLAT_LAYOUT,
        PDL,
        PDL,
        S0_EVICT_LAST,
        ACCEPTED_REPLAY_ONLY,
        CTA_THREADS=CTA_THREADS,
        ASYNC_BETA_PAIRS=ASYNC_BETA_PAIRS,
        S0_EVICT_FIRST=S0_EVICT_FIRST,
        PIPELINED_STATE_STORE=PIPELINED_STATE_STORE,
    )
    launched.launch(
        grid=(HV, N, 1),
        block=[CTA_THREADS, 1, 1],
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=TWO_CTA_BLOCKS_PER_SM,
    )


@cute.jit
def run_kda_decode_mtp_2cta_mx(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    o: cute.Tensor,
    k_cache: cute.Tensor,
    g_cache: cute.Tensor,
    v_cache: cute.Tensor,
    beta_cache: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    num_accepted_tokens: cute.Tensor,
    N: cutlass.Int32,
    mx_q_ptr: cutlass.Int64,
    mx_s_ptr: cutlass.Int64,
    scale: cutlass.Constexpr[float],
    HV: cutlass.Constexpr[int],
    K: cutlass.Constexpr[int],
    V: cutlass.Constexpr[int],
    NUM_SPEC: cutlass.Constexpr[int],
    KERNEL_WIDTH: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    onorm_eps: cutlass.Constexpr[float],
    USE_FLAT_LAYOUT: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    S0_EVICT_LAST: cutlass.Constexpr[bool] = False,
    ACCEPTED_REPLAY_ONLY: cutlass.Constexpr[bool] = False,
    MX_SF_BLOCKS: cutlass.Constexpr[int] = 1,
    CTA_THREADS: cutlass.Constexpr[int] = NUM_THREADS,
    ASYNC_BETA_PAIRS: cutlass.Constexpr[bool] = False,
    S0_EVICT_FIRST: cutlass.Constexpr[bool] = False,
    PIPELINED_STATE_STORE: cutlass.Constexpr[bool] = False,
):
    """:func:`run_kda_decode_mtp_2cta` that also stores the o_proj mid-M MXFP8 GEMM's activation of the
    BF16 output (the kernel's ``MX_OUT``): E4M3 codes ``[N * (NUM_SPEC + 1), HV * V]`` at ``mx_q_ptr``,
    UE8M0 scales in the ``[HV * V / 128][MX_SF_BLOCKS][512 B]`` layout at ``mx_s_ptr``."""
    mma = _verify_mma_atoms(cutlass.Float32, V, K, 3 * T_PAD)
    state_tma = _state_tma_atoms(h0, h0, V, K, 1)
    launched = kda_decode_mtp_2cta_kernel(
        h0,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        onorm_g,
        onorm_weight,
        o,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        ssm_state_indices,
        num_accepted_tokens,
        mma.tiled_mma1,
        mma.tiled_mma3,
        mma.tiled_mma1k,
        mma.smem_layout_b1,
        mma.smem_layout_a2,
        mma.smem_layout_a3,
        mma.smem_layout_b3,
        mma.smem_layout_b1k,
        mma.tiled_mma4,
        mma.tiled_mma2h,
        mma.smem_layout_b2h,
        mma.tiled_mma2q,
        mma.smem_layout_b2q,
        state_tma.tma_atom_l,
        state_tma.mS_tma,
        state_tma.box_layout,
        state_tma.tma_atom_t,
        state_tma.mT_tma,
        mx_q_ptr,
        mx_s_ptr,
        N * (NUM_SPEC + 1),
        scale,
        HV,
        K,
        V,
        NUM_SPEC,
        KERNEL_WIDTH,
        lower_bound,
        onorm_eps,
        USE_FLAT_LAYOUT,
        PDL,
        PDL,
        S0_EVICT_LAST,
        ACCEPTED_REPLAY_ONLY,
        True,
        MX_SF_BLOCKS,
        CTA_THREADS=CTA_THREADS,
        ASYNC_BETA_PAIRS=ASYNC_BETA_PAIRS,
        S0_EVICT_FIRST=S0_EVICT_FIRST,
        PIPELINED_STATE_STORE=PIPELINED_STATE_STORE,
    )
    launched.launch(
        grid=(HV, N, 1),
        block=[CTA_THREADS, 1, 1],
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=TWO_CTA_BLOCKS_PER_SM,
    )
