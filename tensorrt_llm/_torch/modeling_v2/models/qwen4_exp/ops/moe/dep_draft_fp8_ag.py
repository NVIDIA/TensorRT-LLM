# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-fence 3-slot Lamport FP8+SF+IDs+Wts fused AllGather for MTP draft MoE layers.

Each rank computes router GEMM + top-k routing + 1x128 FP8 quant ONLY on its own `R` local tokens
(16x less work at DEP16!), then a single zero-fence Lamport kernel packs `(xq, xsf, ids, wts)`
into 2,720 bytes/token (1.88x smaller than BF16 5,120 B/token `round_trip`), exchanges across all
`W` peers via `0xFFFFFFFF` in-band sentinel (cannot occur in valid FP8 e4m3 / positive FP32 scale /
valid expert ID / positive BF16 weight -> 100% bitwise lossless, ZERO XOR, ZERO `fence.sys`!),
re-arms immediately after poll, and unpacks straight into `(all_xq, all_xsf, all_ids, all_wts)`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from ..hc import qwen4_exp_hc_inject_norm as _hn
from . import dep_a2a_dispatch_fused as _df

_SLOTS = 3
_PVEC = 160  # 2560 FP8 bytes / 16
_SVEC = 5  # 20 FP32 scales / 4
_IVEC = 3  # 10 int32 ids padded to 12 / 4
_WVEC = 2  # 10 bf16 wts padded to 16 / 8
_NVEC = _PVEC + _SVEC + _IVEC + _WVEC  # 170 x 16B = 2720 B/token
_ROW_B = _NVEC * 16


@dsl_user_op
def _ld_s32_rlx(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr)],
            "ld.relaxed.gpu.global.s32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _st_s32_rlx(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(v)],
        "{ st.relaxed.gpu.global.s32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _atom_add_gpu(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(v)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ld_u32_p(addr: Int64, pred: Int32, default: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(pred), Int32(default)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.s32 $0, $3; @p ld.global.s32 $0, [$1]; }",
            "=r,l,r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _st_u32_p(addr: Int64, pred: Int32, val: Int32, *, loc=None, ip=None) -> None:
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(val)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.s32 [$1], $3; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ld_u16_p(addr: Int64, pred: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(pred)],
            "{ .reg .pred p; .reg .u16 h; setp.ne.b32 p, $2, 0; mov.u16 h, 0; @p ld.global.u16 h, [$1]; cvt.u32.u16 $0, h; }",  # noqa: E501
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _st_u16_p(addr: Int64, pred: Int32, val: Int32, *, loc=None, ip=None) -> None:
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(val)],
        "{ .reg .pred p; .reg .u16 h; setp.ne.b32 p, $2, 0; cvt.u16.u32 h, $3; @p st.global.u16 [$1], h; mov.u32 $0, 0; }",  # noqa: E501
        "=r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@cute.kernel
def _draft_fp8_ag_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    slot_stride: Int64,
    rank_stride: Int64,
    state_base: Int64,
    xq_in: Int64,
    xsf_in: Int64,
    ids_in: Int64,
    wts_in: Int64,
    xq_out: Int64,
    xsf_out: Int64,
    ids_out: Int64,
    wts_out: Int64,
    rows: Int32,
    timeout_cycles: Int64,
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    C_AG: cutlass.Constexpr[int],
):
    """Grid = (C_AG, rows, 1), Block = (96, 1, 1) for C_AG=2 (85 vectors/CTA -> 2x SM occupancy!)."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    cta_c, t, _ = cute.arch.block_idx()

    s_ep = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.smem, alignment=16)
    if tidx == 0:
        s_ep[0] = _ld_s32_rlx(state_base)
    cute.arch.sync_threads()
    ep = s_ep[0]
    cur_slot = ep % Int32(_SLOTS)

    VPC: cutlass.Constexpr = (_NVEC + C_AG - 1) // C_AG
    vidx = cta_c * Int32(VPC) + tidx
    one = Int32(1)
    zero = Int32(0)
    neg = Int32(-1)
    t64 = Int64(t)
    R64 = Int64(rows)
    G64 = Int64(W) * R64
    slot_off = Int64(cur_slot) * slot_stride

    if (tidx < VPC) and (vidx < _NVEC):
        w0 = zero
        w1 = zero
        w2 = zero
        w3 = zero
        if vidx < _PVEC:
            w0, w1, w2, w3 = _hn._ldg_v4(xq_in + t64 * Int64(2560) + Int64(vidx * 16), one)
        elif vidx < _PVEC + _SVEC:
            b0 = (vidx - Int32(_PVEC)) * Int32(4)
            w0 = _ld_u32_p(xsf_in + (Int64(b0 + 0) * R64 + t64) * 4, one, zero)
            w1 = _ld_u32_p(xsf_in + (Int64(b0 + 1) * R64 + t64) * 4, one, zero)
            w2 = _ld_u32_p(xsf_in + (Int64(b0 + 2) * R64 + t64) * 4, one, zero)
            w3 = _ld_u32_p(xsf_in + (Int64(b0 + 3) * R64 + t64) * 4, one, zero)
        elif vidx < _PVEC + _SVEC + _IVEC:
            k0 = (vidx - Int32(_PVEC + _SVEC)) * Int32(4)
            row_id = ids_in + t64 * Int64(TOPK * 4)
            w0 = _ld_u32_p(row_id + Int64(k0 + 0) * 4, _df._flag(k0 + 0, Int32(TOPK), "lt"), zero)
            w1 = _ld_u32_p(row_id + Int64(k0 + 1) * 4, _df._flag(k0 + 1, Int32(TOPK), "lt"), zero)
            w2 = _ld_u32_p(row_id + Int64(k0 + 2) * 4, _df._flag(k0 + 2, Int32(TOPK), "lt"), zero)
            w3 = _ld_u32_p(row_id + Int64(k0 + 3) * 4, _df._flag(k0 + 3, Int32(TOPK), "lt"), zero)
        else:
            k0 = (vidx - Int32(_PVEC + _SVEC + _IVEC)) * Int32(8)
            row_wt = wts_in + t64 * Int64(TOPK * 2)
            h0 = _ld_u16_p(row_wt + Int64(k0 + 0) * 2, _df._flag(k0 + 0, Int32(TOPK), "lt"))
            h1 = _ld_u16_p(row_wt + Int64(k0 + 1) * 2, _df._flag(k0 + 1, Int32(TOPK), "lt"))
            h2 = _ld_u16_p(row_wt + Int64(k0 + 2) * 2, _df._flag(k0 + 2, Int32(TOPK), "lt"))
            h3 = _ld_u16_p(row_wt + Int64(k0 + 3) * 2, _df._flag(k0 + 3, Int32(TOPK), "lt"))
            h4 = _ld_u16_p(row_wt + Int64(k0 + 4) * 2, _df._flag(k0 + 4, Int32(TOPK), "lt"))
            h5 = _ld_u16_p(row_wt + Int64(k0 + 5) * 2, _df._flag(k0 + 5, Int32(TOPK), "lt"))
            h6 = _ld_u16_p(row_wt + Int64(k0 + 6) * 2, _df._flag(k0 + 6, Int32(TOPK), "lt"))
            h7 = _ld_u16_p(row_wt + Int64(k0 + 7) * 2, _df._flag(k0 + 7, Int32(TOPK), "lt"))
            w0 = h0 | (h1 << Int32(16))
            w1 = h2 | (h3 << Int32(16))
            w2 = h4 | (h5 << Int32(16))
            w3 = h6 | (h7 << Int32(16))

        # 1. Guard against accidental 0xFFFFFFFF (-1) in dummy/padding rows, then push to all peers!
        w0 = _df._canon_word(w0)
        w1 = _df._canon_word(w1)
        w2 = _df._canon_word(w2)
        w3 = _df._canon_word(w3)
        vec_off = slot_off + Int64(ME) * rank_stride + t64 * Int64(_ROW_B) + Int64(vidx * 16)
        for step_p in cutlass.range_constexpr(1, W):
            peer: cutlass.Constexpr = (ME + step_p) % W
            _df._stv_v4(ws_base + Int64(peer) * ws_stride + vec_off, one, w0, w1, w2, w3)

        # 2. Store own rank's slice locally into output buffers
        me_row = Int64(ME) * R64 + t64
        if vidx < _PVEC:
            _hn._stg_v4(xq_out + me_row * Int64(2560) + Int64(vidx * 16), one, w0, w1, w2, w3)
        elif vidx < _PVEC + _SVEC:
            b0 = (vidx - Int32(_PVEC)) * Int32(4)
            _st_u32_p(xsf_out + (Int64(b0 + 0) * G64 + me_row) * 4, one, w0)
            _st_u32_p(xsf_out + (Int64(b0 + 1) * G64 + me_row) * 4, one, w1)
            _st_u32_p(xsf_out + (Int64(b0 + 2) * G64 + me_row) * 4, one, w2)
            _st_u32_p(xsf_out + (Int64(b0 + 3) * G64 + me_row) * 4, one, w3)
        elif vidx < _PVEC + _SVEC + _IVEC:
            k0 = (vidx - Int32(_PVEC + _SVEC)) * Int32(4)
            row_id = ids_out + me_row * Int64(TOPK * 4)
            _st_u32_p(row_id + Int64(k0 + 0) * 4, _df._flag(k0 + 0, Int32(TOPK), "lt"), w0)
            _st_u32_p(row_id + Int64(k0 + 1) * 4, _df._flag(k0 + 1, Int32(TOPK), "lt"), w1)
            _st_u32_p(row_id + Int64(k0 + 2) * 4, _df._flag(k0 + 2, Int32(TOPK), "lt"), w2)
            _st_u32_p(row_id + Int64(k0 + 3) * 4, _df._flag(k0 + 3, Int32(TOPK), "lt"), w3)
        else:
            k0 = (vidx - Int32(_PVEC + _SVEC + _IVEC)) * Int32(8)
            row_wt = wts_out + me_row * Int64(TOPK * 2)
            _st_u16_p(
                row_wt + Int64(k0 + 0) * 2, _df._flag(k0 + 0, Int32(TOPK), "lt"), w0 & Int32(0xFFFF)
            )
            _st_u16_p(
                row_wt + Int64(k0 + 1) * 2,
                _df._flag(k0 + 1, Int32(TOPK), "lt"),
                (w0 >> Int32(16)) & Int32(0xFFFF),
            )
            _st_u16_p(
                row_wt + Int64(k0 + 2) * 2, _df._flag(k0 + 2, Int32(TOPK), "lt"), w1 & Int32(0xFFFF)
            )
            _st_u16_p(
                row_wt + Int64(k0 + 3) * 2,
                _df._flag(k0 + 3, Int32(TOPK), "lt"),
                (w1 >> Int32(16)) & Int32(0xFFFF),
            )
            _st_u16_p(
                row_wt + Int64(k0 + 4) * 2, _df._flag(k0 + 4, Int32(TOPK), "lt"), w2 & Int32(0xFFFF)
            )
            _st_u16_p(
                row_wt + Int64(k0 + 5) * 2,
                _df._flag(k0 + 5, Int32(TOPK), "lt"),
                (w2 >> Int32(16)) & Int32(0xFFFF),
            )
            _st_u16_p(
                row_wt + Int64(k0 + 6) * 2, _df._flag(k0 + 6, Int32(TOPK), "lt"), w3 & Int32(0xFFFF)
            )
            _st_u16_p(
                row_wt + Int64(k0 + 7) * 2,
                _df._flag(k0 + 7, Int32(TOPK), "lt"),
                (w3 >> Int32(16)) & Int32(0xFFFF),
            )

        # 3. Poll all W - 1 remote peers in parallel, immediately re-arm -1, and unpack into output!
        me_ws = ws_base + Int64(ME) * ws_stride + slot_off + t64 * Int64(_ROW_B) + Int64(vidx * 16)
        addrs = []
        rems = []
        probes = []
        srcs = []
        for step_p in cutlass.range_constexpr(1, W):
            src: cutlass.Constexpr = (ME + step_p) % W
            a = me_ws + Int64(src) * rank_stride
            addrs.append(a)
            rems.append(one)
            srcs.append(src)
            probes.append(_df._ldv_v4(a, one))
        poller = _df._get_poller(W - 1)
        flat = poller(*addrs, *rems, *[x for pr in probes for x in pr], timeout_cycles)
        for j in cutlass.range_constexpr(W - 1):
            r0 = flat[4 * j + 0]
            r1 = flat[4 * j + 1]
            r2 = flat[4 * j + 2]
            r3 = flat[4 * j + 3]
            _df._stv_v4(addrs[j], one, neg, neg, neg, neg)
            dst_row = Int64(srcs[j]) * R64 + t64
            if vidx < _PVEC:
                _hn._stg_v4(xq_out + dst_row * Int64(2560) + Int64(vidx * 16), one, r0, r1, r2, r3)
            elif vidx < _PVEC + _SVEC:
                b0 = (vidx - Int32(_PVEC)) * Int32(4)
                _st_u32_p(xsf_out + (Int64(b0 + 0) * G64 + dst_row) * 4, one, r0)
                _st_u32_p(xsf_out + (Int64(b0 + 1) * G64 + dst_row) * 4, one, r1)
                _st_u32_p(xsf_out + (Int64(b0 + 2) * G64 + dst_row) * 4, one, r2)
                _st_u32_p(xsf_out + (Int64(b0 + 3) * G64 + dst_row) * 4, one, r3)
            elif vidx < _PVEC + _SVEC + _IVEC:
                k0 = (vidx - Int32(_PVEC + _SVEC)) * Int32(4)
                row_id = ids_out + dst_row * Int64(TOPK * 4)
                _st_u32_p(row_id + Int64(k0 + 0) * 4, _df._flag(k0 + 0, Int32(TOPK), "lt"), r0)
                _st_u32_p(row_id + Int64(k0 + 1) * 4, _df._flag(k0 + 1, Int32(TOPK), "lt"), r1)
                _st_u32_p(row_id + Int64(k0 + 2) * 4, _df._flag(k0 + 2, Int32(TOPK), "lt"), r2)
                _st_u32_p(row_id + Int64(k0 + 3) * 4, _df._flag(k0 + 3, Int32(TOPK), "lt"), r3)
            else:
                k0 = (vidx - Int32(_PVEC + _SVEC + _IVEC)) * Int32(8)
                row_wt = wts_out + dst_row * Int64(TOPK * 2)
                _st_u16_p(
                    row_wt + Int64(k0 + 0) * 2,
                    _df._flag(k0 + 0, Int32(TOPK), "lt"),
                    r0 & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 1) * 2,
                    _df._flag(k0 + 1, Int32(TOPK), "lt"),
                    (r0 >> Int32(16)) & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 2) * 2,
                    _df._flag(k0 + 2, Int32(TOPK), "lt"),
                    r1 & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 3) * 2,
                    _df._flag(k0 + 3, Int32(TOPK), "lt"),
                    (r1 >> Int32(16)) & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 4) * 2,
                    _df._flag(k0 + 4, Int32(TOPK), "lt"),
                    r2 & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 5) * 2,
                    _df._flag(k0 + 5, Int32(TOPK), "lt"),
                    (r2 >> Int32(16)) & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 6) * 2,
                    _df._flag(k0 + 6, Int32(TOPK), "lt"),
                    r3 & Int32(0xFFFF),
                )
                _st_u16_p(
                    row_wt + Int64(k0 + 7) * 2,
                    _df._flag(k0 + 7, Int32(TOPK), "lt"),
                    (r3 >> Int32(16)) & Int32(0xFFFF),
                )

    cute.arch.sync_threads()
    if tidx == 0:
        ticket = _atom_add_gpu(state_base + Int64(4), one)
        if ticket == rows * Int32(C_AG) - one:
            _st_s32_rlx(state_base + Int64(4), zero)
            _st_s32_rlx(state_base, (ep + one) % Int32(_SLOTS))
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _draft_fp8_ag_entry(
    ws_base: Int64,
    ws_stride: Int64,
    slot_stride: Int64,
    rank_stride: Int64,
    state_base: Int64,
    xq_in: Int64,
    xsf_in: Int64,
    ids_in: Int64,
    wts_in: Int64,
    xq_out: Int64,
    xsf_out: Int64,
    ids_out: Int64,
    wts_out: Int64,
    rows: Int32,
    timeout_cycles: Int64,
    stream: cuda.CUstream,
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    C_AG: cutlass.Constexpr[int],
) -> None:
    TH: cutlass.Constexpr = 96 if C_AG == 2 else 192
    _draft_fp8_ag_kernel(
        ws_base,
        ws_stride,
        slot_stride,
        rank_stride,
        state_base,
        xq_in,
        xsf_in,
        ids_in,
        wts_in,
        xq_out,
        xsf_out,
        ids_out,
        wts_out,
        rows,
        timeout_cycles,
        ME,
        W,
        TOPK,
        PDL,
        C_AG,
    ).launch(grid=(C_AG, rows, 1), block=(TH, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED: dict = {}


@dataclass
class DraftFp8AllGather:
    rank: int
    world: int
    max_rows: int
    topk: int
    pdl: bool
    mem: object
    ws: torch.Tensor
    state: torch.Tensor
    ws_base: int
    ws_stride: int
    slot_stride: int
    rank_stride: int
    out_bufs: dict

    @classmethod
    def create(
        cls, mapping, rank: int, world: int, max_rows: int = 128, topk: int = 10
    ) -> "DraftFp8AllGather":
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        comm = MnnvlMemory.get_comm(mapping)
        pdl = bool(get_env_enable_pdl())
        try:
            from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import (
                _TIMEOUT_PROXY,
            )
            from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import (
                register_moe_comm_timeout_proxy,
            )

            register_moe_comm_timeout_proxy(_TIMEOUT_PROXY)
        except Exception:  # noqa: BLE001 - best-effort timeout proxy registration
            pass
        rank_stride = ((max_rows * _ROW_B + 255) // 256) * 256
        slot_stride = world * rank_stride
        total_b = _SLOTS * slot_stride
        mem = MnnvlMemory(mapping, total_b)
        ws = None
        state = None
        prep_err = None
        try:
            ws = mem.as_torch_strided_tensor(torch.uint8)
            ws[rank].fill_(0xFF)
            state = torch.zeros((2,), dtype=torch.int32, device=ws.device)
            torch.cuda.synchronize(ws.device)
        except Exception as exc:  # noqa: BLE001 - coordinate before barrier so no peer hangs
            prep_err = exc
        prep_errs = comm.allgather(
            None if prep_err is None else f"{type(prep_err).__name__}: {prep_err}"
        )
        if prep_err is not None:
            raise prep_err
        peer_prep = [e for e in prep_errs if e]
        if peer_prep:
            raise RuntimeError(
                f"DraftFp8AllGather.create failed local preparation on a peer rank: {peer_prep[0]}"
            )
        assert ws is not None and state is not None
        comm.barrier()
        dev = ws.device
        dev_idx = dev.index or 0
        c_ag = 2
        key = (rank, world, dev_idx, topk, pdl, c_ag)
        out_bufs = None
        build_err = None
        try:
            if key not in _COMPILED:
                cutlass.cuda.initialize_cuda_context(dev_idx)
                i64 = Int64(1 << 20)
                _COMPILED[key] = cute.compile(
                    _draft_fp8_ag_entry,
                    *([i64] * 13),
                    Int32(1),
                    Int64(_df._DEFAULT_TIMEOUT_SEC * _df._NOMINAL_CLOCK_HZ),
                    make_fake_stream(),
                    rank,
                    world,
                    topk,
                    pdl,
                    c_ag,
                    options="--enable-tvm-ffi",
                )
            gmax = world * max_rows
            out_bufs = {
                "_max": (
                    torch.empty((gmax, 2560), dtype=torch.float8_e4m3fn, device=dev),
                    torch.empty((20 * gmax,), dtype=torch.float32, device=dev),
                    torch.empty((gmax, topk), dtype=torch.int32, device=dev),
                    torch.empty((gmax, topk), dtype=torch.bfloat16, device=dev),
                )
            }
        except Exception as exc:  # noqa: BLE001 - coordinate across ranks so no peer diverges
            build_err = exc
        build_errs = comm.allgather(
            None if build_err is None else f"{type(build_err).__name__}: {build_err}"
        )
        if build_err is not None:
            raise build_err
        peer_build = [e for e in build_errs if e]
        if peer_build:
            raise RuntimeError(
                f"DraftFp8AllGather.create failed compile/allocation on a peer rank: {peer_build[0]}"
            )
        assert out_bufs is not None
        return cls(
            rank=rank,
            world=world,
            max_rows=max_rows,
            topk=topk,
            pdl=pdl,
            mem=mem,
            ws=ws,
            state=state,
            ws_base=ws.data_ptr(),
            ws_stride=ws.stride(0) * ws.element_size(),
            slot_stride=slot_stride,
            rank_stride=rank_stride,
            out_bufs=out_bufs,
        )

    def run(self, xq: torch.Tensor, xsf: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor):
        rows = int(xq.shape[0])
        assert 1 <= rows <= self.max_rows and xq.shape[1] == 2560
        g = self.world * rows
        dev = xq.device
        dev_idx = dev.index or 0
        xq = xq.contiguous()
        xsf = xsf.contiguous()
        ids = ids.contiguous()
        wts = wts.contiguous()
        mxq, mxsf, mids, mwts = self.out_bufs["_max"]
        all_xq = mxq[:g]
        all_xsf = mxsf[: 20 * g].view(20, g)
        all_ids = mids[:g]
        all_wts = mwts[:g]
        fn = _COMPILED[(self.rank, self.world, dev_idx, self.topk, self.pdl, 2)]
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        fn(
            self.ws_base,
            self.ws_stride,
            self.slot_stride,
            self.rank_stride,
            self.state.data_ptr(),
            xq.data_ptr(),
            xsf.data_ptr(),
            ids.data_ptr(),
            wts.data_ptr(),
            all_xq.data_ptr(),
            all_xsf.data_ptr(),
            all_ids.data_ptr(),
            all_wts.data_ptr(),
            rows,
            _df._timeout_cycles(),
            stream,
        )
        return all_xq, all_xsf, all_ids, all_wts
