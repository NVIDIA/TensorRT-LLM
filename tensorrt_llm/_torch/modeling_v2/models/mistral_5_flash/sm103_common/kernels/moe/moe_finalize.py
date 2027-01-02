# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103 CuTe-DSL PDL FP32-weighted BF16 MoE finalize kernel for Mistral 5 Flash.

Computes ``out[t, :] = bf16(sum_{k=0..TOP_K_PAD-1, e2p[t,k] >= 0} w[t, k] * y[e2p[t, k], :])``
in FP32 slot order using FP32 routing weights ``w [M, 12]`` (3 x 16-byte coalesced ``ld.global.nc.v4``
loads per token; slots 10..11 carry ``e2p = -1`` and ``w = 0.0``).

For ML5's latent hidden size ``hidden = 1536``, each CTA launches ``1536 // 8 = 192`` threads
(6 warps), processing ``_ROWS_PER_CTA = 2`` tokens per CTA with 8 consecutive BF16 columns per
thread (one 16-byte load per active slot, one 16-byte store per token) and PDL overlap.
"""

# NOTE: Do NOT add `from __future__ import annotations` here — PEP 563 stringifies
# `@cute.struct` field annotations when defined outside a preprocessed `@cute.jit`
# function, and `MoeFinalizeFp32Kernel.__call__` also builds `SharedStorage` inside
# `@cute.jit` to match `RunnerSort512Kernel` / 1-CTA / 2-CTA.

import functools

import torch

from .router_and_sort import TOP_K_PAD

#: SM103 environment kill-switch for TEP Fused ``MoeFinalizeFp32 + Ml5LamportTailPushKernel``
#: (default ON when Lamport is active; set ``'0'`` for instant rollback to separate tail push).


def tep_fused_moe_tail_push_enabled(*, default: bool = True) -> bool:
    """Return True (TEP fused MoE finalize + Lamport tail push is enabled)."""
    return bool(default)


try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    try:
        from cutlass.memory import SmemAllocator as _SmemAllocator
    except ImportError:  # pragma: no cover - older cutlass-dsl compatibility
        _SmemAllocator = utils.SmemAllocator

    from .ptx_helpers import (
        bf16x2,
        bits_to_f32,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
        hi_bf16_to_f32,
        ldg_v4_nc,
        ldg_v4_nc_if,
        lds_b32,
        lds_v4_b32,
        lo_bf16_to_f32,
        stg_v4,
        sts_b32,
    )

    _HAS_CUTEDSL = True
except ImportError:
    cuda = None
    cutlass = None
    cute = None
    utils = None
    Float32 = None
    Int32 = None
    Int64 = None
    llvm = None
    T = None
    _HAS_CUTEDSL = False


#: Rows processed per CTA.
_ROWS_PER_CTA = 2
#: Local slots prefetched per row before the first FMA.
_PREFETCH = 2
#: Group size for subsequent slots beyond ``_PREFETCH``.
_GROUP = 4


def moe_finalize_fp32_ref(
    y: torch.Tensor,
    e2p: torch.Tensor,
    w_f32: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch FP32-weighted BF16 finalize reference matching :class:`MoeFinalizeFp32Kernel`."""
    rows, top_k_pad = w_f32.shape
    hidden = y.shape[1]
    out_f32 = torch.zeros((rows, hidden), dtype=torch.float32, device=y.device)
    if rows == 0:
        return out_f32.to(torch.bfloat16)
    e2p_2d = e2p.view(rows, top_k_pad)
    for k in range(top_k_pad):
        pos = e2p_2d[:, k]
        valid = pos >= 0
        if not bool(valid.any()):
            continue
        safe_pos = pos.clamp(min=0).to(torch.long)
        contrib = y[safe_pos].float() * w_f32[:, k : k + 1].float()
        out_f32 = out_f32 + torch.where(valid.unsqueeze(-1), contrib, 0.0)
    return out_f32.to(torch.bfloat16)


def _sanitize_bf16_tensor_ref(x: torch.Tensor) -> torch.Tensor:
    """Replace ``-0.0`` (``0x8000``) BF16 entries with ``+0.0`` (``0x0000``) for Lamport safety."""
    i16 = x.contiguous().view(torch.int16)
    return torch.where(i16 == -32768, torch.zeros_like(i16), i16).view(torch.bfloat16)


def moe_finalize_fp32_lamport_tail_push_ref(
    y: torch.Tensor,
    e2p: torch.Tensor,
    w_f32: torch.Tensor,
    *,
    lamport_row_buf: torch.Tensor | None = None,
    col_offset: int = 5632,
    row_stride: int = 7168,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference for fused ``MoeFinalizeFp32 + Ml5LamportTailPushKernel``.

    Computes FP32-weighted BF16 MoE finalize, sanitizes ``-0.0 -> +0.0`` (so no 32-bit word
    ever aliases Lamport sentinel ``0x80000000``!), and scatters into columns
    ``[col_offset .. col_offset + hidden)`` of ``lamport_row_buf [rows, row_stride]``.
    Handles ``rows == 0`` and zero-expert rows (``e2p[r, :] == -1``, which emit sanitized
    ``+0.0``, NEVER ``0x80000000``!) cleanly.
    """
    rows = int(w_f32.shape[0])
    hidden = int(y.shape[1])
    if col_offset < 0 or col_offset % 8 != 0 or hidden % 8 != 0 or col_offset + hidden > row_stride:
        raise ValueError(
            f"Invalid Lamport tail push slice: col_offset={col_offset}, hidden={hidden}, "
            f"row_stride={row_stride}"
        )
    dst = (
        lamport_row_buf
        if lamport_row_buf is not None
        else torch.zeros((rows, row_stride), dtype=torch.bfloat16, device=y.device)
    )
    if rows == 0:
        return y.new_empty((0, hidden), dtype=torch.bfloat16), dst
    raw_out = moe_finalize_fp32_ref(y, e2p, w_f32)
    sanitized = _sanitize_bf16_tensor_ref(raw_out)
    dst[:rows, col_offset : col_offset + hidden] = sanitized
    return sanitized, dst


if _HAS_CUTEDSL:

    def _lam_asm(res, operands, text, constraints, *, loc=None, ip=None):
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

    @dsl_user_op
    def _lam_ld_volatile_v4(addr, *, loc=None, ip=None):
        res = _lam_asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _lam_ld_nc_u64(addr, *, loc=None, ip=None):
        return Int64(
            _lam_asm(
                T.i64(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _lam_sanitize_bf16x2(word, *, loc=None, ip=None):
        """Replace each ``-0.0`` (``0x8000``) half of a packed BF16 pair with ``+0.0``."""
        return Int32(
            _lam_asm(
                T.i32(),
                [Int32(word).ir_value(loc=loc, ip=ip)],
                "{\n.reg .pred p, q;\n.reg .b32 l, h;\n"
                "and.b32 l, $1, 0xffff;\nsetp.eq.b32 p, l, 0x8000;\nselp.b32 l, 0, l, p;\n"
                "and.b32 h, $1, 0xffff0000;\nsetp.eq.b32 q, h, 0x80000000;\nselp.b32 h, 0, h, q;\n"
                "or.b32 $0, l, h;\n}",
                "=r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _lam_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _lam_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Int32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _lam_multimem_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
        _lam_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Int32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
            "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _lam_push_slot(
        peer_ptrs: Int64,
        mc_base: Int64,
        cur: Int32,
        nbytes: Int32,
        tok: Int32,
        rank: Int32,
        elem: Int32,
        world: int,
        row_stride: int,
        one_shot: bool,
    ):
        row_bytes = row_stride * 2
        addr = Int64(0)
        if cutlass.const_expr(one_shot):
            stage_bytes = Int64(nbytes)
            addr = mc_base + Int64(cur) * stage_bytes + Int64(tok * world + rank) * row_bytes
        else:
            owner = _lam_ld_nc_u64(peer_ptrs + Int64(tok % world) * 8)
            stage_bytes = Int64(nbytes >> 1)
            addr = (
                owner
                + Int64(cur * 2) * stage_bytes
                + Int64((tok // world) * world + rank) * row_bytes
            )
        return addr + Int64(elem) * 2

    class MoeFinalizeFp32Kernel:
        """``out [M, hidden]`` BF16 from ``y [perm, hidden]`` BF16, ``e2p [M * top_k_pad]`` int32,
        and ``w [M, top_k_pad]`` FP32 (default ``hidden = 1536``, ``top_k_pad = 12``)."""

        def __init__(self, hidden: int = 1536, top_k_pad: int = TOP_K_PAD):
            assert hidden > 0 and hidden % 8 == 0, f"hidden={hidden} must be a multiple of 8"
            assert top_k_pad > 0 and top_k_pad % 4 == 0, (
                f"top_k_pad={top_k_pad} must be a multiple of 4"
            )
            self.hidden = int(hidden)
            self.top_k_pad = int(top_k_pad)
            self.threads = self.hidden // 8
            self.stride = self.top_k_pad + _GROUP
            self.shared_storage = None

        @cute.jit
        def __call__(
            self,
            rows: Int32,
            y_addr: Int64,
            e2p_addr: Int64,
            w_addr: Int64,
            out_addr: Int64,
            stream: cuda.CUstream,
        ):
            R = _ROWS_PER_CTA
            S = self.stride

            @cute.struct
            class SharedStorage:
                pos: cute.struct.Align[cute.struct.MemRange[Int32, R * S], 16]
                wgt: cute.struct.Align[cute.struct.MemRange[Int32, R * S], 16]
                cnt: cute.struct.Align[cute.struct.MemRange[Int32, max(4, R)], 16]

            self.shared_storage = SharedStorage
            self.kernel(rows, y_addr, e2p_addr, w_addr, out_addr).launch(
                grid=((rows + _ROWS_PER_CTA - 1) // _ROWS_PER_CTA, 1, 1),
                block=[self.threads, 1, 1],
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            rows: Int32,
            y_addr: Int64,
            e2p_addr: Int64,
            w_addr: Int64,
            out_addr: Int64,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            R, S, P, G = _ROWS_PER_CTA, self.stride, _PREFETCH, _GROUP
            row0 = Int32(bid) * R
            storage = _SmemAllocator().allocate(self.shared_storage)
            pos_s = storage.pos.data_ptr().toint()
            wgt_s = storage.wgt.data_ptr().toint()
            cnt_s = storage.cnt.data_ptr().toint()

            griddepcontrol_wait()

            if tidx < R:
                row = row0 + tidx
                cnt = Int32(0)
                if row < rows:
                    ent = []
                    wbits = []
                    for q in cutlass.range_constexpr(self.top_k_pad // 4):
                        off_b = (Int64(row) * self.top_k_pad + q * 4) * 4
                        ent.extend(ldg_v4_nc(e2p_addr + off_b))
                        wbits.extend(ldg_v4_nc(w_addr + off_b))
                    base = tidx * (S * 4)
                    for k in cutlass.range_constexpr(self.top_k_pad):
                        if ent[k] >= 0:
                            sts_b32(pos_s + base + cnt * 4, ent[k])
                            sts_b32(wgt_s + base + cnt * 4, wbits[k])
                            cnt = cnt + 1
                sts_b32(cnt_s + tidx * 4, cnt)
            cute.arch.barrier()

            col = Int64(tidx * 8)
            cnts = []
            for q in cutlass.range_constexpr((R + 3) // 4):
                cnts.extend(lds_v4_b32(cnt_s + q * 16))

            # Prefetch the first P local slots for all rows in this CTA.
            pre = []
            for r in cutlass.range_constexpr(R):
                ppos = [lds_b32(pos_s + r * (S * 4) + i * 4) for i in range(P)]
                for i in cutlass.range_constexpr(P):
                    ok = Int32(0)
                    if i < cnts[r]:
                        ok = Int32(1)
                    pre.append(ldg_v4_nc_if(y_addr + (Int64(ppos[i]) * self.hidden + col) * 2, ok))

            for r in cutlass.range_constexpr(R):
                row = row0 + r
                if row < rows:
                    n = cnts[r]
                    acc = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    for i in cutlass.range_constexpr(P):
                        if i < n:
                            w = bits_to_f32(lds_b32(wgt_s + r * (S * 4) + i * 4))
                            for q in cutlass.range_constexpr(4):
                                acc[2 * q] = acc[2 * q] + w * lo_bf16_to_f32(pre[r * P + i][q])
                                acc[2 * q + 1] = acc[2 * q + 1] + w * hi_bf16_to_f32(
                                    pre[r * P + i][q]
                                )
                    for g in cutlass.range(P, n, G, unroll=1):
                        gpos = []
                        for i in cutlass.range_constexpr(G):
                            gpos.append(lds_b32(pos_s + r * (S * 4) + (g + i) * 4))
                        vals = []
                        for i in cutlass.range_constexpr(G):
                            ok = Int32(0)
                            if g + i < n:
                                ok = Int32(1)
                            vals.append(
                                ldg_v4_nc_if(y_addr + (Int64(gpos[i]) * self.hidden + col) * 2, ok)
                            )
                        for i in cutlass.range_constexpr(G):
                            if g + i < n:
                                w = bits_to_f32(lds_b32(wgt_s + r * (S * 4) + (g + i) * 4))
                                for q in cutlass.range_constexpr(4):
                                    acc[2 * q] = acc[2 * q] + w * lo_bf16_to_f32(vals[i][q])
                                    acc[2 * q + 1] = acc[2 * q + 1] + w * hi_bf16_to_f32(vals[i][q])
                    stg_v4(
                        out_addr + (Int64(row) * self.hidden + col) * 2,
                        bf16x2(acc[0], acc[1]),
                        bf16x2(acc[2], acc[3]),
                        bf16x2(acc[4], acc[5]),
                        bf16x2(acc[6], acc[7]),
                    )

            griddepcontrol_launch_dependents()

    MoeFinalizeFp32Kernel.kernel.set_name_prefix(
        MoeFinalizeFp32Kernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_finalize(hidden: int, top_k_pad: int):
        a = Int64(1 << 20)
        return cute.compile(
            MoeFinalizeFp32Kernel(hidden, top_k_pad),
            Int32(1),
            a,
            a,
            a,
            a,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    class MoeFinalizeFp32LamportTailPushKernel:
        """SM103 Fused ``MoeFinalizeFp32 + Ml5LamportTailPushKernel`` (CuTe-DSL PDL).

        Computes ``acc = sum_{k, e2p[t,k] >= 0} w[t,k] * y[e2p[t,k], :]`` in FP32, rounds to
        BF16x2, sanitizes ``-0.0 -> +0.0`` (strict Lamport sentinel monotonicity — zero word ever
        equals ``0x80000000``!), and pushes directly into columns
        ``[col_offset .. col_offset + hidden)`` of the 7168-wide MNNVL Lamport buffer (eliminating
        36 standalone ``Ml5LamportTailPushKernel`` launches and the ``[T, 1536]`` HBM round-trip
        per decode step on TEP!).

        Strict Dual-Producer PDL & Lamport Monotonicity Contract:
          1. Producer 1 (``Ml5Bf16ArPushGemm``, ``col_offset=0, row_stride=7168, use_pdl=False``)
             runs strictly BEFORE this kernel on the same CUDA stream (alongside MoE FC2).
          2. This kernel launches with ``use_pdl=True``:
             - Executes ``griddepcontrol.wait`` FIRST (guaranteeing both FC2 outputs and prior
               Lamport flag rotations have completely retired before reading ``y`` or ``flags``!).
             - Executes ``griddepcontrol.launch_dependents`` right after ``griddepcontrol.wait``
               so the downstream ``Ml5LamportWideResFinishKernel`` becomes resident and begins
               polling immediately!
             - Reads ``(cur, _dirty, nbytes, _stages) = ld.volatile.global.v4.b32(flags)`` AFTER
               ``griddepcontrol.wait`` (strictly observing the rotated ``cur`` buffer index).
             - Pushes sanitized BF16x2 vectors via ``multimem.st.relaxed.sys.global.v4.f32``
               (one-shot) or ``st.global.v4.b32`` (two-shot).
          3. ``M == 0`` safety: host launcher returns immediately without launching when ``rows == 0``.
             Zero-active-expert row safety: ``cnt == 0`` accumulates ``0.0`` -> ``0x00000000``
             (NEVER ``0x80000000``!) and still pushes valid ``+0.0`` words to Lamport so the
             consumer never hangs polling!
        """

        def __init__(
            self,
            *,
            world: int,
            hidden: int = 1536,
            top_k_pad: int = TOP_K_PAD,
            col_offset: int = 5632,
            row_stride: int = 7168,
            one_shot: bool = True,
            use_pdl: bool = True,
        ):
            assert world >= 2, f"world={world} must be >= 2"
            assert hidden > 0 and hidden % 8 == 0, f"hidden={hidden} must be a multiple of 8"
            assert top_k_pad > 0 and top_k_pad % 4 == 0, (
                f"top_k_pad={top_k_pad} must be a multiple of 4"
            )
            assert col_offset >= 0 and col_offset % 8 == 0, (
                f"col_offset={col_offset} must be 8-aligned"
            )
            assert row_stride % 8 == 0 and col_offset + hidden <= row_stride, (
                f"col_offset={col_offset} + hidden={hidden} exceeds row_stride={row_stride}"
            )
            self.world = int(world)
            self.hidden = int(hidden)
            self.top_k_pad = int(top_k_pad)
            self.col_offset = int(col_offset)
            self.row_stride = int(row_stride)
            self.one_shot = bool(one_shot)
            self.use_pdl = bool(use_pdl)
            self.threads = self.hidden // 8
            self.stride = self.top_k_pad + _GROUP
            self.shared_storage = None

        @cute.jit
        def __call__(
            self,
            rows: Int32,
            y_addr: Int64,
            e2p_addr: Int64,
            w_addr: Int64,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            rank: Int32,
            stream: cuda.CUstream,
        ):
            R = _ROWS_PER_CTA
            S = self.stride

            @cute.struct
            class SharedStorage:
                pos: cute.struct.Align[cute.struct.MemRange[Int32, R * S], 16]
                wgt: cute.struct.Align[cute.struct.MemRange[Int32, R * S], 16]
                cnt: cute.struct.Align[cute.struct.MemRange[Int32, max(4, R)], 16]

            self.shared_storage = SharedStorage
            self.kernel(rows, y_addr, e2p_addr, w_addr, peer_ptrs, mc_base, flags, rank).launch(
                grid=((rows + _ROWS_PER_CTA - 1) // _ROWS_PER_CTA, 1, 1),
                block=[self.threads, 1, 1],
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            rows: Int32,
            y_addr: Int64,
            e2p_addr: Int64,
            w_addr: Int64,
            peer_ptrs: Int64,
            mc_base: Int64,
            flags: Int64,
            rank: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            R, S, P, G = _ROWS_PER_CTA, self.stride, _PREFETCH, _GROUP
            row0 = Int32(bid) * R
            storage = _SmemAllocator().allocate(self.shared_storage)
            pos_s = storage.pos.data_ptr().toint()
            wgt_s = storage.wgt.data_ptr().toint()
            cnt_s = storage.cnt.data_ptr().toint()

            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
                # Release downstream Ml5LamportWideResFinishKernel immediately once Producer 1
                # and MoE FC2 have retired so consumer CTAs start polling while we finalize+push!
                griddepcontrol_launch_dependents()

            # Read current Lamport rotation state strictly AFTER griddepcontrol.wait!
            cur, _d, nbytes, _s = _lam_ld_volatile_v4(flags)

            if tidx < R:
                row = row0 + tidx
                cnt = Int32(0)
                if row < rows:
                    ent = []
                    wbits = []
                    for q in cutlass.range_constexpr(self.top_k_pad // 4):
                        off_b = (Int64(row) * self.top_k_pad + q * 4) * 4
                        ent.extend(ldg_v4_nc(e2p_addr + off_b))
                        wbits.extend(ldg_v4_nc(w_addr + off_b))
                    base = tidx * (S * 4)
                    for k in cutlass.range_constexpr(self.top_k_pad):
                        if ent[k] >= 0:
                            sts_b32(pos_s + base + cnt * 4, ent[k])
                            sts_b32(wgt_s + base + cnt * 4, wbits[k])
                            cnt = cnt + 1
                sts_b32(cnt_s + tidx * 4, cnt)
            cute.arch.barrier()

            col = Int64(tidx * 8)
            elem = Int32(self.col_offset) + Int32(tidx) * Int32(8)
            cnts = []
            for q in cutlass.range_constexpr((R + 3) // 4):
                cnts.extend(lds_v4_b32(cnt_s + q * 16))

            pre = []
            for r in cutlass.range_constexpr(R):
                ppos = [lds_b32(pos_s + r * (S * 4) + i * 4) for i in range(P)]
                for i in cutlass.range_constexpr(P):
                    ok = Int32(0)
                    if i < cnts[r]:
                        ok = Int32(1)
                    pre.append(ldg_v4_nc_if(y_addr + (Int64(ppos[i]) * self.hidden + col) * 2, ok))

            for r in cutlass.range_constexpr(R):
                row = row0 + r
                if row < rows:
                    n = cnts[r]
                    acc = cute.make_rmem_tensor((8,), Float32)
                    for i in cutlass.range_constexpr(8):
                        acc[i] = Float32(0.0)
                    for i in cutlass.range_constexpr(P):
                        if i < n:
                            w = bits_to_f32(lds_b32(wgt_s + r * (S * 4) + i * 4))
                            for q in cutlass.range_constexpr(4):
                                acc[2 * q] = acc[2 * q] + w * lo_bf16_to_f32(pre[r * P + i][q])
                                acc[2 * q + 1] = acc[2 * q + 1] + w * hi_bf16_to_f32(
                                    pre[r * P + i][q]
                                )
                    for g in cutlass.range(P, n, G, unroll=1):
                        gpos = []
                        for i in cutlass.range_constexpr(G):
                            gpos.append(lds_b32(pos_s + r * (S * 4) + (g + i) * 4))
                        vals = []
                        for i in cutlass.range_constexpr(G):
                            ok = Int32(0)
                            if g + i < n:
                                ok = Int32(1)
                            vals.append(
                                ldg_v4_nc_if(y_addr + (Int64(gpos[i]) * self.hidden + col) * 2, ok)
                            )
                        for i in cutlass.range_constexpr(G):
                            if g + i < n:
                                w = bits_to_f32(lds_b32(wgt_s + r * (S * 4) + (g + i) * 4))
                                for q in cutlass.range_constexpr(4):
                                    acc[2 * q] = acc[2 * q] + w * lo_bf16_to_f32(vals[i][q])
                                    acc[2 * q + 1] = acc[2 * q + 1] + w * hi_bf16_to_f32(vals[i][q])
                    # Pack BF16x2 + sanitize -0.0 -> +0.0 (never emit 0x80000000 Lamport sentinel!)
                    s0 = _lam_sanitize_bf16x2(bf16x2(acc[0], acc[1]))
                    s1 = _lam_sanitize_bf16x2(bf16x2(acc[2], acc[3]))
                    s2 = _lam_sanitize_bf16x2(bf16x2(acc[4], acc[5]))
                    s3 = _lam_sanitize_bf16x2(bf16x2(acc[6], acc[7]))
                    dst = _lam_push_slot(
                        peer_ptrs,
                        mc_base,
                        cur,
                        nbytes,
                        row,
                        rank,
                        elem,
                        self.world,
                        self.row_stride,
                        self.one_shot,
                    )
                    if cutlass.const_expr(self.one_shot):
                        _lam_multimem_st_v4(dst, s0, s1, s2, s3)
                    else:
                        _lam_st_v4(dst, s0, s1, s2, s3)

    MoeFinalizeFp32LamportTailPushKernel.kernel.set_name_prefix(
        MoeFinalizeFp32LamportTailPushKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_finalize_lamport_tail_push(
        world: int,
        hidden: int,
        top_k_pad: int,
        col_offset: int,
        row_stride: int,
        one_shot: bool,
        use_pdl: bool,
        device_index: int,
    ):
        a = Int64(1 << 20)
        dev = torch.device("cuda", device_index)
        return cute.compile(
            MoeFinalizeFp32LamportTailPushKernel(
                world=world,
                hidden=hidden,
                top_k_pad=top_k_pad,
                col_offset=col_offset,
                row_stride=row_stride,
                one_shot=one_shot,
                use_pdl=use_pdl,
            ),
            Int32(1),
            a,
            a,
            a,
            a,
            a,
            a,
            Int32(0),
            cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        )


def warmup_moe_finalize_lamport_tail_push(
    world: int,
    device: torch.device | int,
    *,
    hidden: int = 1536,
    top_k_pad: int = TOP_K_PAD,
    col_offset: int = 5632,
    row_stride: int = 7168,
    use_pdl: bool = True,
) -> bool:
    """Pre-compile fused ``MoeFinalizeFp32LamportTailPushKernel`` (one-shot & two-shot) outside capture."""
    if not _HAS_CUTEDSL or not tep_fused_moe_tail_push_enabled() or int(world) < 2:
        return False
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if (
        dev.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    dev_idx = int(torch.cuda.current_device()) if dev.index is None else int(dev.index)
    for one_shot in (True, False):
        _compiled_finalize_lamport_tail_push(
            int(world),
            int(hidden),
            int(top_k_pad),
            int(col_offset),
            int(row_stride),
            one_shot,
            bool(use_pdl),
            dev_idx,
        )
    return True


def run_moe_finalize_fp32(
    y: torch.Tensor,
    e2p: torch.Tensor,
    w_f32: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Run FP32-weighted BF16 MoE finalize on the current stream (``out [M, hidden]`` BF16)."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_moe_finalize_fp32 requires cutlass CuTe-DSL runtime")
    rows, hidden = out.shape
    top_k_pad = w_f32.shape[1]
    if rows == 0:
        return
    if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
        raise ValueError(f"w_f32 must be contiguous float32, got {w_f32.dtype}")
    if e2p.dtype != torch.int32 or not e2p.is_contiguous():
        raise ValueError(f"e2p must be contiguous int32, got {e2p.dtype}")
    if y.dtype != torch.bfloat16 or not y.is_contiguous():
        raise ValueError(f"y must be contiguous bfloat16, got {y.dtype}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(f"out must be contiguous bfloat16, got {out.dtype}")
    if (
        e2p.data_ptr() % 16 != 0
        or w_f32.data_ptr() % 16 != 0
        or y.data_ptr() % 16 != 0
        or out.data_ptr() % 16 != 0
    ):
        raise ValueError("y, e2p, w_f32, and out base pointers must be 16-byte aligned")
    _compiled_finalize(int(hidden), int(top_k_pad))(
        Int32(rows),
        Int64(y.data_ptr()),
        Int64(e2p.data_ptr()),
        Int64(w_f32.data_ptr()),
        Int64(out.data_ptr()),
        cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream),
    )


def run_moe_finalize_fp32_lamport_tail_push(
    y: torch.Tensor,
    e2p: torch.Tensor,
    w_f32: torch.Tensor,
    workspace,
    one_shot: bool,
    *,
    col_offset: int = 5632,
    row_stride: int = 7168,
    use_pdl: bool = True,
) -> None:
    """Run SM103 fused ``MoeFinalizeFp32 + Ml5LamportTailPushKernel`` directly into Lamport."""
    if not _HAS_CUTEDSL:
        raise RuntimeError(
            "run_moe_finalize_fp32_lamport_tail_push requires cutlass CuTe-DSL runtime"
        )
    rows, top_k_pad = int(w_f32.shape[0]), int(w_f32.shape[1])
    hidden = int(y.shape[1])
    # Strict M == 0 safety: no-op without touching Lamport workspace or flags!
    if rows == 0:
        return
    if w_f32.dtype != torch.float32 or not w_f32.is_contiguous():
        raise ValueError(f"w_f32 must be contiguous float32, got {w_f32.dtype}")
    if e2p.dtype != torch.int32 or not e2p.is_contiguous():
        raise ValueError(f"e2p must be contiguous int32, got {e2p.dtype}")
    if y.dtype != torch.bfloat16 or not y.is_contiguous():
        raise ValueError(f"y must be contiguous bfloat16, got {y.dtype}")
    if e2p.data_ptr() % 16 != 0 or w_f32.data_ptr() % 16 != 0 or y.data_ptr() % 16 != 0:
        raise ValueError("y, e2p, and w_f32 base pointers must be 16-byte aligned")
    if col_offset < 0 or col_offset % 8 != 0 or hidden % 8 != 0 or col_offset + hidden > row_stride:
        raise ValueError(
            f"Invalid Lamport tail push slice: col_offset={col_offset}, hidden={hidden}, "
            f"row_stride={row_stride}"
        )
    world = int(workspace.world)
    rank = int(workspace.rank)
    need_bytes = (
        rows * world * row_stride * 2
        if one_shot
        else 2 * (((rows + world - 1) // world) * world * row_stride * 2)
    )
    if need_bytes > int(workspace.bytes_per_buffer):
        raise ValueError(
            f"Lamport workspace buffer ({workspace.bytes_per_buffer} B) < required ({need_bytes} B)"
        )
    dev_idx = (
        int(y.device.index)
        if y.device.index is not None
        else (int(torch.cuda.current_device()) if torch.cuda.is_available() else 0)
    )
    _compiled_finalize_lamport_tail_push(
        world,
        hidden,
        top_k_pad,
        int(col_offset),
        int(row_stride),
        bool(one_shot),
        bool(use_pdl),
        dev_idx,
    )(
        Int32(rows),
        Int64(y.data_ptr()),
        Int64(e2p.data_ptr()),
        Int64(w_f32.data_ptr()),
        Int64(workspace.peer_ptrs.data_ptr()),
        Int64(workspace.mc_base),
        Int64(workspace.flags.data_ptr()),
        Int32(rank),
        cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream),
    )


__all__ = [
    "moe_finalize_fp32_lamport_tail_push_ref",
    "moe_finalize_fp32_ref",
    "run_moe_finalize_fp32",
    "run_moe_finalize_fp32_lamport_tail_push",
    "tep_fused_moe_tail_push_enabled",
    "warmup_moe_finalize_lamport_tail_push",
]
if _HAS_CUTEDSL:
    __all__.extend(["MoeFinalizeFp32Kernel", "MoeFinalizeFp32LamportTailPushKernel"])
