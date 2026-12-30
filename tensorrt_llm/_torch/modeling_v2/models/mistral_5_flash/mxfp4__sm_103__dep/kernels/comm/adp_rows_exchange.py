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
"""SM103 DEP ADP vocab-parallel FP32 LM head exchange & argmax kernels (CuTe-DSL + Triton).

Implements the four SM103 kernels for Mistral 5 Flash (``hidden = 5632`` BF16,
``vocab = 262144`` FP32 logits) over MNNVL unicast peer mappings without any cross-family
imports:

1. :class:`Ml5AdpGatherKernel` (CuTe-DSL): All-gathers each rank's ``[rows_r, hidden]`` BF16
   hidden rows into every rank's gather region ``[W * padded, hidden]`` BF16 via 16-byte
   ``st.global.v4.b32`` stores to peer unicast pointers, publishing via ``fence.acq_rel.sys`` +
   monotonically increasing epoch flags.
2. :func:`_local_fp32_argmax_pack_kernel` / :func:`local_fp32_argmax_pack` (Triton + CPU/PyTorch
   reference): Computes per-row argmax over a rank's FP32 vocab shard ``[W * padded, V // W]``
   with exact ``torch.argmax`` tie-breaking (NaN beats every number; equal values go to the
   lowest global index) and packs ``(val_f32_bits, global_idx_i32, 0, 0)`` into 16 B/row
   ``[W * padded, 4]`` int32 for aligned 16-byte vector exchanges.
3. :class:`Ml5AdpArgmaxReturnKernel` (CuTe-DSL): All-to-all exchanges the 16 B/row shard
   argmax packets to each row's owner rank, waits on all ``W`` peers' epoch flags, and reduces
   across ``W`` peers in-kernel using exact ``torch.argmax`` semantics (NaN wins, else max FP32
   val, else lowest global index) writing ``draft_tokens [rows_r]`` int32 directly.
4. :class:`Ml5AdpFp32ReturnKernel` (CuTe-DSL): All-to-all exchanges raw FP32 shard logits
   (``col_bytes = (V // W) * 4``, no BF16 widen) into each owner's ``[rows_r, V]`` FP32 output.

Every ``@triton.jit`` kernel passes all constants as ``tl.constexpr`` parameters (Triton 3.9+
compliant). No ``@cute.struct`` is defined at class/module scope under
``from __future__ import annotations`` (cutlass 4.8.0 compliant).
"""

from __future__ import annotations

import functools
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cuda = None  # type: ignore[assignment]
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    llvm = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]

    def dsl_user_op(fn: Any) -> Any:  # type: ignore[misc]
        return fn

    _HAS_CUTEDSL = False


#: Largest ADP world size supported by the symmetric flag layout.
MAX_WORLD = 32
#: Workspace control words (uint32, hot words isolated onto separate 128-byte cache lines):
#: - EPOCH: monotonically increasing call epoch counter
#: - GCOUNT: gather CTA arrival counter
#: - RCOUNT: return CTA arrival counter
#: - GFLAGS[0..31]: per-sender gather completion epoch flags
#: - RFLAGS[0..31]: per-sender return completion epoch flags
EPOCH, GCOUNT, RCOUNT, GFLAGS, RFLAGS = 0, 32, 64, 128, 192
#: Bytes reserved at the start of the symmetric workspace for flags and counters.
FLAGS_BYTES = 4096
#: Default threads per CTA for gather/return CuTe-DSL kernels.
THREADS = 512
#: Packed argmax record size in bytes per (row, rank) — 16 bytes for aligned v4 stores/loads:
#: word 0 = FP32 value bit pattern, word 1 = global int32 vocab index, words 2..3 = 0 padding.
ARGMAX_PAIR_BYTES = 16
#: Number of int32 words per packed argmax record.
ARGMAX_PAIR_WORDS = 4
#: Sentinel index used for out-of-bounds lanes during Triton argmax reductions.
_INT32_MAX_VALUE = 2**31 - 1


# ---------------------------------------------------------------------------
# Self-contained inline PTX helpers (CuTe-DSL, zero cross-family imports)
# ---------------------------------------------------------------------------

if _HAS_CUTEDSL:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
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

    def _lv(v, *, loc=None, ip=None):
        return Int64(v).ir_value(loc=loc, ip=ip)

    def _iv(v, *, loc=None, ip=None):
        return Int32(v).ir_value(loc=loc, ip=ip)

    def _v4(text, addr, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            text,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def ld_v4(addr, *, loc=None, ip=None):
        """16-byte global load from local memory with no concurrent peer writer."""
        return _v4("ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def ld_cg_v4(addr, *, loc=None, ip=None):
        """16-byte global load bypassing L1 (data written by peers via unicast NVLink stores)."""
        return _v4("ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", addr, loc=loc, ip=ip)

    @dsl_user_op
    def st_v4(addr, w0, w1, w2, w3, *, loc=None, ip=None):
        """16-byte global store (local or unicast peer mapping)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_u32(addr, value, *, loc=None, ip=None):
        """4-byte global store of an int32/uint32 token id."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_nc_u64(addr, *, loc=None, ip=None):
        """Read-only 64-bit global load (peer base pointer table)."""
        return Int64(
            _asm(
                T.i64(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.u64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_relaxed_u32(addr, *, loc=None, ip=None):
        """GPU-scope relaxed 32-bit global load (local epoch counter)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.relaxed.gpu.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_acquire_sys_u32(addr, *, loc=None, ip=None):
        """System-scope acquire 32-bit global load (polling peer completion flags)."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.acquire.sys.global.u32 $0, [$1];",
                "=r,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_relaxed_u32(addr, value, *, loc=None, ip=None):
        """System-scope relaxed 32-bit global store (publishing epoch flags)."""
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.relaxed.sys.global.u32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_acq_rel_gpu(addr, value, *, loc=None, ip=None):
        """GPU-scope acq_rel atomic add for CTA grid arrival synchronization."""
        return Int32(
            _asm(
                T.i32(),
                [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
                "=r,l,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fence_acq_rel_sys(*, loc=None, ip=None):
        """System-scope acquire-release fence ordering peer stores before flag publication."""
        _asm(None, [], "fence.acq_rel.sys;", "", loc=loc, ip=ip)

    @dsl_user_op
    def select_argmax_pair(best_val_bits, best_idx, cand_val_bits, cand_idx, *, loc=None, ip=None):
        """Compare ``(best_val_bits, best_idx)`` vs ``(cand_val_bits, cand_idx)`` in exact
        ``torch.argmax`` order (NaN beats any finite/inf number; among NaNs or equal values,
        the strictly lower signed int32 ``idx`` wins).

        Inputs and outputs are raw 32-bit integer registers: ``val_bits`` holds the IEEE-754
        FP32 bit pattern, ``idx`` holds the global int32 vocab index.
        """
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.i32()]),
            [
                _iv(best_val_bits, loc=loc, ip=ip),
                _iv(best_idx, loc=loc, ip=ip),
                _iv(cand_val_bits, loc=loc, ip=ip),
                _iv(cand_idx, loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .f32 fb, fc;\n"
            ".reg .pred nan_b, nan_c, lt_idx, gt_val, eq_val, take_c, t1, t2;\n"
            "mov.b32 fb, $2;\n"
            "mov.b32 fc, $4;\n"
            "setp.nan.f32 nan_b, fb, fb;\n"
            "setp.nan.f32 nan_c, fc, fc;\n"
            "setp.lt.s32 lt_idx, $5, $3;\n"
            "setp.gt.f32 gt_val, fc, fb;\n"
            "setp.eq.f32 eq_val, fc, fb;\n"
            # If cand is NaN: take cand iff (!nan_b) || (cand_idx < best_idx).
            "not.pred t1, nan_b;\n"
            "or.pred t1, t1, lt_idx;\n"
            "and.pred t1, nan_c, t1;\n"
            # If neither is NaN: take cand iff (fc > fb) || (fc == fb && cand_idx < best_idx).
            "and.pred t2, eq_val, lt_idx;\n"
            "or.pred t2, gt_val, t2;\n"
            "not.pred take_c, nan_b;\n"
            "and.pred t2, t2, take_c;\n"
            "not.pred take_c, nan_c;\n"
            "and.pred t2, t2, take_c;\n"
            "or.pred take_c, t1, t2;\n"
            "selp.b32 $0, $4, $2, take_c;\n"
            "selp.b32 $1, $5, $3, take_c;\n"
            "}",
            "=&r,=&r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _publish(
        base: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int32,
        nblk: Int32,
        tid: Int32,
        sitem: cute.Tensor,
        count_word: cutlass.Constexpr,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Count CTA arrival; every CTA fences peer stores at system scope before GPU arrival,
        and the last CTA writes ``flag_word + rank = epoch`` on every peer and resets ``count_word``."""
        fence_acq_rel_sys()
        cute.arch.barrier()
        if tid == 0:
            sitem[0] = atom_add_acq_rel_gpu(base + Int64(count_word * 4), Int32(1))
        cute.arch.barrier()
        ticket = sitem[0]
        if ticket == nblk - 1:
            if tid < world:
                fence_acq_rel_sys()
                peer = ld_nc_u64(peers + Int64(tid) * 8)
                st_relaxed_u32(peer + Int64(flag_word * 4) + Int64(rank) * 4, epoch)
            if tid == 0:
                st_relaxed_u32(base + Int64(count_word * 4), Int32(0))
        return ticket

    @cute.jit
    def _wait(
        base: Int64,
        epoch: Int32,
        tid: Int32,
        flag_word: cutlass.Constexpr,
        world: cutlass.Constexpr,
    ):
        """Threads ``0..world-1`` spin until every peer's flag reaches ``epoch``, then CTA-sync."""
        if tid < world:
            addr = base + Int64(flag_word * 4) + Int64(tid) * 4
            got = ld_acquire_sys_u32(addr)
            while got - epoch < 0:
                got = ld_acquire_sys_u32(addr)
        cute.arch.barrier()

    class Ml5AdpGatherKernel:
        """All-gather of ``[rows_r, row_bytes]`` BF16 hidden rows into every peer's gather region
        ``[W * R, row_bytes]`` over MNNVL unicast pointers.

        For ML5 (``hidden = 5632`` BF16), ``row_bytes = 11264 = 704 * 16``.
        """

        def __init__(self, world: int, row_bytes: int, threads: int = THREADS):
            if not 2 <= world <= MAX_WORLD or row_bytes <= 0 or row_bytes % 16 != 0:
                raise ValueError(
                    f"Ml5AdpGatherKernel: unsupported world={world}, row_bytes={row_bytes}"
                )
            self.W = int(world)
            self.RB = int(row_bytes)
            self.V = int(row_bytes // 16)
            self.threads = int(threads)

        @cute.jit
        def __call__(
            self,
            src: Int64,
            peers: Int64,
            base: Int64,
            goff: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(src, peers, base, goff, rows, R, rank).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            src: Int64,
            peers: Int64,
            base: Int64,
            goff: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            sitem = cutlass.utils.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )
            epoch = ld_relaxed_u32(base + Int64(EPOCH * 4)) + 1
            dst = goff + Int64(rank) * Int64(R) * self.RB
            for i in cutlass.range(
                bidx * self.threads + tid, rows * self.V, nblk * self.threads, unroll=1
            ):
                w = ld_v4(src + Int64(i) * 16)
                # Rotate destinations so ranks start pushing to distinct peers first.
                for k in cutlass.range_constexpr(W):
                    peer = ld_nc_u64(peers + Int64((rank + 1 + k) % W) * 8)
                    st_v4(peer + dst + Int64(i) * 16, w[0], w[1], w[2], w[3])
            ticket = _publish(base, peers, rank, epoch, nblk, tid, sitem, GCOUNT, GFLAGS, W)
            if ticket == nblk - 1:
                _wait(base, epoch, tid, GFLAGS, W)
                if tid == 0:
                    st_relaxed_u32(base + Int64(EPOCH * 4), epoch)

    class Ml5AdpArgmaxReturnKernel:
        """All-to-all return of 16B/row packed shard argmax pairs + in-kernel cross-rank reduction
        producing ``draft_tokens [rows_r]`` int32 directly.

        Input ``local`` layout: ``[W * R, 4]`` int32 (16 bytes/row), where row ``j * R + r`` holds
        this rank's shard best ``(val_f32_bits, global_idx_i32, 0, 0)`` for owner rank ``j``'s row
        ``r``.

        Return region layout on owner rank ``j``: ``[R, W, 16B]`` (stride ``W * 16`` bytes/row).
        After waiting on all ``W`` peers' ``RFLAGS``, each thread ``r < rows`` reads all ``W``
        peer packets from ``base + roff + r * (W * 16)``, reduces with :func:`select_argmax_pair`
        (exact ``torch.argmax`` tie-break: NaN wins, else max FP32 value, else lowest global index),
        and writes ``out[r] = best_idx`` (int32).
        """

        def __init__(self, world: int, threads: int = THREADS):
            if not 2 <= world <= MAX_WORLD:
                raise ValueError(f"Ml5AdpArgmaxReturnKernel: unsupported world={world}")
            self.W = int(world)
            self.threads = int(threads)

        @cute.jit
        def __call__(
            self,
            local: Int64,
            peers: Int64,
            base: Int64,
            roff: Int64,
            out: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(local, peers, base, roff, out, rows, R, rank).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            local: Int64,
            peers: Int64,
            base: Int64,
            roff: Int64,
            out: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
        ):
            W = self.W
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            sitem = cutlass.utils.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )
            epoch = ld_relaxed_u32(base + Int64(EPOCH * 4)) + 1
            gtid = bidx * self.threads + tid
            nthreads = nblk * self.threads

            # Phase 1: push each (owner j, row r) 16-byte argmax record to peer j's return region.
            for i in cutlass.range(gtid, W * R, nthreads, unroll=1):
                jj = i // R
                r = i - jj * R
                j = (rank + 1 + jj) % W
                w = ld_v4(local + (Int64(j) * Int64(R) + Int64(r)) * 16)
                peer = ld_nc_u64(peers + Int64(j) * 8)
                st_v4(
                    peer + roff + (Int64(r) * W + Int64(rank)) * 16,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                )

            ticket = _publish(base, peers, rank, epoch, nblk, tid, sitem, RCOUNT, RFLAGS, W)
            _wait(base, epoch, tid, RFLAGS, W)

            # Phase 2: reduce across W shards for this rank's rows_r rows and write int32 token ids.
            region = base + roff
            for r in cutlass.range(gtid, rows, nthreads, unroll=1):
                row_ptr = region + Int64(r) * (W * 16)
                p0 = ld_cg_v4(row_ptr)
                best_val = p0[0]
                best_idx = p0[1]
                for p in cutlass.range_constexpr(1, W):
                    pk = ld_cg_v4(row_ptr + Int64(p) * 16)
                    best_val, best_idx = select_argmax_pair(best_val, best_idx, pk[0], pk[1])
                st_global_u32(out + Int64(r) * 4, best_idx)

            if ticket == nblk - 1:
                if tid == 0:
                    st_relaxed_u32(base + Int64(EPOCH * 4), epoch)

    class Ml5AdpFp32ReturnKernel:
        """All-to-all return of raw FP32 shard logits ``[W * R, V // W]`` (``col_bytes = (V // W) * 4``)
        into each owner rank's ``[rows_r, V]`` FP32 output tensor with zero BF16 widening."""

        def __init__(self, world: int, col_bytes: int, threads: int = THREADS):
            if not 2 <= world <= MAX_WORLD or col_bytes <= 0 or col_bytes % 16 != 0:
                raise ValueError(
                    f"Ml5AdpFp32ReturnKernel: unsupported world={world}, col_bytes={col_bytes}"
                )
            self.W = int(world)
            self.CB = int(col_bytes)
            self.CV = int(col_bytes // 16)
            self.threads = int(threads)

        @cute.jit
        def __call__(
            self,
            local: Int64,
            peers: Int64,
            base: Int64,
            roff: Int64,
            out: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
            ctas: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(local, peers, base, roff, out, rows, R, rank).launch(
                grid=(ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=128,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            local: Int64,
            peers: Int64,
            base: Int64,
            roff: Int64,
            out: Int64,
            rows: Int32,
            R: Int32,
            rank: Int32,
        ):
            W, CB, CV = self.W, self.CB, self.CV
            tid, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            nblk, _, _ = cute.arch.grid_dim()
            sitem = cutlass.utils.SmemAllocator().allocate_tensor(
                Int32, cute.make_layout((1,)), byte_alignment=16
            )
            epoch = ld_relaxed_u32(base + Int64(EPOCH * 4)) + 1
            gtid = bidx * self.threads + tid
            nthreads = nblk * self.threads
            per_owner = R * CV

            # Phase 1: push each owner's FP32 vocab shard directly into peer's return region.
            for i in cutlass.range(gtid, W * per_owner, nthreads, unroll=1):
                jj = i // per_owner
                rem = i - jj * per_owner
                r = rem // CV
                v = rem - r * CV
                j = (rank + 1 + jj) % W
                w = ld_v4(local + (Int64(j) * Int64(R) + Int64(r)) * CB + Int64(v) * 16)
                peer = ld_nc_u64(peers + Int64(j) * 8)
                st_v4(
                    peer + roff + Int64(r) * (W * CB) + Int64(rank) * CB + Int64(v) * 16,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                )

            ticket = _publish(base, peers, rank, epoch, nblk, tid, sitem, RCOUNT, RFLAGS, W)
            _wait(base, epoch, tid, RFLAGS, W)

            # Phase 2: copy this rank's rows_r raw FP32 rows from the return region into out.
            # (Copying out frees the workspace return region for the next exchange call.)
            region = base + roff
            for i in cutlass.range(gtid, rows * (W * CV), nthreads, unroll=1):
                w = ld_cg_v4(region + Int64(i) * 16)
                st_v4(out + Int64(i) * 16, w[0], w[1], w[2], w[3])

            if ticket == nblk - 1:
                if tid == 0:
                    st_relaxed_u32(base + Int64(EPOCH * 4), epoch)

    Ml5AdpGatherKernel.kernel.set_name_prefix(
        Ml5AdpGatherKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    Ml5AdpArgmaxReturnKernel.kernel.set_name_prefix(
        Ml5AdpArgmaxReturnKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    Ml5AdpFp32ReturnKernel.kernel.set_name_prefix(
        Ml5AdpFp32ReturnKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )


def _current_cu_stream() -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable in this environment.")
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


@functools.cache
def compiled_gather(world: int, row_bytes: int, threads: int = THREADS) -> Any:
    """Compile and cache :class:`Ml5AdpGatherKernel` once per ``(world, row_bytes, threads)``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable in this environment.")
    a = Int64(1 << 20)
    return cute.compile(
        Ml5AdpGatherKernel(world, row_bytes, threads),
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(1),
        Int32(0),
        Int32(1),
        _current_cu_stream(),
    )


@functools.cache
def compiled_argmax_return(world: int, threads: int = THREADS) -> Any:
    """Compile and cache :class:`Ml5AdpArgmaxReturnKernel` once per ``(world, threads)``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable in this environment.")
    a = Int64(1 << 20)
    return cute.compile(
        Ml5AdpArgmaxReturnKernel(world, threads),
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(1),
        Int32(0),
        Int32(1),
        _current_cu_stream(),
    )


@functools.cache
def compiled_fp32_return(world: int, col_bytes: int, threads: int = THREADS) -> Any:
    """Compile and cache :class:`Ml5AdpFp32ReturnKernel` once per ``(world, col_bytes, threads)``."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is unavailable in this environment.")
    a = Int64(1 << 20)
    return cute.compile(
        Ml5AdpFp32ReturnKernel(world, col_bytes, threads),
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(1),
        Int32(0),
        Int32(1),
        _current_cu_stream(),
    )


# ---------------------------------------------------------------------------
# Local FP32 row-wise argmax -> 16B/row packed (val_f32_bits, global_idx_i32, 0, 0)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _ml5_argmax_combine(val_a, idx_a, val_b, idx_b):
        """Exact ``torch.argmax`` reduction combine: NaN wins over any number; equal values
        (including two NaNs) break ties in favor of the strictly lower global index."""
        nan_a = val_a != val_a
        nan_b = val_b != val_b
        take_a = tl.where(
            nan_a,
            (~nan_b) | (idx_a < idx_b),
            (~nan_b) & ((val_a > val_b) | ((val_a == val_b) & (idx_a < idx_b))),
        )
        return tl.where(take_a, val_a, val_b), tl.where(take_a, idx_a, idx_b)

    @triton.jit
    def _local_fp32_argmax_pack_kernel(
        logits_ptr,
        stride_row,
        n_cols,
        col_base,
        out_ptr,
        stride_out,
        BLOCK_V: tl.constexpr,
        INT32_MAX_C: tl.constexpr = 2147483647,
    ):
        """1-CTA-per-row FP32 argmax packing ``(val_f32_bits, global_idx_i32, 0, 0)`` (16 B/row).

        All constants are passed as ``tl.constexpr`` parameters (zero module-global references for
        Triton 3.9+ strict compilation).
        """
        row = tl.program_id(0).to(tl.int64)
        x_row = logits_ptr + row * stride_row
        offs = tl.arange(0, BLOCK_V)

        best_val = tl.full([BLOCK_V], float("-inf"), tl.float32)
        best_idx = tl.full([BLOCK_V], INT32_MAX_C, tl.int32)

        for start in range(0, n_cols, BLOCK_V):
            cols = start + offs
            mask = cols < n_cols
            vals = tl.load(x_row + cols, mask=mask, other=float("-inf")).to(tl.float32)
            idx = tl.where(mask, cols.to(tl.int32), INT32_MAX_C)
            best_val, best_idx = _ml5_argmax_combine(best_val, best_idx, vals, idx)

        val, local_idx = tl.reduce((best_val, best_idx), 0, _ml5_argmax_combine)
        global_idx = tl.where(local_idx == INT32_MAX_C, INT32_MAX_C, col_base + local_idx)
        val_bits = val.to(tl.int32, bitcast=True)

        dst = out_ptr + row * stride_out
        tl.store(dst + 0, val_bits)
        tl.store(dst + 1, global_idx.to(tl.int32))
        tl.store(dst + 2, tl.zeros([], tl.int32))
        tl.store(dst + 3, tl.zeros([], tl.int32))

    @triton.jit
    def _unpack_u64_keys_to_argmax_pairs_kernel(
        keys_ptr,
        out_ptr,
        stride_out,
        n_rows,
        BLOCK: tl.constexpr,
        INT32_MAX_C: tl.constexpr = 2147483647,
        NEG_INF_BITS_C: tl.constexpr = -8388608,
        QNAN_BITS_C: tl.constexpr = 2143289344,
    ):
        """Decode unsigned ordered keys from ``argmax_epilogue`` (``mxfp8_head_argmax_keys`` /
        ``bf16_head_argmax_keys``) into 16 B/row ``(val_f32_bits, global_idx_i32, 0, 0)`` records
        for :class:`Ml5AdpArgmaxReturnKernel` and zero ``keys_ptr`` in place.

        All constants are passed as ``tl.constexpr`` parameters (zero module-global reads for
        Triton 3.9+ compliance).
        """
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = rows < n_rows
        key = tl.load(keys_ptr + rows, mask=mask, other=0)
        tl.store(keys_ptr + rows, tl.zeros([BLOCK], tl.int64), mask=mask)
        hi = ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)
        lo = (key & 0xFFFFFFFF).to(tl.uint32)
        is_empty = key == 0
        is_nan = hi == 0xFFFFFFFF
        is_pos = (hi & 0x80000000) != 0
        val_bits_u32 = tl.where(
            is_nan,
            tl.full([BLOCK], QNAN_BITS_C, tl.uint32),
            tl.where(is_pos, hi & 0x7FFFFFFF, (~hi) & 0xFFFFFFFF),
        )
        val_bits = tl.where(
            is_empty,
            tl.full([BLOCK], NEG_INF_BITS_C, tl.int32),
            val_bits_u32.to(tl.int32, bitcast=True),
        )
        global_idx = tl.where(
            is_empty,
            tl.full([BLOCK], INT32_MAX_C, tl.int32),
            ((~lo) & 0xFFFFFFFF).to(tl.int32, bitcast=True),
        )
        base = out_ptr + rows.to(tl.int64) * stride_out
        zero = tl.zeros([BLOCK], tl.int32)
        tl.store(base + 0, val_bits, mask=mask)
        tl.store(base + 1, global_idx, mask=mask)
        tl.store(base + 2, zero, mask=mask)
        tl.store(base + 3, zero, mask=mask)

    @triton.jit
    def _unpack_s64_keys_to_argmax_pairs_kernel(
        keys_ptr,
        out_ptr,
        stride_out,
        n_rows,
        BLOCK: tl.constexpr,
        INT32_MAX_C: tl.constexpr = 2147483647,
        NEG_INF_BITS_C: tl.constexpr = -8388608,
        QNAN_BITS_C: tl.constexpr = 2143289344,
    ):
        """Decode signed ordered keys from ``mxfp8_head_gemv(argmax=True)`` into 16 B/row
        ``(val_f32_bits, global_idx_i32, 0, 0)`` records for :class:`Ml5AdpArgmaxReturnKernel`
        and reset ``keys_ptr`` to ``INT64_MIN`` in place.

        All constants are passed as ``tl.constexpr`` parameters (zero module-global reads for
        Triton 3.9+ compliance).
        """
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = rows < n_rows
        int64_min = tl.full([BLOCK], 1, tl.int64) << 63
        key = tl.load(keys_ptr + rows, mask=mask, other=int64_min)
        tl.store(keys_ptr + rows, int64_min, mask=mask)
        is_empty = key == int64_min
        hi_s = (key >> 32).to(tl.int32)
        lo_u = (key & 0xFFFFFFFF).to(tl.uint32)
        # Signed orderable key: +v -> bits (>=0), -v -> bits ^ 0x7FFFFFFF (<0).
        # Reverse is self-inverse: bits = hi_s if hi_s >= 0 else hi_s ^ 0x7FFFFFFF.
        raw_bits = tl.where(hi_s >= 0, hi_s, hi_s ^ 0x7FFFFFFF)
        is_nan = (raw_bits & 0x7FFFFFFF) > 0x7F800000
        val_bits = tl.where(
            is_empty,
            tl.full([BLOCK], NEG_INF_BITS_C, tl.int32),
            tl.where(is_nan, tl.full([BLOCK], QNAN_BITS_C, tl.int32), raw_bits),
        )
        global_idx = tl.where(
            is_empty,
            tl.full([BLOCK], INT32_MAX_C, tl.int32),
            ((~lo_u) & 0xFFFFFFFF).to(tl.int32, bitcast=True),
        )
        base = out_ptr + rows.to(tl.int64) * stride_out
        zero = tl.zeros([BLOCK], tl.int32)
        tl.store(base + 0, val_bits, mask=mask)
        tl.store(base + 1, global_idx, mask=mask)
        tl.store(base + 2, zero, mask=mask)
        tl.store(base + 3, zero, mask=mask)


def unpack_u64_keys_to_argmax_pairs_ref(
    keys: torch.Tensor,
    rows: int | None = None,
    *,
    reset_keys: bool = True,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference decoding ``argmax_epilogue`` unsigned int64 keys into
    16 B/row ``[rows, 4]`` int32 records ``(val_f32_bits, global_idx_i32, 0, 0)``."""
    n = int(keys.numel()) if rows is None else int(rows)
    out = torch.zeros((n, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=keys.device)
    if n == 0:
        return out
    k = keys[:n]
    hi = ((k >> 32) & 0xFFFFFFFF).to(torch.int64)
    lo = (k & 0xFFFFFFFF).to(torch.int64)
    is_empty = k == 0
    is_nan = hi == 0xFFFFFFFF
    is_pos = (hi & 0x80000000) != 0
    val_u32 = torch.where(
        is_nan,
        torch.full_like(hi, 0x7FC00000),
        torch.where(is_pos, hi & 0x7FFFFFFF, (~hi) & 0xFFFFFFFF),
    )
    neg_inf_bits = int(torch.tensor(float("-inf"), dtype=torch.float32).view(torch.int32).item())
    val_i32 = (
        torch.where(
            is_empty,
            torch.full_like(val_u32, neg_inf_bits),
            val_u32,
        )
        .to(torch.uint32)
        .view(torch.int32)
    )
    idx_u32 = (~lo) & 0xFFFFFFFF
    idx_i32 = (
        torch.where(
            is_empty,
            torch.full_like(idx_u32, _INT32_MAX_VALUE),
            idx_u32,
        )
        .to(torch.uint32)
        .view(torch.int32)
    )
    out[:, 0] = val_i32
    out[:, 1] = idx_i32
    if reset_keys:
        k.zero_()
    return out


def unpack_s64_keys_to_argmax_pairs_ref(
    keys: torch.Tensor,
    rows: int | None = None,
    *,
    reset_keys: bool = True,
) -> torch.Tensor:
    """Exact CPU/PyTorch reference decoding ``mxfp8_head_gemv(argmax=True)`` signed int64 keys
    into 16 B/row ``[rows, 4]`` int32 records ``(val_f32_bits, global_idx_i32, 0, 0)``."""
    n = int(keys.numel()) if rows is None else int(rows)
    out = torch.zeros((n, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=keys.device)
    if n == 0:
        return out
    int64_min = -(1 << 63)
    k = keys[:n]
    is_empty = k == int64_min
    hi_s = (k >> 32).to(torch.int32)
    lo_u = (k & 0xFFFFFFFF).to(torch.int64)
    raw_bits = torch.where(hi_s >= 0, hi_s, hi_s ^ 0x7FFFFFFF)
    is_nan = (raw_bits & 0x7FFFFFFF) > 0x7F800000
    neg_inf_bits = int(torch.tensor(float("-inf"), dtype=torch.float32).view(torch.int32).item())
    val_i32 = torch.where(
        is_empty,
        torch.full_like(raw_bits, neg_inf_bits),
        torch.where(is_nan, torch.full_like(raw_bits, 0x7FC00000), raw_bits),
    )
    idx_u32 = (~lo_u) & 0xFFFFFFFF
    idx_i32 = (
        torch.where(
            is_empty,
            torch.full_like(idx_u32, _INT32_MAX_VALUE),
            idx_u32,
        )
        .to(torch.uint32)
        .view(torch.int32)
    )
    out[:, 0] = val_i32
    out[:, 1] = idx_i32
    if reset_keys:
        k.fill_(int64_min)
    return out


def unpack_u64_keys_to_argmax_pairs(
    keys: torch.Tensor,
    rows: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack ``argmax_epilogue`` unsigned keys ``keys[:rows]`` into ``[rows, 4]`` int32 pairs
    and zero ``keys[:rows]`` in place."""
    if out is None:
        out = torch.empty((rows, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=keys.device)
    else:
        if out.shape != (rows, ARGMAX_PAIR_WORDS) or out.dtype != torch.int32:
            raise ValueError(
                f"out must be int32 [{rows}, {ARGMAX_PAIR_WORDS}], got {out.dtype} {tuple(out.shape)}"
            )
    if rows == 0:
        return out
    if (
        _HAS_TRITON
        and keys.is_cuda
        and out.is_cuda
        and keys.is_contiguous()
        and out.is_contiguous()
    ):
        block = 256
        _unpack_u64_keys_to_argmax_pairs_kernel[(triton.cdiv(rows, block),)](
            keys,
            out,
            out.stride(0),
            rows,
            BLOCK=block,
        )
        return out
    ref = unpack_u64_keys_to_argmax_pairs_ref(keys, rows, reset_keys=True)
    out.copy_(ref)
    return out


def unpack_s64_keys_to_argmax_pairs(
    keys: torch.Tensor,
    rows: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack ``mxfp8_head_gemv`` signed keys ``keys[:rows]`` into ``[rows, 4]`` int32 pairs
    and re-arm ``keys[:rows]`` to ``INT64_MIN`` in place."""
    if out is None:
        out = torch.empty((rows, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=keys.device)
    else:
        if out.shape != (rows, ARGMAX_PAIR_WORDS) or out.dtype != torch.int32:
            raise ValueError(
                f"out must be int32 [{rows}, {ARGMAX_PAIR_WORDS}], got {out.dtype} {tuple(out.shape)}"
            )
    if rows == 0:
        return out
    if (
        _HAS_TRITON
        and keys.is_cuda
        and out.is_cuda
        and keys.is_contiguous()
        and out.is_contiguous()
    ):
        block = 256
        _unpack_s64_keys_to_argmax_pairs_kernel[(triton.cdiv(rows, block),)](
            keys,
            out,
            out.stride(0),
            rows,
            BLOCK=block,
        )
        return out
    ref = unpack_s64_keys_to_argmax_pairs_ref(keys, rows, reset_keys=True)
    out.copy_(ref)
    return out


def local_fp32_argmax_pack_ref(
    logits: torch.Tensor,
    col_base: int,
) -> torch.Tensor:
    """Exact PyTorch reference for :func:`local_fp32_argmax_pack` (CPU & CUDA).

    Returns ``[M, 4]`` contiguous ``torch.int32`` (16 bytes/row) where:
    - col 0 holds the FP32 bit pattern of the winning value (reinterpreted as int32)
    - col 1 holds the global int32 vocab index ``col_base + local_idx``
    - cols 2..3 are zero padding for 16-byte vector alignment.

    Matches ``torch.argmax`` semantics exactly: NaN beats any finite/inf number, and ties
    (including multiple NaNs) go to the lowest global column index.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [M, shard], got shape {tuple(logits.shape)}")
    rows, n_cols = logits.shape
    out = torch.zeros((rows, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=logits.device)
    if rows == 0:
        return out
    if n_cols == 0:
        out[:, 0] = torch.tensor(float("-inf"), dtype=torch.float32, device=logits.device).view(
            torch.int32
        )
        out[:, 1] = _INT32_MAX_VALUE
        return out

    x = logits.float()
    # torch.argmax returns the lowest index of the first NaN if any NaN exists in the row,
    # otherwise the lowest index achieving the row maximum.
    local_idx = torch.argmax(x, dim=-1)
    best_val = x.gather(-1, local_idx.unsqueeze(-1)).squeeze(-1).contiguous()
    out[:, 0] = best_val.view(torch.int32)
    out[:, 1] = local_idx.to(torch.int32) + int(col_base)
    return out


def reduce_packed_argmax_pairs_ref(
    packed: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch reference for the cross-rank reduction inside :class:`Ml5AdpArgmaxReturnKernel`.

    Args:
        packed: ``[rows, W, 4]`` int32 where ``packed[r, p, 0]`` is the FP32 bit pattern and
            ``packed[r, p, 1]`` is the global int32 vocab index from shard ``p``.

    Returns:
        ``[rows]`` int32 winning global token IDs with exact ``torch.argmax`` tie-breaking:
        NaN wins over any number; equal values (or multiple NaNs) go to the lowest global index.
    """
    if packed.ndim != 3 or packed.shape[2] != ARGMAX_PAIR_WORDS:
        raise ValueError(
            f"Expected packed [rows, W, {ARGMAX_PAIR_WORDS}] int32, got {tuple(packed.shape)}"
        )
    rows, world, _ = packed.shape
    if rows == 0:
        return torch.empty((0,), dtype=torch.int32, device=packed.device)
    if world <= 0:
        raise ValueError(f"Expected world >= 1, got {world}")

    vals = packed[:, :, 0].contiguous().view(torch.float32)
    idxs = packed[:, :, 1].to(torch.int32)

    best_val = vals[:, 0].clone()
    best_idx = idxs[:, 0].clone()
    for p in range(1, world):
        cand_val = vals[:, p]
        cand_idx = idxs[:, p]
        nan_best = torch.isnan(best_val)
        nan_cand = torch.isnan(cand_val)
        lt_idx = cand_idx < best_idx
        take_cand = torch.where(
            nan_cand,
            (~nan_best) | lt_idx,
            (~nan_best) & ((cand_val > best_val) | ((cand_val == best_val) & lt_idx)),
        )
        best_val = torch.where(take_cand, cand_val, best_val)
        best_idx = torch.where(take_cand, cand_idx, best_idx)
    return best_idx.to(torch.int32)


def local_fp32_argmax_pack(
    logits: torch.Tensor,
    col_base: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute row-wise FP32 argmax over ``logits [M, shard]`` into 16 B/row ``[M, 4]`` int32.

    Uses :func:`_local_fp32_argmax_pack_kernel` (1 launch, exact ``torch.argmax`` tie-break) on
    CUDA when Triton is available; falls back to :func:`local_fp32_argmax_pack_ref` on CPU or when
    Triton is unavailable.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [M, shard], got shape {tuple(logits.shape)}")
    rows, n_cols = logits.shape
    if out is None:
        out = torch.empty((rows, ARGMAX_PAIR_WORDS), dtype=torch.int32, device=logits.device)
    else:
        if out.shape != (rows, ARGMAX_PAIR_WORDS) or out.dtype != torch.int32:
            raise ValueError(
                f"out must be int32 [{rows}, {ARGMAX_PAIR_WORDS}], got {out.dtype} {tuple(out.shape)}"
            )
    if rows == 0:
        return out
    if (
        _HAS_TRITON
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.stride(-1) == 1
        and n_cols > 0
    ):
        block_v = 2048 if n_cols >= 2048 else max(64, triton.next_power_of_2(n_cols))
        num_warps = 8 if block_v >= 2048 else (4 if block_v >= 256 else 2)
        _local_fp32_argmax_pack_kernel[(rows,)](
            logits,
            logits.stride(0),
            n_cols,
            int(col_base),
            out,
            out.stride(0),
            BLOCK_V=block_v,
            INT32_MAX_C=_INT32_MAX_VALUE,
            num_warps=num_warps,
        )
        return out

    ref = local_fp32_argmax_pack_ref(logits, col_base)
    out.copy_(ref)
    return out


__all__ = [
    "ARGMAX_PAIR_BYTES",
    "ARGMAX_PAIR_WORDS",
    "EPOCH",
    "FLAGS_BYTES",
    "GCOUNT",
    "GFLAGS",
    "MAX_WORLD",
    "RCOUNT",
    "RFLAGS",
    "THREADS",
    "compiled_argmax_return",
    "compiled_fp32_return",
    "compiled_gather",
    "local_fp32_argmax_pack",
    "local_fp32_argmax_pack_ref",
    "reduce_packed_argmax_pairs_ref",
    "unpack_s64_keys_to_argmax_pairs",
    "unpack_s64_keys_to_argmax_pairs_ref",
    "unpack_u64_keys_to_argmax_pairs",
    "unpack_u64_keys_to_argmax_pairs_ref",
]
if _HAS_CUTEDSL:
    __all__.extend(
        [
            "Ml5AdpArgmaxReturnKernel",
            "Ml5AdpFp32ReturnKernel",
            "Ml5AdpGatherKernel",
            "select_argmax_pair",
        ]
    )
if _HAS_TRITON:
    __all__.extend(
        [
            "_local_fp32_argmax_pack_kernel",
            "_ml5_argmax_combine",
            "_unpack_s64_keys_to_argmax_pairs_kernel",
            "_unpack_u64_keys_to_argmax_pairs_kernel",
        ]
    )
