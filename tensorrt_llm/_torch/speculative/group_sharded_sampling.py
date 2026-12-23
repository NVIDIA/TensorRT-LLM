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
"""Target verify tokens of attention-DP ranks from an LM head sharded over a node-local group of G ranks.

Attention DP replicates the LM head, so for a few hundred verify rows every rank streams the whole BF16
vocabulary. Here each member of a group multiplies the rows of all G members by its 1/G of the vocabulary
(the same logit bits as the replicated head) and the members sample from their slices, exchanging a few words
per row instead of logits:

- ``gather``: every rank copies its rows and their sampling parameters into every member's buffer (SM stores to
  peer memory), raises its counter at each member and waits for all members' counters.
- ``sample``: per row and slice chunk, the argmax (greedy rows) or the max and the sum of ``exp(x / T - max)``
  (temperature rows); the last chunk of a row sends the slice's entry to every member. Every member then reads
  all slices' entries of every row. A greedy row's owner takes the argmax over slices (``torch.argmax`` order,
  the replicated argmax). A temperature row draws ``u`` from the row's Philox seed and offset; every member
  picks the same slice by its share of the softmax mass, and that slice finds the token by inverse CDF over its
  chunk sums and logits, and stores it at the row's owner. That is an exact draw from ``softmax(logits / T)``.

Entries carry the call count as a tag in their upper 32 bits, so no buffer is cleared. Buffers are reused from
call to call: a rank releases its earlier calls when it starts the next one (its kernels for them have finished
by then), and a call's pushes wait until every member has released the previous call.
"""

from __future__ import annotations

import functools
import os
from typing import List, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..distributed.peer_buffers import PeerBuffers, PeerTransport
from ..flashinfer_utils import get_env_enable_pdl
from ..pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD
from .sharded_sampling import prefer_argmax

# Keep the established multi-CTA path unless the deployment opts in.
_GSS_1CTA = os.environ.get("TRTLLM_QWEN4_EXP_GSS_1CTA", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_GSS_CUTE_GATHER = os.environ.get("TRTLLM_QWEN4_EXP_GSS_CUTE_GATHER", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_GSS_FUSED_GUMBEL = os.environ.get("TRTLLM_QWEN4_EXP_GSS_FUSED_GUMBEL", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

_CUTE_GATHER_CACHE: dict = {}
_CUTE_GATHER_OK = False
try:
    from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE as _GSS_CUTE_AVAIL

    if _GSS_CUTE_AVAIL:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cutlass_dsl import T, dsl_user_op

        @dsl_user_op
        def _gss_ld_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
            return Int32(
                llvm.inline_asm(
                    T.i32(),
                    [addr.ir_value(loc=loc, ip=ip)],
                    "ld.global.b32 $0, [$1];",
                    "=r,l",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _gss_ld_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
            return Int64(
                llvm.inline_asm(
                    T.i64(),
                    [addr.ir_value(loc=loc, ip=ip)],
                    "ld.global.b64 $0, [$1];",
                    "=l,l",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _gss_ld_u32_zext_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
            return Int64(
                llvm.inline_asm(
                    T.i64(),
                    [addr.ir_value(loc=loc, ip=ip)],
                    "{ .reg .u32 t; ld.global.u32 t, [$1]; cvt.u64.u32 $0, t; }",
                    "=l,l",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _gss_ld_v4(addr: Int64, *, loc=None, ip=None):
            st = llvm.inline_asm(
                llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
                [addr.ir_value(loc=loc, ip=ip)],
                "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
                "=r,=r,=r,=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
            return tuple(
                Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4)
            )

        @dsl_user_op
        def _gss_st_s32(addr: Int64, v: Int32, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                "st.global.b32 [$0], $1;",
                "l,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _gss_st_s64(addr: Int64, v: Int64, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                "st.global.b64 [$0], $1;",
                "l,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _gss_st_v4(
            addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
        ):
            llvm.inline_asm(
                None,
                [
                    addr.ir_value(loc=loc, ip=ip),
                    w0.ir_value(loc=loc, ip=ip),
                    w1.ir_value(loc=loc, ip=ip),
                    w2.ir_value(loc=loc, ip=ip),
                    w3.ir_value(loc=loc, ip=ip),
                ],
                "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
                "l,r,r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _gss_red_max_sys_relaxed_u64(addr: Int64, v: Int64, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                "red.relaxed.sys.global.max.u64 [$0], $1;",
                "l,l,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        @dsl_user_op
        def _gss_atom_add_sys_acquire_u64(addr: Int64, v: Int64, *, loc=None, ip=None) -> Int64:
            return Int64(
                llvm.inline_asm(
                    T.i64(),
                    [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                    "atom.acquire.sys.global.add.u64 $0, [$1], $2;",
                    "=l,l,l,~{memory}",
                    has_side_effects=True,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                    loc=loc,
                    ip=ip,
                )
            )

        @dsl_user_op
        def _gss_red_add_sys_release_u64(addr: Int64, v: Int64, *, loc=None, ip=None):
            llvm.inline_asm(
                None,
                [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                "red.release.sys.global.add.u64 [$0], $1;",
                "l,l,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )

        @cute.kernel
        def _gss_cute_gather_k(
            rows_ptr: Int64,
            temps_ptr: Int64,
            seeds_ptr: Int64,
            offsets_ptr: Int64,
            peers_ptr: Int64,
            calls_ptr: Int64,
            consumed_ptr: Int64,
            rows_offset: Int64,
            params_offset: Int64,
            flags_offset: Int64,
            consumed_offset: Int64,
            row_v4: Int32,
            count: Int32,
            rank: Int32,
            NRANKS: cutlass.Constexpr[int],
            SAMPLED: cutlass.Constexpr[bool],
            PDL: cutlass.Constexpr[bool],
        ):
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            tidx = cute.arch.thread_idx()[0]
            p = cute.arch.block_idx()[0]
            done = _gss_ld_s64(calls_ptr)
            p_base = _gss_ld_s64(peers_ptr + Int64(p) * Int64(8))
            if tidx == Int32(0):
                _gss_red_max_sys_relaxed_u64(
                    p_base + consumed_offset + Int64(rank) * Int64(8), done
                )
                if p != rank:
                    got = _gss_atom_add_sys_acquire_u64(
                        consumed_ptr + Int64(p) * Int64(8), Int64(0)
                    )
                    while got < done:
                        got = _gss_atom_add_sys_acquire_u64(
                            consumed_ptr + Int64(p) * Int64(8), Int64(0)
                        )
            cute.arch.sync_threads()

            total_v4 = count * row_v4
            dst_rows = p_base + rows_offset + Int64(rank) * Int64(total_v4) * Int64(16)
            idx = tidx
            while idx < total_v4:
                off16 = Int64(idx) * Int64(16)
                w0, w1, w2, w3 = _gss_ld_v4(rows_ptr + off16)
                _gss_st_v4(dst_rows + off16, w0, w1, w2, w3)
                idx = idx + Int32(256)

            r = tidx
            dst_params = p_base + params_offset + Int64(rank) * Int64(count) * Int64(24)
            while r < count:
                if cutlass.const_expr(SAMPLED):
                    tb = _gss_ld_u32_zext_i64(temps_ptr + Int64(r) * Int64(4))
                    sd = _gss_ld_s64(seeds_ptr + Int64(r) * Int64(8))
                    of = _gss_ld_s64(offsets_ptr + Int64(r) * Int64(8))
                else:
                    tb = Int64(0)
                    sd = Int64(0)
                    of = Int64(0)
                poff = Int64(r) * Int64(24)
                _gss_st_s64(dst_params + poff, tb)
                _gss_st_s64(dst_params + poff + Int64(8), sd)
                _gss_st_s64(dst_params + poff + Int64(16), of)
                r = r + Int32(256)

            cute.arch.sync_threads()
            if tidx == Int32(0):
                _gss_red_add_sys_release_u64(
                    p_base + flags_offset + Int64(rank) * Int64(8), Int64(1)
                )
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()

        @cute.jit
        def _gss_cute_gather_entry(
            rows_ptr: Int64,
            temps_ptr: Int64,
            seeds_ptr: Int64,
            offsets_ptr: Int64,
            peers_ptr: Int64,
            calls_ptr: Int64,
            consumed_ptr: Int64,
            rows_offset: Int64,
            params_offset: Int64,
            flags_offset: Int64,
            consumed_offset: Int64,
            row_v4: Int32,
            count: Int32,
            rank: Int32,
            stream: cuda.CUstream,
            NRANKS: cutlass.Constexpr[int],
            SAMPLED: cutlass.Constexpr[bool],
            PDL: cutlass.Constexpr[bool],
        ):
            _gss_cute_gather_k(
                rows_ptr,
                temps_ptr,
                seeds_ptr,
                offsets_ptr,
                peers_ptr,
                calls_ptr,
                consumed_ptr,
                rows_offset,
                params_offset,
                flags_offset,
                consumed_offset,
                row_v4,
                count,
                rank,
                NRANKS,
                SAMPLED,
                PDL,
            ).launch(grid=(NRANKS, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=PDL)

        @cute.kernel
        def _gss_cute_wait_bump_k(
            flags_ptr: Int64,
            calls_ptr: Int64,
            params_ptr: Int64,
            g_temps_ptr: Int64,
            g_seeds_ptr: Int64,
            g_offsets_ptr: Int64,
            total_rows: Int32,
            NRANKS: cutlass.Constexpr[int],
            UNPACK_GUMBEL: cutlass.Constexpr[bool],
            PDL: cutlass.Constexpr[bool],
        ):
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_wait()
            tidx = cute.arch.thread_idx()[0]
            want = _gss_ld_s64(calls_ptr) + Int64(1)
            if tidx < Int32(NRANKS):
                got = _gss_atom_add_sys_acquire_u64(flags_ptr + Int64(tidx) * Int64(8), Int64(0))
                while got < want:
                    got = _gss_atom_add_sys_acquire_u64(
                        flags_ptr + Int64(tidx) * Int64(8), Int64(0)
                    )
            cute.arch.sync_threads()
            if tidx == Int32(0):
                _gss_st_s64(calls_ptr, want)
            if cutlass.const_expr(UNPACK_GUMBEL):
                r = tidx
                while r < total_rows:
                    poff = Int64(r) * Int64(24)
                    _gss_st_s32(g_temps_ptr + Int64(r) * Int64(4), _gss_ld_s32(params_ptr + poff))
                    _gss_st_s64(
                        g_seeds_ptr + Int64(r) * Int64(8),
                        _gss_ld_s64(params_ptr + poff + Int64(8)),
                    )
                    _gss_st_s64(
                        g_offsets_ptr + Int64(r) * Int64(8),
                        _gss_ld_s64(params_ptr + poff + Int64(16)),
                    )
                    r = r + Int32(256)
            if cutlass.const_expr(PDL):
                cute.arch.griddepcontrol_launch_dependents()

        @cute.jit
        def _gss_cute_wait_bump_entry(
            flags_ptr: Int64,
            calls_ptr: Int64,
            params_ptr: Int64,
            g_temps_ptr: Int64,
            g_seeds_ptr: Int64,
            g_offsets_ptr: Int64,
            total_rows: Int32,
            stream: cuda.CUstream,
            NRANKS: cutlass.Constexpr[int],
            UNPACK_GUMBEL: cutlass.Constexpr[bool],
            PDL: cutlass.Constexpr[bool],
        ):
            _gss_cute_wait_bump_k(
                flags_ptr,
                calls_ptr,
                params_ptr,
                g_temps_ptr,
                g_seeds_ptr,
                g_offsets_ptr,
                total_rows,
                NRANKS,
                UNPACK_GUMBEL,
                PDL,
            ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=PDL)

        _CUTE_GATHER_OK = True
except Exception:
    _CUTE_GATHER_OK = False


@functools.lru_cache(maxsize=None)
def _gss_sm_ge_90(dev_idx: int) -> bool:
    return torch.cuda.get_device_capability(dev_idx) >= (9, 0)


def _get_cute_gather_pair(
    dev_idx: int, nranks: int, sampled: bool, unpack_gumbel: bool, *, allow_compile: bool = True
):
    if not _CUTE_GATHER_OK or not _gss_sm_ge_90(dev_idx):
        return None
    pdl = bool(get_env_enable_pdl())
    k_g = ("g", dev_idx, nranks, bool(sampled), pdl)
    k_w = ("w", dev_idx, nranks, bool(unpack_gumbel), pdl)
    fg = _CUTE_GATHER_CACHE.get(k_g)
    fw = _CUTE_GATHER_CACHE.get(k_w)
    if fg is not None and fw is not None:
        return fg, fw
    if not allow_compile or torch.cuda.is_current_stream_capturing():
        return None
    cutlass.cuda.initialize_cuda_context(dev_idx)
    st0 = cuda.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
    z64 = Int64(1 << 20)
    z32 = Int32(1)
    if fg is None:
        fg = cute.compile(
            _gss_cute_gather_entry,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z32,
            z32,
            z32,
            st0,
            nranks,
            bool(sampled),
            pdl,
            options="--enable-tvm-ffi",
        )
        _CUTE_GATHER_CACHE[k_g] = fg
    if fw is None:
        fw = cute.compile(
            _gss_cute_wait_bump_entry,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z32,
            st0,
            nranks,
            bool(unpack_gumbel),
            pdl,
            options="--enable-tvm-ffi",
        )
        _CUTE_GATHER_CACHE[k_w] = fw
    return fg, fw


# Logit columns per chunk of a row's slice, and int32 words per program of the row push.
_BLOCK = 4096
_PUSH_WORDS = 4096
_NO_INDEX = 2147483647
# Keys of a chunk's argmax: column of a NaN, column + _FIRST_MAX of a maximum.
_FIRST_MAX = tl.constexpr(1 << 29)


@triton.jit
def _row_uniform(seed, offset):
    """``(2k + 1) / 2**24`` for 23 bits ``k`` of Philox keyed by ``seed`` at the row's 64-bit ``offset``:
    uniform, exact in FP32 and strictly inside (0, 1)."""
    lo = (offset & 0xFFFFFFFF).to(tl.uint32)
    hi = ((offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    bits, _, _, _ = tl.philox(seed, lo, hi, lo * 0, lo * 0)
    return ((bits >> 9).to(tl.float32) * 2.0 + 1.0) * (1.0 / 16777216.0)


@triton.jit
def _gather_kernel(
    rows_ptr,
    temps_ptr,
    seeds_ptr,
    offsets_ptr,
    peers_ptr,
    ticket_ptr,
    calls_ptr,
    consumed_ptr,
    rows_offset,
    params_offset,
    flags_offset,
    consumed_offset,
    row_words,
    count,
    rank,
    NRANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    SAMPLED: tl.constexpr,
):
    """Once every other member finished sampling the previous call, copy this rank's rows (int32 words) and
    their sampling parameters into every member's buffers; the last program counts the call and raises this
    rank's arrival counter at every member. This rank's earlier calls are done (stream order), so program 0
    first releases them at every member, and no program waits for that release."""
    pid = tl.program_id(0)
    member = tl.arange(0, NRANKS)
    others = member != rank
    done = tl.load(calls_ptr)
    bases = tl.load(peers_ptr + member).to(tl.uint64)
    if pid == 0:
        released = (bases + consumed_offset).to(tl.pointer_type(tl.int64)) + rank
        tl.atomic_max(released, tl.zeros([NRANKS], tl.int64) + done, sem="relaxed", scope="sys")
    got = tl.atomic_add(
        consumed_ptr + member, tl.zeros([NRANKS], tl.int64), sem="acquire", scope="sys"
    )
    pending = tl.sum(((got < done) & others).to(tl.int32))
    while pending > 0:
        got = tl.atomic_add(
            consumed_ptr + member, tl.zeros([NRANKS], tl.int64), sem="acquire", scope="sys"
        )
        pending = tl.sum(((got < done) & others).to(tl.int32))
    words = pid * BLOCK + tl.arange(0, BLOCK)
    total = count * row_words
    live = words < total
    data = tl.load(rows_ptr + words, mask=live)
    dst = (bases + rows_offset).to(tl.pointer_type(tl.int32))[:, None] + (rank * total + words)[
        None, :
    ]
    tl.store(dst, tl.broadcast_to(data[None, :], [NRANKS, BLOCK]), mask=live[None, :])
    if pid == 0:
        r = tl.arange(0, ROWS_PAD)
        own = r < count
        if SAMPLED:
            temps = tl.load(temps_ptr + r, mask=own, other=0.0)
            seeds = tl.load(seeds_ptr + r, mask=own, other=0)
            offsets = tl.load(offsets_ptr + r, mask=own, other=0)
        else:
            temps = tl.zeros([ROWS_PAD], tl.float32)
            seeds = tl.zeros([ROWS_PAD], tl.int64)
            offsets = tl.zeros([ROWS_PAD], tl.int64)
        temp_bits = temps.to(tl.int32, bitcast=True).to(tl.int64)
        param_base = (bases + params_offset).to(tl.pointer_type(tl.int64))[:, None]
        slot = (rank * count + r) * 3
        mask = own[None, :]
        tl.store(
            param_base + slot[None, :],
            tl.broadcast_to(temp_bits[None, :], [NRANKS, ROWS_PAD]),
            mask=mask,
        )
        tl.store(
            param_base + (slot + 1)[None, :],
            tl.broadcast_to(seeds[None, :], [NRANKS, ROWS_PAD]),
            mask=mask,
        )
        tl.store(
            param_base + (slot + 2)[None, :],
            tl.broadcast_to(offsets[None, :], [NRANKS, ROWS_PAD]),
            mask=mask,
        )
    # Every thread's stores before the program's arrival; the last arrival publishes all programs' stores.
    tl.debug_barrier()
    ticket = tl.atomic_add(ticket_ptr, 1, sem="acq_rel", scope="sys")
    if ticket == tl.num_programs(0) - 1:
        tl.store(ticket_ptr, 0)
        tl.store(calls_ptr, done + 1)
        flags = (bases + flags_offset).to(tl.pointer_type(tl.int64)) + rank
        tl.atomic_add(flags, tl.full([NRANKS], 1, tl.int64), sem="release", scope="sys")


@triton.jit
def _wait_kernel(flags_ptr, calls_ptr, NRANKS: tl.constexpr):
    """Spin until every member's counter reached this rank's call count."""
    want = tl.load(calls_ptr)
    member = tl.arange(0, NRANKS)
    got = tl.atomic_add(
        flags_ptr + member, tl.zeros([NRANKS], tl.int64), sem="acquire", scope="sys"
    )
    pending = tl.sum((got < want).to(tl.int32))
    while pending > 0:
        got = tl.atomic_add(
            flags_ptr + member, tl.zeros([NRANKS], tl.int64), sem="acquire", scope="sys"
        )
        pending = tl.sum((got < want).to(tl.int32))


@triton.jit
def _publish_argmax_keys_kernel(
    keys_ptr,
    calls_ptr,
    peers_ptr,
    stats_offset,
    max_total_rows,
    rank,
    total_rows,
    NRANKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Decode ordered argmax keys into ``(val_bits, global_col)``, publish to peers, and zero keys."""
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < total_rows
    key = tl.load(keys_ptr + row, mask=valid, other=0)
    tl.store(keys_ptr + row, tl.zeros_like(key), mask=valid)
    hi = ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)
    lo = (key & 0xFFFFFFFF).to(tl.uint32)
    global_col = (0xFFFFFFFF - lo).to(tl.uint32)
    is_nan = hi == 0xFFFFFFFF
    is_pos = (hi & 0x80000000) != 0
    val_bits = tl.where(
        is_nan, 0x7FC00000, tl.where(is_pos, hi & 0x7FFFFFFF, (~hi) & 0xFFFFFFFF)
    ).to(tl.uint32)
    tag = (tl.load(calls_ptr) & 0x7FFFFFFF) << 32
    entry0 = tag | val_bits.to(tl.uint64).to(tl.int64)
    entry1 = tag | global_col.to(tl.uint64).to(tl.int64)
    for m in tl.static_range(NRANKS):
        base = (tl.load(peers_ptr + m).to(tl.uint64) + stats_offset).to(tl.pointer_type(tl.int64))
        off = (rank * max_total_rows + row) * 2
        tl.atomic_xchg(base + off, entry0, mask=valid, sem="relaxed", scope="sys")
        tl.atomic_xchg(base + off + 1, entry1, mask=valid, sem="relaxed", scope="sys")


@triton.jit
def _slice_stats_kernel(
    logits_ptr,
    stride_row,
    params_ptr,
    part_a_ptr,
    part_b_ptr,
    tickets_ptr,
    calls_ptr,
    peers_ptr,
    stats_offset,
    max_total_rows,
    local_vocab,
    vocab_offset,
    num_chunks,
    rank,
    greedy_threshold,
    NRANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    NO_INDEX: tl.constexpr,
):
    """Per (row, chunk): the chunk's argmax (greedy row) or max and sum of ``exp(x / T - max)`` (temperature row).
    The last chunk of a row reduces the row's slice entry and stores it, tagged, at every member."""
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    temperature = tl.load(params_ptr + row * 3).to(tl.int32).to(tl.float32, bitcast=True)
    sampled = temperature > greedy_threshold
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = cols < local_vocab
    x = tl.load(
        logits_ptr + row.to(tl.int64) * stride_row + cols, mask=valid, other=float("-inf")
    ).to(tl.float32)
    if sampled:
        s = tl.where(valid, x * (1.0 / temperature), float("-inf"))
        m = tl.max(s, 0)
        m_finite = m > float("-inf")
        z = tl.sum(tl.where(valid & m_finite, tl.exp(s - tl.where(m_finite, m, 0.0)), 0.0), 0)
        tl.store(part_a_ptr + row * num_chunks + chunk, m)
        tl.store(part_b_ptr + row * num_chunks + chunk, z.to(tl.int32, bitcast=True))
    else:
        # torch.argmax order: the first NaN, else the first maximum (tl.max skips NaN).
        top = tl.max(x, 0)
        key = tl.where(
            x != x, cols, tl.where(valid & (x == top), cols + _FIRST_MAX, 2 * _FIRST_MAX)
        )
        first = tl.min(key, 0)
        best = tl.where(first < _FIRST_MAX, float("nan"), top)
        tl.store(part_a_ptr + row * num_chunks + chunk, best)
        tl.store(part_b_ptr + row * num_chunks + chunk, (first % _FIRST_MAX) + vocab_offset)
    tl.debug_barrier()
    ticket = tl.atomic_add(tickets_ptr + row, 1, sem="acq_rel", scope="gpu")
    if ticket == num_chunks - 1:
        tl.store(tickets_ptr + row, 0)
        c = tl.arange(0, CHUNKS_PAD)
        live = c < num_chunks
        pa = tl.load(
            part_a_ptr + row * num_chunks + c, mask=live, other=float("-inf"), volatile=True
        )
        pb = tl.load(part_b_ptr + row * num_chunks + c, mask=live, other=0, volatile=True)
        if sampled:
            top = tl.max(pa, 0)
            pa_valid = live & (pa > float("-inf"))
            safe_pa_diff = tl.where(pa_valid, pa - top, 0.0)
            mass = tl.sum(
                tl.where(
                    pa_valid,
                    pb.to(tl.float32, bitcast=True) * tl.exp(safe_pa_diff),
                    0.0,
                ),
                0,
            )
            word0 = top.to(tl.int32, bitcast=True)
            word1 = mass.to(tl.int32, bitcast=True)
        else:
            best, idx = tl.reduce((pa, tl.where(live, pb, NO_INDEX)), 0, prefer_argmax)
            word0 = best.to(tl.int32, bitcast=True)
            word1 = idx
        tag = (tl.load(calls_ptr) & 0x7FFFFFFF) << 32
        entry0 = tag | (word0.to(tl.int64) & 0xFFFFFFFF)
        entry1 = tag | (word1.to(tl.int64) & 0xFFFFFFFF)
        member = tl.arange(0, NRANKS)
        bases = (tl.load(peers_ptr + member).to(tl.uint64) + stats_offset).to(
            tl.pointer_type(tl.int64)
        )
        offset = (rank * max_total_rows + row) * 2
        tl.atomic_xchg(
            bases + offset, tl.broadcast_to(entry0, [NRANKS]), sem="relaxed", scope="sys"
        )
        tl.atomic_xchg(
            bases + offset + 1, tl.broadcast_to(entry1, [NRANKS]), sem="relaxed", scope="sys"
        )


@triton.jit
def _slice_stats_1cta_kernel(
    logits_ptr,
    stride_row,
    params_ptr,
    part_a_ptr,
    part_b_ptr,
    calls_ptr,
    peers_ptr,
    stats_offset,
    max_total_rows,
    local_vocab,
    vocab_offset,
    num_chunks,
    rank,
    greedy_threshold,
    NRANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    NO_INDEX: tl.constexpr,
):
    """Single-CTA per row zero-atomic slice stats: loops over all `num_chunks` chunks in registers,
    writes `part_a/part_b` for temperature rows (consumed by `_select_kernel`), and immediately sends
    the row's slice stats to all `NRANKS` members with ZERO `tickets` atomics and ZERO volatile reload!"""
    row = tl.program_id(0)
    temperature = tl.load(params_ptr + row * 3).to(tl.int32).to(tl.float32, bitcast=True)
    sampled = temperature > greedy_threshold
    if sampled:
        inv_t = 1.0 / temperature
        top = tl.full([], float("-inf"), dtype=tl.float32)
        mass = tl.full([], 0.0, dtype=tl.float32)
        for chunk in tl.range(0, num_chunks):
            cols = chunk * BLOCK + tl.arange(0, BLOCK)
            valid = cols < local_vocab
            x = tl.load(
                logits_ptr + row.to(tl.int64) * stride_row + cols, mask=valid, other=float("-inf")
            ).to(tl.float32)
            s = tl.where(valid, x * inv_t, float("-inf"))
            m = tl.max(s, 0)
            m_finite = m > float("-inf")
            z = tl.sum(tl.where(valid & m_finite, tl.exp(s - tl.where(m_finite, m, 0.0)), 0.0), 0)
            tl.store(part_a_ptr + row * num_chunks + chunk, m)
            tl.store(part_b_ptr + row * num_chunks + chunk, z.to(tl.int32, bitcast=True))
            new_top = tl.maximum(top, m)
            top_finite = top > float("-inf")
            top_scale = tl.where(top_finite, tl.exp(tl.where(top_finite, top - new_top, 0.0)), 0.0)
            m_scale = tl.where(m_finite, tl.exp(tl.where(m_finite, m - new_top, 0.0)), 0.0)
            mass = mass * top_scale + z * m_scale
            top = new_top
        word0 = top.to(tl.int32, bitcast=True)
        word1 = mass.to(tl.int32, bitcast=True)
    else:
        best = tl.full([], float("-inf"), dtype=tl.float32)
        idx = tl.full([], NO_INDEX, dtype=tl.int32)
        for chunk in tl.range(0, num_chunks):
            cols = chunk * BLOCK + tl.arange(0, BLOCK)
            valid = cols < local_vocab
            x = tl.load(
                logits_ptr + row.to(tl.int64) * stride_row + cols, mask=valid, other=float("-inf")
            ).to(tl.float32)
            top = tl.max(x, 0)
            key = tl.where(
                x != x, cols, tl.where(valid & (x == top), cols + _FIRST_MAX, 2 * _FIRST_MAX)
            )
            first = tl.min(key, 0)
            c_best = tl.where(first < _FIRST_MAX, float("nan"), top)
            c_idx = (first % _FIRST_MAX) + vocab_offset
            best, idx = prefer_argmax(best, idx, c_best, c_idx)
        word0 = best.to(tl.int32, bitcast=True)
        word1 = idx
    tag = (tl.load(calls_ptr) & 0x7FFFFFFF) << 32
    entry0 = tag | (word0.to(tl.int64) & 0xFFFFFFFF)
    entry1 = tag | (word1.to(tl.int64) & 0xFFFFFFFF)
    member = tl.arange(0, NRANKS)
    bases = (tl.load(peers_ptr + member).to(tl.uint64) + stats_offset).to(tl.pointer_type(tl.int64))
    offset = (rank * max_total_rows + row) * 2
    tl.atomic_xchg(bases + offset, tl.broadcast_to(entry0, [NRANKS]), sem="relaxed", scope="sys")
    tl.atomic_xchg(
        bases + offset + 1, tl.broadcast_to(entry1, [NRANKS]), sem="relaxed", scope="sys"
    )


@triton.jit
def _select_kernel(
    logits_ptr,
    stride_row,
    params_ptr,
    part_a_ptr,
    part_b_ptr,
    stats_ptr,
    peers_ptr,
    tokens_offset,
    out_ptr,
    calls_ptr,
    count,
    max_total_rows,
    local_vocab,
    vocab_offset,
    num_chunks,
    rank,
    greedy_threshold,
    NRANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS_PAD: tl.constexpr,
    FUSED_KEYS: tl.constexpr = False,
):
    """Per row of the group: wait for every slice's entry, then the owner takes a greedy row's argmax; for a
    temperature row every member picks the same slice and that slice stores the drawn token at the owner. It
    waits only for entries, which no kernel waits to send, so no member blocks another."""
    row = tl.program_id(0)
    owner = row // count
    own_row = row % count
    call = tl.load(calls_ptr) & 0x7FFFFFFF
    shard = tl.arange(0, NRANKS)
    words = stats_ptr + (shard * max_total_rows + row) * 2
    w0 = tl.load(words, volatile=True)
    w1 = tl.load(words + 1, volatile=True)
    pending = tl.sum((((w0 >> 32) != call) | ((w1 >> 32) != call)).to(tl.int32))
    while pending > 0:
        w0 = tl.load(words, volatile=True)
        w1 = tl.load(words + 1, volatile=True)
        pending = tl.sum((((w0 >> 32) != call) | ((w1 >> 32) != call)).to(tl.int32))
    temperature = tl.load(params_ptr + row * 3).to(tl.int32).to(tl.float32, bitcast=True)
    lo0 = (w0 & 0xFFFFFFFF).to(tl.int32)
    lo1 = (w1 & 0xFFFFFFFF).to(tl.int32)
    if (not FUSED_KEYS) and (temperature > greedy_threshold):
        tops = lo0.to(tl.float32, bitcast=True)
        masses = lo1.to(tl.float32, bitcast=True)
        top = tl.max(tops, 0)
        tops_finite = tops > float("-inf")
        weights = tl.where(
            tops_finite, masses * tl.exp(tl.where(tops_finite, tops - top, 0.0)), 0.0
        )
        total = tl.sum(weights, 0)
        u = _row_uniform(tl.load(params_ptr + row * 3 + 1), tl.load(params_ptr + row * 3 + 2))
        target = u * total
        cum = tl.cumsum(weights, 0)
        # The first slice whose cumulative mass passes the target (the last positive one at the rounding edge).
        passed = (cum > target) & (weights > 0)
        last_positive = tl.max(tl.where(weights > 0, shard, -1), 0)
        chosen = tl.min(tl.where(passed, shard, NRANKS), 0)
        chosen = tl.where(chosen == NRANKS, last_positive, chosen)
        # Without positive mass (NaN or infinite logits) slice 0 draws, so the owner still gets a token.
        chosen = tl.maximum(chosen, 0)
        before = tl.sum(tl.where(shard < chosen, weights, 0.0), 0)
        chosen_top = tl.sum(tl.where(shard == chosen, tops, 0.0), 0)
        if chosen == rank:
            # Mass inside this slice, in units of exp(x / T - chosen_top).
            residual = (target - before) * tl.exp(top - chosen_top)
            c = tl.arange(0, CHUNKS_PAD)
            live = c < num_chunks
            pa = tl.load(part_a_ptr + row * num_chunks + c, mask=live, other=float("-inf"))
            pb = tl.load(part_b_ptr + row * num_chunks + c, mask=live, other=0).to(
                tl.float32, bitcast=True
            )
            pa_valid = live & (pa > float("-inf"))
            chunk_mass = tl.where(
                pa_valid, pb * tl.exp(tl.where(pa_valid, pa - chosen_top, 0.0)), 0.0
            )
            chunk_cum = tl.cumsum(chunk_mass, 0)
            chunk_pass = (chunk_cum > residual) & (chunk_mass > 0)
            last_chunk = tl.max(tl.where(chunk_mass > 0, c, -1), 0)
            pick = tl.min(tl.where(chunk_pass, c, CHUNKS_PAD), 0)
            pick = tl.maximum(tl.where(pick == CHUNKS_PAD, last_chunk, pick), 0)
            inside = residual - tl.sum(tl.where(c < pick, chunk_mass, 0.0), 0)
            cols = pick * BLOCK + tl.arange(0, BLOCK)
            valid = cols < local_vocab
            x = tl.load(
                logits_ptr + row.to(tl.int64) * stride_row + cols, mask=valid, other=float("-inf")
            )
            e = tl.where(valid, tl.exp(x.to(tl.float32) * (1.0 / temperature) - chosen_top), 0.0)
            e_cum = tl.cumsum(e, 0)
            hit = (e_cum > inside) & (e > 0)
            last_col = tl.max(tl.where(e > 0, cols, -1), 0)
            col = tl.min(tl.where(hit, cols, local_vocab), 0)
            col = tl.maximum(tl.where(col == local_vocab, last_col, col), 0)
            entry = (call.to(tl.int64) << 32) | (col + vocab_offset).to(tl.int64)
            dst = (tl.load(peers_ptr + owner).to(tl.uint64) + tokens_offset).to(
                tl.pointer_type(tl.int64)
            )
            tl.atomic_xchg(dst + own_row, entry, sem="relaxed", scope="sys")
    else:
        if owner == rank:
            values = lo0.to(tl.float32, bitcast=True)
            _, token = tl.reduce((values, lo1), 0, prefer_argmax)
            tl.store(out_ptr + own_row, token.to(tl.int64))


@triton.jit
def _collect_kernel(params_ptr, tokens_ptr, out_ptr, calls_ptr, count, rank, greedy_threshold):
    """Per own row: wait for a temperature row's token, which the member holding it stored here."""
    own_row = tl.program_id(0)
    row = rank * count + own_row
    call = tl.load(calls_ptr) & 0x7FFFFFFF
    temperature = tl.load(params_ptr + row * 3).to(tl.int32).to(tl.float32, bitcast=True)
    if temperature > greedy_threshold:
        got = tl.load(tokens_ptr + own_row, volatile=True)
        while (got >> 32) != call:
            got = tl.load(tokens_ptr + own_row, volatile=True)
        tl.store(out_ptr + own_row, got & 0xFFFFFFFF)


class GroupShardedVerify:
    """The sharded verify head and sampler of one node-local group of attention-DP ranks.

    ``logits(rows, ...)`` gathers the group's rows and returns this rank's ``[G * R, vocab / G]`` logit slice;
    ``sample(slice)`` returns this rank's ``R`` tokens. Every member makes the same calls in the same order with
    the same ``R``.
    """

    def __init__(
        self, group: Mapping, weight: torch.Tensor, max_rows: int, buffers: PeerBuffers
    ) -> None:
        self.sm103_argmax_rows = 0
        self.group_size = group.tp_size
        self.rank = group.tp_rank
        self.first_dp_rank = group.rank - group.tp_rank
        self.vocab, self.hidden = weight.shape
        self.max_rows = max_rows
        self.local_vocab = self.vocab // self.group_size
        self.vocab_offset = self.rank * self.local_vocab
        self.weight = weight[self.vocab_offset : self.vocab_offset + self.local_vocab]
        self.num_chunks = triton.cdiv(self.local_vocab, _BLOCK)
        self.chunks_pad = triton.next_power_of_2(self.num_chunks)
        g, total = self.group_size, self.group_size * max_rows
        self.layout = layout = self.buffer_layout(g, max_rows, self.hidden)
        self.buffers = buffers
        local = buffers.local_ptr
        self.rows = _wrap(local + layout["rows"], total, self.hidden * 2, torch.bfloat16)
        self.params = _wrap(local + layout["params"], total, 24, torch.int64)
        self.stats = _wrap(local + layout["stats"], g * total, 16, torch.int64)
        self.tokens = _wrap(local + layout["tokens"], 1, max_rows * 8, torch.int64)[0]
        self.arrival = _wrap(local + layout["arrival"], 1, g * 8, torch.int64)[0]
        self.consumed = _wrap(local + layout["consumed"], 1, g * 8, torch.int64)[0]
        dev = weight.device
        self.peers = torch.tensor(buffers.peer_ptrs, dtype=torch.int64, device=dev)
        self.calls = torch.zeros(1, dtype=torch.int64, device=dev)
        self.push_ticket = torch.zeros(1, dtype=torch.int32, device=dev)
        self.row_tickets = torch.zeros(total, dtype=torch.int32, device=dev)
        self.part_a = torch.empty(total * self.num_chunks, dtype=torch.float32, device=dev)
        self.part_b = torch.empty(total * self.num_chunks, dtype=torch.int32, device=dev)
        self.slice_logits = torch.empty((total, self.local_vocab), dtype=torch.bfloat16, device=dev)
        self._local_keys: Optional[torch.Tensor] = None
        from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

        if IS_CUTLASS_DSL_AVAILABLE:
            from ..kernels.blackwell.argmax_epilogue import supports_bf16_argmax_head

            if supports_bf16_argmax_head(
                total,
                self.local_vocab,
                self.hidden,
                self.rows,
                self.weight,
                vocab_offset=self.vocab_offset,
            ):
                self._local_keys = torch.zeros((total,), dtype=torch.int64, device=dev)
        self._peers_aligned16 = all((int(p) % 16) == 0 for p in buffers.peer_ptrs)
        if _GSS_FUSED_GUMBEL:
            self._g_temps: Optional[torch.Tensor] = torch.empty(
                (total,), dtype=torch.float32, device=dev
            )
            self._g_seeds: Optional[torch.Tensor] = torch.empty(
                (total,), dtype=torch.int64, device=dev
            )
            self._g_offsets: Optional[torch.Tensor] = torch.empty(
                (total,), dtype=torch.int64, device=dev
            )
        else:
            self._g_temps = None
            self._g_seeds = None
            self._g_offsets = None
        self._fused_argmax_active = False
        self._fused_gumbel_active = False
        self._fused_gumbel_enabled = False
        self._fused_gumbel_max_rows = 0
        self._cute_gather_enabled = True
        self._failed_fused_buckets: set[tuple] = set()
        self._count = 0
        self._sampled = False

    def prewarm_cute_gather(self) -> bool:
        if not (
            _GSS_CUTE_GATHER
            and _CUTE_GATHER_OK
            and self._peers_aligned16
            and (self.hidden % 8 == 0)
        ):
            return False
        dev_idx = (
            self.weight.device.index
            if self.weight.device.index is not None
            else torch.cuda.current_device()
        )
        with torch.cuda.device(self.weight.device):
            if _get_cute_gather_pair(dev_idx, self.group_size, False, False) is None:
                return False
            if _get_cute_gather_pair(dev_idx, self.group_size, True, False) is None:
                return False
            if _GSS_FUSED_GUMBEL:
                if _get_cute_gather_pair(dev_idx, self.group_size, True, True) is None:
                    return False
        return True

    def prewarm_fused_gumbel(self, max_rows: int) -> bool:
        if not _GSS_FUSED_GUMBEL or self._local_keys is None or max_rows <= 0:
            return False
        from ..kernels.blackwell.argmax_epilogue import (
            bf16_argmax_bucket_rows,
            bf16_head_gumbel_keys,
            is_bf16_argmax_ready,
        )

        total_cap = min(self.group_size * max_rows, self._local_keys.numel())
        buckets = tuple(bf16_argmax_bucket_rows(total_cap, self.local_vocab))
        if not buckets:
            return False
        if self._g_temps is None:
            dev = self.weight.device
            total = self._local_keys.numel()
            self._g_temps = torch.empty((total,), dtype=torch.float32, device=dev)
            self._g_seeds = torch.empty((total,), dtype=torch.int64, device=dev)
            self._g_offsets = torch.empty((total,), dtype=torch.int64, device=dev)
        with torch.cuda.device(self.weight.device):
            for rep_m in buckets:
                if is_bf16_argmax_ready(rep_m, self.local_vocab, self.weight.device, gumbel=True):
                    continue
                x_zero = torch.zeros(
                    (rep_m, self.hidden), dtype=torch.bfloat16, device=self.weight.device
                )
                t_one = torch.ones((rep_m,), dtype=torch.float32, device=self.weight.device)
                z_i64 = torch.zeros((rep_m,), dtype=torch.int64, device=self.weight.device)
                tmp_keys = torch.zeros((rep_m,), dtype=torch.int64, device=self.weight.device)
                bf16_head_gumbel_keys(
                    x_zero,
                    self.weight,
                    t_one,
                    z_i64,
                    z_i64,
                    tmp_keys,
                    valid_n=self.local_vocab,
                    vocab_offset=self.vocab_offset,
                )
        self._fused_gumbel_max_rows = max(self._fused_gumbel_max_rows, total_cap)
        return True

    def prewarm_fused_argmax(self, max_rows: int) -> int:
        """Pre-compile reachable BF16 fused slice-argmax buckets up to ``group_size * max_rows``."""
        if self._local_keys is None or max_rows <= 0:
            return 0
        from ..kernels.blackwell.argmax_epilogue import (
            bf16_argmax_bucket_rows,
            bf16_head_argmax_keys,
            is_bf16_argmax_ready,
        )

        total_cap = min(self.group_size * max_rows, self._local_keys.numel())
        compiled = 0
        with torch.cuda.device(self.weight.device):
            for rep_m in bf16_argmax_bucket_rows(total_cap, self.local_vocab):
                if is_bf16_argmax_ready(rep_m, self.local_vocab, self.weight.device):
                    continue
                x_zero = torch.zeros(
                    (rep_m, self.hidden), dtype=torch.bfloat16, device=self.weight.device
                )
                bf16_head_argmax_keys(
                    x_zero,
                    self.weight,
                    self._local_keys,
                    valid_n=self.local_vocab,
                    vocab_offset=self.vocab_offset,
                )
                self._local_keys[:rep_m].zero_()
                compiled += 1
        return compiled

    @staticmethod
    def buffer_layout(group_size: int, max_rows: int, hidden: int) -> dict:
        """Byte offsets of the peer buffer's regions; ``end`` is its size."""
        total = group_size * max_rows
        layout = {"rows": 0}
        layout["params"] = layout["rows"] + total * hidden * 2
        layout["stats"] = layout["params"] + total * 3 * 8
        layout["tokens"] = layout["stats"] + group_size * total * 2 * 8
        layout["arrival"] = layout["tokens"] + max_rows * 8
        layout["consumed"] = layout["arrival"] + group_size * 8
        layout["end"] = layout["consumed"] + group_size * 8
        return layout

    @classmethod
    def create(
        cls,
        mapping: Mapping,
        weight: torch.Tensor,
        group_size: int,
        max_rows: int,
        transport: Optional[PeerTransport] = PeerTransport.IPC,
    ) -> Optional["GroupShardedVerify"]:
        """The sampler of this rank's group of ``group_size`` consecutive attention-DP ranks, or None where the group is
        unsupported (the same answer on every rank). Collective over the attention-DP group.

        ``transport``: how the members map each other's buffers. IPC (the default) needs a node-local group; None lets
        the peer buffers pick, so a group of every attention-DP rank may also span the nodes of one NVLink domain
        (MNNVL)."""
        from tensorrt_llm._utils import mpi_disabled

        spans_nodes = group_size > mapping.gpus_per_node
        if (
            group_size not in (2, 4, 8, 16)
            or (mpi_disabled() and group_size != mapping.tp_size)
            or mapping.tp_size % group_size
            or (
                (transport is PeerTransport.IPC or group_size != mapping.tp_size)
                if spans_nodes
                else mapping.gpus_per_node % group_size
            )
            or mapping.world_size != mapping.tp_size
            or weight.shape[0] % group_size
            or weight.shape[0] >= _NO_INDEX
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            return None
        # Consecutive ranks form a group: the tensor-parallel group of this mapping.
        group = Mapping(
            world_size=mapping.world_size,
            rank=mapping.rank,
            gpus_per_node=mapping.gpus_per_node,
            tp_size=group_size,
            pp_size=mapping.world_size // group_size,
        )
        nbytes = cls.buffer_layout(group_size, max_rows, weight.shape[1])["end"]
        buffers = PeerBuffers.create(group, nbytes, transport=transport)
        if buffers is None:
            return None
        return cls(group, weight, max_rows, buffers)

    def supports(self, rows: int, all_rank_rows: Optional[List[int]]) -> bool:
        """Whether every member of this rank's group runs ``rows`` rows (``all_rank_rows``: every attention-DP
        rank's count, which every rank sees alike)."""
        if not 0 < rows <= self.max_rows or all_rank_rows is None:
            return False
        members = all_rank_rows[self.first_dp_rank : self.first_dp_rank + self.group_size]
        return all(count == rows for count in members)

    def logits(
        self,
        rows: torch.Tensor,
        temperatures: Optional[torch.Tensor] = None,
        seeds: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """This rank's vocabulary slice of the group's logits, ``[G * R, vocab / G]`` in member order
        (or a ``[G * R, 0]`` sentinel when a fused BF16 kernel writes greedy keys to
        ``self._local_keys``). With ``temperatures`` (and the rows'
        Philox ``seeds`` / ``offsets``) rows above the greedy threshold are drawn by :meth:`sample`;
        without them every row is greedy."""
        if rows.dim() != 2 or rows.shape[1] != self.hidden:
            raise ValueError(
                f"GroupShardedVerify.logits expects rows shape [R, {self.hidden}], got {tuple(rows.shape)}"
            )
        count = int(rows.shape[0])
        if not (0 < count <= self.max_rows):
            raise ValueError(
                f"GroupShardedVerify.logits expects 0 < count <= {self.max_rows}, got {count}"
            )
        if not rows.is_cuda or rows.dtype != torch.bfloat16:
            raise ValueError(
                f"GroupShardedVerify.logits expects CUDA bfloat16 rows, got {rows.device} {rows.dtype}"
            )
        if rows.device != self.weight.device or rows.device != self.calls.device:
            raise ValueError(
                f"GroupShardedVerify.logits device mismatch: rows={rows.device}, "
                f"weight={self.weight.device}, calls={self.calls.device}"
            )
        rows = rows.contiguous()
        self._count = count
        g = self.group_size
        total_rows = g * count
        row_words = self.hidden // 2
        sampled = temperatures is not None
        self._sampled = sampled
        if sampled:
            if seeds is None or offsets is None:
                raise ValueError(
                    "GroupShardedVerify.logits requires seeds and offsets when temperatures is set"
                )
            temperatures = temperatures.contiguous()
            seeds = seeds.contiguous()
            offsets = offsets.contiguous()
            if temperatures.numel() < count or seeds.numel() < count or offsets.numel() < count:
                raise ValueError(
                    f"GroupShardedVerify.logits sampling params too short for count={count}: "
                    f"temps={temperatures.numel()}, seeds={seeds.numel()}, offsets={offsets.numel()}"
                )
        greedy = not sampled and self._local_keys is not None
        use_native = greedy and 0 < total_rows <= self.sm103_argmax_rows
        use_fused = False
        use_fused_gumbel = bool(
            sampled
            and self._fused_gumbel_enabled
            and self._local_keys is not None
            and self._g_temps is not None
            and self._g_seeds is not None
            and self._g_offsets is not None
            and (self._fused_gumbel_max_rows == 0 or total_rows <= self._fused_gumbel_max_rows)
        )
        if greedy and not use_native:
            from ..kernels.blackwell.argmax_epilogue import (
                _bf16_cache_key,
                bf16_head_argmax_keys,
                is_bf16_argmax_ready,
            )

            bucket_key = _bf16_cache_key("argmax", total_rows, self.local_vocab, self.weight.device)
            if bucket_key not in self._failed_fused_buckets:
                use_fused = is_bf16_argmax_ready(total_rows, self.local_vocab, self.weight.device)
                if not use_fused and not torch.cuda.is_current_stream_capturing():
                    # Resolve any eager JIT cache miss before _gather_kernel commits this rank to
                    # the shared round; remember a failed bucket and fall back cleanly to torch.mm
                    # so peers never hang in _select_kernel waiting for unpublished stats.
                    try:
                        x_zero = torch.zeros(
                            (total_rows, self.hidden),
                            dtype=torch.bfloat16,
                            device=self.weight.device,
                        )
                        tmp_keys = torch.zeros(
                            (total_rows,), dtype=torch.int64, device=self.weight.device
                        )
                        bf16_head_argmax_keys(
                            x_zero,
                            self.weight,
                            tmp_keys,
                            valid_n=self.local_vocab,
                            vocab_offset=self.vocab_offset,
                        )
                        use_fused = is_bf16_argmax_ready(
                            total_rows, self.local_vocab, self.weight.device
                        )
                    except Exception as e:
                        self._failed_fused_buckets.add(bucket_key)
                        logger.warning(
                            f"GroupShardedVerify fused BF16 argmax compile failed for rows={total_rows}; "
                            f"falling back to materialized logits: {type(e).__name__}: {e}"
                        )
        if use_fused_gumbel:
            from ..kernels.blackwell.argmax_epilogue import is_bf16_argmax_ready

            if not is_bf16_argmax_ready(
                total_rows, self.local_vocab, self.weight.device, gumbel=True
            ):
                raise RuntimeError(
                    f"GroupShardedVerify fused Gumbel bucket not prewarmed for total_rows={total_rows}"
                )
        dummy = self.calls
        sampled_cute_ok = not sampled or (
            temperatures.is_cuda
            and seeds.is_cuda
            and offsets.is_cuda
            and temperatures.device == rows.device
            and seeds.device == rows.device
            and offsets.device == rows.device
            and temperatures.dtype == torch.float32
            and seeds.dtype == torch.int64
            and offsets.dtype == torch.int64
            and (temperatures.data_ptr() % 4) == 0
            and (seeds.data_ptr() % 8) == 0
            and (offsets.data_ptr() % 8) == 0
        )
        cute_pair = None
        if (
            _GSS_CUTE_GATHER
            and _CUTE_GATHER_OK
            and self._cute_gather_enabled
            and self._peers_aligned16
            and (self.hidden % 8 == 0)
            and ((rows.data_ptr() % 16) == 0)
            and sampled_cute_ok
        ):
            dev_idx = (
                rows.device.index if rows.device.index is not None else torch.cuda.current_device()
            )
            try:
                with torch.cuda.device(rows.device):
                    cute_pair = _get_cute_gather_pair(
                        dev_idx,
                        g,
                        sampled,
                        use_fused_gumbel,
                        allow_compile=not torch.cuda.is_current_stream_capturing(),
                    )
            except Exception as e:
                self._cute_gather_enabled = False
                cute_pair = None
                logger.warning(
                    f"GroupShardedVerify CuTeDSL gather compile failed; falling back to Triton "
                    f"gather: {type(e).__name__}: {e}"
                )
        if cute_pair is not None:
            fg, fw = cute_pair
            st = cuda.CUstream(torch.cuda.current_stream(rows.device).cuda_stream)
            fg(
                rows.data_ptr(),
                temperatures.data_ptr() if sampled else 0,
                seeds.data_ptr() if sampled else 0,
                offsets.data_ptr() if sampled else 0,
                self.peers.data_ptr(),
                self.calls.data_ptr(),
                self.consumed.data_ptr(),
                self.layout["rows"],
                self.layout["params"],
                self.layout["arrival"],
                self.layout["consumed"],
                self.hidden // 8,
                count,
                self.rank,
                st,
            )
            fw(
                self.arrival.data_ptr(),
                self.calls.data_ptr(),
                self.params.data_ptr(),
                self._g_temps.data_ptr() if self._g_temps is not None else 0,
                self._g_seeds.data_ptr() if self._g_seeds is not None else 0,
                self._g_offsets.data_ptr() if self._g_offsets is not None else 0,
                total_rows,
                st,
            )
        else:
            _gather_kernel[(triton.cdiv(count * row_words, _PUSH_WORDS),)](
                rows.view(torch.int32),
                temperatures if sampled else dummy,
                seeds if sampled else dummy,
                offsets if sampled else dummy,
                self.peers,
                self.push_ticket,
                self.calls,
                self.consumed,
                self.layout["rows"],
                self.layout["params"],
                self.layout["arrival"],
                self.layout["consumed"],
                row_words,
                count,
                self.rank,
                NRANKS=g,
                BLOCK=_PUSH_WORDS,
                ROWS_PAD=triton.next_power_of_2(self.max_rows),
                SAMPLED=sampled,
            )
            _wait_kernel[(1,)](self.arrival, self.calls, NRANKS=g)
            if use_fused_gumbel:
                p3 = self.params[:total_rows]
                self._g_temps[:total_rows].copy_(p3[:, 0].to(torch.int32).view(torch.float32))
                self._g_seeds[:total_rows].copy_(p3[:, 1])
                self._g_offsets[:total_rows].copy_(p3[:, 2])
        self._fused_argmax_active = False
        self._fused_gumbel_active = False
        if use_native:
            assert self._local_keys is not None
            torch.ops.trtllm.bf16_head_argmax_keys_sm103(
                self.rows[:total_rows],
                self.weight,
                self.local_vocab,
                self.vocab_offset,
                self._local_keys,
            )
            self._fused_argmax_active = True
            return self.slice_logits[:total_rows, :0]
        if use_fused:
            assert self._local_keys is not None
            from ..kernels.blackwell.argmax_epilogue import bf16_head_argmax_keys

            bf16_head_argmax_keys(
                self.rows[:total_rows],
                self.weight,
                self._local_keys,
                valid_n=self.local_vocab,
                vocab_offset=self.vocab_offset,
            )
            self._fused_argmax_active = True
            return self.slice_logits[:total_rows, :0]
        if use_fused_gumbel:
            assert self._local_keys is not None
            from ..kernels.blackwell.argmax_epilogue import bf16_head_gumbel_keys

            bf16_head_gumbel_keys(
                self.rows[:total_rows],
                self.weight,
                self._g_temps[:total_rows],
                self._g_seeds[:total_rows],
                self._g_offsets[:total_rows],
                self._local_keys,
                valid_n=self.local_vocab,
                vocab_offset=self.vocab_offset,
            )
            self._fused_gumbel_active = True
            return self.slice_logits[:total_rows, :0]
        out = self.slice_logits[:total_rows]
        torch.mm(self.rows[:total_rows], self.weight.t(), out=out)
        return out

    def sample(self, slice_logits: torch.Tensor) -> torch.Tensor:
        """This rank's ``R`` tokens from every member's slice of the call's logits; the rows' sampling
        parameters came with :meth:`logits`."""
        count = self._count
        g = self.group_size
        total = g * count
        params = self.params[:total]
        fused_keys = (
            self._fused_argmax_active or self._fused_gumbel_active
        ) and slice_logits.shape[1] == 0
        self._fused_argmax_active = False
        self._fused_gumbel_active = False
        if fused_keys:
            _publish_argmax_keys_kernel[(triton.cdiv(total, 128),)](
                self._local_keys,
                self.calls,
                self.peers,
                self.layout["stats"],
                g * self.max_rows,
                self.rank,
                total,
                NRANKS=g,
                BLOCK=128,
            )
        elif _GSS_1CTA and total >= 512:
            _slice_stats_1cta_kernel[(total,)](
                slice_logits,
                slice_logits.stride(0),
                params,
                self.part_a,
                self.part_b,
                self.calls,
                self.peers,
                self.layout["stats"],
                g * self.max_rows,
                self.local_vocab,
                self.vocab_offset,
                self.num_chunks,
                self.rank,
                GREEDY_TEMPERATURE_THRESHOLD,
                NRANKS=g,
                BLOCK=_BLOCK,
                NO_INDEX=_NO_INDEX,
                num_warps=4,
            )
        else:
            _slice_stats_kernel[(total, self.num_chunks)](
                slice_logits,
                slice_logits.stride(0),
                params,
                self.part_a,
                self.part_b,
                self.row_tickets,
                self.calls,
                self.peers,
                self.layout["stats"],
                g * self.max_rows,
                self.local_vocab,
                self.vocab_offset,
                self.num_chunks,
                self.rank,
                GREEDY_TEMPERATURE_THRESHOLD,
                NRANKS=g,
                BLOCK=_BLOCK,
                CHUNKS_PAD=self.chunks_pad,
                NO_INDEX=_NO_INDEX,
            )
        out = torch.empty((count,), dtype=torch.int64, device=slice_logits.device)
        _select_kernel[(total,)](
            slice_logits,
            slice_logits.stride(0),
            params,
            self.part_a,
            self.part_b,
            self.stats,
            self.peers,
            self.layout["tokens"],
            out,
            self.calls,
            count,
            g * self.max_rows,
            self.local_vocab,
            self.vocab_offset,
            self.num_chunks,
            self.rank,
            GREEDY_TEMPERATURE_THRESHOLD,
            NRANKS=g,
            BLOCK=_BLOCK,
            CHUNKS_PAD=self.chunks_pad,
            FUSED_KEYS=fused_keys,
        )
        if self._sampled and not fused_keys:
            _collect_kernel[(count,)](
                params, self.tokens, out, self.calls, count, self.rank, GREEDY_TEMPERATURE_THRESHOLD
            )
        return out


class _DeviceArray:
    """A ``__cuda_array_interface__`` over raw device memory; torch keeps it alive with every tensor of it."""

    def __init__(self, ptr: int, shape: tuple, typestr: str):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (ptr, False),
            "version": 3,
        }


def _wrap(ptr: int, rows: int, row_bytes: int, dtype: torch.dtype) -> torch.Tensor:
    """A ``[rows, row_bytes // itemsize]`` tensor over raw device memory (bfloat16 through int16)."""
    typestr = "<i8" if dtype == torch.int64 else "<i2"
    width = row_bytes // (8 if dtype == torch.int64 else 2)
    return torch.as_tensor(_DeviceArray(ptr, (rows, width), typestr), device="cuda").view(dtype)


__all__ = ["GroupShardedVerify"]
