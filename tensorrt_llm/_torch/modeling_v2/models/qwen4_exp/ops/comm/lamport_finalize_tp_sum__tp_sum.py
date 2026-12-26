# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A decode MoE layer's finalize and its 4-rank TP sum in one CuTe DSL Lamport launch.

The trtllm-gen NVFP4 runner's un-finalized call returns this rank's FC2 rows `fc2` `[P, H]` bf16,
the routing weights `weights` `[T, K]` bf16 and the expanded -> permuted index `perm` `[T * K]`
int32 (-1: an expert of another rank). The runner's finalize forms this rank's partial

    partial[t] = bf16( sum_k  float(weights[t, k]) * float(fc2[perm[t * K + k]]) ),   perm >= 0,

in fp32 from 0, k in order, rounded once (`finalizeKernel`); `lamport_tp_sum` then sums the four
partials. This launch forms the same partial in each CTA (a bf16 x bf16 product is exact in fp32,
so the fused multiply-add and the separate one give the same bits) and runs `lamport_tp_sum`'s
publish / poll / sum on it, over `lamport_tp_sum`'s slot buffers and slot counters. The two
launches therefore share one call sequence; the result is bitwise `lamport_tp_sum(finalize(...))`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm import lamport_tp_sum__tp_sum as _lam

__all__ = ["LamportFinalizeTpSum", "build", "lamport_finalize_tp_sum", "reference_partial"]

#: Rows a launch serves at most (the decode MoE front end's reach).
MAX_ROWS = 16


@dsl_user_op
def _ld_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _lam._asm(T.i32(), [_lam._v(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _ld_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """The bf16 at `addr` widened to fp32 (exact)."""
    return Float32(
        _lam._asm(
            T.f32(),
            [_lam._v(addr, loc, ip)],
            "{\n.reg .b16 h;\n.reg .b32 t;\nld.global.b16 h, [$1];\n"
            "cvt.u32.u16 t, h;\nshl.b32 t, t, 16;\nmov.b32 $0, t;\n}\n",
            "=f,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _max0(p: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_lam._asm(T.i32(), [_lam._v(p, loc, ip)], "max.s32 $0, $1, 0;", "=r,r", loc, ip))


@dsl_user_op
def _fma_keep(acc: Float32, w: Float32, x: Float32, p: Int32, *, loc=None, ip=None) -> Float32:
    """`fma(w, x, acc)` where `p >= 0`, else `acc` (the runner skips an entry of -1)."""
    return Float32(
        _lam._asm(
            T.f32(),
            [_lam._v(acc, loc, ip), _lam._v(w, loc, ip), _lam._v(x, loc, ip), _lam._v(p, loc, ip)],
            "{\n.reg .pred q;\n.reg .f32 t;\nsetp.ge.s32 q, $4, 0;\n"
            "fma.rn.f32 t, $2, $3, $1;\nselp.f32 $0, t, $1, q;\n}\n",
            "=f,f,f,f,r",
            loc,
            ip,
        )
    )


def _finalize_partial(k, fc2, fc2_row_bytes, perm, wts, row, col):
    """This rank's finalized vector of (row, col..col+7), -0.0 lanes as +0.0 (`_plain_partial`'s
    form of the runner's finalize output)."""
    acc = [Float32(0.0) for _ in range(8)]
    for j in range(k.top_k):
        e = Int64(row) * Int64(k.top_k) + Int64(j)
        p = _ld_b32(perm + e * Int64(4))
        w = _ld_bf16_f32(wts + e * Int64(2))
        words = _lam._ld_v4(fc2 + Int64(_max0(p)) * fc2_row_bytes + Int64(col) * Int64(2))
        for q in range(4):
            lo, hi = _lam._unpack_bf16x2(words[q])
            acc[2 * q] = _fma_keep(acc[2 * q], w, lo, p)
            acc[2 * q + 1] = _fma_keep(acc[2 * q + 1], w, hi, p)
    return [_lam._sanitize(_lam._pack_bf16x2(acc[2 * q], acc[2 * q + 1])) for q in range(4)]


class _Kernel:
    """`lamport_tp_sum`'s launch with the finalize in place of the partial's load."""

    def __init__(self, rank: int, hidden: int, buf_rows: int, top_k: int, use_pdl: bool, early):
        assert hidden % _lam.CHUNK == 0 and 0 <= rank < _lam.WORLD, (hidden, rank)
        self.rank = int(rank)
        self.world = _lam.WORLD
        self.hidden = int(hidden)
        self.chunk = _lam.CHUNK
        self.threads = _lam.CHUNK // 8
        self.buf_rows = int(buf_rows)
        self.top_k = int(top_k)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)

    @cute.jit
    def __call__(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        perm: Int64,
        wts: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        counters: Int64,
        state: cute.Tensor,
        num_rows: Int32,
        stream: CUstream,
    ):
        self.kernel(fc2, fc2_row_bytes, perm, wts, out, b0, b1, b2, b3, counters, state).launch(
            grid=[self.hidden // self.chunk, num_rows, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        perm: Int64,
        wts: Int64,
        out: Int64,
        b0: Int64,
        b1: Int64,
        b2: Int64,
        b3: Int64,
        counters: Int64,
        state_tensor: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        bufs = [b0, b1, b2, b3]
        counter = counters + Int64(row * Int32(self.hidden // self.chunk) + cta) * Int64(4)
        slot = _lam._ld_b32_volatile(counter)
        local = _finalize_partial(self, fc2, fc2_row_bytes, perm, wts, row, col)
        _lam._publish(self, local, bufs, slot, row, col)
        if cutlass.const_expr(self.use_pdl and not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        _lam._reduce_store_clean(self, local, bufs, slot, row, col, out)
        cute.arch.sync_threads()
        _lam._st_next_slot(counter, slot, tidx)


_COMPILED: dict = {}


def _compile(rank, hidden, buf_rows, top_k, use_pdl, early):
    key = (int(rank), int(hidden), int(buf_rows), int(top_k), bool(use_pdl), bool(early))
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _Kernel(rank, hidden, buf_rows, top_k, use_pdl, early)
        z64, z32 = Int64(0), Int32(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64, z64, z64, z64, z64, z64, z64, z64, z64, z64, state_fake, z32,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )  # fmt: skip
        _COMPILED[key] = fn
    return fn


@dataclass
class LamportFinalizeTpSum:
    """The finalize-and-sum launch over `lam`'s slot buffers and counters."""

    lam: _lam.LamportTpSum
    top_k: int
    max_rows: int
    fn: object

    def takes(self, fc2: torch.Tensor, weights: torch.Tensor, perm: torch.Tensor) -> bool:
        rows = weights.shape[0] if weights.dim() == 2 else 0
        return (
            1 <= rows <= self.max_rows
            and fc2.dtype == torch.bfloat16
            and fc2.dim() == 2
            and fc2.shape[1] == self.lam.hidden
            and fc2.stride(1) == 1
            and (fc2.stride(0) * 2) % 16 == 0
            and fc2.data_ptr() % 16 == 0
            and weights.dtype == torch.bfloat16
            and weights.is_contiguous()
            and weights.shape[1] == self.top_k
            and perm.dtype == torch.int32
            and perm.is_contiguous()
            and perm.numel() >= rows * self.top_k
        )


def build(lam: _lam.LamportTpSum, top_k: int, use_pdl: bool, early: bool = True):
    """Compile this rank's launch over `lam` (no collective: the buffers are `lam`'s)."""
    rows = min(MAX_ROWS, lam.max_rows)
    fn = _compile(lam.rank, lam.hidden, lam.max_rows, top_k, use_pdl, early)
    return LamportFinalizeTpSum(lam, int(top_k), rows, fn)


def lamport_finalize_tp_sum(
    fc2: torch.Tensor, weights: torch.Tensor, perm: torch.Tensor, fin: LamportFinalizeTpSum
) -> torch.Tensor:
    """`lamport_tp_sum(finalize(fc2, weights, perm))` in one launch; a TP collective."""
    lam = fin.lam
    rows = int(weights.shape[0])
    out = torch.empty((rows, lam.hidden), dtype=torch.bfloat16, device=fc2.device)
    fin.fn(
        fc2.data_ptr(),
        fc2.stride(0) * 2,
        perm.data_ptr(),
        weights.data_ptr(),
        out.data_ptr(),
        *lam.peers,
        lam.counters.data_ptr(),
        lam.state,
        rows,
    )
    return out


def reference_partial(fc2: torch.Tensor, weights: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """The runner's finalize: fp32 from 0, k in order, entries of -1 skipped, rounded once."""
    rows, top_k = weights.shape
    acc = torch.zeros((rows, fc2.shape[1]), dtype=torch.float32, device=fc2.device)
    p = perm[: rows * top_k].view(rows, top_k).long()
    for j in range(top_k):
        keep = (p[:, j] >= 0).unsqueeze(1)
        term = weights[:, j : j + 1].float() * fc2[p[:, j].clamp_min(0)].float()
        acc = torch.where(keep, acc + term, acc)
    return acc.to(torch.bfloat16)


def self_check(fin: LamportFinalizeTpSum, mapping, seed: int = 5151) -> list:
    """Compare the launch with `lamport_tp_sum(reference_partial(...))` on every row count it
    serves; a TP collective (both launches run in the same order on every rank). Returns this
    rank's differing lanes per row count."""
    dev = torch.device("cuda", torch.cuda.current_device())
    lam, k = fin.lam, fin.top_k
    diffs = []
    for rows in range(1, fin.max_rows + 1):
        g = torch.Generator(device=dev).manual_seed(seed * 131 + rows * 7 + lam.rank)
        # Row 0 is NaN and only the dropped entries (-1) would read it: the skip is exact.
        fc2 = torch.randn((rows * k + 1, lam.hidden), generator=g, device=dev).to(torch.bfloat16)
        fc2[0] = float("nan")
        order = torch.randperm(rows * k, generator=g, device=dev).to(torch.int32) + 1
        drop = torch.rand(rows * k, generator=g, device=dev) < 0.7
        perm = torch.where(drop, torch.full_like(order, -1), order).contiguous()
        w = torch.rand((rows, k), generator=g, device=dev).to(torch.bfloat16).contiguous()
        got = lamport_finalize_tp_sum(fc2, w, perm, fin)
        want = _lam._launch(reference_partial(fc2, w, perm), lam)
        diffs.append(int((got.view(torch.int16) != want.view(torch.int16)).sum()))
    torch.cuda.synchronize(dev)
    return diffs
