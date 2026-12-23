# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wide residual stream update, reads and their RMSNorms in one launch.

The decoder keeps ``S`` FP32 residual streams per token. A block first applies the pending
write (``streams * retain + update * write``, one FMA after the rounded retain, as
``torch.addcmul``), then mixes the streams with each read's factors, rounds the mix to BF16
and normalizes it as ``rms_norm`` does. The update may come in two BF16 parts, which are
added and rounded to BF16 first, as the eager ``a + b`` does.

A cluster of ``split`` CTAs owns a token row. Each CTA takes, out of every 32 consecutive
four-element vectors, its own run of ``32 / split``. ATen's row sum gives thread t the vectors
t, t + block, ... and adds pairs at offsets that are multiples of 32 before its last warp,
so each CTA adds its share exactly as ATen does; the 32 values for that last warp are
exchanged through distributed shared memory. Short decode batches use several CTAs per row,
long prefill batches one.
"""

import functools
import os
from collections.abc import Sequence
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32

from ..rubin_tcgen05 import device_sm_count, is_sm107
from . import act_quant
from .act_quant import (
    NONE,
    NVFP4,
    QuantConstants,
    quantize_vector,
    store_codes,
    store_scale,
    zero_scale_pad,
)
from .aten_reduce import VECTOR, mean_factor, vectorized_row_block
from .ptx_math import (
    ENABLE_PDL,
    add_rn,
    cluster_address,
    fma_rn,
    mul_rn,
    rsqrt_approx,
    store_cluster_f32,
)
from .rms_norm import accumulate_squares, combine_lanes, normalize_into

# Diagnostic A/B switches (default on): control SM107 wide-residual block sizing and register kernel.
_SM107_FAST_WR = os.environ.get("TLLM_SHORTCUT_SM107_FAST_WR", "1") == "1"
_SM107_WR_REG = os.environ.get("TLLM_SHORTCUT_SM107_WR_REG", "1") == "1"
_SM107_WR_REG_MIN_M = int(os.environ.get("TLLM_SHORTCUT_SM107_WR_REG_MIN_M", "48"))
_SM107_WR_REG_MAX_M = int(os.environ.get("TLLM_SHORTCUT_SM107_WR_REG_MAX_M", "512"))
_SM107_WR_REG_LARGE_BLOCK = int(os.environ.get("TLLM_SHORTCUT_SM107_WR_REG_LARGE_BLOCK", "512"))

_SMEM_LIMIT = 40 * 1024
# Vectors per thread whose loads are issued together in the stream pass.
_LOAD_BATCH = 4


def row_split(tokens: int) -> int:
    """CTAs per token row: largest power-of-2 split that fits 1 wave on the current device."""
    sms = device_sm_count()
    if sms >= 192 and tokens * 8 <= sms:
        return 8
    if tokens * 4 <= sms:
        return 4
    return 2 if tokens * 2 <= sms else 1


def mix_groups(tokens: int, broadcast: bool, streams: int) -> tuple[tuple[int, ...], ...]:
    """The addition order of the reference's FP32 ``torch.matmul(factors, streams)``.

    Each group is an FMA chain from +0 over its streams; the groups' sums are then added left
    to right. cuBLAS picks its batched GEMV by the row count, and a stride-0 stream axis (the
    embedding before the first write) folds into one matrix-vector product. These are the
    orders of those kernels on GB300 for the stream count handled below; other stream counts
    use one chain.
    """
    if streams != 3:
        return (tuple(range(streams)),)
    if not broadcast:
        return ((0, 1), (2,)) if 2 <= tokens <= 4 else ((0, 1, 2),)
    if tokens == 1:
        return ((0,), (2,), (1,))
    if 7 <= tokens <= 124:
        return ((0, 1), (2,))
    return ((0, 2), (1,))


class WideResidualKernel:
    def __init__(
        self,
        hidden: int,
        streams: int,
        has_write: bool,
        store: bool,
        broadcast: bool,
        num_reads: int,
        block: int,
        split: int,
        groups: tuple[tuple[int, ...], ...],
        update_parts: int = 1,
        quants: tuple[int, ...] = (NONE, NONE),
        skip_bf16: tuple[bool, ...] = (False, False),
    ):
        assert num_reads in (1, 2) and hidden % VECTOR == 0 and update_parts in (1, 2)
        assert split in (1, 2, 4, 8) and block % 32 == 0
        self.hidden = hidden
        self.n = streams
        self.has_write = has_write
        self.store = store and has_write
        self.broadcast = broadcast
        self.num_reads = num_reads
        self.split = split
        self.groups = groups
        self.update_parts = update_parts if has_write else 0
        # Per read: NONE, or the projection format its output is also written in.
        self.quants = tuple(quants[:num_reads])
        self.skip_bf16 = tuple(
            bool(skip_bf16[r]) and self.quants[r] != NONE for r in range(num_reads)
        )
        assert all(q == NONE for q in self.quants) or hidden % 64 == 0
        self.padded_cols = act_quant.padded_scale_cols(hidden)
        self.run = 32 // split
        self.vectors = hidden // VECTOR
        # Vector slots per CTA, and ATen threads of the row sum per CTA.
        self.slots = -(-self.vectors // 32) * self.run
        self.lanes = block // split
        self.threads = max(128, self.lanes)
        self.iters = -(-self.slots // self.threads)
        self.sum_iters = -(-self.slots // self.lanes)
        # Whether every slot below ``slots`` holds a vector of the row.
        self.dense = self.vectors % 32 == 0

    def _all_valid(self, first_past: int) -> bool:
        """Whether slots below ``first_past`` are all statically in the row."""
        return self.dense and first_past <= self.slots

    def _vector(self, slot, rank):
        """The row's vector index held in local ``slot`` of cluster CTA ``rank``."""
        return (slot // self.run) * 32 + rank * self.run + slot % self.run

    @cute.jit
    def __call__(
        self,
        streams: cute.Tensor,
        update: Optional[cute.Tensor],
        update2: Optional[cute.Tensor],
        write_f: Optional[cute.Tensor],
        retain_f: Optional[cute.Tensor],
        new_streams: Optional[cute.Tensor],
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        read_f1: Optional[cute.Tensor],
        weight1: Optional[cute.Tensor],
        out1: Optional[cute.Tensor],
        q0: Optional[cute.Tensor],
        q0_data: Optional[cute.Tensor],
        q0_sf: Optional[cute.Tensor],
        q1: Optional[cute.Tensor],
        q1_data: Optional[cute.Tensor],
        q1_sf: Optional[cute.Tensor],
        factor: Float32,
        eps: Float32,
        stream,
    ):
        self.kernel(
            streams,
            update,
            update2,
            write_f,
            retain_f,
            new_streams,
            read_f0,
            weight0,
            out0,
            read_f1,
            weight1,
            out1,
            q0,
            q0_data,
            q0_sf,
            q1,
            q1_data,
            q1_sf,
            factor,
            eps,
        ).launch(
            grid=[streams.shape[0] * self.split, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.split, 1, 1] if cutlass.const_expr(self.split > 1) else None,
            stream=stream,
            use_pdl=ENABLE_PDL,
        )

    def _mix(self, xs, f, i):
        """One element of a read: the sum over streams k of ``f[k] * xs[k][i]``."""
        total = None
        for group in self.groups:
            acc = Float32(0.0)
            for k in group:
                acc = fma_rn(f[k], xs[k][i], acc)
            total = acc if total is None else add_rn(total, acc)
        return total

    def _fragments(self):
        """Registers for one vector of each stream read and of the update."""
        loads = 1 if self.broadcast else self.n
        frags = [cute.make_rmem_tensor((VECTOR,), Float32) for _ in range(loads)]
        for _ in range(self.update_parts):
            frags.append(cute.make_rmem_tensor((VECTOR,), BFloat16))
        return frags

    def _load(self, j, s_vecs, u_vecs, frags):
        loads = 1 if self.broadcast else self.n
        for k in range(loads):
            cute.autovec_copy(s_vecs[(None, k * self.vectors + j)], frags[k])
        for part in range(self.update_parts):
            cute.autovec_copy(u_vecs[part][(None, j)], frags[loads + part])

    def _finish(self, slot, j, frags, n_vecs, m_vecs, factors, gains, keeps):
        """Update one vector of every stream, store it and round each read's mix to BF16."""
        loads = 1 if self.broadcast else self.n
        xs = []
        for k in range(self.n):
            frag = cute.make_rmem_tensor((VECTOR,), Float32)
            frag.store(frags[0 if self.broadcast else k].load())
            xs.append(frag)
        if self.has_write:
            u = cute.make_rmem_tensor((VECTOR,), Float32)
            u.store(frags[loads].load().to(Float32))
            if self.update_parts == 2:
                second = cute.make_rmem_tensor((VECTOR,), Float32)
                second.store(frags[loads + 1].load().to(Float32))
                for e in range(VECTOR):
                    u[e] = add_rn(u[e], second[e])
                u.store(u.load().to(BFloat16).to(Float32))
            for k in range(self.n):
                for e in range(VECTOR):
                    # addcmul: one FMA of the update onto the rounded retained stream.
                    xs[k][e] = fma_rn(u[e], gains[k], mul_rn(xs[k][e], keeps[k]))
                if self.store:
                    cute.autovec_copy(xs[k], n_vecs[(None, k * self.vectors + j)])
        for r in range(self.num_reads):
            mix = cute.make_rmem_tensor((VECTOR,), Float32)
            for e in range(VECTOR):
                mix[e] = self._mix(xs, factors[r], e)
            rounded = cute.make_rmem_tensor((VECTOR,), BFloat16)
            rounded.store(mix.load().to(BFloat16))
            cute.autovec_copy(rounded, m_vecs[r][(None, slot)])

    def _lane_sums(self, m_vecs, partial, lane):
        """ATen's per-thread sums, kept in registers, when every step holds a vector."""
        sums = [[Float32(0.0)] * VECTOR for _ in range(self.num_reads)]
        for step in range(self.sum_iters):
            for r in range(self.num_reads):
                raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
                cute.autovec_copy(m_vecs[r][(None, lane + step * self.lanes)], raw)
                values = cute.make_rmem_tensor((VECTOR,), Float32)
                values.store(raw.load().to(Float32))
                for i in range(VECTOR):
                    sums[r][i] = add_rn(sums[r][i], mul_rn(values[i], values[i]))
        for r in range(self.num_reads):
            total = sums[r][0]
            for i in range(1, VECTOR):
                total = add_rn(total, sums[r][i])
            partial[r, lane] = total

    def _add_squares(self, accs, m_vecs, slot):
        for r in range(self.num_reads):
            raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
            cute.autovec_copy(m_vecs[r][(None, slot)], raw)
            values = cute.make_rmem_tensor((VECTOR,), Float32)
            values.store(raw.load().to(Float32))
            accumulate_squares(accs[r], values)

    def _store(self, m_vecs, slot, inv, w_vecs, o_vecs, j, weight, result, store_bf16: bool = True):
        raw = cute.make_rmem_tensor((VECTOR,), BFloat16)
        cute.autovec_copy(m_vecs[(None, slot)], raw)
        normalize_into(result, raw.load().to(Float32), inv, w_vecs, j, weight)
        if cutlass.const_expr(store_bf16):
            cute.autovec_copy(result, o_vecs[(None, j)])

    def _quantize(self, qc, result):
        """Codes of the thread's output vector; every lane of the warp takes part."""
        values = cute.make_rmem_tensor((VECTOR,), Float32)
        values.store(result.load().to(Float32))
        return quantize_vector(qc, values)

    @cute.kernel
    def kernel(
        self,
        streams: cute.Tensor,
        update: Optional[cute.Tensor],
        update2: Optional[cute.Tensor],
        write_f: Optional[cute.Tensor],
        retain_f: Optional[cute.Tensor],
        new_streams: Optional[cute.Tensor],
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        read_f1: Optional[cute.Tensor],
        weight1: Optional[cute.Tensor],
        out1: Optional[cute.Tensor],
        q0: Optional[cute.Tensor],
        q0_data: Optional[cute.Tensor],
        q0_sf: Optional[cute.Tensor],
        q1: Optional[cute.Tensor],
        q1_data: Optional[cute.Tensor],
        q1_sf: Optional[cute.Tensor],
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        rank = cta % self.split
        smem = cutlass.utils.SmemAllocator()
        width = self.slots * VECTOR
        mixed = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((self.num_reads, width), stride=(width, 1)),
            byte_alignment=16,
        )
        partial = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_reads, self.lanes), stride=(self.lanes, 1)),
            byte_alignment=16,
        )
        gather = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_reads, 32), stride=(32, 1)), byte_alignment=16
        )
        scale = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_reads,)), byte_alignment=16
        )

        reads = [(read_f0, weight0, out0)]
        if cutlass.const_expr(self.num_reads == 2):
            reads.append((read_f1, weight1, out1))
        # Parameters do not depend on the kernel before: load them ahead of the PDL wait.
        factors = [[Float32(f[k]) for k in range(self.n)] for f, _, _ in reads]
        gains, keeps, u_vecs, n_vecs = None, None, None, None
        if cutlass.const_expr(self.has_write):
            gains = [Float32(write_f[k]) for k in range(self.n)]
            keeps = [Float32(retain_f[k]) for k in range(self.n)]
        w_vecs = [cute.zipped_divide(w, (VECTOR,)) for _, w, _ in reads]
        weights = [[None] * self.iters for _ in range(self.num_reads)]
        for it in cutlass.range_constexpr(self.iters):
            if cutlass.const_expr(self._all_valid((it + 1) * self.threads)):
                jw = self._vector(tid + it * self.threads, rank)
                for rw in cutlass.range_constexpr(self.num_reads):
                    wfrag = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    cute.autovec_copy(w_vecs[rw][(None, jw)], wfrag)
                    weights[rw][it] = wfrag
        quantized = [(q0, q0_data, q0_sf), (q1, q1_data, q1_sf)][: self.num_reads]
        qcs = [
            QuantConstants(kind, quantized[rq][0]) if kind != NONE else None
            for rq, kind in enumerate(self.quants)
        ]
        if cutlass.const_expr(ENABLE_PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        s_vecs = cute.zipped_divide(streams[row, None], (VECTOR,))
        m_vecs = [cute.zipped_divide(mixed[r, None], (VECTOR,)) for r in range(self.num_reads)]
        if cutlass.const_expr(self.has_write):
            u_vecs = [
                cute.zipped_divide(part[row, None], (VECTOR,))
                for part in (update, update2)[: self.update_parts]
            ]
            if cutlass.const_expr(self.store):
                n_vecs = cute.zipped_divide(new_streams[row, None], (VECTOR,))

        # Every thread moves whole vectors: update and store the streams, round each mix.
        # Loads of a batch of vectors go out before any of its stores.
        for batch in cutlass.range_constexpr(-(-self.iters // _LOAD_BATCH)):
            count = min(_LOAD_BATCH, self.iters - batch * _LOAD_BATCH)
            held = []
            for k in cutlass.range_constexpr(count):
                it = batch * _LOAD_BATCH + k
                m = tid + it * self.threads
                j = self._vector(m, rank)
                frags = self._fragments()
                if cutlass.const_expr(self._all_valid((it + 1) * self.threads)) or j < self.vectors:
                    self._load(j, s_vecs, u_vecs, frags)
                held.append((it, m, j, frags))
            for k in cutlass.range_constexpr(count):
                it, m, j, frags = held[k]
                if cutlass.const_expr(self._all_valid((it + 1) * self.threads)) or j < self.vectors:
                    self._finish(m, j, frags, n_vecs, m_vecs, factors, gains, keeps)
        cute.arch.sync_threads()

        # ATen's per-thread sums of the squared BF16 mix: lane u stands for ATen thread
        # t(u), whose vectors t, t + block, ... are this CTA's slots u, u + lanes, ...
        if cutlass.const_expr(self._all_valid(self.sum_iters * self.lanes)):
            # Every step holds a vector: one region, sums in registers.
            if cutlass.const_expr(self.lanes == self.threads) or tid < self.lanes:
                self._lane_sums(m_vecs, partial, tid)
        else:
            accs = []
            for r in cutlass.range_constexpr(self.num_reads):
                acc = cute.make_rmem_tensor((VECTOR,), Float32)
                acc.fill(0.0)
                accs.append(acc)
            for step in cutlass.range_constexpr(self.sum_iters):
                ms = tid + step * self.lanes
                if cutlass.const_expr(self.lanes == self.threads) or tid < self.lanes:
                    if (
                        cutlass.const_expr(self._all_valid((step + 1) * self.lanes))
                        or self._vector(ms, rank) < self.vectors
                    ):
                        self._add_squares(accs, m_vecs, ms)
            if cutlass.const_expr(self.lanes == self.threads) or tid < self.lanes:
                for rs in cutlass.range_constexpr(self.num_reads):
                    partial[rs, tid] = combine_lanes(accs[rs])
        # ATen's shared-memory tree: offsets lanes / 2 ... run here are block / 2 ... 32.
        for level in cutlass.range_constexpr((self.lanes // self.run).bit_length() - 1):
            offset = (self.lanes // 2) >> level
            cute.arch.sync_threads()
            for r in cutlass.range_constexpr(self.num_reads):
                if tid < offset:
                    partial[r, tid] = add_rn(partial[r, tid], partial[r, tid + offset])
        cute.arch.sync_threads()
        # Slots below ``run`` now hold ATen's last-warp values t = rank * run + u.
        if cutlass.const_expr(self.split > 1):
            if tid < 32:
                peer = tid // self.run
                own = tid % self.run
                for ri in cutlass.range_constexpr(self.num_reads):
                    slot = gather.iterator + (ri * 32 + rank * self.run + own)
                    store_cluster_f32(cluster_address(slot, peer), partial[ri, own])
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            last = gather
        else:
            last = partial
        if tid < 32:
            for rj in cutlass.range_constexpr(self.num_reads):
                row_sum = last[rj, tid]
                for hop in cutlass.range_constexpr(5):
                    row_sum = add_rn(
                        row_sum, cute.arch.shuffle_sync_down(row_sum, offset=16 >> hop)
                    )
                if tid == 0:
                    scale[rj] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
        cute.arch.sync_threads()

        for r in cutlass.range_constexpr(self.num_reads):
            inv = scale[r]
            o_vecs = cute.zipped_divide(reads[r][2][row, None], (VECTOR,))
            kind = self.quants[r]
            write_bf16 = not self.skip_bf16[r]
            for it in cutlass.range_constexpr(self.iters):
                mo = tid + it * self.threads
                jo = self._vector(mo, rank)
                full = self._all_valid((it + 1) * self.threads)
                # Threads past the row's end keep zeros: the quantizer's block maximum reads them.
                result = cute.make_rmem_tensor((VECTOR,), BFloat16)
                result.fill(0.0)
                if cutlass.const_expr(full):
                    self._store(
                        m_vecs[r],
                        mo,
                        inv,
                        w_vecs[r],
                        o_vecs,
                        jo,
                        weights[r][it],
                        result,
                        store_bf16=write_bf16,
                    )
                else:
                    if jo < self.vectors:
                        self._store(
                            m_vecs[r],
                            mo,
                            inv,
                            w_vecs[r],
                            o_vecs,
                            jo,
                            weights[r][it],
                            result,
                            store_bf16=write_bf16,
                        )
                if cutlass.const_expr(kind != NONE):
                    code, byte = self._quantize(qcs[r], result)
                    if cutlass.const_expr(full) or jo < self.vectors:
                        store_codes(kind, quantized[r][1], row, jo, code)
                        if cutlass.const_expr(kind == NVFP4):
                            if jo % 4 == 0:
                                store_scale(quantized[r][2], row, jo, self.padded_cols, byte)
            if cutlass.const_expr(kind == NVFP4):
                rows = streams.shape[0]
                zero_scale_pad(
                    quantized[r][2],
                    rows,
                    self.padded_cols,
                    cta * self.threads + tid,
                    rows * (self.split * self.threads),
                )


WideResidualKernel.kernel.set_name_prefix(
    WideResidualKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile(
    hidden: int,
    streams: int,
    has_write: bool,
    store: bool,
    broadcast: bool,
    num_reads: int,
    block: int,
    split: int,
    groups: tuple[tuple[int, ...], ...],
    update_parts: int,
    quants: tuple[int, ...],
    skip_bf16: tuple[bool, ...] = (False, False),
):
    # Sizes stay symbolic in the compiled signature (and kernel name); the kernel object
    # carries the widths it loops over.
    rows, width, wide, count = (
        cute.sym_int(),
        cute.sym_int(divisibility=VECTOR),
        cute.sym_int(divisibility=VECTOR),
        cute.sym_int(),
    )

    def matrix(dtype, cols, align):
        return cute.runtime.make_fake_tensor(
            dtype,
            (rows, cols),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=align,
        )

    def vector(dtype, size):
        return cute.runtime.make_fake_compact_tensor(dtype, (size,), assumed_align=8)

    def read():
        return (vector(Float32, count), vector(BFloat16, width), matrix(BFloat16, width, 8))

    write = (
        (
            matrix(BFloat16, width, 8),
            matrix(BFloat16, width, 8) if update_parts == 2 else None,
            vector(Float32, count),
            vector(Float32, count),
        )
        if has_write
        else (None, None, None, None)
    )

    def quantized(kind):
        if kind == NONE:
            return (None, None, None)
        code_type = Int32 if kind == act_quant.FP8 else cutlass.Int16
        return (
            cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                code_type, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
            ),
            cute.runtime.make_fake_compact_tensor(cutlass.Int8, (cute.sym_int(),), assumed_align=4)
            if kind == NVFP4
            else None,
        )

    kernel = WideResidualKernel(
        hidden,
        streams,
        has_write,
        store,
        broadcast,
        num_reads,
        block,
        split,
        groups,
        update_parts,
        quants,
        skip_bf16,
    )
    return cute.compile(
        kernel,
        matrix(Float32, width if broadcast else wide, 16),
        *write,
        matrix(Float32, wide, 16) if store and has_write else None,
        *read(),
        *(read() if num_reads == 2 else (None, None, None)),
        *quantized(quants[0]),
        *quantized(quants[1]),
        Float32(1.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


class WideResidualRegKernel(WideResidualKernel):
    """Register-resident WideResidualKernel when lanes == threads and iters <= 4.

    Eliminates the mixed SMEM buffer, post-mix CTA barrier, and SMEM re-reads
    while preserving exact ATen FP32 reduction order and bit-exact outputs.
    """

    def __init__(self, *args, load_batch: int = _LOAD_BATCH, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.lanes == self.threads and self._all_valid(self.iters * self.threads)
        self.load_batch = load_batch

    def _finish_reg(self, j, frags, n_vecs, factors, gains, keeps, sums):
        loads = 1 if self.broadcast else self.n
        xs = []
        for k in range(self.n):
            frag = cute.make_rmem_tensor((VECTOR,), Float32)
            frag.store(frags[0 if self.broadcast else k].load())
            xs.append(frag)
        if self.has_write:
            u = cute.make_rmem_tensor((VECTOR,), Float32)
            u.store(frags[loads].load().to(Float32))
            if self.update_parts == 2:
                second = cute.make_rmem_tensor((VECTOR,), Float32)
                second.store(frags[loads + 1].load().to(Float32))
                for e in range(VECTOR):
                    u[e] = add_rn(u[e], second[e])
                u.store(u.load().to(BFloat16).to(Float32))
            for k in range(self.n):
                for e in range(VECTOR):
                    xs[k][e] = fma_rn(u[e], gains[k], mul_rn(xs[k][e], keeps[k]))
                if self.store:
                    cute.autovec_copy(xs[k], n_vecs[(None, k * self.vectors + j)])
        out_rounded = []
        for r in range(self.num_reads):
            mix = cute.make_rmem_tensor((VECTOR,), Float32)
            for e in range(VECTOR):
                mix[e] = self._mix(xs, factors[r], e)
            rounded = cute.make_rmem_tensor((VECTOR,), BFloat16)
            rounded.store(mix.load().to(BFloat16))
            values = cute.make_rmem_tensor((VECTOR,), Float32)
            values.store(rounded.load().to(Float32))
            for i in range(VECTOR):
                sums[r][i] = add_rn(sums[r][i], mul_rn(values[i], values[i]))
            out_rounded.append(rounded)
        return out_rounded

    @cute.kernel
    def kernel(
        self,
        streams: cute.Tensor,
        update,
        update2,
        write_f,
        retain_f,
        new_streams,
        read_f0: cute.Tensor,
        weight0: cute.Tensor,
        out0: cute.Tensor,
        read_f1,
        weight1,
        out1,
        q0,
        q0_data,
        q0_sf,
        q1,
        q1_data,
        q1_sf,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.split
        rank = cta % self.split
        smem = cutlass.memory.SmemAllocator()
        partial = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_reads, self.lanes), stride=(self.lanes, 1)),
            byte_alignment=16,
        )
        gather = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_reads, 32), stride=(32, 1)), byte_alignment=16
        )
        scale = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_reads,)), byte_alignment=16
        )

        reads = [(read_f0, weight0, out0)]
        if cutlass.const_expr(self.num_reads == 2):
            reads.append((read_f1, weight1, out1))
        factors = [[Float32(f[k]) for k in range(self.n)] for f, _, _ in reads]
        gains, keeps, u_vecs, n_vecs = None, None, None, None
        if cutlass.const_expr(self.has_write):
            gains = [Float32(write_f[k]) for k in range(self.n)]
            keeps = [Float32(retain_f[k]) for k in range(self.n)]
        w_vecs = [cute.zipped_divide(w, (VECTOR,)) for _, w, _ in reads]
        weights = [[None] * self.iters for _ in range(self.num_reads)]
        for it in cutlass.range_constexpr(self.iters):
            jw = self._vector(tid + it * self.threads, rank)
            for rw in cutlass.range_constexpr(self.num_reads):
                wfrag = cute.make_rmem_tensor((VECTOR,), BFloat16)
                cute.autovec_copy(w_vecs[rw][(None, jw)], wfrag)
                weights[rw][it] = wfrag
        quantized = [(q0, q0_data, q0_sf), (q1, q1_data, q1_sf)][: self.num_reads]
        qcs = [
            QuantConstants(kind, quantized[rq][0]) if kind != NONE else None
            for rq, kind in enumerate(self.quants)
        ]
        if cutlass.const_expr(ENABLE_PDL):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        s_vecs = cute.zipped_divide(streams[row, None], (VECTOR,))
        if cutlass.const_expr(self.has_write):
            u_vecs = [
                cute.zipped_divide(part[row, None], (VECTOR,))
                for part in (update, update2)[: self.update_parts]
            ]
            if cutlass.const_expr(self.store):
                n_vecs = cute.zipped_divide(new_streams[row, None], (VECTOR,))

        sums = [[Float32(0.0)] * VECTOR for _ in range(self.num_reads)]
        kept = [[None] * self.iters for _ in range(self.num_reads)]
        lb = self.load_batch
        for batch in cutlass.range_constexpr(-(-self.iters // lb)):
            count = min(lb, self.iters - batch * lb)
            held = []
            for k in cutlass.range_constexpr(count):
                it = batch * lb + k
                j = self._vector(tid + it * self.threads, rank)
                frags = self._fragments()
                self._load(j, s_vecs, u_vecs, frags)
                held.append((it, j, frags))
            for k in cutlass.range_constexpr(count):
                it, j, frags = held[k]
                out_r = self._finish_reg(j, frags, n_vecs, factors, gains, keeps, sums)
                for r in cutlass.range_constexpr(self.num_reads):
                    kept[r][it] = out_r[r]

        for r in cutlass.range_constexpr(self.num_reads):
            total = sums[r][0]
            for i in cutlass.range_constexpr(1, VECTOR):
                total = add_rn(total, sums[r][i])
            partial[r, tid] = total

        for level in cutlass.range_constexpr((self.lanes // self.run).bit_length() - 1):
            offset = (self.lanes // 2) >> level
            cute.arch.sync_threads()
            for r in cutlass.range_constexpr(self.num_reads):
                if tid < offset:
                    partial[r, tid] = add_rn(partial[r, tid], partial[r, tid + offset])
        cute.arch.sync_threads()

        if cutlass.const_expr(self.split > 1):
            if tid < 32:
                peer = tid // self.run
                own = tid % self.run
                for ri in cutlass.range_constexpr(self.num_reads):
                    slot = gather.iterator + (ri * 32 + rank * self.run + own)
                    store_cluster_f32(cluster_address(slot, peer), partial[ri, own])
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            last = gather
        else:
            last = partial
        if tid < 32:
            for rj in cutlass.range_constexpr(self.num_reads):
                row_sum = last[rj, tid]
                for hop in cutlass.range_constexpr(5):
                    row_sum = add_rn(
                        row_sum, cute.arch.shuffle_sync_down(row_sum, offset=16 >> hop)
                    )
                if tid == 0:
                    scale[rj] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
        cute.arch.sync_threads()

        for r in cutlass.range_constexpr(self.num_reads):
            inv = scale[r]
            o_vecs = cute.zipped_divide(reads[r][2][row, None], (VECTOR,))
            kind = self.quants[r]
            for it in cutlass.range_constexpr(self.iters):
                jo = self._vector(tid + it * self.threads, rank)
                result = cute.make_rmem_tensor((VECTOR,), BFloat16)
                result.fill(0.0)
                normalize_into(
                    result,
                    kept[r][it].load().to(Float32),
                    inv,
                    w_vecs[r],
                    jo,
                    weights[r][it],
                )
                if cutlass.const_expr(not self.skip_bf16[r]):
                    cute.autovec_copy(result, o_vecs[(None, jo)])
                if cutlass.const_expr(kind != NONE):
                    code, byte = self._quantize(qcs[r], result)
                    store_codes(kind, quantized[r][1], row, jo, code)
                    if cutlass.const_expr(kind == NVFP4):
                        if jo % 4 == 0:
                            store_scale(quantized[r][2], row, jo, self.padded_cols, byte)
            if cutlass.const_expr(kind == NVFP4):
                rows = streams.shape[0]
                zero_scale_pad(
                    quantized[r][2],
                    rows,
                    self.padded_cols,
                    cta * self.threads + tid,
                    rows * (self.split * self.threads),
                )


WideResidualRegKernel.kernel.set_name_prefix(
    WideResidualRegKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_reg(
    hidden: int,
    streams: int,
    has_write: bool,
    store: bool,
    broadcast: bool,
    num_reads: int,
    block: int,
    split: int,
    groups: tuple[tuple[int, ...], ...],
    update_parts: int,
    quants: tuple[int, ...],
    skip_bf16: tuple[bool, ...] = (False, False),
):
    rows, width, wide, count = (
        cute.sym_int(),
        cute.sym_int(divisibility=VECTOR),
        cute.sym_int(divisibility=VECTOR),
        cute.sym_int(),
    )

    def matrix(dtype, cols, align):
        return cute.runtime.make_fake_tensor(
            dtype,
            (rows, cols),
            stride=(cute.sym_int64(divisibility=VECTOR), 1),
            assumed_align=align,
        )

    def vector(dtype, size):
        return cute.runtime.make_fake_compact_tensor(dtype, (size,), assumed_align=8)

    def read():
        return (vector(Float32, count), vector(BFloat16, width), matrix(BFloat16, width, 8))

    write = (
        (
            matrix(BFloat16, width, 8),
            matrix(BFloat16, width, 8) if update_parts == 2 else None,
            vector(Float32, count),
            vector(Float32, count),
        )
        if has_write
        else (None, None, None, None)
    )

    def quantized(kind):
        if kind == NONE:
            return (None, None, None)
        code_type = Int32 if kind == act_quant.FP8 else cutlass.Int16
        return (
            cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
            cute.runtime.make_fake_tensor(
                code_type, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
            ),
            cute.runtime.make_fake_compact_tensor(cutlass.Int8, (cute.sym_int(),), assumed_align=4)
            if kind == NVFP4
            else None,
        )

    kernel = WideResidualRegKernel(
        hidden,
        streams,
        has_write,
        store,
        broadcast,
        num_reads,
        block,
        split,
        groups,
        update_parts,
        quants,
        skip_bf16,
    )
    return cute.compile(
        kernel,
        matrix(Float32, width if broadcast else wide, 16),
        *write,
        matrix(Float32, wide, 16) if store and has_write else None,
        *read(),
        *(read() if num_reads == 2 else (None, None, None)),
        *quantized(quants[0]),
        *quantized(quants[1]),
        Float32(1.0),
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _vector_ok(t: torch.Tensor, dtype: torch.dtype, size: int, device) -> bool:
    return (
        t.dtype == dtype
        and t.shape == (size,)
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 8 == 0
    )


def _rows_ok(t: torch.Tensor, dtype: torch.dtype, rows: int, width: int, align: int) -> bool:
    return (
        t.dtype == dtype
        and t.shape == (rows, width)
        and t.stride(1) == 1
        and t.stride(0) % VECTOR == 0
        and t.data_ptr() % align == 0
    )


def supports_wide_residual_reads(
    streams: torch.Tensor,
    pending: Optional[tuple],
    reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
    q_kinds: Sequence[int] = (NONE, NONE),
    q_scales: Sequence[Optional[torch.Tensor]] = (None, None),
    keep: bool = True,
) -> bool:
    """Return True when ``WideResidualKernel`` supports these inputs without copying ``streams``."""
    if not streams.is_cuda or streams.dtype != torch.float32 or streams.ndim != 3:
        return False
    tokens, n, hidden = streams.shape
    if not 1 <= len(reads) <= 2 or n < 1 or hidden % VECTOR:
        return False
    block = vectorized_row_block(tokens, hidden)
    if block is None or len(reads) * (hidden * 2 + block * 4 + 32 * 4) > _SMEM_LIMIT:
        return False
    device = streams.device
    broadcast = n > 1 and streams.stride(1) == 0
    if not (
        streams.stride(2) == 1
        and streams.stride(0) >= 0
        and streams.stride(0) % VECTOR == 0
        and streams.data_ptr() % 16 == 0
        and (broadcast or n == 1 or streams.stride(1) == hidden)
    ):
        return False
    for factors, weight in reads:
        if not (
            _vector_ok(factors, torch.float32, n, device)
            and _vector_ok(weight, torch.bfloat16, hidden, device)
        ):
            return False
    live_inputs: list[torch.Tensor] = [t for pair in reads for t in pair]
    if pending is not None:
        update, gains, keeps = pending
        updates = tuple(update) if isinstance(update, (tuple, list)) else (update,)
        if not (
            len(updates) in (1, 2)
            and all(
                u.device == device and _rows_ok(u, torch.bfloat16, tokens, hidden, 8)
                for u in updates
            )
            and _vector_ok(gains, torch.float32, n, device)
            and _vector_ok(keeps, torch.float32, n, device)
        ):
            return False
        live_inputs.extend((*updates, gains, keeps))
    for r in range(len(reads)):
        kind = q_kinds[r] if r < len(q_kinds) else NONE
        scale = q_scales[r] if r < len(q_scales) else None
        if kind != NONE:
            if not (
                hidden % 64 == 0
                and scale is not None
                and scale.is_cuda
                and scale.device == device
                and scale.dtype == torch.float32
                and scale.numel() == 1
            ):
                return False
            live_inputs.append(scale)
    if pending is not None and keep and not broadcast:
        if tokens > 1 and streams.stride(0) < n * hidden:
            return False
        if act_quant.overlaps_any(streams, live_inputs, same_device=True):
            return False
    return True


def launch_wide_residual_reads(
    streams: torch.Tensor,
    pending: Optional[tuple],
    reads: Sequence[tuple[torch.Tensor, torch.Tensor]],
    eps: float,
    keep: bool = True,
    q_kinds: Sequence[int] = (NONE, NONE),
    q_scales: Sequence[Optional[torch.Tensor]] = (None, None),
) -> Optional[
    tuple[
        Optional[torch.Tensor],
        list[torch.Tensor],
        list[Optional[torch.Tensor]],
        list[Optional[torch.Tensor]],
    ]
]:
    """Run ``WideResidualKernel`` and return ``(new_streams, outs, q_datas, q_sfs)``, or None.

    When ``pending is not None``, ``keep=True``, and ``streams`` is not broadcast
    (``streams.stride(1) != 0``), this kernel overwrites ``streams`` in place to avoid
    per-layer stream allocations.
    """
    if not supports_wide_residual_reads(
        streams, pending, reads, q_kinds=q_kinds, q_scales=q_scales, keep=keep
    ):
        return None
    tokens, n, hidden = streams.shape
    device = streams.device
    if _SM107_FAST_WR and is_sm107(device) and len(reads) == 2 and hidden <= 8192:
        block = (
            _SM107_WR_REG_LARGE_BLOCK
            if (_SM107_WR_REG and tokens <= _SM107_WR_REG_MAX_M)
            else min(max(128, vectorized_row_block(tokens, hidden) or 128), 256)
        )
    else:
        block = vectorized_row_block(tokens, hidden)
    broadcast = n > 1 and streams.stride(1) == 0
    source = (
        streams[:, 0]
        if (broadcast or n == 1)
        else torch.as_strided(
            streams, (tokens, n * hidden), (streams.stride(0), 1), streams.storage_offset()
        )
    )
    write = (None, None, None, None)
    parts = 1
    if pending is not None:
        update, gains, keeps = pending
        updates = tuple(update) if isinstance(update, (tuple, list)) else (update,)
        parts = len(updates)
        write = (updates[0], updates[1] if parts == 2 else None, gains, keeps)
    store = keep and pending is not None
    # Every thread loads all S stream elements for its disjoint (row, j) before storing back,
    # so non-broadcast updates can overwrite source in-place (keeps streams L2-resident and
    # avoids per-layer torch.empty allocations).
    if store:
        new_streams = (
            torch.empty((tokens, n * hidden), dtype=torch.float32, device=device)
            if broadcast
            else source
        )
    else:
        new_streams = None
    outs = [torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device) for _ in reads]
    q_datas: list[Optional[torch.Tensor]] = [None] * len(reads)
    q_sfs: list[Optional[torch.Tensor]] = [None] * len(reads)
    quants_list = [NONE, NONE]
    q_args = []
    for r in range(2):
        kind = q_kinds[r] if r < len(reads) and r < len(q_kinds) else NONE
        scale = q_scales[r] if r < len(reads) and r < len(q_scales) else None
        if kind == act_quant.FP8:
            qd = act_quant.alloc_fp8(tokens, hidden, device)
            q_datas[r] = qd
            quants_list[r] = act_quant.FP8
            q_args += [scale.reshape(1), qd.view(torch.int32), None]
        elif kind == act_quant.NVFP4:
            qd, qs = act_quant.alloc_nvfp4(tokens, hidden, device)
            q_datas[r] = qd
            q_sfs[r] = qs
            quants_list[r] = act_quant.NVFP4
            q_args += [scale.reshape(1), qd.view(torch.int16), qs.view(torch.int8)]
        else:
            q_args += [None, None, None]
    quants = tuple(quants_list)
    # A pending write materializes the streams before the reference mixes them.
    groups = mix_groups(tokens, broadcast and pending is None, n)
    use_reg = (
        _SM107_WR_REG
        and is_sm107(device)
        and _SM107_WR_REG_MIN_M <= tokens <= _SM107_WR_REG_MAX_M
        and len(reads) == 2
        and n <= 8
        and not broadcast
        and hidden % (block * VECTOR) == 0
        and hidden // (block * VECTOR) <= 8
    )
    if use_reg:
        kernel = _compile_reg(
            hidden,
            n,
            pending is not None,
            store,
            broadcast,
            len(reads),
            block,
            row_split(tokens),
            groups,
            parts,
            quants,
            (False, False),
        )
    else:
        kernel = _compile(
            hidden,
            n,
            pending is not None,
            store,
            broadcast,
            len(reads),
            block,
            row_split(tokens),
            groups,
            parts,
            quants,
            (False, False),
        )
    second = (*reads[1], outs[1]) if len(reads) == 2 else (None, None, None)
    kernel(
        source,
        *write,
        new_streams,
        *reads[0],
        outs[0],
        *second,
        *q_args,
        mean_factor(tokens, hidden),
        eps,
    )
    if pending is None or (store and not broadcast):
        out_streams = streams
    elif store:
        out_streams = new_streams.view(tokens, n, hidden)
    else:
        out_streams = None
    return out_streams, outs, q_datas, q_sfs
