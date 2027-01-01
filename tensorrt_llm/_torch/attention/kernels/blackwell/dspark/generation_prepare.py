# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DSpark generation-step kernels: target-token acceptance and the next step's input tokens, and
the generation-block preparation (bonus tokens, captured rows, positions, slot state and the
draft block inputs)."""

import functools
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.math_utils import ceil_div

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda


Int32, Int64, Uint8 = cutlass.Int32, cutlass.Int64, cutlass.Uint8
BFloat16, Float32 = cutlass.BFloat16, cutlass.Float32

_INDEX_DTYPES = {torch.int32: Int32, torch.int64: Int64}
_LOGIT_DTYPES = {
    torch.float32: Float32,
    torch.bfloat16: BFloat16,
    torch.float16: cutlass.Float16,
}
_INT64_MIN = -(2**63)
#: Most requests of a step whose acceptance + prepare and draft block-input launches are programmatic dependents;
#: larger batches keep stream order.
_TAIL_PDL_MAX_REQUESTS = 64


def _tail_pdl(num_gens: int) -> bool:
    """Whether a step of ``num_gens`` requests launches its DSpark tail kernels as programmatic dependents: an SM100
    family GPU with ``TRTLLM_ENABLE_PDL`` and at most ``_TAIL_PDL_MAX_REQUESTS`` requests (the same results)."""
    return TRTLLM_ENABLE_PDL and is_sm_100f() and 0 < num_gens <= _TAIL_PDL_MAX_REQUESTS


@dsl_user_op
def _f32_bits(value, *, loc=None, ip=None):
    return Int32(llvm.bitcast(T.i32(), Float32(value).ir_value(loc=loc, ip=ip)))


@cute.jit
def _warp_max_i64(value: Int64) -> Int64:
    for step in cutlass.range_constexpr(5):
        high = cute.arch.shuffle_sync_bfly(Int32(value >> 32), offset=1 << step)
        low = cute.arch.shuffle_sync_bfly(Int32(value & Int64(0xFFFFFFFF)), offset=1 << step)
        other = (Int64(high) << 32) | (Int64(low) & Int64(0xFFFFFFFF))
        if other > value:
            value = other
    return value


class DSparkArgmaxPartialKernel:
    """``torch.argmax`` partials of logits rows, one block per 4096 columns of a row.

    Block ``(r, c)`` stores ``(key << 32) | (0xFFFFFFFF - column)`` for the first maximum of
    columns ``[4096 c, 4096 c + 4096)`` of row ``r``, so the maximum over a row's blocks names
    its argmax. Maxima compare as ``torch.argmax`` does (the first NaN wins, ``-0.0 == +0.0``),
    and the int32 key orders them the same way: every NaN above everything else and both zeros
    alike. A thread reads 16-byte vectors and visits its columns in increasing order.
    """

    threads = 128
    columns = 4096

    def __init__(self, vec: int):
        self.vec = vec
        self.items = self.columns // (vec * self.threads)

    @cute.jit
    def __call__(self, logits: cute.Tensor, partial: cute.Tensor, stream: cuda.CUstream):
        self.kernel(logits, partial).launch(
            grid=[partial.shape[0], partial.shape[1], 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, logits: cute.Tensor, partial: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        row, chunk, _ = cute.arch.block_idx()
        vocab = logits.shape[1]
        source = cute.zipped_divide(logits[row, None], (self.vec,))
        values = cute.make_rmem_tensor((self.vec, self.items), logits.element_type)
        first = chunk * (self.columns // self.vec) + tid
        for item in cutlass.range_constexpr(self.items):
            vector = first + item * self.threads
            if vector < vocab // self.vec:
                cute.autovec_copy(source[None, vector], values[None, item])
        best = -Float32.inf
        best_column = Int32(-1)
        for item in cutlass.range_constexpr(self.items):
            for element in cutlass.range_constexpr(self.vec):
                column = (first + item * self.threads) * self.vec + element
                value = Float32(values[element, item])
                if (column < vocab) & (
                    (best_column < 0) | ((best == best) & ((value > best) | (value != value)))
                ):
                    best = value
                    best_column = column
        packed = Int64(_INT64_MIN)
        if best_column >= 0:
            bits = _f32_bits(best)
            magnitude = bits & Int32(0x7FFFFFFF)
            key = bits
            if bits < 0:
                key = bits ^ Int32(0x7FFFFFFF)
            if magnitude == 0:
                key = Int32(0)
            if magnitude > Int32(0x7F800000):
                key = Int32(0x7FFFFFFF)
            packed = (Int64(key) << 32) | (Int64(0xFFFFFFFF) - Int64(best_column))
        packed = _warp_max_i64(packed)
        smem = SmemAllocator()
        warps = smem.allocate_tensor(Int64, cute.make_layout(self.threads // 32), 16)
        if tid % 32 == 0:
            warps[tid // 32] = packed
        cute.arch.barrier()
        if tid == 0:
            for warp in cutlass.range_constexpr(1, self.threads // 32):
                if warps[warp] > packed:
                    packed = warps[warp]
            partial[row, chunk] = packed


class DSparkStrictAcceptKernel:
    """Strict acceptance of one generation request per warp.

    Lane ``j <= draft_len`` copies target token ``j`` into ``accepted``.
    It can also decode that token from ``DSparkArgmaxPartialKernel`` partials.
    The natural count is one plus the number of leading draft matches.
    Rows outside ``real_draft_rows`` keep that count. Eligible rows use the forced
    base in mode 1. Mode 2 adds one if the pool draw is below ``frac``.
    The count cannot exceed ``draft_len + 1``. With ``advance`` the draws read the counter plus one (its caller writes
    that value back).
    """

    def __init__(
        self,
        draft_len: int,
        chunks: int,
        force: int,
        force_base: int,
        counter_stride: int,
        slot_stride: int,
        pool_mask: int,
        advance: bool = False,
    ):
        self.draft_len = draft_len
        self.chunks = chunks
        self.force = force
        self.force_base = force_base
        self.counter_stride = counter_stride
        self.slot_stride = slot_stride
        self.pool_mask = pool_mask
        self.advance = advance

    @cute.jit
    def __call__(
        self,
        target: cute.Tensor,
        draft: cute.Tensor,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(target, draft, accepted, num_accepted, real_rows, pool, counter, frac).launch(
            grid=[draft.shape[0], 1, 1], block=[cute.arch.WARP_SIZE, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        target: cute.Tensor,
        draft: cute.Tensor,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        self.accept(g, lane, target, draft, accepted, num_accepted, real_rows, pool, counter, frac)

    @cute.jit
    def accept(
        self,
        g: Int32,
        lane: Int32,
        target: cute.Tensor,
        draft: cute.Tensor,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
    ):
        """Request ``g`` on one whole warp (``lane`` 0..31); returns its count and this lane's target
        token."""
        width = self.draft_len + 1
        token = Int64(0)
        if lane < width:
            row = g * width + lane
            if cutlass.const_expr(self.chunks > 0):
                best = Int64(_INT64_MIN)
                for chunk in cutlass.range_constexpr(self.chunks):
                    value = Int64(target[row, chunk])
                    if value > best:
                        best = value
                token = Int64(0xFFFFFFFF) - (best & Int64(0xFFFFFFFF))
            else:
                token = Int64(target[row])
            accepted[g, lane] = Int32(token)
        first = Int32(self.draft_len)
        if lane < self.draft_len:
            if Int64(draft[g, lane]) != token:
                first = lane
        for step in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(first, offset=1 << step)
            if other < first:
                first = other
        count = first + 1
        if cutlass.const_expr(self.force == 1):
            count = Int32(self.force_base)
        if cutlass.const_expr(self.force == 2):
            draw = Int64(counter[0])
            if cutlass.const_expr(self.advance):
                draw = draw + Int64(1)
            index = (
                draw * Int64(self.counter_stride) + Int64(g) * Int64(self.slot_stride)
            ) & Int64(self.pool_mask)
            count = Int32(self.force_base)
            if Float32(pool[index]) < frac:
                count = count + 1
            if count > width:
                count = Int32(width)
        if cutlass.const_expr(real_rows is not None):
            if real_rows[g] == Uint8(0):
                count = first + 1
        if lane == 0:
            num_accepted[g] = count
        return count, Int32(token)


DSparkStrictAcceptKernel.kernel.set_name_prefix(
    DSparkStrictAcceptKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class DSparkNextNewTokensKernel:
    """Row ``b`` of the next step's input tokens: ``accepted[batch_indices[b], num_accepted[b] - 1]``
    followed by ``draft[b]`` (None without draft tokens), one warp per row; negative indices wrap
    as in indexing."""

    def __init__(self, draft_len: int):
        self.draft_len = draft_len

    @cute.jit
    def __call__(
        self,
        accepted: cute.Tensor,
        batch_indices: cute.Tensor,
        num_accepted: cute.Tensor,
        draft: Optional[cute.Tensor],
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(accepted, batch_indices, num_accepted, draft, out).launch(
            grid=[out.shape[0], 1, 1], block=[cute.arch.WARP_SIZE, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        accepted: cute.Tensor,
        batch_indices: cute.Tensor,
        num_accepted: cute.Tensor,
        draft: Optional[cute.Tensor],
        out: cute.Tensor,
    ):
        lane, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        if lane == 0:
            row = Int64(batch_indices[b])
            if row < 0:
                row = row + Int64(accepted.shape[0])
            column = Int64(num_accepted[b]) - 1
            if column < 0:
                column = column + Int64(accepted.shape[1])
            out[b, 0] = accepted[row, column]
        if cutlass.const_expr(self.draft_len > 0):
            if lane < self.draft_len:
                out[b, 1 + lane] = draft[b, lane]


class DSparkCaptureMeanKernel:
    """``torch.mean(x.view(rows, hc, hidden), dim=1)`` of BF16 ``x [rows, hc * hidden]`` into BF16
    ``out [rows, hidden]`` (rows at any 16-byte-aligned stride), one thread per 8 columns of a row;
    each column is summed over the streams in order from 0.0 in FP32 and scaled by ``1 / hc``, as
    torch's reduction does."""

    threads = 256
    vec = 8

    def __init__(self, hc: int):
        self.hc = hc

    @cute.jit
    def __call__(self, x: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
        vectors = out.shape[0] * (out.shape[1] // self.vec)
        self.kernel(x, out).launch(
            grid=[ceil_div(vectors, self.threads), 1, 1], block=[self.threads, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, out: cute.Tensor):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        per_row = out.shape[1] // self.vec
        vector = bid * self.threads + tid
        if vector < out.shape[0] * per_row:
            row = vector // per_row
            column = vector % per_row
            source = cute.zipped_divide(x[row, None], (self.vec,))
            values = cute.make_rmem_tensor((self.vec, self.hc), BFloat16)
            for s in cutlass.range_constexpr(self.hc):
                cute.autovec_copy(source[None, s * per_row + column], values[None, s])
            mean = cute.make_rmem_tensor((self.vec,), BFloat16)
            for e in cutlass.range_constexpr(self.vec):
                acc = Float32(0.0)
                for s in cutlass.range_constexpr(self.hc):
                    acc = acc + Float32(values[e, s])
                mean[e] = (acc * Float32(1.0 / self.hc)).to(BFloat16)
            cute.autovec_copy(mean, cute.zipped_divide(out[row, None], (self.vec,))[None, column])


def _strided_matrix(dtype, rows, columns):
    return cute.runtime.make_fake_tensor(
        dtype,
        (rows, columns),
        stride=(cute.sym_int64(divisibility=1), cute.sym_int64(divisibility=1)),
        assumed_align=4,
    )


def _compact(dtype, shape):
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=tuple(reversed(range(len(shape))))
    )


@functools.cache
def _compile_argmax_partial(logit_dtype: torch.dtype):
    rows = cute.sym_int()
    vec = 16 // logit_dtype.itemsize
    logits = cute.runtime.make_fake_tensor(
        _LOGIT_DTYPES[logit_dtype],
        (rows, cute.sym_int()),
        stride=(cute.sym_int64(divisibility=vec), 1),
        assumed_align=16,
    )
    return cute.compile(
        DSparkArgmaxPartialKernel(vec),
        logits,
        _compact(Int64, (rows, cute.sym_int())),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.cache
def _compile_strict_accept(
    draft_len: int,
    chunks: int,
    force: int,
    force_base: int,
    rng: tuple,
    has_real_rows: bool,
    target_dtype: torch.dtype,
    draft_dtype: torch.dtype,
):
    gens = cute.sym_int()
    target = (
        _compact(Int64, (cute.sym_int(), chunks))
        if chunks
        else _compact(_INDEX_DTYPES[target_dtype], (cute.sym_int(),))
    )
    kernel = DSparkStrictAcceptKernel(draft_len, chunks, force, force_base, *rng)
    return cute.compile(
        kernel,
        target,
        _compact(_INDEX_DTYPES[draft_dtype], (gens, draft_len)),
        _compact(Int32, (gens, draft_len + 1)),
        _compact(Int32, (gens,)),
        _compact(Uint8, (gens,)) if has_real_rows else None,
        _compact(Float32, (cute.sym_int(),)) if force == 2 else None,
        _compact(Int64, (1,)) if force == 2 else None,
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.cache
def _compile_next_new_tokens(draft_len: int, index_dtype: torch.dtype, count_dtype: torch.dtype):
    batch = cute.sym_int()
    return cute.compile(
        DSparkNextNewTokensKernel(draft_len),
        _strided_matrix(Int32, cute.sym_int(), cute.sym_int()),
        _compact(_INDEX_DTYPES[index_dtype], (cute.sym_int(),)),
        _compact(_INDEX_DTYPES[count_dtype], (cute.sym_int(),)),
        _strided_matrix(Int32, batch, draft_len) if draft_len else None,
        _compact(Int32, (batch, draft_len + 1)),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.cache
def _compile_capture_mean(hc: int, hidden: int):
    rows = cute.sym_int()
    vec = DSparkCaptureMeanKernel.vec
    return cute.compile(
        DSparkCaptureMeanKernel(hc),
        cute.runtime.make_fake_compact_tensor(
            BFloat16, (rows, hc * hidden), stride_order=(1, 0), assumed_align=16
        ),
        cute.runtime.make_fake_tensor(
            BFloat16,
            (rows, hidden),
            stride=(cute.sym_int64(divisibility=vec), 1),
            assumed_align=16,
        ),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def dspark_capture_mean(x: torch.Tensor, out: torch.Tensor) -> None:
    """``torch.mean(x.view(rows, hc, hidden), dim=1, out=out)`` for contiguous BF16 ``x [rows, hc *
    hidden]`` and BF16 ``out [rows, hidden]`` whose rows are 16-byte aligned."""
    rows, hidden = out.shape
    if rows:
        _compile_capture_mean(x.shape[1] // hidden, hidden)(x, out)


def dspark_argmax_partials(logits: torch.Tensor) -> torch.Tensor:
    """``DSparkArgmaxPartialKernel`` partials ``[rows, ceil(vocab / 4096)]`` of ``logits``
    (``[rows, vocab]``, unit column stride), or ``torch.argmax(logits, -1)`` for rows that are
    not whole 16-byte vectors."""
    rows, vocab = logits.shape
    vec = 16 // logits.element_size()
    if vocab % vec or logits.stride(0) % vec or logits.data_ptr() % 16:
        return torch.argmax(logits, dim=-1)
    columns = DSparkArgmaxPartialKernel.columns
    partial = torch.empty((rows, ceil_div(vocab, columns)), dtype=torch.int64, device=logits.device)
    _compile_argmax_partial(logits.dtype)(logits, partial)
    return partial


def dspark_strict_accept(
    target: torch.Tensor,
    draft: torch.Tensor,
    *,
    force_base: Optional[int] = None,
    force_frac: float = 0.0,
    real_draft_rows: Optional[torch.Tensor] = None,
    rng_pool: Optional[torch.Tensor] = None,
    rng_counter: Optional[torch.Tensor] = None,
    rng: tuple = (0, 0, 0),
    warmup_force: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict acceptance of ``G`` generation requests with a uniform verify window
    (``SpecWorkerBase._sample_and_accept_draft_tokens_base``).

    ``target``: ``[G * (K + 1)]`` sampled target tokens, or the ``[G * (K + 1), vocab]`` logits
    (unit column stride) of a greedy batch, whose ``torch.argmax`` is taken; ``draft``: ``[G, K]``.
    Only rows marked in ``real_draft_rows`` use forced counts. None selects all generation rows.
    ``force_base`` / ``force_frac`` / ``rng_*`` mirror ``_apply_force_accepted_tokens`` (same pool,
    counter and hash, so the same draws; ``rng_counter`` already advanced for this call when
    ``force_frac > 0``, ``rng`` = ``(counter_stride, slot_stride, pool_mask)``).
    With ``warmup_force``, compile the forced specialization but return natural counts.
    Returns ``(accepted [G, K + 1] int32, num_accepted [G] int32)``.
    """
    num_gens, draft_len = draft.shape
    accepted = torch.empty((num_gens, draft_len + 1), dtype=torch.int32, device=draft.device)
    num_accepted = torch.empty((num_gens,), dtype=torch.int32, device=draft.device)
    force = 0 if force_base is None else 2 if force_frac > 0.0 else 1
    if target.dim() == 2:
        target = dspark_argmax_partials(target)
    chunks = target.shape[1] if target.dim() == 2 else 0
    signature = (rng, real_draft_rows is not None, target.dtype, draft.dtype)
    compiled = _compile_strict_accept(draft_len, chunks, force, force_base or 0, *signature)
    if warmup_force:
        force = 0
        compiled = _compile_strict_accept(draft_len, chunks, 0, 0, *signature)
    compiled(
        target,
        draft,
        accepted,
        num_accepted,
        real_draft_rows.view(torch.uint8) if real_draft_rows is not None else None,
        rng_pool if force == 2 else None,
        rng_counter if force == 2 else None,
        force_frac,
    )
    return accepted, num_accepted


def dspark_next_new_tokens(
    accepted: torch.Tensor,
    draft: torch.Tensor,
    batch_indices: torch.Tensor,
    num_accepted: torch.Tensor,
) -> torch.Tensor:
    """``SpecWorkerBase._prepare_next_new_tokens`` in one launch.

    Row ``b`` of the int32 ``[B, K + 1]`` result is
    ``accepted[batch_indices[b], num_accepted[b] - 1]`` followed by ``draft[b]`` (``[B, K]``);
    ``batch_indices`` and ``num_accepted`` hold at least ``B`` entries. ``accepted`` and
    ``draft`` are int32.
    """
    batch, draft_len = draft.shape
    out = torch.empty((batch, draft_len + 1), dtype=torch.int32, device=draft.device)
    if batch:
        compiled = _compile_next_new_tokens(draft_len, batch_indices.dtype, num_accepted.dtype)
        compiled(accepted, batch_indices, num_accepted, draft if draft_len else None, out)
    return out


class DSparkGenerationPrepareKernel:
    """One CTA prepares every generation request of a draft block.

    The scratch slot is reset first. Every request then reads its slot state, and
    the advanced state is written back only after a CTA barrier, so the requests
    that share the scratch slot all bootstrap from their own input position.
    """

    threads = 256

    def __init__(self, draft_len: int, window: int, position_cap: Optional[int]):
        self.draft_len = draft_len
        self.window = window
        self.position_cap = position_cap

    @cute.jit
    def __call__(
        self,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        ctx_len: cute.Tensor,
        valid_len: cute.Tensor,
        initialized: cute.Tensor,
        bonus: cute.Tensor,
        main_rows: cute.Tensor,
        start_pos: cute.Tensor,
        valid_out: cute.Tensor,
        interim_rows: cute.Tensor,
        interim_pos: cute.Tensor,
        interim_valid: cute.Tensor,
        gen_start: Int32,
        last_row: Int32,
        scratch: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            accepted,
            num_accepted,
            positions,
            slots,
            ctx_len,
            valid_len,
            initialized,
            bonus,
            main_rows,
            start_pos,
            valid_out,
            interim_rows,
            interim_pos,
            interim_valid,
            gen_start,
            last_row,
            scratch,
        ).launch(grid=[1, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        ctx_len: cute.Tensor,
        valid_len: cute.Tensor,
        initialized: cute.Tensor,
        bonus: cute.Tensor,
        main_rows: cute.Tensor,
        start_pos: cute.Tensor,
        valid_out: cute.Tensor,
        interim_rows: cute.Tensor,
        interim_pos: cute.Tensor,
        interim_valid: cute.Tensor,
        gen_start: Int32,
        last_row: Int32,
        scratch: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        gens = num_accepted.shape[0]
        width = accepted.shape[1]
        if tid == 0:
            ctx_len[scratch] = Int64(0)
            valid_len[scratch] = Int64(0)
            initialized[scratch] = Uint8(0)
        cute.arch.barrier()
        for g in cutlass.range(tid, gens, self.threads):
            slot = Int32(slots[g])
            count = Int32(num_accepted[g])
            base = gen_start + g * width
            bonus[g] = Int64(accepted[g, count - 1])
            main_rows[g] = Int64(base + count - 1)
            old = Int64(positions[base])
            if initialized[slot] != Uint8(0):
                old = ctx_len[slot]
            start = old + Int64(count)
            if cutlass.const_expr(self.position_cap is not None):
                # Bound both positions by the RoPE table they index: warmup graph
                # replays advance their slots without a request ever completing.
                if old > Int64(self.position_cap):
                    old = Int64(self.position_cap)
                if start > Int64(self.position_cap):
                    start = Int64(self.position_cap)
            start_pos[g] = start
            valid = valid_len[slot] + Int64(count)
            if valid > Int64(self.window):
                valid = Int64(self.window)
            valid_out[g] = valid
            for j in cutlass.range_constexpr(self.draft_len):
                row = base + j
                if row > last_row:
                    row = last_row
                interim_rows[g, j] = Int64(row)
                interim_pos[g, j] = old + Int64(1 + j)
                flag = Uint8(0)
                if j < count - 1:
                    flag = Uint8(1)
                interim_valid[g, j] = flag
        cute.arch.barrier()
        for g in cutlass.range(tid, gens, self.threads):
            slot = Int32(slots[g])
            ctx_len[slot] = start_pos[g]
            valid_len[slot] = valid_out[g]
            initialized[slot] = Uint8(1)
        cute.arch.barrier()
        for g in cutlass.range(tid, gens, self.threads):
            valid_out[g] = valid_len[Int32(slots[g])]


@functools.cache
def _compile(
    draft_len: int,
    window: int,
    position_cap: Optional[int],
    accepted_dtype: torch.dtype,
    count_dtype: torch.dtype,
    positions_dtype: torch.dtype,
):
    gens = cute.sym_int()
    num_slots = cute.sym_int()

    def vector(dtype, size):
        return cute.runtime.make_fake_compact_tensor(dtype, (size,), stride_order=(0,))

    def matrix(dtype, columns):
        return cute.runtime.make_fake_compact_tensor(dtype, (gens, columns), stride_order=(1, 0))

    kernel = DSparkGenerationPrepareKernel(draft_len, window, position_cap)
    return cute.compile(
        kernel,
        matrix(_INDEX_DTYPES[accepted_dtype], cute.sym_int()),
        vector(_INDEX_DTYPES[count_dtype], gens),
        vector(_INDEX_DTYPES[positions_dtype], cute.sym_int()),
        vector(Int64, gens),
        vector(Int64, num_slots),
        vector(Int64, num_slots),
        vector(Uint8, num_slots),
        vector(Int64, gens),
        vector(Int64, gens),
        vector(Int64, gens),
        vector(Int64, gens),
        matrix(Int64, draft_len),
        matrix(Int64, draft_len),
        matrix(Uint8, draft_len),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def dspark_generation_prepare(
    accepted_tokens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    position_ids: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    valid_len: torch.Tensor,
    initialized: torch.Tensor,
    *,
    gen_start: int,
    num_rows: int,
    scratch_slot: int,
    draft_len: int,
    window: int,
    position_cap: Optional[int],
) -> tuple[torch.Tensor, ...]:
    """Prepare ``G`` generation requests whose target rows start at ``gen_start``.

    ``accepted_tokens`` is ``[G, W]`` with ``W`` target rows per request and
    ``position_ids`` the flat target positions. A slot without a position starts
    from its first target position. The slot state (``ctx_len``, ``valid_len``,
    ``initialized``) advances by the accepted counts in place.

    Returns the bonus tokens, their captured rows, the draft start positions and
    the window lengths ``[G]``, and the captured rows, window positions and
    validity ``[G, draft_len]`` of the intermediate accepted tokens.
    """
    gens = num_accepted_tokens.shape[0]
    device = accepted_tokens.device
    bonus, main_rows, start_pos, valid_out = torch.empty(4, gens, dtype=torch.int64, device=device)
    interim_rows, interim_pos = torch.empty(2, gens, draft_len, dtype=torch.int64, device=device)
    interim_valid = torch.empty(gens, draft_len, dtype=torch.bool, device=device)
    compiled = _compile(
        draft_len,
        window,
        position_cap,
        accepted_tokens.dtype,
        num_accepted_tokens.dtype,
        position_ids.dtype,
    )
    compiled(
        accepted_tokens,
        num_accepted_tokens,
        position_ids,
        slots,
        ctx_len,
        valid_len,
        initialized.view(torch.uint8),
        bonus,
        main_rows,
        start_pos,
        valid_out,
        interim_rows,
        interim_pos,
        interim_valid.view(torch.uint8),
        gen_start,
        num_rows - 1,
        scratch_slot,
    )
    return bonus, main_rows, start_pos, valid_out, interim_rows, interim_pos, interim_valid


class DSparkAcceptPrepareKernel(DSparkGenerationPrepareKernel):
    """``DSparkStrictAcceptKernel`` and ``DSparkGenerationPrepareKernel`` in one CTA of up to
    ``threads`` requests: thread ``g`` reads request ``g``'s slot state while warp ``w`` accepts
    requests ``w``, ``w + 32``, ... and thread 0 resets the scratch slot; thread ``g`` then
    prepares request ``g`` from its count and bonus token in shared memory.

    ``use_pdl``: a programmatic dependent of its producer that reads nothing before ``griddepcontrol.wait``."""

    threads = 1024
    requests_per_cta = 0
    use_pdl = False

    def __init__(
        self,
        strict: DSparkStrictAcceptKernel,
        window: int,
        position_cap: Optional[int],
        use_pdl: bool = False,
    ):
        super().__init__(strict.draft_len, window, position_cap)
        self.strict = strict
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        target: cute.Tensor,
        draft: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        ctx_len: cute.Tensor,
        valid_len: cute.Tensor,
        initialized: cute.Tensor,
        bonus: cute.Tensor,
        main_rows: cute.Tensor,
        start_pos: cute.Tensor,
        valid_out: cute.Tensor,
        interim_rows: cute.Tensor,
        interim_pos: cute.Tensor,
        interim_valid: cute.Tensor,
        gen_start: Int32,
        last_row: Int32,
        scratch: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32(1)
        if cutlass.const_expr(self.requests_per_cta > 0):
            grid_x = (num_accepted.shape[0] + self.requests_per_cta - 1) // self.requests_per_cta
        self.kernel(
            target,
            draft,
            real_rows,
            pool,
            counter,
            frac,
            accepted,
            num_accepted,
            positions,
            slots,
            ctx_len,
            valid_len,
            initialized,
            bonus,
            main_rows,
            start_pos,
            valid_out,
            interim_rows,
            interim_pos,
            interim_valid,
            gen_start,
            last_row,
            scratch,
        ).launch(
            grid=[grid_x, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=self.use_pdl
        )

    @cute.kernel
    def kernel(
        self,
        target: cute.Tensor,
        draft: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        ctx_len: cute.Tensor,
        valid_len: cute.Tensor,
        initialized: cute.Tensor,
        bonus: cute.Tensor,
        main_rows: cute.Tensor,
        start_pos: cute.Tensor,
        valid_out: cute.Tensor,
        interim_rows: cute.Tensor,
        interim_pos: cute.Tensor,
        interim_valid: cute.Tensor,
        gen_start: Int32,
        last_row: Int32,
        scratch: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // cute.arch.WARP_SIZE
        lane = tid % cute.arch.WARP_SIZE
        gens = num_accepted.shape[0]
        width = accepted.shape[1]
        smem = SmemAllocator()
        counts = smem.allocate_tensor(Int32, cute.make_layout(self.threads), 16)
        tokens = smem.allocate_tensor(Int32, cute.make_layout(self.threads), 16)
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        # Thread g prepares request g. Its slot state does not depend on the acceptance, so it is
        # read first; the scratch slot reads as reset, as after thread 0 resets it.
        slot = Int32(0)
        old = Int64(0)
        valid = Int64(0)
        if tid < gens:
            slot = Int32(slots[tid])
            old = Int64(positions[gen_start + tid * width])
            if slot != scratch:
                if initialized[slot] != Uint8(0):
                    old = ctx_len[slot]
                valid = valid_len[slot]
        for request in cutlass.range(warp, gens, self.threads // cute.arch.WARP_SIZE):
            request_count, lane_token = self.strict.accept(
                request, lane, target, draft, accepted, num_accepted, real_rows, pool, counter, frac
            )
            bonus_token = cute.arch.shuffle_sync(lane_token, request_count - 1)
            if lane == 0:
                counts[request] = request_count
                tokens[request] = bonus_token
        if tid == 0:
            ctx_len[scratch] = Int64(0)
            valid_len[scratch] = Int64(0)
            initialized[scratch] = Uint8(0)
        cute.arch.barrier()
        if cutlass.const_expr(self.strict.force == 2 and self.strict.advance):
            if tid == 0:  # every draw above read the counter before the barrier
                counter[0] = Int64(counter[0]) + Int64(1)
        start = Int64(0)
        if tid < gens:
            count = counts[tid]
            base = gen_start + tid * width
            bonus[tid] = Int64(tokens[tid])
            main_rows[tid] = Int64(base + count - 1)
            start = old + Int64(count)
            if cutlass.const_expr(self.position_cap is not None):
                if old > Int64(self.position_cap):
                    old = Int64(self.position_cap)
                if start > Int64(self.position_cap):
                    start = Int64(self.position_cap)
            start_pos[tid] = start
            valid = valid + Int64(count)
            if valid > Int64(self.window):
                valid = Int64(self.window)
            for j in cutlass.range_constexpr(self.draft_len):
                row = base + j
                if row > last_row:
                    row = last_row
                interim_rows[tid, j] = Int64(row)
                interim_pos[tid, j] = old + Int64(1 + j)
                flag = Uint8(0)
                if j < count - 1:
                    flag = Uint8(1)
                interim_valid[tid, j] = flag
        cute.arch.barrier()
        if tid < gens:
            ctx_len[slot] = start
            valid_len[slot] = valid
            initialized[slot] = Uint8(1)
        cute.arch.barrier()
        if tid < gens:
            # The requests sharing the scratch slot all report its last write, as in two launches.
            if slot == scratch:
                valid = valid_len[slot]
            valid_out[tid] = valid


class DSparkAcceptPrepareKernel64(DSparkAcceptPrepareKernel):
    """``DSparkAcceptPrepareKernel`` on a 64-thread CTA (two warps), for at most two requests: the same per-request
    work, fewer warps to launch and synchronize."""

    threads = 64


class DSparkAcceptPrepareMultiCTAKernel(DSparkAcceptPrepareKernel):
    """Use one warp per request. Only CTA zero resets the shared padding slot."""

    def __init__(
        self, strict: DSparkStrictAcceptKernel, window: int, position_cap: int | None, use_pdl: bool
    ) -> None:
        super().__init__(strict, window, position_cap)
        self.use_pdl = use_pdl

    requests_per_cta = 8
    threads = requests_per_cta * 32

    @cute.kernel
    def kernel(
        self,
        target: cute.Tensor,
        draft: cute.Tensor,
        real_rows: Optional[cute.Tensor],
        pool: Optional[cute.Tensor],
        counter: Optional[cute.Tensor],
        frac: Float32,
        accepted: cute.Tensor,
        num_accepted: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        ctx_len: cute.Tensor,
        valid_len: cute.Tensor,
        initialized: cute.Tensor,
        bonus: cute.Tensor,
        main_rows: cute.Tensor,
        start_pos: cute.Tensor,
        valid_out: cute.Tensor,
        interim_rows: cute.Tensor,
        interim_pos: cute.Tensor,
        interim_valid: cute.Tensor,
        gen_start: Int32,
        last_row: Int32,
        scratch: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = tid // cute.arch.WARP_SIZE
        lane = tid % cute.arch.WARP_SIZE
        gens = num_accepted.shape[0]
        width = accepted.shape[1]
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        if (bid == 0) & (tid == 0):
            ctx_len[scratch] = Int64(0)
            valid_len[scratch] = Int64(0)
            initialized[scratch] = Uint8(0)
        req = bid * self.requests_per_cta + warp
        if req < gens:
            request_count, lane_token = self.strict.accept(
                req, lane, target, draft, accepted, num_accepted, real_rows, pool, counter, frac
            )
            bonus_token = cute.arch.shuffle_sync(lane_token, request_count - 1)
            if lane == 0:
                slot = Int32(slots[req])
                base = gen_start + req * width
                old = Int64(positions[base])
                valid = Int64(0)
                if slot != scratch:
                    if initialized[slot] != Uint8(0):
                        old = ctx_len[slot]
                    valid = valid_len[slot]
                bonus[req] = Int64(bonus_token)
                main_rows[req] = Int64(base + request_count - 1)
                start = old + Int64(request_count)
                if cutlass.const_expr(self.position_cap is not None):
                    if old > Int64(self.position_cap):
                        old = Int64(self.position_cap)
                    if start > Int64(self.position_cap):
                        start = Int64(self.position_cap)
                start_pos[req] = start
                valid = valid + Int64(request_count)
                if valid > Int64(self.window):
                    valid = Int64(self.window)
                for j in cutlass.range_constexpr(self.draft_len):
                    row = base + j
                    if row > last_row:
                        row = last_row
                    interim_rows[req, j] = Int64(row)
                    interim_pos[req, j] = old + Int64(1 + j)
                    flag = Uint8(0)
                    if j < request_count - 1:
                        flag = Uint8(1)
                    interim_valid[req, j] = flag
                if slot != scratch:
                    ctx_len[slot] = start
                    valid_len[slot] = valid
                    initialized[slot] = Uint8(1)
                valid_out[req] = valid
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()


DSparkAcceptPrepareKernel.kernel.set_name_prefix(
    DSparkAcceptPrepareKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
DSparkAcceptPrepareMultiCTAKernel.kernel.set_name_prefix(
    DSparkAcceptPrepareMultiCTAKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_accept_prepare(
    draft_len: int,
    chunks: int,
    force: int,
    force_base: int,
    rng: tuple,
    has_real_rows: bool,
    target_dtype: torch.dtype,
    draft_dtype: torch.dtype,
    window: int,
    position_cap: Optional[int],
    positions_dtype: torch.dtype,
    multi_cta: bool = False,
    use_pdl: bool = False,
    small: bool = False,
    advance: bool = False,
):
    gens = cute.sym_int()
    num_slots = cute.sym_int()
    target = (
        _compact(Int64, (cute.sym_int(), chunks))
        if chunks
        else _compact(_INDEX_DTYPES[target_dtype], (cute.sym_int(),))
    )
    assert not (advance and multi_cta), "only a single-CTA launch advances the counter itself"
    strict = DSparkStrictAcceptKernel(draft_len, chunks, force, force_base, *rng, advance=advance)
    if multi_cta:
        kernel = DSparkAcceptPrepareMultiCTAKernel(strict, window, position_cap, use_pdl)
    else:
        kernel_cls = DSparkAcceptPrepareKernel64 if small else DSparkAcceptPrepareKernel
        kernel = kernel_cls(strict, window, position_cap, use_pdl=use_pdl)
    return cute.compile(
        kernel,
        target,
        _compact(_INDEX_DTYPES[draft_dtype], (gens, draft_len)),
        _compact(Uint8, (gens,)) if has_real_rows else None,
        _compact(Float32, (cute.sym_int(),)) if force == 2 else None,
        _compact(Int64, (1,)) if force == 2 else None,
        Float32(0.0),
        _compact(Int32, (gens, draft_len + 1)),
        _compact(Int32, (gens,)),
        _compact(_INDEX_DTYPES[positions_dtype], (cute.sym_int(),)),
        _compact(Int64, (gens,)),
        _compact(Int64, (num_slots,)),
        _compact(Int64, (num_slots,)),
        _compact(Uint8, (num_slots,)),
        _compact(Int64, (gens,)),
        _compact(Int64, (gens,)),
        _compact(Int64, (gens,)),
        _compact(Int64, (gens,)),
        _compact(Int64, (gens, draft_len)),
        _compact(Int64, (gens, draft_len)),
        _compact(Uint8, (gens, draft_len)),
        Int32(0),
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def dspark_accept_prepare(
    target: torch.Tensor,
    draft: torch.Tensor,
    position_ids: torch.Tensor,
    slots: torch.Tensor,
    ctx_len: torch.Tensor,
    valid_len: torch.Tensor,
    initialized: torch.Tensor,
    *,
    gen_start: int,
    num_rows: int,
    scratch_slot: int,
    window: int,
    position_cap: Optional[int],
    force_base: Optional[int] = None,
    force_frac: float = 0.0,
    real_draft_rows: Optional[torch.Tensor] = None,
    rng_pool: Optional[torch.Tensor] = None,
    rng_counter: Optional[torch.Tensor] = None,
    rng: tuple = (0, 0, 0),
    warmup_force: bool = False,
    advance_counter: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Fuse ``dspark_strict_accept`` and ``dspark_generation_prepare`` for real requests.

    Accepted tokens and counts come first. With ``warmup_force=True``, compile
    the requested forced specialization but run natural acceptance without
    advancing the RNG counter. ``advance_counter``: ``rng_counter`` advances by one before the
    fractional forced draws. Padding rows sharing the scratch slot
    can differ from the two-launch path. The multi-CTA kernel returns each
    padding row's own valid length and leaves the shared scratch state cleared.
    Up to ``_TAIL_PDL_MAX_REQUESTS`` requests launch as a programmatic dependent (same results).
    """
    num_gens, draft_len = draft.shape
    # Limit automatic dispatch to the measured SM103 draft lengths.
    multi_cta = (
        num_gens >= 64
        and draft_len in (1, 3)
        and torch.cuda.get_device_capability(draft.device) == (10, 3)
    )
    force = 0 if force_base is None else 2 if force_frac > 0.0 else 1
    single_cta = not multi_cta and num_gens <= DSparkAcceptPrepareKernel.threads
    if advance_counter and force == 2 and not warmup_force and not single_cta:
        rng_counter += 1
    if not single_cta and not multi_cta:
        accepted = dspark_strict_accept(
            target,
            draft,
            warmup_force=warmup_force,
            force_base=force_base,
            force_frac=force_frac,
            real_draft_rows=real_draft_rows,
            rng_pool=rng_pool,
            rng_counter=rng_counter,
            rng=rng,
        )
        prepared = dspark_generation_prepare(
            *accepted,
            position_ids,
            slots,
            ctx_len,
            valid_len,
            initialized,
            gen_start=gen_start,
            num_rows=num_rows,
            scratch_slot=scratch_slot,
            draft_len=draft_len,
            window=window,
            position_cap=position_cap,
        )
        return (*accepted, *prepared)
    device = draft.device
    accepted = torch.empty((num_gens, draft_len + 1), dtype=torch.int32, device=device)
    num_accepted = torch.empty((num_gens,), dtype=torch.int32, device=device)
    bonus, main_rows, start_pos, valid_out = torch.empty(
        4, num_gens, dtype=torch.int64, device=device
    )
    interim_rows, interim_pos = torch.empty(
        2, num_gens, draft_len, dtype=torch.int64, device=device
    )
    interim_valid = torch.empty(num_gens, draft_len, dtype=torch.bool, device=device)
    if target.dim() == 2:
        target = dspark_argmax_partials(target)
    chunks = target.shape[1] if target.dim() == 2 else 0
    tail_pdl = not multi_cta and _tail_pdl(num_gens)
    signature = (
        rng,
        real_draft_rows is not None,
        target.dtype,
        draft.dtype,
        window,
        position_cap,
        position_ids.dtype,
        multi_cta,
        (multi_cta and TRTLLM_ENABLE_PDL) or tail_pdl,
    )
    # One request per warp: more requests would loop on the CTA's two warps, which is slower.
    small = tail_pdl and num_gens <= DSparkAcceptPrepareKernel64.threads // 32
    advance = advance_counter and force == 2 and single_cta
    compiled = _compile_accept_prepare(
        draft_len, chunks, force, force_base or 0, *signature, small=small, advance=advance
    )
    if warmup_force:
        force = 0
        compiled = _compile_accept_prepare(draft_len, chunks, 0, 0, *signature, small=small)
    compiled(
        target,
        draft,
        real_draft_rows.view(torch.uint8) if real_draft_rows is not None else None,
        rng_pool if force == 2 else None,
        rng_counter if force == 2 else None,
        force_frac,
        accepted,
        num_accepted,
        position_ids,
        slots,
        ctx_len,
        valid_len,
        initialized.view(torch.uint8),
        bonus,
        main_rows,
        start_pos,
        valid_out,
        interim_rows,
        interim_pos,
        interim_valid.view(torch.uint8),
        gen_start,
        num_rows - 1,
        scratch_slot,
    )
    return (
        accepted,
        num_accepted,
        bonus,
        main_rows,
        start_pos,
        valid_out,
        interim_rows,
        interim_pos,
        interim_valid,
    )


class DSparkDraftBlockInputsKernel:
    """One CTA per draft block row ``(g, j)`` builds the inputs of the first draft stage.

    The row token is the bonus token for ``j == 0`` and the noise token otherwise; its
    embedding row (zero for an id outside the table) is written ``hc_mult`` times. The
    row also copies its RoPE phase at ``start_pos[g] + 1 + j`` (row ``j == 0`` also the
    phase at ``start_pos[g]``) and the one-hot input mix on residual stream 0.

    ``use_pdl``: a noise row's static embedding loads before ``griddepcontrol.wait``, everything else after it.
    """

    threads = 128
    vec = 8
    freq_vec = 4

    def __init__(
        self,
        block_size: int,
        noise_token_id: int,
        hc_mult: int,
        hidden: int,
        rope_dim: int,
        use_pdl: bool = False,
    ):
        self.block_size = block_size
        self.noise_token_id = noise_token_id
        self.hc_mult = hc_mult
        self.vectors = hidden // (self.vec * self.threads)
        self.freq_vectors = rope_dim // self.freq_vec
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        bonus: cute.Tensor,
        start_pos: cute.Tensor,
        weight: cute.Tensor,
        freqs: cute.Tensor,
        draft_ids: cute.Tensor,
        x: cute.Tensor,
        main_freqs: cute.Tensor,
        block_freqs: cute.Tensor,
        pre_mix: Optional[cute.Tensor],
        stream: cuda.CUstream,
    ):
        copy_x = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        copy_freqs = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
        )
        self.kernel(
            bonus,
            start_pos,
            weight,
            freqs,
            draft_ids,
            x,
            main_freqs,
            block_freqs,
            pre_mix,
            copy_x,
            copy_freqs,
        ).launch(
            grid=[bonus.shape[0] * self.block_size, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        bonus: cute.Tensor,
        start_pos: cute.Tensor,
        weight: cute.Tensor,
        freqs: cute.Tensor,
        draft_ids: cute.Tensor,
        x: cute.Tensor,
        main_freqs: cute.Tensor,
        block_freqs: cute.Tensor,
        pre_mix: Optional[cute.Tensor],
        copy_x: cute.CopyAtom,
        copy_freqs: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        g = row // self.block_size
        j = row - g * self.block_size
        token = Int64(self.noise_token_id)

        weight_v = cute.logical_divide(weight, (None, self.vec))
        values = []
        for k in cutlass.range_constexpr(self.vectors):
            value = cute.make_rmem_tensor(cute.make_layout((self.vec,)), BFloat16)
            value.fill(0.0)
            values.append(value)
        if cutlass.const_expr(self.use_pdl):
            # The noise rows' embedding is static: loaded under the producer's tail.
            if j != 0:
                if token >= Int64(0):
                    if token < Int64(weight.shape[0]):
                        for k in cutlass.range_constexpr(self.vectors):
                            cute.copy(
                                copy_x,
                                weight_v[Int32(token), (None, tid + k * self.threads)],
                                values[k],
                            )
            griddepcontrol_wait()
            if j == 0:
                token = bonus[g]
                if token >= Int64(0):
                    if token < Int64(weight.shape[0]):
                        for k in cutlass.range_constexpr(self.vectors):
                            cute.copy(
                                copy_x,
                                weight_v[Int32(token), (None, tid + k * self.threads)],
                                values[k],
                            )
        else:
            if j == 0:
                token = bonus[g]
            if token >= Int64(0):
                if token < Int64(weight.shape[0]):
                    for k in cutlass.range_constexpr(self.vectors):
                        cute.copy(
                            copy_x,
                            weight_v[Int32(token), (None, tid + k * self.threads)],
                            values[k],
                        )

        warp = tid // cute.arch.WARP_SIZE
        lane = tid % cute.arch.WARP_SIZE
        if warp == 0:
            if lane < self.freq_vectors:
                freqs_v = cute.logical_divide(freqs, (None, self.freq_vec))
                block_v = cute.logical_divide(block_freqs, (None, self.freq_vec))
                phase = cute.make_rmem_tensor(cute.make_layout((self.freq_vec,)), Float32)
                cute.copy(copy_freqs, freqs_v[Int32(start_pos[g]) + 1 + j, (None, lane)], phase)
                cute.copy(copy_freqs, phase, block_v[row, (None, lane)])
        if warp == 1:
            if j == 0:
                if lane < self.freq_vectors:
                    freqs_v = cute.logical_divide(freqs, (None, self.freq_vec))
                    main_v = cute.logical_divide(main_freqs, (None, self.freq_vec))
                    phase = cute.make_rmem_tensor(cute.make_layout((self.freq_vec,)), Float32)
                    cute.copy(copy_freqs, freqs_v[Int32(start_pos[g]), (None, lane)], phase)
                    cute.copy(copy_freqs, phase, main_v[g, (None, lane)])
        if warp == 2:
            if lane == 0:
                draft_ids[g, j] = token
            if cutlass.const_expr(pre_mix is not None):
                if lane < self.hc_mult:
                    mix = Float32(0.0)
                    if lane == 0:
                        mix = Float32(1.0)
                    pre_mix[row, lane] = mix

        x_v = cute.logical_divide(x, (None, self.vec))
        for h in cutlass.range_constexpr(self.hc_mult):
            for k in cutlass.range_constexpr(self.vectors):
                cute.copy(
                    copy_x, values[k], x_v[row * self.hc_mult + h, (None, tid + k * self.threads)]
                )


DSparkDraftBlockInputsKernel.kernel.set_name_prefix(
    DSparkDraftBlockInputsKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_block_inputs(
    block_size: int,
    noise_token_id: int,
    hc_mult: int,
    hidden: int,
    rope_dim: int,
    pre_mix: bool,
    use_pdl: bool = False,
):
    gens = cute.sym_int()
    rows = cute.sym_int()

    def matrix(dtype, num_rows, columns):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (num_rows, columns), stride_order=(1, 0), assumed_align=16
        )

    kernel = DSparkDraftBlockInputsKernel(
        block_size, noise_token_id, hc_mult, hidden, rope_dim, use_pdl=use_pdl
    )
    return cute.compile(
        kernel,
        cute.runtime.make_fake_compact_tensor(Int64, (gens,), stride_order=(0,)),
        cute.runtime.make_fake_compact_tensor(Int64, (gens,), stride_order=(0,)),
        matrix(BFloat16, cute.sym_int(), hidden),
        matrix(Float32, cute.sym_int(), rope_dim),
        matrix(Int64, gens, block_size),
        matrix(BFloat16, cute.sym_int(), hidden),
        matrix(Float32, gens, rope_dim),
        matrix(Float32, rows, rope_dim),
        matrix(Float32, rows, hc_mult) if pre_mix else None,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def dspark_draft_block_inputs(
    bonus: torch.Tensor,
    start_pos: torch.Tensor,
    embedding: torch.Tensor,
    freqs_cis: torch.Tensor,
    *,
    block_size: int,
    noise_token_id: int,
    hc_mult: int,
    pre_mix: bool,
) -> Optional[tuple]:
    """Build the first-stage inputs of ``G`` draft blocks in one launch.

    ``bonus`` and ``start_pos`` are int64 ``[G]``, ``embedding`` the BF16 ``[vocab, hidden]``
    table and ``freqs_cis`` the complex64 ``[positions, rope_dim // 2]`` RoPE table.

    Returns the hc-replicated block embeddings ``[G, block, hc_mult, hidden]``, the block
    token ids ``[G, block]``, the ``(main [G, 1, rope_dim // 2], block [G, block, rope_dim // 2])``
    RoPE phases and, with ``pre_mix``, the one-hot input mix ``[G, block, hc_mult, 1]``; None
    when the shapes are not supported.
    """
    gens = bonus.shape[0]
    hidden = embedding.shape[1]
    half = freqs_cis.shape[1]
    kernel = DSparkDraftBlockInputsKernel
    if (
        gens == 0
        or bonus.dtype != torch.int64
        or start_pos.dtype != torch.int64
        or embedding.dtype != torch.bfloat16
        or hidden % (kernel.vec * kernel.threads)
        or (2 * half) % kernel.freq_vec
        or 2 * half // kernel.freq_vec > cute.arch.WARP_SIZE
        or hc_mult > cute.arch.WARP_SIZE
    ):
        return None
    device = bonus.device
    x = torch.empty(gens, block_size, hc_mult, hidden, dtype=embedding.dtype, device=device)
    draft_ids = torch.empty(gens, block_size, dtype=torch.int64, device=device)
    main_freqs = torch.empty(gens, 1, half, dtype=freqs_cis.dtype, device=device)
    block_freqs = torch.empty(gens, block_size, half, dtype=freqs_cis.dtype, device=device)
    mix = (
        torch.empty(gens, block_size, hc_mult, 1, dtype=torch.float32, device=device)
        if pre_mix
        else None
    )
    compiled = _compile_block_inputs(
        block_size, noise_token_id, hc_mult, hidden, 2 * half, pre_mix, use_pdl=_tail_pdl(gens)
    )
    compiled(
        bonus,
        start_pos,
        embedding,
        torch.view_as_real(freqs_cis).view(-1, 2 * half),
        draft_ids,
        x.view(-1, hidden),
        torch.view_as_real(main_freqs).view(gens, 2 * half),
        torch.view_as_real(block_freqs).view(-1, 2 * half),
        None if mix is None else mix.view(-1, hc_mult),
    )
    return x, draft_ids, (main_freqs, block_freqs), mix
