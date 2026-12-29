# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched verification input preparation and fused acceptance/KV bookkeeping on SM103."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import from_dlpack


class K31VerifyInputKernel:
    @cute.jit
    def __call__(
        self,
        logits,
        slots,
        drafts,
        offsets,
        result,
        ids,
        offset_out,
        dummy: Int64,
        delta: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(logits, slots, drafts, offsets, result, ids, offset_out, dummy, delta).launch(
            grid=(cute.ceil_div(logits.shape[1], 512), logits.shape[0], 1),
            block=(128, 1, 1),
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, logits, slots, drafts, offsets, result, ids, offset_out, dummy: Int64, delta: Int64
    ):
        tile, row, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        steps = drafts.shape[1] + 1
        request = row // steps
        padding = (dummy > 0) & (Int64(slots[request]) == dummy)
        for j in cutlass.range_constexpr(4):
            c = tile * 512 + thread + j * 128
            if c < logits.shape[1]:
                x = logits[row, c]
                result[row, c] = cutlass.select_(padding, result.element_type(0.0), x)
        if (row % steps == 0) & (tile == 0):
            if thread < drafts.shape[1]:
                ids[request, thread] = Int32(drafts[request, thread])
            if thread == 0:
                offset_out[request] = Int64(offsets[request]) + delta


class K31VerifyCommitKernel:
    def __init__(self, force, draw, record):
        self.force = force
        self.draw = draw
        self.record = record

    @cute.jit
    def __call__(
        self,
        tokens,
        counts,
        drafts,
        pool,
        counter,
        base: Int32,
        maximum: Int32,
        fraction: Float32,
        advance: Int64,
        slot_stride: Int64,
        mask: Int64,
        slots,
        dummy,
        previous,
        length,
        rewind,
        stream: cuda.CUstream,
    ):
        threads = cute.ceil_div(drafts.shape[0] * drafts.shape[1], 32) * 32
        self.kernel(
            tokens,
            counts,
            drafts,
            pool,
            counter,
            base,
            maximum,
            fraction,
            advance,
            slot_stride,
            mask,
            slots,
            dummy,
            previous,
            length,
            rewind,
        ).launch(grid=(1, 1, 1), block=(threads, 1, 1), use_pdl=True, stream=stream)

    @cute.kernel
    def kernel(
        self,
        tokens,
        counts,
        drafts,
        pool,
        counter,
        base: Int32,
        maximum: Int32,
        fraction: Float32,
        advance: Int64,
        slot_stride: Int64,
        mask: Int64,
        slots,
        dummy,
        previous,
        length,
        rewind,
    ):
        t, _, _ = cute.arch.thread_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        batch, k = drafts.shape
        if t < batch * k:
            tokens[t // k, 1 + t % k] = drafts[t // k, t % k]
        if cutlass.const_expr(self.draw):
            # The reference advances once per batch, including padded rows. Read
            # the same step on every lane before the leader publishes it.
            step = Int64(counter[0]) + Int64(1)
            if cutlass.const_expr(batch > 1):
                cute.arch.barrier()
            if t == 0:
                counter[0] = step
        if t < batch:
            total = Int32(counts[t])
            if cutlass.const_expr(self.force):
                total = base
                if cutlass.const_expr(self.draw):
                    index = (step * advance + Int64(t) * slot_stride) & mask
                    total += Int32(Float32(pool[index]) < fraction)
                total = cutlass.min(total, maximum)
                counts[t] = total
            if cutlass.const_expr(self.record):
                slot = Int32(slots[t])
                if Int32(dummy[t]) == 0:
                    previous[slot] = cutlass.max(total - 1, 0)
                rewind[t] = 1 - total
                length[t] = Int32(length[t]) + 1


K31VerifyInputKernel.kernel.set_name_prefix(
    K31VerifyInputKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
K31VerifyCommitKernel.kernel.set_name_prefix(
    K31VerifyCommitKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _operand(t):
    if t is None:
        return None
    return from_dlpack(t.detach(), assumed_align=t.element_size())


def _geometry(*args):
    return tuple(
        (t.dtype, tuple(t.shape), t.stride()) if isinstance(t, torch.Tensor) else None for t in args
    )


def _stream(device):
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


_input = {}
_commit = {}


def prepare(logits, drafts, slots, offsets, dummy, rng_delta):
    batch, k = drafts.shape
    width = logits.shape[1]
    src = logits[: batch * (k + 1)]
    result = logits.new_empty((batch * (k + 1), width))
    ids = torch.empty_like(drafts, dtype=torch.int32, memory_format=torch.contiguous_format)
    offset = offsets.new_empty((batch,))
    raw = (src, slots, drafts, offsets, result, ids, offset)
    args = (*[_operand(x) for x in raw], Int64(dummy), Int64(rng_delta))
    key = (logits.device, _geometry(*raw))
    fn = _input.get(key)
    stream = _stream(logits.device)
    if fn is None:
        fn = cute.compile(K31VerifyInputKernel(), *args, stream)
        _input[key] = fn
    fn(*args, stream)
    return result.view(batch, k + 1, width), ids, offset


def finish(tokens, counts, drafts, params, record=None):
    if params is None:
        base = maximum = advance = slot_stride = 0
        fraction, pool, counter, size = 0.0, None, None, 1
    else:
        base, maximum, fraction, pool, counter, advance, slot_stride, size = params
    if record is None:
        slots = dummy = previous = length = rewind = None
    else:
        slots, dummy, previous, length = record
        rewind = torch.empty_like(length)
        dummy = dummy.view(torch.uint8)
    pool = pool.view(-1) if pool is not None else None
    counter = counter.reshape(-1) if counter is not None else None
    inputs = (tokens, counts, drafts, pool, counter)
    outputs = (slots, dummy, previous, length, rewind)
    args = (
        *map(_operand, inputs),
        Int32(base),
        Int32(maximum),
        Float32(fraction),
        Int64(advance),
        Int64(slot_stride),
        Int64(size - 1),
        *map(_operand, outputs),
    )
    mode = (params is not None, pool is not None, record is not None)
    key = (tokens.device, mode, _geometry(*inputs, *outputs))
    fn = _commit.get(key)
    st = _stream(tokens.device)
    if fn is None:
        fn = cute.compile(K31VerifyCommitKernel(*mode), *args, st)
        _commit[key] = fn
    fn(*args, st)
    return rewind
