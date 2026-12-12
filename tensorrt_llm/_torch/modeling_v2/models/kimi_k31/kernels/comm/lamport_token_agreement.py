# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-kernel MNNVL Lamport int32 token agreement for Kimi K3.1 TEP (SM100 / SM103).

Publishes a contiguous int32 token payload (e.g. ``[B, K]`` draft tokens or verified tokens)
across all ranks of the TP group through its shared one-shot MNNVL Lamport workspace and returns
rank 0's values on every rank. Each int32 is split into two unsigned 16-bit halfwords encoded as
exact non-negative IEEE-754 FP32 values (``[0.0, 65535.0]``), so no int32 bit pattern (including
negative IDs or ``INT32_MIN``) can collide with the ``0x80000000`` Lamport sentinel.

All ranks participate in multicasting their own slot, polling every peer slot, clearing the
previous call's dirty Lamport buffer, and advancing the shared workspace rotation state, keeping
the workspace consistent with ``lamport_allgather``, ``lamport_vocab_gather``,
``oproj_allreduce_push``, and the engine MNNVL all-reduce. Only rank 0's vectors are decoded and
written to ``out``.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam

#: Threads per CTA; one thread owns one 16-byte vector (two int32 values as four FP32 halfwords).
THREADS = 128


def padded_width(tokens: int) -> int:
    """FP32 words per rank needed to carry ``tokens`` int32 values as 16-byte halfword vectors."""
    return (2 * tokens + 3) // 4 * 4


def required_bytes(tokens: int, world: int) -> int:
    """Bytes of one Lamport buffer needed for ``tokens`` int32 values across ``world`` ranks."""
    return world * padded_width(tokens) * 4


class LamportTokenAgreementKernel:
    """One-shot MNNVL Lamport agreement of ``tokens`` contiguous int32 values across ``world`` ranks.

    Grid ``ceil(world * ceil(tokens / 2) / 128) + 1`` CTAs of 128 threads: worker CTAs multicast
    this rank's vectors, poll every other rank's vectors, decode rank 0's vectors into ``out``,
    and clear the previous call's dirty buffer; the final CTA advances the workspace rotation state.
    """

    def __init__(self, world: int, tokens: int, use_pdl: bool):
        if world <= 1:
            raise ValueError(f"world={world} must be > 1")
        if tokens <= 0:
            raise ValueError(f"tokens={tokens} must be > 0")
        width = padded_width(tokens)
        self.W = world
        self.tokens = tokens
        self.width = width
        self.own_vecs = width // 4
        self.vecs = world * self.own_vecs
        self.cols = (self.vecs + THREADS - 1) // THREADS
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        x: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        out: Int64,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, uc_local, mc_base, flags, out, rank).launch(
            grid=(self.cols + 1, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_vector(self, x: Int64, local_vector: Int32):
        # Each 16-byte vector transmits two int32 values as four exact non-negative FP32 halfwords.
        row = cute.make_tensor(
            cute.make_ptr(Int32, x, cute.AddressSpace.gmem, assumed_align=4),
            cute.make_layout(self.tokens),
        )
        pos = 2 * local_vector
        first = row[pos]
        second = Int32(0)
        if pos + 1 < self.tokens:
            second = row[pos + 1]
        return (
            Float32(first & 65535).bitcast(Int32),
            Float32((first >> 16) & 65535).bitcast(Int32),
            Float32(second & 65535).bitcast(Int32),
            Float32((second >> 16) & 65535).bitcast(Int32),
        )

    @cute.jit
    def _store_vector(self, out: Int64, vector: Int32, words):
        # All ranks participate in polling and buffer rotation; only rank 0's payload is written.
        if vector < self.own_vecs:
            row = cute.make_tensor(
                cute.make_ptr(Int32, out, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout(self.tokens),
            )
            pos = 2 * vector
            row[pos] = Int32(words[0].bitcast(Float32)) | (Int32(words[1].bitcast(Float32)) << 16)
            if pos + 1 < self.tokens:
                row[pos + 1] = Int32(words[2].bitcast(Float32)) | (
                    Int32(words[3].bitcast(Float32)) << 16
                )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags: Int64,
        out: Int64,
        rank: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        workers = self.cols
        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.vecs * 16
        # The input and the rotation state are the previous grids' (the previous call's included).
        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()
        if bidx == workers:
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < workers:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), Int32(row_bytes), Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
        else:
            v = bidx * THREADS + tidx
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))
            if v < self.vecs:
                off = Int64(v) * 16
                q = v // self.own_vecs
                if q == rank:
                    s = self._load_vector(x, v - rank * self.own_vecs)
                    _lam.multimem_st_v4(
                        _lam.stage_addr(mc_base, cur, Int32(0), 1, nbytes) + off,
                        s[0],
                        s[1],
                        s[2],
                        s[3],
                    )
                    self._store_vector(out, v, s)
                else:
                    w = _lam.poll_v4(_lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + off)
                    self._store_vector(out, v, w)
            # Re-arm the previous call's buffer (every stage it used) while the payload travels.
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                bidx * THREADS + tidx,
                Int32(workers * THREADS),
            )


LamportTokenAgreementKernel.kernel.set_name_prefix(
    LamportTokenAgreementKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled(world: int, tokens: int, use_pdl: bool):
    pointer = Int64(1 << 20)
    kernel = LamportTokenAgreementKernel(world, tokens, use_pdl)
    return cute.compile(
        kernel,
        pointer,
        pointer,
        pointer,
        pointer,
        pointer,
        Int32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_lamport_token_agreement(
    ws: "_lam.LamportWorkspace",
    rows: torch.Tensor,
    out: torch.Tensor,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Exchange contiguous int32 ``rows`` over ``ws`` and write rank 0's values into ``out``."""
    tokens = rows.numel()
    need = required_bytes(tokens, ws.world)
    if need > ws.bytes_per_buffer:
        raise ValueError(
            f"Lamport buffer of {ws.bytes_per_buffer} B too small for {tokens} tokens x {ws.world}"
        )
    _compiled(ws.world, tokens, use_pdl)(
        Int64(rows.data_ptr()),
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int64(out.data_ptr()),
        Int32(ws.rank),
        cuda.CUstream(torch.cuda.current_stream(rows.device).cuda_stream),
    )
    return out


__all__ = [
    "LamportTokenAgreementKernel",
    "THREADS",
    "padded_width",
    "required_bytes",
    "run_lamport_token_agreement",
]
