# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The CTA grid and the thread layout of the push, the merge and the up-projection are adapted from
# vLLM (Apache-2.0), with TensorRT-LLM changes: DcpValue in
# https://github.com/vllm-project/vllm/blob/dc2137cd398462c0b1bc5367aeb8d0c56c7ef007/vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/mla/dcp.py
"""Kimi K3.1 Helix (TP 1 x CP ``W``) MLA generation: the exchange after the attention kernel as one
kernel (SM100 / SM103 / SM107).

Under Helix every rank attends to its own shard of a request's KV with all ``H`` heads and rank
``w`` owns heads ``[w HC, (w + 1) HC)``, ``HC = H / W``, for the output projection. After the
attention kernel a rank holds, per row and head, a 512-wide latent partial and the softmax
statistics ``(max, sum)`` of its shard. The owner of a head needs its ``W`` partials combined with
the weights ``sum_w exp(max_w - max) / total``, up-projected to the 128 values of the head
(``v_b_proj``) and multiplied by the sigmoid output gate. The partials and the statistics are read
where the attention kernel wrote them, rows ``x_stride`` and ``s_stride`` bytes apart: heads the
backend pads behind the ``H`` real ones are skipped without a copy.

:class:`K31HelixValueKernel` does all of it in one launch per rank, 512 threads per CTA, grid
``(HC, row tiles of 16, pushers)``:

* Before ``griddepcontrol.wait`` a merging CTA (``z == 0``) loads its head's V weight into
  registers: it depends on nothing the attention kernel writes.
* After the wait every CTA releases the dependents (the output projection then loads its weight
  while this kernel runs) and pushes: the statistics of every (row, head) into the statistics
  cell ``(slot, row, head, rank)`` of the head's owner, then the latent rows in 16-byte stores
  into the owner's latent cell, both through the owner's unicast mapping, grid-strided over all
  threads of the grid. A row the rank contributes nothing to (flagged, or a sum that is not a
  positive finite number) sends the statistics ``(-inf, +0)`` and no latent row.
* A merging CTA then combines the rows ``16 y ...`` of its head: warp ``r`` polls the ``W``
  statistics of row ``16 y + r`` and forms the weights (FP32; ``-1`` marks a source without a
  latent row); every thread polls its 16 bytes of the non-empty sources of two rows, adds them
  weighted in source order (FP32 FMAs) and rounds the sum to BF16 into shared memory; the 16 rows
  go through the V weight on the tensor cores (BF16 ``mma.sync``, FP32 accumulation, 16 warps x
  8 value columns), are rounded to BF16 and gated with the arithmetic of ``k31_sigmoid_gate_mul``
  (``ops/activation/sigmoid_gate_mul``).

``dedicated_pushers`` changes which CTA does what, not a value: the merging CTAs do not push, and
one more layer of push-only CTAs sends all of the rank's rows. Every peer's merge waits for this
rank's last row, and a merging CTA's share of the push came after its V weight load; now that
load runs beside the push, and the merging CTA forms the gate's sigmoid while the rows are on
their way. Only for a launch whose grid then still has at most one CTA per SM (see *Progress*);
another launch keeps the roles above.

The generic path does the same in separate kernels (``helix_target_combine``: FIFO all-to-all and
``helix_post_process_native``, then the V up-projection and the gate); the values agree up to the
rounding points, and only the owner's ``HC`` heads of the V weight are read. Two cases differ
on purpose: a (row, head) no rank contributes to comes out as zeros (the generic combine divides
by a zero total there), and a rank whose statistics of an unflagged row are unusable is left out
of that row instead of spreading a NaN.

Receive buffers (MNNVL memory every rank maps): every 32-bit word of a cell that has not arrived
holds the Lamport sentinel ``0x80000000``. A sender never stores that word (``-0`` BF16 values and
a ``-0`` maximum are sent as ``+0``), a reader polls a cell until none of its words is the
sentinel and puts the sentinels back once it has read it. Nothing else is exchanged, so a merge
does not depend on the order in which the peers' stores arrive. A cell is never polled before it
is complete and re-armed while a later call's store to it is in flight: consecutive calls take
different slots (the rotation below), a rank can only push call ``n + 2`` once its own call
``n + 1`` has completed, that needs every peer's statistics of call ``n + 1``, and a peer pushes
those after its ``griddepcontrol.wait``, i.e. after its call ``n`` has completed, re-arm included.

Slot rotation: the rotation lives on the device, in a state word of each rank's workspace. Every
CTA reads it after its ``griddepcontrol.wait`` (the last launch has completed then) and takes the
slot after the last one; the CTA that completes the count of reads stores that slot. Every rank
makes the same sequence of launches, so the ranks agree on each slot without the host, and a
CUDA graph replay rotates the slots as an eager call does.

Progress: a merging CTA spins while it waits, for other ranks' pushes (they run on their GPUs)
and for its own rank's, which every CTA of this grid stores before it merges (with
``dedicated_pushers`` the push-only CTAs store them meanwhile, on SMs of their own); the grid is
at most one CTA per SM, and the kernel behind it starts only once every CTA here has passed its
wait.

The CTA grid and the thread layout of the push, the merge and the up-projection follow ``DcpValue``
of the vLLM Kimi K3 decode kernels (``specialized_decode/cutedsl/mla/dcp.py``).
"""

from __future__ import annotations

import functools
from typing import List, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (
    _asm,
    _fv,
    _iv,
    _lv,
    _unpack,
    add_f32,
    clean4,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    ld_nc_u64,
    ld_v4,
    ld_volatile_v4,
    pack_bf16x2,
    sanitize_bf16x2,
    st_sentinel_v4,
    st_u32,
    st_v4,
)

#: The 32-bit word of a cell that has not arrived (``-0.0``).
SENTINEL = -2147483648  # 0x80000000
#: Threads per CTA: one 16-byte chunk of two latent rows per thread, 16 warps x 8 value columns.
THREADS = 512
#: Rows a merging CTA combines (the M of ``mma.sync.m16n8k16``).
ROWS = 16
#: Latent and value width of a head (``kv_lora_rank``, ``v_head_dim``) the thread layout serves.
LATENT = 512
VALUE = 128
#: 16-byte chunks of a latent row.
CHUNKS = LATENT // 8
#: BF16 values per staged row in shared memory (544: a row is 1088 bytes, so consecutive rows start 16 banks apart).
PITCH = 544
#: Slots of a receive buffer (see :class:`K31HelixValue`).
SLOTS = 3
#: Largest ``rows_max`` of a group workspace's receive buffers. Every rank of a group passes the same
#: ``rows_max``, so the cell layout of the ranks cannot differ.
MAX_ROWS = 128
#: Largest group.
MAX_WORLD = 16
#: Bytes of a latent cell and of a statistics cell.
LATENT_BYTES = LATENT * 2
STATS_BYTES = 8
#: FP32 bits of ``-inf``: with a ``+0`` sum, the statistics of a row a rank contributes nothing to.
_NEG_INF_BITS = -8388608  # 0xFF800000

assert THREADS == ROWS // 2 * CHUNKS and THREADS // 32 * 8 == VALUE


# ---------------------------------------------------------------------------
# Inline PTX helpers (the Lamport ones come from kernels/comm/lamport_ar)
# ---------------------------------------------------------------------------


@dsl_user_op
def _ld_v2(addr, *, loc=None, ip=None):
    """8 bytes of a tensor the previous grid wrote."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 2, loc=loc, ip=ip)


@dsl_user_op
def _ld_volatile_v2(addr, *, loc=None, ip=None):
    """8 bytes of a statistics cell, read past L1."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.volatile.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 2, loc=loc, ip=ip)


@dsl_user_op
def _st_v2(addr, v0, v1, *, loc=None, ip=None):
    """8-byte store to local memory or to a peer's unicast mapping."""
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_sentinel_v2(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nmov.b32 t, 0x80000000;\nst.global.v2.b32 [$0], {t, t};\n}",
        "l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clean2(w0, w1, *, loc=None, ip=None):
    """1 if neither word is the sentinel (the statistics have arrived)."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x80000000;\nsetp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_u8(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.u8 $0, [$1];", "=r,l", loc=loc, ip=ip)
    )


@dsl_user_op
def _ld_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.u32 $0, [$1];", "=r,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ld_relaxed_u32(addr, *, loc=None, ip=None):
    """A word of the rotation state, read at GPU scope."""
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_u32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_u32(addr, value, *, loc=None, ip=None):
    """``atomicAdd`` at GPU scope with acquire-release order; returns the old value."""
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
def _sts_u32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _sent_stats(max_bits, sum_bits, flagged, *, loc=None, ip=None):
    """``(max, sum, sent)`` a rank sends for a (row, head): its statistics and 1, or
    ``(-inf, +0)`` and 0 where it contributes nothing (``flagged`` != 0, or a maximum or a sum
    that is not finite, or a sum that is not positive). A ``-0`` maximum is sent as ``+0``: no
    word of a sent cell is the sentinel."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 3),
        [_iv(v, loc=loc, ip=ip) for v in (max_bits, sum_bits, flagged)],
        "{\n.reg .pred p, q;\n.reg .f32 fm, fs;\n.reg .b32 a, b, c;\n"
        "mov.b32 fm, $3;\nmov.b32 fs, $4;\n"
        "setp.gt.f32 p, fs, 0f00000000;\nsetp.lt.and.f32 p, fs, 0f7F800000, p;\n"
        "setp.gt.and.f32 p, fm, 0fFF800000, p;\nsetp.lt.and.f32 p, fm, 0f7F800000, p;\n"
        "setp.eq.and.b32 p, $5, 0, p;\n"
        "selp.b32 a, $3, 0xFF800000, p;\nselp.b32 b, $4, 0, p;\nselp.u32 c, 1, 0, p;\n"
        "setp.eq.b32 q, a, 0x80000000;\nselp.b32 a, 0, a, q;\n"
        "mov.b32 $0, a;\nmov.b32 $1, b;\nmov.b32 $2, c;\n}",
        "=r,=r,=r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 3, loc=loc, ip=ip)


@dsl_user_op
def _bits_f32(word, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_iv(word, loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _bf16x2_f32(word, *, loc=None, ip=None):
    """(low, high) BF16 of a pair as FP32."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 lo, hi;\nshl.b32 lo, $2, 16;\nand.b32 hi, $2, 0xffff0000;\n"
        "mov.b32 $0, lo;\nmov.b32 $1, hi;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(v, loc=loc, ip=ip) for v in (a, b, c)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmul(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp(a, *, loc=None, ip=None):
    """The correctly rounded ``1 / a``."""
    return Float32(
        _asm(T.f32(), [_fv(a, loc=loc, ip=ip)], "rcp.rn.f32 $0, $1;", "=f,f", loc=loc, ip=ip)
    )


@dsl_user_op
def _shfl_bfly(value, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bar_sync(*, loc=None, ip=None):
    _asm(None, [], "bar.sync 0;", "", loc=loc, ip=ip)


@dsl_user_op
def _sts_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _fv(value, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(), [_iv(addr, loc=loc, ip=ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _sts_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _mma_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """``c + a @ b`` on the tensor cores: m16n8k16, BF16 operands, FP32 accumulation."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(v, loc=loc, ip=ip) for v in (a0, a1, a2, a3, b0, b1)]
        + [_fv(v, loc=loc, ip=ip) for v in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 4, loc=loc, ip=ip)


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------


class K31HelixValueKernel:
    """One rank's launch of the exchange (see the module docstring).

    ``world`` ranks, ``heads`` heads per rank before the exchange (``heads / world`` owned).
    ``has_gate``: multiply by the sigmoid of the gate logits. ``do_push`` / ``do_merge``: only for
    a stand-in of the group on one GPU (a merge that spins there keeps the kernels it waits for
    from running): a launch that only pushes and takes the next slot, or one that only merges
    what has been pushed, in the slot of the rank's last push (see :meth:`take_slot`).
    ``dedicated_pushers`` (a launch that pushes and merges, with at least two layers of CTAs):
    layer 0 only merges and the layers above it share the whole push (see the module docstring);
    the values are the same.
    """

    def __init__(
        self,
        world: int,
        heads: int,
        use_pdl: bool,
        has_gate: bool,
        do_push: bool = True,
        do_merge: bool = True,
        dedicated_pushers: bool = False,
    ):
        if not (2 <= world <= MAX_WORLD) or world & (world - 1) or heads % world:
            raise ValueError(f"unsupported group: {world} ranks, {heads} heads")
        assert do_push or do_merge
        assert not dedicated_pushers or (do_push and do_merge)
        self.world = world
        self.heads = heads
        self.owned = heads // world
        self.use_pdl = use_pdl
        self.has_gate = has_gate
        self.do_push = do_push
        self.do_merge = do_merge
        self.dedicated_pushers = dedicated_pushers

    @cute.jit
    def __call__(
        self,
        x_addr: Int64,
        x_stride: Int32,
        s_addr: Int64,
        s_stride: Int32,
        z_addr: Int64,
        g_addr: Int64,
        g_stride: Int32,
        w_addr: Int64,
        out_addr: Int64,
        buf_addr: Int64,
        peers_addr: Int64,
        state_addr: Int64,
        rank: Int32,
        m: Int32,
        rows_max: Int32,
        tiles: Int32,
        pushers: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            # The merged latents of the tile's 16 rows, and their source weights.
            latent: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, ROWS * PITCH], 16]
            scales: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, ROWS * MAX_WORLD], 16]
            # The launch's slot, as thread 0 read it from the rotation state.
            slot: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            x_addr,
            x_stride,
            s_addr,
            s_stride,
            z_addr,
            g_addr,
            g_stride,
            w_addr,
            out_addr,
            buf_addr,
            peers_addr,
            state_addr,
            rank,
            m,
            rows_max,
            tiles,
            pushers,
        ).launch(
            grid=(self.owned, tiles, pushers),
            block=(THREADS, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_addr: Int64,  # bf16 [m, heads * 512], rows x_stride bytes apart: this rank's partials
        x_stride: Int32,
        s_addr: Int64,  # fp32 [m, heads, 2], rows s_stride bytes apart: this shard's (max, sum)
        s_stride: Int32,
        z_addr: Int64,  # uint8 [m]: 1 where this rank contributes nothing to the row; 0: no mask
        g_addr: Int64,  # bf16 [m, owned * 128], rows g_stride bytes apart: gate logits
        g_stride: Int32,
        w_addr: Int64,  # bf16 [owned, 128, 512]: the V weight of this rank's heads
        out_addr: Int64,  # bf16 [m, owned * 128]
        buf_addr: Int64,  # this rank's receive buffer
        peers_addr: Int64,  # int64 [world]: every rank's receive buffer in this rank's mapping
        state_addr: Int64,  # int32 [2]: slot of this rank's last exchange, CTAs that read it
        rank: Int32,
        m: Int32,
        rows_max: Int32,
        tiles: Int32,
        pushers: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        hx, ty, pz = cute.arch.block_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        latent = storage.latent.data_ptr().toint()
        scales = storage.scales.data_ptr().toint()
        cell = storage.slot.data_ptr().toint()
        ctas = tiles * pushers * self.owned
        threads = tiles * pushers * (self.owned * THREADS)
        me = ((pz * tiles + ty) * self.owned + hx) * THREADS + tid
        if cutlass.const_expr(self.dedicated_pushers):
            # Layer 0 only merges: the layers above it share the push.
            threads = tiles * (pushers - 1) * (self.owned * THREADS)
            me = (((pz - 1) * tiles + ty) * self.owned + hx) * THREADS + tid
        if cutlass.const_expr(self.do_merge):
            if pz == 0:
                self.merging_cta(
                    x_addr,
                    x_stride,
                    s_addr,
                    s_stride,
                    z_addr,
                    g_addr,
                    g_stride,
                    w_addr,
                    out_addr,
                    buf_addr,
                    peers_addr,
                    state_addr,
                    rank,
                    m,
                    rows_max,
                    latent,
                    scales,
                    cell,
                    ctas,
                    me,
                    threads,
                )
            else:
                self.pushing_cta(
                    x_addr,
                    x_stride,
                    s_addr,
                    s_stride,
                    z_addr,
                    peers_addr,
                    state_addr,
                    rank,
                    m,
                    rows_max,
                    cell,
                    ctas,
                    me,
                    threads,
                )
        else:
            self.pushing_cta(
                x_addr,
                x_stride,
                s_addr,
                s_stride,
                z_addr,
                peers_addr,
                state_addr,
                rank,
                m,
                rows_max,
                cell,
                ctas,
                me,
                threads,
            )

    @cute.jit
    def take_slot(self, state_addr: Int64, cell: Int32, ctas: Int32):
        """The slot of this launch, from the rank's rotation state ``(slot of the last exchange, CTAs
        that have read it)``; called by every thread of every CTA after the grid-dependency wait.

        Thread 0 reads the state and hands the slot to its CTA through shared memory. A launch that
        pushes starts an exchange: it takes the slot after the last one and counts its CTAs' reads;
        the CTA whose read completes the count stores the new slot and clears the count. A launch
        that only merges completes the exchange the same rank's push-only launch started: it takes
        that launch's slot and changes nothing."""
        tid, _, _ = cute.arch.thread_idx()
        if tid == 0:
            last = _ld_relaxed_u32(state_addr)
            if cutlass.const_expr(self.do_push):
                _sts_u32(cell, (last + 1) % SLOTS)
            else:
                _sts_u32(cell, last)
        _bar_sync()
        slot = _lds_u32(cell)
        if cutlass.const_expr(self.do_push):
            if tid == 0:
                # Release: this CTA's read comes before its count. Acquire: the CTA that completes the
                # count sees every read before it stores the new slot.
                seen = _atom_add_acq_rel_u32(state_addr + Int64(4), Int32(1))
                if seen == ctas - 1:
                    _st_relaxed_u32(state_addr + Int64(4), Int32(0))
                    _st_relaxed_u32(state_addr, slot)
        return slot

    @cute.jit
    def pushing_cta(
        self,
        x_addr: Int64,
        x_stride: Int32,
        s_addr: Int64,
        s_stride: Int32,
        z_addr: Int64,
        peers_addr: Int64,
        state_addr: Int64,
        rank: Int32,
        m: Int32,
        rows_max: Int32,
        cell: Int32,
        ctas: Int32,
        me: Int32,
        threads: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()
        slot = self.take_slot(state_addr, cell, ctas)
        self.push(
            x_addr,
            x_stride,
            s_addr,
            s_stride,
            z_addr,
            peers_addr,
            rank,
            m,
            rows_max,
            slot,
            me,
            threads,
        )

    @cute.jit
    def merging_cta(
        self,
        x_addr: Int64,
        x_stride: Int32,
        s_addr: Int64,
        s_stride: Int32,
        z_addr: Int64,
        g_addr: Int64,
        g_stride: Int32,
        w_addr: Int64,
        out_addr: Int64,
        buf_addr: Int64,
        peers_addr: Int64,
        state_addr: Int64,
        rank: Int32,
        m: Int32,
        rows_max: Int32,
        latent: Int32,
        scales: Int32,
        cell: Int32,
        ctas: Int32,
        me: Int32,
        threads: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        hx, ty, _ = cute.arch.block_idx()
        lane = tid % 32
        warp = tid // 32
        group = lane // 4
        quarter = lane % 4
        # B fragments of the up-projection: value column 8 warp + group of the head, 8 latent
        # columns per 32-wide chunk c (the merged rows are read with the same permutation).
        w_row = w_addr + Int64(((hx * VALUE + 8 * warp + group) * LATENT + 8 * quarter) * 2)
        wb = [ld_v4(w_row + Int64(c * 64)) for c in range(LATENT // 32)]
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()
        slot = self.take_slot(state_addr, cell, ctas)
        if cutlass.const_expr(self.do_push and not self.dedicated_pushers):
            self.push(
                x_addr,
                x_stride,
                s_addr,
                s_stride,
                z_addr,
                peers_addr,
                rank,
                m,
                rows_max,
                slot,
                me,
                threads,
            )
        t0 = ty * ROWS
        col = hx * VALUE + 8 * warp + 2 * quarter
        factors = [Int32(0), Int32(0)]
        if cutlass.const_expr(self.has_gate and self.dedicated_pushers):
            # Needs no row of the exchange: it runs while the rows are on their way.
            for r in cutlass.range_constexpr(2):
                t = t0 + group + 8 * r
                early = Int32(0)
                if t < m:
                    early = self.gate_factor(
                        _ld_u32(g_addr + Int64(t) * Int64(g_stride) + Int64(col * 2))
                    )
                factors[r] = early
        self.weights(buf_addr, scales, m, rows_max, slot, t0, hx, tid)
        _bar_sync()
        self.merge(buf_addr, latent, scales, m, rows_max, slot, t0, hx, tid)
        _bar_sync()
        # 16 rows x 8 value columns per warp: 16 chunks of 32 latent columns, two MMAs each.
        acc0 = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        for c in cutlass.range_constexpr(LATENT // 32):
            at = (32 * c + 8 * quarter) * 2
            x = _lds_v4(latent + group * (PITCH * 2) + at)
            y = _lds_v4(latent + (group + 8) * (PITCH * 2) + at)
            acc0 = _mma_bf16(x[0], y[0], x[1], y[1], wb[c][0], wb[c][1], *acc0)
            acc1 = _mma_bf16(x[2], y[2], x[3], y[3], wb[c][2], wb[c][3], *acc1)
        for r in cutlass.range_constexpr(2):
            t = t0 + group + 8 * r
            if t < m:
                word = pack_bf16x2(
                    add_f32(acc0[2 * r], acc1[2 * r]), add_f32(acc0[2 * r + 1], acc1[2 * r + 1])
                )
                if cutlass.const_expr(self.has_gate and self.dedicated_pushers):
                    word = self.gate_apply(word, factors[r])
                elif cutlass.const_expr(self.has_gate):
                    word = self.gate_apply(
                        word,
                        self.gate_factor(
                            _ld_u32(g_addr + Int64(t) * Int64(g_stride) + Int64(col * 2))
                        ),
                    )
                st_u32(out_addr + Int64((t * (self.owned * VALUE) + col) * 2), word)

    @cute.jit
    def gate_factor(self, logits: Int32):
        """``bf16(1 / (1 + exp(-g)))`` per BF16 half of the gate logits."""
        g_lo, g_hi = _bf16x2_f32(logits)
        s_lo = _rcp(add_f32(Float32(1.0), cute.math.exp(-g_lo, fastmath=False)))
        s_hi = _rcp(add_f32(Float32(1.0), cute.math.exp(-g_hi, fastmath=False)))
        return pack_bf16x2(s_lo, s_hi)

    @cute.jit
    def gate_apply(self, word: Int32, factor: Int32):
        """``bf16(x * factor)`` per BF16 half: with :meth:`gate_factor`, ``sigmoid_gate_mul``."""
        x_lo, x_hi = _bf16x2_f32(word)
        q_lo, q_hi = _bf16x2_f32(factor)
        return pack_bf16x2(_fmul(x_lo, q_lo), _fmul(x_hi, q_hi))

    @cute.jit
    def push(
        self,
        x_addr: Int64,
        x_stride: Int32,
        s_addr: Int64,
        s_stride: Int32,
        z_addr: Int64,
        peers_addr: Int64,
        rank: Int32,
        m: Int32,
        rows_max: Int32,
        slot: Int32,
        me: Int32,
        threads: Int32,
    ):
        """This rank's statistics and latent rows to the owners of their heads; thread ``me`` of
        ``threads`` stores every ``threads``-th cell."""
        heads, owned, world = self.heads, self.owned, self.world
        stats_off = Int64(SLOTS * owned * world * LATENT_BYTES) * Int64(rows_max)
        # The statistics first: an owner needs them to know which latent rows to wait for.
        for i in cutlass.range(me, m * heads, threads, unroll=1):
            row = i // heads
            gh = i - row * heads
            flagged = Int32(0)
            if z_addr != Int64(0):
                flagged = _ld_u8(z_addr + Int64(row))
            raw = _ld_v2(s_addr + Int64(row) * Int64(s_stride) + Int64(gh * STATS_BYTES))
            sent = _sent_stats(raw[0], raw[1], flagged)
            owner = ld_nc_u64(peers_addr + Int64(gh // owned) * 8)
            cell = ((slot * rows_max + row) * owned + gh % owned) * world + rank
            _st_v2(owner + stats_off + Int64(cell) * STATS_BYTES, sent[0], sent[1])
        for i in cutlass.range(me, m * (heads * CHUNKS), threads, unroll=1):
            r = i // CHUNKS  # row * heads + head
            k = i - r * CHUNKS
            row = r // heads
            gh = r - row * heads
            flagged = Int32(0)
            if z_addr != Int64(0):
                flagged = _ld_u8(z_addr + Int64(row))
            raw = _ld_v2(s_addr + Int64(row) * Int64(s_stride) + Int64(gh * STATS_BYTES))
            sent = _sent_stats(raw[0], raw[1], flagged)
            if sent[2] != 0:
                w = ld_v4(x_addr + Int64(row) * Int64(x_stride) + Int64((gh * LATENT + 8 * k) * 2))
                owner = ld_nc_u64(peers_addr + Int64(gh // owned) * 8)
                cell = ((slot * rows_max + row) * owned + gh % owned) * world + rank
                st_v4(
                    owner + Int64(cell) * LATENT_BYTES + Int64(k * 16),
                    sanitize_bf16x2(w[0]),
                    sanitize_bf16x2(w[1]),
                    sanitize_bf16x2(w[2]),
                    sanitize_bf16x2(w[3]),
                )

    @cute.jit
    def weights(
        self,
        buf_addr: Int64,
        scales: Int32,
        m: Int32,
        rows_max: Int32,
        slot: Int32,
        t0: Int32,
        hx: Int32,
        tid: Int32,
    ):
        """Warp ``r``: the source weights of row ``t0 + r`` into ``scales[r]`` (lane ``s`` polls
        and re-arms the statistics of source ``s``); ``-1`` for a source that sent no latent row."""
        owned, world = self.owned, self.world
        stats_off = Int64(SLOTS * owned * world * LATENT_BYTES) * Int64(rows_max)
        lane = tid % 32
        warp = tid // 32
        row = t0 + warp
        if row < m:
            mx = _bits_f32(Int32(_NEG_INF_BITS))
            sm = Float32(0.0)
            if lane < world:
                cell = ((slot * rows_max + row) * owned + hx) * world + lane
                addr = buf_addr + stats_off + Int64(cell) * STATS_BYTES
                st = _ld_volatile_v2(addr)
                while _clean2(st[0], st[1]) == 0:
                    st = _ld_volatile_v2(addr)
                _st_sentinel_v2(addr)
                mx = _bits_f32(st[0])
                sm = _bits_f32(st[1])
            top = mx
            for off in (16, 8, 4, 2, 1):
                top = _fmax(top, _shfl_bfly(top, off))
            part = Float32(0.0)
            if sm > Float32(0.0):
                part = _fmul(sm, cute.math.exp(mx - top, fastmath=False))
            total = part
            for off in (16, 8, 4, 2, 1):
                total = add_f32(total, _shfl_bfly(total, off))
            scale = Float32(-1.0)
            if sm > Float32(0.0):
                # total >= the part of the source with the largest maximum, its sum, > 0.
                scale = _fmul(part, _rcp(total))
            if lane < world:
                _sts_f32(scales + (warp * MAX_WORLD + lane) * 4, scale)

    @cute.jit
    def poll_add(self, src: Int64, words, scale: Float32, merged):
        """Poll the 16-byte chunk at ``src`` (``words``: its first load) until it has arrived,
        re-arm it and add it, weighted by ``scale``, to ``merged``."""
        while clean4(words[0], words[1], words[2], words[3]) == 0:
            words = ld_volatile_v4(src)
        st_sentinel_v4(src)
        for e in cutlass.range_constexpr(4):
            lo, hi = _bf16x2_f32(words[e])
            merged[2 * e] = _fma(scale, lo, merged[2 * e])
            merged[2 * e + 1] = _fma(scale, hi, merged[2 * e + 1])

    @cute.jit
    def merge(
        self,
        buf_addr: Int64,
        latent: Int32,
        scales: Int32,
        m: Int32,
        rows_max: Int32,
        slot: Int32,
        t0: Int32,
        hx: Int32,
        tid: Int32,
    ):
        """Thread ``tid``: 16-byte chunk ``tid % 64`` of rows ``tid // 64`` and ``+ 8`` of the tile:
        the sources' chunks polled (all loads in flight first), re-armed and added weighted in
        source order in FP32, the sum rounded to BF16 into ``latent``; zeros for a row past ``m``."""
        owned, world = self.owned, self.world
        chunk = tid % CHUNKS
        for half in cutlass.range_constexpr(2):
            r = tid // CHUNKS + 8 * half
            merged = cute.make_rmem_tensor((8,), Float32)
            for e in cutlass.range_constexpr(8):
                merged[e] = Float32(0.0)
            if t0 + r < m:
                cell = ((slot * rows_max + t0 + r) * owned + hx) * world
                base = buf_addr + Int64(cell) * LATENT_BYTES + Int64(chunk * 16)
                loads = [ld_volatile_v4(base + Int64(s * LATENT_BYTES)) for s in range(world)]
                for s in cutlass.range_constexpr(world):
                    scale = _lds_f32(scales + (r * MAX_WORLD + s) * 4)
                    if scale >= Float32(0.0):
                        self.poll_add(base + Int64(s * LATENT_BYTES), loads[s], scale, merged)
            _sts_v4(
                latent + r * (PITCH * 2) + chunk * 16,
                pack_bf16x2(merged[0], merged[1]),
                pack_bf16x2(merged[2], merged[3]),
                pack_bf16x2(merged[4], merged[5]),
                pack_bf16x2(merged[6], merged[7]),
            )


K31HelixValueKernel.kernel.set_name_prefix(
    K31HelixValueKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _stream(device=None) -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


@functools.cache
def _compiled(
    world: int,
    heads: int,
    use_pdl: bool,
    has_gate: bool,
    do_push: bool,
    do_merge: bool,
    dedicated_pushers: bool,
):
    kernel = K31HelixValueKernel(
        world, heads, use_pdl, has_gate, do_push, do_merge, dedicated_pushers
    )
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        a,
        Int32(16),
        a,
        Int32(16),
        a,
        a,
        Int32(16),
        a,
        a,
        a,
        a,
        a,
        Int32(0),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        _stream(),
    )


@functools.cache
def _is_supported_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) in ((10, 0), (10, 3), (10, 7))


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


class K31HelixValue:
    """One Helix group's receive buffers and launches (see the module docstring).

    ``buffers``: one byte buffer of at least :meth:`bytes_needed` per rank, as this rank maps
    them, at the same layout on every rank::

        bf16  latent[SLOTS][rows_max][heads / W][W][512]   the ranks' partials of this rank's heads
        fp32  stats [SLOTS][rows_max][heads / W][W][2]     their (max, sum)

    Every 32-bit word this rank has not received holds the sentinel (:meth:`arm` writes them all).

    ``state`` (int32 ``[2]``, on the device) holds the slot of this rank's last exchange and the
    count of the current launch's CTAs that have read it. A launch that pushes takes the next slot.
    It advances the state once all its CTAs have read it (:meth:`K31HelixValueKernel.take_slot`).
    So two consecutive exchanges never share a slot, and the host passes nothing that depends on
    the call sequence: a CUDA graph replay rotates the slots as an eager step does. Every rank of
    the group makes the same sequence of launches, so the ranks agree on each slot. Any number of
    layer stacks can share the workspace, in any order, with any number of exchanges per step.

    ``dedicated_pushers``: push-only CTAs for the whole push of a launch that has the SMs for a
    layer of them more (see :class:`K31HelixValueKernel`); a rank's own choice, the values and
    what the peers receive are the same.
    """

    dedicated_pushers = False

    def __init__(
        self,
        buffers: List[torch.Tensor],
        rank: int,
        rows_max: int,
        heads: int,
        pdl: Optional[bool] = None,
        compile_all: bool = True,
        dedicated_pushers: bool = False,
    ):
        self.world = len(buffers)
        self.rank = rank
        self.rows_max = rows_max
        self.heads = heads
        self.owned = heads // self.world
        if pdl is None:
            from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

            pdl = get_env_enable_pdl()
        self.pdl = pdl
        self.dedicated_pushers = dedicated_pushers
        mine = buffers[rank]
        need = self.bytes_needed(rows_max, heads, self.world)
        assert all(b.numel() * b.element_size() >= need for b in buffers)
        assert all(b.data_ptr() % 16 == 0 for b in buffers), "buffers aligned to 16 bytes"
        # The kernels address the peers' buffers through their pointers: keep them alive.
        self.buffers = list(buffers)
        self.base = mine.data_ptr()
        self.device = mine.device
        self.peers = torch.tensor(
            [b.data_ptr() for b in buffers], dtype=torch.int64, device=self.device
        )
        storage = mine.untyped_storage()
        offset = mine.storage_offset() * mine.element_size()
        assert offset % 4 == 0
        self.words = torch.empty(0, dtype=torch.int32, device=self.device).set_(
            storage, offset // 4, (need // 4,)
        )
        self.sms = _sm_count(self.device.index or 0)
        # Rows a launch serves: at most one merging CTA per SM.
        self.rows_served = min(rows_max, rows_per_launch(self.device, self.world, heads))
        # (slot of the last exchange, CTAs of the current launch that have read it).
        self.state = torch.tensor([SLOTS - 1, 0], dtype=torch.int32, device=self.device)
        if compile_all:
            for has_gate in (False, True):
                _compiled(self.world, heads, self.pdl, has_gate, True, True, False)
                if dedicated_pushers:
                    _compiled(self.world, heads, self.pdl, has_gate, True, True, True)

    @staticmethod
    def bytes_needed(rows_max: int, heads: int, world: int) -> int:
        cells = SLOTS * rows_max * (heads // world) * world
        return cells * (LATENT_BYTES + STATS_BYTES)

    def arm(self) -> None:
        """Mark every cell of this rank's receive buffer as not received (before any peer pushes
        into it) and restart the slot rotation. Every rank of the group arms at the same point."""
        self.words.fill_(SENTINEL)
        self.state.copy_(torch.tensor([SLOTS - 1, 0], dtype=torch.int32))

    def armed(self) -> bool:
        """Whether every cell of this rank's receive buffer is back to not received (synchronizes)."""
        return bool((self.words == SENTINEL).all())

    def serves(
        self,
        partial_o: torch.Tensor,
        softmax_stats: torch.Tensor,
        zero_rows: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        v_weight: torch.Tensor,
    ) -> bool:
        """Whether :meth:`run` takes these tensors (every rank of the group answers alike for one
        step: the shapes and layouts are the step's)."""
        rows = partial_o.shape[0]
        return (
            0 < rows <= self.rows_served
            and partial_o.dtype == torch.bfloat16
            and partial_o.dim() == 2
            and partial_o.shape[1] == self.heads * LATENT
            and partial_o.stride(1) == 1
            and partial_o.data_ptr() % 16 == 0
            and partial_o.stride(0) % 8 == 0
            and softmax_stats.dtype == torch.float32
            and tuple(softmax_stats.shape) == (rows, self.heads, 2)
            and softmax_stats.stride(2) == 1
            and softmax_stats.stride(1) == 2
            and softmax_stats.stride(0) % 2 == 0
            and softmax_stats.data_ptr() % 8 == 0
            and (
                zero_rows is None
                or (
                    zero_rows.dtype == torch.bool
                    and zero_rows.dim() == 1
                    and zero_rows.shape[0] >= rows
                    and zero_rows.is_contiguous()
                )
            )
            and (
                gate is None
                or (
                    gate.dtype == torch.bfloat16
                    and tuple(gate.shape) == (rows, self.owned * VALUE)
                    and gate.stride(1) == 1
                    and gate.data_ptr() % 4 == 0
                    and gate.stride(0) % 2 == 0
                )
            )
            and v_weight.dtype == torch.bfloat16
            and tuple(v_weight.shape) == (self.owned, VALUE, LATENT)
            and v_weight.is_contiguous()
            and v_weight.data_ptr() % 16 == 0
        )

    def grid(self, rows: int):
        """``(tiles, pushers)`` of a launch: one merging CTA per (owned head, 16 rows) and enough
        push-only CTAs for about two 16-byte stores per thread, at most one CTA per SM."""
        tiles = -(-rows // ROWS)
        merging = self.owned * tiles
        chunks = rows * self.heads * CHUNKS
        pushers = min(max(1, self.sms // merging), -(-chunks // (merging * THREADS * 2)))
        return tiles, pushers

    def run(
        self,
        partial_o: torch.Tensor,
        softmax_stats: torch.Tensor,
        zero_rows: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        v_weight: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        do_push: bool = True,
        do_merge: bool = True,
    ) -> Optional[torch.Tensor]:
        """Launch on the current stream: the gated value of this rank's heads,
        ``[rows, heads / W * 128]`` BF16.

        ``partial_o`` ``[rows, heads * 512]`` and ``softmax_stats`` ``[rows, heads, 2]`` are this
        rank's attention outputs and their statistics (rows of contiguous heads; a row may be
        longer than the heads read), ``zero_rows`` (bool ``[>= rows]`` or
        ``None``) the rows this rank contributes nothing to, ``gate`` (``[rows, heads / W * 128]``,
        rows of contiguous columns, or ``None``) the logits of the sigmoid output gate and
        ``v_weight`` ``[heads / W, 128, 512]`` the V weight of this rank's heads. Every rank of
        the group makes the same sequence of launches; the slot of each comes from ``state``.

        ``do_push`` / ``do_merge`` (a stand-in of the group on one GPU): a push-only launch starts
        an exchange and takes its slot; a merge-only launch completes the exchange that this rank's
        last push-only launch started."""
        assert self.serves(partial_o, softmax_stats, zero_rows, gate, v_weight)
        rows = partial_o.shape[0]
        result = out
        if do_merge and (out is None or out.data_ptr() % 4):
            # The kernel stores the output in 4-byte words: an output at an odd BF16 offset gets an aligned
            # temporary, copied into it after the launch.
            out = torch.empty((rows, self.owned * VALUE), dtype=torch.bfloat16, device=self.device)
            if result is None:
                result = out
        tiles, pushers = self.grid(rows)
        if not do_push:
            pushers = 1
        # A layer of merge-only CTAs under the push-only ones, where that leaves one CTA per SM.
        merging = self.owned * tiles
        dedicated = self.dedicated_pushers and do_push and do_merge and self.sms >= 2 * merging
        if dedicated:
            pushers = min(pushers + 1, self.sms // merging)
        has_gate = gate is not None and do_merge
        _compiled(self.world, self.heads, self.pdl, has_gate, do_push, do_merge, dedicated)(
            Int64(partial_o.data_ptr()),
            Int32(partial_o.stride(0) * 2),
            Int64(softmax_stats.data_ptr()),
            Int32(softmax_stats.stride(0) * 4),
            Int64(zero_rows.data_ptr() if zero_rows is not None else 0),
            Int64(gate.data_ptr() if has_gate else 0),
            Int32(gate.stride(0) * 2 if has_gate else 0),
            Int64(v_weight.data_ptr()),
            Int64(out.data_ptr() if do_merge else 0),
            Int64(self.base),
            Int64(self.peers.data_ptr()),
            Int64(self.state.data_ptr()),
            Int32(self.rank),
            Int32(rows),
            Int32(self.rows_max),
            Int32(tiles),
            Int32(pushers),
            _stream(self.device),
        )
        if result is not out and do_merge:
            result.copy_(out)
        return result


def rows_per_launch(device: torch.device, world: int, heads: int) -> int:
    """Rows one launch serves on ``device``: one merging CTA per (owned head, 16 rows), at most
    one per SM."""
    return ROWS * (_sm_count(device.index or 0) // (heads // world))


def can_run(device: torch.device, world: int, heads: int, latent: int, value: int) -> bool:
    """Whether the kernel serves a group of ``world`` ranks with ``heads`` heads of these widths on
    ``device`` (non-raising)."""
    return (
        device.type == "cuda"
        and _is_supported_device(device.index or 0)
        and 2 <= world <= MAX_WORLD
        and world & (world - 1) == 0
        and heads % world == 0
        and heads // world <= _sm_count(device.index or 0)
        and latent == LATENT
        and value == VALUE
    )
