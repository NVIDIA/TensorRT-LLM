# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter hop (``drafter_hop.py``) on a two-shot transport, bit for bit the one-shot hop.

The one-shot hop multicasts every rank's whole partial row, so each rank receives ``ranks - 1`` copies of
every row: NVLink inbound (~0.15 us per row at TP8) is most of its time above a few rows. Here the
partial is reduce-scattered instead: CTA ``c`` of a row (column slice ``c``, as in the one-shot thread
map) stores its slice into the receive area of the slice's owner, rank ``c mod ranks``, with one
unicast store; the owner's CTA ``c`` sums the ``ranks`` partials of the slice in FP32 from ``+0`` in
ascending rank order and rounds once to BF16 -- the one-shot's arithmetic -- and multicasts the reduced
slice into every rank's gather area. Every CTA then reads the reduced rows ``t`` and ``t - 1`` of its
slice from the gather area (the owner keeps its own row ``t``) and runs the one-shot hop's convolution,
residual add and RMSNorm unchanged. Each rank receives ``2 (ranks - 1) / ranks`` of a row per row
instead of ``ranks - 1`` rows, at the price of a second transit.

Transport memory per area: the reduce-scatter part, ``ranks`` source slots x ``max_rows`` x this rank's
slices of a row (``ROW_BYTES / ranks``), and the gather part, ``max_rows`` rows. Both are Lamport
slots with the one-shot's sentinel, retired by the next call on the next area as in the wide one-shot
workspace (the owner resets the source slots it polls, every CTA its column slice of the gather rows),
so the one-shot's reset argument holds for both parts with ``areas >= 3``: a peer writes an area again
only ``areas`` calls later, which needs this rank's gather publication of the calls in between.
Progress: a cluster takes every ``groups``-th row in three phases (reduce-scatter stores, owner sums and
gather stores, gather polls and the norm) and waits only on its own cluster index or lower ones of every rank.
"""

from __future__ import annotations

import functools
from typing import Optional, Sequence

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from . import drafter_hop as _one

HIDDEN = _one.HIDDEN
CLUSTER = _one.CLUSTER
THREADS = _one.THREADS
VECTOR = _one.VECTOR
OWNERS = _one.OWNERS
OWNER_STRIDE = _one.OWNER_STRIDE
WARPS = _one.WARPS
SUMS_BYTES = _one.SUMS_BYTES
SMEM_BYTES = _one.SMEM_BYTES
GROUP_SIZE = _one.GROUP_SIZE
ROW_BYTES = _one.ROW_BYTES
SENTINEL = _one.SENTINEL
MIN_SITES = _one.MIN_SITES
MAX_ROWS = _one.MAX_ROWS
WIDE_MAX_ROWS = _one.WIDE_MAX_ROWS
#: Bytes of one CTA's column slice of a row.
SLICE_BYTES = THREADS * VECTOR * 2
#: The one-shot's shared memory plus a second buffer of the row's chain sums and its mbarrier.
SMEM_BYTES_TWO_SHOT = SMEM_BYTES + SUMS_BYTES + 16
#: Rows up to which a launch takes one row per cluster (``DrafterHopTwoShotWorkspace.groups``).
ONE_ROW_GROUPS = 64

HAS_CUTE_DSL = _one.HAS_CUTE_DSL

if HAS_CUTE_DSL:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass.cutlass_dsl import T, dsl_user_op

    from .drafter_hop import (
        _add_rn,
        _asm,
        _bf16_bits_to_f32,
        _float_bits,
        _fma_rn,
        _globaltimer,
        _i64,
        _keep,
        _load_u16,
        _load_x4,
        _mul_rn,
        _pack_bf16x2,
        _poll_x4,
        _reset_x4,
        _round_bf16,
        _rsqrt_ftz,
        _shfl_bfly,
        _stale_bit,
        _store_x4,
        _trap_if,
        _u32,
        _unpack_bf16x2,
    )

    @dsl_user_op
    def _store_x4_if(address, enabled, w0, w1, w2, w3, *, loc=None, ip=None):
        """16-byte global store when ``enabled`` (a unicast store to a peer, or a multicast store)."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(enabled, loc, ip)]
            + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\n@p st.global.v4.b32 [$0], {$2, $3, $4, $5};\n}",
            "l,r,r,r,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _load_u64(address, *, loc=None, ip=None):
        """One 64-bit global load (the peer table: written at construction only)."""
        result = _asm(T.i64(), [_i64(address, loc, ip)], "ld.global.u64 $0, [$1];", "=l,l", loc, ip)
        return Int64(result)

    @dsl_user_op
    def _sel_u64(pred, a, b, *, loc=None, ip=None):
        """``a`` when ``pred`` is non-zero, else ``b``."""
        result = _asm(
            T.i64(),
            [_u32(pred, loc, ip), _i64(a, loc, ip), _i64(b, loc, ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b64 $0, $2, $3, p;\n}",
            "=l,r,l,l",
            loc,
            ip,
            side_effects=False,
        )
        return Int64(result)

    @dsl_user_op
    def _sel_u32(pred, a, b, *, loc=None, ip=None):
        """``a`` when ``pred`` is non-zero, else ``b``."""
        result = _asm(
            T.i32(),
            [_u32(pred, loc, ip), _u32(a, loc, ip), _u32(b, loc, ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b32 $0, $2, $3, p;\n}",
            "=r,r,r,r",
            loc,
            ip,
            side_effects=False,
        )
        return Uint32(result)

    class _DrafterHopTwoShotKernel:
        """The one-shot hop's arithmetic on the two-shot transport. ``groups`` clusters of 8 CTAs; cluster ``g``
        takes rows ``g, g + groups, ...`` in three phases: the reduce-scatter stores of all its rows, the owner's
        sums and gather stores of all its rows, then per row the gather polls, the convolution, the residual add
        and the RMSNorm. A cluster waits only on the same cluster index or lower ones of every rank, so with the
        lowest unfinished cluster resident on every rank (CTAs dispatched in grid order, as the one-shot wide hop
        assumes above 32 rows) every cluster finishes."""

        def __init__(
            self,
            ranks: int,
            eps: float,
            pdl: bool,
            early_trigger: bool,
            max_rows: int,
            timeout_ns: int,
        ):
            self.ranks = ranks
            self.eps = float(eps)
            self.pdl = pdl
            self.early_trigger = early_trigger
            self.max_rows = int(max_rows)
            # This rank's slices of one row, and one source slot of the reduce-scatter part.
            self.rs_row = (CLUSTER // ranks) * SLICE_BYTES
            self.rs_slab = self.max_rows * self.rs_row
            self.timeout_ns = int(timeout_ns)

        @cute.jit
        def __call__(
            self,
            partial: Int64,
            residual: Int64,
            delta: Int64,
            base: Int64,
            weight: Int64,
            output: Int64,
            rs_receive: Int64,
            rs_previous: Int64,
            peers: Int64,
            rs_offset: Int64,
            ag_receive: Int64,
            ag_previous: Int64,
            ag_mcast: Int64,
            rows: Int32,
            groups: Int32,
            rank: Int32,
            block: Int32,
            delta_row: Int32,
            delta_tap: Int32,
            dry: Int32,
            reset_rows: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                partial,
                residual,
                delta,
                base,
                weight,
                output,
                rs_receive,
                rs_previous,
                peers,
                rs_offset,
                ag_receive,
                ag_previous,
                ag_mcast,
                rows,
                groups,
                rank,
                block,
                delta_row,
                delta_tap,
                dry,
                reset_rows,
            ).launch(
                grid=[groups * CLUSTER, 1, 1],
                block=[THREADS, 1, 1],
                cluster=[CLUSTER, 1, 1],
                smem=SMEM_BYTES_TWO_SHOT,
                stream=stream,
                use_pdl=self.pdl,
            )

        @cute.kernel
        def kernel(
            self,
            partial: Int64,
            residual: Int64,
            delta: Int64,
            base: Int64,
            weight: Int64,
            output: Int64,
            rs_receive: Int64,
            rs_previous: Int64,
            peers: Int64,
            rs_offset: Int64,
            ag_receive: Int64,
            ag_previous: Int64,
            ag_mcast: Int64,
            rows: Int32,
            groups: Int32,
            rank: Int32,
            block: Int32,
            delta_row: Int32,
            delta_tap: Int32,
            dry: Int32,
            reset_rows: Int32,
        ):
            tid = cute.arch.thread_idx()[0]
            lane = tid % 32
            warp = tid // 32
            crank = cute.arch.block_idx()[0] % CLUSTER
            first_row = cute.arch.block_idx()[0] // CLUSTER
            owner = tid // CLUSTER
            block_b = tid % CLUSTER
            column = (crank * OWNERS + owner) * VECTOR + block_b * (THREADS * VECTOR)
            smem = utils.SmemAllocator()
            h_local = smem.allocate_tensor(
                Float32, cute.make_layout((OWNERS * OWNER_STRIDE,)), byte_alignment=16
            )
            chains = smem.allocate_tensor(Float32, cute.make_layout((OWNERS,)), byte_alignment=16)
            # Two buffers of the row's 128 chain sums (rows alternate), each with its mbarrier.
            all_chains = smem.allocate_tensor(
                Float32, cute.make_layout((2 * THREADS,)), byte_alignment=16
            )
            sums = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
            bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((2,)), byte_alignment=8)
            if dry == 0:
                if tid == 0:
                    cute.arch.mbarrier_init(bars.iterator, 1)
                    cute.arch.mbarrier_init(bars.iterator + 1, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

                # Model parameters and the peer table (written at load / construction only) before the wait.
                column_bytes = Int64(column) * 2
                w = _load_x4(weight + column_bytes)
                b0 = _load_x4(base + column_bytes)
                b1 = _load_x4(base + Int64(ROW_BYTES) + column_bytes)
                slice_owner = crank % self.ranks
                is_owner = Uint32(slice_owner == rank)
                not_owner = Uint32(1) - is_owner
                peer_base = _load_u64(peers + Int64(slice_owner) * 8)
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()

                # The gather part: rows thread-major, as the one-shot's slot rows. The reduce-scatter part:
                # this thread's 16 bytes of the slice in a source slot's row.
                ag_slot = Int64((crank * THREADS + tid) * VECTOR) * 2
                rs_slot = Int64((crank // self.ranks) * SLICE_BYTES + tid * VECTOR * 2)
                # Phase 1, reduce-scatter: this rank's partial of the slice to the slice's owner (unicast).
                for row in cutlass.range(first_row, rows, groups, unroll=1):
                    own = _load_x4(partial + Int64(row) * ROW_BYTES + column_bytes)
                    _store_x4_if(
                        peer_base
                        + rs_offset
                        + Int64(rank) * self.rs_slab
                        + Int64(row) * self.rs_row
                        + rs_slot,
                        not_owner,
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                    )
                # Retire the previous site's area: this CTA's column slice of the gather rows, and on the owner
                # the source slots it polls, of the rows this cluster takes below ``reset_rows``.
                for reset_row in cutlass.range(first_row, reset_rows, groups, unroll=1):
                    _reset_x4(ag_previous + Int64(reset_row) * ROW_BYTES + ag_slot, Uint32(1))
                    for p in cutlass.range_constexpr(self.ranks):
                        _reset_x4(
                            rs_previous
                            + Int64(p) * self.rs_slab
                            + Int64(reset_row) * self.rs_row
                            + rs_slot,
                            is_owner & Uint32(rank != p),
                        )
                start = Int64(0)
                if cutlass.const_expr(self.timeout_ns > 0):
                    start = _globaltimer()
                # Phase 2, the owner: the slice's all-reduce of each row, FP32 from +0 in rank order, one BF16
                # round, published to every rank's gather row.
                values = cute.make_rmem_tensor(cute.make_layout((self.ranks, 4)), Uint32)
                if is_owner != Uint32(0):
                    for row in cutlass.range(first_row, rows, groups, unroll=1):
                        own = _load_x4(partial + Int64(row) * ROW_BYTES + column_bytes)
                        source_row = rs_receive + Int64(row) * self.rs_row + rs_slot
                        stale = Uint32(0)
                        for p in cutlass.range_constexpr(self.ranks):
                            on = Uint32(rank != p)
                            v0, v1, v2, v3 = _poll_x4(
                                source_row + Int64(p) * self.rs_slab,
                                on,
                                own[0],
                                own[1],
                                own[2],
                                own[3],
                            )
                            values[p, 0] = v0
                            values[p, 1] = v1
                            values[p, 2] = v2
                            values[p, 3] = v3
                            stale = stale | _stale_bit(v0, v1, v2, v3, on << Uint32(p))
                        while stale != Uint32(0):
                            polled = stale
                            for p in cutlass.range_constexpr(self.ranks):
                                v0, v1, v2, v3 = _poll_x4(
                                    source_row + Int64(p) * self.rs_slab,
                                    (polled >> Uint32(p)) & Uint32(1),
                                    values[p, 0],
                                    values[p, 1],
                                    values[p, 2],
                                    values[p, 3],
                                )
                                values[p, 0] = v0
                                values[p, 1] = v1
                                values[p, 2] = v2
                                values[p, 3] = v3
                            stale = Uint32(0)
                            for p in cutlass.range_constexpr(self.ranks):
                                stale = stale | _stale_bit(
                                    values[p, 0],
                                    values[p, 1],
                                    values[p, 2],
                                    values[p, 3],
                                    Uint32(rank != p) << Uint32(p),
                                )
                            if cutlass.const_expr(self.timeout_ns > 0):
                                elapsed = _globaltimer() - start
                                _trap_if(
                                    Uint32(
                                        (stale != Uint32(0)) & (elapsed > Int64(self.timeout_ns))
                                    )
                                )
                        reduced = []
                        for k in cutlass.range_constexpr(4):
                            halves = []
                            for e in cutlass.range_constexpr(2):
                                total = Float32(0.0)
                                for p in cutlass.range_constexpr(self.ranks):
                                    total = _add_rn(total, _unpack_bf16x2(values[p, k])[e])
                                halves.append(_round_bf16(total))
                            reduced.append(_pack_bf16x2(halves[0], halves[1]))
                        _store_x4(ag_mcast + Int64(row) * ROW_BYTES + ag_slot, *reduced)

                # Early trigger: every store this CTA makes to the transport is issued. A dependent reads
                # the transport, the output and the residual only after its own dependency wait.
                if cutlass.const_expr(self.pdl and self.early_trigger):
                    cute.arch.griddepcontrol_launch_dependents()
                # Phase 3, per row: the gather rows t and t - 1 of the slice, then the one-shot hop's
                # convolution, residual add and RMSNorm.
                parity = Uint32(0)
                buf = Int32(0)
                for row in cutlass.range(first_row, rows, groups, unroll=1):
                    has_prev = Uint32(row != 0)
                    row_offset = Int64(row) * ROW_BYTES + column_bytes
                    ag_now = ag_receive + Int64(row) * ROW_BYTES + ag_slot
                    if tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator + buf, SUMS_BYTES)
                    r = _load_x4(residual + row_offset)
                    group = Int64(column // GROUP_SIZE)
                    delta_address = delta + (Int64(row) * Int64(delta_row) + group) * 2
                    d0 = _bf16_bits_to_f32(_load_u16(delta_address))
                    d1 = _bf16_bits_to_f32(_load_u16(delta_address + Int64(delta_tap) * 2))
                    zero = Uint32(0)
                    c0, c1, c2, c3 = _poll_x4(ag_now, Uint32(1), zero, zero, zero, zero)
                    q0, q1, q2, q3 = _poll_x4(
                        ag_now - Int64(ROW_BYTES), has_prev, zero, zero, zero, zero
                    )
                    stale = _stale_bit(c0, c1, c2, c3, Uint32(1)) | _stale_bit(
                        q0, q1, q2, q3, has_prev << Uint32(1)
                    )
                    while stale != Uint32(0):
                        polled = stale
                        c0, c1, c2, c3 = _poll_x4(ag_now, polled & Uint32(1), c0, c1, c2, c3)
                        q0, q1, q2, q3 = _poll_x4(
                            ag_now - Int64(ROW_BYTES),
                            (polled >> Uint32(1)) & Uint32(1),
                            q0,
                            q1,
                            q2,
                            q3,
                        )
                        stale = _stale_bit(c0, c1, c2, c3, Uint32(1)) | _stale_bit(
                            q0, q1, q2, q3, has_prev << Uint32(1)
                        )
                        if cutlass.const_expr(self.timeout_ns > 0):
                            elapsed = _globaltimer() - start
                            _trap_if(
                                Uint32((stale != Uint32(0)) & (elapsed > Int64(self.timeout_ns)))
                            )
                    current = (c0, c1, c2, c3)
                    shifted_words = (q0, q1, q2, q3)

                    keep = _keep(row % block)
                    x = cute.make_rmem_tensor(cute.make_layout((VECTOR,)), Float32)
                    for e in cutlass.range_constexpr(VECTOR):
                        k = e // 2
                        now = _unpack_bf16x2(current[k])[e % 2]
                        shifted = _unpack_bf16x2(shifted_words[k])[e % 2]
                        # The finish-side block convolution, rounded where dflash2_block_conv rounds.
                        coefficient = _round_bf16(_add_rn(_unpack_bf16x2(b0[k])[e % 2], d0))
                        acc = _round_bf16(_mul_rn(coefficient, now))
                        coefficient = _round_bf16(_add_rn(_unpack_bf16x2(b1[k])[e % 2], d1))
                        term = _round_bf16(_mul_rn(coefficient, shifted))
                        term = _round_bf16(_mul_rn(term, keep))
                        acc = _round_bf16(_add_rn(acc, term))
                        x[e] = _add_rn(acc, _unpack_bf16x2(r[k])[e % 2])

                    for e in cutlass.range_constexpr(VECTOR):
                        h_local[owner * OWNER_STRIDE + block_b * VECTOR + e] = x[e]
                    cute.arch.barrier()
                    if tid < OWNERS:
                        chain = Float32(0.0)
                        for k in cutlass.range_constexpr(CLUSTER * VECTOR):
                            value = h_local[tid * OWNER_STRIDE + k]
                            chain = _fma_rn(value, value, chain)
                        chains[tid] = chain
                    cute.arch.barrier()
                    if tid < OWNERS // 4:
                        target = all_chains.iterator + buf * THREADS + crank * OWNERS + tid * 4
                        for peer in cutlass.range_constexpr(CLUSTER):
                            cute.arch.store_async_dsmem(
                                target.align(16),
                                (
                                    _float_bits(chains[4 * tid]),
                                    _float_bits(chains[4 * tid + 1]),
                                    _float_bits(chains[4 * tid + 2]),
                                    _float_bits(chains[4 * tid + 3]),
                                ),
                                bars.iterator + buf,
                                peer,
                            )
                    cute.arch.mbarrier_wait(bars.iterator + buf, parity)
                    sum_sq = all_chains[buf * THREADS + tid]
                    for i in cutlass.range_constexpr(5):
                        sum_sq = _add_rn(sum_sq, _shfl_bfly(sum_sq, Uint32(1 << i)))
                    if lane == 0:
                        sums[warp] = sum_sq
                    cute.arch.barrier()
                    row_sum = Float32(0.0)
                    if lane < WARPS:
                        row_sum = sums[lane]
                    for i in cutlass.range_constexpr(5):
                        row_sum = _add_rn(row_sum, _shfl_bfly(row_sum, Uint32(1 << i)))
                    rms_rcp = _rsqrt_ftz(_fma_rn(row_sum, Float32(1.0 / HIDDEN), Float32(self.eps)))

                    updated = []
                    normed = []
                    for k in cutlass.range_constexpr(4):
                        lo_w, hi_w = _unpack_bf16x2(w[k])
                        lo = _mul_rn(_add_rn(lo_w, Float32(0.0)), _mul_rn(x[2 * k], rms_rcp))
                        hi = _mul_rn(_add_rn(hi_w, Float32(0.0)), _mul_rn(x[2 * k + 1], rms_rcp))
                        normed.append(_pack_bf16x2(lo, hi))
                        updated.append(_pack_bf16x2(x[2 * k], x[2 * k + 1]))
                    _store_x4(residual + row_offset, *updated)
                    _store_x4(output + row_offset, *normed)
                    # The next row's buffer and, every second row, the mbarrier phase.
                    parity = parity ^ Uint32(buf)
                    buf = Int32(1) - buf
                    cute.arch.barrier()
                if cutlass.const_expr(self.pdl and not self.early_trigger):
                    cute.arch.griddepcontrol_launch_dependents()

    @functools.lru_cache(maxsize=64)
    def _compiled_kernel(
        device_index: int,
        ranks: int,
        eps: float,
        pdl: bool,
        early_trigger: bool,
        max_rows: int,
        timeout_ns: int = 0,
    ):
        kernel = _DrafterHopTwoShotKernel(ranks, eps, pdl, early_trigger, max_rows, timeout_ns)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *([Int64(0)] * 13),
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(8),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(max_rows),
                stream,
                options="--enable-tvm-ffi",
            )


class DrafterHopTwoShotWorkspace:
    """Transport memory of the two-shot drafter hop for one TP group: ``areas`` areas, each a
    reduce-scatter part (``ranks`` source slots x ``max_rows`` x this rank's slices of a row) and a gather
    part (``max_rows`` rows). The call interface is the wide one-shot workspace's
    (``drafter_hop.DrafterHopWorkspace``): ``launch``, ``begin_forward``, ``build``, ``max_rows``,
    ``areas``, ``nbytes``; calls name the sites in order on every rank, serialized on one stream.
    Construction is collective (fabric allocation, peer table, sentinel fill, compilation, a dry
    launch per ``eps``) and succeeds or raises on every rank."""

    direct = False
    wide = True

    def __init__(
        self,
        mapping: Mapping,
        *,
        sites: int,
        eps: Sequence[float] = (),
        early_trigger: bool = False,
        pre_wait: Sequence[torch.Tensor] = (),
        max_rows: int,
        areas: Optional[int] = None,
        timeout_ns: int = 0,
    ):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        self.ranks = mapping.tp_size
        self.rank = mapping.tp_rank
        self.sites = int(sites)
        self.pdl = True
        self.early_trigger = bool(early_trigger)
        self.max_rows = int(max_rows)
        self.timeout_ns = int(timeout_ns)
        self._last_rows = self.max_rows
        if self.ranks not in (4, _one.MAX_RANKS):
            raise ValueError(f"the two-shot drafter hop serves 4 or 8 ranks, got {self.ranks}")
        if self.sites < MIN_SITES:
            raise ValueError(f"the two-shot drafter hop needs at least {MIN_SITES} sites")
        if not 1 <= self.max_rows <= WIDE_MAX_ROWS:
            raise ValueError(f"the two-shot drafter hop takes 1..{WIDE_MAX_ROWS} rows")
        if areas is None:
            areas = next(a for a in range(MIN_SITES, self.sites + 1) if self.sites % a == 0)
        if areas < MIN_SITES or self.sites % areas:
            raise ValueError(
                f"areas must divide the {self.sites} sites and be at least {MIN_SITES}"
            )
        self.areas = int(areas)
        self.rs_row = (CLUSTER // self.ranks) * SLICE_BYTES
        self.rs_bytes = self.ranks * self.max_rows * self.rs_row
        self.area_bytes = self.rs_bytes + self.max_rows * ROW_BYTES
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._kernels = {}
        self._comm = _get_mnnvl_workspace_comm(mapping)
        size = self.areas * self.area_bytes
        error: Optional[BaseException] = None
        try:
            if not HAS_CUTE_DSL:
                raise RuntimeError("CuTe DSL is unavailable")
            if torch.cuda.get_device_capability(self.device) not in ((10, 3), (10, 7)):
                raise RuntimeError("the two-shot drafter hop runs on SM103 or SM107 only")
            for tensor in pre_wait:
                if (
                    tensor.device != self.device
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError(
                        f"an operand read before the dependency wait ({tuple(tensor.shape)}) is not a "
                        f"contiguous, 16-byte aligned tensor on {self.device}"
                    )
            self._handle = _make_mnnvl_mcast_buffer(
                self._comm, size, mapping, mapping.is_multi_node()
            )
            words = size // 4
            self._uc = self._handle.get_uc_buffer(self.rank, (words,), torch.int32, 0)
            self._mc = self._handle.get_mc_buffer((words,), torch.int32, 0)
            self._peer_views = [
                self._handle.get_uc_buffer(p, (words,), torch.int32, 0) for p in range(self.ranks)
            ]
            with torch.cuda.device(self.device):
                self._peers = torch.tensor(
                    [v.data_ptr() for v in self._peer_views], dtype=torch.int64, device=self.device
                )
                self._uc.fill_(SENTINEL - (1 << 32))
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "two-shot drafter hop workspace failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        self._uc_base = self._uc.data_ptr()
        self._mc_base = self._mc.data_ptr()
        self.next_site = 0
        self._forward_captured = False
        #: A fixed cluster count for every launch (rows above it loop), or None for ``groups``' rule.
        self.max_groups: Optional[int] = None
        self.build(eps)

    def groups(self, rows: int) -> int:
        """Clusters of a launch of ``rows`` rows: one row each up to ``ONE_ROW_GROUPS`` rows, two above
        (measured fastest behind the producer GEMM: 40..64 rows one each, 128 rows two each)."""
        if self.max_groups is not None:
            return min(rows, self.max_groups)
        return rows if rows <= ONE_ROW_GROUPS else (rows + 1) // 2

    def begin_forward(self) -> None:
        """As ``DrafterHopWorkspace.begin_forward``."""
        if self.next_site != 0:
            if not self._forward_captured:
                raise RuntimeError(
                    f"the previous drafter forward stopped before site {self.next_site} outside graph capture: "
                    "its hop areas are not retired, so the two-shot hops cannot continue on this workspace"
                )
            self.next_site = 0
        self._forward_captured = torch.cuda.is_current_stream_capturing()

    def build(self, eps: Sequence[float]) -> None:
        """Compile and load the kernel of every ``eps`` not built yet. Collective."""
        from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded

        error: Optional[BaseException] = None
        try:
            for value in eps:
                self._kernel(float(value))
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "two-shot drafter hop compilation failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error

    def _kernel(self, eps: float):
        compiled = self._kernels.get(eps)
        if compiled is not None:
            return compiled
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"two-shot drafter hop eps={eps} was not built before graph capture")
        compiled = _compiled_kernel(
            self.device.index,
            self.ranks,
            eps,
            self.pdl,
            self.early_trigger,
            self.max_rows,
            self.timeout_ns,
        )
        dummy = self._uc_base
        compiled(*([dummy] * 13), 1, 1, self.rank, 8, 0, 0, 1, self.max_rows, self._stream())
        self._kernels[eps] = compiled
        return compiled

    def _stream(self):
        return cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def nbytes(self) -> int:
        """Fabric memory this rank holds for the transport."""
        return self.areas * self.area_bytes

    def launch(self, site, partial, residual, delta, base, weight, eps, block_size) -> torch.Tensor:
        rows = residual.shape[0]
        if residual.device != self.device:
            raise ValueError(
                f"drafter hop inputs are on {residual.device}, its workspace on {self.device}"
            )
        if partial is None:
            raise ValueError("the two-shot drafter hop needs the partial")
        if site % self.sites != self.next_site:
            raise RuntimeError(
                f"drafter hop called at site {site} where site {self.next_site} is next: the sites must be "
                "called in order on every rank"
            )
        compiled = self._kernel(float(eps))
        output = torch.empty_like(residual)
        reset_rows = self.max_rows if site % self.sites == 0 else max(rows, self._last_rows)
        area = site % self.areas
        prev = (site - 1 + self.sites) % self.areas
        rs_receive = self._uc_base + area * self.area_bytes
        rs_previous = self._uc_base + prev * self.area_bytes
        compiled(
            partial.data_ptr(),
            residual.data_ptr(),
            delta.data_ptr(),
            base.data_ptr(),
            weight.data_ptr(),
            output.data_ptr(),
            rs_receive,
            rs_previous,
            self._peers.data_ptr(),
            area * self.area_bytes,
            rs_receive + self.rs_bytes,
            rs_previous + self.rs_bytes,
            self._mc_base + area * self.area_bytes + self.rs_bytes,
            rows,
            self.groups(rows),
            self.rank,
            block_size,
            delta.stride(0),
            delta.stride(1),
            0,
            reset_rows,
            self._stream(),
        )
        self.next_site = (site + 1) % self.sites
        self._last_rows = rows
        return output


def log_enabled(workspace: DrafterHopTwoShotWorkspace, first_rows: int) -> None:
    logger.info(
        f"[musespark_open] MK drafter_hop_two_shot: drafter hops on the two-shot transport, forwards of {first_rows}.."
        f"{workspace.max_rows} rows ({workspace.areas} areas, {workspace.nbytes() / 2**20:.1f} MiB of fabric memory)"
    )
