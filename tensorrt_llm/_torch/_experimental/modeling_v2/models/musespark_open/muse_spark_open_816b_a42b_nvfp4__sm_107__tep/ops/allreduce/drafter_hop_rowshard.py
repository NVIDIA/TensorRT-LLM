# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Row-sharded fused drafter hop (``MUSESPARK_OPEN_DSH_ROWSHARD_MIN_ROWS``), with ``fan`` scatter helper clusters per owner, 65..256
rows, TP8.

The built-in chain above 64 rows, per site: MNNVL two-shot all-reduce (BF16) -> finish block convolution ->
flashinfer fused add + RMSNorm, the residual replicated on every rank. Here one launch, two fabric rounds:

* rows are owned in contiguous runs: owner of row ``t`` = ``t // n``, ``n = rows / 8`` (rows = bs x 8 at K = 7);
* round 1: every rank stores its BF16 partial of row ``t`` into slot ``[src][t - first + 1]`` of the owner's scatter
  area (unicast, system scope); the row before each owner's first row (``halo``, slot 0) goes to that owner too,
  because the convolution reads row ``t - 1`` (then masks it by ``t % block``, as the built-in does);
* the owner, one cluster of 8 CTAs per owned row with the thread map of ``drafter_hop`` (CTA ``c`` owns flashinfer
  threads ``16 c .. 16 c + 15`` whole): FP32 sum of the 8 partials of rows ``t`` and ``t - 1`` from ``+0`` in
  ascending rank order, one BF16 round (the MNNVL arithmetic), the finish convolution's statements, ``h = conv + r``,
  flashinfer's FMA chains + warp / block butterflies + ``rsqrt.approx.ftz``, ``y = (w + 0) * (h * rstd)``; the
  updated residual is stored for the owned row only (the residual stays row-sharded across the drafter's sites);
* round 2: the owner multicasts its BF16 normed row into the gather area of every rank; every rank polls the rows of
  the other owners and copies them into the output.

Every statement of the arithmetic is the one ``drafter_hop`` uses (its helpers are imported), so the output is bit for
bit the one-shot fused hop, which is bit for bit the built-in three. Transport: Lamport sentinel words, ``areas``
receive areas (a divisor of ``sites`` of at least 3) used in site order; a call resets the previous area's slots it
polls (scatter slots of local rows ``0 .. reset_n``, gather rows ``0 .. reset_rows - 1``) -- every rank's call
completes only after every other rank published in it, so the ``drafter_hop`` reset argument holds unchanged.
Progress: ``n`` clusters (at most 32 = 256 CTAs) are resident together on every rank.
"""

from __future__ import annotations

import functools
import importlib
from typing import Optional, Sequence

import torch

_P = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)
_hop = importlib.import_module(_P + ".ops.allreduce.drafter_hop")

HIDDEN = _hop.HIDDEN
ROW_BYTES = _hop.ROW_BYTES
CLUSTER = _hop.CLUSTER
THREADS = _hop.THREADS
WARPS = _hop.WARPS
VECTOR = _hop.VECTOR
OWNERS = _hop.OWNERS
OWNER_STRIDE = _hop.OWNER_STRIDE
SUMS_BYTES = _hop.SUMS_BYTES
SMEM_BYTES = _hop.SMEM_BYTES
GROUP_SIZE = _hop.GROUP_SIZE
SENTINEL = _hop.SENTINEL
MIN_SITES = _hop.MIN_SITES
RANKS = 8
#: Row counts this hop takes: multiples of RANKS in MIN_ROWS..MAX_ROWS (n = rows / 8 owned rows per rank).
MIN_ROWS = 16
MAX_ROWS = 256
MAX_N = MAX_ROWS // RANKS


def area_layout(max_rows: int = MAX_ROWS):
    """(slab_bytes, gather_offset, area_bytes): scatter [8 src][n + 1 local rows][8192] then gather [max_rows][8192]."""
    slab = (max_rows // RANKS + 1) * ROW_BYTES
    gather = RANKS * slab
    return slab, gather, gather + max_rows * ROW_BYTES


if _hop.HAS_CUTE_DSL:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64, Uint32

    from_hop = _hop  # helpers below are drafter_hop's inline-PTX statements
    _load_x4 = _hop._load_x4
    _load_x4_if = _hop._load_x4_if
    _load_u16 = _hop._load_u16
    _load_u64 = _hop._load_u64
    _poll_x4 = _hop._poll_x4
    _reset_x4 = _hop._reset_x4
    _store_x4 = _hop._store_x4
    _store_x4_sys_if = _hop._store_x4_sys_if
    _stale_bit = _hop._stale_bit
    _globaltimer = _hop._globaltimer
    _trap_if = _hop._trap_if
    _add_rn = _hop._add_rn
    _mul_rn = _hop._mul_rn
    _fma_rn = _hop._fma_rn
    _rsqrt_ftz = _hop._rsqrt_ftz
    _round_bf16 = _hop._round_bf16
    _keep = _hop._keep
    _shfl_bfly = _hop._shfl_bfly
    _float_bits = _hop._float_bits
    _unpack_bf16x2 = _hop._unpack_bf16x2
    _bf16_bits_to_f32 = _hop._bf16_bits_to_f32
    _pack_bf16x2 = _hop._pack_bf16x2

    class _RowShardHopKernel:
        def __init__(self, eps: float, pdl: bool, max_rows: int, timeout_ns: int):
            self.eps = float(eps)
            self.pdl = pdl
            self.max_rows = int(max_rows)
            self.slab_bytes, self.gather_offset, self.area_bytes = area_layout(self.max_rows)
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
            receive: Int64,
            previous: Int64,
            mcast: Int64,
            peers: Int64,
            area_offset: Int64,
            n: Int32,
            rank: Int32,
            block: Int32,
            delta_row: Int32,
            delta_tap: Int32,
            dry: Int32,
            reset_n: Int32,
            reset_rows: Int32,
            fan: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                partial,
                residual,
                delta,
                base,
                weight,
                output,
                receive,
                previous,
                mcast,
                peers,
                area_offset,
                n,
                rank,
                block,
                delta_row,
                delta_tap,
                dry,
                reset_n,
                reset_rows,
                fan,
            ).launch(
                grid=[n * fan * CLUSTER, 1, 1],
                block=[THREADS, 1, 1],
                cluster=[CLUSTER, 1, 1],
                smem=SMEM_BYTES,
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
            receive: Int64,
            previous: Int64,
            mcast: Int64,
            peers: Int64,
            area_offset: Int64,
            n: Int32,
            rank: Int32,
            block: Int32,
            delta_row: Int32,
            delta_tap: Int32,
            dry: Int32,
            reset_n: Int32,
            reset_rows: Int32,
            fan: Int32,
        ):
            tid = cute.arch.thread_idx()[0]
            lane = tid % 32
            warp = tid // 32
            crank = cute.arch.block_idx()[0] % CLUSTER
            cid = cute.arch.block_idx()[0] // CLUSTER
            # fan: n x (fan - 1) scatter-only helper clusters at the lowest grid indices, then the n owner clusters.
            helpers = n * (fan - Int32(1))
            oc = Int32(cid >= helpers)
            local = oc * (cid - helpers) + (Int32(1) - oc) * (cid % n)
            part = (Int32(1) - oc) * (Int32(1) + cid // n)
            owner = tid // CLUSTER
            block_b = tid % CLUSTER
            column = (crank * OWNERS + owner) * VECTOR + block_b * (THREADS * VECTOR)
            smem = utils.SmemAllocator()
            h_local = smem.allocate_tensor(
                Float32, cute.make_layout((OWNERS * OWNER_STRIDE,)), byte_alignment=16
            )
            chains = smem.allocate_tensor(Float32, cute.make_layout((OWNERS,)), byte_alignment=16)
            all_chains = smem.allocate_tensor(
                Float32, cute.make_layout((THREADS,)), byte_alignment=16
            )
            sums = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)
            bars = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((1,)), byte_alignment=8)
            if dry == 0:
                if tid == 0:
                    cute.arch.mbarrier_init(bars.iterator, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(bars.iterator, SUMS_BYTES)
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

                column_bytes = Int64(column) * 2
                w = _load_x4(weight + column_bytes)
                b0 = _load_x4(base + column_bytes)
                b1 = _load_x4(base + Int64(ROW_BYTES) + column_bytes)
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()

                # This cluster's owned row and the rows it scatters / gathers: p * n + local.
                row = rank * n + local
                has_prev = Uint32(row != 0)
                is_last = Uint32(local == n - Int32(1))
                slot_bytes = Int64((crank * THREADS + tid) * VECTOR) * 2
                # Round 1: rank's partial of row p * n + local into slot [rank][local + 1] of owner p; the last
                # local row also into owner p + 1's halo slot [rank][0].
                mine_slot = Int64(rank) * self.slab_bytes + slot_bytes
                for p in cutlass.range_constexpr(RANKS):
                    src_row = Int64(p) * Int64(n) + Int64(local)
                    mine_p = Uint32((Int32(p) % fan) == part)
                    v = _load_x4_if(partial + src_row * ROW_BYTES + column_bytes, mine_p)
                    peer = _load_u64(peers + p * 8) + area_offset
                    _store_x4_sys_if(
                        peer + mine_slot + (Int64(local) + 1) * ROW_BYTES,
                        Uint32(rank != p) & mine_p,
                        v[0],
                        v[1],
                        v[2],
                        v[3],
                    )
                    if cutlass.const_expr(p + 1 < RANKS):
                        halo_peer = _load_u64(peers + (p + 1) * 8) + area_offset
                        _store_x4_sys_if(
                            halo_peer + mine_slot,
                            is_last & Uint32(rank != p + 1) & mine_p,
                            v[0],
                            v[1],
                            v[2],
                            v[3],
                        )
                # Helpers stop here (no wait, no poll); owner clusters continue.
                if oc != Int32(0):
                    # Retire the previous site's area: scatter slots (local rows local, local + n, ... <= reset_n) of
                    # every source but this rank, and gather rows local, local + n, ... < reset_rows.
                    for j in cutlass.range(local, reset_n + Int32(1), n, unroll=1):
                        for p in cutlass.range_constexpr(RANKS):
                            _reset_x4(
                                previous
                                + Int64(p) * self.slab_bytes
                                + Int64(j) * ROW_BYTES
                                + slot_bytes,
                                Uint32(rank != p),
                            )
                    for g in cutlass.range(local, reset_rows, n, unroll=1):
                        _reset_x4(
                            previous + self.gather_offset + Int64(g) * ROW_BYTES + slot_bytes,
                            Uint32(1),
                        )

                    row_offset = Int64(row) * ROW_BYTES + column_bytes
                    own = _load_x4(partial + row_offset)
                    own_prev = _load_x4_if(partial + row_offset - ROW_BYTES, has_prev)
                    r = _load_x4(residual + row_offset)
                    group = Int64(column // GROUP_SIZE)
                    delta_address = delta + (Int64(row) * Int64(delta_row) + group) * 2
                    d0 = _bf16_bits_to_f32(_load_u16(delta_address))
                    d1 = _bf16_bits_to_f32(_load_u16(delta_address + Int64(delta_tap) * 2))

                    # Poll rows t (slot local + 1) and t - 1 (slot local) of every peer source.
                    receive_row = receive + (Int64(local) + 1) * ROW_BYTES + slot_bytes
                    values = cute.make_rmem_tensor(cute.make_layout((2 * RANKS, 4)), Uint32)
                    enabled = cute.make_rmem_tensor(cute.make_layout((2 * RANKS,)), Uint32)
                    stale = Uint32(0)
                    for half in cutlass.range_constexpr(2):
                        for p in cutlass.range_constexpr(RANKS):
                            slot = half * RANKS + p
                            on = Uint32(rank != p)
                            if cutlass.const_expr(half == 1):
                                on = on & has_prev
                            mine = own if half == 0 else own_prev
                            v0, v1, v2, v3 = _poll_x4(
                                receive_row + Int64(p) * self.slab_bytes - half * ROW_BYTES,
                                on,
                                mine[0],
                                mine[1],
                                mine[2],
                                mine[3],
                            )
                            values[slot, 0] = v0
                            values[slot, 1] = v1
                            values[slot, 2] = v2
                            values[slot, 3] = v3
                            enabled[slot] = on
                            stale = stale | _stale_bit(v0, v1, v2, v3, on << Uint32(slot))
                    start = Int64(0)
                    if cutlass.const_expr(self.timeout_ns > 0):
                        start = _globaltimer()
                    while stale != Uint32(0):
                        polled = stale
                        for half in cutlass.range_constexpr(2):
                            for p in cutlass.range_constexpr(RANKS):
                                slot = half * RANKS + p
                                v0, v1, v2, v3 = _poll_x4(
                                    receive_row + Int64(p) * self.slab_bytes - half * ROW_BYTES,
                                    (polled >> Uint32(slot)) & Uint32(1),
                                    values[slot, 0],
                                    values[slot, 1],
                                    values[slot, 2],
                                    values[slot, 3],
                                )
                                values[slot, 0] = v0
                                values[slot, 1] = v1
                                values[slot, 2] = v2
                                values[slot, 3] = v3
                        stale = Uint32(0)
                        for slot in cutlass.range_constexpr(2 * RANKS):
                            stale = stale | _stale_bit(
                                values[slot, 0],
                                values[slot, 1],
                                values[slot, 2],
                                values[slot, 3],
                                enabled[slot] << Uint32(slot),
                            )
                        if cutlass.const_expr(self.timeout_ns > 0):
                            elapsed = _globaltimer() - start
                            _trap_if(
                                Uint32((stale != Uint32(0)) & (elapsed > Int64(self.timeout_ns)))
                            )

                    keep = _keep(row % block)
                    x = cute.make_rmem_tensor(cute.make_layout((VECTOR,)), Float32)
                    for e in cutlass.range_constexpr(VECTOR):
                        k = e // 2
                        total = Float32(0.0)
                        total_prev = Float32(0.0)
                        for p in cutlass.range_constexpr(RANKS):
                            total = _add_rn(total, _unpack_bf16x2(values[p, k])[e % 2])
                            total_prev = _add_rn(
                                total_prev, _unpack_bf16x2(values[RANKS + p, k])[e % 2]
                            )
                        current = _round_bf16(total)
                        shifted = _round_bf16(total_prev)
                        coefficient = _round_bf16(_add_rn(_unpack_bf16x2(b0[k])[e % 2], d0))
                        acc = _round_bf16(_mul_rn(coefficient, current))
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
                        target = all_chains.iterator + crank * OWNERS + tid * 4
                        for peer_cta in cutlass.range_constexpr(CLUSTER):
                            cute.arch.store_async_dsmem(
                                target.align(16),
                                (
                                    _float_bits(chains[4 * tid]),
                                    _float_bits(chains[4 * tid + 1]),
                                    _float_bits(chains[4 * tid + 2]),
                                    _float_bits(chains[4 * tid + 3]),
                                ),
                                bars.iterator,
                                peer_cta,
                            )
                    cute.arch.mbarrier_wait(bars.iterator, 0)
                    sum_sq = all_chains[tid]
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
                    # Round 2: the normed row to every rank's gather row ``row`` (multicast), and here directly.
                    _store_x4(
                        mcast + self.gather_offset + Int64(row) * ROW_BYTES + slot_bytes, *normed
                    )
                    _store_x4(residual + row_offset, *updated)
                    _store_x4(output + row_offset, *normed)

                    # Gather the other owners' rows p * n + local.
                    gath = cute.make_rmem_tensor(cute.make_layout((RANKS, 4)), Uint32)
                    gstale = Uint32(0)
                    for p in cutlass.range_constexpr(RANKS):
                        g_row = Int64(p) * Int64(n) + Int64(local)
                        on = Uint32(rank != p)
                        g0, g1, g2, g3 = _poll_x4(
                            receive + self.gather_offset + g_row * ROW_BYTES + slot_bytes,
                            on,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )
                        gath[p, 0] = g0
                        gath[p, 1] = g1
                        gath[p, 2] = g2
                        gath[p, 3] = g3
                        gstale = gstale | _stale_bit(g0, g1, g2, g3, on << Uint32(p))
                    gstart = Int64(0)
                    if cutlass.const_expr(self.timeout_ns > 0):
                        gstart = _globaltimer()
                    while gstale != Uint32(0):
                        gpolled = gstale
                        for p in cutlass.range_constexpr(RANKS):
                            g_row = Int64(p) * Int64(n) + Int64(local)
                            g0, g1, g2, g3 = _poll_x4(
                                receive + self.gather_offset + g_row * ROW_BYTES + slot_bytes,
                                (gpolled >> Uint32(p)) & Uint32(1),
                                gath[p, 0],
                                gath[p, 1],
                                gath[p, 2],
                                gath[p, 3],
                            )
                            gath[p, 0] = g0
                            gath[p, 1] = g1
                            gath[p, 2] = g2
                            gath[p, 3] = g3
                        gstale = Uint32(0)
                        for p in cutlass.range_constexpr(RANKS):
                            gstale = gstale | _stale_bit(
                                gath[p, 0],
                                gath[p, 1],
                                gath[p, 2],
                                gath[p, 3],
                                Uint32(rank != p) << Uint32(p),
                            )
                        if cutlass.const_expr(self.timeout_ns > 0):
                            elapsed = _globaltimer() - gstart
                            _trap_if(
                                Uint32((gstale != Uint32(0)) & (elapsed > Int64(self.timeout_ns)))
                            )
                    # Past the last transport access.
                    if cutlass.const_expr(self.pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    for p in cutlass.range_constexpr(RANKS):
                        g_row = Int64(p) * Int64(n) + Int64(local)
                        if rank != p:
                            _store_x4(
                                output + g_row * ROW_BYTES + column_bytes,
                                gath[p, 0],
                                gath[p, 1],
                                gath[p, 2],
                                gath[p, 3],
                            )

    @functools.lru_cache(maxsize=16)
    def _compiled(device_index: int, eps: float, pdl: bool, max_rows: int, timeout_ns: int):
        kernel = _RowShardHopKernel(eps, pdl, max_rows, timeout_ns)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *([Int64(0)] * 11),
                Int32(2),
                Int32(0),
                Int32(8),
                Int32(0),
                Int32(0),
                Int32(1),
                Int32(0),
                Int32(0),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )


class RowShardHopWorkspace:
    """Transport of the row-sharded hop on one TP8 group (collective construction, like DrafterHopWorkspace)."""

    def __init__(
        self,
        mapping,
        *,
        sites: int,
        eps: Sequence[float],
        pre_wait: Sequence[torch.Tensor] = (),
        max_rows: int = MAX_ROWS,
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
        self.max_rows = int(max_rows)
        self.timeout_ns = int(timeout_ns)
        if self.ranks != RANKS:
            raise ValueError("the row-sharded drafter hop serves TP8 only")
        if not (MIN_ROWS <= self.max_rows <= MAX_ROWS and self.max_rows % RANKS == 0):
            raise ValueError(f"max_rows must be a multiple of 8 in {MIN_ROWS}..{MAX_ROWS}")
        if areas is None:
            areas = next(a for a in range(MIN_SITES, self.sites + 1) if self.sites % a == 0)
        if areas < MIN_SITES or self.sites % areas:
            raise ValueError("areas must divide sites and be >= 3")
        self.areas = int(areas)
        self.slab_bytes, self.gather_offset, self.area_bytes = area_layout(self.max_rows)
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._comm = _get_mnnvl_workspace_comm(mapping)
        size = self.areas * self.area_bytes
        error = None
        try:
            if not _hop.HAS_CUTE_DSL:
                raise RuntimeError("CuTe DSL is unavailable")
            for tensor in pre_wait:
                if (
                    tensor.device != self.device
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError(
                        "a pre-wait operand is not a contiguous 16-byte aligned tensor on this device"
                    )
            self._handle = _make_mnnvl_mcast_buffer(
                self._comm, size, mapping, mapping.is_multi_node()
            )
            words = size // 4
            self._uc = self._handle.get_uc_buffer(self.rank, (words,), torch.int32, 0)
            self._mc = self._handle.get_mc_buffer((words,), torch.int32, 0)
            self._peers = torch.tensor(
                [
                    self._handle.get_uc_buffer(p, (words,), torch.int32, 0).data_ptr()
                    for p in range(self.ranks)
                ],
                dtype=torch.int64,
                device=self.device,
            )
            with torch.cuda.device(self.device):
                self._uc.fill_(SENTINEL - (1 << 32))
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                f"row-shard hop workspace failed on at least one rank (this rank: {error!r})"
            ) from error
        self._uc_base = self._uc.data_ptr()
        self._mc_base = self._mc.data_ptr()
        self.next_site = 0
        self._last_rows = self.max_rows
        self._kernels = {}
        for value in eps:
            self._kernel(float(value))
        torch.cuda.synchronize(self.device)

    def _kernel(self, eps: float):
        compiled = self._kernels.get(eps)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"row-shard hop eps={eps} not built before capture")
            compiled = _compiled(self.device.index, eps, True, self.max_rows, self.timeout_ns)
            d = self._uc_base
            compiled(
                d,
                d,
                d,
                d,
                d,
                d,
                d,
                d,
                d,
                self._peers.data_ptr(),
                0,
                2,
                self.rank,
                8,
                0,
                0,
                1,
                0,
                0,
                1,
                self._stream(),
            )
            self._kernels[eps] = compiled
        return compiled

    def _stream(self):
        return cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def nbytes(self) -> int:
        return self.areas * self.area_bytes

    def begin_forward(self) -> None:
        self.next_site = 0

    def takes(self, rows: int) -> bool:
        return MIN_ROWS <= rows <= self.max_rows and rows % RANKS == 0

    def launch(
        self, site, partial, residual, delta, base, weight, eps, block_size, fan: int = 1
    ) -> torch.Tensor:
        rows = residual.shape[0]
        if not self.takes(rows):
            raise ValueError(
                f"row-shard hop takes multiples of 8 in {MIN_ROWS}..{self.max_rows} rows, got {rows}"
            )
        if site % self.sites != self.next_site:
            raise RuntimeError(f"row-shard hop: site {site} called where {self.next_site} is next")
        for t in (partial, residual, base, weight):
            if t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16:
                raise ValueError("row-shard hop: BF16 contiguous 16-byte aligned operands")
        if delta.stride(-1) != 1 or tuple(delta.shape) != (rows, 2, HIDDEN // GROUP_SIZE):
            raise ValueError("row-shard hop: delta [rows, 2, 512] with unit inner stride")
        compiled = self._kernel(float(eps))
        output = torch.empty_like(residual)
        n = rows // RANKS
        first = site % self.sites == 0
        reset_rows = self.max_rows if first else max(rows, self._last_rows)
        reset_n = reset_rows // RANKS
        area = (site % self.areas) * self.area_bytes
        prev = ((site - 1 + self.sites) % self.areas) * self.area_bytes
        compiled(
            partial.data_ptr(),
            residual.data_ptr(),
            delta.data_ptr(),
            base.data_ptr(),
            weight.data_ptr(),
            output.data_ptr(),
            self._uc_base + area,
            self._uc_base + prev,
            self._mc_base + area,
            self._peers.data_ptr(),
            area,
            n,
            self.rank,
            block_size,
            delta.stride(0),
            delta.stride(1),
            0,
            reset_n,
            reset_rows,
            int(fan),
            self._stream(),
        )
        self.next_site = (site + 1) % self.sites
        self._last_rows = rows
        return output
