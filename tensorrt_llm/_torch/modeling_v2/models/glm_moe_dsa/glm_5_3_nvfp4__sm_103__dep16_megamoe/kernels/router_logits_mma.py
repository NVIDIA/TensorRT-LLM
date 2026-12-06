# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 router logits for 17-96 rows (R1b).

``logits[M, 256] = x[M, 6144] @ W[256, 6144]^T`` in FP32, on ``mma.sync.m16n8k16`` BF16 with FP32 accumulate,
replacing ``dsv3_router_gemm_op``'s cuBLAS fallback above 16 rows (split-K GEMM + split-K reduce, ~8.3 us per layer
at 70 rows on GB300).

SOL (per layer, GB300): weight 3.15 MB BF16 (read by TMA **before** ``griddepcontrol.wait``, so it streams while the
previous kernel finishes), activation M x 12 KB (<= 1.18 MB at 96 rows, from L2: the norm just wrote it), 0.30 GFLOP
at 96 rows. Bound by the PDL boundary + activation round trips + the cluster reduction, not by bytes or FLOPs: target
~2-3 us at 70-96 rows.

Geometry: a cluster of 4 CTAs owns 16 experts (two n8 tiles); 16 clusters = 64 CTAs. A CTA has 6 warps; warp ``w`` of
cluster rank ``r`` owns the K slice ``s = 6 r + w`` (24 slices of 256). Per 32-wide K chunk, lane ``(g, q)`` holds k
``chunk + 8 q .. + 8`` of activation rows ``16 mt + g`` and ``16 mt + g + 8`` (``mt`` < MT m16 tiles) and of expert
``g`` of each n8 tile, fed to two MMAs as k pairs ``{0,1},{2,3}`` then ``{4,5},{6,7}`` (the Kimi-K3 router kernel's
fragments; the k permutation is the same for A and B). Partials: each CTA sums its 6 warps in slice order; ranks 1-3
send theirs to rank 0 over DSMEM; rank 0 adds them in rank order and stores. Deterministic (fixed order), not bitwise
to cuBLAS (another summation order, same FP32 accumulation of BF16 products).

PDL: waits on the previous grid after the weight TMA is issued and releases its dependents right after the wait.
The kernel is compiled per MT = ceil(M / 16) (1..6).
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.moe.kernels.blackwell import raw_ptx as ptx

NUM_EXPERTS = 256
HIDDEN_SIZE = 6144
MIN_M = 17
MAX_M = 96
_CLUSTER = 4
_NUM_WARPS = 6
_NUM_SLICES = _CLUSTER * _NUM_WARPS
_SLICE_K = HIDDEN_SIZE // _NUM_SLICES
_CHUNKS = _SLICE_K // 32
_TILES = 2
_CLUSTER_EXPERTS = 8 * _TILES
_NUM_CTAS = (NUM_EXPERTS // _CLUSTER_EXPERTS) * _CLUSTER
_THREADS = 32 * _NUM_WARPS
_BOX_K = 64
_BOXES_PER_SLICE = _SLICE_K // _BOX_K
_W_BOX_BYTES = 8 * _BOX_K * 2
_EVICT_FIRST = 0x12F0000000000000

assert HIDDEN_SIZE % (_NUM_SLICES * 32) == 0 and _SLICE_K % _BOX_K == 0
assert NUM_EXPERTS % _CLUSTER_EXPERTS == 0


def _frag_bytes(mt: int) -> int:
    """One CTA's fragment set: tiles x m-tiles x 32 lanes x 4 floats."""
    return _TILES * mt * 32 * 16


@dsl_user_op
def _mma_bf16(a, b0, b1, c, *, loc=None, ip=None):
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [ptx.i32(x, loc=loc, ip=ip) for x in (*a, b0, b1)]
        + [ptx.f32(x, loc=loc, ip=ip) for x in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.f32(), Float32, 4, loc=loc, ip=ip)


@dsl_user_op
def _st_async_v4_f32(local_addr, v0, v1, v2, v3, local_mbar, peer, *, loc=None, ip=None):
    """Store four FP32 values at the same SMEM offset in CTA ``peer`` of the cluster, crediting its mbarrier."""
    ptx.inline_asm(
        None,
        [ptx.i32(local_addr, loc=loc, ip=ip)]
        + [ptx.f32(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)]
        + [ptx.i32(local_mbar, loc=loc, ip=ip), ptx.i32(peer, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 ra, rb;\n"
        "mapa.shared::cluster.u32 ra, $0, $6;\n"
        "mapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n"
        "}",
        "r,f,f,f,f,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v4_b32_if(valid, addr, *, loc=None, ip=None):
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [ptx.i32(valid, loc=loc, ip=ip), ptx.i64(addr, loc=loc, ip=ip)],
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.s32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$5];\n"
        "}",
        "=r,=r,=r,=r,r,l",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


class GlmRouterLogitsMmaKernel:
    """``logits[M, 256]`` for ``M <= 16 * mt`` (see the module docstring)."""

    def __init__(self, mt: int, use_pdl: bool = True) -> None:
        assert 1 <= mt <= MAX_M // 16
        self.mt = mt
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self, w_ptr: cute.Pointer, x_addr: Int64, m: Int32, out_addr: Int64, stream: cuda.CUstream
    ):
        mW = cute.make_tensor(
            w_ptr, cute.make_layout((NUM_EXPERTS, HIDDEN_SIZE), stride=(HIDDEN_SIZE, 1))
        )
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16
        )
        w_boxes = _NUM_WARPS * _TILES * _BOXES_PER_SLICE
        w_layout = cute.tile_to_shape(atom, (8, _BOX_K, w_boxes), order=(0, 1, 2))
        tma_atom_w, tma_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW,
            cute.tile_to_shape(atom, (8, _BOX_K), order=(0, 1)),
            (8, _BOX_K),
        )
        fb = _frag_bytes(self.mt)

        @cute.struct
        class SharedStorage:
            w_full: cute.struct.MemRange[cutlass.Int64, _NUM_WARPS]
            mbox_full: cutlass.Int64
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(w_layout.outer)], 1024
            ]
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, _NUM_WARPS * fb // 4], 16]
            mbox: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, (_CLUSTER - 1) * fb // 4], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel(tma_atom_w, tma_w, w_layout, x_addr, m, out_addr).launch(
            grid=(_NUM_CTAS, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(_CLUSTER, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_w: cute.CopyAtom,
        mWt: cute.Tensor,
        w_layout: cute.ComposedLayout,
        x_addr: Int64,
        m: Int32,
        out_addr: Int64,
    ):
        MT = self.mt
        fb = _frag_bytes(MT)
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        group = cta // _CLUSTER
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        w_full = storage.w_full.data_ptr()
        mbox_full = storage.mbox_full
        w_base = storage.sW.data_ptr().toint()
        red_base = storage.red.data_ptr().toint()
        mbox_base = storage.mbox.data_ptr().toint()
        s = rank * _NUM_WARPS + warp

        with cute.arch.elect_one():
            cute.arch.mbarrier_init(w_full + warp, 1)
        if warp == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbox_full, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()

        # This warp's weight slice of the cluster's two n8 tiles, before the wait.
        sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
        gW = cute.local_tile(mWt, (8, _BOX_K), (None, None))
        tWs, tWg = cpasync.tma_partition(
            tma_atom_w,
            0,
            cute.make_layout(1),
            cute.group_modes(sW, 0, 2),
            cute.group_modes(gW, 0, 2),
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                w_full + warp, _TILES * _BOXES_PER_SLICE * _W_BOX_BYTES
            )
        for t in cutlass.range_constexpr(_TILES):
            for j in cutlass.range_constexpr(_BOXES_PER_SLICE):
                cute.copy(
                    tma_atom_w,
                    tWg[(None, group * _TILES + t, s * _BOXES_PER_SLICE + j)],
                    tWs[(None, (warp * _TILES + t) * _BOXES_PER_SLICE + j)],
                    tma_bar_ptr=w_full + warp,
                    cache_policy=Int64(_EVICT_FIRST),
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        g = lane >> 2
        q = lane & 3
        # Row validity of the two rows lane g touches in each m16 tile.
        valid = []
        a_base = []
        for mt in cutlass.range_constexpr(MT):
            r0 = Int32(0)
            if g + 16 * mt < m:
                r0 = Int32(1)
            r1 = Int32(0)
            if g + 8 + 16 * mt < m:
                r1 = Int32(1)
            valid.append((r0, r1))
            b0 = x_addr + Int64((g + 16 * mt) * (HIDDEN_SIZE * 2) + (s * _SLICE_K + q * 8) * 2)
            a_base.append((b0, b0 + Int64(8 * HIDDEN_SIZE * 2)))

        acts_cur = [
            (
                _ldg_v4_b32_if(valid[mt][0], a_base[mt][0]),
                _ldg_v4_b32_if(valid[mt][1], a_base[mt][1]),
            )
            for mt in range(MT)
        ]
        w_warp = w_base + warp * (_TILES * _BOXES_PER_SLICE * _W_BOX_BYTES)
        cute.arch.mbarrier_wait(w_full + warp, 0)
        accs = [[[Float32(0.0)] * 4 for _ in range(_TILES)] for _ in range(MT)]
        for cc in cutlass.range_constexpr(_CHUNKS):
            acts_nxt = acts_cur
            if cutlass.const_expr(cc + 1 < _CHUNKS):
                off = Int64((cc + 1) * 64)
                acts_nxt = [
                    (
                        _ldg_v4_b32_if(valid[mt][0], a_base[mt][0] + off),
                        _ldg_v4_b32_if(valid[mt][1], a_base[mt][1] + off),
                    )
                    for mt in range(MT)
                ]
            bws = [self._wfrag(w_warp, g, q, t, cc) for t in range(_TILES)]
            for mt in cutlass.range_constexpr(MT):
                a0, a1 = acts_cur[mt]
                for t in cutlass.range_constexpr(_TILES):
                    bw = bws[t]
                    acc = _mma_bf16((a0[0], a1[0], a0[1], a1[1]), bw[0], bw[1], accs[mt][t])
                    accs[mt][t] = list(_mma_bf16((a0[2], a1[2], a0[3], a1[3]), bw[2], bw[3], acc))
            acts_cur = acts_nxt
        # Fragment f = (mt * TILES + t) * 32 + lane.
        for mt in cutlass.range_constexpr(MT):
            for t in cutlass.range_constexpr(_TILES):
                acc = accs[mt][t]
                ptx.st_shared_v4_f32(
                    red_base + warp * fb + ((mt * _TILES + t) * 32 + lane) * 16,
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                )
        cute.arch.barrier()

        cute.arch.cluster_wait()
        if rank == 0:
            if tidx == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(mbox_full, (_CLUSTER - 1) * fb)
        nfrag = _TILES * MT * 32
        for f0 in cutlass.range_constexpr((nfrag + _THREADS - 1) // _THREADS):
            f = tidx + f0 * _THREADS
            if f < nfrag:
                foff = f * 16
                tot = [Float32(0.0)] * 4
                for w in cutlass.range_constexpr(_NUM_WARPS):
                    v = ptx.ld_shared_v4_f32(red_base + w * fb + foff)
                    for i in cutlass.range_constexpr(4):
                        tot[i] = tot[i] + v[i]
                if rank != 0:
                    _st_async_v4_f32(
                        mbox_base + (rank - 1) * fb + foff,
                        tot[0],
                        tot[1],
                        tot[2],
                        tot[3],
                        mbox_full.toint(),
                        Int32(0),
                    )
                else:
                    ptx._try_wait_cluster(mbox_full.toint())
                    for r in cutlass.range_constexpr(_CLUSTER - 1):
                        v = ptx.ld_shared_v4_f32(mbox_base + r * fb + foff)
                        for i in cutlass.range_constexpr(4):
                            tot[i] = tot[i] + v[i]
                    mt_i = f // (_TILES * 32)
                    t_idx = (f // 32) % _TILES
                    ln = f % 32
                    for i in cutlass.range_constexpr(4):
                        row = mt_i * 16 + (ln >> 2) + (i >> 1) * 8
                        col = group * _CLUSTER_EXPERTS + t_idx * 8 + (ln & 3) * 2 + (i & 1)
                        if row < m:
                            ptx.st_global_f32(
                                out_addr + Int64((row * NUM_EXPERTS + col) * 4), tot[i]
                            )
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.jit
    def _wfrag(self, w_warp, g, q, t: int, cc: int):
        """Weight row ``g`` of tile ``t`` at chunk ``cc`` of this warp's slice (128-byte swizzled box)."""
        box = t * _BOXES_PER_SLICE + cc // 2
        unit = (4 * (cc % 2) + q) ^ g
        return ptx.ld_shared_v4_b32(w_warp + box * _W_BOX_BYTES + g * 128 + (unit << 4))


@functools.cache
def _compiled(mt: int, use_pdl: bool = True) -> object:
    kernel = GlmRouterLogitsMmaKernel(mt, use_pdl)
    return cute.compile(
        kernel,
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        Int64(1 << 20),
        Int32(16 * mt),
        Int64(1 << 20),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def can_run(hidden_states: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        hidden_states.is_cuda
        and torch.cuda.get_device_capability(hidden_states.device.index) in ((10, 0), (10, 3))
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.is_contiguous()
        and hidden_states.shape[1] == HIDDEN_SIZE
        and MIN_M <= hidden_states.shape[0] <= MAX_M
        and hidden_states.data_ptr() % 16 == 0
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (NUM_EXPERTS, HIDDEN_SIZE)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def router_logits(
    hidden_states: torch.Tensor, weight: torch.Tensor, use_pdl: bool = True, out=None
) -> torch.Tensor:
    m = hidden_states.shape[0]
    if out is None:
        out = torch.empty((m, NUM_EXPERTS), dtype=torch.float32, device=hidden_states.device)
    _compiled((m + 15) // 16, use_pdl)(
        make_ptr(cutlass.BFloat16, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int64(hidden_states.data_ptr()),
        Int32(m),
        Int64(out.data_ptr()),
        cuda.CUstream(torch.cuda.current_stream(hidden_states.device).cuda_stream),
    )
    return out


def precompile(use_pdl: bool = True) -> int:
    for mt in range(2, MAX_M // 16 + 1):
        _compiled(mt, use_pdl)
    return MAX_M // 16 - 1
