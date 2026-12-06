# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 router logits (SM103, ``M <= 16`` rows of the 256 x 6144 BF16 router), bit-identical to
``trtllm::dsv3_router_gemm_op``, with the router weight read before ``griddepcontrol.wait`` and one activation round.

``dsv3_router_gemm_op`` serves ``M <= 16`` rows of GLM-5.3's router with ``router_gemm_kernel<bf16, 128, 8, M, 256,
6144>`` (dsv3RouterGemm.cu): CTA ``n`` owns expert ``n``; thread ``t`` (4 warps) accumulates, per row ``m``, the
48-term FP32 chain ``acc = fma(a, b, acc)`` from 0 over ``k = ki * 1024 + 8 t + j`` (``ki`` = 0..5 outer, ``j`` = 0..7
inner); each warp sums its 32 lanes with the butterfly ``xor 16, 8, 4, 2, 1``; thread 0 sums the 4 warps' values in
warp order starting from 0. It waits on the previous grid before its first load and re-reads every activation row
from L2 for each of the 256 experts (37.7 MB at 12 rows), so its time grows ~0.2 us per row.

:class:`RouterLogitsKernel` computes the same chains, butterflies and warp sum, cut differently: a cluster of 4 CTAs
owns 8 experts; CTA ``w`` of the cluster takes the K positions of the reference's warp ``w`` (thread ``t = 32 w + l``),
so it holds only a quarter of each row. Its 8 warps are (row group ``g`` = m mod 4, expert half ``h``): lane ``l`` of
warp (g, h) runs the reference thread ``32 w + l``'s chains for rows ``g, g + 4, g + 8, g + 12`` and experts
``8 b + 4 h .. + 3``. The expert weights (6 x 16 B per expert and lane) are loaded **before** ``griddepcontrol.wait``;
after it every activation load of the thread is issued at once. The butterfly is done as a transpose (each lane keeps
half of its 16 sums per step: the same pairs are added, in the same tree), and the 4 warp sums of each logit meet in
one CTA of the cluster over distributed shared memory, added in warp order from 0. The FMAs are mixed-precision
``fma.rn.f32.bf16`` on the BF16 halves (BF16 -> FP32 is exact, so ``fma(f32(a), f32(b), c)`` with the same bits and
no conversion instructions). Same FMAs, same adds, same order: every logit has the reference's bits (FP32 add is
commutative, so only the association matters). Checked bit for bit against the op at M = 1..16 on random,
large-magnitude and signed-zero inputs (96 / 96).

PDL: the kernel waits on the previous grid before reading any activation and releases its dependents right after
that wait (they wait for this grid's completion before reading the logits).

Microbenchmark (one GB300, a 75-layer graph of [PDL AddRMSNorm with the router-weight L2 prefetch -> router], us per
layer over the norms alone): the op +2.79 / +4.04 / +4.90 at 6 / 12 / 16 rows, this kernel +0.87 / +2.05 / +2.55.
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
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.moe.kernels.blackwell import raw_ptx as ptx

#: Router geometry (GLM-5 / GLM-5.3).
NUM_EXPERTS = 256
HIDDEN_SIZE = 6144
#: Largest row count (the reference's instantiations).
MAX_M = 16
#: Reference geometry: 128 threads, 8 BF16 per vector, 6 K iterations of 1024.
_REF_THREADS = 128
_VPT = 8
_KI = HIDDEN_SIZE // (_REF_THREADS * _VPT)
#: Cluster: the reference's 4 warps; experts per cluster; row groups and expert halves per CTA.
_CLUSTER = 4
_CLUSTER_EXPERTS = 8
_ROW_GROUPS = 4
_ROWS_PER_GROUP = MAX_M // _ROW_GROUPS
_HALVES = 2
_EXPERTS_PER_WARP = _CLUSTER_EXPERTS // _HALVES
_WARPS = _ROW_GROUPS * _HALVES
_THREADS = 32 * _WARPS
_NUM_CTAS = (NUM_EXPERTS // _CLUSTER_EXPERTS) * _CLUSTER
#: Logits per cluster (row slot x expert) and per CTA owner (each CTA finishes a quarter).
_PAIRS = MAX_M * _CLUSTER_EXPERTS
_PAIRS_PER_CTA = _PAIRS // _CLUSTER

assert HIDDEN_SIZE == _KI * _REF_THREADS * _VPT and _PAIRS_PER_CTA == 32


@dsl_user_op
def _ldg_v4_if(valid, addr, *, loc=None, ip=None):
    """16 bytes of global memory as four 32-bit words if ``valid != 0``, else zeros."""
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [ptx.i32(valid, loc=loc, ip=ip), ptx.i64(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.s32 p, $4, 0;\n"
        "mov.b32 $0, 0;\nmov.b32 $1, 0;\nmov.b32 $2, 0;\nmov.b32 $3, 0;\n"
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$5];\n}",
        "=r,=r,=r,=r,r,l",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _ldg_nc_v4(addr, *, loc=None, ip=None):
    """16 bytes of read-only global memory (the router weight) as four 32-bit words."""
    res = ptx.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [ptx.i64(addr, loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return ptx.unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _fma_bf16(a_word, a_half: int, b_word, b_half: int, c, *, loc=None, ip=None):
    """``fma.rn.f32.bf16`` (mixed precision, SM100+): ``fma(f32(a), f32(b), c)`` of one BF16 half of each word, the
    same bits as converting both (exactly) to FP32 first."""
    res = ptx.inline_asm(
        T.f32(),
        [
            ptx.i32(a_word, loc=loc, ip=ip),
            ptx.i32(b_word, loc=loc, ip=ip),
            ptx.f32(c, loc=loc, ip=ip),
        ],
        "{\n.reg .b16 a0, a1, b0, b1;\nmov.b32 {a0, a1}, $1;\nmov.b32 {b0, b1}, $2;\n"
        f"fma.rn.f32.bf16 $0, a{a_half}, b{b_half}, $3;\n}}",
        "=f,r,r,f",
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    """``add.rn.f32``."""
    res = ptx.inline_asm(
        T.f32(),
        [ptx.f32(a, loc=loc, ip=ip), ptx.f32(b, loc=loc, ip=ip)],
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _shfl_bfly(value, offset: int, *, loc=None, ip=None):
    """``shfl.sync.bfly`` of an FP32 value across the full warp."""
    res = ptx.inline_asm(
        T.f32(),
        [ptx.f32(value, loc=loc, ip=ip)],
        f"shfl.sync.bfly.b32 $0, $1, {offset}, 31, 0xffffffff;",
        "=f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _sel(pred, a, b, *, loc=None, ip=None):
    """``pred != 0 ? a : b`` for FP32 values (no branch)."""
    res = ptx.inline_asm(
        T.f32(),
        [ptx.i32(pred, loc=loc, ip=ip), ptx.f32(a, loc=loc, ip=ip), ptx.f32(b, loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.s32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
        "=f,r,f,f",
        loc=loc,
        ip=ip,
    )
    return Float32(res)


@dsl_user_op
def _st_dsmem_f32(local_addr, rank, value, *, loc=None, ip=None):
    """Store an FP32 value into CTA ``rank``'s shared memory at this CTA's offset ``local_addr``."""
    ptx.inline_asm(
        None,
        [
            ptx.i32(local_addr, loc=loc, ip=ip),
            ptx.i32(rank, loc=loc, ip=ip),
            ptx.f32(value, loc=loc, ip=ip),
        ],
        "{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, $0, $1;\nst.shared::cluster.f32 [ra], $2;\n}",
        "r,r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_sync_release_acquire(*, loc=None, ip=None):
    """Cluster barrier: every CTA's earlier shared::cluster stores are visible to every CTA after it."""
    ptx.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;",
        "",
        loc=loc,
        ip=ip,
    )


class RouterLogitsKernel:
    """``logits[M, 256]`` (FP32), bit-identical to ``router_gemm_kernel`` (see the module docstring)."""

    def __init__(
        self, use_pdl: bool = True, rows: int = _ROWS_PER_GROUP, release_early: bool = True
    ) -> None:
        """``rows``: rows per row group, ceil(M / 4) (the chains of rows past ``M`` inside a group run on zeros and
        are not stored). ``release_early``: release the dependents right after ``griddepcontrol.wait`` (they wait for
        this grid's completion themselves) instead of after the last store."""
        self.use_pdl = use_pdl
        self.rows = rows
        self.early = release_early

    @cute.jit
    def __call__(
        self, w_addr: Int64, x_addr: Int64, m: Int32, out_addr: Int64, stream: cuda.CUstream
    ):
        @cute.struct
        class SharedStorage:
            # Warp sums of the logits this CTA finishes: [reference warp w][32 logits].
            red: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, _CLUSTER * _PAIRS_PER_CTA], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel(w_addr, x_addr, m, out_addr).launch(
            grid=(_NUM_CTAS, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(_CLUSTER, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, w_addr: Int64, x_addr: Int64, m: Int32, out_addr: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        w = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block = cta // _CLUSTER
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        red_base = storage.red.data_ptr().toint()

        g = warp % _ROW_GROUPS
        h = warp // _ROW_GROUPS
        # The reference thread whose chains this lane runs, and its K offset (bytes) inside a K iteration.
        k_off = Int64(((w * 32 + lane) * _VPT) * 2)
        expert0 = block * _CLUSTER_EXPERTS + h * _EXPERTS_PER_WARP

        # Router weight: 6 vectors of 8 per expert, before the wait (it does not depend on the previous grid).
        wv = []
        for j in cutlass.range_constexpr(_EXPERTS_PER_WARP):
            base = w_addr + Int64((expert0 + j) * (HIDDEN_SIZE * 2)) + k_off
            wv.append([_ldg_nc_v4(base + Int64(ki * _REF_THREADS * _VPT * 2)) for ki in range(_KI)])

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early):
                # Every CTA has started: the successor may launch (it waits for this grid's completion itself).
                cute.arch.griddepcontrol_launch_dependents()

        # Activations: rows g, g + 4, g + 8, g + 12 of this lane's K positions, every load in flight at once.
        R = self.rows
        av = []
        for i in cutlass.range_constexpr(R):
            row = g + i * _ROW_GROUPS
            valid = Int32(0)
            if row < m:
                valid = Int32(1)
            base = x_addr + Int64(row * (HIDDEN_SIZE * 2)) + k_off
            av.append(
                [_ldg_v4_if(valid, base + Int64(ki * _REF_THREADS * _VPT * 2)) for ki in range(_KI)]
            )

        # The reference's chains: acc = fma(a, b, acc) from 0 over ki (outer) and the 8 elements (inner).
        # The reference's chains, acc = fma(a, b, acc) from 0 over ki (outer) and the 8 elements (inner), as
        # mixed-precision FMAs on the BF16 halves (no conversion instructions; the same bits).
        acc = [[Float32(0.0)] * _EXPERTS_PER_WARP for _ in range(R)]
        for ki in cutlass.range_constexpr(_KI):
            for wd in cutlass.range_constexpr(4):
                for half in cutlass.range_constexpr(2):
                    for j in cutlass.range_constexpr(_EXPERTS_PER_WARP):
                        for i in cutlass.range_constexpr(R):
                            acc[i][j] = _fma_bf16(
                                av[i][ki][wd], half, wv[j][ki][wd], half, acc[i][j]
                            )

        # Butterfly xor 16, 8, 4, 2 as a transpose: lane keeps one half of its sums per step (the half its bit
        # selects), adding the partner's copy of the same sums; then xor 1 on the last one.
        # Rows past this group's R are zero sums (never stored).
        vals = [
            acc[i][j] if i < R else Float32(0.0)
            for i in range(_ROWS_PER_GROUP)
            for j in range(_EXPERTS_PER_WARP)
        ]
        for off in (16, 8, 4, 2):
            n = len(vals) // 2
            bit = Int32(0)
            if (lane & off) != 0:
                bit = Int32(1)
            nxt = []
            for p in cutlass.range_constexpr(n):
                keep = _sel(bit, vals[p + n], vals[p])
                send = _sel(bit, vals[p], vals[p + n])
                nxt.append(_add(keep, _shfl_bfly(send, off)))
            vals = nxt
        total = _add(vals[0], _shfl_bfly(vals[0], 1))
        # This lane's sum: pair index from lane bits 16, 8, 4, 2 (most significant first).
        q = Int32(0)
        if (lane & 16) != 0:
            q = q + 8
        if (lane & 8) != 0:
            q = q + 4
        if (lane & 4) != 0:
            q = q + 2
        if (lane & 2) != 0:
            q = q + 1
        i_row = q // _EXPERTS_PER_WARP
        j_exp = q % _EXPERTS_PER_WARP
        row = g + i_row * _ROW_GROUPS
        col = h * _EXPERTS_PER_WARP + j_exp
        pair = row * _CLUSTER_EXPERTS + col
        if (lane & 1) == 0:
            # Logit ``pair`` is finished by CTA pair % 4: slot [w][pair / 4] of its buffer.
            _st_dsmem_f32(
                red_base + (w * _PAIRS_PER_CTA + pair // _CLUSTER) * 4, pair % _CLUSTER, total
            )
        _cluster_sync_release_acquire()

        # Thread t < 32 finishes logit 4 t + w: the reference's warp sum from 0 in warp order.
        if tidx < _PAIRS_PER_CTA:
            fin = Float32(0.0)
            for ww in cutlass.range_constexpr(_CLUSTER):
                fin = _add(fin, ptx.ld_shared_f32(red_base + (ww * _PAIRS_PER_CTA + tidx) * 4))
            pair_o = tidx * _CLUSTER + w
            row_o = pair_o // _CLUSTER_EXPERTS
            if row_o < m:
                col_o = block * _CLUSTER_EXPERTS + pair_o % _CLUSTER_EXPERTS
                ptx.st_global_f32(out_addr + Int64((row_o * NUM_EXPERTS + col_o) * 4), fin)
        if cutlass.const_expr(self.use_pdl and not self.early):
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def _compiled(use_pdl: bool, rows: int, release_early: bool = True) -> object:
    kernel = RouterLogitsKernel(use_pdl, rows, release_early)
    return cute.compile(
        kernel,
        Int64(1 << 20),
        Int64(1 << 20),
        Int32(MAX_M),
        Int64(1 << 20),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def can_run(hidden_states: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether :func:`router_logits` serves these inputs (non-raising check): SM103, BF16 [M <= 16, 6144] rows and
    the [256, 6144] BF16 router weight, both contiguous and 16-byte aligned."""
    return (
        hidden_states.is_cuda
        and torch.cuda.get_device_capability(hidden_states.device) == (10, 3)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.is_contiguous()
        and hidden_states.shape[1] == HIDDEN_SIZE
        and 1 <= hidden_states.shape[0] <= MAX_M
        and hidden_states.data_ptr() % 16 == 0
        and weight.device == hidden_states.device
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (NUM_EXPERTS, HIDDEN_SIZE)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


def router_logits(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    use_pdl: bool = True,
    release_early: bool = True,
) -> torch.Tensor:
    """``dsv3_router_gemm_op(hidden_states, weight.t(), bias=None, out_dtype=torch.float32)`` bit for bit, on the
    current stream. Inputs as :func:`can_run` accepts them (not re-validated)."""
    out = torch.empty(
        (hidden_states.shape[0], NUM_EXPERTS), dtype=torch.float32, device=hidden_states.device
    )
    rows = (hidden_states.shape[0] + _ROW_GROUPS - 1) // _ROW_GROUPS
    _compiled(bool(use_pdl), rows, bool(release_early))(
        Int64(weight.data_ptr()),
        Int64(hidden_states.data_ptr()),
        Int32(hidden_states.shape[0]),
        Int64(out.data_ptr()),
        cuda.CUstream(torch.cuda.current_stream(hidden_states.device).cuda_stream),
    )
    return out


def precompile(use_pdl: bool = True, release_early: bool = True) -> int:
    """Compile ahead of serving; returns the kernels compiled (0 off SM103)."""
    if torch.cuda.get_device_capability() != (10, 3):
        return 0
    for rows in range(1, _ROWS_PER_GROUP + 1):
        _compiled(bool(use_pdl), rows, bool(release_early))
    return _ROWS_PER_GROUP


__all__ = [
    "HIDDEN_SIZE",
    "MAX_M",
    "NUM_EXPERTS",
    "RouterLogitsKernel",
    "can_run",
    "precompile",
    "router_logits",
]
