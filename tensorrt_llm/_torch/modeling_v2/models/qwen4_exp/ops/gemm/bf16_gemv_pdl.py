# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-row bf16 projection launched with programmatic dependent launch (PDL),
its weight streaming in while the kernel before it finishes.

Tier 5 (CuTe DSL written for this target). At decode row counts a projection
reads its weight once and its activation is a few KB, so the GEMV's time is the
weight stream plus its launch and ramp. A normal launch cannot read a byte of
that stream until the producer of the activation has exited. Launched with PDL,
every CTA loads its weight rows -- static, so safe to read early -- into
registers before `griddepcontrol.wait` and triggers its own dependents right
before it; the activation is read, and the output written, only after the wait.

One CTA computes `OUTS` output columns over the whole K for every row; element
`k` of a row is held by thread `(k // VEC) % THREADS` as its vector
`(k // VEC) // THREADS`, so each k-tile of loads is contiguous across a warp.
Products and sums in fp32: a warp reduction, then a cross-warp one in shared
memory; one rounding at the store.

A K with a shared-memory tier (`SOUTS`) gives each CTA `SOUTS` more outputs whose
weight rows it stages in shared memory with cp.async before the wait, each thread
exactly the vectors it later reads (so `cp.async.wait_group` alone orders them). The
2560 x 6144 projection then runs as one wave of 640 CTAs whose whole weight is on
chip by the wait, instead of 1280 CTAs of which the last third start loading theirs
only as the first ones exit.
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS

#: Largest row count one launch serves; every row re-reads the weight from registers.
MAX_ROWS = 4
#: (threads, outputs per CTA, elements per vector load) per K. Swept on GB300 at one row,
#: graph replay over per-layer weights: K=2560 64 threads x 2 outputs; K=640 (80 16-byte
#: vectors, which no warp multiple divides) 32 threads x 4 outputs on 8-byte vectors;
#: K=1536 (a tp4/tep4 rank's o / GDN out projection) as K=2560;
#: K=768 (a tp8/tep8 rank's o / GDN out projection: 96 16-byte vectors = 32 threads x 3 k-tiles)
#: 32 threads (1 warp) x 2 outputs on 16-byte vectors (same 1280-CTA grid and 44-reg footprint as K=1536).
TILING = {2560: (64, 2, 8), 6144: (128, 2, 8), 640: (32, 4, 4), 1536: (64, 2, 8), 768: (32, 2, 8)}
#: Outputs per CTA whose weight rows sit in shared memory (beside the `TILING` ones in
#: registers). K=6144 swept behind the GDN recurrence and the sparse-attention merge
#: (one row, graph replay): 2 + 2 a CTA beat 2 + 0, 2 + 6, 4 + 4 and 1 + 3.
SOUTS = {6144: 2}
_COMPILE_OPTIONS = "--ptxas-options -maxrregcount=64"
_COMPILE_OPTIONS_SMEM = "--ptxas-options -maxrregcount=80"
#: CTAs a multiprocessor must hold for a grid with a shared-memory tier: four, the
#: 640-CTA grid's share of 160 SMs. Behind the sparse-attention merge (one row, graph
#: replay) 4 runs the attention tail 13.5 us a layer against 14.6 at 1 and 15.6 at 2-3;
#: the GDN tail is unchanged.
MIN_BLOCKS_SMEM = 4


def tiling(n: int, k: int) -> tuple[int, int, int, int]:
    """`(threads, outs, souts, vec)` for a `[*, K] x [K, N]` product: register and shared-memory
    outputs a CTA. Without a shared-memory tier that divides N the outputs shrink to divide N."""
    threads, outs, vec = TILING[k]
    souts = SOUTS.get(k, 0)
    if souts and n % (outs + souts) == 0:
        return threads, outs, souts, vec
    while n % outs:
        outs //= 2
    return threads, outs, 0, vec


#: Before its PDL wait a CTA also has the weight rows of CTA `bidx + dist` brought into
#: L2: behind a latency-bound kernel only part of a large grid's CTAs fit, and the later
#: waves' weights would otherwise start streaming only after it. `dist` is about the CTAs
#: resident before the wait: 1216 behind the hyper-connection kernels (measured), at
#: least 912 (a 1280-CTA out projection's first wave) otherwise. Grids smaller than `dist`
#: prefetch nothing.
L2_DIST = 1216
L2_DIST_MIN = 912


def l2_dist(grid: int) -> int:
    return min(L2_DIST, max(grid // 2, L2_DIST_MIN))


@dsl_user_op
def _bulk_prefetch_l2(src, nbytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(src.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _GemvKernel:
    def __init__(self, *, rows, k, threads, outs, vec, pdl, dist=L2_DIST, souts=0):
        assert k % (threads * vec) == 0 and threads % 32 == 0
        self.rows, self.threads, self.outs, self.souts, self.vec = rows, threads, outs, souts, vec
        self.dist = dist
        self.k_tiles = k // (threads * vec)
        self.warps = threads // 32
        self.pdl = pdl

    def smem_bytes(self) -> int:
        red = self.rows * (self.outs + self.souts) * self.warps * 4
        if not self.souts:
            return red
        w = self.souts * self.k_tiles * self.threads * self.vec * 2
        return -(-w // 128) * 128 + -(-red // 128) * 128 + 128

    @cute.jit
    def __call__(self, mA, mW, mOut, stream: cuda_drv.CUstream):
        n = cute.size(mW, mode=[0])
        load_a = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.BFloat16,
            num_bits_per_copy=16 * self.vec,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        load_w = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.BFloat16,
            num_bits_per_copy=16 * self.vec,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        g2s = cute.make_copy_atom(
            cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=16 * self.vec
        )
        self.kernel(mA, mW, mOut, load_a, load_w, g2s).launch(
            grid=[cute.ceil_div(n, self.outs + self.souts), 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=MIN_BLOCKS_SMEM if self.souts else 1,
        )

    @cute.kernel
    def kernel(
        self, mA, mW, mOut, load_a: cute.CopyAtom, load_w: cute.CopyAtom, g2s: cute.CopyAtom
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        rows: cutlass.Constexpr = self.rows
        outs: cutlass.Constexpr = self.outs
        threads: cutlass.Constexpr = self.threads
        vec: cutlass.Constexpr = self.vec
        k_tiles: cutlass.Constexpr = self.k_tiles
        warps: cutlass.Constexpr = self.warps
        souts: cutlass.Constexpr = self.souts
        tot: cutlass.Constexpr = outs + souts
        n0 = bidx * tot

        # (row, (vec, (threads, k_tiles))): thread t's vectors of a row, k-tile by k-tile.
        w_vec = cute.logical_divide(cute.logical_divide(mW, (None, vec)), (None, (None, threads)))
        a_vec = cute.logical_divide(cute.logical_divide(mA, (None, vec)), (None, (None, threads)))
        smem = cutlass.utils.SmemAllocator()

        # The weight is static: it streams before the wait, while the producer runs. The
        # shared-memory tier first ([output, k-tile, thread, vec]: a warp's vectors are
        # consecutive), so it lands while the register tier streams.
        if const_expr(souts > 0):
            s_w = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout(
                    (souts, k_tiles, threads, vec),
                    stride=(k_tiles * threads * vec, threads * vec, vec, 1),
                ),
                byte_alignment=128,
            )
            for j in cutlass.range_constexpr(souts):
                s_row = w_vec[n0 + outs + j, (None, (tidx, None))]
                for kt in cutlass.range_constexpr(k_tiles):
                    cute.copy(g2s, s_row[None, kt], s_w[j, kt, tidx, None])
            cute.arch.cp_async_commit_group()
        w_reg = cute.make_rmem_tensor(
            cute.make_layout((outs, k_tiles, vec), stride=(k_tiles * vec, vec, 1)), cutlass.BFloat16
        )
        for j in cutlass.range_constexpr(outs):
            w_row = w_vec[n0 + j, (None, (tidx, None))]
            for kt in cutlass.range_constexpr(k_tiles):
                cute.copy(load_w, w_row[None, kt], w_reg[j, kt, None])
        if const_expr(self.pdl):
            n_rows = cute.size(mW, mode=[0])
            k_len = cute.size(mW, mode=[1])
            if tidx == 0:
                if (bidx + self.dist + 1) * tot <= n_rows:
                    _bulk_prefetch_l2(
                        mW.iterator + (bidx + self.dist) * tot * k_len, tot * k_len * 2
                    )
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        acc = cute.make_rmem_tensor(cute.make_layout((rows, tot), stride=(tot, 1)), cutlass.Float32)
        acc.fill(0.0)
        a_reg = cute.make_rmem_tensor(
            cute.make_layout((k_tiles, vec), stride=(vec, 1)), cutlass.BFloat16
        )
        sw_reg = cute.make_rmem_tensor(cute.make_layout((vec,), stride=(1,)), cutlass.BFloat16)
        for r in cutlass.range_constexpr(rows):
            a_row = a_vec[r, (None, (tidx, None))]
            for kt in cutlass.range_constexpr(k_tiles):
                cute.copy(load_a, a_row[None, kt], a_reg[kt, None])
            for kt in cutlass.range_constexpr(k_tiles):
                for v in cutlass.range_constexpr(vec):
                    av = a_reg[kt, v].to(cutlass.Float32)
                    for j in cutlass.range_constexpr(outs):
                        acc[r, j] = acc[r, j] + av * w_reg[j, kt, v].to(cutlass.Float32)
            if const_expr(souts > 0):
                if const_expr(r == 0):
                    cute.arch.cp_async_wait_group(0)
                for j in cutlass.range_constexpr(souts):
                    for kt in cutlass.range_constexpr(k_tiles):
                        cute.autovec_copy(s_w[j, kt, tidx, None], sw_reg)
                        for v in cutlass.range_constexpr(vec):
                            acc[r, outs + j] = acc[r, outs + j] + a_reg[kt, v].to(
                                cutlass.Float32
                            ) * sw_reg[v].to(cutlass.Float32)
        for r in cutlass.range_constexpr(rows):
            for j in cutlass.range_constexpr(tot):
                acc[r, j] = cute.arch.warp_reduction_sum(acc[r, j])
        part = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((rows, tot, warps), stride=(tot * warps, warps, 1)),
            byte_alignment=16,
        )
        with cute.arch.elect_one():
            for r in cutlass.range_constexpr(rows):
                for j in cutlass.range_constexpr(tot):
                    part[r, j, warp] = acc[r, j]
        cute.arch.sync_threads()
        if tidx < tot:
            for r in cutlass.range_constexpr(rows):
                total = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(warps):
                    total = total + part[r, tidx, w]
                mOut[r, n0 + tidx] = total.to(cutlass.BFloat16)


@functools.lru_cache(maxsize=None)
def _compiled(rows, n, k, pdl):
    threads, outs, souts, vec = tiling(n, k)
    kern = _GemvKernel(
        rows=rows,
        k=k,
        threads=threads,
        outs=outs,
        vec=vec,
        pdl=pdl,
        dist=l2_dist(-(-n // (outs + souts))),
        souts=souts,
    )
    a = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
    w = torch.empty(n, k, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(rows, n, dtype=torch.bfloat16, device="cuda")
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(
        kern,
        from_dlpack(a, assumed_align=32),
        from_dlpack(w, assumed_align=32),
        from_dlpack(out, assumed_align=32),
        stream,
        options=_COMPILE_OPTIONS_SMEM if souts else _COMPILE_OPTIONS,
    )


def launch(mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool) -> torch.Tensor:
    """The launch behind `Bf16GemvPdl.__call__`. `pdl` is honoured unless
    `TRTLLM_ENABLE_PDL=0`."""
    m, k = mat_a.shape
    n = mat_b.shape[1]
    dev = mat_a.device
    pdl = pdl and get_env_enable_pdl()
    out = torch.empty((m, n), dtype=mat_a.dtype, device=dev)
    if m > 0:
        fn = _compiled(m, n, k, bool(pdl))
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        fn(
            from_dlpack(mat_a, assumed_align=32),
            from_dlpack(mat_b.t(), assumed_align=32),
            from_dlpack(out, assumed_align=32),
            stream,
        )
    return out


def _cell(why: str, m: int, n: int, k: int, pdl: bool = True) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=n, k=k, pdl=pdl))


class Bf16GemvPdl(OpWrapper):
    """`mat_a @ mat_b` in bf16 with fp32 accumulation, one PDL launch per call.

    A drop-in for `ops/gemm/low_m_bf16_mm` at decode row counts: `mat_a` is
    dense row-major `[M, K]` with `M <= MAX_ROWS`, `mat_b` the dense column-major
    `[K, N]` view of a stored `[N, K]` weight (its `.t()`), the result a fresh
    row-major `[M, N]` bf16 tensor. With `pdl` (and PDL available) the kernel is
    launched as a programmatic dependent: it may start before the kernel ahead of
    it on the stream exits, reads only its weight until `griddepcontrol.wait`,
    and lets the kernel after it launch early as well.
    """

    ARCHS = SERVED_ARCHS

    # Every shape is a qwen3.8-flash-next-nvfp4 decode projection the target calls it at
    # (`_decode_projection`): one row at tp1, up to MAX_ROWS rows of a tp4/tep4 rank's o /
    # GDN out projection (K=1536). Each `TILING` key is its own compiled kernel.
    CELLS: tuple[Cell, ...] = (
        _cell("qwen3.8 decode M=1 GDN out / attention o, K=6144 shared-memory tier", 1, 2560, 6144),
        _cell("qwen3.8 decode M=1 GDN in-proj concat N=16480, L2 prefetch grid", 1, 16480, 2560),
        _cell("qwen3.8 decode M=1 shared down K=640", 1, 2560, 640),
        _cell("qwen3.8 decode M=1 shared gate N=1, outputs per CTA halved to 1", 1, 1, 2560),
        _cell("tp4 o / GDN out M=4 (MTP-3 verify, 1 request), PDL on", 4, 2560, 1536),
        _cell("tp4 o / GDN out M=1 (decode without MTP), PDL on", 1, 2560, 1536),
        _cell("tp4 o / GDN out M=4, PDL off", 4, 2560, 1536, pdl=False),
        _cell("tp8 o / GDN out M=4 (MTP-3 verify, 1 request), PDL on", 4, 2560, 768),
        _cell("tp8 o / GDN out M=1 (decode without MTP), PDL on", 1, 2560, 768),
        _cell("tp8 o / GDN out M=4, PDL off", 4, 2560, 768, pdl=False),
    )

    note = """
    Metadata consumed: none. Preconditions: bf16 operands; `mat_a` dense
    row-major `[M, K]`, `1 <= M <= MAX_ROWS`; `mat_b` the dense column-major
    `[K, N]` view of a `[N, K]` weight (stride `(1, K)`); K a `TILING` key.

    PDL: with `pdl` the launch carries the programmatic-dependent attribute.
    Every read of `mat_a` and the store of the output come after
    `griddepcontrol.wait`, so a producer launched before this kernel is
    complete when they happen, whatever that producer is. Under a CUDA graph a
    cross-stream dependency is an ordinary edge and stays a full dependency.

    Compilation: CuTe DSL, JIT on the first call per (M, N, K, pdl); that call
    must happen before CUDA-graph capture -- the engine's warmup forward at each
    captured batch size does it.

    Numerics: fp32 products and sums, one rounding to bf16; only the summation
    order differs from the fp32 reference.

    Hard limits
      M     rows per launch          boundary MAX_ROWS=4      driven at 1 and 4 (cells)
      K     a TILING key             2560, 6144, 640, 1536, 768  all driven
      N     any; the outputs per CTA halve until they divide N    N=1 driven

    The test also replays a PDL chain of these GEMVs under a CUDA graph, each
    reading the one before it, and pins the guard's refusal of a row-major `mat_b`.

    Not certified: M = 2..4 at K other than 1536 and 768; PDL disabled in the environment (the
    PDL-off cell is the same kernel without the attribute).
    """

    def __call__(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> torch.Tensor:
        return launch(mat_a, mat_b, pdl)

    def reference(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> torch.Tensor:
        """fp32-accumulated, TF32 off; `pdl` is a launch attribute and is ignored."""
        with true_fp32_matmul():
            return (mat_a.float() @ mat_b.float()).to(mat_a.dtype)

    def is_valid(self, mat_a: torch.Tensor, mat_b: torch.Tensor, pdl: bool = True) -> None:
        assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
        assert mat_a.dim() == 2 and mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert 1 <= mat_a.shape[0] <= MAX_ROWS, f"M={mat_a.shape[0]} outside 1..{MAX_ROWS}"
        assert mat_b.shape[0] == mat_a.shape[1], "inner dimensions differ"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )
        assert mat_a.shape[1] in TILING, f"K={mat_a.shape[1]} has no tiling"


bf16_gemv_pdl = Bf16GemvPdl()


# =============================================================================
# Track T3: TP8/TP4 Sharded Shared-Expert SM103 PDL Kernels (M=1..16)
#   - `bf16_sharded_gate_up_silu_pdl`:
#       [M, 2560] x [2560, 2*inter_q (+1)] -> [M, inter_q] bf16 (+ optional [M, 1] gate_logit bf16)
#       for inter_q=80 (TEP8, N=160/168) and inter_q=160 (TEP4, N=320/328).
#       Cluster-DSMEM 16B-vectorized warp MMA (`mma.sync.aligned.m16n8k16`, K-permutation
#       invariant) with fused fp32 SiLU-and-mul + optional gate-logit cluster, eliminating
#       the standalone `silu_and_mul_rows` launch and global memory roundtrip.
#   - `bf16_sharded_down_fp32_pdl`:
#       [M, inter_q] x [inter_q, 2560] -> [M, 2560] fp32 (+ optional sigmoid(gate_logit) scale)
#       for K=80 (TEP8) and K=160 (TEP4). Zero-SMEM, zero-sync, 16B-vectorized warp MMA
#       (`mma.sync.aligned.m16n8k16`) with static weights streamed before `griddepcontrol.wait`.
# =============================================================================

#: Largest row count served by the sharded shared-expert PDL kernels (1 m16 MMA tile).
SHARDED_SHARED_MAX_ROWS = 16
#: Hidden dimension for the sharded shared-expert projections.
SHARDED_SHARED_K = 2560
#: Certified per-rank intermediate widths: 80 (TEP8, 640 / 8) and 160 (TEP4, 640 / 4).
SHARDED_SHARED_INTER_QS = (80, 160)
#: Opt-in default-off switch for routing `modeling.py:_tep_finar_quarter` (M <= 16) to these kernels.
TEP_FINAR_SHARED_PDL_ENV = "TRTLLM_QWEN4_EXP_TEP_FINAR_SHARED_PDL"


@functools.lru_cache(maxsize=None)
def _is_sm103(dev_idx: int) -> bool:
    return torch.cuda.get_device_capability(dev_idx) == (10, 3)


_SmemAllocator = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", cutlass.utils.SmemAllocator
)


def tep_finar_shared_pdl_enabled() -> bool:
    """Default-off opt-in switch (`TRTLLM_QWEN4_EXP_TEP_FINAR_SHARED_PDL=1`) for routing
    `_tep_finar_quarter` at M <= 16 (TEP8 inter_q=80 / TEP4 inter_q=160) to the SM103 PDL
    sharded shared-expert kernels."""
    raw = os.environ.get(TEP_FINAR_SHARED_PDL_ENV, "0").strip().lower()
    return raw not in ("", "0", "off", "false", "no")


def sharded_gate_up_silu_tiling(m: int, inter_q: int) -> tuple[int, int, int, int]:
    """`(ks, kw, nt, maxreg)` swept on GB300 (SM103, 152 SMs, 48-layer cold-L2 CUDA-graph replay):
    - `ks`: cluster size splitting K over DSMEM (`cluster=[ks, 1, 1]`).
    - `kw`: warps splitting K per half (gate / up) inside each CTA (`2 * kw` warps/CTA).
    - `nt`: N=8 MMA tiles per cluster (`8 * nt` fused outputs per cluster).
    - `maxreg`: ptxas `-maxrregcount` bound.
    """
    if inter_q == 80:
        # 10 (+1 gate_logit) clusters x 8 CTAs = 88 CTAs (1 wave <= 152 SMs), 4 warps/CTA,
        # 5 x 16B weight loads/thread -> 86 us (M<=8) / 109 us (M<=16) for 48 cold-L2 layers.
        return (8, 2, 1, 80)
    if inter_q == 160:
        if m <= 4:
            # 10 (+1) clusters x 8 CTAs = 88 CTAs, nt=2 (16 outputs/cluster), 89.9 us / 48L.
            return (8, 2, 2, 96)
        if m <= 8:
            # 20 (+1) clusters x 4 CTAs = 84 CTAs, 8 warps/CTA, 5 x 16B loads/thread, 100.7 us / 48L.
            return (4, 4, 1, 80)
        # M=9..16: 10 (+1) clusters x 4 CTAs = 44 CTAs, nt=2, 111.4-113.8 us / 48L.
        return (4, 2, 2, 96)
    raise ValueError(f"Unsupported inter_q={inter_q}; expected one of {SHARDED_SHARED_INTER_QS}")


def sharded_down_fp32_tiling(m: int, k: int) -> tuple[int, int, int]:
    """`(warps_per_cta, n8_per_warp, maxreg)` swept on GB300 (SM103, 152 SMs, 48-layer cold-L2):
    - K=80 (TEP8): M<=4 uses 80 CTAs (4 warps x 1 N8 tile, 47.1 us / 48L);
                   M=5..16 uses 160 CTAs (1 warp x 2 N8 tiles, 49.9-59.3 us / 48L).
    - K=160 (TEP4): 320 CTAs (1 warp x 1 N8 tile, 51.6-64.0 us / 48L across M=1..16).
    """
    if k == 80:
        return (4, 1, 64) if m <= 4 else (1, 2, 80)
    if k == 160:
        return (1, 1, 80)
    raise ValueError(f"Unsupported K={k}; expected one of {SHARDED_SHARED_INTER_QS}")


# ---- Inline PTX helpers for 16B-vectorized warp MMA & Cluster DSMEM ----


def _ptx_v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _ptx_asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ptx_struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _ptx_unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_cs_v4(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(4, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_cs_v2(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(2, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.cs.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 2, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v4(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(4, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.ca.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v2(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(2, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.ca.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 2, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(addr, loc, ip)],
            "{ .reg .b16 h, z; ld.global.b16 h, [$1]; mov.b16 z, 0; mov.b32 $0, {z, h}; }",
            "=f,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ptx_asm(
            T.f32(), [_ptx_v(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, side=True
        )
    )


@dsl_user_op
def _lds_f32(saddr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ptx_asm(
            T.f32(), [_ptx_v(saddr, loc, ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip, side=True
        )
    )


@dsl_user_op
def _sts_f32(saddr: Int32, val: Float32, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [_ptx_v(saddr, loc, ip), _ptx_v(val, loc, ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _mapa_cluster(saddr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _ptx_asm(
            T.i32(),
            [_ptx_v(saddr, loc, ip), _ptx_v(rank, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_dsmem_f32(addr: Int32, val: Float32, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [_ptx_v(addr, loc, ip), _ptx_v(val, loc, ip)],
        "st.shared::cluster.f32 [$0], $1;",
        "r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    _ptx_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", loc, ip, side=True)


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    _ptx_asm(None, [], "barrier.cluster.wait.aligned;", "", loc, ip, side=True)


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None):
    _ptx_asm(None, [], "barrier.cluster.arrive.release.aligned;", "", loc, ip, side=True)


@dsl_user_op
def _cluster_wait_acquire(*, loc=None, ip=None):
    _ptx_asm(None, [], "barrier.cluster.wait.acquire.aligned;", "", loc, ip, side=True)


@dsl_user_op
def _silu_mul_f32(g: Float32, u: Float32, *, loc=None, ip=None) -> Float32:
    """`silu(g) * u = (g / (1 + ex2.approx(-g log2 e))) * u` in fp32 with IEEE division."""
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(g, loc, ip), _ptx_v(u, loc, ip)],
            "{ .reg .f32 t, e, d, s; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 e, t; "
            "add.rn.f32 d, e, 0f3F800000; div.rn.f32 s, $1, d; mul.rn.f32 $0, s, $2; }",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sigmoid_f32(g: Float32, *, loc=None, ip=None) -> Float32:
    """`1 / (1 + 2^(-g log2 e))` in fp32 (matches `tep_finalize_allreduce._sigmoid` bitwise)."""
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(g, loc, ip)],
            "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.rn.f32 t, t, 0f3F800000; div.rn.f32 $0, 0f3F800000, t; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_bf16(addr: Int64, x: Float32, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [_ptx_v(addr, loc, ip), _ptx_v(x, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _st_v2_f32(addr: Int64, x0: Float32, x1: Float32, *, loc=None, ip=None):
    _ptx_asm(
        None,
        [_ptx_v(addr, loc, ip), _ptx_v(x0, loc, ip), _ptx_v(x1, loc, ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _mma_m16n8k16_bf16_f32(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    st = _ptx_asm(
        _ptx_struct(4, T.f32()),
        [
            _ptx_v(a0, loc, ip),
            _ptx_v(a1, loc, ip),
            _ptx_v(a2, loc, ip),
            _ptx_v(a3, loc, ip),
            _ptx_v(b0, loc, ip),
            _ptx_v(b1, loc, ip),
            _ptx_v(c0, loc, ip),
            _ptx_v(c1, loc, ip),
            _ptx_v(c2, loc, ip),
            _ptx_v(c3, loc, ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _ptx_unpack(st, 4, Float32, T.f32(), loc, ip)


class _ShardedGateUpSiluMmaKernel:
    """Cluster-DSMEM 16B-vectorized `mma.sync.m16n8k16` fused gate_up + SiLU-and-mul (+ optional
    gate_logit) PDL kernel for M=1..16, K=2560, inter_q in {80, 160}.

    Every 32-element K block uses the identical lane->K mapping for A and B (4 lanes x 16B = 32 bf16,
    split into two `m16n8k16` MMA steps), which preserves the dot product identically while turning
    every weight and activation read into a 100% coalesced 16-byte vector load (`v4.b32`). Static
    weights stream into registers before `griddepcontrol_wait()`; `griddepcontrol_launch_dependents()`
    releases the downstream sharded down projection to overlap its weight streaming.
    """

    def __init__(
        self,
        *,
        rows: int,
        k: int,
        inter_q: int,
        ks: int,
        kw: int,
        nt: int,
        has_gate: bool,
        pdl: bool,
    ):
        assert 1 <= rows <= SHARDED_SHARED_MAX_ROWS and inter_q % (8 * nt) == 0
        assert k % (ks * kw * 32) == 0
        self.rows = rows
        self.k = k
        self.inter_q = inter_q
        self.ks = ks
        self.kw = kw
        self.nt = nt
        self.has_gate = has_gate
        self.pdl = pdl
        self.cols = 8 * nt
        self.n_clusters_gu = inter_q // self.cols
        self.grid_x = (self.n_clusters_gu + (1 if has_gate else 0)) * ks
        self.threads = 2 * kw * 32
        self.k_per_warp = k // (ks * kw)
        self.n_k32 = self.k_per_warp // 32
        wred_bytes = 2 * kw * rows * self.cols * 4
        self.o_cred = -(-wred_bytes // 128) * 128
        cred_bytes = (ks * 2 * rows * self.cols * 4) if ks > 1 else 0
        self.smem_alloc = self.o_cred + -(-cred_bytes // 128) * 128 + 128
        self.smem = self.smem_alloc + 128

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        gate_ptr: Int64,
        stream: cuda_drv.CUstream,
    ):
        if const_expr(self.ks > 1):
            self.kernel(a_ptr, w_ptr, out_ptr, gate_ptr).launch(
                grid=[self.grid_x, 1, 1],
                block=[self.threads, 1, 1],
                smem=self.smem,
                cluster=[self.ks, 1, 1],
                stream=stream,
                use_pdl=self.pdl,
            )
        else:
            self.kernel(a_ptr, w_ptr, out_ptr, gate_ptr).launch(
                grid=[self.grid_x, 1, 1],
                block=[self.threads, 1, 1],
                smem=self.smem,
                stream=stream,
                use_pdl=self.pdl,
            )

    @cute.kernel
    def kernel(self, a_ptr: Int64, w_ptr: Int64, out_ptr: Int64, gate_ptr: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rows: cutlass.Constexpr = self.rows
        k: cutlass.Constexpr = self.k
        inter_q: cutlass.Constexpr = self.inter_q
        ks: cutlass.Constexpr = self.ks
        kw: cutlass.Constexpr = self.kw
        nt: cutlass.Constexpr = self.nt
        cols: cutlass.Constexpr = self.cols
        threads: cutlass.Constexpr = self.threads
        k_per_warp: cutlass.Constexpr = self.k_per_warp
        n_k32: cutlass.Constexpr = self.n_k32
        n_clusters_gu: cutlass.Constexpr = self.n_clusters_gu
        has_gate: cutlass.Constexpr = self.has_gate
        o_cred: cutlass.Constexpr = self.o_cred
        row_bytes: cutlass.Constexpr = k * 2

        smem = _SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem_alloc,), stride=(1,)), byte_alignment=128
        )
        sbase = Int32(base_t.iterator.toint())

        if const_expr(ks > 1):
            _cluster_arrive_relaxed()

        cluster_id = bidx // Int32(ks)
        rank = bidx - cluster_id * Int32(ks)
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        grp = lane >> Int32(2)
        tid = lane & Int32(3)
        is_up = warp // Int32(kw)
        kw_id = warp - is_up * Int32(kw)

        k_start_bytes = Int64((rank * Int32(kw) + kw_id) * Int32(k_per_warp * 2))
        if const_expr(has_gate):
            is_gate_cluster = cluster_id == Int32(n_clusters_gu)
        else:
            is_gate_cluster = False

        # Static weights stream into registers before the PDL wait.
        b_k32 = []
        for t in cutlass.range_constexpr(nt):
            if const_expr(has_gate):
                w_row = (
                    Int32(2 * inter_q)
                    if is_gate_cluster
                    else (is_up * Int32(inter_q) + cluster_id * Int32(cols) + Int32(t * 8) + grp)
                )
            else:
                w_row = is_up * Int32(inter_q) + cluster_id * Int32(cols) + Int32(t * 8) + grp
            wb = w_ptr + Int64(w_row) * Int64(row_bytes) + k_start_bytes
            t_32 = []
            for blk in cutlass.range_constexpr(n_k32):
                t_32.append(_ld_cs_v4(wb + Int64(blk * 64) + Int64(tid * Int32(16))))
            b_k32.append(t_32)

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        r0_valid = grp < Int32(rows)
        r1_valid = (grp + Int32(8)) < Int32(rows)
        r0_safe = grp if r0_valid else Int32(0)
        r1_safe = (grp + Int32(8)) if r1_valid else Int32(0)
        a0_base = a_ptr + Int64(r0_safe) * Int64(row_bytes) + k_start_bytes
        a1_base = a_ptr + Int64(r1_safe) * Int64(row_bytes) + k_start_bytes

        c0 = [Float32(0.0) for _ in range(nt)]
        c1 = [Float32(0.0) for _ in range(nt)]
        c2 = [Float32(0.0) for _ in range(nt)]
        c3 = [Float32(0.0) for _ in range(nt)]

        for blk in cutlass.range_constexpr(n_k32):
            off = Int64(blk * 64) + Int64(tid * Int32(16))
            x0, x1, x2, x3 = _ld_ca_v4(a0_base + off)
            if const_expr(rows > 8):
                y0, y1, y2, y3 = _ld_ca_v4(a1_base + off)
            else:
                y0, y1, y2, y3 = Int32(0), Int32(0), Int32(0), Int32(0)
            for t in cutlass.range_constexpr(nt):
                w0, w1, w2, w3 = b_k32[t][blk]
                c0[t], c1[t], c2[t], c3[t] = _mma_m16n8k16_bf16_f32(
                    x0, y0, x1, y1, w0, w1, c0[t], c1[t], c2[t], c3[t]
                )
                c0[t], c1[t], c2[t], c3[t] = _mma_m16n8k16_bf16_f32(
                    x2, y2, x3, y3, w2, w3, c0[t], c1[t], c2[t], c3[t]
                )

        # Store local warp partials to SMEM wred[is_up, kw_id, r, c].
        wred_warp_base = sbase + ((is_up * Int32(kw) + kw_id) * Int32(rows * cols)) * Int32(4)
        if r0_valid:
            r0_off = wred_warp_base + (grp * Int32(cols) + tid * Int32(2)) * Int32(4)
            for t in cutlass.range_constexpr(nt):
                _sts_f32(r0_off + Int32((t * 8) * 4), c0[t])
                _sts_f32(r0_off + Int32((t * 8 + 1) * 4), c1[t])
        if const_expr(rows > 8):
            if r1_valid:
                r1_off = wred_warp_base + ((grp + Int32(8)) * Int32(cols) + tid * Int32(2)) * Int32(
                    4
                )
                for t in cutlass.range_constexpr(nt):
                    _sts_f32(r1_off + Int32((t * 8) * 4), c2[t])
                    _sts_f32(r1_off + Int32((t * 8 + 1) * 4), c3[t])

        cute.arch.sync_threads()

        if const_expr(ks == 1):
            n_out_elems: cutlass.Constexpr = rows * cols
            iters_1: cutlass.Constexpr = (n_out_elems + threads - 1) // threads
            for it in cutlass.range_constexpr(iters_1):
                idx = tidx + Int32(it * threads)
                if idx < Int32(n_out_elems):
                    r_o = idx // Int32(cols)
                    c_o = idx - r_o * Int32(cols)
                    tot_g = Float32(0.0)
                    tot_u = Float32(0.0)
                    for q in cutlass.range_constexpr(kw):
                        tot_g = tot_g + _lds_f32(
                            sbase + ((Int32(q) * Int32(rows) + r_o) * Int32(cols) + c_o) * Int32(4)
                        )
                        tot_u = tot_u + _lds_f32(
                            sbase
                            + ((Int32(kw + q) * Int32(rows) + r_o) * Int32(cols) + c_o) * Int32(4)
                        )
                    if const_expr(has_gate) and is_gate_cluster:
                        if c_o == Int32(0):
                            _st_bf16(gate_ptr + Int64(r_o) * Int64(2), tot_g)
                    else:
                        _st_bf16(
                            out_ptr
                            + (Int64(r_o) * Int64(inter_q) + Int64(cluster_id * Int32(cols) + c_o))
                            * Int64(2),
                            _silu_mul_f32(tot_g, tot_u),
                        )
        else:
            _cluster_wait()
            n_push_elems: cutlass.Constexpr = 2 * rows * cols
            iters_p: cutlass.Constexpr = (n_push_elems + threads - 1) // threads
            for it in cutlass.range_constexpr(iters_p):
                idx = tidx + Int32(it * threads)
                if idx < Int32(n_push_elems):
                    gu = idx // Int32(rows * cols)
                    rem = idx - gu * Int32(rows * cols)
                    tot = Float32(0.0)
                    for q in cutlass.range_constexpr(kw):
                        tot = tot + _lds_f32(
                            sbase
                            + ((gu * Int32(kw) + Int32(q)) * Int32(rows * cols) + rem) * Int32(4)
                        )
                    cslot = (
                        sbase
                        + Int32(o_cred)
                        + ((rank * Int32(2) + gu) * Int32(rows * cols) + rem) * Int32(4)
                    )
                    _st_dsmem_f32(_mapa_cluster(cslot, Int32(0)), tot)

            _cluster_arrive_release()
            _cluster_wait_acquire()

            if rank == Int32(0):
                n_out_elems: cutlass.Constexpr = rows * cols
                iters_o: cutlass.Constexpr = (n_out_elems + threads - 1) // threads
                for it in cutlass.range_constexpr(iters_o):
                    idx = tidx + Int32(it * threads)
                    if idx < Int32(n_out_elems):
                        r_o = idx // Int32(cols)
                        c_o = idx - r_o * Int32(cols)
                        if const_expr(has_gate) and is_gate_cluster:
                            if c_o == Int32(0):
                                tot_g = Float32(0.0)
                                for rk in cutlass.range_constexpr(ks):
                                    tot_g = tot_g + _lds_f32(
                                        sbase
                                        + Int32(o_cred)
                                        + (Int32(rk * 2) * Int32(rows * cols) + idx) * Int32(4)
                                    )
                                _st_bf16(gate_ptr + Int64(r_o) * Int64(2), tot_g)
                        else:
                            tot_g = Float32(0.0)
                            tot_u = Float32(0.0)
                            for rk in cutlass.range_constexpr(ks):
                                tot_g = tot_g + _lds_f32(
                                    sbase
                                    + Int32(o_cred)
                                    + (Int32(rk * 2) * Int32(rows * cols) + idx) * Int32(4)
                                )
                                tot_u = tot_u + _lds_f32(
                                    sbase
                                    + Int32(o_cred)
                                    + (Int32(rk * 2 + 1) * Int32(rows * cols) + idx) * Int32(4)
                                )
                            _st_bf16(
                                out_ptr
                                + (
                                    Int64(r_o) * Int64(inter_q)
                                    + Int64(cluster_id * Int32(cols) + c_o)
                                )
                                * Int64(2),
                                _silu_mul_f32(tot_g, tot_u),
                            )


class _ShardedDownMmaFp32Kernel:
    """Zero-SMEM, zero-sync 16B-vectorized `mma.sync.m16n8k16` sharded down projection with fp32
    output (and optional `sigmoid(gate_logit)` row scaling) for M=1..16, K in {80, 160}.

    - K=80 (TEP8): 2 x 16B (`v4.b32`) + 1 x 8B (`v2.b32`) loads -> 5 `mma.sync` steps total.
    - K=160 (TEP4): 5 x 16B (`v4.b32`) loads -> 10 `mma.sync` steps total.
    Static weights stream into registers before `griddepcontrol_wait()`; output writes are
    coalesced 8-byte `st.global.v2.f32` stores.
    """

    def __init__(
        self,
        *,
        rows: int,
        n: int,
        k: int,
        warps_per_cta: int,
        n8_per_warp: int,
        has_gate: bool,
        gate_is_fp32: bool,
        pdl: bool,
    ):
        assert 1 <= rows <= SHARDED_SHARED_MAX_ROWS and k in SHARDED_SHARED_INTER_QS and n % 8 == 0
        self.rows = rows
        self.n = n
        self.k = k
        self.warps_per_cta = warps_per_cta
        self.n8_per_warp = n8_per_warp
        self.outs_per_cta = warps_per_cta * n8_per_warp * 8
        self.grid_x = (n + self.outs_per_cta - 1) // self.outs_per_cta
        self.exact_div = (n % self.outs_per_cta) == 0
        self.threads = warps_per_cta * 32
        self.n_k32 = k // 32
        self.has_k16_tail = (k % 32) == 16
        self.has_gate = has_gate
        self.gate_is_fp32 = gate_is_fp32
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        gate_ptr: Int64,
        gate_row_bytes: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(a_ptr, w_ptr, out_ptr, gate_ptr, gate_row_bytes).launch(
            grid=[self.grid_x, 1, 1],
            block=[self.threads, 1, 1],
            smem=0,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        gate_ptr: Int64,
        gate_row_bytes: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        grp = lane >> Int32(2)
        tid = lane & Int32(3)

        rows: cutlass.Constexpr = self.rows
        n: cutlass.Constexpr = self.n
        k: cutlass.Constexpr = self.k
        n8_per_warp: cutlass.Constexpr = self.n8_per_warp
        outs_per_cta: cutlass.Constexpr = self.outs_per_cta
        exact_div: cutlass.Constexpr = self.exact_div
        n_k32: cutlass.Constexpr = self.n_k32
        has_k16_tail: cutlass.Constexpr = self.has_k16_tail
        has_gate: cutlass.Constexpr = self.has_gate
        gate_is_fp32: cutlass.Constexpr = self.gate_is_fp32
        row_bytes: cutlass.Constexpr = k * 2

        n_warp0 = bidx * Int32(outs_per_cta) + warp * Int32(n8_per_warp * 8)

        # Static weight streaming before PDL wait.
        b_k32 = []
        b_tail = []
        for nt in cutlass.range_constexpr(n8_per_warp):
            col = n_warp0 + Int32(nt * 8) + grp
            if const_expr(exact_div):
                col_safe = col
            else:
                col_safe = col if col < Int32(n) else Int32(0)
            wb = w_ptr + Int64(col_safe) * Int64(row_bytes)
            nt_32 = []
            for blk in cutlass.range_constexpr(n_k32):
                nt_32.append(_ld_cs_v4(wb + Int64(blk * 64) + Int64(tid * Int32(16))))
            b_k32.append(nt_32)
            if const_expr(has_k16_tail):
                b_tail.append(_ld_cs_v2(wb + Int64(n_k32 * 64) + Int64(tid * Int32(8))))

        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        r0_valid = grp < Int32(rows)
        r1_valid = (grp + Int32(8)) < Int32(rows)
        r0_safe = grp if r0_valid else Int32(0)
        r1_safe = (grp + Int32(8)) if r1_valid else Int32(0)
        a0_base = a_ptr + Int64(r0_safe) * Int64(row_bytes)
        a1_base = a_ptr + Int64(r1_safe) * Int64(row_bytes)

        c0 = [Float32(0.0) for _ in range(n8_per_warp)]
        c1 = [Float32(0.0) for _ in range(n8_per_warp)]
        c2 = [Float32(0.0) for _ in range(n8_per_warp)]
        c3 = [Float32(0.0) for _ in range(n8_per_warp)]

        for blk in cutlass.range_constexpr(n_k32):
            off = Int64(blk * 64) + Int64(tid * Int32(16))
            x0, x1, x2, x3 = _ld_ca_v4(a0_base + off)
            if const_expr(rows > 8):
                y0, y1, y2, y3 = _ld_ca_v4(a1_base + off)
            else:
                y0, y1, y2, y3 = Int32(0), Int32(0), Int32(0), Int32(0)
            for nt in cutlass.range_constexpr(n8_per_warp):
                w0, w1, w2, w3 = b_k32[nt][blk]
                c0[nt], c1[nt], c2[nt], c3[nt] = _mma_m16n8k16_bf16_f32(
                    x0, y0, x1, y1, w0, w1, c0[nt], c1[nt], c2[nt], c3[nt]
                )
                c0[nt], c1[nt], c2[nt], c3[nt] = _mma_m16n8k16_bf16_f32(
                    x2, y2, x3, y3, w2, w3, c0[nt], c1[nt], c2[nt], c3[nt]
                )

        if const_expr(has_k16_tail):
            off_t = Int64(n_k32 * 64) + Int64(tid * Int32(8))
            tx0, tx1 = _ld_ca_v2(a0_base + off_t)
            if const_expr(rows > 8):
                ty0, ty1 = _ld_ca_v2(a1_base + off_t)
            else:
                ty0, ty1 = Int32(0), Int32(0)
            for nt in cutlass.range_constexpr(n8_per_warp):
                tw0, tw1 = b_tail[nt]
                c0[nt], c1[nt], c2[nt], c3[nt] = _mma_m16n8k16_bf16_f32(
                    tx0, ty0, tx1, ty1, tw0, tw1, c0[nt], c1[nt], c2[nt], c3[nt]
                )

        if const_expr(has_gate):
            g0_addr = gate_ptr + Int64(r0_safe) * gate_row_bytes
            if const_expr(gate_is_fp32):
                g0_val = _ld_f32(g0_addr)
            else:
                g0_val = _ld_bf16_f32(g0_addr)
            sig0 = _sigmoid_f32(g0_val)
            if const_expr(rows > 8):
                g1_addr = gate_ptr + Int64(r1_safe) * gate_row_bytes
                if const_expr(gate_is_fp32):
                    g1_val = _ld_f32(g1_addr)
                else:
                    g1_val = _ld_bf16_f32(g1_addr)
                sig1 = _sigmoid_f32(g1_val)
            else:
                sig1 = Float32(1.0)
            for nt in cutlass.range_constexpr(n8_per_warp):
                c0[nt] = c0[nt] * sig0
                c1[nt] = c1[nt] * sig0
                if const_expr(rows > 8):
                    c2[nt] = c2[nt] * sig1
                    c3[nt] = c3[nt] * sig1

        if r0_valid:
            ob0 = out_ptr + (
                Int64(grp) * Int64(n) + Int64(n_warp0) + Int64(tid * Int32(2))
            ) * Int64(4)
            for nt in cutlass.range_constexpr(n8_per_warp):
                if const_expr(exact_div):
                    _st_v2_f32(ob0 + Int64(nt * 8 * 4), c0[nt], c1[nt])
                else:
                    if (n_warp0 + Int32(nt * 8)) < Int32(n):
                        _st_v2_f32(ob0 + Int64(nt * 8 * 4), c0[nt], c1[nt])
        if const_expr(rows > 8):
            if r1_valid:
                ob1 = out_ptr + (
                    Int64(grp + Int32(8)) * Int64(n) + Int64(n_warp0) + Int64(tid * Int32(2))
                ) * Int64(4)
                for nt in cutlass.range_constexpr(n8_per_warp):
                    if const_expr(exact_div):
                        _st_v2_f32(ob1 + Int64(nt * 8 * 4), c2[nt], c3[nt])
                    else:
                        if (n_warp0 + Int32(nt * 8)) < Int32(n):
                            _st_v2_f32(ob1 + Int64(nt * 8 * 4), c2[nt], c3[nt])


@functools.lru_cache(maxsize=None)
def _compiled_sharded_gate_up_silu(
    dev_idx: int, rows: int, k: int, inter_q: int, has_gate: bool, pdl: bool
):
    ks, kw, nt, maxreg = sharded_gate_up_silu_tiling(rows, inter_q)
    kern = _ShardedGateUpSiluMmaKernel(
        rows=rows, k=k, inter_q=inter_q, ks=ks, kw=kw, nt=nt, has_gate=has_gate, pdl=pdl
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            stream,
            options=f"--enable-tvm-ffi --ptxas-options -maxrregcount={maxreg}",
        )


@functools.lru_cache(maxsize=None)
def _compiled_sharded_down_fp32(
    dev_idx: int, rows: int, n: int, k: int, has_gate: bool, gate_is_fp32: bool, pdl: bool
):
    warps, n8, maxreg = sharded_down_fp32_tiling(rows, k)
    kern = _ShardedDownMmaFp32Kernel(
        rows=rows,
        n=n,
        k=k,
        warps_per_cta=warps,
        n8_per_warp=n8,
        has_gate=has_gate,
        gate_is_fp32=gate_is_fp32,
        pdl=pdl,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            stream,
            options=f"--enable-tvm-ffi --ptxas-options -maxrregcount={maxreg}",
        )


def launch_sharded_gate_up_silu(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    inter_q: int,
    return_gate_logit: bool = False,
    pdl: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch the SM103 PDL fused sharded gate_up + SiLU-and-mul (+ optional gate_logit) kernel."""
    assert mat_a.dim() == 2 and mat_b.dim() == 2
    assert mat_a.is_cuda and mat_b.is_cuda and mat_a.device == mat_b.device
    assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16
    m, k = mat_a.shape
    need_n = 2 * inter_q + (1 if return_gate_logit else 0)
    assert mat_b.shape[0] == k and mat_b.shape[1] >= need_n
    assert mat_a.is_contiguous() and mat_b.stride(0) == 1 and mat_b.stride(1) == k
    assert mat_a.data_ptr() % 16 == 0 and mat_b.data_ptr() % 16 == 0
    dev = mat_a.device
    pdl = bool(pdl and get_env_enable_pdl())
    act = torch.empty((m, inter_q), dtype=mat_a.dtype, device=dev)
    gate = torch.empty((m, 1), dtype=mat_a.dtype, device=dev) if return_gate_logit else None
    if m > 0:
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if not _is_sm103(dev_idx):
            raise RuntimeError(
                f"launch_sharded_gate_up_silu requires SM103, got "
                f"{torch.cuda.get_device_capability(dev_idx)}"
            )
        fn = _compiled_sharded_gate_up_silu(dev_idx, m, k, inter_q, bool(return_gate_logit), pdl)
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        fn(
            mat_a.data_ptr(),
            mat_b.t().data_ptr(),
            act.data_ptr(),
            gate.data_ptr() if gate is not None else 0,
            stream,
        )
    return (act, gate) if return_gate_logit else act


def launch_sharded_down_fp32(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    gate_logit: torch.Tensor | None = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Launch the SM103 PDL sharded down projection with fp32 output (+ optional sigmoid gate)."""
    assert mat_a.dim() == 2 and mat_b.dim() == 2
    assert mat_a.is_cuda and mat_b.is_cuda and mat_a.device == mat_b.device
    assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16
    m, k = mat_a.shape
    n = mat_b.shape[1]
    assert mat_b.shape[0] == k
    assert mat_a.is_contiguous() and mat_b.stride(0) == 1 and mat_b.stride(1) == k
    assert mat_a.data_ptr() % 16 == 0 and mat_b.data_ptr() % 16 == 0
    dev = mat_a.device
    pdl = bool(pdl and get_env_enable_pdl())
    out = torch.empty((m, n), dtype=torch.float32, device=dev)
    if m > 0:
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if not _is_sm103(dev_idx):
            raise RuntimeError(
                f"launch_sharded_down_fp32 requires SM103, got "
                f"{torch.cuda.get_device_capability(dev_idx)}"
            )
        has_gate = gate_logit is not None
        if has_gate:
            assert gate_logit.is_cuda and gate_logit.device == dev
            assert gate_logit.dtype in (torch.bfloat16, torch.float32), (
                f"gate_logit dtype must be bfloat16 or float32, got {gate_logit.dtype}"
            )
            assert gate_logit.shape[0] >= m
        gate_is_fp32 = bool(has_gate and gate_logit.dtype == torch.float32)
        fn = _compiled_sharded_down_fp32(dev_idx, m, n, k, has_gate, gate_is_fp32, pdl)
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        if has_gate:
            g_ptr = gate_logit.data_ptr()
            g_row_bytes = int(gate_logit.stride(0)) * int(gate_logit.element_size())
        else:
            g_ptr, g_row_bytes = 0, 0
        fn(mat_a.data_ptr(), mat_b.t().data_ptr(), out.data_ptr(), g_ptr, g_row_bytes, stream)
    return out


def precompile_sharded_shared_pdl(
    rows_list,
    inter_q: int,
    hidden: int = SHARDED_SHARED_K,
    pdl: bool = True,
    return_gate_logit: bool = True,
    down_with_gate: bool = False,
    gate_is_fp32: bool = False,
    device: torch.device | int | None = None,
) -> None:
    """Eagerly compile both sharded shared-expert PDL kernels for every row count in `rows_list`
    (called during engine build so CUDA-graph capture never misses the CuTe-DSL JIT cache)."""
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pdl_eff = bool(pdl and get_env_enable_pdl())
    for r in rows_list:
        r_int = int(r)
        if 1 <= r_int <= SHARDED_SHARED_MAX_ROWS:
            _compiled_sharded_gate_up_silu(
                dev_idx, r_int, hidden, int(inter_q), bool(return_gate_logit), pdl_eff
            )
            _compiled_sharded_down_fp32(
                dev_idx,
                r_int,
                hidden,
                int(inter_q),
                bool(down_with_gate),
                bool(gate_is_fp32),
                pdl_eff,
            )


class Bf16ShardedGateUpSiluPdl(OpWrapper):
    """Fused sharded shared-expert `silu(x @ W_gate^T) * (x @ W_up^T)` (+ optional `x @ W_logit^T`)
    in bf16 with fp32 accumulation, one SM103 PDL cluster-MMA launch per call.

    Consumes the exact column-major `gu_t = gu_q.t()` layout built by
    `modeling.py:_tep_finar_quarter_weights` (`[2560, width]` where rows `0..inter_q-1` are gate,
    `inter_q..2*inter_q-1` are up, and row `2*inter_q` is the gate-logit weight when
    `return_gate_logit=True`), for `1 <= M <= 16` and `inter_q in {80 (TEP8), 160 (TEP4)}`.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            "tep8 sharded gate_up+silu+logit M=4 (b=1), PDL on",
            dict(m=4, inter_q=80, gate=True, pdl=True),
        ),
        Cell(
            "tep8 sharded gate_up+silu+logit M=8 (b=2), PDL on",
            dict(m=8, inter_q=80, gate=True, pdl=True),
        ),
        Cell(
            "tep8 sharded gate_up+silu+logit M=12 (b=3), PDL on",
            dict(m=12, inter_q=80, gate=True, pdl=True),
        ),
        Cell(
            "tep8 sharded gate_up+silu+logit M=16 (b=4), PDL on",
            dict(m=16, inter_q=80, gate=True, pdl=True),
        ),
        Cell(
            "tep8 sharded gate_up+silu no-logit M=4, PDL off",
            dict(m=4, inter_q=80, gate=False, pdl=False),
        ),
        Cell(
            "tep4 sharded gate_up+silu+logit M=4 (b=1), PDL on",
            dict(m=4, inter_q=160, gate=True, pdl=True),
        ),
        Cell(
            "tep4 sharded gate_up+silu+logit M=8 (b=2), PDL on",
            dict(m=8, inter_q=160, gate=True, pdl=True),
        ),
        Cell(
            "tep4 sharded gate_up+silu+logit M=12 (b=3), PDL on",
            dict(m=12, inter_q=160, gate=True, pdl=True),
        ),
        Cell(
            "tep4 sharded gate_up+silu+logit M=16 (b=4), PDL on",
            dict(m=16, inter_q=160, gate=True, pdl=True),
        ),
        Cell(
            "tep4 sharded gate_up+silu no-logit M=1, PDL on",
            dict(m=1, inter_q=160, gate=False, pdl=True),
        ),
    )

    note = """
    Fuses gate_up GEMM + fp32 SiLU-and-mul (+ optional gate_logit projection) into one SM103 PDL
    cluster-MMA launch (`mma.sync.aligned.m16n8k16`, fp32 accumulation, 16B coalesced weight and
    activation loads, DSMEM split-K reduction). Eliminates the standalone `silu_and_mul_rows`
    launch and intermediate `[M, 2*inter_q]` HBM roundtrip.
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = False,
        pdl: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return launch_sharded_gate_up_silu(mat_a, mat_b, inter_q, return_gate_logit, pdl)

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = False,
        pdl: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """fp32-accumulated (TF32 off) gate_up + fp32 SiLU-and-mul, rounded once to bf16."""
        with true_fp32_matmul():
            a_f = mat_a.float()
            w_f = mat_b.float()
            gate = a_f @ w_f[:, :inter_q]
            up = a_f @ w_f[:, inter_q : 2 * inter_q]
            act = (F.silu(gate) * up).to(mat_a.dtype)
            if return_gate_logit:
                logit = (a_f @ w_f[:, 2 * inter_q : 2 * inter_q + 1]).to(mat_a.dtype)
                return act, logit
            return act

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = False,
        pdl: bool = True,
    ) -> None:
        assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
        assert mat_a.dim() == 2 and mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert 1 <= mat_a.shape[0] <= SHARDED_SHARED_MAX_ROWS, (
            f"M={mat_a.shape[0]} outside 1..{SHARDED_SHARED_MAX_ROWS}"
        )
        assert mat_a.shape[1] == SHARDED_SHARED_K, f"K={mat_a.shape[1]} != {SHARDED_SHARED_K}"
        assert mat_b.dim() == 2 and mat_b.shape[0] == mat_a.shape[1], "inner dimensions differ"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )
        assert inter_q in SHARDED_SHARED_INTER_QS, (
            f"inter_q={inter_q} not in {SHARDED_SHARED_INTER_QS}"
        )
        need_cols = 2 * inter_q + (1 if return_gate_logit else 0)
        assert mat_b.shape[1] >= need_cols, f"mat_b.shape[1]={mat_b.shape[1]} < {need_cols}"


class Bf16ShardedDownFp32Pdl(OpWrapper):
    """Sharded shared-expert down projection `[M, K] x [K, N] -> [M, N]` fp32 (with optional
    `sigmoid(gate_logit)` row scaling), one zero-SMEM SM103 PDL warp-MMA launch per call.

    Serves `K = 80` (TEP8) and `K = 160` (TEP4) at `1 <= M <= 16` with `out_dtype=torch.float32`,
    matching the fp32 partial contract of `modeling.py:_tep_finar_quarter` / `tep_finalize_allreduce`.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            "tep8 sharded down K=80 -> fp32 M=4 (b=1), PDL on",
            dict(m=4, n=2560, k=80, gate=False, pdl=True),
        ),
        Cell(
            "tep8 sharded down K=80 -> fp32 M=8 (b=2), PDL on",
            dict(m=8, n=2560, k=80, gate=False, pdl=True),
        ),
        Cell(
            "tep8 sharded down K=80 -> fp32 M=12 (b=3), PDL on",
            dict(m=12, n=2560, k=80, gate=False, pdl=True),
        ),
        Cell(
            "tep8 sharded down K=80 -> fp32 M=16 (b=4), PDL on",
            dict(m=16, n=2560, k=80, gate=False, pdl=True),
        ),
        Cell(
            "tep8 sharded down K=80 + sigmoid(gate_logit) M=4",
            dict(m=4, n=2560, k=80, gate=True, pdl=True),
        ),
        Cell(
            "tep4 sharded down K=160 -> fp32 M=4 (b=1), PDL on",
            dict(m=4, n=2560, k=160, gate=False, pdl=True),
        ),
        Cell(
            "tep4 sharded down K=160 -> fp32 M=8 (b=2), PDL on",
            dict(m=8, n=2560, k=160, gate=False, pdl=True),
        ),
        Cell(
            "tep4 sharded down K=160 -> fp32 M=12 (b=3), PDL on",
            dict(m=12, n=2560, k=160, gate=False, pdl=True),
        ),
        Cell(
            "tep4 sharded down K=160 -> fp32 M=16 (b=4), PDL on",
            dict(m=16, n=2560, k=160, gate=False, pdl=True),
        ),
        Cell(
            "tep4 sharded down K=160 + sigmoid(gate_logit) M=16",
            dict(m=16, n=2560, k=160, gate=True, pdl=True),
        ),
    )

    note = """
    Zero-SMEM, zero-sync SM103 PDL warp-MMA down projection (`mma.sync.aligned.m16n8k16`, exact
    fp32 accumulation and fp32 output). Static weights stream into registers before
    `griddepcontrol_wait()`; optional `gate_logit` (`[M, 1]` or `[M]`, bf16 or fp32, arbitrary
    row stride) multiplies each output row by `1 / (1 + ex2.approx(-g log2 e))` in fp32.
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        gate_logit: torch.Tensor | None = None,
        pdl: bool = True,
    ) -> torch.Tensor:
        return launch_sharded_down_fp32(mat_a, mat_b, gate_logit, pdl)

    def reference(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        gate_logit: torch.Tensor | None = None,
        pdl: bool = True,
    ) -> torch.Tensor:
        """fp32-accumulated (TF32 off) product in fp32, optionally scaled by sigmoid(gate_logit)."""
        with true_fp32_matmul():
            out = mat_a.float() @ mat_b.float()
            if gate_logit is not None:
                out = out * torch.sigmoid(gate_logit.float().reshape(mat_a.shape[0], 1))
            return out

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        gate_logit: torch.Tensor | None = None,
        pdl: bool = True,
    ) -> None:
        assert mat_a.dtype == torch.bfloat16 and mat_b.dtype == torch.bfloat16, "bf16 operands only"
        assert mat_a.dim() == 2 and mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert 1 <= mat_a.shape[0] <= SHARDED_SHARED_MAX_ROWS, (
            f"M={mat_a.shape[0]} outside 1..{SHARDED_SHARED_MAX_ROWS}"
        )
        assert mat_a.shape[1] in SHARDED_SHARED_INTER_QS, (
            f"K={mat_a.shape[1]} not in {SHARDED_SHARED_INTER_QS}"
        )
        assert mat_b.dim() == 2 and mat_b.shape[0] == mat_a.shape[1], "inner dimensions differ"
        assert mat_b.stride(0) == 1 and mat_b.stride(1) == mat_b.shape[0], (
            "mat_b must be dense column-major [K, N] (e.g. weight.t())"
        )
        assert mat_b.shape[1] > 0 and mat_b.shape[1] % 8 == 0, "N must be a positive multiple of 8"
        if gate_logit is not None:
            assert gate_logit.dtype in (torch.bfloat16, torch.float32), (
                "gate_logit must be bf16 or fp32"
            )
            assert gate_logit.shape in ((mat_a.shape[0],), (mat_a.shape[0], 1)), (
                f"gate_logit shape {tuple(gate_logit.shape)} incompatible with M={mat_a.shape[0]}"
            )


bf16_sharded_gate_up_silu_pdl = Bf16ShardedGateUpSiluPdl()
bf16_sharded_down_fp32_pdl = Bf16ShardedDownFp32Pdl()
