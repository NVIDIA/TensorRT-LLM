# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host side of the stream_gemm kernel: schedules, compile cache and launch."""

import functools
import os
from dataclasses import dataclass
from typing import Optional

import torch

from .kernel import CHUNK_BYTES, KC, TILE_M, TRACE_POINTS, StreamGemmKernel

SMEM_LIMIT = 232448  # bytes per CTA (opt-in maximum on SM100/SM103)
SMEM_PER_SM = 233472
SMEM_RESERVED = 1024  # per CTA
SMEM_BUDGET = SMEM_PER_SM - 2 * SMEM_RESERVED - 8 * 1024
"""Default per-CTA budget: leaves an SM room for one co-resident CTA of up to 8 KB (the PDL
predecessor's CTAs must fit beside ours, or our CTAs launch only as they exit)."""
MAX_ROWS = 48


@dataclass(frozen=True)
class Schedule:
    """Launch geometry: ``cluster_k`` CTAs per cluster along K, ``tiles_per_cta`` 128-row
    M tiles per CTA, a ``stages``-deep weight ring."""

    cluster_k: int
    tiles_per_cta: int
    stages: int
    trigger: str = "issued"
    evict_first: bool = True
    b_lsu: bool = True
    l2_prefetch: bool = True
    reduce: str = "push"
    b_ring: bool = False
    ceil_split: bool = False
    #: 128, or 64 (FA: 64-row weight tiles on the M = 64 MMA; store epilogues only, no cluster reduce).
    tile_m: int = TILE_M


def n_mma_for(rows: int) -> int:
    """MMA N for ``rows`` token rows: 8, else a multiple of 16 (CuTe DSL 4.8 fails to lower
    the odd multiples of 8 above 8, e.g. N = 24 or 40, at M = 128)."""
    return 8 if rows <= 8 else (rows + 15) // 16 * 16


@functools.lru_cache(maxsize=None)
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def smem_bytes(
    k: int,
    n_mma: int,
    cluster_k: int,
    stages: int,
    tiles_per_cta: int = 1,
    push: bool = True,
    b_ring: bool = False,
    tile_m: int = TILE_M,
) -> int:
    """Shared memory of one CTA: the weight ring, the activation slice (or, ``b_ring``, one
    activation chunk per ring stage), the push mailbox, barriers."""
    kc_max = (k // KC + cluster_k - 1) // cluster_k
    mbox = 0
    if push and cluster_k > 1:
        mbox = cluster_k * tiles_per_cta * ((n_mma + cluster_k - 1) // cluster_k) * TILE_M * 4
    b_chunks = stages if b_ring else kc_max
    return stages * tile_m * KC * 2 + b_chunks * n_mma * KC * 2 + mbox + 2048


def max_stages(
    n: int,
    k: int,
    n_mma: int,
    cluster_k: int,
    tiles_per_cta: int,
    budget: int = SMEM_BUDGET,
    push: bool = True,
    b_ring: bool = False,
    tile_m: int = TILE_M,
) -> int:
    """Deepest weight ring within ``budget`` (never deeper than this CTA's weight chunks). With
    ``push=False`` (pull reduce) the FP32 partials reuse the ring, so it must hold them."""
    kc_max = (k // KC + cluster_k - 1) // cluster_k
    best = 0
    for s in range(1, tiles_per_cta * kc_max + 1):
        if smem_bytes(k, n_mma, cluster_k, s, tiles_per_cta, push, b_ring, tile_m) <= min(
            budget, SMEM_LIMIT
        ):
            best = s
    if not push and cluster_k > 1 and best * CHUNK_BYTES < tiles_per_cta * n_mma * TILE_M * 4:
        return 0
    return best


@functools.lru_cache(maxsize=None)
def max_active_clusters(device_index: int, cluster: int, smem: int = 200 * 1024) -> int:
    """Clusters of ``cluster`` CTAs (one CTA per SM, ``smem`` bytes each) that are
    co-resident on the device (driver occupancy query on a probe kernel). Cluster placement
    is per GPC, so this is often well below ``SMs // cluster`` (GB300: 15 clusters of 7 or 8
    CTAs out of 152 SMs)."""
    if cluster == 1:
        return sm_count(device_index)
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    major, minor = torch.cuda.get_device_capability(device_index)
    src = b'extern "C" __global__ void probe(int* p) { extern __shared__ int s[]; if (p) p[0] = s[0]; }'
    _, prog = nvrtc.nvrtcCreateProgram(src, b"probe.cu", 0, [], [])
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    _, size = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * size
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    _, module = cu.cuModuleLoadData(cubin)
    _, fn = cu.cuModuleGetFunction(module, b"probe")
    cu.cuFuncSetAttribute(
        fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
    )
    cu.cuFuncSetAttribute(
        fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
    )
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = cluster * 16, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 192, 1, 1
    cfg.sharedMemBytes = smem
    attr = cu.CUlaunchAttribute()
    attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = cluster, 1, 1
    cfg.attrs = [attr]
    cfg.numAttrs = 1
    err, n = cu.cuOccupancyMaxActiveClusters(fn, cfg)
    assert err == cu.CUresult.CUDA_SUCCESS, err
    return int(n)


def default_schedule(
    n: int, k: int, rows: int, device_index: int = 0, budget: int = SMEM_BUDGET
) -> Schedule:
    """One wave: the most CTAs ``ceil(NM / T) * C`` whose clusters are all co-resident
    (``max_active_clusters``), fewest tiles per CTA on ties, deepest weight ring that fits."""
    n_mma = n_mma_for(rows)
    nm = (n + TILE_M - 1) // TILE_M
    nk = k // KC
    best = None
    for t in (1, 2, 3, 4, 6, 8):
        g = (nm + t - 1) // t
        for c in range(min(8, nk), 0, -1):
            if g > max_active_clusters(device_index, c):
                continue
            # Push reduce (a mailbox beside the ring) when it fits, else pull (partials over the
            # ring): long-K projections (o_proj, K = 16384) hold a large activation slice.
            sched = None
            s = max_stages(n, k, n_mma, c, t, budget)
            if s > 0 and (c == 1 or s * CHUNK_BYTES >= t * n_mma * TILE_M * 4):
                sched = Schedule(c, t, s)
            elif c > 1:
                s = max_stages(n, k, n_mma, c, t, budget, push=False)
                if s > 0:
                    sched = Schedule(c, t, s, reduce="pull")
            if sched is None:
                continue
            score = (g * c, -t)
            if best is None or score > best[0]:
                best = (score, sched)
            break
    assert best is not None, f"no stream_gemm schedule for N={n} K={k} rows={rows}"
    return best[1]


_COMPILED = {}


def _compiled(
    n,
    k,
    n_mma,
    sched: Schedule,
    ldy: int,
    use_pdl: bool,
    trace: bool,
    batch_n: int = 0,
    fp8_out: bool = False,
):
    key = (n, k, n_mma, sched, ldy, use_pdl, trace, batch_n, fp8_out)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    kern = StreamGemmKernel(
        n,
        k,
        n_mma,
        sched.cluster_k,
        sched.tiles_per_cta,
        sched.stages,
        ldy,
        use_pdl=use_pdl,
        trigger=sched.trigger,
        evict_first=sched.evict_first,
        trace=trace,
        b_lsu=sched.b_lsu,
        l2_prefetch=sched.l2_prefetch,
        reduce=sched.reduce,
        b_ring=sched.b_ring,
        batch_n=batch_n,
        ceil_split=sched.ceil_split,
        fp8_out=fp8_out,
        tile_m=sched.tile_m,
    )
    w_ptr = make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    x_ptr = make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = cute.compile(
        kern.run,
        w_ptr,
        x_ptr,
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(1),
        cutlass.Int32(k),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int64(0),
        stream,
    )
    _COMPILED[key] = fn
    return fn


_DUMMY = {}
_PARTIALS = {}


def _partials_workspace(device: torch.device, splits: int, rows: int, n: int) -> torch.Tensor:
    """FP32 [splits, rows, n] split partials, one buffer per device and N (calls run in stream order)."""
    key = (device.index or 0, n)
    buf = _PARTIALS.get(key)
    need = splits * rows * n
    if buf is None or buf.numel() < need:
        buf = torch.empty(max(need, 16 * MAX_ROWS * n), dtype=torch.float32, device=device)
        _PARTIALS[key] = buf
    return buf[:need].view(splits, rows, n)


@functools.lru_cache(maxsize=None)
def _reduce_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def splitk_reduce(p_ptr, y_ptr, total, ldy, n, S: tl.constexpr, BLOCK: tl.constexpr):
        """y[r, c] = bf16(((p[0] + p[1]) + p[2]) + ...): the split partials summed in split order in FP32 (cuBLAS's
        splitKreduce order), one BF16 rounding."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < total
        acc = tl.load(p_ptr + offs, mask=mask, other=0.0)
        for s in tl.static_range(1, S):
            acc = acc + tl.load(p_ptr + s * total + offs, mask=mask, other=0.0)
        r = offs // n
        c = offs - r * n
        tl.store(y_ptr + r * ldy + c, acc.to(tl.bfloat16), mask=mask)

    return splitk_reduce


def splitk_reduce(partials: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = bf16(sum over splits in order of partials [S, rows, N])``."""
    s, rows, n = partials.shape
    total = rows * n
    block = 1024
    _reduce_kernel()[((total + block - 1) // block,)](
        partials, out, total, out.stride(0), n, S=s, BLOCK=block, num_warps=4
    )
    return out


def pdl_enabled() -> bool:
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0"


def stream_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    sched: Optional[Schedule] = None,
    use_pdl: Optional[bool] = None,
    trace: Optional[torch.Tensor] = None,
    n_mma: Optional[int] = None,
) -> torch.Tensor:
    """``out[R, N] = bf16(x[R, K] @ w[N, K].T)`` (FP32 accumulation) on the current stream.

    ``x`` rows must be 16-byte aligned with unit column stride; ``w`` contiguous. ``out``
    may be a column slice of a wider buffer (row stride ``out.stride(0)``).
    """
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    rows, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and w.is_contiguous() and x.stride(1) == 1
    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
    assert 1 <= rows <= MAX_ROWS
    if n_mma is None:
        n_mma = n_mma_for(rows)
    if out is None:
        out = torch.empty(rows, n, dtype=torch.bfloat16, device=x.device)
    assert out.stride(1) == 1 and out.shape[0] >= rows
    if sched is None:
        sched = default_schedule(n, k, rows, x.device.index or 0)
    if use_pdl is None:
        use_pdl = pdl_enabled()
    fn = _compiled(n, k, n_mma, sched, out.stride(0), use_pdl, trace is not None)
    if trace is None:
        dev = x.device.index or 0
        if dev not in _DUMMY:
            _DUMMY[dev] = torch.zeros(16, dtype=torch.int64, device=x.device)
        trace = _DUMMY[dev]
    partials = None
    if sched.reduce == "partials" and sched.cluster_k > 1:
        partials = _partials_workspace(x.device, sched.cluster_k, rows, n)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int64(trace.data_ptr()),
        cutlass.Int32(rows),
        cutlass.Int32(x.stride(0)),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int64(partials.data_ptr() if partials is not None else 0),
        stream,
    )
    if partials is not None:
        splitk_reduce(partials, out)
    return out


def stream_gemm_partials(
    x: torch.Tensor, w: torch.Tensor, sched: Schedule, use_pdl: Optional[bool] = None
) -> torch.Tensor:
    """The FP32 split partials ``[S, R, N]`` of ``x[R, K] @ w[N, K].T`` under a ``reduce="partials"`` schedule
    (``S = sched.cluster_k``), not reduced: the caller sums them in split order and rounds once (``splitk_reduce`` or
    a consumer kernel). The workspace is shared per device and N, so they must be consumed before the next call of
    the same N on the stream."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    rows, k = x.shape
    n = w.shape[0]
    assert sched.reduce == "partials" and sched.cluster_k > 1
    assert w.shape[1] == k and w.is_contiguous() and x.stride(1) == 1
    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
    assert 1 <= rows <= MAX_ROWS
    if use_pdl is None:
        use_pdl = pdl_enabled()
    # ldy = N: the compiled kernel stream_gemm runs for a [R, N] output with this schedule (y is not written).
    fn = _compiled(n, k, n_mma_for(rows), sched, n, use_pdl, False)
    dev = x.device.index or 0
    if dev not in _DUMMY:
        _DUMMY[dev] = torch.zeros(16, dtype=torch.int64, device=x.device)
    partials = _partials_workspace(x.device, sched.cluster_k, rows, n)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(0),
        cutlass.Int64(_DUMMY[dev].data_ptr()),
        cutlass.Int32(rows),
        cutlass.Int32(x.stride(0)),
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int64(partials.data_ptr()),
        stream,
    )
    return partials


def stream_bmm(
    x: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    sched: Schedule,
    use_pdl: Optional[bool] = None,
    out_fp8: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched ``out[b, r, :] = bf16(x[b, r, :] @ w[b].T)`` (FP32 accumulation) for ``w`` [B, N, K]
    contiguous, ``x`` [B, R, K] and ``out`` [B, R, N] strided views with unit inner stride (the MLA
    head-major views of token-major buffers: row stride and head stride are free).

    ``out_fp8`` (optional, one byte per element, the same strides as ``out``): also receives e4m3(out) with a unit
    scale, i.e. the FP8 copy the MLA RoPE kernel's q_nope rows (``quantCopy``) would make of ``out``."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    b, rows, k = x.shape
    n = w.shape[1]
    assert w.shape == (b, n, k) and w.is_contiguous() and x.stride(2) == 1 and out.stride(2) == 1
    assert out.shape == (b, rows, n) and x.dtype == w.dtype == out.dtype == torch.bfloat16
    assert 1 <= rows <= MAX_ROWS
    if use_pdl is None:
        use_pdl = pdl_enabled()
    n_mma = n_mma_for(rows)
    if out_fp8 is not None:
        assert (
            out_fp8.shape == out.shape
            and out_fp8.element_size() == 1
            and out_fp8.stride() == out.stride()
        )
        assert sched.cluster_k == 1
    fn = _compiled(
        b * n,
        k,
        n_mma,
        sched,
        out.stride(1),
        use_pdl,
        False,
        batch_n=n,
        fp8_out=out_fp8 is not None,
    )
    dev = x.device.index or 0
    if dev not in _DUMMY:
        _DUMMY[dev] = torch.zeros(16, dtype=torch.int64, device=x.device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int64(_DUMMY[dev].data_ptr()),
        cutlass.Int32(rows),
        cutlass.Int32(x.stride(1)),
        cutlass.Int32(x.stride(0)),
        cutlass.Int32(out.stride(0)),
        cutlass.Int64(out_fp8.data_ptr() if out_fp8 is not None else 0),
        stream,
    )
    return out


__all__ = [
    "MAX_ROWS",
    "Schedule",
    "TRACE_POINTS",
    "default_schedule",
    "n_mma_for",
    "stream_gemm",
    "stream_gemm_partials",
]
