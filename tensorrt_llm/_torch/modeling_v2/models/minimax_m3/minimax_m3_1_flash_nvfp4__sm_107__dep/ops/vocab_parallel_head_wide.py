# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A vocab-parallel LM head over ``G`` ranks of a multi-node NVLink domain (``G`` = 8 / 16 / 32: 2 / 4 / 8 nodes of
4 ranks), bit for bit the replicated head ``lm_head(x)``.

:mod:`vocab_parallel_head` splits the BF16 head [V, K] over the 4 ranks of a node. At 7-35 drafter rows a rank its
shard GEMM [4 m, K] x [V / 4, K]^T streams 615 MB for few rows, so it runs at the HBM bound; over ``G`` ranks each rank
streams ``V / G`` of the vocabulary for ``G`` x its rows (the same FLOPs a rank). Inside a captured, rank-uniform decode
CUDA graph each rank

  1. pushes its m rows into slot ``me`` of every group peer's row buffer (one CUDA C++ launch, NVLink stores across
     nodes),
  2. barrier (every peer's rows have landed),
  3. multiplies the G x m rows by its contiguous vocab shard ``W[me*V/G:(me+1)*V/G]`` with cuBLAS into a local staging
     buffer (BF16; per output element the same K chain as the replicated GEMM, checked per row count at set-up),
  4. pushes row block ``b`` of the staging buffer (peer ``b``'s rows, this rank's columns) into peer ``b``'s output slot
     at column ``me*V/G`` (one launch), then
  5. barrier (every shard has landed): the result is this rank's BF16 [m, V] logits in the layout of ``lm_head(x)``, a
     plain tensor on its own output slot (offset 0), valid until the next call.

Ordering is the push form of :mod:`vocab_parallel_head`: a peer's next push into my row buffer comes after the second
barrier (my GEMM has read it), and a peer's next push into my output slot comes after the next first barrier, which I
reach only after every earlier use of the slot on my stream; one output slot serves one head call a graph.

Memory: one fabric-handle allocation a rank (``cuMemCreate`` with ``CU_MEM_HANDLE_TYPE_FABRIC``; row buffer, output slot
and barrier flags), exported, all-gathered over the group and mapped by every member, so a peer's buffer is a plain
pointer across nodes. The barrier is a CUDA C++ kernel: each rank stores the call's epoch into its slot of every
peer's flag pad (release, system scope) and waits until every peer's slot of its own pad reached it (acquire); a wait
beyond ``timeout_s`` traps instead of hanging. Kernels are CUDA C++ compiled at run time with NVRTC (no headers) and
launched with the driver API on the current torch stream.

The set-up (:func:`setup`) is a collective of every rank of the default torch.distributed group, run once outside
capture: groups of ``G`` consecutive ranks, each spanning whole nodes of 4 ranks; per row count, the rank's own shard
GEMM must equal the head element for element on random and adversarial rows (all-reduced: a row count is served only
where every rank matched); an eager self-test of the whole collective path on the real weight. Any rank's decline
(no fabric handles, layout, shapes) declines every rank, and the caller keeps the node-local head.
"""

from __future__ import annotations

import ctypes
import socket
import threading
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

from . import m31_bf16_cublaslt as _bf16
from .vocab_parallel_head import _SF_VEC, CHECK_PATTERNS, _adversarial, _sf_bytes

NODE_RANKS = 4
GROUPS = (8, 16, 32)
_THREADS = 256
_VPT = 4

_SRC = r"""
#define VPW_COPY(NAME, U)                                                                                              \
extern "C" __global__ void __launch_bounds__(256) NAME##_push(const U* __restrict__ x,                                 \
    const unsigned long long* __restrict__ dst, long long n, long long off)                                          \
{                                                                                                                      \
    U* d = reinterpret_cast<U*>(dst[blockIdx.y]) + off;                                                               \
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;                                       \
         i += (long long) gridDim.x * blockDim.x)                                                                      \
        d[i] = __ldg(x + i);                                                                                           \
}                                                                                                                      \
extern "C" __global__ void __launch_bounds__(256) NAME##_pushout(const U* __restrict__ st,                             \
    const unsigned long long* __restrict__ dst, int m, long long col, int width, int st_stride, long long out_stride)  \
{                                                                                                                      \
    long long const r = blockIdx.z;                                                                                    \
    const U* src = st + ((long long) blockIdx.y * m + r) * st_stride;                                                  \
    U* d = reinterpret_cast<U*>(dst[blockIdx.y]) + r * out_stride + col;                                              \
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x)                        \
        d[c] = src[c];                                                                                                 \
}
VPW_COPY(m31_vpw16, uint4)
VPW_COPY(m31_vpw8, uint2)

// Pre-quantized push (MXFP8 verify copy): this rank's E4M3 codes [m, K] and linear UE8M0 scales [m, cols] into peer
// blockIdx.y's code rows at offset off16 (16-byte units) and its scale buffer in the 128 x 4 swizzled layout the MXFP8
// GEMM reads, at group rows row0 .. row0 + m - 1 (ktiles = cols / 4 rounded up).
extern "C" __global__ void __launch_bounds__(256) m31_vpw_qpush(const uint4* __restrict__ q,
    const unsigned char* __restrict__ sf, const unsigned long long* __restrict__ dq,
    const unsigned long long* __restrict__ dsf, long long n16, long long off16, int row0, int cols, int ktiles,
    long long nsf)
{
    uint4* d = reinterpret_cast<uint4*>(dq[blockIdx.y]);
    unsigned char* f = reinterpret_cast<unsigned char*>(dsf[blockIdx.y]);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n16 + nsf;
         i += (long long) gridDim.x * blockDim.x)
    {
        if (i < n16)
        {
            d[off16 + i] = __ldg(q + i);
        }
        else
        {
            long long const j = i - n16;
            int const r = row0 + (int) (j / cols);
            int const c = (int) (j % cols);
            long long const o = (long long) (r / 128) * ktiles * 512 + (long long) (c / 4) * 512 + (r % 32) * 16
                + ((r % 128) / 32) * 4 + (c % 4);
            f[o] = __ldg(sf + j);
        }
    }
}

// Group barrier: thread t stores this call's epoch into slot `me` of peer t's flag pad (release, system scope), then
// waits until slot t of this rank's own pad reached the epoch (acquire). Epochs only grow (one device counter a rank;
// every rank of the group makes the same calls), so a fast peer's later epoch also releases the wait. A wait beyond
// timeout_ns traps.
extern "C" __global__ void __launch_bounds__(32) m31_vpw_barrier(const unsigned long long* __restrict__ pads,
    unsigned int* __restrict__ epoch, int me, int g, unsigned long long timeout_ns)
{
    __shared__ unsigned int e;
    if (threadIdx.x == 0)
    {
        e = *epoch + 1u;
        *epoch = e;
    }
    __syncthreads();
    int const t = threadIdx.x;
    if (t < g)
    {
        __threadfence_system();
        unsigned int* p = reinterpret_cast<unsigned int*>(pads[t]) + me;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(e) : "memory");
        unsigned int* q = reinterpret_cast<unsigned int*>(pads[me]) + t;
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (true)
        {
            unsigned int v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(q) : "memory");
            if ((int) (v - e) >= 0)
                break;
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > timeout_ns)
                asm volatile("trap;");
        }
    }
    __syncthreads();
}
"""
_KERNELS = (
    "m31_vpw16_push",
    "m31_vpw16_pushout",
    "m31_vpw8_push",
    "m31_vpw8_pushout",
    "m31_vpw_barrier",
    "m31_vpw_qpush",
)

_LOCK = threading.Lock()
_MODULES: Dict[int, Dict[str, object]] = {}
_FAILED: Dict[int, str] = {}


def _ck(res, what: str):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"vocab_parallel_head_wide: {what} failed: {err}")
    if isinstance(res, tuple):
        return res[1] if len(res) == 2 else res[1:]
    return None


def _compile(device: int) -> Dict[str, object]:
    from cuda.bindings import driver as d
    from cuda.bindings import nvrtc

    torch.cuda.set_device(device)
    torch.zeros(1, device=f"cuda:{device}")  # torch's primary context current on this thread
    dev = _ck(d.cuDeviceGet(device), "cuDeviceGet")
    attr = d.CUdevice_attribute
    major = _ck(
        d.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cc"
    )
    minor = _ck(
        d.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cc"
    )
    prog = _ck(nvrtc.nvrtcCreateProgram(_SRC.encode(), b"m31_vp_head_wide.cu", 0, [], []), "create")
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17"]
    if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
        n = nvrtc.nvrtcGetProgramLogSize(prog)[1]
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(
            f"vocab_parallel_head_wide: compile failed: {log.decode(errors='replace')}"
        )
    n = _ck(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * n
    _ck(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    nvrtc.nvrtcDestroyProgram(prog)
    mod = _ck(d.cuModuleLoadData(cubin), "cuModuleLoadData")
    out: Dict[str, object] = {"module": mod}
    for name in _KERNELS:
        out[name] = _ck(d.cuModuleGetFunction(mod, name.encode()), "cuModuleGetFunction")
    return out


def kernels(device: int) -> Optional[Dict[str, object]]:
    """The loaded kernels on ``device`` (compiled on first use), or None when they cannot be built here."""
    got = _MODULES.get(device)
    if got is not None:
        return got
    with _LOCK:
        if device in _MODULES:
            return _MODULES[device]
        if device in _FAILED:
            return None
        try:
            _MODULES[device] = _compile(device)
        except Exception as e:  # noqa: BLE001 - the node-local head keeps serving; the set-up text names it
            _FAILED[device] = f"{type(e).__name__}: {e}"
            return None
    return _MODULES[device]


def _launch(fn, grid: Tuple[int, int, int], threads: int, args, device) -> None:
    from cuda.bindings import driver as d

    stream = d.CUstream(torch.cuda.current_stream(device).cuda_stream)
    vals = tuple(a for a, _ in args)
    types = tuple(t for _, t in args)
    _ck(
        d.cuLaunchKernel(fn, grid[0], grid[1], grid[2], threads, 1, 1, 0, stream, (vals, types), 0),
        "launch",
    )


def _p(v) -> Tuple[object, object]:
    return ctypes.c_void_p(v.data_ptr() if isinstance(v, torch.Tensor) else int(v)), ctypes.c_void_p


def _ll(v) -> Tuple[object, object]:
    return ctypes.c_longlong(int(v)), ctypes.c_longlong


def _i(v) -> Tuple[object, object]:
    return ctypes.c_int(int(v)), ctypes.c_int


class _CudaArray:
    """A raw device range as ``__cuda_array_interface__`` (bytes), for a torch view of a mapped fabric range."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "strides": None,
        }


def _view(ptr: int, nbytes: int, dtype: torch.dtype, shape, device) -> torch.Tensor:
    return torch.as_tensor(_CudaArray(ptr, nbytes), device=device).view(dtype).view(shape)


class _Fabric:
    """One fabric-handle allocation of this rank, mapped by (and mapping) every member of the group."""

    def __init__(self) -> None:
        self.size = 0
        self.va = 0
        self.ptrs: List[int] = []
        self.handles: List[object] = []

    def prop(self, device: int):
        from cuda.bindings import driver as d

        prop = d.CUmemAllocationProp()
        prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        loc = d.CUmemLocation()
        loc.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        loc.id = device
        prop.location = loc
        return prop

    def create(self, nbytes: int, device: int):
        """Allocate and export (rank-local; returns the exported handle data, raises on failure)."""
        from cuda.bindings import driver as d

        prop = self.prop(device)
        gran = _ck(
            d.cuMemGetAllocationGranularity(
                prop, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
            ),
            "granularity",
        )
        self.gran = int(gran)
        self.size = -(-int(nbytes) // self.gran) * self.gran
        self.local = _ck(d.cuMemCreate(self.size, prop, 0), "cuMemCreate")
        exported = _ck(
            d.cuMemExportToShareableHandle(self.local, prop.requestedHandleTypes, 0), "export"
        )
        return exported.data

    def map(self, handles_data: Sequence[object], me: int, device: int) -> None:
        from cuda.bindings import driver as d

        prop = self.prop(device)
        g = len(handles_data)
        self.va = int(_ck(d.cuMemAddressReserve(self.size * g, self.gran, 0, 0), "reserve"))
        desc = d.CUmemAccessDesc()
        desc.location = prop.location
        desc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        for j, data in enumerate(handles_data):
            h = (
                self.local
                if j == me
                else _ck(
                    d.cuMemImportFromShareableHandle(data, prop.requestedHandleTypes), "import"
                )
            )
            p = self.va + j * self.size
            _ck(d.cuMemMap(p, self.size, 0, h, 0), "cuMemMap")
            _ck(d.cuMemSetAccess(p, self.size, [desc], 1), "cuMemSetAccess")
            self.handles.append(h)
            self.ptrs.append(p)


# MV2-EXCEPTION(op): built by :func:`setup` in collective stages (fabric mapping, shard GEMM pins, the MXFP8 copy),
# each agreed across the group, so it is filled in place; nothing writes it after :func:`setup` returns, and the op
# below reads it only.
class WideVocabParallelHead:
    """The set-up state of one group (see the module docstring). Build it with :func:`setup`."""

    def __init__(self) -> None:
        self.rank = self.me = self.g = self.v = self.k = self.vs = self.vs_pad = self.max_rows = 0
        self.unit = 16
        self.group: List[int] = []
        self.hosts: List[str] = []
        self.ok: List[bool] = []
        self.weight_ptr = 0
        self.setup_s = 0.0
        self.local_misses: List[int] = []
        self.selftest_rows: List[int] = []
        # Pinned shard GEMM configurations by group row count (kept where bit for bit torch's shard GEMM).
        self.bf16_cfg: Dict[int, List[int]] = {}
        # MXFP8 verify copy (``setup(mx_ref=...)``): the shard's MXFP8 form, the cuBLASLt configuration by group row
        # count, and the row counts whose pre-quantized MXFP8 path is bit for bit the node-local verify path.
        self.w8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.mx_cfg: Dict[int, List[int]] = {}
        self.mx_ok: List[bool] = []
        self.mx_misses: List[int] = []

    def serves(self, weight: torch.Tensor) -> bool:
        return isinstance(weight, torch.Tensor) and weight.data_ptr() == self.weight_ptr

    def takes(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows and self.ok[rows]

    def takes_mxfp8(self, rows: int) -> bool:
        return self.w8 is not None and 0 < rows <= self.max_rows and self.mx_ok[rows]

    def _push(self, x: torch.Tensor, m: int) -> None:
        n = m * self.k * 2 // self.unit
        gx = min(max(1, -(-n // (_THREADS * _VPT))), 4096)
        _launch(
            self.kern[self.pfx + "_push"],
            (gx, self.g, 1),
            _THREADS,
            [_p(x), _p(self.d_xs), _ll(n), _ll(self.me * n)],
            x.device,
        )

    def _barrier(self, device) -> None:
        _launch(
            self.kern["m31_vpw_barrier"],
            (1, 1, 1),
            32,
            [_p(self.d_pad), _p(self.epoch), _i(self.me), _i(self.g), _ll(self.timeout_ns)],
            device,
        )

    def _gemm(self, m: int, out: Optional[torch.Tensor] = None, pinned: bool = True) -> None:
        """The BF16 shard GEMM of the first G x m group rows into ``out`` (default the staging rows): the pinned
        cuBLASLt configuration of that row count where set-up kept one, else torch's."""
        gm = self.g * m
        out = self.st[:gm] if out is None else out
        cfg = self.bf16_cfg.get(gm) if pinned else None
        if cfg is None or not _bf16.matmul_nt(self.xs[:gm], self.ws, out, cfg):
            torch.mm(self.xs[:gm], self.ws.t(), out=out)

    def _pushout(self, m: int, device) -> None:
        width = self.vs * 2 // self.unit
        gx = max(1, -(-width // (_THREADS * _VPT)))
        _launch(
            self.kern[self.pfx + "_pushout"],
            (gx, self.g, m),
            _THREADS,
            [
                _p(self.st),
                _p(self.d_os),
                _i(m),
                _ll(self.me * width),
                _i(width),
                _i(self.vs_pad * 2 // self.unit),
                _ll(self.v * 2 // self.unit),
            ],
            device,
        )

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """The head's BF16 logits [m, V] of this rank's rows ``x`` [m, K]: a collective of the group, valid until the
        next call (every rank of the group calls it with the same row count in the same order)."""
        m = int(x.shape[0])
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        dev = x.device
        self._push(x, m)
        self._barrier(dev)
        self._gemm(m)
        self._pushout(m, dev)
        self._barrier(dev)
        # A plain tensor on the slot's storage at offset 0, not a view (as the node-local push form returns).
        return torch.empty(0, dtype=torch.bfloat16, device=dev).set_(
            self.os.untyped_storage(), 0, (m, self.v), (self.v, 1)
        )

    def _qpush(self, x: torch.Tensor, m: int) -> None:
        """Quantize this rank's rows to MXFP8 (row-local blocks: the codes and scales the node-local verify path's
        quantize gives them) and push codes + scales into group rows ``me * m ..`` of every peer."""
        q8, sf = torch.ops.trtllm.mxfp8_quantize(x, False)
        cols = self.k // _SF_VEC
        n16 = m * self.k // 16
        nsf = m * cols
        gx = min(max(1, -(-(n16 + nsf) // (_THREADS * _VPT))), 4096)
        _launch(
            self.kern["m31_vpw_qpush"],
            (gx, self.g, 1),
            _THREADS,
            [
                _p(q8),
                _p(sf),
                _p(self.d_q8),
                _p(self.d_sf),
                _ll(n16),
                _ll(self.me * n16),
                _i(self.me * m),
                _i(cols),
                _i(-(-cols // 4)),
                _ll(nsf),
            ],
            x.device,
        )

    def _mx_gemm(self, m: int) -> None:
        gm = self.g * m
        family_ops().minimax_m31_mxfp8_cublaslt_gemm_out(
            self.q8s[:gm],
            self.sfs[: _sf_bytes(gm, self.k)],
            self.w8[0],
            self.w8[1],
            self.mx_cfg[gm],
            self.st[:gm],
        )

    def run_mxfp8(
        self, x: torch.Tensor, after_gemm: Optional[Callable[[], None]] = None
    ) -> torch.Tensor:
        """The verify head's logits [m, V] of this rank's rows by the MXFP8 verify copy (where ``takes_mxfp8(m)``):
        bit for bit the node-local verify path (checked per row count at set-up). A collective of the group, on the
        same output slot as :meth:`run`. ``after_gemm`` is called once the shard GEMM is enqueued, before the logits
        exchange."""
        m = int(x.shape[0])
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        dev = x.device
        self._qpush(x, m)
        self._barrier(dev)
        self._mx_gemm(m)
        if after_gemm is not None:
            after_gemm()
        self._pushout(m, dev)
        self._barrier(dev)
        return torch.empty(0, dtype=torch.bfloat16, device=dev).set_(
            self.os.untyped_storage(), 0, (m, self.v), (self.v, 1)
        )


def local_decline_reason(weight, group: int) -> Optional[str]:
    """Why this rank cannot take part (rank-local facts; agreed across ranks by :func:`setup`), or None."""
    if group not in GROUPS:
        return f"group {group} (one of {GROUPS} needed)"
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not weight.is_cuda:
        return "no 2-D CUDA head weight"
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return f"head weight {weight.dtype} contiguous {weight.is_contiguous()} (a contiguous BF16 weight needed)"
    v, k = (int(s) for s in weight.shape)
    if v % group or (v // group) % 4 or k % 8:
        return f"head [{v}, {k}] (vocab shards of a multiple of 4 columns, hidden a multiple of 8 needed)"
    if weight.data_ptr() % 256:
        return "head weight not 256-byte aligned"
    return None


@torch.no_grad()
def setup(
    weight: torch.Tensor,
    reference: Callable[[torch.Tensor], torch.Tensor],
    max_rows: int,
    group: int = 16,
    timeout_s: float = 600.0,
    selftest_rows: Sequence[int] = (1, 7, 14, 21, 28, 35, 49, 64),
    host_key: Optional[str] = None,
    bf16_cfg: Optional[Mapping[int, Sequence[int]]] = None,
    mx_ref=None,
) -> Tuple[Optional[WideVocabParallelHead], str]:
    """Collective set-up over the default torch.distributed group (every rank calls it once, outside capture).

    ``reference(x)`` is the replicated head the path must equal bit for bit (the head module itself). Returns (state,
    log text); state is None on every rank when any rank declines (the text names why). ``bf16_cfg``: pinned shard
    GEMM configurations by group row count (G x rows), each kept only where every rank found it bit for bit torch's
    shard GEMM (so a pin changes no value). ``mx_ref``: the node-local head's set-up state (``ops/vocab_parallel_head``)
    with its MXFP8 verify copy; also builds this group's MXFP8 verify copy and pre-quantized push, serving the row
    counts whose verify logits are bit for bit ``mx_ref``'s on every rank (:func:`_setup_mxfp8`)."""
    import torch.distributed as dist

    start = time.time()
    if isinstance(weight, torch.Tensor):
        weight = weight.detach()
    if not (dist.is_available() and dist.is_initialized()):
        return None, "torch.distributed is not initialized"
    rank, world = dist.get_rank(), dist.get_world_size()
    device = (
        weight.device
        if isinstance(weight, torch.Tensor) and weight.is_cuda
        else torch.device("cuda", torch.cuda.current_device())
    )
    reason = local_decline_reason(weight, group)
    if reason is None and kernels(device.index) is None:
        reason = f"kernels not built ({_FAILED.get(device.index)})"
    host = host_key if host_key is not None else socket.gethostname()
    shape = tuple(int(s) for s in weight.shape) if reason is None else (0, 0)
    infos: List[object] = [None] * world
    dist.all_gather_object(infos, (host, reason, shape))
    why = None
    bad = [i for i, info in enumerate(infos) if info[1] is not None]
    if bad:
        why = f"ranks {bad[:8]} declined ({infos[bad[0]][1]})"
    elif any(info[2] != infos[0][2] for info in infos):
        why = "head shapes differ across ranks"
    elif world % group:
        why = f"world {world} not a multiple of the group {group}"
    else:
        hosts = [info[0] for info in infos]
        for i in range(0, world, NODE_RANKS):
            if len(set(hosts[i : i + NODE_RANKS])) != 1 or hosts.count(hosts[i]) != NODE_RANKS:
                why = f"ranks are not node-major groups of {NODE_RANKS} (ranks {i}..{i + NODE_RANKS - 1})"
                break
    if why is not None:
        return None, why
    mine = mypg = None
    for i in range(0, world, group):  # a WORLD collective, the same order on every rank
        ranks = list(range(i, i + group))
        pg = dist.new_group(ranks=ranks)
        if rank in ranks:
            mine, mypg = ranks, pg
    s = WideVocabParallelHead()
    v, k = shape
    s.rank, s.group, s.me, s.g, s.v, s.k = rank, mine, mine.index(rank), group, v, k
    s.hosts = sorted({infos[r][0] for r in mine})
    s.vs = v // group
    s.unit = 16 if (s.vs * 2) % 16 == 0 else 8
    s.vs_pad = -(-s.vs // 8) * 8
    s.pfx = "m31_vpw16" if s.unit == 16 else "m31_vpw8"
    s.max_rows, s.kern = int(max_rows), kernels(device.index)
    s.timeout_ns = int(timeout_s * 1e9)
    s.weight_ptr = weight.data_ptr()
    s.ws = weight[s.me * s.vs : (s.me + 1) * s.vs]
    if (
        s.vs_pad != s.vs
    ):  # 16-byte staging rows for the GEMM; the pushout copies the vs real columns
        pad = torch.zeros((s.vs_pad, k), dtype=torch.bfloat16, device=device)
        pad[: s.vs].copy_(s.ws)
        s.ws = pad
    # Fabric memory: rows [G*max_rows, K] | output slot [max_rows, V] | flag pad (4 KiB).
    xs_b = group * s.max_rows * k * 2
    off_os = -(-xs_b // (2 << 20)) * (2 << 20)
    os_b = s.max_rows * v * 2
    off_pad = -(-(off_os + os_b) // 4096) * 4096
    want_mx = mx_ref is not None and getattr(mx_ref, "w8", None) is not None
    q8_b = group * s.max_rows * k if want_mx else 0
    sf_b = _sf_bytes(group * s.max_rows, k) if want_mx else 0
    off_q8 = off_pad
    off_sf = -(-(off_q8 + q8_b) // 4096) * 4096
    off_pad = -(-(off_sf + sf_b) // 4096) * 4096
    fab = _Fabric()
    data, err = None, None
    try:
        data = fab.create(off_pad + 4096, device.index)
    except Exception as e:  # noqa: BLE001 - agreed below; every rank declines together
        err = f"{type(e).__name__}: {e}"
    handles_data: List[object] = [None] * group
    dist.all_gather_object(handles_data, (data, err), group=mypg)
    errs = [None] * world
    dist.all_gather_object(errs, err)
    failed = [i for i, e in enumerate(errs) if e is not None]
    if failed:
        return None, f"fabric memory declined on ranks {failed[:8]} ({errs[failed[0]]})"
    fab.map([d_[0] for d_ in handles_data], s.me, device.index)
    s.fabric = fab
    base = fab.ptrs[s.me]
    s.xs = _view(base, xs_b, torch.bfloat16, (group * s.max_rows, k), device)
    s.os = _view(base + off_os, os_b, torch.bfloat16, (s.max_rows, v), device)
    s.pad = _view(base + off_pad, 4096, torch.int32, (1024,), device)
    if want_mx:
        s.q8s = _view(base + off_q8, q8_b, torch.float8_e4m3fn, (group * s.max_rows, k), device)
        s.sfs = _view(base + off_sf, sf_b, torch.uint8, (sf_b,), device)
        s.q8s.view(torch.uint8).zero_()
        s.sfs.zero_()
        s.d_q8 = torch.tensor([p + off_q8 for p in fab.ptrs], dtype=torch.int64, device=device)
        s.d_sf = torch.tensor([p + off_sf for p in fab.ptrs], dtype=torch.int64, device=device)
    s.xs.zero_()
    s.os.zero_()
    s.pad.zero_()
    s.d_xs = torch.tensor(fab.ptrs, dtype=torch.int64, device=device)
    s.d_os = torch.tensor([p + off_os for p in fab.ptrs], dtype=torch.int64, device=device)
    s.d_pad = torch.tensor([p + off_pad for p in fab.ptrs], dtype=torch.int64, device=device)
    s.epoch = torch.zeros(4, dtype=torch.int32, device=device)
    s.st = torch.empty((group * s.max_rows, s.vs_pad), dtype=torch.bfloat16, device=device)
    torch.cuda.synchronize(device)
    dist.barrier()
    # (a) per row count: this rank's shard GEMM on the path's own buffers equals the head element for element for
    # every row block, on random and adversarial rows (each shard is checked on the rank that owns it).
    gen = torch.Generator(device=device)
    gen.manual_seed(20261120 + rank)
    ok = torch.zeros(s.max_rows + 1, dtype=torch.int32, device=device)
    for m in range(s.max_rows, 0, -1):
        good = True
        for p in CHECK_PATTERNS:
            x = _adversarial(p, group * m, k, gen, device)
            s.xs[: group * m].copy_(x)
            s._gemm(m)
            for b in range(group):
                want = reference(x[b * m : (b + 1) * m])[:, s.me * s.vs : (s.me + 1) * s.vs]
                got = s.st[b * m : (b + 1) * m, : s.vs]
                if not torch.equal(got.view(torch.int16), want.contiguous().view(torch.int16)):
                    good = False
                    break
            if not good:
                break
        ok[m] = int(good)
        if not good:
            s.local_misses.append(m)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.ok = [bool(v_) for v_ in ok.tolist()]
    pin_text = _setup_pins(s, bf16_cfg or {}, dist, gen)
    # (b) eager self-test of the collective path on the real weight, every rank with the same rows in lockstep.
    mism = torch.zeros(1, dtype=torch.int64, device=device)
    for m in selftest_rows:
        if not s.takes(m):
            continue
        for p in CHECK_PATTERNS:
            x = _adversarial(p, m, k, gen, device)
            want = reference(x).view(torch.int16)
            out = s.run(x)
            mism += (out.view(torch.int16) != want).sum()
        s.selftest_rows.append(m)
    dist.all_reduce(mism, op=dist.ReduceOp.SUM)
    nmism = int(mism.item())
    if nmism:
        s.ok = [False] * (s.max_rows + 1)
    nok = sum(s.ok[1:])
    mx_text = _setup_mxfp8(s, mx_ref, dist, gen) if want_mx and nok else ""
    torch.cuda.synchronize(device)
    s.setup_s = time.time() - start
    mib = (s.xs.numel() + s.os.numel() + s.st.numel()) * 2 / 2**20
    text = (
        f"group of {group} ranks {mine[0]}..{mine[-1]} on {len(s.hosts)} nodes, index {s.me}, vocab shard "
        f"[{s.me * s.vs}, {(s.me + 1) * s.vs}) of {v}; fabric rows [{group * s.max_rows}, {k}] + output slot "
        f"[{s.max_rows}, {v}] + staging [{group * s.max_rows}, {s.vs_pad}] BF16 = {mib:.1f} MiB; row counts bitwise "
        f"vs the head {nok}/{s.max_rows} (all-reduced; local misses {sorted(s.local_misses)[:8]}); eager self-test "
        f"rows {s.selftest_rows}: {nmism} mismatched logits; set-up {s.setup_s:.1f} s{pin_text}{mx_text}"
    )
    return (s if nok else None), text


def _setup_pins(s: WideVocabParallelHead, cfg: Mapping[int, Sequence[int]], dist, gen) -> str:
    """Keep each pin (group rows -> configuration) whose row count the path serves and that is bit for bit torch's
    shard GEMM on every rank (random and adversarial rows; a collective, every rank calls it with the same ``cfg``)."""
    pins = []
    for gm, c in sorted(cfg.items()):
        gm = int(gm)
        if gm % s.g == 0 and s.takes(gm // s.g):
            pins.append((gm, [int(v) for v in c]))
    if not pins:
        return ""
    good = torch.ones(len(pins), dtype=torch.int32, device=s.ws.device)
    scratch = torch.empty_like(s.st)
    for i, (gm, c) in enumerate(pins):
        for p in CHECK_PATTERNS:
            s.xs[:gm].copy_(_adversarial(p, gm, s.k, gen, s.ws.device))
            try:
                ran = _bf16.matmul_nt(s.xs[:gm], s.ws, scratch[:gm], c)
            except (RuntimeError, ValueError):
                ran = False
            if not ran:
                good[i] = 0
                break
            s._gemm(gm // s.g, s.st[:gm], pinned=False)
            if not torch.equal(scratch[:gm].view(torch.int16), s.st[:gm].view(torch.int16)):
                good[i] = 0
                break
    dist.all_reduce(good, op=dist.ReduceOp.MIN)
    s.bf16_cfg = {gm: c for (gm, c), g in zip(pins, good.tolist()) if g}
    dropped = [gm for (gm, _), g in zip(pins, good.tolist()) if not g]
    return f"; shard GEMM pins at group rows {sorted(s.bf16_cfg)}" + (
        f" (dropped, not bit for bit: {dropped})" if dropped else ""
    )


def _setup_mxfp8(s: WideVocabParallelHead, ref, dist, gen) -> str:
    """The group's MXFP8 verify copy (a collective; every rank calls it): the shard's MXFP8 form, a cuBLASLt
    configuration per group row count (rank 0's heuristic choice, served where every rank's check takes it), and per
    row count an end-to-end check that the pre-quantized wide path's verify logits equal the node-local head's MXFP8
    verify logits (``ref.run(x, None, mxfp8=True)``) bit for bit, on random and adversarial rows on every rank. Returns
    the log text; ``s.mx_ok`` lists the row counts served."""
    dev = s.ws.device
    s.mx_ok = [False] * (s.max_rows + 1)
    heur = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_heuristic", None)
    check = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_algo_check", None)
    have = torch.tensor([int(heur is not None and check is not None)], device=dev)
    dist.all_reduce(have, op=dist.ReduceOp.MIN)
    if not int(have.item()):
        return "; MXFP8 verify copy declined (no cuBLASLt MXFP8 op on some rank)"
    cfg: List[Optional[Dict[int, List[int]]]] = [None]
    if dist.get_rank() == 0:
        cfg[0] = {
            s.g * m: [int(v) for v in heur(s.g * m, s.vs_pad, s.k)][:9]
            for m in range(1, s.max_rows + 1)
        }
    dist.broadcast_object_list(cfg, src=0)
    s.mx_cfg = cfg[0]
    ok = torch.zeros(s.max_rows + 1, dtype=torch.int32, device=dev)
    for m in range(1, s.max_rows + 1):
        ok[m] = int(
            s.ok[m] and ref.takes_mxfp8(m) and check(s.g * m, s.vs_pad, s.k, s.mx_cfg[s.g * m]) >= 0
        )
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    w8, sf = torch.ops.trtllm.mxfp8_quantize(s.ws, True)
    s.w8 = (w8, sf.view(torch.uint8))
    for m in range(s.max_rows, 0, -1):
        if not int(ok[m]):
            continue
        good = True
        for p in CHECK_PATTERNS:
            x = _adversarial(p, m, s.k, gen, dev)
            want = ref.run(x, None, mxfp8=True)
            got = s.run_mxfp8(x)
            if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                good = False
        ok[m] = int(ok[m]) and int(good)
        if not good:
            s.mx_misses.append(m)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.mx_ok = [bool(v) for v in ok.tolist()]
    n = sum(s.mx_ok[1:])
    if not n:
        s.w8 = None
    mib = (s.w8[0].numel() + s.w8[1].numel()) / 2**20 if s.w8 is not None else 0.0
    return (
        f"; MXFP8 verify copy {mib:.0f} MiB with the pre-quantized push at {n}/{s.max_rows} row counts bit for bit "
        f"the node-local MXFP8 verify path (all-reduced; local misses {sorted(s.mx_misses)[:8]})"
    )


class M31WideVocabParallelHead(OpWrapper):
    """The LM head's BF16 logits ``x @ weight^T`` [m, V] for this rank's rows over a ``G``-rank multi-node group
    (``handle`` from :func:`setup`): the BF16 path bit for bit ``F.linear``; ``mxfp8`` takes the MXFP8 verify copy
    (bit for bit the node-local verify path at the rows set-up checked; ``after_gemm`` runs once its shard GEMM is
    enqueued). Without a handle that serves ``weight`` at ``m`` rows: the replicated ``F.linear``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="8 ranks over 2 nodes, 7 drafter rows a rank", spec=dict(group=8, rows=7)),
        Cell(
            why="16 ranks over 4 nodes at 35 rows (the top of the drafter band)",
            spec=dict(group=16, rows=35),
        ),
        Cell(
            why="16 ranks, MXFP8 verify copy at 16 rows", spec=dict(group=16, rows=16, mxfp8=True)
        ),
    )
    note = """
    Multi-node (2-4 nodes of 4 ranks, fabric handles): no single-node CI stage can run it; the cells run on the
    multi-node DEP functional job, the node-local head's 4-rank test covers the shared push / exchange kernels.
    """

    def __call__(self, x, weight, handle, mxfp8=False, after_gemm=None):
        m = int(x.shape[0])
        if handle is not None and handle.serves(weight):
            if mxfp8 and handle.takes_mxfp8(m):
                return handle.run_mxfp8(x, after_gemm=after_gemm)
            if not mxfp8 and handle.takes(m):
                return handle.run(x)
        out = F.linear(x, weight)
        if after_gemm is not None:
            after_gemm()
        return out

    def reference(self, x, weight, handle, mxfp8=False, after_gemm=None):
        """``F.linear(x, weight)``; the collective arguments are ignored."""
        return F.linear(x, weight)


m31_wide_vocab_parallel_head = M31WideVocabParallelHead()
