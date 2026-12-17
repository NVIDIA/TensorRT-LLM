# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A node-local vocab-parallel LM head under attention DP, bit for bit the replicated head ``lm_head(x)``.

Under attention DP every rank holds the whole BF16 head [V, K] and streams all of it for its own few decode rows (twice
a DSpark step: the target's verify head and the drafter's head). Here the ``G`` ranks of a node (``G`` = 4) split the
vocabulary. Inside a captured, rank-uniform decode CUDA graph each rank

  1. pushes its m rows into slot ``me`` of every group peer's symmetric row buffer (one CUDA C++ launch, NVLink
     stores),
  2. barrier (every peer's rows have landed),
  3. multiplies the G x m rows by its contiguous vocab shard ``W[me*V/G:(me+1)*V/G]`` with cuBLAS into its symmetric
     staging buffer (BF16; per output element the same K chain as the replicated GEMM, checked per row count at
     set-up),
  4. push form (``slot`` given): pushes row block ``b`` of its staging buffer, the logit columns of peer ``b``'s rows
     in its shard, into peer ``b``'s symmetric output slot ``slot`` at column offset ``me*V/G`` (one CUDA C++ launch,
     NVLink stores), then barrier (every shard has landed); the result is a BF16 [m, V] tensor on this rank's own
     slot (its own symmetric buffer, offset 0, not a view) in the layout of ``lm_head(x)``,
  5. pull form (``slot`` None): barrier (every shard is ready), then pulls its own rows' G logit shards from the
     peers' staging buffers into a fresh BF16 [m, V] tensor (one CUDA C++ launch).

No third barrier: a peer's next push into my row buffer comes after the second barrier (my GEMM has read it); my next
GEMM into my staging buffer comes after the next first barrier (every peer's pull of it has finished, pull form; the
push form reads the staging buffer only locally); and a peer's next push into my output slot comes after the next
first barrier, which I reach only after every earlier use of the slot on my stream. A slot therefore holds its logits
until the next call that names the same slot, like a captured CUDA graph's static output: callers give every head
call of a graph its own slot. The barriers are torch symmetric memory's (device kernels with a timeout that traps
instead of waiting forever).

The set-up (:func:`setup`) is a collective of every rank of the default torch.distributed group, run once outside
capture: node groups (every node must host exactly ``G`` ranks), the symmetric buffers, a per-row-count bitwise check
of the shard GEMM against the head itself on random and adversarial rows (all-reduced: a row count is served only where
every rank matched), and an eager self-test of the whole collective path on the real weight. The kernels are CUDA C++
compiled at run time with NVRTC (no headers) and launched with the driver API on the current torch stream.

Callers must only call :meth:`VocabParallelHead.run` where every rank of the group calls it with the same row count in
the same order (a captured attention-DP decode graph): it is a collective.

MXFP8 verify copy (``setup(mx_copy=True)``): the set-up also keeps an MXFP8 copy of the rank's shard (E4M3 + UE8M0
scales, ``trtllm::mxfp8_quantize``; the BF16 shard is untouched), and ``run(x, slot, mxfp8=True)`` multiplies the
group rows' MXFP8 form by it with cuBLASLt at one configuration all ranks agree on (rank 0's choice, broadcast; a row
count whose configuration check fails on any rank keeps the BF16 GEMM). Half the shard bytes, not bit for bit the head.

Pre-quantized push of the verify copy (``setup(mx_copy=True, preq=True)``): MXFP8 blocks are row-local, so each rank
quantizes its own m rows (E4M3 codes + linear UE8M0 scales) before the push and one CUDA C++ launch writes the codes
into every peer's symmetric MXFP8 row buffer and the scales into the 128 x 4 swizzled layout the GEMM reads, at the
rank's group rows; after the barrier the MXFP8 GEMM reads them directly (no gathered quantize after the barrier, half
the pushed bytes). The set-up checks every row count's shard GEMM output bit for bit against the gathered-quantize
path on every rank (all-reduced); a row count that fails keeps the gathered quantize.

Pinned shard GEMM configurations (``setup(bf16_cfg=..., mx_cfg=...)``, per group row count G x m): the BF16 shard GEMM
of a listed row count runs cuBLASLt at that configuration (``m31_bf16_cublaslt``) instead of torch's heuristic, and the
MXFP8 verify copy's GEMM of a listed row count at its own configuration instead of the copy's one. A pin is kept only
where every rank's check at set-up found it bit for bit the GEMM it replaces (the BF16 path stays bit for bit the head;
the MXFP8 path bit for bit its unpinned result), so pins change no value.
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

GROUP = 4
_THREADS = 256
_PUSH_VPT = 4
_PULL_VPT = 4
_KERNELS = ("m31_vp_push", "m31_vp_pull", "m31_vp_pushout", "m31_vp_cmp", "m31_vp_qpush")
_SF_VEC = 32

_SRC = r"""
extern "C" __global__ void __launch_bounds__(256) m31_vp_push(const uint4* __restrict__ x, uint4* d0, uint4* d1,
    uint4* d2, uint4* d3, long long n16, long long off16)
{
    uint4* d = blockIdx.y == 0 ? d0 : (blockIdx.y == 1 ? d1 : (blockIdx.y == 2 ? d2 : d3));
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n16;
         i += (long long) gridDim.x * blockDim.x)
        d[off16 + i] = __ldg(x + i);
}

extern "C" __global__ void __launch_bounds__(256) m31_vp_pull(const uint4* s0, const uint4* s1, const uint4* s2,
    const uint4* s3, uint4* __restrict__ out, long long row0, int vs16, int v16)
{
    const uint4* s = blockIdx.y == 0 ? s0 : (blockIdx.y == 1 ? s1 : (blockIdx.y == 2 ? s2 : s3));
    long long const r = blockIdx.z;
    const uint4* src = s + (row0 + r) * vs16;
    uint4* dst = out + r * v16 + (long long) blockIdx.y * vs16;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < vs16; c += gridDim.x * blockDim.x)
        dst[c] = __ldcg(src + c);
}

// Push form: row block blockIdx.y of the local staging buffer [G*m, vs] (peer blockIdx.y's rows, this rank's vocab
// shard) into peer blockIdx.y's output slot [rows, v], columns [col16, col16 + vs16) in 16-byte units.
extern "C" __global__ void __launch_bounds__(256) m31_vp_pushout(const uint4* __restrict__ st, uint4* d0, uint4* d1,
    uint4* d2, uint4* d3, int m, int col16, int vs16, int v16)
{
    uint4* d = blockIdx.y == 0 ? d0 : (blockIdx.y == 1 ? d1 : (blockIdx.y == 2 ? d2 : d3));
    long long const r = blockIdx.z;
    const uint4* src = st + ((long long) blockIdx.y * m + r) * vs16;
    uint4* dst = d + r * v16 + col16;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < vs16; c += gridDim.x * blockDim.x)
        dst[c] = src[c];
}

// Pre-quantized push: this rank's MXFP8 rows (E4M3 codes [m, K] and linear UE8M0 scales [m, cols]) into peer
// blockIdx.y's symmetric code rows at offset off16 (16-byte units) and its scale buffer in the 128 x 4 swizzled layout
// the MXFP8 GEMM reads, at group rows row0 .. row0 + m - 1 (ktiles = cols / 4 rounded up).
extern "C" __global__ void __launch_bounds__(256) m31_vp_qpush(const uint4* __restrict__ q,
    const unsigned char* __restrict__ sf, uint4* d0, uint4* d1, uint4* d2, uint4* d3, unsigned char* f0,
    unsigned char* f1, unsigned char* f2, unsigned char* f3, long long n16, long long off16, int row0, int cols,
    int ktiles, long long nsf)
{
    uint4* d = blockIdx.y == 0 ? d0 : (blockIdx.y == 1 ? d1 : (blockIdx.y == 2 ? d2 : d3));
    unsigned char* f = blockIdx.y == 0 ? f0 : (blockIdx.y == 1 ? f1 : (blockIdx.y == 2 ? f2 : f3));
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

// In-model bitwise probe: counter[0] += 1 per launch (block 0, thread 0), counter[1] += mismatching 16-bit words.
extern "C" __global__ void __launch_bounds__(256) m31_vp_cmp(const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b, long long n, unsigned long long* counter)
{
    unsigned long long bad = 0;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x)
        bad += a[i] != b[i];
    for (int o = 16; o > 0; o >>= 1)
        bad += __shfl_down_sync(0xffffffffu, bad, o);
    if ((threadIdx.x & 31) == 0 && bad)
        atomicAdd(counter + 1, bad);
    if (blockIdx.x == 0 && threadIdx.x == 0)
        atomicAdd(counter, 1ull);
}
"""

_LOCK = threading.Lock()
_MODULES: Dict[int, Dict[str, object]] = {}
_FAILED: Dict[int, str] = {}


def _ck(res, what: str):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"vocab_parallel_head: {what} failed: {err}")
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
    prog = _ck(nvrtc.nvrtcCreateProgram(_SRC.encode(), b"m31_vp_head.cu", 0, [], []), "create")
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17"]
    err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
    if int(err) != 0:
        n = nvrtc.nvrtcGetProgramLogSize(prog)[1]
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"vocab_parallel_head: compile failed: {log.decode(errors='replace')}")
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
        except Exception as e:  # noqa: BLE001 - the replicated head keeps serving; why() names it
            _FAILED[device] = f"{type(e).__name__}: {e}"
            return None
    return _MODULES[device]


def kernel_failure(device: int) -> Optional[str]:
    return _FAILED.get(device)


def _launch(
    fn,
    grid: Tuple[int, int, int],
    args: Sequence[Tuple[object, object]],
    device,
    threads: int = _THREADS,
) -> None:
    from cuda.bindings import driver as d

    stream = d.CUstream(torch.cuda.current_stream(device).cuda_stream)
    vals = tuple(a for a, _ in args)
    types = tuple(t for _, t in args)
    _ck(
        d.cuLaunchKernel(fn, grid[0], grid[1], grid[2], threads, 1, 1, 0, stream, (vals, types), 0),
        "launch",
    )


def _ptr(t: torch.Tensor) -> Tuple[object, object]:
    return ctypes.c_void_p(t.data_ptr()), ctypes.c_void_p


def local_decline_reason(weight, group: int = GROUP) -> Optional[str]:
    """Why this rank cannot take part (rank-local facts; agreed across ranks by :func:`setup`), or None."""
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not weight.is_cuda:
        return "no 2-D CUDA head weight"
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return f"head weight {weight.dtype} contiguous {weight.is_contiguous()} (a contiguous BF16 weight needed)"
    v, k = (int(s) for s in weight.shape)
    if v % (8 * group) or k % 8:
        return f"head [{v}, {k}] (vocab a multiple of {8 * group}, hidden a multiple of 8 needed)"
    if weight.data_ptr() % 256:
        return "head weight not 256-byte aligned"
    return None


# MV2-EXCEPTION(op): the handle is built by :func:`setup` in several collective stages (shard GEMM pins, the MXFP8 copy,
# the pre-quantized push), each agreed across the group before the next starts, so it is filled in place rather than
# constructed frozen; nothing writes it after :func:`setup` returns, and the op below reads it only.
class VocabParallelHead:
    """The set-up state of one node group (see the module docstring). Build it with :func:`setup`."""

    def __init__(self) -> None:
        self.rank = self.me = self.v = self.k = self.vs = self.max_rows = self.slots = 0
        self.gname = ""
        self.group: List[int] = []
        self.ok: List[bool] = []
        self.weight_ptr = 0
        self.setup_s = 0.0
        self.selftest_rows: List[int] = []
        self.local_misses: List[int] = []
        self.probe_host: Optional[torch.Tensor] = None
        # MXFP8 verify copy: (E4M3 shard, swizzled scales), the cuBLASLt configuration and the row counts it serves.
        self.w8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.mx_algo: Optional[List[int]] = None
        self.mx_ok: List[bool] = []
        # Pinned shard GEMM configurations by group row count (kept where bit for bit what they replace).
        self.bf16_cfg: Dict[int, List[int]] = {}
        self.mx_cfg: Dict[int, List[int]] = {}
        # Pre-quantized verify push: row counts where each rank quantizes its own rows and pushes MXFP8 codes + scales.
        self.preq_ok: List[bool] = []
        self.preq_on = False

    def serves(self, weight: torch.Tensor) -> bool:
        return isinstance(weight, torch.Tensor) and weight.data_ptr() == self.weight_ptr

    def takes(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows and self.ok[rows]

    def takes_mxfp8(self, rows: int) -> bool:
        return self.w8 is not None and 0 < rows <= self.max_rows and self.mx_ok[rows]

    def takes_preq(self, rows: int) -> bool:
        return self.preq_on and self.takes_mxfp8(rows) and self.preq_ok[rows]

    def run(
        self,
        x: torch.Tensor,
        slot: Optional[int] = None,
        mxfp8: bool = False,
        preq: Optional[bool] = None,
        after_gemm: Optional[Callable[[], None]] = None,
    ) -> torch.Tensor:
        """The head's BF16 logits [m, V] of this rank's rows ``x`` [m, K] (a collective: see the module docstring).

        ``slot`` (0..``slots``-1) takes the push form and returns a tensor on that output slot, valid until the next
        call with the same slot; None takes the pull form and returns a fresh tensor. Every rank passes one slot.
        ``mxfp8`` multiplies by the MXFP8 copy where ``takes_mxfp8(m)`` (every rank passes the same value); where
        ``takes_preq(m)`` each rank quantizes its own rows before the push (``preq`` False forces the gathered
        quantize).
        ``after_gemm`` is called once the shard GEMM is enqueued, before the logits exchange."""
        m = int(x.shape[0])
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.contiguous().clone()
        dev = x.device
        use_mx = mxfp8 and self.takes_mxfp8(m)
        if use_mx and (self.takes_preq(m) if preq is None else preq and self.takes_preq(m)):
            self._preq_push(x)
            self._barrier(self.hq)
            self._mx_gemm(m, self.q8s[: GROUP * m], self.sfs[: _sf_bytes(GROUP * m, self.k)])
        else:
            self._push(x)
            self._barrier(self.hx)
            if use_mx:
                q8, sf = torch.ops.trtllm.mxfp8_quantize(self.xs[: GROUP * m], True)
                self._mx_gemm(m, q8, sf.view(torch.uint8))
            else:
                self._bf16_gemm(m)
        if after_gemm is not None:
            after_gemm()
        return self._exchange(m, slot, dev)

    def _push(self, x: torch.Tensor) -> None:
        """This rank's BF16 rows into slot ``me`` of every group peer's row buffer."""
        m = int(x.shape[0])
        n16 = m * self.k // 8
        gx = min(max(1, -(-n16 // (_THREADS * _PUSH_VPT))), 4096)
        _launch(
            self.kern["m31_vp_push"],
            (gx, GROUP, 1),
            [_ptr(x)]
            + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in self.xs_ptrs]
            + [
                (ctypes.c_longlong(n16), ctypes.c_longlong),
                (ctypes.c_longlong(self.me * n16), ctypes.c_longlong),
            ],
            x.device,
        )

    def _preq_push(self, x: torch.Tensor, row_skew: int = 0) -> None:
        """Quantize this rank's rows to MXFP8 (row-local blocks: the same codes and scales as the gathered quantize)
        and push codes + scales into every group peer's MXFP8 row buffers. ``row_skew`` (tests only) misplaces the
        scales by that many rows."""
        m = int(x.shape[0])
        q8, sf = torch.ops.trtllm.mxfp8_quantize(x, False)
        cols = self.k // _SF_VEC
        n16 = m * self.k // 16
        nsf = m * cols
        gx = min(max(1, -(-(n16 + nsf) // (_THREADS * _PUSH_VPT))), 4096)
        _launch(
            self.kern["m31_vp_qpush"],
            (gx, GROUP, 1),
            [_ptr(q8), _ptr(sf)]
            + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in self.q8s_ptrs]
            + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in self.sfs_ptrs]
            + [
                (ctypes.c_longlong(n16), ctypes.c_longlong),
                (ctypes.c_longlong(self.me * n16), ctypes.c_longlong),
                (ctypes.c_int(self.me * m + row_skew), ctypes.c_int),
                (ctypes.c_int(cols), ctypes.c_int),
                (ctypes.c_int(-(-cols // 4)), ctypes.c_int),
                (ctypes.c_longlong(nsf), ctypes.c_longlong),
            ],
            x.device,
        )

    def _mx_gemm(self, m: int, q8: torch.Tensor, sf: torch.Tensor) -> None:
        family_ops().minimax_m31_mxfp8_cublaslt_gemm_out(
            q8,
            sf,
            self.w8[0],
            self.w8[1],
            self.mx_cfg.get(GROUP * m, self.mx_algo),
            self.st[: GROUP * m],
        )

    def _exchange(self, m: int, slot: Optional[int], dev) -> torch.Tensor:
        k = self.kern
        vs16 = self.vs // 8
        gx = max(1, -(-vs16 // (_THREADS * _PULL_VPT)))
        if slot is not None:
            if not 0 <= slot < self.slots:
                raise ValueError(f"vocab_parallel_head: slot {slot} of {self.slots}")
            _launch(
                k["m31_vp_pushout"],
                (gx, GROUP, m),
                [_ptr(self.st)]
                + [(ctypes.c_void_p(p), ctypes.c_void_p) for p in self.os_ptrs[slot]]
                + [
                    (ctypes.c_int(m), ctypes.c_int),
                    (ctypes.c_int(self.me * vs16), ctypes.c_int),
                    (ctypes.c_int(vs16), ctypes.c_int),
                    (ctypes.c_int(self.v // 8), ctypes.c_int),
                ],
                dev,
            )
            self._barrier(self.ho[slot])
            # A plain tensor on the slot's storage at offset 0, not a view: compiled consumers see the same tensor
            # properties as for a fresh [m, V] tensor (an eager warm-up's), so capture triggers no recompilation.
            return torch.empty(0, dtype=torch.bfloat16, device=dev).set_(
                self.os[slot].untyped_storage(), 0, (m, self.v), (self.v, 1)
            )
        self._barrier(self.hs)
        out = torch.empty((m, self.v), dtype=torch.bfloat16, device=dev)
        _launch(
            k["m31_vp_pull"],
            (gx, GROUP, m),
            [(ctypes.c_void_p(p), ctypes.c_void_p) for p in self.st_ptrs]
            + [
                _ptr(out),
                (ctypes.c_longlong(self.me * m), ctypes.c_longlong),
                (ctypes.c_int(vs16), ctypes.c_int),
                (ctypes.c_int(self.v // 8), ctypes.c_int),
            ],
            dev,
        )
        return out

    def _bf16_gemm(self, m: int, out: Optional[torch.Tensor] = None, pinned: bool = True) -> None:
        """The BF16 shard GEMM of the first G x m group rows into ``out`` (default the staging rows)."""
        out = self.st[: GROUP * m] if out is None else out
        cfg = self.bf16_cfg.get(GROUP * m) if pinned else None
        if cfg is None or not _bf16.matmul_nt(self.xs[: GROUP * m], self.ws, out, cfg):
            torch.mm(self.xs[: GROUP * m], self.ws.t(), out=out)

    def compare_into_probe(self, a: torch.Tensor, b: torch.Tensor) -> None:
        """Count launches and mismatching BF16 words of ``a`` vs ``b`` into the host-mapped probe counter."""
        n = a.numel()
        _launch(
            self.kern["m31_vp_cmp"],
            (min(max(1, -(-n // _THREADS // 8)), 1024), 1, 1),
            [_ptr(a), _ptr(b), (ctypes.c_longlong(n), ctypes.c_longlong), _ptr(self.probe_host)],
            a.device,
        )

    def _barrier(self, handle) -> None:
        try:
            handle.barrier(channel=0, timeout_ms=self.timeout_ms)
        except TypeError:  # a torch without the timeout argument
            handle.barrier(channel=0)


def _sf_bytes(rows: int, k: int) -> int:
    """Bytes of the 128 x 4 swizzled UE8M0 scales of ``rows`` MXFP8 rows of ``k`` columns."""
    return -(-rows // 128) * 128 * (-(-(k // _SF_VEC) // 4) * 4)


def _adversarial(name: str, n: int, k: int, gen: torch.Generator, device) -> torch.Tensor:
    r = torch.randn((n, k), generator=gen, device=device)
    if name == "heavy":
        r = r * torch.exp(torch.randn((n, k), generator=gen, device=device) * 2)
    elif name == "cancel":
        h = r[:, : k // 2]
        r = torch.cat([h, -h, r[:, 2 * (k // 2) :]], 1) + r * 1e-3
    elif name == "mixed":
        r = r * torch.logspace(-6, 6, n, device=device)[:, None]
    return r.to(torch.bfloat16)


CHECK_PATTERNS = ("randn", "heavy", "cancel", "mixed")


@torch.no_grad()
def setup(
    weight: torch.Tensor,
    reference: Callable[[torch.Tensor], torch.Tensor],
    max_rows: int,
    timeout_ms: int = 600000,
    selftest_rows: Sequence[int] = (1, 7, 8, 21, 24, 56, 64, 70, 80, 128),
    probe: bool = False,
    host_key: Optional[str] = None,
    slots: int = 2,
    mx_copy: bool = False,
    mx_algo: Optional[Sequence[int]] = None,
    bf16_cfg: Optional[Mapping[int, Sequence[int]]] = None,
    mx_cfg: Optional[Mapping[int, Sequence[int]]] = None,
    preq: bool = False,
) -> Tuple[Optional[VocabParallelHead], str]:
    """Collective set-up over the default torch.distributed group (every rank calls it once, outside capture).

    ``reference(x)`` is the replicated head the path must equal bit for bit (the head module itself). Returns (state,
    log text); state is None on every rank when any rank declines (the text names why). ``slots`` output slots
    [max_rows, V] each are allocated for the push form (0: pull form only). ``mx_copy`` also builds the MXFP8 verify
    copy, multiplied with cuBLASLt configuration ``mx_algo`` (the nine attributes; None = rank 0's heuristic one).
    ``bf16_cfg`` / ``mx_cfg``: pinned shard GEMM configurations by group row count (see the module docstring).
    ``preq`` also sets up the pre-quantized MXFP8 push of the verify copy (see the module docstring)."""
    import torch.distributed as dist

    start = time.time()
    if isinstance(weight, torch.Tensor):
        weight = weight.detach()  # the head's Parameter; out= GEMMs take no autograd inputs
    if not (dist.is_available() and dist.is_initialized()):
        return None, "torch.distributed is not initialized"
    rank, world = dist.get_rank(), dist.get_world_size()
    device = (
        weight.device
        if isinstance(weight, torch.Tensor)
        else torch.device("cuda", torch.cuda.current_device())
    )
    reason = local_decline_reason(weight)
    if reason is None and kernels(device.index) is None:
        reason = f"kernels not built ({kernel_failure(device.index)})"
    if reason is None:
        try:
            import torch.distributed._symmetric_memory as symm_mem  # noqa: F401
        except Exception as e:  # noqa: BLE001
            reason = f"no torch symmetric memory ({type(e).__name__})"
    host = host_key if host_key is not None else socket.gethostname()
    shape = tuple(int(s) for s in weight.shape) if reason is None else (0, 0)
    infos: List[object] = [None] * world
    dist.all_gather_object(infos, (host, reason, shape))
    nodes: Dict[str, List[int]] = {}
    for i, (h, _, _) in enumerate(infos):
        nodes.setdefault(h, []).append(i)
    groups = sorted((sorted(g) for g in nodes.values()), key=lambda g: g[0])
    why = None
    bad = [i for i, info in enumerate(infos) if info[1] is not None]
    if bad:
        why = f"ranks {bad[:8]} declined ({infos[bad[0]][1]})"
    elif any(info[2] != infos[0][2] for info in infos):
        why = "head shapes differ across ranks"
    elif any(len(g) != GROUP for g in groups):
        why = f"ranks per node {sorted({len(g) for g in groups})} ({GROUP} needed)"
    if why is not None:
        return None, why
    import torch.distributed._symmetric_memory as symm_mem

    mine = mypg = None
    for g in groups:  # a WORLD collective, the same order on every rank
        pg = dist.new_group(ranks=g)
        if rank in g:
            mine, mypg = g, pg
    gname = mypg.group_name
    try:
        symm_mem.enable_symm_mem_for_group(gname)
    except Exception:  # noqa: BLE001 - newer torch: implicit
        pass
    s = VocabParallelHead()
    v, k = shape
    s.rank, s.group, s.me, s.v, s.k, s.vs = rank, mine, mine.index(rank), v, k, v // GROUP
    s.gname = gname
    s.max_rows, s.timeout_ms, s.kern = int(max_rows), int(timeout_ms), kernels(device.index)
    s.weight_ptr = weight.data_ptr()
    s.ws = weight[s.me * s.vs : (s.me + 1) * s.vs]
    s.xs = symm_mem.empty((GROUP * s.max_rows, k), dtype=torch.bfloat16, device=device)
    s.st = symm_mem.empty((GROUP * s.max_rows, s.vs), dtype=torch.bfloat16, device=device)
    s.xs.zero_()
    s.st.zero_()
    s.slots = max(0, int(slots))
    s.hx = symm_mem.rendezvous(s.xs, gname)
    s.hs = symm_mem.rendezvous(s.st, gname)
    # One symmetric buffer per output slot: the head calls of a graph return tensors with their own storage at offset 0
    # (as fresh tensors would), so compiled consumers see no aliasing between the target's and the drafter's logits.
    s.os, s.ho, s.os_ptrs = [], [], []
    for _ in range(s.slots):
        buf = symm_mem.empty((s.max_rows, v), dtype=torch.bfloat16, device=device)
        buf.zero_()
        h = symm_mem.rendezvous(buf, gname)
        s.os.append(buf)
        s.ho.append(h)
        s.os_ptrs.append(
            [h.get_buffer(j, (s.max_rows, v), torch.bfloat16).data_ptr() for j in range(GROUP)]
        )
    if s.hx.rank != s.me or s.hx.world_size != GROUP or s.hs.rank != s.me:
        raise RuntimeError(
            f"vocab_parallel_head: symmetric handle rank {s.hx.rank} / {s.hx.world_size} vs {s.me}"
        )
    s.xs_ptrs = [
        s.hx.get_buffer(j, (GROUP * s.max_rows, k), torch.bfloat16).data_ptr() for j in range(GROUP)
    ]
    s.st_ptrs = [
        s.hs.get_buffer(j, (GROUP * s.max_rows, s.vs), torch.bfloat16).data_ptr()
        for j in range(GROUP)
    ]
    # (a) per row count: the shard GEMM on the path's own buffers equals the head element for element, for every shard
    # and every row block, on random and adversarial rows.
    gen = torch.Generator(device=device)
    gen.manual_seed(20261118 + rank)
    ok = torch.zeros(s.max_rows + 1, dtype=torch.int32, device=device)
    for m in range(s.max_rows, 0, -1):
        good = True
        for p in CHECK_PATTERNS:
            x = _adversarial(p, GROUP * m, k, gen, device)
            s.xs[: GROUP * m].copy_(x)
            refs = [reference(x[b * m : (b + 1) * m]) for b in range(GROUP)]
            for j in range(GROUP):
                torch.mm(
                    s.xs[: GROUP * m], weight[j * s.vs : (j + 1) * s.vs].t(), out=s.st[: GROUP * m]
                )
                for b in range(GROUP):
                    got = s.st[b * m : (b + 1) * m]
                    want = refs[b][:, j * s.vs : (j + 1) * s.vs]
                    if not torch.equal(got.view(torch.int16), want.contiguous().view(torch.int16)):
                        good = False
            del refs
            if not good:
                break
        ok[m] = int(good)
        if not good:
            s.local_misses.append(m)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.ok = [bool(v_) for v_ in ok.tolist()]
    pin_text = _setup_bf16_pins(s, bf16_cfg or {}, dist, gen)
    # (b) eager self-test of the collective path (pull form and every output slot of the push form) on the real weight,
    # every rank with the same rows in lockstep.
    mism = torch.zeros(1, dtype=torch.int64, device=device)
    forms = [None] + list(range(s.slots))
    for m in selftest_rows:
        if not s.takes(m):
            continue
        for i, p in enumerate(CHECK_PATTERNS):
            x = _adversarial(p, m, k, gen, device)
            want = reference(x).view(torch.int16)
            for slot in forms if i == 0 else forms[i % len(forms) : i % len(forms) + 1]:
                out = s.run(x, slot)
                mism += (out.view(torch.int16) != want).sum()
        s.selftest_rows.append(m)
    dist.all_reduce(mism, op=dist.ReduceOp.SUM)
    nmism = int(mism.item())
    if nmism:
        s.ok = [False] * (s.max_rows + 1)
    nok = sum(s.ok[1:])
    mx_text = ""
    if mx_copy and nok:
        mx_text = _setup_mxfp8(s, mx_algo, dist, gen, mx_cfg or {})
        if preq and s.w8 is not None:
            mx_text += _setup_preq(s, gname, dist, gen)
    if probe:
        from tensorrt_llm._utils import maybe_pin_memory

        host = maybe_pin_memory(torch.zeros(2, dtype=torch.int64))
        s.probe_host = host if host.is_pinned() else None  # the device writes it: page-locked only
    torch.cuda.synchronize(device)
    s.setup_s = time.time() - start
    mib = (s.xs.numel() + s.st.numel() + sum(b.numel() for b in s.os)) * 2 / 2**20
    text = (
        f"group {s.group} index {s.me}, vocab shard [{s.me * s.vs}, {(s.me + 1) * s.vs}) of {v}; symmetric rows "
        f"[{GROUP * s.max_rows}, {k}] + staging [{GROUP * s.max_rows}, {s.vs}] + {s.slots} output slots "
        f"[{s.max_rows}, {v}] BF16 = {mib:.1f} MiB; row counts bitwise vs the head {nok}/{s.max_rows} "
        f"(all-reduced; local misses {sorted(s.local_misses)[:8]}); eager self-test rows {s.selftest_rows}: {nmism} "
        f"mismatched logits; set-up {s.setup_s:.1f} s{pin_text}{mx_text}"
    )
    return (s if nok else None), text


def _pin_rows(
    s: VocabParallelHead, cfg: Mapping[int, Sequence[int]]
) -> List[Tuple[int, List[int]]]:
    """The (group row count, configuration) pins of ``cfg`` whose row count the path serves."""
    out = []
    for gm, c in sorted(cfg.items()):
        gm = int(gm)
        if gm % GROUP == 0 and s.takes(gm // GROUP):
            out.append((gm, [int(v) for v in c]))
    return out


def _setup_bf16_pins(
    s: VocabParallelHead, cfg: Mapping[int, Sequence[int]], dist, gen: torch.Generator
) -> str:
    """Keep each BF16 pin that is bit for bit torch's shard GEMM on every rank (random and adversarial rows; a
    collective, every rank calls it with the same ``cfg``). Returns the log text."""
    pins = _pin_rows(s, cfg)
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
            s._bf16_gemm(gm // GROUP, s.st[:gm], pinned=False)
            if not torch.equal(scratch[:gm].view(torch.int16), s.st[:gm].view(torch.int16)):
                good[i] = 0
                break
    dist.all_reduce(good, op=dist.ReduceOp.MIN)
    s.bf16_cfg = {gm: c for (gm, c), g in zip(pins, good.tolist()) if g}
    dropped = [gm for (gm, _), g in zip(pins, good.tolist()) if not g]
    return f"; BF16 shard GEMM pins at group rows {sorted(s.bf16_cfg)}" + (
        f" (dropped, not bit for bit: {dropped})" if dropped else ""
    )


def _setup_mxfp8(
    s: VocabParallelHead,
    mx_algo,
    dist,
    gen: torch.Generator,
    mx_cfg: Optional[Mapping[int, Sequence[int]]] = None,
) -> str:
    """Build ``s``'s MXFP8 verify copy and agree on its cuBLASLt configuration and row counts across all ranks (a
    collective; every rank calls it). Returns the log text."""
    gemm = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_gemm_out", None)
    check = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_algo_check", None)
    heur = getattr(family_ops(), "minimax_m31_mxfp8_cublaslt_heuristic", None)
    have = torch.tensor([int(gemm is not None and check is not None)], device=s.ws.device)
    dist.all_reduce(have, op=dist.ReduceOp.MIN)
    if not int(have.item()):
        return "; MXFP8 verify copy declined (no cuBLASLt MXFP8 op on some rank)"
    algo = [list(mx_algo) if mx_algo is not None else None]
    if algo[0] is None and dist.get_rank() == 0:
        algo[0] = (
            [int(v) for v in heur(GROUP * s.max_rows, s.vs, s.k)][:9] if heur is not None else None
        )
    dist.broadcast_object_list(algo, src=0)
    if algo[0] is None:
        return "; MXFP8 verify copy declined (no cuBLASLt configuration)"
    s.mx_algo = [int(v) for v in algo[0]]
    ok = torch.zeros(s.max_rows + 1, dtype=torch.int32, device=s.ws.device)
    for m in range(1, s.max_rows + 1):
        ok[m] = int(s.ok[m] and check(GROUP * m, s.vs, s.k, s.mx_algo) >= 0)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.mx_ok = [bool(v) for v in ok.tolist()]
    if not any(s.mx_ok):
        return f"; MXFP8 verify copy declined (configuration {s.mx_algo} serves no row count)"
    w8, sf = torch.ops.trtllm.mxfp8_quantize(s.ws, True)
    s.w8 = (w8, sf.view(torch.uint8))
    # Sanity on the real shard: the MXFP8 logits stay close to the BF16 head's (rel-L2 well under 0.1).
    m = max(i for i in range(s.max_rows + 1) if s.mx_ok[i])
    x = torch.randn((GROUP * m, s.k), generator=gen, device=s.ws.device).to(torch.bfloat16)
    ref = torch.mm(x, s.ws.t())
    q8, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    got = torch.empty_like(ref)
    gemm(q8, xsf.view(torch.uint8), s.w8[0], s.w8[1], s.mx_algo, got)
    rel = ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).reshape(1)
    dist.all_reduce(rel, op=dist.ReduceOp.MAX)
    if not float(rel.item()) < 0.1:
        s.w8, s.mx_ok = None, [False] * (s.max_rows + 1)
        return f"; MXFP8 verify copy declined (rel-L2 {float(rel.item()):.3g} vs the BF16 shard)"
    mib = (s.w8[0].numel() + s.w8[1].numel()) / 2**20
    pins = [(gm, c) for gm, c in _pin_rows(s, mx_cfg or {}) if s.mx_ok[gm // GROUP]]
    good = torch.ones(max(1, len(pins)), dtype=torch.int32, device=s.ws.device)
    for i, (gm, c) in enumerate(pins):
        if check(gm, s.vs, s.k, c) < 0:
            good[i] = 0
            continue
        x = torch.randn((gm, s.k), generator=gen, device=s.ws.device).to(torch.bfloat16)
        q8, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
        want = torch.empty((gm, s.vs), dtype=torch.bfloat16, device=s.ws.device)
        got = torch.empty_like(want)
        gemm(q8, xsf.view(torch.uint8), s.w8[0], s.w8[1], s.mx_algo, want)
        gemm(q8, xsf.view(torch.uint8), s.w8[0], s.w8[1], c, got)
        good[i] = int(torch.equal(got.view(torch.int16), want.view(torch.int16)))
    dist.all_reduce(good, op=dist.ReduceOp.MIN)
    s.mx_cfg = {gm: c for (gm, c), g in zip(pins, good.tolist()) if g}
    dropped = [gm for (gm, _), g in zip(pins, good.tolist()) if not g]
    return (
        f"; MXFP8 verify copy {mib:.1f} MiB, cuBLASLt {s.mx_algo}, row counts {sum(s.mx_ok[1:])}/{s.max_rows}, "
        f"rel-L2 {float(rel.item()):.3g} vs BF16 at {m} rows"
        + (f"; MXFP8 GEMM pins at group rows {sorted(s.mx_cfg)}" if pins else "")
        + (f" (dropped: {dropped})" if dropped else "")
    )


def _setup_preq(s: VocabParallelHead, gname: str, dist, gen: torch.Generator) -> str:
    """The pre-quantized push's symmetric MXFP8 row buffers, and per row count a check that its shard GEMM output
    equals the gathered-quantize path's bit for bit on every rank (a collective; every rank calls it). Returns the log
    text."""
    import torch.distributed._symmetric_memory as symm_mem

    dev = s.ws.device
    rows = GROUP * s.max_rows
    s.q8s = symm_mem.empty((rows, s.k), dtype=torch.uint8, device=dev)
    s.sfs = symm_mem.empty((_sf_bytes(rows, s.k),), dtype=torch.uint8, device=dev)
    s.q8s.zero_()
    s.sfs.zero_()
    s.hq = symm_mem.rendezvous(s.q8s, gname)
    hf = symm_mem.rendezvous(s.sfs, gname)
    s.q8s_ptrs = [s.hq.get_buffer(j, (rows, s.k), torch.uint8).data_ptr() for j in range(GROUP)]
    s.sfs_ptrs = [hf.get_buffer(j, (s.sfs.numel(),), torch.uint8).data_ptr() for j in range(GROUP)]
    s.q8s = s.q8s.view(torch.float8_e4m3fn)
    s.preq_on = True
    s.preq_ok = [False] + [bool(v) for v in s.mx_ok[1:]]
    ok = torch.zeros(s.max_rows + 1, dtype=torch.int32, device=dev)
    want = torch.empty_like(s.st)
    for m in range(1, s.max_rows + 1):
        if not s.mx_ok[m]:
            continue
        good = True
        for p in CHECK_PATTERNS:
            x = _adversarial(p, m, s.k, gen, dev)
            s.run(x, None, mxfp8=True, preq=False)
            want[: GROUP * m].copy_(s.st[: GROUP * m])
            s.run(x, None, mxfp8=True, preq=True)
            if not torch.equal(
                s.st[: GROUP * m].view(torch.int16), want[: GROUP * m].view(torch.int16)
            ):
                good = False
                break
        ok[m] = int(good)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    s.preq_ok = [bool(v) for v in ok.tolist()]
    n = sum(s.preq_ok[1:])
    if not n:
        s.preq_on = False
    torch.cuda.synchronize(dev)
    return f"; pre-quantized MXFP8 push at {n}/{sum(s.mx_ok[1:])} row counts (bitwise vs the gathered quantize)"


class M31VocabParallelHead(OpWrapper):
    """The LM head's BF16 logits ``x @ weight^T`` [m, V] for this rank's rows ``x`` [m, K]. With a set-up ``handle``
    that serves ``weight`` at ``m`` rows: the node collective of the module docstring (every rank of the group calls
    it with the same rows, ``slot``, ``mxfp8`` and ``preq`` in the same order; ``after_gemm`` runs once the shard GEMM
    is enqueued); otherwise the replicated ``F.linear``. The BF16 path is bit for bit ``F.linear``; ``mxfp8`` (where
    the handle has the MXFP8 verify copy for ``m``) multiplies by that copy instead (not bitwise: MXFP8 weight and
    activation)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="1 row a rank, pull form (a call beyond the output slots)",
            spec=dict(rows=1, slot=None),
        ),
        Cell(
            why="24 rows, push form on slot 0 (the drafter head in the decode graph)",
            spec=dict(rows=24, slot=0),
        ),
        Cell(
            why="16 rows, MXFP8 verify copy with the pre-quantized push",
            spec=dict(rows=16, slot=1, mxfp8=True),
        ),
        Cell(
            why="a row count beyond the handle's rows: the replicated F.linear",
            spec=dict(rows=80, slot=None),
        ),
    )
    note = """
    A 4-rank collective: the test runs every cell on 4 GPUs of one node (BF16 cells bit for bit `reference`; the MXFP8
    cell within the MXFP8 copy's band) eager and replayed from a CUDA graph.
    """

    def __call__(self, x, weight, handle, slot=None, mxfp8=False, preq=None, after_gemm=None):
        m = int(x.shape[0])
        if handle is not None and handle.serves(weight) and handle.takes(m):
            return handle.run(x, slot, mxfp8=mxfp8, preq=preq, after_gemm=after_gemm)
        out = F.linear(x, weight)
        if after_gemm is not None:
            after_gemm()
        return out

    def reference(self, x, weight, handle, slot=None, mxfp8=False, preq=None, after_gemm=None):
        """``F.linear(x, weight)`` (the BF16 head); the collective arguments are ignored."""
        return F.linear(x, weight)


m31_vocab_parallel_head = M31VocabParallelHead()
