# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Die-alternating expert stacks for the die-local expert kernels (default off).

A Rubin GPU is two dies (the driver's locality domains). Default allocations interleave them every 4 KiB, so a kernel
streaming the expert weights reads about half of its bytes over the die-to-die link. With
``MUSESPARK_OPEN_DIE_LOCAL_EXPERTS`` set, the ring buddy's per-layer expert stacks are allocated in one virtual range
whose 2 MiB chunks alternate between the dies (chunk ``i`` on die ``i % 2``; the range starts on a 4 MiB boundary):
the die of a byte is address bit 21. The byte layout, strides and every value are unchanged; only the physical home
of each chunk changes. The die-local FC1 / FC2 cubins (loaded through ``TLLM_BMM_CUBIN_OVERRIDE_DIR``) then hand each
SM the 256 KiB weight tiles of its own die first. With the stock cubins the stacks read exactly as before.

``MUSESPARK_OPEN_DIE_LOCAL_EXPERTS``: ``fc1`` = the FC1 weights + block scales, ``fc12`` = also FC2's; unset = off.
``MUSESPARK_OPEN_DIE_LOCAL_SHADOW=1`` (debug, eager only): every TEP8 prerouted expert call outside a capture is
re-run with ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` unset (the stock cubins) and its computed rows compared bitwise.

The memory lives as long as the tensors (the process): ``torch.as_tensor`` keeps the mapping object alive, and CUDA
graphs read it like any device memory. The allocation method (localized 2 MiB chunks mapped into one VA range)
follows upstream TensorRT-LLM ``kimi_k3_vl/kernels/k3r_moe/die_locality.py``.
"""

import atexit
import ctypes
import hashlib
import os
import weakref
from typing import Optional

import torch

from tensorrt_llm.logger import logger

_MODE = os.environ.get("MUSESPARK_OPEN_DIE_LOCAL_EXPERTS", "").strip().lower()
if _MODE not in ("", "0", "off", "fc1", "fc12"):
    raise ValueError(f"MUSESPARK_OPEN_DIE_LOCAL_EXPERTS={_MODE!r}: expected fc1, fc12 or unset")
SHADOW = os.environ.get("MUSESPARK_OPEN_DIE_LOCAL_SHADOW", "") == "1"

#: The die-local FC1 + FC2 expert cubins shipped with this package (the MD5s in ``DIE_LOCAL_CUBINS``). With ``fc12``
#: and no ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` they become the override dir, so the die-alternating stacks are read by the
#: die-local cubins without an external copy. An explicit ``TLLM_BMM_CUBIN_OVERRIDE_DIR`` is kept as set.
PACKAGED_CUBIN_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "cubins", "expert_cubins_dlc2b"
)
if _MODE == "fc12" and not os.environ.get("TLLM_BMM_CUBIN_OVERRIDE_DIR"):
    os.environ["TLLM_BMM_CUBIN_OVERRIDE_DIR"] = PACKAGED_CUBIN_DIR

#: Stacked tensors placed die-alternating, per mode (the NVFP4 leaf's names).
NAMES = {
    "fc1": ("w3_w1_weight", "w3_w1_weight_scale"),
    "fc12": ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale"),
}.get(_MODE, ())

CHUNK = 2 << 20
_LIVE = {}  # base -> (nbytes, handles): every live range (debug / accounting)
STATS = {"tensors": 0, "bytes": 0}
_SM_DIE_MAP = {}  # device_index -> Optional[torch.Tensor] (smid -> (die_cta << 1) | die)


def enabled_for(name: str) -> bool:
    return name in NAMES


def _driver():
    import cuda.bindings.driver as cuda

    return cuda


def _checked(result, what):
    status, *values = result
    if status != _driver().CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"die_local: {what} failed: {status}")
    return None if not values else (values[0] if len(values) == 1 else tuple(values))


class _Range:
    """One VA range of ``nbytes`` (rounded up to 2 MiB) whose chunk ``i`` is physical memory of die ``i % 2``."""

    def __init__(self, nbytes: int, device_index: int):
        cuda = _driver()
        chunks = -(-nbytes // CHUNK)
        self.nbytes = chunks * CHUNK
        self.base = int(
            _checked(cuda.cuMemAddressReserve(self.nbytes, 2 * CHUNK, 0, 0), "cuMemAddressReserve")
        )
        self._handles = []
        self._mapped = [0]
        self._finalizer = weakref.finalize(
            self, _Range._release, self.base, self.nbytes, self._handles, self._mapped
        )
        props = []
        for die in (0, 1):
            prop = cuda.CUmemAllocationProp()
            prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
            prop.location.localized.deviceId = device_index
            prop.location.localized.localityDomainId = die
            props.append(prop)
        if not self._map_per_die(
            chunks, props
        ):  # the driver refused a mapping at an offset: one allocation per chunk
            for chunk in range(chunks):
                handle = _checked(cuda.cuMemCreate(CHUNK, props[chunk % 2], 0), "cuMemCreate")
                self._handles.append(handle)
                _checked(cuda.cuMemMap(self.base + chunk * CHUNK, CHUNK, 0, handle, 0), "cuMemMap")
                self._mapped[0] = chunk + 1
        access = cuda.CUmemAccessDesc()
        access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device_index
        access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _checked(cuda.cuMemSetAccess(self.base, self.nbytes, [access], 1), "cuMemSetAccess")
        _LIVE[self.base] = (self.nbytes, len(self._handles))

    def _map_per_die(self, chunks, props) -> bool:
        """Chunk ``i`` from offset ``(i // 2) * 2 MiB`` of die ``i % 2``'s single allocation; False (nothing left mapped
        or allocated) if the driver rejects a mapping at an offset."""
        cuda = _driver()
        handles = []
        for die in (0, 1):
            n = (chunks + 1 - die) // 2
            handles.append(
                _checked(cuda.cuMemCreate(n * CHUNK, props[die], 0), "cuMemCreate") if n else None
            )
        for chunk in range(chunks):
            status, *_ = cuda.cuMemMap(
                self.base + chunk * CHUNK, CHUNK, (chunk // 2) * CHUNK, handles[chunk % 2], 0
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                if chunk:
                    cuda.cuMemUnmap(self.base, chunk * CHUNK)
                for h in handles:
                    if h is not None:
                        cuda.cuMemRelease(h)
                return False
        self._handles.extend(h for h in handles if h is not None)
        self._mapped[0] = chunks
        return True

    @staticmethod
    def _release(base, nbytes, handles, mapped):
        cuda = _driver()
        _LIVE.pop(base, None)
        if mapped[0]:
            cuda.cuMemUnmap(base, mapped[0] * CHUNK)
        for h in handles:
            cuda.cuMemRelease(h)
        cuda.cuMemAddressFree(base, nbytes)

    @property
    def __cuda_array_interface__(self):
        return {"shape": (self.nbytes,), "typestr": "|u1", "data": (self.base, False), "version": 3}


def _locality_domains(device_index: int) -> int:
    cuda = _driver()
    attr = getattr(cuda.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT", None)
    if attr is None:
        return 1
    status, count = cuda.cuDeviceGetAttribute(
        attr, _checked(cuda.cuDeviceGet(device_index), "cuDeviceGet")
    )
    return count if status == cuda.CUresult.CUDA_SUCCESS and count > 1 else 1


def _chunk_die(address: int) -> Optional[int]:
    """The locality domain the driver reports for ``address`` (None if it reports none)."""
    attr = getattr(
        _driver().CUpointer_attribute, "CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL", None
    )
    if attr is None:
        return None
    value = ctypes.c_int(-1)
    status = ctypes.CDLL("libcuda.so.1").cuPointerGetAttribute(
        ctypes.byref(value), ctypes.c_int(int(attr)), ctypes.c_uint64(address)
    )
    return value.value if status == 0 and value.value >= 0 else None


def empty(shape, dtype: torch.dtype, device: torch.device) -> Optional[torch.Tensor]:
    """An uninitialized contiguous tensor in die-alternating memory (4 MiB-aligned), or None on a one-die device."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _locality_domains(index) < 2:
        return None
    numel = 1
    for s in shape:
        numel *= int(s)
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    with torch.cuda.device(index):
        rng = _Range(max(nbytes, 1), index)
        for chunk in sorted({0, 1, rng.nbytes // CHUNK - 1}):
            die = _chunk_die(rng.base + chunk * CHUNK)
            if die is not None and die != chunk % 2:
                raise RuntimeError(
                    f"die_local: chunk {chunk} reports die {die}, requested {chunk % 2}"
                )
        raw = torch.as_tensor(rng, device=device)
    assert raw.data_ptr() % (2 * CHUNK) == 0
    STATS["tensors"] += 1
    STATS["bytes"] += rng.nbytes
    return raw[:nbytes].view(dtype).view(tuple(int(s) for s in shape))


_SM_PROBE_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
__device__ __forceinline__ u64 gtimer() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ u32 ld_acq_u32(const u32* p) {
  u32 v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ u32 stream_slice(const uint4* buf, int start_vec, int count_vec, int reps) {
  u32 acc = 0;
  for (int r = 0; r < reps; ++r) {
    for (int i = threadIdx.x; i < count_vec; i += blockDim.x) {
      u32 a, b, c, d;
      asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(buf + start_vec + i));
      acc ^= a ^ b ^ c ^ d;
    }
  }
  return acc;
}
extern "C" __global__ void __launch_bounds__(128, 1)
sm_die_probe(const uint4* buf0, const uint4* buf1, int slice_vecs, int reps, int num_sms,
             u32* bar0, u32* bar1, u32* out_smid, u64* out_dt0, u64* out_dt1,
             u32* out_nsmid, u32* sink) {
  u32 sm, nsm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  asm volatile("mov.u32 %0, %%nsmid;" : "=r"(nsm));
  int start_vec = (int)blockIdx.x * slice_vecs;
  if (threadIdx.x == 0) {
    out_smid[blockIdx.x] = sm;
    if (blockIdx.x == 0) out_nsmid[0] = nsm;
    atomicAdd(bar0, 1u);
    while (ld_acq_u32(bar0) < (u32)num_sms) {}
  }
  __syncthreads();
  u64 t0 = gtimer();
  u32 s0 = stream_slice(buf0, start_vec, slice_vecs, reps);
  __syncthreads();
  u64 dt0 = gtimer() - t0;
  if (threadIdx.x == 0) {
    atomicAdd(bar1, 1u);
    while (ld_acq_u32(bar1) < (u32)num_sms) {}
  }
  __syncthreads();
  u64 t1 = gtimer();
  u32 s1 = stream_slice(buf1, start_vec, slice_vecs, reps);
  __syncthreads();
  u64 dt1 = gtimer() - t1;
  if (threadIdx.x == 0) {
    out_dt0[blockIdx.x] = dt0;
    out_dt1[blockIdx.x] = dt1;
  }
  if ((s0 ^ s1) == 0xdeadbeefu) sink[blockIdx.x] = s0 ^ s1;
}
"""


def _alloc_single_die(nbytes: int, device_index: int, die: int):
    """Allocate a contiguous buffer pinned to one locality domain ``die``."""
    cuda = _driver()
    nbytes = -(-nbytes // CHUNK) * CHUNK
    base = int(_checked(cuda.cuMemAddressReserve(nbytes, CHUNK, 0, 0), "cuMemAddressReserve"))
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    prop.location.localized.deviceId = device_index
    prop.location.localized.localityDomainId = die
    handle = _checked(cuda.cuMemCreate(nbytes, prop, 0), "cuMemCreate")
    _checked(cuda.cuMemMap(base, nbytes, 0, handle, 0), "cuMemMap")
    access = cuda.CUmemAccessDesc()
    access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device_index
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _checked(cuda.cuMemSetAccess(base, nbytes, [access], 1), "cuMemSetAccess")
    return base, nbytes, handle


def _free_single_die(base: int, nbytes: int, handle) -> None:
    cuda = _driver()
    cuda.cuMemUnmap(base, nbytes)
    cuda.cuMemRelease(handle)
    cuda.cuMemAddressFree(base, nbytes)


def sm_die_map(device: torch.device) -> Optional[torch.Tensor]:
    """Return an int32 device table mapping ``%smid -> (die_cta << 1) | die`` (cached per GPU).

    Probes each physical SM's streaming HBM read time to die-0 vs die-1 memory once per device
    (outside CUDA-graph capture). Returns None on a single-die GPU, if SM counts are asymmetric,
    or if locality separation is not observed.
    """
    device = torch.device(device)
    torch.cuda.init()
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _SM_DIE_MAP:
        return _SM_DIE_MAP[index]
    if _locality_domains(index) < 2:
        _SM_DIE_MAP[index] = None
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("die_local.sm_die_map must be initialized outside CUDA-graph capture")
    num_sms = torch.cuda.get_device_properties(index).multi_processor_count
    if num_sms <= 0 or num_sms % 2 != 0:
        _SM_DIE_MAP[index] = None
        return None
    from cuda.bindings import nvrtc

    cuda = _driver()
    major, minor = torch.cuda.get_device_capability(index)
    prog = _checked(
        nvrtc.nvrtcCreateProgram(_SM_PROBE_SRC.encode(), b"sm_die_probe.cu", 0, [], []),
        "nvrtcCreate",
    )
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device"]
    st = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(st[0]) != 0:
        n = _checked(nvrtc.nvrtcGetProgramLogSize(prog), "nvrtcLogSize")
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(
            "die_local sm_die_probe compile failed:\n" + log.decode(errors="replace")
        )
    n = _checked(nvrtc.nvrtcGetCUBINSize(prog), "nvrtcCubinSize")
    cubin = b" " * n
    _checked(nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcCubin")

    probe_bytes = 256 << 20  # 256 MiB per die (> L2 cache), disjoint slice per SM
    slice_vecs = (probe_bytes // 16) // num_sms
    reps = 4
    b0 = b1 = None
    mod = None
    with torch.cuda.device(index):
        try:
            b0 = _alloc_single_die(probe_bytes, index, 0)
            b1 = _alloc_single_die(probe_bytes, index, 1)
            mod = _checked(cuda.cuModuleLoadData(cubin), "cuModuleLoadData")
            fn = _checked(cuda.cuModuleGetFunction(mod, b"sm_die_probe"), "cuModuleGetFunction")
            # Force 1 CTA per SM via 128 KiB dynamic shared memory (> half of SMEM capacity).
            dyn_smem = 131072
            _checked(
                cuda.cuFuncSetAttribute(
                    fn,
                    cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    dyn_smem,
                ),
                "cuFuncSetAttribute",
            )
            bar0 = torch.zeros(1, dtype=torch.int32, device=device)
            bar1 = torch.zeros(1, dtype=torch.int32, device=device)
            out_smid = torch.empty(num_sms, dtype=torch.int32, device=device)
            out_dt0 = torch.empty(num_sms, dtype=torch.int64, device=device)
            out_dt1 = torch.empty(num_sms, dtype=torch.int64, device=device)
            out_nsmid = torch.zeros(1, dtype=torch.int32, device=device)
            sink = torch.zeros(num_sms, dtype=torch.int32, device=device)
            stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
            vp, ii = ctypes.c_void_p, ctypes.c_int
            args = (
                b0[0],
                b1[0],
                slice_vecs,
                reps,
                num_sms,
                bar0.data_ptr(),
                bar1.data_ptr(),
                out_smid.data_ptr(),
                out_dt0.data_ptr(),
                out_dt1.data_ptr(),
                out_nsmid.data_ptr(),
                sink.data_ptr(),
            )
            types_ = (vp, vp, ii, ii, ii, vp, vp, vp, vp, vp, vp, vp)
            cfg = cuda.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = num_sms, 1, 1
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
            cfg.sharedMemBytes = dyn_smem
            cfg.hStream = stream
            cfg.numAttrs = 0
            _checked(cuda.cuLaunchKernelEx(cfg, fn, (args, types_), 0), "cuLaunchKernelEx")
            torch.cuda.synchronize(device)
            smids = out_smid.cpu().tolist()
            dt0s = out_dt0.cpu().tolist()
            dt1s = out_dt1.cpu().tolist()
            nsmid = int(out_nsmid.cpu().item())
        finally:
            if mod is not None:
                cuda.cuModuleUnload(mod)
            if b0 is not None:
                _free_single_die(*b0)
            if b1 is not None:
                _free_single_die(*b1)

    if len(set(smids)) != num_sms:
        logger.warning(
            f"[musespark_open] die_local sm_die_map: non-unique smids ({len(set(smids))}/{num_sms})"
        )
        _SM_DIE_MAP[index] = None
        return None
    die0 = sorted(s for s, t0, t1 in zip(smids, dt0s, dt1s) if t0 < t1)
    die1 = sorted(s for s, t0, t1 in zip(smids, dt0s, dt1s) if t0 >= t1)
    ratios = sorted(max(t0, t1) / max(min(t0, t1), 1) for t0, t1 in zip(dt0s, dt1s))
    med_sep = ratios[len(ratios) // 2]
    if min(len(die0), len(die1)) < num_sms // 4 or med_sep < 1.10:
        logger.warning(
            f"[musespark_open] die_local sm_die_map: bad separation "
            f"(die0={len(die0)}, die1={len(die1)}, med_sep={med_sep:.3f}x, "
            f"dt0_med={sorted(dt0s)[num_sms // 2]}, dt1_med={sorted(dt1s)[num_sms // 2]}); disabling"
        )
        _SM_DIE_MAP[index] = None
        return None
    table_len = max(nsmid, max(smids) + 1)
    host = [-1] * table_len
    n0, n1 = len(die0), len(die1)
    for idx, s in enumerate(die0):
        host[s] = (n0 << 16) | (idx << 1) | 0
    for idx, s in enumerate(die1):
        host[s] = (n1 << 16) | (idx << 1) | 1
    table = torch.tensor(host, dtype=torch.int32, device=device)
    _SM_DIE_MAP[index] = table
    logger.info(
        f"[musespark_open] die_local sm_die_map: {num_sms} SMs ({n0} die0 [{die0[0]}..{die0[-1]}], "
        f"{n1} die1 [{die1[0]}..{die1[-1]}], nsmid={nsmid}, med_sep={med_sep:.2f}x)"
    )
    return table


#: The tile-8 expert cubins (by the trtllm-gen function name the override hook looks up) and the md5 of their die-local
#: builds (FC1 and FC2). Every other cubin of the override directory is the embedded one.
DIE_LOCAL_CUBINS = {
    "fc1": (
        "Bmm_E2m1_E2m1E2m1_Fp32_Ab16_Bb16_Cb16_t128x8x512u2_s5_et128x8_m128x8x64_c1x1x1_rM_TN_transOut_"
        "schPd2x1x2x3_biasFp32M_bN_tma_tmaSf_rgTma_clmp_swiGlu_dynB_sm100f.cubin",
        "5a5d259092de7c1ec4141fe3cfdb7fb4",
    ),
    "fc2": (
        "Bmm_Bfloat16_E2m1E2m1_Fp32_Ab16_Bb16_t128x8x512u2_s5_et128x8_m128x8x128_c1x1x1_rM_TN_transOut_"
        "schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm107a.cubin",
        "88a74064654628820bc0a0c3d1558031",
    ),
}


def override_check(mode: str = _MODE, override_dir: Optional[str] = None) -> list:
    """Problems with the die-local setup for ``mode`` (empty list = consistent).

    A die-alternating stack read by a stock (non die-local) cubin is still correct but slower; the die-local cubins
    on stock stacks are correct too (claim order only). Both mismatches are reported here so a setup that sets only
    one half is visible in the log."""
    if override_dir is None:
        override_dir = os.environ.get("TLLM_BMM_CUBIN_OVERRIDE_DIR", "")
    wanted = {"fc1": ("fc1",), "fc12": ("fc1", "fc2")}.get(mode, ())
    if not wanted:
        return []
    if not override_dir:
        return [
            f"MUSESPARK_OPEN_DIE_LOCAL_EXPERTS={mode} without TLLM_BMM_CUBIN_OVERRIDE_DIR: the stock cubins read "
            f"the die-alternating stacks (correct, slower)"
        ]
    problems = []
    for gemm in wanted:
        name, md5 = DIE_LOCAL_CUBINS[gemm]
        path = os.path.join(override_dir, name[0].upper() + name[1:])
        try:
            with open(path, "rb") as f:
                got = hashlib.md5(f.read(), usedforsecurity=False).hexdigest()
        except OSError:
            problems.append(
                f"{gemm.upper()} tile-8 cubin missing in {override_dir} (stock cubin on die-alternating "
                f"stacks)"
            )
            continue
        if got != md5:
            problems.append(
                f"{gemm.upper()} tile-8 cubin in {override_dir} is md5 {got}, not the die-local build "
                f"{md5}"
            )
    return problems


def describe() -> str:
    problems = override_check()
    return (
        f"die_local_experts={_MODE or 'off'}: {STATS['tensors']} stacks, {STATS['bytes'] / 2**30:.2f} GiB in "
        f"die-alternating 2 MiB chunks ({', '.join(NAMES) or 'none'}); override "
        f"{'consistent' if not problems else 'WARNING: ' + '; '.join(problems)}"
    )


def shadow_compare(run, outputs, e2p) -> None:
    """Debug: re-run ``run()`` with the stock cubins and compare its computed rows with ``outputs``' (eager only)."""
    if torch.cuda.is_current_stream_capturing():
        return
    rows = e2p[e2p >= 0].long()
    ours = outputs[0][rows].clone()
    saved = os.environ.pop("TLLM_BMM_CUBIN_OVERRIDE_DIR", None)
    try:
        stock = run()[0][rows]
    finally:
        if saved is not None:
            os.environ["TLLM_BMM_CUBIN_OVERRIDE_DIR"] = saved
    differing = int((ours.view(torch.int16) != stock.view(torch.int16)).sum())
    SHADOW_STATS["calls"] += 1
    SHADOW_STATS["differing_calls"] += differing > 0
    SHADOW_STATS["differing_elements"] += differing
    if differing or SHADOW_STATS["calls"] % 2000 == 1:
        logger.info(
            f"[die_local_shadow] call {SHADOW_STATS['calls']}: rows {rows.numel()} differing elements {differing} of "
            f"{ours.numel()}; totals calls {SHADOW_STATS['calls']} differing calls {SHADOW_STATS['differing_calls']} "
            f"elements {SHADOW_STATS['differing_elements']} (override {saved or 'unset'})"
        )


SHADOW_STATS = {"calls": 0, "differing_calls": 0, "differing_elements": 0}


def _shadow_totals():
    if SHADOW:
        logger.info(
            f"[die_local_shadow] TOTAL calls {SHADOW_STATS['calls']} differing calls "
            f"{SHADOW_STATS['differing_calls']} elements {SHADOW_STATS['differing_elements']}"
        )


atexit.register(_shadow_totals)
