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
# FORKED_FROM: tensorrt_llm/_torch/moe/fused_moe/mega_moe/megamoe_die_placement.py@0d95ec46cc
"""Die-major weight placement for the die-aware MegaMoE kernel (upstream ``n_split``), and the die census.

Placement. :func:`place_die_major` turns a contiguous ``(E, N, ...)`` expert tensor into a ``(2E, N / 2, ...)``
tensor whose entry ``h * E + e`` holds rows ``[h * N / 2, (h + 1) * N / 2)`` of expert ``e``, with half ``h``
(entries ``[h * E, (h + 1) * E)``) in die ``h``'s HBM. The two halves are one virtual-address range: one reservation
of two granularity-rounded spans, span ``h`` backed by a physical allocation on locality domain ``h``
(``CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN``), the tensor based so half 0 ends on the span boundary. Placement is
verified with ``CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL``. It is a byte permutation: the same bytes, no copy kept
(the caller drops the expert-major tensor), plus at most one granule of padding per half. For the NVFP4 weight scale
factors (the 128x4 swizzle whose 128-row blocks are outermost) a row half is the first / second half of each expert's
bytes, which needs ``N % 256 == 0``.

Census. The kernel reads its die from ``%smid`` as ``(smid >> 1) & 1``. :func:`ensure_die_census` checks that formula
once per device against the driver's own split: a CUDA C++ census kernel (NVRTC) records the SM ids it lands on when
launched on each locality domain's green-context stream. On any mismatch the kernel bakes an SM -> die table instead
(:func:`current_die_table_words`). A wrong die would cost locality only, never correctness.
"""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from tensorrt_llm.logger import logger

__all__ = [
    "DiePlacementError",
    "current_die_table_words",
    "die_census_report",
    "ensure_die_census",
    "locality_ordinal",
    "place_die_major",
    "split_halves_reference",
]

_ATTR_LOCALITY_DOMAIN_ORDINAL = 22  # CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL (cuda.h)
_DIES = 2


class DiePlacementError(RuntimeError):
    """The die-major placement could not be built or verified; the caller keeps the expert-major layout."""


def _chk(result, name: str):
    driver_result, *outputs = result
    code = int(driver_result)
    if code != 0:
        raise DiePlacementError(f"{name} failed (CUresult={code})")
    if not outputs:
        return None
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


@lru_cache(maxsize=1)
def _libcuda() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuPointerGetAttribute.restype = ctypes.c_int
    lib.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
    return lib


def locality_ordinal(ptr: int) -> Optional[int]:
    """0 / 1 = localized on that die, -1 = not localized (interleaved), None = the query failed."""
    value = ctypes.c_int(-99)
    rc = _libcuda().cuPointerGetAttribute(
        ctypes.byref(value),
        ctypes.c_int(_ATTR_LOCALITY_DOMAIN_ORDINAL),
        ctypes.c_ulonglong(int(ptr)),
    )
    return int(value.value) if rc == 0 else None


def _prop(cuda, device: int, die: int):
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    prop.location.id = (int(device) & 0xFF) | ((int(die) & 0xFF) << 8)
    return prop


@lru_cache(maxsize=8)
def _granularity(device: int) -> int:
    import cuda.bindings.driver as cuda

    flag = cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    granularity = int(
        _chk(
            cuda.cuMemGetAllocationGranularity(_prop(cuda, device, 0), flag),
            "cuMemGetAllocationGranularity",
        )
    )
    if granularity <= 0 or granularity & (granularity - 1):
        raise DiePlacementError(f"unexpected allocation granularity {granularity}")
    return granularity


class _DieMajorAllocation:
    """One VA reservation of two spans, span ``h`` on die ``h``; exposes the bytes to torch and owns the mappings.

    torch keeps this object alive for as long as any tensor viewing the bytes lives (``__cuda_array_interface__``),
    and the mappings are released when it is collected.
    """

    def __init__(self, device: int, span: int) -> None:
        import cuda.bindings.driver as cuda

        self.device = device
        self.span = span
        self.va = 0
        self.handles: List = []
        self.mapped: List[Tuple[int, int]] = []
        granularity = _granularity(device)
        try:
            self.va = int(
                _chk(
                    cuda.cuMemAddressReserve(2 * span, granularity, cuda.CUdeviceptr(0), 0),
                    "cuMemAddressReserve",
                )
            )
            for die in range(_DIES):
                handle = _chk(
                    cuda.cuMemCreate(span, _prop(cuda, device, die), 0), f"cuMemCreate(die {die})"
                )
                self.handles.append(handle)
                _chk(
                    cuda.cuMemMap(cuda.CUdeviceptr(self.va + die * span), span, 0, handle, 0),
                    "cuMemMap",
                )
                self.mapped.append((die * span, span))
            access = cuda.CUmemAccessDesc()
            access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            access.location.id = device
            access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _chk(
                cuda.cuMemSetAccess(cuda.CUdeviceptr(self.va), 2 * span, [access], 1),
                "cuMemSetAccess",
            )
        except BaseException:
            self._release()
            raise
        self.__cuda_array_interface__ = {
            "shape": (2 * span,),
            "typestr": "|u1",
            "data": (self.va, False),
            "version": 2,
            "strides": None,
        }

    def _release(self) -> None:
        try:
            import cuda.bindings.driver as cuda

            for offset, size in self.mapped:
                cuda.cuMemUnmap(cuda.CUdeviceptr(self.va + offset), size)
            for handle in self.handles:
                cuda.cuMemRelease(handle)
            if self.va:
                cuda.cuMemAddressFree(cuda.CUdeviceptr(self.va), 2 * self.span)
        except Exception:  # noqa: BLE001 - teardown (the context may be gone at interpreter exit)
            pass
        self.mapped, self.handles, self.va = [], [], 0

    def __del__(self) -> None:
        if not self.va:
            return
        try:
            if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                # The last tensor view is gone, but kernels that read it may still be in flight.
                torch.cuda.synchronize(self.device)
            else:
                return  # never unmap under capture: leak instead
        except Exception:  # noqa: BLE001
            pass
        self._release()


def split_halves_reference(t: torch.Tensor) -> torch.Tensor:
    """The die-major ``(2E, N / 2, ...)`` layout of a contiguous ``(E, N, ...)`` tensor, in plain memory (tests)."""
    experts, rows = int(t.shape[0]), int(t.shape[1])
    if rows % 2:
        raise ValueError(f"cannot halve {rows} rows")
    halves = t.reshape(experts, 2, rows // 2, *t.shape[2:]).transpose(0, 1)
    return halves.reshape(2 * experts, rows // 2, *t.shape[2:]).contiguous()


@dataclass
class PlacementInfo:
    """What :func:`place_die_major` built, for logs and the gates' placement checks."""

    shape: Tuple[int, ...]
    nbytes_half: int
    span: int
    pad: int
    ordinals: List[Optional[int]] = field(default_factory=list)
    want: List[int] = field(default_factory=list)
    # The owner of the mappings; holders keep it to pin the bytes' lifetime explicitly (torch also holds it).
    allocation: Optional[object] = field(default=None, repr=False)

    @property
    def placement_ok(self) -> bool:
        return self.ordinals == self.want


def place_die_major(t: torch.Tensor, *, verify: bool = True) -> Tuple[torch.Tensor, PlacementInfo]:
    """Copy the contiguous ``(E, N, ...)`` CUDA tensor ``t`` into a die-major ``(2E, N / 2, ...)`` tensor, half ``h``
    on die ``h`` (module docstring). Raises :class:`DiePlacementError` when the placement cannot be built or verified
    (nothing is left allocated then)."""
    if not t.is_cuda or not t.is_contiguous() or t.dim() < 2:
        raise DiePlacementError(
            f"die-major placement needs a contiguous CUDA (E, N, ...) tensor, got {tuple(t.shape)} "
            f"stride {t.stride()} on {t.device}"
        )
    experts, rows = int(t.shape[0]), int(t.shape[1])
    if rows % 2:
        raise DiePlacementError(f"cannot halve {rows} rows")
    device = t.device.index if t.device.index is not None else torch.cuda.current_device()
    nbytes = t.numel() * t.element_size()
    nbytes_half = nbytes // 2
    granularity = _granularity(device)
    span = (nbytes_half + granularity - 1) // granularity * granularity
    pad = span - nbytes_half
    if pad % 128:
        raise DiePlacementError(f"front pad {pad} B is not 128-B aligned")
    allocation = _DieMajorAllocation(device, span)
    raw = torch.as_tensor(allocation, device=torch.device("cuda", device))
    if raw.data_ptr() != allocation.va:
        raise DiePlacementError("torch did not alias the reserved VA")
    half_shape = (rows // 2,) + tuple(t.shape[2:])
    out = raw[pad : pad + 2 * nbytes_half].view(t.dtype).view((2 * experts,) + half_shape)
    source = t.view((experts, 2) + half_shape)
    for half in range(_DIES):
        out[half * experts : (half + 1) * experts].copy_(source[:, half])
    info = PlacementInfo(
        shape=tuple(out.shape), nbytes_half=nbytes_half, span=span, pad=pad, allocation=allocation
    )
    if verify:
        torch.cuda.synchronize(device)
        probes = (
            (allocation.va + pad, 0),
            (allocation.va + span - 1, 0),
            (allocation.va + span, 1),
            (allocation.va + span + nbytes_half - 1, 1),
        )
        info.ordinals = [locality_ordinal(address) for address, _ in probes]
        info.want = [die for _, die in probes]
        if not info.placement_ok:
            raise DiePlacementError(
                f"locality ordinals {info.ordinals} != wanted {info.want} for a die-major {info.shape} tensor"
            )
    return out, info


# ---------------------------------------------------------------------------------------------------------------------
# Die census
# ---------------------------------------------------------------------------------------------------------------------

_CENSUS_SOURCE = r"""
__device__ int pdie_census_rec[1024];

extern "C" __global__ void pdie_census()
{
    extern __shared__ char smem[];
    if (threadIdx.x == 0)
    {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        pdie_census_rec[blockIdx.x] = static_cast<int>(smid);
        smem[0] = 1;
        long long const start = clock64();
        while (clock64() - start < 200000)
        {
        }
    }
}
"""
_CENSUS_SMEM = 160 << 10
_CENSUS_LOCK = threading.Lock()
_DIE_TABLES: Dict[int, Optional[Tuple[int, ...]]] = {}
_CENSUS_REPORTS: Dict[int, dict] = {}


def _compile_census(device: int):
    import cuda.bindings.driver as cuda
    import cuda.bindings.nvrtc as nvrtc

    props = torch.cuda.get_device_properties(device)
    errors = []
    for arch in (f"sm_{props.major}{props.minor}a", f"sm_{props.major}{props.minor}", "compute_90"):
        program = _chk(
            nvrtc.nvrtcCreateProgram(_CENSUS_SOURCE.encode(), b"pdie_census.cu", 0, [], []),
            "nvrtcCreateProgram",
        )
        try:
            (rc,) = nvrtc.nvrtcCompileProgram(program, 1, [f"--gpu-architecture={arch}".encode()])
            if int(rc) != 0:
                size = _chk(nvrtc.nvrtcGetProgramLogSize(program), "nvrtcGetProgramLogSize")
                log = b" " * int(size)
                nvrtc.nvrtcGetProgramLog(program, log)
                errors.append(f"{arch}: {log.decode(errors='replace').strip()[-200:]}")
                continue
            if arch.startswith("sm_"):
                size = _chk(nvrtc.nvrtcGetCUBINSize(program), "nvrtcGetCUBINSize")
                image = b" " * int(size)
                _chk(nvrtc.nvrtcGetCUBIN(program, image), "nvrtcGetCUBIN")
            else:
                size = _chk(nvrtc.nvrtcGetPTXSize(program), "nvrtcGetPTXSize")
                image = b" " * int(size)
                _chk(nvrtc.nvrtcGetPTX(program, image), "nvrtcGetPTX")
            image_buffer = ctypes.create_string_buffer(image, len(image))
            module = _chk(cuda.cuModuleLoadData(ctypes.addressof(image_buffer)), "cuModuleLoadData")
            function = _chk(cuda.cuModuleGetFunction(module, b"pdie_census"), "cuModuleGetFunction")
            record, record_bytes = _chk(
                cuda.cuModuleGetGlobal(module, b"pdie_census_rec"), "cuModuleGetGlobal"
            )
            _chk(
                cuda.cuFuncSetAttribute(
                    function,
                    cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    _CENSUS_SMEM,
                ),
                "cuFuncSetAttribute",
            )
            return module, function, int(record), int(record_bytes), arch
        finally:
            nvrtc.nvrtcDestroyProgram(program)
    raise DiePlacementError("NVRTC could not build the die census: " + "; ".join(errors))


def _census_smids(function, record: int, grid: int, stream: torch.cuda.Stream) -> List[int]:
    import cuda.bindings.driver as cuda

    if grid > 1024:
        raise DiePlacementError(f"census grid {grid} exceeds its 1024-entry record")
    _chk(cuda.cuMemsetD32(cuda.CUdeviceptr(record), 0xFFFFFFFF, grid), "cuMemsetD32")
    _chk(
        cuda.cuLaunchKernel(
            function, grid, 1, 1, 128, 1, 1, _CENSUS_SMEM, cuda.CUstream(stream.cuda_stream), 0, 0
        ),
        "cuLaunchKernel",
    )
    out = torch.empty(
        grid, dtype=torch.int32, device=torch.device("cuda", torch.cuda.current_device())
    )
    stream.synchronize()
    _chk(
        cuda.cuMemcpyDtoD(cuda.CUdeviceptr(out.data_ptr()), cuda.CUdeviceptr(record), 4 * grid),
        "cuMemcpyDtoD",
    )
    torch.cuda.synchronize()
    return [int(v) for v in out.cpu().tolist() if v >= 0]


def _run_census(device: int) -> dict:
    """Green-context census of the SM -> die map on ``device`` (module docstring)."""
    from tensorrt_llm._torch import locality_domain_utils as ldu

    from .megamoe_die_aware import die_of_smid_formula, die_table_words

    report: dict = {"device": device}
    with torch.cuda.device(device):
        ldu.initialize_locality_domain_resources()
        _, function, record, _, arch = _compile_census(device)
        report["arch"] = arch
        green: Dict[int, List[int]] = {}
        for die in range(_DIES):
            counts = ldu.get_locality_domain_compute_sm_counts(die)
            grid = int(counts[0]) if counts else 64
            smids: set = set()
            for _ in range(3):
                smids.update(
                    _census_smids(function, record, grid, ldu.get_locality_domain_stream(die))
                )
            green[die] = sorted(smids)
        report["green_sm_counts"] = {die: len(smids) for die, smids in green.items()}
        overlap = sorted(set(green[0]) & set(green[1]))
        if overlap or not green[0] or not green[1]:
            raise DiePlacementError(
                f"green-context census is inconsistent (overlap {overlap[:8]}, sizes "
                f"{report['green_sm_counts']})"
            )
        mismatches = sorted(
            smid
            for die, smids in green.items()
            for smid in smids
            if die_of_smid_formula(smid) != die
        )
        report["formula_mismatches"] = mismatches
        die_of_sm = [die_of_smid_formula(smid) for smid in range(256)]
        for die, smids in green.items():
            for smid in smids:
                die_of_sm[smid] = die
        report["table_words"] = die_table_words(die_of_sm) if mismatches else None
    return report


def ensure_die_census(device: Optional[int] = None) -> Optional[Tuple[int, ...]]:
    """Run the die census once per device; returns the SM -> die table words (None: the formula holds).

    A census that cannot run (no green contexts, no NVRTC) keeps the formula, which was verified on VR200 (200 / 200
    green-split SMs) and only affects locality if wrong; the reason is logged once.
    """
    device = torch.cuda.current_device() if device is None else int(device)
    with _CENSUS_LOCK:
        if device in _DIE_TABLES:
            return _DIE_TABLES[device]
        try:
            report = _run_census(device)
        except Exception as exc:  # noqa: BLE001 - the census is a check; the formula stays the safe default
            report = {
                "device": device,
                "error": f"{type(exc).__name__}: {exc}",
                "table_words": None,
            }
            logger.warning(
                f"[MegaMoE die-aware] die census unavailable on device {device} ({report['error']}); "
                "the kernel reads the die as (smid >> 1) & 1."
            )
        else:
            if report["table_words"] is None:
                logger.info(
                    f"[MegaMoE die-aware] die census on device {device}: (smid >> 1) & 1 matches the "
                    f"locality-domain split on {sum(report['green_sm_counts'].values())} SMs."
                )
            else:
                logger.warning(
                    f"[MegaMoE die-aware] die census on device {device}: (smid >> 1) & 1 disagrees on SMs "
                    f"{report['formula_mismatches'][:16]}; the kernel bakes the census's SM -> die table."
                )
        _CENSUS_REPORTS[device] = report
        _DIE_TABLES[device] = report["table_words"]
        return _DIE_TABLES[device]


def current_die_table_words(device: Optional[int] = None) -> Optional[Tuple[int, ...]]:
    """The census's SM -> die table for ``device`` (None: the formula, also before any census ran)."""
    device = torch.cuda.current_device() if device is None else int(device)
    return _DIE_TABLES.get(device)


def die_census_report(device: Optional[int] = None) -> Optional[dict]:
    """The census report for ``device``, or None before it ran."""
    device = torch.cuda.current_device() if device is None else int(device)
    return _CENSUS_REPORTS.get(device)


def sf_halves_are_contiguous(rows: int) -> bool:
    """Whether a row half of a 128x4-swizzled NVFP4 scale tensor is one contiguous byte range per expert."""
    return rows % 256 == 0


def check_split_rows(name: str, rows: int, cluster_feature_tile: int) -> Optional[str]:
    """Why ``rows`` weight rows cannot be split by die, or None."""
    if rows % 2:
        return f"{name} has an odd row count {rows}"
    if (rows // 2) % cluster_feature_tile:
        return (
            f"{name} half ({rows // 2} rows) is not whole {cluster_feature_tile}-row cluster tiles"
        )
    if not sf_halves_are_contiguous(rows):
        return f"{name} rows {rows} do not split the 128-row scale-factor blocks evenly"
    return None


def describe_infos(infos: Sequence[PlacementInfo]) -> str:
    return ", ".join(f"{info.shape} pad {info.pad}" for info in infos)
