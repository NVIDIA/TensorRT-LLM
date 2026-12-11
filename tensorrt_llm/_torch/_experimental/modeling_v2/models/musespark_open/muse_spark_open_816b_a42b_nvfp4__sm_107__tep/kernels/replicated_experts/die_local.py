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
import os
import weakref
from typing import Optional

import torch

from tensorrt_llm.logger import logger

_MODE = os.environ.get("MUSESPARK_OPEN_DIE_LOCAL_EXPERTS", "").strip().lower()
if _MODE not in ("", "0", "off", "fc1", "fc12"):
    raise ValueError(f"MUSESPARK_OPEN_DIE_LOCAL_EXPERTS={_MODE!r}: expected fc1, fc12 or unset")
SHADOW = os.environ.get("MUSESPARK_OPEN_DIE_LOCAL_SHADOW", "") == "1"

#: Stacked tensors placed die-alternating, per mode (the NVFP4 leaf's names).
NAMES = {
    "fc1": ("w3_w1_weight", "w3_w1_weight_scale"),
    "fc12": ("w3_w1_weight", "w3_w1_weight_scale", "w2_weight", "w2_weight_scale"),
}.get(_MODE, ())

CHUNK = 2 << 20
_LIVE = {}  # base -> (nbytes, handles): every live range (debug / accounting)
STATS = {"tensors": 0, "bytes": 0}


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


def describe() -> str:
    return (
        f"die_local_experts={_MODE or 'off'}: {STATS['tensors']} stacks, {STATS['bytes'] / 2**30:.2f} GiB in "
        f"die-alternating 2 MiB chunks ({', '.join(NAMES) or 'none'})"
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
