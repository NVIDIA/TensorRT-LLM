# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVLink Switch Hardware-Multicast-Store (`multimem.st`) Lamport AllReduce kernels for Qwen3.8
decode on GB300 NVL72 (SM103, NVSwitch4).

Targets all 102 per-step decode collectives at TEP4 (`world=4, K=1536`) and TEP8 (`world=8, K=768`):
  1. `TepNvlsGemvAr` (`build_gemv_ar` / `nvls_gemv_ar`):
     51x fused decode BF16 GEMV + NVLS hardware-multicast Lamport AllReduce (`M in 1..4, N=2560`).
  2. `TepNvlsFinar` (`build_finar` / `nvls_finar`):
     48x fused MoE finalize (+ optional FP32 shared-expert quarter) + NVLS multicast Lamport AR
     (`M in 1..64, top_k=10, N=2560`).
  3. `TepNvlsTpSum` (`build_tp_sum` / `nvls_tp_sum`):
     3x draft MoE / plain TP sum via NVLS multicast Lamport AR (`M in 1..64, N=2560`).

Why `multimem.st` Lamport (and NOT `multimem.ld_reduce` SHARP) at 5-20 KB decode payloads:
  Measured on real 2-node 8-GPU GB300 MNNVL (`-N 2 --segment=2`):
    - Bare 1-CTA NVLS multicast barrier (`multimem.red.release.sys.global.add.u32` +
      `ld.acquire.sys`) alone takes 3.053 us/call (311.4 us / 102x; identical 3.054 us at 512 MiB
      recommended granularity), already 97% of a full P2P Lamport AllReduce (3.139 us/call).
    - 1-shot `multimem.ld_reduce.v4.bf16x2.acc::f32` adds a pull-reduce RTT -> 8.344 us/call (2.66x
      slower than P2P Lamport, and introduces 1-ULP diffs on 24.4% of lanes).
    - 1-shot `multimem.ld_reduce.v4.f32` is bitwise exact but takes 9.525 us/call (3.03x slower);
      fused into 51L GEMV (even with a 1-flag GPU-then-NVLS tree barrier) it takes 496.3 us vs
      227.3 us for T5 (2.18x slower); fused into 48L TepFinar it takes 538.1 us vs 166.5 us (3.23x).
    - 2-shot `ld_reduce + multimem.st` takes 19.79 us/call (6.30x slower); 1-RTT `multimem.red`
      push-reduce takes 12.20 us/call (3.89x slower).
  By contrast, replacing the `(world - 1)` P2P unicast stores in Lamport with ONE hardware
  multicast store (`multimem.st.global.{v2,v4}.bf16x2`, matching CUTLASS `SM90_MULTIMEM_ST_BF16x8`)
  into a shared `cuMulticastCreate` NVLS aperture preserves Lamport's single half-RTT data flight
  (zero barrier RTT, zero pull-reduce RTT), cuts per-GPU NVLink egress packets by 7x (TEP8) / 3x
  (TEP4), eliminates the peer-pointer table, and stays **bitwise identical (0 bit diffs)** to
  `tp_sum_reference` / `bf16_gemv_lamport_ar` / `TepFinar`.

Alias-free UC/MC memory-model invariant (zero `fence.proxy.alias` overhead):
  Each slot is partitioned by source rank `[slot, src_rank, ...]`.
    - Partition `src_rank == my_rank`: written ONLY via the multicast VA (`mc_ptr`) using
      `multimem.st.global`; this rank keeps its local partial in registers and NEVER
      reads or writes its own `uc_ptr[slot, my_rank]`.
    - Partitions `src_rank != my_rank`: written ONLY by remote peer `src_rank` over NVSwitch into
      this GPU's L2, and polled + self-cleaned to `-0.0` (`0x80008000`) ONLY via this GPU's local
      unicast VA (`uc_ptr`) using L1-bypass `.sys`-coherent `ld.volatile.global` /
      `st.volatile.global`.
  Because no GPU ever accesses a physical byte via both UC and MC virtual addresses, no
  `fence.proxy.alias` (which costs ~1.35 us/call on SM103) is required. Verified across 1,000x CUDA-graph replays with
  rotating per-rank GPU skew and non-multiple-of-3 seams (1, 2, 4, 5 launches) on both 2-node
  8-GPU MNNVL and 1-node 4-GPU NVLink (0 bit diffs).

Rack-wide NVSwitch resource hygiene:
  `NvlsMulticastArena` creates ONE `cuMulticastCreate` multicast group per TP instance (using
  `CU_MEM_HANDLE_TYPE_FABRIC` across nodes / NVL72 IMEX, with automatic `POSIX_FILE_DESCRIPTOR`
  fallback on single-node non-IMEX hosts) and sub-allocates disjoint 4KB-aligned slices for
  `TepNvlsGemvAr`, `TepNvlsFinar`, and `TepNvlsTpSum`.

Default-off integration switch (documented for Main Session `modeling.py` wiring):
  `TRTLLM_QWEN4_EXP_TEP_NVLS_MULTIMEM=1`
"""

from __future__ import annotations

import ctypes
import errno
import math
import os
from dataclasses import dataclass, field

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import bf16_gemv_lamport_ar as _t5
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import (
    tep_finalize_allreduce as _finar,
)

#: Default-off modeling.py integration switch name.
TEP_NVLS_MULTIMEM_ENV = "TRTLLM_QWEN4_EXP_TEP_NVLS_MULTIMEM"

HIDDEN = 2560
TOP_K = 10
SLOTS = 3
SUPPORTED_WORLDS = (4, 8)
SUPPORTED_K = (768, 1536)
GEMV_MAX_ROWS = 4
FINAR_MAX_ROWS = 64
TPSUM_MAX_ROWS = 64
FINAR_DEFAULT_CHUNK = 256
FINAR_MID_CHUNK = 1280
TPSUM_DEFAULT_CHUNK = 512
TPSUM_MID_CHUNK = 1280
SUPPORTED_CHUNKS = (256, 512, 1280)
_FINAR_SMALL_MAX = 14  # 14 * (2560 // 256) = 140 CTAs <= 148 on 152-SM GB300
_FINAR_MID_BASE = 16
_FINAR_TOTAL_ROWS = 80  # [0..15] small + [16..79] mid (64 rows)
_TPSUM_SMALL_MAX = 28  # 28 * (2560 // 512) = 140 CTAs <= 148 on 152-SM GB300
_TPSUM_MID_BASE = 28
_TPSUM_TOTAL_ROWS = 92  # [0..27] small + [28..91] mid (64 rows)
_SENTINEL_WORD = _finar._SENTINEL_WORD  # 0x80008000
_SENTINEL_U32 = 0x80008000


def nvls_multimem_enabled() -> bool:
    """Whether `TRTLLM_QWEN4_EXP_TEP_NVLS_MULTIMEM=1` is set (default off)."""
    return os.environ.get(TEP_NVLS_MULTIMEM_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _ck_cu(res, label: str = ""):
    if isinstance(res, tuple):
        err, vals = res[0], res[1:]
    else:
        err, vals = res, ()
    if err != cuda.CUresult.CUDA_SUCCESS:
        _, s = cuda.cuGetErrorString(err)
        s = s.decode() if isinstance(s, bytes) else str(s)
        raise RuntimeError(f"nvls_multimem: CUDA driver error in {label}: {err} ({s})")
    if len(vals) == 0:
        return None
    return vals[0] if len(vals) == 1 else vals


def _rw_access(dev: int) -> cuda.CUmemAccessDesc:
    d = cuda.CUmemAccessDesc()
    d.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    d.location.id = int(dev)
    d.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    return d


def is_nvls_multicast_supported(dev_id: int | None = None) -> bool:
    """Return True iff the current CUDA device supports NVLink Switch multicast (`cuMulticast*`)."""
    if not torch.cuda.is_available():
        return False
    try:
        _ck_cu(cuda.cuInit(0), "cuInit")
        if dev_id is None:
            dev_id = int(_ck_cu(cuda.cuDeviceGet(int(torch.cuda.current_device())), "cuDeviceGet"))
        val = int(
            _ck_cu(
                cuda.cuDeviceGetAttribute(
                    cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, int(dev_id)
                ),
                "MULTICAST_SUPPORTED",
            )
        )
        return val == 1
    except Exception:  # noqa: BLE001
        return False


def _choose_handle_type(dev: int, multi_node: bool):
    """Select `CU_MEM_HANDLE_TYPE_FABRIC` when supported & usable (required for multi-node MNNVL,
    and preferred on NVL72 IMEX single-node), else `POSIX_FILE_DESCRIPTOR` on single-node."""
    FABRIC = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    POSIX = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    fab_attr = int(
        _ck_cu(
            cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, dev
            ),
            "FABRIC_SUPPORTED",
        )
    )
    if fab_attr == 1:
        # Probe actual IMEX fabric allocation+export usability (guards containers without IMEX)
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = int(dev)
        prop.requestedHandleTypes = FABRIC
        probe_h = None
        try:
            gran = int(
                _ck_cu(
                    cuda.cuMemGetAllocationGranularity(
                        prop,
                        cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    ),
                    "probe_gran",
                )
            )
            probe_h = _ck_cu(cuda.cuMemCreate(gran, prop, 0), "probe_create")
            _ck_cu(cuda.cuMemExportToShareableHandle(probe_h, FABRIC, 0), "probe_export")
            return FABRIC
        except Exception:  # noqa: BLE001
            if multi_node:
                raise
        finally:
            if probe_h is not None:
                cuda.cuMemRelease(probe_h)
    if multi_node:
        raise RuntimeError(
            "nvls_multimem: multi-node NVLS requires CU_MEM_HANDLE_TYPE_FABRIC / IMEX"
        )
    return POSIX


@dataclass
class NvlsMulticastArena:
    """One shared NVLS multicast aperture (`uc_ptr` + `mc_ptr`) over a 4- or 8-rank TP group.

    Carves disjoint 4KB-aligned slices so `TepNvlsGemvAr`, `TepNvlsFinar`, and `TepNvlsTpSum`
    share ONE rack-wide NVSwitch multicast group per TP instance.
    """

    dev: int
    rank: int
    world: int
    size: int
    uc_ptr: int
    mc_ptr: int
    _uc_handle: object = field(repr=False)
    _uc_va: object = field(repr=False)
    _mc_handle: object = field(repr=False)
    _mc_va: object = field(repr=False)
    _cursor: int = 0
    _closed: bool = False

    def slice(self, nbytes: int, align: int = 4096) -> tuple[int, int]:
        """Carve a disjoint `(uc_ptr, mc_ptr)` slice of at least `nbytes` bytes."""
        if self._closed:
            raise RuntimeError("NvlsMulticastArena is already closed")
        off = _align_up(self._cursor, align)
        end = off + int(nbytes)
        if end > self.size:
            raise RuntimeError(
                f"NvlsMulticastArena exhausted: need {end} bytes, capacity {self.size} bytes"
            )
        self._cursor = end
        return self.uc_ptr + off, self.mc_ptr + off

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        steps = [
            lambda: cuda.cuMemUnmap(self._mc_va, self.size),
            lambda: cuda.cuMemAddressFree(self._mc_va, self.size),
        ]
        if hasattr(cuda, "cuMulticastUnbind"):
            steps.append(lambda: cuda.cuMulticastUnbind(self._mc_handle, self.dev, 0, self.size))
        steps.extend(
            [
                lambda: cuda.cuMemRelease(self._mc_handle),
                lambda: cuda.cuMemUnmap(self._uc_va, self.size),
                lambda: cuda.cuMemAddressFree(self._uc_va, self.size),
                lambda: cuda.cuMemRelease(self._uc_handle),
            ]
        )
        for step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001 - safe during process teardown
                pass

    def __del__(self) -> None:
        self.close()

    @classmethod
    def allocate(
        cls,
        nbytes: int,
        rank: int,
        world: int,
        dev: torch.device,
        *,
        multi_node: bool = False,
        fill_u32: int = _SENTINEL_U32,
    ) -> "NvlsMulticastArena":
        """Collectively allocate one UC+MC NVLS multicast arena over `dist.group.WORLD`."""
        import torch.distributed as dist

        assert dist.is_initialized(), "torch.distributed must be initialized"
        pg_world = dist.get_world_size()
        pg_rank = dist.get_rank()

        group = dist.group.WORLD
        dev = torch.device(dev)
        ok = torch.ones(1, dtype=torch.int32, device=dev)

        uc_handle = uc_va = mc_handle = mc_va = None
        imported_fd = None
        size = 0
        err = None
        handle_type = None
        cu_dev = None
        FABRIC = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        POSIX = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

        # Collectively agree on validation + shareable handle type BEFORE creating allocations so
        # a single-node rank that fell back to POSIX never mismatches a FABRIC-selected peer.
        pre_err = ""
        local_ht = None
        try:
            if world not in SUPPORTED_WORLDS:
                raise ValueError(f"unsupported world={world}, expected {SUPPORTED_WORLDS}")
            if pg_world != world or pg_rank != rank:
                raise RuntimeError(
                    f"NvlsMulticastArena.allocate: pg (rank={pg_rank}, world={pg_world}) "
                    f"!= (rank={rank}, world={world})"
                )
            with torch.cuda.device(dev):
                _ck_cu(cuda.cuInit(0), "cuInit")
                dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                cu_dev = int(_ck_cu(cuda.cuDeviceGet(int(dev_idx)), "cuDeviceGet"))
            if not is_nvls_multicast_supported(cu_dev):
                raise RuntimeError("CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED is 0 on this GPU")
            local_ht = int(_choose_handle_type(cu_dev, multi_node))
        except Exception as exc:  # noqa: BLE001
            pre_err = f"{type(exc).__name__}: {exc}"
        pre_gathered = [None] * pg_world
        dist.all_gather_object(pre_gathered, (local_ht, pre_err), group=group)
        pre_errs = [e for _, e in pre_gathered if e]
        if pre_errs:
            raise RuntimeError(pre_errs[0])
        hts = {ht for ht, _ in pre_gathered}
        if len(hts) == 1:
            handle_type = FABRIC if next(iter(hts)) == int(FABRIC) else POSIX
        elif not multi_node and int(POSIX) in hts:
            handle_type = POSIX
        else:
            raise RuntimeError(f"NvlsMulticastArena: incompatible handle types across ranks: {hts}")

        try:
            is_fabric = handle_type == FABRIC

            alloc_prop = cuda.CUmemAllocationProp()
            alloc_prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            alloc_prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            alloc_prop.location.id = cu_dev
            alloc_prop.requestedHandleTypes = handle_type

            uc_gran = int(
                _ck_cu(
                    cuda.cuMemGetAllocationGranularity(
                        alloc_prop,
                        cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                    ),
                    "cuMemGetAllocationGranularity",
                )
            )
            mc_prop = cuda.CUmulticastObjectProp()
            mc_prop.numDevices = world
            mc_prop.size = max(int(nbytes), uc_gran)
            mc_prop.handleTypes = int(handle_type)
            mc_prop.flags = 0
            mc_gran = int(
                _ck_cu(
                    cuda.cuMulticastGetGranularity(
                        mc_prop,
                        cuda.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM,
                    ),
                    "cuMulticastGetGranularity",
                )
            )
            align = math.lcm(uc_gran, mc_gran)
            size = _align_up(max(int(nbytes), align), align)
            mc_prop.size = size

            uc_handle = _ck_cu(cuda.cuMemCreate(size, alloc_prop, 0), "cuMemCreate")
            uc_va = _ck_cu(cuda.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve(uc)")
            _ck_cu(cuda.cuMemMap(uc_va, size, 0, uc_handle, 0), "cuMemMap(uc)")
            _ck_cu(cuda.cuMemSetAccess(uc_va, size, [_rw_access(cu_dev)], 1), "cuMemSetAccess(uc)")
            if fill_u32 == 0:
                _ck_cu(cuda.cuMemsetD8(cuda.CUdeviceptr(int(uc_va)), 0, size), "cuMemsetD8")
            else:
                _ck_cu(
                    cuda.cuMemsetD32(cuda.CUdeviceptr(int(uc_va)), int(fill_u32), size // 4),
                    "cuMemsetD32",
                )

            exported_payload = None
            if rank == 0:
                mc_handle = _ck_cu(cuda.cuMulticastCreate(mc_prop), "cuMulticastCreate")
                exported = _ck_cu(
                    cuda.cuMemExportToShareableHandle(mc_handle, handle_type, 0),
                    "cuMemExportToShareableHandle(mc)",
                )
                if is_fabric:
                    exported_payload = ("fabric", bytes(exported.data))
                else:
                    exported_payload = ("posix", os.getpid(), int(exported))
        except Exception as exc:  # noqa: BLE001 - collective vote before handle exchange
            err = exc
            ok.zero_()
            exported_payload = None

        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        torch.cuda.synchronize(dev)
        if not int(ok.item()):
            if rank == 0 and exported_payload is not None and exported_payload[0] == "posix":
                os.close(exported_payload[2])
            if mc_handle is not None:
                cuda.cuMemRelease(mc_handle)
            if uc_va is not None:
                cuda.cuMemUnmap(uc_va, size)
                cuda.cuMemAddressFree(uc_va, size)
            if uc_handle is not None:
                cuda.cuMemRelease(uc_handle)
            if err is not None:
                raise err
            raise RuntimeError("NvlsMulticastArena.allocate: preparation failed on a peer rank")

        bcast = [exported_payload]
        dist.broadcast_object_list(bcast, src=0, group=group)
        payload = bcast[0]

        try:
            if rank != 0:
                if payload[0] == "fabric":
                    mc_handle = _ck_cu(
                        cuda.cuMemImportFromShareableHandle(bytearray(payload[1]), handle_type),
                        "cuMemImportFromShareableHandle(mc fabric)",
                    )
                else:
                    _, root_pid, root_fd = payload
                    libc = ctypes.CDLL(None, use_errno=True)
                    pidfd = libc.syscall(434, int(root_pid), 0)
                    if pidfd < 0:
                        e = ctypes.get_errno()
                        raise RuntimeError(f"pidfd_open({root_pid}) failed: {os.strerror(e)}")
                    try:
                        imported_fd = libc.syscall(438, pidfd, int(root_fd), 0)
                        if imported_fd < 0:
                            e = ctypes.get_errno()
                            raise RuntimeError(
                                f"pidfd_getfd failed ({errno.errorcode.get(e, e)}): {os.strerror(e)}"
                            )
                    finally:
                        os.close(pidfd)
                    mc_handle = _ck_cu(
                        cuda.cuMemImportFromShareableHandle(imported_fd, handle_type),
                        "cuMemImportFromShareableHandle(mc posix)",
                    )
        except Exception as exc:  # noqa: BLE001
            err = exc
            ok.zero_()

        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        torch.cuda.synchronize(dev)
        if not int(ok.item()):
            if rank == 0 and payload is not None and payload[0] == "posix":
                os.close(payload[2])
            if imported_fd is not None:
                os.close(imported_fd)
            if mc_handle is not None:
                cuda.cuMemRelease(mc_handle)
            if uc_va is not None:
                cuda.cuMemUnmap(uc_va, size)
                cuda.cuMemAddressFree(uc_va, size)
            if uc_handle is not None:
                cuda.cuMemRelease(uc_handle)
            if err is not None:
                raise err
            raise RuntimeError("NvlsMulticastArena.allocate: handle import failed on a peer rank")

        # Close exported POSIX fd on rank 0 / imported fd on peers after import completes
        if rank == 0 and payload[0] == "posix":
            os.close(payload[2])
        if imported_fd is not None:
            os.close(imported_fd)

        # Phase A: every rank adds its device to the multicast object, then collectively vote
        # BEFORE binding memory (no barrier inside try: so a single-rank failure never deadlocks).
        try:
            _ck_cu(cuda.cuMulticastAddDevice(mc_handle, cu_dev), "cuMulticastAddDevice")
        except Exception as exc:  # noqa: BLE001
            err = exc
            ok.zero_()

        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        torch.cuda.synchronize(dev)
        if not int(ok.item()):
            if mc_handle is not None:
                cuda.cuMemRelease(mc_handle)
            if uc_va is not None:
                cuda.cuMemUnmap(uc_va, size)
                cuda.cuMemAddressFree(uc_va, size)
            if uc_handle is not None:
                cuda.cuMemRelease(uc_handle)
            if err is not None:
                raise err
            raise RuntimeError("NvlsMulticastArena.allocate: cuMulticastAddDevice failed on a peer")

        # Phase B: bind physical unicast memory and map the multicast VA.
        mc_bound = False
        try:
            if hasattr(cuda, "cuMulticastBindMem_v2"):
                _ck_cu(
                    cuda.cuMulticastBindMem_v2(mc_handle, cu_dev, 0, uc_handle, 0, size, 0),
                    "cuMulticastBindMem_v2",
                )
            else:
                _ck_cu(
                    cuda.cuMulticastBindMem(mc_handle, 0, uc_handle, 0, size, 0),
                    "cuMulticastBindMem",
                )
            mc_bound = True
            mc_va = _ck_cu(cuda.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve(mc)")
            _ck_cu(cuda.cuMemMap(mc_va, size, 0, mc_handle, 0), "cuMemMap(mc)")
            _ck_cu(cuda.cuMemSetAccess(mc_va, size, [_rw_access(cu_dev)], 1), "cuMemSetAccess(mc)")
            torch.cuda.synchronize(dev)
        except Exception as exc:  # noqa: BLE001
            err = exc
            ok.zero_()

        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        torch.cuda.synchronize(dev)
        if not int(ok.item()):
            if mc_va is not None:
                cuda.cuMemUnmap(mc_va, size)
                cuda.cuMemAddressFree(mc_va, size)
            if mc_bound and mc_handle is not None and hasattr(cuda, "cuMulticastUnbind"):
                cuda.cuMulticastUnbind(mc_handle, cu_dev, 0, size)
            if mc_handle is not None:
                cuda.cuMemRelease(mc_handle)
            if uc_va is not None:
                cuda.cuMemUnmap(uc_va, size)
                cuda.cuMemAddressFree(uc_va, size)
            if uc_handle is not None:
                cuda.cuMemRelease(uc_handle)
            if err is not None:
                raise err
            raise RuntimeError("NvlsMulticastArena.allocate: multicast bind/map failed on a peer")

        return cls(
            dev=cu_dev,
            rank=rank,
            world=world,
            size=size,
            uc_ptr=int(uc_va),
            mc_ptr=int(mc_va),
            _uc_handle=uc_handle,
            _uc_va=uc_va,
            _mc_handle=mc_handle,
            _mc_va=mc_va,
        )


# ---------------------------------------------------------------------------- inline PTX ---
def _asm(res, operands, text, constraints, loc, ip, *, side: bool = True):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


@dsl_user_op
def _mc_st_v4_bf16x2(
    mc_addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    """16B (8x BF16) hardware NVSwitch multicast store (`multimem.st.global.v4.bf16x2`,
    matching CUTLASS `SM90_MULTIMEM_ST_BF16x8` in `copy_sm90_multimem.hpp`)."""
    _asm(
        None,
        [_v(mc_addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "multimem.st.global.v4.bf16x2 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _mc_st_v2_bf16x2(mc_addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    """8B (4x BF16) hardware NVSwitch multicast store (`multimem.st.global.v2.bf16x2`)."""
    _asm(
        None,
        [_v(mc_addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
        "multimem.st.global.v2.bf16x2 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
    )


# ---------------------------------------------------------------------------- 1. GemvAr ---
def _gemv_mcst_epilogue(
    k, sm_part, out_ptr, uc_buf, mc_buf, cur_slot, bidx, r_idx, c_local, col_global
):
    """Pack sanitized BF16 vector from SMEM, publish via ONE `multimem.st` hardware multicast
    store, poll `(world-1)` peer partitions in local UC memory, FP32 rank-order sum, store `out`,
    and self-clean polled peer slots back to `-0.0`."""
    vals = []
    for e in range(k.lamport_vec):
        base = (r_idx * Int32(k.cols_per_cta) + c_local + Int32(e)) * Int32(k.warps_per_group)
        if k.warps_per_group == 1:
            vals.append(sm_part[base])
        else:
            vals.append(_t5._add(sm_part[base], sm_part[base + Int32(1)]))
    local = [
        _t5._sanitize(_t5._pack_bf16x2(vals[2 * q], vals[2 * q + 1])) for q in range(k.n_words)
    ]

    elem_off = Int64(r_idx * Int32(k.cols_per_cta) + c_local) * Int64(2)
    slot_cta_base = (Int64(cur_slot) * Int64(k.grid_ctas) + Int64(bidx)) * Int64(
        k.world * k.peer_stride_bytes
    )
    pub_off = slot_cta_base + Int64(k.rank * k.peer_stride_bytes) + elem_off

    if k.lamport_vec == 4:
        _mc_st_v2_bf16x2(mc_buf + pub_off, local[0], local[1])
    else:
        _mc_st_v4_bf16x2(mc_buf + pub_off, local[0], local[1], local[2], local[3])

    if k.use_pdl and not k.early:
        cute.arch.griddepcontrol_launch_dependents()

    peers = _t5._rotated_peers(k.rank, k.world)
    own_base = uc_buf + slot_cta_base + elem_off
    addrs = [own_base + Int64(p * k.peer_stride_bytes) for p in peers]
    if k.lamport_vec == 4:
        got = _t5._poll3_v2(*addrs) if k.world == 4 else _t5._poll7_v2(*addrs)
    else:
        got = _t5._poll3_v4(*addrs) if k.world == 4 else _t5._poll7_v4(*addrs)

    words = {k.rank: local}
    for i, p in enumerate(peers):
        words[p] = [got[k.n_words * i + q] for q in range(k.n_words)]

    red = [Float32(0.0)] * k.lamport_vec
    for r_rk in range(k.world):
        for q in range(k.n_words):
            v_lo, v_hi = _t5._unpack_bf16x2(words[r_rk][q])
            red[2 * q] = _t5._add(red[2 * q], v_lo)
            red[2 * q + 1] = _t5._add(red[2 * q + 1], v_hi)

    o = [_t5._pack_bf16x2(red[2 * q], red[2 * q + 1]) for q in range(k.n_words)]
    out_addr = out_ptr + Int64(r_idx) * Int64(HIDDEN * 2) + Int64(col_global) * Int64(2)
    if k.lamport_vec == 4:
        _t5._st_v2(out_addr, o[0], o[1])
    else:
        _t5._st_v4(out_addr, o[0], o[1], o[2], o[3])

    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        if k.lamport_vec == 4:
            _t5._st_v2_volatile(a, s, s)
        else:
            _t5._st_v4_volatile(a, s, s, s, s)


class _NvlsGemvArKernel:
    """Compile-time specialized fused BF16 GEMV + NVLS hardware-multicast Lamport AllReduce."""

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        rows: int,
        k: int,
        cols_per_cta: int,
        cols_per_group: int,
        smem_cols: int,
        use_pdl: bool,
        early: bool,
        min_blocks: int = 2,
    ):
        assert world in SUPPORTED_WORLDS, world
        assert 0 <= rank < world, (rank, world)
        assert 1 <= rows <= GEMV_MAX_ROWS, rows
        assert k in SUPPORTED_K, k
        assert cols_per_cta in _t5.SUPPORTED_COLS_PER_CTA, cols_per_cta
        assert cols_per_cta % cols_per_group == 0
        assert 0 <= smem_cols <= cols_per_group
        g_threads = _t5._g_threads_for_k(k)
        lamport_vec = _t5._lamport_vec_for_cols(cols_per_cta)
        vecs_per_row = cols_per_cta // lamport_vec
        assert rows * vecs_per_row <= 32
        n_groups = cols_per_cta // cols_per_group
        threads = n_groups * g_threads
        assert threads <= 1024

        self.rank = int(rank)
        self.world = int(world)
        self.rows = int(rows)
        self.k = int(k)
        self.cols_per_cta = int(cols_per_cta)
        self.cols_per_group = int(cols_per_group)
        self.smem_cols = int(smem_cols)
        self.reg_cols = int(cols_per_group - smem_cols)
        self.g_threads = int(g_threads)
        self.warps_per_group = int(g_threads // 32)
        self.k_tiles = int(k // (g_threads * 8))
        self.n_groups = int(n_groups)
        self.threads = int(threads)
        self.grid_ctas = _t5._grid_ctas_for_cols(cols_per_cta)
        self.has_tail = (HIDDEN % cols_per_cta) != 0
        self.lamport_vec = int(lamport_vec)
        self.n_words = int(lamport_vec // 2)
        self.vecs_per_row = int(vecs_per_row)
        self.n_scatter = int(rows * vecs_per_row)
        self.peer_stride_bytes = _t5._peer_stride_bytes(cols_per_cta)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)
        self.min_blocks = max(1, int(min_blocks))

    def smem_w_bytes(self) -> int:
        return self.smem_cols * self.k_tiles * self.threads * 16

    def smem_bytes(self) -> int:
        w = self.smem_w_bytes()
        part = self.rows * self.cols_per_cta * self.warps_per_group * 4
        if w == 0:
            return ((part + 127) // 128) * 128 + 128
        return ((w + 127) // 128) * 128 + ((part + 127) // 128) * 128 + 256

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        uc_buf: Int64,
        mc_buf: Int64,
        counters: Int64,
        state: cute.Tensor,
        stream: CUstream,
    ):
        self.kernel(a_ptr, a_row_bytes, w_ptr, out_ptr, uc_buf, mc_buf, counters, state).launch(
            grid=[self.grid_ctas, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        uc_buf: Int64,
        mc_buf: Int64,
        counters: Int64,
        state_tensor: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        group = tidx // Int32(self.g_threads)
        gtid = tidx % Int32(self.g_threads)
        w_in_grp = gtid // Int32(32)
        col0 = bidx * Int32(self.cols_per_cta)
        grp_col = col0 + group * Int32(self.cols_per_group)

        smem = cutlass.utils.SmemAllocator()
        s_w_base = Int32(0)
        if cutlass.const_expr(self.smem_cols > 0):
            s_w_buf = smem.allocate_tensor(
                cutlass.Int8,
                cute.make_layout((self.smem_w_bytes(),), stride=(1,)),
                byte_alignment=128,
            )
            s_w_base = Int32(s_w_buf.iterator.toint())

        w_words = _t5._prefetch_weights(self, w_ptr, grp_col, gtid, tidx, s_w_base)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()

        acc = _t5._gemv_and_warp_reduce(self, a_ptr, a_row_bytes, w_words, gtid, tidx, s_w_base)

        sm_part = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.rows * self.cols_per_cta * self.warps_per_group,), stride=(1,)),
            byte_alignment=128,
        )
        if (tidx & Int32(31)) == Int32(0):
            _t5._store_smem_part(self, sm_part, acc, group, w_in_grp)
        cute.arch.sync_threads()

        if tidx < Int32(32):
            counter = counters + Int64(bidx) * Int64(4)
            cur_slot = _t5._ld_b32_volatile(counter)
            if tidx < Int32(self.n_scatter):
                r_idx = tidx // Int32(self.vecs_per_row)
                v_idx = tidx % Int32(self.vecs_per_row)
                c_local = v_idx * Int32(self.lamport_vec)
                col_global = col0 + c_local
                if cutlass.const_expr(self.has_tail):
                    if col_global < Int32(HIDDEN):
                        _gemv_mcst_epilogue(
                            self,
                            sm_part,
                            out_ptr,
                            uc_buf,
                            mc_buf,
                            cur_slot,
                            bidx,
                            r_idx,
                            c_local,
                            col_global,
                        )
                else:
                    _gemv_mcst_epilogue(
                        self,
                        sm_part,
                        out_ptr,
                        uc_buf,
                        mc_buf,
                        cur_slot,
                        bidx,
                        r_idx,
                        c_local,
                        col_global,
                    )
            cute.arch.sync_warp()
            _t5._st_next_slot(counter, cur_slot, tidx)


# ---------------------------------------------------------------------------- 2. Finar & TpSum ---
def _finar_mcst_epilogue(k, local, uc_buf, mc_buf, cur_slot, row, col, out):
    """1x hardware multicast store + local UC Lamport poll + FP32 rank-order sum + sentinel clean."""
    buf_row = row + Int32(k.row_base) if k.row_base else row
    pub_off = (
        (Int64(cur_slot) * Int64(k.world) + Int64(k.rank)) * Int64(k.buf_rows * k.hidden * 2)
        + Int64(buf_row) * Int64(k.hidden * 2)
        + Int64(col) * Int64(2)
    )
    _mc_st_v4_bf16x2(mc_buf + pub_off, local[0], local[1], local[2], local[3])
    if k.use_pdl and not k.early:
        cute.arch.griddepcontrol_launch_dependents()

    peers = [p for p in range(k.world) if p != k.rank]
    addrs = [
        uc_buf
        + (Int64(cur_slot) * Int64(k.world) + Int64(p)) * Int64(k.buf_rows * k.hidden * 2)
        + Int64(buf_row) * Int64(k.hidden * 2)
        + Int64(col) * Int64(2)
        for p in peers
    ]
    got = _finar._poll3(*addrs, tag="NVLS") if k.world == 4 else _finar._poll7(*addrs, tag="NVLS")

    words = {k.rank: list(local)}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + j] for j in range(4)]

    red = [Float32(0.0)] * 8
    for r in range(k.world):
        for j in range(4):
            v_lo, v_hi = _finar._unpack_bf16x2(words[r][j])
            red[2 * j] = _finar._add(red[2 * j], v_lo)
            red[2 * j + 1] = _finar._add(red[2 * j + 1], v_hi)
    o = [_finar._pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
    _finar._st_v4(
        out + Int64(row) * Int64(k.hidden * 2) + Int64(col) * Int64(2), o[0], o[1], o[2], o[3]
    )

    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        _finar._st_v4_volatile(a, s, s, s, s)


class _NvlsFinarKernel:
    """Compile-time specialized NVLS hardware-multicast Lamport TepFinar (`plain=False`) or
    TepTpSum (`plain=True`)."""

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        chunk: int,
        plain: bool,
        has_shared: bool,
        use_pdl: bool,
        early: bool,
        buf_rows: int,
        row_base: int = 0,
    ):
        assert world in SUPPORTED_WORLDS, world
        assert 0 <= rank < world, (rank, world)
        assert HIDDEN % chunk == 0 and chunk % 8 == 0
        assert not (plain and has_shared)
        self.rank = int(rank)
        self.world = int(world)
        self.hidden = HIDDEN
        self.top_k = TOP_K
        self.chunk = int(chunk)
        self.threads = int(chunk // 8)
        self.plain = bool(plain)
        self.has_shared = bool(has_shared)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)
        self.buf_rows = int(buf_rows)
        self.row_base = int(row_base)

    @cute.jit
    def __call__(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        uc_buf: Int64,
        mc_buf: Int64,
        slot: Int32,
        counters: Int64,
        state: cute.Tensor,
        grid_rows: Int32,
        stream: CUstream,
    ):
        self.kernel(
            fc2,
            fc2_row_bytes,
            fc2_rows,
            wts,
            perm,
            shared,
            gate,
            gate_row_bytes,
            out,
            uc_buf,
            mc_buf,
            slot,
            counters,
            state,
            grid_rows,
        ).launch(
            grid=[self.hidden // self.chunk, grid_rows, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        fc2: Int64,
        fc2_row_bytes: Int64,
        fc2_rows: Int32,
        wts: Int64,
        perm: Int64,
        shared: Int64,
        gate: Int64,
        gate_row_bytes: Int64,
        out: Int64,
        uc_buf: Int64,
        mc_buf: Int64,
        slot: Int32,
        counters: Int64,
        state_tensor: cute.Tensor,
        grid_rows: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        col = (cta * Int32(self.threads) + tidx) * Int32(8)
        if cutlass.const_expr(self.plain):
            counter = counters + Int64(row * Int32(self.hidden // self.chunk) + cta) * Int64(4)
            cur_slot = _finar._ld_b32_volatile(counter)
            local = _finar._plain_partial(self, fc2, fc2_row_bytes, row, col)
        else:
            cur_slot = slot
            local = _finar._local_partial(
                self,
                fc2,
                fc2_row_bytes,
                fc2_rows,
                wts,
                perm,
                shared,
                gate,
                gate_row_bytes,
                row,
                col,
            )
        _finar_mcst_epilogue(self, local, uc_buf, mc_buf, cur_slot, row, col, out)
        if cutlass.const_expr(self.plain):
            cute.arch.sync_threads()
            _finar._st_next_slot(counter, cur_slot, tidx)


_COMPILED_GEMV: dict = {}
_COMPILED_FINAR: dict = {}


def _compile_gemv(
    *,
    rank: int,
    world: int,
    rows: int,
    k: int,
    cols_per_cta: int,
    cols_per_group: int,
    smem_cols: int,
    use_pdl: bool,
    early: bool,
    min_blocks: int,
):
    key = (
        torch.cuda.current_device(),
        int(rank),
        int(world),
        int(rows),
        int(k),
        int(cols_per_cta),
        int(cols_per_group),
        int(smem_cols),
        bool(use_pdl),
        bool(use_pdl) and bool(early),
        int(min_blocks),
    )
    fn = _COMPILED_GEMV.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _NvlsGemvArKernel(
            rank=rank,
            world=world,
            rows=rows,
            k=k,
            cols_per_cta=cols_per_cta,
            cols_per_group=cols_per_group,
            smem_cols=smem_cols,
            use_pdl=use_pdl,
            early=early,
            min_blocks=min_blocks,
        )
        z64 = Int64(0)
        st_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            st_fake,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED_GEMV[key] = fn
    return fn


def _compile_finar(
    *,
    rank: int,
    world: int,
    chunk: int,
    plain: bool,
    has_shared: bool,
    use_pdl: bool,
    early: bool,
    buf_rows: int,
    row_base: int,
):
    key = (
        torch.cuda.current_device(),
        int(rank),
        int(world),
        int(chunk),
        bool(plain),
        bool(has_shared),
        bool(use_pdl),
        bool(use_pdl) and bool(early),
        int(buf_rows),
        int(row_base),
    )
    fn = _COMPILED_FINAR.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _NvlsFinarKernel(
            rank=rank,
            world=world,
            chunk=chunk,
            plain=plain,
            has_shared=has_shared,
            use_pdl=use_pdl,
            early=early,
            buf_rows=buf_rows,
            row_base=row_base,
        )
        z64, z32 = Int64(0), Int32(0)
        st_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64, z64, z32, z64, z64, z64, z64, z64, z64,
            z64, z64, z32, z64, st_fake, z32,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )  # fmt: skip
        _COMPILED_FINAR[key] = fn
    return fn


# ---------------------------------------------------------------------------- Runtime wrappers ---
@dataclass
class TepNvlsGemvAr:
    """Fused decode BF16 GEMV + NVLS hardware-multicast Lamport AllReduce (`M in 1..4`).

    On TEP4 (`K=1536`), `M=1` optionally runs on a disjoint `cols_per_cta=24` (`v4`, 107 CTAs)
    slice and counter array for +12.8% faster draft projections while `M=2..4` run on `C=20`.
    """

    rank: int
    world: int
    k: int
    cols_per_cta: int
    use_pdl: bool
    early: bool
    arena: NvlsMulticastArena
    uc_ptr: int
    mc_ptr: int
    counters: torch.Tensor
    state: torch.Tensor
    fns: dict
    m1_uc_ptr: int = 0
    m1_mc_ptr: int = 0
    m1_counters: torch.Tensor | None = None
    m1_cols_per_cta: int = 0
    workspace_bytes: int = 0
    cols_per_group: int = 0
    smem_cols: int = 0
    min_blocks: int = 1
    m1_early: bool = False

    @property
    def grid_ctas(self) -> int:
        return _t5._grid_ctas_for_cols(self.cols_per_cta)

    def takes(self, mat_a: torch.Tensor, mat_b: torch.Tensor) -> bool:
        return (
            mat_a.dtype == torch.bfloat16
            and mat_b.dtype == torch.bfloat16
            and mat_a.dim() == 2
            and mat_b.dim() == 2
            and 1 <= mat_a.shape[0] <= GEMV_MAX_ROWS
            and mat_a.shape[1] == self.k
            and mat_b.shape[0] == self.k
            and mat_b.shape[1] == HIDDEN
            and mat_a.stride(1) == 1
            and (mat_a.stride(0) * 2) % 16 == 0
            and mat_a.data_ptr() % 16 == 0
            and mat_b.stride(0) == 1
            and mat_b.stride(1) == self.k
            and mat_b.data_ptr() % 16 == 0
        )

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.takes(mat_a, mat_b):
            raise RuntimeError(
                f"nvls_gemv_ar: invalid operands: mat_a {mat_a.dtype} {tuple(mat_a.shape)} "
                f"strides {tuple(mat_a.stride())}, mat_b {mat_b.dtype} {tuple(mat_b.shape)} "
                f"strides {tuple(mat_b.stride())} (expected K={self.k}, N={HIDDEN}, M in 1..{GEMV_MAX_ROWS})"
            )
        rows = int(mat_a.shape[0])
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=mat_a.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (rows, HIDDEN)
            and out.is_contiguous()
            and out.device == mat_a.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"nvls_gemv_ar: invalid out {out.dtype} {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()} device={out.device} ptr%16={out.data_ptr() % 16}"
            )
        if rows == 1 and self.m1_counters is not None:
            uc, mc, ctrs = self.m1_uc_ptr, self.m1_mc_ptr, self.m1_counters
        else:
            uc, mc, ctrs = self.uc_ptr, self.mc_ptr, self.counters
        self.fns[rows](
            mat_a.data_ptr(),
            mat_a.stride(0) * 2,
            mat_b.data_ptr(),
            out.data_ptr(),
            uc,
            mc,
            ctrs.data_ptr(),
            self.state,
        )
        return out


@dataclass
class TepNvlsFinar:
    """Fused MoE finalize + NVLS hardware-multicast Lamport AllReduce (`M in 1..64`)."""

    rank: int
    world: int
    chunk: int
    use_pdl: bool
    early: bool
    arena: NvlsMulticastArena
    uc_ptr: int
    mc_ptr: int
    state: torch.Tensor
    empty_fc2: torch.Tensor
    fn: object
    fn_mid: object
    fn_shared: object = None
    fn_shared_mid: object = None
    small_max_rows: int = _FINAR_SMALL_MAX
    max_rows: int = FINAR_MAX_ROWS
    workspace_bytes: int = 0

    def launch_ctas(self, rows: int) -> int:
        r = int(rows)
        if r <= self.small_max_rows:
            return (HIDDEN // self.chunk) * r
        return (HIDDEN // FINAR_MID_CHUNK) * r

    def takes(self, fc2: torch.Tensor, wts: torch.Tensor, perm: torch.Tensor, rows: int) -> bool:
        return (
            1 <= rows <= self.max_rows
            and fc2.dtype == torch.bfloat16
            and fc2.dim() == 2
            and fc2.shape[1] == HIDDEN
            and fc2.stride(1) == 1
            and (fc2.stride(0) * 2) % 16 == 0
            and fc2.data_ptr() % 16 == 0
            and wts.dtype == torch.bfloat16
            and tuple(wts.shape) == (rows, TOP_K)
            and wts.is_contiguous()
            and perm.dtype == torch.int32
            and tuple(perm.shape) == (rows, TOP_K)
            and perm.is_contiguous()
        )

    def takes_shared(self, shared, gate, rows: int) -> bool:
        return (
            self.fn_shared is not None
            and shared is not None
            and gate is not None
            and shared.dtype == torch.float32
            and tuple(shared.shape) == (rows, HIDDEN)
            and shared.is_contiguous()
            and shared.data_ptr() % 16 == 0
            and gate.dtype == torch.bfloat16
            and gate.dim() == 2
            and tuple(gate.shape) == (rows, 1)
            and gate.data_ptr() % 2 == 0
        )

    def __call__(
        self,
        fc2,
        wts,
        perm,
        rows: int,
        slot: int,
        shared=None,
        gate=None,
        pf_cfg=None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pf_cfg is not None:
            raise NotImplementedError("nvls_finar does not support xlayer pf_cfg")
        with_shared = shared is not None or gate is not None
        if not (
            self.takes(fc2, wts, perm, rows)
            and 0 <= slot < SLOTS
            and (not with_shared or self.takes_shared(shared, gate, rows))
        ):
            raise RuntimeError(
                f"nvls_finar: invalid operands at rows={rows}, slot={slot}, with_shared={with_shared}"
            )
        if fc2.shape[0] == 0:
            fc2 = self.empty_fc2
        if wts.data_ptr() % 4:
            wts = wts.clone()
        r = int(rows)
        if out is None:
            out = torch.empty((r, HIDDEN), dtype=torch.bfloat16, device=fc2.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (r, HIDDEN)
            and out.is_contiguous()
            and out.device == fc2.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"nvls_finar: invalid out {out.dtype} {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()} device={out.device} ptr%16={out.data_ptr() % 16}"
            )
        if r <= self.small_max_rows:
            launch_fn = self.fn_shared if with_shared else self.fn
        else:
            launch_fn = self.fn_shared_mid if with_shared else self.fn_mid
        launch_fn(
            fc2.data_ptr(),
            fc2.stride(0) * 2,
            fc2.shape[0],
            wts.data_ptr(),
            perm.data_ptr(),
            shared.data_ptr() if with_shared else 0,
            gate.data_ptr() if with_shared else 0,
            gate.stride(0) * 2 if with_shared else 0,
            out.data_ptr(),
            self.uc_ptr,
            self.mc_ptr,
            int(slot),
            0,
            self.state,
            r,
        )
        return out


@dataclass
class TepNvlsTpSum:
    """Plain TP sum via NVLS hardware-multicast Lamport AllReduce (`M in 1..64`)."""

    rank: int
    world: int
    chunk: int
    use_pdl: bool
    early: bool
    arena: NvlsMulticastArena
    uc_ptr: int
    mc_ptr: int
    state: torch.Tensor
    counters: torch.Tensor
    counters_mid: torch.Tensor
    fn: object
    fn_mid: object
    small_max_rows: int = _TPSUM_SMALL_MAX
    max_rows: int = TPSUM_MAX_ROWS
    workspace_bytes: int = 0

    def launch_ctas(self, rows: int) -> int:
        r = int(rows)
        if r <= self.small_max_rows:
            return (HIDDEN // self.chunk) * r
        return (HIDDEN // TPSUM_MID_CHUNK) * r

    def takes(self, x: torch.Tensor) -> bool:
        return (
            x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= self.max_rows
            and x.shape[1] == HIDDEN
            and x.stride(1) == 1
            and (x.stride(0) * 2) % 16 == 0
            and x.data_ptr() % 16 == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        _slot=None,
        pf_cfg=None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pf_cfg is not None:
            raise NotImplementedError("nvls_tp_sum does not support xlayer pf_cfg")
        if not self.takes(x):
            raise RuntimeError(
                f"nvls_tp_sum: invalid operand {x.dtype} {tuple(x.shape)} strides {tuple(x.stride())}"
            )
        rows = int(x.shape[0])
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=x.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (rows, HIDDEN)
            and out.is_contiguous()
            and out.device == x.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"nvls_tp_sum: invalid out {out.dtype} {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()} device={out.device} ptr%16={out.data_ptr() % 16}"
            )
        if rows <= self.small_max_rows:
            launch_fn, ctrs = self.fn, self.counters
        else:
            launch_fn, ctrs = self.fn_mid, self.counters_mid
        launch_fn(
            x.data_ptr(),
            x.stride(0) * 2,
            rows,
            0,
            0,
            0,
            0,
            0,
            out.data_ptr(),
            self.uc_ptr,
            self.mc_ptr,
            0,
            ctrs.data_ptr(),
            self.state,
            rows,
        )
        return out


# ---------------------------------------------------------------------------- Builders ---
def _gemv_slice_bytes(cols_per_cta: int, world: int) -> int:
    return (
        SLOTS * _t5._grid_ctas_for_cols(cols_per_cta) * world * _t5._peer_stride_bytes(cols_per_cta)
    )


def _finar_slice_bytes(world: int, total_rows: int) -> int:
    return SLOTS * world * total_rows * HIDDEN * 2


def recommended_shared_arena_bytes(world: int, k: int) -> int:
    """Total bytes needed in one shared `NvlsMulticastArena` for GemvAr + Finar + TpSum."""
    g_bytes = _align_up(_gemv_slice_bytes(20, world), 4096)
    if k == 1536:
        g_bytes += _align_up(_gemv_slice_bytes(24, world), 4096)
    f_bytes = _align_up(_finar_slice_bytes(world, _FINAR_TOTAL_ROWS), 4096)
    t_bytes = _align_up(_finar_slice_bytes(world, _TPSUM_TOTAL_ROWS), 4096)
    return g_bytes + f_bytes + t_bytes + 65536


def build_gemv_ar(
    rank: int,
    k: int,
    *,
    world: int = 4,
    use_pdl: bool = True,
    early: bool | None = None,
    cols_per_cta: int | None = None,
    use_m1_c24: bool | None = None,
    mapping=None,
    arena: NvlsMulticastArena | None = None,
) -> TepNvlsGemvAr:
    """Build `TepNvlsGemvAr` (fused BF16 GEMV + NVLS `multimem.st` Lamport AR). Collective."""
    import torch.distributed as dist

    assert dist.is_initialized(), "torch.distributed must be initialized"
    pg_world = dist.get_world_size()
    pg_rank = dist.get_rank()

    dev = torch.device("cuda", torch.cuda.current_device())
    local_cfg = None
    local_err = ""
    cpg = sc = mb = grid_ctas = sms = 0
    m1_early = False
    try:
        k = int(k)
        world = int(world)
        if k not in SUPPORTED_K:
            raise ValueError(f"nvls_gemv_ar: unsupported K={k}, expected {SUPPORTED_K}")
        if world not in SUPPORTED_WORLDS:
            raise ValueError(
                f"nvls_gemv_ar: unsupported world={world}, expected {SUPPORTED_WORLDS}"
            )
        if pg_world != world or pg_rank != rank:
            raise RuntimeError(
                f"nvls_gemv_ar: pg (rank={pg_rank}, world={pg_world}) != (rank={rank}, world={world})"
            )
        use_pdl = bool(use_pdl) and get_env_enable_pdl()
        use_fast = (
            _t5.tep_gemv_ar_fast_enabled()
            and cols_per_cta is None
            and not os.environ.get(_t5.TEP_GEMV_AR_COLS_ENV, "").strip()
        )
        cols_per_cta, cpg, sc, early, mb, m1_early = _t5.resolve_gemv_ar_config(
            k,
            use_pdl=use_pdl,
            early=early,
            cols_per_cta=cols_per_cta,
            fast=use_fast,
        )
        if use_m1_c24 is None:
            # In W4-C2 fast mode, the single low-footprint C=20 cpg=5 sm=0 (early=True at M=1) slice
            # beats the disjoint C=24 M=1 slice on TEP4 (+3.2 us / 48L) while avoiding a 2nd arena slice.
            use_m1_c24 = (not use_fast) and (k == 1536) and (cols_per_cta == 20)

        sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        safe_ctas = sms - 4
        grid_ctas = _t5._grid_ctas_for_cols(cols_per_cta)
        if grid_ctas > safe_ctas:
            raise RuntimeError(
                f"nvls_gemv_ar: grid_ctas={grid_ctas} exceeds deadlock-safe limit sms-4={safe_ctas}"
            )
        local_cfg = (
            k,
            world,
            cols_per_cta,
            cpg,
            sc,
            use_pdl,
            early,
            m1_early,
            mb,
            bool(use_m1_c24),
            sms,
        )
    except Exception as exc:  # noqa: BLE001 - exchange errors collectively before raising
        local_err = f"{type(exc).__name__}: {exc}"

    gathered = [None] * pg_world
    dist.all_gather_object(gathered, (local_cfg, local_err), group=dist.group.WORLD)
    errs = [e for _, e in gathered if e]
    if errs:
        raise RuntimeError(errs[0])
    cfgs = [cfg for cfg, _ in gathered]
    if len(set(cfgs)) != 1:
        raise RuntimeError(f"nvls_gemv_ar: rank config mismatch: {cfgs}")

    main_bytes = _gemv_slice_bytes(cols_per_cta, world)
    m1_bytes = _gemv_slice_bytes(24, world) if use_m1_c24 else 0
    total_bytes = _align_up(main_bytes, 4096) + (_align_up(m1_bytes, 4096) if m1_bytes else 0)
    multi_node = bool(mapping is not None and (mapping.is_multi_node() or world > 4)) or (world > 4)
    owned_arena = arena is None
    if owned_arena:
        arena = NvlsMulticastArena.allocate(
            total_bytes, rank, world, dev, multi_node=multi_node, fill_u32=_SENTINEL_U32
        )

    group = dist.group.WORLD
    ok = torch.ones(1, dtype=torch.int32, device=dev)
    err = None
    uc_ptr = mc_ptr = m1_uc = m1_mc = 0
    m1_counters = None
    counters = state = None
    fns = {}
    try:
        uc_ptr, mc_ptr = arena.slice(main_bytes)
        if use_m1_c24:
            m1_uc, m1_mc = arena.slice(m1_bytes)
        counters = torch.zeros((grid_ctas,), dtype=torch.int32, device=dev)
        if use_m1_c24:
            m1_counters = torch.zeros((_t5._grid_ctas_for_cols(24),), dtype=torch.int32, device=dev)
        state = torch.zeros((4,), dtype=torch.int32, device=dev)
        for m in range(1, GEMV_MAX_ROWS + 1):
            if m == 1 and use_m1_c24:
                fns[m] = _compile_gemv(
                    rank=rank,
                    world=world,
                    rows=1,
                    k=k,
                    cols_per_cta=24,
                    cols_per_group=3,
                    smem_cols=0,
                    use_pdl=use_pdl,
                    early=early,
                    min_blocks=1,
                )
            else:
                fns[m] = _compile_gemv(
                    rank=rank,
                    world=world,
                    rows=m,
                    k=k,
                    cols_per_cta=cols_per_cta,
                    cols_per_group=cpg,
                    smem_cols=sc,
                    use_pdl=use_pdl,
                    early=m1_early if m == 1 else early,
                    min_blocks=mb,
                )
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001
        err = exc
        ok.zero_()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    torch.cuda.synchronize(dev)
    if err is not None:
        if owned_arena:
            arena.close()
        raise err
    if not int(ok.item()):
        if owned_arena:
            arena.close()
        raise RuntimeError("nvls_gemv_ar.build_gemv_ar failed on a peer rank")

    return TepNvlsGemvAr(
        rank=rank,
        world=world,
        k=k,
        cols_per_cta=cols_per_cta,
        use_pdl=use_pdl,
        early=early,
        arena=arena,
        uc_ptr=uc_ptr,
        mc_ptr=mc_ptr,
        counters=counters,
        state=state,
        fns=fns,
        m1_uc_ptr=m1_uc,
        m1_mc_ptr=m1_mc,
        m1_counters=m1_counters,
        m1_cols_per_cta=24 if use_m1_c24 else 0,
        workspace_bytes=total_bytes,
        cols_per_group=cpg,
        smem_cols=sc,
        min_blocks=mb,
        m1_early=m1_early,
    )


def build_finar(
    rank: int,
    *,
    world: int = 4,
    use_pdl: bool = True,
    early: bool = False,
    chunk: int = FINAR_DEFAULT_CHUNK,
    with_shared: bool = True,
    mapping=None,
    arena: NvlsMulticastArena | None = None,
) -> TepNvlsFinar:
    """Build `TepNvlsFinar` (fused MoE finalize + NVLS `multimem.st` Lamport AR). Collective."""
    import torch.distributed as dist

    assert dist.is_initialized(), "torch.distributed must be initialized"
    pg_world = dist.get_world_size()
    pg_rank = dist.get_rank()

    dev = torch.device("cuda", torch.cuda.current_device())
    local_cfg = None
    local_err = ""
    small_max = mid_max = sms = 0
    try:
        world = int(world)
        chunk = int(chunk)
        if world not in SUPPORTED_WORLDS:
            raise ValueError(f"nvls_finar: unsupported world={world}, expected {SUPPORTED_WORLDS}")
        if chunk not in SUPPORTED_CHUNKS:
            raise ValueError(f"nvls_finar: unsupported chunk={chunk}, expected {SUPPORTED_CHUNKS}")
        if pg_world != world or pg_rank != rank:
            raise RuntimeError(
                f"nvls_finar: pg (rank={pg_rank}, world={pg_world}) != (rank={rank}, world={world})"
            )
        use_pdl = bool(use_pdl) and get_env_enable_pdl()
        early = use_pdl and bool(early)
        sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        safe_ctas = sms - 4
        small_max = min(_FINAR_MID_BASE, safe_ctas // (HIDDEN // chunk))
        mid_max = min(FINAR_MAX_ROWS, safe_ctas // (HIDDEN // FINAR_MID_CHUNK))
        if small_max < 1 or mid_max < small_max:
            raise RuntimeError(
                f"nvls_finar: insufficient SMs ({sms}) for <=1 CTA/SM single-wave residency"
            )
        local_cfg = (world, chunk, small_max, mid_max, use_pdl, early, bool(with_shared), sms)
    except Exception as exc:  # noqa: BLE001 - exchange errors collectively before raising
        local_err = f"{type(exc).__name__}: {exc}"

    gathered = [None] * pg_world
    dist.all_gather_object(gathered, (local_cfg, local_err), group=dist.group.WORLD)
    errs = [e for _, e in gathered if e]
    if errs:
        raise RuntimeError(errs[0])
    cfgs = [cfg for cfg, _ in gathered]
    if len(set(cfgs)) != 1:
        raise RuntimeError(f"nvls_finar: rank config mismatch: {cfgs}")

    nbytes = _finar_slice_bytes(world, _FINAR_TOTAL_ROWS)
    multi_node = bool(mapping is not None and (mapping.is_multi_node() or world > 4)) or (world > 4)
    owned_arena = arena is None
    if owned_arena:
        arena = NvlsMulticastArena.allocate(
            nbytes, rank, world, dev, multi_node=multi_node, fill_u32=_SENTINEL_U32
        )

    group = dist.group.WORLD
    ok = torch.ones(1, dtype=torch.int32, device=dev)
    err = None
    uc_ptr = mc_ptr = 0
    state = empty_fc2 = None
    fn = fn_mid = fn_shared = fn_shared_mid = None
    try:
        uc_ptr, mc_ptr = arena.slice(nbytes)
        state = torch.zeros((4,), dtype=torch.int32, device=dev)
        empty_fc2 = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=dev)
        fn = _compile_finar(
            rank=rank,
            world=world,
            chunk=chunk,
            plain=False,
            has_shared=False,
            use_pdl=use_pdl,
            early=early,
            buf_rows=_FINAR_TOTAL_ROWS,
            row_base=0,
        )
        fn_mid = _compile_finar(
            rank=rank,
            world=world,
            chunk=FINAR_MID_CHUNK,
            plain=False,
            has_shared=False,
            use_pdl=use_pdl,
            early=early,
            buf_rows=_FINAR_TOTAL_ROWS,
            row_base=_FINAR_MID_BASE,
        )
        if with_shared:
            fn_shared = _compile_finar(
                rank=rank,
                world=world,
                chunk=chunk,
                plain=False,
                has_shared=True,
                use_pdl=use_pdl,
                early=early,
                buf_rows=_FINAR_TOTAL_ROWS,
                row_base=0,
            )
            fn_shared_mid = _compile_finar(
                rank=rank,
                world=world,
                chunk=FINAR_MID_CHUNK,
                plain=False,
                has_shared=True,
                use_pdl=use_pdl,
                early=early,
                buf_rows=_FINAR_TOTAL_ROWS,
                row_base=_FINAR_MID_BASE,
            )
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001
        err = exc
        ok.zero_()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    torch.cuda.synchronize(dev)
    if err is not None:
        if owned_arena:
            arena.close()
        raise err
    if not int(ok.item()):
        if owned_arena:
            arena.close()
        raise RuntimeError("nvls_finar.build_finar failed on a peer rank")

    return TepNvlsFinar(
        rank=rank,
        world=world,
        chunk=chunk,
        use_pdl=use_pdl,
        early=early,
        arena=arena,
        uc_ptr=uc_ptr,
        mc_ptr=mc_ptr,
        state=state,
        empty_fc2=empty_fc2,
        fn=fn,
        fn_mid=fn_mid,
        fn_shared=fn_shared,
        fn_shared_mid=fn_shared_mid,
        small_max_rows=small_max,
        max_rows=mid_max,
        workspace_bytes=nbytes,
    )


def build_tp_sum(
    rank: int,
    *,
    world: int = 4,
    use_pdl: bool = True,
    early: bool = False,
    chunk: int = TPSUM_DEFAULT_CHUNK,
    mapping=None,
    arena: NvlsMulticastArena | None = None,
) -> TepNvlsTpSum:
    """Build `TepNvlsTpSum` (plain NVLS `multimem.st` Lamport TP sum). Collective."""
    import torch.distributed as dist

    assert dist.is_initialized(), "torch.distributed must be initialized"
    pg_world = dist.get_world_size()
    pg_rank = dist.get_rank()

    dev = torch.device("cuda", torch.cuda.current_device())
    local_cfg = None
    local_err = ""
    small_max = mid_max = sms = 0
    try:
        world = int(world)
        chunk = int(chunk)
        if world not in SUPPORTED_WORLDS:
            raise ValueError(f"nvls_tp_sum: unsupported world={world}, expected {SUPPORTED_WORLDS}")
        if chunk not in SUPPORTED_CHUNKS:
            raise ValueError(f"nvls_tp_sum: unsupported chunk={chunk}, expected {SUPPORTED_CHUNKS}")
        if pg_world != world or pg_rank != rank:
            raise RuntimeError(
                f"nvls_tp_sum: pg (rank={pg_rank}, world={pg_world}) != (rank={rank}, world={world})"
            )
        use_pdl = bool(use_pdl) and get_env_enable_pdl()
        early = use_pdl and bool(early)
        sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        safe_ctas = sms - 4
        small_max = min(_TPSUM_MID_BASE, safe_ctas // (HIDDEN // chunk))
        mid_max = min(TPSUM_MAX_ROWS, safe_ctas // (HIDDEN // TPSUM_MID_CHUNK))
        if small_max < 1 or mid_max < small_max:
            raise RuntimeError(
                f"nvls_tp_sum: insufficient SMs ({sms}) for <=1 CTA/SM single-wave residency"
            )
        local_cfg = (world, chunk, small_max, mid_max, use_pdl, early, sms)
    except Exception as exc:  # noqa: BLE001 - exchange errors collectively before raising
        local_err = f"{type(exc).__name__}: {exc}"

    gathered = [None] * pg_world
    dist.all_gather_object(gathered, (local_cfg, local_err), group=dist.group.WORLD)
    errs = [e for _, e in gathered if e]
    if errs:
        raise RuntimeError(errs[0])
    cfgs = [cfg for cfg, _ in gathered]
    if len(set(cfgs)) != 1:
        raise RuntimeError(f"nvls_tp_sum: rank config mismatch: {cfgs}")

    nbytes = _finar_slice_bytes(world, _TPSUM_TOTAL_ROWS)
    multi_node = bool(mapping is not None and (mapping.is_multi_node() or world > 4)) or (world > 4)
    owned_arena = arena is None
    if owned_arena:
        arena = NvlsMulticastArena.allocate(
            nbytes, rank, world, dev, multi_node=multi_node, fill_u32=_SENTINEL_U32
        )

    group = dist.group.WORLD
    ok = torch.ones(1, dtype=torch.int32, device=dev)
    err = None
    uc_ptr = mc_ptr = 0
    state = counters = counters_mid = fn = fn_mid = None
    try:
        uc_ptr, mc_ptr = arena.slice(nbytes)
        state = torch.zeros((4,), dtype=torch.int32, device=dev)
        counters = torch.zeros((_TPSUM_MID_BASE, HIDDEN // chunk), dtype=torch.int32, device=dev)
        counters_mid = torch.zeros(
            (TPSUM_MAX_ROWS, HIDDEN // TPSUM_MID_CHUNK), dtype=torch.int32, device=dev
        )
        fn = _compile_finar(
            rank=rank,
            world=world,
            chunk=chunk,
            plain=True,
            has_shared=False,
            use_pdl=use_pdl,
            early=early,
            buf_rows=_TPSUM_TOTAL_ROWS,
            row_base=0,
        )
        fn_mid = _compile_finar(
            rank=rank,
            world=world,
            chunk=TPSUM_MID_CHUNK,
            plain=True,
            has_shared=False,
            use_pdl=use_pdl,
            early=early,
            buf_rows=_TPSUM_TOTAL_ROWS,
            row_base=_TPSUM_MID_BASE,
        )
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001
        err = exc
        ok.zero_()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    torch.cuda.synchronize(dev)
    if err is not None:
        if owned_arena:
            arena.close()
        raise err
    if not int(ok.item()):
        if owned_arena:
            arena.close()
        raise RuntimeError("nvls_tp_sum.build_tp_sum failed on a peer rank")

    return TepNvlsTpSum(
        rank=rank,
        world=world,
        chunk=chunk,
        use_pdl=use_pdl,
        early=early,
        arena=arena,
        uc_ptr=uc_ptr,
        mc_ptr=mc_ptr,
        state=state,
        counters=counters,
        counters_mid=counters_mid,
        fn=fn,
        fn_mid=fn_mid,
        small_max_rows=small_max,
        max_rows=mid_max,
        workspace_bytes=nbytes,
    )


def build_bundle(
    rank: int,
    k: int,
    *,
    world: int = 4,
    use_pdl: bool = True,
    with_shared: bool = True,
    mapping=None,
) -> tuple[NvlsMulticastArena, TepNvlsGemvAr, TepNvlsFinar, TepNvlsTpSum]:
    """Allocate ONE shared `NvlsMulticastArena` and build all 3 NVLS multicast Lamport ops on it."""
    dev = torch.device("cuda", torch.cuda.current_device())
    multi_node = bool(mapping is not None and (mapping.is_multi_node() or world > 4)) or (world > 4)
    arena = NvlsMulticastArena.allocate(
        recommended_shared_arena_bytes(world, k),
        rank,
        world,
        dev,
        multi_node=multi_node,
        fill_u32=_SENTINEL_U32,
    )
    try:
        gemv_op = build_gemv_ar(rank, k, world=world, use_pdl=use_pdl, mapping=mapping, arena=arena)
        finar_op = build_finar(
            rank,
            world=world,
            use_pdl=use_pdl,
            with_shared=with_shared,
            mapping=mapping,
            arena=arena,
        )
        tpsum_op = build_tp_sum(rank, world=world, use_pdl=use_pdl, mapping=mapping, arena=arena)
    except Exception:
        arena.close()
        raise
    return arena, gemv_op, finar_op, tpsum_op


# ---------------------------------------------------------------------------- OpWrappers ---
class NvlsGemvAr(OpWrapper):
    """`nvls_gemv_ar(mat_a, mat_b, op)`: fused BF16 GEMV + NVLS `multimem.st` Lamport AR."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TEP4 K=1536 M=1 (draft o_proj, C=24 v4)", spec=dict(world=4, k=1536, n=HIDDEN, m=1)
        ),
        Cell(why="TEP4 K=1536 M=4 (MTP-3 verify b=1)", spec=dict(world=4, k=1536, n=HIDDEN, m=4)),
        Cell(why="TEP8 K=768 M=1 (draft o_proj)", spec=dict(world=8, k=768, n=HIDDEN, m=1)),
        Cell(why="TEP8 K=768 M=4 (MTP-3 verify b=1)", spec=dict(world=8, k=768, n=HIDDEN, m=4)),
    )

    note = """
    Single-launch CuTeDSL kernel fusing decode BF16 GEMV with alias-free NVLS hardware-multicast
    Lamport AllReduce (`multimem.st.global.{v2,v4}.bf16x2`), replacing 7 (TEP8) or 3
    (TEP4) unicast P2P stores with 1 multicast store. Bitwise identical to `bf16_gemv_lamport_ar`
    and `TepTpSum(bf16_gemv_pdl(mat_a, mat_b))`.
    """

    def __call__(self, mat_a: torch.Tensor, mat_b: torch.Tensor, op: TepNvlsGemvAr) -> torch.Tensor:
        return op(mat_a, mat_b)

    def reference(self, mat_a_in_rank_order, mat_b_in_rank_order) -> torch.Tensor:
        return _t5.true_fp32_gemv_ar_reference(mat_a_in_rank_order, mat_b_in_rank_order)

    def is_valid(self, mat_a: torch.Tensor, mat_b: torch.Tensor, op: TepNvlsGemvAr) -> None:
        assert op.takes(mat_a, mat_b)


class NvlsFinar(OpWrapper):
    """`nvls_finar(fc2, wts, perm, rows, slot, op, shared=None, gate=None)`: fused MoE finalize
    + NVLS `multimem.st` Lamport AR (`chunk=256`, 40 CTAs at M=4)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TEP4 M=4 trunk MoE without shared",
            spec=dict(world=4, hidden=HIDDEN, rows=4, shared=False),
        ),
        Cell(
            why="TEP4 M=4 trunk MoE with shared quarter",
            spec=dict(world=4, hidden=HIDDEN, rows=4, shared=True),
        ),
        Cell(
            why="TEP8 M=4 trunk MoE without shared",
            spec=dict(world=8, hidden=HIDDEN, rows=4, shared=False),
        ),
        Cell(
            why="TEP8 M=4 trunk MoE with shared quarter",
            spec=dict(world=8, hidden=HIDDEN, rows=4, shared=True),
        ),
    )

    note = """
    Single-launch CuTeDSL kernel fusing MoE finalize (+ optional FP32 shared-expert quarter) with
    alias-free NVLS hardware-multicast Lamport AllReduce (`multimem.st.global.v4.bf16x2`).
    Bitwise identical to `tep_finalize_allreduce`.
    """

    def __call__(
        self, fc2, wts, perm, rows: int, slot: int, op: TepNvlsFinar, shared=None, gate=None
    ) -> torch.Tensor:
        return op(fc2, wts, perm, rows, slot, shared=shared, gate=gate)

    def reference(self, operands_in_rank_order) -> torch.Tensor:
        return _finar.tep_finalize_allreduce.reference(operands_in_rank_order)

    def is_valid(
        self, fc2, wts, perm, rows: int, slot: int, op: TepNvlsFinar, shared=None, gate=None
    ) -> None:
        assert op.takes(fc2, wts, perm, rows) and 0 <= slot < SLOTS
        assert (shared is None) == (gate is None)
        assert shared is None or op.takes_shared(shared, gate, rows)


class NvlsTpSum(OpWrapper):
    """`nvls_tp_sum(x, op)`: plain TP sum via NVLS `multimem.st` Lamport AR."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TEP4 M=1 draft MoE", spec=dict(world=4, hidden=HIDDEN, rows=1)),
        Cell(why="TEP4 M=4 verify", spec=dict(world=4, hidden=HIDDEN, rows=4)),
        Cell(why="TEP8 M=1 draft MoE", spec=dict(world=8, hidden=HIDDEN, rows=1)),
        Cell(why="TEP8 M=4 verify", spec=dict(world=8, hidden=HIDDEN, rows=4)),
    )

    note = """
    Plain BF16 TP sum using alias-free NVLS hardware-multicast Lamport AllReduce
    (`multimem.st.global.v4.bf16x2`). Bitwise identical to `tp_sum_reference`.
    """

    def __call__(self, x: torch.Tensor, op: TepNvlsTpSum) -> torch.Tensor:
        return op(x)

    def reference(self, partials_in_rank_order) -> torch.Tensor:
        return _finar.tp_sum_reference(partials_in_rank_order)

    def is_valid(self, x: torch.Tensor, op: TepNvlsTpSum) -> None:
        assert op.takes(x)


nvls_gemv_ar = NvlsGemvAr()
nvls_finar = NvlsFinar()
nvls_tp_sum = NvlsTpSum()
