# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""DWDP Transport layer: MNNVL handle allocation and cross-process exchange.

DWDPTransport handles the setup-time work of:
1. Allocating MNNVL fabric handles for each local expert weight chunk.
2. Copying local parameter data into the fabric handle memory.
3. Exchanging handle bytes via an MPI communicator so all peers can import them.
4. Importing peer handles and creating read-only tensor views for P2P reads.

After create() completes, the caller obtains:
- MnnvlHandleSet: local handles for WeightBuffer to map into its composite VA.
- peer_views: immutable tensor views into every peer's MNNVL memory, used by
  WeightManager to read remote expert data via P2P.

Design:
- Interleaved allocation: each (layer, weight) is processed one at a time.
  After copying data into the MNNVL handle the original parameter is freed
  immediately to avoid OOM on memory-constrained systems.
- Peer handle transport: handles use the group-agreed peer handle type
  (CU_MEM_HANDLE_TYPE_FABRIC or CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR).
- Peer views are immutable: after setup the bytes a peer view covers (the
  owner's own experts) are never written; the owner's prefetches rewrite only
  the page-alignment edge bytes outside every view, so P2P reads are safe
  across processes without synchronization.
"""

from __future__ import annotations

import ctypes
import errno
import os
from types import TracebackType
from typing import Dict, List, Optional, Tuple, Union

import torch

from tensorrt_llm._torch.distributed.mnnvl_memory import (
    _net_namespace_id,
    agree_on_peer_handle_type,
    exchange_posix_fd_via_scm_rights,
)
from tensorrt_llm.logger import logger

try:
    from cuda.bindings import driver as cuda

    logger.debug("[DWDP transport] Using cuda.bindings.driver")
except ImportError:
    from cuda import cuda

    logger.debug("[DWDP transport] Falling back to legacy `cuda` bindings")

from .rendezvous import GroupComm
from .specs import ExpertPartition, LayerWeightSpecs, MnnvlHandleSet, WeightSpec, handle_geometry
from .vmm import (
    check_cu_result,
    create_fabric_handle,
    free_va,
    get_allocation_granularity,
    map_handle,
    peer_handle_type,
    release_handle,
    reserve_va,
    set_access,
    tensor_from_ptr,
    unmap_va,
)

_SYS_pidfd_open = 434
_SYS_pidfd_getfd = 438


class _PidfdError(RuntimeError):
    def __init__(self, message: str, errno_value: int) -> None:
        super().__init__(message)
        self.errno_value = errno_value


def _pidfd_open(pid: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(_SYS_pidfd_open, pid, 0)
    if fd < 0:
        err = ctypes.get_errno()
        raise _PidfdError(f"pidfd_open({pid}) failed with errno {err}: {os.strerror(err)}", err)
    return fd


def _pidfd_getfd(pidfd: int, remote_fd: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    local_fd = libc.syscall(_SYS_pidfd_getfd, pidfd, remote_fd, 0)
    if local_fd < 0:
        err = ctypes.get_errno()
        msg = (
            f"pidfd_getfd(pidfd={pidfd}, fd={remote_fd}) failed with errno "
            f"{err}: {os.strerror(err)}."
        )
        if err == errno.EPERM:
            msg += (
                " Permission denied. If running in a container, try adding "
                "--cap-add=SYS_PTRACE to your docker run command."
            )
        else:
            msg += " This may be due to kernel version (requires Linux 5.6+)."
        raise _PidfdError(msg, err)
    return local_fd


def _export_handle(handle: int, htype: cuda.CUmemAllocationHandleType) -> Union[bytes, int]:
    """Export a peer-shareable handle.

    For ``CU_MEM_HANDLE_TYPE_FABRIC`` the result is a ``bytes`` blob holding
    the ``CUmemFabricHandle`` struct.  For
    ``CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`` the result is the local
    file descriptor (``int``); the caller is responsible for closing it
    after every peer has dup-ed it via ``pidfd_getfd``.
    """
    exported = check_cu_result(cuda.cuMemExportToShareableHandle(handle, htype, 0))
    if htype == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC:
        if hasattr(exported, "data"):
            return bytes(exported.data)
        return bytes(exported)
    # POSIX_FILE_DESCRIPTOR: ``exported`` is the FD as int.
    return int(exported)


def _import_handle(payload: Union[bytes, int], htype: cuda.CUmemAllocationHandleType) -> int:
    """Import a peer-shareable handle previously produced by ``_export_handle``.

    For FABRIC ``payload`` is the bytes blob; for POSIX_FD ``payload`` is a
    *local* file descriptor (already dup-ed via ``pidfd_getfd``).
    """
    imported_handle = check_cu_result(cuda.cuMemImportFromShareableHandle(payload, htype))
    return int(imported_handle)


def _describe_error(exc: BaseException) -> str:
    """A failure as the status a rank reports to its peers: picklable, one line."""
    return f"{type(exc).__name__}: {exc}"


def _allgather_keeping(comm: GroupComm, obj: object, error: Optional[Exception]) -> list[object]:
    """``comm.allgather(obj)`` that raises this rank's deferred ``error`` if the collective fails.

    A rank that failed enters the verdict collective anyway, with its failure as its status,
    and raises ``error`` after it.  If the collective fails as well (a peer died, the store
    timed out), the rank raises ``error`` rather than the collective's failure, which becomes
    ``error.__context__``: the rank's own failure is not lost.  ``KeyboardInterrupt`` and
    ``SystemExit`` pass through unchanged.
    """
    try:
        return comm.allgather(obj)
    except Exception:
        if error is None:
            raise
        raise error


def _export_local_chunk(
    local_param: torch.Tensor,
    spec: WeightSpec,
    phys_size: int,
    data_offset: int,
    granularity: int,
    device_id: int,
    htype: cuda.CUmemAllocationHandleType,
    local_handles: List[int],
    local_export_fds: List[int],
    *,
    free_original: bool = True,
) -> Tuple[int, Union[bytes, int]]:
    """Move one local expert chunk into a new handle of ``phys_size`` bytes and export it.

    The handle and, on POSIX_FD, the exported FD are appended to ``local_handles`` and
    ``local_export_fds`` as soon as they exist, so the caller's rollback releases them.

    Returns:
        ``(handle, payload)``: the handle and its export (FABRIC bytes or a POSIX FD).
    """
    # (a) Create the fabric handle
    handle = create_fabric_handle(phys_size, device_id, handle_type=htype)
    local_handles.append(handle)

    # (b) Reserve temp VA, map, set access, create tensor view
    temp_va = reserve_va(phys_size, granularity)
    mapped = False
    try:
        map_handle(temp_va, phys_size, handle, 0)
        mapped = True
        set_access(temp_va, phys_size, device_id)

        # Create a flat tensor view at data_offset within the
        # mapped VA, sized exactly to the chunk.
        data_ptr = temp_va + data_offset
        handle_tensor = tensor_from_ptr(
            ptr=data_ptr,
            shape=spec.chunk_shape,
            dtype=spec.dtype,
            device_id=device_id,
        )

        # (c) Copy local param into the handle memory
        handle_tensor.copy_(local_param)
        torch.cuda.synchronize(device_id)

        # (d) Free the original param to reclaim memory
        if free_original:
            local_param.untyped_storage().resize_(0)
            torch.cuda.empty_cache()

        # (e) Unmap temp VA (handle stays alive)
        unmap_va(temp_va, phys_size)
        mapped = False
    finally:
        if mapped:
            try:
                unmap_va(temp_va, phys_size)
            except Exception as e:
                logger.warning(
                    f"[DWDPTransport] temp VA unmap on error path failed (ignored): {e!r}"
                )
        free_va(temp_va, phys_size)

    # (f) Export for the peers
    exported = _export_handle(handle, htype)
    if htype == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR:
        # Track local FD so it can be closed at release time.
        # It must remain open through Phase 2 so peers can
        # pidfd_getfd it.
        local_export_fds.append(int(exported))
    return handle, exported


def _check_peer_exports(
    reports: List[Tuple[Optional[str], Union[bytes, int, None]]], *, layer_idx: int, name: str
) -> None:
    """The group's verdict on one Phase-1 allgather, before any rank imports a handle of it.

    ``reports[p]`` is rank ``p``'s ``(status, payload)``: its error (None on success) and its
    export.  Every rank checks the same list, so either every rank goes on to import or every
    rank raises the same error.  The handles need no geometry check: every rank computes each
    handle's size and data offset with ``handle_geometry`` from the partition, the granularity
    and the expert shape and dtype that ``setup_dwdp``'s handshake agreed on.

    Raises:
        RuntimeError: Listing every rank whose export failed.
    """
    problems = [
        f"rank {peer_rank} failed to export its handle: {status}"
        for peer_rank, (status, _payload) in enumerate(reports)
        if status is not None
    ]
    if problems:
        raise RuntimeError(
            f"[DWDPTransport] Layer {layer_idx} {name}: {'; '.join(problems)}. No peer handle "
            f"was imported; every rank of the DWDP group raises this."
        )


def agree_on_transport(
    comm: GroupComm,
    device_id: int,
) -> Tuple[cuda.CUmemAllocationHandleType, List[int]]:
    """Collectively agree on FABRIC vs POSIX_FD transport across ``comm``.

    Uses blocking ``comm.allgather`` so ranks wait for peers still loading.

    Args:
        comm: DWDP group communicator providing blocking ``allgather``.
        device_id: Local CUDA device ordinal to probe.

    Returns:
        A ``(handle_type, all_pids)`` tuple. ``all_pids`` is empty for FABRIC
        and holds rank-ordered PIDs for POSIX_FD.

    Raises:
        RuntimeError: On malformed peer reports, probe errors, or cross-host POSIX.
    """
    use_fabric, gathered_pids = agree_on_peer_handle_type(
        comm,
        lambda: (
            peer_handle_type(device_id) == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        ),
        label="[DWDPTransport]",
        extra=os.getpid(),
    )
    if use_fabric:
        return cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, []
    return (
        cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        [int(pid) for pid in gathered_pids],
    )


class DWDPTransport:
    """MNNVL handle allocation and cross-process exchange for DWDP.

    This class manages the full lifecycle of MNNVL fabric handles:
    allocation, data population, export/import via an MPI communicator,
    and creation of peer tensor views for P2P reads.

    Use the ``create()`` class method to construct an instance. After
    construction, ``get_handle_set()`` provides handles for WeightBuffer
    and ``get_peer_views()`` provides read-only tensor views for
    WeightManager.

    Attributes:
        dwdp_rank: This process's DWDP rank.
        dwdp_size: Total number of DWDP ranks.
        device_id: CUDA device ordinal.
        granularity: VMM page granularity in bytes.
    """

    __slots__ = (
        "_dwdp_rank",
        "_dwdp_size",
        "_device_id",
        "_granularity",
        "_handle_set",
        "_peer_views",
        "_local_handles",
        "_imported_handles",
        "_peer_va_mappings",
        "_local_export_fds",
        "_released",
    )

    def __init__(
        self,
        dwdp_rank: int,
        dwdp_size: int,
        device_id: int,
        granularity: int,
        handle_set: MnnvlHandleSet,
        peer_views: Dict[Tuple[int, int, str], torch.Tensor],
        local_handles: List[int],
        imported_handles: List[int],
        peer_va_mappings: List[Tuple[int, int]],
        local_export_fds: List[int],
    ) -> None:
        """Internal constructor. Use DWDPTransport.create() instead.

        Args:
            dwdp_rank: This process's DWDP rank.
            dwdp_size: Total number of DWDP ranks.
            device_id: CUDA device ordinal.
            granularity: VMM page granularity in bytes.
            handle_set: Local MNNVL handles for WeightBuffer.
            peer_views: Immutable tensor views into peer MNNVL memory.
            local_handles: Raw local handle integers (for cleanup).
            imported_handles: Raw imported handle integers (for cleanup).
            peer_va_mappings: List of (va, size) for peer VA regions (for cleanup).
        """
        self._dwdp_rank = dwdp_rank
        self._dwdp_size = dwdp_size
        self._device_id = device_id
        self._granularity = granularity
        self._handle_set = handle_set
        self._peer_views = peer_views
        self._local_handles = local_handles
        self._imported_handles = imported_handles
        self._peer_va_mappings = peer_va_mappings
        self._local_export_fds = local_export_fds
        self._released = False

    @classmethod
    def create(
        cls,
        layer_weight_specs: LayerWeightSpecs,
        local_params: Dict[Tuple[int, str], torch.Tensor],
        comm: GroupComm,
        dwdp_rank: int,
        device_id: int,
        partition: ExpertPartition,
        *,
        handle_type: Optional[cuda.CUmemAllocationHandleType] = None,
        all_pids: Optional[List[int]] = None,
        granularity: Optional[int] = None,
    ) -> DWDPTransport:
        """Allocate MNNVL handles, populate them, and exchange with all peers.

        This is the main entry point. Each of the ``partition.dwdp_size``
        processes calls this method concurrently. The method:

        1. For each (layer_idx, weight_name) — one at a time to limit peak
           memory usage — every rank in the DWDP communicator:
           a. Allocates a fabric handle of ``handle_geometry`` of its range.
           b. Maps the handle to a temporary VA and copies the local parameter
              tensor into it at the correct ``data_offset``.
           c. Frees the original parameter tensor immediately.
           d. Unmaps the temporary VA (the physical handle persists).
           e. Exports the handle and shares it with every peer via a
              per-pair ``comm.allgather((status, payload))``, which a rank
              also enters after a-e failed, with the error as its status.
              If any rank failed, every rank raises after this allgather
              (``_check_peer_exports``), before any import.  The allgather
              is itself a synchronization point so no explicit barrier is
              needed between Phase 1 iterations.
        2. For each (layer_idx, weight_name) and each peer rank (skipping self):
           a. Retrieves the peer's exported payload from the Phase 1
              allgather cache (or exchanges FDs collectively via SCM_RIGHTS).
           b. Imports the peer handle.
           c. Maps it whole, with the size of the peer's range, and creates
              a tensor view of the peer's rows for P2P reads.
        3. ``comm.allgather(status)`` after all imports — ensures no rank
           starts consuming peer views before every rank has finished
           importing, and makes an import failure on any rank raise on
           every rank.

        Args:
            layer_weight_specs: Per-layer weight specifications. Keys are layer
                indices, values are dicts mapping weight names to WeightSpec.
            local_params: Local parameter tensors keyed by (layer_idx, name).
                Each tensor has shape == spec.chunk_shape and is on the correct
                CUDA device. These tensors are consumed (freed) during the call.
            comm: The DWDP group's communicator, an mpi4py sub-communicator or
                a ``StoreDwdpGroup`` (created by DwdpManager).  Must have
                exactly ``partition.dwdp_size`` ranks.
            dwdp_rank: This process's DWDP rank (0..partition.dwdp_size-1).
            device_id: CUDA device ordinal.
            partition: The expert partition the DWDP group agreed on in
                ``setup_dwdp``.  A rank's range sizes the handle it exports,
                which every peer maps whole, and the rows of the peers'
                views of it.
            handle_type: Optional pre-agreed peer handle type from
                ``agree_on_transport()``.
            all_pids: Optional rank-ordered peer PIDs for pre-agreed POSIX_FD.
            granularity: Optional pre-agreed VMM allocation granularity in bytes.

        Returns:
            Ready-to-use DWDPTransport with handles and peer views.

        Raises:
            ValueError: If local_params keys do not match layer_weight_specs or
                if pre-agreed transport arguments are only partially provided.
            RuntimeError: If any CUDA operation fails, on any rank: every rank
                raises after the same allgather.
        """
        if handle_type is None and all_pids is None and granularity is None:
            htype, gathered_pids = agree_on_transport(comm, device_id)
            is_posix_fd = (
                htype == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
            gran_error = None
            local_granularity: Optional[int] = None
            try:
                local_granularity = get_allocation_granularity(device_id, handle_type=htype)
            except Exception as exc:  # noqa: BLE001 - reported collectively below
                gran_error = _describe_error(exc)
            gran_reports = comm.allgather(("granularity", local_granularity, gran_error))
            gran_failed = [
                f"rank {rank}: {err}"
                for rank, (_tag, _gran, err) in enumerate(gran_reports)
                if err is not None
            ]
            if gran_failed:
                raise RuntimeError(
                    "[DWDPTransport] Allocation granularity query failed on one or more ranks: "
                    + "; ".join(gran_failed)
                    + ". Every rank of the DWDP group raises this."
                )
            all_granularities = [int(gran) for _tag, gran, _err in gran_reports]
            if len(set(all_granularities)) > 1:
                detail = ", ".join(f"rank {r}={g}" for r, g in enumerate(all_granularities))
                raise RuntimeError(
                    f"[DWDPTransport] Ranks reported unequal allocation granularities ({detail}); "
                    "every rank of the DWDP group raises this."
                )
            assert local_granularity is not None
            granularity = local_granularity
        elif (
            handle_type is not None
            and granularity is not None
            and (
                handle_type
                != cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
                or (all_pids is not None and len(all_pids) == partition.dwdp_size)
            )
        ):
            htype = handle_type
            gathered_pids = list(all_pids or [])
            is_posix_fd = (
                htype == cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
            )
        else:
            raise ValueError(
                "[DWDPTransport] Pass either none or all of the pre-agreed transport state "
                "(handle_type, granularity, and all_pids for POSIX_FD)."
            )

        peer_pidfds: Dict[int, int] = {}
        # Local exported FDs must outlive every peer's Phase 2 FD transfer.
        # They are closed right after the Phase 3 allgather.
        # Imported FDs are closed inline after cuMemImportFromShareableHandle.
        # This caps FD usage at ~num_handles; the list is empty for FABRIC.
        local_export_fds: List[int] = []

        dwdp_size = partition.dwdp_size
        local_start, local_end = partition.range_of(dwdp_rank)
        peer_ranges = partition.peer_ranges

        # Validate that every (layer_idx, name) in specs has a matching param
        expected_keys = set()
        for layer_idx, weight_specs in layer_weight_specs.items():
            for name in weight_specs:
                expected_keys.add((layer_idx, name))
        provided_keys = set(local_params.keys())
        if expected_keys != provided_keys:
            missing = expected_keys - provided_keys
            extra = provided_keys - expected_keys
            raise ValueError(f"local_params keys mismatch. Missing: {missing}, Extra: {extra}")

        handles: Dict[Tuple[int, str], int] = {}
        sizes: Dict[Tuple[int, str], int] = {}
        local_handles: List[int] = []
        imported_handles: List[int] = []
        peer_va_mappings: List[Tuple[int, int]] = []
        peer_views: Dict[Tuple[int, int, str], torch.Tensor] = {}

        # Per-pair allgather result cache: (layer_idx, name) -> list[payload]
        # indexed by peer rank.  Populated in Phase 1, consumed in Phase 2.
        # Payload is ``bytes`` on FABRIC and ``int`` (FD) on POSIX_FD.
        all_exports: Dict[Tuple[int, str], List[Union[bytes, int]]] = {}
        use_scm_rights = False
        ordered_pairs = [
            (layer_idx, name)
            for layer_idx in sorted(layer_weight_specs.keys())
            for name in sorted(layer_weight_specs[layer_idx].keys())
        ]

        try:
            # ----------------------------------------------------------
            # Phase 1: Allocate local handles and allgather exports
            # ----------------------------------------------------------
            # Every rank iterates pairs in the same sorted order so that
            # per-pair comm.allgather calls match across ranks.
            for pair_idx, (layer_idx, name) in enumerate(ordered_pairs):
                spec = layer_weight_specs[layer_idx][name]
                key = (layer_idx, name)

                # On POSIX_FD with multiple ranks, keep the first weight's original
                # storage intact until pidfd_getfd / SCM_RIGHTS transport eligibility
                # is verified on the first real exported CUDA descriptor.
                defer_free = is_posix_fd and dwdp_size > 1 and pair_idx == 0

                # The handle spans the pages of this rank's range: the
                # handle_geometry() every importer computes for this
                # rank, and PageAlignedLayout.mnnvl_size, since a handle
                # maps only whole.
                phys_size, data_offset = handle_geometry(
                    spec.expert_bytes, local_start, local_end, granularity
                )
                export_error = None
                try:
                    handle, exported = _export_local_chunk(
                        local_params[key],
                        spec,
                        phys_size,
                        data_offset,
                        granularity,
                        device_id,
                        htype,
                        local_handles,
                        local_export_fds,
                        free_original=not defer_free,
                    )
                except Exception as exc:  # reported to the peers below
                    export_error = exc
                    report = (_describe_error(exc), None)
                else:
                    handles[key] = handle
                    sizes[key] = phys_size
                    report = (None, exported)

                # Entered by every rank, also after a local failure, so
                # the verdict below is made from the same reports on every
                # rank, before anything is imported.  comm.allgather
                # implicitly synchronizes all ranks on this
                # (layer_idx, name) — no explicit barrier required.
                reports = _allgather_keeping(comm, report, export_error)
                if export_error is not None:
                    raise export_error
                _check_peer_exports(reports, layer_idx=layer_idx, name=name)
                all_exports[key] = [payload for _status, payload in reports]

                if defer_free:
                    probe_err: Optional[str] = None
                    probe_errno: Optional[int] = None
                    try:
                        for probe_peer in range(dwdp_size):
                            if probe_peer == dwdp_rank:
                                continue
                            pidfd = _pidfd_open(gathered_pids[probe_peer])
                            peer_pidfds[probe_peer] = pidfd
                            probe_dup = _pidfd_getfd(pidfd, int(all_exports[key][probe_peer]))
                            try:
                                os.close(probe_dup)
                            except OSError:
                                pass
                    except _PidfdError as exc:
                        probe_err = str(exc)
                        probe_errno = exc.errno_value
                    except Exception as exc:  # noqa: BLE001
                        probe_err = _describe_error(exc)
                    probe_reports = comm.allgather(
                        ("pidfd_probe", probe_err, probe_errno, _net_namespace_id())
                    )
                    probe_failed = [
                        f"rank {rank}: {err}"
                        for rank, (_tag, err, _eno, _ns) in enumerate(probe_reports)
                        if err is not None
                    ]
                    if probe_failed:
                        for pidfd in peer_pidfds.values():
                            try:
                                os.close(pidfd)
                            except OSError:
                                pass
                        peer_pidfds.clear()
                        if all(
                            eno in (errno.EPERM, errno.ENOSYS)
                            for _tag, err, eno, _ns in probe_reports
                            if err is not None
                        ):
                            known_net_ns = {
                                ns for _tag, _err, _eno, ns in probe_reports if ns is not None
                            }
                            if len(known_net_ns) > 1:
                                raise RuntimeError(
                                    "[DWDPTransport] POSIX FD Unix socket fallback requires all "
                                    "ranks in the same network namespace (e.g. --network=host), "
                                    "but communicator ranks span multiple network namespaces. "
                                    "Every rank of the DWDP group raises this."
                                )
                            use_scm_rights = True
                        else:
                            raise RuntimeError(
                                "[DWDPTransport] POSIX FD pidfd import failed on one or more "
                                "ranks: "
                                + "; ".join(probe_failed)
                                + ". Every rank of the DWDP group raises this."
                            )
                    free_exc: Optional[Exception] = None
                    free_err: Optional[str] = None
                    try:
                        local_params[key].untyped_storage().resize_(0)
                        torch.cuda.empty_cache()
                    except Exception as exc:  # noqa: BLE001 - reported collectively below
                        free_exc = exc
                        free_err = _describe_error(exc)
                    free_reports = _allgather_keeping(
                        comm, ("first_weight_free", free_err), free_exc
                    )
                    if free_exc is not None:
                        raise free_exc
                    free_failed = [
                        f"rank {rank}: {err}"
                        for rank, (_tag, err) in enumerate(free_reports)
                        if err is not None
                    ]
                    if free_failed:
                        raise RuntimeError(
                            "[DWDPTransport] Failed to release original storage for "
                            f"layer {layer_idx} {name} on one or more ranks: "
                            + "; ".join(free_failed)
                            + ". Every rank of the DWDP group raises this."
                        )

                logger.debug(
                    f"[DWDPTransport] Rank {dwdp_rank}: exported + allgathered "
                    f"handle for layer={layer_idx} name={name} "
                    f"phys_size={phys_size} data_offset={data_offset}"
                )

            logger.info(
                f"[DWDPTransport] Rank {dwdp_rank}: all handles exported, importing peer handles..."
            )

            # ----------------------------------------------------------
            # Phase 2: Import peer handles and create tensor views
            # ----------------------------------------------------------
            # Failures become this rank's Phase 3 status; SCM_RIGHTS exchanges FDs per weight.
            import_error = None
            try:
                for layer_idx, name in ordered_pairs:
                    spec = layer_weight_specs[layer_idx][name]
                    weight_scm_fds: Optional[List[int]] = None
                    if is_posix_fd and use_scm_rights:
                        weight_scm_fds = exchange_posix_fd_via_scm_rights(
                            comm,
                            int(all_exports[(layer_idx, name)][dwdp_rank]),
                            gathered_pids,
                        )
                    try:
                        if import_error is not None:
                            continue
                        for peer_rank in range(dwdp_size):
                            if peer_rank == dwdp_rank:
                                continue
                            peer_local_start, peer_local_end = peer_ranges[peer_rank]
                            phys_size, peer_data_offset = handle_geometry(
                                spec.expert_bytes, peer_local_start, peer_local_end, granularity
                            )

                            if is_posix_fd:
                                if use_scm_rights:
                                    assert weight_scm_fds is not None
                                    local_fd = weight_scm_fds[peer_rank]
                                    weight_scm_fds[peer_rank] = -1
                                else:
                                    peer_payload = all_exports[(layer_idx, name)][peer_rank]
                                    local_fd = _pidfd_getfd(
                                        peer_pidfds[peer_rank], int(peer_payload)
                                    )
                                try:
                                    imported_handle = _import_handle(local_fd, htype)
                                finally:
                                    try:
                                        os.close(local_fd)
                                    except OSError as e:
                                        logger.warning(
                                            f"[DWDPTransport] Failed to close "
                                            f"imported FD {local_fd}: {e}"
                                        )
                            else:
                                peer_payload = all_exports[(layer_idx, name)][peer_rank]
                                imported_handle = _import_handle(peer_payload, htype)
                            imported_handles.append(imported_handle)

                            # (c) Reserve VA, map the whole handle, set access.  On a
                            # failure the VA is unmapped and freed here, best effort, and
                            # the error is re-raised: the rollback releases only the
                            # complete mappings in peer_va_mappings.
                            peer_va = reserve_va(phys_size, granularity)
                            mapped = False
                            try:
                                map_handle(peer_va, phys_size, imported_handle, 0)
                                mapped = True
                                set_access(peer_va, phys_size, device_id)
                            except BaseException:
                                if mapped:
                                    try:
                                        unmap_va(peer_va, phys_size)
                                    except Exception as e:
                                        logger.warning(
                                            f"[DWDPTransport] peer VA unmap on error path failed "
                                            f"(ignored): {e!r}"
                                        )
                                try:
                                    free_va(peer_va, phys_size)
                                except Exception as e:
                                    logger.warning(
                                        f"[DWDPTransport] peer VA free on error path failed "
                                        f"(ignored): {e!r}"
                                    )
                                raise
                            peer_va_mappings.append((peer_va, phys_size))

                            peer_data_ptr = peer_va + peer_data_offset
                            peer_tensor = tensor_from_ptr(
                                ptr=peer_data_ptr,
                                shape=(peer_local_end - peer_local_start,)
                                + tuple(spec.chunk_shape[1:]),
                                dtype=spec.dtype,
                                device_id=device_id,
                            )

                            view_key = (peer_rank, layer_idx, name)
                            peer_views[view_key] = peer_tensor

                            logger.debug(
                                f"[DWDPTransport] Rank {dwdp_rank}: imported "
                                f"peer={peer_rank} layer={layer_idx} name={name} "
                                f"peer_data_offset={peer_data_offset}"
                            )
                    except Exception as exc:  # reported to the peers in Phase 3
                        if import_error is None:
                            import_error = exc
                        if not use_scm_rights:
                            break
                    finally:
                        if weight_scm_fds is not None:
                            for leftover_fd in weight_scm_fds:
                                if leftover_fd >= 0:
                                    try:
                                        os.close(leftover_fd)
                                    except OSError:
                                        pass
            except Exception as exc:  # reported to the peers in Phase 3
                if import_error is None:
                    import_error = exc

            # ----------------------------------------------------------
            # Phase 3: allgather(status) — all handles imported
            # ----------------------------------------------------------
            # Every rank enters this allgather, also after a failed import,
            # so it synchronizes the group and an import failure on any rank
            # raises on every rank here.
            import_status = None if import_error is None else _describe_error(import_error)
            statuses = _allgather_keeping(comm, import_status, import_error)
            for pidfd in peer_pidfds.values():
                try:
                    os.close(pidfd)
                except OSError as e:
                    logger.warning(f"[DWDPTransport] Failed to close pidfd {pidfd}: {e}")
            peer_pidfds.clear()
            if import_error is not None:
                raise import_error
            failed = [
                f"rank {rank}: {status}"
                for rank, status in enumerate(statuses)
                if status is not None
            ]
            if failed:
                raise RuntimeError(
                    f"[DWDPTransport] Importing the peer handles failed on "
                    f"{'; '.join(failed)}. Every rank of the DWDP group raises this."
                )

            # POSIX_FD: close our exported FDs.  They had to stay open
            # through Phase 2 so peers could ``pidfd_getfd`` them, but
            # the Phase 3 allgather above guarantees every peer has
            # finished doing so.  Closing here (instead of at ``release()``)
            # caps peak fd usage during setup at ~num_handles per rank.
            for fd in local_export_fds:
                try:
                    os.close(fd)
                except OSError as e:
                    logger.warning(f"[DWDPTransport] Failed to close local export FD {fd}: {e}")
            local_export_fds.clear()

            logger.info(
                f"[DWDPTransport] Rank {dwdp_rank}: setup complete. "
                f"{len(handles)} local handles, "
                f"{len(peer_views)} peer views."
            )

            handle_set = MnnvlHandleSet(handles=handles, sizes=sizes)

            return cls(
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                device_id=device_id,
                granularity=granularity,
                handle_set=handle_set,
                peer_views=peer_views,
                local_handles=local_handles,
                imported_handles=imported_handles,
                peer_va_mappings=peer_va_mappings,
                local_export_fds=local_export_fds,
            )

        except BaseException as exc:
            # On failure, log the original exception then clean up everything
            # we allocated so far.
            logger.error(
                f"[DWDPTransport] Rank {dwdp_rank}: create() failed with {exc!r}; "
                f"cleaning up partial allocations"
            )
            for pidfd in peer_pidfds.values():
                try:
                    os.close(pidfd)
                except OSError:
                    pass
            _cleanup_resources(
                local_handles=local_handles,
                imported_handles=imported_handles,
                peer_va_mappings=peer_va_mappings,
                local_export_fds=local_export_fds,
            )
            raise

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_handle_set(self) -> MnnvlHandleSet:
        """Return the local MNNVL handle set for WeightBuffer.

        Each entry maps (layer_idx, weight_name) to a CUDA fabric handle
        containing this rank's local expert chunk.

        Returns:
            MnnvlHandleSet with handles and physical sizes.

        Raises:
            RuntimeError: If transport has been released.
        """
        if self._released:
            raise RuntimeError("DWDPTransport has been released")
        return self._handle_set

    def get_peer_views(self) -> Dict[Tuple[int, int, str], torch.Tensor]:
        """Return immutable P2P tensor views into every peer's MNNVL memory.

        Keys are (peer_rank, layer_idx, weight_name). Each tensor holds the
        peer's experts: ``end - start`` rows of its range in the expert
        partition, which may differ from this rank's row count, and
        ``spec.chunk_shape[1:]``.  It is read-only (writes would corrupt the
        peer's data).

        Returns:
            Dict mapping (peer_rank, layer_idx, name) to tensor views.

        Raises:
            RuntimeError: If transport has been released.
        """
        if self._released:
            raise RuntimeError("DWDPTransport has been released")
        return self._peer_views

    @property
    def dwdp_rank(self) -> int:
        """This process's DWDP rank."""
        return self._dwdp_rank

    @property
    def dwdp_size(self) -> int:
        """Total number of DWDP ranks."""
        return self._dwdp_size

    @property
    def device_id(self) -> int:
        """CUDA device ordinal."""
        return self._device_id

    @property
    def granularity(self) -> int:
        """VMM page granularity in bytes."""
        return self._granularity

    @property
    def local_bytes_outside_torch(self) -> int:
        """Device memory of this rank's own expert chunks, held in local fabric handles.

        Handles imported from peers are not counted. 0 once released.
        """
        if self._released:
            return 0
        return sum(self._handle_set.sizes.values())

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def release(self) -> None:
        """Release all CUDA VMM resources. Idempotent.

        This unmaps all peer VA regions, releases imported handles, and
        releases local handles. After this call, ``get_handle_set()`` and
        ``get_peer_views()`` will raise RuntimeError.
        """
        if self._released:
            return
        self._released = True

        # Invalidate tensor views (they point to VA we are about to free)
        self._peer_views.clear()

        _cleanup_resources(
            local_handles=self._local_handles,
            imported_handles=self._imported_handles,
            peer_va_mappings=self._peer_va_mappings,
            local_export_fds=self._local_export_fds,
        )

        self._local_handles.clear()
        self._imported_handles.clear()
        self._peer_va_mappings.clear()
        self._local_export_fds.clear()

        logger.debug(f"[DWDPTransport] Rank {self._dwdp_rank}: released all resources")

    def __del__(self) -> None:
        """Clean up on garbage collection (best-effort; errors logged to debug)."""
        try:
            self.release()
        except Exception as e:
            logger.debug(f"[DWDPTransport] __del__ release failed (ignored): {e!r}")

    def __enter__(self) -> DWDPTransport:
        """Context manager entry."""
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        """Context manager exit — release resources."""
        self.release()
        return False


def _cleanup_resources(
    local_handles: List[int],
    imported_handles: List[int],
    peer_va_mappings: List[Tuple[int, int]],
    local_export_fds: List[int],
) -> None:
    """Best-effort cleanup of CUDA resources.

    Unmap and free all peer VA regions, release imported handles, then
    release local handles.  Errors are logged but not raised so that
    cleanup proceeds as far as possible.

    The POSIX_FD path releases its FDs eagerly during ``create()`` —
    imported FDs are closed inline right after
    ``cuMemImportFromShareableHandle`` (which dups them internally), and
    local export FDs are closed right after the Phase 3 allgather — so by
    the time normal-path ``release()`` runs ``local_export_fds`` is
    already empty.  This function still iterates it because the
    error-path caller invokes us with whatever FDs were tracked at the
    moment of failure, which may include in-flight export FDs that the
    Phase 3 cleanup never reached.

    Args:
        local_handles: Local MNNVL handle integers.
        imported_handles: Imported MNNVL handle integers.
        peer_va_mappings: List of (va, size) for peer VA regions.
        local_export_fds: POSIX FDs returned by cuMemExportToShareableHandle
            that have not yet been closed (POSIX_FD path only).
    """
    # Step 1: Unmap and free peer VA regions
    for va, size in peer_va_mappings:
        try:
            unmap_va(va, size)
        except Exception as e:
            logger.warning(f"[DWDPTransport] Failed to unmap peer VA 0x{va:x}: {e}")
        try:
            free_va(va, size)
        except Exception as e:
            logger.warning(f"[DWDPTransport] Failed to free peer VA 0x{va:x}: {e}")

    # Step 2: Release imported handles
    for h in imported_handles:
        try:
            release_handle(h)
        except Exception as e:
            logger.warning(f"[DWDPTransport] Failed to release imported handle {h}: {e}")

    # Step 3: Release local handles
    for h in local_handles:
        try:
            release_handle(h)
        except Exception as e:
            logger.warning(f"[DWDPTransport] Failed to release local handle {h}: {e}")

    # Step 4: Defensively close any local export FDs still tracked (only
    # populated on the POSIX_FD failure path; empty on the normal path
    # since Phase 3 already closed them).
    for fd in local_export_fds:
        try:
            os.close(fd)
        except OSError as e:
            logger.warning(f"[DWDPTransport] Failed to close local export FD {fd}: {e}")
