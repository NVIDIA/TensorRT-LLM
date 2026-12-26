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
import functools
import math
import os
import platform
import threading
import typing
from contextvars import ContextVar
from typing import (Any, Dict, List, Optional, Protocol, Tuple, TypedDict,
                    Union, overload)

import torch
from torch import nn

from tensorrt_llm._torch.distributed.allreduce_helper import \
    CustomAllReduceHelper
from tensorrt_llm._torch.distributed.mnnvl_memory import (HelixCpMnnvlMemory,
                                                          MnnvlMemory)
from tensorrt_llm._torch.distributed.symm_mem_allreduce import \
    SymmetricMemoryAllReduce
from tensorrt_llm._torch.memory.monitor import names as monitor_names
from tensorrt_llm._torch.memory.monitor import startup as monitor_startup
from tensorrt_llm._torch.utils import get_model_extra_attrs
from tensorrt_llm._utils import mpi_comm, mpi_disabled, torch_pybind11_abi
from tensorrt_llm.bindings import internal as _tllm_internal
from tensorrt_llm.bindings.internal.runtime import McastGPUBuffer
from tensorrt_llm.bindings.internal.thop import BufferKind
from tensorrt_llm.functional import (AllReduceFusionOp, AllReduceParams,
                                     AllReduceStrategy, MoEAllReduceParams)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

# Feature flag: GEMM→NCCL-window zero-copy (writes GEMM output directly into
# the window buffer so the allreduce needs no extra copy).  On by default
# (1); set TLLM_NCCL_SYMMETRIC_ZERO_COPY=0 to disable.
# Evaluated once at import — O(1) module-global lookup on every call,
# equivalent to a C++ static-bool cached env var.
_NCCL_SYMMETRIC_ZERO_COPY: bool = (os.environ.get(
    "TLLM_NCCL_SYMMETRIC_ZERO_COPY", "1") == "1")

# Bytes of the full all-reduce message (tokens * hidden * ranks * element size) up to which the
# MNNVL path uses the one-shot kernel; mirrors kOneShotSizeThreshold in thop/allreduceOp.cpp and
# the same TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES override, so the lamport workspace is sized for it.
_MNNVL_ONE_SHOT_THRESHOLD_BYTES = int(
    os.environ.get("TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES", 64 * 1024 * 8 * 2))
if _MNNVL_ONE_SHOT_THRESHOLD_BYTES < 0:
    # The native side rejects a negative value too; fail at import with the variable's name.
    raise ValueError(
        "TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES must be a non-negative integer, got "
        f"{_MNNVL_ONE_SHOT_THRESHOLD_BYTES}")

# Allocating these workspaces is a TP-wide collective, so whether a rank
# allocates must not depend on which thread builds its model: RpcWorker builds
# rank 0 on an RPC executor thread and the other ranks on their main thread.
# The caches are therefore shared by all threads of the process, and a
# per-mapping lock serializes each allocation.
_allreduce_workspaces: Dict[Mapping, Tuple[list, torch.Tensor]] = {}
_lowprecision_allreduce_workspaces: Dict[Mapping, Tuple[list,
                                                        torch.Tensor]] = {}
_allreduce_workspace_locks: Dict[Mapping, threading.Lock] = {}
_allreduce_workspace_locks_guard = threading.Lock()


def _get_allreduce_workspace_lock(mapping: Mapping) -> threading.Lock:
    with _allreduce_workspace_locks_guard:
        return _allreduce_workspace_locks.setdefault(mapping, threading.Lock())


# Mirrored by the autotune context so Dynamo can guard this branch without
# tracing the stateful AutoTuner singleton.
_ALLREDUCE_AUTOTUNER_TUNING_MODE = False


def set_allreduce_autotuner_tuning_mode(is_tuning_mode: bool) -> None:
    """Set the Dynamo-safe AllReduce autotuner mode mirror."""
    global _ALLREDUCE_AUTOTUNER_TUNING_MODE
    _ALLREDUCE_AUTOTUNER_TUNING_MODE = is_tuning_mode


class _MpiCommProtocol(Protocol):

    def py2f(self) -> int:
        ...

    def allreduce(self, value: int) -> int:
        ...

    def Get_size(self) -> int:
        ...

    def Dup(self) -> "_MpiCommProtocol":
        ...

    def Free(self) -> None:
        ...


class _MnnvlWorkspace(TypedDict):
    handle: McastGPUBuffer
    uc_buffer: torch.Tensor
    buffer_flags: torch.Tensor
    buffer_size_bytes: int
    # An MPI communicator under MPI, the TP ProcessGroup under a non-MPI orchestrator (Ray).
    # None between checkpoint_prepare() and a successful checkpoint_restore().
    comm: Optional[Union[_MpiCommProtocol, "torch.distributed.ProcessGroup"]]
    # Set once the workspace is handed out during CUDA graph capture: the captured graphs launch on its buffers and
    # flags, so a larger workspace that replaces it must keep it alive.
    captured: bool


_named_allreduce_topology_warmups = set()
_named_allreduce_topology_warmups_lock = threading.Lock()


def _warmup_named_allreduce_topology(mapping: Mapping, group_name: str) -> None:
    """Complete native TP topology discovery before PCG capture.

    ``allreduce_pg_by_name`` keeps its optimized C++ collective implementation.
    Its one-time ProcessGroup setup and first NCCL launch must happen eagerly:
    a CUDA graph capture is not a safe place to initialize host-side c10d
    metadata or lazily create the communicator.  Cache per group so model
    construction pays this cost once, not once per all-reduce module.
    """
    if (not group_name or not torch.cuda.is_available()
            or torch.compiler.is_compiling()):
        return
    with _named_allreduce_topology_warmups_lock:
        if group_name in _named_allreduce_topology_warmups:
            return
        token = torch.ones(1, device="cuda", dtype=torch.float32)
        # ``tp_group`` lists global ranks and the native op looks the rank up
        # in it, so pass the global rank (as the all-reduce itself does), not
        # the group-local ``tp_rank``: a TP group that does not start at rank 0
        # (PP or CP > 1) would not contain ``tp_rank``.
        torch.ops.trtllm.allreduce_pg_warmup_by_name(
            token, mapping.tp_group, torch.distributed.get_rank(), group_name)
        _named_allreduce_topology_warmups.add(group_name)


def warmup_named_allreduce_topologies(model: nn.Module) -> None:
    """Warm each named TP group used by the model's ``AllReduce`` modules, once and in a fixed order."""
    if not mpi_disabled():
        return
    mappings = {}
    for module in model.modules():
        if isinstance(module, AllReduce) and module._group_name:
            mappings.setdefault(module._group_name, module.mapping)
    # The first collective on each group creates its NCCL communicator.
    with monitor_startup.region(monitor_names.REGION_TORCH_DISTRIBUTED_NCCL):
        for group_name in sorted(mappings):
            _warmup_named_allreduce_topology(mappings[group_name], group_name)


def get_allreduce_workspace(mapping: Mapping) -> torch.LongTensor:
    with _get_allreduce_workspace_lock(mapping):
        if mapping not in _allreduce_workspaces:
            ipc_buffers, workspace = CustomAllReduceHelper.allocate_allreduce_fusion_workspace(
                mapping,
                CustomAllReduceHelper.max_workspace_size_auto(
                    mapping.tp_size, support_deterministic=False),
            )
            _allreduce_workspaces[mapping] = (ipc_buffers, workspace)
        return _allreduce_workspaces[mapping][1]


def allocate_low_presicion_allreduce_workspace(mapping: Mapping) -> None:
    with _get_allreduce_workspace_lock(mapping):
        if mapping not in _lowprecision_allreduce_workspaces:
            ipc_buffers, workspace = CustomAllReduceHelper.allocate_lowprecision_workspace(
                mapping,
                CustomAllReduceHelper.max_workspace_size_lowprecision(
                    mapping.tp_size),
            )
            _lowprecision_allreduce_workspaces[mapping] = (ipc_buffers,
                                                           workspace)
            CustomAllReduceHelper.initialize_lowprecision_buffers(
                workspace, mapping.tp_size)


def _initialize_allreduce_mnnvl_protocol(workspace: _MnnvlWorkspace,
                                         *,
                                         converge_errors: bool = True) -> None:
    """Reset Lamport buffers and control flags after allocation or restore."""
    buffer_size_bytes = workspace["buffer_size_bytes"]
    num_bytes_to_clear = [0] * 4
    local_error: Optional[Exception] = None
    try:
        # FlashInfer #3950: these tensors may have been created during CUDA
        # graph warmup under inference mode, so reset them under inference
        # mode as well.
        with torch.inference_mode():
            workspace["uc_buffer"].fill_(-0.0)
            workspace["buffer_flags"].copy_(
                torch.tensor(
                    [0, 2, buffer_size_bytes, 0, *num_bytes_to_clear, 0],
                    dtype=torch.uint32,
                    device=workspace["buffer_flags"].device,
                ))
        torch.cuda.synchronize()
    except Exception as error:
        local_error = error

    if converge_errors:
        comm = workspace["comm"]
        assert comm is not None
        if not _mnnvl_workspace_all_succeeded(comm, local_error is None):
            raise RuntimeError(
                "MNNVL all-reduce protocol reset failed on at least one rank"
            ) from local_error
    if local_error is not None:
        raise local_error


def _is_valid_tp_group_pg(mapping: Mapping, pg: Any) -> bool:
    """Whether ``pg`` is a ProcessGroup covering ``mapping.tp_group`` at ``mapping.tp_rank``."""
    if pg is None:
        return False
    has_tp_group = hasattr(mapping, "tp_group")
    tp_group = tuple(mapping.tp_group) if has_tp_group else ()
    tp_size = getattr(mapping, "tp_size", len(tp_group))
    if tp_size <= 0 or pg.size() != tp_size:
        return False
    if has_tp_group and len(tp_group) != tp_size:
        return False
    if hasattr(pg, "rank") and hasattr(mapping, "tp_rank"):
        if pg.rank() != mapping.tp_rank:
            return False
    if (has_tp_group and isinstance(pg, torch.distributed.ProcessGroup)
            and torch.distributed.is_initialized()):
        if tuple(torch.distributed.get_process_group_ranks(pg)) != tp_group:
            return False
    return True


def _is_valid_mpi_tp_membership(mapping: Mapping, parent: Any) -> bool:
    """Whether ``parent`` can validly form a collective over ``mapping.tp_group`` with this rank."""
    if parent is None:
        return False
    tp_group = tuple(getattr(mapping, "tp_group", ()))
    tp_size = getattr(mapping, "tp_size", len(tp_group))
    if tp_size <= 0 or len(tp_group) != tp_size or len(
            set(tp_group)) != tp_size:
        return False
    parent_size = parent.Get_size()
    if parent_size < tp_size or min(tp_group) < 0 or max(
            tp_group) >= parent_size:
        return False
    if hasattr(parent, "Get_rank") and parent.Get_rank() not in tp_group:
        return False
    return True


def _mpi_tp_rank_matches(mapping: Mapping, parent: Any) -> bool:
    """Whether ``mapping.tp_rank`` validly indexes this rank inside ``mapping.tp_group``."""
    tp_group = tuple(getattr(mapping, "tp_group", ()))
    tp_size = getattr(mapping, "tp_size", len(tp_group))
    tp_rank = getattr(mapping, "tp_rank", None)
    if tp_rank is None or not (0 <= tp_rank <
                               tp_size) or len(tp_group) != tp_size:
        return False
    if (parent is not None and hasattr(parent, "Get_rank")
            and tp_group[tp_rank] != parent.Get_rank()):
        return False
    return True


def _is_valid_mpi_tp_group(mapping: Mapping, parent: Any) -> bool:
    """Whether ``parent`` is an MPI communicator validly covering ``mapping.tp_group`` at ``mapping.tp_rank``."""
    return (_is_valid_mpi_tp_membership(mapping, parent)
            and _mpi_tp_rank_matches(mapping, parent))


def _create_mpi_tp_group_comm(session: Any, tp_group: List[int]):
    """Create a TP-scoped MPI communicator over ``tp_group`` via ``Create_group``."""
    session_group = session.Get_group()
    try:
        group = session_group.Incl(tp_group)
    finally:
        session_group.Free()
    try:
        return session.Create_group(group)
    finally:
        group.Free()


def _get_mnnvl_workspace_comm(mapping: Mapping):
    """Return a TP-group-scoped communicator for MNNVL workspace setup and agreement.

    Under MPI this creates a communicator over ``mapping.tp_group`` via ``Create_group``
    (collective over that TP group only, never the whole parent communicator). Under a non-MPI
    orchestrator (Ray) there is no MPI communicator, so the TP ProcessGroup from the mapping's
    device mesh plays the same role.
    """
    if mpi_disabled():
        pg = mapping.tp_group_pg
        assert pg is not None, "TP ProcessGroup not initialised"
        if not _is_valid_tp_group_pg(mapping, pg):
            raise RuntimeError(
                f"TP ProcessGroup (size={pg.size()}) does not match mapping TP group "
                f"{list(getattr(mapping, 'tp_group', ()))}")
        return pg
    session = mpi_comm()
    tp_group = list(mapping.tp_group)
    if not _is_valid_mpi_tp_membership(mapping, session):
        session_size = session.Get_size() if session is not None else 0
        raise RuntimeError(
            f"MPI communicator size ({session_size}) cannot form TP group {tp_group}"
            f" for tp_rank={getattr(mapping, 'tp_rank', None)}")
    comm = _create_mpi_tp_group_comm(session, tp_group)
    local_rank_ok = _mpi_tp_rank_matches(mapping, session)
    try:
        all_rank_ok = _mnnvl_workspace_all_succeeded(comm, local_rank_ok)
    except Exception:
        if hasattr(comm, "Free"):
            comm.Free()
        raise
    if not all_rank_ok:
        if hasattr(comm, "Free"):
            comm.Free()
        raise RuntimeError(f"MPI TP rank mismatch for TP group {tp_group}"
                           f" (tp_rank={getattr(mapping, 'tp_rank', None)})")
    return comm


def _mnnvl_device_index(mapping: Mapping) -> int:
    """CUDA device index backing this rank's MNNVL buffers.

    Ray workers pick their device with torch.cuda.set_device() and may run under a remapped
    CUDA_VISIBLE_DEVICES, so the current device is authoritative there. Under MPI keep using the
    mapping's local rank.
    """
    return torch.cuda.current_device() if mpi_disabled() else mapping.local_rank


def use_mnnvl_fabric_handle(mapping: Mapping) -> bool:
    """Whether MNNVL multicast buffers of ``mapping`` use fabric handles (else POSIX FD IPC)."""
    return (os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1"
            or mapping.is_multi_node())


@functools.lru_cache(maxsize=None)
def _mcast_device_supported_cached(device_idx: int,
                                   use_fabric_handle: bool) -> bool:
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        from cuda import cuda

    err, = cuda.cuInit(0)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA Driver API error in cuInit: {repr(err)}")
    err, cu_dev = cuda.cuDeviceGet(device_idx)
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA Driver API error in cuDeviceGet: {repr(err)}")
    err, multicast_supported = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
        cu_dev,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            "CUDA Driver API error in cuDeviceGetAttribute"
            f"(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED): {repr(err)}")
    if not multicast_supported:
        return False
    if use_fabric_handle:
        err, fabric_supported = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
            cu_dev,
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                "CUDA Driver API error in cuDeviceGetAttribute"
                f"(CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED): {repr(err)}"
            )
        if not fabric_supported:
            return False
    return True


def mcast_device_supported(device_idx: Optional[int] = None,
                           use_fabric_handle: bool = False) -> bool:
    """Whether ``device_idx`` supports CUDA multicast (and fabric handles when requested).

    Mirrors the capability validation in ``McastDeviceMemory::McastDeviceMemory``.
    Driver errors propagate without poisoning the cache.
    """
    if not torch.cuda.is_available():
        return False
    resolved_device = (torch.cuda.current_device()
                       if device_idx is None else int(device_idx))
    return _mcast_device_supported_cached(resolved_device,
                                          bool(use_fabric_handle))


def _borrow_tp_collective_comm(mapping: Mapping) -> Any:
    """Return a borrowed TP-group communicator matching ``mapping.tp_group``, or None.

    Borrows ``mapping.tp_group_pg`` under non-MPI or the parent ``mpi_comm()`` when it already
    covers ``mapping.tp_group`` at ``mapping.tp_rank`` (full-world TP). Never creates an MPI
    subgroup.
    """
    tp_size = getattr(mapping, "tp_size", 1)
    tp_group = tuple(getattr(mapping, "tp_group", ()))
    if mpi_disabled():
        try:
            pg = mapping.tp_group_pg
        except (AttributeError, NotImplementedError):
            pg = None
        return pg if _is_valid_tp_group_pg(mapping, pg) else None
    parent = mpi_comm()
    if (_is_valid_mpi_tp_group(mapping, parent) and parent.Get_size() == tp_size
            and tp_group == tuple(range(tp_size))
            and hasattr(parent, "Get_rank") and hasattr(parent, "allreduce")
            and parent.Get_rank() == getattr(mapping, "tp_rank", -1)):
        return parent
    return None


def _resolve_tp_collective_comm(mapping: Mapping) -> Tuple[Any, bool]:
    """Return ``(comm, owns_comm)`` for a validated TP-group collective.

    Borrows ``mapping.tp_group_pg`` under non-MPI or the parent ``mpi_comm()`` when it already
    matches ``mapping.tp_group`` (``owns_comm=False``). Otherwise creates a TP-scoped MPI group
    communicator that the caller must release via ``comm.Free()`` (``owns_comm=True``).
    Returns ``(None, False)`` if no valid peer communicator covers ``mapping.tp_group``.
    """
    borrowed = _borrow_tp_collective_comm(mapping)
    if borrowed is not None:
        return borrowed, False
    if mpi_disabled():
        return None, False
    parent = mpi_comm()
    if not _is_valid_mpi_tp_membership(mapping, parent):
        return None, False
    tp_size = getattr(mapping, "tp_size", 1)
    tp_group = tuple(getattr(mapping, "tp_group", ()))
    if (parent.Get_size() == tp_size and tp_group == tuple(range(tp_size))
            and hasattr(parent, "Get_rank") and hasattr(parent, "allreduce")):
        return parent, False
    return _create_mpi_tp_group_comm(parent, list(tp_group)), True


_AUTO_PROBE_ERROR_FALLBACK: ContextVar[bool] = ContextVar(
    "_AUTO_PROBE_ERROR_FALLBACK", default=False)


def _tp_group_agree_or_raise(mapping: Mapping,
                             local_probe: typing.Callable[[], bool],
                             error_context: str,
                             mode_bit: Optional[bool] = None) -> bool:
    """Evaluate ``local_probe`` across ``mapping``'s TP group with consistent participation.

    Every rank in the TP group enters the collective whether ``local_probe`` returns True,
    returns False, or raises an exception. If any rank raised, the failing rank re-raises its
    original exception and healthy peers raise ``RuntimeError``.
    """
    tp_size = getattr(mapping, "tp_size", 1)
    enable_adp = getattr(mapping, "enable_attention_dp", False)
    if tp_size <= 1 or enable_adp:
        return bool(local_probe())

    local_ok = False
    capture_err: Optional[Exception] = None
    probe_err: Optional[Exception] = None
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing(
        ):
            capture_err = RuntimeError(
                f"{error_context} must run outside CUDA-graph capture")
    except Exception as exc:
        capture_err = exc
    if capture_err is None:
        try:
            local_ok = bool(local_probe())
        except Exception as exc:
            probe_err = exc

    comm, owns_comm = _resolve_tp_collective_comm(mapping)
    if comm is None:
        err = capture_err if capture_err is not None else probe_err
        if err is not None:
            raise err
        return False

    # Only once a real TP collective communicator exists may AUTO turn an optional capability
    # probe failure into a coordinated decline vote (0). Capture errors and non-AUTO callers
    # preserve their original exception and vote negative.
    if capture_err is not None:
        local_err: Optional[Exception] = capture_err
    elif probe_err is not None and _AUTO_PROBE_ERROR_FALLBACK.get():
        logger.debug(
            f"{error_context} probe failed ({probe_err!r}); falling back.")
        local_err = None
        local_ok = False
    else:
        local_err = probe_err

    if not mpi_disabled() and not _mpi_tp_rank_matches(mapping, mpi_comm()):
        local_ok = False

    try:
        size = _mnnvl_workspace_size(comm)
        if mode_bit is None:
            vote = -(size + 1) if local_err is not None else (
                1 if local_ok else 0)
        else:
            base = size + 1
            if local_err is not None:
                vote = -(base * base)
            elif not local_ok:
                vote = 0
            else:
                vote = base if mode_bit else 1
        total = _mnnvl_workspace_allreduce_int(comm, vote)
    finally:
        if owns_comm and hasattr(comm, "Free"):
            comm.Free()

    if total < 0:
        if local_err is not None:
            raise local_err
        raise RuntimeError(f"{error_context} failed on another TP rank")
    if mode_bit is None:
        return total == size
    base = size + 1
    return total == size or total == size * base


def mcast_group_supported(mapping: Mapping,
                          use_fabric_handle: Optional[bool] = None) -> bool:
    """Whether every rank in ``mapping``'s TP group supports CUDA multicast."""
    fabric = (use_mnnvl_fabric_handle(mapping)
              if use_fabric_handle is None else bool(use_fabric_handle))
    return _tp_group_agree_or_raise(
        mapping,
        lambda: mcast_device_supported(_mnnvl_device_index(mapping), fabric),
        "mcast_group_supported",
        mode_bit=fabric,
    )


def _make_mnnvl_mcast_buffer(comm, workspace_size_bytes: int, mapping: Mapping,
                             use_fabric_handle: bool) -> McastGPUBuffer:
    """Allocate the multicast workspace, handing C++ whichever communicator flavor we have."""
    if mpi_disabled():
        return McastGPUBuffer(
            workspace_size_bytes,
            mapping.tp_size,
            mapping.tp_rank,
            _mnnvl_device_index(mapping),
            use_fabric_handle,  # whether to use fabric handle or POSIX FD ipc
            process_group=comm,
            pybind11_abi=torch_pybind11_abi(),
        )
    # Pass the pre-split MPI communicator's Fortran handle to avoid redundant splitting in C++
    return McastGPUBuffer(
        workspace_size_bytes,
        mapping.tp_size,
        mapping.tp_rank,
        _mnnvl_device_index(mapping),
        use_fabric_handle,  # whether to use fabric handle or POSIX FD ipc
        comm.py2f(),  # Fortran handle for the MPI communicator
    )


def _mnnvl_workspace_size(comm) -> int:
    """Number of ranks in the communicator returned by _get_mnnvl_workspace_comm."""
    return comm.size() if mpi_disabled() else comm.Get_size()


def _mnnvl_workspace_allreduce_int(comm, value: int) -> int:
    """Sum a single host integer across ``comm`` without going through torch.distributed."""
    if mpi_disabled():
        flag = torch.tensor([int(value)], dtype=torch.int32)
        # Reach the CPU backend directly rather than going through torch.distributed: the public
        # collectives are c10d operators, and workspaces are set up while the model is still under
        # MetaInitMode, which redirects their dispatched at::empty to the meta device and then
        # rejects the operator. Ray builds the TP group with ``cuda:nccl,cpu:gloo``, so a CPU
        # backend is always there.
        work = comm._get_backend(torch.device("cpu")).allreduce([flag])
        work.wait()
        return int(flag.item())
    return int(comm.allreduce(int(value)))


def _mnnvl_workspace_all_succeeded(comm, local_success: bool) -> bool:
    """Whether every rank of the workspace communicator reported success.

    Workspace setup either happens on all ranks or on none: a rank that quietly skips MNNVL while
    its peers went ahead leaves them waiting on a handle exchange that will never complete.
    """
    return (_mnnvl_workspace_allreduce_int(
        comm, 1 if local_success else 0) == _mnnvl_workspace_size(comm))


def get_or_scale_allreduce_mnnvl_workspace(
        mapping: Mapping,
        dtype: torch.dtype,
        buffer_size_bytes: Optional[int] = None) -> _MnnvlWorkspace:
    """
    WORKSPACE is a entire memory allocation used for allreduce, while BUFFER refers to single lamport buffer.
    Each WORKSPACE contains NUM_LAMPORT_BUFFERS buffers.
    """

    allreduce_mnnvl_workspaces = MNNVLAllReduce.allreduce_mnnvl_workspaces
    if mapping in allreduce_mnnvl_workspaces:
        workspace = allreduce_mnnvl_workspaces[mapping]
        # The handle probe is a nanobind call, which dynamo cannot trace; the
        # compiled path relies on the pre-scaled workspace being attached.
        if (not torch.compiler.is_compiling()
                and not workspace["handle"].is_mapped()):
            raise RuntimeError("MNNVL workspace handles are not attached")
        if workspace["buffer_size_bytes"] >= (buffer_size_bytes or 0):
            return _mark_if_capturing(workspace)

    workspace_lock = MNNVLAllReduce._get_allreduce_mnnvl_workspace_lock(mapping)
    with workspace_lock:
        return _mark_if_capturing(
            _get_or_scale_allreduce_mnnvl_workspace(mapping, dtype,
                                                    buffer_size_bytes))


def _mark_if_capturing(workspace: _MnnvlWorkspace) -> _MnnvlWorkspace:
    """Record that a CUDA graph being captured launches on this workspace.

    A torch.compile'd region is marked while it is traced: its graph embeds the
    workspace buffers, so replacing the workspace later would leave it launching
    on freed memory whether or not a CUDA graph was captured. The capture probe
    is a bool-returning call that dynamo cannot trace.
    """
    if workspace["captured"]:
        return workspace
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing(
    ):
        workspace["captured"] = True
    return workspace


def _get_or_scale_allreduce_mnnvl_workspace(
        mapping: Mapping,
        dtype: torch.dtype,
        buffer_size_bytes: Optional[int] = None) -> _MnnvlWorkspace:

    NUM_LAMPORT_BUFFERS = 3

    # Use MNNVLAllReduce class to share across threads
    allreduce_mnnvl_workspaces = MNNVLAllReduce.allreduce_mnnvl_workspaces
    pending_comms = MNNVLAllReduce.allreduce_mnnvl_pending_comms

    # The handle probe is a nanobind call, which dynamo cannot trace; the
    # compiled path relies on the pre-scaled workspace being attached.
    if mapping in allreduce_mnnvl_workspaces and not torch.compiler.is_compiling(
    ):
        workspace = allreduce_mnnvl_workspaces[mapping]
        if not workspace["handle"].is_mapped():
            raise RuntimeError("MNNVL workspace handles are not attached")

    # A safe method to get the element size of the dtype
    elem_size = torch.tensor([], dtype=dtype).element_size()
    use_fabric_handle = use_mnnvl_fabric_handle(mapping)

    if mapping not in allreduce_mnnvl_workspaces or allreduce_mnnvl_workspaces[
            mapping]["buffer_size_bytes"] < (buffer_size_bytes or 0):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MNNVL all-reduce workspace creation or growth during CUDA graph capture: run each shape once "
                "outside capture first")
        if torch.compiler.is_compiling():
            # The scaling path allocates multicast memory over MPI/ProcessGroup
            # and synchronizes the device - none of which can run inside a
            # dynamo-traced region (and a post-capture rescale would leave
            # captured graphs holding freed buffer pointers).
            raise RuntimeError(
                f"[MNNVL] AllReduce workspace must grow to {buffer_size_bytes} "
                "bytes inside a torch.compile'd region, but allocation cannot "
                "run under tracing. Pre-scale the workspace before compiling "
                "via MNNVLAllReduce.prescale_workspace (ModelEngine "
                "does this for max_num_tokens x hidden_size).")
        # Initial buffer to be large enough to support 1024 tokens * 8192 hidden_dim
        init_buffer_size_bytes = max(1024 * 8192 * elem_size, buffer_size_bytes
                                     or 0)
        # Creating the workspace if it doesn't exist
        if mapping not in allreduce_mnnvl_workspaces:
            # A construction attempt that failed before publishing a workspace
            # left its communicator valid (McastDeviceMemory only borrows it),
            # so reuse it instead of leaking one world-wide split per module.
            comm = pending_comms.get(mapping)
            if comm is None:
                comm = _get_mnnvl_workspace_comm(mapping)
                pending_comms[mapping] = comm
            # Use the predefined buffer size if no buffer size is provided
            buffer_size_bytes = buffer_size_bytes or init_buffer_size_bytes
            if mapping.tp_rank == 0:
                logger.debug(
                    f"[MNNVL] Creating workspace for pp_rank {mapping.pp_rank}, tp_size {mapping.tp_size} with {buffer_size_bytes} bytes"
                )

        else:
            comm = allreduce_mnnvl_workspaces[mapping]["comm"]
            assert comm is not None
            # Safeguard against when buffer_size_bytes is None
            req_buffer_size_bytes = buffer_size_bytes or init_buffer_size_bytes
            # Increase the buffer size in 8 MiB granularity to avoid frequently scaling the buffer
            buffer_size_bytes = math.ceil(req_buffer_size_bytes /
                                          (8 * 1024 * 1024)) * (8 * 1024 * 1024)
            logger.debug(
                f"[MNNVL] Requested {req_buffer_size_bytes} bytes, is larger than the current workspace size. Scaling workspace for pp_rank {mapping.pp_rank}, tp_size {mapping.tp_size} from {allreduce_mnnvl_workspaces[mapping]['buffer_size_bytes']} to {buffer_size_bytes} bytes"
            )
        candidate_workspace: Optional[_MnnvlWorkspace] = None
        candidate_error: Optional[Exception] = None
        try:
            # Each workspace contains NUM_LAMPORT_BUFFERS buffers.
            workspace_size_bytes = NUM_LAMPORT_BUFFERS * buffer_size_bytes
            mcast_buf_handle = _make_mnnvl_mcast_buffer(comm,
                                                        workspace_size_bytes,
                                                        mapping,
                                                        use_fabric_handle)
            # We use per FP32 element in the buffer for lamport sync
            buffer = mcast_buf_handle.get_uc_buffer(
                mapping.tp_rank,
                (workspace_size_bytes // torch.float32.itemsize, ),
                torch.float32,
                0,
            )
            # Layout: [cur idx, dirty idx, bytes per buffer, dirty num stages,
            # numBytesToClear[4], access count ptr]. Filled in by
            # _initialize_allreduce_mnnvl_protocol once every rank has its buffers.
            buffer_flags = torch.tensor(
                [0] * 9,
                dtype=torch.uint32,
                device=torch.device("cuda", _mnnvl_device_index(mapping)),
            )
            candidate_workspace = {
                "handle": mcast_buf_handle,
                "uc_buffer": buffer,
                "buffer_flags": buffer_flags,
                "buffer_size_bytes": buffer_size_bytes,
                "comm": comm,
                "captured": False,
            }
        except Exception as error:
            candidate_error = error

        if not _mnnvl_workspace_all_succeeded(comm, candidate_error is None):
            raise RuntimeError(
                "MNNVL workspace construction failed on at least one rank"
            ) from candidate_error
        if candidate_error is not None:
            raise candidate_error
        assert candidate_workspace is not None
        # Also fences the handle exchange: every rank leaves this call knowing its peers have
        # their buffers, so nobody signals through memory another rank has not initialised.
        _initialize_allreduce_mnnvl_protocol(candidate_workspace)
        # Hand ownership of the communicator to the workspace.
        pending_comms.pop(mapping, None)
        previous_workspace = allreduce_mnnvl_workspaces.get(mapping)
        if previous_workspace is not None and previous_workspace["captured"]:
            # CUDA graphs captured on the previous workspace keep launching on its buffers and flags. One that no
            # capture used is released by the replacement below: every rank had synchronized its device before the
            # protocol reset above returned, so no kernel still uses it.
            MNNVLAllReduce.allreduce_mnnvl_retired_workspaces.setdefault(
                mapping, []).append(previous_workspace)
        allreduce_mnnvl_workspaces[mapping] = candidate_workspace
    return allreduce_mnnvl_workspaces[mapping]


def userbuffers_allreduce_finalize(
        input: torch.Tensor,
        force_applying_finalize: bool = False) -> torch.Tensor:
    output = torch.ops.trtllm.userbuffers_allreduce_finalize(
        input, force_applying_finalize)
    return output


def get_output_info(input: torch.Tensor, dim: int) -> List[int]:
    dim = dim % input.ndim
    output_shape = [
        val if idx != dim else -1 for idx, val in enumerate(input.shape)
    ]
    numel_base = -math.prod(output_shape)
    return {'output_shape': output_shape, 'numel_base': numel_base}


def filter_valid_input(
    input_list: typing.Sequence[torch.Tensor | None]
) -> tuple[list[torch.Tensor], list[bool]]:
    valid_list = [item is not None for item in input_list]
    return [item for item in input_list if item is not None], valid_list


def restore_full_output(valid_outputs: List[torch.Tensor],
                        valid_list: List[bool]) -> list[torch.Tensor | None]:
    idx = 0
    full_outputs = []
    for v in valid_list:
        full_outputs.append(valid_outputs[idx] if v else None)
        idx += int(v)
    return full_outputs


_AllGatherInput = torch.Tensor | list[torch.Tensor] | list[torch.Tensor | None]


def _allgather(
    input: _AllGatherInput,
    group: List[int],
    rank: int,
    group_name: Optional[str] = None,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> _AllGatherInput:
    '''
    Performs a collective all-gather across the given parallel group, for the given rank.

    Args:
        input (Union[Tensor, List[Tensor]]): The input tensor or tensor list.
        group (List[int]): The list of ranks to participate in the all-gather.
        rank (int): The rank of the current process.
        group_name (str): The registered ProcessGroup name, if available.
        dim (int): Gather along given dimension. By default -1.
        sizes(Optional[List[int]]): An optional list indicating 'input.shape[dim]' in all ranks. By default None.
    Returns:
        The gathered tensor or tensor list.
    '''
    if len(group) == 1:
        return input

    if sizes is not None:
        assert len(sizes) == len(group)
        if isinstance(input, torch.Tensor):
            assert input.shape[dim] == sizes[rank]
        else:
            assert all([
                val.shape[dim] == sizes[rank] for val in input
                if val is not None
            ])
    # Inputs are reshaped in this way to pass necessary shape information to the allgather op
    valid = None
    if isinstance(input, torch.Tensor):
        if mpi_disabled():
            torch_op = torch.ops.trtllm.allgather_pg_by_name
        else:
            torch_op = torch.ops.trtllm.allgather

        output_info = get_output_info(input, dim)
        input = input.contiguous().view(-1, output_info['numel_base'])
    else:
        input, valid = filter_valid_input(input)
        if mpi_disabled():
            torch_op = torch.ops.trtllm.allgather_list_pg_by_name
        else:
            torch_op = torch.ops.trtllm.allgather_list

        output_info = [get_output_info(val, dim) for val in input]
        input = [
            val.contiguous().view(-1, val_info['numel_base'])
            for val, val_info in zip(input, output_info)
        ]

    if mpi_disabled():
        output = torch_op(input, sizes, group, group_name)
    else:
        output = torch_op(input, sizes, group)

    def convert_output(x, x_info):
        if dim == 0:
            x = x.view(x_info['output_shape'])
        else:
            if sizes is None:
                x_list = x.chunk(len(group))
            else:
                x_list = x.split(sizes)
            x = torch.cat([x.reshape(x_info['output_shape']) for x in x_list],
                          dim=dim)
        return x

    if isinstance(input, torch.Tensor):
        output = convert_output(output, output_info)
    else:
        output = [
            convert_output(val, val_info)
            for val, val_info in zip(output, output_info)
        ]
        output = restore_full_output(output, valid)
    return output


@overload
def allgather(input: torch.Tensor,
              mapping: Mapping,
              dim: int = -1,
              sizes: Optional[List[int]] = None) -> torch.Tensor:
    ...


@overload
def allgather(input: List[torch.Tensor],
              mapping: Mapping,
              dim: int = -1,
              sizes: Optional[List[int]] = None) -> List[torch.Tensor]:
    ...


@overload
def allgather(input: list[torch.Tensor | None],
              mapping: Mapping,
              dim: int = -1,
              sizes: Optional[List[int]] = None) -> list[torch.Tensor | None]:
    ...


def allgather(
    input: _AllGatherInput,
    mapping: Mapping,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> _AllGatherInput:
    '''
    Add an operation that performs a collective all-gather across the TP group.

    If 'sizes' is 'None', the input tensors in the different ranks must have the same shape.
    Otherwise, 'sizes[i]' must be 'input.shape[dim]' at rank i, and the input tensors in
    the different ranks can only differ in shape at dimension `dim`.

    The input tensors in the same TP group are concatenated at dimension 'dim' to produce the output tensor.
    If 'sizes' is 'None', 'output.shape[dim] = input.shape[dim] * tp_group_size'.
    Otherwise, 'output.shape[dim] = sum(sizes)'.

    That operation is implemented using a torch op that wraps the NCCL all-gather collective operation or
    the NCCL group call of a series of NCCL broadcast collective operations. See the following materials for details.
    https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html#allgather,
    https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html#broadcast,
    https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html.

    Args:
        input: A tensor or a list of tensors. The output preserves any None slots.
        mapping (Mapping): The parallel mapping.
        dim (int): Gather along given dimension. By default -1.
        sizes(Optional[List[int]]): An optional list indicating 'input.shape[dim]' in all ranks. By default None.
    Returns:
        The gathered tensor or tensor list.
    '''
    group_name = mapping.tp_group_name if mpi_disabled() else None
    return _allgather(input, mapping.tp_group, mapping.tp_rank, group_name, dim,
                      sizes)


def cp_allgather(
    input: Union[torch.Tensor, List[torch.Tensor]],
    mapping: Mapping,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    '''
    Add an operation that performs a collective all-gather across the CP group.

    See `allgather` for more details on the inputs and implementation constraints.

    Args:
        input (Union[Tensor, List[Tensor]]): The input tensor or tensor list.
        mapping (Mapping): The parallel mapping.
        dim (int): Gather along given dimension. By default -1.
        sizes(Optional[List[int]]): An optional list indicating 'input.shape[dim]' in all ranks. By default None.
    Returns:
        The gathered tensor or tensor list.
    '''
    group_name = mapping.cp_group_name if mpi_disabled() else None
    return _allgather(input, mapping.cp_group, mapping.cp_rank, group_name, dim,
                      sizes)


def alltoall_helix(
    inputs: List[torch.Tensor],
    group: List[int],
) -> List[torch.Tensor]:
    '''
    Add an operation that performs a collective all-to-all across a given group.
    The operation is implemented using a torch op that wraps a NCCL group call of a series of
    NCCL send/recv operations to implement the all-to-all. See the following materials for details.
    https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html#all-to-all,
    https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html.
    Args:
        inputs (List[Tensor]): The input tensors.
            Its length must be a multiple of the group size,
            and all tensors in a group must have the same shape.
            All input tensors must be contiguous.
        group (List[int]): The group of ranks to participate in the all-to-all.
    Returns:
        The output tensors.
        For each group of input tensors (of size group size),
        there is one output tensor with shape (group size, *input shape).
    '''
    n_ranks = len(group)
    if n_ranks == 1:
        return inputs

    assert n_ranks > 0, "group must be non-empty"
    assert n_ranks == len(set(group)), "group must be unique"

    assert len(inputs) % n_ranks == 0,\
        "inputs length must be a multiple of the group size"
    num_lists = len(inputs) // n_ranks
    for il in range(num_lists):
        ref_input = inputs[il * n_ranks]
        assert all([inputs[i].shape == ref_input.shape for i in range(il * n_ranks + 1, (il + 1) * n_ranks)]),\
            "all input tensors in a group must have the same shape"

    return torch.ops.trtllm.alltoall_helix(inputs, group, num_lists)


class HelixAllToAllNative:
    """
    Manager for Helix All-to-All operations with MNNVL workspace management.

    Exchanges data along the cp_size dimension:
    - partial_o: [..., cp_size, kv_lora_rank] half-precision
    - softmax_stats: [..., cp_size, stats_width] float32, containing max/sum
      pairs or compact base-2 LSE (one float per head)
    """

    # Global cache: mapping -> instance
    _cache: Dict[Mapping, "HelixAllToAllNative"] = {}

    def __init__(self, mapping: Mapping, workspace: HelixCpMnnvlMemory,
                 workspace_tensor: torch.Tensor):
        """Private constructor - use get() instead."""
        self.mapping = mapping
        self.workspace = workspace
        self.workspace_tensor = workspace_tensor

    @staticmethod
    def get(mapping: Mapping) -> "HelixAllToAllNative":
        """
        Get or create a HelixAllToAllNative instance for the given configuration.

        Args:
            mapping: TensorRT-LLM mapping object containing cp_size and cp_rank

        Returns:
            Cached or newly-created HelixAllToAllNative instance
        """
        if mapping not in HelixAllToAllNative._cache:
            logger.info(
                f"Rank {mapping.cp_rank} initializing HelixCpMnnvlMemory for Helix"
            )
            MnnvlMemory.initialize()

            # Get workspace size (in bytes)
            workspace_size_per_rank = _tllm_internal.thop.get_helix_workspace_size_per_rank(
                mapping.cp_size)

            # Allocate MNNVL memory using CP communicator for Helix
            workspace = HelixCpMnnvlMemory(mapping, workspace_size_per_rank)
            workspace_tensor = workspace.as_torch_strided_tensor(torch.uint64)

            torch.ops.trtllm.initialize_helix_workspace(workspace_tensor,
                                                        mapping.cp_rank,
                                                        mapping.cp_size)
            torch.cuda.synchronize()
            HelixCpMnnvlMemory.get_comm(mapping).barrier()

            HelixAllToAllNative._cache[mapping] = HelixAllToAllNative(
                mapping, workspace, workspace_tensor)

        return HelixAllToAllNative._cache[mapping]

    def alltoall_native(self,
                        partial_o: torch.Tensor,
                        softmax_stats: torch.Tensor,
                        zero_kv_mask: Optional[torch.Tensor] = None,
                        is_lse: bool = False):
        """
        Perform all-to-all data exchange.

        Args:
            partial_o: Tensor with shape [..., cp_size, kv_lora_rank], dtype half.
            softmax_stats: Tensor with shape [..., cp_size, stats_width], dtype float32.
            zero_kv_mask: Optional bool mask over the entry dimension, True
                where this rank owns no KV. The sender rewrites those rows to a
                no-op contribution, so the caller must not sanitize them itself.
            is_lse: Whether softmax_stats contains compact base-2 LSE, rather
                than max/sum pairs. Must agree on every rank.

        Returns:
            Tuple of (partial_o_out, softmax_stats_out) with same shapes as inputs.
        """
        partial_o_out, softmax_stats_out = torch.ops.trtllm.alltoall_helix_native(
            partial_o,
            softmax_stats,
            self.workspace_tensor,
            self.mapping.cp_rank,
            self.mapping.cp_size,
            zero_kv_mask,
            is_lse,
        )

        return partial_o_out, softmax_stats_out


def reducescatter(
    input: Union[torch.Tensor, List[torch.Tensor]],
    mapping: Mapping,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    if mapping.tp_size == 1:
        return input

    if sizes is not None:
        assert len(sizes) == len(mapping.tp_group)
        sum_split_size = sum(sizes)
        if isinstance(input, torch.Tensor):
            assert input.shape[dim] == sum_split_size
        else:
            assert all([
                val.shape[dim] == sum_split_size for val in input
                if val is not None
            ])

    def convert_input(x, x_info):
        # Inputs are reshaped in this way to pass necessary shape information to the reducescatter op
        if dim == 0:
            x = x.contiguous().view(-1, x_info['numel_base'])
        else:
            if sizes is None:
                x_list = x.chunk(mapping.tp_size, dim=dim)
            else:
                x_list = x.split(sizes, dim=dim)
            x = torch.cat([x.reshape(-1, x_info['numel_base']) for x in x_list])
        return x

    valid = None
    if isinstance(input, torch.Tensor):
        if mpi_disabled():
            torch_op = torch.ops.trtllm.reducescatter_pg_by_name
        else:
            torch_op = torch.ops.trtllm.reducescatter
        output_info = get_output_info(input, dim)
        input = convert_input(input, output_info)
    else:
        input, valid = filter_valid_input(input)
        if mpi_disabled():
            torch_op = torch.ops.trtllm.reducescatter_list_pg_by_name
        else:
            torch_op = torch.ops.trtllm.reducescatter_list
        output_info = [get_output_info(val, dim) for val in input]
        input = [
            convert_input(val, val_info)
            for val, val_info in zip(input, output_info)
        ]

    if mpi_disabled():
        output = torch_op(input, sizes, mapping.tp_group, mapping.tp_rank,
                          mapping.tp_group_name)
    else:
        output = torch_op(input, sizes, mapping.tp_group)

    if isinstance(input, torch.Tensor):
        output = output.view(output_info['output_shape'])
    else:
        output = [
            val.view(val_info['output_shape'])
            for val, val_info in zip(output, output_info)
        ]
        output = restore_full_output(output, valid)
    return output


class MNNVLAllReduce(nn.Module):
    """A specialized AllReduce implementation for Multi-Node NVLink communication.

    This class handles the MNNVL-specific allreduce operations, which can be more efficient
    for certain operations when using NVLink for multi-node communication. The oneshot kernel
    is deterministic across ranks. For TP sizes up to 8, it uses a rank-specialized
    fast path that keeps the local value in registers and volatile-loads only peers
    from the Lamport buffer. Larger world sizes use a compact deterministic fallback.

    The checkpoint hooks are internal and experimental resource hooks. They do
    not stop admission or drain execution; an engine-level coordinator must
    establish global quiescence before invoking them. Multi-node MPI, NCCL, and
    RDMA process-restore semantics are not yet supported by such a coordinator.
    """
    allreduce_mnnvl_workspaces: typing.ClassVar[dict[Mapping,
                                                     _MnnvlWorkspace]] = {}

    # Workspaces a larger one replaced after a CUDA graph capture used them. Those graphs still launch on their buffers
    # and flags, so they stay alive with the process. The checkpoint hooks cover only the current workspace.
    allreduce_mnnvl_retired_workspaces: typing.ClassVar[dict[
        Mapping, list[_MnnvlWorkspace]]] = {}

    # Communicators split for a mapping whose workspace construction has not
    # succeeded yet. Ownership moves to the workspace once it is published, so
    # an entry here is never reachable from allreduce_mnnvl_workspaces.
    allreduce_mnnvl_pending_comms: typing.ClassVar[dict[Mapping,
                                                        _MpiCommProtocol]] = {}

    # The guard makes lock creation atomic, while each mapping lock serializes
    # its complete workspace construction and publication lifecycle.
    _allreduce_mnnvl_workspace_locks: typing.ClassVar[dict[
        Mapping, threading.Lock]] = {}
    _allreduce_mnnvl_workspace_locks_guard: typing.ClassVar[
        threading.Lock] = threading.Lock()

    # The CuTe DSL residual RMSNorm kernels (MnnvlAllReduceNorm, GemmAllReduceNorm or None) of each
    # (mapping, hidden size), built with the first module of that pair; they share its workspace.
    fused_norm_kernels: typing.ClassVar[dict[tuple[Mapping, int], tuple]] = {}

    # The GEMM + two-shot all-reduce + norm kernel (GemmTwoShotAllReduceNorm) on fused_norm's table, or None.
    gemm_twoshot = None

    SUPPORTED_FUSION_OPS: frozenset[AllReduceFusionOp] = frozenset({
        AllReduceFusionOp.RMS_NORM,
        AllReduceFusionOp.RESIDUAL_RMS_NORM,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4,
    })

    # Fusions whose two-shot calls can exchange the E4M3 payload (AllReduceParams.fp8_payload).
    FP8_PAYLOAD_FUSION_OPS: frozenset[AllReduceFusionOp] = frozenset({
        AllReduceFusionOp.RESIDUAL_RMS_NORM,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
    })

    @staticmethod
    def supports_fp8_payload(mapping: Mapping, dtype: torch.dtype,
                             hidden_size: int) -> bool:
        """Whether this group's two-shot calls can exchange the E4M3 payload."""
        return (dtype == torch.bfloat16 and mapping.tp_size in (2, 4, 8)
                and hidden_size % 1024 == 0)

    @classmethod
    def _get_allreduce_mnnvl_workspace_lock(cls,
                                            mapping: Mapping) -> threading.Lock:
        with cls._allreduce_mnnvl_workspace_locks_guard:
            return cls._allreduce_mnnvl_workspace_locks.setdefault(
                mapping, threading.Lock())

    def __init__(self,
                 mapping: Mapping,
                 dtype: torch.dtype,
                 max_num_tokens: Optional[int] = None,
                 hidden_size: Optional[int] = None):
        """
        Args:
            max_num_tokens, hidden_size: The largest call where the model runs its residual RMSNorm fusions
                of ``hidden_size`` on the CuTe DSL kernels (see ``_fused_norm_call``); None keeps them on the
                library op. With both, the workspace is created at the size that call needs, so it never
                grows later (growth is a collective allocation).
        """
        super().__init__()
        self.mapping = mapping
        self.dtype = dtype
        if dtype not in MNNVLAllReduce.get_supported_dtypes() or (
                mapping.has_cp()):
            # This is safe as we always capture the exception when create this object
            raise ValueError(
                f"MNNVL all reduce only supports dtype {MNNVLAllReduce.get_supported_dtypes()} and without cp."
            )

        from .mnnvl_fused_allreduce import GemmAllReduceNorm, MnnvlAllReduceNorm

        # Initialize the workspace
        buffer_size_bytes = None
        fused = hidden_size is not None and MnnvlAllReduceNorm.is_supported(
            mapping, dtype, hidden_size)
        if max_num_tokens and hidden_size:
            elem_size = torch.tensor([], dtype=dtype).element_size()
            # Never below the default initial workspace (1024 tokens x 8192 hidden).
            buffer_size_bytes = max(
                self.max_buffer_size_bytes(max_num_tokens, hidden_size),
                1024 * 8192 * elem_size)
            if fused and GemmAllReduceNorm.is_supported(mapping, dtype,
                                                        hidden_size):
                # The fused GEMM's one-shot rows.
                buffer_size_bytes = max(
                    buffer_size_bytes, GemmAllReduceNorm.MAX_ROWS *
                    hidden_size * mapping.tp_size * elem_size)
        workspace = get_or_scale_allreduce_mnnvl_workspace(
            self.mapping, self.dtype, buffer_size_bytes=buffer_size_bytes)

        # Residual RMSNorm fusions of this hidden size may run the CuTe DSL kernels
        # (see _fused_norm_call).
        self.fused_norm: Optional[MnnvlAllReduceNorm] = None
        self.gemm_norm: Optional[GemmAllReduceNorm] = None
        self.gemm_twoshot = None
        if fused:
            key = (mapping, hidden_size)
            if key not in MNNVLAllReduce.fused_norm_kernels:
                from .mnnvl_fused_allreduce import _LamportTable
                table = _LamportTable(mapping, dtype)
                kernels = (None, None)
                try:
                    kernels = (MnnvlAllReduceNorm(mapping, workspace["comm"],
                                                  hidden_size, table),
                               GemmAllReduceNorm(mapping, hidden_size, table)
                               if GemmAllReduceNorm.is_supported(
                                   mapping, dtype, hidden_size) else None)
                except RuntimeError as error:  # every rank agrees on the failure
                    logger.warning(
                        f"[MNNVL AllReduce] CuTe DSL residual RMSNorm kernels unavailable: {error}"
                    )
                MNNVLAllReduce.fused_norm_kernels[key] = kernels
            self.fused_norm, self.gemm_norm = MNNVLAllReduce.fused_norm_kernels[
                key]
            if self.fused_norm is not None:
                from .mnnvl_fused_allreduce import GemmTwoShotAllReduceNorm
                if GemmTwoShotAllReduceNorm.is_supported(
                        mapping, dtype, hidden_size):
                    self.gemm_twoshot = GemmTwoShotAllReduceNorm(
                        mapping, hidden_size, self.fused_norm.table,
                        _MNNVL_ONE_SHOT_THRESHOLD_BYTES)

    @staticmethod
    def get_supported_dtypes():
        return (torch.float16, torch.bfloat16, torch.float32)

    # Check if MNNVL is supported
    @staticmethod
    def is_mnnvl(mapping: Mapping,
                 dtype: torch.dtype,
                 explicitly_requested: bool = False,
                 require_multicast: bool = True,
                 local_only: bool = False) -> bool:
        """Whether MNNVL AllReduce can and should be used for this mapping.

        When ``require_multicast=True``, ``local_only=False``, ``mapping.tp_size > 1``,
        ``not mapping.enable_attention_dp``, and ``(explicitly_requested or
        mapping.is_multi_node())`` holds, this performs a blocking TP-group collective
        (``_tp_group_agree_or_raise``): every participating rank must supply the same valid
        ``mapping.tp_group`` membership and call ``is_mnnvl`` in the same order outside
        CUDA-graph capture (otherwise pass ``local_only=True`` and reconcile across ranks
        externally).

        Args:
            explicitly_requested: True when the caller asked for AllReduceStrategy.MNNVL by name
                rather than letting AUTO decide. AUTO only opts in when the group spans nodes,
                where MNNVL is the clear win; an explicit request is honoured on a single node too,
                as long as the hardware supports it.
            require_multicast: True for multicast-backed paths (``McastDeviceMemory``); False for
                unicast peer-memory callers (such as ``PeerBuffers``) that only use fabric handles.
            local_only: True when the caller performs its own collective agreement over all
                participating ranks after probing local eligibility.
        """
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        # Add a bypass so that we can run the unittest on single-node
        is_testing = os.environ.get("TLLM_TEST_MNNVL", "0") == "1"
        if is_testing:
            return True
        if (dtype not in MNNVLAllReduce.get_supported_dtypes()
                or mapping.has_cp()
                or not (explicitly_requested or mapping.is_multi_node())):
            return False

        fabric = use_mnnvl_fabric_handle(mapping)

        def _local_eligible() -> bool:
            if "aarch64" not in platform.machine().lower():
                return False
            if not MnnvlMemory.supports_mnnvl():
                return False
            if not require_multicast:
                return True
            return mcast_device_supported(_mnnvl_device_index(mapping), fabric)

        if not require_multicast or local_only:
            return _local_eligible()
        return _tp_group_agree_or_raise(
            mapping,
            _local_eligible,
            "MNNVLAllReduce.is_mnnvl",
            mode_bit=fabric,
        )

    @staticmethod
    def get_required_workspace_size(num_tokens: int, hidden_dim: int,
                                    group_size: int, dtype: torch.dtype) -> int:
        elem_size = torch.tensor([], dtype=dtype).element_size()
        # This should match the heuristic in allreduceOp.cpp.
        is_one_shot = (num_tokens * hidden_dim * group_size * elem_size
                       <= _MNNVL_ONE_SHOT_THRESHOLD_BYTES)
        if is_one_shot:
            # For one-shot, each rank needs to store num_tokens * group_size tokens
            workspace_size = num_tokens * hidden_dim * group_size * elem_size
        else:
            # For two-shot, each rank stores a slices of tokens. We need to round up to the nearest group_size.
            # 2 Stage is required for the two-shot allreduce.
            workspace_size = 2 * math.ceil(
                num_tokens / group_size) * group_size * hidden_dim * elem_size
        return workspace_size

    def checkpoint_prepare(self) -> None:
        """Collectively detach handles after external global quiescence.

        This internal, experimental hook assumes an engine-level coordinator
        has atomically stopped admission and drained all in-flight work on every
        participating rank. It releases this workspace's communicator while the
        current MPI runtime is still valid. It is not sufficient for live-serving
        checkpointing.
        """
        workspace = self.allreduce_mnnvl_workspaces[self.mapping]
        workspace["handle"].checkpoint_prepare()
        comm = workspace["comm"]
        if comm is not None:
            # MPI communicators here are duplicates this module owns, so they have to be freed
            # while the pre-checkpoint runtime is still valid. A ProcessGroup belongs to c10d and
            # outlives us; dropping the reference is all that is needed.
            if not mpi_disabled() and not isinstance(
                    comm, torch.distributed.ProcessGroup):
                comm.Free()
            workspace["comm"] = None

    def checkpoint_restore(self, comm) -> None:
        """Collectively recreate handles under an external restore coordinator.

        This follows FlashInfer #3745 and requires a communicator created
        after process restore for the fresh handle exchange. This internal,
        experimental hook assumes every rank is still quiescent; serving must
        resume only after all resource hooks have completed successfully.

        Args:
            comm: Communicator newly created after process restore. The workspace
                retains its own duplicate, so the caller may release this object
                after the method returns.
        """
        workspace = self.allreduce_mnnvl_workspaces[self.mapping]
        if mpi_disabled():
            restore_pending = workspace["handle"].checkpoint_restore(
                process_group=comm, pybind11_abi=torch_pybind11_abi())
        else:
            restore_pending = workspace["handle"].checkpoint_restore(
                comm.py2f())
        if not restore_pending:
            return
        owned_comm = None
        protocol_error: Optional[Exception] = None
        try:
            # Under MPI the workspace keeps its own duplicate so the caller can release theirs.
            # A ProcessGroup is already shared and refcounted, so hold it directly.
            owned_comm = comm if mpi_disabled() else comm.Dup()
            workspace["comm"] = owned_comm
            _initialize_allreduce_mnnvl_protocol(workspace,
                                                 converge_errors=False)
        except Exception as error:
            protocol_error = error
        try:
            workspace["handle"].checkpoint_restore_complete(
                protocol_error is None)
        except Exception as completion_error:
            workspace["comm"] = None
            if owned_comm is not None and not mpi_disabled():
                owned_comm.Free()
            if protocol_error is not None:
                raise protocol_error from completion_error
            raise
        if protocol_error is not None:
            raise protocol_error

    def prescale_workspace(self, max_num_tokens: int, hidden_dim: int) -> None:
        """Grow the lamport workspace to cover the largest shard forward() can see.

        forward() lazily rescales the workspace, which allocates multicast
        memory and synchronizes the device - illegal inside a dynamo-traced
        region. Engines that torch.compile the model must call this after the
        model is built and before the first compiled forward so the traced
        path is a pure lookup.
        """
        get_or_scale_allreduce_mnnvl_workspace(
            self.mapping,
            self.dtype,
            buffer_size_bytes=self.max_buffer_size_bytes(
                max_num_tokens, hidden_dim))

    def max_buffer_size_bytes(self, max_num_tokens: int,
                              hidden_dim: int) -> int:
        """Lamport buffer bytes that cover every call of up to ``max_num_tokens`` tokens."""
        # One-shot calls never need more than the threshold bytes, so together
        # with the two-shot size at max_num_tokens this covers every call.
        workspace_size_bytes = max(
            self.get_required_workspace_size(max_num_tokens, hidden_dim,
                                             self.mapping.tp_size, self.dtype),
            _MNNVL_ONE_SHOT_THRESHOLD_BYTES)
        # forward() rejects >= uint32 sizes before touching the workspace, so
        # larger calls fall back to other strategies and need no headroom here.
        uint32_aligned_max = (2**32 - 1) // (8 << 20) * (8 << 20)
        return min(workspace_size_bytes, uint32_aligned_max)

    def forward(
        self,
        input: torch.Tensor,
        all_reduce_params: AllReduceParams,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Forward pass for MNNVL AllReduce.

        Args:
            input (torch.Tensor): Input tensor to be reduced; last dim is the hidden dimension.
            all_reduce_params (Optional[AllReduceParams]): Parameters for fused operations.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, ...]]: Reduced tensor(s), or None for an
            unsupported fusion op, input dtype or size. Output tensors preserve the input's N-D shape
            (NVFP4 quant output has its last dim halved; the NVFP4 scale-factor output is 1-D).
        """

        if isinstance(all_reduce_params, MoEAllReduceParams):
            return self._moe_fold_call(input, all_reduce_params)
        if input.dtype != self.dtype:
            # The workspace is sized and laid out for self.dtype.
            return None
        fusion_op = all_reduce_params.fusion_op
        hidden_dim = input.shape[-1]
        num_tokens = input.numel() // hidden_dim
        fused = self._fused_norm_call(input, all_reduce_params, num_tokens)
        if fused is not None:
            return fused

        workspace_size_bytes = self.get_required_workspace_size(
            num_tokens, hidden_dim, self.mapping.tp_size, self.dtype)

        # The kernels keep workspace sizes in uint32; a larger input falls back to the next strategy.
        if workspace_size_bytes >= 2**32 - 1:
            return None

        workspace = get_or_scale_allreduce_mnnvl_workspace(
            self.mapping,
            self.dtype,
            buffer_size_bytes=workspace_size_bytes,
        )

        # We don't expect the buffer to be directly used in this level. The tensor is only used for passing the pointer to the kernel
        buffer_base = workspace["uc_buffer"].view(self.dtype).view(3, -1)
        # The buffer flags is tied to the buffer and used to save the state of the buffer
        buffer_flags = workspace["buffer_flags"]

        is_fusion = fusion_op != AllReduceFusionOp.NONE
        if is_fusion and fusion_op not in MNNVLAllReduce.SUPPORTED_FUSION_OPS:
            return None
        fp8_payload = all_reduce_params.fp8_payload
        if fp8_payload and (fusion_op
                            not in MNNVLAllReduce.FP8_PAYLOAD_FUSION_OPS
                            or not self.supports_fp8_payload(
                                self.mapping, self.dtype, hidden_dim)):
            logger.warning_once(
                f"[MNNVL AllReduce] fp8_payload is ignored for fusion_op {fusion_op}, hidden size "
                f"{hidden_dim}, TP {self.mapping.tp_size} and {self.dtype}",
                key=("mnnvl_fp8_payload", fusion_op, hidden_dim))
            fp8_payload = False

        outputs = torch.ops.trtllm.mnnvl_fusion_allreduce(
            input,
            all_reduce_params.norm_weight,  # gamma
            all_reduce_params.residual,  # residual
            all_reduce_params.eps,  # epsilon
            buffer_base,  # comm_buffer
            buffer_flags,  # buffer_flags
            is_fusion,  # rmsnorm_fusion
            all_reduce_params.scale,  # scale
            int(fusion_op),
            fp8_payload=fp8_payload,
        )
        # RMS_NORM returns norm_out alone; match AllReduce.forward's
        # "unwrap a single-element result" contract so callers see a tensor.
        if is_fusion and len(outputs) > 1:
            return tuple(outputs)
        return outputs[0]

    # Fusions the CuTe DSL kernels serve, with (quantized output, normalized output).
    _FUSED_NORM_OUTPUTS = {
        AllReduceFusionOp.RESIDUAL_RMS_NORM: (False, True),
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8: (True, False),
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8: (True, True),
    }

    def _fused_norm_call(self, input: torch.Tensor, params: AllReduceParams,
                         num_tokens: int) -> Optional[Tuple[torch.Tensor, ...]]:
        """The CuTe DSL kernel's outputs for a residual RMSNorm fusion the library would run one-shot, or
        None (the library op runs it)."""
        fused = self.fused_norm
        outputs = self._FUSED_NORM_OUTPUTS.get(params.fusion_op)
        if (fused is None or outputs is None or input.dim() != 2
                or input.shape[-1] != fused.hidden or params.bias is not None
                or num_tokens * fused.hidden * self.mapping.tp_size *
                input.element_size() > _MNNVL_ONE_SHOT_THRESHOLD_BYTES
                or not fused.supports_rows(num_tokens)):
            return None
        quant, norm_out = outputs
        return fused(params.residual,
                     params.norm_weight,
                     params.eps,
                     x=input,
                     scale=params.scale if quant else None,
                     norm_out=norm_out,
                     l2_prefetch=params.l2_prefetch)

    def supports_moe_fold(self, num_tokens: int, hidden_size: int) -> bool:
        """Whether ``forward`` takes MoEAllReduceParams (shared-expert gate combine, optionally with the
        in-kernel MoE finalize) for ``num_tokens`` tokens."""
        return (self.fused_norm is not None
                and hidden_size == self.fused_norm.hidden
                and self.fused_norm.supports_rows(num_tokens))

    def _moe_fold_call(
            self, routed: torch.Tensor,
            params: MoEAllReduceParams) -> Optional[Tuple[torch.Tensor, ...]]:
        """``routed + sigmoid(gate) * shared`` all-reduced, + residual, RMSNorm (``params.fusion_op``), or None
        where the fold does not apply. ``routed`` is the finalized MoE output [M, H], or, with
        ``params.expanded_idx_to_permuted_idx`` set, the experts' fc2 rows, finalized in-kernel."""
        outputs = self._FUSED_NORM_OUTPUTS.get(params.fusion_op)
        shared = params.shared_expert_output
        if (outputs is None or shared is None or
                not self.supports_moe_fold(shared.shape[0], shared.shape[-1])):
            if params.fc2_lamport:
                # Only this fold resets the Lamport rows the experts wrote.
                raise ValueError(
                    "Lamport FC2 rows need the MoE fold of this all-reduce")
            return None
        if params.expanded_idx_to_permuted_idx is not None:
            routed = (routed, params.expert_scale_factor,
                      params.expanded_idx_to_permuted_idx)
        quant, norm_out = outputs
        return self.fused_norm(params.residual,
                               params.norm_weight,
                               params.eps,
                               moe_fold=(routed, params.shared_expert_output,
                                         params.shared_expert_gate),
                               scale=params.scale if quant else None,
                               norm_out=norm_out,
                               l2_prefetch=params.l2_prefetch,
                               fc2_lamport=params.fc2_lamport)

    def gemm_allreduce_norm(self, input: torch.Tensor, weight: torch.Tensor,
                            weight_scale: torch.Tensor,
                            input_scale: torch.Tensor, params: AllReduceParams,
                            gemm_tactic) -> Optional[Tuple[torch.Tensor, ...]]:
        """Row-parallel FP8 GEMM ``input @ weight.T`` + this all-reduce + ``params``' residual RMSNorm fusion in
        one launch, or None. ``gemm_tactic``: the low-M GEMM tactic of the projection (k_warps, n_tiles, ksplit)."""
        gemm = self.gemm_norm
        outputs = self._FUSED_NORM_OUTPUTS.get(params.fusion_op)
        if (gemm is None or outputs is None or input.dim() != 2
                or weight.shape[0] != gemm.hidden or params.bias is not None):
            return None
        tactic = gemm.tactic(input.shape[0], input.shape[1], *gemm_tactic)
        if tactic is None:
            return None
        quant, norm_out = outputs
        return gemm(input,
                    weight,
                    weight_scale,
                    input_scale,
                    params.residual,
                    params.norm_weight,
                    params.eps,
                    tactic,
                    scale=params.scale if quant else None,
                    norm_out=norm_out)

    def gemm_twoshot_allreduce_norm(
            self, input: torch.Tensor, weight: torch.Tensor,
            weight_scale: torch.Tensor, input_scale: torch.Tensor,
            params: AllReduceParams) -> Optional[Tuple[torch.Tensor, ...]]:
        """Row-parallel FP8 GEMM ``input @ weight.T`` + this all-reduce + ``params``' residual RMSNorm fusion in one
        launch for the rows GemmTwoShotAllReduceNorm takes, or None. A BF16 input (the gated-attention o_proj) is
        quantized with ``input_scale`` first, by the call FP8QDQLinearMethod.apply makes before cuBLAS. The kernel
        exchanges BF16, so an E4M3-payload call (``params.fp8_payload``) stays on the library two-shot."""
        kern = self.gemm_twoshot
        outputs = self._FUSED_NORM_OUTPUTS.get(params.fusion_op)
        if (kern is None or outputs is None or params.bias is not None
                or params.fp8_payload or weight.shape[0] != kern.hidden):
            return None
        if input.dtype == torch.bfloat16:
            if (input.dim() != 2 or input.shape[1] != weight.shape[-1]
                    or not kern.takes(input.shape[0], weight)):
                return None
            input, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                input, input_scale)
        if not kern.supports(input, weight):
            return None
        quant, norm_out = outputs
        return kern(input,
                    weight,
                    weight_scale,
                    input_scale,
                    params.residual,
                    params.norm_weight,
                    params.eps,
                    scale=params.scale if quant else None,
                    norm_out=norm_out)


class AllReduce(nn.Module):

    # TP2 residual RMSNorm fusion kernel, when the model declares allreduce_tp2_fused_norm.
    tp2_allreduce = None
    # (mapping, hidden, max tokens) -> the mapping's Tp2AllReduceNorm (built collectively once), or None where its
    # setup failed.
    tp2_fused_norm_kernels: typing.ClassVar[dict] = {}

    def __init__(self,
                 mapping: Mapping,
                 strategy: AllReduceStrategy = AllReduceStrategy.AUTO,
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        """
        AllReduce is a module that performs an all-reduce operation on a tensor.

        Args:
            mapping (Mapping):  The parallel mapping config.
            strategy (AllReduceStrategy):
                The following all-reduce strategies are supported:

                - SYMM_MEM: Uses PyTorch's symmetric memory with MULTIMEM hardware instructions.
                  Falls back automatically if not supported.

                - UB: AllReduce uses user-buffer based all-reduce kernel.

                - NCCL: Use NCCL allreduce.

                - MIN_LATENCY: AllReduce uses MIN_LATENCY mode kernel.

                - AUTO: AUTO chooses the best available strategy. Will try MNNVL,
                  then choose between NCCL and MIN_LATENCY based on a heuristic policy.

                - LOWPRECISION: AllReduce quantizes data to lower precision for transmission.
                  Should only be used on topologies with PCIe switches and without NVLink.
                  This strategy may result in some precision loss but can improve performance
                  on specific hardware configurations.

            All strategies support the following operations:
                - NONE (AllReduce only)
                - RESIDUAL_RMS_NORM
                - RESIDUAL_RMS_NORM_QUANT_FP8
                - RESIDUAL_RMS_NORM_QUANT_NVFP4
                - RESIDUAL_RMS_NORM_OUT_QUANT_FP8
                - RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4

            Note: NCCL, UB, and LOWPRECISION strategies only support consequent kernel calls
        instead of fused operations.

        Note:
            For the reference implementation for each pattern, please refer to the following unit test:
            https://github.com/NVIDIA/TensorRT-LLM/blob/main/tests/unittest/_torch/multi_gpu/test_allreduce.py

            The LOWPRECISION strategy can be selected either by directly specifying it in the constructor.
        """

        self.mapping = mapping
        self.workspace = None
        self.strategy = strategy
        self.mnnvl_allreduce = None
        self.tp2_allreduce = None
        self.symm_mem_allreduce = None
        self._disable_mpi = mpi_disabled()
        self._group_name = (mapping.tp_group_name
                            if self._disable_mpi and mapping.tp_size > 1
                            and torch.distributed.is_initialized() else None)

        self.all_reduce_op = (torch.ops.trtllm.allreduce_pg_by_name if
                              self._disable_mpi else torch.ops.trtllm.allreduce)

        # Propagate model-level prealloc config to AllReduceRunner once per
        # process.  extra_attrs is only active during model __init__, so we
        # read it here and stash the values as class-level attributes that
        # AllReduceRunner.forward can use during the autotuner warm-up phase.
        extra_attrs = get_model_extra_attrs()
        # Declared by the model: never run or tune NCCL_SYMMETRIC (plain NCCL instead).
        self._exclude_nccl_symmetric = bool(extra_attrs and extra_attrs.get(
            "allreduce_exclude_nccl_symmetric", False)) or (os.environ.get(
                "TRTLLM_AR_TUNE_NCCL_SYMMETRIC", "1") != "1")
        # Declared by the model: the MNNVL path runs its residual RMSNorm fusions on the CuTe DSL kernels.
        fused_norm = bool(
            extra_attrs
            and extra_attrs.get("allreduce_mnnvl_fused_norm", False))
        # Declared by the model: a TP2 group without MNNVL runs large residual RMSNorm fusions on Tp2AllReduceNorm.
        tp2_fused_norm = bool(
            extra_attrs and extra_attrs.get("allreduce_tp2_fused_norm", False))
        fused_norm_max_num_tokens = fused_norm_hidden_size = None
        max_num_tokens = hidden_size = None
        if extra_attrs:
            from tensorrt_llm._torch.custom_ops.torch_custom_ops import \
                AllReduceRunner
            max_num_tokens = extra_attrs.get('allreduce_max_num_tokens')
            hidden_size = extra_attrs.get('allreduce_hidden_size')
            if fused_norm:
                fused_norm_max_num_tokens, fused_norm_hidden_size = max_num_tokens, hidden_size
            if max_num_tokens is not None:
                AllReduceRunner._prealloc_max_num_tokens = max_num_tokens
            if hidden_size is not None:
                AllReduceRunner._prealloc_hidden_size = hidden_size
            prealloc_dtype = extra_attrs.get('allreduce_dtype')
            if prealloc_dtype is not None:
                AllReduceRunner._prealloc_dtype = prealloc_dtype

        if self.mapping.tp_size > 1 and not self.mapping.enable_attention_dp:
            # Initialize Symmetric Memory AllReduce if needed (before workspace allocation)
            if self.strategy == AllReduceStrategy.SYMM_MEM:
                try:
                    symm_mem = SymmetricMemoryAllReduce(
                        self.mapping,
                        dtype=dtype if dtype else torch.bfloat16,
                    )
                    if not symm_mem.disabled:
                        self.symm_mem_allreduce = symm_mem
                        logger.info(
                            f"SymmetricMemoryAllReduce (MULTIMEM) is enabled with fallback support for world_size={self.mapping.tp_size}"
                        )
                        # Keep SYMM_MEM strategy but allocate workspace for fallback to regular allreduce
                    else:
                        logger.info(
                            "SymmetricMemoryAllReduce is disabled (not supported or unavailable), falling back to AUTO strategy"
                        )
                        # Fall back to AUTO if SYMM_MEM can't be enabled
                        self.strategy = AllReduceStrategy.AUTO
                except Exception as e:
                    logger.info(
                        f"Symmetric Memory AllReduce can't be enabled due to {e}, falling back to AUTO strategy"
                    )
                    self.symm_mem_allreduce = None
                    # Fall back to AUTO if SYMM_MEM initialization fails
                    self.strategy = AllReduceStrategy.AUTO

            # Allocate workspace for strategies that need it
            # Note: SYMM_MEM now also needs workspace for fallback scenarios (fused ops, etc.)
            # Only UB doesn't need workspace
            if self.strategy != AllReduceStrategy.UB:
                if self.strategy == AllReduceStrategy.LOWPRECISION:
                    allocate_low_presicion_allreduce_workspace(self.mapping)
                if self.strategy not in (AllReduceStrategy.UB,
                                         AllReduceStrategy.NCCL,
                                         AllReduceStrategy.NCCL_SYMMETRIC):
                    self.workspace = get_allreduce_workspace(self.mapping)

            # Initialize MNNVL if using AUTO or MNNVL strategy
            if self.strategy in (AllReduceStrategy.AUTO,
                                 AllReduceStrategy.MNNVL):
                # Try to initialize MNNVL
                if self.strategy == AllReduceStrategy.AUTO:
                    # Only a completed TP agreement vote observing a local probe failure falls
                    # back under AUTO; vote transport errors and explicit MNNVL errors propagate.
                    token = _AUTO_PROBE_ERROR_FALLBACK.set(True)
                    try:
                        use_mnnvl = MNNVLAllReduce.is_mnnvl(
                            self.mapping, dtype, explicitly_requested=False)
                    finally:
                        _AUTO_PROBE_ERROR_FALLBACK.reset(token)
                else:
                    use_mnnvl = MNNVLAllReduce.is_mnnvl(
                        self.mapping, dtype, explicitly_requested=True)
                if use_mnnvl:
                    # ALWAYS capture the exception when creating this instance
                    try:
                        self.mnnvl_allreduce = MNNVLAllReduce(
                            self.mapping,
                            dtype,
                            max_num_tokens=fused_norm_max_num_tokens,
                            hidden_size=fused_norm_hidden_size,
                        ) if dtype else None
                    except Exception as e:
                        logger.debug(
                            f"MNNVL AllReduce can't be enabled due to {e}.")
                        self.mnnvl_allreduce = None
                else:
                    logger.debug(
                        "MNNVLAllReduce can't be enabled due to failing the is_mnnvl check."
                    )
                    self.mnnvl_allreduce = None
                tp_nodes = {
                    self.mapping.get_node_rank(rank)
                    for rank in self.mapping.tp_group
                }
                if self.mnnvl_allreduce is None and len(tp_nodes) > 1:
                    # Without MNNVL the C++ op falls back to NCCL across nodes.
                    reason = ("no dtype was given"
                              if dtype is None else "MNNVL is unavailable")
                    logger.warning_once(
                        "AllReduce over a TP group spanning nodes falls back "
                        f"to NCCL: {reason}.",
                        key=("allreduce_multi_node_nccl", reason))

            # AUTO, or TWOSHOT (the kernel is a reduce-scatter + all-gather); other strategies run as chosen.
            if (tp2_fused_norm and self.strategy in (AllReduceStrategy.AUTO,
                                                     AllReduceStrategy.TWOSHOT)
                    and self.mapping.tp_size == 2 and not self._disable_mpi
                    and self.mnnvl_allreduce is None
                    and dtype in (None, torch.bfloat16)
                    and hidden_size is not None and max_num_tokens is not None):
                from .tp2_allreduce import Tp2AllReduceNorm
                if Tp2AllReduceNorm.is_supported(self.mapping, hidden_size,
                                                 max_num_tokens):
                    key = (self.mapping, hidden_size, max_num_tokens)
                    if key not in AllReduce.tp2_fused_norm_kernels:
                        kernel = None
                        try:
                            kernel = Tp2AllReduceNorm(self.mapping, hidden_size,
                                                      max_num_tokens)
                        except RuntimeError as error:  # raised on every rank
                            logger.warning(
                                f"[TP2 all-reduce] unavailable: {error}")
                        AllReduce.tp2_fused_norm_kernels[key] = kernel
                    self.tp2_allreduce = AllReduce.tp2_fused_norm_kernels[key]

    def supports_moe_fold(self, num_tokens: int, hidden_size: int) -> bool:
        """Whether ``forward`` takes MoEAllReduceParams for ``num_tokens`` tokens: the routed MoE output
        (finalized, or the un-finalized fc2 rows) with the shared expert and its gate, folded in-kernel."""
        return (self.mnnvl_allreduce is not None
                and self.mnnvl_allreduce.supports_moe_fold(
                    num_tokens, hidden_size))

    def gemm_allreduce_norm(self, input: torch.Tensor, weight: torch.Tensor,
                            weight_scale: torch.Tensor,
                            input_scale: torch.Tensor,
                            all_reduce_params: AllReduceParams,
                            gemm_tactic) -> Optional[Tuple[torch.Tensor, ...]]:
        """See ``MNNVLAllReduce.gemm_allreduce_norm``; None without the MNNVL kernels."""
        if self.mnnvl_allreduce is None:
            return None
        return self.mnnvl_allreduce.gemm_allreduce_norm(input, weight,
                                                        weight_scale,
                                                        input_scale,
                                                        all_reduce_params,
                                                        gemm_tactic)

    def gemm_twoshot_allreduce_norm(
        self, input: torch.Tensor, weight: torch.Tensor,
        weight_scale: torch.Tensor, input_scale: torch.Tensor,
        all_reduce_params: AllReduceParams
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """See ``MNNVLAllReduce.gemm_twoshot_allreduce_norm``; None without the MNNVL kernels."""
        if self.mnnvl_allreduce is None:
            return None
        return self.mnnvl_allreduce.gemm_twoshot_allreduce_norm(
            input, weight, weight_scale, input_scale, all_reduce_params)

    def uses_nccl_symmetric_memory_window(self) -> bool:
        """Return True if this allreduce can use an NCCL window output buffer.

        Requires TLLM_NCCL_SYMMETRIC_ZERO_COPY=1 AND NCCL_SYMMETRIC/NCCL/AUTO
        strategy AND tp_size > 1 AND MPI not disabled.
        """
        return (_NCCL_SYMMETRIC_ZERO_COPY and self.strategy
                in (AllReduceStrategy.NCCL_SYMMETRIC, AllReduceStrategy.NCCL,
                    AllReduceStrategy.AUTO) and self.mapping.tp_size > 1
                and not self._disable_mpi)

    @property
    def output_buffer_kind(self) -> int:
        """Buffer kind callers should use when allocating the tensor that will
        be passed into this allreduce.

        Returns int(BufferKind.NCCL_WINDOW) when zero-copy window output is
        active, int(BufferKind.DEFAULT) otherwise.  The value depends solely on
        compile-time constants so it is safe to branch on inside torch.compile.
        """
        return (int(BufferKind.NCCL_WINDOW)
                if self.uses_nccl_symmetric_memory_window() else int(
                    BufferKind.DEFAULT))

    def forward(
        self,
        input: torch.Tensor,
        *,
        all_reduce_params: Optional[AllReduceParams] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        '''
        The input tensors in the different ranks must have the same shape.
        The output tensor will have that same shape with the input tensor.
        The output tensor will be replicated among the TP group.
        Note that it is not an in-place operation like torch.distributed.all_reduce.

        That operation is implemented using a torch op that wraps the NCCL all-reduce
        collective operation and custom one-shot/two-shot allreduce kernels. See
        https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html#allreduce
        for details.

        Args:
            input (Tensor): The input tensor.
            all_reduce_params (AllReduceParams): The parameters for the fused ops into the allreduce op.
        Returns:
            A tensor lists with different tensor outptus according to the fusion_op.
            NONE: [hidden_states]
            RMS_NORM: [hidden_states]
            RESIDUAL_RMS_NORM: [hidden_states, residual]
            RESIDUAL_RMS_NORM_QUANT_FP8: [norm_quant, residual]
            RESIDUAL_RMS_NORM_OUT_QUANT_FP8: [norm, norm_quant, residual]
            RESIDUAL_RMS_NORM_QUANT_NVFP4: [norm_quant_fp4, scale_factor, residual]
            RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4: [norm, norm_quant_fp4, scale_factor, residual]
        '''
        if self.mapping.tp_size == 1 or (all_reduce_params is not None
                                         and all_reduce_params.enable_allreduce
                                         == False):
            return input

        input = input.contiguous()  # Underlying op requires contiguous input

        allreduce_strategy = self.strategy

        if all_reduce_params is None:
            all_reduce_params = AllReduceParams()

        # Try Symmetric Memory AllReduce first if available
        # Note: Currently only supports NONE fusion op (plain allreduce)
        if self.symm_mem_allreduce and all_reduce_params.fusion_op == AllReduceFusionOp.NONE:
            symm_mem_output = self.symm_mem_allreduce(input)
            if symm_mem_output is not None:
                logger.debug(
                    f"Using SymmetricMemoryAllReduce (MULTIMEM) for input shape {input.shape}"
                )
                return symm_mem_output
        elif self.symm_mem_allreduce and all_reduce_params.fusion_op != AllReduceFusionOp.NONE:
            # Log once per rank that we're skipping symm_mem due to fusion
            logger.debug_once(
                f"Skipping SymmetricMemoryAllReduce for fused operation (fusion_op={all_reduce_params.fusion_op}), using regular allreduce",
                key=(self.mapping.tp_rank, all_reduce_params.fusion_op,
                     "debug_fusion_skip"),
            )

        # Try MNNVL AllReduce if symm_mem didn't handle it
        if self.mnnvl_allreduce:
            mnnvl_output = self.mnnvl_allreduce(
                input, all_reduce_params=all_reduce_params)
            if mnnvl_output is not None:
                return mnnvl_output
        if isinstance(all_reduce_params, MoEAllReduceParams):
            raise ValueError(
                "AllReduce takes MoEAllReduceParams only where supports_moe_fold() holds"
            )
        tp2 = self.tp2_allreduce
        # A CuTe DSL host launch, which torch.compile cannot trace.
        if (tp2 is not None and not torch.compiler.is_compiling()
                and all_reduce_params.bias is None
                and all_reduce_params.residual is not None
                and all_reduce_params.norm_weight is not None and tp2.supports(
                    input, all_reduce_params.fusion_op,
                    all_reduce_params.residual, all_reduce_params.norm_weight)):
            return tp2(input, all_reduce_params.residual,
                       all_reduce_params.norm_weight, all_reduce_params.eps,
                       all_reduce_params.fusion_op, all_reduce_params.scale)

        # Fall back to regular AllReduce if specialized methods are not available or not applicable
        # Make sure the strategy is AUTO since allreduceOp does not have the branch for MNNVL/SYMM_MEM
        if allreduce_strategy in (AllReduceStrategy.MNNVL,
                                  AllReduceStrategy.SYMM_MEM):
            allreduce_strategy = AllReduceStrategy.AUTO
        # Without NCCL_SYMMETRIC, an explicit NCCL_SYMMETRIC runs NCCL, and AUTO keeps the Python tactic
        # selection, whose cache-miss fallback is NCCL rather than the native lookup's NCCL_SYMMETRIC.
        exclude_nccl_symmetric = self._exclude_nccl_symmetric
        if (allreduce_strategy == AllReduceStrategy.NCCL_SYMMETRIC
                and exclude_nccl_symmetric):
            allreduce_strategy = AllReduceStrategy.NCCL

        additional_args = {}
        if self._disable_mpi:
            assert self._group_name, "TP ProcessGroup name not initialised"
            additional_args = {
                "rank": torch.distributed.get_rank(),
                "group_name": self._group_name,
            }

        # In case that AutoTuner brings potential perf regression
        # TODO: Remove this if no perf regression is observed.
        disable_allreduce_autotune = os.environ.get(
            "TLLM_DISABLE_ALLREDUCE_AUTOTUNE", "0") == "1"

        if allreduce_strategy == AllReduceStrategy.AUTO and not disable_allreduce_autotune and not self._disable_mpi:
            # Profile in Python during warmup. The exclusion policy also needs
            # Python lookup because the native cache does not encode it.
            if _ALLREDUCE_AUTOTUNER_TUNING_MODE or exclude_nccl_symmetric:
                output = torch.ops.trtllm.tunable_allreduce(
                    input=input,
                    residual=all_reduce_params.residual,
                    norm_weight=all_reduce_params.norm_weight,
                    scale=all_reduce_params.scale,
                    bias=all_reduce_params.bias,
                    workspace=self.workspace,
                    group=self.mapping.tp_group,
                    strategy=allreduce_strategy,
                    op=all_reduce_params.fusion_op,
                    eps=all_reduce_params.eps,
                    trigger_completion_at_end=all_reduce_params.
                    trigger_completion_at_end,
                    exclude_nccl_symmetric=exclude_nccl_symmetric,
                )
            else:
                output = torch.ops.trtllm.autotuned_allreduce(
                    input=input,
                    residual=all_reduce_params.residual,
                    norm_weight=all_reduce_params.norm_weight,
                    scale=all_reduce_params.scale,
                    bias=all_reduce_params.bias,
                    workspace=self.workspace,
                    group=self.mapping.tp_group,
                    strategy=allreduce_strategy,
                    op=all_reduce_params.fusion_op,
                    eps=all_reduce_params.eps,
                    trigger_completion_at_end=all_reduce_params.
                    trigger_completion_at_end,
                )
        else:
            output = self.all_reduce_op(
                input=input,
                residual=all_reduce_params.residual,
                norm_weight=all_reduce_params.norm_weight,
                scale=all_reduce_params.scale,
                bias=all_reduce_params.bias,
                workspace=self.workspace,
                group=self.mapping.tp_group,
                strategy=allreduce_strategy,
                op=all_reduce_params.fusion_op,
                eps=all_reduce_params.eps,
                trigger_completion_at_end=all_reduce_params.
                trigger_completion_at_end,
                **additional_args,
            )

        return output if len(output) > 1 else output[0]


class MoEAllReduce(nn.Module):

    def __init__(self, mapping: Mapping):
        """
        MoEAllReduce is a module that performs a specific fused MoE reduction
        followed by a regular AR + RMS norm.

        Args:
            mapping (Mapping):  The parallel mapping config.

        Notes:
            * min latency mode:

            Support pattern: MoE Reduction + Add + AR + ADD_RMS, see this torch reference implementation:
            expert_reduction = torch.sum(active_experts_token_input *
                                        scale.unsqueeze(-1),
                                        dim=0)
            output_add = expert_reduction + shared_expert_output
            output_residual = output_add + residual
            output_hidden_states = rms_norm(output_residual, norm_weight, eps)

            * regular mode:

            Support pattern: MoE Reduction + Add + AR + ADD_RMS, see this torch reference implementation:
            expert_reduction = local_reduction(input, expanded_idx_to_permuted_idx, expert_scale_factor)
            output_add = expert_reduction + shared_expert_output
            output_residual = output_add + residual
            output_hidden_states = rms_norm(output_residual, norm_weight, eps)
        """
        super().__init__()
        self.mapping = mapping
        self.workspace = get_allreduce_workspace(self.mapping)
        # Pls keep this value in sync with the kOneShotMaxToken in moeAllReduceFusionKernels.h
        self.max_token = 128

    def forward(
        self,
        input: torch.Tensor,
        *,
        all_reduce_params: MoEAllReduceParams,
    ) -> torch.Tensor:

        assert all_reduce_params.is_valid(), "MoEAllReduceParams is not valid"

        if all_reduce_params.is_cutlass_min_latency:
            """
            Args:
            residual: residual tensor
            norm_weight: RMS norm weight
            device_num_experts: number of experts per device
            scale_input: experts to token score
            active_experts_token_input: per token per expert input
            token_input: per token input, shared expert output
            eps: epsilon for RMSNorm

            Output:
                hidden_states: hidden_states of the model
                residual: residual tensor
            """

            return torch.ops.trtllm.moe_allreduce(
                active_experts_token_input=input,
                residual=all_reduce_params.residual,
                norm_weight=all_reduce_params.norm_weight,
                device_num_experts=all_reduce_params.device_num_experts,
                scale_input=all_reduce_params.expert_scale_factor,
                token_input=all_reduce_params.shared_expert_output,
                workspace=self.workspace,
                rank=self.mapping.tp_rank,
                nranks=self.mapping.tp_size,
                eps=all_reduce_params.eps,
            )
        else:
            if all_reduce_params.residual is not None:
                assert all_reduce_params.residual.shape[
                    0] <= self.max_token, "Num tokens must be less than or equal to max_token"

            return torch.ops.trtllm.moe_finalize_allreduce(
                input=input,
                residual=all_reduce_params.residual,
                norm_weight=all_reduce_params.norm_weight,
                expanded_idx_to_permuted_idx=all_reduce_params.
                expanded_idx_to_permuted_idx,
                shared_expert_output=all_reduce_params.shared_expert_output,
                expert_scale_factor=all_reduce_params.expert_scale_factor,
                workspace=self.workspace,
                rank=self.mapping.tp_rank,
                nranks=self.mapping.tp_size,
                eps=all_reduce_params.eps,
            )


def all_to_all_4d(
    input: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    """
    All-to-all for 4D tensors (batch, seq, heads, head_dim).

    Redistributes a 4D tensor along two dimensions using all-to-all communication.
    This is used for Ulysses-style sequence parallelism to transform between:
    - Sequence sharding [B, S/P, H, D] → Head sharding [B, S, H/P, D]
    - Head sharding [B, S, H/P, D] → Sequence sharding [B, S/P, H, D]

    Args:
        input: Input tensor with shape [batch, seq, heads, head_dim]
        scatter_dim: Dimension to split and scatter (1 for seq, 2 for heads)
        gather_dim: Dimension to gather (1 for seq, 2 for heads)
        process_group: PyTorch distributed process group. If None, uses default process group.

    Returns:
        Redistributed tensor with same shape as input

    Example:
        # Transform from sequence sharding to head sharding
        # Input: [B, S/P, H, D] (each rank has S/P sequence)
        output = all_to_all_4d(input, scatter_dim=2, gather_dim=1, process_group=pg)
        # Output: [B, S, H/P, D] (each rank has H/P heads)

        # Transform back from head sharding to sequence sharding
        output = all_to_all_4d(input, scatter_dim=1, gather_dim=2, process_group=pg)
    """
    # Only support PyTorch distributed mode (not MPI mode)
    if not mpi_disabled():
        raise NotImplementedError(
            "all_to_all_4d currently only supports PyTorch distributed mode. "
            "MPI mode is not supported.")

    # Get world size from process group
    world_size = torch.distributed.get_world_size(group=process_group)

    # If world_size is 1, no communication needed
    if world_size == 1:
        return input

    # Validate dimensions
    assert scatter_dim in [1, 2], "scatter_dim must be 1 (seq) or 2 (heads)"
    assert gather_dim in [1, 2], "gather_dim must be 1 (seq) or 2 (heads)"
    assert scatter_dim != gather_dim, "scatter_dim and gather_dim must be different"

    batch, seq, heads, head_dim = input.shape

    # Validate that the scatter dimension is divisible by world_size
    scatter_size = input.shape[scatter_dim]
    assert scatter_size % world_size == 0, \
        f"Dimension {scatter_dim} size {scatter_size} must be divisible by world_size {world_size}"

    # For all-to-all, we need to:
    # 1. Split input along scatter_dim into world_size chunks
    # 2. Send chunk i to rank i
    # 3. Receive chunk from each rank and concatenate along gather_dim

    # Reshape for all-to-all: move scatter_dim chunks to a new dimension
    if scatter_dim == 1:  # Scatter along seq dimension
        # [B, S, H, D] -> [B, P, S/P, H, D] where P = world_size
        input_reshaped = input.view(batch, world_size, seq // world_size, heads,
                                    head_dim)
        # Transpose to group by destination rank: [B, P, S/P, H, D] -> [P, B, S/P, H, D]
        input_transposed = input_reshaped.permute(1, 0, 2, 3, 4).contiguous()
    else:  # scatter_dim == 2, scatter along heads dimension
        # [B, S, H, D] -> [B, S, P, H/P, D] where P = world_size
        input_reshaped = input.view(batch, seq, world_size, heads // world_size,
                                    head_dim)
        # Transpose to group by destination rank: [B, S, P, H/P, D] -> [P, B, S, H/P, D]
        input_transposed = input_reshaped.permute(2, 0, 1, 3, 4).contiguous()

    # Flatten to [P * ...] for all-to-all communication
    # Shape: [P, B, ...] -> [P * B * ...]
    input_flat = input_transposed.flatten()
    output_flat = torch.empty_like(input_flat)

    # Perform all-to-all communication using PyTorch distributed
    # all_to_all_single splits input into world_size chunks and exchanges them
    torch.distributed.all_to_all_single(output_flat,
                                        input_flat,
                                        group=process_group)

    # Reshape output back to [P, B, ...] form
    output_transposed = output_flat.view_as(input_transposed)

    # Transpose back and reshape to final form
    if gather_dim == 1:  # Gather along seq dimension
        # [P, B, S/P, H, D] -> [B, P, S/P, H, D]
        output_reshaped = output_transposed.permute(1, 0, 2, 3, 4).contiguous()
        # [B, P, S/P, H, D] -> [B, S, H, D] where S = P * (S/P)
        # When scattering heads and gathering seq: seq needs to be multiplied, heads needs to be divided
        if scatter_dim == 2:
            # Scattered heads, so we have H/P heads and need to gather S/P -> S sequence
            gathered_seq = seq * world_size
            sharded_heads = heads // world_size
            output = output_reshaped.view(batch, gathered_seq, sharded_heads,
                                          head_dim)
        else:
            # Scattered seq (should be impossible if gather_dim == 1), keep as is
            output = output_reshaped.view(batch, seq, heads, head_dim)
    else:  # gather_dim == 2, gather along heads dimension
        # [P, B, S, H/P, D] -> [B, S, P, H/P, D]
        output_reshaped = output_transposed.permute(1, 2, 0, 3, 4).contiguous()
        # [B, S, P, H/P, D] -> [B, S, H, D] where H = P * (H/P)
        # When scattering seq and gathering heads: heads needs to be multiplied, seq needs to be divided
        if scatter_dim == 1:
            # Scattered seq, so we have S/P seq and need to gather H/P -> H heads
            gathered_heads = heads * world_size
            sharded_seq = seq // world_size
            output = output_reshaped.view(batch, sharded_seq, gathered_heads,
                                          head_dim)
        else:
            # Scattered heads (should be impossible if gather_dim == 2), keep as is
            output = output_reshaped.view(batch, seq, heads, head_dim)

    return output


def all_to_all_5d(
    input: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    process_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    """
    All-to-all for 5D tensors with a fused QKV dimension.

    Operates on [B, S, 3, H, D] tensors where dim 2 is the QKV count.
    Used for Ulysses sequence parallelism with fused QKV to reduce the
    number of all-to-all collectives from 3 (one per Q/K/V) to 1.

    Supported scatter/gather combinations:
    - scatter_dim=3 (heads), gather_dim=1 (seq): [B, S/P, 3, H, D] -> [B, S, 3, H/P, D]
    - scatter_dim=1 (seq), gather_dim=3 (heads): [B, S, 3, H/P, D] -> [B, S/P, 3, H, D]
    """
    if not mpi_disabled():
        raise NotImplementedError(
            "all_to_all_5d currently only supports PyTorch distributed mode.")

    world_size = torch.distributed.get_world_size(group=process_group)
    if world_size == 1:
        return input

    assert input.dim() == 5, f"Expected 5D tensor, got {input.dim()}D"
    assert scatter_dim in [1, 3] and gather_dim in [1, 3]
    assert scatter_dim != gather_dim

    batch, seq, qkv_count, heads, head_dim = input.shape
    assert input.shape[scatter_dim] % world_size == 0, \
        f"Dim {scatter_dim} size {input.shape[scatter_dim]} not divisible by world_size {world_size}"

    if scatter_dim == 3 and gather_dim == 1:
        # [B, S/P, 3, H, D] -> [B, S, 3, H/P, D]
        sharded_heads = heads // world_size
        inp = input.reshape(batch, seq, qkv_count, world_size, sharded_heads,
                            head_dim)
        inp = inp.permute(3, 0, 1, 2, 4,
                          5).contiguous()  # [P, B, S/P, 3, H/P, D]

        out_flat = torch.empty_like(inp.flatten())
        torch.distributed.all_to_all_single(out_flat,
                                            inp.flatten(),
                                            group=process_group)
        out = out_flat.view_as(inp)

        out = out.permute(1, 0, 2, 3, 4,
                          5).contiguous()  # [B, P, S/P, 3, H/P, D]
        gathered_seq = seq * world_size
        return out.reshape(batch, gathered_seq, qkv_count, sharded_heads,
                           head_dim)

    else:  # scatter_dim == 1, gather_dim == 3
        # [B, S, 3, H/P, D] -> [B, S/P, 3, H, D]
        sharded_seq = seq // world_size
        inp = input.reshape(batch, world_size, sharded_seq, qkv_count, heads,
                            head_dim)
        inp = inp.permute(1, 0, 2, 3, 4,
                          5).contiguous()  # [P, B, S/P, 3, H/P, D]

        out_flat = torch.empty_like(inp.flatten())
        torch.distributed.all_to_all_single(out_flat,
                                            inp.flatten(),
                                            group=process_group)
        out = out_flat.view_as(inp)

        out = out.permute(1, 2, 3, 0, 4,
                          5).contiguous()  # [B, S/P, 3, P, H/P, D]
        gathered_heads = heads * world_size
        return out.reshape(batch, sharded_seq, qkv_count, gathered_heads,
                           head_dim)


class MiniMaxAllReduceRMS(nn.Module):

    def __init__(self, mapping: Mapping):
        super().__init__()
        self.mapping = mapping
        self.workspace = get_allreduce_workspace(self.mapping)

    def forward(self, input: torch.Tensor, rms_weights: torch.Tensor,
                eps: float):
        return torch.ops.trtllm.minimax_allreduce_rms(input, rms_weights,
                                                      self.workspace,
                                                      self.mapping.tp_rank,
                                                      self.mapping.tp_size, eps,
                                                      True)

    def forward_qk(self, q: torch.Tensor, k: torch.Tensor,
                   rms_weights_q: torch.Tensor, rms_weights_k: torch.Tensor,
                   eps: float):
        """Fused Q+K RMS norm with allreduce. Returns (q_out, k_out)."""
        out_list = torch.ops.trtllm.minimax_allreduce_rms_qk(
            q,
            k,
            rms_weights_q,
            rms_weights_k,
            self.workspace,
            self.mapping.tp_rank,
            self.mapping.tp_size,
            eps,
            True,
        )
        return (out_list[0], out_list[1])
