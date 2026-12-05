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
import math
import os
import platform
import threading
import typing
from typing import Dict, List, Optional, Protocol, Tuple, TypedDict, Union

import torch
from torch import nn

from tensorrt_llm._torch.distributed.allreduce_helper import \
    CustomAllReduceHelper
from tensorrt_llm._torch.distributed.mnnvl_memory import (HelixCpMnnvlMemory,
                                                          MnnvlMemory)
from tensorrt_llm._torch.distributed.nvls_allreduce import (NVLS_AR_MAX_BYTES,
                                                            NVLS_AR_MIN_BYTES,
                                                            NVLSAllReduce)
from tensorrt_llm._torch.distributed.symm_mem_allreduce import \
    SymmetricMemoryAllReduce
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
# TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES is accepted as an alias for existing deployment recipes.
_MNNVL_ONE_SHOT_THRESHOLD_BYTES = int(
    os.environ.get("TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES")
    or os.environ.get("TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES") or 64 * 1024 * 8 * 2)
if _MNNVL_ONE_SHOT_THRESHOLD_BYTES < 0:
    # The native side rejects a negative value too; fail at import with the variable's name.
    raise ValueError(
        "TLLM_MNNVL_ONESHOT_THRESHOLD_BYTES must be a non-negative integer, got "
        f"{_MNNVL_ONE_SHOT_THRESHOLD_BYTES}")

# Pushed all-reduces (on for the Kimi K3.1 attention-TP generation servers
# through configure_k31_oproj_all_reduce, off otherwise): a
# producer kernel may store its BF16 output straight into the Lamport buffers
# of the MNNVL all-reduce that follows it (the Kimi K3.1 BF16 push GEMM or a
# copy kernel, kernels/blackwell/k3_lamport_ar.py):
# AllReduce.lamport_push_target hands the buffers to the producer and
# AllReduce.finish_lamport_push completes the all-reduce, bitwise like the C++
# kernel the call replaces.
_K3_AR_PUSH = False
# Pushed all-reduces of at most this many bytes (num_tokens * hidden_dim *
# group_size * 2) use the one-shot transport, larger ones the two-shot
# transport (default: the transport of the C++ kernel the call replaces). The
# result always reproduces the C++ kernel that TRTLLM_MNNVL_AR_ONESHOT_MAX_BYTES
# selects, whichever transport carries it.
_K3_AR_PUSH_ONE_SHOT_MAX_BYTES = int(
    os.environ.get("TRTLLM_K3_AR_PUSH_ONE_SHOT_MAX_BYTES",
                   str(_MNNVL_ONE_SHOT_THRESHOLD_BYTES)))
# Pushed all-reduces whose consumer finishes them (``deferred``: the K3
# attn_res kernel reduces the slots itself, the fused A_mid finish) use the
# one-shot transport up to this many bytes
# (num_tokens * hidden_dim * group_size * 2), the two-shot transport above.
_K3_FUSED_FINISH_ONE_SHOT_MAX_BYTES = int(
    os.environ.get("TRTLLM_K3_FUSED_FINISH_ONE_SHOT_MAX_BYTES",
                   str(_K3_AR_PUSH_ONE_SHOT_MAX_BYTES)))
# Deferred finish of the BF16 o_proj (set with the pushed all-reduces by
# configure_k31_oproj_all_reduce; the Kimi K3.1 attention-TP generation servers also run A_mid's
# in-place read and fused finish): an attention o_proj without the push epilogue (the BF16 linear
# of Kimi K3.1) also hands its all-reduce to A_mid. The BF16 o_proj push GEMM (below) or a copy
# kernel stores the output into the Lamport slots and A_mid finishes the call: the same sums as
# the C++ all-reduce it replaces.
# With _K31_BF16_OPROJ_AR_FINISH_PUSH_ONLY only the o_proj shapes the push GEMM serves take it;
# every other shape keeps the C++ all-reduce, which ends the attention chain sooner than the copy
# kernel + finish at TP8. Both give the same sums.
_K31_BF16_OPROJ_AR_FINISH = False
_K31_BF16_OPROJ_AR_FINISH_PUSH_ONLY = True


def _bf16_push_gemm_serves(rows: int, out_features: int,
                           in_features: int) -> bool:
    """Whether the push GEMM has a tactic for ``rows`` x ``[out_features, in_features]``."""
    from ..kernels.blackwell import k31_bf16_ar_push_gemm
    return k31_bf16_ar_push_gemm.tactic_for(rows, out_features,
                                            in_features) is not None


def bf16_oproj_ar_finish_enabled(rows: Optional[int] = None,
                                 out_features: Optional[int] = None,
                                 in_features: Optional[int] = None) -> bool:
    """Whether an o_proj without a push epilogue may hand its all-reduce to A_mid
    (the BF16 o_proj's deferred finish). With a shape given, only where the BF16 o_proj push GEMM
    serves ``rows`` x ``[out_features, in_features]``."""
    if not _K31_BF16_OPROJ_AR_FINISH:
        return False
    if not _K31_BF16_OPROJ_AR_FINISH_PUSH_ONLY or rows is None:
        return True
    return _K31_BF16_OPROJ_AR_PUSH and _bf16_push_gemm_serves(
        rows, out_features, in_features)


# BF16 o_proj push GEMM (with the BF16 o_proj's deferred finish): where that deferred
# all-reduce follows a BF16 o_proj of a tuned shape, o_proj runs the low-M BF16 GEMM whose epilogue
# pushes its output into the Lamport slots (kernels/blackwell/k31_bf16_ar_push_gemm) instead of
# its GEMM + the copy kernel. The GEMM sums in another order than cuBLAS.
_K31_BF16_OPROJ_AR_PUSH = False


def configure_k31_oproj_all_reduce(enabled: bool) -> None:
    """Turn the Kimi K3.1 o_proj all-reduce chain on or off for this process: pushed
    all-reduces, the BF16 o_proj's deferred finish (push-GEMM shapes only) and its
    push GEMM. The Kimi K3.1 model calls it when it is built, before
    its AllReduce modules: on for attention-TP generation servers, off otherwise."""
    global _K3_AR_PUSH, _K31_BF16_OPROJ_AR_FINISH, _K31_BF16_OPROJ_AR_PUSH
    _K3_AR_PUSH = _K31_BF16_OPROJ_AR_FINISH = _K31_BF16_OPROJ_AR_PUSH = enabled


def push_bf16_projection(x: torch.Tensor, weight: torch.Tensor,
                         target: Optional["LamportPushTarget"]) -> bool:
    """BF16 o_proj push GEMM: run ``x @ weight^T`` as the push GEMM into ``target`` (a
    deferred ``LamportPushTarget`` not pushed yet) and mark it pushed; False (nothing launched)
    where that does not apply."""
    if (not _K31_BF16_OPROJ_AR_PUSH or target is None or target.pushed
            or not target.deferred or torch.compiler.is_compiling()):
        return False
    from ..flashinfer_utils import get_env_enable_pdl
    from ..kernels.blackwell import k31_bf16_ar_push_gemm
    if tuple(target.output.shape) != (x.shape[0], weight.shape[0]) \
            or not k31_bf16_ar_push_gemm.can_push(x, weight):
        return False
    k31_bf16_ar_push_gemm.run_bf16_gemm_ar_push(x,
                                                weight,
                                                target.workspace,
                                                target.one_shot,
                                                target.output,
                                                use_pdl=get_env_enable_pdl())
    target.pushed = True
    return True


# FP8 o_proj push GEMM (TRTLLM_KIMI_K31_FP8_OPROJ_AR_PUSH=1, off by default; with the BF16 o_proj's
# deferred finish): where that deferred all-reduce follows an FP8 block-scale o_proj on rows its
# low-M FP8 GEMM kernel serves, o_proj runs that kernel with an epilogue that pushes its output
# into the Lamport slots (kernels/blackwell/k31_fp8_ar_push_gemm) instead of the GEMM + the copy
# kernel. Same operands and tactic: the same bits.
_K31_FP8_OPROJ_AR_PUSH = os.environ.get("TRTLLM_KIMI_K31_FP8_OPROJ_AR_PUSH",
                                        "0") == "1"


def push_fp8_projection(x: torch.Tensor, linear: torch.nn.Module,
                        target: Optional["LamportPushTarget"]) -> bool:
    """FP8 o_proj push GEMM: where ``linear`` (an FP8 block-scale ``Linear`` without bias)
    forwards the 2-D ``x`` through its low-M FP8 GEMM kernel, run that GEMM as the push GEMM into
    ``target`` (a deferred ``LamportPushTarget`` not pushed yet) and mark it pushed; False (nothing
    launched) where that does not apply."""
    if (not _K31_FP8_OPROJ_AR_PUSH or target is None or target.pushed
            or not target.deferred or torch.compiler.is_compiling()):
        return False
    # Set by the FP8 block-scale linear once its weight is in the layout the low-M GEMM reads.
    low_m = getattr(linear, "fp8_low_m_gemm", None)
    if (low_m is None or getattr(linear, "bias", None) is not None
            or x.dim() != 2 or not low_m.serves(x, kernel=True)):
        return False
    from ..flashinfer_utils import get_env_enable_pdl
    from ..kernels.blackwell import k31_fp8_ar_push_gemm
    weight, weight_scale = linear.weight, linear.weight_scale
    if tuple(target.output.shape) != (x.shape[0], weight.shape[0]) \
            or not k31_fp8_ar_push_gemm.can_push(x, weight, weight_scale):
        return False
    k31_fp8_ar_push_gemm.run_fp8_gemm_ar_push(x,
                                              weight,
                                              weight_scale,
                                              target.workspace,
                                              target.one_shot,
                                              use_pdl=get_env_enable_pdl())
    target.pushed = True
    return True


_thread_local = threading.local()

# Mirrored by the autotune context so Dynamo can guard this branch without
# tracing the stateful AutoTuner singleton.
_ALLREDUCE_AUTOTUNER_TUNING_MODE = False

# Disabled only after the Python/C++ native-tactic contract cannot be honored.
_ALLREDUCE_NATIVE_AUTOTUNER_ENABLED = True


def disable_native_allreduce_autotuner(reason: str) -> None:
    """Use the Python AllReduce autotuner after a native compatibility failure."""
    global _ALLREDUCE_NATIVE_AUTOTUNER_ENABLED
    if _ALLREDUCE_NATIVE_AUTOTUNER_ENABLED:
        _ALLREDUCE_NATIVE_AUTOTUNER_ENABLED = False
        logger.warning(
            "Disabling native AllReduce autotuner (%s); falling back to the Python autotuner.",
            reason)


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
    for group_name in sorted(mappings):
        _warmup_named_allreduce_topology(mappings[group_name], group_name)


def get_allreduce_workspace(mapping: Mapping) -> torch.LongTensor:
    if not hasattr(_thread_local, f'allreduce_workspaces_{mapping.pp_rank}'):
        setattr(_thread_local, f'allreduce_workspaces_{mapping.pp_rank}', {})

    allreduce_workspaces = getattr(_thread_local,
                                   f'allreduce_workspaces_{mapping.pp_rank}')
    if mapping not in allreduce_workspaces:
        ipc_buffers, workspace = CustomAllReduceHelper.allocate_allreduce_fusion_workspace(
            mapping,
            CustomAllReduceHelper.max_workspace_size_auto(
                mapping.tp_size, support_deterministic=False),
        )
        allreduce_workspaces[mapping] = (ipc_buffers, workspace)
    return allreduce_workspaces[mapping][1]


def allocate_low_presicion_allreduce_workspace(mapping: Mapping) -> None:
    if not hasattr(_thread_local, 'lowprecision_allreduce_workspaces'):
        _thread_local.lowprecision_allreduce_workspaces = {}
    lowprecision_allreduce_workspaces = _thread_local.lowprecision_allreduce_workspaces
    if mapping not in lowprecision_allreduce_workspaces:
        ipc_buffers, workspace = CustomAllReduceHelper.allocate_lowprecision_workspace(
            mapping,
            CustomAllReduceHelper.max_workspace_size_lowprecision(
                mapping.tp_size),
        )
        lowprecision_allreduce_workspaces[mapping] = (ipc_buffers, workspace)
        CustomAllReduceHelper.initialize_lowprecision_buffers(
            workspace, mapping.tp_size)
    return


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


def _get_mnnvl_workspace_comm(mapping: Mapping):
    """Return the TP-group communicator used to set up an MNNVL workspace.

    Under MPI this is a fresh split of the session communicator keyed on TP rank. Under a non-MPI
    orchestrator (Ray) there is no MPI communicator, so the TP ProcessGroup from the mapping's
    device mesh plays the same role.
    """
    if mpi_disabled():
        pg = mapping.tp_group_pg
        assert pg is not None, "TP ProcessGroup not initialised"
        return pg
    return mpi_comm().Split(
        int(mapping.pp_rank * mapping.cp_size + mapping.cp_rank),
        mapping.tp_rank)


def _mnnvl_device_index(mapping: Mapping) -> int:
    """CUDA device index backing this rank's MNNVL buffers.

    Ray workers pick their device with torch.cuda.set_device() and may run under a remapped
    CUDA_VISIBLE_DEVICES, so the current device is authoritative there. Under MPI keep using the
    mapping's local rank.
    """
    return torch.cuda.current_device() if mpi_disabled() else mapping.local_rank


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


def _mnnvl_workspace_all_succeeded(comm, local_success: bool) -> bool:
    """Whether every rank of the workspace communicator reported success.

    Workspace setup either happens on all ranks or on none: a rank that quietly skips MNNVL while
    its peers went ahead leaves them waiting on a handle exchange that will never complete.
    """
    if mpi_disabled():
        flag = torch.tensor([1 if local_success else 0], dtype=torch.int32)
        # Reach the CPU backend directly rather than going through torch.distributed: the public
        # collectives are c10d operators, and workspaces are set up while the model is still under
        # MetaInitMode, which redirects their dispatched at::empty to the meta device and then
        # rejects the operator. Ray builds the TP group with ``cuda:nccl,cpu:gloo``, so a CPU
        # backend is always there.
        work = comm._get_backend(torch.device("cpu")).allreduce([flag])
        work.wait()
        return int(flag.item()) == _mnnvl_workspace_size(comm)
    return comm.allreduce(int(local_success)) == comm.Get_size()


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
    force_mn = os.environ.get("TRTLLM_FORCE_MNNVL_AR", "0") == "1"
    use_fabric_handle = force_mn or mapping.is_multi_node()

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
        creating = mapping not in allreduce_mnnvl_workspaces
        failure = MNNVLAllReduce.failed_mnnvl_workspaces.get(mapping)
        if creating and failure is not None:
            # Do not retry: a failed McastGPUBuffer construction does not free
            # its fabric allocation, and every AllReduce module of the model
            # asks for this workspace.
            raise RuntimeError(
                f"MNNVL workspace creation failed earlier for this mapping: {failure}"
            )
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

        all_succeeded = _mnnvl_workspace_all_succeeded(comm, candidate_error
                                                       is None)
        if creating and (not all_succeeded or candidate_error is not None):
            failure = candidate_error or RuntimeError(
                "MNNVL workspace construction failed on another rank")
            MNNVLAllReduce.failed_mnnvl_workspaces[mapping] = repr(failure)
            logger.warning(
                f"[MNNVL] Workspace creation failed for pp_rank {mapping.pp_rank}, cp_rank {mapping.cp_rank}, "
                f"tp_size {mapping.tp_size}: {failure!r}. The all-reduces of this mapping will not use MNNVL."
            )
        if not all_succeeded:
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
        input_list: List[torch.Tensor]
) -> Tuple[List[torch.Tensor], List[bool]]:
    func_valid = lambda x: x is not None
    valid_list = list(map(func_valid, input_list))
    input_list = list(filter(func_valid, input_list))
    return input_list, valid_list


def restore_full_output(valid_outputs: List[torch.Tensor],
                        valid_list: List[bool]) -> List[torch.Tensor]:
    idx = 0
    full_outputs = []
    for v in valid_list:
        full_outputs.append(valid_outputs[idx] if v else None)
        idx += int(v)
    return full_outputs


def _allgather(
    input: Union[torch.Tensor, List[torch.Tensor]],
    group: List[int],
    rank: int,
    group_name: Optional[str] = None,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> Union[torch.Tensor, List[torch.Tensor]]:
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


def allgather(
    input: Union[torch.Tensor, List[torch.Tensor]],
    mapping: Mapping,
    dim: int = -1,
    sizes: Optional[List[int]] = None,
) -> Union[torch.Tensor, List[torch.Tensor]]:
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
        input (Union[Tensor, List[Tensor]]): The input tensor or tensor list.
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
    - softmax_stats: [..., cp_size, 2] float32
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
                        zero_kv_mask: Optional[torch.Tensor] = None):
        """
        Perform all-to-all data exchange.

        Args:
            partial_o: Tensor with shape [..., cp_size, kv_lora_rank], dtype half.
            softmax_stats: Tensor with shape [..., cp_size, 2], dtype float32.
            zero_kv_mask: Optional bool mask over the entry dimension, True
                where this rank owns no KV. The sender rewrites those rows to a
                no-op contribution, so the caller must not sanitize them itself.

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


class LamportPushTarget:
    """One MNNVL all-reduce whose input the producer pushes (a pushed all-reduce).

    Made by ``AllReduce.lamport_push_target`` for a single call. The producer
    stores its BF16 ``[num_tokens, hidden]`` output into the Lamport slots of
    ``workspace`` (a ``k3_lamport_ar.LamportWorkspace``) with the ``one_shot``
    or two-shot transport and sets ``pushed``; ``AllReduce.finish_lamport_push``
    then writes the all-reduce result into ``output``, reproducing the C++
    one-shot kernel if ``cpp_one_shot``, else the two-shot kernel.
    """

    def __init__(self, workspace, one_shot: bool, cpp_one_shot: bool,
                 output: torch.Tensor):
        self.workspace = workspace
        self.one_shot = one_shot
        self.cpp_one_shot = cpp_one_shot
        self.output = output
        self.pushed = False
        # Set by ``AllReduce.lamport_push_target(deferred=True)``: the one-shot
        # transport, finished by the consumer (``LamportPending``).
        self.deferred = False


class LamportResult:
    """The result of a pushed two-shot all-reduce left in the MNNVL workspace
    (``AllReduce.finish_lamport_push(..., in_place=True)``).

    A consumer that runs next reads its rows with
    ``k3_lamport_ar.poll_result_v4(workspace.uc_local, workspace.flags, ...)``
    after its own ``griddepcontrol.wait``; ``materialize`` copies them into a
    tensor instead. The rows live until the next all-reduce on the workspace
    re-arms their buffer: the next pushed call's finish kernel does that as
    soon as it is resident, which its producer allows only after its own
    ``griddepcontrol.wait`` (every earlier grid, the consumer included, has
    then completed); the C++ kernels re-arm after their wait. So the consumer
    must lie on every dependency path from this call to the next one on the
    workspace (for the attention output: A_mid, after which the shared expert
    forks), and every kernel between them must wait before it triggers or
    completes.
    """

    def __init__(self, target: LamportPushTarget):
        self.target = target
        self.workspace = target.workspace
        self.shape = tuple(target.output.shape)

    def materialize(self) -> torch.Tensor:
        """The result as a BF16 tensor (a copy kernel on the current stream)."""
        from ..flashinfer_utils import get_env_enable_pdl
        from ..kernels.blackwell import k3_lamport_ar
        return k3_lamport_ar.run_lamport_gather(self.workspace,
                                                self.target.output,
                                                use_pdl=get_env_enable_pdl())


class LamportPending:
    """A pushed all-reduce whose finish is left to its consumer
    (``AllReduce.finish_lamport_push(..., deferred=True)``).

    Every rank has stored its partial into the slots of the call (one-shot or
    two-shot transport), but no kernel has reduced them or advanced the
    workspace's rotation state: the consumer's kernel does both
    (``k3_attn_res`` with ``lamport_finish``), or ``materialize`` runs the
    finish kernel into a tensor. Exactly one of the two must run, before the
    next all-reduce on the workspace.
    """

    def __init__(self, target: LamportPushTarget):
        self.target = target
        self.workspace = target.workspace
        self.shape = tuple(target.output.shape)

    @property
    def finish_args(self) -> Tuple[int, int, bool, int, int]:
        """``(world, chunk, two_shot, mc_base, rank)`` of ``k3_attn_res``'s
        ``lamport_finish``: the ranks per partial sum of the C++ kernel the
        result reproduces, the transport and the workspace addresses."""
        from ..kernels.blackwell import k3_lamport_ar
        ws = self.workspace
        return (ws.world,
                k3_lamport_ar.reduce_chunk(ws.world, self.target.cpp_one_shot),
                not self.target.one_shot, ws.mc_base, ws.rank)

    def materialize(self) -> torch.Tensor:
        """Finish the all-reduce into a BF16 tensor (the finish kernel on the
        current stream)."""
        from ..flashinfer_utils import get_env_enable_pdl
        from ..kernels.blackwell import k3_lamport_ar
        return k3_lamport_ar.run_lamport_finish(
            self.workspace,
            self.target.output,
            self.target.one_shot,
            use_pdl=get_env_enable_pdl(),
            cpp_one_shot=self.target.cpp_one_shot)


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
    # Mappings whose initial workspace creation failed (repr of the error):
    # get_or_scale_allreduce_mnnvl_workspace does not retry them.
    failed_mnnvl_workspaces: typing.ClassVar[dict[Mapping, str]] = {}

    # Device views of the workspaces for pushed all-reduces,
    # by the address of the workspace's buffer (a scaled workspace is a new
    # buffer).
    _lamport_views: Dict[int, object] = {}

    SUPPORTED_FUSION_OPS: frozenset[AllReduceFusionOp] = frozenset({
        AllReduceFusionOp.RMS_NORM,
        AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE,
        AllReduceFusionOp.RESIDUAL_RMS_NORM,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8,
        AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4,
    })

    @classmethod
    def _get_allreduce_mnnvl_workspace_lock(cls,
                                            mapping: Mapping) -> threading.Lock:
        with cls._allreduce_mnnvl_workspace_locks_guard:
            return cls._allreduce_mnnvl_workspace_locks.setdefault(
                mapping, threading.Lock())

    def __init__(self, mapping: Mapping, dtype: torch.dtype):
        super().__init__()
        self.mapping = mapping
        self.dtype = dtype
        if dtype not in MNNVLAllReduce.get_supported_dtypes() or (
                mapping.has_cp()):
            # This is safe as we always capture the exception when create this object
            raise ValueError(
                f"MNNVL all reduce only supports dtype {MNNVLAllReduce.get_supported_dtypes()} and without cp."
            )

        # Initialize the workspace
        workspace = get_or_scale_allreduce_mnnvl_workspace(
            self.mapping, self.dtype)
        if _K3_AR_PUSH and self.dtype == torch.bfloat16:
            # The device view of the workspace for pushed all-reduces (its
            # peer table is a host-to-device copy, which CUDA graph capture
            # does not allow).
            self._lamport_view(workspace)

    def _lamport_view(self, workspace: Dict):
        """The ``k3_lamport_ar.LamportWorkspace`` of an MNNVL workspace."""
        key = workspace["uc_buffer"].data_ptr()
        view = MNNVLAllReduce._lamport_views.get(key)
        if view is None:
            from ..kernels.blackwell import k3_lamport_ar
            view = k3_lamport_ar.LamportWorkspace.from_mnnvl(
                workspace, self.mapping.tp_size, self.mapping.tp_rank)
            MNNVLAllReduce._lamport_views[key] = view
            logger.info_once(
                f"[MNNVL AllReduce] Lamport push: workspace view "
                f"for tp_size {self.mapping.tp_size} "
                f"({view.bytes_per_buffer} bytes per buffer)",
                key=("k3_ar_push_view", self.mapping.tp_size))
        return view

    @staticmethod
    def get_supported_dtypes():
        return (torch.float16, torch.bfloat16, torch.float32)

    # Check if MNNVL is supported
    @staticmethod
    def is_mnnvl(mapping: Mapping,
                 dtype: torch.dtype,
                 explicitly_requested: bool = False) -> bool:
        """Whether MNNVL AllReduce can and should be used for this mapping.

        Args:
            explicitly_requested: True when the caller asked for AllReduceStrategy.MNNVL by name
                rather than letting AUTO decide. AUTO only opts in when the group spans nodes,
                where MNNVL is the clear win; an explicit request is honoured on a single node too,
                as long as the hardware supports it.
        """
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        arch = platform.machine().lower()
        is_on_aarch64 = "aarch64" in arch
        # Add a bypass so that we can run the unittest on single-node
        is_testing = os.environ.get("TLLM_TEST_MNNVL", "0") == "1"
        if is_testing:
            return True
        supported = (dtype in MNNVLAllReduce.get_supported_dtypes()
                     and not mapping.has_cp() and MnnvlMemory.supports_mnnvl()
                     and is_on_aarch64)
        return supported and (explicitly_requested or mapping.is_multi_node())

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
            if not mpi_disabled():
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
        # One-shot calls never need more than the threshold bytes, so together
        # with the two-shot size at max_num_tokens this covers every call.
        workspace_size_bytes = max(
            self.get_required_workspace_size(max_num_tokens, hidden_dim,
                                             self.mapping.tp_size, self.dtype),
            _MNNVL_ONE_SHOT_THRESHOLD_BYTES)
        # forward() rejects >= uint32 sizes before touching the workspace, so
        # larger calls fall back to other strategies and need no headroom here.
        uint32_aligned_max = (2**32 - 1) // (8 << 20) * (8 << 20)
        workspace_size_bytes = min(workspace_size_bytes, uint32_aligned_max)
        get_or_scale_allreduce_mnnvl_workspace(
            self.mapping, self.dtype, buffer_size_bytes=workspace_size_bytes)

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
            Union[torch.Tensor, Tuple[torch.Tensor, ...]]: Reduced tensor(s). Output tensors
            preserve the input's N-D shape (NVFP4 quant output has its last dim halved; the
            NVFP4 scale-factor output is 1-D).
        """

        fusion_op = all_reduce_params.fusion_op
        hidden_dim = input.shape[-1]
        num_tokens = input.numel() // hidden_dim

        workspace_size_bytes = self.get_required_workspace_size(
            num_tokens, hidden_dim, self.mapping.tp_size, self.dtype)

        # We use uint32_t to store workspace size related info. Safeguard against overflow.
        if workspace_size_bytes >= 2**32 - 1:
            # Raise an error so we can fallback to other allreduce strategies
            raise ValueError(
                f"[MNNVL AllReduce] Required workspace {workspace_size_bytes} bytes exceeds uint32 limits "
                f"for shard ({num_tokens}, {hidden_dim}), TP {self.mapping.tp_size}."
            )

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
        )
        # RMS_NORM returns norm_out alone; match AllReduce.forward's
        # "unwrap a single-element result" contract so callers see a tensor.
        if is_fusion and len(outputs) > 1:
            return tuple(outputs)
        return outputs[0]

    def lamport_push_target(
            self,
            num_tokens: int,
            hidden_dim: int,
            in_place: bool = False,
            one_shot: Optional[bool] = None) -> Optional[LamportPushTarget]:
        """A ``LamportPushTarget`` for a plain all-reduce of BF16
        ``[num_tokens, hidden_dim]`` on this workspace, or None. ``in_place``:
        the caller finishes it in place (``finish_lamport_push(in_place=True)``),
        which takes the two-shot transport at every size. ``one_shot`` (not
        with ``in_place``) forces the transport instead of the size rule.

        The first call per workspace builds its device peer table, so it must
        not run during CUDA graph capture (it returns None there); the eager
        warm-up forwards make it.
        """
        nbytes = num_tokens * hidden_dim * self.mapping.tp_size * 2
        cpp_one_shot = nbytes <= _MNNVL_ONE_SHOT_THRESHOLD_BYTES
        if one_shot is not None and in_place and one_shot:
            raise ValueError("the in-place finish needs the two-shot transport")
        if one_shot is None:
            one_shot = not in_place and nbytes <= _K3_AR_PUSH_ONE_SHOT_MAX_BYTES
        view = self.lamport_workspace(num_tokens, hidden_dim, one_shot)
        if view is None:
            return None
        output = torch.empty(num_tokens,
                             hidden_dim,
                             dtype=self.dtype,
                             device=view.peer_ptrs.device)
        return LamportPushTarget(view, one_shot, cpp_one_shot, output)

    def lamport_workspace(self, num_tokens: int, hidden_dim: int,
                          one_shot: bool):
        """The ``k3_lamport_ar.LamportWorkspace`` of this group's workspace,
        grown for a Lamport call of BF16 ``[num_tokens, hidden_dim]`` per rank
        with that transport, or None: the call does not fit a workspace, or
        this is a CUDA graph capture and the workspace's device peer table
        does not exist yet (the eager warm-up forwards make it).
        """
        from ..kernels.blackwell import k3_lamport_ar
        world = self.mapping.tp_size
        need = max(
            self.get_required_workspace_size(num_tokens, hidden_dim, world,
                                             self.dtype),
            k3_lamport_ar.required_bytes(num_tokens, hidden_dim, world,
                                         one_shot))
        if need >= 2**32 - 1:
            return None
        workspace = get_or_scale_allreduce_mnnvl_workspace(
            self.mapping, self.dtype, buffer_size_bytes=need)
        if (workspace["uc_buffer"].data_ptr()
                not in MNNVLAllReduce._lamport_views
                and torch.cuda.is_current_stream_capturing()):
            return None
        return self._lamport_view(workspace)

    @staticmethod
    def finish_lamport_push(
        target: LamportPushTarget,
        in_place: bool = False,
        deferred: bool = False,
    ) -> Union[torch.Tensor, LamportResult, LamportPending]:
        """Complete a pushed all-reduce; returns ``target.output``, or with
        ``in_place`` (two-shot transport only) a ``LamportResult``, or with
        ``deferred`` a ``LamportPending`` whose consumer finishes it (no kernel
        is launched here)."""
        from ..flashinfer_utils import get_env_enable_pdl
        from ..kernels.blackwell import k3_lamport_ar
        if deferred:
            return LamportPending(target)
        if in_place and not target.one_shot:
            k3_lamport_ar.run_lamport_finish_in_place(
                target.workspace,
                target.output.shape[0],
                target.output.shape[1],
                use_pdl=get_env_enable_pdl(),
                cpp_one_shot=target.cpp_one_shot)
            return LamportResult(target)
        return k3_lamport_ar.run_lamport_finish(
            target.workspace,
            target.output,
            target.one_shot,
            use_pdl=get_env_enable_pdl(),
            cpp_one_shot=target.cpp_one_shot)


class AllReduce(nn.Module):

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
        self.symm_mem_allreduce = None
        self.nvls_allreduce = None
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
        if extra_attrs:
            from tensorrt_llm._torch.custom_ops.torch_custom_ops import \
                AllReduceRunner
            max_num_tokens = extra_attrs.get('allreduce_max_num_tokens')
            hidden_size = extra_attrs.get('allreduce_hidden_size')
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
                if MNNVLAllReduce.is_mnnvl(self.mapping,
                                           dtype,
                                           explicitly_requested=self.strategy ==
                                           AllReduceStrategy.MNNVL):
                    # ALWAYS capture the exception when creating this instance
                    try:
                        self.mnnvl_allreduce = MNNVLAllReduce(
                            self.mapping, dtype) if dtype else None
                    except Exception as e:
                        logger.debug(
                            f"MNNVL AllReduce can't be enabled due to {e}.")
                        self.mnnvl_allreduce = None
                else:
                    logger.debug(
                        "MNNVLAllReduce can't be enabled due to failing the is_mnnvl check."
                    )
                    self.mnnvl_allreduce = None

            # NVLink SHARP (multicast) all-reduce for plain BF16 sums in
            # [TRTLLM_NVLS_AR_MIN_BYTES, TRTLLM_NVLS_AR_MAX_BYTES] on TP groups
            # of at least TRTLLM_NVLS_AR_MIN_WORLD_SIZE ranks; off by default.
            if os.environ.get("TRTLLM_NVLS_AR", "0") == "1":
                self.nvls_allreduce = self._create_nvls_allreduce(dtype)

    def _create_nvls_allreduce(
            self, dtype: Optional[torch.dtype]) -> Optional[NVLSAllReduce]:
        """The NVLS all-reduce of this group, or None (the reason is logged once)."""
        min_world_size = int(
            os.environ.get("TRTLLM_NVLS_AR_MIN_WORLD_SIZE", "16"))
        if self.mapping.tp_size < min_world_size:
            logger.info_once(
                f"[NVLS AR] not used for tp_size={self.mapping.tp_size} < "
                f"TRTLLM_NVLS_AR_MIN_WORLD_SIZE={min_world_size}",
                key=("nvls_ar_small_group", self.mapping.tp_size))
            return None
        if self._disable_mpi:
            reason = "MPI is disabled"
        elif dtype not in (None, torch.bfloat16):
            reason = f"dtype {dtype} is not BF16"
        elif self.strategy not in (AllReduceStrategy.AUTO,
                                   AllReduceStrategy.MNNVL):
            reason = f"strategy {self.strategy} is not AUTO or MNNVL"
        elif not NVLSAllReduce.is_supported(self.mapping):
            reason = "the mapping or GPU is not supported (needs SM90+, no CP, no attention DP)"
        else:
            try:
                return NVLSAllReduce(self.mapping)
            except RuntimeError as e:
                reason = f"workspace setup failed: {e}"
        logger.warning_once(
            f"[NVLS AR] TRTLLM_NVLS_AR=1, but tp_size={self.mapping.tp_size} "
            f"all-reduces fall back to {self.strategy}: {reason}",
            key=("nvls_ar_fallback", reason))
        return None

    def lamport_push_target(
        self,
        num_tokens: int,
        hidden_dim: int,
        all_reduce_params: Optional[AllReduceParams] = None,
        in_place: bool = False,
        deferred: bool = False,
        force: bool = False,
    ) -> Optional[LamportPushTarget]:
        """With pushed all-reduces on or ``force``: a ``LamportPushTarget`` if
        ``forward`` would run the MNNVL all-reduce on a BF16
        ``[num_tokens, hidden_dim]`` input with these parameters (plain sum, no
        fusion); else None.

        A producer that stores its output into the target (and sets
        ``pushed``) replaces the input of this all-reduce;
        ``finish_lamport_push`` then returns the same result ``forward`` would.
        Targets must be finished in the order they were pushed, by every rank.
        ``in_place`` requests the two-shot transport, which
        ``finish_lamport_push(in_place=True)`` needs. ``deferred`` sets
        ``target.deferred`` for ``finish_lamport_push(deferred=True)``, whose
        consumer finishes the call; it takes the one-shot transport where the
        call is at most TRTLLM_K3_FUSED_FINISH_ONE_SHOT_MAX_BYTES
        (``num_tokens * hidden_dim * world * 2``), the two-shot one above.
        """
        if (not (_K3_AR_PUSH or force) or self.mnnvl_allreduce is None
                or self.mapping.tp_size == 1
                or self.symm_mem_allreduce is not None
                or torch.compiler.is_compiling()):
            return None
        if all_reduce_params is not None and (
                not all_reduce_params.enable_allreduce
                or all_reduce_params.fusion_op != AllReduceFusionOp.NONE):
            return None
        if self.mnnvl_allreduce.dtype != torch.bfloat16 or num_tokens <= 0 \
                or hidden_dim % 8:
            return None
        if (self.nvls_allreduce is not None and NVLS_AR_MIN_BYTES <=
                num_tokens * hidden_dim * 2 <= NVLS_AR_MAX_BYTES):
            return None
        if not deferred:
            return self.mnnvl_allreduce.lamport_push_target(
                num_tokens, hidden_dim, in_place)
        one_shot = (num_tokens * hidden_dim * self.mapping.tp_size * 2
                    <= _K3_FUSED_FINISH_ONE_SHOT_MAX_BYTES)
        target = self.mnnvl_allreduce.lamport_push_target(num_tokens,
                                                          hidden_dim,
                                                          one_shot=one_shot)
        if target is not None:
            target.deferred = True
        return target

    def lamport_push_tensor(self, target: LamportPushTarget,
                            x: torch.Tensor) -> None:
        """Push the contiguous BF16 ``[num_tokens, hidden_dim]`` tensor ``x``
        into ``target`` (a copy kernel), for a producer without the push
        epilogue."""
        from ..flashinfer_utils import get_env_enable_pdl
        from ..kernels.blackwell import k3_lamport_ar
        k3_lamport_ar.run_lamport_push(target.workspace,
                                       x.contiguous(),
                                       target.one_shot,
                                       use_pdl=get_env_enable_pdl())
        target.pushed = True

    def finish_lamport_push(
        self,
        target: LamportPushTarget,
        in_place: bool = False,
        deferred: bool = False,
    ) -> Union[torch.Tensor, LamportResult, LamportPending]:
        """The all-reduce result of a target the producer has pushed: a tensor,
        or with ``in_place`` (where the two-shot transport ran) a
        ``LamportResult`` that the next kernel reads from the workspace, or
        with ``deferred`` (where ``target.deferred``) a ``LamportPending``
        that the next kernel finishes."""
        if not target.pushed:
            raise RuntimeError("the producer did not push this all-reduce")
        return self.mnnvl_allreduce.finish_lamport_push(
            target, in_place, deferred and target.deferred)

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

        if (self.nvls_allreduce is not None
                and all_reduce_params.fusion_op == AllReduceFusionOp.NONE
                and NVLS_AR_MIN_BYTES <= input.numel() * input.element_size() <=
                NVLS_AR_MAX_BYTES):
            if self.nvls_allreduce.can_use(input):
                return self.nvls_allreduce(input)
            logger.warning_once(
                f"[NVLS AR] {input.dtype} input of shape {tuple(input.shape)} "
                f"falls back to {self.strategy} (needs contiguous BF16 with "
                f"a hidden size that is a multiple of 8)",
                key=("nvls_ar_input_fallback", input.dtype, input.shape[-1]))

        # Try MNNVL AllReduce if symm_mem didn't handle it
        if self.mnnvl_allreduce:
            mnnvl_output = self.mnnvl_allreduce(
                input, all_reduce_params=all_reduce_params)
            if mnnvl_output is not None:
                return mnnvl_output

        # Fall back to regular AllReduce if specialized methods are not available or not applicable
        # Make sure the strategy is AUTO since allreduceOp does not have the branch for MNNVL/SYMM_MEM
        if allreduce_strategy in (AllReduceStrategy.MNNVL,
                                  AllReduceStrategy.SYMM_MEM):
            allreduce_strategy = AllReduceStrategy.AUTO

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
            # Use native lookup after tuning unless its Python/C++ contract
            # failed; then retain the existing Python cache and selection path.
            if _ALLREDUCE_AUTOTUNER_TUNING_MODE or not _ALLREDUCE_NATIVE_AUTOTUNER_ENABLED:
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
