# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-host peer memory requirements of the Mistral Large 4 Lamport kernels."""

import ctypes

import pynvml
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cuda.bindings import driver as cuda

from tensorrt_llm._torch.distributed import peer_buffers
from tensorrt_llm._torch.utils import get_device_uuid
from tensorrt_llm._utils import CUASSERT
from tensorrt_llm.profiler import pynvml_context

_FABRIC = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
_REQUIREMENT = (
    "Mistral Large 4 Lamport requires all TP ranks on one host or in one multi-node "
    "NVLink domain with working IMEX"
)


def _fabric_domain(device: int) -> tuple[bytes, int]:
    with pynvml_context():
        gpu = pynvml.nvmlDeviceGetHandleByUUID(get_device_uuid(device))
        info = pynvml.c_nvmlGpuFabricInfo_v2_t()
        pynvml.nvmlDeviceGetGpuFabricInfoV(gpu, ctypes.byref(info))
    if (
        info.state != pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
        or info.status != pynvml.NVML_SUCCESS
        or not any(info.clusterUuid)
    ):
        raise RuntimeError(f"NVLink fabric is not ready (state={info.state}, status={info.status})")
    return bytes(info.clusterUuid), info.cliqueId


def _export_fabric_handle(buffer: torch.Tensor) -> bytes:
    # Check the allocator's actual choice. Even a fabric-capable GPU can get POSIX FD
    # memory when IMEX is unavailable or PyTorch has been configured to use FDs.
    (handle,) = CUASSERT(cuda.cuMemRetainAllocationHandle(buffer.data_ptr()))
    try:
        status, exported = cuda.cuMemExportToShareableHandle(handle, _FABRIC, 0)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"cannot export symmetric memory as a CUDA fabric handle ({status.name})"
            )
        return bytes(getattr(exported, "data", exported))
    finally:
        CUASSERT(cuda.cuMemRelease(handle))


def _gather(value, world: int) -> list:
    result = [None] * world
    dist.all_gather_object(result, value)
    return result


def check_lamport_topology(buffer: torch.Tensor, world: int) -> None:
    """Agree on reachability before any rank enters symmetric-memory rendezvous."""
    placement = _gather(peer_buffers.peer_host_info(), world)
    host_ids = peer_buffers.peer_host_ids(placement)
    if len(set(host_ids)) == 1:
        return
    hosts = [name for name, _ in placement]

    domain = backend = handle = error = None
    try:
        backend = symm_mem.get_backend(buffer.device)
        domain = _fabric_domain(buffer.get_device())
        if backend == "CUDA":
            handle = _export_fabric_handle(buffer)
    except (pynvml.NVMLError, RuntimeError) as exc:
        error = str(exc)
    peers = _gather((domain, backend, handle, error), world)
    for rank, (_, _, _, detail) in enumerate(peers):
        if detail:
            raise RuntimeError(f"{_REQUIREMENT}. Rank {rank} on {hosts[rank]}: {detail}")
    for rank, (peer_domain, peer_backend, _, _) in enumerate(peers):
        if (peer_domain, peer_backend) != peers[0][:2]:
            raise RuntimeError(
                f"{_REQUIREMENT}. Rank 0 on {hosts[0]} and rank {rank} on {hosts[rank]} "
                "have different NVLink domains or symmetric-memory backends."
            )

    # CUDA exchanges FDs over local Unix sockets if a rank cannot export fabric memory.
    # Check cross-host IMEX permissions with the same allocation before rendezvous can
    # strand peers. Other symmetric-memory backends manage their own handle exchange.
    if backend != "CUDA":
        return
    local_host = host_ids[dist.get_rank()]
    for rank, (_, _, handle, _) in enumerate(peers):
        if host_ids[rank] == local_host:
            continue
        try:
            (imported,) = CUASSERT(cuda.cuMemImportFromShareableHandle(bytearray(handle), _FABRIC))
            CUASSERT(cuda.cuMemRelease(imported))
        except RuntimeError as exc:
            error = f"could not import rank {rank}'s fabric handle: {exc}"
            break
    for rank, detail in enumerate(_gather(error, world)):
        if detail:
            raise RuntimeError(f"{_REQUIREMENT}. Rank {rank} on {hosts[rank]}: {detail}")
