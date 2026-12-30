# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Startup selection of NCCL graph protection for the executor's communication domain."""

from __future__ import annotations

import ctypes
import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pynvml
import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed import Distributed


@dataclass(frozen=True)
class _NvlinkDomain:
    host: str
    uuid: str
    peers: frozenset[str]
    fabric: tuple[bytes, int] | None
    local_transport: bool
    fabric_transport: bool


def _probe_nvlink_domain() -> _NvlinkDomain | None:
    """Gather local evidence; an unavailable probe must not remove protection."""
    try:
        pynvml.nvmlInit()
        try:
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            uuid = str(device.uuid)
            if not uuid.startswith(("GPU-", "MIG-")):
                uuid = "GPU-" + uuid
            handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            peers = set()
            for index in range(pynvml.nvmlDeviceGetCount()):
                peer = pynvml.nvmlDeviceGetHandleByIndex(index)
                peer_uuid = pynvml.nvmlDeviceGetUUID(peer)
                if peer_uuid == uuid:
                    continue
                if (
                    pynvml.nvmlDeviceGetP2PStatus(handle, peer, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)
                    == pynvml.NVML_P2P_STATUS_OK
                ):
                    peers.add(peer_uuid)
            fabric = None
            fabric_query = getattr(pynvml, "nvmlDeviceGetGpuFabricInfoV", None)
            fabric_type = getattr(pynvml, "c_nvmlGpuFabricInfo_v2_t", None)
            fabric_version = getattr(pynvml, "nvmlGpuFabricInfo_v2", None)
            if fabric_query is not None and fabric_type is not None and fabric_version is not None:
                try:
                    info = fabric_type()
                    info.version = fabric_version
                    fabric_query(handle, ctypes.byref(info))
                except pynvml.NVMLError:
                    pass
                else:
                    cluster = bytes(info.clusterUuid)
                    if (
                        info.state == pynvml.NVML_GPU_FABRIC_STATE_COMPLETED
                        and info.status == pynvml.NVML_SUCCESS
                        and getattr(info, "healthMask", None) == 0
                        and len(cluster) == 16
                        and any(cluster)
                    ):
                        fabric = cluster, int(info.cliqueId)
            return _NvlinkDomain(
                host=socket.gethostname(),
                uuid=uuid,
                peers=frozenset(peers),
                fabric=fabric,
                local_transport=torch.ops.trtllm.nccl_graph_local_transport_allowed(False),
                fabric_transport=torch.ops.trtllm.nccl_graph_local_transport_allowed(True),
            )
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as error:
        logger.info(f"NCCL graph policy retains protection: NVLink probe unavailable ({error})")
        return None


def _one_nvlink_domain(domains: list[_NvlinkDomain | None]) -> bool:
    if not domains or any(domain is None for domain in domains):
        return False
    known = [domain for domain in domains if domain is not None]
    if len({domain.uuid for domain in known}) != len(known):
        return False
    if len({domain.host for domain in known}) == 1:
        return all(
            domain.local_transport
            and all(peer.uuid == domain.uuid or peer.uuid in domain.peers for peer in known)
            for domain in known
        )
    return known[0].fabric is not None and all(
        domain.fabric == known[0].fabric and domain.fabric_transport for domain in known
    )


def configure_nccl_graph_policy(dist: Distributed | None) -> None:
    """Agree on the implicit policy before graph runners or native communicators cache it.

    Single-stream executor communication within one verified NVLink domain uses
    a shared mode-1 communicator. Other or unknown domains retain the build's
    protective strategy. Explicit TRTLLM_NCCL_GRAPH_POLICY selections are untouched.
    """
    if "TRTLLM_NCCL_GRAPH_POLICY" in os.environ:
        return
    nvlink_only = False
    if dist is not None:
        if dist.world_size == 1:
            nvlink_only = True
        else:
            domains = dist.allgather(_probe_nvlink_domain())
            nvlink_only = len(domains) == dist.world_size and _one_nvlink_domain(domains)
    torch.ops.trtllm.configure_nccl_graph_default(nvlink_only)
    logger.info(
        "NCCL graph default: "
        + ("shared mode 1 within one NVLink domain" if nvlink_only else "protective strategy")
    )
