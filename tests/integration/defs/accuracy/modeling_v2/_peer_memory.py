# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement checks for accuracy tests that need peer memory across all ranks."""

import pytest


def skip_unsupported_peer_placement(world_size: int, consumer: str) -> None:
    """Skip only HGX B300 workers spread across hosts without a shared NVLink domain."""
    from test_common.cluster_env import gpu_type_from_stage_name

    from tensorrt_llm._torch.distributed import peer_buffers
    from tensorrt_llm.executor.mpi_session import get_mpi_world_size
    from tensorrt_llm.executor.utils import create_mpi_comm_session, get_spawn_proxy_process_env

    # Pytest runs in a separate proxy. Only its MPI workers know their placement.
    if not get_spawn_proxy_process_env() or get_mpi_world_size() != world_size:
        return
    session = create_mpi_comm_session(world_size)
    placement = session.submit_sync(peer_buffers.probe_worker_placement)
    if isinstance(placement, BaseException):
        raise placement
    if len(placement) != world_size:
        raise RuntimeError(f"Expected {world_size} worker placements, got {len(placement)}")
    hosts = peer_buffers.peer_host_ids([host for host, _, _ in placement])
    if len(set(hosts)) == 1 or not all(
        gpu_type_from_stage_name(name) == "B300" for _, name, _ in placement
    ):
        return
    if not any(fabric for _, _, fabric in placement):
        pytest.skip(f"Cross-host HGX B300 has no CUDA fabric handles for {consumer}")
    if all(fabric for _, _, fabric in placement):
        # Local NVSwitch fabrics can support handles on each host without connecting the hosts.
        domains = session.submit_sync(peer_buffers.probe_worker_fabric_domain)
        if isinstance(domains, BaseException):
            raise domains
        if len(domains) != world_size:
            raise RuntimeError(f"Expected {world_size} worker fabric domains, got {len(domains)}")
        if len(set(domains)) > 1:
            pytest.skip(f"Cross-host HGX B300 spans separate NVLink domains for {consumer}")
