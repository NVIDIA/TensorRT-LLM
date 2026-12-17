# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement checks for accuracy tests that need peer memory across all ranks."""

import pytest


def skip_unsupported_peer_placement(world_size: int, consumer: str) -> None:
    """Skip only HGX B300 workers spread across hosts without CUDA fabric handles."""
    from test_common.cluster_env import gpu_type_from_stage_name

    from tensorrt_llm._torch.distributed.peer_buffers import peer_host_ids, probe_worker_placement
    from tensorrt_llm.executor.mpi_session import get_mpi_world_size
    from tensorrt_llm.executor.utils import create_mpi_comm_session, get_spawn_proxy_process_env

    # Pytest runs in a separate proxy. Only its MPI workers know their placement.
    if not get_spawn_proxy_process_env() or get_mpi_world_size() != world_size:
        return
    placement = create_mpi_comm_session(world_size).submit_sync(probe_worker_placement)
    if isinstance(placement, BaseException):
        raise placement
    if len(placement) != world_size:
        raise RuntimeError(f"Expected {world_size} worker placements, got {len(placement)}")
    hosts = peer_host_ids([host for host, _, _ in placement])
    if len(set(hosts)) > 1 and all(
        gpu_type_from_stage_name(name) == "B300" and not fabric for _, name, fabric in placement
    ):
        pytest.skip(f"Cross-host HGX B300 has no CUDA fabric handles for {consumer}")
