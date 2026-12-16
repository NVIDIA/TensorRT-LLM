# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the existing cross-host peer-write tests on the two-node CI worker pool."""

import socket
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch
from mpi4py import MPI

from defs.conftest import unittest_path
from tensorrt_llm._utils import get_free_port
from tensorrt_llm.executor.mpi_session import get_mpi_world_size, split_mpi_env
from tensorrt_llm.executor.utils import LlmLauncherEnvs, create_mpi_comm_session
from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient


def _run_peer_write_tests(test_file: str) -> int:
    comm = MPI.COMM_WORLD
    hosts = comm.allgather(socket.gethostname())
    assert comm.size == 8 and len(set(hosts)) == 2 and hosts.count(hosts[0]) == 4, hosts
    host = hosts[comm.rank]
    local_rank = hosts[: comm.rank].count(host)
    device_counts = comm.allgather(torch.cuda.device_count())
    assert device_counts == [4] * comm.size, (
        f"Expected four visible GPUs on every rank; got device counts {device_counts}"
    )
    devices = comm.allgather((host, str(torch.cuda.get_device_properties(local_rank).uuid)))
    assert len(set(devices)) == comm.size, devices

    # Each child runs both tests in one NCCL group, outside the launcher's MPI pool.
    port = comm.bcast(get_free_port() if comm.rank == 0 else None, root=0)
    env, _ = split_mpi_env([*LlmLauncherEnvs, "tllm_mpi_size"])
    env.update(
        TLLM_DISABLE_MPI="1",
        MASTER_ADDR=hosts[0],
        MASTER_PORT=str(port),
        RANK=str(comm.rank),
        WORLD_SIZE=str(comm.size),
        LOCAL_RANK=str(local_rank),
    )
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "results.xml"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--junitxml",
                str(report),
                test_file,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=660,
        )
        assert result.returncode == 0, f"rank {comm.rank} on {host}: {result.stdout}"
        cases = ET.parse(report).findall(".//testcase")
        names = {case.get("name") for case in cases if case.find("skipped") is None}
        assert {
            "test_peer_write_across_hosts_matches_the_all_to_all_exchange",
            "test_attention_layer_pushes_across_hosts_after_the_text_call",
        } <= names, result.stdout
    return comm.rank


@pytest.mark.timeout(900)
def test_h3_peer_write_multi_host() -> None:
    assert get_mpi_world_size() == 8 and MPI.COMM_WORLD.size == 1
    session = create_mpi_comm_session(8)
    assert isinstance(session, RemoteMpiCommSessionClient)
    test_file = unittest_path() / (
        "_torch/visual_gen/modeling_v2/models/minimax_h3/components/"
        "test_ulysses_peer_write_multi_host.py"
    )
    assert sorted(session.submit_sync(_run_peer_write_tests, str(test_file))) == list(range(8))
