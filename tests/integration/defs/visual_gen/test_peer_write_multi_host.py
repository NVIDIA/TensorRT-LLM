# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the existing cross-host peer-write tests on the two-node CI worker pool."""

import socket
import subprocess
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch
from mpi4py import MPI

from defs.common import get_free_port_in_ci
from defs.conftest import unittest_path
from tensorrt_llm.executor.mpi_session import get_mpi_world_size, split_mpi_env
from tensorrt_llm.executor.utils import LlmLauncherEnvs, create_mpi_comm_session
from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient

_TESTS = {
    "test_peer_write_across_hosts_matches_the_all_to_all_exchange",
    "test_attention_layer_pushes_across_hosts_after_the_text_call",
}


def _gather_query(comm, label, query):
    """All ranks exchange their local outcome before inspecting any query failure."""
    try:
        local = (query(), None)
    except Exception:
        local = (None, traceback.format_exc())
    outcomes = comm.allgather(local)
    failures = [f"rank {rank}: {error}" for rank, (_, error) in enumerate(outcomes) if error]
    if failures:
        raise ValueError(f"{label} failed:\n" + "\n".join(failures))
    return [value for value, _ in outcomes]


def _run_peer_write_tests(test_file: str) -> tuple[int, int | str, list[str], str]:
    """Run the file on this rank and return its outcome; a raise here would abort the MPI world."""
    comm = MPI.COMM_WORLD
    try:
        hosts = _gather_query(comm, "hostname", socket.gethostname)
        assert comm.size == 8 and len(set(hosts)) == 2 and hosts.count(hosts[0]) == 4, hosts
        host = hosts[comm.rank]
        local_rank = hosts[: comm.rank].count(host)
        device_counts = _gather_query(comm, "CUDA device count", torch.cuda.device_count)
        assert device_counts == [4] * comm.size, (
            f"Expected four visible GPUs on every rank; got device counts {device_counts}"
        )
        devices = _gather_query(
            comm,
            "CUDA device UUID",
            lambda: (host, str(torch.cuda.get_device_properties(local_rank).uuid)),
        )
        assert len(set(devices)) == comm.size, devices
    except (ValueError, AssertionError) as error:
        return comm.rank, "layout error", [], str(error)

    # Each child runs both tests in one NCCL group, outside the launcher's MPI pool.
    port = None
    if comm.rank == 0:
        try:
            port = get_free_port_in_ci()
        except Exception:
            port = traceback.format_exc()
    # Every rank gets the same value, so a failed lookup fails all of them alike.
    port = comm.bcast(port, root=0)
    try:
        if not isinstance(port, int):
            raise RuntimeError(f"rank 0 found no rendezvous port:\n{port}")
        returncode, names, output = _run_child(test_file, hosts[0], port, comm.rank, local_rank)
    except Exception:
        # Anything local (environment, temporary files, the child, its report) fails this rank only.
        returncode, names, output = "error", [], traceback.format_exc()
    if returncode != 0:
        print(
            f"rank {comm.rank} on {host}: exit {returncode}\n{output}", file=sys.stderr, flush=True
        )
    return comm.rank, returncode, names, output[-10000:]


def _run_child(
    test_file: str, master: str, port: int, rank: int, local_rank: int
) -> tuple[int | str, list[str], str]:
    env, _ = split_mpi_env([*LlmLauncherEnvs, "tllm_mpi_size"])
    env.update(
        TLLM_DISABLE_MPI="1",
        MASTER_ADDR=master,
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE="8",
        LOCAL_RANK=str(local_rank),
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        report = Path(tmp) / "results.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            "--junitxml",
            str(report),
            test_file,
        ]
        try:
            result = subprocess.run(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=660,
            )
        except subprocess.TimeoutExpired as error:
            # The partial output of a timed-out child is bytes or None, even with text=True.
            return "timeout", [], (error.stdout or b"").decode(errors="replace")
        if result.returncode != 0:
            return result.returncode, [], result.stdout
        try:
            cases = ET.parse(report).findall(".//testcase")
        except (OSError, ET.ParseError) as error:
            return "junit error", [], f"{error!r}\n{result.stdout}"
        names = [case.get("name") for case in cases if case.find("skipped") is None]
        if not all(isinstance(name, str) and name for name in names):
            return "junit error", [], f"a test case without a name in {names}\n{result.stdout}"
        return 0, sorted(names), result.stdout


@pytest.mark.timeout(900)
def test_h3_peer_write_multi_host() -> None:
    assert get_mpi_world_size() == 8 and MPI.COMM_WORLD.size == 1
    session = create_mpi_comm_session(8)
    assert isinstance(session, RemoteMpiCommSessionClient)
    test_file = unittest_path() / (
        "_torch/visual_gen/modeling_v2/models/minimax_h3/components/"
        "test_ulysses_peer_write_multi_host.py"
    )
    results = session.submit_sync(_run_peer_write_tests, str(test_file))
    if isinstance(results, BaseException):
        raise results
    assert sorted(rank for rank, *_ in results) == list(range(8)), results
    failed = [
        (rank, returncode, names, output)
        for rank, returncode, names, output in results
        if returncode != 0 or not _TESTS <= set(names)
    ]
    assert not failed, "\n\n".join(
        f"rank {rank}: exit {returncode}, ran {names}\n{output}"
        for rank, returncode, names, output in sorted(failed)
    )


@pytest.mark.cpu_only
def test_gather_query_reports_failing_rank():
    def device_uuid():
        raise RuntimeError("device unavailable")

    class FakeComm:
        def allgather(self, local):
            assert local[0] is None and "device unavailable" in local[1]
            return [("uuid-0", None), local]

    with pytest.raises(
        ValueError, match=r"(?s)CUDA device UUID failed:.*rank 1:.*device unavailable"
    ):
        _gather_query(FakeComm(), "CUDA device UUID", device_uuid)
