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
"""Unit tests for `mx_peer_agent.py` and the harness side of its spool protocol.

A cross-node MX row runs its donor through the `mx_peer_agent.py` of the peer
node. These tests run a real agent process on this node with a stub worker.
They check the spool protocol from the harness side:

- a worker's exit status, log and environment;
- a stop request, and the requests that the agent rejects or cannot start;
- the end of the agent, a lost heartbeat, and the remote donor's ready/stop sequence;
- one worker at a time, and the cancellation of a queued request meanwhile;
- the report of a worker's end only after its whole session has ended, and the
  rejection of later requests when a process of the session survives SIGKILL;
- the stop and kill requests of a donor whose agent stops reporting.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

__extra_import_path__ = ["~/tests/integration"]
from defs.model_express import mx_harness, mx_peer_agent  # noqa: E402
from defs.model_express.mx_harness import (  # noqa: E402
    PEER_DIR_ENV,
    PeerAgentInfo,
    RemoteWorker,
    connect_peer_agent,
    remote_donor,
    stop_donor,
    wait_for_donor,
)
from defs.trt_test_alternative import cleanup_process_tree  # noqa: E402

pytestmark = pytest.mark.cpu_only

# A stub of `mx_e2e_worker.py`. `exit <code>` prints `MX_STUB_VALUE` and
# `TRTLLM_NO_USAGE_STATS` and exits with `code`, `sleep` waits until it is
# stopped, and `donor <ready> <stop>` follows the donor's ready/stop protocol.
_STUB_WORKER = textwrap.dedent(
    """
    import os
    import sys
    import time
    from pathlib import Path

    mode = sys.argv[1]
    if mode == "exit":
        print("stub value:", os.environ.get("MX_STUB_VALUE"), flush=True)
        print("usage stats opt-out:", os.environ.get("TRTLLM_NO_USAGE_STATS"), flush=True)
        sys.exit(int(sys.argv[2]))
    if mode == "sleep":
        time.sleep(600)
    if mode == "donor":
        Path(sys.argv[2]).write_text("ready\\n")
        while not Path(sys.argv[3]).exists():
            time.sleep(0.1)
        sys.exit(0)
    """
)


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[PeerAgentInfo]:
    """Run an `mx_peer_agent.py` with the stub worker, and connect to it as pytest does.

    The agent starts without the usage-statistics opt-out of the test process,
    as on the peer node. An agent that does not start fails the test in a minute.
    """
    worker = tmp_path / "stub_worker.py"
    worker.write_text(_STUB_WORKER, encoding="utf-8")
    spool = tmp_path / "spool"
    environment = {
        key: value for key, value in os.environ.items() if key != "TRTLLM_NO_USAGE_STATS"
    }
    process = subprocess.Popen(
        [sys.executable, mx_peer_agent.__file__, "--spool", str(spool), "--worker", str(worker)],
        env={**environment, "CUDA_VISIBLE_DEVICES": "4,5"},
    )
    monkeypatch.setenv(PEER_DIR_ENV, str(spool))
    monkeypatch.setenv("TRTLLM_MX_E2E_REQUIRED", "1")
    monkeypatch.setattr(mx_harness, "PEER_AGENT_START_TIMEOUT_S", 60)
    try:
        yield connect_peer_agent(required_gpus=2)
    finally:
        spool.mkdir(parents=True, exist_ok=True)
        (spool / "shutdown").write_text("shutdown\n", encoding="utf-8")
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            # The workers run in their own sessions, so they outlive a killed agent unless
            # the cleanup also kills the agent's process tree.
            cleanup_process_tree(process)
            process.wait()


def _status(agent: PeerAgentInfo, worker: RemoteWorker, suffix: str) -> Path:
    return agent.spool / "status" / f"{worker.request_id}.{suffix}"


def test_agent_describes_its_node(agent: PeerAgentInfo) -> None:
    assert agent.gpu_ids == ("4", "5")
    assert agent.host
    description = json.loads((agent.spool / "agent.json").read_text(encoding="utf-8"))
    assert description["pid"] > 0


def test_worker_exit_status_and_log_reach_pytest(agent: PeerAgentInfo) -> None:
    log_path = agent.new_run_dir("exit") / "worker.log"
    worker = RemoteWorker(agent, "exit case", ["exit", "3"], {"MX_STUB_VALUE": "seen"}, log_path)

    assert worker.wait(timeout=60) == 3
    assert worker.poll() == 3
    assert worker.request_id.startswith("exit_case-")
    log = log_path.read_text(encoding="utf-8")
    assert "stub value: seen" in log
    # Like pytest's own processes, the remote donor reports no usage statistics.
    assert "usage stats opt-out: 1" in log
    assert _status(agent, worker, "started").is_file()


@pytest.mark.parametrize(
    "environment, log_name, reason",
    [
        pytest.param({"LD_PRELOAD": "/x.so"}, "w.log", "cannot set", id="refused-variable"),
        # The run directory is `<spool>/runs/<run>`, so three levels up leave the spool.
        pytest.param({}, "../../../outside.log", "outside the spool", id="log-outside-spool"),
    ],
)
def test_agent_rejects_unsafe_requests(
    agent: PeerAgentInfo, environment: dict[str, str], log_name: str, reason: str
) -> None:
    run_dir = agent.new_run_dir("rejected")
    worker = RemoteWorker(agent, "rejected", ["exit", "0"], environment, run_dir / log_name)

    with pytest.raises(pytest.fail.Exception, match=reason):
        worker.wait(timeout=60)
    status = json.loads(_status(agent, worker, "exit").read_text(encoding="utf-8"))
    assert status["returncode"] == mx_peer_agent.REJECTED_EXIT_CODE
    assert not _status(agent, worker, "started").exists()


def test_a_request_can_set_every_variable_that_the_harness_gives_a_worker(tmp_path: Path) -> None:
    overrides = mx_harness.worker_environment_overrides(
        ("0", "1"), tmp_path / "transfer", tmp_path / "manifests", metadata_port=5555
    )

    refused = [key for key in overrides if not mx_peer_agent.ENVIRONMENT_KEY_PATTERN.match(key)]
    assert not refused, f"a request cannot set {refused}"


def test_a_request_that_cannot_start_is_rejected_and_the_agent_goes_on(
    agent: PeerAgentInfo,
) -> None:
    """A start that fails on the spool, here a log under a file, rejects only its request."""
    blocked = agent.new_run_dir("blocked") / "not-a-directory"
    blocked.write_text("a file\n", encoding="utf-8")
    failed = RemoteWorker(agent, "failed", ["exit", "0"], {}, blocked / "w.log")

    with pytest.raises(pytest.fail.Exception, match="rejected request"):
        failed.wait(timeout=60)
    worker = RemoteWorker(agent, "next", ["exit", "0"], {}, agent.new_run_dir("next") / "w.log")
    assert worker.wait(timeout=60) == 0


def test_shutdown_stops_workers_and_ends_the_agent(agent: PeerAgentInfo) -> None:
    worker = RemoteWorker(agent, "sleep", ["sleep"], {}, agent.new_run_dir("sleep") / "w.log")
    deadline = time.monotonic() + 60
    while not _status(agent, worker, "started").is_file():
        assert time.monotonic() < deadline, "the agent did not start the worker"
        time.sleep(0.1)

    (agent.spool / "shutdown").write_text("shutdown\n", encoding="utf-8")

    deadline = time.monotonic() + 60
    while not (agent.spool / "agent.exit").is_file():
        assert time.monotonic() < deadline, "the agent did not stop"
        time.sleep(0.1)
    status = json.loads(_status(agent, worker, "exit").read_text(encoding="utf-8"))
    assert status["returncode"] < 0
    with pytest.raises(pytest.fail.Exception, match="stopped; see model_express_services/peer.log"):
        RemoteWorker(agent, "late", ["exit", "0"], {}, agent.new_run_dir("late") / "w.log").poll()


def test_remote_donor_follows_the_ready_stop_protocol(agent: PeerAgentInfo) -> None:
    run_dir = agent.new_run_dir("donor")
    ready_file = run_dir / "donor.ready"
    stop_file = run_dir / "donor.stop"
    log_path = run_dir / "donor.log"

    with remote_donor(
        agent=agent,
        request_name="donor",
        args=["donor", str(ready_file), str(stop_file)],
        environment={},
        log_path=log_path,
        stop_file=stop_file,
    ) as donor:
        wait_for_donor(donor.process, ready_file, log_path, timeout_s=60)
        assert donor.returncode is None

    assert stop_file.is_file()
    assert donor.returncode == 0


def test_the_heartbeat_clock_starts_at_the_first_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first check long after the request does not count the time before it.

    The HF baseline runs between the request of a remote donor and the first
    wait for it. One failed read of the heartbeat at that first check must not
    fail the row.
    """
    spool = tmp_path / "spool"
    (spool / "requests").mkdir(parents=True)
    agent = PeerAgentInfo(spool=spool, host="peer", gpu_ids=("0",))
    monkeypatch.setattr(mx_harness, "PEER_HEARTBEAT_STALE_S", 0.2)
    worker = RemoteWorker(agent, "donor", ["sleep"], {}, spool / "w.log")
    # The baseline runs: the time limit passes before the first check.
    time.sleep(0.3)

    assert worker.poll() is None


def test_failed_peer_step_fails_without_waiting_for_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spool = tmp_path / "spool"
    spool.mkdir()
    # The CI job writes the exit status of the peer step, here a step that failed before the
    # agent started.
    (spool / "peer_step.exit").write_text("1\n", encoding="utf-8")
    monkeypatch.setenv(PEER_DIR_ENV, str(spool))
    monkeypatch.setenv("TRTLLM_MX_E2E_REQUIRED", "1")

    started = time.monotonic()
    with pytest.raises(pytest.fail.Exception, match="peer job step .* ended with status 1"):
        connect_peer_agent(required_gpus=1)
    assert time.monotonic() - started < 30


def test_connecting_to_an_agent_that_rejects_requests_fails_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row fails at connect, before its snapshot and baseline, when the agent rejects requests."""
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "agent.json").write_text(
        json.dumps({"host": "peer", "gpu_ids": ["4", "5"], "pid": 1}), encoding="utf-8"
    )
    (spool / "agent.heartbeat").write_text("1\n", encoding="utf-8")
    (spool / "agent.failed").write_text("processes [4243] survived SIGKILL\n", encoding="utf-8")
    monkeypatch.setenv(PEER_DIR_ENV, str(spool))
    monkeypatch.setenv("TRTLLM_MX_E2E_REQUIRED", "1")

    with pytest.raises(pytest.fail.Exception, match=r"rejects new requests: processes \[4243\]"):
        connect_peer_agent(required_gpus=1)


def test_missing_peer_spool_skips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PEER_DIR_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_MX_E2E_REQUIRED", raising=False)

    with pytest.raises(pytest.skip.Exception, match=PEER_DIR_ENV):
        connect_peer_agent(required_gpus=1)


def test_peer_without_enough_gpus_fails_when_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "agent.json").write_text(
        json.dumps({"host": "peer", "gpu_ids": ["4", "5"], "pid": 1}), encoding="utf-8"
    )
    (spool / "agent.heartbeat").write_text("1\n", encoding="utf-8")
    monkeypatch.setenv(PEER_DIR_ENV, str(spool))
    monkeypatch.setenv("TRTLLM_MX_E2E_REQUIRED", "1")

    with pytest.raises(pytest.fail.Exception, match="requires 4 GPUs on the peer node"):
        connect_peer_agent(required_gpus=4)


def _wait_for(path: Path, timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.1)


def _order_requests(agent: PeerAgentInfo, *workers: RemoteWorker) -> None:
    """Give the requests increasing modification times, the order in which the agent visits them."""
    oldest = time.time() - len(workers)
    for offset, worker in enumerate(workers):
        request = agent.spool / "requests" / f"{worker.request_id}.json"
        os.utime(request, (oldest + offset, oldest + offset))


def test_agent_keeps_requests_queued_behind_the_running_worker_and_cancels_later_ones(
    agent: PeerAgentInfo,
) -> None:
    """A request waits for the running worker, and the agent meanwhile cancels a later request.

    The agent cancels a request in the pass that also visits the earlier queued
    request. The cancellation therefore shows that the agent kept that request
    waiting, without a fixed sleep.
    """
    first = RemoteWorker(agent, "first", ["sleep"], {}, agent.new_run_dir("first") / "w.log")
    _wait_for(_status(agent, first, "started"))
    queued = RemoteWorker(agent, "queued", ["exit", "0"], {}, agent.new_run_dir("queued") / "w.log")
    cancelled = RemoteWorker(
        agent, "cancelled", ["exit", "0"], {}, agent.new_run_dir("cancelled") / "w.log"
    )
    _order_requests(agent, queued, cancelled)

    cancelled.kill()

    assert cancelled.returncode == mx_peer_agent.CANCELLED_EXIT_CODE
    assert not _status(agent, cancelled, "started").exists()
    assert not _status(agent, queued, "started").exists()
    assert first.poll() is None
    first.kill()
    assert first.returncode is not None and first.returncode < 0
    assert queued.wait(timeout=60) == 0


def test_connecting_ends_the_requests_of_an_earlier_pytest_process(agent: PeerAgentInfo) -> None:
    """A row's donor that a time limit left running does not hold the peer GPUs for the next row."""
    orphan = RemoteWorker(agent, "orphan", ["sleep"], {}, agent.new_run_dir("orphan") / "w.log")
    _wait_for(_status(agent, orphan, "started"))

    connect_peer_agent(required_gpus=2)

    assert orphan.wait(timeout=120) < 0


def test_a_donor_that_exits_after_its_publication_fails_the_wait(tmp_path: Path) -> None:
    class _EndedDonor:
        def poll(self) -> int:
            return 1

    ready_file = tmp_path / "donor.ready"
    ready_file.write_text("ready\n", encoding="utf-8")

    with pytest.raises(pytest.fail.Exception, match="exited after publication with status 1"):
        wait_for_donor(_EndedDonor(), ready_file, tmp_path / "donor.log", timeout_s=5)


def test_stop_donor_requests_the_stop_and_the_kill_of_a_donor_whose_agent_is_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lost agent fails the test, after the stop file and a kill request for the live donor."""
    spool = tmp_path / "spool"
    (spool / "requests").mkdir(parents=True)
    (spool / "status").mkdir()
    # The agent started the donor and then stopped reporting: its heartbeat stays the same.
    (spool / "agent.heartbeat").write_text("7\n", encoding="utf-8")
    agent = PeerAgentInfo(spool=spool, host="peer", gpu_ids=("0",))
    monkeypatch.setattr(mx_harness, "PEER_HEARTBEAT_STALE_S", 0.2)
    donor = RemoteWorker(agent, "donor", ["sleep"], {}, spool / "donor.log")
    (spool / "status" / f"{donor.request_id}.started").write_text("123\n", encoding="utf-8")
    stop_file = spool / "donor.stop"

    with pytest.raises(pytest.fail.Exception, match="sent no heartbeat for .*peer.log"):
        stop_donor(donor, stop_file)

    assert stop_file.is_file()
    assert (spool / "status" / f"{donor.request_id}.kill").is_file()


def test_stop_donor_gives_a_remote_donor_time_for_the_shared_filesystem(tmp_path: Path) -> None:
    """The stop file and the exit report of a remote donor each cross the shared filesystem."""
    timeouts = []

    class _SlowRemoteDonor(RemoteWorker):
        def __init__(self) -> None:
            self.returncode = None

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            timeouts.append(timeout)
            return 0

    assert stop_donor(_SlowRemoteDonor(), tmp_path / "donor.stop") == 0
    assert timeouts == [mx_harness.DONOR_STOP_TIMEOUT_S + 2 * mx_harness.PEER_FS_DELAY_S]


def test_donor_time_limit_counts_from_the_donor_start(tmp_path: Path) -> None:
    """A donor that started before the wait has only the rest of its time limit.

    The limit bounds only the wait for a donor that has not published. A donor
    that published before the wait passes, also after its time limit.
    """

    class _RunningDonor:
        def poll(self) -> None:
            return None

    started = time.monotonic()
    with pytest.raises(pytest.fail.Exception, match="did not become ready within 5s"):
        wait_for_donor(
            _RunningDonor(),
            tmp_path / "donor.ready",
            tmp_path / "donor.log",
            timeout_s=5,
            started_at=started - 10,
        )
    assert time.monotonic() - started < 3

    ready_file = tmp_path / "donor.ready"
    ready_file.write_text("ready\n", encoding="utf-8")
    wait_for_donor(
        _RunningDonor(), ready_file, tmp_path / "donor.log", timeout_s=5, started_at=started - 10
    )


class _EndedWorker:
    """The process of a worker that has ended. Its pid names its session."""

    pid = 4242

    def poll(self) -> int:
        return 0


@pytest.mark.parametrize(
    "leftover_survives", [False, True], ids=["leftover-ends", "leftover-survives"]
)
def test_agent_waits_for_the_session_of_a_finished_worker_before_later_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leftover_survives: bool
) -> None:
    """A leftover process of the session gets SIGKILL, and the agent waits until it has gone.

    A leftover that survives SIGKILL does not fail the finished request, whose row can still
    pass its checks. The agent then rejects every later request, so that no later worker
    shares the leftover's GPUs.
    """
    agent = mx_peer_agent.PeerAgent(tmp_path / "spool", tmp_path / "worker.py")
    agent.status.mkdir(parents=True)
    agent.requests.mkdir(parents=True)
    worker = mx_peer_agent.RunningWorker("donor-0123abcd", _EndedWorker())
    agent.running[worker.request_id] = worker
    signals: list[tuple[int, int]] = []
    looks_after_kill: list[int] = []

    def session_pids(session: int) -> list[int]:
        if not signals:
            return [4243]
        looks_after_kill.append(session)
        # The kernel takes a moment to end a killed process.
        return [4243] if leftover_survives or len(looks_after_kill) < 3 else []

    monkeypatch.setattr(mx_peer_agent, "LEFTOVER_GRACE_S", 0)
    monkeypatch.setattr(mx_peer_agent, "LEFTOVER_KILL_TIMEOUT_S", 0.5)
    monkeypatch.setattr(mx_peer_agent, "POLL_INTERVAL_S", 0.01)
    monkeypatch.setattr(mx_peer_agent, "session_pids", session_pids)
    monkeypatch.setattr(
        mx_peer_agent, "signal_session", lambda session, number: signals.append((session, number))
    )

    agent.reap(worker, 0)
    (agent.requests / "next-0123abcd.json").write_text(
        json.dumps({"args": ["exit", "0"], "env": {}, "log": str(agent.spool / "next.log")}),
        encoding="utf-8",
    )
    if leftover_survives:
        agent.start_new_requests()

    assert signals == [(4242, signal.SIGKILL)]
    assert worker.request_id not in agent.running
    status = json.loads((agent.status / f"{worker.request_id}.exit").read_text())
    assert status == {"returncode": 0, "error": None}
    assert not agent.stop_requested
    if leftover_survives:
        survivors = "processes [4243] of the session of donor-0123abcd survived SIGKILL"
        assert agent.failed == survivors
        assert (agent.spool / "agent.failed").read_text(encoding="utf-8").strip() == survivors
        rejected = json.loads((agent.status / "next-0123abcd.exit").read_text())
        assert rejected == {
            "returncode": mx_peer_agent.REJECTED_EXIT_CODE,
            "error": f"rejected request: {survivors}",
        }
        assert not agent.running
    else:
        assert len(looks_after_kill) == 3
        assert agent.failed is None
        assert not (agent.spool / "agent.failed").exists()


def test_session_pids_lists_live_processes_only() -> None:
    """A zombie holds no GPU memory or port, so it does not keep the next worker waiting."""
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True
    )
    ended = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        assert mx_peer_agent.session_pids(sleeper.pid) == [sleeper.pid]
        deadline = time.monotonic() + 30
        while not mx_peer_agent._is_zombie(ended.pid):
            assert time.monotonic() < deadline, "the process did not end"
            time.sleep(0.05)
        # The ended process stays a zombie until this test reaps it.
        assert mx_peer_agent.session_pids(ended.pid) == []
    finally:
        sleeper.kill()
        sleeper.wait()
        ended.wait()
