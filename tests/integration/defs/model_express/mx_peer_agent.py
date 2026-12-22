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
"""Run ModelExpress E2E workers on this node for a pytest process on another node.

A two-node MX qualification job runs pytest on one node and this agent on the
other node. Both nodes see one spool directory on a shared filesystem. pytest
writes a launch request into the spool. The agent starts its worker program
with the arguments of the request. It reports the exit status of the worker
through files. A request names no program. It can set only the environment
variables that `ENVIRONMENT_KEY_PATTERN` admits, and some of those name
libraries or plugins. Only the job's account writes the spool.

The agent runs one worker at a time. A request waits until the running worker
and every process of its session have ended. So a worker that a failed row
leaves behind cannot share the GPUs or ports of the next row's worker. When a
process of the session survives SIGKILL, the finished request keeps its own
exit status, and the agent rejects every later request.

Spool layout:

- `agent.json`: the host name, visible GPU IDs and pid of the agent, and its worker program.
- `agent.heartbeat`: a counter that the agent increments every heartbeat interval.
- `requests/<id>.json`: a launch request, `{"args": [...], "env": {...}, "log": "<path>"}`.
  The log path must be in the spool.
- `status/<id>.started`: the pid of the worker.
- `status/<id>.exit`: `{"returncode": <int>, "error": <str or null>}`, written when the worker
  ends or the agent rejects or cancels the request.
- `status/<id>.kill`: written by pytest to stop the worker and every process of its session, or
  to cancel the request before the worker starts.
- `shutdown`: written by the job to stop every worker and the agent.
- `agent.exit`: written when the agent stops.
- `agent.failed`: written when processes of a worker's session survive SIGKILL. It names them,
  and the agent rejects every later request.
- `peer_step.exit`: the exit status of the job step that runs the agent, written by the job
  when the step ends.
- `runs/`: the run directories of pytest, with the logs and the output of the workers.

The agent imports only the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# A request ID is the stem of its request file and names its status files.
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# The environment variables that a request can set: the variables that the
# harness gives to a worker (see `mx_harness.worker_environment_overrides`).
ENVIRONMENT_KEY_PATTERN = re.compile(
    r"^(CUDA_VISIBLE_DEVICES|PYTHONUNBUFFERED|TRANSFORMERS_OFFLINE|HF_[A-Z0-9_]+|MX_[A-Z0-9_]+"
    r"|NIXL_[A-Z0-9_]+|UCX_[A-Z0-9_]+|OMPI_MCA_[A-Za-z0-9_]+|TLLM_[A-Z0-9_]+)$"
)
# The exit status in `status/<id>.exit` of a request that the agent did not start.
REJECTED_EXIT_CODE = 127
# The exit status in `status/<id>.exit` of a request whose kill request came before its start.
CANCELLED_EXIT_CODE = 125
HEARTBEAT_INTERVAL_S = 5.0
POLL_INTERVAL_S = 0.5
# Time between SIGTERM and SIGKILL when a worker is stopped.
TERMINATE_GRACE_S = 30.0
# Time before the agent kills the processes that a finished worker left in its session.
LEFTOVER_GRACE_S = 5.0
# Time that those processes get to end after SIGKILL. A GPU process can need some seconds to
# release its memory.
LEFTOVER_KILL_TIMEOUT_S = 60.0


def write_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` so that a reader on another node sees all of it or nothing."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def visible_gpu_ids() -> list[str]:
    """Return the GPU IDs that a worker can use, like `mx_harness.require_mx_environment`."""
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured and configured.strip().lower() != "all":
        return [device.strip() for device in configured.split(",") if device.strip()]
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in listing.splitlines() if line.strip()]


def _is_zombie(pid: int) -> bool:
    """Whether the process has ended and waits only for its parent to reap it."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    # The state follows the command name, which is in parentheses and can hold spaces.
    return stat[stat.rindex(")") + 2 :].startswith(("Z", "X"))


def session_pids(session_id: int) -> list[int]:
    """Return the pids of this user's live processes in the session `session_id`.

    A worker runs in its own session, so its MPI ranks and helpers stay in that
    session even when they make their own process groups. A zombie holds no GPU
    memory or port, and only its parent can remove it, so it does not count.
    """
    pids = []
    uid = os.getuid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if entry.stat().st_uid == uid and os.getsid(pid) == session_id and not _is_zombie(pid):
                pids.append(pid)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return pids


def signal_session(session_id: int, signal_number: int) -> None:
    for pid in session_pids(session_id):
        try:
            os.kill(pid, signal_number)
        except (ProcessLookupError, PermissionError):
            pass


def _modification_time(path: Path) -> float:
    """Order requests by the time that pytest wrote them; a removed file sorts first."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@dataclass
class RunningWorker:
    """A worker that the agent started, and the state of a requested stop."""

    request_id: str
    process: subprocess.Popen[bytes]
    kill_deadline: float | None = None


class PeerAgent:
    """Start the workers that the spool requests, and report their exit status."""

    def __init__(self, spool: Path, worker: Path) -> None:
        self.spool = spool
        self.worker = worker
        self.requests = spool / "requests"
        self.status = spool / "status"
        self.running: dict[str, RunningWorker] = {}
        self.seen: set[str] = set()
        # The requests that wait for the running worker; each is printed once.
        self.queued: set[str] = set()
        self.heartbeat_count = 0
        self.next_heartbeat = 0.0
        self.stop_requested = False
        # The error of a worker session that survived SIGKILL. The agent then rejects every later
        # request, so that no later worker shares that session's GPUs, and exits with 1.
        self.failed: str | None = None

    def run(self) -> int:
        self.requests.mkdir(parents=True, exist_ok=True)
        self.status.mkdir(parents=True, exist_ok=True)
        write_atomic(
            self.spool / "agent.json",
            json.dumps(
                {
                    "host": socket.gethostname(),
                    "gpu_ids": visible_gpu_ids(),
                    "pid": os.getpid(),
                    "worker": str(self.worker),
                },
                indent=2,
            )
            + "\n",
        )
        print(f"mx_peer_agent: serving {self.spool} on {socket.gethostname()}", flush=True)
        try:
            while not self.stop_requested and not (self.spool / "shutdown").exists():
                self.beat()
                self.start_new_requests()
                self.update_running_workers()
                time.sleep(POLL_INTERVAL_S)
        finally:
            self.stop_all_workers()
            write_atomic(self.spool / "agent.exit", "stopped\n")
            print("mx_peer_agent: stopped", flush=True)
        return 1 if self.failed is not None else 0

    def beat(self) -> None:
        now = time.monotonic()
        if now < self.next_heartbeat:
            return
        self.heartbeat_count += 1
        write_atomic(self.spool / "agent.heartbeat", f"{self.heartbeat_count}\n")
        self.next_heartbeat = now + HEARTBEAT_INTERVAL_S

    def start_new_requests(self) -> None:
        for request_path in sorted(self.requests.glob("*.json"), key=_modification_time):
            request_id = request_path.stem
            if request_id in self.seen:
                continue
            if (self.status / f"{request_id}.kill").exists():
                self.seen.add(request_id)
                self.finish(request_id, CANCELLED_EXIT_CODE, None)
                print(f"mx_peer_agent: cancelled {request_id} before its start", flush=True)
                continue
            if self.failed is not None:
                self.seen.add(request_id)
                print(f"mx_peer_agent: rejected {request_id}: {self.failed}", flush=True)
                self.finish(request_id, REJECTED_EXIT_CODE, f"rejected request: {self.failed}")
                continue
            if self.running:
                # One worker at a time: the request waits for the running worker's end. The
                # loop goes on, so that the cancellation of a later request does not wait too.
                if request_id not in self.queued:
                    self.queued.add(request_id)
                    print(f"mx_peer_agent: {request_id} waits for the running worker", flush=True)
                continue
            self.seen.add(request_id)
            # A malformed request, or an error of the shared filesystem, rejects only this request.
            try:
                self.start_worker(request_id, request_path)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"mx_peer_agent: rejected {request_id}: {error}", flush=True)
                self.finish(request_id, REJECTED_EXIT_CODE, f"rejected request: {error}")

    def start_worker(self, request_id: str, request_path: Path) -> None:
        """Start the worker of a request; raise if the request is invalid or the start fails."""
        args, environment, log_path = self.parse_request(request_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as log_file:
            process = subprocess.Popen(
                [sys.executable, str(self.worker), *args],
                env={**os.environ, **environment},
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.running[request_id] = RunningWorker(request_id, process)
        print(f"mx_peer_agent: started {request_id} as pid {process.pid}", flush=True)
        try:
            write_atomic(self.status / f"{request_id}.started", f"{process.pid}\n")
        except OSError as error:
            # pytest does not read this file, and the agent still reports the worker's exit.
            print(f"mx_peer_agent: could not record the start of {request_id}: {error}", flush=True)

    def parse_request(self, request_path: Path) -> tuple[list[str], dict[str, str], Path]:
        """Validate a request and return its worker arguments, environment and log path."""
        if not REQUEST_ID_PATTERN.match(request_path.stem):
            raise ValueError(f"invalid request ID {request_path.stem!r}")
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if not isinstance(request, dict) or set(request) != {"args", "env", "log"}:
            raise ValueError("a request must have exactly the keys args, env and log")
        args = request["args"]
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("args must be a list of strings")
        environment = request["env"]
        if not isinstance(environment, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in environment.items()
        ):
            raise ValueError("env must map strings to strings")
        refused = sorted(key for key in environment if not ENVIRONMENT_KEY_PATTERN.match(key))
        if refused:
            raise ValueError(f"env sets variables that a request cannot set: {refused}")
        if not isinstance(request["log"], str):
            raise ValueError("log must be a path")
        log_path = Path(request["log"]).resolve()
        if not log_path.is_relative_to(self.spool):
            raise ValueError(f"the log {log_path} is outside the spool {self.spool}")
        return args, environment, log_path

    def update_running_workers(self) -> None:
        now = time.monotonic()
        for request_id, worker in list(self.running.items()):
            returncode = worker.process.poll()
            if returncode is not None:
                self.reap(worker, returncode)
                continue
            if worker.kill_deadline is None and (self.status / f"{request_id}.kill").exists():
                print(f"mx_peer_agent: stopping {request_id}", flush=True)
                signal_session(worker.process.pid, signal.SIGTERM)
                worker.kill_deadline = now + TERMINATE_GRACE_S
            elif worker.kill_deadline is not None and now >= worker.kill_deadline:
                signal_session(worker.process.pid, signal.SIGKILL)

    def reap(self, worker: RunningWorker, returncode: int) -> None:
        """Kill what the worker left in its session, wait until it is gone, then report the exit.

        The next request starts only after this, because a process of the session can still
        hold GPU memory or a port. When processes survive LEFTOVER_KILL_TIMEOUT_S after
        SIGKILL, the request still gets the worker's exit status. The agent then writes
        `agent.failed` and rejects every later request, so no later worker shares their GPUs.
        """
        session = worker.process.pid
        if session_pids(session):
            time.sleep(LEFTOVER_GRACE_S)
            signal_session(session, signal.SIGKILL)
            deadline = time.monotonic() + LEFTOVER_KILL_TIMEOUT_S
            while (survivors := session_pids(session)) and time.monotonic() < deadline:
                self.beat()
                time.sleep(POLL_INTERVAL_S)
            if survivors:
                self.failed = (
                    f"processes {survivors} of the session of {worker.request_id} survived SIGKILL"
                )
                print(f"mx_peer_agent: {self.failed}; rejecting later requests", flush=True)
                try:
                    write_atomic(self.spool / "agent.failed", self.failed + "\n")
                except OSError as error:
                    # The rejections of later requests still report the survivors.
                    print(f"mx_peer_agent: could not write agent.failed: {error}", flush=True)
        del self.running[worker.request_id]
        self.finish(worker.request_id, returncode, None)
        print(f"mx_peer_agent: {worker.request_id} exited with {returncode}", flush=True)

    def finish(self, request_id: str, returncode: int, error: str | None) -> None:
        write_atomic(
            self.status / f"{request_id}.exit",
            json.dumps({"returncode": returncode, "error": error}) + "\n",
        )

    def stop_all_workers(self) -> None:
        for worker in self.running.values():
            signal_session(worker.process.pid, signal.SIGTERM)
        deadline = time.monotonic() + TERMINATE_GRACE_S
        while self.running and time.monotonic() < deadline:
            for worker in list(self.running.values()):
                returncode = worker.process.poll()
                if returncode is not None:
                    self.reap(worker, returncode)
            time.sleep(POLL_INTERVAL_S)
        for worker in list(self.running.values()):
            signal_session(worker.process.pid, signal.SIGKILL)
            self.reap(worker, worker.process.wait())

    def request_stop(self, signal_number: int, _frame: object) -> None:
        print(f"mx_peer_agent: received signal {signal_number}", flush=True)
        self.stop_requested = True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spool", type=Path, required=True, help="Shared spool directory.")
    parser.add_argument("--worker", type=Path, required=True, help="The only program to run.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    worker = args.worker.resolve()
    if not worker.is_file():
        print(f"mx_peer_agent: the worker {worker} does not exist", file=sys.stderr)
        return 2
    spool = args.spool.resolve()
    spool.mkdir(parents=True, exist_ok=True)
    # The workers inherit this. A worker runs in CI or in a test, so it must not report usage, as
    # pytest's own processes do not.
    os.environ.setdefault("TRTLLM_NO_USAGE_STATS", "1")
    agent = PeerAgent(spool, worker)
    signal.signal(signal.SIGTERM, agent.request_stop)
    signal.signal(signal.SIGINT, agent.request_stop)
    return agent.run()


if __name__ == "__main__":
    sys.exit(main())
