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
"""One-time live Pipeline probe; removed after the experiment."""

import argparse
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--coverage-marker", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=120)
    args = parser.parse_args()
    assert not args.coverage_marker.exists(), "stale coverage marker"
    output = Path("ai_failure_probe")
    output.mkdir(exist_ok=True)
    source = args.script.read_text()
    endpoints = re.findall(r"https://[^\s'\"]+", source)
    assert len(endpoints) == 1
    assert source.count("--max-time 540") == 1
    assert source.count("--output ai_failure_analysis_response.json") == 1
    expected = json.loads(Path("ai_failure_analysis_request.json").read_text())
    origin = time.monotonic()
    stop = threading.Event()
    coverage = threading.Event()
    response_complete = threading.Event()
    ready = {name: threading.Event() for name in ("slow", "timeout")}
    starts: dict[str, float] = {}
    finishes: dict[str, dict[str, float | int]] = {}
    observed: list[float] = []
    response_sent: list[float] = []
    errors: list[str] = []
    deadline = args.timeout_seconds + 60

    def log(event: str) -> None:
        print(f"AI_PARALLEL_PROBE_EVENT {event} {time.monotonic() - origin:.3f}s", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            kind = self.path.lstrip("/")
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if kind not in ready or payload != expected:
                errors.append("unexpected request or payload")
                self.send_error(400)
                return
            starts[kind] = time.monotonic() - origin
            ready[kind].set()
            log(kind + "_request_waiting")
            if kind == "timeout":
                stop.wait(timeout=deadline)
                return
            if not coverage.wait(timeout=deadline):
                self.send_error(504)
                return
            body = json.dumps({"value": "coverage uploaded while the request was waiting"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            response_sent.append(time.monotonic() - origin)
            response_complete.set()
            log("slow_response_sent")

        def log_message(self, format: str, *values: object) -> None:
            pass

    def observe_coverage() -> None:
        while not stop.is_set():
            if args.coverage_marker.is_file():
                observed.append(time.monotonic() - origin)
                coverage.set()
                log("coverage_upload_observed")
                return
            stop.wait(timeout=0.05)

    def collect(name: str, process: subprocess.Popen[bytes], timeout: float) -> None:
        try:
            code = process.wait(timeout=timeout + 20)
            finishes[name] = {"exit_code": code, "seconds": time.monotonic() - origin}
            log(name + "_request_finished_" + str(code))
        except subprocess.TimeoutExpired:
            errors.append(name + " client exceeded the protective deadline")
            process.kill()
            process.wait(timeout=5)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    observer = threading.Thread(target=observe_coverage)
    workers: list[threading.Thread] = []
    processes: list[subprocess.Popen[bytes]] = []
    logs = []
    server_thread.start()
    observer.start()
    try:
        for name in ("slow", "timeout"):
            timeout = deadline if name == "slow" else args.timeout_seconds
            script = source.replace(endpoints[0], f"http://127.0.0.1:{server.server_port}/{name}")
            script = script.replace("--max-time 540", f"--max-time {timeout}")
            script = script.replace(
                "--output ai_failure_analysis_response.json", f"--output {output}/{name}.json"
            )
            path = output / (name + ".sh")
            path.write_text(script)
            log_file = (output / (name + ".log")).open("wb")
            logs.append(log_file)
            environment = dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
            process = subprocess.Popen(
                ["bash", str(path)], env=environment, stdout=log_file, stderr=subprocess.STDOUT
            )
            processes.append(process)
            worker = threading.Thread(target=collect, args=(name, process, timeout))
            workers.append(worker)
            worker.start()
        for event in ready.values():
            assert event.wait(timeout=10), "request did not reach the local server"
        (output / "ready.json").write_text(json.dumps(starts))
        for worker in workers:
            worker.join(timeout=deadline + 25)
            assert not worker.is_alive(), "client monitor did not stop"
        assert not errors, errors
        assert observed, "coverage did not publish during the requests"
        assert finishes["slow"]["exit_code"] == 0, finishes
        assert finishes["timeout"]["exit_code"] == 28, finishes
        assert response_complete.wait(timeout=5), "slow response did not complete"
        assert all(start < observed[0] for start in starts.values()), starts
        assert response_sent and observed[0] <= response_sent[0]
        assert observed[0] < finishes["timeout"]["seconds"], finishes
        assert json.loads((output / "slow.json").read_text())["value"]
        result = {
            "success": True,
            "payload_matches": True,
            "request_starts_seconds": starts,
            "coverage_uploaded_seconds": observed[0],
            "slow_response_seconds": response_sent[0],
            "request_finishes": finishes,
            "timeout_seconds": args.timeout_seconds,
            "coverage_completed_while_both_requests_waited": True,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2))
        print("AI_PARALLEL_PROBE_SUCCESS " + json.dumps(result), flush=True)
    finally:
        stop.set()
        coverage.set()
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)
        observer.join(timeout=5)
        for worker in workers:
            worker.join(timeout=5)
        for log_file in logs:
            log_file.close()


if __name__ == "__main__":
    main()
