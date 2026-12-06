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
"""Self-tests of the serve test seam: the helpers other serve tests build on."""

import asyncio
import json
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from fastapi import APIRouter, FastAPI
from prometheus_client import REGISTRY
from test_common.serve import cpu_tests
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.cpu_tests import select_entries
from test_common.serve.fakes import (
    FakeLLM,
    FakeLlmArgs,
    ScriptedOutput,
    ScriptedStep,
    UserProbeMiddleware,
)
from test_common.serve.middleware import middleware_snapshot
from test_common.serve.routes import _records_conflict, compare, effective_routes, snapshot_routes

import tensorrt_llm._utils
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.usage import usage_lib

# threadleak is off: the scripted-generation tests create TestClients and run
# requests inside the test body, so the client's portal thread and the fake
# server's worker-pool threads are still alive when the leak check runs; the
# serve_env fixture closes them in its teardown, which runs after that check
# (precedent: tests/unittest/llmapi/apps/test_serve_lazy_import.py).
pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]

REPO_ROOT = Path(__file__).resolve().parents[3]
_MISSING = object()


# ---------------------------------------------------------------------------
# effective_routes
# ---------------------------------------------------------------------------


def test_effective_routes_flattens_included_routers():
    app = FastAPI()
    app.add_api_route("/direct", lambda: None, methods=["GET"])
    router = APIRouter()
    router.add_api_route("/from_router", lambda: None, methods=["POST"])
    app.include_router(router)
    prefixed = APIRouter()
    prefixed.add_api_route("/suffix", lambda: None, methods=["GET"])
    app.include_router(prefixed, prefix="/pre")
    paths = [path for path, _ in effective_routes(app)]
    assert "/direct" in paths
    assert "/from_router" in paths, (
        "effective_routes must walk into included routers; FastAPI 0.139 keeps them as "
        "objects without a path attribute (duck-typed on original_router and "
        "include_context in test_common/serve/routes.py)."
    )
    assert "/pre/suffix" in paths, "an include_router prefix must be applied to the leaf paths"


def test_effective_routes_matches_app_routes_without_includes():
    app = FastAPI()
    app.add_api_route("/only", lambda: None, methods=["GET"])
    assert [route for _, route in effective_routes(app)] == list(app.routes)


# ---------------------------------------------------------------------------
# compare and the conflict rule
# ---------------------------------------------------------------------------


def test_compare_reports_each_difference_kind():
    expected = [
        "GET /a _MsgspecRoute",
        "GET /metrics _MsgspecRoute #get_iteration_stats",
        "GET /metrics _MsgspecRoute #metrics",
        "POST /v1/chat/completions _MsgspecRoute",
    ]
    actual = [
        "GET /metrics _MsgspecRoute #metrics",
        "GET /metrics _MsgspecRoute #get_iteration_stats",
        "POST /v1/chat/completions APIRoute",
        "POST /new _MsgspecRoute",
    ]
    differences = compare(expected, actual)
    assert any(d.startswith("added:") and "/new" in d for d in differences)
    assert any(d.startswith("removed:") and "GET /a" in d for d in differences)
    assert any(
        "route class changed" in d
        and "_MsgspecRoute -> APIRoute" in d
        and "(a plain APIRouter breaks msgpack bodies from the disaggregated frontend)" in d
        for d in differences
    )
    assert any("order changed" in d and "#get_iteration_stats" in d for d in differences)


def test_compare_ignores_order_of_non_conflicting_routes():
    expected = ["GET /a APIRoute", "GET /b APIRoute"]
    assert compare(expected, ["GET /b APIRoute", "GET /a APIRoute"]) == []
    assert compare(expected, list(expected)) == []


# The first six rows use records of the real apps, the rest are synthetic.
@pytest.mark.parametrize(
    "record_a,record_b,conflict",
    [
        (
            "GET /metrics _MsgspecRoute #get_iteration_stats",
            "GET /metrics _MsgspecRoute #metrics",
            True,
        ),
        (
            "GET /v1/responses/{response_id} _MsgspecRoute",
            "DELETE /v1/responses/{response_id} _MsgspecRoute",
            False,
        ),
        (
            "GET /v1/messages/batches _MsgspecRoute",
            "GET /v1/messages/batches/{batch_id} _MsgspecRoute",
            False,
        ),
        (
            "GET /v1/images/{image_id}/content _MsgspecRoute",
            "GET /v1/videos/{video_id}/content _MsgspecRoute",
            False,
        ),
        ("MOUNT /prometheus/metrics Mount", "GET /metrics _MsgspecRoute", False),
        ("GET,HEAD /docs Route", "GET,HEAD /docs/oauth2-redirect Route", False),
        ("GET /v1/models _MsgspecRoute", "GET /v1/{name} APIRoute", True),
        ("GET,HEAD /openapi.json Route", "GET /openapi.json APIRoute", True),
        ("GET /files/{rest:path} APIRoute", "GET /files/a/b APIRoute", True),
        ("MOUNT /prometheus/metrics Mount", "POST /prometheus/metrics/x APIRoute", True),
    ],
)
def test_conflict_rule(record_a, record_b, conflict):
    assert _records_conflict(record_a, record_b) is conflict


# ---------------------------------------------------------------------------
# middleware_snapshot format
# ---------------------------------------------------------------------------


def test_middleware_snapshot_format():
    from tensorrt_llm.serve.middleware.arrival_time import ServerArrivalTimeMiddleware

    app = FastAPI()
    app.add_middleware(ServerArrivalTimeMiddleware, adjusted_clock=None)
    app.add_middleware(UserProbeMiddleware)  # added last, so outermost
    snapshot = middleware_snapshot(app)
    assert snapshot == [
        {"class": "UserProbeMiddleware"},  # not a tensorrt_llm class: name only
        {"class": "ServerArrivalTimeMiddleware", "kwargs": ["adjusted_clock"]},
    ]


# ---------------------------------------------------------------------------
# isolated_serve_env
# ---------------------------------------------------------------------------


def test_isolated_serve_env_restores_global_state(tmp_path):
    environ_before = dict(os.environ)
    media_executor_before = BaseMediaIO._executor
    prometheus_dir_before = getattr(tensorrt_llm._utils, "prometheus_multiproc_dir", _MISSING)
    session_before = usage_lib._SESSION
    collectors_before = set(REGISTRY._collector_to_names.keys())

    with isolated_serve_env(tmp_path) as env:
        env.build_openai_server(AggConfig(return_perf_metrics=True))
        os.environ["A2_RESTORE_SENTINEL"] = "1"
        sink = env.record_terminations()
        assert usage_lib._SESSION is not None and sink == []

    assert dict(os.environ) == environ_before
    assert BaseMediaIO._executor is media_executor_before
    prometheus_dir_after = getattr(tensorrt_llm._utils, "prometheus_multiproc_dir", _MISSING)
    if prometheus_dir_before is _MISSING:
        assert prometheus_dir_after is _MISSING, (
            "isolated_serve_env must delete tensorrt_llm._utils.prometheus_multiproc_dir "
            "when it did not exist before entry"
        )
    else:
        assert prometheus_dir_after is prometheus_dir_before
    assert usage_lib._SESSION is session_before
    assert set(REGISTRY._collector_to_names.keys()) == collectors_before, (
        "isolated_serve_env must unregister every Prometheus collector the build added"
    )


def test_isolated_serve_env_rejects_use_without_with(tmp_path):
    with pytest.raises(AttributeError):
        isolated_serve_env(tmp_path).build_openai_server(AggConfig())


def test_isolated_serve_env_joins_worker_pools(tmp_path: Path) -> None:
    """Environment exit retires test-owned threads before the leak guard runs."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        workers = [
            pool.submit(threading.current_thread).result(timeout=1)
            for pool in (
                server._input_proc_executor,
                server._media_load_executor,
                server._metrics_stats_executor,
            )
        ]
        assert all(worker.is_alive() for worker in workers)
    assert all(not worker.is_alive() for worker in workers)


def test_checkpoint_factory_has_read_only_native_boundary(tmp_path: Path) -> None:
    """Build real lifecycle routes without pretending to implement native mutations."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(checkpoint=True))
        status = server.checkpoint_lifecycle.get_lifecycle_status()
        assert status.profile.ranks == [0]
        assert status.readiness.admission_open
        routes = [
            record
            for record in snapshot_routes(server.app)
            if record.split()[1] == "/ready" or record.split()[1].startswith("/checkpoint/")
        ]
        assert routes == [
            "GET /ready _MsgspecRoute",
            "GET /checkpoint/status _MsgspecRoute",
            "POST /checkpoint/prepare_capture _MsgspecRoute",
            "POST /checkpoint/validate_runtime _MsgspecRoute",
            "POST /checkpoint/activate _MsgspecRoute",
            "POST /checkpoint/abort_operation _MsgspecRoute",
        ]
        with pytest.raises(NotImplementedError, match="only supports.*checkpoint profile"):
            server.generator._collective_rpc("checkpoint_step", non_block=True)


# ---------------------------------------------------------------------------
# cpu_tests selection
# ---------------------------------------------------------------------------


def test_cpu_tests_selection():
    kept, _ = select_entries()
    targets = [target for entry in kept for target in entry.targets]
    expected_new_files = [
        "unittest/api_stability/test_serve_routes.py",
        "unittest/serve/test_agents_md.py",
        "unittest/serve/test_layering.py",
        "unittest/serve/test_middleware_order.py",
        "unittest/serve/test_no_object_new.py",
        "unittest/serve/test_serve_test_helpers.py",
        "unittest/serve/test_shim_identity.py",
        "unittest/serve/api/ops/system/test_system_endpoints.py",
        "unittest/serve/api/visual_gen/test_ops_system_visual_gen.py",
        "unittest/serve/api/visual_gen/test_routes_visual_gen.py",
        "unittest/serve/api/visual_gen/test_shim_identity_visual_gen.py",
    ]
    for target in expected_new_files:
        assert target in targets, f"the serve CPU runner must select {target}"
        assert targets.count(target) == 1, f"the serve CPU runner selects {target} twice"
    assert "unittest/llmapi/apps/test_anthropic_routes.py" in targets
    for target in targets:
        file_part = target.split("::")[0]
        text = (REPO_ROOT / "tests" / file_part).read_text(errors="replace")
        assert "pytest.mark.cpu_only" in text, (
            f"{file_part} is selected but carries no cpu_only marker; the CPU stage would "
            "collect nothing from it"
        )


def test_cpu_tests_selection_keeps_node_ids(tmp_path):
    # A node-id entry stays a node id: only that node runs, never the whole file.
    node = "unittest/serve/test_serve_test_helpers.py::test_cpu_tests_selection"
    cpu_list = tmp_path / "l0_cpu.yml"
    cpu_list.write_text(f"l0_cpu:\n- tests:\n  - {node}\n")
    kept, notes = select_entries(cpu_list)
    assert [entry.targets for entry in kept] == [(node,)], kept
    assert not notes, notes

    for ignore in (
        "--ignore=unittest/serve/api/visual_gen",
        "--ignore unittest/serve/api/visual_gen",
    ):
        cpu_list.write_text(f"l0_cpu:\n- tests:\n  - unittest/serve {ignore}\n")
        kept, notes = select_entries(cpu_list)
        targets = [target for entry in kept for target in entry.targets]
        assert "unittest/serve/test_agents_md.py" in targets
        assert not any(target.startswith("unittest/serve/api/visual_gen/") for target in targets)
        assert not notes, notes


@pytest.mark.parametrize(
    "initial_returncode,expires,interruption_point,expected",
    [
        (4, True, None, 4),
        (0, True, None, 124),
        (0, False, None, 0),
        (0, False, "wait", None),
        (0, False, "publication", None),
    ],
)
def test_cpu_tests_expiration_keeps_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    initial_returncode: int,
    expires: bool,
    interruption_point: str | None,
    expected: int | None,
) -> None:
    test_path = Path(__file__).resolve().relative_to(cpu_tests.REPO_ROOT / "tests")
    targets = [
        f"{test_path}::test_cpu_tests_selection",
        f"{test_path}::test_cpu_tests_selection_keeps_node_ids",
        f"{test_path}::test_scripted_chat_non_streaming",
    ]
    cpu_list = tmp_path / "l0_cpu.yml"
    cpu_list.write_text("l0_cpu:\n- tests:\n" + "".join(f"  - {target}\n" for target in targets))
    monkeypatch.setattr(cpu_tests, "select_entries", partial(cpu_tests.select_entries, cpu_list))
    entries, _ = cpu_tests.select_entries()
    attempted = []
    workers = []
    unpublished_workers = []
    real_popen = subprocess.Popen
    ready = tmp_path / "workers.json"
    writer_open = tmp_path / "pid-writer-open"
    writer_release = tmp_path / "pid-writer-release"
    real_monotonic = time.monotonic
    elapsed_seconds = 0.0

    class BoundedSelector(selectors.DefaultSelector):
        def select(self, timeout=None):
            nonlocal elapsed_seconds
            assert timeout is not None and 0 < timeout <= 1
            if len(attempted) == 2 and interruption_point == "wait":
                raise KeyboardInterrupt
            result = super().select(min(timeout, 0.2))
            if len(attempted) == 2 and expires and not result:
                elapsed_seconds += 3600
            return result

    monkeypatch.setattr(
        cpu_tests,
        "time",
        SimpleNamespace(monotonic=lambda: real_monotonic() + elapsed_seconds),
        raising=False,
    )
    monkeypatch.setattr(
        cpu_tests,
        "selectors",
        SimpleNamespace(DefaultSelector=BoundedSelector, EVENT_READ=selectors.EVENT_READ),
    )

    def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
        if len(attempted) == 2:
            assert all(
                not worker.is_running() or worker.status() == psutil.STATUS_ZOMBIE
                for worker in workers
            ), "a timed-out entry left a worker alive before the next entry"
        script = f"import sys; sys.exit({initial_returncode if not attempted else 0})"
        if len(attempted) == 1 and (expires or interruption_point is not None):
            script = (
                "import json, signal, subprocess, sys\n"
                "from pathlib import Path\n"
                "workers = [subprocess.Popen([sys.executable, '-c', "
                "'import signal; signal.pause()'], start_new_session=detached) "
                "for detached in (False, True)]\n"
                f"temporary = Path({str(ready.with_suffix('.json.tmp'))!r})\n"
                "with temporary.open('w') as stream:\n"
                f"    Path({str(writer_open)!r}).touch()\n"
                "    import time\n"
                "    deadline = time.monotonic() + 20\n"
                f"    while not Path({str(writer_release)!r}).exists():\n"
                "        assert time.monotonic() < deadline\n"
                "        time.sleep(0.01)\n"
                "    stream.write(json.dumps([worker.pid for worker in workers]))\n"
                f"temporary.replace({str(ready)!r})\n"
                "signal.pause()\n"
            )
        assert command[2] == "--entry-owner"
        process = real_popen([*command[:4], sys.executable, "-c", script], **kwargs)
        attempted.append(process)
        if len(attempted) == 2 and (expires or interruption_point is not None):
            deadline = time.monotonic() + 20
            while (
                not writer_open.exists() and process.poll() is None and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert writer_open.exists()
            assert not ready.exists(), "a partially written PID file became visible"
            if interruption_point == "publication":
                payloads = psutil.Process(process.pid).children()
                assert len(payloads) == 1
                unpublished_workers.extend(payloads[0].children())
                assert len(unpublished_workers) == 2
                raise KeyboardInterrupt
            writer_release.touch()
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists()
            workers.extend(psutil.Process(pid) for pid in json.loads(ready.read_text()))
        return process

    monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
    monkeypatch.setattr(cpu_tests.subprocess, "Popen", launch)
    try:
        if interruption_point is not None:
            with pytest.raises(KeyboardInterrupt):
                cpu_tests.main([])
        else:
            assert cpu_tests.main([]) == expected
        assert all(
            not worker.is_running() or worker.status() == psutil.STATUS_ZOMBIE for worker in workers
        )
    finally:
        for process in attempted:
            if process.returncode is None:
                try:
                    workers.extend(psutil.Process(process.pid).children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
        for worker in workers:
            try:
                worker.kill()
            except psutil.NoSuchProcess:
                pass
        for process in attempted:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=20)
        psutil.wait_procs(workers, timeout=5)
    if interruption_point == "publication":
        assert len(unpublished_workers) == 2
        assert all(
            not worker.is_running() or worker.status() == psutil.STATUS_ZOMBIE
            for worker in unpublished_workers
        )
    assert len(attempted) == (2 if interruption_point is not None else len(entries))
    assert ("timed out" in capfd.readouterr().err) is expires


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX process groups")
@pytest.mark.parametrize(
    "interruption_point",
    ["launch", "wait", "cleanup", "leader-exit", "leader-sigkill", "cleanup-error"],
)
def test_cpu_tests_group_sigterm_stops_owned_processes(
    tmp_path: Path, interruption_point: str
) -> None:
    source = tmp_path / "source"
    tests_root = source / "tests"
    runner = tests_root / "test_common" / "serve" / "cpu_tests.py"
    runner.parent.mkdir(parents=True)
    runner.write_text(Path(cpu_tests.__file__).read_text())
    serve_tests = tests_root / "unittest" / "serve"
    serve_tests.mkdir(parents=True)
    cpu_list = tests_root / "integration" / "test_lists" / "test-db" / "l0_cpu.yml"
    cpu_list.parent.mkdir(parents=True)
    cpu_list.write_text(
        "l0_cpu:\n- tests:\n  - unittest/serve/test_first.py\n  - unittest/serve/test_second.py\n"
    )
    ready = tmp_path / "owned-processes.json"
    next_entry = tmp_path / "next-entry-ran"
    writer_open = tmp_path / "pid-writer-open"
    writer_release = tmp_path / "pid-writer-release"
    (serve_tests / "test_first.py").write_text(
        "import json, os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "@pytest.mark.cpu_only\n"
        "def test_wait():\n"
        "    workers = [subprocess.Popen([sys.executable, '-c', "
        "'import signal; signal.pause()'], start_new_session=detached) "
        "for detached in (False, True)]\n"
        f"    temporary = Path({str(ready.with_suffix('.json.tmp'))!r})\n"
        "    with temporary.open('w') as stream:\n"
        f"        Path({str(writer_open)!r}).touch()\n"
        "        deadline = time.monotonic() + 20\n"
        f"        while not Path({str(writer_release)!r}).exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "        stream.write(json.dumps([os.getpid(), *[worker.pid for worker in workers]]))\n"
        f"    temporary.replace({str(ready)!r})\n"
        f"    if {interruption_point!r} in ('leader-exit', 'leader-sigkill'):\n"
        f"        while not Path({str(tmp_path / 'release-entry')!r}).exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "    else:\n"
        "        signal.pause()\n"
    )
    (serve_tests / "test_second.py").write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "@pytest.mark.cpu_only\n"
        "def test_next():\n"
        f"    Path({str(next_entry)!r}).touch()\n"
    )
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "sitecustomize.py").write_text(
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"if sys.argv[0] == {str(runner)!r}:\n"
        "    import psutil\n"
        "    is_owner = sys.argv[1:2] == ['--entry-owner']\n"
        f"    root = Path({str(tmp_path)!r})\n"
        "    def wait_for(path):\n"
        "        deadline = time.monotonic() + 20\n"
        "        while not path.exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "    entry_pid = None\n"
        "    deliveries = 0\n"
        "    observation_blocked = False\n"
        "    def observe_entry_wait():\n"
        "        global observation_blocked\n"
        f"        if {interruption_point!r} in ('leader-exit', 'leader-sigkill') and not observation_blocked:\n"
        "            observation_blocked = True\n"
        "            (root / 'wait-blocked').touch()\n"
        "            wait_for(root / 'release-observation')\n"
        "    original_popen = subprocess.Popen\n"
        "    class ObservedPopen(original_popen):\n"
        "        def __init__(self, *args, **kwargs):\n"
        "            global entry_pid\n"
        "            super().__init__(*args, **kwargs)\n"
        "            entry_pid = self.pid\n"
        "            if is_owner:\n"
        "                return\n"
        "            original_handler = signal.getsignal(signal.SIGTERM)\n"
        "            def observed(signum, frame):\n"
        "                global deliveries\n"
        "                deliveries += 1\n"
        "                try:\n"
        "                    return original_handler(signum, frame)\n"
        "                finally:\n"
        "                    (root / f'signal-{deliveries}').touch()\n"
        "            signal.signal(signal.SIGTERM, observed)\n"
        "            (root / 'observer-ready').touch()\n"
        f"            if {interruption_point!r} == 'launch':\n"
        f"                wait_for(Path({str(ready)!r}))\n"
        "                (root / 'launch-blocked').touch()\n"
        "                wait_for(root / 'release-launch')\n"
        "        def wait(self, *args, **kwargs):\n"
        "            if self.pid == entry_pid:\n"
        "                observe_entry_wait()\n"
        "            return super().wait(*args, **kwargs)\n"
        "    subprocess.Popen = ObservedPopen\n"
        "    original_waitid = os.waitid\n"
        "    def observed_waitid(idtype, pid, options):\n"
        "        if pid == entry_pid:\n"
        "            observe_entry_wait()\n"
        "        return original_waitid(idtype, pid, options)\n"
        "    os.waitid = observed_waitid\n"
        "    original_children = psutil.Process.children\n"
        "    def observed_children(self, *args, **kwargs):\n"
        "        owns_entry = self.pid == (os.getpid() if is_owner else entry_pid)\n"
        f"        if is_owner and owns_entry and {interruption_point!r} == 'cleanup-error':\n"
        "            raise RuntimeError('injected owner cleanup failure')\n"
        f"        if owns_entry and {interruption_point!r} == 'cleanup':\n"
        "            (root / 'cleanup-blocked').touch()\n"
        "            wait_for(root / 'release-cleanup')\n"
        "        return original_children(self, *args, **kwargs)\n"
        "    psutil.Process.children = observed_children\n"
    )
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(hooks), os.environ.get("PYTHONPATH", ""))),
        LLM_MODELS_ROOT=str(tmp_path),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        PYTEST_PLUGINS="",
    )
    owned = []
    with subprocess.Popen(
        [sys.executable, str(runner)],
        env=environment,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            deadline = time.monotonic() + 20
            while (
                not writer_open.exists() and process.poll() is None and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert writer_open.exists()
            assert not ready.exists(), "a partially written PID file became visible"
            writer_release.touch()
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists()
            owned = [psutil.Process(pid) for pid in json.loads(ready.read_text())]
            barrier = tmp_path / (
                "launch-blocked"
                if interruption_point == "launch"
                else "wait-blocked"
                if interruption_point in ("leader-exit", "leader-sigkill")
                else "observer-ready"
            )
            while not barrier.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert barrier.exists()
            os.killpg(process.pid, signal.SIGTERM)
            while not (tmp_path / "signal-1").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert (tmp_path / "signal-1").exists()
            if interruption_point == "launch":
                (tmp_path / "release-launch").touch()
            if interruption_point in ("leader-exit", "leader-sigkill"):
                if interruption_point == "leader-exit":
                    (tmp_path / "release-entry").touch()
                else:
                    owned[0].kill()
                while owned[0].status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert owned[0].status() == psutil.STATUS_ZOMBIE
                assert all(
                    worker.is_running() and worker.status() != psutil.STATUS_ZOMBIE
                    for worker in owned[1:]
                )
                (tmp_path / "release-observation").touch()
            if interruption_point == "cleanup":
                while not (tmp_path / "cleanup-blocked").exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert (tmp_path / "cleanup-blocked").exists()
                os.killpg(process.pid, signal.SIGTERM)
                while not (tmp_path / "signal-2").exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert (tmp_path / "signal-2").exists()
                (tmp_path / "release-cleanup").touch()
            process.wait(timeout=30)
            if interruption_point == "cleanup-error":
                assert process.returncode == 1, "cleanup failure was reported as cancellation"
                assert not next_entry.exists()
            else:
                assert all(
                    not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
                    for child in owned
                ), "SIGTERM left the entry or an owned worker running"
                output, _ = process.communicate(timeout=10)
                assert process.returncode == 128 + signal.SIGTERM, output
                assert not next_entry.exists(), output
        finally:
            try:
                owned.extend(psutil.Process(process.pid).children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            for child in owned:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            psutil.wait_procs(owned, timeout=5)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux child ownership")
@pytest.mark.parametrize(
    "mode,entry_code,descriptor_floor",
    [
        ("cli", 0, 0),
        ("imported", 0, 0),
        ("imported", 4, 0),
        ("imported-handler", 0, 0),
        ("imported", 0, 1030),
    ],
)
def test_cpu_tests_sigchld_policy(
    tmp_path: Path, mode: str, entry_code: int, descriptor_floor: int
) -> None:
    if descriptor_floor:
        import resource

        hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        if hard_limit != resource.RLIM_INFINITY and hard_limit < descriptor_floor + 6:
            pytest.skip("requires high control sockets and space for launcher descriptors")
    source = tmp_path / "source"
    tests_root = source / "tests"
    runner = tests_root / "test_common" / "serve" / "cpu_tests.py"
    runner.parent.mkdir(parents=True)
    runner.write_text(Path(cpu_tests.__file__).read_text())
    serve_tests = tests_root / "unittest" / "serve"
    serve_tests.mkdir(parents=True)
    cpu_list = tests_root / "integration" / "test_lists" / "test-db" / "l0_cpu.yml"
    cpu_list.parent.mkdir(parents=True)
    cpu_list.write_text("l0_cpu:\n- tests:\n  - unittest/serve/test_entry.py\n")
    (serve_tests / "test_entry.py").write_text(
        "import pytest\n"
        "@pytest.mark.cpu_only\n"
        "def test_entry():\n"
        f"    if {entry_code}:\n"
        f"        pytest.exit('selected entry result', returncode={entry_code})\n"
    )
    launcher = tmp_path / "launch.py"
    policies_checked = tmp_path / "policies-checked"
    group_signal = tmp_path / "group-signal-attempted"
    launcher.write_text(
        "import ctypes, os, resource, runpy, signal, subprocess, sys\n"
        "from pathlib import Path\n"
        "def caller_handler(signum, frame):\n"
        "    pass\n"
        f"mode = {mode!r}\n"
        "signal.signal(signal.SIGCHLD, caller_handler if mode == 'imported-handler' else signal.SIG_IGN)\n"
        f"if mode == 'cli':\n"
        f"    os.execv(sys.executable, [sys.executable, {str(runner)!r}])\n"
        "signal.signal(signal.SIGINT, caller_handler)\n"
        "signal.signal(signal.SIGTERM, caller_handler)\n"
        "expected = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGCHLD)}\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "def subreaper():\n"
        "    value = ctypes.c_int()\n"
        "    assert libc.prctl(37, ctypes.byref(value), 0, 0, 0) == 0\n"
        "    return value.value\n"
        "if mode == 'imported-handler':\n"
        "    assert libc.prctl(36, 1, 0, 0, 0) == 0\n"
        "original_subreaper = subreaper()\n"
        "original_limits = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        f"if {descriptor_floor}:\n"
        "    soft_limit, hard_limit = original_limits\n"
        "    target_limit = 2048 if hard_limit == resource.RLIM_INFINITY else min(2048, hard_limit)\n"
        "    if soft_limit != resource.RLIM_INFINITY and soft_limit < target_limit:\n"
        "        resource.setrlimit(resource.RLIMIT_NOFILE, (target_limit, hard_limit))\n"
        "descriptors = []\n"
        f"while {descriptor_floor} and (not descriptors or descriptors[-1] < {descriptor_floor}):\n"
        "    descriptors.append(os.open(os.devnull, os.O_RDONLY))\n"
        f"namespace = runpy.run_path({str(runner)!r})\n"
        "original_popen = subprocess.Popen\n"
        "def assert_policies():\n"
        "    assert all(signal.getsignal(signum) is handler for signum, handler in expected.items())\n"
        "    assert subreaper() == original_subreaper\n"
        "    assert resource.getrlimit(resource.RLIMIT_NOFILE)[1] == original_limits[1]\n"
        f"    assert {descriptor_floor} or resource.getrlimit(resource.RLIMIT_NOFILE)[0] == original_limits[0]\n"
        "def checked_popen(*args, **kwargs):\n"
        "    assert_policies()\n"
        "    control_fd, = kwargs['pass_fds']\n"
        f"    assert control_fd > 1030 if {descriptor_floor} else control_fd < 1024\n"
        "    return original_popen(*args, **kwargs)\n"
        "subprocess.Popen = checked_popen\n"
        "original_killpg = os.killpg\n"
        "def observed_killpg(pgid, signum):\n"
        "    try:\n"
        "        os.waitid(os.P_PID, pgid, os.WEXITED | os.WNOHANG | os.WNOWAIT)\n"
        "    except ChildProcessError:\n"
        f"        Path({str(group_signal)!r}).touch()\n"
        "    return original_killpg(pgid, signum)\n"
        "os.killpg = observed_killpg\n"
        "try:\n"
        "    code = namespace['main']([])\n"
        "    assert_policies()\n"
        f"    Path({str(policies_checked)!r}).touch()\n"
        "finally:\n"
        "    for descriptor in descriptors:\n"
        "        os.close(descriptor)\n"
        "sys.exit(code)\n"
    )
    environment = dict(
        os.environ,
        LLM_MODELS_ROOT=str(tmp_path),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        PYTEST_PLUGINS="",
    )
    owned = []
    with subprocess.Popen(
        [sys.executable, str(launcher)],
        env=environment,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=30)
            assert process.returncode == entry_code, output
            assert not group_signal.exists(), "cleanup signalled an unowned process group"
            assert mode == "cli" or policies_checked.exists(), output
        finally:
            if process.returncode is None:
                try:
                    owned.extend(psutil.Process(process.pid).children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
            for child in owned:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            psutil.wait_procs(owned, timeout=5)


# ---------------------------------------------------------------------------
# Scripted generation through the production handlers
# ---------------------------------------------------------------------------

_CHAT_BODY = {
    "model": "fake-model",
    "messages": [{"role": "user", "content": "hi"}],
    "cache_salt": "salted",
}


def test_scripted_chat_non_streaming(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    response = client.post("/v1/chat/completions", json=_CHAT_BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "ok"  # the default scripted text
    generator = server.generator
    assert len(generator.preprocess_calls) == 1
    call = generator.generate_calls[0]
    assert isinstance(call.sampling_params, SamplingParams)
    assert call.kwargs["streaming"] is False
    assert call.kwargs["cache_salt"] == "salted"


def test_scripted_chat_streaming(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(
            steps=(
                ScriptedStep(text="he", token_ids=(6,)),
                ScriptedStep(text="llo", token_ids=(6,), finish_reason="stop"),
            )
        )
    )
    client = serve_env.client(server.app)
    with client.stream(
        "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
    ) as response:
        assert response.status_code == 200
        lines = [line for line in response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    deltas = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
    text = "".join(
        choice["delta"].get("content") or "" for delta in deltas for choice in delta["choices"]
    )
    assert text == "hello"
    assert server.generator.generate_calls[0].kwargs["streaming"] is True


def test_scripted_completion_through_real_input_processor(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(steps=(ScriptedStep(text="done", token_ids=(7,), finish_reason="stop"),))
    )
    client = serve_env.client(server.app)
    response = client.post("/v1/completions", json={"model": "fake-model", "prompt": "hello hi"})
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["text"] == "done"
    call = server.generator.generate_calls[0]
    # A text prompt goes through the real DefaultInputProcessor, which
    # tokenizes with the fake tokenizer: "hello hi" -> ids 6 and 5.
    assert call.inputs == {"prompt_token_ids": [6, 5]}


def test_postprocess_worker_path_answers_through_postprocess_result(serve_env):
    server = serve_env.build_openai_server(AggConfig(num_postprocess_workers=1))
    client = serve_env.client(server.app)
    response = client.post("/v1/chat/completions", json=_CHAT_BODY)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    promise = server.generator.generate_calls[0].result
    assert promise.outputs[0]._postprocess_result is not None
    with client.stream(
        "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
    ) as streaming_response:
        lines = [line for line in streaming_response.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    assert any('"content"' in line for line in lines[:-1])


def test_raise_on_call_returns_400_and_records_the_call(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(ScriptedOutput(raise_on_call=RuntimeError("scripted failure")))
    client = serve_env.client(server.app)
    response = client.post("/v1/chat/completions", json=_CHAT_BODY)
    assert response.status_code == 400
    assert response.json()["message"] == "scripted failure"
    call = server.generator.generate_calls[0]
    assert call.result is None  # recorded before the scripted exception fired
    assert isinstance(call.sampling_params, SamplingParams)


def test_raise_after_steps_ends_a_stream_with_the_scripted_error(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(
        ScriptedOutput(
            steps=(ScriptedStep(text="partial", token_ids=(5,)),),
            raise_after_steps=RuntimeError("stream exploded"),
        )
    )
    client = serve_env.client(server.app)
    received = []
    with pytest.raises(RuntimeError, match="stream exploded"):
        with client.stream(
            "POST", "/v1/chat/completions", json={**_CHAT_BODY, "stream": True}
        ) as response:
            for line in response.iter_lines():
                received.append(line)
    assert any("partial" in line for line in received), (
        "the first scripted chunk must reach the client before the scripted error"
    )


def test_hold_after_steps_release_and_cancellation():
    async def scenario():
        llm = FakeLLM(args=FakeLlmArgs(model="unused"))
        llm.script(
            ScriptedOutput(
                steps=(ScriptedStep(text="first", token_ids=(5,)),), hold_after_steps=True
            )
        )
        promise = llm.generate_async({"prompt_token_ids": [1, 2]}, SamplingParams())
        first = await promise.__anext__()
        assert first.outputs[0].text == "first"
        assert not promise.finished

        async def consume_rest():
            async for _ in promise:
                pass

        consumer = asyncio.create_task(consume_rest())
        await asyncio.sleep(0)  # the consumer reaches the hold
        promise.release()
        await consumer  # release ends the wait with a normal end of stream
        assert promise.finished

        llm.script(
            ScriptedOutput(steps=(ScriptedStep(text="x", token_ids=(5,)),), hold_after_steps=True)
        )
        held = llm.generate_async({"prompt_token_ids": [1]}, SamplingParams())
        await held.__anext__()
        hanging = asyncio.create_task(held.__anext__())
        await asyncio.sleep(0)
        hanging.cancel()  # a client disconnect cancels the consuming task
        with pytest.raises(asyncio.CancelledError):
            await hanging

    asyncio.run(scenario())
