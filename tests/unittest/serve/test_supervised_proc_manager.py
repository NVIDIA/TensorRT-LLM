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
"""Pure-CPU unit tests for supervised ProcManager, protocol, early HTTP, and CLI wiring."""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import secrets
import select
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import click
import pytest

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.serve._supervised import engine_main
from tensorrt_llm.serve._supervised.launcher import (
    _SUPERVISOR_SCRIPT,
    build_supervisor_spec,
    resolve_frontend,
    validate_supervised_launch,
)
from tensorrt_llm.serve._supervised.proc_manager import ProcManager, SupervisorSpec
from tensorrt_llm.serve._supervised.protocol import (
    ENGINE_STATE_FAILED,
    HTTP_STATE_DRAINING,
    HTTP_STATE_FAILED,
    HTTP_STATE_STARTING,
    MAX_CONTROL_LINE_BYTES,
    PROTOCOL_VERSION,
    BootstrapPayload,
    ControlChannel,
    CredentialPayload,
    ListenFdSpec,
    ProtocolError,
    decode_control_message,
    encode_control_message,
    msg_drain,
    msg_engine_shutdown,
    msg_engine_state,
    parse_frontend,
    read_json_fd,
    write_json_fd,
)
from tensorrt_llm.serve._supervised.python_frontend import SupervisedHttpShell, run_frontend

pytestmark = pytest.mark.cpu_only


def _make_executable(path: Path, content: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _http_get(port: int, path: str, *, timeout: float = 1.5) -> tuple[int, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        return err.code, json.loads(raw) if raw else {}


def _http_get_or_none(port: int, path: str, *, timeout: float = 1.5) -> tuple[int, dict] | None:
    try:
        return _http_get(port, path, timeout=timeout)
    except (OSError, http.client.HTTPException):
        return None


def _wait_until(predicate, *, timeout: float = 30.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError(f"Condition not satisfied within {timeout}s")


# ---------------------------------------------------------------------------
# 1. --frontend parsing & precedence
# ---------------------------------------------------------------------------


def test_parse_frontend_valid_and_precedence(tmp_path: Path) -> None:
    explicit_bin = _make_executable(tmp_path / "explicit-fe")
    env_bin = _make_executable(tmp_path / "env-fe")
    path_bin = _make_executable(tmp_path / "trtllm-frontend")
    colon_dir = tmp_path / "dir:with:colons"
    colon_dir.mkdir()
    colon_bin = _make_executable(colon_dir / "rust-fe")

    assert parse_frontend("legacy", env_bin="/nonexistent").kind == "legacy"
    assert parse_frontend("python", env_bin="/nonexistent").kind == "python"

    # Explicit rust:<path> overrides env and PATH, splitting on the first ':' only.
    spec = parse_frontend(
        f"rust:{explicit_bin}", env_bin=str(env_bin), which=lambda _n: str(path_bin)
    )
    assert spec.kind == "rust" and spec.binary_path == str(explicit_bin)

    spec_colon = parse_frontend(f"rust:{colon_bin}")
    assert spec_colon.kind == "rust" and spec_colon.binary_path == str(colon_bin)

    # Bare rust prefers TLLM_SERVE_FRONTEND_BIN over PATH.
    spec_env = parse_frontend("rust", env_bin=str(env_bin), which=lambda _n: str(path_bin))
    assert spec_env.kind == "rust" and spec_env.binary_path == str(env_bin)

    # Bare rust falls back to PATH when env is unset.
    spec_path = parse_frontend("rust", env_bin=None, which=lambda _n: str(path_bin))
    assert spec_path.kind == "rust" and spec_path.binary_path == str(path_bin)


def test_parse_frontend_rejects_invalid_without_fallback(tmp_path: Path) -> None:
    valid_path_bin = _make_executable(tmp_path / "trtllm-frontend")
    non_exec = tmp_path / "not-exec"
    non_exec.write_text("#!/bin/sh\n")

    for bad in ("", "go", "python:/bin/true", "rust:", "rust:relative/bin", f"rust:{tmp_path}"):
        with pytest.raises(ValueError):
            parse_frontend(bad, which=lambda _n: str(valid_path_bin))

    with pytest.raises(ValueError, match="not executable"):
        parse_frontend(f"rust:{non_exec}")

    # Invalid TLLM_SERVE_FRONTEND_BIN must NOT silently fall back to PATH.
    for bad_env in ("", "relative/bin", str(tmp_path), str(non_exec), str(tmp_path / "missing")):
        with pytest.raises(ValueError):
            parse_frontend("rust", env_bin=bad_env, which=lambda _n: str(valid_path_bin))

    # Missing on PATH and unset env raises.
    with pytest.raises(ValueError, match="trtllm-frontend"):
        parse_frontend("rust", env_bin=None, which=lambda _n: None)


def test_resolve_frontend_reads_envs_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_path = _make_executable(tmp_path / "my-rust-fe")
    monkeypatch.setenv("TLLM_SERVE_FRONTEND_BIN", str(bin_path))
    spec = resolve_frontend("rust")
    assert spec.kind == "rust" and spec.binary_path == str(bin_path)

    monkeypatch.setenv("TLLM_SERVE_FRONTEND_BIN", "relative/bad")
    with pytest.raises(click.UsageError):
        resolve_frontend("rust")


# ---------------------------------------------------------------------------
# 2. Protocol payloads, large JSON FD, and NDJSON control channel
# ---------------------------------------------------------------------------


def test_bootstrap_and_credential_payload_validation() -> None:
    zmq_boot = BootstrapPayload(
        version=PROTOCOL_VERSION,
        instance_id="inst-1",
        engine_epoch="epoch-1",
        session_id="12345",
        lane_id=0,
        listen_fds=(ListenFdSpec(kind="public", fd=5),),
        engine_endpoints={
            "transport": "zmq",
            "request": "ipc:///tmp/req",
            "result": "ipc:///tmp/res-0",
            "control": "ipc:///tmp/ctrl",
        },
        credential_fd=6,
        frontend_config_fd=7,
    )
    assert BootstrapPayload.from_dict(zmq_boot.to_dict()) == zmq_boot

    grpc_boot = BootstrapPayload(
        version=PROTOCOL_VERSION,
        instance_id="inst-2",
        engine_epoch=None,
        session_id=None,
        lane_id=0,
        listen_fds=(ListenFdSpec(kind="public", fd=5),),
        engine_endpoints={"transport": "grpc", "target": "127.0.0.1:50051"},
        credential_fd=None,
        frontend_config_fd=7,
    )
    assert BootstrapPayload.from_dict(grpc_boot.to_dict()) == grpc_boot

    # gRPC must have null engine_epoch / session_id / credential_fd.
    bad_grpc = grpc_boot.to_dict()
    bad_grpc["credential_fd"] = 9
    with pytest.raises(ProtocolError):
        BootstrapPayload.from_dict(bad_grpc)

    # Credentials must never carry owner_hmac_key_hex.
    cred = CredentialPayload(hmac_key_hex="aa" * 32, rpc_hmac_key_hex="bb" * 32)
    assert CredentialPayload.from_dict(cred.to_dict()) == cred
    with pytest.raises(ProtocolError, match="Owner shutdown key"):
        CredentialPayload.from_dict({**cred.to_dict(), "owner_hmac_key_hex": "cc" * 32})


def test_large_json_fd_round_trip() -> None:
    # Exceeds typical 64 KiB pipe buffer to verify memfd/tempfile never deadlocks.
    payload = {"big_blob": "x" * (200 * 1024), "nested": {"k": [1, 2, 3]}}
    fd = write_json_fd(payload, label="test-large")
    loaded = read_json_fd(fd, close=True)
    assert loaded == payload


def test_control_channel_ndjson_and_oversized_rejection() -> None:
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    c1, c2 = ControlChannel(s1), ControlChannel(s2)
    try:
        frame1 = encode_control_message("http_listening")
        frame2 = msg_drain(1500)
        # Deliver split across partial chunks.
        combined = frame1 + frame2
        s1.sendall(combined[:10])
        assert c2.read_messages() == []
        s1.sendall(combined[10:])
        msgs = c2.read_messages()
        assert [m["type"] for m in msgs] == ["http_listening", "drain"]
        assert msgs[1]["timeout_ms"] == 1500

        # Oversized line rejected.
        with pytest.raises(ProtocolError):
            encode_control_message("fatal_error", message="a" * (MAX_CONTROL_LINE_BYTES + 1))

        with pytest.raises(ProtocolError):
            decode_control_message(b'{"v":2,"type":"http_listening"}\n')

        s1.sendall(b"a" * (MAX_CONTROL_LINE_BYTES + 64) + b"\n")
        with pytest.raises(ProtocolError):
            c2.read_messages()
    finally:
        c1.close()
        c2.close()


# ---------------------------------------------------------------------------
# 3. _supervisor_main.py stdlib-only isolation
# ---------------------------------------------------------------------------


def test_supervisor_main_imports_no_torch_or_tensorrt_llm() -> None:
    script = textwrap.dedent(f"""
        import importlib.util, sys
        from pathlib import Path
        here = Path({_SUPERVISOR_SCRIPT!r}).parent
        for name in ("protocol", "proc_manager", "_supervisor_main"):
            spec = importlib.util.spec_from_file_location(name, str(here / f"{{name}}.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        forbidden = [m for m in ("torch", "tensorrt_llm", "fastapi", "uvicorn", "zmq", "mpi4py")
                     if m in sys.modules]
        assert not forbidden, f"Unexpected heavy imports: {{forbidden}}"
        print("OK")
    """)
    env = os.environ.copy()
    env.pop("TRTLLM_CPU_TEST_IGNORE_MISSING_FAKE_OPS", None)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 4. Early HTTP shell + real ProcManager end-to-end subprocess tests
# ---------------------------------------------------------------------------


_SUPERVISED_DIR = str(Path(_SUPERVISOR_SCRIPT).parent)


def _write_fake_engine_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_engine.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            import argparse, os, select, sys, time
            from pathlib import Path

            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import (
                ControlChannel, msg_engine_fatal, msg_engine_ready, read_json_fd,
            )

            p = argparse.ArgumentParser()
            p.add_argument("--engine-spec-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()

            spec = read_json_fd(args.engine_spec_fd, close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            beh = spec["test_behavior"]
            marker_dir = Path(beh["marker_dir"])

            # Optional gate file before becoming READY / failing.
            gate = beh.get("gate_file")
            if gate:
                gate_path = Path(gate)
                deadline = time.monotonic() + 30.0
                while not gate_path.exists():
                    if time.monotonic() >= deadline:
                        ch.close()
                        raise SystemExit(99)
                    r, _, _ = select.select([ch.fileno()], [], [], 0.05)
                    if r:
                        msgs = ch.read_messages()
                        if ch.eof or any(m.get("type") == "engine_shutdown" for m in msgs):
                            (marker_dir / "engine_shutdown_received").write_text("1")
                            ch.close()
                            raise SystemExit(0)

            mode = beh.get("mode", "normal")
            if mode == "startup_fail":
                ch.send_raw(msg_engine_fatal("startup", "OutOfMemoryError", "CUDA OOM"))
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    r, _, _ = select.select([ch.fileno()], [], [], 0.05)
                    if r:
                        msgs = ch.read_messages()
                        if ch.eof or any(m.get("type") == "engine_shutdown" for m in msgs):
                            break
                ch.close()
                raise SystemExit(2)

            ch.send_raw(msg_engine_ready(spec["engine_epoch"], response_shm_token="tok"))

            if mode == "runtime_crash":
                crash_gate = Path(beh["crash_gate"])
                deadline = time.monotonic() + 60.0
                while not crash_gate.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not crash_gate.exists():
                    os._exit(43)
                os._exit(42)

            while True:
                r, _, _ = select.select([ch.fileno()], [], [], 0.1)
                if r:
                    msgs = ch.read_messages()
                    if any(m.get("type") == "engine_shutdown" for m in msgs):
                        (marker_dir / "engine_shutdown_received").write_text("1")
                        ch.close()
                        raise SystemExit(0)
                    if ch.eof:
                        (marker_dir / "engine_eof").write_text("1")
                        ch.close()
                        raise SystemExit(0)
            """
        )
    )
    return script


def _write_fake_python_frontend_script(tmp_path: Path) -> Path:
    """Runs the REAL ``python_frontend.run_frontend`` with a lightweight FastAPI app."""
    script = tmp_path / "fake_py_fe.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            import argparse, asyncio, importlib.util, json, os, sys, types
            from pathlib import Path
            from fastapi import FastAPI
            from fastapi.responses import JSONResponse
            import uvloop

            # Load protocol.py and python_frontend.py directly so the subprocess
            # avoids importing torch/CUDA during pure-CPU lifecycle unit tests.
            import logging
            import time
            sup_dir = Path({_SUPERVISED_DIR!r})
            for pkg in ("tensorrt_llm", "tensorrt_llm.serve", "tensorrt_llm.serve._supervised"):
                m = types.ModuleType(pkg)
                m.__path__ = [str(sup_dir)]
                sys.modules[pkg] = m
            log_mod = types.ModuleType("tensorrt_llm.logger")
            log_mod.logger = logging.getLogger("fake_py_fe")
            sys.modules["tensorrt_llm.logger"] = log_mod

            def _load(mod_name, filename):
                spec = importlib.util.spec_from_file_location(mod_name, str((sup_dir / filename).resolve()))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod

            sys.modules["tensorrt_llm.serve"].envs = _load("tensorrt_llm.serve.envs", "../envs.py")
            proto = _load("tensorrt_llm.serve._supervised.protocol", "protocol.py")
            pyfe = _load("tensorrt_llm.serve._supervised.python_frontend", "python_frontend.py")

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()

            boot = proto.BootstrapPayload.from_dict(proto.read_json_fd(args.bootstrap_fd, close=True))
            creds = None
            if boot.credential_fd is not None:
                creds = proto.CredentialPayload.from_dict(proto.read_json_fd(boot.credential_fd, close=True))
            cfg = proto.read_json_fd(boot.frontend_config_fd, close=True)
            ch = proto.ControlChannel.from_fd(args.control_fd)

            marker_dir = Path(cfg["marker_dir"])
            (marker_dir / f"fe_boot_{{boot.lane_id}}.json").write_text(
                json.dumps({{
                    "transport": boot.engine_endpoints["transport"],
                    "has_creds": creds is not None,
                    "engine_epoch": boot.engine_epoch,
                    "session_id": boot.session_id,
                    "lane_id": boot.lane_id,
                }})
            )

            def _builder(bootstrap, credentials, frontend_config):
                app = FastAPI()

                @app.get("/health")
                async def health():
                    return JSONResponse({{"status": "ok", "lane": bootstrap.lane_id}})

                @app.get("/v1/ping")
                async def ping():
                    return JSONResponse({{"pong": True, "lane": bootstrap.lane_id}})

                @app.get("/v1/slow")
                async def slow():
                    (marker_dir / "slow_started").write_text("1")
                    release = marker_dir / "slow_release"
                    deadline = time.monotonic() + 30.0
                    while not release.exists() and time.monotonic() < deadline:
                        await asyncio.sleep(0.02)
                    if not release.exists():
                        return JSONResponse({{"done": False, "error": "timeout"}}, status_code=504)
                    return JSONResponse({{"done": True}})

                @app.get("/v1/crash")
                async def crash():
                    os._exit(13)

                class _FakeServer:
                    def __init__(self, app_):
                        self.app = app_

                class _FakeLLM:
                    def shutdown(self):
                        (marker_dir / f"fe_shutdown_{{bootstrap.lane_id}}").write_text("1")

                return _FakeServer(app), _FakeLLM()

            rc = uvloop.run(pyfe.run_frontend(boot, creds, cfg, ch, server_builder=_builder))
            raise SystemExit(rc)
            """
        )
    )
    return script


def _make_engine_cfg(
    tmp_path: Path, engine_script: Path, *, num_lanes: int, behavior: dict
) -> dict:
    ipc_dir = tmp_path / f"ipc-{secrets.token_hex(4)}"
    ipc_dir.mkdir(mode=0o700)
    epoch = secrets.token_hex(8)
    sids = [str(secrets.randbits(63)) for _ in range(num_lanes)]
    return {
        "engine_cmd": [sys.executable, str(engine_script)],
        "ipc_dir": str(ipc_dir),
        "engine_epoch": epoch,
        "session_ids": sids,
        "request_addr": f"ipc://{ipc_dir}/req-{epoch[:8]}",
        "result_addrs": [f"ipc://{ipc_dir}/r{i}-{sids[i][:8]}" for i in range(num_lanes)],
        "control_addr": f"ipc://{ipc_dir}/ctrl-{epoch[:8]}",
        "owner_shutdown_addr": f"ipc://{ipc_dir}/owner-{epoch[:8]}",
        "hmac_key_hex": secrets.token_bytes(32).hex(),
        "rpc_hmac_key_hex": secrets.token_bytes(32).hex(),
        "owner_hmac_key_hex": secrets.token_bytes(32).hex(),
        "bounded_send_timeout_ms": 5000,
        "sndhwm": 128,
        "rcvhwm": 128,
        "model_world_size": 1,
        "test_behavior": behavior,
    }


def test_proc_manager_early_http_serving_and_graceful_drain(tmp_path: Path) -> None:
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    gate_file = tmp_path / "release_engine"
    report_addr = tmp_path / "bound.addr"
    engine_script = _write_fake_engine_script(tmp_path)
    fe_script = _write_fake_python_frontend_script(tmp_path)
    eng_cfg = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=1,
        behavior={"mode": "normal", "marker_dir": str(marker_dir), "gate_file": str(gate_file)},
    )
    ipc_dir = Path(eng_cfg["ipc_dir"])

    spec = SupervisorSpec(
        instance_id="test-early-http",
        mode="local_mpi",
        frontend_kind="python",
        frontend_cmd=[sys.executable, str(fe_script)],
        num_frontends=1,
        host="127.0.0.1",
        port=0,
        report_addr=str(report_addr),
        engine_config=eng_cfg,
        frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
        drain_timeout_ms=5000,
    )
    spec_fd = write_json_fd(spec.to_dict(), label="test-spec")
    os.set_inheritable(spec_fd, True)
    sup_proc = subprocess.Popen(
        [sys.executable, _SUPERVISOR_SCRIPT, "--spec-fd", str(spec_fd)],
        pass_fds=(spec_fd,),
    )
    os.close(spec_fd)
    try:
        _wait_until(report_addr.exists, timeout=30.0)
        host_port = report_addr.read_text().strip()
        port = int(host_port.rsplit(":", 1)[1])

        # 1. While EngineController is still loading weights, HTTP MUST answer 503 STARTING.
        def _is_starting() -> bool:
            try:
                code, body = _http_get(port, "/health")
                return code == 503 and body == {"state": HTTP_STATE_STARTING}
            except OSError:
                return False

        _wait_until(_is_starting, timeout=30.0)
        code, body = _http_get(port, "/v1/ping")
        assert code == 503 and body == {"state": HTTP_STATE_STARTING}

        # 2. Release engine -> READY -> runtime_ready -> enable_serving -> 200 SERVING.
        gate_file.write_text("go")

        def _is_serving() -> bool:
            code_, body_ = _http_get(port, "/health")
            return code_ == 200 and body_.get("status") == "ok"

        _wait_until(_is_serving, timeout=30.0)
        code, body = _http_get(port, "/v1/ping")
        assert code == 200 and body["pong"] is True

        # 3. Start an in-flight slow request, then send SIGTERM to supervisor.
        slow_result: dict[str, object] = {}

        def _call_slow() -> None:
            slow_result["resp"] = _http_get(port, "/v1/slow", timeout=5.0)

        t = threading.Thread(target=_call_slow)
        t.start()
        _wait_until((marker_dir / "slow_started").exists, timeout=5.0)

        sup_proc.send_signal(signal.SIGTERM)

        # During drain, new requests receive 503 DRAINING while in-flight finishes 200.
        drain_observed = False
        for _ in range(50):
            try:
                c, b = _http_get(port, "/health", timeout=1.0)
                if c == 503 and b == {"state": HTTP_STATE_DRAINING}:
                    drain_observed = True
                    break
            except OSError:
                break
            time.sleep(0.02)

        # Deterministic two-way gate: release the in-flight slow request only after
        # observing 503 DRAINING.
        (marker_dir / "slow_release").write_text("1")
        t.join(timeout=5.0)
        assert slow_result["resp"] == (200, {"done": True})
        assert drain_observed

        rc = sup_proc.wait(timeout=30.0)
        assert rc == 0
        assert (marker_dir / "engine_shutdown_received").exists()
        assert (marker_dir / "fe_shutdown_0").exists()
        assert not ipc_dir.exists()
    finally:
        if sup_proc.poll() is None:
            sup_proc.kill()
            sup_proc.wait(timeout=5.0)


def test_proc_manager_startup_engine_failure_exposes_503_failed(tmp_path: Path) -> None:
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    gate_file = tmp_path / "fail_engine"
    report_addr = tmp_path / "bound.addr"
    engine_script = _write_fake_engine_script(tmp_path)
    fe_script = _write_fake_python_frontend_script(tmp_path)
    eng_cfg = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=1,
        behavior={
            "mode": "startup_fail",
            "marker_dir": str(marker_dir),
            "gate_file": str(gate_file),
        },
    )
    ipc_dir = Path(eng_cfg["ipc_dir"])

    spec = SupervisorSpec(
        instance_id="test-startup-fail",
        mode="local_mpi",
        frontend_kind="python",
        frontend_cmd=[sys.executable, str(fe_script)],
        num_frontends=1,
        host="127.0.0.1",
        port=0,
        report_addr=str(report_addr),
        engine_config=eng_cfg,
        frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
        failed_window_s=1.5,
    )
    pm = ProcManager(spec)
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    try:
        _wait_until(report_addr.exists, timeout=30.0)
        port = int(report_addr.read_text().strip().rsplit(":", 1)[1])

        _wait_until(
            lambda: _http_get_or_none(port, "/health") == (503, {"state": HTTP_STATE_STARTING}),
            timeout=30.0,
        )
        gate_file.write_text("fail")

        failed_body: dict = {}

        def _saw_failed() -> bool:
            try:
                c, b = _http_get(port, "/health", timeout=1.0)
            except OSError:
                return False
            if c == 503 and b.get("state") == HTTP_STATE_FAILED:
                failed_body.update(b)
                return True
            return False

        _wait_until(_saw_failed, timeout=5.0)
        assert failed_body == {
            "state": HTTP_STATE_FAILED,
            "error": {"stage": "startup", "code": "OutOfMemoryError"},
        }
        # Non-health endpoints must not leak error details.
        c_ping, b_ping = _http_get(port, "/v1/ping", timeout=1.0)
        assert c_ping == 503 and b_ping == {"state": HTTP_STATE_FAILED}

        t.join(timeout=30.0)
        assert not t.is_alive()
        assert rc_box and rc_box[0] != 0
        assert not ipc_dir.exists()
    finally:
        pm.request_stop()
        t.join(timeout=5.0)


def test_proc_manager_runtime_engine_crash_and_frontend_crash_teardown(tmp_path: Path) -> None:
    # Part A: Runtime engine crash tears down serving frontend and exits non-zero.
    m1 = tmp_path / "m1"
    m1.mkdir()
    crash_gate = tmp_path / "crash_engine"
    report1 = tmp_path / "b1.addr"
    engine_script = _write_fake_engine_script(tmp_path)
    fe_script = _write_fake_python_frontend_script(tmp_path)
    eng_cfg1 = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=1,
        behavior={
            "mode": "runtime_crash",
            "marker_dir": str(m1),
            "crash_gate": str(crash_gate),
        },
    )
    pm1 = ProcManager(
        SupervisorSpec(
            instance_id="test-eng-crash",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            report_addr=str(report1),
            engine_config=eng_cfg1,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(m1)},
        )
    )
    rc1: list[int] = []
    t1 = threading.Thread(target=lambda: rc1.append(pm1.run()))
    t1.start()
    try:
        _wait_until(report1.exists, timeout=30.0)
        port1 = int(report1.read_text().strip().rsplit(":", 1)[1])
        _wait_until(
            lambda: (_http_get_or_none(port1, "/health") or (0, {}))[0] == 200,
            timeout=30.0,
        )
        crash_gate.write_text("boom")
        t1.join(timeout=30.0)
        assert not t1.is_alive()
        assert rc1 and rc1[0] != 0
        assert (m1 / "fe_shutdown_0").exists()
        assert not Path(eng_cfg1["ipc_dir"]).exists()
    finally:
        pm1.request_stop()
        t1.join(timeout=5.0)

    # Part B: With K=2 frontends, crashing one frontend tears down sibling + engine (Q1-A).
    m2 = tmp_path / "m2"
    m2.mkdir()
    report2 = tmp_path / "b2.addr"
    eng_cfg2 = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=2,
        behavior={"mode": "normal", "marker_dir": str(m2)},
    )
    pm2 = ProcManager(
        SupervisorSpec(
            instance_id="test-fe-crash",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=2,
            host="127.0.0.1",
            port=0,
            report_addr=str(report2),
            engine_config=eng_cfg2,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(m2)},
        )
    )
    rc2: list[int] = []
    t2 = threading.Thread(target=lambda: rc2.append(pm2.run()))
    t2.start()
    try:
        _wait_until(report2.exists, timeout=30.0)
        port2 = int(report2.read_text().strip().rsplit(":", 1)[1])
        _wait_until(
            lambda: (_http_get_or_none(port2, "/health") or (0, {}))[0] == 200,
            timeout=30.0,
        )
        # Trigger crash on whichever lane accepts /v1/crash.
        with pytest.raises((OSError, http.client.HTTPException)):
            _http_get(port2, "/v1/crash", timeout=2.0)
        t2.join(timeout=30.0)
        assert not t2.is_alive()
        assert rc2 and rc2[0] != 0
        assert (m2 / "engine_shutdown_received").exists()
        assert not Path(eng_cfg2["ipc_dir"]).exists()
    finally:
        pm2.request_stop()
        t2.join(timeout=5.0)


def test_proc_manager_external_grpc_mode_and_rust_binary_launch(tmp_path: Path) -> None:
    # Mode 4 (external_grpc) with mock Rust executable verifying inherited listening FD,
    # null ZMQ fields, and full NDJSON lifecycle.
    marker_dir = tmp_path / "rust_markers"
    marker_dir.mkdir()
    report_addr = tmp_path / "rust.addr"
    mock_rust = _make_executable(
        tmp_path / "mock-rust-frontend",
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import argparse, json, select, socket, sys
            from pathlib import Path
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import (
                BootstrapPayload, ControlChannel, msg_http_listening, msg_runtime_ready,
                read_json_fd,
            )

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()

            boot = BootstrapPayload.from_dict(read_json_fd(args.bootstrap_fd, close=True))
            cfg = read_json_fd(boot.frontend_config_fd, close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            lsock = socket.socket(fileno=boot.listen_fds[0].fd)
            lsock.setblocking(False)

            Path(cfg["marker_dir"], "rust_boot.json").write_text(json.dumps({{
                "transport": boot.engine_endpoints["transport"],
                "target": boot.engine_endpoints.get("target"),
                "engine_epoch": boot.engine_epoch,
                "session_id": boot.session_id,
                "credential_fd": boot.credential_fd,
                "lane_id": boot.lane_id,
            }}))

            ch.send_raw(msg_http_listening())
            ch.send_raw(msg_runtime_ready())

            serving = False
            while True:
                r, _, _ = select.select([ch.fileno(), lsock.fileno()], [], [], 0.1)
                if ch.fileno() in r:
                    for msg in ch.read_messages():
                        if msg["type"] == "enable_serving":
                            serving = True
                        elif msg["type"] == "drain":
                            lsock.close()
                            ch.close()
                            raise SystemExit(0)
                    if ch.eof:
                        lsock.close()
                        ch.close()
                        raise SystemExit(0)
                if lsock.fileno() in r:
                    conn, _ = lsock.accept()
                    with conn:
                        conn.recv(1024)
                        status = "200 OK" if serving else "503 Service Unavailable"
                        body = b'{{"backend":"rust","serving":true}}' if serving else b'{{"state":"STARTING"}}'
                        conn.sendall(
                            f"HTTP/1.1 {{status}}\\r\\nContent-Type: application/json\\r\\n"
                            f"Content-Length: {{len(body)}}\\r\\nConnection: close\\r\\n\\r\\n".encode()
                            + body
                        )
            """
        ),
    )

    spec = SupervisorSpec(
        instance_id="test-grpc-rust",
        mode="external_grpc",
        frontend_kind="rust",
        frontend_cmd=[str(mock_rust)],
        num_frontends=1,
        host="127.0.0.1",
        port=0,
        report_addr=str(report_addr),
        grpc_target="127.0.0.1:50051",
        frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
    )
    pm = ProcManager(spec)
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    try:
        _wait_until(report_addr.exists, timeout=30.0)
        port = int(report_addr.read_text().strip().rsplit(":", 1)[1])
        _wait_until(
            lambda: (_http_get_or_none(port, "/health") or (0, {}))[0] == 200,
            timeout=30.0,
        )
        code, body = _http_get(port, "/health")
        assert code == 200 and body == {"backend": "rust", "serving": True}

        boot_info = json.loads((marker_dir / "rust_boot.json").read_text())
        assert boot_info == {
            "transport": "grpc",
            "target": "127.0.0.1:50051",
            "engine_epoch": None,
            "session_id": None,
            "credential_fd": None,
            "lane_id": 0,
        }
        pm.request_stop()
        t.join(timeout=30.0)
        assert rc_box == [0]
    finally:
        pm.request_stop()
        t.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 5. Orphan protection (control_fd EOF) for engine_main & python_frontend
# ---------------------------------------------------------------------------


def test_engine_main_self_terminates_on_control_eof_and_reports_worker_death() -> None:
    # Case 1: control_fd EOF triggers controller.shutdown() and clean exit.
    shutdown_called = threading.Event()
    started = threading.Event()

    class _FakeController:
        response_shm_token = "tok-1"

        def start(self, **_kw):
            started.set()

        def shutdown(self):
            shutdown_called.set()

    s_parent, s_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_parent = ControlChannel(s_parent)
    ch_child = ControlChannel(s_child)
    rc_box: list[int] = []
    t = threading.Thread(
        target=lambda: rc_box.append(
            engine_main.run_engine_process(
                {"engine_epoch": "ep-1"},
                ch_child,
                controller_factory=lambda _spec, _cb: (_FakeController(), {}),
            )
        )
    )
    t.start()
    _wait_until(started.is_set, timeout=5.0)
    _wait_until(
        lambda: any(m["type"] == "engine_ready" for m in ch_parent.read_messages()),
        timeout=5.0,
    )
    ch_parent.close()  # Simulate supervisor death -> EOF
    t.join(timeout=5.0)
    assert shutdown_called.is_set()
    assert rc_box == [0]

    # Case 2: runtime on_worker_death emits engine_fatal and shutdown command exits cleanly.
    s_parent2, s_child2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_parent2 = ControlChannel(s_parent2)
    ch_child2 = ControlChannel(s_child2)
    cb_holder: list = []

    class _DeathController:
        response_shm_token = None

        def start(self, **_kw):
            pass

        def shutdown(self):
            pass

    def _factory(_spec, on_death):
        cb_holder.append(on_death)
        return _DeathController(), {}

    rc_box2: list[int] = []
    t2 = threading.Thread(
        target=lambda: rc_box2.append(
            engine_main.run_engine_process(
                {"engine_epoch": "ep-2"}, ch_child2, controller_factory=_factory
            )
        )
    )
    t2.start()
    _wait_until(lambda: bool(cb_holder), timeout=5.0)
    cb_holder[0](RuntimeError("rank 0 segfault"))
    fatal_msgs: list[dict] = []

    def _got_fatal() -> bool:
        fatal_msgs.extend(ch_parent2.read_messages())
        return any(m["type"] == "engine_fatal" for m in fatal_msgs)

    _wait_until(_got_fatal, timeout=5.0)
    fatal = [m for m in fatal_msgs if m["type"] == "engine_fatal"][0]
    assert fatal["stage"] == "runtime" and "segfault" in fatal["message"]
    ch_parent2.send_raw(msg_engine_shutdown(5000))
    t2.join(timeout=5.0)
    ch_parent2.close()
    assert rc_box2 == [1]


def test_python_frontend_self_terminates_on_control_eof() -> None:
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(16)
    port = lsock.getsockname()[1]
    dup_fd = os.dup(lsock.fileno())
    s_parent, s_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_parent = ControlChannel(s_parent)
    ch_child = ControlChannel(s_child)

    boot = BootstrapPayload(
        version=PROTOCOL_VERSION,
        instance_id="eof-test",
        engine_epoch="ep-eof",
        session_id="999",
        lane_id=0,
        listen_fds=(ListenFdSpec(kind="public", fd=dup_fd),),
        engine_endpoints={
            "transport": "zmq",
            "request": "ipc:///tmp/unused-req",
            "result": "ipc:///tmp/unused-res",
            "control": "ipc:///tmp/unused-ctrl",
        },
        credential_fd=99,
        frontend_config_fd=98,
    )

    rc_box: list[int] = []
    t = threading.Thread(
        target=lambda: rc_box.append(
            asyncio.run(
                run_frontend(
                    boot,
                    None,
                    {"host": "127.0.0.1", "bound_port": port},
                    ch_child,
                )
            )
        )
    )
    t.start()
    try:
        _wait_until(
            lambda: any(m["type"] == "http_listening" for m in ch_parent.read_messages()),
            timeout=5.0,
        )
        # Close parent end -> frontend MUST exit promptly without hanging.
        ch_parent.close()
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert rc_box == [0]
    finally:
        ch_parent.close()
        lsock.close()


# ---------------------------------------------------------------------------
# 6. OpenAIServer suppress_health_sigint & CLI validation
# ---------------------------------------------------------------------------


def test_openai_server_suppress_health_sigint() -> None:
    from tensorrt_llm.serve.openai_server import OpenAIServer

    # Use a minimal stub instance to verify _signal_shutdown_once without constructing an engine.
    stub = SimpleNamespace(
        _shutdown_signal_lock=threading.Lock(),
        _shutdown_signaled=False,
        _suppress_health_sigint=True,
        generator=SimpleNamespace(),
    )
    with mock.patch("tensorrt_llm.serve.openai_server.signal.raise_signal") as mock_raise:
        fired = OpenAIServer._signal_shutdown_once(stub, "fatal engine error")
        assert fired is False
        mock_raise.assert_not_called()

    stub_legacy = SimpleNamespace(
        _shutdown_signal_lock=threading.Lock(),
        _shutdown_signaled=False,
        _suppress_health_sigint=False,
        generator=SimpleNamespace(),
    )
    with mock.patch("tensorrt_llm.serve.openai_server.signal.raise_signal") as mock_raise:
        fired = OpenAIServer._signal_shutdown_once(stub_legacy, "fatal engine error")
        assert fired is True
        mock_raise.assert_called_once_with(signal.SIGINT)


def test_validate_supervised_launch_and_build_spec(tmp_path: Path) -> None:
    rust_bin = _make_executable(tmp_path / "rust-fe")
    rust_spec = parse_frontend(f"rust:{rust_bin}")
    py_spec = parse_frontend("python")

    base_args = {
        "model": "TinyLlama/TinyLlama",
        "backend": "pytorch",
        "num_serve_frontends": 8,
        "kv_cache_config": KvCacheConfig(free_gpu_memory_fraction=0.8),
    }

    # Bare Rust normalizes default num_serve_frontends=8 -> 1 when not explicitly requested.
    n_fe, norm = validate_supervised_launch(
        rust_spec,
        llm_args=base_args,
        explicit_frontends_requested=False,
        engine_endpoint=None,
        port=8000,
        report_addr=None,
        grpc=False,
        is_visual_gen=False,
        enable_sleep_mode=False,
        enable_checkpoint_mode=False,
        server_role=None,
        disagg_cluster_config=None,
        metadata_server_cfg=None,
    )
    assert n_fe == 1 and norm["num_serve_frontends"] == 1

    # Explicit K > 1 for Rust raises click.UsageError.
    with pytest.raises(click.UsageError, match="num_serve_frontends=1"):
        validate_supervised_launch(
            rust_spec,
            llm_args={**base_args, "num_serve_frontends": 4},
            explicit_frontends_requested=True,
            engine_endpoint=None,
            port=8000,
            report_addr=None,
            grpc=False,
            is_visual_gen=False,
            enable_sleep_mode=False,
            enable_checkpoint_mode=False,
            server_role=None,
            disagg_cluster_config=None,
            metadata_server_cfg=None,
        )

    # Incompatibilities rejected clearly.
    for overrides in (
        {"grpc": True},
        {"is_visual_gen": True},
        {"enable_sleep_mode": True},
        {"enable_checkpoint_mode": True},
        {"llm_args": {**base_args, "num_postprocess_workers": 2}},
        {"llm_args": {**base_args, "orchestrator_type": "ray"}},
        {"llm_args": {**base_args, "encode_only": True}},
        {"server_role": ServerRole.CONTEXT},
    ):
        kwargs = {
            "llm_args": base_args,
            "explicit_frontends_requested": False,
            "engine_endpoint": None,
            "port": 8000,
            "report_addr": None,
            "grpc": False,
            "is_visual_gen": False,
            "enable_sleep_mode": False,
            "enable_checkpoint_mode": False,
            "server_role": None,
            "disagg_cluster_config": None,
            "metadata_server_cfg": None,
            **overrides,
        }
        with pytest.raises(click.UsageError):
            validate_supervised_launch(rust_spec, **kwargs)

    # External MPI rejected in PR 2 with clear message.
    with mock.patch(
        "tensorrt_llm.serve._supervised.launcher.external_mpi_comm_available", return_value=True
    ):
        with pytest.raises(click.UsageError, match="External MPI"):
            validate_supervised_launch(
                py_spec,
                llm_args={**base_args, "num_serve_frontends": 1},
                explicit_frontends_requested=True,
                engine_endpoint=None,
                port=8000,
                report_addr=None,
                grpc=False,
                is_visual_gen=False,
                enable_sleep_mode=False,
                enable_checkpoint_mode=False,
                server_role=None,
                disagg_cluster_config=None,
                metadata_server_cfg=None,
            )

    # build_supervisor_spec serializes Pydantic configs cleanly and never leaks owner key.
    sup_spec = build_supervisor_spec(
        py_spec,
        host="127.0.0.1",
        port=0,
        llm_args={**base_args, "num_serve_frontends": 1},
        num_frontends=1,
        report_addr=str(tmp_path / "r.addr"),
    )
    try:
        d = sup_spec.to_dict()
        assert json.loads(json.dumps(d))["mode"] == "local_mpi"
        assert "owner_hmac_key_hex" not in json.dumps(d["frontend_config"])
        assert d["engine_config"]["owner_hmac_key_hex"]
    finally:
        ipc_dir = sup_spec.engine_config["ipc_dir"]
        if os.path.isdir(ipc_dir):
            os.rmdir(ipc_dir)


def test_legacy_cli_default_does_not_import_supervised(tmp_path: Path) -> None:
    from tensorrt_llm.commands import serve as serve_cmd
    from tensorrt_llm.commands._serve_stability import get_option_stability

    param = next(p for p in serve_cmd.serve.params if p.name == "frontend")
    assert param.default == "legacy"
    assert get_option_stability(param) == "prototype"

    model_dir = tmp_path / "dummy_llama"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )

    # Run in an isolated subprocess with an invalid TLLM_SERVE_FRONTEND_BIN to
    # prove legacy CLI dispatch (not just --help) never imports _supervised or
    # parses the Rust binary env var.
    probe = textwrap.dedent(
        f"""\
        import sys
        from unittest import mock
        from click.testing import CliRunner
        from tensorrt_llm.commands import serve as serve_cmd

        runner = CliRunner()
        res_help = runner.invoke(serve_cmd.serve, ["--help"])
        assert res_help.exit_code == 0, res_help.output
        assert "--frontend" in res_help.output

        launched = []
        with mock.patch.object(serve_cmd, "launch_server", side_effect=lambda *a, **kw: launched.append(kw)):
            res_run = runner.invoke(
                serve_cmd.serve,
                [{str(model_dir)!r}, "--port", "8000", "--gpus_per_node", "1"],
            )
        assert res_run.exit_code == 0, f"output={{res_run.output!r}} exc={{res_run.exception!r}}"
        assert len(launched) == 1
        leaked = [m for m in sys.modules if m.startswith("tensorrt_llm.serve._supervised")]
        assert not leaked, f"unexpected _supervised imports: {{leaked}}"
        """
    )
    env = dict(os.environ)
    env["TLLM_SERVE_FRONTEND_BIN"] = "/nonexistent/does-not-exist-rust-fe"
    res = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


# ---------------------------------------------------------------------------
# 7. Hardening & adversarial regression tests (protocol, PGID, SHM, CLI, Uvicorn)
# ---------------------------------------------------------------------------


def test_error_frame_json_escaping_bounded_and_readonly_fd() -> None:
    from tensorrt_llm.serve._supervised.protocol import msg_engine_fatal, msg_fatal_error

    # Worst-case JSON escaping: 10 KiB of NUL / quotes / backslashes expands 2x-6x.
    for nasty in ('"' * 10_000, "\\" * 10_000, "\x00" * 10_000, "é" * 10_000):
        for frame in (
            msg_fatal_error("startup", "ERR", nasty),
            msg_engine_fatal("runtime", "ERR", nasty),
            msg_engine_state(
                ENGINE_STATE_FAILED,
                error={"stage": "startup", "code": "ERR", "message": nasty},
            ),
        ):
            assert len(frame) <= MAX_CONTROL_LINE_BYTES
            decoded = decode_control_message(frame)
            assert decoded["v"] == PROTOCOL_VERSION

    # write_json_fd(readonly=True) must reject writes on Linux.
    fd = write_json_fd({"hello": "world"}, label="ro-test", readonly=True)
    try:
        with pytest.raises(OSError):
            os.write(fd, b"mutate")
        assert read_json_fd(fd, close=False) == {"hello": "world"}
    finally:
        os.close(fd)


def test_control_channel_poisoned_on_send_timeout() -> None:
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    c1, c2 = ControlChannel(s1), ControlChannel(s2)
    try:
        # Shrink buffers so we deterministically trigger send timeout without filling RAM.
        for s in (s1, s2):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        payload = encode_control_message(
            "fatal_error", stage="runtime", code="X", message="m" * 4000
        )
        timed_out = False
        for _ in range(256):
            if not c1.send_raw(payload, timeout_s=0.02):
                timed_out = True
                break
        assert timed_out
        assert c1.poisoned is True
        assert c1.closed is True
        # Subsequent sends MUST fail immediately instead of writing a corrupt half-frame.
        assert c1.send_raw(encode_control_message("http_listening"), timeout_s=0.05) is False
    finally:
        c1.close()
        c2.close()


def test_runtime_ready_before_http_listening_rejected(tmp_path: Path) -> None:
    bad_fe = tmp_path / "bad_order_fe.py"
    bad_fe.write_text(
        textwrap.dedent(
            f"""\
            import argparse, sys, time
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import ControlChannel, msg_runtime_ready, read_json_fd

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()
            boot = read_json_fd(args.bootstrap_fd, close=True)
            read_json_fd(boot["frontend_config_fd"], close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            # Protocol violation: emit runtime_ready without http_listening first.
            ch.send_raw(msg_runtime_ready())
            time.sleep(2.0)
            """
        )
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="bad-order",
            mode="external_grpc",
            frontend_kind="rust",
            frontend_cmd=[sys.executable, str(bad_fe)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            grpc_target="127.0.0.1:50051",
            failed_window_s=0.0,
            drain_timeout_ms=500,
        )
    )
    rc = pm.run()
    assert rc != 0
    assert pm._serving_enabled is False


def test_instant_engine_crash_exposes_503_failed_because_http_starts_first(tmp_path: Path) -> None:
    marker_dir = tmp_path / "instant_fail"
    marker_dir.mkdir()
    report_addr = tmp_path / "instant.addr"
    # Engine fails immediately with NO gate file; ProcManager must already have HTTP up.
    engine_script = _write_fake_engine_script(tmp_path)
    fe_script = _write_fake_python_frontend_script(tmp_path)
    eng_cfg = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=1,
        behavior={"mode": "startup_fail", "marker_dir": str(marker_dir)},
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="instant-fail",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            report_addr=str(report_addr),
            engine_config=eng_cfg,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
            failed_window_s=1.5,
        )
    )
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    try:
        _wait_until(report_addr.exists, timeout=30.0)
        port = int(report_addr.read_text().strip().rsplit(":", 1)[1])
        saw_failed = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                c, b = _http_get(port, "/health", timeout=1.0)
                if c == 503 and b.get("state") == HTTP_STATE_FAILED:
                    saw_failed = True
                    break
            except OSError:
                pass
            time.sleep(0.05)
        assert saw_failed
        t.join(timeout=30.0)
        assert rc_box and rc_box[0] != 0
    finally:
        pm.request_stop()
        t.join(timeout=5.0)


def test_pgid_grandchild_killed_after_leader_exits(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "grandchild.pid"
    fe_script = tmp_path / "leader_with_grandchild.py"
    fe_script.write_text(
        textwrap.dedent(
            f"""\
            import argparse, os, subprocess, sys
            from pathlib import Path
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import ControlChannel, msg_http_listening, read_json_fd

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()
            boot = read_json_fd(args.bootstrap_fd, close=True)
            read_json_fd(boot["frontend_config_fd"], close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            ch.send_raw(msg_http_listening())
            # Spawn a grandchild in the same process group, then leader exits immediately!
            gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            Path({str(gc_pid_file)!r}).write_text(str(gc.pid))
            os._exit(9)
            """
        )
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="pgid-clean",
            mode="external_grpc",
            frontend_kind="rust",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            grpc_target="127.0.0.1:50051",
            failed_window_s=0.0,
            drain_timeout_ms=500,
            kill_grace_s=1.0,
        )
    )
    rc = pm.run()
    assert rc != 0
    assert gc_pid_file.exists()
    gc_pid = int(gc_pid_file.read_text().strip())

    # Wait briefly for kernel process table to reflect termination of the grandchild.
    # In containers whose PID 1 does not reap orphans, a killed grandchild remains
    # in zombie ('Z'/'X') state where os.kill(pid, 0) still succeeds; treat both
    # ESRCH and zombie state as terminated.
    def _gc_dead() -> bool:
        try:
            os.kill(gc_pid, 0)
        except ProcessLookupError:
            return True
        try:
            stat_data = Path(f"/proc/{gc_pid}/stat").read_bytes()
        except OSError:
            return False
        rparen = stat_data.rfind(b")")
        if rparen == -1:
            return False
        fields = stat_data[rparen + 2 :].split()
        return bool(fields) and fields[0] in (b"Z", b"X")

    _wait_until(_gc_dead, timeout=5.0)


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") and os.path.isdir("/proc")),
    reason="Requires Linux procfs to inspect zombie process/thread states",
)
def test_pgid_is_alive_ignores_zombie_only_group() -> None:
    """A process group with only a zombie is dead, while live threads or unreadable members stay alive."""
    from tensorrt_llm.serve._supervised.proc_manager import _pgid_is_alive

    def _stat_state(pid: int) -> bytes | None:
        try:
            stat_data = Path(f"/proc/{pid}/stat").read_bytes()
        except OSError:
            return None
        rparen = stat_data.rfind(b")")
        if rparen == -1:
            return None
        fields = stat_data[rparen + 2 :].split()
        return fields[0] if fields else None

    # 1. Zombie-only group -> False; mixed group with an unreadable live member -> True.
    # Call os.setpgid inside the child script (instead of process_group= which requires
    # Python 3.11+ or preexec_fn which can deadlock in multi-threaded processes).
    proc = subprocess.Popen([sys.executable, "-c", "import os; os.setpgid(0, 0)"])
    live: subprocess.Popen[bytes] | None = None
    try:
        _wait_until(
            lambda: _stat_state(proc.pid) in (b"Z", b"X") and os.getpgid(proc.pid) == proc.pid,
            timeout=5.0,
        )
        os.killpg(proc.pid, 0)
        assert not _pgid_is_alive(proc.pid)

        live = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import os, time; os.setpgid(0, {proc.pid}); time.sleep(30)",
            ]
        )
        _wait_until(lambda: os.getpgid(live.pid) == proc.pid, timeout=5.0)
        assert _pgid_is_alive(proc.pid)

        real_open = open

        def _deny_live_stat(path, *args, **kwargs):
            if path == f"/proc/{live.pid}/stat":
                raise PermissionError("simulated unreadable /proc/<pid>/stat")
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=_deny_live_stat):
            assert _pgid_is_alive(proc.pid)
    finally:
        if live is not None:
            live.kill()
            live.wait(timeout=5.0)
        proc.wait(timeout=5.0)

    # 2. Main thread exited via pthread_exit() (main stat='Z') while worker thread is alive -> True,
    # including across a worker-thread handoff during /proc/<pid>/task scanning.
    threaded = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """\
                import ctypes, sys, threading, time
                def _handoff():
                    sys.stdin.read(1)
                    threading.Thread(target=time.sleep, args=(30,)).start()
                threading.Thread(target=_handoff).start()
                ctypes.CDLL(None).pthread_exit(None)
                """
            ),
        ],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        _wait_until(lambda: _stat_state(threaded.pid) == b"Z", timeout=5.0)
        assert _pgid_is_alive(threaded.pid)

        task_dir = f"/proc/{threaded.pid}/task"
        real_listdir = os.listdir
        triggered = False

        def _handoff_listdir(path):
            nonlocal triggered
            entries = real_listdir(path)
            if path == task_dir and not triggered:
                triggered = True
                assert threaded.stdin is not None
                threaded.stdin.write(b"x")
                threaded.stdin.flush()
                orig = set(entries)
                _wait_until(
                    lambda: len(real_listdir(task_dir)) == 2
                    and bool(set(real_listdir(task_dir)) - orig),
                    timeout=5.0,
                )
            return entries

        with mock.patch("os.listdir", side_effect=_handoff_listdir):
            assert _pgid_is_alive(threaded.pid)
        assert triggered
        assert _pgid_is_alive(threaded.pid)
    finally:
        threaded.kill()
        threaded.wait(timeout=5.0)

    # 3. Consecutive fork handoffs during /proc scanning never produce a false-dead verdict.
    import io

    snapshots = iter([["10", "11"], ["10", "12"], ["10", "13"]])

    def _handoff_proc_listdir(path: str) -> list[str]:
        return next(snapshots) if path == "/proc" else ["10"]

    def _handoff_proc_open(path: str, *args, **kwargs):
        if path in ("/proc/11/stat", "/proc/12/stat", "/proc/13/stat"):
            raise FileNotFoundError(path)
        return io.BytesIO(b"10 (leader) Z 1 10 10")

    with (
        mock.patch("os.listdir", side_effect=_handoff_proc_listdir),
        mock.patch("builtins.open", side_effect=_handoff_proc_open),
        mock.patch("os.killpg"),
    ):
        assert _pgid_is_alive(10)

    # 4. Non-leader execve() collapses /proc/<pid>/task from {10, 11} to {10} -> True
    # even if the exec'd leader already called pthread_exit() (stat='Z') after spawning a worker.
    exec_task_snapshots = iter([["10", "11"], ["10"]])

    def _execve_listdir(path: str) -> list[str]:
        if path == "/proc":
            return ["10"]
        if path == "/proc/10/task":
            return next(exec_task_snapshots)
        raise AssertionError(f"unexpected listdir path: {path}")

    def _execve_open(path: str, *args, **kwargs):
        if path in ("/proc/10/stat", "/proc/10/task/10/stat"):
            return io.BytesIO(b"10 (leader) Z 1 10 10")
        if path == "/proc/10/task/11/stat":
            raise FileNotFoundError(path)
        raise AssertionError(f"unexpected open path: {path}")

    with (
        mock.patch("os.listdir", side_effect=_execve_listdir),
        mock.patch("builtins.open", side_effect=_execve_open),
        mock.patch("os.killpg"),
    ):
        assert _pgid_is_alive(10)

    # 5. Single-TID task snapshot {10} -> {10} where leader stat transitions Z -> S -> True.
    single_stat_reads = 0

    def _single_listdir(path: str) -> list[str]:
        return ["10"]

    def _single_open(path: str, *args, **kwargs):
        nonlocal single_stat_reads
        if path == "/proc/10/stat":
            single_stat_reads += 1
            if single_stat_reads == 1:
                return io.BytesIO(b"10 (leader) Z 1 10 10")
            return io.BytesIO(b"10 (execd) S 1 10 10")
        if path == "/proc/10/task/10/stat":
            return io.BytesIO(b"10 (leader) Z 1 10 10")
        raise AssertionError(f"unexpected open path: {path}")

    with (
        mock.patch("os.listdir", side_effect=_single_listdir),
        mock.patch("builtins.open", side_effect=_single_open),
        mock.patch("os.killpg"),
    ):
        assert _pgid_is_alive(10)
    assert single_stat_reads == 2


def test_engine_epoch_mismatch_and_shm_token_sweep(tmp_path: Path) -> None:
    # 1. Verify _sweep_shm_token deletes BOTH trtllm_se_ and trtllm_se_out_
    # regular files, preserves unrelated segments, and refuses symlinks.
    from tensorrt_llm.serve._supervised.proc_manager import _sweep_shm_token

    if os.path.isdir("/dev/shm"):
        tok = secrets.token_hex(6)
        mine_req = Path(f"/dev/shm/trtllm_se_{tok}_reqseg")
        mine_out = Path(f"/dev/shm/trtllm_se_out_{tok}_respseg")
        target = tmp_path / "symlink_target"
        target.write_bytes(b"keep")
        mine_link = Path(f"/dev/shm/trtllm_se_out_{tok}_link")
        other = Path(f"/dev/shm/trtllm_se_other{tok}_keep")
        mine_req.write_bytes(b"123")
        mine_out.write_bytes(b"789")
        mine_link.symlink_to(target)
        other.write_bytes(b"456")
        try:
            removed = _sweep_shm_token(tok)
            assert removed == 2
            assert not mine_req.exists()
            assert not mine_out.exists()
            assert mine_link.is_symlink() and target.exists()
            assert other.exists()
        finally:
            other.unlink(missing_ok=True)
            mine_req.unlink(missing_ok=True)
            mine_out.unlink(missing_ok=True)
            mine_link.unlink(missing_ok=True)

    # 2. Verify mismatched engine_epoch triggers startup failure.
    bad_eng = tmp_path / "wrong_epoch_eng.py"
    bad_eng.write_text(
        textwrap.dedent(
            f"""\
            import argparse, sys, time
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import ControlChannel, msg_engine_ready, read_json_fd

            p = argparse.ArgumentParser()
            p.add_argument("--engine-spec-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()
            read_json_fd(args.engine_spec_fd, close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            ch.send_raw(msg_engine_ready("wrong-epoch-999"))
            time.sleep(2.0)
            """
        )
    )
    fe_script = _write_fake_python_frontend_script(tmp_path)
    marker_dir = tmp_path / "ep_markers"
    marker_dir.mkdir()
    eng_cfg = _make_engine_cfg(
        tmp_path, bad_eng, num_lanes=1, behavior={"marker_dir": str(marker_dir)}
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="bad-epoch",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            engine_config=eng_cfg,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
            failed_window_s=0.0,
            drain_timeout_ms=500,
        )
    )
    assert pm.run() != 0


def test_teardown_nonzero_child_returns_nonzero(tmp_path: Path) -> None:
    fe_script = tmp_path / "nonzero_on_drain.py"
    fe_script.write_text(
        textwrap.dedent(
            f"""\
            import argparse, select, sys
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import (
                ControlChannel, msg_http_listening, msg_runtime_ready, read_json_fd,
            )

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()
            boot = read_json_fd(args.bootstrap_fd, close=True)
            read_json_fd(boot["frontend_config_fd"], close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            ch.send_raw(msg_http_listening())
            ch.send_raw(msg_runtime_ready())
            while True:
                r, _, _ = select.select([ch.fileno()], [], [], 0.1)
                if r:
                    for msg in ch.read_messages():
                        if msg.get("type") == "drain":
                            ch.close()
                            raise SystemExit(7)
                    if ch.eof:
                        raise SystemExit(7)
            """
        )
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="teardown-rc",
            mode="external_grpc",
            frontend_kind="rust",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            grpc_target="127.0.0.1:50051",
            drain_timeout_ms=2000,
        )
    )
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    try:
        _wait_until(lambda: pm.phase == "SERVING", timeout=30.0)
        pm.request_stop()
        t.join(timeout=30.0)
        assert rc_box == [1]
    finally:
        pm.request_stop()
        t.join(timeout=5.0)


def test_multi_frontend_python_wires_launcher_uds_prom_dir_and_sanitized_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "3")
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS", "1")

    marker_dir = tmp_path / "mf_env"
    marker_dir.mkdir()
    probe_fe = tmp_path / "probe_mf_fe.py"
    probe_fe.write_text(
        textwrap.dedent(
            f"""\
            import argparse, json, os, select, sys
            from pathlib import Path
            sys.path.insert(0, {_SUPERVISED_DIR!r})
            from protocol import (
                BootstrapPayload, ControlChannel, msg_http_listening, msg_runtime_ready, read_json_fd,
            )

            p = argparse.ArgumentParser()
            p.add_argument("--bootstrap-fd", type=int, required=True)
            p.add_argument("--control-fd", type=int, required=True)
            args = p.parse_args()
            boot = BootstrapPayload.from_dict(read_json_fd(args.bootstrap_fd, close=True))
            if boot.credential_fd is not None:
                read_json_fd(boot.credential_fd, close=True)
            cfg = read_json_fd(boot.frontend_config_fd, close=True)
            ch = ControlChannel.from_fd(args.control_fd)
            Path(cfg["marker_dir"], f"lane_{{boot.lane_id}}.json").write_text(json.dumps({{
                "listen_kinds": [s.kind for s in boot.listen_fds],
                "prom_dir": os.environ.get("PROMETHEUS_MULTIPROC_DIR"),
                "ompi_leaked": "OMPI_COMM_WORLD_RANK" in os.environ,
                "slurm_leaked": "SLURM_PROCID" in os.environ,
                "spawn_proxy_leaked": "TLLM_SPAWN_PROXY_PROCESS" in os.environ,
                "launcher_uds": cfg.get("python_compat", {{}}).get("multi_frontend_launcher_uds"),
            }}))
            ch.send_raw(msg_http_listening())
            ch.send_raw(msg_runtime_ready())
            while True:
                r, _, _ = select.select([ch.fileno()], [], [], 0.1)
                if r:
                    for msg in ch.read_messages():
                        if msg.get("type") == "drain":
                            ch.close()
                            raise SystemExit(0)
                    if ch.eof:
                        raise SystemExit(0)
            """
        )
    )
    engine_script = _write_fake_engine_script(tmp_path)
    eng_cfg = _make_engine_cfg(
        tmp_path,
        engine_script,
        num_lanes=2,
        behavior={"mode": "normal", "marker_dir": str(marker_dir)},
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="mf-wiring",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(probe_fe)],
            num_frontends=2,
            host="127.0.0.1",
            port=0,
            engine_config=eng_cfg,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
            drain_timeout_ms=2000,
        )
    )
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    try:
        _wait_until(lambda: pm.phase == "SERVING", timeout=30.0)
        lane0 = json.loads((marker_dir / "lane_0.json").read_text())
        lane1 = json.loads((marker_dir / "lane_1.json").read_text())
        assert "launcher_uds" in lane0["listen_kinds"]
        assert "launcher_uds" not in lane1["listen_kinds"]
        assert lane0["prom_dir"] and lane0["prom_dir"] == lane1["prom_dir"]
        assert lane0["launcher_uds"] and lane0["launcher_uds"] == lane1["launcher_uds"]
        assert (
            not lane0["ompi_leaked"]
            and not lane0["slurm_leaked"]
            and not lane0["spawn_proxy_leaked"]
        )
        pm.request_stop()
        t.join(timeout=30.0)
        assert rc_box == [0]
    finally:
        pm.request_stop()
        t.join(timeout=5.0)


def test_engine_main_local_node_mpi_session_and_teardown_failure() -> None:
    # _LocalNodeMpiSession executes single-node Hub download tasks locally.
    sess = engine_main._LocalNodeMpiSession()
    assert sess.submit_sync(lambda a, b=2: a + b, 3, b=4) == [7]

    # Controller with non-None `.failure` after shutdown must cause exit code 1.
    class _TeardownFailController:
        response_shm_token = None
        failure = RuntimeError("worker rank 1 required SIGKILL")

        def start(self, **_kw):
            pass

        def shutdown(self):
            pass

    s_parent, s_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_parent, ch_child = ControlChannel(s_parent), ControlChannel(s_child)
    rc_box: list[int] = []
    t = threading.Thread(
        target=lambda: rc_box.append(
            engine_main.run_engine_process(
                {"engine_epoch": "ep-fail"},
                ch_child,
                controller_factory=lambda _spec, _cb: (_TeardownFailController(), {}),
            )
        )
    )
    t.start()
    _wait_until(
        lambda: any(m["type"] == "engine_ready" for m in ch_parent.read_messages()),
        timeout=5.0,
    )
    ch_parent.send_raw(msg_engine_shutdown(1000))
    t.join(timeout=5.0)
    ch_parent.close()
    assert rc_box == [1]


def test_uvicorn_no_signal_capture_preserves_handlers() -> None:
    import uvicorn

    from tensorrt_llm.serve._supervised.python_frontend import _NoSignalUvicornServer

    sentinel = lambda _s, _f: None  # noqa: E731
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, sentinel)
    try:
        srv = _NoSignalUvicornServer(uvicorn.Config(SupervisedHttpShell()))
        with srv.capture_signals():
            assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGTERM, prev_term)


def test_validate_supervised_launch_rejects_disagg_rust_hooks_mpi_and_bad_ports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rust_bin = _make_executable(tmp_path / "rust-fe-v2")
    rust_spec = parse_frontend(f"rust:{rust_bin}")
    py_spec = parse_frontend("python")
    base_args = {
        "model": "TinyLlama/TinyLlama",
        "backend": "pytorch",
        "num_serve_frontends": 1,
    }
    common = dict(
        llm_args=base_args,
        explicit_frontends_requested=False,
        engine_endpoint=None,
        port=8000,
        report_addr=None,
        grpc=False,
        is_visual_gen=False,
        enable_sleep_mode=False,
        enable_checkpoint_mode=False,
        server_role=None,
        disagg_cluster_config=None,
        metadata_server_cfg=None,
    )

    # Rust backend rejects Python-only hooks (middleware, custom_tokenizer, etc.).
    for bad_kw in (
        {"middleware": ("my_mod:AuthMiddleware",)},
        {"custom_tokenizer": "my_tok"},
        {"post_processor_hook": "my_hook"},
        {"custom_module_dirs": ("/tmp/custom",)},
        {"internal_disagg_auth_key": "secret"},
    ):
        with pytest.raises(click.UsageError):
            validate_supervised_launch(rust_spec, **{**common, **bad_kw})

    # Disagg auth key & YAML sleep_config rejected on Python backend too.
    with pytest.raises(click.UsageError):
        validate_supervised_launch(py_spec, **{**common, "internal_disagg_auth_key": "secret"})
    with pytest.raises(click.UsageError):
        validate_supervised_launch(
            py_spec,
            **{**common, "llm_args": {**base_args, "sleep_config": {"enable_sleep": True}}},
        )

    # TLLM_SPAWN_PROXY_PROCESS=1 and TLLM_DISABLE_MPI=1 rejected in local mode.
    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS", "1")
    with pytest.raises(click.UsageError, match="TLLM_SPAWN_PROXY_PROCESS"):
        validate_supervised_launch(py_spec, **common)
    monkeypatch.delenv("TLLM_SPAWN_PROXY_PROCESS")

    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    with pytest.raises(click.UsageError, match="TLLM_DISABLE_MPI"):
        validate_supervised_launch(py_spec, **common)
    monkeypatch.delenv("TLLM_DISABLE_MPI")

    # Bad ports and affinity stride overflow rejected cleanly.
    with pytest.raises(click.BadParameter):
        validate_supervised_launch(py_spec, **{**common, "port": 70000})
    with pytest.raises(click.BadParameter):
        validate_supervised_launch(
            py_spec,
            **{
                **common,
                "port": 65000,
                "llm_args": {
                    **base_args,
                    "num_serve_frontends": 4,
                    "serve_frontend_affinity_port_stride": 200,
                },
            },
        )

    # Merged YAML/--set Rust-unsupported hooks, TRTLLM_DISAGG_ROLE, Mode 4 proxy,
    # and forbidden env_overrides are all rejected.
    for merged_bad in (
        {"custom_tokenizer": "pkg.mod:Tok"},
        {"post_processor_hook": "pkg.mod:hook"},
    ):
        with pytest.raises(click.UsageError):
            validate_supervised_launch(
                rust_spec,
                **{**common, "llm_args": {**base_args, **merged_bad}},
            )

    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    with pytest.raises(click.UsageError):
        validate_supervised_launch(py_spec, **common)
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE")

    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS", "1")
    with pytest.raises(click.UsageError):
        validate_supervised_launch(py_spec, **{**common, "engine_endpoint": "127.0.0.1:50051"})
    monkeypatch.delenv("TLLM_SPAWN_PROXY_PROCESS")

    with pytest.raises(click.UsageError):
        validate_supervised_launch(
            py_spec,
            **{
                **common,
                "llm_args": {
                    **base_args,
                    "env_overrides": {"TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY": "deadbeef"},
                },
            },
        )

    # Sanitized child envs strip MPI launcher IPC credentials for BOTH engine & frontend.
    from tensorrt_llm.serve._supervised.proc_manager import (
        _sanitize_engine_env,
        _sanitize_frontend_env,
    )

    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY", "secret")
    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR", "ipc:///tmp/x")
    assert "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY" not in _sanitize_frontend_env()
    assert "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR" not in _sanitize_frontend_env()
    assert "TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY" not in _sanitize_engine_env()
    assert "TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR" not in _sanitize_engine_env()

    # Rust frontend_config preserves model_source, reasoning_parser, and multimodal_server_config.
    from tensorrt_llm.inputs.multimodal import MultimodalServerConfig

    spec = build_supervisor_spec(
        rust_spec,
        host="127.0.0.1",
        port=8000,
        llm_args={
            **base_args,
            "tokenizer": "/tok/dir",
            "trust_remote_code": True,
            "reasoning_parser": "deepseek_r1",
            "serve_frontend_affinity_port_stride": 100,
        },
        num_frontends=1,
        engine_endpoint="127.0.0.1:50051",
        served_model_name="my-alias",
        multimodal_server_config=MultimodalServerConfig(media_io_kwargs={"video": {"fps": 2}}),
    )
    assert spec.affinity_port_stride == 100
    assert spec.frontend_config["model_source"] == "TinyLlama/TinyLlama"
    assert spec.frontend_config["served_model_name"] == "my-alias"
    assert spec.frontend_config["tokenizer_source"] == "/tok/dir"
    assert spec.frontend_config["trust_remote_code"] is True
    assert spec.frontend_config["reasoning_parser"] == "deepseek_r1"
    assert spec.frontend_config["multimodal_server_config"]["media_io_kwargs"] == {
        "video": {"fps": 2}
    }


def test_real_engine_controller_and_python_frontend_attach_contracts(tmp_path: Path) -> None:
    """Verify real PR-1 EngineController, worker_main signature, and OpenAIServer contracts."""
    import inspect

    from tensorrt_llm.executor.utils import supervised_request_shm_token
    from tensorrt_llm.executor.worker import worker_main
    from tensorrt_llm.llmapi.engine_client.engine_controller import EngineController
    from tensorrt_llm.serve._supervised.python_frontend import _build_default_server
    from tensorrt_llm.serve.multi_frontend import MultiFrontendServing
    from tensorrt_llm.serve.openai_server import OpenAIServer

    py_spec = parse_frontend("python")
    sup_spec = build_supervisor_spec(
        py_spec,
        host="127.0.0.1",
        port=8000,
        llm_args={
            "model": "TinyLlama/TinyLlama",
            "backend": "pytorch",
            "num_serve_frontends": 2,
        },
        num_frontends=2,
    )
    assert sup_spec.engine_config is not None
    assert sup_spec.engine_config["request_shm_token"] == supervised_request_shm_token(
        sup_spec.engine_config["engine_epoch"]
    )
    ipc_dir = sup_spec.engine_config["ipc_dir"]
    try:
        # 1. _default_controller_factory constructs a REAL EngineController with valid
        # SupervisedEngineConfig AND worker_kwargs bind cleanly to real worker_main().
        fake_llm_args = SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=1, is_multi_gpu=False),
            kv_connector_config=None,
        )
        sample_worker_kwargs = {
            "llm_args": fake_llm_args,
            "hf_model_dir": tmp_path,
            "is_llm_executor": True,
            "log_level": "info",
        }
        # Bind against the REAL PR-1 worker_main signature (catches unexpected kwargs like engine_dir).
        sig = inspect.signature(worker_main)
        sig.bind(
            worker_queues="dummy",
            **sample_worker_kwargs,
        )
        # Also verify the real _prepare_worker_kwargs return keys (with lightweight mocks).
        with (
            mock.patch("tensorrt_llm.llmapi.llm_args.TorchLlmArgs", return_value=fake_llm_args),
            mock.patch("tensorrt_llm.executor.startup_checks.check_visible_gpus"),
            mock.patch(
                "tensorrt_llm.executor.startup_checks.check_quantization_compute_capability"
            ),
            mock.patch(
                "tensorrt_llm.llmapi.llm_utils.CachedModelLoader",
                return_value=lambda: None,
            ),
            mock.patch(
                "tensorrt_llm._torch.pyexecutor.connectors.registry.uses_connector",
                return_value=False,
            ),
        ):
            real_kw = engine_main._prepare_worker_kwargs(sup_spec.engine_config)
        sig.bind(worker_queues="dummy", **real_kw)
        assert "engine_dir" not in real_kw

        with mock.patch.object(
            engine_main,
            "_prepare_worker_kwargs",
            return_value=sample_worker_kwargs,
        ):
            ctrl, worker_kw = engine_main._default_controller_factory(
                sup_spec.engine_config, lambda _e: None
            )
        assert isinstance(ctrl, EngineController)
        assert ctrl.config.engine_epoch == sup_spec.engine_config["engine_epoch"]
        assert len(ctrl.config.result_addrs) == 2
        assert worker_kw["llm_args"] is fake_llm_args

        # 2. _build_default_server ZMQ attach_info matches GenerationExecutorFrontendProxy's exact schema.
        eng = sup_spec.engine_config
        boot = BootstrapPayload(
            version=PROTOCOL_VERSION,
            instance_id=sup_spec.instance_id,
            engine_epoch=eng["engine_epoch"],
            session_id=eng["session_ids"][1],
            lane_id=1,
            listen_fds=(ListenFdSpec(kind="public", fd=5),),
            engine_endpoints={
                "transport": "zmq",
                "request": eng["request_addr"],
                "result": eng["result_addrs"][1],
                "control": eng["control_addr"],
                "dead_marker_path": eng["dead_marker_path"],
                "bounded_send_timeout_ms": 5000,
                "sndhwm": 1024,
                "rcvhwm": 1024,
            },
            credential_fd=6,
            frontend_config_fd=7,
        )
        creds = CredentialPayload(
            hmac_key_hex=eng["hmac_key_hex"],
            rpc_hmac_key_hex=eng["rpc_hmac_key_hex"],
        )
        fe_cfg = dict(sup_spec.frontend_config or {})
        fe_cfg["bound_port"] = 8000
        fe_cfg["python_compat"] = {
            **fe_cfg["python_compat"],
            "multi_frontend_launcher_uds": os.path.join(ipc_dir, "launcher.sock"),
            "multi_frontend_num_frontends": 2,
        }
        captured: dict = {}

        def _fake_llm(*, model, **kw):
            captured["model"] = model
            captured["llm_kw"] = kw
            return SimpleNamespace(args=SimpleNamespace(serve_graceful_shutdown_timeout_s=10.0))

        def _fake_openai(**kw):
            captured["server_kw"] = kw
            return SimpleNamespace(app=object())

        with (
            mock.patch("tensorrt_llm.llmapi.LLM", side_effect=_fake_llm),
            mock.patch("tensorrt_llm.serve.openai_server.OpenAIServer", side_effect=_fake_openai),
        ):
            _build_default_server(boot, creds, fe_cfg)

        attach = captured["llm_kw"]["_supervised_attach_info"]
        assert attach["mode"] == "supervised"
        assert attach["lane_id"] == 1
        assert len(attach["result_addrs"]) == 2
        assert attach["result_addrs"][1] == eng["result_addrs"][1]
        assert isinstance(attach["hmac_key"], str) and bytes.fromhex(attach["hmac_key"])
        assert isinstance(attach["rpc_hmac_key"], str) and bytes.fromhex(attach["rpc_hmac_key"])
        assert captured["server_kw"]["suppress_health_sigint"] is True
        assert captured["server_kw"]["multi_frontend_serving"].is_launcher is False
        assert captured["server_kw"]["multi_frontend_serving"].num_frontends == 2

        # 3. REAL OpenAIServer construction for lane 1 (is_attached, launcher_pid=None)
        # must succeed when suppress_health_sigint=True (supervised mode) and fail when False.
        from test_common.serve.app_factory import isolated_serve_env
        from test_common.serve.fakes import FakeLLM, FakeLlmArgs

        mf_attached = MultiFrontendServing(
            launcher_uds=os.path.join(ipc_dir, "launcher.sock"),
            is_launcher=False,
            launcher_pid=None,
            frontend_id=1,
            num_frontends=2,
        )
        with isolated_serve_env(tmp_path) as env:
            fake_args = FakeLlmArgs(model="TinyLlama/TinyLlama")
            fake_gen = FakeLLM(args=fake_args)
            with pytest.raises(ValueError, match="launcher_pid is required"):
                OpenAIServer(
                    generator=fake_gen,
                    model="TinyLlama/TinyLlama",
                    tool_parser=None,
                    server_role=None,
                    metadata_server_cfg=None,
                    multi_frontend_serving=mf_attached,
                    suppress_health_sigint=False,
                )
            srv_lane1 = OpenAIServer(
                generator=fake_gen,
                model="TinyLlama/TinyLlama",
                tool_parser=None,
                server_role=None,
                metadata_server_cfg=None,
                multi_frontend_serving=mf_attached,
                suppress_health_sigint=True,
            )
            env._servers.append(srv_lane1)
            assert srv_lane1._launcher_forwarder is not None
            assert srv_lane1._launcher_watchdog is None

            # Enter REAL FastAPI lifespan on supervised lane 1 and verify it runs
            # follow_clock_offset without starting a competing iteration stats
            # collector or legacy launcher PID watchdog.
            async def _check_lane1_lifespan() -> None:
                async with srv_lane1.app.router.lifespan_context(srv_lane1.app):
                    assert srv_lane1._clock_offset_task is not None
                    assert srv_lane1._launcher_watchdog_task is None
                    assert srv_lane1._iteration_stats_collector_task is None

            asyncio.run(_check_lane1_lifespan())
    finally:
        if os.path.isdir(ipc_dir):
            os.rmdir(ipc_dir)


def test_engine_main_waits_for_slow_teardown_and_surfaces_late_failure() -> None:
    """Watcher-initiated slow teardown (>0.4s) must NOT be truncated before failure surfaces."""
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    parent_ch = ControlChannel(parent_sock)
    child_ch = ControlChannel(child_sock)
    teardown_finished = threading.Event()

    class _SlowFailController:
        response_shm_token = "tok123"
        failure: BaseException | None = None

        def start(self, **_kw) -> None:
            return

        def shutdown(self) -> None:
            time.sleep(0.4)
            self.failure = RuntimeError("late teardown failure")
            teardown_finished.set()

    spec = {"engine_epoch": "ep-slow-teardown", "shutdown_timeout_s": 10.0}
    rc_box: list[int] = []
    observed_wait_timeouts: list[float | None] = []
    orig_event_cls = engine_main.threading.Event

    class _TrackingEvent(orig_event_cls):
        def wait(self, timeout: float | None = None) -> bool:
            if timeout is not None and timeout >= 10.0:
                observed_wait_timeouts.append(timeout)
            return super().wait(timeout=timeout)

    def _run() -> None:
        with mock.patch.object(engine_main.threading, "Event", _TrackingEvent):
            rc_box.append(
                engine_main.run_engine_process(
                    spec,
                    child_ch,
                    controller_factory=lambda _s, _cb: (_SlowFailController(), {}),
                )
            )

    t = threading.Thread(target=_run)
    t.start()
    try:
        # Wait for engine_ready, then trigger watcher shutdown.
        ready_seen = False
        deadline = time.monotonic() + 5.0
        while not ready_seen and time.monotonic() < deadline:
            r, _, _ = select.select([parent_ch.fileno()], [], [], 0.1)
            if r:
                for m in parent_ch.read_messages():
                    if m.get("type") == "engine_ready":
                        ready_seen = True
        assert ready_seen
        parent_ch.send_raw(msg_engine_shutdown(timeout_ms=10000))
        t.join(timeout=5.0)
        assert not t.is_alive()
        assert teardown_finished.is_set()
        assert rc_box == [1]
        # Verify shutdown_done.wait used the full EngineController teardown budget
        # (shutdown_timeout_s + 15.0 = 25.0s), not a hardcoded 5s cap.
        assert any(to is not None and to >= 25.0 for to in observed_wait_timeouts), (
            f"Expected >=25.0s teardown wait budget, got {observed_wait_timeouts}"
        )
    finally:
        parent_ch.close()
        t.join(timeout=5.0)


def test_control_channel_32_plus_1_buffered_frames_not_stranded() -> None:
    """When >32 NDJSON frames arrive in one recv(), buffered remainder is still drained."""
    from tensorrt_llm.serve._supervised.protocol import msg_fatal_error, msg_http_listening

    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ch_a = ControlChannel(a)
    ch_b = ControlChannel(b)
    try:
        payload = msg_http_listening() * 32 + msg_fatal_error("runtime", "OOM", "boom")
        b.sendall(payload)
        batch1 = ch_a.read_messages()
        assert len(batch1) == 32
        assert ch_a.has_buffered_message is True
        # No more kernel socket bytes are readable, yet the 33rd frame MUST be drained.
        r, _, _ = select.select([ch_a.fileno()], [], [], 0.0)
        assert r == []
        batch2 = ch_a.read_messages()
        assert len(batch2) == 1
        assert batch2[0]["type"] == "fatal_error"
        assert batch2[0]["code"] == "OOM"
        assert ch_a.has_buffered_message is False
    finally:
        ch_a.close()
        ch_b.close()


def test_python_frontend_grpc_transient_unhealthy_does_not_fatal() -> None:
    """Mode 4 transient gRPC check_health()==False must NOT fatal; local ZMQ fatal DOES."""
    from tensorrt_llm.serve._supervised.python_frontend import _check_executor_healthy

    # Transient gRPC reconnect: check_health() is False, no _fatal_error / engine_lost.
    grpc_reconnecting = SimpleNamespace(
        _executor=SimpleNamespace(check_health=lambda: False, _fatal_error=None)
    )
    ok_startup, err_startup = _check_executor_healthy(grpc_reconnecting, fatal_only=False)
    assert ok_startup is False and err_startup is not None
    ok_running, err_running = _check_executor_healthy(grpc_reconnecting, fatal_only=True)
    assert ok_running is True and err_running is None

    # Local ZMQ bounded-send fatal error IS surfaced even in fatal_only=True.
    zmq_fatal = SimpleNamespace(
        _executor=SimpleNamespace(_fatal_error=RuntimeError("bounded send timeout"))
    )
    ok_zmq, err_zmq = _check_executor_healthy(zmq_fatal, fatal_only=True)
    assert ok_zmq is False and isinstance(err_zmq, RuntimeError)


def test_python_frontend_eof_arms_watchdog_for_blocked_builder() -> None:
    """Blocked builder thread during control_fd EOF must arm the EOF watchdog."""
    import uvloop

    from tensorrt_llm.serve._supervised import python_frontend as pyfe

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pub_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    pub_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    pub_sock.bind(("127.0.0.1", 0))
    pub_sock.listen(8)

    builder_entered = threading.Event()
    builder_release = threading.Event()
    watchdog_armed: list[float] = []

    def _blocking_builder(_boot, _creds, _cfg):
        builder_entered.set()
        builder_release.wait(timeout=5.0)
        return SimpleNamespace(app=object()), SimpleNamespace(shutdown=lambda: None)

    boot = BootstrapPayload(
        version=PROTOCOL_VERSION,
        instance_id="eof-blocked",
        engine_epoch="ep",
        session_id="sid",
        lane_id=0,
        listen_fds=(ListenFdSpec(kind="public", fd=os.dup(pub_sock.fileno())),),
        engine_endpoints={"transport": "grpc", "target": "127.0.0.1:50051"},
        credential_fd=None,
        frontend_config_fd=0,
    )

    class _FakeTimer:
        def __init__(self, delay, fn, args=()):
            self.delay = delay
            self.daemon = False

        def start(self):
            watchdog_armed.append(self.delay)

        def cancel(self):
            pass

    async def _driver() -> int:
        ch = ControlChannel(child_sock)
        task = asyncio.create_task(
            pyfe.run_frontend(
                boot,
                None,
                {"host": "127.0.0.1", "bound_port": pub_sock.getsockname()[1]},
                ch,
                server_builder=_blocking_builder,
            )
        )
        # Wait until http_listening is emitted, then wait for builder entry, then close parent_sock (EOF).
        p_ch = ControlChannel(parent_sock)
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if builder_entered.is_set():
                    break
                await asyncio.sleep(0.02)
            assert builder_entered.is_set()
            p_ch.close()
            rc = await asyncio.wait_for(task, timeout=5.0)
            return rc
        finally:
            builder_release.set()
            p_ch.close()

    try:
        with mock.patch.object(pyfe.threading, "Timer", _FakeTimer):
            uvloop.run(_driver())
        # Watchdog MUST have been armed on EOF AND re-armed after finally because builder was still active.
        assert len(watchdog_armed) >= 2
        assert watchdog_armed[-1] == 0.5
    finally:
        builder_release.set()
        pub_sock.close()


def test_python_frontend_eof_watchdog_covers_blocked_orphan_shutdown() -> None:
    """If builder returns after EOF and orphan_llm.shutdown() blocks, watchdog MUST stay armed."""
    import uvloop

    from tensorrt_llm.serve._supervised import python_frontend as pyfe

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pub_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    pub_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    pub_sock.bind(("127.0.0.1", 0))
    pub_sock.listen(8)

    builder_entered = threading.Event()
    eof_sent = threading.Event()
    shutdown_entered = threading.Event()
    shutdown_release = threading.Event()
    watchdog_armed: list[float] = []
    watchdog_cancelled: list[bool] = []

    class _BlockingShutdownLlm:
        def shutdown(self) -> None:
            shutdown_entered.set()
            shutdown_release.wait(timeout=10.0)

    def _late_builder(_boot, _creds, _cfg):
        builder_entered.set()
        eof_sent.wait(timeout=5.0)
        return SimpleNamespace(app=object()), _BlockingShutdownLlm()

    boot = BootstrapPayload(
        version=PROTOCOL_VERSION,
        instance_id="orphan-wd",
        engine_epoch="ep",
        session_id="sid",
        lane_id=0,
        listen_fds=(ListenFdSpec(kind="public", fd=os.dup(pub_sock.fileno())),),
        engine_endpoints={"transport": "grpc", "target": "127.0.0.1:50051"},
        credential_fd=None,
        frontend_config_fd=0,
    )

    class _FakeTimer:
        def __init__(self, delay, fn, args=()):
            self.delay = delay
            self.daemon = False

        def start(self):
            watchdog_armed.append(self.delay)

        def cancel(self):
            watchdog_cancelled.append(True)

    async def _driver() -> int:
        ch = ControlChannel(child_sock)
        task = asyncio.create_task(
            pyfe.run_frontend(
                boot,
                None,
                {"host": "127.0.0.1", "bound_port": pub_sock.getsockname()[1]},
                ch,
                server_builder=_late_builder,
            )
        )
        p_ch = ControlChannel(parent_sock)
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not builder_entered.is_set():
                await asyncio.sleep(0.02)
            assert builder_entered.is_set()
            p_ch.close()
            await asyncio.sleep(0.05)
            eof_sent.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not shutdown_entered.is_set():
                await asyncio.sleep(0.02)
            assert shutdown_entered.is_set()
            return await asyncio.wait_for(task, timeout=5.0)
        finally:
            shutdown_release.set()
            p_ch.close()

    try:
        with mock.patch.object(pyfe.threading, "Timer", _FakeTimer):
            uvloop.run(_driver())
        assert len(watchdog_armed) >= 2
        assert watchdog_armed[-1] == 0.5
    finally:
        shutdown_release.set()
        pub_sock.close()


def test_env_overrides_forbidden_keys_k1_affinity_and_conservative_shm_sweep(
    tmp_path: Path,
) -> None:
    """Block supervisor-managed env_overrides, skip K=1 affinity sockets, and gate SHM sweep."""
    py_spec = parse_frontend("python")

    for bad_key, bad_val in (
        ("TRTLLM_DISAGG_ROLE", "generation"),
        ("TRTLLM_RESPONSES_API_DISABLE_STORE", ""),
    ):
        with pytest.raises(click.UsageError, match=bad_key):
            validate_supervised_launch(
                py_spec,
                llm_args={
                    "model": "TinyLlama/TinyLlama",
                    "backend": "pytorch",
                    "num_serve_frontends": 2,
                    "env_overrides": {bad_key: bad_val},
                },
                explicit_frontends_requested=True,
                engine_endpoint=None,
                port=8000,
                report_addr=None,
                grpc=False,
                is_visual_gen=False,
                enable_sleep_mode=False,
                enable_checkpoint_mode=False,
                server_role=None,
                disagg_cluster_config=None,
                metadata_server_cfg=None,
            )

    # K=1 with affinity_port_stride must NOT bind extra affinity sockets.
    pm_k1 = ProcManager(
        SupervisorSpec(
            instance_id="k1-aff",
            mode="external_grpc",
            frontend_kind="python",
            frontend_cmd=[sys.executable, "-c", "pass"],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            grpc_target="127.0.0.1:50051",
            affinity_port_stride=10,
        )
    )
    pm_k1._bind_sockets()
    try:
        assert pm_k1._affinity_sockets == []
    finally:
        pm_k1._close_listening_sockets()
        pm_k1._selector.close()

    # Conservative SHM sweep: pre-READY crash, post-READY crash without marker/complete
    # identities, procfs PermissionError, and incomplete identity sets must all defer sweep.
    from tensorrt_llm.serve._supervised import proc_manager as pm_mod

    marker = tmp_path / "dead.marker"
    pm_shm = ProcManager(
        SupervisorSpec(
            instance_id="shm-gate",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, "-c", "pass"],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            engine_config={"dead_marker_path": str(marker)},
        )
    )
    try:
        # 1. Pre-READY abnormal crash must NOT assume workers are dead.
        pm_shm._engine = SimpleNamespace(
            ready=False,
            shutdown_sent=False,
            exited=True,
            returncode=-9,
        )
        assert pm_shm._workers_confirmed_dead() is False

        # 2. Post-READY abnormal crash with no marker and no identities -> False.
        pm_shm._engine = SimpleNamespace(
            ready=True,
            shutdown_sent=False,
            exited=True,
            returncode=-9,
        )
        assert pm_shm._workers_confirmed_dead() is False

        # 3. Live worker identity (current process with real start_time):
        #    - normal procfs -> ALIVE -> False
        #    - PermissionError on procfs -> UNKNOWN -> False (never treated as dead!)
        with open(f"/proc/{os.getpid()}/stat", encoding="utf-8") as fp:
            raw_stat = fp.read()
        my_start_time = int(raw_stat[raw_stat.rfind(")") + 2 :].split()[19])
        assert pm_mod._check_verified_worker_state(os.getpid(), my_start_time) == "alive"
        pm_shm._engine_worker_identities = [(os.getpid(), my_start_time)]
        pm_shm._engine_worker_identities_complete = True
        assert pm_shm._workers_confirmed_dead() is False

        real_open = open

        def _deny_proc(path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                raise PermissionError("EACCES")
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=_deny_proc):
            assert pm_mod._check_verified_worker_state(os.getpid(), my_start_time) == "unknown"
            assert pm_shm._workers_confirmed_dead() is False

        # 4. Incomplete identity set (even if known worker is dead) -> False.
        pm_shm._engine_worker_identities = [(999999999, 12345)]
        pm_shm._engine_worker_identities_complete = False
        assert pm_shm._workers_confirmed_dead() is False

        # 5. Complete identity set where all workers are gone (ENOENT) -> True.
        pm_shm._engine_worker_identities_complete = True
        assert pm_shm._workers_confirmed_dead() is True

        # 6. Dead marker checks when identities are absent.
        pm_shm._engine_worker_identities = []
        pm_shm._engine_worker_identities_complete = False
        marker.write_bytes(b"unavailable:timeout")
        assert pm_shm._workers_confirmed_dead() is False
        marker.write_bytes(b"leader_dead:ok")
        assert pm_shm._workers_confirmed_dead() is True
    finally:
        pm_shm._selector.close()


def test_engine_main_start_shutdown_handoff_no_shutdown_before_start() -> None:
    """Deterministic sys.settrace probes (line + CALL_FUNCTION_EX opcode): shutdown() never precedes start()."""
    import dis

    from tensorrt_llm.serve._supervised import engine_main

    # Probe 1: EOF injected BEFORE the cancelled check inside _invoke_start -> neither start nor shutdown runs.
    p1, c1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    parent_ch1, child_ch1 = ControlChannel(p1), ControlChannel(c1)
    order1: list[str] = []
    injected1 = False

    class _OrderController:
        model_world_size = 1
        response_shm_token = "tok"
        failure = None

        def __init__(self, log: list[str], *, block_until_shutdown: bool = False) -> None:
            self._log = log
            self._block = block_until_shutdown
            self._unblock = threading.Event()
            self.unblocked_ok = not block_until_shutdown

        def start(self, **_kw) -> None:
            self._log.append("start")
            if self._block:
                self.unblocked_ok = self._unblock.wait(timeout=3.0)
                assert self.unblocked_ok, "watcher failed to cancel blocking start()"

        def shutdown(self) -> None:
            self._log.append("shutdown")
            self._unblock.set()

    def _tracer_pre_check(frame, event, arg):
        nonlocal injected1
        if not injected1 and event == "call" and frame.f_code.co_name == "_invoke_start":
            injected1 = True
            parent_ch1.close()
            time.sleep(0.05)
        return _tracer_pre_check

    try:
        sys.settrace(_tracer_pre_check)
        try:
            rc1 = engine_main.run_engine_process(
                {"engine_epoch": "ep-race-pre", "shutdown_timeout_s": 5.0},
                child_ch1,
                controller_factory=lambda _s, _cb: (_OrderController(order1), {}),
            )
        finally:
            sys.settrace(None)
        assert injected1
        assert rc1 == 0
        assert order1 == [], f"Expected clean pre-start abort with no calls, got {order1}"
    finally:
        parent_ch1.close()

    # Probe 2: Opcode-level interception right before CALL_FUNCTION_EX inside
    # _invoke_start (AFTER cancelled[0] was read as False, BEFORE start() is
    # entered), both for non-blocking and blocking start() implementations,
    # including a pause longer than the old 2s handoff cap.
    invoke_code = next(
        c
        for c in engine_main.run_engine_process.__code__.co_consts
        if hasattr(c, "co_name") and c.co_name == "_invoke_start"
    )
    mon = sys.monitoring
    tool_id = mon.DEBUGGER_ID

    for blocking, pause_s in ((False, 0.08), (True, 2.2)):
        p2, c2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        parent_ch2, child_ch2 = ControlChannel(p2), ControlChannel(c2)
        order2: list[str] = []
        injected2 = False
        premature_shutdown = False

        def _on_instruction(code, offset, pause=pause_s):
            nonlocal injected2, premature_shutdown
            if not injected2 and dis.opname[code.co_code[offset]] == "CALL_FUNCTION_EX":
                injected2 = True
                parent_ch2.close()
                # Give watcher ample time to race; it MUST wait until start() is entered.
                time.sleep(pause)
                if order2:
                    premature_shutdown = True

        ctrl_box: list[_OrderController] = []

        def _make_ctrl(_s, _cb, b=blocking):
            c = _OrderController(order2, block_until_shutdown=b)
            ctrl_box.append(c)
            return c, {}

        mon.use_tool_id(tool_id, "test_handoff_opcode")
        mon.set_local_events(tool_id, invoke_code, mon.events.INSTRUCTION)
        mon.register_callback(tool_id, mon.events.INSTRUCTION, _on_instruction)
        try:
            rc2 = engine_main.run_engine_process(
                {"engine_epoch": "ep-race-op", "shutdown_timeout_s": 5.0},
                child_ch2,
                controller_factory=_make_ctrl,
            )
            assert injected2, "Did not hit CALL_FUNCTION_EX opcode in _invoke_start"
            assert not premature_shutdown, f"shutdown() fired before CALL_FUNCTION_EX: {order2}"
            assert ctrl_box and ctrl_box[0].unblocked_ok, "blocking start() was not cancelled"
            assert rc2 == 0
            # start() must execute strictly first; when a blocking start() returns
            # normally after concurrent cancellation, an idempotent post-race
            # shutdown() pass is also allowed.
            assert order2[0] == "start" and len(order2) >= 2 and set(order2[1:]) == {"shutdown"}, (
                f"Expected start followed only by shutdown(s) for blocking={blocking}, got {order2}"
            )
        finally:
            mon.set_local_events(tool_id, invoke_code, 0)
            mon.register_callback(tool_id, mon.events.INSTRUCTION, None)
            mon.free_tool_id(tool_id)
            parent_ch2.close()


def test_allocate_unix_socket_path_boundaries_siblings_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact AF_UNIX byte limits, sibling tokenization socket headroom, and error fallbacks."""
    from tensorrt_llm.serve._supervised import proc_manager as pm_mod
    from tensorrt_llm.serve._supervised.proc_manager import (
        _UNIX_SOCKET_PATH_MAX,
        _allocate_unix_socket_path,
    )

    # 1 & 2. Short base_dir, exact boundary, and +1 byte sibling overflow under a guaranteed-short /tmp root.
    with tempfile.TemporaryDirectory(prefix="tb_", dir="/tmp") as tb:
        short_root = Path(tb)
        short_base = short_root / "s"
        short_base.mkdir(mode=0o700)
        sock_path, owned_dir = _allocate_unix_socket_path(str(short_base), num_frontends=2)
        assert owned_dir is None
        assert sock_path == os.path.join(str(short_base), "launcher.sock")

        # For num_frontends=100, sibling "tokenize-99.sock" (16B) is longer than "launcher.sock" (13B).
        sibling = "tokenize-99.sock"
        exact_dir_len = _UNIX_SOCKET_PATH_MAX - 1 - len(sibling)
        base_prefix = str(short_root) + "/"
        pad_exact = exact_dir_len - len(os.fsencode(base_prefix))
        assert pad_exact > 0
        exact_dir = short_root / ("a" * pad_exact)
        exact_dir.mkdir(mode=0o700)
        assert len(os.fsencode(os.path.join(str(exact_dir), sibling))) == _UNIX_SOCKET_PATH_MAX
        p_exact, d_exact = _allocate_unix_socket_path(str(exact_dir), num_frontends=100)
        assert d_exact is None
        assert p_exact == os.path.join(str(exact_dir), "launcher.sock")

        # +1 byte: launcher.sock still <= MAX (by 2 bytes), but tokenize-99.sock is MAX+1 -> fallback!
        over_dir = short_root / ("a" * (pad_exact + 1))
        over_dir.mkdir(mode=0o700)
        assert (
            len(os.fsencode(os.path.join(str(over_dir), "launcher.sock"))) <= _UNIX_SOCKET_PATH_MAX
        )
        assert len(os.fsencode(os.path.join(str(over_dir), sibling))) == _UNIX_SOCKET_PATH_MAX + 1
        p_over, d_over = _allocate_unix_socket_path(str(over_dir), num_frontends=100)
        try:
            assert d_over is not None and os.path.isdir(d_over)
            assert len(os.fsencode(p_over)) <= _UNIX_SOCKET_PATH_MAX
            assert len(os.fsencode(os.path.join(d_over, sibling))) <= _UNIX_SOCKET_PATH_MAX
        finally:
            if d_over:
                shutil.rmtree(d_over, ignore_errors=True)

    # 3. Multibyte UTF-8 directory exceeding byte limit while character length stays <= limit
    #    for both launcher.sock and the longest sibling socket (tokenize-1.sock).
    utf8_root = Path(tempfile.mkdtemp(prefix="tu_", dir="/tmp"))
    try:
        sibling_u = "tokenize-1.sock"
        prefix_bytes = len(os.fsencode(str(utf8_root) + "/"))
        # Each "é" is 1 char / 2 UTF-8 bytes; choose count so bytes > MAX while chars <= MAX.
        min_chars = (_UNIX_SOCKET_PATH_MAX - prefix_bytes - 1 - len("launcher.sock")) // 2 + 1
        max_chars = _UNIX_SOCKET_PATH_MAX - len(str(utf8_root) + "/") - 1 - len(sibling_u)
        assert min_chars <= max_chars
        utf8_dir = utf8_root / ("é" * min_chars)
        utf8_dir.mkdir(mode=0o700)
        utf8_launcher = os.path.join(str(utf8_dir), "launcher.sock")
        utf8_sibling = os.path.join(str(utf8_dir), sibling_u)
        assert len(utf8_launcher) <= _UNIX_SOCKET_PATH_MAX
        assert len(utf8_sibling) <= _UNIX_SOCKET_PATH_MAX
        assert len(os.fsencode(utf8_launcher)) > _UNIX_SOCKET_PATH_MAX
        p_utf8, d_utf8 = _allocate_unix_socket_path(str(utf8_dir), num_frontends=2)
        try:
            assert d_utf8 is not None and os.path.isdir(d_utf8)
            assert len(os.fsencode(p_utf8)) <= _UNIX_SOCKET_PATH_MAX
            assert len(os.fsencode(os.path.join(d_utf8, sibling_u))) <= _UNIX_SOCKET_PATH_MAX
        finally:
            if d_utf8:
                shutil.rmtree(d_utf8, ignore_errors=True)
    finally:
        shutil.rmtree(utf8_root, ignore_errors=True)

    # 4. Injected chmod failure on a guaranteed-short first candidate cleans up and falls back to /tmp.
    first_tmp = Path(tempfile.mkdtemp(prefix="t1_", dir="/tmp"))
    try:
        long_base = tmp_path / ("x" * 95) / "ipc_dir"
        long_base.mkdir(parents=True, mode=0o700)
        with monkeypatch.context() as mp:
            mp.setenv("TMPDIR", str(first_tmp))
            mp.setattr(tempfile, "tempdir", None)
            real_chmod = os.chmod
            chmod_failures = 0

            def _fail_first_chmod(path: str, mode: int) -> None:
                nonlocal chmod_failures
                if os.path.dirname(path) == str(first_tmp):
                    chmod_failures += 1
                    raise PermissionError("injected chmod failure")
                real_chmod(path, mode)

            mp.setattr(pm_mod.os, "chmod", _fail_first_chmod)
            p_fb, d_fb = _allocate_unix_socket_path(str(long_base), num_frontends=2)
            try:
                assert chmod_failures == 1
                assert d_fb is not None and os.path.dirname(d_fb) == "/tmp"
                assert os.listdir(first_tmp) == []
                assert stat.S_IMODE(os.stat(d_fb).st_mode) == 0o700
            finally:
                if d_fb:
                    shutil.rmtree(d_fb, ignore_errors=True)

            # 5. Injected mkdtemp failure on first candidate also falls back to /tmp.
            mp.setattr(pm_mod.os, "chmod", real_chmod)
            real_mkdtemp = tempfile.mkdtemp
            mkdtemp_failures = 0

            def _fail_first_mkdtemp(*args: object, **kwargs: object) -> str:
                nonlocal mkdtemp_failures
                if kwargs.get("dir") == str(first_tmp):
                    mkdtemp_failures += 1
                    raise PermissionError("injected mkdtemp failure")
                return real_mkdtemp(*args, **kwargs)  # type: ignore[arg-type]

            mp.setattr(pm_mod.tempfile, "mkdtemp", _fail_first_mkdtemp)
            p_fb2, d_fb2 = _allocate_unix_socket_path(str(long_base), num_frontends=2)
            try:
                assert mkdtemp_failures == 1
                assert d_fb2 is not None and os.path.dirname(d_fb2) == "/tmp"
            finally:
                if d_fb2:
                    shutil.rmtree(d_fb2, ignore_errors=True)
    finally:
        shutil.rmtree(first_tmp, ignore_errors=True)


def test_launcher_uds_long_ipc_dir_uses_short_private_dir_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ipc_dir/launcher.sock exceeds AF_UNIX limit, supervisor uses a short 0o700 dir and removes it."""
    from tensorrt_llm.serve._supervised import proc_manager as pm_mod
    from tensorrt_llm.serve._supervised.proc_manager import (
        _UNIX_SOCKET_PATH_MAX,
        _allocate_unix_socket_path,
    )

    long_base = tmp_path / ("x" * 95) / "ipc_dir"
    long_base.mkdir(parents=True, mode=0o700)
    assert len(os.fsencode(os.path.join(str(long_base), "launcher.sock"))) > _UNIX_SOCKET_PATH_MAX

    # Even if TMPDIR itself is too long, fallback to /tmp still produces a bindable path.
    long_tmpdir = tmp_path / ("t" * 95)
    long_tmpdir.mkdir(mode=0o700)
    with monkeypatch.context() as mp:
        mp.setenv("TMPDIR", str(long_tmpdir))
        mp.setattr(tempfile, "tempdir", None)
        sock_path, owned_dir = _allocate_unix_socket_path(
            str(long_base), "launcher.sock", num_frontends=2
        )
    try:
        assert owned_dir is not None and os.path.isdir(owned_dir)
        assert stat.S_IMODE(os.stat(owned_dir).st_mode) == 0o700
        assert len(os.fsencode(sock_path)) <= _UNIX_SOCKET_PATH_MAX
        assert len(os.fsencode(os.path.join(owned_dir, "tokenize-1.sock"))) <= _UNIX_SOCKET_PATH_MAX
    finally:
        if owned_dir:
            shutil.rmtree(owned_dir, ignore_errors=True)

    # Partial bind failure cleans up owned short dir via _cleanup_resources() and is idempotent.
    bind_fail_ipc = tmp_path / ("b" * 95) / "ipc"
    bind_fail_ipc.mkdir(parents=True, mode=0o700)
    pm_fail = ProcManager(
        SupervisorSpec(
            instance_id="long-uds-bind-fail",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, "-c", "pass"],
            num_frontends=2,
            host="127.0.0.1",
            port=0,
            engine_config={"ipc_dir": str(bind_fail_ipc)},
            frontend_config={"host": "127.0.0.1"},
        )
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            pm_mod,
            "_bind_unix_listening_socket",
            lambda _path: (_ for _ in ()).throw(OSError("injected bind failure")),
        )
        with pytest.raises(OSError, match="injected bind failure"):
            pm_fail._bind_sockets()
    leaked_dir = pm_fail._launcher_uds_dir
    assert leaked_dir is not None and os.path.isdir(leaked_dir)
    pm_fail._cleanup_resources()
    assert not os.path.exists(leaked_dir)
    assert pm_fail._launcher_uds_dir is None
    assert pm_fail._launcher_uds_path is None
    pm_fail._cleanup_resources()

    # Full 2-frontend ProcManager lifecycle with an oversized ipc_dir path.
    marker_dir = tmp_path / "long_uds_markers"
    marker_dir.mkdir()
    report_addr = tmp_path / "long_uds.addr"
    engine_script = _write_fake_engine_script(tmp_path)
    fe_script = _write_fake_python_frontend_script(tmp_path)
    eng_cfg = _make_engine_cfg(
        long_base,
        engine_script,
        num_lanes=2,
        behavior={"mode": "normal", "marker_dir": str(marker_dir)},
    )
    assert (
        len(os.fsencode(os.path.join(eng_cfg["ipc_dir"], "launcher.sock"))) > _UNIX_SOCKET_PATH_MAX
    )
    pm = ProcManager(
        SupervisorSpec(
            instance_id="long-uds-test",
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, str(fe_script)],
            num_frontends=2,
            host="127.0.0.1",
            port=0,
            report_addr=str(report_addr),
            engine_config=eng_cfg,
            frontend_config={"host": "127.0.0.1", "marker_dir": str(marker_dir)},
            drain_timeout_ms=2000,
        )
    )
    rc_box: list[int] = []
    t = threading.Thread(target=lambda: rc_box.append(pm.run()))
    t.start()
    uds_dir_seen: str | None = None
    try:
        _wait_until(lambda: pm.phase == "SERVING", timeout=30.0)
        uds_dir_seen = pm._launcher_uds_dir
        assert uds_dir_seen is not None and os.path.isdir(uds_dir_seen)
        assert stat.S_IMODE(os.stat(uds_dir_seen).st_mode) == 0o700
        assert pm._launcher_uds_path is not None
        assert len(os.fsencode(pm._launcher_uds_path)) <= _UNIX_SOCKET_PATH_MAX
        pm.request_stop()
        t.join(timeout=30.0)
        assert not t.is_alive()
        assert rc_box == [0]
        assert not os.path.exists(uds_dir_seen)
        assert not Path(eng_cfg["ipc_dir"]).exists()
    finally:
        pm.request_stop()
        t.join(timeout=5.0)
        if uds_dir_seen and os.path.exists(uds_dir_seen):
            shutil.rmtree(uds_dir_seen, ignore_errors=True)


@pytest.mark.skipif(
    not (sys.platform.startswith("linux") and os.path.isdir("/proc")),
    reason="Requires Linux procfs to inspect zombie leader and worker threads",
)
def test_check_verified_worker_state_zombie_leader_task_scan(tmp_path: Path) -> None:
    """Matching zombie leader must inspect /proc/<pid>/task before declaring worker dead."""
    import contextlib
    import io

    from tensorrt_llm.serve._supervised import proc_manager as pm_mod

    def _read_state_and_start(pid: int) -> tuple[str, int] | None:
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return pm_mod._parse_proc_stat_state_and_start(raw)

    def _reap_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    def _make_pm(instance_id: str) -> ProcManager:
        pm = ProcManager(
            SupervisorSpec(
                instance_id=instance_id,
                mode="local_mpi",
                frontend_kind="python",
                frontend_cmd=[sys.executable, "-c", "pass"],
                num_frontends=1,
                host="127.0.0.1",
                port=0,
                kill_grace_s=1.0,
                engine_config={
                    "dead_marker_path": str(tmp_path / "missing.marker"),
                    "request_shm_token": "reqtok1234",
                },
            )
        )
        pm._response_shm_token = "resptok1234"
        return pm

    # 1. Pure zombie-only worker (all threads exited) -> dead; inconclusive task scans -> unknown.
    with contextlib.ExitStack() as stack:
        zombie_proc = subprocess.Popen([sys.executable, "-c", "pass"])
        stack.callback(_reap_proc, zombie_proc)
        _wait_until(
            lambda: (_read_state_and_start(zombie_proc.pid) or ("", 0))[0] in ("Z", "X", "x"),
            timeout=5.0,
        )
        info = _read_state_and_start(zombie_proc.pid)
        assert info is not None
        _, z_start = info

        assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "dead"
        # Mismatched start_time must return dead without inspecting /proc/<pid>/task.
        with mock.patch("os.listdir", side_effect=AssertionError("must not scan tasks")):
            assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start + 1) == "dead"

        real_listdir = os.listdir
        real_open = open
        task_dir = f"/proc/{zombie_proc.pid}/task"

        # PermissionError, ENOENT/ESRCH on task dir (with matching zombie leader), and empty task
        # dir must all return unknown (never dead).
        for exc_or_val in (
            PermissionError("EACCES"),
            FileNotFoundError("ENOENT"),
            ProcessLookupError("ESRCH"),
            [],
        ):

            def _task_dir_override(path, _v=exc_or_val):
                if path == task_dir:
                    if isinstance(_v, BaseException):
                        raise _v
                    return list(_v)
                return real_listdir(path)

            with mock.patch("os.listdir", side_effect=_task_dir_override):
                assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "unknown"

        # Second listdir ENOENT/ESRCH with matching zombie leader -> unknown.
        calls_err = 0

        def _second_listdir_err(path):
            nonlocal calls_err
            if path == task_dir:
                calls_err += 1
                if calls_err == 2:
                    raise ProcessLookupError("ESRCH")
            return real_listdir(path)

        with mock.patch("os.listdir", side_effect=_second_listdir_err):
            assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "unknown"

        # Unreadable, truncated, or unknown-state task stat -> unknown.
        for bad_task_stat in (
            PermissionError("EACCES"),
            f"{zombie_proc.pid} (worker) Z\n",
            f"{zombie_proc.pid} (worker) Z " + "0 " * 18 + f"{z_start}\n",
            f"{zombie_proc.pid} (worker) Z " + "0 " * 18 + f"{z_start} 0",
            f"{zombie_proc.pid} (worker) ? " + "0 " * 18 + f"{z_start} 0\n",
        ):

            def _bad_task_open(path, *args, _v=bad_task_stat, **kwargs):
                if str(path).startswith(f"{task_dir}/"):
                    if isinstance(_v, BaseException):
                        raise _v
                    return io.StringIO(_v)
                return real_open(path, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=_bad_task_open):
                assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "unknown"

        # Truncated leader stat at field 22 (start_time) must return unknown, NOT dead (PID reuse).
        truncated_leader = f"{zombie_proc.pid} (w) S " + "0 " * 18 + str(z_start)[:-1]
        for bad_leader in (truncated_leader, truncated_leader + "\n"):

            def _truncated_leader_open(path, *args, _v=bad_leader, **kwargs):
                if str(path) == f"/proc/{zombie_proc.pid}/stat":
                    return io.StringIO(_v)
                return real_open(path, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=_truncated_leader_open):
                assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "unknown"

        # Non-quiescent task listing (TID set changes between pass 1 and pass 2) -> unknown.
        calls = 0

        def _mutating_listdir(path):
            nonlocal calls
            entries = real_listdir(path)
            if path == task_dir:
                calls += 1
                if calls == 2:
                    return list(entries) + ["99999999"]
            return entries

        with mock.patch("os.listdir", side_effect=_mutating_listdir):
            assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == "unknown"

        # Non-leader execve() turning leader runnable on re-read -> alive; PID reuse (changed
        # start_time) on re-read -> dead without killing recycled PID.
        leader_z = f"{zombie_proc.pid} (w) Z " + "0 " * 18 + f"{z_start} 0\n"
        leader_r = f"{zombie_proc.pid} (w) R " + "0 " * 18 + f"{z_start} 0\n"
        leader_reused = f"{zombie_proc.pid} (new) S " + "0 " * 18 + f"{z_start + 99} 0\n"
        for second_leader, expected in ((leader_r, "alive"), (leader_reused, "dead")):
            stat_reads = 0

            def _transition_open(path, *args, _second=second_leader, **kwargs):
                nonlocal stat_reads
                if str(path) == f"/proc/{zombie_proc.pid}/stat":
                    stat_reads += 1
                    return io.StringIO(leader_z if stat_reads == 1 else _second)
                if str(path).startswith(f"{task_dir}/"):
                    return io.StringIO(leader_z)
                return real_open(path, *args, **kwargs)

            with (
                mock.patch("builtins.open", side_effect=_transition_open),
                mock.patch("os.listdir", return_value=[str(zombie_proc.pid)]),
            ):
                assert pm_mod._check_verified_worker_state(zombie_proc.pid, z_start) == expected

    # 2. Zombie leader (main thread called pthread_exit()) with a live worker thread ->
    #    _check_verified_worker_state returns "alive", _cleanup_resources() skips BOTH request &
    #    response SHM sweeps while alive or unknown, abnormal-crash teardown terminates the
    #    worker, and once dead _cleanup_resources() sweeps both SHM tokens.
    with contextlib.ExitStack() as stack:
        threaded = subprocess.Popen(
            [
                sys.executable,
                "-c",
                textwrap.dedent(
                    """\
                    import ctypes, threading, time
                    threading.Thread(target=time.sleep, args=(30,)).start()
                    ctypes.CDLL(None).pthread_exit(None)
                    """
                ),
            ],
            start_new_session=True,
        )
        stack.callback(_reap_proc, threaded)

        _wait_until(
            lambda: (_read_state_and_start(threaded.pid) or ("", 0))[0] == "Z",
            timeout=5.0,
        )
        info = _read_state_and_start(threaded.pid)
        assert info is not None
        _, t_start = info

        assert pm_mod._check_verified_worker_state(threaded.pid, t_start) == "alive"
        assert pm_mod._verified_worker_is_alive(threaded.pid, t_start) is True

        eng_dead = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(1)"])
        stack.callback(_reap_proc, eng_dead)
        eng_dead.wait(timeout=5.0)

        def _attach_dead_engine(pm: ProcManager) -> None:
            p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            c_sock.close()
            ch = ControlChannel(p_sock)
            stack.callback(ch.close)
            pm._engine = pm_mod._EngineSlot(
                proc=eng_dead,
                pgid=eng_dead.pid,
                channel=ch,
                ready=True,
                exited=True,
                returncode=1,
                shutdown_sent=False,
            )
            pm._engine_worker_identities = [(threaded.pid, t_start)]
            pm._engine_worker_identities_complete = True

        # 2a. Cleanup while zombie leader has a live worker thread must NOT sweep either SHM token.
        pm_alive = _make_pm("zombie-leader-alive-shm")
        stack.callback(pm_alive._selector.close)
        _attach_dead_engine(pm_alive)
        assert pm_alive._workers_confirmed_dead() is False
        swept_alive: list[str] = []
        with mock.patch.object(pm_mod, "_sweep_shm_token", side_effect=swept_alive.append):
            pm_alive._cleanup_resources()
        assert swept_alive == []

        # 2b. Cleanup when task scan is inconclusive ("unknown") must NOT sweep either SHM token.
        pm_unk = _make_pm("zombie-leader-unknown-shm")
        stack.callback(pm_unk._selector.close)
        _attach_dead_engine(pm_unk)
        swept_unk: list[str] = []
        real_listdir = os.listdir
        with (
            mock.patch(
                "os.listdir",
                side_effect=lambda p: (
                    (_ for _ in ()).throw(PermissionError("EACCES"))
                    if p == f"/proc/{threaded.pid}/task"
                    else real_listdir(p)
                ),
            ),
            mock.patch.object(pm_mod, "_sweep_shm_token", side_effect=swept_unk.append),
        ):
            assert pm_mod._check_verified_worker_state(threaded.pid, t_start) == "unknown"
            pm_unk._cleanup_resources()
        assert swept_unk == []

        # 2c. Abnormal-exit teardown terminates the live-thread worker via pidfd
        #     (never raw os.kill on Linux with pidfd support), and post-exit cleanup
        #     sweeps both response and request SHM tokens.
        pm_kill = _make_pm("zombie-leader-kill-shm")
        stack.callback(pm_kill._selector.close)
        _attach_dead_engine(pm_kill)
        pidfd_to_pid: dict[int, int] = {}
        sent_signals: list[tuple[int, int]] = []
        real_pidfd_open = getattr(os, "pidfd_open", None)
        real_pidfd_send = getattr(signal, "pidfd_send_signal", None)
        real_kill = os.kill

        def _record_pidfd_open(pid: int, flags: int = 0) -> int:
            assert real_pidfd_open is not None
            fd = real_pidfd_open(pid, flags)
            pidfd_to_pid[fd] = pid
            return fd

        def _record_pidfd_send(pidfd: int, sig: int) -> None:
            assert real_pidfd_send is not None
            sent_signals.append((pidfd_to_pid.get(pidfd, -1), sig))
            real_pidfd_send(pidfd, sig)

        def _record_kill(pid: int, sig: int) -> None:
            sent_signals.append((pid, sig))
            real_kill(pid, sig)

        pidfd_supported = False
        if real_pidfd_open is not None and real_pidfd_send is not None:
            try:
                probe_fd = real_pidfd_open(os.getpid(), 0)
            except OSError:
                probe_fd = None
            if probe_fd is not None:
                try:
                    real_pidfd_send(probe_fd, 0)
                    pidfd_supported = True
                except OSError:
                    pidfd_supported = False
                finally:
                    os.close(probe_fd)

        with contextlib.ExitStack() as sig_stack:
            if pidfd_supported:
                sig_stack.enter_context(mock.patch("os.pidfd_open", side_effect=_record_pidfd_open))
                sig_stack.enter_context(
                    mock.patch("signal.pidfd_send_signal", side_effect=_record_pidfd_send)
                )
                sig_stack.enter_context(
                    mock.patch(
                        "os.kill",
                        side_effect=AssertionError("os.kill must not be called when pidfd works"),
                    )
                )
            else:
                sig_stack.enter_context(mock.patch("os.kill", side_effect=_record_kill))
            pm_kill._shutdown_all(drain_timeout_ms=100)
        assert any(pid == threaded.pid for pid, _ in sent_signals)
        threaded.wait(timeout=5.0)
        assert pm_mod._check_verified_worker_state(threaded.pid, t_start) == "dead"
        assert pm_kill._workers_confirmed_dead() is True
        swept_dead: list[str] = []
        with mock.patch.object(pm_mod, "_sweep_shm_token", side_effect=swept_dead.append):
            pm_kill._cleanup_resources()
        assert set(swept_dead) == {"resptok1234", "reqtok1234"}

        # 2d. Truncated leader stat must also defer BOTH SHM sweeps via _cleanup_resources().
        pm_trunc = _make_pm("zombie-leader-trunc-shm")
        stack.callback(pm_trunc._selector.close)
        _attach_dead_engine(pm_trunc)
        swept_trunc: list[str] = []
        real_open_2 = open
        trunc_payload = f"{threaded.pid} (w) S " + "0 " * 18 + str(t_start)[:-1]
        with (
            mock.patch(
                "builtins.open",
                side_effect=lambda p, *a, **kw: (
                    io.StringIO(trunc_payload)
                    if str(p) == f"/proc/{threaded.pid}/stat"
                    else real_open_2(p, *a, **kw)
                ),
            ),
            mock.patch.object(pm_mod, "_sweep_shm_token", side_effect=swept_trunc.append),
        ):
            pm_trunc._cleanup_resources()
        assert swept_trunc == []

        # 2e. Transient "unknown" worker must stay in teardown retry loop (SIGTERM + SIGKILL).
        for states_seq, grace_s, expected_sig in (
            (["unknown", "unknown", "alive", "dead"], 1.0, signal.SIGTERM),
            (["unknown", "unknown", "unknown", "alive", "dead"], 0.0, signal.SIGKILL),
        ):
            pm_retry = _make_pm(f"zombie-leader-retry-{expected_sig.name}")
            pm_retry.spec.kill_grace_s = grace_s
            stack.callback(pm_retry._selector.close)
            _attach_dead_engine(pm_retry)
            pm_retry._engine_worker_identities = [(424242, 777)]
            state_iter = iter(states_seq)
            last_state = states_seq[-1]

            def _next_state(_pid: int, _st: int, _it=state_iter, _last=last_state) -> str:
                return next(_it, _last)

            retry_sigs: list[tuple[int, int]] = []
            fake_fd_map: dict[int, int] = {}
            next_fd = 9000

            def _fake_open(pid: int, _flags: int = 0) -> int:
                nonlocal next_fd
                next_fd += 1
                fake_fd_map[next_fd] = pid
                return next_fd

            def _fake_send(fd: int, sig: int) -> None:
                retry_sigs.append((fake_fd_map[fd], sig))

            def _fake_close(fd: int) -> None:
                if fd in fake_fd_map:
                    fake_fd_map.pop(fd, None)
                    return
                real_close(fd)

            real_close = os.close
            with (
                mock.patch.object(pm_mod, "_check_verified_worker_state", side_effect=_next_state),
                mock.patch("os.pidfd_open", side_effect=_fake_open),
                mock.patch("signal.pidfd_send_signal", side_effect=_fake_send),
                mock.patch("os.close", side_effect=_fake_close),
            ):
                pm_retry._shutdown_all(drain_timeout_ms=50)
            assert retry_sigs == [(424242, expected_sig)]
            assert fake_fd_map == {}


@pytest.mark.cpu_only
def test_shutdown_all_waits_for_mpi_workers_after_clean_controller_exit(tmp_path: Path) -> None:
    """Clean requested EngineController exit (rc=0) polls MPI workers until eng_deadline."""
    import contextlib

    from tensorrt_llm.serve._supervised import proc_manager as pm_mod
    from tensorrt_llm.serve._supervised.proc_manager import ProcManager, SupervisorSpec
    from tensorrt_llm.serve._supervised.protocol import ControlChannel

    def _make_pm(
        instance_id: str, *, eng_shutdown_ms: int, kill_grace_s: float = 0.2
    ) -> ProcManager:
        spec = SupervisorSpec(
            instance_id=instance_id,
            mode="local_mpi",
            frontend_kind="python",
            frontend_cmd=[sys.executable, "-c", "pass"],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            engine_shutdown_timeout_ms=eng_shutdown_ms,
            kill_grace_s=kill_grace_s,
        )
        return ProcManager(spec)

    def _reap(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)

    def _attach_engine(
        stack: contextlib.ExitStack,
        pm: ProcManager,
        *,
        returncode: int,
        already_exited: bool,
    ) -> None:
        p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        if already_exited:
            c_sock.close()
            eng_proc = subprocess.Popen(
                [sys.executable, "-c", f"import sys; sys.exit({returncode})"],
                start_new_session=True,
            )
            stack.callback(_reap, eng_proc)
            eng_proc.wait(timeout=5.0)
        else:
            # Stay alive until msg_engine_shutdown arrives on the control socket, then exit.
            eng_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (f"import os, sys; os.read({c_sock.fileno()}, 4096); sys.exit({returncode})"),
                ],
                pass_fds=(c_sock.fileno(),),
                start_new_session=True,
            )
            c_sock.close()
            stack.callback(_reap, eng_proc)
        ch = ControlChannel(p_sock)
        stack.callback(ch.close)
        pm._engine = pm_mod._EngineSlot(
            proc=eng_proc,
            pgid=eng_proc.pid,
            channel=ch,
            ready=True,
            exited=already_exited,
            returncode=returncode if already_exited else None,
            shutdown_sent=False,
        )
        pm._engine_worker_identities = [(515151, 999)]
        pm._engine_worker_identities_complete = True

    @contextlib.contextmanager
    def _mock_pidfd_signals(on_signal):
        fd_to_pid: dict[int, int] = {}
        next_fd = 10000
        real_close = os.close

        def _fake_open(pid: int, _flags: int = 0) -> int:
            nonlocal next_fd
            next_fd += 1
            fd_to_pid[next_fd] = pid
            return next_fd

        def _fake_send(fd: int, sig: int) -> None:
            on_signal(fd_to_pid[fd], sig)

        def _fake_close(fd: int) -> None:
            if fd in fd_to_pid:
                fd_to_pid.pop(fd, None)
                return
            real_close(fd)

        with (
            mock.patch("os.pidfd_open", side_effect=_fake_open),
            mock.patch("signal.pidfd_send_signal", side_effect=_fake_send),
            mock.patch("os.close", side_effect=_fake_close),
        ):
            yield fd_to_pid

    with contextlib.ExitStack() as stack:
        # 1. Clean requested shutdown (rc=0): worker exits within eng_deadline -> no SIGTERM, rc=0.
        pm_clean = _make_pm("clean-worker-drain", eng_shutdown_ms=5000)
        stack.callback(pm_clean._selector.close)
        _attach_engine(stack, pm_clean, returncode=0, already_exited=False)
        states_clean = iter(["alive", "alive", "dead"])
        kills_clean: list[tuple[int, int]] = []
        with (
            mock.patch.object(
                pm_mod,
                "_check_verified_worker_state",
                side_effect=lambda _pid, _st: next(states_clean, "dead"),
            ),
            _mock_pidfd_signals(lambda pid, sig: kills_clean.append((pid, sig))) as open_fds,
        ):
            pm_clean._shutdown_all(drain_timeout_ms=50)
            assert pm_clean._teardown_error is False
            assert kills_clean == []
            assert open_fds == {}
            assert pm_clean._workers_confirmed_dead() is True

        # 2. Clean requested shutdown (rc=0) with worker surviving past eng_deadline -> SIGTERM + error.
        pm_timeout = _make_pm("clean-worker-timeout", eng_shutdown_ms=0, kill_grace_s=0.1)
        stack.callback(pm_timeout._selector.close)
        _attach_engine(stack, pm_timeout, returncode=0, already_exited=False)
        kills_timeout: list[tuple[int, int]] = []
        worker_killed = False

        def _timeout_state(_pid: int, _st: int) -> str:
            return "dead" if worker_killed else "alive"

        def _timeout_kill(pid: int, sig: int) -> None:
            nonlocal worker_killed
            kills_timeout.append((pid, sig))
            if pid == 515151 and sig == signal.SIGTERM:
                worker_killed = True

        with (
            mock.patch.object(pm_mod, "_check_verified_worker_state", side_effect=_timeout_state),
            _mock_pidfd_signals(_timeout_kill) as open_fds_timeout,
        ):
            pm_timeout._shutdown_all(drain_timeout_ms=50)
        assert pm_timeout._teardown_error is True
        assert kills_timeout == [(515151, signal.SIGTERM)]
        assert open_fds_timeout == {}

        # 3. Abnormal exit (already crashed with rc=1, shutdown_sent=False) -> immediate escalation
        #    without waiting for a 60s eng_deadline.
        pm_crash = _make_pm("abnormal-worker-immediate", eng_shutdown_ms=60_000, kill_grace_s=0.1)
        stack.callback(pm_crash._selector.close)
        _attach_engine(stack, pm_crash, returncode=1, already_exited=True)
        kills_crash: list[tuple[int, int]] = []
        crash_killed = False

        def _crash_state(_pid: int, _st: int) -> str:
            return "dead" if crash_killed else "alive"

        def _crash_kill(pid: int, sig: int) -> None:
            nonlocal crash_killed
            kills_crash.append((pid, sig))
            if pid == 515151 and sig == signal.SIGTERM:
                crash_killed = True

        t0 = time.monotonic()
        with (
            mock.patch.object(pm_mod, "_check_verified_worker_state", side_effect=_crash_state),
            _mock_pidfd_signals(_crash_kill) as open_fds_crash,
        ):
            pm_crash._shutdown_all(drain_timeout_ms=50)
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0
        assert pm_crash._teardown_error is True
        assert kills_crash == [(515151, signal.SIGTERM)]
        assert open_fds_crash == {}

        # 4. Deterministic simulated-clock coverage for deadline clamping, control-channel
        #    send failure, non-zero exit after requested shutdown, already-exited rc=0,
        #    and incomplete worker identities with unknown -> dead transitions.
        class _FakeClock:
            def __init__(self) -> None:
                self.now = 0.0

            def monotonic(self) -> float:
                return self.now

            def sleep(self, secs: float) -> None:
                self.now += secs

        def _run_sim(
            *,
            rc: int = 0,
            already_exited: bool = False,
            channel_closed: bool = False,
            send_ok: bool = True,
            complete: bool = True,
            eng_shutdown_ms: int = 1,
            worker_states: dict[int, object],
        ) -> tuple[ProcManager, list[tuple[int, float, int]], float]:
            clock = _FakeClock()
            pm = _make_pm("sim-worker", eng_shutdown_ms=eng_shutdown_ms, kill_grace_s=0.1)
            stack.callback(pm._selector.close)
            channel = mock.Mock(closed=channel_closed, eof=False)
            channel.send_raw.return_value = send_ok
            channel.read_messages.return_value = []
            channel.fileno.return_value = 99
            proc = mock.Mock()
            proc.poll.side_effect = [None, rc] if not already_exited else [rc]
            pm._engine = pm_mod._EngineSlot(
                proc=proc,
                pgid=12345,
                channel=channel,
                ready=True,
                exited=already_exited,
                returncode=rc if already_exited else None,
                shutdown_sent=False,
            )
            pm._engine_worker_identities = [(pid, 10) for pid in worker_states]
            pm._engine_worker_identities_complete = complete
            sigs: list[tuple[int, float, int]] = []

            def _state(pid: int, _st: int) -> str:
                if any(s_pid == pid for s_pid, _, _ in sigs):
                    return "dead"
                fn = worker_states[pid]
                return fn(clock.now)  # type: ignore[operator]

            with (
                mock.patch.object(pm_mod, "time", clock),
                mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
                mock.patch.object(pm_mod, "_check_verified_worker_state", side_effect=_state),
                _mock_pidfd_signals(
                    lambda p, s: sigs.append((p, round(clock.now, 6), int(s)))
                ) as open_fds_sim,
            ):
                pm._shutdown_all(drain_timeout_ms=0)
            assert open_fds_sim == {}
            return pm, sigs, round(clock.now, 6)

        # 4a. Exact eng_deadline clamping (no 50ms overshoot past 1.001s).
        pm_dl, sigs_dl, _ = _run_sim(eng_shutdown_ms=1, worker_states={601: lambda _t: "alive"})
        assert pm_dl._teardown_error is True
        assert sigs_dl == [(601, 1.001, int(signal.SIGTERM))]

        # 4b. Control-channel send failure must NOT mark shutdown_sent=True, must NOT
        #     allow SHM sweep when worker identities are incomplete, and MUST flag
        #     _teardown_error so supervisor never reports rc=0 with unconfirmed workers.
        pm_send_fail, sigs_sf, elapsed_sf = _run_sim(
            send_ok=False,
            complete=False,
            eng_shutdown_ms=60_000,
            worker_states={602: lambda _t: "dead"},
        )
        assert pm_send_fail._engine is not None and pm_send_fail._engine.shutdown_sent is False
        assert sigs_sf == []
        assert elapsed_sf == 0.0
        assert pm_send_fail._workers_confirmed_dead() is False
        assert pm_send_fail._teardown_error is True

        pm_closed, sigs_cl, elapsed_cl = _run_sim(
            channel_closed=True,
            complete=False,
            eng_shutdown_ms=60_000,
            worker_states={603: lambda _t: "alive"},
        )
        assert pm_closed._engine is not None and pm_closed._engine.shutdown_sent is False
        assert sigs_cl == [(603, 0.0, int(signal.SIGTERM))]
        assert elapsed_cl == 0.0
        assert pm_closed._workers_confirmed_dead() is False
        assert pm_closed._teardown_error is True

        # 4c. Non-zero exit AFTER requested shutdown -> immediate escalation without waiting.
        pm_rc1, sigs_rc1, elapsed_rc1 = _run_sim(
            rc=1,
            eng_shutdown_ms=60_000,
            worker_states={604: lambda _t: "alive"},
        )
        assert pm_rc1._teardown_error is True
        assert sigs_rc1 == [(604, 0.0, int(signal.SIGTERM))]
        assert elapsed_rc1 == 0.0

        # 4d. Already exited with rc=0 before shutdown requested -> immediate escalation.
        pm_pre0, sigs_pre0, elapsed_pre0 = _run_sim(
            rc=0,
            already_exited=True,
            eng_shutdown_ms=60_000,
            worker_states={605: lambda _t: "alive"},
        )
        assert pm_pre0._teardown_error is True
        assert sigs_pre0 == [(605, 0.0, int(signal.SIGTERM))]
        assert elapsed_pre0 == 0.0

        # 4e. Incomplete worker list with unknown -> dead & alive -> dead transitions within deadline.
        pm_mix, sigs_mix, elapsed_mix = _run_sim(
            complete=False,
            eng_shutdown_ms=5000,
            worker_states={
                606: lambda t: "unknown" if t < 0.25 else "dead",
                607: lambda t: "alive" if t < 0.15 else "dead",
            },
        )
        assert pm_mix._teardown_error is False
        assert sigs_mix == []
        assert 0.25 <= elapsed_mix <= 0.35
        assert pm_mix._workers_confirmed_dead() is True

        # 4f. Worker staying persistently "unknown" even when controller exited cleanly (rc=0)
        #     must fail teardown solely because worker exit could not be confirmed.
        pm_stuck_unk, sigs_stuck_unk, _ = _run_sim(
            rc=0,
            already_exited=False,
            eng_shutdown_ms=0,
            worker_states={608: lambda _t: "unknown"},
        )
        assert pm_stuck_unk._teardown_error is True
        assert sigs_stuck_unk == []
        with mock.patch.object(pm_mod, "_check_verified_worker_state", return_value="unknown"):
            assert pm_stuck_unk._workers_confirmed_dead() is False


@pytest.mark.cpu_only
def test_launcher_to_jsonable_preserves_unset_defaults_and_discriminators() -> None:
    """Nested BaseModel serialization must omit unset defaults while retaining Literal discriminators."""
    from typing import Annotated, Literal, Union

    import pydantic

    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MTPDecodingConfig, TorchLlmArgs
    from tensorrt_llm.serve._supervised.launcher import _to_jsonable

    kv_cfg = KvCacheConfig(free_gpu_memory_fraction=0.75)
    kv_json = _to_jsonable(kv_cfg)
    assert kv_json == {"free_gpu_memory_fraction": 0.75}
    assert "tokens_per_block" not in kv_json

    mtp_cfg = MTPDecodingConfig(num_nextn_predict_layers=2)
    mtp_json = _to_jsonable(mtp_cfg)
    assert mtp_json["decoding_type"] == "MTP"
    assert mtp_json["max_draft_len"] == 2
    assert "use_relaxed_acceptance_for_thinking" not in mtp_json

    # Verify round-trip through TorchLlmArgs keeps KvCacheConfig unset fields unset
    # and reconstructs discriminated unions cleanly.
    reconstructed = TorchLlmArgs(
        model="dummy-model",
        kv_cache_config=kv_json,
        speculative_config=mtp_json,
    )
    assert reconstructed.kv_cache_config.free_gpu_memory_fraction == 0.75
    assert "tokens_per_block" not in reconstructed.kv_cache_config.model_fields_set
    assert isinstance(reconstructed.speculative_config, MTPDecodingConfig)
    assert reconstructed.speculative_config.max_draft_len == 2

    # Verify recursive preservation across nested BaseModel, dict[str, Union], and list[Union].
    class _VariantA(pydantic.BaseModel):
        kind: Literal["a"] = "a"
        val: int = 1
        extra: int = 99

    class _VariantB(pydantic.BaseModel):
        kind: Literal["b"] = "b"
        label: str = "x"
        extra: int = 88

    _Variant = Annotated[Union[_VariantA, _VariantB], pydantic.Field(discriminator="kind")]

    class _Container(pydantic.BaseModel):
        direct: _Variant
        by_name: dict[str, _Variant]
        items: list[_Variant]

    parent = _Container(
        direct=_VariantA(val=7),
        by_name={"first": _VariantB(label="hi")},
        items=[_VariantA(), _VariantB(label="yo")],
    )
    dumped = _to_jsonable(parent)
    assert dumped == {
        "direct": {"kind": "a", "val": 7},
        "by_name": {"first": {"kind": "b", "label": "hi"}},
        "items": [{"kind": "a"}, {"kind": "b", "label": "yo"}],
    }
    round_tripped = _Container.model_validate(dumped)
    assert isinstance(round_tripped.direct, _VariantA)
    assert "extra" not in round_tripped.direct.model_fields_set
    assert isinstance(round_tripped.by_name["first"], _VariantB)
    assert "extra" not in round_tripped.by_name["first"].model_fields_set
    assert isinstance(round_tripped.items[0], _VariantA)
    assert isinstance(round_tripped.items[1], _VariantB)


@pytest.mark.cpu_only
def test_validate_supervised_launch_env_overrides_trust_remote_code_and_resource_governor() -> None:
    """Cover TLLM_DISABLE_MPI in env_overrides, string trust_remote_code, and resource governor."""
    py_spec = resolve_frontend("python")
    base_kwargs: dict[str, Any] = {
        "explicit_frontends_requested": False,
        "engine_endpoint": None,
        "port": 8000,
        "report_addr": None,
        "grpc": False,
        "is_visual_gen": False,
        "enable_sleep_mode": False,
        "enable_checkpoint_mode": False,
        "server_role": None,
        "disagg_cluster_config": None,
        "metadata_server_cfg": None,
    }

    # 1. TLLM_DISABLE_MPI=1 in YAML env_overrides must be rejected in local mode.
    for val in ("1", 1):
        with pytest.raises(click.UsageError, match="TLLM_DISABLE_MPI"):
            validate_supervised_launch(
                py_spec,
                llm_args={
                    "model": "dummy-model",
                    "backend": "pytorch",
                    "env_overrides": {"TLLM_DISABLE_MPI": val},
                },
                **base_kwargs,
            )
    # Allowed in external gRPC mode.
    validate_supervised_launch(
        py_spec,
        llm_args={
            "model": "dummy-model",
            "backend": "pytorch",
            "env_overrides": {"TLLM_DISABLE_MPI": "1"},
        },
        **{**base_kwargs, "engine_endpoint": "127.0.0.1:50051"},
    )

    # 2. Quoted YAML false strings for trust_remote_code must NOT coerce to True.
    for falsy in ("false", "False", "0", "no", "off", False):
        _, norm = validate_supervised_launch(
            py_spec,
            llm_args={"model": "dummy-model", "backend": "pytorch", "trust_remote_code": falsy},
            **base_kwargs,
        )
        assert norm["trust_remote_code"] is False

    spec = build_supervisor_spec(
        py_spec,
        host="127.0.0.1",
        port=8000,
        llm_args={"model": "dummy-model", "backend": "pytorch", "trust_remote_code": "false"},
        num_frontends=1,
        engine_endpoint="127.0.0.1:50051",
    )
    assert spec.frontend_config is not None
    assert spec.frontend_config["trust_remote_code"] is False
    assert spec.frontend_config["python_compat"]["llm_args"]["trust_remote_code"] is False
    assert spec.drain_timeout_ms is None
    assert SupervisorSpec.from_dict(spec.to_dict()).drain_timeout_ms is None

    # Direct local_mpi build_supervisor_spec() also normalizes engine_config and python_compat copies.
    local_spec = build_supervisor_spec(
        py_spec,
        host="127.0.0.1",
        port=8000,
        llm_args={"model": "dummy-model", "backend": "pytorch", "trust_remote_code": "false"},
        num_frontends=1,
    )
    try:
        assert local_spec.engine_config is not None
        assert local_spec.engine_config["llm_args"]["trust_remote_code"] is False
        assert local_spec.frontend_config is not None
        assert local_spec.frontend_config["trust_remote_code"] is False
        assert local_spec.frontend_config["python_compat"]["llm_args"]["trust_remote_code"] is False
    finally:
        if local_spec.engine_config and local_spec.engine_config.get("ipc_dir"):
            shutil.rmtree(local_spec.engine_config["ipc_dir"], ignore_errors=True)

    with pytest.raises(click.BadParameter, match="trust_remote_code"):
        validate_supervised_launch(
            py_spec,
            llm_args={"model": "dummy-model", "backend": "pytorch", "trust_remote_code": "maybe"},
            **base_kwargs,
        )

    # 3. enable_resource_governor=True must fail fast in supervised mode.
    for truthy in (True, "true", "1"):
        with pytest.raises(click.UsageError, match="enable_resource_governor"):
            validate_supervised_launch(
                py_spec,
                llm_args={
                    "model": "dummy-model",
                    "backend": "pytorch",
                    "enable_resource_governor": truthy,
                },
                **base_kwargs,
            )

    # 4. Non-finite / overflowing serve_graceful_shutdown_timeout_s must be rejected
    #    in both validate_supervised_launch() and direct build_supervisor_spec().
    for bad_timeout in (float("nan"), float("inf"), 1e308, -1.0, 0.0):
        with pytest.raises(click.BadParameter, match="serve_graceful_shutdown_timeout_s"):
            validate_supervised_launch(
                py_spec,
                llm_args={
                    "model": "dummy-model",
                    "backend": "pytorch",
                    "serve_graceful_shutdown_timeout_s": bad_timeout,
                },
                **base_kwargs,
            )
        with pytest.raises(click.BadParameter, match="serve_graceful_shutdown_timeout_s"):
            build_supervisor_spec(
                py_spec,
                host="127.0.0.1",
                port=8000,
                llm_args={
                    "model": "dummy-model",
                    "backend": "pytorch",
                    "serve_graceful_shutdown_timeout_s": bad_timeout,
                },
                num_frontends=1,
                engine_endpoint="127.0.0.1:50051",
            )


@pytest.mark.cpu_only
def test_allocate_engine_ipc_dir_falls_back_to_tmp_on_long_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Long TMPDIR pushing ZMQ ipc:// paths past 107 bytes must fall back to /tmp."""
    from tensorrt_llm.executor.utils import _MAX_IPC_SOCKET_PATH_BYTES
    from tensorrt_llm.serve._supervised.launcher import _allocate_engine_config

    long_dir = tmp_path / ("a" * 40) / ("b" * 40) / ("c" * 20)
    long_dir.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(long_dir))
    monkeypatch.setattr(tempfile, "tempdir", None)

    cfg = _allocate_engine_config(
        llm_args={"model": "dummy-model"},
        num_frontends=2,
        custom_module_dirs=[],
        log_level="info",
    )
    ipc_dir = Path(cfg["ipc_dir"])
    try:
        assert ipc_dir.is_dir()
        assert (ipc_dir.stat().st_mode & 0o777) == 0o700
        # Ensure oversized candidate under long_dir was cleaned up.
        assert list(long_dir.iterdir()) == []
        for addr in (
            cfg["request_addr"],
            cfg["control_addr"],
            cfg["owner_shutdown_addr"],
            *cfg["result_addrs"],
        ):
            assert addr.startswith("ipc://")
            sock_path = addr[len("ipc://") :]
            assert len(sock_path.encode("utf-8")) <= _MAX_IPC_SOCKET_PATH_BYTES
    finally:
        shutil.rmtree(ipc_dir, ignore_errors=True)


@pytest.mark.cpu_only
def test_signal_verified_worker_opens_pidfd_before_state_check() -> None:
    """pidfd_open must precede /proc/<pid>/stat verification and close on mismatch."""
    from tensorrt_llm.serve._supervised import proc_manager as pm_mod

    order: list[str] = []
    closed_fds: list[int] = []
    sent: list[tuple[int, int]] = []
    real_close = os.close

    def _fake_open(pid: int, _flags: int = 0) -> int:
        order.append(f"open:{pid}")
        return 7777

    def _fake_check(pid: int, st: int) -> str:
        order.append(f"check:{pid}:{st}")
        return pm_mod._WORKER_ALIVE

    def _fake_send(fd: int, sig: int) -> None:
        order.append(f"send:{fd}:{int(sig)}")
        sent.append((fd, int(sig)))

    def _fake_close(fd: int) -> None:
        if fd == 7777:
            closed_fds.append(fd)
            return
        real_close(fd)

    pidfds: dict[tuple[int, int], int] = {}
    with (
        mock.patch("os.pidfd_open", side_effect=_fake_open),
        mock.patch.object(pm_mod, "_check_verified_worker_state", side_effect=_fake_check),
        mock.patch("signal.pidfd_send_signal", side_effect=_fake_send),
        mock.patch("os.close", side_effect=_fake_close),
        mock.patch("os.kill", side_effect=AssertionError("os.kill must not be used")),
    ):
        state, signaled = pm_mod._signal_verified_worker(1234, 5678, signal.SIGTERM, pidfds)
        assert (state, signaled) == (pm_mod._WORKER_ALIVE, True)
        assert order == ["open:1234", "check:1234:5678", f"send:7777:{int(signal.SIGTERM)}"]
        assert pidfds == {(1234, 5678): 7777}

        # Reuse cached pidfd on SIGKILL escalation without re-opening.
        state2, signaled2 = pm_mod._signal_verified_worker(1234, 5678, signal.SIGKILL, pidfds)
        assert (state2, signaled2) == (pm_mod._WORKER_ALIVE, True)
        assert sent == [(7777, int(signal.SIGTERM)), (7777, int(signal.SIGKILL))]

    # On start_time mismatch (_WORKER_DEAD), pidfd is closed immediately and never signaled.
    order.clear()
    closed_fds.clear()
    pidfds_dead: dict[tuple[int, int], int] = {}
    with (
        mock.patch("os.pidfd_open", side_effect=_fake_open),
        mock.patch.object(pm_mod, "_check_verified_worker_state", return_value=pm_mod._WORKER_DEAD),
        mock.patch(
            "signal.pidfd_send_signal", side_effect=AssertionError("must not signal dead PID")
        ),
        mock.patch("os.close", side_effect=_fake_close),
    ):
        state3, signaled3 = pm_mod._signal_verified_worker(1234, 9999, signal.SIGTERM, pidfds_dead)
        assert (state3, signaled3) == (pm_mod._WORKER_DEAD, False)
        assert closed_fds == [7777]
        assert pidfds_dead == {}

    # ENOSYS from pidfd_open falls back to verified os.kill.
    import errno

    kill_calls: list[tuple[int, int]] = []
    pidfds_fb: dict[tuple[int, int], int] = {}
    with (
        mock.patch("os.pidfd_open", side_effect=OSError(errno.ENOSYS, "no pidfd_open")),
        mock.patch.object(
            pm_mod, "_check_verified_worker_state", return_value=pm_mod._WORKER_ALIVE
        ),
        mock.patch("os.kill", side_effect=lambda p, s: kill_calls.append((p, int(s)))),
    ):
        st_fb, sig_fb = pm_mod._signal_verified_worker(2222, 3333, signal.SIGTERM, pidfds_fb)
        assert (st_fb, sig_fb) == (pm_mod._WORKER_ALIVE, True)
        assert kill_calls == [(2222, int(signal.SIGTERM))]
        assert pidfds_fb == {}

    # ENOSYS from pidfd_send_signal (both new and cached pidfd) closes FD and falls back to os.kill.
    for cached in (False, True):
        kill_calls.clear()
        closed_fds.clear()
        pidfds_send_enosys: dict[tuple[int, int], int] = {(2222, 3333): 7777} if cached else {}
        with (
            mock.patch("os.pidfd_open", side_effect=_fake_open),
            mock.patch.object(
                pm_mod, "_check_verified_worker_state", return_value=pm_mod._WORKER_ALIVE
            ),
            mock.patch(
                "signal.pidfd_send_signal",
                side_effect=OSError(errno.ENOSYS, "no pidfd_send_signal"),
            ),
            mock.patch("os.close", side_effect=_fake_close),
            mock.patch("os.kill", side_effect=lambda p, s: kill_calls.append((p, int(s)))),
        ):
            st_se, sig_se = pm_mod._signal_verified_worker(
                2222, 3333, signal.SIGKILL, pidfds_send_enosys
            )
            assert (st_se, sig_se) == (pm_mod._WORKER_ALIVE, True)
            assert closed_fds == [7777]
            assert pidfds_send_enosys == {}
            assert kill_calls == [(2222, int(signal.SIGKILL))]

    # Non-ENOSYS OSError (e.g., EPERM) stays conservative without falling back to os.kill.
    pidfds_eperm: dict[tuple[int, int], int] = {}
    with (
        mock.patch("os.pidfd_open", side_effect=_fake_open),
        mock.patch.object(
            pm_mod, "_check_verified_worker_state", return_value=pm_mod._WORKER_ALIVE
        ),
        mock.patch("signal.pidfd_send_signal", side_effect=OSError(errno.EPERM, "perm denied")),
        mock.patch("os.kill", side_effect=AssertionError("must not fall back on EPERM")),
    ):
        st_ep, sig_ep = pm_mod._signal_verified_worker(2222, 3333, signal.SIGTERM, pidfds_eperm)
        assert (st_ep, sig_ep) == (pm_mod._WORKER_ALIVE, False)
        assert pidfds_eperm == {(2222, 3333): 7777}


@pytest.mark.cpu_only
def test_python_frontend_affinity_marker_failure_cleanup_errors_unlimited_drain_and_env_knobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify affinity-marker OSError, cleanup failures, unlimited drain, keep-alive, and GC."""
    import contextlib
    import gc
    import types

    from fastapi import FastAPI

    from tensorrt_llm.serve._supervised import python_frontend as pyfe
    from tensorrt_llm.serve._supervised.protocol import msg_enable_serving, msg_engine_state

    def _make_listen_and_channel() -> tuple[BootstrapPayload, ControlChannel, ControlChannel, int]:
        listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listen_sock.bind(("127.0.0.1", 0))
        listen_sock.listen(16)
        port = int(listen_sock.getsockname()[1])
        fd = os.dup(listen_sock.fileno())
        listen_sock.close()
        os.set_inheritable(fd, False)
        p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        boot = BootstrapPayload(
            version=PROTOCOL_VERSION,
            instance_id="test-fe",
            engine_epoch="ep1",
            session_id="sess1",
            lane_id=0,
            listen_fds=(ListenFdSpec(kind="public", fd=fd),),
            engine_endpoints={"transport": "zmq", "request_addr": "ipc:///tmp/unused"},
            credential_fd=None,
            frontend_config_fd=-1,
        )
        return boot, ControlChannel(p_sock), ControlChannel(c_sock), port

    def _recv_msg(ch: ControlChannel, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msgs = ch.read_messages()
            if msgs:
                return msgs[0]
            time.sleep(0.01)
        raise AssertionError("Timed out waiting for control message")

    # 1. Invalid TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT (process env AND YAML env_overrides) fails startup.
    monkeypatch.setenv("TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT", "0")
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    try:
        rc = asyncio.run(run_frontend(boot, None, {"host": "127.0.0.1", "bound_port": port}, fe_ch))
        assert rc == 1
        msg = _recv_msg(sup_ch)
        assert msg["type"] == "fatal_error"
        assert msg["stage"] == "startup"
        assert "positive" in msg["message"]
    finally:
        sup_ch.close()
        fe_ch.close()

    monkeypatch.setenv("TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT", "11")
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    try:
        bad_yaml_cfg = {
            "host": "127.0.0.1",
            "bound_port": port,
            "python_compat": {
                "llm_args": {"env_overrides": {"TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT": "0"}}
            },
        }
        rc = asyncio.run(run_frontend(boot, None, bad_yaml_cfg, fe_ch))
        assert rc == 1
        msg = _recv_msg(sup_ch)
        assert msg["type"] == "fatal_error"
        assert "positive" in msg["message"]
    finally:
        sup_ch.close()
        fe_ch.close()

    # 2. YAML env_overrides keep-alive takes precedence over process env, plus affinity marker failure.
    monkeypatch.setenv("TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT", "11")
    monkeypatch.setenv("TRTLLM_SERVER_DISABLE_GC", "1")
    captured_keep_alive: list[int] = []
    real_uvicorn_config = pyfe.uvicorn.Config

    def _capture_config(*args: Any, **kwargs: Any) -> Any:
        captured_keep_alive.append(kwargs.get("timeout_keep_alive"))
        return real_uvicorn_config(*args, **kwargs)

    # 2a. Affinity marker OSError fails startup before runtime_ready is sent.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    bad_marker = tmp_path / "no_such_dir" / "ready.marker"

    class _BadMarkerServer:
        def __init__(self) -> None:
            self.app = FastAPI()
            self._frontend_affinity_ready = False
            self._multi_frontend = types.SimpleNamespace(is_launcher=True)
            self._frontend_affinity_ready_path = bad_marker

    bad_srv_holder: list[_BadMarkerServer] = []

    def _bad_marker_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        srv = _BadMarkerServer()
        bad_srv_holder.append(srv)
        return srv, types.SimpleNamespace(_executor=None, shutdown=lambda: None)

    async def _run_bad_marker() -> int:
        cfg = {
            "host": "127.0.0.1",
            "bound_port": port,
            "python_compat": {
                "llm_args": {"env_overrides": {"TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT": "17"}}
            },
        }
        task = asyncio.create_task(
            run_frontend(boot, None, cfg, fe_ch, server_builder=_bad_marker_builder)
        )
        try:
            m1 = await asyncio.to_thread(_recv_msg, sup_ch)
            assert m1["type"] == "http_listening"
            assert sup_ch.send_raw(msg_engine_state("READY"))
            m2 = await asyncio.to_thread(_recv_msg, sup_ch)
            assert m2["type"] == "fatal_error"
            assert m2["stage"] == "startup"
            assert sup_ch.send_raw(msg_drain(500))
            return await asyncio.wait_for(task, timeout=5.0)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    try:
        with mock.patch.object(pyfe.uvicorn, "Config", side_effect=_capture_config):
            rc = asyncio.run(_run_bad_marker())
        assert rc == 1
        assert captured_keep_alive == [17]
        assert bad_srv_holder and bad_srv_holder[0]._frontend_affinity_ready is False
    finally:
        sup_ch.close()
        fe_ch.close()

    # 3a. Lifespan-only shutdown error returns rc=1 AND still calls llm.shutdown() + GC disable.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    gc_disable_calls: list[bool] = []
    llm_shutdown_called = False

    @contextlib.asynccontextmanager
    async def _failing_lifespan(_app: FastAPI):
        yield
        raise RuntimeError("boom during lifespan exit")

    def _lifespan_fail_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        app = FastAPI(lifespan=_failing_lifespan)

        def _ok_shutdown() -> None:
            nonlocal llm_shutdown_called
            llm_shutdown_called = True

        return types.SimpleNamespace(app=app), types.SimpleNamespace(
            _executor=None, shutdown=_ok_shutdown
        )

    async def _run_single_drain(builder: Any, *, drain_timeout_ms: int | None = None) -> int:
        task = asyncio.create_task(
            run_frontend(
                boot,
                None,
                {"host": "127.0.0.1", "bound_port": port},
                fe_ch,
                server_builder=builder,
            )
        )
        try:
            assert (await asyncio.to_thread(_recv_msg, sup_ch))["type"] == "http_listening"
            assert sup_ch.send_raw(msg_engine_state("READY"))
            assert (await asyncio.to_thread(_recv_msg, sup_ch))["type"] == "runtime_ready"
            assert sup_ch.send_raw(msg_enable_serving())
            frame = msg_drain(drain_timeout_ms)
            assert json.loads(frame.decode("utf-8"))["timeout_ms"] == drain_timeout_ms
            assert sup_ch.send_raw(frame)
            return await asyncio.wait_for(task, timeout=5.0)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    try:
        with mock.patch.object(gc, "disable", side_effect=lambda: gc_disable_calls.append(True)):
            rc = asyncio.run(_run_single_drain(_lifespan_fail_builder))
        assert gc_disable_calls == [True]
        assert llm_shutdown_called is True
        assert rc == 1
    finally:
        sup_ch.close()
        fe_ch.close()

    # 3b. LLM-only shutdown error (with clean lifespan) independently returns rc=1.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    lifespan_exited_cleanly = False

    @contextlib.asynccontextmanager
    async def _ok_lifespan(_app: FastAPI):
        nonlocal lifespan_exited_cleanly
        yield
        lifespan_exited_cleanly = True

    def _llm_fail_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        app = FastAPI(lifespan=_ok_lifespan)

        def _bad_shutdown() -> None:
            raise RuntimeError("boom during llm shutdown")

        return types.SimpleNamespace(app=app), types.SimpleNamespace(
            _executor=None, shutdown=_bad_shutdown
        )

    try:
        with mock.patch.object(gc, "disable", side_effect=lambda: None):
            rc = asyncio.run(_run_single_drain(_llm_fail_builder))
        assert lifespan_exited_cleanly is True
        assert rc == 1
    finally:
        sup_ch.close()
        fe_ch.close()

    # 3c. Orphan LLM shutdown failure after attach cancellation must still surface rc=1.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    builder_started_evt = threading.Event()
    builder_release_evt = threading.Event()
    orphan_shutdown_ran = threading.Event()

    def _orphan_fail_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        builder_started_evt.set()
        builder_release_evt.wait(timeout=5.0)

        def _orphan_bad_shutdown() -> None:
            orphan_shutdown_ran.set()
            raise RuntimeError("boom during orphan llm shutdown")

        return types.SimpleNamespace(app=FastAPI()), types.SimpleNamespace(
            _executor=None, shutdown=_orphan_bad_shutdown
        )

    async def _run_orphan_fail() -> int:
        task = asyncio.create_task(
            run_frontend(
                boot,
                None,
                {"host": "127.0.0.1", "bound_port": port},
                fe_ch,
                server_builder=_orphan_fail_builder,
            )
        )
        try:
            assert (await asyncio.to_thread(_recv_msg, sup_ch))["type"] == "http_listening"
            assert sup_ch.send_raw(msg_engine_state("READY"))
            assert await asyncio.to_thread(builder_started_evt.wait, 5.0)
            assert sup_ch.send_raw(msg_drain(200))
            # Let drain cancel attach_task before releasing builder to trigger orphan shutdown.
            await asyncio.sleep(0.05)
            builder_release_evt.set()
            return await asyncio.wait_for(task, timeout=5.0)
        finally:
            builder_release_evt.set()
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    try:
        rc = asyncio.run(_run_orphan_fail())
        assert orphan_shutdown_ran.is_set()
        assert rc == 1
    finally:
        sup_ch.close()
        fe_ch.close()

    # 3d. Synchronous blocking call inside lifespan teardown (e.g. OpenAIServer's
    #     synchronous generator.shutdown()) blocks the event loop; the OS-thread
    #     lifespan watchdog must still fire instead of hanging forever.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    unblock_sync_lifespan = threading.Event()
    lifespan_force_exits: list[int] = []

    def _sync_blocking_lifespan_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        @contextlib.asynccontextmanager
        async def _blocking_lifespan(_app: FastAPI):
            yield
            unblock_sync_lifespan.wait(timeout=10.0)

        return types.SimpleNamespace(
            app=FastAPI(lifespan=_blocking_lifespan)
        ), types.SimpleNamespace(_executor=None, shutdown=lambda: None)

    def _record_lifespan_exit(code: int) -> None:
        lifespan_force_exits.append(code)
        unblock_sync_lifespan.set()

    try:
        with (
            mock.patch.object(gc, "disable", side_effect=lambda: None),
            mock.patch.object(pyfe.os, "_exit", side_effect=_record_lifespan_exit),
        ):
            # 200ms drain timeout -> lifespan_watchdog fires at ~1.2s, well before 5s wait_for.
            asyncio.run(_run_single_drain(_sync_blocking_lifespan_builder, drain_timeout_ms=200))
        assert lifespan_force_exits == [1]
    finally:
        unblock_sync_lifespan.set()
        sup_ch.close()
        fe_ch.close()

    # 4. Unlimited drain followed by control-channel EOF must NOT hang on an in-flight request.
    boot, sup_ch, fe_ch, port = _make_listen_and_channel()
    req_entered = asyncio.Event()
    req_release = asyncio.Event()

    def _slow_req_builder(_b: Any, _c: Any, _cfg: Any) -> tuple[Any, Any]:
        app = FastAPI()

        @app.get("/slow")
        async def _slow() -> dict[str, str]:
            req_entered.set()
            await req_release.wait()
            return {"status": "done"}

        return types.SimpleNamespace(app=app), types.SimpleNamespace(
            _executor=None, shutdown=lambda: None
        )

    async def _run_unlimited_drain_then_eof() -> int:
        task = asyncio.create_task(
            run_frontend(
                boot,
                None,
                {"host": "127.0.0.1", "bound_port": port},
                fe_ch,
                server_builder=_slow_req_builder,
            )
        )
        req_task: asyncio.Task[None] | None = None
        try:
            assert (await asyncio.to_thread(_recv_msg, sup_ch))["type"] == "http_listening"
            assert sup_ch.send_raw(msg_engine_state("READY"))
            assert (await asyncio.to_thread(_recv_msg, sup_ch))["type"] == "runtime_ready"
            assert sup_ch.send_raw(msg_enable_serving())
            # Give event loop a tick so enable_serving flips shell to SERVING.
            await asyncio.sleep(0.05)

            def _do_http_get() -> None:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                try:
                    conn.request("GET", "/slow")
                    with contextlib.suppress(Exception):
                        conn.getresponse().read()
                finally:
                    conn.close()

            req_task = asyncio.create_task(asyncio.to_thread(_do_http_get))
            await asyncio.wait_for(req_entered.wait(), timeout=5.0)

            # Start unlimited drain while /slow is in-flight.
            assert sup_ch.send_raw(msg_drain(None))
            await asyncio.sleep(0.1)
            assert not task.done(), "unlimited drain must wait while request is still in-flight"

            # Supervisor crashes (EOF) while unlimited drain is active -> must switch to bounded exit.
            sup_ch.close()
            # Keep /slow blocked until frontend exits boundedly; release in finally.
            return await asyncio.wait_for(task, timeout=4.0)
        finally:
            req_release.set()
            if req_task is not None and not req_task.done():
                req_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await req_task
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    force_exits: list[int] = []
    try:
        with (
            mock.patch.object(gc, "disable", side_effect=lambda: None),
            mock.patch.object(pyfe.os, "_exit", side_effect=force_exits.append),
        ):
            asyncio.run(_run_unlimited_drain_then_eof())
        assert force_exits == []
    finally:
        sup_ch.close()
        fe_ch.close()


@pytest.mark.cpu_only
def test_proc_manager_unlimited_drain_breaks_on_second_signal_or_lost_contact() -> None:
    """Unlimited drain: pre-existing 2nd signal, per-lane EOF isolation, fatal_error, engine_fatal."""
    from tensorrt_llm.serve._supervised import proc_manager as pm_mod
    from tensorrt_llm.serve._supervised.proc_manager import _EngineSlot, _FrontendSlot
    from tensorrt_llm.serve._supervised.protocol import msg_engine_fatal, msg_fatal_error

    def _make_stub_pm() -> ProcManager:
        spec = SupervisorSpec(
            instance_id="unlimited-drain-guard",
            mode="external_grpc",
            frontend_kind="python",
            frontend_cmd=["/bin/true"],
            num_frontends=1,
            host="127.0.0.1",
            port=0,
            grpc_target="127.0.0.1:50051",
            drain_timeout_ms=None,
            kill_grace_s=0.1,
        )
        return ProcManager(spec)

    # 1. Two signals arriving BEFORE _shutdown_all must break unlimited drain immediately.
    pm1 = _make_stub_pm()
    p_sock1, c_sock1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = 0
        slot1 = _FrontendSlot(
            lane_id=0, proc=fake_proc, pgid=999991, channel=ControlChannel(p_sock1)
        )
        pm1._frontends = [slot1]
        pm1._stop_signal_count = 2
        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "sleep", side_effect=AssertionError("must not sleep")),
        ):
            pm1._shutdown_all(drain_timeout_ms=None)
        assert slot1.drain_sent is True
    finally:
        pm1._selector.close()
        p_sock1.close()
        c_sock1.close()

    # 2a. Two frontends: lane 0 closes control channel and exits cleanly early -> MUST NOT
    #     truncate lane 1's unlimited drain (which finishes at t=6.0s > 2.0s) or flag error.
    pm_multi = _make_stub_pm()
    p_l0, c_l0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p_l1, c_l1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fake_clock_m = [0.0]
        l0_proc = mock.MagicMock()
        l0_proc.poll.side_effect = lambda: 0 if fake_clock_m[0] >= 1.0 else None
        l0_proc.wait.return_value = 0
        l1_proc = mock.MagicMock()
        l1_proc.poll.side_effect = lambda: 0 if fake_clock_m[0] >= 6.0 else None
        l1_proc.wait.return_value = 0
        pm_multi._frontends = [
            _FrontendSlot(lane_id=0, proc=l0_proc, pgid=999980, channel=ControlChannel(p_l0)),
            _FrontendSlot(lane_id=1, proc=l1_proc, pgid=999981, channel=ControlChannel(p_l1)),
        ]
        l0_closed = [False]

        def _adv_sleep_m(dt: float) -> None:
            if not l0_closed[0]:
                l0_closed[0] = True
                c_l0.close()
            fake_clock_m[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock_m[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep_m),
        ):
            pm_multi._shutdown_all(drain_timeout_ms=None)
        assert fake_clock_m[0] >= 6.0
        assert pm_multi._teardown_error is False
    finally:
        pm_multi._selector.close()
        for s in (p_l0, c_l0, p_l1, c_l1):
            s.close()

    # 2b. Frontend closing its control channel AFTER receiving drain but staying wedged
    #     must bound wait and flag _teardown_error.
    pm2 = _make_stub_pm()
    p_sock2, c_sock2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fake_proc2 = mock.MagicMock()
        fake_proc2.poll.return_value = None
        fake_proc2.wait.return_value = 0
        slot2 = _FrontendSlot(
            lane_id=0, proc=fake_proc2, pgid=999992, channel=ControlChannel(p_sock2)
        )
        pm2._frontends = [slot2]
        fake_clock = [0.0]
        closed_once = [False]

        def _adv_sleep(dt: float) -> None:
            if not closed_once[0]:
                closed_once[0] = True
                c_sock2.close()
            fake_clock[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep),
        ):
            pm2._shutdown_all(drain_timeout_ms=None)
        assert closed_once[0] is True
        assert fake_clock[0] <= 3.5
        assert pm2._teardown_error is True
    finally:
        pm2._selector.close()
        p_sock2.close()
        c_sock2.close()

    # 3. Frontend sending fatal_error over an OPEN control channel during unlimited drain
    #    must bound wait and set _teardown_error even while the process stays alive.
    pm_fe_fatal = _make_stub_pm()
    p_ff, c_ff = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fake_ff = mock.MagicMock()
        fake_ff.poll.return_value = None
        fake_ff.wait.return_value = 0
        pm_fe_fatal._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_ff, pgid=999995, channel=ControlChannel(p_ff))
        ]
        c_ff_ch = ControlChannel(c_ff)
        fake_clock_ff = [0.0]
        sent_fatal = [False]

        def _adv_sleep_ff(dt: float) -> None:
            if not sent_fatal[0]:
                sent_fatal[0] = True
                assert c_ff_ch.send_raw(msg_fatal_error("runtime", "ENGINE_LOST", "gRPC down"))
            fake_clock_ff[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock_ff[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep_ff),
        ):
            pm_fe_fatal._shutdown_all(drain_timeout_ms=None)
        assert sent_fatal[0] is True
        assert fake_clock_ff[0] <= 3.5
        assert pm_fe_fatal._teardown_error is True
    finally:
        pm_fe_fatal._selector.close()
        p_ff.close()
        c_ff.close()

    # 4. EngineController sending engine_fatal over an OPEN channel during unlimited drain
    #    must bound wait and set _teardown_error; late engine_ready metadata must also be
    #    recorded for teardown without broadcasting READY.
    spec3 = SupervisorSpec(
        instance_id="unlimited-drain-eng-fatal",
        mode="external_grpc",
        frontend_kind="python",
        frontend_cmd=["/bin/true"],
        num_frontends=1,
        host="127.0.0.1",
        port=0,
        grpc_target="127.0.0.1:50051",
        drain_timeout_ms=None,
        engine_shutdown_timeout_ms=100,
        kill_grace_s=0.1,
    )
    pm3 = ProcManager(spec3)
    p_sock3, c_sock3 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pe_sock3, ce_sock3 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        from tensorrt_llm.serve._supervised.protocol import msg_engine_ready

        fake_fe3 = mock.MagicMock()
        fake_fe3.poll.return_value = None
        fake_fe3.wait.return_value = 0
        fake_eng3 = mock.MagicMock()
        fake_eng3.poll.return_value = None
        fake_eng3.wait.return_value = 1
        pm3._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe3, pgid=999993, channel=ControlChannel(p_sock3))
        ]
        pm3._engine = _EngineSlot(proc=fake_eng3, pgid=999994, channel=ControlChannel(pe_sock3))
        ce_ch3 = ControlChannel(ce_sock3)
        c_ch3 = ControlChannel(c_sock3)
        fake_clock3 = [0.0]
        sent_eng_fatal = [False]

        def _adv_sleep3(dt: float) -> None:
            if not sent_eng_fatal[0]:
                sent_eng_fatal[0] = True
                assert ce_ch3.send_raw(
                    msg_engine_ready(
                        "epoch-drain",
                        response_shm_token="tok_drain_123",
                        worker_identities=[{"pid": 424242, "start_time": 99}],
                        expected_worker_count=1,
                    )
                )
                assert ce_ch3.send_raw(msg_engine_fatal("runtime", "WORKER_DIED", "rank 1 died"))
            fake_clock3[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock3[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep3),
        ):
            pm3._shutdown_all(drain_timeout_ms=None)
        assert sent_eng_fatal[0] is True
        assert fake_clock3[0] <= 4.0
        assert pm3._teardown_error is True
        assert pm3._response_shm_token == "tok_drain_123"
        assert pm3._engine_worker_identities == [(424242, 99)]
        assert pm3._engine_worker_identities_complete is True
        # Ensure READY was NOT broadcast to the draining frontend.
        fe_msgs = c_ch3.read_messages()
        assert all(m.get("type") != "engine_state" for m in fe_msgs)
    finally:
        pm3._selector.close()
        p_sock3.close()
        c_sock3.close()
        pe_sock3.close()
        ce_sock3.close()

    # 5. Fast non-zero frontend exit (even without fatal_error) during unlimited drain
    #    must immediately bound sibling lanes instead of hanging forever.
    pm4 = _make_stub_pm()
    p4_0, c4_0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p4_1, c4_1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fe4_0_rc: list[int | None] = [None]
        fake_fe4_0 = mock.MagicMock()
        fake_fe4_0.poll.side_effect = lambda: fe4_0_rc[0]
        fake_fe4_0.wait.return_value = 1
        fake_fe4_1 = mock.MagicMock()
        fake_fe4_1.poll.return_value = None
        fake_fe4_1.wait.return_value = 0
        pm4._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe4_0, pgid=999995, channel=ControlChannel(p4_0)),
            _FrontendSlot(lane_id=1, proc=fake_fe4_1, pgid=999996, channel=ControlChannel(p4_1)),
        ]
        fake_clock4 = [0.0]

        def _adv_sleep4(dt: float) -> None:
            fake_clock4[0] += max(dt, 0.5)
            if fake_clock4[0] >= 0.5 and fe4_0_rc[0] is None:
                fe4_0_rc[0] = 1

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock4[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep4),
        ):
            pm4._shutdown_all(drain_timeout_ms=None)
        assert fake_clock4[0] <= 3.5
        assert pm4._teardown_error is True
    finally:
        pm4._selector.close()
        p4_0.close()
        c4_0.close()
        p4_1.close()
        c4_1.close()

    # 6. Race-window coverage: (a) frontend sends fatal_error and exits with rc=0 on the same
    #    poll() tick must still bound sibling lane's unlimited drain and set _teardown_error;
    #    (b) EngineController sending late engine_ready during Step 2 (after last frontend
    #    already exited) must still record response_shm_token and worker_identities.
    pm5 = _make_stub_pm()
    p5_0, c5_0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p5_1, c5_1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c5_0_ch = ControlChannel(c5_0)
        fe5_0_exited = [False]

        def _fe5_0_poll() -> int | None:
            if not fe5_0_exited[0]:
                fe5_0_exited[0] = True
                assert c5_0_ch.send_raw(
                    msg_fatal_error("runtime", "LOST", "fast fatal before rc=0")
                )
            return 0

        fake_fe5_0 = mock.MagicMock()
        fake_fe5_0.poll.side_effect = _fe5_0_poll
        fake_fe5_0.wait.return_value = 0
        fake_fe5_1 = mock.MagicMock()
        fake_fe5_1.poll.return_value = None
        fake_fe5_1.wait.return_value = 0
        pm5._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe5_0, pgid=999997, channel=ControlChannel(p5_0)),
            _FrontendSlot(lane_id=1, proc=fake_fe5_1, pgid=999998, channel=ControlChannel(p5_1)),
        ]
        fake_clock5 = [0.0]

        def _adv_sleep5(dt: float) -> None:
            fake_clock5[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock5[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep5),
        ):
            pm5._shutdown_all(drain_timeout_ms=None)
        assert fake_clock5[0] <= 3.5
        assert pm5._teardown_error is True
    finally:
        pm5._selector.close()
        p5_0.close()
        c5_0.close()
        p5_1.close()
        c5_1.close()

    pm6 = ProcManager(spec3)
    p6_fe, c6_fe = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p6_eng, c6_eng = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        from tensorrt_llm.serve._supervised.protocol import msg_engine_ready

        c6_eng_ch = ControlChannel(c6_eng)
        eng6_sent_ready = [False]

        def _eng6_poll() -> int | None:
            if not eng6_sent_ready[0]:
                eng6_sent_ready[0] = True
                assert c6_eng_ch.send_raw(
                    msg_engine_ready(
                        "epoch-step2",
                        response_shm_token="tok_step2_456",
                        worker_identities=[{"pid": 535353, "start_time": 77}],
                        expected_worker_count=1,
                    )
                )
            return 0

        fake_fe6 = mock.MagicMock()
        fake_fe6.poll.return_value = 0
        fake_fe6.wait.return_value = 0
        fake_eng6 = mock.MagicMock()
        fake_eng6.poll.side_effect = _eng6_poll
        fake_eng6.wait.return_value = 0
        pm6._frontends = [
            _FrontendSlot(
                lane_id=0,
                proc=fake_fe6,
                pgid=999999,
                channel=ControlChannel(p6_fe),
                exited=True,
                returncode=0,
            )
        ]
        pm6._engine = _EngineSlot(proc=fake_eng6, pgid=999990, channel=ControlChannel(p6_eng))
        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod, "_check_verified_worker_state", return_value="dead"),
        ):
            pm6._shutdown_all(drain_timeout_ms=None)
        assert pm6._response_shm_token == "tok_step2_456"
        assert pm6._engine_worker_identities == [(535353, 77)]
        assert pm6._engine_worker_identities_complete is True
    finally:
        pm6._selector.close()
        p6_fe.close()
        c6_fe.close()
        p6_eng.close()
        c6_eng.close()

    # 7a. _step_events() handoff race: _stop_requested=True and frontend sends fatal_error
    #     then exits with rc=0 before _shutdown_all() starts -> channel stays readable so
    #     _shutdown_all(drain_timeout_ms=None) bounds sibling lane and flags _teardown_error.
    pm7a = _make_stub_pm()
    p7a_0, c7a_0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p7a_1, c7a_1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c7a_0_ch = ControlChannel(c7a_0)

        def _exit0_after_stop() -> int:
            pm7a._stop_requested = True
            assert c7a_0_ch.send_raw(msg_fatal_error("runtime", "LOST", "lost before shutdown"))
            c7a_0_ch.close()
            return 0

        fake_fe7a_0 = mock.MagicMock()
        fake_fe7a_0.poll.side_effect = _exit0_after_stop
        fake_fe7a_0.wait.return_value = 0
        fake_fe7a_1 = mock.MagicMock()
        fake_fe7a_1.poll.return_value = None
        fake_fe7a_1.wait.return_value = 0
        pm7a._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe7a_0, pgid=999981, channel=ControlChannel(p7a_0)),
            _FrontendSlot(lane_id=1, proc=fake_fe7a_1, pgid=999982, channel=ControlChannel(p7a_1)),
        ]
        pm7a._phase = "SERVING"
        pm7a._step_events(0)
        assert pm7a._frontends[0].exited is True
        assert pm7a._frontends[0].channel.closed is False
        fake_clock7a = [0.0]

        def _adv_sleep7a(dt: float) -> None:
            fake_clock7a[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock7a[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep7a),
        ):
            pm7a._shutdown_all(drain_timeout_ms=None)
        assert fake_clock7a[0] <= 3.5
        assert pm7a._teardown_error is True
    finally:
        pm7a._selector.close()
        p7a_0.close()
        c7a_0.close()
        p7a_1.close()
        c7a_1.close()

    # 7b. PGID wait during frontend teardown + 7c. Peer sends engine_ready and closes socket
    #     right before send_raw(msg_engine_shutdown) fails -> metadata must still be preserved.
    for variant in ("pgid_wait", "send_fail"):
        pm7 = ProcManager(spec3)
        p7_fe, c7_fe = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        p7_eng, c7_eng = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            c7_eng_ch = ControlChannel(c7_eng)
            p7_eng_ch = ControlChannel(p7_eng)
            eng7_polls = [0]
            send_results: list[bool] = []

            def _send_final_ready() -> None:
                assert c7_eng_ch.send_raw(
                    msg_engine_ready(
                        "epoch-7",
                        response_shm_token=f"tok_{variant}",
                        worker_identities=[{"pid": 616161, "start_time": 88}],
                        expected_worker_count=1,
                    )
                )
                c7_eng_ch.close()

            if variant == "send_fail":
                real_send_raw = p7_eng_ch.send_raw

                def _race_send_raw(data: bytes, **kwargs: Any) -> bool:
                    # Inject peer's final engine_ready + close right before send_raw runs.
                    _send_final_ready()
                    ok = real_send_raw(data, **kwargs)
                    send_results.append(ok)
                    return ok

                p7_eng_ch.send_raw = _race_send_raw  # type: ignore[method-assign]

            def _eng7_poll() -> int | None:
                eng7_polls[0] += 1
                if eng7_polls[0] == 1:
                    return None
                if variant == "pgid_wait" and eng7_polls[0] == 2:
                    _send_final_ready()
                return 0

            fake_fe7 = mock.MagicMock()
            fake_fe7.poll.return_value = 0
            fake_fe7.wait.return_value = 0
            fake_eng7 = mock.MagicMock()
            fake_eng7.poll.side_effect = _eng7_poll
            fake_eng7.wait.return_value = 0
            pm7._frontends = [
                _FrontendSlot(
                    lane_id=0,
                    proc=fake_fe7,
                    pgid=999983,
                    channel=ControlChannel(p7_fe),
                    exited=(variant == "send_fail"),
                    returncode=0 if variant == "send_fail" else None,
                )
            ]
            pm7._engine = _EngineSlot(proc=fake_eng7, pgid=999984, channel=p7_eng_ch)
            with (
                mock.patch.object(
                    pm_mod,
                    "_pgid_is_alive",
                    side_effect=lambda pgid: (
                        variant == "pgid_wait" and pgid == 999983 and eng7_polls[0] == 1
                    ),
                ),
                mock.patch.object(pm_mod, "_signal_pgid", return_value=None),
                mock.patch.object(pm_mod, "_check_verified_worker_state", return_value="dead"),
            ):
                pm7._shutdown_all(drain_timeout_ms=None)
            if variant == "send_fail":
                assert send_results == [False]
                assert pm7._engine.shutdown_sent is False
                assert p7_eng_ch.poisoned is True
            assert pm7._response_shm_token == f"tok_{variant}"
            assert pm7._engine_worker_identities == [(616161, 88)]
            assert pm7._engine_worker_identities_complete is True
        finally:
            pm7._selector.close()
            p7_fe.close()
            c7_fe.close()
            p7_eng.close()
            c7_eng.close()

    # 7d. Stop signal arriving inside _unregister_channel() during _poll_children() must NOT
    #     skip _trigger_failure() after closing the channel; failure is recorded and drain bounded.
    pm7d = _make_stub_pm()
    p7d_0, c7d_0 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p7d_1, c7d_1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c7d_0_ch = ControlChannel(c7d_0)

        def _exit0_before_unreg() -> int:
            assert c7d_0_ch.send_raw(msg_fatal_error("runtime", "LOST", "lost before unreg"))
            c7d_0_ch.close()
            return 0

        fake_fe7d_0 = mock.MagicMock()
        fake_fe7d_0.poll.side_effect = _exit0_before_unreg
        fake_fe7d_0.wait.return_value = 0
        fake_fe7d_1 = mock.MagicMock()
        fake_fe7d_1.poll.return_value = None
        fake_fe7d_1.wait.return_value = 0
        pm7d._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe7d_0, pgid=999985, channel=ControlChannel(p7d_0)),
            _FrontendSlot(lane_id=1, proc=fake_fe7d_1, pgid=999986, channel=ControlChannel(p7d_1)),
        ]
        pm7d._phase = "SERVING"
        orig_unregister = pm7d._selector.unregister

        def _stop_during_unregister(fd: int) -> Any:
            pm7d._stop_requested = True
            pm7d._stop_signal_count = 1
            return orig_unregister(fd)

        with mock.patch.object(pm7d._selector, "unregister", side_effect=_stop_during_unregister):
            pm7d._step_events(0)
        assert pm7d._phase == "FAILED"
        assert pm7d._exit_code == 1
        fake_clock7d = [0.0]

        def _adv_sleep7d(dt: float) -> None:
            fake_clock7d[0] += max(dt, 0.5)

        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock7d[0]),
            mock.patch.object(pm_mod.time, "sleep", side_effect=_adv_sleep7d),
        ):
            pm7d._shutdown_all(drain_timeout_ms=None)
        assert fake_clock7d[0] <= 3.5
    finally:
        pm7d._selector.close()
        p7d_0.close()
        c7d_0.close()
        p7d_1.close()
        c7d_1.close()

    # 7e. EngineController EOF racing with stop signal during _unregister_channel(), AND
    #     EngineController unexpected exit after sending final engine_ready must both
    #     prevent unbounded drain and preserve worker/SHM metadata.
    pm7e = ProcManager(spec3)
    p7e_fe, c7e_fe = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p7e_eng, c7e_eng = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        fake_fe7e = mock.MagicMock()
        fake_fe7e.poll.return_value = None
        fake_fe7e.wait.return_value = 0
        fake_eng7e = mock.MagicMock()
        fake_eng7e.poll.return_value = None
        fake_eng7e.wait.return_value = 0
        pm7e._frontends = [
            _FrontendSlot(lane_id=0, proc=fake_fe7e, pgid=999987, channel=ControlChannel(p7e_fe))
        ]
        pm7e._engine = _EngineSlot(proc=fake_eng7e, pgid=999988, channel=ControlChannel(p7e_eng))
        pm7e._phase = "SERVING"
        c7e_eng.close()
        orig_unreg_7e = pm7e._selector.unregister

        def _stop_on_eng_unreg(fd: int) -> Any:
            pm7e._stop_requested = True
            pm7e._stop_signal_count = 1
            return orig_unreg_7e(fd)

        with mock.patch.object(pm7e._selector, "unregister", side_effect=_stop_on_eng_unreg):
            pm7e._handle_engine_channel(pm7e._engine)
        assert pm7e._phase == "FAILED"
        assert pm7e._exit_code == 1
        fake_clock7e = [0.0]
        with (
            mock.patch.object(pm_mod, "_pgid_is_alive", return_value=False),
            mock.patch.object(pm_mod.time, "monotonic", side_effect=lambda: fake_clock7e[0]),
            mock.patch.object(
                pm_mod.time,
                "sleep",
                side_effect=lambda dt: fake_clock7e.__setitem__(0, fake_clock7e[0] + max(dt, 0.5)),
            ),
        ):
            pm7e._shutdown_all(drain_timeout_ms=None)
        assert fake_clock7e[0] <= 4.0
        assert pm7e._teardown_error is True
    finally:
        pm7e._selector.close()
        p7e_fe.close()
        c7e_fe.close()
        p7e_eng.close()
        c7e_eng.close()

    pm7f = ProcManager(spec3)
    p7f_eng, c7f_eng = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        c7f_eng_ch = ControlChannel(c7f_eng)

        def _eng7f_crash_after_ready() -> int:
            assert c7f_eng_ch.send_raw(
                msg_engine_ready(
                    "epoch-7f",
                    response_shm_token="tok_crash_7f",
                    worker_identities=[{"pid": 717171, "start_time": 66}],
                    expected_worker_count=1,
                )
            )
            c7f_eng_ch.close()
            return 1

        fake_eng7f = mock.MagicMock()
        fake_eng7f.poll.side_effect = _eng7f_crash_after_ready
        pm7f._engine = _EngineSlot(proc=fake_eng7f, pgid=999989, channel=ControlChannel(p7f_eng))
        pm7f._phase = "STARTING"
        pm7f._step_events(0)
        assert pm7f._phase == "FAILED"
        assert pm7f._response_shm_token == "tok_crash_7f"
        assert pm7f._engine_worker_identities == [(717171, 66)]
        assert pm7f._engine_worker_identities_complete is True
    finally:
        pm7f._selector.close()
        p7f_eng.close()
        c7f_eng.close()
