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
"""Single-GPU E2E tests for ``trtllm-serve --engine-endpoint`` over ``trtllm.engine.v1`` gRPC.

Covers two single-GPU deployment topologies using a test-internal programmatic
``EngineGrpcServer(llm=PyTorchLLM(...))`` engine host:

- E2E-1 (external endpoint full API + parity): test-internal ``EngineGrpcServer``
  coupled to ``trtllm-serve <model> --engine-endpoint <addr> --num_serve_frontends 2``
  serving ``/health``, ``/server_info``, ``/v1/completions`` (non-streaming &
  streaming), ``/v1/chat/completions`` (non-streaming & streaming),
  ``/v1/responses``, ``/v1/messages``, logprobs / echo / stop trimming / sparse
  ``logit_bias`` / ``n=2``, ``/metrics``, ``X-TRTLLM-return-metrics: 1``,
  mid-stream client disconnect cancellation, Plan A ``thinking_token_budget``
  truncation + continuation, and greedy parity against default ZMQ.
- E2E-2 (separated deployment + CPU-only multi-frontend): test-internal
  ``EngineGrpcServer`` coupled to a CPU-only (``CUDA_VISIBLE_DEVICES=""``)
  multi-frontend ``trtllm-serve <model> --engine-endpoint ... --num_serve_frontends 2``
  with ``--num_postprocess_workers 2``, concurrent streaming + non-streaming
  requests across both frontends, zero GPU compute contexts on frontend
  processes, and clean ``SIGTERM`` shutdown.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import psutil
import pytest
import requests
import yaml
from test_common.llm_data import llm_models_root

from tensorrt_llm._utils import get_free_port
from tensorrt_llm.contracts.engine.v1 import bindings as engine_pb
from tensorrt_llm.contracts.engine.v1 import grpc_stubs as engine_grpc_stubs
from tensorrt_llm.executor.grpc.native_server import is_native_available
from tensorrt_llm.serve import perf_metrics

pytestmark = pytest.mark.threadleak(enabled=False)

_HOST = "127.0.0.1"
_SERVER_START_TIMEOUT_S = 240.0
_REQUEST_TIMEOUT_S = 120.0
_SHUTDOWN_GRACE_S = 30.0
_ANTHROPIC_HEADERS: dict[str, str] = {
    "content-type": "application/json",
    "anthropic-version": "2023-06-01",
    "x-api-key": "test-key",
}
# Qwen3-0.6B is standard across pre-merge l0_a100 tests and supports reasoning
# (`<think>`/`</think>`) for Plan A `thinking_token_budget` plus `/v1/responses`
# and `/v1/messages`; fall back to TinyLlama-1.1B if only that checkpoint exists.
_PREFERRED_MODELS: tuple[tuple[str, bool], ...] = (
    ("Qwen3/Qwen3-0.6B", True),
    ("llama-models-v2/TinyLlama-1.1B-Chat-v1.0", False),
)


def _resolve_model() -> tuple[str, bool]:
    """Return ``(model_path, is_qwen3_reasoning_model)`` from ``LLM_MODELS_ROOT``."""
    engine_dir = os.environ.get("LLM_ENGINE_DIR")
    if engine_dir:
        return engine_dir, "qwen3" in engine_dir.lower()

    models_root = llm_models_root()
    for rel_path, is_qwen3 in _PREFERRED_MODELS:
        candidate = models_root / rel_path
        if candidate.exists():
            return str(candidate), is_qwen3
    # Default to the primary pre-merge path even if not pre-populated locally so
    # CI error messages point at the canonical checkpoint name.
    return str(models_root / _PREFERRED_MODELS[0][0]), _PREFERRED_MODELS[0][1]


def _reserve_free_port() -> int:
    """Return an ephemeral loopback TCP port."""
    try:
        return int(get_free_port())
    except OSError:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((_HOST, 0))
            return int(sock.getsockname()[1])


def _read_log_tail(log_path: Path, max_chars: int = 4000) -> str:
    if not log_path.is_file():
        return "<no log file>"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:] if len(text) > max_chars else text


class _ManagedSubprocess:
    """Spawn a subprocess in its own process group with deterministic teardown."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str],
        log_path: Path,
    ) -> None:
        self.cmd = list(cmd)
        self.log_path = log_path
        self._log_file = log_path.open("w+", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.cmd,
            env=dict(env),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    @property
    def pid(self) -> int:
        return self.proc.pid

    def poll(self) -> int | None:
        return self.proc.poll()

    def collect_descendants(self) -> list[psutil.Process]:
        try:
            parent = psutil.Process(self.proc.pid)
        except psutil.NoSuchProcess:
            return []
        try:
            return parent.children(recursive=True)
        except psutil.Error:
            return []

    def terminate(
        self,
        *,
        grace_s: float = _SHUTDOWN_GRACE_S,
        check_clean: bool = False,
        signal_parent_only: bool = False,
    ) -> None:
        """Send SIGTERM and verify clean exit.

        When ``signal_parent_only=True``, SIGTERM is sent only to the top-level
        parent process (``self.proc.terminate()``) so managed launchers and
        multi-frontend groups must tear down their own child processes instead
        of relying on ``os.killpg`` masking leaks. Process-group ``SIGKILL`` is
        still used as a safety fallback on timeout.
        """
        if self.proc is None:
            return
        descendants = self.collect_descendants()
        exit_code: int | None = self.proc.poll()
        timed_out = False
        if exit_code is None:
            try:
                if signal_parent_only:
                    self.proc.terminate()
                else:
                    os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                exit_code = self.proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10.0)

        # Wait briefly for process-group descendants to reap, then clean up any survivors.
        deadline = time.monotonic() + 5.0
        alive: list[psutil.Process] = []
        while time.monotonic() < deadline:
            alive = [p for p in descendants if _is_process_alive(p)]
            if not alive:
                break
            time.sleep(0.1)

        if alive and not check_clean:
            for child in alive:
                try:
                    child.kill()
                except psutil.Error:
                    pass
            psutil.wait_procs(alive, timeout=5.0)
            alive = [p for p in descendants if _is_process_alive(p)]

        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

        if check_clean:
            assert not timed_out, (
                f"Process {self.cmd} did not exit within {grace_s}s after SIGTERM.\n"
                f"Log tail:\n{_read_log_tail(self.log_path)}"
            )
            allowed_codes = {0, -int(signal.SIGTERM), 128 + int(signal.SIGTERM)}
            assert exit_code in allowed_codes, (
                f"Unexpected exit code {exit_code} after SIGTERM for {self.cmd}.\n"
                f"Log tail:\n{_read_log_tail(self.log_path)}"
            )
            if alive:
                for child in alive:
                    try:
                        child.kill()
                    except psutil.Error:
                        pass
                psutil.wait_procs(alive, timeout=5.0)
                pytest.fail(
                    f"Lingering child processes after SIGTERM for {self.cmd}: "
                    f"{[(p.pid, p.name()) for p in alive]}"
                )


def _is_process_alive(proc: psutil.Process) -> bool:
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _wait_http_health(
    url: str,
    proc: _ManagedSubprocess,
    *,
    timeout_s: float = _SERVER_START_TIMEOUT_S,
) -> None:
    """Poll ``GET <url>/health`` until HTTP 200 or fail early if process exits."""
    deadline = time.monotonic() + timeout_s
    health_url = f"{url}/health"
    last_err: str = ""
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(
                f"Server process exited early with rc={rc} while waiting for {health_url}.\n"
                f"Log tail:\n{_read_log_tail(proc.log_path)}"
            )
        try:
            resp = requests.get(health_url, timeout=5.0)
            if resp.status_code == 200:
                return
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except requests.RequestException as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(
        f"Timed out after {timeout_s}s waiting for {health_url} (last error: {last_err}).\n"
        f"Log tail:\n{_read_log_tail(proc.log_path)}"
    )


def _wait_grpc_health(
    target: str,
    proc: _ManagedSubprocess,
    *,
    timeout_s: float = _SERVER_START_TIMEOUT_S,
) -> None:
    """Poll ``ControlService.Health`` until SERVING or fail early if process exits."""
    deadline = time.monotonic() + timeout_s
    last_err: str = ""
    channel = grpc.insecure_channel(target)
    stub = engine_grpc_stubs.ControlServiceStub(channel)
    try:
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"Engine gRPC process exited early with rc={rc} while waiting for {target}.\n"
                    f"Log tail:\n{_read_log_tail(proc.log_path)}"
                )
            try:
                resp = stub.Health(engine_pb.control_pb2.HealthRequest(), timeout=5.0)
                if resp.state == engine_pb.control_pb2.HEALTH_STATE_SERVING:
                    return
                last_err = f"state={resp.state}"
            except grpc.RpcError as exc:
                last_err = f"{exc.code()}: {exc.details()}"
            time.sleep(0.5)
    finally:
        channel.close()
    raise RuntimeError(
        f"Timed out after {timeout_s}s waiting for gRPC engine at {target} "
        f"(last error: {last_err}).\nLog tail:\n{_read_log_tail(proc.log_path)}"
    )


def _count_tcp_listeners(port: int) -> int:
    return sum(
        1
        for conn in psutil.net_connections(kind="tcp")
        if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port
    )


def _gpu_compute_pids() -> set[int] | None:
    """Return PIDs holding a CUDA compute context via NVML, or None if unavailable."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    try:
        pids: set[int] = set()
        for idx in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                pids.add(int(proc.pid))
        return pids
    except pynvml.NVMLError:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass


def _write_extra_config(tmp_dir: Path, name: str, payload: Mapping[str, object]) -> Path:
    cfg_path = tmp_dir / name
    cfg_path.write_text(yaml.safe_dump(dict(payload)), encoding="utf-8")
    return cfg_path


def _base_serve_env(
    *,
    proto_mode: str | None = None,
    server_impl: str | None = None,
    cuda_visible_devices: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if proto_mode is None:
        env.pop("TLLM_ENGINE_PROTO_MODE", None)
    else:
        env["TLLM_ENGINE_PROTO_MODE"] = proto_mode
    if server_impl is None:
        env.pop("TLLM_ENGINE_GRPC_SERVER_IMPL", None)
    else:
        env["TLLM_ENGINE_GRPC_SERVER_IMPL"] = server_impl
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env.setdefault("TRTLLM_NO_USAGE_STATS", "1")
    return env


_ENGINE_HOST_SCRIPT = textwrap.dedent(
    """\
    from __future__ import annotations

    import argparse
    import asyncio
    import json
    import signal
    import threading
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path
    from types import FrameType

    from tensorrt_llm import LLM as PyTorchLLM
    from tensorrt_llm.executor.grpc.server import EngineGrpcServer

    _SignalHandler = Callable[[int, FrameType | None], object] | int | None


    def _install_signal_handlers(
        signals: Sequence[signal.Signals],
        handler: Callable[[int, FrameType | None], object],
    ) -> dict[signal.Signals, _SignalHandler]:
        previous: dict[signal.Signals, _SignalHandler] = {}
        for sig in signals:
            try:
                previous[sig] = signal.signal(sig, handler)
            except ValueError:
                pass
        return previous


    def _restore_signal_handlers(previous: Mapping[signal.Signals, _SignalHandler]) -> None:
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (TypeError, ValueError):
                pass


    def _resolve_preprocessed_inputs_factory() -> Callable[..., object] | None:
        try:
            from tensorrt_llm.llmapi.llm import PreprocessedInputs
        except (ImportError, ModuleNotFoundError):
            return None
        return PreprocessedInputs


    async def _serve(host: str, port: int, config_path: Path, server_impl: str | None) -> None:
        llm_args: dict[str, object] = json.loads(config_path.read_text(encoding="utf-8"))
        model = str(llm_args["model"])

        stop_event = asyncio.Event()
        startup_cancelled = threading.Event()
        loop = asyncio.get_running_loop()

        def _on_signal(_signum: int, _frame: FrameType | None) -> None:
            startup_cancelled.set()
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                pass

        def _is_cancelled() -> bool:
            return startup_cancelled.is_set() or stop_event.is_set()

        previous_handlers = _install_signal_handlers(
            (signal.SIGTERM, signal.SIGINT),
            _on_signal,
        )

        llm: object | None = None
        server: EngineGrpcServer | None = None
        try:
            if _is_cancelled():
                return
            llm_ctor: Callable[..., object] = PyTorchLLM
            llm = llm_ctor(**llm_args)
            if _is_cancelled():
                return
            server = EngineGrpcServer(
                host=host,
                port=port,
                llm=llm,
                model=model,
                server_impl=server_impl,
                preprocessed_inputs_factory=_resolve_preprocessed_inputs_factory(),
            )
            if _is_cancelled():
                return
            await server.start()
            await stop_event.wait()
        finally:
            startup_cancelled.set()
            try:
                if server is not None:
                    await server.stop()
            finally:
                try:
                    if llm is not None:
                        shutdown = getattr(llm, "shutdown", None)
                        if callable(shutdown):
                            await asyncio.to_thread(shutdown)
                finally:
                    _restore_signal_handlers(previous_handlers)


    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--host", required=True)
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--config", required=True)
        parser.add_argument("--server-impl", default=None)
        args = parser.parse_args()
        coro = _serve(args.host, args.port, Path(args.config), args.server_impl)
        try:
            import uvloop

            uvloop.run(coro)
        except ImportError:
            asyncio.run(coro)


    if __name__ == "__main__":
        main()
    """
)


def _start_test_engine_host(
    tmp_dir: Path,
    *,
    model_path: str,
    port: int,
    server_impl: str,
    log_name: str,
    llm_overrides: Mapping[str, object] | None = None,
) -> _ManagedSubprocess:
    """Launch a test-internal programmatic ``EngineGrpcServer(llm=PyTorchLLM(...))`` subprocess."""
    script_path = tmp_dir / "_test_engine_host.py"
    script_path.write_text(_ENGINE_HOST_SCRIPT, encoding="utf-8")

    llm_args: dict[str, object] = {
        "model": model_path,
        "max_batch_size": 32,
        "max_seq_len": 1024,
        "max_num_tokens": 1024,
        "return_perf_metrics": True,
        "enable_iter_perf_stats": True,
        "kv_cache_config": {"free_gpu_memory_fraction": 0.25},
    }
    if llm_overrides:
        llm_args.update(llm_overrides)

    cfg_path = tmp_dir / f"{Path(log_name).stem}_llm_args.json"
    cfg_path.write_text(json.dumps(llm_args), encoding="utf-8")

    env = _base_serve_env(proto_mode="off", server_impl=server_impl)
    return _ManagedSubprocess(
        [
            sys.executable,
            str(script_path),
            "--host",
            _HOST,
            "--port",
            str(port),
            "--config",
            str(cfg_path),
            "--server-impl",
            server_impl,
        ],
        env=env,
        log_path=tmp_dir / log_name,
    )


def _iter_sse_json(response: requests.Response) -> Iterator[dict[str, object]]:
    """Yield parsed JSON payloads from an OpenAI SSE stream until ``[DONE]``."""
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        if not raw_line.startswith("data:"):
            continue
        data = raw_line[len("data:") :].strip()
        if data == "[DONE]":
            break
        parsed = json.loads(data)
        if isinstance(parsed, dict):
            yield parsed


def _load_tokenizer(model_path: str) -> object | None:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_path)
    except Exception:
        return None


def _pick_bias_token_ids(model_path: str) -> list[int]:
    """Return token IDs for 'Paris' / ' Paris' for deterministic logit_bias testing."""
    tokenizer = _load_tokenizer(model_path)
    if tokenizer is not None:
        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            ids: list[int] = []
            for text in ("Paris", " Paris"):
                encoded = encode(text, add_special_tokens=False)
                if encoded:
                    tok = int(encoded[0])
                    if tok not in ids:
                        ids.append(tok)
            if ids:
                return ids
    return [59604, 12095]


# ---------------------------------------------------------------------------
# E2E-1: Programmatic EngineGrpcServer + trtllm-serve --engine-endpoint (1 GPU)
# ---------------------------------------------------------------------------


class TestExternalEndpointGrpcServeE2E:
    """Single-GPU E2E coverage for programmatic ``EngineGrpcServer`` + ``--engine-endpoint``."""

    @pytest.fixture(scope="class")
    def model_info(self) -> tuple[str, bool]:
        return _resolve_model()

    @pytest.fixture(scope="class")
    def external_endpoint_server(
        self,
        model_info: tuple[str, bool],
        tmp_path_factory: pytest.TempPathFactory,
    ) -> Iterator[tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess]]:
        model_path, is_qwen3 = model_info
        tmp_dir = tmp_path_factory.mktemp("external_endpoint_grpc_e2e")
        eng_port = _reserve_free_port()
        http_port = _reserve_free_port()

        # Require native C++ server when compiled in; fall back to auto otherwise.
        server_impl = "cpp" if is_native_available() else "auto"
        eng_proc = _start_test_engine_host(
            tmp_dir,
            model_path=model_path,
            port=eng_port,
            server_impl=server_impl,
            log_name="engine_host.log",
        )

        fe_cfg = _write_extra_config(
            tmp_dir,
            "frontend_extra.yaml",
            {
                "return_perf_metrics": True,
                "enable_iter_perf_stats": True,
            },
        )
        fe_cmd = [
            "trtllm-serve",
            model_path,
            "--engine-endpoint",
            f"{_HOST}:{eng_port}",
            "--host",
            _HOST,
            "--port",
            str(http_port),
            "--num_serve_frontends",
            "2",
            "--extra_llm_api_options",
            str(fe_cfg),
        ]
        if is_qwen3:
            fe_cmd.extend(["--reasoning_parser", "qwen3", "--tool_parser", "qwen3"])

        fe_proc: _ManagedSubprocess | None = None
        base_url = f"http://{_HOST}:{http_port}"
        started_ok = False
        try:
            _wait_grpc_health(f"{_HOST}:{eng_port}", eng_proc)
            fe_env = _base_serve_env(proto_mode="off")
            fe_proc = _ManagedSubprocess(
                fe_cmd,
                env=fe_env,
                log_path=tmp_dir / "frontend.log",
            )
            _wait_http_health(base_url, fe_proc)
            # Wait until both SO_REUSEPORT frontends are bound on http_port.
            deadline = time.monotonic() + 60.0
            while _count_tcp_listeners(http_port) < 2:
                assert time.monotonic() < deadline, (
                    f"Expected 2 listeners on frontend port {http_port}, "
                    f"got {_count_tcp_listeners(http_port)}.\n"
                    f"Log tail:\n{_read_log_tail(fe_proc.log_path)}"
                )
                time.sleep(0.25)
            started_ok = True
            yield base_url, model_path, is_qwen3, fe_proc, eng_proc
        finally:
            try:
                if fe_proc is not None:
                    fe_proc.terminate(
                        grace_s=_SHUTDOWN_GRACE_S,
                        check_clean=started_ok,
                        signal_parent_only=True,
                    )
            finally:
                eng_proc.terminate(
                    grace_s=_SHUTDOWN_GRACE_S,
                    check_clean=started_ok,
                    signal_parent_only=True,
                )

    def test_health_and_server_info(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
    ) -> None:
        base_url, _, _, _, eng_proc = external_endpoint_server
        health = requests.get(f"{base_url}/health", timeout=15.0)
        assert health.status_code == 200, health.text

        info_resp = requests.get(f"{base_url}/server_info", timeout=15.0)
        assert info_resp.status_code == 200, info_resp.text
        info = info_resp.json()
        assert isinstance(info, dict), info
        engine_block = info.get("engine")
        assert isinstance(engine_block, dict), (
            f"Expected /server_info to contain gRPC 'engine' block, got: {info}"
        )
        assert engine_block.get("kind") == "trtllm.engine.v1", (
            f"Unexpected engine.kind in /server_info: {info}"
        )
        assert engine_block.get("transport") == "tcp", (
            f"Expected engine.transport='tcp' in /server_info: {info}"
        )
        assert engine_block.get("connected") is True, (
            f"Expected engine.connected=True in /server_info: {info}"
        )
        # Default /server_info must not leak raw internal endpoint or BlobService session_id.
        assert "endpoint" not in engine_block, f"Unexpected raw endpoint in /server_info: {info}"
        assert "session_id" not in engine_block, (
            f"Unexpected session_id leak in /server_info: {info}"
        )

        if is_native_available():
            host_build = str(engine_block.get("host_build", ""))
            engine_build = str(engine_block.get("engine_build", ""))
            log_text = _read_log_tail(eng_proc.log_path, max_chars=16000)
            assert (
                "cpp" in host_build.lower()
                or "cpp" in engine_build.lower()
                or "impl=cpp" in log_text
            ), (
                f"Native C++ engine_service is available, expected C++ gRPC backend; "
                f"engine={engine_block}, log_tail={log_text[-1000:]}"
            )

    def test_http_endpoints_smoke(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
    ) -> None:
        """Exercise /v1/completions, /v1/chat/completions, /v1/responses, and /v1/messages."""
        base_url, model_path, _, _, _ = external_endpoint_server

        # 1. /v1/completions non-streaming
        comp = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0.0,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert comp.status_code == 200, comp.text
        comp_body = comp.json()
        assert comp_body["choices"] and comp_body["choices"][0]["text"]
        assert comp_body["usage"]["completion_tokens"] > 0

        # 2. /v1/completions streaming
        comp_stream = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "The capital of France is",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": True,
            },
            stream=True,
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert comp_stream.status_code == 200, comp_stream.text
        stream_chunks = list(_iter_sse_json(comp_stream))
        comp_stream.close()
        assert stream_chunks, "Expected non-empty SSE chunks from /v1/completions"
        stream_text = "".join(
            str(choice.get("text", ""))
            for chunk in stream_chunks
            for choice in (chunk.get("choices") or [])
            if isinstance(choice, dict)
        )
        assert stream_text == comp_body["choices"][0]["text"]

        # 3. /v1/chat/completions non-streaming
        chat = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model_path,
                "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
                "max_tokens": 16,
                "temperature": 0.0,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert chat.status_code == 200, chat.text
        chat_body = chat.json()
        chat_msg = chat_body["choices"][0]["message"]
        assert chat_msg.get("content") or chat_msg.get("reasoning_content")

        # 4. /v1/chat/completions streaming
        chat_stream = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model_path,
                "messages": [{"role": "user", "content": "Count from 1 to 3."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": True,
            },
            stream=True,
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert chat_stream.status_code == 200, chat_stream.text
        chat_chunks = list(_iter_sse_json(chat_stream))
        chat_stream.close()
        assert chat_chunks, "Expected non-empty SSE chunks from /v1/chat/completions"
        chat_stream_text = "".join(
            str(delta.get("content") or "") + str(delta.get("reasoning_content") or "")
            for chunk in chat_chunks
            for choice in (chunk.get("choices") or [])
            if isinstance(choice, dict)
            for delta in [choice.get("delta")]
            if isinstance(delta, dict)
        )
        assert chat_stream_text

        # 5. /v1/responses basic non-streaming
        resp = requests.post(
            f"{base_url}/v1/responses",
            json={
                "model": model_path,
                "input": "Say hi.",
                "max_output_tokens": 16,
                "temperature": 0.0,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert resp.status_code == 200, resp.text
        resp_body = resp.json()
        assert resp_body.get("object") == "response"
        assert resp_body.get("output"), resp_body

        # 6. /v1/messages (Anthropic Messages API) basic smoke
        msg_resp = requests.post(
            f"{base_url}/v1/messages",
            headers=_ANTHROPIC_HEADERS,
            json={
                "model": model_path,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Say hello."}],
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert msg_resp.status_code == 200, msg_resp.text
        msg_body = msg_resp.json()
        assert msg_body.get("type") == "message"
        assert msg_body.get("role") == "assistant"
        assert msg_body.get("content")

    def test_sampling_features_and_metrics(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
    ) -> None:
        """Check logprobs, echo, stop trimming, logit_bias, n=2, /metrics, and A3 headers."""
        base_url, model_path, _, _, _ = external_endpoint_server

        # 1. logprobs + echo + X-TRTLLM-return-metrics: 1 (A3 Server-Timing / Step-Metrics)
        prompt = "Hello, my name is"
        lp_resp = requests.post(
            f"{base_url}/v1/completions",
            headers={perf_metrics.RETURN_METRICS_HEADER: "1"},
            json={
                "model": model_path,
                "prompt": prompt,
                "max_tokens": 6,
                "temperature": 0.0,
                "logprobs": 2,
                "echo": True,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert lp_resp.status_code == 200, lp_resp.text
        lp_body = lp_resp.json()
        choice = lp_body["choices"][0]
        assert choice["text"].startswith(prompt), choice["text"]
        assert choice["logprobs"] is not None
        assert len(choice["logprobs"]["tokens"]) > 0
        assert len(choice["logprobs"]["token_logprobs"]) == len(choice["logprobs"]["tokens"])
        assert lp_resp.headers.get(perf_metrics.SERVER_TIMING_HEADER), lp_resp.headers
        assert lp_resp.headers.get(perf_metrics.START_END_TIME_HEADER), lp_resp.headers
        assert lp_resp.headers.get(perf_metrics.STEP_METRICS_HEADER), lp_resp.headers

        # 2. Stop string trimming
        baseline = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "One, two, three, four,",
                "max_tokens": 12,
                "temperature": 0.0,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert baseline.status_code == 200, baseline.text
        base_text = baseline.json()["choices"][0]["text"]
        # Pick a substring produced by the greedy baseline as a deterministic stop marker.
        stop_marker = next((tok for tok in base_text.split() if len(tok) >= 2), base_text[:2])
        assert stop_marker, (
            f"Expected non-empty greedy baseline stop marker, got text={base_text!r}"
        )
        stopped = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "One, two, three, four,",
                "max_tokens": 12,
                "temperature": 0.0,
                "stop": [stop_marker],
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert stopped.status_code == 200, stopped.text
        stopped_choice = stopped.json()["choices"][0]
        assert stop_marker not in stopped_choice["text"], stopped_choice
        assert stopped_choice["finish_reason"] == "stop"

        # 3. Sparse logit_bias (positive bias forces token, negative suppresses it)
        bias_ids = _pick_bias_token_ids(model_path)
        pos_resp = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "The capital of France is",
                "max_tokens": 4,
                "temperature": 0.0,
                "logit_bias": {str(tid): 80 for tid in bias_ids},
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert pos_resp.status_code == 200, pos_resp.text
        assert "Paris" in pos_resp.json()["choices"][0]["text"], pos_resp.json()

        neg_resp = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "The capital of France is",
                "max_tokens": 4,
                "temperature": 0.0,
                "logit_bias": {str(tid): -80 for tid in bias_ids},
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert neg_resp.status_code == 200, neg_resp.text
        assert "Paris" not in neg_resp.json()["choices"][0]["text"], neg_resp.json()

        # 4. Multi-sequence n=2
        n2_resp = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "A quick brown fox",
                "max_tokens": 6,
                "temperature": 0.8,
                "top_p": 0.95,
                "n": 2,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert n2_resp.status_code == 200, n2_resp.text
        n2_choices = n2_resp.json()["choices"]
        assert len(n2_choices) == 2
        assert all(c["text"] for c in n2_choices)

        # 5. /metrics returns iteration stats
        deadline = time.monotonic() + 10.0
        stats_payload: object = []
        while time.monotonic() < deadline:
            m_resp = requests.get(f"{base_url}/metrics", timeout=15.0)
            assert m_resp.status_code == 200, m_resp.text
            stats_payload = m_resp.json()
            if isinstance(stats_payload, list) and stats_payload:
                break
            time.sleep(0.25)
        assert isinstance(stats_payload, list) and stats_payload, (
            f"Expected non-empty iteration stats from /metrics, got {stats_payload!r}"
        )

    def test_mid_stream_disconnect_and_survival(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
    ) -> None:
        """Aborting a streaming HTTP connection mid-stream cancels without harming server."""
        base_url, model_path, _, _, _ = external_endpoint_server

        stream_resp = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "Write a long detailed story about space exploration:",
                "max_tokens": 128,
                "temperature": 0.0,
                "stream": True,
            },
            stream=True,
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert stream_resp.status_code == 200, stream_resp.text
        received = 0
        for _chunk in _iter_sse_json(stream_resp):
            received += 1
            if received >= 2:
                break
        # Drop the TCP connection mid-stream to trigger client-disconnect cancellation.
        stream_resp.close()
        assert received >= 1

        # Server remains healthy and serves subsequent requests cleanly.
        assert requests.get(f"{base_url}/health", timeout=15.0).status_code == 200
        follow_up = requests.post(
            f"{base_url}/v1/completions",
            json={
                "model": model_path,
                "prompt": "2 + 2 =",
                "max_tokens": 8,
                "temperature": 0.0,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert follow_up.status_code == 200, follow_up.text
        assert follow_up.json()["choices"][0]["text"]

    def test_thinking_token_budget_plan_a(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
    ) -> None:
        """Verify Plan A client-side ``thinking_token_budget`` truncation + continuation."""
        base_url, model_path, is_qwen3, _, _ = external_endpoint_server
        if not is_qwen3:
            pytest.skip("Model does not use a reasoning parser for thinking_token_budget")

        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model_path,
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain step by step why 17 * 23 = 391, then give the answer.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "thinking_token_budget": 12,
            },
            timeout=_REQUEST_TIMEOUT_S,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        msg = body["choices"][0]["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        assert content, f"Expected continuation content after thinking_token_budget, got: {body}"
        assert reasoning, (
            f"Expected non-empty reasoning_content under thinking_token_budget, got: {body}"
        )
        tokenizer = _load_tokenizer(model_path)
        assert tokenizer is not None, f"Failed to load tokenizer from {model_path!r}"
        encode = getattr(tokenizer, "encode", None)
        assert callable(encode), f"Tokenizer {type(tokenizer).__name__!r} has no callable encode"
        reasoning_len = len(encode(reasoning, add_special_tokens=False))
        # Allow small boundary overhead around forced closing tag.
        assert reasoning_len <= 20, (
            f"Reasoning exceeded budget (got {reasoning_len} tokens): {reasoning!r}"
        )

    def test_greedy_parity_against_default_zmq(
        self,
        external_endpoint_server: tuple[str, str, bool, _ManagedSubprocess, _ManagedSubprocess],
        tmp_path: Path,
    ) -> None:
        """Compare greedy (temperature=0, max_tokens=16) gRPC output against default ZMQ."""
        base_url, model_path, _, _, _ = external_endpoint_server
        prompt = "The theory of relativity was developed by"

        # Issue 3 identical greedy requests on the gRPC server: request 0 runs cold prefill,
        # requests 1..2 hit the KV prefix cache (cold vs warm prefill can differ in bf16
        # rounding on Blackwell, identically across transports; warm repeats must be exact).
        grpc_outputs: list[str] = []
        for _ in range(3):
            resp = requests.post(
                f"{base_url}/v1/completions",
                json={
                    "model": model_path,
                    "prompt": prompt,
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
                timeout=_REQUEST_TIMEOUT_S,
            )
            assert resp.status_code == 200, resp.text
            grpc_outputs.append(resp.json()["choices"][0]["text"])
        assert grpc_outputs[0]
        assert grpc_outputs[1] == grpc_outputs[2] and grpc_outputs[1]

        # Launch a lightweight ZMQ baseline server (free_gpu_memory_fraction=0.25 coexists
        # comfortably with external_endpoint_server on 1 GPU) and verify exact greedy parity
        # on both cold prefill (request 0) and warm KV-prefix-cache repeat (request 1).
        zmq_port = _reserve_free_port()
        zmq_cfg = _write_extra_config(
            tmp_path,
            "zmq_parity_extra.yaml",
            {"kv_cache_config": {"free_gpu_memory_fraction": 0.25}},
        )
        zmq_proc = _ManagedSubprocess(
            [
                "trtllm-serve",
                model_path,
                "--host",
                _HOST,
                "--port",
                str(zmq_port),
                "--backend",
                "pytorch",
                "--max_batch_size",
                "32",
                "--max_seq_len",
                "1024",
                "--max_num_tokens",
                "1024",
                "--num_serve_frontends",
                "1",
                "--extra_llm_api_options",
                str(zmq_cfg),
            ],
            env=_base_serve_env(proto_mode="off"),
            log_path=tmp_path / "zmq_parity.log",
        )
        zmq_url = f"http://{_HOST}:{zmq_port}"
        try:
            _wait_http_health(zmq_url, zmq_proc)
            zmq_outputs: list[str] = []
            for _ in range(2):
                zmq_resp = requests.post(
                    f"{zmq_url}/v1/completions",
                    json={
                        "model": model_path,
                        "prompt": prompt,
                        "max_tokens": 16,
                        "temperature": 0.0,
                    },
                    timeout=_REQUEST_TIMEOUT_S,
                )
                assert zmq_resp.status_code == 200, zmq_resp.text
                zmq_outputs.append(zmq_resp.json()["choices"][0]["text"])
            assert grpc_outputs[0] == zmq_outputs[0], (
                f"Cold greedy parity mismatch between gRPC ({grpc_outputs[0]!r}) "
                f"and default ZMQ ({zmq_outputs[0]!r})"
            )
            assert grpc_outputs[1] == zmq_outputs[1], (
                f"Warm greedy parity mismatch between gRPC ({grpc_outputs[1]!r}) "
                f"and default ZMQ ({zmq_outputs[1]!r})"
            )
        finally:
            zmq_proc.terminate(check_clean=False)


# ---------------------------------------------------------------------------
# E2E-2: Separated deployment + CPU-only multi-frontend (1 GPU)
# ---------------------------------------------------------------------------


class TestSeparatedMultiFrontendGrpcServeE2E:
    """Single-GPU E2E coverage for programmatic ``EngineGrpcServer`` + 2 CPU frontends."""

    def test_separated_engine_multi_frontend_and_clean_sigterm(
        self,
        tmp_path: Path,
        process_gpu_memory_info_available: bool,
    ) -> None:
        model_path, _ = _resolve_model()
        eng_port = _reserve_free_port()
        http_port = _reserve_free_port()
        num_frontends = 2

        server_impl = "cpp" if is_native_available() else "auto"
        eng_proc = _start_test_engine_host(
            tmp_path,
            model_path=model_path,
            port=eng_port,
            server_impl=server_impl,
            log_name="separated_engine.log",
        )

        fe_proc: _ManagedSubprocess | None = None
        fe_url = f"http://{_HOST}:{http_port}"
        try:
            _wait_grpc_health(f"{_HOST}:{eng_port}", eng_proc)

            fe_env = _base_serve_env(
                proto_mode="off",
                cuda_visible_devices="",
            )
            fe_proc = _ManagedSubprocess(
                [
                    "trtllm-serve",
                    model_path,
                    "--engine-endpoint",
                    f"{_HOST}:{eng_port}",
                    "--host",
                    _HOST,
                    "--port",
                    str(http_port),
                    "--num_serve_frontends",
                    str(num_frontends),
                    "--num_postprocess_workers",
                    "2",
                ],
                env=fe_env,
                log_path=tmp_path / "separated_frontend.log",
            )
            _wait_http_health(fe_url, fe_proc)

            # Wait until both SO_REUSEPORT frontends are bound on http_port.
            deadline = time.monotonic() + 60.0
            while _count_tcp_listeners(http_port) < num_frontends:
                assert time.monotonic() < deadline, (
                    f"Expected {num_frontends} listeners on port {http_port}, "
                    f"got {_count_tcp_listeners(http_port)}.\n"
                    f"Log tail:\n{_read_log_tail(fe_proc.log_path)}"
                )
                time.sleep(0.25)

            # Confirm /server_info reports connected tcp engine without leaking raw endpoint/session_id.
            info_resp = requests.get(f"{fe_url}/server_info", timeout=15.0)
            assert info_resp.status_code == 200, info_resp.text
            info = info_resp.json()
            assert isinstance(info.get("engine"), dict), info
            assert info["engine"].get("kind") == "trtllm.engine.v1", info
            assert info["engine"].get("transport") == "tcp", info
            assert info["engine"].get("connected") is True, info
            assert "endpoint" not in info["engine"], info
            assert "session_id" not in info["engine"], info

            # Send concurrent streaming + non-streaming completions and chat requests
            # across both frontends (fresh connection per request to exercise SO_REUSEPORT).
            def _run_one(idx: int) -> str:
                use_chat = idx % 2 == 0
                stream = idx % 4 >= 2
                with requests.Session() as sess:
                    if use_chat:
                        resp = sess.post(
                            f"{fe_url}/v1/chat/completions",
                            json={
                                "model": model_path,
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": f"Item {idx}: reply with one short word.",
                                    }
                                ],
                                "max_tokens": 12,
                                "temperature": 0.0,
                                "stream": stream,
                            },
                            stream=stream,
                            timeout=_REQUEST_TIMEOUT_S,
                        )
                    else:
                        resp = sess.post(
                            f"{fe_url}/v1/completions",
                            json={
                                "model": model_path,
                                "prompt": f"Request {idx}: the capital of France is",
                                "max_tokens": 12,
                                "temperature": 0.0,
                                "stream": stream,
                            },
                            stream=stream,
                            timeout=_REQUEST_TIMEOUT_S,
                        )
                    assert resp.status_code == 200, f"idx={idx}: {resp.status_code} {resp.text}"
                    if stream:
                        chunks = list(_iter_sse_json(resp))
                        resp.close()
                        assert chunks, f"idx={idx}: empty SSE stream"
                        if use_chat:
                            text = "".join(
                                str(d.get("content") or "") + str(d.get("reasoning_content") or "")
                                for c in chunks
                                for ch in (c.get("choices") or [])
                                if isinstance(ch, dict)
                                for d in [ch.get("delta")]
                                if isinstance(d, dict)
                            )
                        else:
                            text = "".join(
                                str(ch.get("text") or "")
                                for c in chunks
                                for ch in (c.get("choices") or [])
                                if isinstance(ch, dict)
                            )
                        assert text, f"idx={idx}: empty streamed text"
                        return text

                    body = resp.json()
                    if use_chat:
                        msg = body["choices"][0]["message"]
                        text = str(msg.get("content") or msg.get("reasoning_content") or "")
                    else:
                        text = str(body["choices"][0].get("text") or "")
                    assert text, f"idx={idx}: empty response text {body}"
                    return text

            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_run_one, range(16)))
            assert len(results) == 16 and all(results)

            # Verify CPU-only frontends hold zero GPU compute contexts.
            fe_root = psutil.Process(fe_proc.pid)
            fe_tree = [fe_root, *fe_root.children(recursive=True)]
            for proc_item in fe_tree:
                try:
                    assert proc_item.environ().get("CUDA_VISIBLE_DEVICES") == ""
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    pass
            if process_gpu_memory_info_available:
                gpu_pids = _gpu_compute_pids()
                if gpu_pids is not None:
                    fe_pids = {p.pid for p in fe_tree}
                    assert not (fe_pids & gpu_pids), (
                        f"CPU-only frontend allocated GPU compute context: {fe_pids & gpu_pids}"
                    )

            # Send SIGTERM to frontend parent first, then engine parent, asserting clean
            # exit and zero lingering child processes without killpg masking leaks.
            fe_to_stop = fe_proc
            fe_proc = None
            fe_to_stop.terminate(
                grace_s=_SHUTDOWN_GRACE_S, check_clean=True, signal_parent_only=True
            )
            eng_to_stop = eng_proc
            eng_proc = None
            eng_to_stop.terminate(
                grace_s=_SHUTDOWN_GRACE_S, check_clean=True, signal_parent_only=True
            )
        finally:
            if fe_proc is not None:
                fe_proc.terminate(check_clean=False)
            if eng_proc is not None:
                eng_proc.terminate(check_clean=False)
