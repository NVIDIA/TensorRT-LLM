# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch OpenAIServer backed by a trtllm.engine.v1 gRPC engine (external or managed local)."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import gc
import json
import os
import shutil
import signal
import socket
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from types import FrameType

from tensorrt_llm.llmapi.engine_client.grpc.errors import EngineStartupError
from tensorrt_llm.logger import logger

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM, adapt_server

__all__ = [
    "MANAGED_ENGINE_ENDPOINT_ENV",
    "adapt_server",
    "launch_engine_client_server",
    "launch_engine_frontend",
    "launch_managed_grpc_serve",
]

MANAGED_ENGINE_ENDPOINT_ENV = "TLLM_ENGINE_GRPC_MANAGED_ENDPOINT"
_ENGINE_TRANSPORT_ENV_VAR = "TLLM_ENGINE_TRANSPORT"
_ENGINE_PROTO_MODE_ENV_VAR = "TLLM_ENGINE_PROTO_MODE"
_MAX_UNIX_PATH = 107
_MANAGED_ENGINE_SHUTDOWN_GRACE_S = 30.0
_MANAGED_ENGINE_READY_POLL_S = 0.1


def _bind_socket(host: str, port: int) -> socket.socket:
    addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    family = (
        socket.AF_INET6 if all(info[0] == socket.AF_INET6 for info in addr_info) else socket.AF_INET
    )
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise RuntimeError(f"Failed to bind socket to {host}:{port}: {exc}") from exc
    except BaseException:
        sock.close()
        raise
    return sock


def launch_engine_client_server(
    host: str,
    port: int,
    llm_args: Mapping[str, object],
    endpoint: str,
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: object = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    server_role: object = None,
    disagg_cluster_config: object = None,
    internal_disagg_auth_key: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Serve OpenAI HTTP API over protocol v1 (trtllm.engine.v1) against ``endpoint``.

    Runs a single frontend process without loading local model weights or starting an
    in-process executor. Supports aggregated and disaggregated ctx/gen worker modes.
    """
    import click

    from tensorrt_llm.commands.serve_cli._net import _publish_bound_address
    from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares
    from tensorrt_llm.serve.openai_server import OpenAIServer

    from .multi_frontend import (
        _close_tokenization_owners,
        _finish_shielded,
        _run_event_loop,
        _serve_with_sigterm,
        _stopped_by_sigterm,
    )

    if port == 0 and not report_addr and not disagg_cluster_config:
        raise click.UsageError(
            "--port 0 requires --report_addr or disagg_cluster_config so clients know the port"
        )
    with _stopped_by_sigterm(reraise_sigterm=reraise_sigterm) as sigterm:
        if sigterm.received:
            return
        try:
            facade = ServeEngineLLM.from_llm_args(
                llm_args,
                endpoint,
                ready_timeout=ready_timeout,
                control_timeout=control_timeout,
                server_role=server_role,
            )
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

        sockets: list[socket.socket] | None = None
        server: OpenAIServer | None = None
        try:
            if sigterm.received:
                asyncio.run(facade.aclose())
                return
            eff_graceful_timeout = (
                graceful_shutdown_timeout
                if graceful_shutdown_timeout is not None
                else getattr(
                    getattr(facade, "args", None), "serve_graceful_shutdown_timeout_s", None
                )
            )
            server = OpenAIServer(
                generator=facade,  # type: ignore[arg-type]
                model=served_model_name or str(llm_args["model"]),
                tool_parser=tool_parser,
                server_role=server_role,  # type: ignore[arg-type]
                metadata_server_cfg=None,  # type: ignore[arg-type]
                disagg_cluster_config=disagg_cluster_config,  # type: ignore[arg-type]
                multimodal_server_config=multimodal_server_config,  # type: ignore[arg-type]
                chat_template=chat_template,
                allow_request_chat_template=allow_request_chat_template,
                input_processor_workers=num_input_processor_workers,
                media_load_workers=num_media_load_workers,
                internal_disagg_auth_key=internal_disagg_auth_key,
                graceful_shutdown_timeout=eff_graceful_timeout,
            )
            adapt_server(server, facade)
            _apply_fastapi_middlewares(server.app, middleware)

            if report_addr or port == 0:
                sock = _bind_socket(host, port)
                try:
                    port = sock.getsockname()[1]
                    if report_addr:
                        _publish_bound_address(report_addr, host, port)
                except BaseException:
                    sock.close()
                    raise
                sockets = [sock]
        except BaseException:
            if server is not None:
                _close_tokenization_owners(server)
            with contextlib.suppress(Exception):
                asyncio.run(facade.aclose())
            raise

        async def _run() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            try:
                await facade.start(wait_ready=True, subscribe_kv_events=True)
                logger.info(f"Serving trtllm.engine.v1 engine at {endpoint} on {host}:{port}")
                await _serve_with_sigterm(server, host, port, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()

                async def _stop_client() -> None:
                    try:
                        await facade.aclose()
                    finally:
                        await asyncio.to_thread(_close_tokenization_owners, server)

                await _finish_shielded(_stop_client())

        try:
            _run_event_loop(_run())
        finally:
            for sock in sockets or ():
                sock.close()


def launch_engine_frontend(
    host: str,
    port: int,
    llm_args: Mapping[str, object],
    endpoint: str,
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: object = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float | None = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float | None = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    server_role: object = None,
    disagg_cluster_config: object = None,
    internal_disagg_auth_key: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Launch 1 or N OpenAIServer frontends against an external ``trtllm.engine.v1`` endpoint.

    Dispatches through :func:`launch_frontends` so ``num_serve_frontends > 1`` spawns an
    ``SO_REUSEPORT`` frontend process group while ``num_serve_frontends == 1`` runs in-process.
    """
    from .multi_frontend import FrontendLaunchConfig, launch_frontends

    launch_frontends(
        FrontendLaunchConfig(
            host=host,
            port=port,
            llm_args=llm_args,
            endpoint=endpoint,
            tool_parser=tool_parser,
            middleware=middleware,
            chat_template=chat_template,
            served_model_name=served_model_name,
            allow_request_chat_template=allow_request_chat_template,
            multimodal_server_config=multimodal_server_config,
            num_input_processor_workers=num_input_processor_workers,
            num_media_load_workers=num_media_load_workers,
            ready_timeout=ready_timeout,
            control_timeout=control_timeout,
            report_addr=report_addr,
            server_role=server_role,
            disagg_cluster_config=disagg_cluster_config,
            internal_disagg_auth_key=internal_disagg_auth_key,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
            reraise_sigterm=reraise_sigterm,
        )
    )


# --- Managed local gRPC engine mode -------------------------------------------


def _is_single_literal_annotation(annotation: object) -> bool:
    """Return True if ``annotation`` is a single-value ``Literal[...]`` (optionally ``Annotated``)."""
    origin = typing.get_origin(annotation)
    while origin is typing.Annotated:
        args = typing.get_args(annotation)
        if not args:
            return False
        annotation = args[0]
        origin = typing.get_origin(annotation)
    return origin is typing.Literal and len(typing.get_args(annotation)) == 1


def _dump_pydantic_model_json_safe(model: object) -> object:
    """Dump a Pydantic model preserving unset defaults while keeping union discriminator keys."""
    model_cls = type(model)
    model_fields = getattr(model_cls, "model_fields", None)
    fields_set = getattr(model, "model_fields_set", None)
    if not isinstance(model_fields, Mapping) or not isinstance(fields_set, set):
        model_dump = getattr(model, "model_dump")
        try:
            dumped = model_dump(mode="json", exclude_unset=True)
        except TypeError:
            dumped = model_dump(mode="json")
        return _json_safe(dumped)

    # Use model_dump(mode="json", exclude_unset=True) as the base so custom field serializers,
    # aliases, and exclude=True metadata remain authoritative, then recursively re-dump any
    # nested BaseModel values (so nested discriminated unions keep their single-Literal tag)
    # and restore single-value Literal discriminator fields on this model.
    model_dump = getattr(model, "model_dump")
    try:
        raw_dumped = model_dump(mode="json", exclude_unset=True)
    except TypeError:
        raw_dumped = model_dump(mode="json")
    out: dict[str, object] = (
        {str(k): _json_safe(v) for k, v in raw_dumped.items()}
        if isinstance(raw_dumped, Mapping)
        else {}
    )

    for field_name, field_info in model_fields.items():
        if getattr(field_info, "exclude", False):
            continue
        out_key = str(getattr(field_info, "serialization_alias", None) or field_name)
        if field_name in fields_set:
            field_val = getattr(model, field_name, None)
            if _contains_pydantic_model(field_val):
                out[out_key] = _json_safe(field_val)
            continue
        # Preserve single-value Literal fields (e.g. discriminated-union tags such as mode,
        # decoding_type, algorithm, kind) even when defaulted and absent from model_fields_set.
        annotation = getattr(field_info, "annotation", None)
        if _is_single_literal_annotation(annotation):
            out[out_key] = _json_safe(getattr(model, field_name))

    return out


def _contains_pydantic_model(value: object) -> bool:
    """Return True if ``value`` is or contains a Pydantic model with ``model_dump``."""
    if callable(getattr(value, "model_dump", None)):
        return True
    if isinstance(value, Mapping):
        return any(_contains_pydantic_model(v) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_pydantic_model(v) for v in value)
    return False


def _json_safe(value: object) -> object:
    """Convert ``llm_args`` values (Pydantic models, Paths, Enums) to JSON-serializable data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, enum.Enum):
        if type(value).__name__ == "CpType":
            return value.name
        return value.value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _dump_pydantic_model_json_safe(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    raise TypeError(
        f"Cannot serialize managed engine llm_args value of type {type(value).__name__!r}"
    )


def _validate_managed_grpc_env() -> None:
    """Validate that managed gRPC mode sets TLLM_ENGINE_PROTO_MODE=strict explicitly."""
    raw_transport = os.environ.get(_ENGINE_TRANSPORT_ENV_VAR, "zmq").strip().lower()
    if raw_transport not in ("", "zmq", "grpc"):
        raise ValueError(
            f"Invalid {_ENGINE_TRANSPORT_ENV_VAR}={os.environ.get(_ENGINE_TRANSPORT_ENV_VAR)!r}; "
            "expected one of 'zmq', 'grpc'"
        )
    if raw_transport == "grpc":
        raw_proto = os.environ.get(_ENGINE_PROTO_MODE_ENV_VAR)
        if raw_proto is None or raw_proto.strip().lower() != "strict":
            raise ValueError(
                f"{_ENGINE_TRANSPORT_ENV_VAR}=grpc requires {_ENGINE_PROTO_MODE_ENV_VAR}=strict "
                f"(got {_ENGINE_PROTO_MODE_ENV_VAR}={raw_proto!r}). Set both "
                f"{_ENGINE_TRANSPORT_ENV_VAR}=grpc and {_ENGINE_PROTO_MODE_ENV_VAR}=strict explicitly."
            )


def _prepare_managed_engine_llm_args(llm_args: Mapping[str, object]) -> dict[str, object]:
    """Build a JSON-serializable ``llm_args`` dict for the managed local engine child."""
    raw = dict(llm_args)
    raw.pop("build_config", None)
    # Postprocessing and multi-frontend fanout live in the HTTP frontend layer, never in
    # the inner PyTorchLLM engine child (which also satisfies strict-proto mode's restriction
    # against executor-side postprocess workers).
    raw["num_serve_frontends"] = 1
    raw["num_postprocess_workers"] = 0
    raw.pop("post_processor_hook", None)

    env_overrides = dict(raw.get("env_overrides") or {})  # type: ignore[call-overload]
    env_overrides[_ENGINE_TRANSPORT_ENV_VAR] = "zmq"
    raw["env_overrides"] = env_overrides

    serialized: dict[str, object] = {}
    for key, val in raw.items():
        if key == "tokenizer" and val is not None and not isinstance(val, (str, os.PathLike)):
            # Non-path tokenizer objects cannot be serialized; child loads from model dir.
            continue
        serialized[str(key)] = _json_safe(val)
    return serialized


def _choose_managed_bind_host(tmp_dir: str) -> str:
    """Return a private Unix socket URI when it fits ``sun_path``, else loopback TCP."""
    sock_path = os.path.join(tmp_dir, "engine.sock")
    if len(os.fsencode(sock_path)) <= _MAX_UNIX_PATH:
        return f"unix://{sock_path}"
    return "127.0.0.1"


def _write_json_atomic(path: str, payload: Mapping[str, object], *, mode: int = 0o600) -> None:
    target = Path(path)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        os.chmod(tmp_path, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


class _ManagedStartupInterrupted(BaseException):
    """Internal sentinel raised when SIGTERM/SIGINT interrupts managed engine startup."""

    def __init__(self, signum: int | None = None) -> None:
        super().__init__(f"Managed engine startup interrupted by signal {signum}")
        self.signum = signum


@contextlib.contextmanager
def _managed_startup_signal_guard(
    *,
    signals: Sequence[signal.Signals] = (signal.SIGTERM, signal.SIGINT),
) -> Iterator[list[int]]:
    """Intercept ``signals`` so managed-engine cleanup ``finally:`` runs before exiting."""
    received: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield received
        return
    owner_pid = os.getpid()

    def _handle(signum: int, _frame: FrameType | None) -> None:
        if os.getpid() != owner_pid:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)
            return
        if not received:
            received.append(signum)

    previous: dict[signal.Signals, Callable[[int, FrameType | None], object] | int | None] = {}
    for sig in signals:
        previous[sig] = signal.signal(sig, _handle)
    try:
        yield received
    finally:
        for sig, prev_handler in previous.items():
            signal.signal(sig, signal.SIG_DFL if prev_handler is None else prev_handler)


def _wait_for_managed_engine_ready(
    proc: subprocess.Popen[bytes],
    ready_file: str,
    *,
    timeout: float,
    stop_check: Callable[[], bool] | None = None,
) -> str:
    """Wait until the managed engine child writes its bound endpoint or exits prematurely."""
    deadline = time.monotonic() + max(0.1, float(timeout))
    ready_path = Path(ready_file)
    while True:
        if stop_check is not None and stop_check():
            raise _ManagedStartupInterrupted()

        if ready_path.is_file():
            try:
                data = json.loads(ready_path.read_text(encoding="utf-8"))
                endpoint = str(data.get("endpoint", "")).strip()
                if endpoint:
                    return endpoint
            except (OSError, ValueError):
                pass

        rc = proc.poll()
        if rc is not None:
            raise EngineStartupError(
                f"Managed trtllm.engine.v1 engine subprocess (pid={proc.pid}) exited "
                f"with code {rc} before becoming ready"
            )

        if time.monotonic() >= deadline:
            raise EngineStartupError(
                f"Timed out after {timeout:.1f}s waiting for managed trtllm.engine.v1 "
                f"engine subprocess (pid={proc.pid}) to become ready"
            )

        time.sleep(_MANAGED_ENGINE_READY_POLL_S)


def _signal_managed_engine_group(
    proc: subprocess.Popen[bytes],
    sig: signal.Signals,
    *,
    process_group: bool,
) -> bool:
    """Signal the managed engine process group when isolated, else the single process."""
    if process_group and hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = -1
        # Only signal the process group when the child actually leads its own group
        # (protects fake/mocked Popen objects and non-isolated spawns).
        if pgid == proc.pid:
            try:
                os.killpg(pgid, sig)
                return True
            except OSError:
                return False
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.terminate()
        return True
    except OSError:
        return False


def _terminate_managed_engine(
    proc: subprocess.Popen[bytes],
    *,
    grace_s: float = _MANAGED_ENGINE_SHUTDOWN_GRACE_S,
    process_group: bool = True,
) -> None:
    """Terminate the managed local engine subprocess (and its process group) without leaving orphans."""

    def _sweep_group_if_isolated() -> None:
        # Only sweep process group proc.pid if it is NOT our own process group and has a
        # real PID (> 1) to protect callers and mocked Popen objects.
        if not (process_group and hasattr(os, "killpg") and hasattr(os, "getpgrp")):
            return
        pid = getattr(proc, "pid", 0)
        if not isinstance(pid, int) or pid <= 1:
            return
        with contextlib.suppress(OSError):
            if pid == os.getpgrp():
                return
            os.killpg(pid, signal.SIGKILL)

    if proc.poll() is not None:
        # Even if the engine leader already exited (e.g. via os._exit on load abort), ensure
        # any orphaned children in its dedicated process group are cleaned up.
        _sweep_group_if_isolated()
        return
    if not _signal_managed_engine_group(proc, signal.SIGTERM, process_group=process_group):
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        logger.warning(
            f"Managed engine subprocess (pid={proc.pid}) did not exit within {grace_s:.1f}s "
            "after SIGTERM; sending SIGKILL"
        )
        _signal_managed_engine_group(proc, signal.SIGKILL, process_group=process_group)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=10.0)
    else:
        # Engine leader exited cleanly; sweep any stray descendant left in its isolated group.
        _sweep_group_if_isolated()


def launch_managed_grpc_serve(
    host: str,
    port: int,
    llm_args: Mapping[str, object],
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: object = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float | None = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float | None = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    server_role: object = None,
    disagg_cluster_config: object = None,
    internal_disagg_auth_key: str | None = None,
    graceful_shutdown_timeout: int | None = None,
) -> None:
    """Launch ``trtllm-serve`` in managed ``TLLM_ENGINE_TRANSPORT=grpc`` mode.

    Spawns one private local ``trtllm.engine.v1`` gRPC engine child subprocess bound to a
    private per-launch Unix domain socket (falling back to loopback ``127.0.0.1:0`` if UDS
    binding is unsupported), waits for it to report ready, and runs
    :func:`launch_engine_frontend` (single- or multi-frontend) against it. On shutdown,
    SIGTERM, or exception, tears down the engine subprocess and deletes the temporary socket
    directory cleanly.

    Attached multi-frontend children inherit :data:`MANAGED_ENGINE_ENDPOINT_ENV` and connect
    directly to the already-running managed engine without spawning another engine process.
    """
    from tensorrt_llm.serve.multi_frontend import LAUNCHER_UDS_ENV

    _validate_managed_grpc_env()
    eff_ready_timeout = DEFAULT_READY_TIMEOUT_S if ready_timeout is None else float(ready_timeout)
    eff_control_timeout = (
        DEFAULT_CONTROL_TIMEOUT_S if control_timeout is None else float(control_timeout)
    )

    # Attached multi-frontend child spawned by launch_frontends(): connect directly to the
    # launcher's managed engine endpoint instead of spawning another engine.
    inherited_endpoint = os.environ.get(MANAGED_ENGINE_ENDPOINT_ENV)
    if inherited_endpoint:
        os.environ.pop(MANAGED_ENGINE_ENDPOINT_ENV, None)
        launch_engine_frontend(
            host=host,
            port=port,
            llm_args=llm_args,
            endpoint=inherited_endpoint,
            tool_parser=tool_parser,
            middleware=middleware,
            chat_template=chat_template,
            served_model_name=served_model_name,
            allow_request_chat_template=allow_request_chat_template,
            multimodal_server_config=multimodal_server_config,
            num_input_processor_workers=num_input_processor_workers,
            num_media_load_workers=num_media_load_workers,
            ready_timeout=eff_ready_timeout,
            control_timeout=eff_control_timeout,
            report_addr=report_addr,
            server_role=server_role,
            disagg_cluster_config=disagg_cluster_config,
            internal_disagg_auth_key=internal_disagg_auth_key,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
        )
        return

    tmp_dir = tempfile.mkdtemp(prefix="tllm-grpc-engine-")
    os.chmod(tmp_dir, 0o700)
    proc: subprocess.Popen[bytes] | None = None
    prev_managed_env = os.environ.get(MANAGED_ENGINE_ENDPOINT_ENV)
    interrupted_sig: int | None = None
    try:
        bind_host = _choose_managed_bind_host(tmp_dir)
        config_path = os.path.join(tmp_dir, "engine_config.json")
        ready_file = os.path.join(tmp_dir, "engine.ready")
        server_role_name = getattr(server_role, "name", None) if server_role is not None else None
        bootstrap = {
            "llm_args": _prepare_managed_engine_llm_args(llm_args),
            "served_model_name": served_model_name,
            "server_role_name": server_role_name,
            "internal_disagg_auth_key": internal_disagg_auth_key,
            "bind_host": bind_host,
            "bind_port": 0,
            "ready_file": ready_file,
            "parent_pid": os.getpid(),
        }
        _write_json_atomic(config_path, bootstrap, mode=0o600)

        child_env = os.environ.copy()
        # Prevent recursive managed-gRPC spawning and satisfy the offline LLM() ZMQ guard
        # inside the engine subprocess.
        child_env[_ENGINE_TRANSPORT_ENV_VAR] = "zmq"
        child_env.pop(MANAGED_ENGINE_ENDPOINT_ENV, None)
        child_env.pop(LAUNCHER_UDS_ENV, None)
        child_env.pop("TLLM_EXECUTOR_FRONTEND_ID", None)

        cmd = [
            sys.executable,
            "-m",
            "tensorrt_llm.commands.serve_cli._managed_engine",
            "--managed-engine-config",
            config_path,
        ]
        logger.info(
            f"Spawning managed trtllm.engine.v1 gRPC engine subprocess (preferred bind={bind_host})"
        )
        # Keep SIGTERM guarded across the entire engine-startup -> frontend-handoff -> serving
        # lifecycle so SIGTERM never hits SIG_DFL between startup and uvicorn/_stopped_by_sigterm
        # and always re-raises SIGTERM after finally teardown completes.
        with _managed_startup_signal_guard(signals=(signal.SIGTERM,)) as sigterm_signals:
            with _managed_startup_signal_guard(signals=(signal.SIGINT,)) as sigint_signals:
                if sigterm_signals:
                    raise _ManagedStartupInterrupted(sigterm_signals[0])
                if sigint_signals:
                    raise _ManagedStartupInterrupted(sigint_signals[0])
                proc = subprocess.Popen(
                    cmd,
                    env=child_env,
                    start_new_session=(os.name == "posix"),
                )  # nosec B603
                try:
                    endpoint = _wait_for_managed_engine_ready(
                        proc,
                        ready_file,
                        timeout=eff_ready_timeout,
                        stop_check=lambda: bool(sigterm_signals or sigint_signals),
                    )
                except _ManagedStartupInterrupted as exc:
                    sig = (
                        exc.signum
                        if exc.signum is not None
                        else (
                            sigterm_signals[0]
                            if sigterm_signals
                            else (sigint_signals[0] if sigint_signals else int(signal.SIGTERM))
                        )
                    )
                    raise _ManagedStartupInterrupted(sig) from None
                if sigterm_signals:
                    raise _ManagedStartupInterrupted(sigterm_signals[0])
                if sigint_signals:
                    raise _ManagedStartupInterrupted(sigint_signals[0])

            if sigterm_signals:
                raise _ManagedStartupInterrupted(sigterm_signals[0])
            logger.info(
                f"Managed trtllm.engine.v1 gRPC engine subprocess (pid={proc.pid}) "
                f"ready at {endpoint}"
            )

            os.environ[MANAGED_ENGINE_ENDPOINT_ENV] = endpoint
            launch_engine_frontend(
                host=host,
                port=port,
                llm_args=llm_args,
                endpoint=endpoint,
                tool_parser=tool_parser,
                middleware=middleware,
                chat_template=chat_template,
                served_model_name=served_model_name,
                allow_request_chat_template=allow_request_chat_template,
                multimodal_server_config=multimodal_server_config,
                num_input_processor_workers=num_input_processor_workers,
                num_media_load_workers=num_media_load_workers,
                ready_timeout=eff_ready_timeout,
                control_timeout=eff_control_timeout,
                report_addr=report_addr,
                server_role=server_role,
                disagg_cluster_config=disagg_cluster_config,
                internal_disagg_auth_key=internal_disagg_auth_key,
                graceful_shutdown_timeout=graceful_shutdown_timeout,
                reraise_sigterm=False,
            )
            if sigterm_signals:
                interrupted_sig = sigterm_signals[0]
    except _ManagedStartupInterrupted as exc:
        interrupted_sig = exc.signum if exc.signum is not None else int(signal.SIGTERM)
    finally:
        if prev_managed_env is None:
            os.environ.pop(MANAGED_ENGINE_ENDPOINT_ENV, None)
        else:
            os.environ[MANAGED_ENGINE_ENDPOINT_ENV] = prev_managed_env
        if proc is not None:
            _terminate_managed_engine(proc, process_group=(os.name == "posix"))
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if interrupted_sig is not None:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(AttributeError, OSError, ValueError):
                stream.flush()
        signal.raise_signal(interrupted_sig)
