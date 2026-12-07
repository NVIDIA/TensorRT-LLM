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
"""Internal child-process bootstrap for managed ``TLLM_ENGINE_TRANSPORT=grpc`` engine servers.

Invoked as ``python -m tensorrt_llm.commands.serve_cli._managed_engine --managed-engine-config <path>``
by :func:`tensorrt_llm.serve.grpc_frontend.launch.launch_managed_grpc_serve`. Keeping the engine
server bootstrap here preserves the ``serve/grpc_frontend/`` layering contract (no imports of
``tensorrt_llm.grpc`` or ``tensorrt_llm.executor.zmq_wire`` inside ``serve/grpc_frontend/``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import json
import os
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from tensorrt_llm.logger import logger

_PARENT_POLL_INTERVAL_S = 1.0
_LOAD_ABORT_GRACE_S = 20.0
_PGROUP_TERM_GRACE_S = 2.0


def _list_other_process_group_members(pgrp: int, self_pid: int) -> list[int] | None:
    """Return PIDs of other processes in ``pgrp`` via ``/proc``, or ``None`` if unavailable."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    other_pids: list[int] = []
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            other_pid = int(entry.name)
            if other_pid == self_pid:
                continue
            with contextlib.suppress(OSError):
                if os.getpgid(other_pid) == pgrp:
                    other_pids.append(other_pid)
    except OSError:
        return None
    return other_pids


def _reap_exited_children() -> None:
    if not hasattr(os, "waitpid"):
        return
    while True:
        try:
            waited_pid, _status = os.waitpid(-1, os.WNOHANG)
        except (ChildProcessError, OSError):
            break
        if waited_pid <= 0:
            break


def _terminate_own_process_group_children(*, grace_s: float = _PGROUP_TERM_GRACE_S) -> None:
    """Terminate descendant processes in our own process group before ``os._exit()``.

    Only signals the process group when this process is the process-group leader (as created
    by ``start_new_session=True`` in ``launch_managed_grpc_serve``), so an unrelated caller
    or test runner's process group is never touched.
    """
    if not (hasattr(os, "getpgrp") and hasattr(os, "killpg")):
        return
    pid = os.getpid()
    try:
        pgrp = os.getpgrp()
    except OSError:
        return
    if pgrp != pid:
        return

    on_main_thread = threading.current_thread() is threading.main_thread()
    other_pids = _list_other_process_group_members(pgrp, pid)
    if other_pids is not None:
        for other_pid in other_pids:
            with contextlib.suppress(OSError):
                os.kill(other_pid, signal.SIGTERM)
        if other_pids and grace_s > 0:
            time.sleep(grace_s)
        _reap_exited_children()
        # Re-scan to catch any child spawned during the grace window as well as stubborn survivors.
        survivors = _list_other_process_group_members(pgrp, pid) or []
        for other_pid in survivors:
            with contextlib.suppress(OSError):
                os.kill(other_pid, signal.SIGKILL)
        _reap_exited_children()
        return

    # Fallback when /proc is unavailable (e.g. non-Linux POSIX): signal the whole group.
    if on_main_thread:
        with contextlib.suppress(OSError, ValueError):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with contextlib.suppress(OSError):
            os.killpg(pgrp, signal.SIGTERM)
        if grace_s > 0:
            time.sleep(grace_s)
        _reap_exited_children()
    with contextlib.suppress(OSError):
        os.killpg(pgrp, signal.SIGKILL)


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


def _deserialize_managed_engine_llm_args(raw: Mapping[str, object]) -> dict[str, object]:
    """Restore non-JSON types (such as ``CpType``) in deserialized engine ``llm_args``."""
    out: dict[str, object] = dict(raw)
    cp_cfg = out.get("cp_config")
    if isinstance(cp_cfg, dict) and isinstance(cp_cfg.get("cp_type"), str):
        from tensorrt_llm.mapping import CpType

        cp_copy = dict(cp_cfg)
        cp_copy["cp_type"] = CpType[cp_copy["cp_type"].upper()]
        out["cp_config"] = cp_copy
    return out


def _run_managed_engine_from_config(config_path: str) -> None:
    """Run one private local ``EngineGrpcServer`` subprocess from a bootstrap JSON file."""
    from tensorrt_llm.commands.serve import (
        DisaggLauncherEnvs,
        _check_context_only_settings,
        _provision_kv_cache_pool,
        _set_rank_info_auth_key,
    )
    from tensorrt_llm.commands.serve_cli._engine_grpc import (
        _is_llmapi_tracing_enabled,
        _resolve_llmapi_preprocessed_inputs,
    )
    from tensorrt_llm.executor.grpc.server import EngineGrpcServer
    from tensorrt_llm.executor.zmq_wire.transport import ENGINE_TRANSPORT_ENV_VAR
    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    cfg_file = Path(config_path)
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    with contextlib.suppress(OSError):
        cfg_file.unlink()

    os.environ[ENGINE_TRANSPORT_ENV_VAR] = "zmq"

    llm_args = _deserialize_managed_engine_llm_args(raw["llm_args"])
    served_model_name: str | None = raw.get("served_model_name")
    server_role_name: str | None = raw.get("server_role_name")
    server_role = ServerRole[server_role_name] if server_role_name else None
    internal_disagg_auth_key: str | None = raw.get("internal_disagg_auth_key")
    bind_host: str = str(raw["bind_host"])
    bind_port: int = int(raw.get("bind_port", 0))
    ready_file: str = str(raw["ready_file"])
    parent_pid: int = int(raw.get("parent_pid", 0))

    if internal_disagg_auth_key is not None:
        _set_rank_info_auth_key(llm_args, internal_disagg_auth_key.encode("utf-8"))

    if server_role is not None:
        role = server_role.name.lower()
        os.environ[DisaggLauncherEnvs.TLLM_DISAGG_ROLE] = role
        llm_args["env_overrides"] = {
            **dict(llm_args.get("env_overrides") or {}),  # type: ignore[arg-type]
            DisaggLauncherEnvs.TLLM_DISAGG_ROLE.value: role,
        }

    llm_args["env_overrides"] = {
        **dict(llm_args.get("env_overrides") or {}),  # type: ignore[arg-type]
        ENGINE_TRANSPORT_ENV_VAR: "zmq",
    }
    _check_context_only_settings(llm_args, warn=True)

    try:
        from tensorrt_llm.grpc._protobuf import _warn_if_python_protobuf

        _warn_if_python_protobuf()
    except Exception:
        pass

    async def _serve_engine() -> None:
        from tensorrt_llm import LLM as PyTorchLLM

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        stop_thread_event = threading.Event()
        loading_done = threading.Event()
        unwinding_started = threading.Event()
        cleanup_done = threading.Event()
        llm_lock = threading.Lock()
        abandoned_load = False
        load_thread: threading.Thread | None = None
        llm: object = None
        uds_path: str | None = None

        def _on_signal() -> None:
            stop_event.set()

        sigterm_handled = False
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, _on_signal)
                if sig == signal.SIGTERM:
                    sigterm_handled = True

        def _watch_parent_loop() -> None:
            while True:
                if os.getppid() != parent_pid:
                    logger.info(
                        f"Managed engine parent (pid={parent_pid}) exited; shutting down engine"
                    )
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(stop_event.set)
                    if sigterm_handled:
                        with contextlib.suppress(OSError):
                            os.kill(os.getpid(), signal.SIGTERM)
                    # Let the event loop run its normal shutdown & KV-cache-pool teardown
                    # whenever it is responsive; only force-exit if cleanup fails to complete
                    # before the backstop expires. Keep the backstop armed through finally:
                    # until cleanup_done is set so a wedged server.stop()/llm.shutdown()
                    # still triggers process-group termination rather than leaking GPU workers.
                    backstop_s = _LOAD_ABORT_GRACE_S + _PGROUP_TERM_GRACE_S + 5.0
                    deadline = time.monotonic() + backstop_s
                    while time.monotonic() < deadline:
                        if cleanup_done.is_set():
                            return
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        if cleanup_done.wait(min(0.25, remaining)):
                            return
                    if cleanup_done.is_set():
                        return
                    logger.warning(
                        "Managed engine parent exited while shutdown remained wedged; "
                        "terminating process group and forcing exit to avoid orphaned GPU workers"
                    )
                    if uds_path:
                        with contextlib.suppress(OSError):
                            os.unlink(uds_path)
                    for stream in (sys.stdout, sys.stderr):
                        with contextlib.suppress(AttributeError, OSError, ValueError):
                            stream.flush()
                    _terminate_own_process_group_children()
                    os._exit(128 + int(signal.SIGTERM))
                if stop_thread_event.wait(_PARENT_POLL_INTERVAL_S):
                    return

        def _swallow_abandoned_exc(fut: asyncio.Future[object]) -> None:
            if not fut.cancelled():
                with contextlib.suppress(BaseException):
                    fut.exception()

        def _load_llm_worker(
            load_args: dict[str, object],
            load_fut: asyncio.Future[object],
        ) -> None:
            nonlocal llm

            def _resolve_ok(value: object) -> None:
                if not load_fut.done():
                    load_fut.set_result(value)

            def _resolve_exc(exc: BaseException) -> None:
                if not load_fut.done():
                    load_fut.set_exception(exc)

            try:
                loaded_llm = PyTorchLLM(**load_args)  # type: ignore[arg-type]
            except BaseException as exc:
                with llm_lock:
                    was_abandoned = abandoned_load
                loading_done.set()
                if not was_abandoned:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_resolve_exc, exc)
                return

            with llm_lock:
                if abandoned_load:
                    should_shutdown_here = True
                else:
                    should_shutdown_here = False
                    llm = loaded_llm
            loading_done.set()

            if should_shutdown_here:
                shutdown_fn = getattr(loaded_llm, "shutdown", None)
                if callable(shutdown_fn):
                    with contextlib.suppress(Exception):
                        shutdown_fn()
                return

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve_ok, loaded_llm)

        with _provision_kv_cache_pool(llm_args, owns_engine=True) as active_args:
            parent_watcher: threading.Thread | None = None
            server: EngineGrpcServer | None = None
            try:
                if parent_pid > 1:
                    parent_watcher = threading.Thread(
                        target=_watch_parent_loop,
                        name="grpc-managed-parent-watch",
                        daemon=True,
                    )
                    parent_watcher.start()

                args_copy = dict(active_args)
                args_copy.pop("build_config", None)
                model = served_model_name or str(args_copy.get("model", ""))

                load_fut: asyncio.Future[object] = loop.create_future()
                load_thread = threading.Thread(
                    target=_load_llm_worker,
                    args=(args_copy, load_fut),
                    name="grpc-managed-llm-load",
                    daemon=True,
                )
                load_thread.start()

                stop_wait = asyncio.create_task(stop_event.wait(), name="grpc-managed-load-stop")
                try:
                    done, _pending = await asyncio.wait(
                        {load_fut, stop_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not stop_wait.done():
                        stop_wait.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await stop_wait

                if load_fut not in done:
                    unwinding_started.set()
                    logger.info(
                        "Shutdown requested while managed engine is loading; "
                        f"waiting up to {_LOAD_ABORT_GRACE_S:.1f}s for load to settle"
                    )
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(load_fut), timeout=_LOAD_ABORT_GRACE_S
                        )
                    except asyncio.TimeoutError:
                        pass
                    except Exception as exc:
                        logger.warning(f"Managed engine model load failed during shutdown: {exc}")
                    with llm_lock:
                        if llm is None and not load_fut.done():
                            abandoned_load = True
                            load_fut.add_done_callback(_swallow_abandoned_exc)
                else:
                    loaded = load_fut.result()
                    with llm_lock:
                        if llm is None:
                            llm = loaded
                    if not stop_event.is_set():
                        tracing_enabled = _is_llmapi_tracing_enabled()
                        preprocessed_inputs_factory = _resolve_llmapi_preprocessed_inputs()
                        try:
                            server = EngineGrpcServer(
                                host=bind_host,
                                port=bind_port,
                                llm=loaded,
                                model=model,
                                server_role=server_role,
                                tracing_enabled=tracing_enabled,
                                preprocessed_inputs_factory=preprocessed_inputs_factory,
                            )
                            if bind_host.startswith("unix://"):
                                uds_path = bind_host[len("unix://") :]
                        except RuntimeError as exc:
                            if not bind_host.startswith(("unix:", "unix-abstract:")):
                                raise
                            logger.warning(
                                f"Managed EngineGrpcServer could not bind {bind_host} ({exc}); "
                                "falling back to loopback 127.0.0.1:0"
                            )
                            server = EngineGrpcServer(
                                host="127.0.0.1",
                                port=0,
                                llm=loaded,
                                model=model,
                                server_role=server_role,
                                tracing_enabled=tracing_enabled,
                                preprocessed_inputs_factory=preprocessed_inputs_factory,
                            )

                        if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                            gc.disable()
                        await server.start()
                        _write_json_atomic(
                            ready_file,
                            {"endpoint": server.address, "pid": os.getpid()},
                            mode=0o600,
                        )
                        await stop_event.wait()
            finally:
                unwinding_started.set()
                loading_done.set()
                if server is not None:
                    await server.stop()
                with llm_lock:
                    llm_to_shutdown = llm
                if llm_to_shutdown is not None:
                    shutdown = getattr(llm_to_shutdown, "shutdown", None)
                    if callable(shutdown):
                        await asyncio.to_thread(shutdown)
                if uds_path:
                    with contextlib.suppress(OSError):
                        os.unlink(uds_path)

        cleanup_done.set()
        stop_thread_event.set()
        if parent_watcher is not None and parent_watcher.is_alive():
            await asyncio.to_thread(parent_watcher.join, 2.0)

        if abandoned_load and load_thread is not None and load_thread.is_alive():
            logger.warning(
                "Managed engine model load did not settle within "
                f"{_LOAD_ABORT_GRACE_S:.1f}s after shutdown request; "
                "terminating process group and forcing exit"
            )
            for stream in (sys.stdout, sys.stderr):
                with contextlib.suppress(AttributeError, OSError, ValueError):
                    stream.flush()
            _terminate_own_process_group_children()
            os._exit(128 + int(signal.SIGTERM))

    try:
        import uvloop

        uvloop.run(_serve_engine())
    except ImportError:
        asyncio.run(_serve_engine())


def _cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Internal bootstrap for managed trtllm.engine.v1 gRPC engine subprocesses."
    )
    parser.add_argument(
        "--managed-engine-config",
        required=True,
        help="Path to private JSON bootstrap config created by launch_managed_grpc_serve.",
    )
    ns = parser.parse_args(argv)
    _run_managed_engine_from_config(ns.managed_engine_config)


if __name__ == "__main__":
    _cli_main()
