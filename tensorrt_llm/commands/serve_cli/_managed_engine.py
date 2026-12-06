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
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from tensorrt_llm.logger import logger

_PARENT_POLL_INTERVAL_S = 1.0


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
    from tensorrt_llm.executor.zmq_wire.transport import ENGINE_TRANSPORT_ENV_VAR
    from tensorrt_llm.grpc.engine.server import EngineGrpcServer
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

        def _on_signal() -> None:
            stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, _on_signal)

        async def _watch_parent() -> None:
            if parent_pid <= 1:
                return
            while not stop_event.is_set():
                if os.getppid() != parent_pid:
                    logger.info(
                        f"Managed engine parent (pid={parent_pid}) exited; shutting down engine"
                    )
                    stop_event.set()
                    return
                await asyncio.sleep(_PARENT_POLL_INTERVAL_S)

        watcher: asyncio.Task[None] | None = None
        llm: object = None
        server: EngineGrpcServer | None = None
        uds_path: str | None = None
        try:
            with _provision_kv_cache_pool(llm_args, owns_engine=True) as active_args:
                args_copy = dict(active_args)
                args_copy.pop("build_config", None)
                model = served_model_name or str(args_copy.get("model", ""))
                llm = PyTorchLLM(**args_copy)  # type: ignore[arg-type]

                try:
                    server = EngineGrpcServer(
                        host=bind_host,
                        port=bind_port,
                        llm=llm,
                        model=model,
                        server_role=server_role,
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
                        llm=llm,
                        model=model,
                        server_role=server_role,
                    )

                if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                    gc.disable()
                await server.start()
                _write_json_atomic(
                    ready_file,
                    {"endpoint": server.address, "pid": os.getpid()},
                    mode=0o600,
                )
                watcher = asyncio.create_task(_watch_parent(), name="grpc-managed-parent-watch")
                await stop_event.wait()
        finally:
            if watcher is not None and not watcher.done():
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            if server is not None:
                await server.stop()
            if llm is not None:
                shutdown = getattr(llm, "shutdown", None)
                if callable(shutdown):
                    await asyncio.to_thread(shutdown)
            if uds_path:
                with contextlib.suppress(OSError):
                    os.unlink(uds_path)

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
