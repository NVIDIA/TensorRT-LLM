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
"""Command-layer launcher for the standalone ``trtllm.engine.v1`` gRPC engine server."""

from __future__ import annotations

import asyncio
import gc
import os
import signal
import threading
from collections.abc import Callable, Mapping, Sequence
from types import FrameType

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


def _is_llmapi_tracing_enabled() -> bool | None:
    try:
        from tensorrt_llm.llmapi import tracing as _tracing
    except (ImportError, ModuleNotFoundError):
        return None
    try:
        is_enabled = getattr(_tracing, "is_tracing_enabled", None)
        if callable(is_enabled):
            return bool(is_enabled())
    except Exception:
        return None
    return None


def _resolve_llmapi_preprocessed_inputs() -> Callable[..., object] | None:
    try:
        from tensorrt_llm.llmapi.llm import PreprocessedInputs
    except (ImportError, ModuleNotFoundError):
        return None
    return PreprocessedInputs


def launch_engine_grpc_server(
    host: str,
    port: int,
    llm_args: dict[str, object],
    served_model_name: str | None = None,
    *,
    instance_id: str | None = None,
    limits_overrides: Mapping[str, int] | None = None,
    server_role: object | None = None,
    enable_shm: bool | None = None,
    admin_capabilities: Mapping[str, bool] | None = None,
    allowed_kv_offload_dir: str | None = None,
    allowed_profile_dir: str | None = None,
    allowed_lora_dir: str | None = None,
) -> None:
    """Blocking entry point for ``trtllm-serve ... --grpc --grpc-protocol engine``.

    Constructs the TRT-LLM ``LLM`` instance from ``llm_args``, starts
    :class:`EngineGrpcServer`, handles SIGTERM/SIGINT cleanly, and shuts down.
    """
    try:
        from tensorrt_llm.grpc._protobuf import _warn_if_python_protobuf

        _warn_if_python_protobuf()
    except Exception:
        pass

    async def _serve() -> None:
        from tensorrt_llm import LLM as PyTorchLLM

        args_copy = dict(llm_args)
        args_copy.pop("build_config", None)
        model = served_model_name or str(args_copy.get("model", ""))

        stop_event = asyncio.Event()
        startup_cancelled = threading.Event()
        loop = asyncio.get_running_loop()

        def _on_signal(_signum: int, _frame: FrameType | None) -> None:
            # A Python signal handler observes SIGTERM/SIGINT even while synchronous
            # model initialization is running on the main thread; loop.call_soon_threadsafe
            # ensures an idle stop_event.wait() wakes immediately.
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
        gc_disabled = False
        try:
            if _is_cancelled():
                return
            llm_ctor: Callable[..., object] = PyTorchLLM
            llm = llm_ctor(**args_copy)
            if _is_cancelled():
                return
            tracing_enabled = _is_llmapi_tracing_enabled()
            preprocessed_inputs_factory = _resolve_llmapi_preprocessed_inputs()
            server = EngineGrpcServer(
                host=host,
                port=port,
                llm=llm,
                model=model,
                instance_id=instance_id,
                limits_overrides=limits_overrides,
                server_role=server_role,
                enable_shm=enable_shm,
                admin_capabilities=admin_capabilities,
                allowed_kv_offload_dir=allowed_kv_offload_dir,
                allowed_profile_dir=allowed_profile_dir,
                allowed_lora_dir=allowed_lora_dir,
                tracing_enabled=tracing_enabled,
                preprocessed_inputs_factory=preprocessed_inputs_factory,
            )
            if _is_cancelled():
                return
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1" and gc.isenabled():
                gc.disable()
                gc_disabled = True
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
                    if gc_disabled:
                        gc.enable()
                    _restore_signal_handlers(previous_handlers)

    try:
        import uvloop

        uvloop.run(_serve())
    except ImportError:
        asyncio.run(_serve())


__all__ = [
    "launch_engine_grpc_server",
]
