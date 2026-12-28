# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-process rank-0 direct-worker gRPC server, runtime, mapper, and adapter."""

from __future__ import annotations

import importlib

from .direct_adapter import CancelOutcome, DirectResponseItem, DirectWorkerAdapter, SessionSink

__all__ = [
    "CancelOutcome",
    "DirectGrpcEngineServer",
    "DirectGrpcServerConfig",
    "DirectResponseItem",
    "DirectRuntime",
    "DirectRuntimeConfig",
    "DirectSessionSink",
    "DirectWorkerAdapter",
    "MappedDirectRequest",
    "RequestMappingMeta",
    "SessionSink",
    "build_default_capabilities",
    "load_direct_grpc_native_modules",
    "make_direct_leader_runner",
    "map_request_bytes",
    "map_request_proto",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DirectRuntime": (".direct_runtime", "DirectRuntime"),
    "DirectRuntimeConfig": (".direct_runtime", "DirectRuntimeConfig"),
    "DirectSessionSink": (".direct_runtime", "DirectSessionSink"),
    "MappedDirectRequest": (".request_mapper", "MappedDirectRequest"),
    "RequestMappingMeta": (".request_mapper", "RequestMappingMeta"),
    "map_request_bytes": (".request_mapper", "map_request_bytes"),
    "map_request_proto": (".request_mapper", "map_request_proto"),
    "DirectGrpcEngineServer": (".server", "DirectGrpcEngineServer"),
    "DirectGrpcServerConfig": (".server", "DirectGrpcServerConfig"),
    "build_default_capabilities": (".server", "build_default_capabilities"),
    "load_direct_grpc_native_modules": (".server", "load_direct_grpc_native_modules"),
    "make_direct_leader_runner": (".server", "make_direct_leader_runner"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val: object = getattr(mod, attr_name)
    globals()[name] = val
    return val
