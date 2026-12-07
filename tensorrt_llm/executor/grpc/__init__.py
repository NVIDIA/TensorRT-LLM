# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``trtllm.engine.v1`` (v1.1) Python / native C++ gRPC engine server package."""

from __future__ import annotations

from .blob_store import BlobRecord, BlobServiceServicer, BlobStore
from .capabilities import (
    DEFAULT_SESSION_LIMITS,
    CapabilitiesBuilder,
    build_capabilities,
    build_session_limits,
    compute_tokenizer_fingerprint_pb,
    filter_capabilities_for_minor,
    validate_request,
)
from .control_servicer import ControlServiceServicer, LoraRegistry
from .health import EngineHealthServicer, health_state_to_grpc_status
from .native_server import NativeEngineTransport, is_native_available, load_native_module
from .request_mapper import MappedRequest, RequestMapper, map_request
from .server import EngineGrpcServer
from .session_servicer import (
    EngineRuntimeAdapter,
    SessionServiceServicer,
    TrtllmRuntimeAdapter,
    resolve_runtime_adapter,
)

__all__ = [
    "BlobRecord",
    "BlobServiceServicer",
    "BlobStore",
    "CapabilitiesBuilder",
    "ControlServiceServicer",
    "DEFAULT_SESSION_LIMITS",
    "EngineGrpcServer",
    "EngineHealthServicer",
    "EngineRuntimeAdapter",
    "LoraRegistry",
    "MappedRequest",
    "NativeEngineTransport",
    "RequestMapper",
    "SessionServiceServicer",
    "TrtllmRuntimeAdapter",
    "build_capabilities",
    "build_session_limits",
    "compute_tokenizer_fingerprint_pb",
    "filter_capabilities_for_minor",
    "health_state_to_grpc_status",
    "is_native_available",
    "load_native_module",
    "map_request",
    "resolve_runtime_adapter",
    "validate_request",
]
