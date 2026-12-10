# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAIServer / serving frontend adapter for external trtllm.engine.v1 gRPC engines.

Lazy exports ensure importing ``tensorrt_llm.serve.grpc_frontend`` does not eagerly load
heavy gRPC / protobuf / LLM stacks on unrelated paths (such as VisualGen).
"""

from __future__ import annotations

import importlib

__all__ = [
    "CapabilityCache",
    "ControlClient",
    "EngineClientError",
    "EngineGrpcLLM",
    "EngineProtocolError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnsupportedError",
    "FrameDecoder",
    "RequestMapper",
    "RequestStream",
    "ServeEngineLLM",
    "ServeEngineRequestOutput",
    "SessionClient",
    "adapt_server",
    "launch_engine_client_server",
    "launch_engine_frontend",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "EngineGrpcLLM": (".facade", "EngineGrpcLLM"),
    "ServeEngineLLM": (".facade", "ServeEngineLLM"),
    "ServeEngineRequestOutput": (".facade", "ServeEngineRequestOutput"),
    "adapt_server": (".facade", "adapt_server"),
    "launch_engine_client_server": (".launch", "launch_engine_client_server"),
    "launch_engine_frontend": (".launch", "launch_engine_frontend"),
    "CapabilityCache": (
        "tensorrt_llm.llmapi.engine_client.grpc.capabilities",
        "CapabilityCache",
    ),
    "ControlClient": ("tensorrt_llm.llmapi.engine_client.grpc.control", "ControlClient"),
    "EngineClientError": ("tensorrt_llm.llmapi.engine_client.grpc.errors", "EngineClientError"),
    "EngineProtocolError": (
        "tensorrt_llm.llmapi.engine_client.grpc.errors",
        "EngineProtocolError",
    ),
    "EngineRequestError": ("tensorrt_llm.llmapi.engine_client.grpc.errors", "EngineRequestError"),
    "EngineStartupError": ("tensorrt_llm.llmapi.engine_client.grpc.errors", "EngineStartupError"),
    "EngineUnsupportedError": (
        "tensorrt_llm.llmapi.engine_client.grpc.errors",
        "EngineUnsupportedError",
    ),
    "FrameDecoder": ("tensorrt_llm.llmapi.engine_client.grpc.frame_decoder", "FrameDecoder"),
    "RequestMapper": (
        "tensorrt_llm.llmapi.engine_client.grpc.request_mapper",
        "RequestMapper",
    ),
    "RequestStream": ("tensorrt_llm.llmapi.engine_client.grpc.session", "RequestStream"),
    "SessionClient": ("tensorrt_llm.llmapi.engine_client.grpc.session", "SessionClient"),
}


def __getattr__(name: str) -> object:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
