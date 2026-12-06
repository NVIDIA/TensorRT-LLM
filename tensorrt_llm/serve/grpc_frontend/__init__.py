# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenAIServer / serving frontend adapter for the trtllm.engine.v1 gRPC contract.

Lazy exports ensure importing ``tensorrt_llm.serve.grpc_frontend`` does not eagerly load
heavy gRPC / protobuf / LLM stacks on unrelated paths (such as VisualGen).
"""

from __future__ import annotations

import importlib

__all__ = [
    "BlobClient",
    "CapabilityCache",
    "ControlClient",
    "DefaultPostprocDispatch",
    "EngineClientError",
    "EngineGrpcLLM",
    "EngineProtocolError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnsupportedError",
    "FacadePostprocDispatch",
    "FrameDecoder",
    "FrontendLaunchConfig",
    "GenerateCounter",
    "PostprocDispatch",
    "PostprocError",
    "PostprocOverflowError",
    "PostprocPool",
    "PostprocResultView",
    "PostprocWorkerError",
    "RequestMapper",
    "RequestStream",
    "ServeEngineLLM",
    "ServeEngineRequestOutput",
    "SessionClient",
    "ThinkingBudgetMonitor",
    "ThinkingBudgetSpec",
    "adapt_server",
    "chat_media_references",
    "create_postproc_dispatch",
    "create_postproc_pool",
    "disaggregated_params_to_proto",
    "launch_engine_client_server",
    "launch_engine_frontend",
    "launch_frontends",
    "launch_managed_grpc_serve",
    "postproc_share",
    "resolve_thinking_budget_spec",
    "signed_handoff_to_disaggregated_params",
    "takes_request_data",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    # Serve adapter modules (local package)
    "DefaultPostprocDispatch": (".postproc_dispatch", "DefaultPostprocDispatch"),
    "EngineGrpcLLM": (".facade", "EngineGrpcLLM"),
    "FacadePostprocDispatch": (".postproc_dispatch", "FacadePostprocDispatch"),
    "FrontendLaunchConfig": (".multi_frontend", "FrontendLaunchConfig"),
    "GenerateCounter": (".postproc_dispatch", "GenerateCounter"),
    "PostprocDispatch": (".postproc_dispatch", "PostprocDispatch"),
    "PostprocError": (".postproc_pool", "PostprocError"),
    "PostprocOverflowError": (".postproc_pool", "PostprocOverflowError"),
    "PostprocPool": (".postproc_pool", "PostprocPool"),
    "PostprocResultView": (".postproc_dispatch", "PostprocResultView"),
    "PostprocWorkerError": (".postproc_pool", "PostprocWorkerError"),
    "ServeEngineLLM": (".facade", "ServeEngineLLM"),
    "ServeEngineRequestOutput": (".facade", "ServeEngineRequestOutput"),
    "adapt_server": (".facade", "adapt_server"),
    "chat_media_references": (".media", "chat_media_references"),
    "create_postproc_dispatch": (".postproc_dispatch", "create_postproc_dispatch"),
    "create_postproc_pool": (".postproc_pool", "create_postproc_pool"),
    "launch_engine_client_server": (".launch", "launch_engine_client_server"),
    "launch_engine_frontend": (".launch", "launch_engine_frontend"),
    "launch_frontends": (".multi_frontend", "launch_frontends"),
    "launch_managed_grpc_serve": (".launch", "launch_managed_grpc_serve"),
    "postproc_share": (".multi_frontend", "postproc_share"),
    "takes_request_data": (".postproc_dispatch", "takes_request_data"),
    # Pure protocol/transport client re-exports (tensorrt_llm.llmapi.engine_client.grpc)
    "BlobClient": ("tensorrt_llm.llmapi.engine_client.grpc.blobs", "BlobClient"),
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
    "ThinkingBudgetMonitor": (
        "tensorrt_llm.llmapi.engine_client.grpc.thinking_budget",
        "ThinkingBudgetMonitor",
    ),
    "ThinkingBudgetSpec": (
        "tensorrt_llm.llmapi.engine_client.grpc.thinking_budget",
        "ThinkingBudgetSpec",
    ),
    "disaggregated_params_to_proto": (
        "tensorrt_llm.llmapi.engine_client.grpc.handoff",
        "disaggregated_params_to_proto",
    ),
    "resolve_thinking_budget_spec": (
        "tensorrt_llm.llmapi.engine_client.grpc.thinking_budget",
        "resolve_thinking_budget_spec",
    ),
    "signed_handoff_to_disaggregated_params": (
        "tensorrt_llm.llmapi.engine_client.grpc.handoff",
        "signed_handoff_to_disaggregated_params",
    ),
}


def __getattr__(name: str) -> object:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = (
        importlib.import_module(mod_name, __name__)
        if mod_name.startswith(".")
        else importlib.import_module(mod_name)
    )
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
