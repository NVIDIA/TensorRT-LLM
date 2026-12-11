# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure protocol/transport gRPC client package for ``trtllm.engine.v1``.

Lazy exports ensure importing ``tensorrt_llm.llmapi.engine_client.grpc`` does not eagerly load
heavy gRPC or protobuf stacks on unrelated paths. This package has zero imports from
``tensorrt_llm.serve`` or ``tensorrt_llm.commands``.
"""

from __future__ import annotations

import importlib

__all__ = [
    "CapabilityCache",
    "ClientCompletionOutput",
    "ClientDisaggregatedParams",
    "ClientLogprob",
    "ClientScheduleStyle",
    "ControlClient",
    "DecodedPromptLogprobs",
    "DecodedRow",
    "DecodedTimeBreakdown",
    "EngineClientError",
    "EngineProtocolError",
    "EngineRejectionError",
    "EngineRequestError",
    "EngineStartupError",
    "EngineUnavailableError",
    "EngineUnsupportedError",
    "FINGERPRINT_FILES",
    "FingerprintMismatch",
    "FrameDecoder",
    "HEALTH_SERVICE_DEFAULT",
    "HEALTH_SERVICE_INFERENCE_ALIAS",
    "HEALTH_SERVICE_LIVENESS",
    "HEALTH_SERVICE_READINESS",
    "LocalTokenizerFingerprint",
    "MappedRequest",
    "RequestMapper",
    "RequestStream",
    "SequenceAssemblyState",
    "SessionClient",
    "SessionState",
    "apply_prompt_truncation",
    "check_param_domain",
    "compare_tokenizer_fingerprint",
    "compute_local_tokenizer_fingerprint",
    "decode_prompt_logprobs_proto",
    "describe_param_domain",
    "disaggregated_params_to_proto",
    "error_code_to_http_status",
    "error_info_to_exception",
    "finish_reason_to_str",
    "is_client_fault_error_code",
    "iteration_stats_proto_to_native",
    "load_info_proto_to_iteration_stat",
    "make_completion_output",
    "make_logprob",
    "native_schedule_style_to_proto",
    "proto_schedule_style_to_native",
    "redact_addresses",
    "signed_handoff_to_disaggregated_params",
    "signed_handoff_to_http_dict",
    "tokenize_stop_sequences",
]

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "CapabilityCache": (".capabilities", "CapabilityCache"),
    "FINGERPRINT_FILES": (".capabilities", "FINGERPRINT_FILES"),
    "FingerprintMismatch": (".capabilities", "FingerprintMismatch"),
    "LocalTokenizerFingerprint": (".capabilities", "LocalTokenizerFingerprint"),
    "check_param_domain": (".capabilities", "check_param_domain"),
    "compare_tokenizer_fingerprint": (".capabilities", "compare_tokenizer_fingerprint"),
    "compute_local_tokenizer_fingerprint": (".capabilities", "compute_local_tokenizer_fingerprint"),
    "describe_param_domain": (".capabilities", "describe_param_domain"),
    "ControlClient": (".control", "ControlClient"),
    "HEALTH_SERVICE_DEFAULT": (".control", "HEALTH_SERVICE_DEFAULT"),
    "HEALTH_SERVICE_INFERENCE_ALIAS": (".control", "HEALTH_SERVICE_INFERENCE_ALIAS"),
    "HEALTH_SERVICE_LIVENESS": (".control", "HEALTH_SERVICE_LIVENESS"),
    "HEALTH_SERVICE_READINESS": (".control", "HEALTH_SERVICE_READINESS"),
    "iteration_stats_proto_to_native": (".control", "iteration_stats_proto_to_native"),
    "load_info_proto_to_iteration_stat": (".control", "load_info_proto_to_iteration_stat"),
    "ClientCompletionOutput": (".errors", "ClientCompletionOutput"),
    "ClientLogprob": (".errors", "ClientLogprob"),
    "EngineClientError": (".errors", "EngineClientError"),
    "EngineProtocolError": (".errors", "EngineProtocolError"),
    "EngineRejectionError": (".errors", "EngineRejectionError"),
    "EngineRequestError": (".errors", "EngineRequestError"),
    "EngineStartupError": (".errors", "EngineStartupError"),
    "EngineUnavailableError": (".errors", "EngineUnavailableError"),
    "EngineUnsupportedError": (".errors", "EngineUnsupportedError"),
    "error_code_to_http_status": (".errors", "error_code_to_http_status"),
    "error_info_to_exception": (".errors", "error_info_to_exception"),
    "is_client_fault_error_code": (".errors", "is_client_fault_error_code"),
    "make_completion_output": (".errors", "make_completion_output"),
    "make_logprob": (".errors", "make_logprob"),
    "redact_addresses": (".errors", "redact_addresses"),
    "DecodedPromptLogprobs": (".frame_decoder", "DecodedPromptLogprobs"),
    "DecodedRow": (".frame_decoder", "DecodedRow"),
    "DecodedTimeBreakdown": (".frame_decoder", "DecodedTimeBreakdown"),
    "FrameDecoder": (".frame_decoder", "FrameDecoder"),
    "SequenceAssemblyState": (".frame_decoder", "SequenceAssemblyState"),
    "decode_prompt_logprobs_proto": (".frame_decoder", "decode_prompt_logprobs_proto"),
    "finish_reason_to_str": (".frame_decoder", "finish_reason_to_str"),
    "ClientDisaggregatedParams": (".handoff", "ClientDisaggregatedParams"),
    "ClientScheduleStyle": (".handoff", "ClientScheduleStyle"),
    "disaggregated_params_to_proto": (".handoff", "disaggregated_params_to_proto"),
    "native_schedule_style_to_proto": (".handoff", "native_schedule_style_to_proto"),
    "proto_schedule_style_to_native": (".handoff", "proto_schedule_style_to_native"),
    "signed_handoff_to_disaggregated_params": (
        ".handoff",
        "signed_handoff_to_disaggregated_params",
    ),
    "signed_handoff_to_http_dict": (".handoff", "signed_handoff_to_http_dict"),
    "MappedRequest": (".request_mapper", "MappedRequest"),
    "RequestMapper": (".request_mapper", "RequestMapper"),
    "apply_prompt_truncation": (".request_mapper", "apply_prompt_truncation"),
    "tokenize_stop_sequences": (".request_mapper", "tokenize_stop_sequences"),
    "RequestStream": (".session", "RequestStream"),
    "SessionClient": (".session", "SessionClient"),
    "SessionState": (".session", "SessionState"),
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
