# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trtllm.engine.v1 (v1.1) over the executor's ZeroMQ queues, without pickle.

Controlled by ``TLLM_SERVE_ENGINE_ZMQ=auto|strict|off`` (default ``auto``). Modules:
  - transport: binary HMAC framing (magic 0x53), ZmqRawSocketWrapper, InMemoryZmqQueue, mode
  - codec: Request / CancelBatch / columnar Frame codec and ZmqStepResponse
  - disagg_codec: disaggregated-serving phase, DisaggParams and KvHandoff codec
  - worker_bridge: the rank-0 worker's side of the executor integration

The names below load their module on first access, so importing ``transport`` alone (as the
executor does to read the mode) does not import protobuf.
"""

import importlib

_EXPORTS = {
    "BlobRecord": "codec",
    "DecodedCancelBatch": "codec",
    "DecodedRequest": "codec",
    "DisaggNotSupportedError": "disagg_codec",
    "ZmqContextPhaseParams": "disagg_codec",
    "LocalBlobStore": "codec",
    "RawTensor": "codec",
    "ZmqFinishReason": "codec",
    "ZmqLogprob": "codec",
    "ZmqStepResponse": "codec",
    "ZmqStepResult": "codec",
    "decode_cancel_batch": "codec",
    "decode_inline_tensor": "codec",
    "decode_prompt_logprobs": "codec",
    "decode_request_proto": "codec",
    "decode_step_frame": "codec",
    "decode_step_server_message_bytes": "codec",
    "decode_submit_batch": "codec",
    "decode_tensor_ref": "codec",
    "encode_cancel_batch": "codec",
    "encode_generation_requests": "codec",
    "encode_inline_tensor": "codec",
    "encode_prompt_logprobs": "codec",
    "encode_step_responses": "codec",
    "encode_step_responses_bytes": "codec",
    "encode_tensor_ref": "codec",
    "unsupported_request_reason": "disagg_codec",
    "unsupported_result_reason": "disagg_codec",
    "materialize_embedding_bias": "codec",
    "ChannelTag": "transport",
    "FRAME_MAGIC": "transport",
    "FrameAuthError": "transport",
    "FrameFormatError": "transport",
    "HEADER_SIZE": "transport",
    "HMAC_SIZE": "transport",
    "InMemoryZmqQueue": "transport",
    "MIN_FRAME_SIZE": "transport",
    "ServeEngineZmqError": "transport",
    "StrictProtoWireError": "transport",
    "UnsupportedCallableError": "transport",
    "WireStats": "transport",
    "ZmqRawSocketWrapper": "transport",
    "get_zmq_wire_mode": "transport",
    "is_raw_proto_frame": "transport",
    "pack_raw_frame": "transport",
    "unpack_raw_frame": "transport",
}

__all__ = [
    "BlobRecord",
    "ChannelTag",
    "DecodedCancelBatch",
    "DecodedRequest",
    "DisaggNotSupportedError",
    "FRAME_MAGIC",
    "FrameAuthError",
    "FrameFormatError",
    "HEADER_SIZE",
    "HMAC_SIZE",
    "InMemoryZmqQueue",
    "LocalBlobStore",
    "MIN_FRAME_SIZE",
    "RawTensor",
    "ServeEngineZmqError",
    "StrictProtoWireError",
    "UnsupportedCallableError",
    "WireStats",
    "ZmqFinishReason",
    "ZmqLogprob",
    "ZmqRawSocketWrapper",
    "ZmqStepResponse",
    "ZmqContextPhaseParams",
    "ZmqStepResult",
    "decode_cancel_batch",
    "decode_inline_tensor",
    "decode_prompt_logprobs",
    "decode_request_proto",
    "decode_step_frame",
    "decode_step_server_message_bytes",
    "decode_submit_batch",
    "decode_tensor_ref",
    "encode_cancel_batch",
    "encode_generation_requests",
    "encode_inline_tensor",
    "encode_prompt_logprobs",
    "encode_step_responses",
    "encode_step_responses_bytes",
    "encode_tensor_ref",
    "get_zmq_wire_mode",
    "is_raw_proto_frame",
    "materialize_embedding_bias",
    "pack_raw_frame",
    "unpack_raw_frame",
    "unsupported_request_reason",
    "unsupported_result_reason",
]


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
