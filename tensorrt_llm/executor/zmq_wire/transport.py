# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-pickle binary HMAC frame transport primitives for trtllm.engine.v1 over ZeroMQ.

Wire layout (little-endian):
    [0]       magic        : 1B  0x53 ('S') — serves to distinguish raw serve_engine proto frames
                             from Python pickle frames (which begin with 0x80).
    [1]       channel_tag  : 1B  ChannelTag enum (0x01..0x05)
    [2:6]     sub_tag      : 4B  u32_le (e.g. RPC method_id or frontend_id)
    [6:-32]   payload      : N B serialized protobuf bytes (or empty for ShutdownSentinel)
    [-32:]    mac          : 32B HMAC-SHA256(hmac_key, header + payload)

HMAC is verified in constant time (hmac.compare_digest) BEFORE parsing any bytes.
In strict mode (TLLM_ENGINE_PROTO_MODE=strict), any pickle fallback immediately raises
StrictProtoWireError; pickle.loads/dumps is never imported or invoked on the raw proto path.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import hmac
import os
import struct
from typing import Optional

# 1B magic ('S' = 0x53) + 1B channel_tag + 4B u32_le sub_tag
FRAME_MAGIC = 0x53
_HEADER_STRUCT = struct.Struct("<BBI")
HEADER_SIZE = _HEADER_STRUCT.size  # 6 bytes
HMAC_SIZE = 32
MIN_FRAME_SIZE = HEADER_SIZE + HMAC_SIZE  # 38 bytes

_ZMQ_WIRE_MODE_ENV_VAR = "TLLM_ENGINE_PROTO_MODE"
ENGINE_TRANSPORT_ENV_VAR = "TLLM_ENGINE_TRANSPORT"

_MODE_MAP: dict[str, str] = {
    "": "off",
    "0": "off",
    "off": "off",
    "false": "off",
    "auto": "auto",
    "1": "auto",
    "true": "auto",
    "strict": "strict",
}

_TRANSPORT_MAP: dict[str, str] = {
    "": "zmq",
    "zmq": "zmq",
    "grpc": "grpc",
}


class ChannelTag(enum.IntEnum):
    """Frame channel discriminator for trtllm.engine.v1 over ZMQ."""

    CLIENT_MESSAGE = 0x01
    SERVER_MESSAGE = 0x02
    CONTROL_REQUEST = 0x03
    CONTROL_RESPONSE = 0x04
    SHUTDOWN_SENTINEL = 0x05


_VALID_CHANNEL_TAGS = frozenset(int(t) for t in ChannelTag)


class ServeEngineZmqError(RuntimeError):
    """Base error for zmq_wire transport and protocol failures."""


class StrictProtoWireError(ServeEngineZmqError):
    """Raised when strict zero-pickle mode encounters a pickle fallback or unsupported payload."""


class FrameAuthError(ServeEngineZmqError):
    """Raised when HMAC-SHA256 verification fails on a raw proto frame."""


class FrameFormatError(ServeEngineZmqError):
    """Raised when a raw proto frame has invalid magic, truncation, or unknown channel_tag."""


class UnsupportedCallableError(StrictProtoWireError):
    """Raised when an arbitrary Python callable (e.g. logits_processor) cannot cross strict proto wire."""


def get_zmq_wire_mode(override: Optional[str] = None) -> str:
    """Resolve TLLM_ENGINE_PROTO_MODE into one of {'off', 'auto', 'strict'}.

    Defaults to ``off``: keeps the legacy pickle path unless explicitly opted in. ``auto`` sends
    a request or result as a serve_engine.v1 frame when the contract carries all of its fields
    and pickles it otherwise. ``strict`` never pickles: a request the contract cannot carry
    raises in the client, a result it cannot carry fails only that request, and the executor
    proxy rejects ``num_postprocess_workers > 0`` (postprocess workers send pickled results).
    Only the rank-0 worker's ZeroMQ IPC result queues use the wire; RPC and Ray workers do not.
    """
    raw = os.environ.get(_ZMQ_WIRE_MODE_ENV_VAR, "off") if override is None else override
    key = str(raw).strip().lower()
    if key not in _MODE_MAP:
        raise ValueError(
            f"Invalid {_ZMQ_WIRE_MODE_ENV_VAR}={raw!r}; expected one of '0'/'off', 'auto', 'strict'"
        )
    return _MODE_MAP[key]


def get_engine_transport(override: Optional[str] = None) -> str:
    """Resolve TLLM_ENGINE_TRANSPORT into one of {'zmq', 'grpc'}.

    Defaults to ``zmq`` (unset or empty string). Any other value raises ValueError.
    """
    raw = os.environ.get(ENGINE_TRANSPORT_ENV_VAR, "zmq") if override is None else override
    key = str(raw).strip().lower()
    if key not in _TRANSPORT_MAP:
        raise ValueError(
            f"Invalid {ENGINE_TRANSPORT_ENV_VAR}={raw!r}; expected one of 'zmq', 'grpc'"
        )
    return _TRANSPORT_MAP[key]


def validate_engine_transport_and_proto_mode(
    transport_override: Optional[str] = None,
    proto_mode_override: Optional[str] = None,
) -> tuple[str, str]:
    """Validate and return ``(transport, proto_mode)`` under the strict dual-switch contract.

    - When ``transport == 'zmq'``, returns ``('zmq', get_zmq_wire_mode(proto_mode_override))``.
    - When ``transport == 'grpc'``, ``TLLM_ENGINE_PROTO_MODE`` (or ``proto_mode_override``) MUST
      be explicitly set to ``'strict'``. Unset, empty, ``'off'``, ``'auto'``, or invalid values
      raise ``ValueError`` (no silent inference or pickle fallback over gRPC).
    """
    transport = get_engine_transport(transport_override)
    if transport == "zmq":
        return transport, get_zmq_wire_mode(proto_mode_override)

    raw_proto = (
        os.environ.get(_ZMQ_WIRE_MODE_ENV_VAR)
        if proto_mode_override is None
        else proto_mode_override
    )
    if raw_proto is None or str(raw_proto).strip().lower() != "strict":
        raise ValueError(
            f"{ENGINE_TRANSPORT_ENV_VAR}=grpc requires {_ZMQ_WIRE_MODE_ENV_VAR}=strict "
            f"(got {_ZMQ_WIRE_MODE_ENV_VAR}={raw_proto!r}). Set both "
            f"{ENGINE_TRANSPORT_ENV_VAR}=grpc and {_ZMQ_WIRE_MODE_ENV_VAR}=strict explicitly."
        )
    return "grpc", "strict"


def is_raw_proto_frame(raw: bytes | bytearray | memoryview) -> bool:
    """Return True if `raw` begins with the serve_engine raw proto magic and meets minimum length."""
    if isinstance(raw, (bytes, bytearray)):
        return (
            len(raw) >= MIN_FRAME_SIZE and raw[0] == FRAME_MAGIC and raw[1] in _VALID_CHANNEL_TAGS
        )
    if isinstance(raw, memoryview):
        try:
            mv = raw.cast("B")
        except TypeError:
            return False
        return len(mv) >= MIN_FRAME_SIZE and mv[0] == FRAME_MAGIC and mv[1] in _VALID_CHANNEL_TAGS
    return False


def pack_raw_frame(
    channel_tag: int | ChannelTag,
    sub_tag: int,
    payload: bytes | bytearray | memoryview,
    hmac_key: bytes,
) -> bytes:
    """Pack header + protobuf payload + 32B HMAC-SHA256. Never calls pickle."""
    tag_int = int(channel_tag)
    if tag_int not in _VALID_CHANNEL_TAGS:
        raise FrameFormatError(f"Unknown channel_tag: {channel_tag!r}")
    if not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0:
        raise ValueError("hmac_key must be non-empty bytes")
    if not (0 <= sub_tag <= 0xFFFFFFFF):
        raise ValueError(f"sub_tag out of u32 range: {sub_tag}")
    header = _HEADER_STRUCT.pack(FRAME_MAGIC, tag_int, sub_tag)
    body_mv = memoryview(payload).cast("B")
    mac_ctx = hmac.new(hmac_key, header, hashlib.sha256)
    mac_ctx.update(body_mv)
    mac = mac_ctx.digest()
    out = bytearray(HEADER_SIZE + len(body_mv) + HMAC_SIZE)
    out[:HEADER_SIZE] = header
    out[HEADER_SIZE : HEADER_SIZE + len(body_mv)] = body_mv
    out[HEADER_SIZE + len(body_mv) :] = mac
    return bytes(out)


def unpack_raw_frame(
    raw: bytes | bytearray | memoryview,
    hmac_key: bytes,
    *,
    verify_hmac: bool = True,
) -> tuple[ChannelTag, int, bytes]:
    """Optionally verify HMAC-SHA256 in constant time, then unpack (ChannelTag, sub_tag, payload_bytes).

    Pass ``verify_hmac=False`` only for frames whose HMAC-SHA256 was already verified on the
    receiving ``ZeroMqQueue`` (avoiding a redundant second pass over the payload). Never calls
    pickle.loads. Raises FrameFormatError on structural errors and FrameAuthError when HMAC
    verification fails.
    """
    if verify_hmac and (not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0):
        raise ValueError("hmac_key must be non-empty bytes")
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise FrameFormatError(f"Expected bytes-like frame, got {type(raw).__name__}")
    mv = memoryview(raw).cast("B")
    n = len(mv)
    if n < MIN_FRAME_SIZE:
        raise FrameFormatError(f"Truncated raw proto frame: {n}B < minimum {MIN_FRAME_SIZE}B")
    if mv[0] != FRAME_MAGIC:
        raise FrameFormatError(f"Invalid frame magic 0x{mv[0]:02x} (expected 0x{FRAME_MAGIC:02x})")
    body_end = n - HMAC_SIZE
    body_with_header = mv[:body_end]
    if verify_hmac:
        actual_mac = mv[body_end:]
        expected_mac = hmac.new(hmac_key, body_with_header, hashlib.sha256).digest()
        if not hmac.compare_digest(expected_mac, actual_mac):
            raise FrameAuthError("serve_engine raw proto frame HMAC-SHA256 verification failed")

    _magic, tag_int, sub_tag = _HEADER_STRUCT.unpack_from(body_with_header, 0)
    if tag_int not in _VALID_CHANNEL_TAGS:
        raise FrameFormatError(f"Unknown channel_tag 0x{tag_int:02x} in verified frame")
    payload = (
        raw[HEADER_SIZE:body_end] if isinstance(raw, bytes) else bytes(mv[HEADER_SIZE:body_end])
    )
    return ChannelTag(tag_int), sub_tag, payload


@dataclasses.dataclass(slots=True)
class WireStats:
    """Thread-safe counters for serve_engine ZMQ wire frames and pickle fallbacks."""

    proto_frames_sent: int = 0
    proto_frames_recv: int = 0
    control_frames_sent: int = 0
    control_frames_recv: int = 0
    pickle_fallbacks: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "proto_frames_sent": self.proto_frames_sent,
            "proto_frames_recv": self.proto_frames_recv,
            "control_frames_sent": self.control_frames_sent,
            "control_frames_recv": self.control_frames_recv,
            "pickle_fallbacks": self.pickle_fallbacks,
        }


__all__ = [
    "ChannelTag",
    "ENGINE_TRANSPORT_ENV_VAR",
    "FRAME_MAGIC",
    "FrameAuthError",
    "FrameFormatError",
    "HEADER_SIZE",
    "HMAC_SIZE",
    "MIN_FRAME_SIZE",
    "ServeEngineZmqError",
    "StrictProtoWireError",
    "UnsupportedCallableError",
    "WireStats",
    "get_engine_transport",
    "get_zmq_wire_mode",
    "is_raw_proto_frame",
    "pack_raw_frame",
    "unpack_raw_frame",
    "validate_engine_transport_and_proto_mode",
]
