# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protocol-agnostic public error classification and endpoint-free message policy.

This module uses only the Python standard library so it can be shared by protocol
clients (``tensorrt_llm.llmapi.engine_client.grpc``), executor proxies, serving
frontends, and future disaggregated orchestrators without introducing heavy or
reverse-layer dependencies.
"""

from __future__ import annotations

import enum
import re

__all__ = [
    "DEFAULT_MAX_PUBLIC_MESSAGE_CHARS",
    "PUBLIC_DECODE_ERROR_MESSAGE",
    "PUBLIC_ENGINE_DISCONNECTED_MESSAGE",
    "PUBLIC_ENGINE_FATAL_MESSAGE",
    "PUBLIC_ENGINE_UNAVAILABLE_MESSAGE",
    "PUBLIC_INTERNAL_ERROR_MESSAGE",
    "PUBLIC_STARTUP_FAILED_MESSAGE",
    "PUBLIC_STARTUP_TIMEOUT_MESSAGE",
    "PublicErrorCategory",
    "format_engine_disconnected_message",
    "format_startup_rpc_error_message",
    "is_logical_field_name",
    "sanitize_logical_field_name",
    "sanitize_public_client_message",
]

DEFAULT_MAX_PUBLIC_MESSAGE_CHARS = 1024

PUBLIC_INTERNAL_ERROR_MESSAGE = "Internal engine error."
PUBLIC_DECODE_ERROR_MESSAGE = "Failed to decode engine response."
PUBLIC_ENGINE_UNAVAILABLE_MESSAGE = "Engine is unavailable."
PUBLIC_ENGINE_FATAL_MESSAGE = "Engine reported a fatal error."
PUBLIC_ENGINE_DISCONNECTED_MESSAGE = "Engine session disconnected."
PUBLIC_STARTUP_TIMEOUT_MESSAGE = "Engine session handshake timed out."
PUBLIC_STARTUP_FAILED_MESSAGE = "Engine session handshake failed."

# Strict allowlist for protobuf-style dotted logical field paths (e.g. "sampling.top_k",
# "mm.io.video.num_frames"). Anything containing spaces, brackets, colons, slashes, or
# host/port/URI syntax is rejected outright instead of attempting regex redaction.
_LOGICAL_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SAFE_CODE_TOKEN_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PublicErrorCategory(enum.Enum):
    """Coarse-grained error classification driving public-error exposure and retry policy."""

    CLIENT_FAULT = "client_fault"
    OVERLOAD = "overload"
    TRANSPORT = "transport"
    INTERNAL = "internal"


def is_logical_field_name(field: str | None) -> bool:
    """Return True when ``field`` is a valid dotted logical protobuf field path."""
    return isinstance(field, str) and bool(_LOGICAL_FIELD_RE.fullmatch(field))


def sanitize_logical_field_name(field: str | None) -> str | None:
    """Return ``field`` if it is a valid dotted logical field name, else ``None``.

    Rejects non-identifier text (IP addresses, URIs, socket paths, arbitrary diagnostics)
    rather than trying to redact embedded endpoints from free text.
    """
    if field is None:
        return None
    stripped = field.strip()
    if not stripped or len(stripped) > 128:
        return None
    if not _LOGICAL_FIELD_RE.fullmatch(stripped):
        return None
    return stripped


def sanitize_public_client_message(
    message: str,
    *,
    fallback: str,
    max_chars: int = DEFAULT_MAX_PUBLIC_MESSAGE_CHARS,
) -> str:
    """Normalize an actionable 4xx client-fault message for external responses.

    Strips ASCII control characters, collapses line breaks into single spaces, enforces
    a bounded length, and falls back to ``fallback`` when the cleaned message is empty.
    """
    cleaned = _CONTROL_CHARS_RE.sub("", message).replace("\r", " ").replace("\n", " ").strip()
    if not cleaned:
        return fallback
    if max_chars > 0 and len(cleaned) > max_chars:
        if max_chars <= 3:
            return cleaned[:max_chars]
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _safe_code_label(code_name: str | None) -> str | None:
    if not code_name:
        return None
    normalized = code_name.strip().upper()
    if _SAFE_CODE_TOKEN_RE.fullmatch(normalized):
        return normalized
    return None


def format_startup_rpc_error_message(rpc_code_name: str | None = None) -> str:
    """Build an endpoint-free public message for a gRPC startup/handshake RPC failure."""
    label = _safe_code_label(rpc_code_name)
    if label:
        return f"Engine session handshake failed ({label})."
    return PUBLIC_STARTUP_FAILED_MESSAGE


def format_engine_disconnected_message(rpc_code_name: str | None = None) -> str:
    """Build an endpoint-free public message for a broken engine session stream."""
    label = _safe_code_label(rpc_code_name)
    if label:
        return f"Engine session disconnected ({label})."
    return PUBLIC_ENGINE_DISCONNECTED_MESSAGE
