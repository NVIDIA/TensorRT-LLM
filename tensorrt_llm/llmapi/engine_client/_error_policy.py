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
from collections.abc import Collection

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

# Syntactic shape for protobuf-style dotted logical field paths (e.g. "sampling.top_k",
# "mm.io.video.num_frames"). Callers exposing untrusted engine-supplied fields MUST also
# supply ``allowed_fields`` / ``allowed_prefixes`` so dotted internal DNS hostnames (such as
# "internal.corp.example") are rejected rather than treated as logical fields.
_LOGICAL_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SAFE_CODE_TOKEN_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LINE_BREAKS_RE = re.compile(r"[\r\n]+")


class PublicErrorCategory(enum.Enum):
    """Coarse-grained error classification driving public-error exposure and retry policy."""

    CLIENT_FAULT = "client_fault"
    OVERLOAD = "overload"
    TRANSPORT = "transport"
    INTERNAL = "internal"


def sanitize_logical_field_name(
    field: str | None,
    *,
    allowed_fields: Collection[str] | None = None,
    allowed_prefixes: tuple[str, ...] = (),
    allowed_patterns: tuple[re.Pattern[str], ...] = (),
) -> str | None:
    """Return ``field`` if it is a valid, allowlisted dotted logical field name, else ``None``.

    Rejects non-identifier text (IP addresses, URIs, socket paths, arbitrary diagnostics).
    When any of ``allowed_fields``, ``allowed_prefixes``, or ``allowed_patterns`` is provided,
    only exact matches in ``allowed_fields``, dotted paths starting with one of
    ``allowed_prefixes``, or full matches against ``allowed_patterns`` are accepted, preventing
    internal DNS hostnames from passing dotted-identifier syntax alone.
    """
    if field is None:
        return None
    stripped = field.strip()
    if not stripped or len(stripped) > 128:
        return None
    if not _LOGICAL_FIELD_RE.fullmatch(stripped):
        return None
    if allowed_fields is not None or allowed_prefixes or allowed_patterns:
        if allowed_fields is not None and stripped in allowed_fields:
            return stripped
        if any(
            stripped.startswith(prefix) and len(stripped) > len(prefix)
            for prefix in allowed_prefixes
        ):
            return stripped
        if any(pattern.fullmatch(stripped) is not None for pattern in allowed_patterns):
            return stripped
        return None
    return stripped


def sanitize_public_client_message(
    message: str,
    *,
    fallback: str,
    max_chars: int = DEFAULT_MAX_PUBLIC_MESSAGE_CHARS,
) -> str:
    """Normalize a client-facing validation message for external responses.

    Strips ASCII control characters, collapses line breaks into single spaces, enforces
    a bounded length, and falls back to ``fallback`` when the cleaned message is empty.

    Args:
        message: Raw client-authored message text.
        fallback: Fallback message returned when ``message`` becomes empty after cleanup.
        max_chars: Maximum output length in characters (values <= 0 disable truncation).

    Returns:
        Single-line bounded public message string.
    """
    cleaned = _LINE_BREAKS_RE.sub(" ", _CONTROL_CHARS_RE.sub("", message)).strip()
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
